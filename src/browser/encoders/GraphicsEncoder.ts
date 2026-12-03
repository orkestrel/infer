import type {
	Digest,
	EncoderInterface,
	ImageEmbedding,
	ImageTensor,
	Projector,
	ProjectorLayout,
	ShaderFeatures,
	VisionLayout,
	VisionPassDispatch,
} from '@src/core'
import type { GraphicsEncoderOptions } from '../types.js'
import {
	alignOffset,
	checkDestroyed,
	checkEncoderImage,
	checkSignal,
	checkVisionContext,
	computePatchAngles,
	computePatchPositions,
	computeVisionLayout,
	digestBytes,
	InferError,
	planVisionPasses,
	resolveVisionShader,
	SHA256_PATTERN,
	writePatchRows,
	yieldTurn,
} from '@src/core'
import { PASS_USAGE } from '../constants.js'
import {
	buildPassUniforms,
	createPassBuffer,
	createPassPipeline,
	readDeviceLimits,
	readShaderFeatures,
} from '../helpers.js'

/**
 * Encodes prepared images into embedding rows on a WebGPU device using GPU-native `layernorm`,
 * `bias`, `gelu`, `attend`, `rotate`, `add`, and tiled `multiply` passes, keeping persistent GPU
 * buffers, cached pipelines, and cached bind groups across steady-state `encode` calls.
 *
 * @example
 * ```ts
 * const encoder = new GraphicsEncoder(device, { context, weights, digest })
 * await encoder.warmup()
 * const embedding = await encoder.encode(image)
 * await encoder.destroy()
 * ```
 */
export class GraphicsEncoder implements EncoderInterface {
	readonly #device: GPUDevice
	readonly #projector: Projector
	readonly #strict: boolean
	readonly #limit: number
	readonly #weights: ProjectorLayout
	readonly #digest: Digest
	readonly #layout: VisionLayout
	readonly #limits: ReturnType<typeof readDeviceLimits>
	readonly #features: ShaderFeatures
	readonly #stateBuffer: GPUBuffer
	readonly #weightsBuffer: GPUBuffer
	readonly #anglesBuffer: GPUBuffer
	readonly #stagingBuffer: GPUBuffer
	readonly #positionTable: Float32Array
	readonly #patchScratch: Float32Array
	readonly #pipelines = new Map<string, Promise<GPUComputePipeline>>()
	readonly #storageBindGroups = new Map<string, GPUBindGroup>()
	readonly #uniformBindGroups = new Map<string, GPUBindGroup>()
	readonly #encodes = new Set<Promise<ImageEmbedding>>()
	#uniformBuffer: GPUBuffer
	#uniformCapacity: number
	#uniformEpoch = 0
	#destroyed = false

	/**
	 * Creates a WebGPU vision encoder over an active `GPUDevice` and uploads immutable base weights
	 * from `options.context.memory` once.
	 *
	 * @param device - The WebGPU device, which this encoder owns and destroys on `destroy()`
	 * @param options - Vision context, projector weight layout, SHA-256 digest, and optional shader flags
	 */
	constructor(device: GPUDevice, options: GraphicsEncoderOptions) {
		const { context, weights, digest, features } = options
		checkVisionContext(context)
		if (!SHA256_PATTERN.test(digest)) {
			throw new InferError(
				`A vision encoder requires a 64-character lowercase SHA-256 digest; received ${JSON.stringify(digest)}.`,
				{ code: 'ARGUMENT', context: { digest } },
			)
		}
		if (context.memory.buffer.byteLength < weights.length) {
			throw new InferError(
				`A vision encoder refuses its weights: memory holds ${context.memory.buffer.byteLength} bytes, fewer than ${weights.length}.`,
				{
					code: 'ARGUMENT',
					context: { bytes: context.memory.buffer.byteLength, needed: weights.length },
				},
			)
		}
		this.#device = device
		this.#projector = context.projector
		this.#strict = context.strict
		this.#limit = context.limit
		this.#weights = weights
		this.#digest = digest
		this.#layout = computeVisionLayout(context.projector, context.limit)
		this.#limits = readDeviceLimits(device.limits)
		this.#features = readShaderFeatures(device, context.strict, features)
		const { projector, limit } = context
		const representative = planVisionPasses({
			projector,
			weights,
			limit,
			columns: projector.merge,
			rows: projector.merge,
			limits: this.#limits,
		})
		const [stateBytes, weightBytes] = representative.buffers
		const headWidth = projector.dimension / projector.heads
		const maxPatches = projector.merge * projector.merge * limit
		const maxAnglesBytes = Math.max(16, maxPatches * headWidth * 4)
		if (maxAnglesBytes > this.#limits.buffer || maxAnglesBytes > this.#limits.binding) {
			throw new InferError(
				`Vision rotary buffer (${maxAnglesBytes} B) passes device limits (${this.#limits.buffer}, ${this.#limits.binding}).`,
				{
					code: 'DEVICE',
					context: {
						bytes: maxAnglesBytes,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		this.#stateBuffer = createPassBuffer(device, stateBytes)
		this.#weightsBuffer = createPassBuffer(device, weightBytes)
		this.#anglesBuffer = createPassBuffer(device, maxAnglesBytes)
		device.queue.writeBuffer(
			this.#weightsBuffer,
			0,
			new Uint8Array(context.memory.buffer, this.#layout.weights, weightBytes),
		)
		const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
		const initialUniformBytes = Math.max(
			256 * uniformAlignment,
			(projector.layers * 20 + 16) * uniformAlignment,
		)
		this.#uniformCapacity = initialUniformBytes
		this.#uniformBuffer = device.createBuffer({
			size: initialUniformBytes,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const stagingBytes = alignOffset(Math.max(16, 4 * limit * projector.projection), 16)
		this.#stagingBuffer = device.createBuffer({
			size: stagingBytes,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		const gridSide = projector.size / projector.patch
		this.#positionTable = new Float32Array(
			context.memory.buffer,
			weights.position,
			gridSide * gridSide * projector.dimension,
		).slice()
		this.#patchScratch = new Float32Array(maxPatches * 3 * projector.patch * projector.patch)
	}

	get projector(): Projector {
		return this.#projector
	}

	get digest(): Digest {
		return this.#digest
	}

	get strict(): boolean {
		return this.#strict
	}

	get limit(): number {
		return this.#limit
	}

	/**
	 * Pre-compiles distinct WGSL compute pipelines for this vision encoder so steady-state `encode`
	 * calls execute with minimal pipeline setup.
	 */
	async warmup(): Promise<void> {
		const projector = this.#projector
		const limit = this.#limit
		const small = planVisionPasses({
			projector,
			weights: this.#weights,
			limit,
			columns: projector.merge,
			rows: projector.merge,
			limits: this.#limits,
		})
		const sideTokens = Math.max(1, Math.floor(Math.sqrt(limit)))
		const largeColumns = projector.merge * sideTokens
		const largeRows = projector.merge * Math.max(1, Math.floor(limit / sideTokens))
		const large =
			largeColumns % projector.merge === 0 &&
			largeRows % projector.merge === 0 &&
			(largeColumns / projector.merge) * (largeRows / projector.merge) <= limit &&
			largeColumns * largeRows >= 32
				? planVisionPasses({
						projector,
						weights: this.#weights,
						limit,
						columns: largeColumns,
						rows: largeRows,
						limits: this.#limits,
					})
				: small
		const passes = [
			...small.stem,
			...(small.blocks[0] ?? []),
			...small.head,
			...large.stem,
			...(large.blocks[0] ?? []),
			...large.head,
		]
		const unique = new Map<string, VisionPassDispatch>()
		for (const pass of passes) {
			const [source, entry] = resolveVisionShader(pass, this.#features)
			const key = `${entry}\n${source}`
			if (!unique.has(key)) unique.set(key, pass)
		}
		await Promise.all(Array.from(unique.values(), (pass) => this.#pipeline(pass)))
	}

	/**
	 * Encodes one prepared image into embedding rows on the WebGPU device.
	 *
	 * @param image - The prepared image, fitting within `limit` tokens
	 * @param signal - Cancels pending execution; rejects with the `ABORT` code
	 * @returns The encoded rows, token grid, and SHA-256 digest
	 */
	async encode(image: ImageTensor, signal?: AbortSignal): Promise<ImageEmbedding> {
		this.#check(signal)
		checkEncoderImage(image, this.#projector, this.#limit)
		const forward = this.#encode(Array.from(this.#encodes), image, signal)
		this.#encodes.add(forward)
		try {
			return await forward
		} finally {
			this.#encodes.delete(forward)
		}
	}

	/** Waits for active encodes, releases all GPU buffers, and destroys the WebGPU device. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#encodes))
		this.#stateBuffer.destroy()
		this.#weightsBuffer.destroy()
		this.#anglesBuffer.destroy()
		this.#uniformBuffer.destroy()
		this.#stagingBuffer.destroy()
		this.#storageBindGroups.clear()
		this.#uniformBindGroups.clear()
		this.#pipelines.clear()
		this.#device.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The encoder')
		checkSignal(signal, 'The encode')
	}

	#pipeline(pass: VisionPassDispatch): Promise<GPUComputePipeline> {
		const [source, entry] = resolveVisionShader(pass, this.#features)
		const key = `${entry}\n${source}`
		const known = this.#pipelines.get(key)
		if (known !== undefined) return known
		const created = createPassPipeline(this.#device, source, entry)
		this.#pipelines.set(key, created)
		return created
	}

	#ensureUniformCapacity(needed: number): GPUBuffer {
		if (needed <= this.#uniformCapacity) return this.#uniformBuffer
		const nextSize = alignOffset(Math.max(needed, this.#uniformCapacity * 2), 256)
		this.#uniformBuffer.destroy()
		this.#uniformBuffer = this.#device.createBuffer({
			size: nextSize,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		this.#uniformCapacity = nextSize
		this.#uniformEpoch += 1
		this.#uniformBindGroups.clear()
		return this.#uniformBuffer
	}

	#encodePass(
		compute: GPUComputePassEncoder,
		buffers: readonly [GPUBuffer, GPUBuffer, GPUBuffer],
		pass: VisionPassDispatch,
		pipeline: GPUComputePipeline,
		pipelineKey: string,
		uniform: GPUBuffer,
		uniformOffset: number,
		uniformSize: number,
	): void {
		compute.setPipeline(pipeline)
		const storageKey = `${pipelineKey}|${pass.bindings
			.map((binding) => `${binding.buffer}:${binding.offset}:${binding.size}`)
			.join(',')}`
		const cachedStorage = this.#storageBindGroups.get(storageKey)
		const storageGroup =
			cachedStorage ??
			this.#device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: pass.bindings.map((binding, index) => {
					const buffer = buffers[binding.buffer]
					if (buffer === undefined) {
						throw new InferError(
							`A ${pass.program} vision pass binds device buffer ${binding.buffer}; only 3 exist.`,
							{ code: 'ARGUMENT', context: { program: pass.program, buffer: binding.buffer } },
						)
					}
					return {
						binding: index,
						resource: { buffer, offset: binding.offset, size: binding.size },
					}
				}),
			})
		if (cachedStorage === undefined) {
			this.#storageBindGroups.set(storageKey, storageGroup)
		}
		compute.setBindGroup(0, storageGroup)

		const uniformKey = `${pipelineKey}|${this.#uniformEpoch}|${uniformOffset}:${uniformSize}`
		const cachedUniform = this.#uniformBindGroups.get(uniformKey)
		const uniformGroup =
			cachedUniform ??
			this.#device.createBindGroup({
				layout: pipeline.getBindGroupLayout(1),
				entries: [
					{
						binding: 0,
						resource: { buffer: uniform, offset: uniformOffset, size: uniformSize },
					},
				],
			})
		if (cachedUniform === undefined) {
			this.#uniformBindGroups.set(uniformKey, uniformGroup)
		}
		compute.setBindGroup(1, uniformGroup)
		const [x, y, z] = pass.groups
		compute.dispatchWorkgroups(x, y, z)
	}

	async #encode(
		prior: ReadonlyArray<Promise<unknown>>,
		image: ImageTensor,
		signal: AbortSignal | undefined,
	): Promise<ImageEmbedding> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const projector = this.#projector
		const limit = this.#limit
		const { dimension, heads, patch, merge, projection } = projector
		const columns = image.grid.width / patch
		const rows = image.grid.height / patch
		const count = columns * rows
		const tokens = count / (merge * merge)
		const head = dimension / heads
		const plan = planVisionPasses({
			projector,
			weights: this.#weights,
			limit,
			columns,
			rows,
			limits: this.#limits,
		})
		const allPasses: readonly VisionPassDispatch[] = [
			...plan.stem,
			...plan.blocks.flat(),
			...plan.head,
		]
		const compiled = await Promise.all(
			allPasses.map(async (pass) => {
				const [source, entry] = resolveVisionShader(pass, this.#features)
				const pipeline = await this.#pipeline(pass)
				return [pass, pipeline, `${entry}\n${source}`] as const
			}),
		)
		this.#check(signal)

		writePatchRows(this.#patchScratch, 0, image, projector)
		const patchFloats = count * 3 * patch * patch
		const positions = computePatchPositions(this.#positionTable, 0, projector, columns, rows)
		const angles = computePatchAngles(head, columns, rows, merge)

		const device = this.#device
		device.pushErrorScope('validation')
		try {
			device.queue.writeBuffer(this.#stateBuffer, 0, this.#patchScratch.subarray(0, patchFloats))
			device.queue.writeBuffer(this.#stateBuffer, 4 * this.#layout.attended, positions)
			device.queue.writeBuffer(this.#anglesBuffer, 0, angles)

			const uniformSpecs = allPasses.map((pass) => ({
				program: 'add' as const,
				bindings: pass.bindings,
				groups: pass.groups,
				parameters: pass.parameters,
			}))
			const [uniformValues, stride] = buildPassUniforms(
				uniformSpecs,
				device.limits.minUniformBufferOffsetAlignment,
			)
			const uniform =
				uniformValues.byteLength > 0
					? this.#ensureUniformCapacity(uniformValues.byteLength)
					: this.#uniformBuffer
			if (uniformValues.byteLength > 0) {
				device.queue.writeBuffer(uniform, 0, uniformValues)
			}

			const buffers = [this.#stateBuffer, this.#weightsBuffer, this.#anglesBuffer] as const
			const stemCount = plan.stem.length
			const blockSizes = plan.blocks.map((block) => block.length)
			const blockChunks = Math.max(1, Math.ceil(blockSizes.length / 6))
			const batchLimits: number[] = []
			for (let chunk = 0; chunk < blockChunks; chunk += 1) {
				const endBlock = Math.min(blockSizes.length, (chunk + 1) * 6)
				batchLimits.push(
					stemCount + blockSizes.slice(0, endBlock).reduce((sum, len) => sum + len, 0),
				)
			}
			if (batchLimits.length === 0) batchLimits.push(stemCount)
			for (let chunk = 0; chunk < batchLimits.length; chunk += 1) {
				if (chunk > 0) {
					await yieldTurn()
					this.#check(signal)
				}
				const startIndex = chunk === 0 ? 0 : (batchLimits[chunk - 1] ?? stemCount)
				const endIndex = batchLimits[chunk] ?? stemCount
				const isFinalChunk = chunk === batchLimits.length - 1
				const stopIndex = isFinalChunk ? compiled.length : endIndex
				const encoder = device.createCommandEncoder()
				const compute = encoder.beginComputePass()
				for (let index = startIndex; index < stopIndex; index += 1) {
					const entry = compiled[index]
					if (entry === undefined) continue
					const [pass, pipeline, pipelineKey] = entry
					this.#encodePass(
						compute,
						buffers,
						pass,
						pipeline,
						pipelineKey,
						uniform,
						index * stride,
						stride,
					)
				}
				compute.end()
				if (isFinalChunk) {
					encoder.copyBufferToBuffer(
						this.#stateBuffer,
						4 * this.#layout.output,
						this.#stagingBuffer,
						0,
						4 * tokens * projection,
					)
				}
				device.queue.submit([encoder.finish()])
			}
			await this.#stagingBuffer.mapAsync(PASS_USAGE.map)
			const outputFloats = tokens * projection
			const values = new Float32Array(outputFloats)
			try {
				values.set(new Float32Array(this.#stagingBuffer.getMappedRange(0, 4 * outputFloats)))
			} finally {
				this.#stagingBuffer.unmap()
			}
			const gpuError = await device.popErrorScope()
			if (gpuError !== null) {
				throw new InferError(`WebGPU vision encoder failed: ${gpuError.message}`, {
					code: 'DEVICE',
					cause: gpuError,
				})
			}
			return {
				grid: image.grid,
				values,
				digest: await digestBytes(new Uint8Array(values.buffer)),
			}
		} catch (cause) {
			await device.popErrorScope().catch(() => undefined)
			throw cause
		}
	}
}
