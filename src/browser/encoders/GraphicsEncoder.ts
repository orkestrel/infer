import type { WGSLSessionInterface } from '@orkestrel/wgsl'
import type {
	Digest,
	EncoderInterface,
	ImageEmbedding,
	ImageTensor,
	Projector,
	ProjectorLayout,
	VisionLayout,
	VisionPassDispatch,
} from '@src/core'
import type { GraphicsEncoderOptions, VisionStatementMap } from '../types.js'
import { createWGSLSession } from '@orkestrel/wgsl'
import {
	buildVisionBuffers,
	buildVisionValues,
	checkDestroyed,
	checkEncoderImage,
	checkSignal,
	checkVisionContext,
	computePatchAngles,
	computePatchPositions,
	computeVisionLayout,
	createPassBuffer,
	digestBytes,
	InferError,
	planVisionPasses,
	readDeviceLimits,
	readShaderFeatures,
	resolveVisionProgram,
	SHA256_PATTERN,
	VISION_PROGRAMS,
	wrapWGSLError,
	writePatchRows,
	yieldTurn,
} from '@src/core'

/**
 * Encodes prepared images into embedding rows on a WebGPU device using GPU-native `layernorm`,
 * `bias`, `gelu`, `attend`, `rotate`, `add`, and tiled `multiply` passes, run as `@orkestrel/wgsl`
 * statements on one session that keeps its pipelines, bind groups, uniform slab, and staging
 * buffers across steady-state `encode` calls.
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
	readonly #session: WGSLSessionInterface
	readonly #projector: Projector
	readonly #strict: boolean
	readonly #limit: number
	readonly #weights: ProjectorLayout
	readonly #digest: Digest
	readonly #layout: VisionLayout
	readonly #limits: ReturnType<typeof readDeviceLimits>
	readonly #stateBuffer: GPUBuffer
	readonly #weightsBuffer: GPUBuffer
	readonly #anglesBuffer: GPUBuffer
	readonly #positionTable: Float32Array
	readonly #patchScratch: Float32Array
	readonly #encodes = new Set<Promise<ImageEmbedding>>()
	#statements: Promise<VisionStatementMap> | undefined
	#destroyed = false

	/**
	 * Creates a WebGPU vision encoder over an active `GPUDevice`, opens its `@orkestrel/wgsl` session,
	 * and uploads immutable base weights from `options.context.memory` once.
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
		const shader = readShaderFeatures(device, context.strict, features)
		this.#session = createWGSLSession(device, {
			extensions: { f16: shader.f16, subgroups: shader.subgroups },
		})
		this.#stateBuffer = createPassBuffer(device, stateBytes)
		this.#weightsBuffer = createPassBuffer(device, weightBytes)
		this.#anglesBuffer = createPassBuffer(device, maxAnglesBytes)
		device.queue.writeBuffer(
			this.#weightsBuffer,
			0,
			new Uint8Array(context.memory.buffer, this.#layout.weights, weightBytes),
		)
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
	 * Prepares every `VISION_PROGRAMS` member as a statement on this encoder's session, so
	 * steady-state `encode` calls create no pipeline.
	 */
	async warmup(): Promise<void> {
		await this.#prepare()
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

	/**
	 * Waits for active encodes, destroys the session and every GPU buffer, and destroys the WebGPU
	 * device.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#encodes))
		await this.#session.destroy()
		this.#stateBuffer.destroy()
		this.#weightsBuffer.destroy()
		this.#anglesBuffer.destroy()
		this.#device.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The encoder')
		checkSignal(signal, 'The encode')
	}

	// Latches one preparation of every program, so a repeated call awaits the same statements.
	#prepare(): Promise<VisionStatementMap> {
		this.#statements ??= this.#compile()
		return this.#statements
	}

	async #compile(): Promise<VisionStatementMap> {
		const session = this.#session
		try {
			const [layernorm, bias, gelu, attend, add, rotate, decode, tile32, tile] = await Promise.all([
				session.prepare(VISION_PROGRAMS.layernorm),
				session.prepare(VISION_PROGRAMS.bias),
				session.prepare(VISION_PROGRAMS.gelu),
				session.prepare(VISION_PROGRAMS.attend),
				session.prepare(VISION_PROGRAMS.add),
				session.prepare(VISION_PROGRAMS.rotate),
				session.prepare(VISION_PROGRAMS.decode),
				session.prepare(VISION_PROGRAMS.tile32),
				session.prepare(VISION_PROGRAMS.tile),
			])
			return { layernorm, bias, gelu, attend, add, rotate, decode, tile32, tile }
		} catch (cause) {
			throw wrapWGSLError(cause)
		}
	}

	// Records one batch of passes and submits it, aborting the batch when a pass refuses.
	#submit(statements: VisionStatementMap, passes: readonly VisionPassDispatch[]): void {
		const buffers = [this.#stateBuffer, this.#weightsBuffer, this.#anglesBuffer]
		const batch = this.#session.batch()
		try {
			for (const pass of passes) {
				const statement = statements[resolveVisionProgram(pass)]
				const { program } = statement
				batch.encode(
					statement.bind(buildVisionBuffers(program, pass, buffers)),
					buildVisionValues(program.uniform.struct, pass.parameters),
					pass.groups,
				)
			}
			batch.submit()
		} catch (cause) {
			batch.abort()
			throw cause
		}
	}

	// Reads the output rows in a batch of their own, resolving once the device has run every batch.
	async #read(size: number, signal: AbortSignal | undefined): Promise<ArrayBuffer> {
		const batch = this.#session.batch()
		try {
			const output = batch.read(this.#stateBuffer, 4 * this.#layout.output, size)
			const [, bytes] = await Promise.all([batch.execute(signal), output])
			return bytes
		} catch (cause) {
			batch.abort()
			throw cause
		}
	}

	async #encode(
		prior: ReadonlyArray<Promise<unknown>>,
		image: ImageTensor,
		signal: AbortSignal | undefined,
	): Promise<ImageEmbedding> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const projector = this.#projector
		const { dimension, heads, patch, merge, projection } = projector
		const columns = image.grid.width / patch
		const rows = image.grid.height / patch
		const count = columns * rows
		const tokens = count / (merge * merge)
		const plan = planVisionPasses({
			projector,
			weights: this.#weights,
			limit: this.#limit,
			columns,
			rows,
			limits: this.#limits,
		})
		const passes: readonly VisionPassDispatch[] = [
			...plan.stem,
			...plan.blocks.flat(),
			...plan.head,
		]
		const statements = await this.#prepare()
		this.#check(signal)

		writePatchRows(this.#patchScratch, 0, image, projector)
		const positions = computePatchPositions(this.#positionTable, 0, projector, columns, rows)
		const angles = computePatchAngles(dimension / heads, columns, rows, merge)
		const queue = this.#device.queue
		queue.writeBuffer(
			this.#stateBuffer,
			0,
			this.#patchScratch.subarray(0, count * 3 * patch * patch),
		)
		queue.writeBuffer(this.#stateBuffer, 4 * this.#layout.attended, positions)
		queue.writeBuffer(this.#anglesBuffer, 0, angles)

		// Each submission holds up to 6 blocks, the stem before the first and the head after the last.
		const sizes = plan.blocks.map((block) => block.length)
		const chunks = Math.max(1, Math.ceil(sizes.length / 6))
		const ends = Array.from({ length: chunks }, (_, chunk) =>
			chunk === chunks - 1
				? passes.length
				: plan.stem.length + sizes.slice(0, (chunk + 1) * 6).reduce((sum, size) => sum + size, 0),
		)
		try {
			for (const [chunk, end] of ends.entries()) {
				if (chunk > 0) {
					await yieldTurn()
					this.#check(signal)
				}
				this.#submit(statements, passes.slice(ends[chunk - 1] ?? 0, end))
			}
			const values = new Float32Array(await this.#read(4 * tokens * projection, signal))
			return {
				grid: image.grid,
				values,
				digest: await digestBytes(new Uint8Array(values.buffer)),
			}
		} catch (cause) {
			throw wrapWGSLError(cause)
		}
	}
}
