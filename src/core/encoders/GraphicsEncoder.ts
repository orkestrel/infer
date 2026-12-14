import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	WGSLBatchInterface,
	WGSLFieldMap,
	WGSLSessionInterface,
	WGSLSlotMap,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import type {
	DeviceLimits,
	Digest,
	EncoderInterface,
	GraphicsEncoderOptions,
	ImageEmbedding,
	ImageTensor,
	Projector,
	ProjectorLayout,
	VisionContext,
	VisionLayout,
	VisionPassDispatch,
	VisionProgram,
	WeightFormat,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isFloat32Array,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createWGSLSession } from '@orkestrel/wgsl'
import { SHA256_PATTERN, VISION_PROGRAMS } from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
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
	planVisionPasses,
	readDeviceLimits,
	readShaderFeatures,
	resolveVisionProgram,
	wrapWGSLError,
	writePatchRows,
	yieldTurn,
} from '../helpers.js'

/**
 * Encodes prepared images into embedding rows on a WebGPU device using GPU-native `layernorm`,
 * `bias`, `gelu`, `attend`, `rotate`, `add`, and tiled `multiply` passes, run as `@orkestrel/wgsl`
 * statements on one session that keeps its pipelines, bind groups, uniform slab, and staging
 * buffers across steady-state `encode` calls.
 *
 * @remarks
 * Where `options.owned` is `true`, `destroy()` releases the encoder's session and buffers and
 * destroys the device. Otherwise (`owned: false`, default) the encoder leaves the device open.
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
	readonly #owned: boolean
	readonly #session: WGSLSessionInterface
	readonly #projector: Projector
	readonly #strict: boolean
	readonly #limit: number
	readonly #weights: ProjectorLayout
	readonly #digest: Digest
	readonly #layout: VisionLayout
	readonly #limits: DeviceLimits
	readonly #stateBuffer: GPUBuffer
	readonly #weightBuffers: readonly GPUBuffer[]
	readonly #anglesBuffer: GPUBuffer
	readonly #positionTable: Float32Array
	readonly #patchScratch: Float32Array
	readonly #encodes = new Set<Promise<ImageEmbedding>>()
	readonly #prepCache = new Map<
		string,
		{
			readonly passes: readonly VisionPassDispatch[]
			readonly ends: readonly number[]
			readonly positions: Float32Array<ArrayBuffer>
			readonly angles: Float32Array<ArrayBuffer>
		}
	>()
	#statements:
		| Promise<Map<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>>
		| undefined
	#lastAnglesKey: string | undefined
	#destroyed = false

	/**
	 * Creates a WebGPU vision encoder over an active `GPUDevice`, opens its `@orkestrel/wgsl` session,
	 * and either adopts preloaded GPU weight buffers (`options.buffers` with `options.position`) or
	 * uploads immutable projector weights from `options.context.memory` once.
	 *
	 * @param device - The WebGPU device
	 * @param options - Vision context, projector weight layout, SHA-256 digest, optional preloaded weight buffers and position table, ownership, and shader flags
	 */
	constructor(device: GPUDevice, options: GraphicsEncoderOptions) {
		const resolved = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is VisionContext =>
						isObject(value) && 'memory' in value && 'projector' in value && 'limit' in value,
				),
				weights: requiredOption(
					(value): value is ProjectorLayout =>
						isObject(value) &&
						'patch' in value &&
						'blocks' in value &&
						'hidden' in value &&
						'output' in value,
				),
				digest: requiredOption(isString),
				buffers: optionalOption((value): value is readonly GPUBuffer[] => isArray(value)),
				position: optionalOption(isFloat32Array),
				features: optionalOption(isRecord),
				languages: optionalOption(
					(value): value is NonNullable<GraphicsEncoderOptions['languages']> =>
						isArray(value) || isObject(value),
				),
				owned: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<GraphicsEncoderOptions>,
			{
				door: 'GraphicsEncoder',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'GraphicsEncoder')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					const preloaded = candidate.buffers !== undefined || candidate.position !== undefined
					if (preloaded && (candidate.buffers === undefined || candidate.position === undefined)) {
						throw new InferError(
							'A vision encoder requires both preloaded weight buffers and position table together.',
							{ code: 'ARGUMENT' },
						)
					}
					checkVisionContext(candidate.context, !preloaded)
					if (!SHA256_PATTERN.test(candidate.digest)) {
						throw new InferError(
							`A vision encoder requires a 64-character lowercase SHA-256 digest; received ${JSON.stringify(candidate.digest)}.`,
							{ code: 'ARGUMENT', context: { digest: candidate.digest } },
						)
					}
					if (!preloaded && candidate.context.memory.buffer.byteLength < candidate.weights.length) {
						throw new InferError(
							`A vision encoder refuses its weights: memory holds ${candidate.context.memory.buffer.byteLength} bytes, fewer than ${candidate.weights.length}.`,
							{
								code: 'ARGUMENT',
								context: {
									bytes: candidate.context.memory.buffer.byteLength,
									needed: candidate.weights.length,
								},
							},
						)
					}
				},
			},
		)
		const { context, weights, digest, buffers, position, features, owned } = resolved
		const languages =
			resolved.languages ??
			(typeof navigator === 'object' && navigator !== null
				? navigator.gpu?.wgslLanguageFeatures
				: undefined)
		this.#device = device
		this.#owned = owned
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
		const stateBytes = representative.buffers[0] ?? 0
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
		const gridSide = projector.size / projector.patch
		const expectedPositionLength = gridSide * gridSide * projector.dimension
		if (buffers !== undefined && position !== undefined) {
			if (buffers.length !== representative.banks.length) {
				throw new InferError(
					`A vision encoder expected ${representative.banks.length} weight bank buffers; received ${buffers.length}.`,
					{
						code: 'ARGUMENT',
						context: { expected: representative.banks.length, received: buffers.length },
					},
				)
			}
			if (position.length !== expectedPositionLength) {
				throw new InferError(
					`A vision encoder expected ${expectedPositionLength} position values; received ${position.length}.`,
					{
						code: 'ARGUMENT',
						context: { expected: expectedPositionLength, received: position.length },
					},
				)
			}
		}
		const shader = readShaderFeatures(device, context.strict, features)
		const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
		const uniformSize =
			this.#limits.buffer < 65_536
				? this.#limits.buffer - (this.#limits.buffer % uniformAlignment)
				: undefined
		this.#session = createWGSLSession(device, {
			extensions: { f16: shader.f16, subgroups: shader.subgroups },
			...(languages === undefined ? {} : { languages }),
			...(uniformSize === undefined ? {} : { uniform: { size: uniformSize } }),
		})
		this.#stateBuffer = createPassBuffer(device, stateBytes)
		this.#anglesBuffer = createPassBuffer(device, maxAnglesBytes)
		if (buffers !== undefined && position !== undefined) {
			this.#weightBuffers = [...buffers]
			this.#positionTable = position.slice()
		} else {
			const chunkLimit = 64 * 1024 * 1024
			const rawMemory = new Uint8Array(context.memory.buffer)
			this.#weightBuffers = representative.banks.map((bank) => {
				const size = alignOffset(bank.end - bank.start, 4)
				const gpuBuffer = createPassBuffer(device, size)
				for (let cursor = bank.start; cursor < bank.end; cursor += chunkLimit) {
					const end = Math.min(bank.end, cursor + chunkLimit)
					const span = end - cursor
					if (span % 4 === 0) {
						device.queue.writeBuffer(gpuBuffer, cursor - bank.start, rawMemory, cursor, span)
					} else {
						const aligned = alignOffset(span, 4)
						const tail = new Uint8Array(aligned)
						tail.set(rawMemory.subarray(cursor, end))
						device.queue.writeBuffer(gpuBuffer, cursor - bank.start, tail)
					}
				}
				return gpuBuffer
			})
			this.#positionTable = new Float32Array(
				context.memory.buffer,
				weights.position,
				expectedPositionLength,
			).slice()
		}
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
	 * Prepares the `VISION_PROGRAMS` members this projector's weight formats need as statements on
	 * this encoder's session, so steady-state `encode` calls create no pipeline; any other program
	 * is prepared on first use.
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
	 * device when the encoder owns it.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#encodes))
		this.#prepCache.clear()
		this.#lastAnglesKey = undefined
		await this.#session.destroy()
		this.#stateBuffer.destroy()
		for (const buffer of this.#weightBuffers) buffer.destroy()
		this.#anglesBuffer.destroy()
		if (this.#owned) this.#device.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The encoder')
		checkSignal(signal, 'The encode')
	}

	// Latches one preparation of required programs, so a repeated call awaits the same statements.
	#prepare(): Promise<Map<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>> {
		this.#statements ??= this.#compile()
		return this.#statements
	}

	async #compile(): Promise<Map<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>> {
		const session = this.#session
		const formats = new Set<WeightFormat>([
			...this.#weights.patch.map((matrix) => matrix.format),
			...this.#weights.blocks.flatMap((block) => [
				block.projection.matrix.format,
				block.output.matrix.format,
				block.up.matrix.format,
				block.down.matrix.format,
			]),
			this.#weights.hidden.matrix.format,
			this.#weights.output.matrix.format,
		])
		const f32Programs: readonly VisionProgram[] = ['decode', 'tile32', 'tile']
		const bf16Programs: readonly VisionProgram[] = ['decodeBF16', 'tile32BF16', 'tileBF16']
		const needed: readonly VisionProgram[] = [
			'layernorm',
			'bias',
			'gelu',
			'attend',
			'add',
			'rotate',
			...(formats.has('F32') ? f32Programs : []),
			...(formats.has('BF16') ? bf16Programs : []),
		]
		try {
			const prepared = await Promise.all(
				needed.map(
					async (
						name,
					): Promise<
						readonly [VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>]
					> => [name, await session.prepare(VISION_PROGRAMS[name])],
				),
			)
			return new Map(prepared)
		} catch (cause) {
			throw wrapWGSLError(cause)
		}
	}

	// Records one chunk of vision passes on the open batch.
	#encodePasses(
		batch: WGSLBatchInterface,
		statements: ReadonlyMap<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>,
		passes: readonly VisionPassDispatch[],
	): void {
		const buffers = [this.#stateBuffer, ...this.#weightBuffers, this.#anglesBuffer]
		for (const pass of passes) {
			const name = resolveVisionProgram(pass)
			const statement = statements.get(name)
			if (statement === undefined) {
				throw new InferError(`A vision ${name} pass holds no prepared statement.`, {
					code: 'ARGUMENT',
					context: { program: name },
				})
			}
			const { program } = statement
			batch.encode(
				statement.bind(buildVisionBuffers(program, pass, buffers)),
				buildVisionValues(program.uniform.struct, pass.parameters),
				pass.groups,
			)
		}
	}

	// Returns cached pass schedule, position table, and rotary angles for a `(columns, rows)` grid.
	#prepareGrid(
		key: string,
		columns: number,
		rows: number,
	): {
		readonly passes: readonly VisionPassDispatch[]
		readonly ends: readonly number[]
		readonly positions: Float32Array<ArrayBuffer>
		readonly angles: Float32Array<ArrayBuffer>
	} {
		const cached = this.#prepCache.get(key)
		if (cached !== undefined) return cached
		const projector = this.#projector
		const { dimension, heads, merge } = projector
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
		// Each flush holds up to 6 blocks, the stem before the first and the head after the last.
		const sizes = plan.blocks.map((block) => block.length)
		const chunks = Math.max(1, Math.ceil(sizes.length / 6))
		const ends = Array.from({ length: chunks }, (_, chunk) =>
			chunk === chunks - 1
				? passes.length
				: plan.stem.length + sizes.slice(0, (chunk + 1) * 6).reduce((sum, size) => sum + size, 0),
		)
		const built = {
			passes,
			ends,
			positions: computePatchPositions(this.#positionTable, 0, projector, columns, rows),
			angles: computePatchAngles(dimension / heads, columns, rows, merge),
		}
		if (this.#prepCache.size >= 16) {
			const oldest = this.#prepCache.keys().next().value
			if (oldest !== undefined) this.#prepCache.delete(oldest)
		}
		this.#prepCache.set(key, built)
		return built
	}

	async #encode(
		prior: ReadonlyArray<Promise<unknown>>,
		image: ImageTensor,
		signal: AbortSignal | undefined,
	): Promise<ImageEmbedding> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const projector = this.#projector
		const { patch, merge, projection } = projector
		const columns = image.grid.width / patch
		const rows = image.grid.height / patch
		const count = columns * rows
		const tokens = count / (merge * merge)
		const statements = await this.#prepare()
		this.#check(signal)

		const key = `${columns}x${rows}`
		const prep = this.#prepareGrid(key, columns, rows)
		const missing = Array.from(
			new Set(prep.passes.map((pass) => resolveVisionProgram(pass))),
		).filter((name) => !statements.has(name))
		if (missing.length > 0) {
			try {
				await Promise.all(
					missing.map(async (name) => {
						statements.set(name, await this.#session.prepare(VISION_PROGRAMS[name]))
					}),
				)
			} catch (cause) {
				throw wrapWGSLError(cause)
			}
			this.#check(signal)
		}

		writePatchRows(this.#patchScratch, 0, image, projector)

		const { passes, ends, positions, angles } = prep
		const writeAngles = this.#lastAnglesKey !== key
		const batch = this.#session.batch()
		try {
			batch.write(
				{ buffer: this.#stateBuffer, offset: 4 * this.#layout.patches },
				this.#patchScratch.subarray(0, count * 3 * patch * patch),
			)
			batch.write({ buffer: this.#stateBuffer, offset: 4 * this.#layout.attended }, positions)
			if (writeAngles) batch.write({ buffer: this.#anglesBuffer }, angles)
			for (const [chunk, end] of ends.entries()) {
				if (chunk > 0) {
					batch.flush()
					await yieldTurn()
					this.#check(signal)
				}
				this.#encodePasses(batch, statements, passes.slice(ends[chunk - 1] ?? 0, end))
			}
			const output = batch.read(this.#stateBuffer, 4 * this.#layout.output, 4 * tokens * projection)
			const [, bytes] = await Promise.all([batch.execute(signal), output])
			this.#lastAnglesKey = key
			const values = new Float32Array(bytes)
			return {
				grid: image.grid,
				values,
				digest: await digestBytes(new Uint8Array(values.buffer)),
			}
		} catch (cause) {
			this.#lastAnglesKey = undefined
			if (!batch.submitted) batch.abort()
			throw wrapWGSLError(cause)
		}
	}
}
