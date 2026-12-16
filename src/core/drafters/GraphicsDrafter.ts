import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	WGSLBatchInterface,
	WGSLFieldMap,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSlotMap,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import type {
	DeviceLimits,
	Digest,
	DrafterInterface,
	DrafterLayout,
	DraftProposal,
	ExecutorContext,
	GraphicsDrafterOptions,
	PassBinding,
	PassDispatch,
	PassPlan,
	PassPlanInput,
	PassStateLayout,
	SamplerInterface,
	ShaderFeatures,
	SharedEmbedding,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createWGSLSession, isWGSLError } from '@orkestrel/wgsl'
import {
	FORWARD_CHUNK,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	GGUF_BLOCKS,
	PASS_WORKGROUP,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
	buildAttentionPasses,
	buildCopyPass,
	buildEmbedPasses,
	buildFeedPasses,
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassBuffers,
	buildPassValues,
	buildPassWeights,
	buildSelectPasses,
	checkCount,
	checkDestroyed,
	checkSignal,
	computeDrafterPrefix,
	computeMemoryLayout,
	computePassGroups,
	computePassStateLayout,
	computeRotaryImage,
	computeRowPasses,
	computeTensorBytes,
	createPassBuffer,
	fusePasses,
	matchesBlocks,
	matchesOutOfVocabulary,
	planPasses,
	readDeviceLimits,
	readShaderFeatures,
	repackQ8_0Run,
	resolvePassProgram,
	wrapWGSLError,
	yieldTurn,
} from '../helpers.js'

/**
 * Proposes the next tokens of a Qwen3.5 backbone's generation on a WebGPU device with the draft
 * block of a draft file, unrolling all `count` greedy draft steps in one `@orkestrel/wgsl` batch
 * with an `8 * count` byte readback.
 *
 * @remarks
 * Buffer 0 holds the activation and scratch rows; buffers `1..banks.length` hold immutable repacked
 * base weight banks (including the `Q8_0`-repacked joining matrix when quantized) and any inline
 * rotary table (with an overflow bank when spilled); the draft block's cache buffers follow; and
 * the trailing unroll buffer holds the persistent `8 * count` byte greedy proposal buffer, while
 * any external shared embedding buffer binds dynamically. `propose` runs Step 0 over the missing
 * prefix rows (`tokens.slice(past)`) and Steps `1 .. count - 1` (each 1 row at
 * `tokens.length + step - 1`) in one batch, one `submit()`, and one readback; `draft` runs each
 * step's forward and reads back its own state and vocabulary logits for coupled sampling through
 * `sampler.distribute` and `sampler.draw`.
 *
 * @example
 * ```ts
 * const drafter = new GraphicsDrafter(device, { context, weights, digest, base, count: 2 })
 * const proposals = await drafter.propose(tokens, states)
 * proposals.length // 2
 * await drafter.destroy()
 * ```
 */
export class GraphicsDrafter implements DrafterInterface {
	readonly #device: GPUDevice
	readonly #ownsDevice: boolean
	readonly #context: ExecutorContext
	readonly #weights: DrafterLayout
	readonly #digest: Digest
	readonly #base: Digest
	readonly #count: number
	readonly #limits: DeviceLimits
	readonly #features: ShaderFeatures
	readonly #stateLayout: PassStateLayout
	readonly #memoryBase: number
	readonly #plan: PassPlan
	readonly #stateBuffer: GPUBuffer
	readonly #buffers: readonly GPUBuffer[]
	readonly #shared: SharedEmbedding | undefined
	readonly #embeddingBuffer: GPUBuffer | undefined
	readonly #embeddingOffset: number
	readonly #ownsEmbeddingBuffer: boolean
	readonly #unrollBuffer: GPUBuffer
	readonly #session: WGSLSessionInterface
	readonly #statements = new Map<
		string,
		Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
	>()
	readonly #forwards = new Set<Promise<unknown>>()
	#cached: readonly number[] = []
	#states: readonly Float32Array[] = []
	#given: readonly Float32Array[] = []
	#destroyed = false
	#ending: Promise<void> | undefined

	/**
	 * Creates a WebGPU drafter over a device, uploads its repacked draft block weights and rotary
	 * table, and opens a `@orkestrel/wgsl` session sized for unrolling `count` draft steps in one
	 * batch.
	 *
	 * @remarks
	 * Throws with the `ARGUMENT` code when `count` is no positive integer or when
	 * `context.memory` holds fewer bytes than `weights.length`; throws with the `DEVICE` code
	 * when the buffers exceed the device's limits.
	 *
	 * @param device - The WebGPU device the drafter runs on
	 * @param options - Context holding draft weights, layout, file digests, candidate count, ownership, and
	 * optional shader overrides
	 */
	constructor(device: GPUDevice, options: GraphicsDrafterOptions) {
		const resolved = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is ExecutorContext =>
						isObject(value) &&
						'memory' in value &&
						'strict' in value &&
						'architecture' in value &&
						'limit' in value,
				),
				weights: requiredOption(
					(value): value is DrafterLayout =>
						isObject(value) &&
						'embedding' in value &&
						'blocks' in value &&
						'norm' in value &&
						'length' in value &&
						'token' in value &&
						'state' in value &&
						'projection' in value,
				),
				digest: requiredOption(isString),
				base: requiredOption(isString),
				count: requiredOption(isNumber),
				features: optionalOption(isRecord),
				languages: optionalOption(
					(value): value is NonNullable<GraphicsDrafterOptions['languages']> =>
						isArray(value) || isObject(value),
				),
				owned: defaultOption(isBoolean, false),
				embedding: optionalOption(
					(value): value is SharedEmbedding =>
						isObject(value) &&
						'embedding' in value &&
						'check' in value &&
						isObject(value.embedding) &&
						isFunction(value.check),
				),
			} satisfies OptionFieldsFor<GraphicsDrafterOptions>,
			{
				door: 'GraphicsDrafter',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'GraphicsDrafter')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkCount(candidate.count, 'A drafter', 'count')
					const memoryBytes = candidate.context.memory.buffer.byteLength
					if (memoryBytes < candidate.weights.length) {
						throw new InferError(
							`A drafter refuses its weights: the memory holds ${memoryBytes} bytes, fewer than the ${candidate.weights.length} its layout places.`,
							{
								code: 'ARGUMENT',
								context: { bytes: memoryBytes, needed: candidate.weights.length },
							},
						)
					}
					if (candidate.embedding === undefined && candidate.weights.embedding.rows === 0) {
						throw new InferError(
							'A graphics drafter layout that omits token_embd.weight requires a shared embedding handle.',
							{ code: 'ARGUMENT', context: { field: 'embedding' } },
						)
					}
					if (candidate.embedding !== undefined) {
						const shared = candidate.embedding
						const borrowsGraphics = shared.graphics?.device === device
						if (!borrowsGraphics && shared.context === undefined) {
							throw new InferError(
								'A graphics drafter shared embedding handle requires a matching WebGPU device buffer or CPU memory context.',
								{ code: 'ARGUMENT', context: { field: 'embedding' } },
							)
						}
						const { dimension, vocabulary } = candidate.context.architecture
						if (shared.embedding.rows !== vocabulary) {
							throw new InferError(
								`A graphics drafter shared embedding holds ${shared.embedding.rows} rows, not the vocabulary size ${vocabulary}.`,
								{
									code: 'ARGUMENT',
									context: { field: 'embedding', rows: shared.embedding.rows, vocabulary },
								},
							)
						}
						if (
							!(shared.embedding.format in GGUF_BLOCKS) ||
							!matchesBlocks([dimension, shared.embedding.rows], shared.embedding.format)
						) {
							throw new InferError(
								`A graphics drafter shared embedding format ${shared.embedding.format} does not fit dimension ${dimension}.`,
								{
									code: 'ARGUMENT',
									context: { field: 'embedding', format: shared.embedding.format, dimension },
								},
							)
						}
						const embeddingBytes = computeTensorBytes({
							name: 'token_embd.weight',
							dimensions: [dimension, shared.embedding.rows],
							format: shared.embedding.format,
							offset: shared.embedding.offset,
						})
						if (borrowsGraphics && shared.graphics !== undefined) {
							const graphicsBytes = shared.graphics.buffer.size
							if (
								!Number.isSafeInteger(shared.graphics.offset) ||
								shared.graphics.offset < 0 ||
								shared.graphics.offset + embeddingBytes > graphicsBytes
							) {
								throw new InferError(
									`A graphics drafter shared embedding buffer slice (${shared.graphics.offset} + ${embeddingBytes} bytes) exceeds its buffer of ${graphicsBytes} bytes.`,
									{
										code: 'ARGUMENT',
										context: {
											field: 'embedding',
											offset: shared.graphics.offset,
											needed: embeddingBytes,
											bytes: graphicsBytes,
										},
									},
								)
							}
						} else if (shared.context !== undefined) {
							const sharedBytes = shared.context.memory.buffer.byteLength
							if (
								!Number.isSafeInteger(shared.embedding.offset) ||
								shared.embedding.offset < 0 ||
								shared.embedding.offset + embeddingBytes > sharedBytes
							) {
								throw new InferError(
									`A graphics drafter shared embedding slice (${shared.embedding.offset} + ${embeddingBytes} bytes) exceeds its memory of ${sharedBytes} bytes.`,
									{
										code: 'ARGUMENT',
										context: {
											field: 'embedding',
											offset: shared.embedding.offset,
											needed: embeddingBytes,
											bytes: sharedBytes,
										},
									},
								)
							}
						}
					}
				},
			},
		)
		const { context, weights, digest, base, count, features, languages, owned, embedding } =
			resolved
		this.#device = device
		this.#ownsDevice = owned
		this.#context = context
		this.#weights = weights
		this.#digest = digest
		this.#base = base
		this.#count = count
		this.#shared = embedding
		this.#limits = readDeviceLimits(device.limits)
		this.#features = readShaderFeatures(device, context.strict, features)
		this.#stateLayout = computePassStateLayout(context.architecture, context.limit)
		this.#memoryBase = computeMemoryLayout(context.architecture, context.limit).weights
		const planInput: PassPlanInput = {
			architecture: context.architecture,
			weights,
			limit: context.limit,
			limits: this.#limits,
			count: 1,
			past: 0,
			depth: 1,
		}
		const plan = planPasses(planInput)
		if (plan.banks.length > 1) {
			throw new InferError(
				`A graphics drafter supports a single weight bank; ${plan.banks.length} banks exceed this limit.`,
				{ code: 'DEVICE', context: { banks: plan.banks.length } },
			)
		}
		const rotarySpill = plan.rotary !== undefined && plan.rotary.buffer > plan.banks.length
		const weightBufferCount = plan.banks.length + (rotarySpill ? 1 : 0)
		const [stateBytes = 0, storedBytes = 0] = plan.buffers
		this.#plan = plan
		const unrollBytes = alignOffset(Math.max(16, 8 * count), 16)
		if (unrollBytes > this.#limits.buffer || unrollBytes > this.#limits.binding) {
			throw new InferError(
				`A graphics drafter unroll buffer of ${unrollBytes} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: unrollBytes,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		const canBorrowGraphics =
			embedding?.graphics !== undefined && embedding.graphics.device === device
		const fallbackMatrix =
			embedding !== undefined && !canBorrowGraphics ? embedding.embedding : undefined
		const fallbackSize =
			fallbackMatrix === undefined
				? 0
				: computeTensorBytes({
						name: 'token_embd.weight',
						dimensions: [context.architecture.dimension, fallbackMatrix.rows],
						format: fallbackMatrix.format,
						offset: fallbackMatrix.offset,
					})
		const fallbackBufferBytes = fallbackMatrix === undefined ? 0 : alignOffset(fallbackSize, 4)
		if (fallbackMatrix !== undefined && fallbackBufferBytes > this.#limits.buffer) {
			throw new InferError(
				`A graphics drafter embedding buffer of ${fallbackBufferBytes} bytes passes the device's buffer limit of ${this.#limits.buffer}.`,
				{
					code: 'DEVICE',
					context: { bytes: fallbackBufferBytes, buffer: this.#limits.buffer },
				},
			)
		}
		const allocated: GPUBuffer[] = []
		try {
			const rawMemory = new Uint8Array(context.memory.buffer)
			const weightBytes = buildPassWeights(rawMemory, planInput)
			if (weights.projection.format === 'Q8_0') {
				const projSize =
					(weights.projection.rows *
						(2 * context.architecture.dimension) *
						GGUF_BLOCKS.Q8_0.bytes) /
					GGUF_BLOCKS.Q8_0.elements
				weightBytes.set(
					repackQ8_0Run(
						rawMemory.subarray(weights.projection.offset, weights.projection.offset + projSize),
					),
					weights.projection.offset - this.#memoryBase,
				)
			}
			const stateBuffer = createPassBuffer(device, stateBytes)
			allocated.push(stateBuffer)
			const weightBuffers = plan.buffers.slice(1, 1 + weightBufferCount).map((size) => {
				const buffer = createPassBuffer(device, size)
				allocated.push(buffer)
				return buffer
			})
			const [weightsBuffer, spillBuffer] = weightBuffers
			if (weightsBuffer !== undefined) {
				if (rotarySpill) {
					device.queue.writeBuffer(weightsBuffer, 0, weightBytes, 0, storedBytes)
				} else {
					device.queue.writeBuffer(weightsBuffer, 0, weightBytes)
				}
			}
			if (spillBuffer !== undefined) {
				device.queue.writeBuffer(
					spillBuffer,
					0,
					computeRotaryImage(context.architecture, context.limit),
				)
			}
			const cacheBuffers = plan.caches.buffers.map((size) => {
				const buffer = createPassBuffer(device, size)
				allocated.push(buffer)
				return buffer
			})
			const unrollBuffer = createPassBuffer(device, unrollBytes)
			allocated.push(unrollBuffer)
			if (canBorrowGraphics && embedding?.graphics !== undefined) {
				this.#embeddingBuffer = embedding.graphics.buffer
				this.#embeddingOffset = embedding.graphics.offset
				this.#ownsEmbeddingBuffer = false
			} else if (fallbackMatrix !== undefined && embedding?.context !== undefined) {
				const ownedEmbedding = createPassBuffer(device, fallbackBufferBytes)
				allocated.push(ownedEmbedding)
				const sourceBytes = new Uint8Array(
					embedding.context.memory.buffer,
					fallbackMatrix.offset,
					fallbackSize,
				)
				const uploadBytes =
					fallbackMatrix.format === 'Q8_0' ? repackQ8_0Run(sourceBytes) : sourceBytes
				const chunk = 67_108_864
				for (let cursor = 0; cursor < uploadBytes.byteLength; cursor += chunk) {
					const span = Math.min(chunk, uploadBytes.byteLength - cursor)
					if (span % 4 === 0) {
						device.queue.writeBuffer(ownedEmbedding, cursor, uploadBytes, cursor, span)
					} else {
						const tail = new Uint8Array(alignOffset(span, 4))
						tail.set(uploadBytes.subarray(cursor, cursor + span))
						device.queue.writeBuffer(ownedEmbedding, cursor, tail)
					}
				}
				this.#embeddingBuffer = ownedEmbedding
				this.#embeddingOffset = 0
				this.#ownsEmbeddingBuffer = true
			} else {
				this.#embeddingBuffer = undefined
				this.#embeddingOffset = 0
				this.#ownsEmbeddingBuffer = false
			}
			this.#stateBuffer = stateBuffer
			this.#buffers = [stateBuffer, ...weightBuffers, ...cacheBuffers]
			this.#unrollBuffer = unrollBuffer
			const oneStepPasses = this.#buildStepPasses(1, 0, 0).length
			const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
			const initialUniformBytes = alignOffset(
				Math.min(
					this.#limits.buffer,
					Math.max(256 * uniformAlignment, (count * oneStepPasses + 32) * uniformAlignment),
				),
				4,
			)
			this.#session = createWGSLSession(device, {
				extensions: { f16: this.#features.f16, subgroups: this.#features.subgroups },
				...(languages === undefined ? {} : { languages }),
				uniform: { size: initialUniformBytes },
			})
		} catch (error) {
			for (const buffer of allocated) buffer.destroy()
			throw error
		}
	}

	/** Holds the SHA-256 digest of the draft file. */
	get digest(): Digest {
		return this.#digest
	}

	/** Holds the SHA-256 digest of the base file the drafter proposes for. */
	get base(): Digest {
		return this.#base
	}

	/** Holds the number of tokens each `propose` or `draft` resolves. */
	get count(): number {
		return this.#count
	}

	/**
	 * Feeds the target's tokens and states its cache does not hold, then proposes `count` greedy
	 * tokens in one GPU batch.
	 *
	 * @param tokens - The target's sequence: its prompt, the tokens it drew, and the token it drew last
	 * @param states - The target's final state at each position of `tokens` but the last
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns The proposed token ids, in order
	 */
	async propose(
		tokens: readonly number[],
		states: readonly Float32Array[],
		signal?: AbortSignal,
	): Promise<readonly number[]> {
		this.#check(signal)
		this.#admit(tokens, states)
		const prior = Array.from(this.#forwards)
		const forward = this.#propose(prior, Array.from(tokens), Array.from(states), signal)
		this.#forwards.add(forward)
		try {
			return await forward
		} finally {
			this.#forwards.delete(forward)
		}
	}

	/**
	 * Feeds the target's tokens and states its cache does not hold, then samples `count`
	 * `DraftProposal` entries through `sampler.distribute` and `sampler.draw` for maximal coupling.
	 *
	 * @param tokens - The target's sequence: its prompt, the tokens it drew, and the token it drew last
	 * @param states - The target's final state at each position of `tokens` but the last
	 * @param sampler - The sampler supplying distribution normalization and random draws
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns The proposed token ids paired with their normalized distributions, in order
	 */
	async draft(
		tokens: readonly number[],
		states: readonly Float32Array[],
		sampler: SamplerInterface,
		signal?: AbortSignal,
	): Promise<readonly DraftProposal[]> {
		this.#check(signal)
		this.#admit(tokens, states)
		const distribute = sampler.distribute?.bind(sampler)
		const draw = sampler.draw?.bind(sampler)
		if (distribute === undefined || draw === undefined) {
			throw new InferError(
				'Drafting coupled proposals needs a sampler that implements distribute and draw.',
				{ code: 'UNSUPPORTED' },
			)
		}
		const prior = Array.from(this.#forwards)
		const forward = this.#runDraft(
			prior,
			Array.from(tokens),
			Array.from(states),
			distribute,
			draw,
			signal,
		)
		this.#forwards.add(forward)
		try {
			return await forward
		} finally {
			this.#forwards.delete(forward)
		}
	}

	/**
	 * Waits for forwards in flight, destroys the session and internal GPU buffers, and destroys the
	 * WebGPU device unless it was borrowed through `options.device`; a second call awaits the same
	 * teardown.
	 */
	destroy(): Promise<void> {
		this.#ending ??= this.#close()
		return this.#ending
	}

	async #close(): Promise<void> {
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		await this.#session.destroy()
		for (const buffer of this.#buffers) buffer.destroy()
		if (this.#ownsEmbeddingBuffer) this.#embeddingBuffer?.destroy()
		this.#unrollBuffer.destroy()
		if (this.#ownsDevice) this.#device.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The drafter')
		this.#shared?.check()
		checkSignal(signal, 'The draft')
	}

	// Refuses tokens and states the forward cannot run.
	#admit(tokens: readonly number[], states: readonly Float32Array[]): void {
		const { dimension, vocabulary } = this.#context.architecture
		const { limit } = this.#context
		const index = tokens.findIndex((token) => matchesOutOfVocabulary(token, vocabulary))
		const narrow = states.findIndex((state) => state.length !== dimension)
		const fits =
			tokens.length > 0 &&
			index < 0 &&
			tokens.length + this.#count - 1 <= limit &&
			states.length === tokens.length - 1 &&
			narrow < 0
		if (fits) return
		throw new InferError(
			`A draft reads 1 to ${limit - this.#count + 1} tokens of the ${vocabulary}-token vocabulary and one ${dimension}-wide state for each but the last; it was given ${tokens.length} tokens${index < 0 ? '' : `, token ${index} outside the vocabulary`}, and ${states.length} states${narrow < 0 ? '' : `, state ${narrow} ${states[narrow]?.length ?? 0} wide`}.`,
			{
				code: 'ARGUMENT',
				context: { tokens: tokens.length, states: states.length, index, narrow },
			},
		)
	}

	// Prepares the cache prefix for a new sequence of target tokens and states.
	#prepare(
		tokens: readonly number[],
		states: readonly Float32Array[],
	): readonly [past: number, fed: readonly Float32Array[]] {
		const cached = this.#cached
		const given = this.#given
		const held = tokens.findIndex(
			(token, row) => token !== cached[row] || (row > 0 && states[row - 1] !== given[row - 1]),
		)
		const from = Math.max(0, (held < 0 ? Math.min(tokens.length, cached.length) : held) - 1)
		const shared =
			from +
			computeDrafterPrefix(
				tokens.slice(from),
				states.slice(from),
				cached.slice(from),
				this.#states.slice(from),
			)
		const past = Math.min(shared, tokens.length - 1)
		const kept = this.#states.slice(0, Math.max(0, past - 1))
		this.#cached = tokens.slice(0, past)
		this.#states = kept
		this.#given = states.slice(0, kept.length)
		const zeros = new Float32Array(this.#context.architecture.dimension)
		return [past, [zeros, ...states].slice(past)]
	}

	// Waits for earlier calls, feeds missing prefix rows, and unrolls all `count` greedy draft steps in one batch.
	async #propose(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		states: readonly Float32Array[],
		signal: AbortSignal | undefined,
	): Promise<readonly number[]> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const [past, fed] = this.#prepare(tokens, states)
		const missingTokens = tokens.slice(past)
		const { dimension } = this.#context.architecture
		const { normed, gated } = this.#stateLayout
		const fuseOptions = { limits: this.#limits, strict: this.#context.strict }
		const prefixChunks = computeRowPasses(0, missingTokens.length, FORWARD_CHUNK)
		if (this.#shared?.graphics !== undefined && !this.#ownsEmbeddingBuffer) {
			await this.#shared.graphics.ready
		}
		this.#check(signal)
		const buffers =
			this.#embeddingBuffer === undefined
				? [...this.#buffers, this.#unrollBuffer]
				: [...this.#buffers, this.#embeddingBuffer, this.#unrollBuffer]
		for (const [start, end] of prefixChunks.slice(0, -1)) {
			await this.#runPrefixChunk(
				missingTokens.slice(start, end),
				fed.slice(start, end),
				past + start,
				buffers,
				signal,
			)
		}
		const [lastStart, lastEnd] = prefixChunks.at(-1) ?? [0, 0]
		const lastTokens = missingTokens.slice(lastStart, lastEnd)
		const lastFed = fed.slice(lastStart, lastEnd)
		const passes = Array.from({ length: this.#count }, (_, stepIndex) =>
			fusePasses(
				this.#buildStepPasses(
					stepIndex === 0 ? lastTokens.length : 1,
					stepIndex === 0 ? past + lastStart : tokens.length + stepIndex - 1,
					stepIndex,
				),
				fuseOptions,
			),
		).flat()
		const statements = await Promise.all(passes.map((pass) => this.#preparePass(pass)))
		this.#check(signal)
		const fedData = new Float32Array(lastTokens.length * dimension)
		for (const [row, state] of lastFed.entries()) {
			fedData.set(state, row * dimension)
		}
		const tokenData = Uint32Array.from(lastTokens)
		const bytes = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#stateBuffer, offset: 4 * gated }, tokenData)
				batch.write({ buffer: this.#stateBuffer, offset: 4 * normed }, fedData)
				this.#encodePasses(batch, statements, passes, buffers)
				const result = batch.read(this.#unrollBuffer, 0, 8 * this.#count)
				batch.submit()
				const done = this.#settle(batch)
				executions.push(done)
				await done
				return await result
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		this.#check(signal)
		this.#cached = tokens
		this.#states = [
			...this.#states,
			...states.slice(this.#states.length).map((row) => Float32Array.from(row)),
		]
		this.#given = states
		const view = new DataView(bytes)
		return Array.from({ length: this.#count }, (_, index) => view.getUint32(index * 8, true))
	}

	// Waits for earlier calls, feeds missing rows, and samples coupled DraftProposals step by step.
	async #runDraft(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		states: readonly Float32Array[],
		distribute: NonNullable<SamplerInterface['distribute']>,
		draw: NonNullable<SamplerInterface['draw']>,
		signal: AbortSignal | undefined,
	): Promise<readonly DraftProposal[]> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const [past, fed] = this.#prepare(tokens, states)
		const [scores, state] = await this.#forwardStepLogits(tokens.slice(past), fed, past, signal)
		const distribution = distribute(scores, tokens)
		const token = draw(distribution)
		this.#cached = tokens
		this.#states = [
			...this.#states,
			...states.slice(this.#states.length).map((row) => Float32Array.from(row)),
		]
		this.#given = states
		return [
			{ token, distribution },
			...(await this.#draftCoupled(
				token,
				state,
				[...tokens, token],
				tokens.length,
				this.#count - 1,
				distribute,
				draw,
				signal,
			)),
		]
	}

	// Feeds each sampled proposal with the drafter's own state and collects normalized proposals.
	async #draftCoupled(
		token: number,
		state: Float32Array,
		history: readonly number[],
		row: number,
		left: number,
		distribute: NonNullable<SamplerInterface['distribute']>,
		draw: NonNullable<SamplerInterface['draw']>,
		signal: AbortSignal | undefined,
	): Promise<readonly DraftProposal[]> {
		if (left === 0) return []
		await yieldTurn()
		this.#check(signal)
		const [scores, own] = await this.#forwardStepLogits([token], [state], row, signal)
		const distribution = distribute(scores, history)
		const next = draw(distribution)
		return [
			{ token: next, distribution },
			...(await this.#draftCoupled(
				next,
				own,
				[...history, next],
				row + 1,
				left - 1,
				distribute,
				draw,
				signal,
			)),
		]
	}

	// Runs one intermediate prefix chunk through the draft block without computing final logits or unroll state.
	async #runPrefixChunk(
		tokens: readonly number[],
		fed: readonly Float32Array[],
		past: number,
		buffers: readonly GPUBuffer[],
		signal: AbortSignal | undefined,
	): Promise<void> {
		const { dimension } = this.#context.architecture
		const { normed, gated } = this.#stateLayout
		const passes = fusePasses(this.#buildStepPasses(tokens.length, past, undefined, false), {
			limits: this.#limits,
			strict: this.#context.strict,
		})
		const statements = await Promise.all(passes.map((pass) => this.#preparePass(pass)))
		this.#check(signal)
		const fedData = new Float32Array(tokens.length * dimension)
		for (const [row, state] of fed.entries()) {
			fedData.set(state, row * dimension)
		}
		const tokenData = Uint32Array.from(tokens)
		await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#stateBuffer, offset: 4 * gated }, tokenData)
				batch.write({ buffer: this.#stateBuffer, offset: 4 * normed }, fedData)
				this.#encodePasses(batch, statements, passes, buffers)
				batch.submit()
				const done = this.#settle(batch)
				executions.push(done)
				await done
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		this.#check(signal)
	}

	// Runs one draft step and reads back the last row's logits and the drafter's own state.
	async #forwardStepLogits(
		tokens: readonly number[],
		fed: readonly Float32Array[],
		past: number,
		signal: AbortSignal | undefined,
	): Promise<readonly [scores: Float32Array, state: Float32Array]> {
		const { dimension, vocabulary } = this.#context.architecture
		const { normed, gated, logits } = this.#stateLayout
		const chunks = computeRowPasses(0, tokens.length, FORWARD_CHUNK)
		if (this.#shared?.graphics !== undefined && !this.#ownsEmbeddingBuffer) {
			await this.#shared.graphics.ready
		}
		this.#check(signal)
		const buffers =
			this.#embeddingBuffer === undefined
				? this.#buffers
				: [...this.#buffers, this.#embeddingBuffer]
		for (const [start, end] of chunks.slice(0, -1)) {
			await this.#runPrefixChunk(
				tokens.slice(start, end),
				fed.slice(start, end),
				past + start,
				buffers,
				signal,
			)
		}
		const [lastStart, lastEnd] = chunks.at(-1) ?? [0, 0]
		const lastTokens = tokens.slice(lastStart, lastEnd)
		const lastFed = fed.slice(lastStart, lastEnd)
		const passes = fusePasses(
			this.#buildStepPasses(lastTokens.length, past + lastStart, undefined),
			{
				limits: this.#limits,
				strict: this.#context.strict,
			},
		)
		const statements = await Promise.all(passes.map((pass) => this.#preparePass(pass)))
		this.#check(signal)
		const fedData = new Float32Array(lastTokens.length * dimension)
		for (const [row, state] of lastFed.entries()) {
			fedData.set(state, row * dimension)
		}
		const tokenData = Uint32Array.from(lastTokens)
		const [stateBytes, logitBytes] = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#stateBuffer, offset: 4 * gated }, tokenData)
				batch.write({ buffer: this.#stateBuffer, offset: 4 * normed }, fedData)
				this.#encodePasses(batch, statements, passes, buffers)
				const result = batch.read([
					{ buffer: this.#stateBuffer, offset: 4 * normed, size: 4 * dimension },
					{ buffer: this.#stateBuffer, offset: 4 * logits, size: 4 * vocabulary },
				])
				batch.submit()
				const done = this.#settle(batch)
				executions.push(done)
				await done
				return await result
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		this.#check(signal)
		return [
			new Float32Array(logitBytes ?? new ArrayBuffer(0)),
			new Float32Array(stateBytes ?? new ArrayBuffer(0)),
		]
	}

	// Builds one draft step's GPU pass sequence, optionally ending with final readout, argmax selection, and unroll copies.
	#buildStepPasses(
		count: number,
		past: number,
		stepIndex: number | undefined,
		readout = true,
	): readonly PassDispatch[] {
		const { architecture, limit } = this.#context
		const { dimension, vocabulary, epsilon } = architecture
		const { residual, normed, gated, logits } = this.#stateLayout
		const base = this.#memoryBase
		const stateBinding: PassBinding = { buffer: 0, offset: 0, size: this.#stateLayout.length }
		const planInput: PassPlanInput = {
			architecture,
			weights: this.#weights,
			limit,
			limits: this.#limits,
			count,
			past,
			depth: 1,
		}
		const embeddingMatrix =
			this.#shared === undefined
				? { ...this.#weights.embedding, offset: this.#weights.embedding.offset - base }
				: { ...this.#shared.embedding, offset: this.#embeddingOffset }
		const embeddingBufferIndex = this.#embeddingBuffer === undefined ? 1 : this.#buffers.length
		const corePasses: readonly PassDispatch[] = [
			...buildEmbedPasses(this.#limits, stateBinding, embeddingMatrix, {
				columns: dimension,
				ids: gated,
				destination: residual,
				count,
				buffer: embeddingBufferIndex,
			}),
			buildNormalizePass(this.#limits, stateBinding, this.#weights.token - base, {
				width: dimension,
				epsilon,
				count,
				heads: 1,
				source: { offset: residual, stride: dimension, pitch: dimension },
				destination: { offset: gated, stride: 2 * dimension, pitch: dimension },
			}),
			buildNormalizePass(this.#limits, stateBinding, this.#weights.state - base, {
				width: dimension,
				epsilon,
				count,
				heads: 1,
				source: { offset: normed, stride: dimension, pitch: dimension },
				destination: {
					offset: gated + dimension,
					stride: 2 * dimension,
					pitch: dimension,
				},
			}),
			...buildMultiplyPasses(
				this.#limits,
				stateBinding,
				{ ...this.#weights.projection, offset: this.#weights.projection.offset - base },
				{
					columns: 2 * dimension,
					count,
					source: gated,
					destination: { offset: residual, stride: dimension },
				},
			),
			...buildAttentionPasses(planInput, 0, this.#plan),
			...buildFeedPasses(planInput, 0, this.#plan),
		]
		if (!readout) return corePasses
		const readoutPasses: readonly PassDispatch[] = [
			...corePasses,
			buildNormalizePass(this.#limits, stateBinding, this.#weights.norm - base, {
				width: dimension,
				epsilon,
				count: 1,
				heads: 1,
				source: {
					offset: residual + (count - 1) * dimension,
					stride: dimension,
					pitch: dimension,
				},
				destination: { offset: normed, stride: dimension, pitch: dimension },
			}),
			...buildMultiplyPasses(this.#limits, stateBinding, embeddingMatrix, {
				columns: dimension,
				count: 1,
				source: normed,
				destination: { offset: logits, stride: vocabulary },
				buffer: embeddingBufferIndex,
			}),
		]
		if (stepIndex === undefined) return readoutPasses
		const [selectPasses, selectDest] = this.#planArgmaxPasses()
		const unrollSize = alignOffset(Math.max(16, 8 * this.#count), 16)
		const unrollBinding: PassBinding = {
			buffer: this.#embeddingBuffer === undefined ? this.#buffers.length : this.#buffers.length + 1,
			offset: 0,
			size: unrollSize,
		}
		const copyToUnroll: PassDispatch = {
			program: 'copy',
			bindings: [stateBinding, unrollBinding],
			groups: computePassGroups(Math.ceil(2 / PASS_WORKGROUP), this.#limits),
			parameters: [selectDest, 2, stepIndex * 2, 2, 1, 2],
		}
		const copyNextToken =
			stepIndex + 1 < this.#count
				? [
						buildCopyPass(this.#limits, stateBinding, {
							count: 1,
							width: 1,
							source: { offset: selectDest, stride: 1 },
							destination: { offset: gated, stride: 1 },
						}),
					]
				: []
		return [...readoutPasses, ...selectPasses, copyToUnroll, ...copyNextToken]
	}

	// Plans two-pass GPU argmax in `[0, normed)` without touching `ownState` at `normed`.
	#planArgmaxPasses(): readonly [passes: readonly PassDispatch[], destination: number] {
		const { vocabulary } = this.#context.architecture
		const { normed, logits } = this.#stateLayout
		const stateBinding: PassBinding = { buffer: 0, offset: 0, size: this.#stateLayout.length }
		const maxScratch = Math.max(0, normed - 2)
		const maxBlocksAllowed = Math.max(1, Math.floor(maxScratch / 2))
		const rawSelect = buildSelectPasses(this.#limits, stateBinding, {
			source: logits,
			scratch: 0,
			destination: Math.min(maxBlocksAllowed, 256) * 2,
			length: vocabulary,
			limit: 1,
		})
		const actualBlocks = Math.min(rawSelect[0]?.parameters[6] ?? 1, maxBlocksAllowed)
		const destination = actualBlocks * 2
		const passes: readonly PassDispatch[] =
			actualBlocks === (rawSelect[0]?.parameters[6] ?? 1)
				? rawSelect.map((pass) => ({
						...pass,
						parameters: [
							pass.parameters[0] ?? 0,
							pass.parameters[1] ?? 0,
							0,
							destination,
							vocabulary,
							1,
							actualBlocks,
						],
					}))
				: [
						{
							program: 'select',
							bindings: [stateBinding],
							groups: [actualBlocks, 1, 1],
							parameters: [0, logits, 0, destination, vocabulary, 1, actualBlocks],
						},
						{
							program: 'select',
							bindings: [stateBinding],
							groups: [1, 1, 1],
							parameters: [1, logits, 0, destination, vocabulary, 1, actualBlocks],
						},
					]
		return [passes, destination]
	}

	// Picks the `@orkestrel/wgsl` program a planned pass runs.
	#selectProgram(pass: PassDispatch): WGSLProgram {
		const selection = resolvePassProgram(pass)
		switch (selection.program) {
			case 'multiply':
				return FORWARD_FAMILIES.multiply[selection.format][selection.entry]
			case 'transpose':
				return FORWARD_FAMILIES.transpose[selection.format][selection.entry]
			case 'embed':
				return FORWARD_FAMILIES.embed[selection.format][selection.entry]
			case 'expert':
				return FORWARD_FAMILIES.expert[selection.format][selection.entry]
			case 'expertGate':
				return FORWARD_FAMILIES.expertGate[selection.format][selection.entry]
			case 'multiplyBitset':
				return FORWARD_FAMILIES.multiplyBitset[selection.format][selection.entry]
			case 'copy':
				return FORWARD_PROGRAMS.copy[selection.entry]
			case 'attend':
				return FORWARD_PROGRAMS.attend[selection.entry]
			case 'convolve':
				return FORWARD_PROGRAMS.convolve[selection.entry]
			case 'recur':
				return FORWARD_PROGRAMS.recur[selection.entry]
			case 'rotate':
				return FORWARD_PROGRAMS.rotate[selection.entry]
			case 'ropeCache':
				return FORWARD_PROGRAMS.ropeCache[selection.entry]
			case 'lora':
				return FORWARD_PROGRAMS.lora[selection.entry]
			case 'select':
				return FORWARD_PROGRAMS.select[selection.entry]
			case 'adamw':
				return FORWARD_PROGRAMS.adamw[selection.entry]
			case 'route':
				return FORWARD_PROGRAMS.route[selection.entry]
			case 'multiplyLora':
				return FORWARD_PROGRAMS.multiplyLora[selection.entry]
			default:
				return FORWARD_PROGRAMS[selection.program].main
		}
	}

	#preparePass(pass: PassDispatch): Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> {
		const program = this.#selectProgram(pass)
		const known = this.#statements.get(program.name)
		if (known !== undefined) return known
		const prepared = this.#session.prepare(program).catch((cause: unknown) => {
			this.#statements.delete(program.name)
			throw wrapWGSLError(cause)
		})
		this.#statements.set(program.name, prepared)
		return prepared
	}

	#encodePasses(
		batch: WGSLBatchInterface,
		statements: ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>,
		passes: readonly PassDispatch[],
		buffers: readonly GPUBuffer[],
	): void {
		for (const [index, pass] of passes.entries()) {
			const statement = statements[index]
			if (statement === undefined) {
				throw new InferError(
					`A graphics drafter ${pass.program} pass holds no prepared statement.`,
					{ code: 'ARGUMENT', context: { program: pass.program } },
				)
			}
			const { program } = statement
			batch.encode(
				statement.bind(buildPassBuffers(program, pass.bindings, buffers)),
				buildPassValues(program.uniform.struct, pass.parameters),
				pass.groups,
			)
		}
	}

	async #finishBatches<T>(work: (executions: Array<Promise<void>>) => Promise<T>): Promise<T> {
		const executions: Array<Promise<void>> = []
		try {
			return await work(executions)
		} catch (cause) {
			await Promise.allSettled(executions)
			throw await this.#refuse(cause)
		}
	}

	#settle(batch: WGSLBatchInterface): Promise<void> {
		const settled = batch.execute().catch(async (cause: unknown) => {
			throw await this.#refuse(cause)
		})
		settled.catch(() => undefined)
		return settled
	}

	async #refuse(cause: unknown): Promise<unknown> {
		if (!isWGSLError(cause)) return cause
		const error = wrapWGSLError(cause)
		if (error.code !== 'DEVICE') return error
		const lost = await this.#readLoss()
		if (lost === undefined) return error
		return new InferError(
			`The graphics device refused the work: ${error.message}; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}.`,
			{
				code: 'DEVICE',
				context: {
					...error.context,
					lost: { reason: lost.reason, message: lost.message },
				},
				cause,
			},
		)
	}

	async #readLoss(): Promise<GPUDeviceLostInfo | undefined> {
		return await Promise.race([
			this.#device.lost,
			new Promise<undefined>((resolve) => {
				setTimeout(() => resolve(undefined), 0)
			}),
		])
	}
}
