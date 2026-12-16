import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	Digest,
	DrafterInterface,
	DrafterLayout,
	DrafterOptions,
	DraftProposal,
	ExecutorContext,
	ExecutorInterface,
	MatrixLayout,
	MemoryLayout,
	SamplerInterface,
	SharedEmbedding,
} from '../types.js'
import {
	isFunction,
	isNumber,
	isObject,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { FORWARD_CHUNK, GGUF_BLOCKS } from '../constants.js'
import { InferError } from '../errors.js'
import {
	buildRunCommands,
	checkCount,
	checkDestroyed,
	checkSignal,
	computeMemoryLayout,
	computeDrafterPrefix,
	computeRowPasses,
	computeTensorBytes,
	computeTopK,
	matchesBlocks,
	matchesOutOfVocabulary,
	readEmbeddingRow,
	writeNormedRows,
	writeSequenceRows,
	yieldTurn,
} from '../helpers.js'
import { Kernel } from '../kernels/Kernel.js'
import { AttentionMixer } from '../mixers/AttentionMixer.js'

/**
 * Proposes the next tokens of a Qwen3.5 backbone's generation with the draft block of a draft file,
 * Qwen3.5's multi-token-prediction head, whose weights an executor's memory holds, frozen.
 *
 * @remarks
 * A drafter runs over an executor already started on a context of its own, laid out for a decoder of
 * one attention block, whose memory holds the draft block's weights where the options' `weights`
 * places them; `createDrafter` loads a draft file, starts the executor, and constructs one. The
 * constructor refuses with the `ARGUMENT` code a `count` that is no positive integer and a memory
 * shorter than the layout's `length`, and trusts the rest.
 *
 * A forward runs rows `past` onward. Row `p` reads the embedding row of its token and a state row,
 * each RMS-normalized and scaled by its own gain, the token's half first, and the joining matrix
 * multiplies the pair into the residual row, as llama.cpp's `graph_mtp` joins them. The block then
 * runs as a backbone's attention block runs: the `AttentionMixer`, the residual sum, the feed-forward
 * normalization, the fused gate and up projection, the SiLU gate, the down projection, and the
 * residual sum. The last row's shared head normalization gives the drafter's own state, and the
 * embedding multiplies that state into the logits, whose top token, the lowest id among equal logits,
 * is the proposal. The executor runs the projections, the attention pass, and the gate; the calling
 * thread runs the rest in double precision, storing each element in single precision.
 *
 * The drafter keeps the tokens its cache rows hold, a copy of the target's states there, and the
 * state arrays it was fed. A `propose` keeps the leading rows whose token equals what it was fed and
 * whose state is the very array it was fed there, reading none of that array's bytes, so it trusts
 * an array it was fed to keep its bytes and a changed state must come in a new array; past those, it
 * keeps the rows whose token and state bytes equal what it was fed, as `computeDrafterPrefix` counts
 * them. It stops short of the last token and forwards the rest, each row pairing a token with the
 * target's state at the row before it and row 0 with zeros. The lists are shortened before the
 * forward and set to the call's after it, so an abort or a thread fault leaves them claiming only
 * rows that hold its tokens. Each further proposal feeds the one before it with the drafter's own
 * state at the next row; those rows stay out of the lists. Calls run one at a time, in the order they
 * arrive, and each checks its signal and `destroy` when its turn comes and between steps.
 *
 * @example
 * ```ts
 * const drafter = new Drafter({ context, weights, executor, digest, base, count: 2 })
 * const proposals = await drafter.propose(tokens, states)
 * proposals.length // 2
 * await drafter.destroy()
 * ```
 */
export class Drafter implements DrafterInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #weights: DrafterLayout
	readonly #digest: Digest
	readonly #base: Digest
	readonly #count: number
	readonly #layout: MemoryLayout
	readonly #mixer: AttentionMixer
	readonly #view: Float32Array
	readonly #shared: SharedEmbedding | undefined
	readonly #readoutKernel: Kernel | undefined
	readonly #readoutLayout: MemoryLayout | undefined
	readonly #forwards = new Set<Promise<unknown>>()
	#cached: readonly number[] = []
	#states: readonly Float32Array[] = []
	#given: readonly Float32Array[] = []
	#destroyed = false

	/**
	 * Creates a drafter over an executor started on a context whose memory holds a draft block's
	 * weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code for a `count` that is no positive integer, and when the memory
	 * holds fewer bytes than the `weights` layout's `length`.
	 *
	 * @param options - The context the executor started on, where the draft block's weights sit in its
	 * memory, the started executor, which the drafter then owns, the draft file's digest, the base
	 * file's digest, and the tokens each proposal holds
	 */
	constructor(options: DrafterOptions) {
		const { context, weights, executor, digest, base, count, embedding } = resolveOptions(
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
				executor: requiredOption(
					(value): value is ExecutorInterface =>
						isObject(value) &&
						'shared' in value &&
						'start' in value &&
						'multiply' in value &&
						'destroy' in value,
				),
				digest: requiredOption(isString),
				base: requiredOption(isString),
				count: requiredOption(isNumber),
				embedding: optionalOption(
					(value): value is SharedEmbedding =>
						isObject(value) &&
						'embedding' in value &&
						'check' in value &&
						isObject(value.embedding) &&
						isFunction(value.check),
				),
			} satisfies OptionFieldsFor<DrafterOptions>,
			{
				door: 'Drafter',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'Drafter')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkCount(candidate.count, 'A drafter', 'count')
					const bytes = candidate.context.memory.buffer.byteLength
					if (bytes < candidate.weights.length) {
						throw new InferError(
							`A drafter refuses its weights: the memory holds ${bytes} bytes, fewer than the ${candidate.weights.length} its layout places.`,
							{ code: 'ARGUMENT', context: { bytes, needed: candidate.weights.length } },
						)
					}
					if (candidate.embedding === undefined && candidate.weights.embedding.rows === 0) {
						throw new InferError(
							'A drafter layout that omits token_embd.weight requires a shared embedding handle.',
							{ code: 'ARGUMENT', context: { field: 'embedding' } },
						)
					}
					if (candidate.embedding !== undefined) {
						const shared = candidate.embedding
						if (shared.context === undefined) {
							throw new InferError(
								'A CPU drafter shared embedding handle requires a backbone executor context.',
								{ code: 'ARGUMENT', context: { field: 'embedding' } },
							)
						}
						const { dimension, vocabulary } = candidate.context.architecture
						if (shared.embedding.rows !== vocabulary) {
							throw new InferError(
								`A drafter shared embedding holds ${shared.embedding.rows} rows, not the vocabulary size ${vocabulary}.`,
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
								`A drafter shared embedding format ${shared.embedding.format} does not fit dimension ${dimension}.`,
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
						const sharedBytes = shared.context.memory.buffer.byteLength
						if (
							!Number.isSafeInteger(shared.embedding.offset) ||
							shared.embedding.offset < 0 ||
							shared.embedding.offset + embeddingBytes > sharedBytes
						) {
							throw new InferError(
								`A drafter shared embedding slice (${shared.embedding.offset} + ${embeddingBytes} bytes) exceeds its memory of ${sharedBytes} bytes.`,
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
				},
			},
		)
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#digest = digest
		this.#base = base
		this.#count = count
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#mixer = new AttentionMixer({ context, executor, weights })
		this.#view = new Float32Array(context.memory.buffer)
		this.#shared = embedding
		this.#readoutKernel =
			embedding?.context === undefined ? undefined : new Kernel(embedding.context)
		this.#readoutLayout =
			embedding?.context === undefined
				? undefined
				: computeMemoryLayout(
						embedding.context.architecture,
						embedding.context.limit,
						embedding.context.offset,
					)
	}

	get digest(): Digest {
		return this.#digest
	}

	get base(): Digest {
		return this.#base
	}

	get count(): number {
		return this.#count
	}

	/**
	 * Feeds the target's tokens and states its cache does not hold, then proposes `count` tokens.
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

	/** Waits for the forwards in flight, then destroys the executor; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		await this.#executor.destroy()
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
		// The leading rows fed the same token and the very state array as before; their bytes go unread.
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

	// Waits for every earlier call, feeds the rows the cache does not hold, then drafts greedy tokens.
	async #propose(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		states: readonly Float32Array[],
		signal: AbortSignal | undefined,
	): Promise<readonly number[]> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const [past, fed] = this.#prepare(tokens, states)
		const [scores, state] = await this.#forwardLogits(tokens.slice(past), fed, past, signal)
		const token = computeTopK(scores, 1)[0] ?? 0
		this.#cached = tokens
		this.#states = [
			...this.#states,
			...states.slice(this.#states.length).map((row) => Float32Array.from(row)),
		]
		this.#given = states
		return [token, ...(await this.#draft(token, state, tokens.length, this.#count - 1, signal))]
	}

	// Waits for every earlier call, feeds missing rows, and samples coupled DraftProposals.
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
		const [scores, state] = await this.#forwardLogits(tokens.slice(past), fed, past, signal)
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

	// Feeds each proposal with the drafter's own state at the next row, `left` more times.
	async #draft(
		token: number,
		state: Float32Array,
		row: number,
		left: number,
		signal: AbortSignal | undefined,
	): Promise<readonly number[]> {
		if (left === 0) return []
		await yieldTurn()
		this.#check(signal)
		const [scores, own] = await this.#forwardLogits([token], [state], row, signal)
		const next = computeTopK(scores, 1)[0] ?? 0
		return [next, ...(await this.#draft(next, own, row + 1, left - 1, signal))]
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
		const [scores, own] = await this.#forwardLogits([token], [state], row, signal)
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

	// Runs rows `past` onward, each a token with a state, through the joining stage and the block, and
	// returns the last row's logits view and the drafter's own state there.
	async #forwardLogits(
		tokens: readonly number[],
		states: readonly Float32Array[],
		past: number,
		signal: AbortSignal | undefined,
	): Promise<readonly [scores: Float32Array, state: Float32Array]> {
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { activations, residual, normed, gated, logits } = this.#layout
		const weights = this.#weights
		const view = this.#view
		const shared = this.#shared
		const chunks = computeRowPasses(0, tokens.length, FORWARD_CHUNK)
		for (const [start, end] of chunks) {
			if (start > 0) {
				await yieldTurn()
				this.#check(signal)
			}
			const count = end - start
			const chunkPast = past + start
			if (shared?.context !== undefined) {
				shared.check()
				for (let row = 0; row < count; row += 1) {
					view.set(
						readEmbeddingRow(
							shared.context.memory,
							shared.embedding,
							dimension,
							tokens[start + row] ?? 0,
						),
						activations + residual + row * dimension,
					)
				}
			} else {
				writeSequenceRows(
					this.#context.memory,
					weights.embedding,
					dimension,
					tokens,
					start,
					end,
					activations + residual,
				)
			}
			for (let row = 0; row < count; row += 1) {
				const state = states[start + row]
				if (state !== undefined) {
					view.set(state, activations + normed + row * dimension)
				}
			}
			for (let row = 0; row < count; row += 1) {
				const joined = activations + gated + 2 * row * dimension
				writeNormedRows(
					view,
					weights.token / 4,
					activations + residual + row * dimension,
					joined,
					1,
					dimension,
					epsilon,
				)
				writeNormedRows(
					view,
					weights.state / 4,
					activations + normed + row * dimension,
					joined + dimension,
					1,
					dimension,
					epsilon,
				)
			}
			this.#multiply([weights.projection], 2 * dimension, gated, residual, dimension, count)
			if (chunkPast === 0) this.#mixer.clear(0)
			this.#mixer.mix(0, count, chunkPast)
			this.#add(count)
			this.#feed(count)
		}
		const lastRange = chunks.at(-1)
		const finalCount = lastRange === undefined ? 0 : lastRange[1] - lastRange[0]
		writeNormedRows(
			view,
			weights.norm / 4,
			activations + residual + (finalCount - 1) * dimension,
			activations + normed,
			1,
			dimension,
			epsilon,
		)
		if (
			shared?.context !== undefined &&
			this.#readoutKernel !== undefined &&
			this.#readoutLayout !== undefined
		) {
			const stateCopy = view.slice(activations + normed, activations + normed + dimension)
			const kernel = this.#readoutKernel
			const readoutLayout = this.#readoutLayout
			const sharedContext = shared.context
			if (shared.lock !== undefined) {
				await shared.lock(() =>
					this.#multiplyShared(shared, sharedContext, kernel, readoutLayout, stateCopy, signal),
				)
			} else {
				this.#multiplyShared(shared, sharedContext, kernel, readoutLayout, stateCopy, signal)
			}
			this.#check(signal)
			return [view.subarray(activations + logits, activations + logits + vocabulary), stateCopy]
		}
		this.#multiply([weights.embedding], dimension, normed, logits, vocabulary, 1)
		return [
			view.subarray(activations + logits, activations + logits + vocabulary),
			view.slice(activations + normed, activations + normed + dimension),
		]
	}

	// Projects one normalized drafter state through the backbone's shared embedding without growing memory.
	#multiplyShared(
		shared: SharedEmbedding,
		sharedContext: ExecutorContext,
		kernel: Kernel,
		readoutLayout: MemoryLayout,
		stateCopy: Float32Array,
		signal: AbortSignal | undefined,
	): void {
		this.#check(signal)
		const { dimension, vocabulary } = this.#context.architecture
		const { activations, logits } = this.#layout
		const sharedView = new Float32Array(sharedContext.memory.buffer)
		sharedView.set(stateCopy, readoutLayout.activations + readoutLayout.normed)
		const command = {
			weight: shared.embedding.offset,
			format: shared.embedding.format,
			rows: vocabulary,
			columns: dimension,
			input: readoutLayout.normed,
			output: readoutLayout.logits,
			stride: vocabulary,
			count: 1,
		}
		kernel.quantize(command)
		kernel.multiply(command, 0, vocabulary)
		this.#view.set(
			sharedView.subarray(
				readoutLayout.activations + readoutLayout.logits,
				readoutLayout.activations + readoutLayout.logits + vocabulary,
			),
			activations + logits,
		)
	}

	// Runs the block's feed-forward half: normalize, project to gate and up, gate, project down, add.
	#feed(count: number): void {
		const { dimension, width, epsilon } = this.#context.architecture
		const { activations, residual, normed, gated, product } = this.#layout
		const [block] = this.#weights.blocks
		if (block === undefined) return
		writeNormedRows(
			this.#view,
			block.feedforward / 4,
			activations + residual,
			activations + normed,
			count,
			dimension,
			epsilon,
		)
		this.#multiply(block.gate, dimension, normed, gated, 2 * width, count)
		this.#executor.gate({ input: gated, output: product, width, count })
		this.#multiply([block.down], width, product, normed, dimension, count)
		this.#add(count)
	}

	// Runs one multiply per run of a matrix over `count` activation rows.
	#multiply(
		runs: readonly MatrixLayout[],
		columns: number,
		input: number,
		output: number,
		stride: number,
		count: number,
	): void {
		for (const command of buildRunCommands(runs, columns, input, output, stride, count)) {
			this.#executor.multiply(command)
		}
	}

	// Adds each row's normed row, which holds a projection's output, into its residual row.
	#add(count: number): void {
		const length = count * this.#context.architecture.dimension
		const view = this.#view
		const residual = this.#layout.activations + this.#layout.residual
		const normed = this.#layout.activations + this.#layout.normed
		for (let index = 0; index < length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (view[normed + index] ?? 0)
		}
	}
}
