import type {
	Digest,
	DrafterInterface,
	DrafterLayout,
	DrafterOptions,
	ExecutorContext,
	ExecutorInterface,
	MatrixLayout,
	MemoryLayout,
} from '../types.js'
import { InferError } from '../errors.js'
import {
	buildRunCommands,
	checkCount,
	checkDestroyed,
	checkSignal,
	computeMemoryLayout,
	computeDrafterPrefix,
	computeTopK,
	matchesOutOfVocabulary,
	writeNormedRows,
	writeSequenceRows,
	yieldTurn,
} from '../helpers.js'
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
		const { context, weights, executor, digest, base, count } = options
		checkCount(count, 'A drafter', 'count')
		const bytes = context.memory.buffer.byteLength
		if (bytes < weights.length) {
			throw new InferError(
				`A drafter refuses its weights: the memory holds ${bytes} bytes, fewer than the ${weights.length} its layout places.`,
				{ code: 'ARGUMENT', context: { bytes, needed: weights.length } },
			)
		}
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#digest = digest
		this.#base = base
		this.#count = count
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#mixer = new AttentionMixer({ context, executor, weights })
		this.#view = new Float32Array(context.memory.buffer)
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

	/** Waits for the forwards in flight, then destroys the executor; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		await this.#executor.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The drafter')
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

	// Waits for every earlier call, feeds the rows the cache does not hold, then drafts.
	async #propose(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		states: readonly Float32Array[],
		signal: AbortSignal | undefined,
	): Promise<readonly number[]> {
		await Promise.allSettled(prior)
		this.#check(signal)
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
		const fed = [zeros, ...states].slice(past)
		const [token, state] = this.#forward(tokens.slice(past), fed, past)
		this.#cached = tokens
		this.#states = [...kept, ...states.slice(kept.length).map((row) => Float32Array.from(row))]
		this.#given = states
		return [token, ...(await this.#draft(token, state, tokens.length, this.#count - 1, signal))]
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
		const [next, own] = this.#forward([token], [state], row)
		return [next, ...(await this.#draft(next, own, row + 1, left - 1, signal))]
	}

	// Runs rows `past` onward, each a token with a state, through the joining stage and the block, and
	// returns the last row's top token and the drafter's own state there.
	#forward(
		tokens: readonly number[],
		states: readonly Float32Array[],
		past: number,
	): readonly [token: number, state: Float32Array] {
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { activations, residual, normed, gated, logits } = this.#layout
		const weights = this.#weights
		const view = this.#view
		const count = tokens.length
		writeSequenceRows(
			this.#context.memory,
			weights.embedding,
			dimension,
			tokens,
			0,
			count,
			activations + residual,
		)
		for (const [row, state] of states.entries()) {
			view.set(state, activations + normed + row * dimension)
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
		if (past === 0) this.#mixer.clear(0)
		this.#mixer.mix(0, count, past)
		this.#add(count)
		this.#feed(count)
		writeNormedRows(
			view,
			weights.norm / 4,
			activations + residual + (count - 1) * dimension,
			activations + normed,
			1,
			dimension,
			epsilon,
		)
		this.#multiply([weights.embedding], dimension, normed, logits, vocabulary, 1)
		const scores = view.subarray(activations + logits, activations + logits + vocabulary)
		return [
			computeTopK(scores, 1)[0] ?? 0,
			view.slice(activations + normed, activations + normed + dimension),
		]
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
