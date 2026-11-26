import type {
	Architecture,
	BackboneInterface,
	BackboneOptions,
	BlockLayout,
	BlockMixer,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	GenerationOptions,
	GenerationResult,
	MemoryLayout,
	MixerInterface,
	TokenizerInterface,
	WeightLayout,
} from '../types.js'
import { LLAMA_TENSORS } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildRunCommands,
	checkBackboneOptions,
	checkDestroyed,
	checkForward,
	checkGeneration,
	checkSignal,
	computeMemoryLayout,
	computeRowScale,
	computeSharedPrefix,
	computeTopK,
	matchesOutOfVocabulary,
	readEmbeddingRow,
	renderQuoted,
	writeNormedRows,
	yieldTurn,
} from '../helpers.js'
import { AttentionMixer } from '../mixers/AttentionMixer.js'
import { DeltaMixer } from '../mixers/DeltaMixer.js'

/**
 * Embeds token states, predicts next-token logits, and generates token ids with a Llama or a Qwen3.5
 * base whose weights an executor's memory holds, frozen.
 *
 * @remarks
 * A backbone runs over an executor already started on a context whose memory holds the base's
 * weights where the options' `weights` places them; `createBackbone` loads a base file, starts the
 * executor, and constructs one. The constructor refuses with the `ARGUMENT` code what
 * `checkBackboneOptions` reads from the options alone: a context no executor starts on, a digest that
 * is no SHA-256, a `tied` that is no boolean, a memory shorter than the layout its context needs, and
 * an executor that needs a shared memory over one that is not; and a memory shorter than the
 * `weights` layout's `length`. It trusts the rest: that `executor` started on `context`, that
 * `writeWeights` wrote the base's weights where `weights` places them, and that `digest`,
 * `tokenizer`, and `tied` describe that base. Each matrix keeps its file's format, and each
 * multiply names it, one multiply per run of a fused matrix whose parts differ in format.
 *
 * A forward runs tokens at positions `past` onward: per block, the mixer the block's layout names
 * (an `AttentionMixer` or a `DeltaMixer`, one of each the architecture's blocks run), the residual
 * sum, the feed-forward normalization, the fused gate and up projection, the SiLU gate, the down
 * projection, and the residual sum. A forward from position 0 first clears each block it runs. The
 * executor runs the projections, the attention pass, the convolution, the delta rule, and the SiLU
 * gate, whose exponential is `exponentiate` in the strict mode and `Math.exp` in the fast mode; the
 * calling thread runs the rest in double precision, storing each element in single precision. Both
 * modes read the rotary table `computeRotaryTable` builds with the host's `Math.cos` and `Math.sin`,
 * and a delta block's softplus reads the host's `Math.log1p`.
 *
 * Each `embed` runs a cold forward over the state's tokens from position 0, stops after `depth`
 * blocks, applies the final normalization to each token, and averages the tokens. Each `predict`
 * applies the final normalization to its last token and multiplies it by the embedding into the
 * logits row. The backbone keeps the token list its caches hold. On a base of attention blocks alone,
 * a `predict` runs every block over the tokens after the prefix its sequence shares with the cached
 * list, and over the last token at least, and the backbone shortens the list before a forward writes
 * rows it claims, so an abort, a thread fault, or an `embed` leaves it claiming only rows that hold
 * its tokens. A delta block's window and matrices cannot return to an earlier position, so on a base
 * with delta blocks a `predict` continues only a sequence the cached list is a proper prefix of, and
 * runs every other sequence from position 0; the list is empty from before each forward until a
 * `predict`'s last block, so an abort, a thread fault, or an `embed` leaves the next forward cold.
 * Either way a `predict` sets the list to its sequence after its last block. Each `generate` step is
 * one `predict` over the prompt and the tokens drawn so far, so the cache forwards the drawn token
 * alone, and a generation holds no forward between its steps.
 *
 * Calls run one at a time, in the order they arrive, because they share the memory's activation and
 * cache rows. Each forward checks its signal and `destroy` when its turn comes, and yields to the host
 * between blocks and checks them again, so an abort rejects with the `ABORT` code and a `destroy`
 * with the `DESTROYED` code at the next block. No check follows the last block's, so an abort that
 * lands after it lets the forward complete, and `predict` resolves with its logits. A generation
 * checks them again each time it resumes after a token. `destroy` waits for the forwards in flight,
 * then destroys the executor.
 *
 * @example
 * ```ts
 * const weights = computeWeightLayout(architecture, 128, header.tensors)
 * const backbone = new Backbone({ context, weights, executor, digest, tokenizer, tied: true })
 * const logits = await backbone.predict(tokenizer.encode('The capital of France is'))
 * logits.length === context.architecture.vocabulary // true
 * await backbone.destroy()
 * ```
 */
export class Backbone implements BackboneInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #digest: Digest
	readonly #tokenizer: TokenizerInterface
	readonly #tied: boolean
	readonly #layout: MemoryLayout
	readonly #weights: WeightLayout
	readonly #mixers: ReadonlyMap<BlockMixer, MixerInterface>
	readonly #view: Float32Array
	readonly #forwards = new Set<Promise<Float32Array<ArrayBuffer>>>()
	#cached: readonly number[] = []
	#destroyed = false

	/**
	 * Creates a backbone over an executor started on a context whose memory holds a base's weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code as `checkBackboneOptions` states, and when the memory holds
	 * fewer bytes than the `weights` layout's `length`.
	 *
	 * @param options - The context the executor started on, where the base's weights sit in its
	 * memory, the started executor, which the backbone then owns, the digest and the tokenizer of the
	 * base file, and whether the base ties its output projection to its embedding
	 */
	constructor(options: BackboneOptions) {
		checkBackboneOptions(options)
		const { context, weights, executor, digest, tokenizer, tied } = options
		const bytes = context.memory.buffer.byteLength
		if (bytes < weights.length) {
			throw new LearnError(
				`A backbone refuses its weights: the memory holds ${bytes} bytes, fewer than the ${weights.length} its weight layout places.`,
				{ code: 'ARGUMENT', context: { bytes, needed: weights.length } },
			)
		}
		this.#context = context
		this.#executor = executor
		this.#digest = digest
		this.#tokenizer = tokenizer
		this.#tied = tied
		this.#weights = weights
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		const mixers = new Set(weights.blocks.map((block) => block.mixer))
		this.#mixers = new Map<BlockMixer, MixerInterface>([
			...(mixers.has('attention')
				? [['attention', new AttentionMixer({ context, executor, weights })] as const]
				: []),
			...(mixers.has('delta')
				? [['delta', new DeltaMixer({ context, executor, weights })] as const]
				: []),
		])
		this.#view = new Float32Array(context.memory.buffer)
	}

	get architecture(): Architecture {
		return this.#context.architecture
	}

	get digest(): Digest {
		return this.#digest
	}

	get tokenizer(): TokenizerInterface {
		return this.#tokenizer
	}

	get strict(): boolean {
		return this.#context.strict
	}

	get limit(): number {
		return this.#context.limit
	}

	/**
	 * Embeds one state at a feature depth.
	 *
	 * @param tokens - The state's token ids, from 1 to `limit` of them
	 * @param depth - The number of decoder blocks to run, from 1 to `architecture.layers`
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(
		tokens: readonly number[],
		depth: number,
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>> {
		this.#check(signal)
		const state = Array.from(tokens)
		checkForward(state, depth, this.#context.architecture, this.#context.limit)
		return this.#track(this.#embed(Array.from(this.#forwards), state, depth, signal))
	}

	/**
	 * Predicts the next-token logits for a sequence, reusing what the cache holds of it.
	 *
	 * @param tokens - The sequence's token ids, from 1 to `limit` of them
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code. An
	 * abort after the last block's check lets the forward complete and resolve with the logits.
	 * @returns A fresh array of `architecture.vocabulary` logits, the score of each token after `tokens`
	 */
	async predict(
		tokens: readonly number[],
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>> {
		this.#check(signal)
		if (!this.#tied) {
			const name = LLAMA_TENSORS['lm_head.weight']
			throw new LearnError(
				`The base stores its own output projection in ${renderQuoted(name)}; predict reads only a base whose output projection is its embedding.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const { architecture, limit } = this.#context
		const sequence = Array.from(tokens)
		checkForward(sequence, architecture.layers, architecture, limit)
		return this.#track(this.#predict(Array.from(this.#forwards), sequence, signal))
	}

	/**
	 * Generates token ids after a prompt, one at a time, over the cache.
	 *
	 * @param tokens - The prompt's token ids, from 1 to `limit` − 1 of them
	 * @param options - The sampler and the cap on new tokens
	 * @param signal - Cancels the generation; the pending `next()` then rejects with the `ABORT` code.
	 * An abort after a step's last block check lets that step yield its token, after which the next
	 * `next()` rejects, or return `end` for an end token.
	 * @returns A generator of each drawn token id, returning why the generation ended
	 */
	async *generate(
		tokens: readonly number[],
		options: GenerationOptions = {},
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		this.#check(signal, 'The generation')
		const { architecture, limit } = this.#context
		const sequence = Array.from(tokens)
		checkGeneration(sequence, options, architecture, limit)
		const end = Math.min(limit, sequence.length + (options.limit ?? limit))
		while (sequence.length < end) {
			const logits = await this.predict(sequence, signal)
			const token =
				options.sampler === undefined
					? (computeTopK(logits, 1)[0] ?? 0)
					: options.sampler.sample(logits)
			if (matchesOutOfVocabulary(token, architecture.vocabulary)) {
				throw new LearnError(
					`The sampler drew ${token}, which is no id of the ${architecture.vocabulary}-token vocabulary.`,
					{ code: 'ARGUMENT', context: { token } },
				)
			}
			if (this.#tokenizer.ends.includes(token)) return { reason: 'end' }
			sequence.push(token)
			yield token
			this.#check(signal, 'The generation')
		}
		return { reason: end === limit ? 'context' : 'limit' }
	}

	/** Waits for the forwards in flight, then destroys the executor; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		await this.#executor.destroy()
	}

	#check(signal: AbortSignal | undefined, subject = 'The forward'): void {
		checkDestroyed(this.#destroyed, 'The backbone')
		checkSignal(signal, subject)
	}

	// Holds a forward among those in flight until it settles, so later forwards and `destroy` wait.
	async #track(forward: Promise<Float32Array<ArrayBuffer>>): Promise<Float32Array<ArrayBuffer>> {
		this.#forwards.add(forward)
		try {
			return await forward
		} finally {
			this.#forwards.delete(forward)
		}
	}

	// Waits for every forward that arrived earlier, then checks the signal and `destroy`.
	async #follow(
		prior: ReadonlyArray<Promise<unknown>>,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await Promise.allSettled(prior)
		this.#check(signal)
	}

	// Runs a state cold from position 0. On a base of attention blocks alone it keeps the cached prefix
	// its rows rewrite with equal bits; on a base with delta blocks it leaves the list empty.
	async #embed(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		depth: number,
		signal: AbortSignal | undefined,
	): Promise<Float32Array<ArrayBuffer>> {
		await this.#follow(prior, signal)
		this.#cached = this.#mixers.has('delta')
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, tokens))
		await this.#forward(tokens, 0, depth, signal)
		return this.#pool(tokens.length)
	}

	// Runs every block over the tokens after the cached prefix, short of the last token, or, with
	// delta blocks, after a cached list the sequence extends and from position 0 otherwise; then
	// projects the last token into the logits.
	async #predict(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		signal: AbortSignal | undefined,
	): Promise<Float32Array<ArrayBuffer>> {
		await this.#follow(prior, signal)
		const cached = this.#cached
		const hybrid = this.#mixers.has('delta')
		const past = hybrid
			? cached.length < tokens.length && computeSharedPrefix(cached, tokens) === cached.length
				? cached.length
				: 0
			: Math.min(computeSharedPrefix(cached, tokens), tokens.length - 1)
		this.#cached = hybrid ? [] : tokens.slice(0, past)
		await this.#forward(tokens.slice(past), past, this.#context.architecture.layers, signal)
		this.#cached = tokens
		return this.#project(tokens.length - past)
	}

	// Runs tokens at positions `past` onward through `depth` blocks, yielding between blocks; a forward
	// from position 0 clears each block before it runs.
	async #forward(
		tokens: readonly number[],
		past: number,
		depth: number,
		signal: AbortSignal | undefined,
	): Promise<void> {
		const { dimension } = this.#context.architecture
		const residual = this.#layout.activations + this.#layout.residual
		for (const [index, token] of tokens.entries()) {
			this.#view.set(
				readEmbeddingRow(this.#context.memory, this.#weights.embedding, dimension, token),
				residual + index * dimension,
			)
		}
		for (const [layer, block] of this.#weights.blocks.slice(0, depth).entries()) {
			if (layer > 0) {
				await yieldTurn()
				this.#check(signal)
			}
			const mixer = this.#mixers.get(block.mixer)
			if (mixer === undefined) {
				throw new LearnError(`The backbone holds no ${block.mixer} mixer for block ${layer}.`, {
					code: 'ARGUMENT',
					context: { layer },
				})
			}
			if (past === 0) mixer.clear(layer)
			mixer.mix(layer, tokens.length, past)
			this.#add(tokens.length)
			this.#feed(block, tokens.length)
		}
	}

	// Runs one block's feed-forward half: normalize, project to gate and up, gate, project down, add.
	#feed(block: BlockLayout, count: number): void {
		const { dimension, width } = this.#context.architecture
		const { normed, gated, product } = this.#layout
		this.#normalize(block.feedforward, 0, count)
		for (const command of buildRunCommands(
			block.gate,
			dimension,
			normed,
			gated,
			2 * width,
			count,
		)) {
			this.#executor.multiply(command)
		}
		this.#executor.gate({ input: gated, output: product, width, count })
		for (const command of buildRunCommands(
			[block.down],
			width,
			product,
			normed,
			dimension,
			count,
		)) {
			this.#executor.multiply(command)
		}
		this.#add(count)
	}

	// Writes `count` residual rows from row `first`, RMS-normalized and scaled by the gain at a byte
	// offset, into the normed rows from row 0.
	#normalize(gain: number, first: number, count: number): void {
		const { dimension, epsilon } = this.#context.architecture
		const { activations, residual, normed } = this.#layout
		writeNormedRows(
			this.#view,
			gain / 4,
			activations + residual + first * dimension,
			activations + normed,
			count,
			dimension,
			epsilon,
		)
	}

	// Adds each token's normed row, which holds a projection's output, into its residual row.
	#add(count: number): void {
		const length = count * this.#context.architecture.dimension
		const view = this.#view
		const residual = this.#layout.activations + this.#layout.residual
		const normed = this.#layout.activations + this.#layout.normed
		for (let index = 0; index < length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (view[normed + index] ?? 0)
		}
	}

	// Averages the tokens' final-normalized residual rows, each rounded to single precision first.
	#pool(count: number): Float32Array<ArrayBuffer> {
		const { dimension, epsilon } = this.#context.architecture
		const view = this.#view
		const source = this.#layout.activations + this.#layout.residual
		const gain = this.#weights.norm / 4
		const scales = Array.from({ length: count }, (_, token) =>
			computeRowScale(view, source + token * dimension, dimension, epsilon),
		)
		return Float32Array.from({ length: dimension }, (_, lane) => {
			let sum = 0
			for (let token = 0; token < count; token += 1) {
				sum += Math.fround(
					(view[gain + lane] ?? 0) *
						(view[source + token * dimension + lane] ?? 0) *
						(scales[token] ?? 0),
				)
			}
			return sum / count
		})
	}

	// Final-normalizes the last of `count` residual rows into the first normed row, multiplies it by
	// the tied embedding into the logits row, and returns a copy of that row.
	#project(count: number): Float32Array<ArrayBuffer> {
		const { dimension, vocabulary } = this.#context.architecture
		const { activations, normed, logits } = this.#layout
		this.#normalize(this.#weights.norm, count - 1, 1)
		for (const command of buildRunCommands(
			[this.#weights.embedding],
			dimension,
			normed,
			logits,
			vocabulary,
			1,
		)) {
			this.#executor.multiply(command)
		}
		return this.#view.slice(activations + logits, activations + logits + vocabulary)
	}
}
