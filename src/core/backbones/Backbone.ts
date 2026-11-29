import type {
	Architecture,
	BackboneInterface,
	BackboneOptions,
	BlockLayout,
	BlockMixer,
	DeltaState,
	Digest,
	DrafterInterface,
	DrafterResult,
	ExecutorContext,
	ExecutorInterface,
	ForwardResult,
	GenerationOptions,
	GenerationReason,
	GenerationResult,
	MemoryLayout,
	MixerInterface,
	RoundLayout,
	SamplerInterface,
	SequenceEntry,
	TokenizerInterface,
	WeightLayout,
} from '../types.js'
import { LLAMA_TENSORS, ROUND_ROWS } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildRunCommands,
	checkBackboneOptions,
	checkDestroyed,
	checkForward,
	checkGeneration,
	checkRound,
	checkSignal,
	computeMemoryLayout,
	computeRotaryPositions,
	computeRoundLayout,
	computeRowScale,
	computeSharedPrefix,
	computeTopK,
	copyDeltaState,
	countSequenceRows,
	matchesOutOfVocabulary,
	renderQuoted,
	restoreDeltaState,
	sumDrafterResults,
	writeNormedRows,
	writeSequenceRows,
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
 * A forward runs a sequence's rows into cache rows `past` onward: each token id's embedding row and
 * each image token's row stand in the residual rows, and each row turns by its `RotaryPosition`, as
 * `computeRotaryPositions` places it. Per block, it runs the mixer the block's layout names (an
 * `AttentionMixer` or a `DeltaMixer`, one of each the architecture's blocks run), the residual sum,
 * the feed-forward normalization, the fused gate and up projection, the SiLU gate, the down
 * projection, and the residual sum. A forward from position 0 first clears each block it runs. The
 * executor runs the projections, the attention pass, the convolution, the delta rule, and the SiLU
 * gate, whose exponential is `exponentiate` in the strict mode and `Math.exp` in the fast mode; the
 * calling thread runs the rest in double precision, storing each element in single precision. Both
 * modes read the rotary table `computeRotaryTable` builds with the host's `Math.cos` and `Math.sin`,
 * and a delta block's softplus reads the host's `Math.log1p`.
 *
 * Each `embed` runs a cold forward over the state's tokens from position 0, stops after `depth`
 * blocks, applies the final normalization to each token, and averages the tokens. Each `predict`
 * applies the final normalization to its last row and multiplies it by the embedding into the
 * logits row. Each `verify` runs the rows before its last `count` as `predict` runs them, then the
 * last `count` in one forward, and writes each one's final-normalized state and its logits into the
 * `RoundLayout` region after the weights, which `createBackbone` sizes the memory for.
 *
 * The backbone keeps the sequence its caches hold. On a base of attention blocks alone, a forward
 * runs every block over the rows after the prefix its sequence shares with the cached list, and over
 * its last row at least, and the backbone shortens the list before a forward writes rows it claims,
 * so an abort, a thread fault, or an `embed` leaves it claiming only rows that hold its sequence. A
 * delta block's window and matrices cannot return to an earlier position, so on a base with delta
 * blocks a forward continues a sequence the cached list is a proper prefix of, and runs every other
 * sequence from position 0, with one exception: after a `verify`, which copies the delta blocks'
 * states before its last `count` rows and keeps those rows' projection rows, the next forward whose
 * sequence leaves the cached list inside them writes the copy back, reruns the delta blocks'
 * convolution and delta rule over the rows it keeps, and continues from there. The list is empty
 * from before each forward until its last block, so an abort, a thread fault, or an `embed` leaves
 * the next forward cold. A forward sets the list to its sequence after its last block. Without a
 * drafter, or while the prompt holds an image embedding, each `generate` step is one `predict` over
 * the prompt and the tokens drawn so far, so the cache forwards the drawn token alone; with a
 * drafter over a prompt of token ids alone, a generation checks its prompt's rows and each step's
 * proposals through `verify`. Either way a generation holds no forward between its steps.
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
	readonly #round: RoundLayout
	readonly #weights: WeightLayout
	readonly #mixers: ReadonlyMap<BlockMixer, MixerInterface>
	readonly #view: Float32Array
	readonly #forwards = new Set<Promise<unknown>>()
	#cached: readonly SequenceEntry[] = []
	#state: DeltaState | undefined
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
		this.#round = computeRoundLayout(context.architecture, weights.length)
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
	 * @param sequence - The sequence's token ids and image embeddings, filling 1 to `limit` cache rows
	 * and ending with a token id
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code. An
	 * abort after the last block's check lets the forward complete and resolve with the logits.
	 * @returns A fresh array of `architecture.vocabulary` logits, the score of each token after the
	 * sequence
	 */
	async predict(
		sequence: readonly SequenceEntry[],
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>> {
		const entries = this.#admit(sequence, signal)
		return this.#track(this.#predict(Array.from(this.#forwards), entries, signal))
	}

	/**
	 * Predicts the final state and the next-token logits at each of a sequence's last `count` rows in
	 * one forward, reusing what the cache holds of the rows before them.
	 *
	 * @param sequence - The sequence's token ids and image embeddings, as `predict` takes them
	 * @param count - The number of rows at the end of the sequence to check, from 1 to `ROUND_ROWS`,
	 * each a token id
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code
	 * @returns Each checked row's final state and logits, in order, each a fresh array
	 */
	async verify(
		sequence: readonly SequenceEntry[],
		count: number,
		signal?: AbortSignal,
	): Promise<ForwardResult> {
		const entries = this.#admit(sequence, signal)
		checkRound(entries, count, this.#context.memory, this.#round)
		return this.#track(this.#verify(Array.from(this.#forwards), entries, count, signal))
	}

	/**
	 * Generates token ids after a prompt, one at a time, over the cache.
	 *
	 * @param prompt - The prompt's token ids and image embeddings, filling 1 to `limit` − 1 cache rows
	 * @param options - The sampler, the cap on new tokens, and the drafter
	 * @param signal - Cancels the generation; the pending `next()` then rejects with the `ABORT` code.
	 * An abort after a step's last block check lets that step yield its token, after which the next
	 * `next()` rejects, or return `end` for an end token.
	 * @returns A generator of each drawn token id, returning why the generation ended
	 */
	async *generate(
		prompt: readonly SequenceEntry[],
		options: GenerationOptions = {},
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		this.#check(signal, 'The generation')
		const { architecture, limit } = this.#context
		const { sampler, drafter } = options
		const sequence = Array.from(prompt)
		checkGeneration(sequence, options, architecture, limit)
		if (drafter !== undefined && drafter.base !== this.#digest) {
			throw new LearnError(
				`The drafter proposes for the base ${drafter.base}; this backbone runs ${this.#digest}.`,
				{ code: 'BINDING', context: { base: drafter.base, digest: this.#digest } },
			)
		}
		const room = limit - (countSequenceRows(sequence) - sequence.length)
		const end = Math.min(room, sequence.length + (options.limit ?? limit))
		const tokens = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
		if (drafter !== undefined && tokens.length === sequence.length) {
			return yield* this.#accept(tokens, drafter, sampler, end, signal)
		}
		while (sequence.length < end) {
			const logits = await this.predict(sequence, signal)
			const token = this.#draw(
				logits,
				sequence.filter((entry) => typeof entry === 'number'),
				sampler,
			)
			if (this.#tokenizer.ends.includes(token)) return { reason: 'end' }
			sequence.push(token)
			yield token
			this.#check(signal, 'The generation')
		}
		return { reason: end === room ? 'context' : 'limit' }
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

	// Draws one token from next-token logits with the sampler, or takes the highest logit, refusing a
	// draw outside the vocabulary.
	#draw(logits: Float32Array, history: readonly number[], sampler?: SamplerInterface): number {
		const { vocabulary } = this.#context.architecture
		const token =
			sampler === undefined ? (computeTopK(logits, 1)[0] ?? 0) : sampler.sample(logits, history)
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new LearnError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		return token
	}

	// Generates with a drafter: checks the prompt's rows through `verify`, `ROUND_ROWS` at a time, so
	// every row's state reaches the drafter, then checks each step's drawn token and proposals.
	async *#accept(
		sequence: number[],
		drafter: DrafterInterface,
		sampler: SamplerInterface | undefined,
		end: number,
		signal: AbortSignal | undefined,
	): AsyncGenerator<number, GenerationResult> {
		const { limit } = this.#context
		const states: Float32Array[] = []
		const steps: DrafterResult[] = []
		const head = ROUND_ROWS * Math.floor((sequence.length - 1) / ROUND_ROWS)
		const stops = Array.from({ length: head / ROUND_ROWS }, (_, chunk) => (chunk + 1) * ROUND_ROWS)
		for (const stop of stops) {
			const chunk = await this.verify(sequence.slice(0, stop), ROUND_ROWS, signal)
			states.push(...chunk.states)
		}
		const opening = await this.verify(sequence, sequence.length - head, signal)
		states.push(...opening.states.slice(0, -1))
		const logits = opening.logits.at(-1) ?? new Float32Array()
		const first = [this.#draw(logits, sequence, sampler)]
		const reason = yield* this.#settle(
			sequence,
			states,
			first,
			opening.states.slice(-1),
			end,
			signal,
		)
		if (reason !== undefined) return { reason, drafter: sumDrafterResults(steps) }
		while (sequence.length < end) {
			const room = Math.min(drafter.count, end - sequence.length - 1)
			const fits = room > 0 && sequence.length + drafter.count - 1 <= limit
			const proposals = fits ? (await drafter.propose(sequence, states, signal)).slice(0, room) : []
			const [samples, rows] = await this.#step(sequence, proposals, sampler, signal)
			steps.push({
				accepted: samples.filter((token, index) => token === proposals[index]).length,
				generated: proposals.length,
			})
			const settled = yield* this.#settle(sequence, states, samples, rows, end, signal)
			if (settled !== undefined) return { reason: settled, drafter: sumDrafterResults(steps) }
		}
		return { reason: end === limit ? 'context' : 'limit', drafter: sumDrafterResults(steps) }
	}

	// Checks a sequence's last token and the proposals after it `ROUND_ROWS` rows at a time, drawing
	// at each position in turn while the proposals hold, and returns the draws with the state of the
	// row before each.
	async #step(
		sequence: readonly number[],
		proposals: readonly number[],
		sampler: SamplerInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<readonly [samples: readonly number[], states: readonly Float32Array[]]> {
		const chunk = proposals.slice(0, ROUND_ROWS - 1)
		const round = await this.verify([...sequence, ...chunk], chunk.length + 1, signal)
		const samples = this.#walk(
			round.logits,
			proposals.slice(0, chunk.length + 1),
			sequence,
			sampler,
		)
		const states = round.states.slice(0, samples.length)
		const last = samples.at(-1) ?? -1
		const holds =
			samples.length === chunk.length + 1 &&
			last === proposals[chunk.length] &&
			!this.#tokenizer.ends.includes(last)
		if (!holds) return [samples, states]
		const [more, rows] = await this.#step(
			[...sequence, ...samples],
			proposals.slice(chunk.length + 1),
			sampler,
			signal,
		)
		return [
			[...samples, ...more],
			[...states, ...rows],
		]
	}

	// Draws at each checked position in turn, from the history and the draws before it, while each
	// draw equals the proposal at its position and is no end token, and returns the draws.
	#walk(
		logits: readonly Float32Array[],
		proposals: readonly number[],
		history: readonly number[],
		sampler: SamplerInterface | undefined,
	): readonly number[] {
		const [row, ...later] = logits
		if (row === undefined) return []
		const token = this.#draw(row, history, sampler)
		const [proposal, ...rest] = proposals
		if (token !== proposal || this.#tokenizer.ends.includes(token)) return [token]
		return [token, ...this.#walk(later, rest, [...history, token], sampler)]
	}

	// Yields each draw after the sequence, with the state of the row before it, until an end token,
	// the cap, or the limit, and returns the generation's reason when it ends.
	async *#settle(
		sequence: number[],
		states: Float32Array[],
		samples: readonly number[],
		rows: readonly Float32Array[],
		end: number,
		signal: AbortSignal | undefined,
	): AsyncGenerator<number, GenerationReason | undefined> {
		for (const [index, token] of samples.entries()) {
			if (this.#tokenizer.ends.includes(token)) return 'end'
			sequence.push(token)
			states.push(rows[index] ?? new Float32Array())
			yield token
			this.#check(signal, 'The generation')
			if (sequence.length >= end) return end === this.#context.limit ? 'context' : 'limit'
		}
		return undefined
	}

	// Refuses a projection through an untied base and a sequence the forward cannot run, and returns
	// the caller's sequence as a copy.
	#admit(sequence: readonly SequenceEntry[], signal: AbortSignal | undefined): SequenceEntry[] {
		this.#check(signal)
		if (!this.#tied) {
			const name = LLAMA_TENSORS['lm_head.weight']
			throw new LearnError(
				`The base stores its own output projection in ${renderQuoted(name)}; predict reads only a base whose output projection is its embedding.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const { architecture, limit } = this.#context
		const entries = Array.from(sequence)
		checkForward(entries, architecture.layers, architecture, limit)
		return entries
	}

	// Holds a forward among those in flight until it settles, so later forwards and `destroy` wait.
	async #track<T>(forward: Promise<T>): Promise<T> {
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
		this.#state = undefined
		this.#cached = this.#mixers.has('delta')
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, tokens))
		await this.#forward(tokens, 0, tokens.length, depth, signal, false)
		return this.#pool(tokens.length)
	}

	// Runs every block over the rows the cache does not hold, then projects the last row into the
	// logits.
	async #predict(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		signal: AbortSignal | undefined,
	): Promise<Float32Array<ArrayBuffer>> {
		await this.#follow(prior, signal)
		const past = this.#rewind(sequence, 1)
		const rows = countSequenceRows(sequence)
		await this.#forward(sequence, past, rows, this.#context.architecture.layers, signal, false)
		this.#cached = sequence
		return this.#project(rows - past)
	}

	// Runs the rows before the last `count` as a predict does, copies the delta blocks' states, then
	// runs the last `count` rows in one forward that keeps their projection rows, and gathers each
	// one's final state and logits.
	async #verify(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		count: number,
		signal: AbortSignal | undefined,
	): Promise<ForwardResult> {
		await this.#follow(prior, signal)
		const { architecture, memory } = this.#context
		const past = this.#rewind(sequence, count)
		const rows = countSequenceRows(sequence)
		const mark = rows - count
		if (past < mark) await this.#forward(sequence, past, mark, architecture.layers, signal, false)
		const hybrid = this.#mixers.has('delta')
		const state = hybrid ? copyDeltaState(memory, architecture, this.#layout, mark) : undefined
		await this.#forward(sequence, mark, rows, architecture.layers, signal, hybrid)
		this.#cached = sequence
		this.#state = state
		return this.#gather(count)
	}

	// Picks the first row a forward over a sequence runs, leaving `need` rows at its end to run, and
	// sets the cached list to what that forward leaves claimed. On a base with delta blocks it writes
	// a round's copy back and reruns the rows it keeps when the sequence leaves the list inside them.
	#rewind(sequence: readonly SequenceEntry[], need: number): number {
		const cached = this.#cached
		const state = this.#state
		this.#state = undefined
		const shared = computeSharedPrefix(cached, sequence)
		const bound = sequence.length - need
		if (!this.#mixers.has('delta')) {
			this.#cached = sequence.slice(0, Math.min(shared, bound))
			return countSequenceRows(this.#cached)
		}
		this.#cached = []
		if (shared === cached.length && cached.length <= bound) return countSequenceRows(cached)
		const kept = countSequenceRows(sequence.slice(0, Math.min(shared, bound)))
		if (state === undefined || kept < state.past) return 0
		const { architecture, memory } = this.#context
		restoreDeltaState(memory, architecture, this.#layout, state)
		this.#replay(kept - state.past)
		return kept
	}

	// Reruns every block's state over the first `count` rows the last round kept.
	#replay(count: number): void {
		for (const [layer, block] of this.#weights.blocks.entries()) {
			this.#mixers.get(block.mixer)?.replay(layer, count)
		}
	}

	// Runs rows `from` to before `to` of a sequence through `depth` blocks, yielding between blocks; a
	// forward from position 0 clears each block before it runs.
	async #forward(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		depth: number,
		signal: AbortSignal | undefined,
		keep: boolean,
	): Promise<void> {
		const { dimension } = this.#context.architecture
		const count = to - from
		const residual = this.#layout.activations + this.#layout.residual
		writeSequenceRows(
			this.#context.memory,
			this.#weights.embedding,
			dimension,
			sequence,
			from,
			to,
			residual,
		)
		const positions = computeRotaryPositions(sequence).slice(from, to)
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
			if (from === 0) mixer.clear(layer)
			mixer.mix(layer, count, from, positions, keep)
			this.#add(count)
			this.#feed(block, count)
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

	// Final-normalizes the first `count` residual rows into the round's state rows, multiplies them by
	// the tied embedding into the round's logits rows, and returns a copy of each row.
	#gather(count: number): ForwardResult {
		const { dimension, vocabulary } = this.#context.architecture
		const { activations, normed } = this.#layout
		const states = this.#round.states / 4
		const logits = this.#round.logits / 4
		const view = this.#view
		this.#normalize(this.#weights.norm, 0, count)
		view.copyWithin(states, activations + normed, activations + normed + count * dimension)
		for (const command of buildRunCommands(
			[this.#weights.embedding],
			dimension,
			normed,
			logits - activations,
			vocabulary,
			count,
		)) {
			this.#executor.multiply(command)
		}
		return {
			states: Array.from({ length: count }, (_, row) =>
				view.slice(states + row * dimension, states + (row + 1) * dimension),
			),
			logits: Array.from({ length: count }, (_, row) =>
				view.slice(logits + row * vocabulary, logits + (row + 1) * vocabulary),
			),
		}
	}
}
