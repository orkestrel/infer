import type { EmitterInterface } from '@orkestrel/emitter'
import type {
	AdapterInterface,
	AdaptOptions,
	AdvanceResult,
	Architecture,
	BackboneEventMap,
	BackboneInterface,
	BackboneOptions,
	CacheSlot,
	DeltaState,
	Digest,
	DrafterInterface,
	DrafterResult,
	DraftProposal,
	ExecutorContext,
	ExecutorInterface,
	ForwardInterface,
	ForwardResult,
	GenerationOptions,
	GenerationReason,
	GenerationResult,
	PrefillResult,
	PrefixInput,
	RoundLayout,
	RoundResult,
	SamplerInterface,
	ScoreInput,
	ScoreResult,
	SectionInput,
	SectionInterface,
	SelectResult,
	SequenceEntry,
	TokenizerInterface,
} from '../types.js'
import { isFiniteNumber } from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import { ADVANCE_COUNT, ROUND_ROWS } from '../constants.js'
import { InferError } from '../errors.js'
import {
	checkAdapterBinding,
	checkBackboneOptions,
	checkCount,
	checkDestroyed,
	checkForward,
	checkGeneration,
	checkRound,
	checkSectionBinding,
	checkSignal,
	computeContextRound,
	computeSharedPrefix,
	computeTopK,
	countSequenceRows,
	matchesCount,
	matchesOutOfVocabulary,
	renderNumber,
	sumDrafterResults,
} from '../helpers.js'
import { KernelForward } from '../forwards/KernelForward.js'
import { Sampler } from '../samplers/Sampler.js'
import { isSelectForward } from '../validators.js'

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
 * `tokenizer`, and `tied` describe that base.
 *
 * Every forward runs through the options' `forward`, a `ForwardInterface`, which the backbone owns:
 * by default a `KernelForward` over `context`, `weights`, and `executor`, which runs the forward on
 * the CPU as its own remarks state. The backbone admits each call, picks the rows the caches already
 * hold, and sends the forward one `EmbedCommand`, `PredictCommand`, `RoundCommand`, or
 * `RestoreCommand`. Each `embed` runs a cold forward over the state's tokens from position 0, stops
 * after `depth` blocks, and pools the tokens' final-normalized rows. Each `predict` projects its last
 * row into the logits. Each `verify` runs the rows before its last `count` as `predict` runs them,
 * then the last `count` in one forward, and returns each one's final-normalized state and its
 * logits; the default forward writes them into the `RoundLayout` region after the weights, which
 * `createBackbone` sizes the memory for. Over a forward that leaves `verify` out, `verify` rejects
 * with the `UNSUPPORTED` code, and over one that leaves `verify` or `prefill` out, so does a
 * generation with a drafter.
 *
 * The backbone keeps the sequence its caches hold. On a base of attention blocks alone, a forward
 * runs every block over the rows after the prefix its sequence shares with the cached list, and over
 * its last row at least, and the backbone shortens the list before a forward writes rows it claims,
 * so an abort, a thread fault, or an `embed` leaves it claiming only rows that hold its sequence. A
 * delta block's window and matrices cannot return to an earlier position, so on a base with delta
 * blocks a forward continues a sequence the cached list is a proper prefix of, and runs every other
 * sequence from position 0, with one exception: after a `verify` that starts past row 0, which
 * copies the delta blocks' states before its last `count` rows and keeps those rows' projection
 * rows, the next forward whose
 * sequence leaves the cached list inside them writes the copy back, reruns the delta blocks'
 * convolution and delta rule over the rows it keeps, and continues from there. The list is empty
 * from before each forward until it resolves, so an abort, a thread fault, or an `embed` leaves the
 * next forward cold. A forward sets the list to its sequence once it resolves. Without a
 * drafter, or while the prompt holds an image embedding, each `generate` step is one `predict` over
 * the prompt and the tokens drawn so far, so the cache forwards the drawn token alone; with a
 * drafter over a prompt of token ids alone, a generation runs its prompt cold from position 0
 * through the forward's `prefill`, in one forward that keeps every row's state for the drafter, and
 * checks each step's proposals through `verify`. Either way a generation holds no forward between
 * its steps.
 *
 * A generation whose options carry a `shift` cuts its sequence once it fills `limit`, as
 * `ShiftOptions` states, and continues. On a base of attention blocks alone whose cached list holds
 * the sequence but its last token, the forward's `shift` drops the cut rows from the cache and turns
 * the later rows' keys, so the next step forwards the last token alone. On a base with delta blocks,
 * over a forward that leaves `shift` out, and after another call has run on the slot, the backbone
 * cuts the sequence alone, so the next step's forward runs what the cut sequence does not share with
 * the cached list: on a base with delta blocks, the whole cut sequence from position 0.
 *
 * The options' `slots` sets how many conversations' caches the backbone keeps. The forward's cache
 * holds one slot; each other slot is a copy the forward's `save` parked, with the sequence it holds.
 * A generation whose `slot` names a key that the forward's slot does not hold first parks that slot,
 * unless no key names it or its list is empty, then loads the key's parked copy, or starts the key
 * with an empty list. When the slots are all held, the parked slot used least recently is dropped
 * for the new key. With one slot, a new key takes the forward's slot with its rows, so the shared
 * prefix decides what it reuses, as it does for a call that names no key. A parked slot drops a
 * round's delta copy, so a rewind inside that round's rows runs from position 0.
 *
 * Calls run one at a time, in the order they arrive, because they share the memory's activation and
 * cache rows. Each forward checks its signal and `destroy` when its turn comes, and its command's
 * `check` checks them again where `ForwardInterface` states: the default forward yields to the host
 * between blocks and checks them, so an abort rejects with the `ABORT` code and a `destroy` with the
 * `DESTROYED` code at the next block. No check follows the last block's, so an abort that lands after
 * it lets the forward complete, and `predict` resolves with its logits. A generation checks them
 * again each time it resumes after a token. `destroy` waits for the forwards in flight, then
 * destroys the forward, then the executor, then the emitter.
 *
 * `emitter` carries the backbone's events, created over the options' `on` hooks and `error`
 * handler: a generation emits `token` once per token, before the generator yields it, on both its
 * paths. A listener's throw reaches the `error` handler and stops nothing.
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
	readonly #forward: ForwardInterface
	readonly #digest: Digest
	readonly #tokenizer: TokenizerInterface
	readonly #hybrid: boolean
	readonly #round: RoundLayout
	readonly #slots: number
	readonly #emitter: Emitter<BackboneEventMap>
	readonly #forwards = new Set<Promise<unknown>>()
	#cached: readonly SequenceEntry[] = []
	#state: DeltaState | undefined
	#key: string | undefined
	#parked: ReadonlyMap<string, CacheSlot> = new Map()
	#adapter: AdapterInterface | undefined
	#patch: SectionInterface | undefined
	#epoch = 0
	#destroyed = false

	/**
	 * Creates a backbone over an executor started on a context whose memory holds a base's weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code as `checkBackboneOptions` states, when the memory holds fewer
	 * bytes than the `weights` layout's `length`, for a `slots` that is no positive integer, or for
	 * an adapter with a non-finite scale; with the `BINDING` code when an initial adapter or section
	 * patch does not fit the base architecture or digest; and with the `UNSUPPORTED` code for more
	 * than one slot over a forward that leaves `save` or `load` out, an active initial adapter over a
	 * forward that leaves `adapt` out, or an initial section patch over a forward that leaves
	 * `section` out.
	 *
	 * @param options - The context the executor started on, where the base's weights sit in its
	 * memory, the started executor, which the backbone then owns, the digest and the tokenizer of the
	 * base file, whether the base ties its output projection to its embedding, the forward seam,
	 * which the backbone then owns, an optional initial LoRA adapter, an optional initial full-rank
	 * section patch, the event hooks and their error handler, and the most cache slots it keeps.
	 * Default forward: a `KernelForward` over the context, the weights, and the executor. Default
	 * slots: 1.
	 */
	constructor(options: BackboneOptions) {
		checkBackboneOptions(options)
		const { context, weights, executor, digest, tokenizer, adapter, patch, pager } = options
		const slots = options.slots ?? 1
		checkCount(slots, 'A backbone', 'slots')
		const bytes = context.memory.buffer.byteLength
		if (bytes < weights.length) {
			throw new InferError(
				`A backbone refuses its weights: the memory holds ${bytes} bytes, fewer than the ${weights.length} its weight layout places.`,
				{ code: 'ARGUMENT', context: { bytes, needed: weights.length } },
			)
		}
		if (adapter !== undefined) {
			if (!isFiniteNumber(adapter.scale)) {
				throw new InferError(
					`A backbone adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
					{ code: 'ARGUMENT', context: { scale: adapter.scale } },
				)
			}
			checkAdapterBinding(adapter, context.architecture, digest)
		}
		if (patch !== undefined) {
			checkSectionBinding(patch, context.architecture, digest)
		}
		const forward =
			options.forward ??
			new KernelForward({
				context,
				weights,
				executor,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
				...(pager === undefined ? {} : { pager }),
			})
		if (slots > 1 && (forward.save === undefined || forward.load === undefined)) {
			throw new InferError(
				`A backbone keeps ${slots} cache slots only over a forward that saves and loads its cache, and its forward leaves save or load out; load it with one slot, or on a forward that saves and loads, such as the default KernelForward.`,
				{ code: 'UNSUPPORTED', context: { slots } },
			)
		}
		if (adapter !== undefined && adapter.scale !== 0 && forward.adapt === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support adapters; use a forward that implements adapt, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (patch !== undefined && forward.section === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support section patches; use a forward that implements section, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		this.#context = context
		this.#executor = executor
		this.#forward = forward
		this.#slots = slots
		this.#digest = digest
		this.#tokenizer = tokenizer
		this.#hybrid = weights.blocks.some((block) => block.mixer === 'delta')
		this.#round = computeContextRound(context, weights.length)
		this.#adapter = adapter
		this.#patch = patch
		this.#emitter = new Emitter<BackboneEventMap>(options)
	}

	get architecture(): Architecture {
		return this.#context.architecture
	}

	get emitter(): EmitterInterface<BackboneEventMap> {
		return this.#emitter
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

	get adapter(): AdapterInterface | undefined {
		return this.#adapter
	}

	get patch(): SectionInterface | undefined {
		return this.#patch
	}

	/**
	 * Binds, rescales, or clears the active LoRA adapter on this backbone, serialized behind in-flight
	 * forwards, clearing cached KV/delta/parked slots whenever `(adapter?.digest, scale)` changes.
	 *
	 * @remarks
	 * Rejects with `DESTROYED` after `destroy`, `ABORT` when `options.signal` aborts, `ARGUMENT`
	 * when the scale is non-finite, `BINDING` when the adapter does not fit the backbone's
	 * architecture or digest, and `UNSUPPORTED` when an active adapter is requested over a forward
	 * that leaves `adapt` out.
	 *
	 * @param adapter - The LoRA adapter to bind, or undefined to clear
	 * @param options - Optional scale override and abort signal
	 */
	async adapt(adapter?: AdapterInterface, options?: AdaptOptions): Promise<void> {
		this.#check(options?.signal, 'The adapter switch')
		if (options?.scale !== undefined && !isFiniteNumber(options.scale)) {
			throw new InferError(
				`A backbone adapter needs a finite scale; it received ${renderNumber(options.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: options.scale } },
			)
		}
		const scale = options?.scale ?? adapter?.scale
		if (adapter !== undefined) {
			if (!isFiniteNumber(scale)) {
				throw new InferError(
					`A backbone adapter needs a finite scale; it received ${renderNumber(scale)}.`,
					{ code: 'ARGUMENT', context: { scale } },
				)
			}
			checkAdapterBinding(adapter, this.#context.architecture, this.#digest)
			if (scale !== 0 && this.#forward.adapt === undefined) {
				throw new InferError(
					'The backbone runs over a forward seam that does not support adapters; use a forward that implements adapt, such as the default KernelForward.',
					{ code: 'UNSUPPORTED' },
				)
			}
		}
		const next =
			adapter === undefined
				? undefined
				: scale === undefined || scale === adapter.scale
					? adapter
					: adapter.scaled(scale)
		return this.#track(this.#adapt(Array.from(this.#forwards), next, options?.signal))
	}

	/**
	 * Binds or clears an immutable full-rank section patch on this backbone, serialized behind
	 * in-flight forwards, clearing cached KV, delta, and parked slots whenever the active patch
	 * digest changes.
	 *
	 * @remarks
	 * Rejects with `DESTROYED` after `destroy`, `ABORT` when `options.signal` aborts, `BINDING`
	 * when the patch does not fit the backbone's architecture or digest, and `UNSUPPORTED` when an
	 * active patch is requested over a forward that leaves `section` out.
	 *
	 * @param patch - The section patch to bind, or undefined to clear
	 * @param options - Optional abort signal
	 */
	async section(patch?: SectionInterface, options?: SectionInput): Promise<void> {
		this.#check(options?.signal, 'The section patch switch')
		if (patch !== undefined) {
			checkSectionBinding(patch, this.#context.architecture, this.#digest)
			if (this.#forward.section === undefined) {
				throw new InferError(
					'The backbone runs over a forward seam that does not support section patches; use a forward that implements section, such as the default KernelForward.',
					{ code: 'UNSUPPORTED' },
				)
			}
		}
		return this.#track(this.#section(Array.from(this.#forwards), patch, options?.signal))
	}

	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position natural
	 * log-probabilities over a sequence, excluding tokens before `options.prompt`.
	 *
	 * @param sequence - The token ids and optional prompt image embeddings, filling 2 to `limit` rows
	 * @param options - Optional prompt boundary (default `1`) and abort signal
	 * @returns The mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	async score(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult> {
		const signal = options?.signal
		const entries = this.#admit(sequence, signal)
		const total = countSequenceRows(entries)
		const prompt = options?.prompt ?? 1
		if (!matchesCount(prompt, 1) || prompt >= total) {
			throw new InferError(
				`A score needs a positive integer prompt boundary below the sequence's ${total} rows; it received ${String(prompt)}.`,
				{ code: 'ARGUMENT', context: { prompt, rows: total } },
			)
		}
		let cursor = 0
		for (let index = 0; index < entries.length; index += 1) {
			const entry = entries[index]
			if (entry === undefined) continue
			if (typeof entry === 'number') {
				cursor += 1
				continue
			}
			const span = entry.grid.columns * entry.grid.rows
			if (cursor + span > prompt) {
				throw new InferError(
					'A score evaluates next-token targets; every entry at or after options.prompt must be a token id.',
					{ code: 'ARGUMENT', context: { prompt, row: cursor } },
				)
			}
			cursor += span
		}
		if (this.#forward.score === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support score; use a forward that implements score, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return this.#track(this.#score(Array.from(this.#forwards), entries, prompt, signal))
	}

	/**
	 * Computes mean-pooled prefix embeddings for every prefix `tokens[0..t]` at `options.depth` in a
	 * single causal forward pass.
	 *
	 * @param tokens - The token ids, from 1 to `limit`
	 * @param options - Optional layer depth (default `architecture.layers`) and abort signal
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 */
	async prefixes(
		tokens: Uint32Array | readonly number[],
		options?: PrefixInput,
	): Promise<Float32Array> {
		const signal = options?.signal
		this.#check(signal)
		const depth = options?.depth ?? this.#context.architecture.layers
		const list = Array.from(tokens)
		checkForward(list, depth, this.#context.architecture, this.#context.limit)
		if (this.#forward.prefixes === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support prefixes; use a forward that implements prefixes, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return this.#track(
			this.#prefixes(Array.from(this.#forwards), Uint32Array.from(list), list, depth, signal),
		)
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
		return this.#track(this.#predict(Array.from(this.#forwards), entries, signal, undefined))
	}

	/**
	 * Predicts the final state and the next-token logits at each of a sequence's last `count` rows in
	 * one forward, reusing what the cache holds of the rows before them.
	 *
	 * @remarks
	 * Rejects with the `UNSUPPORTED` code over a forward that runs no rounds.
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
		return this.#queueRound(sequence, count, signal, undefined)
	}

	/**
	 * Generates token ids after a prompt, one at a time, over the cache.
	 *
	 * @param prompt - The prompt's token ids and image embeddings, filling 1 to `limit` − 1 cache rows
	 * @param options - The sampler, the cap on new tokens, the drafter, the conversation's slot key,
	 * and the context shift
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
		const { sampler, drafter, slot, shift } = options
		const sequence = Array.from(prompt)
		checkGeneration(sequence, options, architecture, limit)
		// Holds the generation's start, its last token's time, and its token count; a local, since
		// concurrent generations interleave.
		const clock =
			this.#emitter.count('metric') > 0 ? Float64Array.of(performance.now(), 0, 0) : undefined
		if (slot !== undefined && typeof slot !== 'string') {
			throw new InferError(
				`A generation's slot is the key of its conversation, a string; it is of type ${typeof slot}.`,
				{ code: 'ARGUMENT', context: { slot: typeof slot } },
			)
		}
		if (drafter !== undefined && drafter.base !== this.#digest) {
			throw new InferError(
				`The drafter proposes for the base ${drafter.base}; this backbone runs ${this.#digest}.`,
				{ code: 'BINDING', context: { base: drafter.base, digest: this.#digest } },
			)
		}
		if (
			drafter !== undefined &&
			(this.#forward.verify === undefined || this.#forward.prefill === undefined)
		) {
			this.#refuse()
		}
		const room = limit - (countSequenceRows(sequence) - sequence.length)
		const tokens = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
		if (shift !== undefined) {
			const keep = shift.keep ?? 0
			const discard = shift.discard ?? 1
			if (!matchesCount(keep, 0) || !matchesCount(discard, 1)) {
				throw new InferError(
					`A generation's shift keeps a non-negative integer of rows and drops a positive integer of them; it keeps ${keep} and drops ${shift.discard ?? 'half the rest'}.`,
					{ code: 'ARGUMENT', context: { keep, discard } },
				)
			}
			if (drafter !== undefined || tokens.length < sequence.length) {
				throw new InferError(
					`A generation shifts its context only without a drafter and over a prompt of token ids alone, as llama.cpp's server turns its shift off with a projector loaded; this one ${drafter === undefined ? 'holds an image embedding' : 'has a drafter'}.`,
					{ code: 'UNSUPPORTED' },
				)
			}
		}
		if (drafter !== undefined && tokens.length === sequence.length) {
			const end = Math.min(room, sequence.length + (options.limit ?? limit))
			return yield* this.#accept(tokens, drafter, sampler, end, signal, slot, clock)
		}
		// The sampler's history: the prompt's token ids and every token drawn, which a shift keeps.
		const history = Array.from(tokens)
		const total = tokens.length + (options.limit ?? Number.POSITIVE_INFINITY)
		for (;;) {
			const full = sequence.length >= room
			if (full && shift === undefined) return { reason: 'context' }
			if (history.length >= total) return { reason: 'limit' }
			if (full) {
				// As llama.cpp's `pre_decode` shifts: the cache holds every row but the last token's.
				const keep = Math.max(0, Math.min(limit - 4, shift?.keep ?? 0))
				const left = sequence.length - 1 - keep
				const discard = Math.min(
					Math.max(0, shift?.discard ?? Math.floor(left / 2)),
					Math.max(0, left - 1),
				)
				if (discard === 0) return { reason: 'context' }
				await this.#track(
					this.#shift(Array.from(this.#forwards), sequence, keep, discard, signal, slot),
				)
				sequence.splice(keep, discard)
			}
			const entries = this.#admit(sequence, signal)
			const pickLimit = !isSelectForward(this.#forward)
				? undefined
				: sampler === undefined
					? 1
					: sampler instanceof Sampler
						? sampler.limit
						: undefined
			const advanceCount =
				pickLimit === 1 &&
				isSelectForward(this.#forward) &&
				this.#forward.advance !== undefined &&
				!sequence.some((entry) => typeof entry !== 'number') &&
				this.#cached.length === sequence.length - 1 &&
				this.#cached.length >= 1 &&
				(slot === undefined || slot === this.#key || this.#slots === 1)
					? Math.min(ADVANCE_COUNT, total - history.length, room - sequence.length)
					: 1
			if (advanceCount >= 2) {
				const generationEpoch = this.#epoch
				const advanced = await this.#track(
					this.#advanceTokens(Array.from(this.#forwards), entries, advanceCount, signal, slot),
				)
				for (let idx = 0; idx < advanced.ids.length; idx += 1) {
					if (idx > 0 && this.#epoch !== generationEpoch) break
					const token =
						sampler instanceof Sampler
							? sampler.select({
									ids: advanced.ids.subarray(idx, idx + 1),
									logits: advanced.logits.subarray(idx, idx + 1),
								})
							: (advanced.ids[idx] ?? 0)
					if (matchesOutOfVocabulary(token, architecture.vocabulary)) {
						throw new InferError(
							`The sampler drew ${token}, which is no id of the ${architecture.vocabulary}-token vocabulary.`,
							{ code: 'ARGUMENT', context: { token } },
						)
					}
					if (this.#tokenizer.ends.includes(token)) return { reason: 'end' }
					sequence.push(token)
					history.push(token)
					this.#emitter.emit('token', token)
					if (clock !== undefined) this.#mark(clock)
					yield token
					this.#check(signal, 'The generation')
				}
				continue
			}
			const token =
				pickLimit !== undefined
					? await this.#pick(Array.from(this.#forwards), entries, pickLimit, sampler, signal, slot)
					: this.#draw(
							await this.#track(this.#predict(Array.from(this.#forwards), entries, signal, slot)),
							history,
							sampler,
						)
			if (this.#tokenizer.ends.includes(token)) return { reason: 'end' }
			sequence.push(token)
			history.push(token)
			this.#emitter.emit('token', token)
			if (clock !== undefined) this.#mark(clock)
			yield token
			this.#check(signal, 'The generation')
		}
	}

	/**
	 * Waits for the forwards in flight, then drops the parked slots and destroys the forward and the
	 * executor; a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		this.#parked = new Map()
		try {
			await this.#forward.destroy()
		} finally {
			await this.#executor.destroy().finally(() => this.#emitter.destroy())
		}
	}

	#check(signal: AbortSignal | undefined, subject = 'The forward'): void {
		checkDestroyed(this.#destroyed, 'The backbone')
		checkSignal(signal, subject)
	}

	// Refuses a verification round, and a generation with a drafter, over a forward that runs no rounds
	// or no prefill, naming what it leaves out.
	#refuse(): never {
		const missing = (['verify', 'prefill'] as const).filter(
			(method) => this.#forward[method] === undefined,
		)
		throw new InferError(
			`The backbone's forward leaves out ${missing.join(' and ')}: verify needs the forward's verify, and a generation with a drafter needs its verify and prefill; generate without a drafter, or load the backbone on a forward that implements both, such as the default KernelForward.`,
			{ code: 'UNSUPPORTED' },
		)
	}

	// Draws one token from next-token logits with the sampler, handed a copy of the history, since a
	// drafted generation's history is the sequence it extends; or takes the highest logit. Refuses a
	// draw outside the vocabulary.
	#draw(logits: Float32Array, history: readonly number[], sampler?: SamplerInterface): number {
		const { vocabulary } = this.#context.architecture
		const token =
			sampler === undefined
				? (computeTopK(logits, 1)[0] ?? 0)
				: sampler.sample(logits, sampler instanceof Sampler ? history : Array.from(history))
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		return token
	}

	// Generates with a drafter: runs the prompt through the forward's `prefill` in one forward, so
	// every row's state reaches the drafter, then checks each step's drawn token and proposals.
	async *#accept(
		sequence: number[],
		drafter: DrafterInterface,
		sampler: SamplerInterface | undefined,
		end: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
		clock: Float64Array | undefined,
	): AsyncGenerator<number, GenerationResult> {
		const { limit } = this.#context
		const steps: DrafterResult[] = []
		const entries = this.#admit(sequence, signal)
		const opening = await this.#track(
			this.#prefill(Array.from(this.#forwards), entries, signal, key),
		)
		const states = opening.states.slice(0, -1)
		const first = [this.#draw(opening.logits, sequence, sampler)]
		const reason = yield* this.#settle(
			sequence,
			states,
			first,
			opening.states.slice(-1),
			end,
			signal,
			clock,
		)
		if (reason !== undefined) return { reason, drafter: sumDrafterResults(steps) }
		while (sequence.length < end) {
			const room = Math.min(drafter.count, end - sequence.length - 1)
			const fits = room > 0 && sequence.length + drafter.count - 1 <= limit
			const distribute = sampler?.distribute?.bind(sampler)
			const couple = sampler?.couple?.bind(sampler)
			const draft = drafter.draft?.bind(drafter)
			const coupled =
				sampler !== undefined &&
				(sampler.temperature ?? 0) > 0 &&
				distribute !== undefined &&
				sampler.draw !== undefined &&
				couple !== undefined &&
				draft !== undefined
			const begun = clock !== undefined && fits ? performance.now() : 0
			if (coupled) {
				const proposals = fits
					? (await draft(sequence, states, sampler, signal)).slice(0, room)
					: []
				if (clock !== undefined && fits) {
					this.#emitter.emit('metric', 'draft', performance.now() - begun)
				}
				const [samples, rows, accepted] = await this.#stepCoupled(
					sequence,
					proposals,
					sampler,
					distribute,
					couple,
					signal,
					key,
				)
				steps.push({ accepted, generated: proposals.length })
				const settled = yield* this.#settle(sequence, states, samples, rows, end, signal, clock)
				if (settled !== undefined) return { reason: settled, drafter: sumDrafterResults(steps) }
				continue
			}
			const proposals = fits ? (await drafter.propose(sequence, states, signal)).slice(0, room) : []
			if (clock !== undefined && fits) {
				this.#emitter.emit('metric', 'draft', performance.now() - begun)
			}
			const [samples, rows] = await this.#step(sequence, proposals, sampler, signal, key)
			steps.push({
				accepted: samples.filter((token, index) => token === proposals[index]).length,
				generated: proposals.length,
			})
			const settled = yield* this.#settle(sequence, states, samples, rows, end, signal, clock)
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
		key: string | undefined,
	): Promise<readonly [samples: readonly number[], states: readonly Float32Array[]]> {
		const chunk = proposals.slice(0, ROUND_ROWS - 1)
		const selection =
			isSelectForward(this.#forward) &&
			(sampler === undefined || (sampler instanceof Sampler && sampler.limit === 1))
				? 1
				: undefined
		const round = await this.#queueRound(
			[...sequence, ...chunk],
			chunk.length + 1,
			signal,
			key,
			selection,
		)
		const samples =
			round.selections !== undefined
				? this.#walkSelections(round.selections, proposals.slice(0, chunk.length + 1), sampler)
				: this.#walk(round.logits, proposals.slice(0, chunk.length + 1), sequence, sampler)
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
			key,
		)
		return [
			[...samples, ...more],
			[...states, ...rows],
		]
	}

	// Draws from device-selected candidates at each checked position while proposals match and are not end tokens.
	#walkSelections(
		selections: readonly SelectResult[],
		proposals: readonly number[],
		sampler: SamplerInterface | undefined,
	): readonly number[] {
		const [top, ...later] = selections
		if (top === undefined) return []
		const token = sampler instanceof Sampler ? sampler.select(top) : (top.ids[0] ?? 0)
		const { vocabulary } = this.#context.architecture
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		const [proposal, ...rest] = proposals
		if (token !== proposal || this.#tokenizer.ends.includes(token)) return [token]
		return [token, ...this.#walkSelections(later, rest, sampler)]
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

	// Checks coupled draft proposals in chunks through #queueRound, accepting or rejecting through
	// maximal coupling while preserving exact marginal target probabilities.
	async #stepCoupled(
		sequence: readonly number[],
		proposals: readonly DraftProposal[],
		sampler: SamplerInterface,
		distribute: NonNullable<SamplerInterface['distribute']>,
		couple: NonNullable<SamplerInterface['couple']>,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<
		readonly [samples: readonly number[], states: readonly Float32Array[], accepted: number]
	> {
		const chunk = proposals.slice(0, ROUND_ROWS - 1)
		const round = await this.#queueRound(
			[...sequence, ...chunk.map((item) => item.token)],
			chunk.length + 1,
			signal,
			key,
		)
		const [samples, accepted] = this.#walkCoupled(
			round.logits,
			proposals.slice(0, chunk.length + 1),
			sequence,
			sampler,
			distribute,
			couple,
		)
		const states = round.states.slice(0, samples.length)
		const last = samples.at(-1) ?? -1
		const holds =
			samples.length === chunk.length + 1 &&
			accepted === chunk.length + 1 &&
			!this.#tokenizer.ends.includes(last)
		if (!holds) return [samples, states, accepted]
		const [more, rows, moreAccepted] = await this.#stepCoupled(
			[...sequence, ...samples],
			proposals.slice(chunk.length + 1),
			sampler,
			distribute,
			couple,
			signal,
			key,
		)
		return [[...samples, ...more], [...states, ...rows], accepted + moreAccepted]
	}

	// Walks one verified chunk's target logits with Doeblin–Thorisson maximal coupling.
	#walkCoupled(
		logits: readonly Float32Array[],
		proposals: readonly DraftProposal[],
		history: readonly number[],
		sampler: SamplerInterface,
		distribute: NonNullable<SamplerInterface['distribute']>,
		couple: NonNullable<SamplerInterface['couple']>,
	): readonly [samples: readonly number[], accepted: number] {
		const [row, ...later] = logits
		if (row === undefined) return [[], 0]
		const [proposal, ...rest] = proposals
		if (proposal === undefined) {
			return [[this.#draw(row, history, sampler)], 0]
		}
		const target = distribute(row, history)
		const [token, matched] = couple(target, proposal)
		const { vocabulary } = this.#context.architecture
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		if (!matched || this.#tokenizer.ends.includes(token)) return [[token], matched ? 1 : 0]
		const [tail, accepted] = this.#walkCoupled(
			later,
			rest,
			[...history, token],
			sampler,
			distribute,
			couple,
		)
		return [[token, ...tail], 1 + accepted]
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
		clock: Float64Array | undefined,
	): AsyncGenerator<number, GenerationReason | undefined> {
		for (const [index, token] of samples.entries()) {
			if (this.#tokenizer.ends.includes(token)) return 'end'
			sequence.push(token)
			states.push(rows[index] ?? new Float32Array())
			this.#emitter.emit('token', token)
			if (clock !== undefined) this.#mark(clock)
			yield token
			this.#check(signal, 'The generation')
			if (sequence.length >= end) return end === this.#context.limit ? 'context' : 'limit'
		}
		return undefined
	}

	// Reports a yielded token's time to a `metric` listener: `first` since the generation began for its
	// first token, `decode` since the token before for every later one, and moves the clock on.
	#mark(clock: Float64Array): void {
		const now = performance.now()
		const count = clock[2] ?? 0
		const since = (count === 0 ? clock[0] : clock[1]) ?? now
		this.#emitter.emit('metric', count === 0 ? 'first' : 'decode', now - since)
		clock[1] = now
		clock[2] = count + 1
	}

	// Refuses a sequence the forward cannot run, and returns the caller's sequence as a copy.
	#admit(sequence: readonly SequenceEntry[], signal: AbortSignal | undefined): SequenceEntry[] {
		this.#check(signal)
		const { architecture, limit } = this.#context
		const entries = Array.from(sequence)
		checkForward(entries, architecture.layers, architecture, limit)
		return entries
	}

	// Admits a verification round's sequence and count, refusing a forward that runs no rounds, and
	// queues the round on the slot a key names.
	#queueRound(
		sequence: readonly SequenceEntry[],
		count: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
		selection?: number,
	): Promise<RoundResult> {
		const entries = this.#admit(sequence, signal)
		if (this.#forward.verify === undefined) this.#refuse()
		checkRound(entries, count, this.#context.memory, this.#round)
		return this.#track(
			this.#verify(Array.from(this.#forwards), entries, count, signal, key, selection),
		)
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

	// Switches or clears the active adapter after earlier forwards settle, clearing cached KV, delta,
	// and parked slot state whenever `(adapter?.digest, scale)` changes.
	async #adapt(
		prior: ReadonlyArray<Promise<unknown>>,
		next: AdapterInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const same = this.#adapter?.digest === next?.digest && this.#adapter?.scale === next?.scale
		if (this.#forward.adapt !== undefined) {
			await this.#forward.adapt(next === undefined ? {} : { adapter: next, scale: next.scale })
		}
		if (!same) {
			this.#epoch += 1
			this.#cached = []
			this.#state = undefined
			this.#parked = new Map()
			this.#key = undefined
		}
		this.#adapter = next
	}

	// Switches or clears the active section patch after earlier forwards settle, clearing cached KV,
	// delta, and parked slot state whenever the patch digest changes.
	async #section(
		prior: ReadonlyArray<Promise<unknown>>,
		next: SectionInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const same = this.#patch?.digest === next?.digest
		if (this.#forward.section !== undefined) {
			await this.#forward.section(next === undefined ? {} : { patch: next })
		}
		if (!same) {
			this.#epoch += 1
			this.#cached = []
			this.#state = undefined
			this.#parked = new Map()
			this.#key = undefined
		}
		this.#patch = next
	}

	// Evaluates teacher-forced cross-entropy loss and logprobs cold from position 0.
	async #score(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		prompt: number,
		signal: AbortSignal | undefined,
	): Promise<ScoreResult> {
		await this.#follow(prior, signal)
		this.#state = undefined
		this.#cached = this.#hybrid
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, sequence))
		const run = this.#forward.score
		if (run === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support score; use a forward that implements score, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return run.call(this.#forward, { sequence, prompt, check: () => this.#check(signal) })
	}

	// Computes single-pass mean-pooled prefix embeddings cold from position 0.
	async #prefixes(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: Uint32Array,
		list: readonly number[],
		depth: number,
		signal: AbortSignal | undefined,
	): Promise<Float32Array> {
		await this.#follow(prior, signal)
		this.#state = undefined
		this.#cached = this.#hybrid
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, list))
		const run = this.#forward.prefixes
		if (run === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support prefixes; use a forward that implements prefixes, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return run.call(this.#forward, { tokens, depth, check: () => this.#check(signal) })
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
		this.#cached = this.#hybrid
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, tokens))
		return this.#forward.embed({ tokens, depth, check: () => this.#check(signal) })
	}

	// Runs every block over the rows the slot a key names does not hold, selects top-k candidates on
	// the device, and draws one token id without reading back the full vocabulary.
	async #pick(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		limit: number,
		sampler: SamplerInterface | undefined,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<number> {
		const top = await this.#track(this.#selectTop(prior, sequence, limit, signal, key))
		const { vocabulary } = this.#context.architecture
		const token = sampler instanceof Sampler ? sampler.select(top) : (top.ids[0] ?? 0)
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		return token
	}

	// Runs multiple consecutive greedy decode tokens in one `advance` submission when supported.
	async #advanceTokens(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		count: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<AdvanceResult> {
		await this.#follow(prior, signal)
		await this.#select(key)
		const past = await this.#rewind(sequence, 1)
		if (!isSelectForward(this.#forward) || this.#forward.advance === undefined) {
			throw new InferError('The forward seam supports no device-side unrolled advance.', {
				code: 'UNSUPPORTED',
			})
		}
		if (past < 1 || past !== sequence.length - 1) {
			const rows = sequence.length - past
			const metered = this.#emitter.count('metric') > 0
			const begun = metered ? performance.now() : 0
			const single = await this.#forward.select({
				sequence,
				past,
				limit: 1,
				check: () => this.#check(signal),
			})
			if (metered) this.#rate(rows, begun)
			this.#cached = sequence
			return {
				ids: Uint32Array.of(single.ids[0] ?? 0),
				logits: Float32Array.of(single.logits[0] ?? 0),
			}
		}
		const result = await this.#forward.advance({
			sequence,
			past,
			count,
			check: () => this.#check(signal),
		})
		this.#cached = [...sequence, ...Array.from(result.ids.subarray(0, result.ids.length - 1))]
		return result
	}

	// Runs device-side top-k selection on a forward seam that implements `SelectForwardInterface`.
	async #selectTop(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		limit: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<SelectResult> {
		await this.#follow(prior, signal)
		await this.#select(key)
		const past = await this.#rewind(sequence, 1)
		if (!isSelectForward(this.#forward)) {
			throw new InferError('The forward seam supports no device-side top-k selection.', {
				code: 'UNSUPPORTED',
			})
		}
		const metered = this.#emitter.count('metric') > 0
		const begun = metered ? performance.now() : 0
		const result = await this.#forward.select({
			sequence,
			past,
			limit,
			check: () => this.#check(signal),
		})
		if (metered) this.#rate(countSequenceRows(sequence) - past, begun)
		this.#cached = sequence
		return result
	}

	// Runs every block over the rows the slot a key names does not hold, then projects the last row
	// into the logits.
	async #predict(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<Float32Array<ArrayBuffer>> {
		await this.#follow(prior, signal)
		await this.#select(key)
		const past = await this.#rewind(sequence, 1)
		const metered = this.#emitter.count('metric') > 0
		const begun = metered ? performance.now() : 0
		const logits = await this.#forward.predict({
			sequence,
			past,
			check: () => this.#check(signal),
		})
		if (metered) this.#rate(countSequenceRows(sequence) - past, begun)
		this.#cached = sequence
		return logits
	}

	// Runs the rows before the last `count` as a predict does, then the last `count` rows in one
	// round, and keeps the round's delta state for the next rewind.
	async #verify(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		count: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
		selection?: number,
	): Promise<RoundResult> {
		await this.#follow(prior, signal)
		await this.#select(key)
		const past = await this.#rewind(sequence, count)
		const round =
			(await this.#forward.verify?.({
				sequence,
				past,
				count,
				...(selection === undefined ? {} : { selection }),
				check: () => this.#check(signal),
			})) ?? this.#refuse()
		this.#cached = sequence
		this.#state = round.state
		return round.selections === undefined
			? { states: round.states, logits: round.logits }
			: { states: round.states, logits: round.logits, selections: round.selections }
	}

	// Runs a drafted generation's prompt cold from position 0 through the forward's prefill, which
	// keeps every row's state, and sets the cached list to the prompt once it resolves.
	async #prefill(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<PrefillResult> {
		await this.#follow(prior, signal)
		await this.#select(key)
		this.#state = undefined
		this.#cached = []
		const metered = this.#emitter.count('metric') > 0
		const begun = metered ? performance.now() : 0
		const opening =
			(await this.#forward.prefill?.({
				sequence,
				past: 0,
				check: () => this.#check(signal),
			})) ?? this.#refuse()
		if (metered) this.#rate(countSequenceRows(sequence), begun)
		this.#cached = sequence
		return opening
	}

	// Drops a generation's cache rows `keep` to before `keep + discard` through the forward's `shift`,
	// which moves the later rows down and turns their keys, when the base has attention blocks alone,
	// the forward shifts, and the cached list holds the sequence but its last token. Otherwise it
	// leaves the list as it is, so the next forward reruns what the cut sequence does not share with it.
	async #shift(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		keep: number,
		discard: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		await this.#select(key)
		const held = sequence.slice(0, -1)
		const cached = this.#cached
		if (
			this.#hybrid ||
			this.#forward.shift === undefined ||
			cached.length !== held.length ||
			computeSharedPrefix(cached, held) !== held.length
		) {
			return
		}
		this.#cached = held.slice(0, keep)
		await this.#forward.shift({ keep, discard, rows: held.length })
		this.#cached = [...held.slice(0, keep), ...held.slice(keep + discard)]
	}

	// Moves the slot a key names into the forward's cache before a forward runs on it. With one slot,
	// the key takes the forward's slot, rows and all. With more, it parks the forward's slot when a key
	// names it and its list holds rows, first dropping the parked slot used least recently when every
	// slot would be held, then loads the key's parked copy, or leaves the list empty for the key.
	async #select(key: string | undefined): Promise<void> {
		if (key === undefined || key === this.#key) return
		if (this.#slots === 1) {
			this.#key = key
			return
		}
		const live = this.#key
		const cached = this.#cached
		const target = this.#parked.get(key)
		const others = Array.from(this.#parked).filter(([held]) => held !== key)
		const parks = live !== undefined && cached.length > 0
		const oldest = Math.min(...others.map(([, slot]) => slot.order))
		const kept =
			others.length + (parks ? 1 : 0) >= this.#slots
				? others.filter(([, slot]) => slot.order !== oldest)
				: others
		const cache = parks
			? await this.#forward.save?.({ rows: countSequenceRows(cached) })
			: undefined
		const order = 1 + Math.max(0, ...kept.map(([, slot]) => slot.order))
		this.#parked = new Map<string, CacheSlot>([
			...kept,
			...(live === undefined || cache === undefined
				? []
				: [[live, { cached, cache, order }] as const]),
		])
		this.#key = key
		this.#state = undefined
		this.#cached = []
		if (target === undefined) return
		await this.#forward.load?.({ state: target.cache })
		this.#cached = target.cached
	}

	// Picks the first row a forward over a sequence runs, leaving `need` rows at its end to run, and
	// sets the cached list to what that forward leaves claimed. On a base with delta blocks it has the
	// forward write a round's copy back and rerun the rows it keeps when the sequence leaves the list
	// inside them.
	async #rewind(sequence: readonly SequenceEntry[], need: number): Promise<number> {
		const cached = this.#cached
		const state = this.#state
		this.#state = undefined
		const shared = computeSharedPrefix(cached, sequence)
		const bound = sequence.length - need
		if (!this.#hybrid) {
			this.#cached = sequence.slice(0, Math.min(shared, bound))
			return countSequenceRows(this.#cached)
		}
		this.#cached = []
		if (shared === cached.length && cached.length <= bound) return countSequenceRows(cached)
		const kept = countSequenceRows(sequence.slice(0, Math.min(shared, bound)))
		if (state === undefined || kept < state.past || this.#forward.restore === undefined) return 0
		const metered = this.#emitter.count('metric') > 0
		const begun = metered ? performance.now() : 0
		await this.#forward.restore({ state, count: kept - state.past })
		if (metered) this.#emitter.emit('metric', 'restore', performance.now() - begun)
		return kept
	}

	// Reports a forward's prompt rate to a `metric` listener as `prefill`, in rows per second, when it
	// ran more than one row over a measurable time.
	#rate(rows: number, begun: number): void {
		const elapsed = performance.now() - begun
		if (rows > 1 && elapsed > 0) this.#emitter.emit('metric', 'prefill', (rows * 1000) / elapsed)
	}
}
