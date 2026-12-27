import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type {
	AdapterInterface,
	AdaptOptions,
	AdvanceResult,
	Architecture,
	BackboneEventMap,
	BackboneInterface,
	BackboneOptions,
	CacheFormat,
	CacheSnapshot,
	CacheState,
	DeltaSnapshot,
	DeltaSnapshotFormat,
	DeltaState,
	DeviceReading,
	Digest,
	DrafterInterface,
	DrafterResult,
	DraftInput,
	DraftProposal,
	DraftRound,
	DraftVerdict,
	ExecutorContext,
	ExecutorInterface,
	ForwardInterface,
	ForwardResult,
	GenerationOptions,
	GenerationReason,
	GenerationResult,
	MaskInterface,
	MaskState,
	MatrixLayout,
	PrefillResult,
	PrefixInput,
	RoundLayout,
	RoundResult,
	SamplerInterface,
	SamplerOptions,
	SaveInput,
	ScoreInput,
	ScoreResult,
	SectionInput,
	SectionInterface,
	SelectCommand,
	SelectForwardInterface,
	SelectResult,
	SequenceEntry,
	SharedEmbedding,
	TokenConfidence,
	TokenDistribution,
	TokenizerInterface,
	WeightLayout,
} from '../types.js'
import type { OptionFieldsFor } from '@orkestrel/contract'
import {
	defaultOption,
	isArrayBuffer,
	isBoolean,
	isFiniteNumber,
	isFunction,
	isNonNegativeInteger,
	isNumber,
	isObject,
	isRecord,
	isString,
	literalOf,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	ADVANCE_COUNT,
	BATCH_BLOCK,
	BINDING_BUDGET,
	DELTA_FORMATS,
	DRAFT_COUNT,
	DRAFT_SPARSE_LIMIT,
	ROUND_ROWS,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	checkAdapterBinding,
	checkBackboneOptions,
	checkCount,
	checkDestroyed,
	checkForward,
	checkGeneration,
	checkRound,
	checkSamplerOptions,
	checkSectionBinding,
	checkSignal,
	computeBindingKey,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeContextRound,
	computeDeltaCount,
	computeDeltaSnapshotBytes,
	computeDeltaStateSizes,
	computeMixers,
	computePrefixStamp,
	computeRoundSeed,
	computeSharedPrefix,
	computeTokenConfidence,
	computeTopK,
	countSequenceRows,
	decodeDeltaSnapshot,
	encodeDeltaSnapshot,
	matchesCount,
	matchesOutOfVocabulary,
	readCacheRow,
	readSharedEmbedding,
	renderNumber,
	resolveSelectAdjustment,
	sumDrafterResults,
	writeCacheRow,
	writeSharedEmbedding,
} from '../helpers.js'
import { isExpertPager } from '../validators.js'
import { KernelForward } from '../forwards/KernelForward.js'
import { Sampler } from '../samplers/Sampler.js'
import { isCacheFormat, isPositiveInteger, isSelectForward } from '../validators.js'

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
 * The options' `prefixes` sets how many prefix snapshots the backbone keeps, each a copy the
 * forward's `save` took of a token-id prefix's rows, which rests exact in both kernel modes. A
 * generation without a drafter whose options carry a `prefix` takes the counts it names in
 * ascending order, each at most all the prompt's rows but the last: it runs the rows up to the
 * first count and keeps their copy, continues to the next, and so on, leaving out a count whose
 * rows hold an image embedding and, of more counts than `prefixes`, all but the longest. A `load`
 * keeps no snapshot, because a cache snapshot's tokens hold an image's rows as zero ids; its rows
 * serve the slot it writes alone, and a prefix a generation keeps over them runs from row 0 or a
 * kept snapshot, wherever that slot moves. A forward whose sequence starts with a snapshot's token
 * ids, past what the cached list, a round's copy, or a draft checkpoint keeps of it, loads the
 * longest such snapshot and runs the rows after it, so a base with delta blocks reuses a shared
 * system prompt across conversations that diverge after it, and a conversation's next step
 * forwards the rows after the boundary its last step kept. No generation forwards a row before
 * the longest held snapshot its prompt starts with: a count no snapshot holds keeps none while a
 * longer held snapshot starts the prompt. Such a count keeps none either while the slot's rows
 * start the prompt and run past it, where the generation's first forward continues those rows, as
 * it does for a base with delta blocks only when the prompt holds them all; the count is kept the
 * next time a generation runs through its rows. A count that ends where that first forward would
 * start keeps the copy of the rows the slot holds, with no forward: on a base with delta blocks,
 * only when the slot holds no row past the count. Snapshots serve every slot. A snapshot is used
 * when a generation names its boundary or a forward's sequence loads it; a load that only starts
 * the capture of a longer count is no use. When the snapshots are all held, the one used least
 * recently is dropped, so naming a boundary in each generation is how a caller keeps it. A change
 * of adapter or section patch drops them all, as `destroy` does.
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
	static readonly #packedCache = Symbol.for('@orkestrel/infer:packedCache')
	static readonly #unpacked = new WeakMap<
		object,
		readonly [keys: readonly Float32Array[], values: readonly Float32Array[]]
	>()
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #forward: ForwardInterface
	readonly #digest: Digest
	readonly #tokenizer: TokenizerInterface
	readonly #hybrid: boolean
	readonly #round: RoundLayout
	readonly #slots: number
	readonly #capacity: number
	readonly #bindings: number
	readonly #budget: number
	readonly #emitter: Emitter<BackboneEventMap>
	readonly #forwards = new Set<Promise<unknown>>()
	#cached: readonly SequenceEntry[] = []
	#snapshots: ReadonlyArray<{
		readonly cached: readonly SequenceEntry[]
		readonly rows: number
		readonly format: CacheFormat
		readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
		readonly delta?: DeltaSnapshot
		readonly bytes: number
		readonly order: number
	}> = []
	#settled: readonly number[] = []
	#checkpoint: { readonly cached: readonly number[]; readonly cache: CacheState } | undefined
	#state: DeltaState | undefined
	#key: string | undefined
	#loaded = false
	#parked: ReadonlyMap<
		string,
		{
			readonly cached: readonly SequenceEntry[]
			readonly rows: number
			readonly format: CacheFormat
			readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
			readonly delta?: DeltaSnapshot
			readonly bytes: number
			readonly order: number
		}
	> = new Map()
	readonly #bag = new Map<
		string,
		{
			readonly parked: ReadonlyMap<
				string,
				{
					readonly cached: readonly SequenceEntry[]
					readonly rows: number
					readonly format: CacheFormat
					readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
					readonly delta?: DeltaSnapshot
					readonly bytes: number
					readonly order: number
				}
			>
			readonly snapshots: ReadonlyArray<{
				readonly cached: readonly SequenceEntry[]
				readonly rows: number
				readonly format: CacheFormat
				readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
				readonly delta?: DeltaSnapshot
				readonly bytes: number
				readonly order: number
			}>
			readonly live?: {
				readonly cached: readonly SequenceEntry[]
				readonly rows: number
				readonly format: CacheFormat
				readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
				readonly delta?: DeltaSnapshot
				readonly bytes: number
				readonly order: number
			}
			readonly liveKey?: string
			readonly liveLoaded: boolean
			readonly order: number
		}
	>()
	#slotOrder = 0
	#bagOrder = 0
	#adapter: AdapterInterface | undefined
	#patch: SectionInterface | undefined
	#epoch = 0
	#destroyed = false

	/**
	 * Creates a backbone over an executor started on a context whose memory holds a base's weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code as `checkBackboneOptions` states, when the memory holds fewer
	 * bytes than the `weights` layout's `length`, for a `slots` that is no positive integer, a
	 * `prefixes` that is no non-negative integer, or an adapter with a non-finite scale; with the
	 * `BINDING` code when an initial adapter or section patch does not fit the base architecture or
	 * digest; and with the `UNSUPPORTED` code for more than one slot or any prefix snapshot over a
	 * forward that leaves `save` or `load` out, an active initial adapter over a forward that leaves
	 * `adapt` out, or an initial section patch over a forward that leaves `section` out.
	 *
	 * @param options - The context the executor started on, where the base's weights sit in its
	 * memory, the started executor, which the backbone then owns, the digest and the tokenizer of the
	 * base file, whether the base ties its output projection to its embedding, the forward seam,
	 * which the backbone then owns, an optional initial LoRA adapter, an optional initial full-rank
	 * section patch, the event hooks and their error handler, the most cache slots it keeps, and the
	 * most prefix snapshots it keeps. Default forward: a `KernelForward` over the context, the
	 * weights, and the executor. Default slots: 1. Default prefixes: 0.
	 */
	constructor(options: BackboneOptions) {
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
					(value): value is WeightLayout =>
						isObject(value) &&
						'embedding' in value &&
						'blocks' in value &&
						'norm' in value &&
						'length' in value,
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
				tokenizer: requiredOption(
					(value): value is TokenizerInterface =>
						isObject(value) && 'ends' in value && 'bytes' in value,
				),
				tied: requiredOption(isBoolean),
				forward: optionalOption(
					(value): value is ForwardInterface =>
						isObject(value) && 'predict' in value && 'embed' in value,
				),
				on: optionalOption((value): value is EmitterHooks<BackboneEventMap> => isRecord(value)),
				error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
				slots: defaultOption(isNumber, 1),
				prefixes: defaultOption(isNumber, 0),
				bindings: defaultOption(isNumber, 1),
				budget: defaultOption(isNumber, BINDING_BUDGET),
				adapter: optionalOption(
					(value): value is AdapterInterface =>
						isObject(value) &&
						'digest' in value &&
						'family' in value &&
						'scale' in value &&
						'pairs' in value,
				),
				patch: optionalOption(
					(value): value is SectionInterface =>
						isObject(value) &&
						'digest' in value &&
						'family' in value &&
						'entries' in value &&
						'entry' in value,
				),
				pager: optionalOption(isExpertPager),
			} satisfies OptionFieldsFor<BackboneOptions>,
			{
				door: 'Backbone',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkBackboneOptions(options)
					}
					const cause = optionFaultToError(fault, 'Backbone')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkBackboneOptions(candidate)
				},
			},
		)
		const {
			context,
			weights,
			executor,
			digest,
			tokenizer,
			slots,
			prefixes,
			bindings,
			budget,
			adapter,
			patch,
			pager,
		} = resolved
		checkCount(slots, 'A backbone', 'slots')
		checkCount(bindings, 'A backbone', 'bindings')
		checkCount(budget, 'A backbone', 'budget')
		if (!matchesCount(prefixes, 0)) {
			throw new InferError(
				`A backbone needs a non-negative integer prefixes; ${renderNumber(prefixes)} is not one.`,
				{ code: 'ARGUMENT', context: { prefixes } },
			)
		}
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
			resolved.forward ??
			new KernelForward({
				context,
				weights,
				executor,
				...pickDefined({ adapter, patch, pager }),
			})
		if (slots > 1 && (forward.save === undefined || forward.load === undefined)) {
			throw new InferError(
				`A backbone keeps ${slots} cache slots only over a forward that saves and loads its cache, and its forward leaves save or load out; load it with one slot, or on a forward that saves and loads, such as the default KernelForward.`,
				{ code: 'UNSUPPORTED', context: { slots } },
			)
		}
		if (prefixes > 0 && (forward.save === undefined || forward.load === undefined)) {
			throw new InferError(
				`A backbone keeps ${prefixes} prefix snapshots only over a forward that saves and loads its cache, and its forward leaves save or load out; load it with no prefixes, or on a forward that saves and loads, such as the default KernelForward.`,
				{ code: 'UNSUPPORTED', context: { prefixes } },
			)
		}
		if (bindings > 1 && (forward.save === undefined || forward.load === undefined)) {
			throw new InferError(
				`A backbone keeps ${bindings} parked bindings only over a forward that saves and loads its cache, and its forward leaves save or load out; load it with one binding, or on a forward that saves and loads, such as the default KernelForward.`,
				{ code: 'UNSUPPORTED', context: { bindings } },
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
		// `createBackbone` binds a handle to a context whose memory its device forward never reads. The
		// backbone then keeps the context's shape over an empty memory, and the handle's embedding.
		const released = readSharedEmbedding(context)
		const round = computeContextRound(context, weights.length)
		this.#context =
			released === undefined
				? context
				: {
						memory: new WebAssembly.Memory({ initial: 0, maximum: 0 }),
						strict: context.strict,
						architecture: context.architecture,
						limit: context.limit,
						...pickDefined({ offset: context.offset }),
					}
		this.#executor = executor
		this.#forward = forward
		this.#slots = slots
		this.#capacity = prefixes
		this.#bindings = bindings
		this.#budget = budget
		this.#digest = digest
		this.#tokenizer = tokenizer
		this.#hybrid = weights.blocks.some((block) => block.mixer === 'delta')
		this.#round = released === undefined ? round : { ...round, length: 0 }
		this.#adapter = adapter
		this.#patch = patch
		this.#emitter = new Emitter<BackboneEventMap>(
			pickDefined({ on: resolved.on, error: resolved.error }),
		)
		this.#share(
			released?.embedding ?? weights.embedding,
			released === undefined ? context : released.context,
			readSharedEmbedding(forward),
		)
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

	get device(): DeviceReading | undefined {
		return this.#forward.device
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
	 * Drops the adapter weights this backbone's forward keeps resident for the named digests,
	 * serialized behind in-flight forwards, without changing the active binding or any cached state.
	 *
	 * @remarks
	 * Resolves without work for no digests and over a forward that leaves `evict` out. Rejects with
	 * `DESTROYED` after `destroy`.
	 *
	 * @param digests - The digests of the adapters to drop
	 */
	async evict(digests: readonly Digest[]): Promise<void> {
		this.#check(undefined)
		if (digests.length === 0 || this.#forward.evict === undefined) return
		return this.#track(this.#evict(Array.from(this.#forwards), Array.from(digests)))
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
	 * the context shift, and the counts of prompt rows to keep as prefix snapshots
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
		const { sampler, mask, drafter, slot, shift } = options
		const sequence = Array.from(prompt)
		checkGeneration(sequence, options, architecture, limit)
		if (drafter !== undefined && mask !== undefined) {
			throw new InferError('A masked generation runs without a drafter.', { code: 'UNSUPPORTED' })
		}
		const maskState: { current: MaskState | undefined } = { current: mask?.clear() }
		// Holds the generation's start, its last drawn token's time, and its drawn count; a local, since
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
		// A snapshot keys token ids alone, so a count whose rows hold an image embedding keeps none, and
		// of more counts than the backbone keeps snapshots, the longest are kept. Each capture
		// continues from the one before it.
		const image = sequence.findIndex((entry) => typeof entry !== 'number')
		const named = options.prefix ?? []
		const counts =
			drafter === undefined && this.#capacity > 0
				? [
						...new Set(
							(typeof named === 'number' ? [named] : named).map((count) =>
								Math.min(count, sequence.length - 1),
							),
						),
					]
						.filter((count) => count > 0 && (image < 0 || count <= image))
						.toSorted((left, right) => left - right)
						.slice(-this.#capacity)
				: []
		for (const count of counts) {
			await this.#track(
				this.#capture(Array.from(this.#forwards), tokens.slice(0, count), sequence, signal, slot),
			)
		}
		// The sampler's history: the prompt's token ids and every token drawn, which a shift keeps.
		const history = Array.from(tokens)
		const total = tokens.length + (options.limit ?? Number.POSITIVE_INFINITY)
		// The ids the mask forces before a forward reads the prompt; that forward's return releases them.
		const held: number[] = []
		for (;;) {
			const forced = maskState.current === undefined ? undefined : mask?.force?.(maskState.current)
			if (forced !== undefined && forced.length > 0) {
				for (let index = 0; index < forced.length; index += 1) {
					const fullNow = sequence.length >= room
					if (fullNow && shift === undefined) {
						yield* this.#release(held, signal)
						return { reason: 'context' }
					}
					if (history.length >= total) {
						yield* this.#release(held, signal)
						return { reason: 'limit' }
					}
					if (fullNow) {
						const keep = Math.max(0, Math.min(limit - 4, shift?.keep ?? 0))
						const left = sequence.length - 1 - keep
						const discard = Math.min(
							Math.max(0, shift?.discard ?? Math.floor(left / 2)),
							Math.max(0, left - 1),
						)
						if (discard === 0) {
							yield* this.#release(held, signal)
							return { reason: 'context' }
						}
						await this.#track(
							this.#shift(Array.from(this.#forwards), sequence, keep, discard, signal, slot),
						)
						sequence.splice(keep, discard)
					}
					const token = forced[index]
					if (token === undefined) break
					if (matchesOutOfVocabulary(token, architecture.vocabulary)) {
						throw new InferError(
							`The mask forced ${token}, which is no id of the ${architecture.vocabulary}-token vocabulary.`,
							{ code: 'ARGUMENT', context: { token } },
						)
					}
					if (mask !== undefined && maskState.current !== undefined) {
						maskState.current = mask.advance(maskState.current, token)
					}
					if (this.#tokenizer.ends.includes(token)) {
						yield* this.#release(held, signal)
						return { reason: 'end' }
					}
					// Every id generated so far is held only until the first forward returns.
					const opening = held.length === history.length - tokens.length
					sequence.push(token)
					history.push(token)
					if (opening) {
						held.push(token)
						continue
					}
					this.#emitter.emit('token', token, true)
					yield token
					this.#check(signal, 'The generation')
				}
				continue
			}
			const full = sequence.length >= room
			if (full && shift === undefined) {
				yield* this.#release(held, signal)
				return { reason: 'context' }
			}
			if (history.length >= total) {
				yield* this.#release(held, signal)
				return { reason: 'limit' }
			}
			if (full) {
				// As llama.cpp's `pre_decode` shifts: the cache holds every row but the last token's.
				const keep = Math.max(0, Math.min(limit - 4, shift?.keep ?? 0))
				const left = sequence.length - 1 - keep
				const discard = Math.min(
					Math.max(0, shift?.discard ?? Math.floor(left / 2)),
					Math.max(0, left - 1),
				)
				if (discard === 0) {
					yield* this.#release(held, signal)
					return { reason: 'context' }
				}
				await this.#track(
					this.#shift(Array.from(this.#forwards), sequence, keep, discard, signal, slot),
				)
				sequence.splice(keep, discard)
			}
			const entries = this.#admit(sequence, signal)
			const masked =
				mask !== undefined && maskState.current !== undefined && !maskState.current.free
			const maskBitset =
				masked && mask !== undefined && maskState.current !== undefined
					? mask.bitset?.(maskState.current, architecture.vocabulary)
					: undefined
			const adjustment = resolveSelectAdjustment(
				sampler !== undefined && typeof sampler.select === 'function' ? sampler.options : undefined,
			)
			const plain = adjustment.bias === undefined && adjustment.penalty === undefined
			// A selection reads its penalty window from the sequence, which a shift leaves shorter
			// than the sampler's history; it selects only while both windows hold the same ids.
			const reach = adjustment.penalty?.window ?? 0
			const numeric =
				reach === 0
					? history
					: sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
			const aligned =
				numeric.length === history.length ||
				(numeric.length >= reach &&
					numeric
						.slice(numeric.length - reach)
						.every((id, index) => id === history[history.length - reach + index]))
			const pickLimit =
				!isSelectForward(this.#forward) || (masked && maskBitset === undefined) || !aligned
					? undefined
					: sampler === undefined
						? 1
						: typeof sampler.select === 'function'
							? sampler.limit
							: undefined
			const advanceCount =
				pickLimit === 1 &&
				plain &&
				!masked &&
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
				yield* this.#release(held, signal)
				for (let idx = 0; idx < advanced.ids.length; idx += 1) {
					if (idx > 0 && this.#epoch !== generationEpoch) break
					const token =
						sampler !== undefined && typeof sampler.select === 'function'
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
					if (mask !== undefined && maskState.current !== undefined) {
						maskState.current = mask.advance(maskState.current, token)
					}
					if (this.#tokenizer.ends.includes(token)) {
						if (idx < advanced.ids.length - 1) {
							await this.#runShared(async () => {
								await this.#select(slot)
								const kept = await this.#rewind(sequence, 1)
								this.#cached = sequence.slice(0, kept)
							}, signal)
						}
						return { reason: 'end' }
					}
					sequence.push(token)
					history.push(token)
					this.#emitter.emit('token', token, false)
					if (clock !== undefined) this.#mark(clock)
					yield token
					this.#check(signal, 'The generation')
					if (
						mask !== undefined &&
						maskState.current !== undefined &&
						(!maskState.current.free || mask.force?.(maskState.current) !== undefined)
					) {
						if (idx < advanced.ids.length - 1) {
							await this.#runShared(async () => {
								await this.#select(slot)
								const kept = await this.#rewind(sequence, 1)
								this.#cached = sequence.slice(0, kept)
							}, signal)
						}
						break
					}
				}
				continue
			}
			const read =
				pickLimit === undefined
					? await this.#track(this.#predict(Array.from(this.#forwards), entries, signal, slot))
					: await this.#track(
							this.#selectTop(
								Array.from(this.#forwards),
								entries,
								pickLimit,
								adjustment,
								signal,
								slot,
								maskBitset,
							),
						)
			yield* this.#release(held, signal)
			const token =
				read instanceof Float32Array
					? this.#drawMasked(
							read,
							history,
							sampler,
							masked ? mask : undefined,
							masked ? maskState.current : undefined,
						)
					: this.#pick(read, sampler)
			if (mask !== undefined && maskState.current !== undefined) {
				maskState.current = mask.advance(maskState.current, token)
			}
			if (this.#tokenizer.ends.includes(token)) return { reason: 'end' }
			sequence.push(token)
			history.push(token)
			this.#emitter.emit('token', token, false)
			if (clock !== undefined) this.#mark(clock)
			yield token
			this.#check(signal, 'The generation')
		}
	}

	/**
	 * Drafts one speculative round after a token prefix, for a local or remote verifier to couple.
	 *
	 * @remarks
	 * Rejects with the `UNSUPPORTED` code for a prefix that holds an image embedding, with the
	 * `ARGUMENT` code for an empty prefix, a token outside the vocabulary, a prefix that fills the
	 * context, a `count` that is no positive integer, a `margin` that is negative or not finite, or a
	 * sampler `checkSamplerOptions` refuses. A greedy round, without a sampler or at temperature 0,
	 * carries token ids over one-hot distributions. A sampled round draws from stream 0 of
	 * `computeRoundSeed`, cuts each proposal's support to `DRAFT_SPARSE_LIMIT` ids, renormalizes it, and
	 * draws from that exact vector. On a base with delta blocks, a round of two or more proposals keeps
	 * one private checkpoint after its first row, which the next forward restores once after a
	 * rejection.
	 *
	 * @param input - The prefix token ids, the proposal count, the sampler, and the early-stop margin
	 * @param signal - Cancels the round; it then rejects with the `ABORT` code
	 * @returns The drafted round, keyed by this backbone's binding key and the prefix length
	 */
	async draft(input: DraftInput, signal?: AbortSignal): Promise<DraftRound> {
		this.#check(signal, 'The draft round')
		const { architecture, limit } = this.#context
		const raw: readonly unknown[] = Array.from(input.tokens)
		if (raw.some((entry) => typeof entry !== 'number')) {
			throw new InferError(
				'A draft round reads token ids alone; hand an image conversation off through save and load.',
				{ code: 'UNSUPPORTED' },
			)
		}
		const entries = Array.from(input.tokens)
		checkForward(entries, architecture.layers, architecture, limit)
		if (entries.length >= limit) {
			throw new InferError(
				`A draft round needs a prefix shorter than the ${limit}-row context; it holds ${entries.length} tokens.`,
				{ code: 'ARGUMENT', context: { rows: entries.length, limit } },
			)
		}
		if (input.count !== undefined) checkCount(input.count, 'A draft round', 'count')
		if (input.margin !== undefined && (!isFiniteNumber(input.margin) || input.margin < 0)) {
			throw new InferError(
				`A draft round needs a finite margin of 0 or more; it received ${renderNumber(input.margin)}.`,
				{ code: 'ARGUMENT', context: { margin: input.margin } },
			)
		}
		if (input.sampler !== undefined) checkSamplerOptions(input.sampler)
		const steps = Math.min(input.count ?? DRAFT_COUNT, ROUND_ROWS - 1, limit - entries.length)
		const temperature = input.sampler?.temperature ?? 0
		const greedy = input.sampler === undefined || temperature === 0
		const seed =
			input.sampler?.seed ??
			new DataView(crypto.getRandomValues(new Uint8Array(4)).buffer).getUint32(0)
		const resolved: SamplerOptions = greedy ? (input.sampler ?? {}) : { ...input.sampler, seed }
		const sampler = greedy
			? undefined
			: new Sampler({ ...input.sampler, seed: computeRoundSeed(seed, entries.length, 0) })
		const modified =
			input.sampler !== undefined &&
			(input.sampler.bias !== undefined ||
				(input.sampler.presence ?? 0) !== 0 ||
				(input.sampler.frequency ?? 0) !== 0 ||
				(input.sampler.repeat ?? 1) !== 1)
		const penalizer = greedy && modified ? new Sampler(input.sampler) : undefined
		const selector =
			greedy && !modified && isSelectForward(this.#forward) ? this.#forward : undefined
		return this.#track(
			this.#draft(
				Array.from(this.#forwards),
				entries,
				steps,
				input.margin,
				resolved,
				sampler,
				penalizer,
				selector,
				signal,
			),
		)
	}

	/**
	 * Verifies a drafted round against this backbone's own distribution and settles its accepted
	 * prefix and the token after it.
	 *
	 * @remarks
	 * Rejects with the `BINDING` code for a round whose binding key differs from this backbone's, with
	 * the `ARGUMENT` code for a malformed round, and with the `UNSUPPORTED` code over a forward that
	 * runs no rounds. A greedy round verifies with the device selection where the forward offers it. A
	 * sampled round couples each proposal against the target's distribution with a fresh sampler on
	 * stream 1 of `computeRoundSeed`. A round without prefix tokens reads the prefix the backbone
	 * settled last; where it holds none of length `past`, or where the round's `stamp` differs from
	 * `computePrefixStamp` over that prefix, the verdict's status is `'missing'`. Every other forward,
	 * load, and slot switch drops the settled prefix, so a later round never reads a stale one.
	 *
	 * @param round - The drafted round to verify
	 * @param signal - Cancels the verification; it then rejects with the `ABORT` code
	 * @returns The verdict: the accepted count, the following token, the status, and the forward time
	 */
	async couple(round: DraftRound, signal?: AbortSignal): Promise<DraftVerdict> {
		this.#check(signal, 'The verification round')
		if (!matchesCount(round.past, 1)) {
			throw new InferError(
				`A verification round needs a positive integer past; it received ${renderNumber(round.past)}.`,
				{ code: 'ARGUMENT', context: { past: round.past } },
			)
		}
		if (round.tokens.length !== 0 && round.tokens.length !== round.past) {
			throw new InferError(
				`A verification round carries no prefix tokens or exactly its ${round.past} past; it carries ${round.tokens.length}.`,
				{ code: 'ARGUMENT', context: { past: round.past, tokens: round.tokens.length } },
			)
		}
		if (round.proposals.length > ROUND_ROWS - 1) {
			throw new InferError(
				`A verification round holds at most ${ROUND_ROWS - 1} proposals; it holds ${round.proposals.length}.`,
				{ code: 'ARGUMENT', context: { proposals: round.proposals.length } },
			)
		}
		if (this.#forward.verify === undefined) this.#refuse()
		if (!round.greedy) checkSamplerOptions(round.sampler)
		if (!this.#matches(round.binding, await computeBindingKey(this))) {
			throw new InferError(
				'A verification round names a binding key other than this backbone, so its weights or vocabulary differ.',
				{ code: 'BINDING' },
			)
		}
		return this.#track(this.#couple(Array.from(this.#forwards), round, signal))
	}

	/**
	 * Saves the cached prefix as a portable cache snapshot keyed by this backbone's binding key.
	 *
	 * @remarks
	 * A strict backbone defaults to `'F32'` pages and an `'F32'` delta, and refuses any other format
	 * with the `BINDING` code. Otherwise the pages default to `'Q8_0'` rows and the delta to `'F16'`;
	 * a `'Q8_0'` delta is opt-in. Rejects with the `UNSUPPORTED` code over a forward that leaves
	 * `save` out, and with the `ARGUMENT` code for a format outside the declared formats. An image
	 * embedding in the cached prefix saves as zero token ids over its rows. After a verification
	 * round, the snapshot holds the prefix and the kept proposals alone, never a rejected proposal.
	 *
	 * @param input - The optional cache page format and delta snapshot format
	 * @param signal - Cancels the save; it then rejects with the `ABORT` code
	 * @returns The snapshot of the cached tokens, their cache pages, and the hybrid delta state
	 */
	async save(input?: SaveInput, signal?: AbortSignal): Promise<CacheSnapshot> {
		this.#check(signal, 'The cache save')
		if (this.#forward.save === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support save; use a forward that implements save, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (input?.format !== undefined && !isCacheFormat(input.format)) {
			throw new InferError(
				`A cache save reads an F32, F16, or Q8_0 format; it received ${String(input.format)}.`,
				{ code: 'ARGUMENT', context: { format: String(input.format) } },
			)
		}
		if (input?.delta !== undefined && !literalOf(DELTA_FORMATS)(input.delta)) {
			throw new InferError(
				`A cache save reads an F32, F16, or Q8_0 delta format; it received ${String(input.delta)}.`,
				{ code: 'ARGUMENT', context: { delta: String(input.delta) } },
			)
		}
		const strict = this.#context.strict
		if (
			strict &&
			((input?.format !== undefined && input.format !== 'F32') ||
				(input?.delta !== undefined && input.delta !== 'F32'))
		) {
			throw new InferError(
				'A strict backbone saves F32 pages and an F32 delta alone, so a handoff keeps every bit.',
				{
					code: 'BINDING',
					context: { format: input?.format ?? 'F32', delta: input?.delta ?? 'F32' },
				},
			)
		}
		const format = input?.format ?? (strict ? 'F32' : 'Q8_0')
		const delta = input?.delta ?? (strict ? 'F32' : 'F16')
		return this.#track(this.#saveSnapshot(Array.from(this.#forwards), format, delta, signal))
	}

	/**
	 * Loads a cache snapshot into the cache, so the next forward resumes after its tokens.
	 *
	 * @remarks
	 * Rejects with the `BINDING` code for a snapshot whose binding key differs from this backbone's,
	 * and, on a strict backbone, for a snapshot whose pages or delta are not `'F32'`. Rejects with the
	 * `FORMAT` code for a snapshot whose pages or delta do not fit the base, with the `ARGUMENT` code
	 * for a snapshot longer than `limit`, and with the `UNSUPPORTED` code over a forward that leaves
	 * `load` out.
	 *
	 * @param snapshot - The snapshot to load, as `save` returns it
	 * @param signal - Cancels the load; it then rejects with the `ABORT` code
	 * @returns A promise that settles when the cache holds the snapshot's prefix
	 */
	async load(snapshot: CacheSnapshot, signal?: AbortSignal): Promise<void> {
		this.#check(signal, 'The cache load')
		if (this.#forward.load === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support load; use a forward that implements load, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (!isCacheFormat(snapshot.format)) {
			throw new InferError(
				`A cache load reads an F32, F16, or Q8_0 format; it received ${String(snapshot.format)}.`,
				{ code: 'FORMAT', context: { format: String(snapshot.format) } },
			)
		}
		if (
			this.#context.strict &&
			(snapshot.format !== 'F32' ||
				(snapshot.delta !== undefined && snapshot.delta.format !== 'F32'))
		) {
			throw new InferError(
				'A strict backbone loads F32 pages and an F32 delta alone, so a handoff keeps every bit.',
				{
					code: 'BINDING',
					context: { format: snapshot.format, delta: snapshot.delta?.format ?? 'none' },
				},
			)
		}
		if (!this.#matches(snapshot.binding, await computeBindingKey(this))) {
			throw new InferError(
				'A cache snapshot names a binding key other than this backbone, so its weights or vocabulary differ.',
				{ code: 'BINDING' },
			)
		}
		return this.#track(this.#loadSnapshot(Array.from(this.#forwards), snapshot, signal))
	}

	/**
	 * Waits for the forwards in flight, then drops the parked slots and destroys the forward and the
	 * executor; a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		this.#settled = []
		this.#checkpoint = undefined
		this.#loaded = false
		this.#parked = new Map()
		this.#snapshots = []
		this.#bag.clear()
		try {
			await this.#forward.destroy()
		} finally {
			await this.#executor.destroy().finally(() => this.#emitter.destroy())
		}
	}

	// Registers the embedding handle drafters read. Its closures live as long as the backbone, so they
	// are created here, out of the constructor's scope, which holds the options and their memory.
	#share(
		embedding: MatrixLayout,
		context: ExecutorContext | undefined,
		forward: SharedEmbedding | undefined,
	): void {
		writeSharedEmbedding(this, {
			embedding,
			...pickDefined({ context, graphics: forward?.graphics }),
			lock: (work) => this.#runShared(work),
			check: () => {
				checkDestroyed(this.#destroyed, 'The backbone')
				forward?.check()
			},
		})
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

	// Draws one token from raw logits after applying any active mask to a copied score array.
	#drawMasked(
		raw: Float32Array,
		history: readonly number[],
		sampler: SamplerInterface | undefined,
		mask: MaskInterface | undefined,
		state: MaskState | undefined,
	): number {
		if (mask === undefined || state === undefined) return this.#draw(raw, history, sampler)
		const scores = new Float32Array(raw)
		mask.mask(state, scores)
		return this.#draw(scores, history, sampler)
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
		// A round's selection carries no bias or penalty, so a sampler with either reads full rows.
		const adjustment = resolveSelectAdjustment(
			sampler instanceof Sampler ? sampler.options : undefined,
		)
		const selection =
			isSelectForward(this.#forward) &&
			adjustment.bias === undefined &&
			adjustment.penalty === undefined &&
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
			this.#emitter.emit('token', token, false)
			if (clock !== undefined) this.#mark(clock)
			yield token
			this.#check(signal, 'The generation')
			if (sequence.length >= end) return end === this.#context.limit ? 'context' : 'limit'
		}
		return undefined
	}

	// Reports and yields the forced ids held while the prompt was unread, emptying the list, so a
	// consumer reads no token before the pass whose cost it carries.
	async *#release(held: number[], signal: AbortSignal | undefined): AsyncGenerator<number, void> {
		for (const token of held.splice(0)) {
			this.#emitter.emit('token', token, true)
			yield token
			this.#check(signal, 'The generation')
		}
	}

	// Reports a drawn token's time to a `metric` listener: `first` since the generation began for its
	// first drawn token, `decode` since the drawn token before for every later one, and moves the
	// clock on.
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

	// Refuses a token outside the vocabulary and returns the token otherwise.
	#vet(token: number): number {
		const { vocabulary } = this.#context.architecture
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		return token
	}

	// Compares two binding keys byte for byte.
	#matches(left: Uint8Array, right: Uint8Array): boolean {
		return left.length === right.length && left.every((byte, index) => byte === right[index])
	}

	// Wraps a greedy token as a proposal over the one-hot distribution it was drawn from.
	#point(token: number): DraftProposal {
		return {
			token,
			distribution: { ids: Uint32Array.of(token), probabilities: Float64Array.of(1) },
		}
	}

	// Cuts a proposal distribution to its leading `DRAFT_SPARSE_LIMIT` ids and renormalizes the
	// probabilities that remain, so a round carries exactly the vector it draws from.
	#truncate(full: TokenDistribution): TokenDistribution {
		if (full.ids.length <= DRAFT_SPARSE_LIMIT) return full
		const kept = full.probabilities.slice(0, DRAFT_SPARSE_LIMIT)
		const total = kept.reduce((sum, value) => sum + value, 0)
		return {
			ids: full.ids.slice(0, DRAFT_SPARSE_LIMIT),
			probabilities: kept.map((value) => value / total),
		}
	}

	// Reads how sure a draw is from the top two logits of a row.
	#confide(logits: Float32Array, temperature: number): TokenConfidence {
		const ids = Uint32Array.from(computeTopK(logits, Math.min(2, logits.length)))
		const candidates = { ids, logits: Float32Array.from(ids, (id) => logits[id] ?? 0) }
		return temperature > 0
			? computeTokenConfidence(candidates, temperature)
			: computeTokenConfidence(candidates)
	}

	// Runs a draft round's proposals one forward at a time over the cache, keeps one private delta
	// checkpoint after the first row on a base with delta blocks, and returns the round. The
	// checkpoint is set last, so the rewinds inside the round leave it alone.
	async #draft(
		prior: ReadonlyArray<Promise<unknown>>,
		entries: readonly number[],
		steps: number,
		margin: number | undefined,
		resolved: SamplerOptions,
		sampler: Sampler | undefined,
		penalizer: Sampler | undefined,
		selector: SelectForwardInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<DraftRound> {
		await this.#follow(prior, signal)
		this.#settled = []
		this.#key = undefined
		const current = Array.from(entries)
		const proposals: DraftProposal[] = []
		const saved: Array<{ readonly cached: readonly number[]; readonly cache: CacheState }> = []
		for (let step = 0; step < steps; step += 1) {
			this.#check(signal, 'The draft round')
			const [proposal, confidence] = await this.#propose(
				current,
				margin,
				resolved.temperature ?? 0,
				sampler,
				penalizer,
				selector,
				signal,
			)
			if (
				step === 0 &&
				steps > 1 &&
				this.#hybrid &&
				this.#forward.save !== undefined &&
				this.#forward.load !== undefined
			) {
				saved.push({
					cached: entries.slice(),
					cache: await this.#forward.save({ rows: entries.length }),
				})
			}
			proposals.push(proposal)
			current.push(proposal.token)
			if (this.#tokenizer.ends.includes(proposal.token)) break
			if (margin !== undefined && confidence !== undefined && confidence.margin < margin) break
		}
		this.#checkpoint = saved[0]
		return {
			binding: await computeBindingKey(this),
			tokens: Uint32Array.from(entries),
			past: entries.length,
			proposals,
			greedy: sampler === undefined,
			sampler: resolved,
		}
	}

	// Runs one forward over the prefix and the proposals so far, and draws the next proposal and,
	// where a margin bounds the round, how sure the draw is.
	async #propose(
		current: readonly number[],
		margin: number | undefined,
		temperature: number,
		sampler: Sampler | undefined,
		penalizer: Sampler | undefined,
		selector: SelectForwardInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<readonly [proposal: DraftProposal, confidence: TokenConfidence | undefined]> {
		const past = await this.#rewind(current, 1)
		if (selector !== undefined) {
			const top = await selector.select({
				sequence: current,
				past,
				limit: margin === undefined ? 1 : 2,
				check: () => this.#check(signal),
			})
			this.#cached = current.slice()
			return [
				this.#point(this.#vet(top.ids[0] ?? 0)),
				margin === undefined ? undefined : computeTokenConfidence(top),
			]
		}
		const logits = await this.#forward.predict({
			sequence: current,
			past,
			check: () => this.#check(signal),
		})
		this.#cached = current.slice()
		const confidence = margin === undefined ? undefined : this.#confide(logits, temperature)
		if (sampler === undefined) {
			return [this.#point(this.#draw(logits, current, penalizer)), confidence]
		}
		const distribution = this.#truncate(sampler.distribute(logits, current))
		return [{ token: this.#vet(sampler.draw(distribution)), distribution }, confidence]
	}

	// Verifies a drafted round on the rows after its prefix and settles its accepted proposals and
	// the token after them, or answers `'missing'` where the backbone holds no prefix of its length.
	async #couple(
		prior: ReadonlyArray<Promise<unknown>>,
		round: DraftRound,
		signal: AbortSignal | undefined,
	): Promise<DraftVerdict> {
		await this.#follow(prior, signal)
		const numeric = this.#cached.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
		const prefix =
			round.tokens.length > 0
				? Array.from(round.tokens)
				: this.#settled.length === round.past
					? this.#settled
					: numeric.length === this.#cached.length && numeric.length === round.past
						? numeric
						: undefined
		if (prefix === undefined) {
			return { past: round.past, accepted: 0, token: 0, status: 'missing', elapsed: 0 }
		}
		if (round.tokens.length === 0 && round.stamp !== undefined) {
			const actual = computePrefixStamp(prefix)
			if (
				round.stamp.length !== actual.length ||
				!actual.every((byte, index) => byte === round.stamp?.[index])
			) {
				return { past: round.past, accepted: 0, token: 0, status: 'missing', elapsed: 0 }
			}
		}
		const proposed = round.proposals.map((item) => item.token)
		const sequence = [...prefix, ...proposed]
		const count = proposed.length + 1
		const { architecture, limit } = this.#context
		checkForward(sequence, architecture.layers, architecture, limit)
		checkRound(sequence, count, this.#context.memory, this.#round)
		const begun = performance.now()
		const { sampler } = round
		const modified =
			sampler.bias !== undefined ||
			(sampler.presence ?? 0) !== 0 ||
			(sampler.frequency ?? 0) !== 0 ||
			(sampler.repeat ?? 1) !== 1
		const selection = round.greedy && !modified && isSelectForward(this.#forward) ? 1 : undefined
		this.#settled = []
		this.#key = undefined
		const past = await this.#rewind(sequence, count)
		const result =
			(await this.#forward.verify?.({
				sequence,
				past,
				count,
				...(selection === undefined ? {} : { selection }),
				check: () => this.#check(signal),
			})) ?? this.#refuse()
		this.#cached = sequence
		this.#state = result.state
		const elapsed = performance.now() - begun
		const [accepted, token] = round.greedy
			? this.#walkGreedy(result, proposed, prefix, modified ? new Sampler(sampler) : undefined)
			: this.#walkSampled(
					result,
					round.proposals,
					prefix,
					new Sampler({ ...sampler, seed: computeRoundSeed(sampler.seed ?? 0, round.past, 1) }),
				)
		this.#settled = [...prefix, ...proposed.slice(0, accepted), token]
		return { past: round.past, accepted, token, status: 'settled', elapsed }
	}

	// Walks a greedy round's rows: keeps each proposal the target's highest logit matches, and returns
	// the kept count with the target's token at the first mismatch, end token, or the row after the
	// last proposal.
	#walkGreedy(
		round: RoundResult,
		proposed: readonly number[],
		prefix: readonly number[],
		penalizer: Sampler | undefined,
	): readonly [accepted: number, token: number] {
		const history = Array.from(prefix)
		for (const [index, proposal] of proposed.entries()) {
			const picked = this.#pickRow(round, index, history, penalizer)
			if (picked !== proposal || this.#tokenizer.ends.includes(picked)) return [index, picked]
			history.push(picked)
		}
		return [proposed.length, this.#pickRow(round, proposed.length, history, penalizer)]
	}

	// Picks the target's greedy token at one row of a round, from the device selection where the round
	// holds one, else from the row's logits.
	#pickRow(
		round: RoundResult,
		index: number,
		history: readonly number[],
		penalizer: Sampler | undefined,
	): number {
		const selected = round.selections?.[index]
		if (selected !== undefined) return this.#vet(selected.ids[0] ?? 0)
		const logits = round.logits[index] ?? new Float32Array(0)
		return penalizer === undefined
			? this.#vet(computeTopK(logits, 1)[0] ?? 0)
			: this.#draw(logits, history, penalizer)
	}

	// Walks a sampled round's rows with maximal coupling: keeps each proposal the coupling accepts, and
	// returns the kept count with the coupled token at the first rejection or end token, or the
	// sampler's draw at the row after the last proposal.
	#walkSampled(
		round: RoundResult,
		proposals: readonly DraftProposal[],
		prefix: readonly number[],
		sampler: Sampler,
	): readonly [accepted: number, token: number] {
		const history = Array.from(prefix)
		for (const [index, proposal] of proposals.entries()) {
			const row = round.logits[index] ?? new Float32Array(0)
			const [picked, matched] = sampler.couple(sampler.distribute(row, history), proposal)
			this.#vet(picked)
			if (!matched || this.#tokenizer.ends.includes(picked)) return [index, picked]
			history.push(picked)
		}
		const bonus = round.logits[proposals.length] ?? new Float32Array(0)
		return [proposals.length, this.#vet(sampler.sample(bonus, history))]
	}

	// Copies the cached prefix out of the forward as packed cache pages and a resting delta snapshot.
	// After a verification round, it first rewinds the cache to the rows its verdict settled, the
	// prefix and the kept proposals, so no rejected proposal and no unrewound delta state leaves it;
	// the settled list stays, so a later round without prefix tokens still reads it.
	async #saveSnapshot(
		prior: ReadonlyArray<Promise<unknown>>,
		format: CacheFormat,
		delta: DeltaSnapshotFormat,
		signal: AbortSignal | undefined,
	): Promise<CacheSnapshot> {
		await this.#follow(prior, signal)
		if (
			this.#settled.length > 0 &&
			(this.#state !== undefined ||
				computeSharedPrefix(this.#cached, this.#settled) < this.#cached.length)
		) {
			const kept = await this.#rewind(this.#settled, 1)
			this.#cached = this.#settled.slice(0, kept)
		}
		const binding = await computeBindingKey(this)
		const cached = this.#cached
		const rows = countSequenceRows(cached)
		const tokens = Uint32Array.from(
			cached.flatMap((entry) =>
				typeof entry === 'number'
					? [entry]
					: Array.from({ length: countSequenceRows([entry]) }, () => 0),
			),
		)
		if (rows === 0) return { binding, tokens, format, pages: [] }
		const run = this.#forward.save
		if (run === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support save; use a forward that implements save, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		const state = await run.call(this.#forward, { rows })
		const { architecture } = this.#context
		const span = architecture.groups * architecture.head
		const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
		const stride = computeCacheRowBytes(span, format)
		const packed = Backbone.#readPackedCache(state)
		const direct =
			format !== 'F32' &&
			packed !== undefined &&
			packed.layout === 'contiguous' &&
			packed.format === format &&
			packed.rows === rows &&
			packed.layers === attention &&
			packed.span === span &&
			packed.stride === stride
		const pages =
			attention === 0
				? []
				: Array.from({ length: Math.ceil(rows / BATCH_BLOCK) }, (_, page) =>
						direct
							? Backbone.#packContiguous(architecture, packed, page, rows)
							: this.#pack(state, page, rows, format),
					)
		const resting = state.delta === undefined ? undefined : encodeDeltaSnapshot(state.delta, delta)
		return { binding, tokens, format, pages, ...(resting === undefined ? {} : { delta: resting }) }
	}

	// Packs one page of the saved attention rows, `BATCH_BLOCK` rows of every attention block's keys
	// and values, in the cache format.
	#pack(
		state: CacheState,
		page: number,
		rows: number,
		format: CacheFormat,
	): Uint8Array<ArrayBuffer> {
		const { architecture } = this.#context
		const span = architecture.groups * architecture.head
		const block = Math.min(BATCH_BLOCK, rows - page * BATCH_BLOCK)
		const buffer = new ArrayBuffer(computeCachePageBytes(architecture, block, format))
		const target = { id: page, format, block, buffer, stride: computeCacheRowBytes(span, format) }
		for (let rank = 0; rank < state.keys.length; rank += 1) {
			const keys = state.keys[rank] ?? new Float32Array(0)
			const values = state.values[rank] ?? new Float32Array(0)
			for (let inPage = 0; inPage < block; inPage += 1) {
				const offset = (page * BATCH_BLOCK + inPage) * span
				writeCacheRow(target, rank, false, inPage, keys, offset, span)
				writeCacheRow(target, rank, true, inPage, values, offset, span)
			}
		}
		return new Uint8Array(buffer)
	}

	// Unpacks a snapshot's pages into each attention block's key rows and value rows, refusing pages
	// whose count or byte length does not fit the base.
	#unpack(
		snapshot: CacheSnapshot,
	): readonly [keys: readonly Float32Array[], values: readonly Float32Array[]] {
		return this.#unpackPages(snapshot.tokens.length, snapshot.format, snapshot.pages)
	}

	// Unpacks packed attention cache pages for `rows` rows in `format`.
	#unpackPages(
		rows: number,
		format: CacheFormat,
		pages: ReadonlyArray<Uint8Array<ArrayBuffer>>,
	): readonly [keys: readonly Float32Array[], values: readonly Float32Array[]] {
		const { architecture } = this.#context
		const span = architecture.groups * architecture.head
		const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
		const keys = Array.from({ length: attention }, () => new Float32Array(rows * span))
		const values = Array.from({ length: attention }, () => new Float32Array(rows * span))
		if (attention === 0) return [keys, values]
		const count = Math.ceil(rows / BATCH_BLOCK)
		if (pages.length !== count) {
			throw new InferError(
				`A cache snapshot of ${rows} rows holds ${count} pages; this one holds ${pages.length}.`,
				{ code: 'FORMAT', context: { rows, pages: pages.length } },
			)
		}
		for (let page = 0; page < count; page += 1) {
			const block = Math.min(BATCH_BLOCK, rows - page * BATCH_BLOCK)
			const bytes = pages[page]
			const length = computeCachePageBytes(architecture, block, format)
			if (bytes === undefined || bytes.byteLength !== length) {
				throw new InferError(
					`Page ${page} of a cache snapshot holds ${bytes?.byteLength ?? 0} bytes; its ${block} rows in ${format} hold ${length}.`,
					{ code: 'FORMAT', context: { page, bytes: bytes?.byteLength ?? 0, length } },
				)
			}
			const buffer =
				bytes.byteOffset === 0 && bytes.buffer.byteLength === bytes.byteLength
					? bytes.buffer
					: bytes.slice().buffer
			const source = {
				id: page,
				format,
				block,
				buffer,
				stride: computeCacheRowBytes(span, format),
			}
			for (let rank = 0; rank < attention; rank += 1) {
				const key = keys[rank]
				const value = values[rank]
				if (key === undefined || value === undefined) continue
				for (let inPage = 0; inPage < block; inPage += 1) {
					const offset = (page * BATCH_BLOCK + inPage) * span
					readCacheRow(source, rank, false, inPage, key, offset, span)
					readCacheRow(source, rank, true, inPage, value, offset, span)
				}
			}
		}
		return [keys, values]
	}

	// Packs `state` when defined, advancing `#slotOrder` once.
	#packOptionalState(
		cached: readonly SequenceEntry[],
		state: CacheState | undefined,
	):
		| {
				readonly cached: readonly SequenceEntry[]
				readonly rows: number
				readonly format: CacheFormat
				readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
				readonly delta?: DeltaSnapshot
				readonly bytes: number
				readonly order: number
		  }
		| undefined {
		if (state === undefined) return undefined
		this.#slotOrder += 1
		return this.#packState(cached, state, this.#slotOrder)
	}

	// Packs a saved `CacheState` for resting RAM storage: exact `F32`/`F32` in strict mode and where
	// `exact` is `true`, `Q8_0`/`F16` otherwise.
	#packState(
		cached: readonly SequenceEntry[],
		state: CacheState,
		order: number,
		exact = false,
	): {
		readonly cached: readonly SequenceEntry[]
		readonly rows: number
		readonly format: CacheFormat
		readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
		readonly delta?: DeltaSnapshot
		readonly bytes: number
		readonly order: number
	} {
		const format: CacheFormat = this.#context.strict || exact ? 'F32' : 'Q8_0'
		const deltaFormat: DeltaSnapshotFormat = this.#context.strict || exact ? 'F32' : 'F16'
		const rows = state.rows
		const { architecture } = this.#context
		const span = architecture.groups * architecture.head
		const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
		const stride = computeCacheRowBytes(span, format)
		const packed = Backbone.#readPackedCache(state)
		const direct =
			format !== 'F32' &&
			rows > 0 &&
			packed !== undefined &&
			packed.layout === 'contiguous' &&
			packed.format === format &&
			packed.rows === rows &&
			packed.layers === attention &&
			packed.span === span &&
			packed.stride === stride
		const pages = direct
			? Array.from({ length: Math.ceil(rows / BATCH_BLOCK) }, (_, page) =>
					Backbone.#packContiguous(architecture, packed, page, rows),
				)
			: state.keys.length === 0
				? []
				: Array.from({ length: Math.ceil(rows / BATCH_BLOCK) }, (_, page) =>
						this.#pack(state, page, rows, format),
					)
		const delta =
			state.delta === undefined ? undefined : encodeDeltaSnapshot(state.delta, deltaFormat)
		const bytes =
			pages.reduce((sum, page) => sum + page.byteLength, 0) +
			(delta === undefined ? 0 : computeDeltaSnapshotBytes(delta))
		return {
			cached,
			rows,
			format,
			pages,
			...(delta === undefined ? {} : { delta }),
			bytes,
			order,
		}
	}

	// Unpacks a resting packed entry back into a live `CacheState` for `forward.load`, keeping
	// packed Q8_0/F16 pages lazy so a matching `GraphicsForward` loads raw bytes with zero F32 spike.
	#unpackState(entry: {
		readonly rows: number
		readonly format: CacheFormat
		readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
		readonly delta?: DeltaSnapshot
	}): CacheState {
		const { architecture } = this.#context
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const count = computeDeltaCount(architecture, architecture.layers)
		const delta: DeltaState | undefined =
			this.#hybrid && entry.delta !== undefined
				? {
						past: entry.rows,
						windows: Array.from({ length: count }, () => new Float32Array(windowSize)),
						matrices: Array.from({ length: count }, () => new Float32Array(matrixSize)),
					}
				: undefined
		if (delta !== undefined && entry.delta !== undefined) {
			decodeDeltaSnapshot(entry.delta, delta)
		}
		return this.#buildCacheState(entry.rows, entry.format, entry.pages, delta)
	}

	// Validates snapshot page counts and byte lengths eagerly before constructing a lazy state.
	#validateSnapshotPages(
		rows: number,
		format: CacheFormat,
		pages: ReadonlyArray<Uint8Array<ArrayBuffer>>,
	): void {
		const { architecture } = this.#context
		const count = Math.ceil(rows / BATCH_BLOCK)
		if (pages.length !== count) {
			throw new InferError(
				`A cache snapshot of ${rows} rows holds ${count} pages; this one holds ${pages.length}.`,
				{ code: 'FORMAT', context: { rows, pages: pages.length } },
			)
		}
		for (let page = 0; page < count; page += 1) {
			const block = Math.min(BATCH_BLOCK, rows - page * BATCH_BLOCK)
			const bytes = pages[page]
			const length = computeCachePageBytes(architecture, block, format)
			if (bytes === undefined || bytes.byteLength !== length) {
				throw new InferError(
					`Page ${page} of a cache snapshot holds ${bytes?.byteLength ?? 0} bytes; its ${block} rows in ${format} hold ${length}.`,
					{ code: 'FORMAT', context: { page, bytes: bytes?.byteLength ?? 0, length } },
				)
			}
		}
	}

	// Validates snapshot pages and constructs a lazy packed `CacheState` for non-F32 caches.
	#buildCacheState(
		rows: number,
		format: CacheFormat,
		pages: ReadonlyArray<Uint8Array<ArrayBuffer>>,
		delta: DeltaState | undefined,
	): CacheState {
		const { architecture } = this.#context
		const span = architecture.groups * architecture.head
		const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
		if (format !== 'F32' && rows > 0 && attention > 0) {
			this.#validateSnapshotPages(rows, format, pages)
			return Backbone.#createLazyPackedState(
				rows,
				format,
				attention,
				span,
				computeCacheRowBytes(span, format),
				pages,
				delta,
			)
		}
		const [keys, values] = this.#unpackPages(rows, format, pages)
		return { rows, keys, values, ...(delta === undefined ? {} : { delta }) }
	}

	// Validates the non-enumerable raw packed cache carrier attached by `GraphicsForward.#save`.
	static #readPackedCache(state: object):
		| {
				readonly layout: 'contiguous'
				readonly format: CacheFormat
				readonly rows: number
				readonly layers: number
				readonly span: number
				readonly stride: number
				readonly buffer: ArrayBuffer
		  }
		| undefined {
		const raw: unknown = Reflect.get(state, Backbone.#packedCache)
		if (!isRecord(raw)) return undefined
		const { layout, format, rows, layers, span, stride, buffer } = raw
		if (
			layout !== 'contiguous' ||
			!isCacheFormat(format) ||
			!isNonNegativeInteger(rows) ||
			!isPositiveInteger(layers) ||
			!isPositiveInteger(span) ||
			!isPositiveInteger(stride) ||
			!isArrayBuffer(buffer) ||
			buffer.byteLength !== layers * 2 * rows * stride
		) {
			return undefined
		}
		return { layout, format, rows, layers, span, stride, buffer }
	}

	// Copies one page of raw packed rows directly from a contiguous cache carrier.
	static #packContiguous(
		architecture: Architecture,
		packed: {
			readonly format: CacheFormat
			readonly rows: number
			readonly layers: number
			readonly stride: number
			readonly buffer: ArrayBuffer
		},
		page: number,
		rows: number,
	): Uint8Array<ArrayBuffer> {
		const block = Math.min(BATCH_BLOCK, rows - page * BATCH_BLOCK)
		const target = new Uint8Array(computeCachePageBytes(architecture, block, packed.format))
		const source = new Uint8Array(packed.buffer)
		const layerBytes = rows * packed.stride
		const sliceBytes = block * packed.stride
		const rowOffset = page * BATCH_BLOCK * packed.stride
		for (let rank = 0; rank < packed.layers; rank += 1) {
			const kSrc = rank * 2 * layerBytes + rowOffset
			const kDst = rank * 2 * sliceBytes
			target.set(source.subarray(kSrc, kSrc + sliceBytes), kDst)
			target.set(
				source.subarray(kSrc + layerBytes, kSrc + layerBytes + sliceBytes),
				kDst + sliceBytes,
			)
		}
		return target
	}

	// Creates a `CacheState` backed by packed pages without unpacking to Float32 until read.
	static #createLazyPackedState(
		rows: number,
		format: CacheFormat,
		layers: number,
		span: number,
		stride: number,
		pages: ReadonlyArray<Uint8Array<ArrayBuffer>>,
		delta: DeltaState | undefined,
	): CacheState {
		const packed = Object.freeze({
			layout: 'pages' as const,
			format,
			rows,
			layers,
			span,
			stride,
			pages,
		})
		return Object.defineProperty(
			{
				rows,
				get keys(): readonly Float32Array[] {
					return Backbone.#materializePages(this, packed)[0]
				},
				get values(): readonly Float32Array[] {
					return Backbone.#materializePages(this, packed)[1]
				},
				...(delta === undefined ? {} : { delta }),
			},
			Backbone.#packedCache,
			{
				value: packed,
				enumerable: false,
				writable: false,
				configurable: false,
			},
		)
	}

	// Lazily materializes and memoizes Float32 key/value views over packed cache pages.
	static #materializePages(
		owner: object,
		packed: {
			readonly format: CacheFormat
			readonly rows: number
			readonly layers: number
			readonly span: number
			readonly stride: number
			readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
		},
	): readonly [keys: readonly Float32Array[], values: readonly Float32Array[]] {
		const cached = Backbone.#unpacked.get(owner)
		if (cached !== undefined) return cached
		const keys = Array.from(
			{ length: packed.layers },
			() => new Float32Array(packed.rows * packed.span),
		)
		const values = Array.from(
			{ length: packed.layers },
			() => new Float32Array(packed.rows * packed.span),
		)
		for (let page = 0; page < packed.pages.length; page += 1) {
			const bytes = packed.pages[page]
			if (bytes === undefined) continue
			const block = Math.min(BATCH_BLOCK, packed.rows - page * BATCH_BLOCK)
			const buffer =
				bytes.byteOffset === 0 && bytes.buffer.byteLength === bytes.byteLength
					? bytes.buffer
					: bytes.slice().buffer
			const source = {
				id: page,
				format: packed.format,
				block,
				buffer,
				stride: packed.stride,
			}
			for (let rank = 0; rank < packed.layers; rank += 1) {
				const key = keys[rank]
				const value = values[rank]
				if (key === undefined || value === undefined) continue
				for (let inPage = 0; inPage < block; inPage += 1) {
					const offset = (page * BATCH_BLOCK + inPage) * packed.span
					readCacheRow(source, rank, false, inPage, key, offset, packed.span)
					readCacheRow(source, rank, true, inPage, value, offset, packed.span)
				}
			}
		}
		const result = [keys, values] as const
		Backbone.#unpacked.set(owner, result)
		return result
	}

	// Builds the canonical Cache Bag key for `(adapter, scale, patch)`, normalizing `scale === 0`.
	#bindingKey(adapter: AdapterInterface | undefined, patch: SectionInterface | undefined): string {
		const adapterPart =
			adapter === undefined || adapter.scale === 0
				? 'none'
				: `${adapter.digest}:${adapter.scale === 0 ? 0 : adapter.scale}`
		const patchPart = patch === undefined ? 'none' : patch.digest
		return `${adapterPart}|${patchPart}`
	}

	// Sums packed resting bytes across active parked slots, active snapshots, and inactive bindings.
	#totalCacheBytes(): number {
		const activeParked = Array.from(this.#parked.values()).reduce(
			(sum, slot) => sum + slot.bytes,
			0,
		)
		const activeSnapshots = this.#snapshots.reduce((sum, slot) => sum + slot.bytes, 0)
		const inactiveBag = Array.from(this.#bag.values()).reduce(
			(sum, entry) =>
				sum +
				(entry.live?.bytes ?? 0) +
				Array.from(entry.parked.values()).reduce((inner, slot) => inner + slot.bytes, 0) +
				entry.snapshots.reduce((inner, slot) => inner + slot.bytes, 0),
			0,
		)
		return activeParked + activeSnapshots + inactiveBag
	}

	// Evicts resting cache entries until `neededBytes` fits `#budget`, dropping LRU inactive bindings
	// first, then oldest active parked slots, then oldest active snapshots.
	#enforceBudget(neededBytes: number, protectedBinding?: string): void {
		for (;;) {
			if (this.#totalCacheBytes() + neededBytes <= this.#budget) return
			const oldestBag = Array.from(this.#bag.entries())
				.filter(([key]) => key !== protectedBinding)
				.reduce<readonly [string, number] | undefined>(
					(best, [key, entry]) =>
						best === undefined || entry.order < best[1] ? [key, entry.order] : best,
					undefined,
				)
			if (oldestBag !== undefined) {
				this.#bag.delete(oldestBag[0])
				continue
			}
			const oldestSlot = Array.from(this.#parked.entries()).reduce<
				readonly [string, number] | undefined
			>(
				(best, [key, slot]) =>
					best === undefined || slot.order < best[1] ? [key, slot.order] : best,
				undefined,
			)
			if (oldestSlot !== undefined) {
				const next = new Map(this.#parked)
				next.delete(oldestSlot[0])
				this.#parked = next
				continue
			}
			if (this.#snapshots.length > 0) {
				this.#snapshots = this.#snapshots.slice(0, -1)
				continue
			}
			return
		}
	}

	// Evicts oldest inactive bag bindings so inserting one more keeps total bindings (active + parked) <= `#bindings`.
	#evictBagCount(): void {
		for (;;) {
			if (this.#bag.size + 1 < this.#bindings) return
			const oldest = Array.from(this.#bag.entries()).reduce<readonly [string, number] | undefined>(
				(best, [key, entry]) =>
					best === undefined || entry.order < best[1] ? [key, entry.order] : best,
				undefined,
			)
			if (oldest === undefined) return
			this.#bag.delete(oldest[0])
		}
	}

	// Auto-parks the live keyed conversation slot before cold `#embed`, `#score`, or `#prefixes`
	// overwrites row 0.
	async #parkLiveForCold(signal?: AbortSignal): Promise<void> {
		const liveKey = this.#key
		const cached = this.#cached
		if (
			liveKey === undefined ||
			cached.length === 0 ||
			(this.#bindings <= 1 && this.#slots <= 1) ||
			this.#forward.save === undefined ||
			!this.#fitsBudget(countSequenceRows(cached), false)
		) {
			return
		}
		const saved = await this.#forward.save({ rows: countSequenceRows(cached) })
		this.#check(signal)
		this.#slotOrder += 1
		const packed = this.#packState(cached, saved, this.#slotOrder)
		if (packed.bytes > this.#budget) return
		const next = new Map(this.#parked)
		next.delete(liveKey)
		while (next.size >= this.#slots) {
			const oldest = Array.from(next.entries()).reduce<readonly [string, number] | undefined>(
				(best, [key, slot]) =>
					best === undefined || slot.order < best[1] ? [key, slot.order] : best,
				undefined,
			)
			if (oldest === undefined) break
			next.delete(oldest[0])
		}
		this.#parked = next
		this.#enforceBudget(packed.bytes)
		if (this.#totalCacheBytes() + packed.bytes <= this.#budget) {
			const updated = new Map(this.#parked)
			updated.set(liveKey, packed)
			this.#parked = updated
		}
	}

	// Writes a snapshot's rows into the forward's cache, and claims its tokens as the cached prefix.
	async #loadSnapshot(
		prior: ReadonlyArray<Promise<unknown>>,
		snapshot: CacheSnapshot,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const rows = snapshot.tokens.length
		const { architecture, limit } = this.#context
		if (rows > limit) {
			throw new InferError(
				`A cache snapshot of ${rows} rows does not fit the ${limit}-row context.`,
				{ code: 'ARGUMENT', context: { rows, limit } },
			)
		}
		if (rows === 0) {
			this.#cached = []
			this.#settled = []
			this.#state = undefined
			this.#checkpoint = undefined
			this.#key = undefined
			this.#loaded = false
			return
		}
		const run = this.#forward.load
		if (run === undefined) {
			throw new InferError(
				'The backbone runs over a forward seam that does not support load; use a forward that implements load, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		const span = architecture.groups * architecture.head
		const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
		const lazy = snapshot.format !== 'F32' && rows > 0 && attention > 0
		const eagerly = lazy ? undefined : this.#unpack(snapshot)
		if (lazy) this.#validateSnapshotPages(rows, snapshot.format, snapshot.pages)
		if (this.#hybrid && (snapshot.delta === undefined || snapshot.delta.past !== rows)) {
			throw new InferError(
				`A cache snapshot for a base with delta blocks carries a delta state at its ${rows} rows.`,
				{ code: 'FORMAT', context: { rows, past: snapshot.delta?.past ?? -1 } },
			)
		}
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const count = computeDeltaCount(architecture, architecture.layers)
		const delta: DeltaState | undefined =
			this.#hybrid && snapshot.delta !== undefined
				? {
						past: rows,
						windows: Array.from({ length: count }, () => new Float32Array(windowSize)),
						matrices: Array.from({ length: count }, () => new Float32Array(matrixSize)),
					}
				: undefined
		if (delta !== undefined && snapshot.delta !== undefined) {
			decodeDeltaSnapshot(snapshot.delta, delta)
		}
		const state: CacheState =
			eagerly !== undefined
				? { rows, keys: eagerly[0], values: eagerly[1], ...(delta === undefined ? {} : { delta }) }
				: Backbone.#createLazyPackedState(
						rows,
						snapshot.format,
						attention,
						span,
						computeCacheRowBytes(span, snapshot.format),
						snapshot.pages,
						delta,
					)
		this.#cached = []
		this.#settled = []
		this.#state = undefined
		this.#checkpoint = undefined
		this.#key = undefined
		this.#loaded = false
		await run.call(this.#forward, { state })
		this.#cached = Array.from(snapshot.tokens)
		this.#settled = Array.from(snapshot.tokens)
		this.#loaded = true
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

	// Serializes work behind active forwards and before `destroy`.
	#runShared<T>(work: () => Promise<T> | T, signal?: AbortSignal): Promise<T> {
		this.#check(signal)
		const prior = Array.from(this.#forwards)
		return this.#track(this.#executeShared(prior, work, signal))
	}

	async #executeShared<T>(
		prior: ReadonlyArray<Promise<unknown>>,
		work: () => Promise<T> | T,
		signal?: AbortSignal,
	): Promise<T> {
		await this.#follow(prior, signal)
		return await work()
	}

	// Waits for every forward that arrived earlier, then checks the signal and `destroy`.
	async #follow(
		prior: ReadonlyArray<Promise<unknown>>,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await Promise.allSettled(prior)
		this.#check(signal)
	}

	// Drops the forward's resident adapters of the digests after earlier forwards settle.
	async #evict(prior: ReadonlyArray<Promise<unknown>>, digests: readonly Digest[]): Promise<void> {
		await this.#follow(prior, undefined)
		await this.#forward.evict?.({ digests })
	}

	// Switches or clears the active adapter after earlier forwards settle, clearing cached KV, delta,
	// and parked slot state when `#bindings === 1`, or parking and restoring through the Cache Bag
	// when `#bindings > 1`.
	async #adapt(
		prior: ReadonlyArray<Promise<unknown>>,
		next: AdapterInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const same = this.#adapter?.digest === next?.digest && this.#adapter?.scale === next?.scale
		if (this.#bindings <= 1) {
			if (this.#forward.adapt !== undefined) {
				await this.#forward.adapt(next === undefined ? {} : { adapter: next, scale: next.scale })
			}
			if (!same) {
				this.#epoch += 1
				this.#cached = []
				this.#settled = []
				this.#checkpoint = undefined
				this.#state = undefined
				this.#parked = new Map()
				this.#snapshots = []
				this.#key = undefined
				this.#loaded = false
			}
			this.#adapter = next
			return
		}
		const prevKey = this.#bindingKey(this.#adapter, this.#patch)
		const nextKey = this.#bindingKey(next, this.#patch)
		if (prevKey === nextKey) {
			if (this.#forward.adapt !== undefined) {
				await this.#forward.adapt(next === undefined ? {} : { adapter: next, scale: next.scale })
			}
			if (!same) this.#epoch += 1
			this.#adapter = next
			return
		}
		const liveCached = this.#cached
		const savedLive =
			liveCached.length > 0 &&
			this.#forward.save !== undefined &&
			this.#fitsBudget(countSequenceRows(liveCached), false)
				? await this.#forward.save({ rows: countSequenceRows(liveCached) })
				: undefined
		this.#check(signal, 'The adapter switch')
		const packedLive = this.#packOptionalState(liveCached, savedLive)
		const keepLive =
			packedLive !== undefined && packedLive.bytes <= this.#budget ? packedLive : undefined
		if (this.#forward.adapt !== undefined) {
			await this.#forward.adapt(next === undefined ? {} : { adapter: next, scale: next.scale })
		}
		const prevParked = this.#parked
		const prevSnapshots = this.#snapshots
		const prevLiveKey = this.#key
		const prevLiveLoaded = this.#loaded
		this.#adapter = next
		this.#epoch += 1
		this.#cached = []
		this.#settled = []
		this.#checkpoint = undefined
		this.#state = undefined
		this.#key = undefined
		this.#loaded = false
		this.#parked = new Map()
		this.#snapshots = []
		const restored = this.#bag.get(nextKey)
		if (restored !== undefined) {
			this.#bag.delete(nextKey)
			this.#parked = restored.parked
			this.#snapshots = restored.snapshots
		}
		if (keepLive !== undefined || prevParked.size > 0 || prevSnapshots.length > 0) {
			this.#evictBagCount()
			this.#bagOrder += 1
			this.#bag.set(prevKey, {
				parked: prevParked,
				snapshots: prevSnapshots,
				...(keepLive === undefined ? {} : { live: keepLive }),
				...(prevLiveKey === undefined ? {} : { liveKey: prevLiveKey }),
				liveLoaded: prevLiveLoaded,
				order: this.#bagOrder,
			})
		}
		this.#enforceBudget(0)
		if (restored?.live !== undefined && this.#forward.load !== undefined) {
			this.#check(signal, 'The adapter switch')
			await this.#forward.load({ state: this.#unpackState(restored.live) })
			this.#cached = restored.live.cached
			this.#key = restored.liveKey
			this.#loaded = restored.liveLoaded
		}
	}

	// Switches or clears the active section patch after earlier forwards settle, clearing cached KV,
	// delta, and parked slot state when `#bindings === 1`, or parking and restoring through the Cache
	// Bag when `#bindings > 1`.
	async #section(
		prior: ReadonlyArray<Promise<unknown>>,
		next: SectionInterface | undefined,
		signal: AbortSignal | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const same = this.#patch?.digest === next?.digest
		if (this.#bindings <= 1) {
			if (this.#forward.section !== undefined) {
				await this.#forward.section(next === undefined ? {} : { patch: next })
			}
			if (!same) {
				this.#epoch += 1
				this.#cached = []
				this.#settled = []
				this.#checkpoint = undefined
				this.#state = undefined
				this.#parked = new Map()
				this.#snapshots = []
				this.#key = undefined
				this.#loaded = false
			}
			this.#patch = next
			return
		}
		const prevKey = this.#bindingKey(this.#adapter, this.#patch)
		const nextKey = this.#bindingKey(this.#adapter, next)
		if (prevKey === nextKey) {
			if (this.#forward.section !== undefined) {
				await this.#forward.section(next === undefined ? {} : { patch: next })
			}
			if (!same) this.#epoch += 1
			this.#patch = next
			return
		}
		const liveCached = this.#cached
		const savedLive =
			liveCached.length > 0 &&
			this.#forward.save !== undefined &&
			this.#fitsBudget(countSequenceRows(liveCached), false)
				? await this.#forward.save({ rows: countSequenceRows(liveCached) })
				: undefined
		this.#check(signal, 'The section patch switch')
		const packedLive = this.#packOptionalState(liveCached, savedLive)
		const keepLive =
			packedLive !== undefined && packedLive.bytes <= this.#budget ? packedLive : undefined
		if (this.#forward.section !== undefined) {
			await this.#forward.section(next === undefined ? {} : { patch: next })
		}
		const prevParked = this.#parked
		const prevSnapshots = this.#snapshots
		const prevLiveKey = this.#key
		const prevLiveLoaded = this.#loaded
		this.#patch = next
		this.#epoch += 1
		this.#cached = []
		this.#settled = []
		this.#checkpoint = undefined
		this.#state = undefined
		this.#key = undefined
		this.#loaded = false
		this.#parked = new Map()
		this.#snapshots = []
		const restored = this.#bag.get(nextKey)
		if (restored !== undefined) {
			this.#bag.delete(nextKey)
			this.#parked = restored.parked
			this.#snapshots = restored.snapshots
		}
		if (keepLive !== undefined || prevParked.size > 0 || prevSnapshots.length > 0) {
			this.#evictBagCount()
			this.#bagOrder += 1
			this.#bag.set(prevKey, {
				parked: prevParked,
				snapshots: prevSnapshots,
				...(keepLive === undefined ? {} : { live: keepLive }),
				...(prevLiveKey === undefined ? {} : { liveKey: prevLiveKey }),
				liveLoaded: prevLiveLoaded,
				order: this.#bagOrder,
			})
		}
		this.#enforceBudget(0)
		if (restored?.live !== undefined && this.#forward.load !== undefined) {
			this.#check(signal, 'The section patch switch')
			await this.#forward.load({ state: this.#unpackState(restored.live) })
			this.#cached = restored.live.cached
			this.#key = restored.liveKey
			this.#loaded = restored.liveLoaded
		}
	}

	// Evaluates teacher-forced cross-entropy loss and logprobs cold from position 0.
	async #score(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		prompt: number,
		signal: AbortSignal | undefined,
	): Promise<ScoreResult> {
		await this.#follow(prior, signal)
		await this.#parkLiveForCold(signal)
		this.#state = undefined
		this.#settled = []
		this.#key = undefined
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
		await this.#parkLiveForCold(signal)
		this.#state = undefined
		this.#settled = []
		this.#key = undefined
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
		await this.#parkLiveForCold(signal)
		this.#state = undefined
		this.#settled = []
		this.#key = undefined
		this.#cached = this.#hybrid
			? []
			: this.#cached.slice(0, computeSharedPrefix(this.#cached, tokens))
		return this.#forward.embed({ tokens, depth, check: () => this.#check(signal) })
	}

	// Draws one token id from the candidates a device-side selection read, refusing a draw outside
	// the vocabulary.
	#pick(top: SelectResult, sampler: SamplerInterface | undefined): number {
		const { vocabulary } = this.#context.architecture
		const token =
			sampler !== undefined && typeof sampler.select === 'function'
				? sampler.select(top)
				: (top.ids[0] ?? 0)
		if (matchesOutOfVocabulary(token, vocabulary)) {
			throw new InferError(
				`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		return token
	}

	// Runs multiple consecutive greedy decode tokens in one `advance` submission when supported,
	// storing any returned pre-batch delta state for `#rewind` on hybrid models.
	async #advanceTokens(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		count: number,
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<AdvanceResult> {
		await this.#follow(prior, signal)
		this.#settled = []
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
		this.#state = result.state
		return result
	}

	// Runs device-side top-k selection on a forward seam that implements `SelectForwardInterface`,
	// with the sampler's bias and recent-token penalties applied before the cut.
	async #selectTop(
		prior: ReadonlyArray<Promise<unknown>>,
		sequence: readonly SequenceEntry[],
		limit: number,
		adjustment: Pick<SelectCommand, 'bias' | 'penalty'>,
		signal: AbortSignal | undefined,
		key: string | undefined,
		bitset?: Uint32Array,
	): Promise<SelectResult> {
		await this.#follow(prior, signal)
		this.#settled = []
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
			...adjustment,
			...(bitset === undefined ? {} : { bitset }),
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
		this.#settled = []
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
		this.#settled = []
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
		this.#settled = []
		await this.#select(key)
		this.#state = undefined
		this.#cached = []
		this.#loaded = false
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

	// Runs a generation's prefix of token ids on the slot a key names, reusing what the cache or a
	// shorter snapshot holds of it, and keeps the forward's copy of its rows as a prefix snapshot. A
	// prefix a snapshot already holds runs nothing, because the generation's first forward loads it
	// or the live cache covers it; the capture marks that snapshot used most recently. A prefix no
	// snapshot holds keeps none while a longer held snapshot starts the generation's prompt: the
	// first forward loads that one, so running the prefix would forward rows the generation never
	// needs. It keeps none either while the slot's rows start the prompt and run past the prefix,
	// where the first forward continues them: cutting them back to the prefix would forward again
	// what the slot holds, every row of it on a base with delta blocks. A prefix that ends where the
	// first forward would start over the slot's rows runs nothing and keeps the copy of the rows the
	// slot holds. A shorter snapshot the prefix continues from is not marked used, so the prefix
	// kept here drops it before a snapshot a generation named. Rows a `load` wrote serve no prefix,
	// because their zero ids may stand for an image's rows, so the prefix runs past them.
	async #capture(
		prior: ReadonlyArray<Promise<unknown>>,
		prefix: readonly number[],
		sequence: readonly SequenceEntry[],
		signal: AbortSignal | undefined,
		key: string | undefined,
	): Promise<void> {
		await this.#follow(prior, signal)
		const held = this.#snapshots.find(
			(slot) =>
				slot.cached.length === prefix.length &&
				computeSharedPrefix(slot.cached, prefix) === prefix.length,
		)
		if (held !== undefined) {
			this.#touchSnapshot(held)
			return
		}
		const longest = this.#recall(sequence, sequence.length - 1)
		if (longest !== undefined && longest.cached.length > prefix.length) return
		const run = this.#forward.save
		if (run === undefined) return
		this.#settled = []
		await this.#select(key)
		// The rows of the slot the first forward continues: on a base with delta blocks, all of them or
		// none.
		const live = this.#loaded ? [] : this.#cached
		const shared = computeSharedPrefix(live, sequence)
		const whole = shared === live.length && shared < sequence.length
		const reach = Math.min(shared, sequence.length - 1)
		if ((whole || !this.#hybrid) && reach > prefix.length) return
		// Where the first forward would start at the prefix's end, the forward holds the prefix's rows
		// as a forward over them leaves them, and their copy is taken with no forward: on a base with
		// delta blocks, only when the slot holds no row past them, because a delta block's state
		// stands after every row it ran.
		if (reach !== prefix.length || (this.#hybrid && live.length !== prefix.length)) {
			const past = await this.#rewind(prefix, 1, false, false)
			const metered = this.#emitter.count('metric') > 0
			const begun = metered ? performance.now() : 0
			await this.#forward.predict({ sequence: prefix, past, check: () => this.#check(signal) })
			if (metered) this.#rate(prefix.length - past, begun)
			this.#cached = prefix
		}
		if (!this.#fitsBudget(prefix.length, true)) return
		this.#keep(prefix, await run.call(this.#forward, { rows: prefix.length }))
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
		this.#settled = []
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

	// Reports whether `rows` of attention cache fit within `#budget` before calling `forward.save`.
	#fitsBudget(rows: number, exact: boolean): boolean {
		if (rows === 0) return true
		const format: CacheFormat = this.#context.strict || exact ? 'F32' : 'Q8_0'
		return computeCachePageBytes(this.#context.architecture, rows, format) <= this.#budget
	}

	// Moves the slot a key names into the forward's cache before a forward runs on it. With one slot,
	// the key takes the forward's slot, rows and all. With more, it parks the forward's slot when a key
	// names it and its list holds rows, first dropping the parked slot used least recently when every
	// slot would be held, then loads the key's parked copy, or leaves the list empty for the key.
	async #select(key: string | undefined): Promise<void> {
		if (key === undefined || key === this.#key) return
		const target = this.#parked.get(key)
		if (this.#slots === 1 && target === undefined) {
			this.#key = key
			return
		}
		const live = this.#key
		const cached = this.#cached
		const others = Array.from(this.#parked).filter(([held]) => held !== key)
		const parks = this.#slots > 1 && live !== undefined && cached.length > 0
		const saved =
			parks && this.#fitsBudget(countSequenceRows(cached), false)
				? await this.#forward.save?.({ rows: countSequenceRows(cached) })
				: undefined
		const packed = this.#packOptionalState(cached, saved)
		const keepLive = packed !== undefined && packed.bytes <= this.#budget ? packed : undefined
		const oldest =
			others.length + (parks ? 1 : 0) >= this.#slots
				? Math.min(...others.map(([, slot]) => slot.order))
				: undefined
		const kept = oldest === undefined ? others : others.filter(([, slot]) => slot.order !== oldest)
		this.#parked = new Map(kept)
		if (live !== undefined && keepLive !== undefined) {
			this.#enforceBudget(keepLive.bytes)
			if (this.#totalCacheBytes() + keepLive.bytes <= this.#budget) {
				const updated = new Map(this.#parked)
				updated.set(live, keepLive)
				this.#parked = updated
			}
		}
		this.#key = key
		this.#state = undefined
		this.#settled = []
		this.#checkpoint = undefined
		this.#cached = []
		this.#loaded = false
		if (target === undefined) return
		await this.#forward.load?.({ state: this.#unpackState(target) })
		this.#cached = target.cached
	}

	// Picks the first row a forward over a sequence runs, leaving `need` rows at its end to run, and
	// sets the cached list to what that forward leaves claimed. On a base with delta blocks it has the
	// forward write a round's copy back and rerun the rows it keeps when the sequence leaves the list
	// inside them. Where no round's copy serves, it has the forward load the one checkpoint a draft
	// round took, when the sequence keeps that checkpoint's whole prefix, so only the rows after the
	// prefix run again. A prefix snapshot whose tokens the sequence starts with, and which reaches
	// past every other way to keep rows, loads instead, and is marked used most recently unless
	// `touch` is `false`. Without `allowLoaded`, rows a `load` wrote count as none, so only a prefix
	// snapshot or row 0 serves.
	async #rewind(
		sequence: readonly SequenceEntry[],
		need: number,
		allowLoaded = true,
		touch = true,
	): Promise<number> {
		const cold = this.#loaded && !allowLoaded
		const cached = cold ? [] : this.#cached
		const state = cold ? undefined : this.#state
		const checkpoint = cold ? undefined : this.#checkpoint
		this.#state = undefined
		this.#checkpoint = undefined
		if (cold) this.#loaded = false
		const shared = computeSharedPrefix(cached, sequence)
		const bound = sequence.length - need
		const reach = Math.min(shared, bound)
		const stored = this.#recall(sequence, bound)
		const stretch = stored?.cached.length ?? 0
		if (!this.#hybrid) {
			if (stored !== undefined && stretch > reach) return this.#restore(stored, touch)
			this.#cached = sequence.slice(0, reach)
			if (reach === 0) this.#loaded = false
			return countSequenceRows(this.#cached)
		}
		this.#cached = []
		if (shared === cached.length && cached.length <= bound && stretch <= cached.length) {
			if (cached.length === 0) this.#loaded = false
			return countSequenceRows(cached)
		}
		const kept = countSequenceRows(sequence.slice(0, reach))
		if (
			state !== undefined &&
			kept >= state.past &&
			this.#forward.restore !== undefined &&
			stretch <= reach
		) {
			const metered = this.#emitter.count('metric') > 0
			const begun = metered ? performance.now() : 0
			await this.#forward.restore({ state, count: kept - state.past })
			if (metered) this.#emitter.emit('metric', 'restore', performance.now() - begun)
			return kept
		}
		if (
			checkpoint !== undefined &&
			this.#forward.load !== undefined &&
			shared < cached.length &&
			checkpoint.cached.length <= bound &&
			stretch <= checkpoint.cached.length &&
			computeSharedPrefix(checkpoint.cached, sequence) === checkpoint.cached.length
		) {
			await this.#forward.load({ state: checkpoint.cache })
			return checkpoint.cached.length
		}
		if (stored !== undefined) return this.#restore(stored, touch)
		this.#loaded = false
		return 0
	}

	// Finds the longest prefix snapshot whose token ids a sequence starts with, at most `bound` long.
	// A snapshot holds token ids alone, so an image embedding in the sequence never matches one.
	#recall(
		sequence: readonly SequenceEntry[],
		bound: number,
	):
		| {
				readonly cached: readonly SequenceEntry[]
				readonly rows: number
				readonly format: CacheFormat
				readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
				readonly delta?: DeltaSnapshot
				readonly bytes: number
				readonly order: number
		  }
		| undefined {
		return this.#snapshots
			.filter(
				(slot) =>
					slot.cached.length <= bound &&
					computeSharedPrefix(slot.cached, sequence) === slot.cached.length,
			)
			.reduce<
				| {
						readonly cached: readonly SequenceEntry[]
						readonly rows: number
						readonly format: CacheFormat
						readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
						readonly delta?: DeltaSnapshot
						readonly bytes: number
						readonly order: number
				  }
				| undefined
			>(
				(best, slot) =>
					best === undefined || slot.cached.length > best.cached.length ? slot : best,
				undefined,
			)
	}

	// Loads a prefix snapshot into the forward's cache, marks it used most recently when `touch` is
	// `true`, and returns the rows it holds. On a base with delta blocks the cached list stays empty
	// until the forward resolves.
	async #restore(
		stored: {
			readonly cached: readonly SequenceEntry[]
			readonly rows: number
			readonly format: CacheFormat
			readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
			readonly delta?: DeltaSnapshot
			readonly bytes: number
			readonly order: number
		},
		touch: boolean,
	): Promise<number> {
		const run = this.#forward.load
		this.#cached = []
		this.#loaded = false
		if (run === undefined) return 0
		if (touch) this.#touchSnapshot(stored)
		await run.call(this.#forward, { state: this.#unpackState(stored) })
		this.#cached = this.#hybrid ? [] : stored.cached
		return stored.cached.length
	}

	// Marks an already-packed snapshot as most recently used without unpacking or re-packing.
	#touchSnapshot(stored: {
		readonly cached: readonly SequenceEntry[]
		readonly rows: number
		readonly format: CacheFormat
		readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
		readonly delta?: DeltaSnapshot
		readonly bytes: number
		readonly order: number
	}): void {
		const others = this.#snapshots.filter(
			(slot) =>
				slot.cached.length !== stored.cached.length ||
				computeSharedPrefix(slot.cached, stored.cached) !== stored.cached.length,
		)
		this.#slotOrder += 1
		this.#snapshots = [{ ...stored, order: this.#slotOrder }, ...others]
			.toSorted((left, right) => right.order - left.order)
			.slice(0, this.#capacity)
	}

	// Packs and keeps a prefix snapshot as most recently used, replacing any of the same token ids,
	// dropping the ones used least recently past the capacity, then enforcing `#budget`. The capacity
	// drops first, so the budget never drops a binding or a parked slot to make room beside a
	// snapshot this call drops anyway. A prefix snapshot rests exact in both kernel modes, so a
	// forward that loads it computes what a forward from row 0 computes.
	#keep(cached: readonly SequenceEntry[], cache: CacheState): void {
		if (this.#capacity === 0) return
		this.#slotOrder += 1
		const packed = this.#packState(cached, cache, this.#slotOrder, true)
		if (packed.bytes > this.#budget) return
		const others = this.#snapshots.filter(
			(slot) =>
				slot.cached.length !== cached.length ||
				computeSharedPrefix(slot.cached, cached) !== cached.length,
		)
		this.#snapshots = others
			.toSorted((left, right) => right.order - left.order)
			.slice(0, this.#capacity - 1)
		this.#enforceBudget(packed.bytes)
		if (this.#totalCacheBytes() + packed.bytes > this.#budget) return
		this.#snapshots = [packed, ...this.#snapshots]
	}

	// Reports a forward's prompt rate to a `metric` listener as `prefill`, in rows per second, when it
	// ran more than one row over a measurable time.
	#rate(rows: number, begun: number): void {
		const elapsed = performance.now() - begun
		if (rows > 1 && elapsed > 0) this.#emitter.emit('metric', 'prefill', (rows * 1000) / elapsed)
	}
}
