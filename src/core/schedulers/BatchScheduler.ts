import type { OptionFieldsFor } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type {
	AdapterInterface,
	AdaptOptions,
	Architecture,
	BatchEventMap,
	BatchForwardInterface,
	BatchPage,
	BatchSchedulerInterface,
	BatchSchedulerOptions,
	BatchSpan,
	BatchStats,
	CacheFormat,
	DeltaSnapshot,
	DeltaState,
	Digest,
	GenerationOptions,
	GenerationReason,
	GenerationResult,
	MaskInterface,
	MaskState,
	PrefixInput,
	RotaryPosition,
	SamplerInterface,
	ScoreInput,
	ScoreResult,
	SelectResult,
	SequenceEntry,
	TokenizerInterface,
} from '../types.js'
import {
	defaultOption,
	isFiniteNumber,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	BACKBONE_LIMIT,
	BATCH_BLOCK,
	BATCH_CHUNK,
	BATCH_PREFIXES,
	BATCH_SLOTS,
	FORWARD_CHUNK,
	SHA256_PATTERN,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	checkAdapterBinding,
	checkCount,
	checkDestroyed,
	checkForward,
	checkGeneration,
	checkSignal,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaSnapshotBytes,
	computeDeltaStateSizes,
	computeMixers,
	computePrefixHash,
	computeRotaryPositions,
	computeTopK,
	countSequenceRows,
	decodeDeltaSnapshot,
	encodeDeltaSnapshot,
	matchesCount,
	matchesOutOfVocabulary,
	quoteFaultText,
	renderNumber,
	resolveSelectAdjustment,
} from '../helpers.js'
import { isCacheFormat, isSelectForward } from '../validators.js'
import { Sampler } from '../samplers/Sampler.js'

/**
 * Runs iteration-level continuous batching over one batch-capable forward seam with block-paged
 * attention KV caches, exclusive fixed-slot hybrid delta states, LRU radix prefix caching, and
 * epoch-fenced adapter swaps.
 *
 * @remarks
 * Each `step` coalesces active decoding sequences (`1` token each) and chunked prefill slices into
 * a single contiguous `M = B_dec + rows_prefill` activation slab (`M <= min(chunk, limit)`),
 * amortizing base weight reads across concurrent requests while keeping every sequence's paged KV
 * table and `DeltaState` slot isolated. Attention KV pages store `block` tokens in `'F32'`,
 * `'F16'`, or `'Q8_0'`, allocate on demand, share read-only across prefix-cache hits with
 * reference counting and copy-on-write on partial-page append, and release immediately on EOS,
 * abort, or `destroy`. On hybrid `qwen35` architectures, live `DeltaState` pool slots remain
 * strictly `'F32'` and are never shared mutably across requests, while resting prefix snapshots
 * under `'F16'` or `'Q8_0'` narrow once to `'F16'` (falling back to `'F32'` on overflow).
 *
 * A generation whose options carry a `prefix` over a token-id prompt, with `prefixes` above 0, rounds
 * each count the `prefix` names down to a whole `block` and ends a prefill chunk on each such
 * boundary. On a hybrid architecture it keeps the radix blocks up to the last boundary alone, with
 * one `DeltaState` snapshot at each boundary, and runs the prefill chunks after the last with
 * `writeback: false`, so the forward reads back no delta state and no KV rows past it. A later
 * prompt resumes at the deepest boundary it shares whose snapshot is held. `prefixes` bounds the
 * held snapshots, and the one used least recently drops first. A prompt marks the boundaries it
 * shares used from the shallowest to the deepest, so a head that conversations share is the first
 * dropped when one conversation's loop holds more boundaries than `prefixes`, and a conversation
 * over that head then runs from row 0. Without a `prefix`, a hybrid prompt snapshots each chunk's
 * end.
 *
 * `adapt` places an admission fence, drains active slots of the prior epoch, updates the forward's
 * adapter, and clears the prefix cache whenever `(adapter?.digest, scale)` changes. `destroy`
 * rejects waiting and active callers with the `DESTROYED` code, frees every page, slot, and prefix
 * snapshot, and destroys the forward and emitter.
 *
 * @example
 * ```ts
 * const scheduler = new BatchScheduler({ forward, tokenizer, architecture, digest, slots: 8 })
 * const logits = await scheduler.predict([1, 2, 3])
 * await scheduler.destroy()
 * ```
 */
export class BatchScheduler implements BatchSchedulerInterface {
	readonly #forward: BatchForwardInterface
	readonly #tokenizer: TokenizerInterface
	readonly #architecture: Architecture
	readonly #digest: Digest
	readonly #limit: number
	readonly #slots: number
	readonly #block: number
	readonly #chunk: number
	readonly #cache: CacheFormat
	readonly #prefixCap: number
	readonly #bindings: number
	readonly #hybrid: boolean
	readonly #deltaCount: number
	readonly #deltaWindowSize: number
	readonly #deltaMatrixSize: number
	readonly #deltaBytes: number
	readonly #deltaSlotElems: number
	readonly #rowBytes: number
	readonly #pageBytes: number
	readonly #emitter: Emitter<BatchEventMap>
	readonly #deltaPoolBacking: readonly Float32Array[]
	readonly #deltaPool: readonly DeltaState[]
	readonly #deltaZeroed: Uint8Array
	readonly #deltaSnapshotPool: Array<{
		readonly backing: Float32Array
		readonly windows: readonly Float32Array[]
		readonly matrices: readonly Float32Array[]
	}> = []
	readonly #pages = new Map<number, { readonly page: BatchPage; readonly refs: number }>()
	readonly #prefixNodes = new Map<
		string,
		{
			readonly binding: string
			readonly hash: string
			readonly parent: string
			readonly entries: readonly SequenceEntry[]
			readonly rows: number
			readonly full: boolean
			readonly pageId: number
			readonly delta?: DeltaSnapshot
			readonly deltaBacking?: Float32Array
			readonly order: number
		}
	>()
	readonly #bindingOrder = new Map<string, number>()
	readonly #waiting: Array<{
		readonly id: number
		readonly mode: 'predict' | 'generate'
		readonly prompt: readonly SequenceEntry[]
		readonly promptRows: number
		readonly positions: readonly RotaryPosition[]
		readonly sampler?: SamplerInterface
		readonly mask?: MaskInterface
		readonly maxTokens: number
		readonly boundaries?: readonly number[]
		readonly signal?: AbortSignal
		readonly cleanup: () => void
		readonly predict?: PromiseWithResolvers<Float32Array<ArrayBuffer>>
		readonly queue: Array<
			| { readonly done: false; readonly token: number }
			| { readonly done: true; readonly result: GenerationResult }
			| { readonly done: true; readonly error: unknown }
		>
		readonly waiters: Array<
			PromiseWithResolvers<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
			>
		>
	}> = []
	readonly #active = new Map<
		number,
		{
			readonly id: number
			readonly slot: number
			readonly mode: 'predict' | 'generate'
			readonly prompt: readonly SequenceEntry[]
			readonly promptRows: number
			readonly positions: readonly RotaryPosition[]
			readonly sequence: SequenceEntry[]
			readonly history: number[]
			readonly held: number[]
			readonly sampler?: SamplerInterface
			readonly mask?: MaskInterface
			maskState?: MaskState
			readonly maxTokens: number
			readonly boundaries?: readonly number[]
			readonly signal?: AbortSignal
			readonly cleanup: () => void
			readonly predict?: PromiseWithResolvers<Float32Array<ArrayBuffer>>
			readonly queue: Array<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
				| { readonly done: true; readonly error: unknown }
			>
			readonly waiters: Array<
				PromiseWithResolvers<
					| { readonly done: false; readonly token: number }
					| { readonly done: true; readonly result: GenerationResult }
				>
			>
			readonly pages: number[]
			readonly prefixHashes: string[]
			readonly progress: Int32Array
			readonly state: { readonly phase: 'prefilling' | 'decoding' | 'aborted' }
		}
	>()
	readonly #aborted = new Set<number>()
	readonly #fences = new Set<symbol>()
	readonly #drainers = new Set<PromiseWithResolvers<void>>()
	#adapter: AdapterInterface | undefined
	#nextJobId = 0
	#nextPageId = 0
	#prefixOrder = 0
	#bindingClock = 0
	#hits = 0
	#misses = 0
	#epoch = 0
	#scheduled = false
	#driving = false
	#busy: Promise<unknown> = Promise.resolve()
	#inBatch = false
	#destroyed = false

	/**
	 * Creates a continuous batch scheduler over a batch-capable forward seam.
	 *
	 * @remarks
	 * Refuses an invalid digest, non-positive `limit`, `slots`, `block`, or `chunk`, invalid `cache`
	 * format, negative `prefixes`, or non-finite adapter scale with the `ARGUMENT` code, and an
	 * adapter that does not fit the architecture or digest with the `BINDING` code.
	 *
	 * @param options - The forward seam, tokenizer, architecture, digest, slot/page/chunk/cache
	 * bounds, prefix snapshot budget, initial adapter, and emitter hooks
	 */
	constructor(options: BatchSchedulerOptions) {
		const resolved = resolveOptions(
			options,
			{
				forward: requiredOption(
					(value): value is BatchForwardInterface =>
						isObject(value) && 'batch' in value && 'predict' in value,
				),
				tokenizer: requiredOption(
					(value): value is TokenizerInterface =>
						isObject(value) && 'ends' in value && 'bytes' in value,
				),
				architecture: requiredOption(
					(value): value is Architecture =>
						isObject(value) && 'family' in value && 'dimension' in value && 'layers' in value,
				),
				digest: requiredOption(isString),
				limit: defaultOption(isNumber, BACKBONE_LIMIT),
				slots: defaultOption(isNumber, BATCH_SLOTS),
				block: defaultOption(isNumber, BATCH_BLOCK),
				chunk: defaultOption(isNumber, BATCH_CHUNK),
				cache: defaultOption(isCacheFormat, 'F32'),
				prefixes: defaultOption(isNumber, BATCH_PREFIXES),
				bindings: defaultOption(isNumber, 1),
				adapter: optionalOption(
					(value): value is AdapterInterface =>
						isObject(value) &&
						'digest' in value &&
						'family' in value &&
						'scale' in value &&
						'pairs' in value,
				),
				on: optionalOption((value): value is EmitterHooks<BatchEventMap> => isRecord(value)),
				error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
			} satisfies OptionFieldsFor<BatchSchedulerOptions>,
			{
				door: 'BatchScheduler',
				refuse: (fault) => {
					if (fault.key === 'digest') {
						return new InferError(
							`A batch scheduler needs a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(String(fault.received))}.`,
							{ code: 'ARGUMENT', context: { digest: fault.received } },
						)
					}
					if (fault.key === 'cache') {
						return new InferError(
							`A batch scheduler admits F32, F16, or Q8_0 attention KV caches; it received ${quoteFaultText(String(fault.received))}.`,
							{ code: 'ARGUMENT', context: { cache: fault.received } },
						)
					}
					const cause = optionFaultToError(fault, 'BatchScheduler')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (!SHA256_PATTERN.test(candidate.digest)) {
						throw new InferError(
							`A batch scheduler needs a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(candidate.digest)}.`,
							{ code: 'ARGUMENT', context: { digest: candidate.digest } },
						)
					}
					checkCount(candidate.limit, 'A batch scheduler', 'limit')
					checkCount(candidate.slots, 'A batch scheduler', 'slots')
					checkCount(candidate.block, 'A batch scheduler', 'block')
					checkCount(candidate.chunk, 'A batch scheduler', 'chunk')
					checkCount(candidate.bindings, 'A batch scheduler', 'bindings')
					if (!matchesCount(candidate.prefixes, 0)) {
						throw new InferError(
							`A batch scheduler needs a non-negative integer prefix budget; it received ${String(candidate.prefixes)}.`,
							{ code: 'ARGUMENT', context: { prefixes: candidate.prefixes } },
						)
					}
					if (candidate.adapter !== undefined) {
						if (!isFiniteNumber(candidate.adapter.scale)) {
							throw new InferError(
								`A batch scheduler adapter needs a finite scale; it received ${renderNumber(candidate.adapter.scale)}.`,
								{ code: 'ARGUMENT', context: { scale: candidate.adapter.scale } },
							)
						}
						checkAdapterBinding(candidate.adapter, candidate.architecture, candidate.digest)
					}
				},
			},
		)
		const {
			forward,
			tokenizer,
			architecture,
			digest,
			limit,
			slots,
			block,
			chunk,
			cache,
			prefixes,
			bindings,
			adapter,
		} = resolved
		this.#forward = forward
		this.#tokenizer = tokenizer
		this.#architecture = architecture
		this.#digest = digest
		this.#limit = limit
		this.#slots = slots
		this.#block = block
		this.#chunk = chunk
		this.#cache = cache
		this.#prefixCap = prefixes
		this.#bindings = bindings
		this.#adapter = adapter
		const mixers = computeMixers(architecture)
		const deltaCount = mixers.filter((mixer) => mixer === 'delta').length
		this.#hybrid = deltaCount > 0
		this.#deltaCount = deltaCount
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		this.#deltaWindowSize = windowSize
		this.#deltaMatrixSize = matrixSize
		this.#deltaBytes = deltaCount * (windowSize + matrixSize) * Float32Array.BYTES_PER_ELEMENT
		const span = architecture.groups * architecture.head
		this.#rowBytes = computeCacheRowBytes(span, cache)
		this.#pageBytes = computeCachePageBytes(architecture, block, cache)
		this.#deltaSlotElems = deltaCount * (windowSize + matrixSize)
		this.#deltaPoolBacking = this.#hybrid
			? Array.from({ length: slots }, () => new Float32Array(this.#deltaSlotElems))
			: []
		this.#deltaPool = this.#deltaPoolBacking.map((backing) => ({
			past: 0,
			windows: Array.from({ length: deltaCount }, (_, index) =>
				backing.subarray(index * windowSize, (index + 1) * windowSize),
			),
			matrices: Array.from({ length: deltaCount }, (_, index) =>
				backing.subarray(
					deltaCount * windowSize + index * matrixSize,
					deltaCount * windowSize + (index + 1) * matrixSize,
				),
			),
		}))
		this.#deltaZeroed = new Uint8Array(this.#hybrid ? slots : 0).fill(1)
		this.#emitter = new Emitter<BatchEventMap>(
			pickDefined({ on: resolved.on, error: resolved.error }),
		)
	}

	get architecture(): Architecture {
		return this.#architecture
	}

	get digest(): Digest {
		return this.#digest
	}

	get tokenizer(): TokenizerInterface {
		return this.#tokenizer
	}

	get limit(): number {
		return this.#limit
	}

	get adapter(): AdapterInterface | undefined {
		return this.#adapter
	}

	get emitter(): EmitterInterface<BatchEventMap> {
		return this.#emitter
	}

	/**
	 * Executes one coalesced iteration over active decode and chunked prefill requests, returning
	 * the total packed token rows `M` processed (`0` when idle).
	 *
	 * @param signal - Cancels the iteration; rejects with the `ABORT` code
	 * @returns The total packed row count processed in this iteration
	 */
	async step(signal?: AbortSignal): Promise<number> {
		this.#check(signal, 'The batch step')
		return this.#serialize(() => this.#runStep(signal, true))
	}

	/**
	 * Predicts next-token logits for a sequence through continuous batching and prefix caching.
	 *
	 * @param sequence - Token ids and optional image embeddings, filling 1 to `limit` rows
	 * @param signal - Cancels this request without disturbing sibling slots
	 * @returns A fresh `[vocabulary]` logit array
	 */
	async predict(
		sequence: readonly SequenceEntry[],
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>> {
		this.#check(signal, 'The forward')
		const entries = Array.from(sequence)
		checkForward(entries, this.#architecture.layers, this.#architecture, this.#limit)
		const promptRows = countSequenceRows(entries)
		const positions = computeRotaryPositions(entries)
		const resolver = Promise.withResolvers<Float32Array<ArrayBuffer>>()
		const id = this.#nextJobId + 1
		this.#nextJobId = id
		const cleanup = this.#bindAbort(id, signal)
		this.#waiting.push({
			id,
			mode: 'predict',
			prompt: entries,
			promptRows,
			positions,
			maxTokens: 0,
			...(signal === undefined ? {} : { signal }),
			cleanup,
			predict: resolver,
			queue: [],
			waiters: [],
		})
		this.#scheduleDrive()
		return resolver.promise
	}

	/**
	 * Generates token ids after a prompt through continuous batched iterations.
	 *
	 * @param sequence - Prompt token ids and optional image embeddings, filling 1 to `limit - 1` rows
	 * @param options - Optional sampler, cap on new tokens, and prefix boundaries
	 * @param signal - Cancels this request without disturbing sibling slots
	 * @returns An async generator yielding drawn token ids and settling with `GenerationResult`
	 */
	async *generate(
		sequence: readonly SequenceEntry[],
		options: GenerationOptions = {},
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		this.#check(signal, 'The generation')
		const entries = Array.from(sequence)
		checkGeneration(entries, options, this.#architecture, this.#limit)
		if (options.drafter !== undefined) {
			throw new InferError(
				'A batch scheduler runs continuous batched decoding without a speculative drafter.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (options.shift !== undefined) {
			throw new InferError(
				'A batch scheduler manages paged KV blocks directly and does not support context shift.',
				{ code: 'UNSUPPORTED' },
			)
		}
		const promptRows = countSequenceRows(entries)
		const positions = computeRotaryPositions(entries)
		// The radix cache keys token-id prompts alone, in whole blocks, so each count the prefix names
		// rounds down to one, and counts that round to the same block are one boundary.
		const named = options.prefix ?? []
		const boundaries =
			this.#prefixCap > 0 && entries.length === promptRows
				? [
						...new Set(
							(typeof named === 'number' ? [named] : named).map(
								(count) => Math.floor(Math.min(count, promptRows) / this.#block) * this.#block,
							),
						),
					]
						.filter((count) => count > 0)
						.toSorted((left, right) => left - right)
				: []
		const id = this.#nextJobId + 1
		this.#nextJobId = id
		const cleanup = this.#bindAbort(id, signal)
		const waiting = this.#waiting
		const job: (typeof waiting)[number] = {
			id,
			mode: 'generate',
			prompt: entries,
			promptRows,
			positions,
			...(options.sampler === undefined ? {} : { sampler: options.sampler }),
			...(options.mask === undefined ? {} : { mask: options.mask }),
			maxTokens: options.limit ?? Number.POSITIVE_INFINITY,
			...(boundaries.length > 0 ? { boundaries } : {}),
			...(signal === undefined ? {} : { signal }),
			cleanup,
			queue: [],
			waiters: [],
		}
		waiting.push(job)
		try {
			for (;;) {
				const item = await this.#pull(job)
				if (item.done) return item.result
				yield item.token
				this.#check(signal, 'The generation')
			}
		} finally {
			this.#cancelJob(id, new InferError('The generation ended.', { code: 'ABORT' }), false)
		}
	}

	/**
	 * Evaluates teacher-forced cross-entropy loss and per-position log-probabilities over a sequence.
	 *
	 * @param sequence - Token ids and optional prompt image embeddings
	 * @param options - Optional prompt boundary (default `1`) and abort signal
	 * @returns Mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	async score(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult> {
		const signal = options?.signal
		this.#check(signal, 'The forward')
		const entries = Array.from(sequence)
		checkForward(entries, this.#architecture.layers, this.#architecture, this.#limit)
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
		const run = this.#forward.score
		if (run === undefined) {
			throw new InferError(
				'The batch scheduler runs over a forward seam that does not support score.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return this.#serialize(async () => {
			this.#check(signal, 'The forward')
			return run.call(this.#forward, {
				sequence: entries,
				prompt,
				check: () => this.#check(signal, 'The forward'),
			})
		})
	}

	/**
	 * Computes packed `[tokens.length, architecture.dimension]` mean-pooled prefix embeddings in one pass.
	 *
	 * @param tokens - Token ids, from 1 to `limit`
	 * @param options - Optional layer depth (default `architecture.layers`) and abort signal
	 * @returns Packed prefix embeddings
	 */
	async prefixes(
		tokens: Uint32Array | readonly number[],
		options?: PrefixInput,
	): Promise<Float32Array<ArrayBuffer>> {
		const signal = options?.signal
		this.#check(signal, 'The forward')
		const depth = options?.depth ?? this.#architecture.layers
		const list = Array.from(tokens)
		checkForward(list, depth, this.#architecture, this.#limit)
		const run = this.#forward.prefixes
		if (run === undefined) {
			throw new InferError(
				'The batch scheduler runs over a forward seam that does not support prefixes.',
				{ code: 'UNSUPPORTED' },
			)
		}
		return this.#serialize(async () => {
			this.#check(signal, 'The forward')
			return run.call(this.#forward, {
				tokens: Uint32Array.from(list),
				depth,
				check: () => this.#check(signal, 'The forward'),
			})
		})
	}

	/**
	 * Drains the active adapter epoch behind a fence, switches or clears the active LoRA adapter,
	 * and clears the prefix cache whenever `(adapter?.digest, scale)` changes.
	 *
	 * @param adapter - The LoRA adapter to bind, or undefined to clear
	 * @param options - Optional scale override and abort signal
	 */
	async adapt(adapter?: AdapterInterface, options?: AdaptOptions): Promise<void> {
		const signal = options?.signal
		this.#check(signal, 'The adapter switch')
		if (options?.scale !== undefined && !isFiniteNumber(options.scale)) {
			throw new InferError(
				`A batch scheduler adapter needs a finite scale; it received ${renderNumber(options.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: options.scale } },
			)
		}
		const scale = options?.scale ?? adapter?.scale
		if (adapter !== undefined) {
			if (!isFiniteNumber(scale)) {
				throw new InferError(
					`A batch scheduler adapter needs a finite scale; it received ${renderNumber(scale)}.`,
					{ code: 'ARGUMENT', context: { scale } },
				)
			}
			checkAdapterBinding(adapter, this.#architecture, this.#digest)
			if (scale !== 0 && this.#forward.adapt === undefined) {
				throw new InferError(
					'The batch scheduler runs over a forward seam that does not support adapters.',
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
		const fence = Symbol('adapt')
		this.#fences.add(fence)
		try {
			await this.#drainActive(signal)
			await this.#serialize(async () => {
				this.#check(signal, 'The adapter switch')
				const prevKey = this.#adapterKey(this.#adapter)
				const nextKey = this.#adapterKey(next)
				const same = this.#adapter?.digest === next?.digest && this.#adapter?.scale === next?.scale
				if (this.#forward.adapt !== undefined) {
					await this.#forward.adapt(next === undefined ? {} : { adapter: next, scale: next.scale })
				}
				this.#adapter = next
				if (!same) {
					this.#epoch += 1
					if (this.#bindings <= 1) {
						if (prevKey !== nextKey) this.#clearPrefixes()
					} else {
						this.#bindingClock += 1
						this.#bindingOrder.set(nextKey, this.#bindingClock)
						this.#evictBindings(nextKey)
					}
					this.#emitter.emit('adapt', this.#epoch, next?.digest)
				}
			})
		} finally {
			this.#fences.delete(fence)
			if (this.#fences.size === 0 && this.#waiting.length > 0) this.#scheduleDrive()
		}
	}

	/**
	 * Drops the adapter weights the scheduler's forward keeps resident for the named digests, between
	 * iterations and without draining the active epoch.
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
		const dropped = Array.from(digests)
		await this.#serialize(async () => {
			this.#check(undefined)
			await this.#forward.evict?.({ digests: dropped })
		})
	}

	/**
	 * Returns a point-in-time snapshot of queue, slot, paged KV, prefix cache, and epoch telemetry.
	 *
	 * @returns The telemetry snapshot
	 */
	stats(): BatchStats {
		const pageBytes = this.#pages.size * this.#pageBytes
		const snapshotBytes = this.#hybrid
			? Array.from(this.#prefixNodes.values()).reduce(
					(sum, node) =>
						sum + (node.delta === undefined ? 0 : computeDeltaSnapshotBytes(node.delta)),
					0,
				)
			: 0
		const poolBytes = this.#destroyed ? 0 : this.#slots * this.#deltaBytes
		const pooledSnapshotBytes = this.#destroyed
			? 0
			: this.#deltaSnapshotPool.length * this.#deltaBytes
		return {
			queued: this.#waiting.length,
			active: this.#active.size,
			slots: this.#slots,
			pages: this.#pages.size,
			capacity: this.#block,
			hits: this.#hits,
			misses: this.#misses,
			prefixes: this.#prefixNodes.size,
			epoch: this.#epoch,
			bytes: pageBytes + poolBytes + snapshotBytes + pooledSnapshotBytes,
		}
	}

	/**
	 * Rejects pending work, releases all slots, KV pages, delta pools, and prefix snapshots, and
	 * destroys the underlying forward and emitter; a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		const failure = new InferError('The batch scheduler has been destroyed.', { code: 'DESTROYED' })
		for (const job of this.#waiting.splice(0, this.#waiting.length)) {
			job.cleanup()
			this.#rejectPending(job, failure)
		}
		for (const drainer of this.#drainers) drainer.reject(failure)
		this.#drainers.clear()
		for (const active of Array.from(this.#active.values())) {
			this.#aborted.add(active.id)
			active.cleanup()
			this.#rejectPending(active, failure)
		}
		await Promise.allSettled([this.#busy])
		for (const active of Array.from(this.#active.values())) {
			this.#releaseSlot(active.slot)
		}
		this.#clearPrefixes()
		this.#pages.clear()
		this.#aborted.clear()
		this.#fences.clear()
		try {
			await this.#forward.destroy()
		} finally {
			this.#emitter.destroy()
		}
	}

	#check(signal: AbortSignal | undefined, subject = 'The batch scheduler'): void {
		checkDestroyed(this.#destroyed, 'The batch scheduler')
		checkSignal(signal, subject)
	}

	// Serializes exclusive forward access (`step`, `score`, `prefixes`, `adapt`, `evict`).
	async #serialize<T>(work: () => Promise<T>): Promise<T> {
		const prior = this.#busy
		const gate = Promise.withResolvers<void>()
		this.#busy = gate.promise
		await prior.catch(() => undefined)
		try {
			return await work()
		} finally {
			gate.resolve()
		}
	}

	// Pulls the next yielded token or final generation result for a generator request.
	#pull(job: {
		readonly queue: Array<
			| { readonly done: false; readonly token: number }
			| { readonly done: true; readonly result: GenerationResult }
			| { readonly done: true; readonly error: unknown }
		>
		readonly waiters: Array<
			PromiseWithResolvers<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
			>
		>
	}): Promise<
		| { readonly done: false; readonly token: number }
		| { readonly done: true; readonly result: GenerationResult }
	> {
		const queued = job.queue.shift()
		if (queued !== undefined) {
			if (queued.done && 'error' in queued) return Promise.reject(queued.error)
			return Promise.resolve(queued)
		}
		const waiter = Promise.withResolvers<
			| { readonly done: false; readonly token: number }
			| { readonly done: true; readonly result: GenerationResult }
		>()
		job.waiters.push(waiter)
		this.#scheduleDrive()
		return waiter.promise
	}

	// Delivers a token or final generation result to a waiting consumer or buffers it in order.
	#deliver(
		target: {
			readonly queue: Array<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
				| { readonly done: true; readonly error: unknown }
			>
			readonly waiters: Array<
				PromiseWithResolvers<
					| { readonly done: false; readonly token: number }
					| { readonly done: true; readonly result: GenerationResult }
				>
			>
		},
		item:
			| { readonly done: false; readonly token: number }
			| { readonly done: true; readonly result: GenerationResult },
	): void {
		const waiter = target.waiters.shift()
		if (waiter !== undefined) {
			waiter.resolve(item)
			return
		}
		target.queue.push(item)
	}

	// Rejects any pending predict or generator waiters on a job and queues the error for future pulls.
	#rejectPending(
		target: {
			readonly predict?: PromiseWithResolvers<Float32Array<ArrayBuffer>>
			readonly queue: Array<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
				| { readonly done: true; readonly error: unknown }
			>
			readonly waiters: Array<
				PromiseWithResolvers<
					| { readonly done: false; readonly token: number }
					| { readonly done: true; readonly result: GenerationResult }
				>
			>
		},
		error: unknown,
	): void {
		target.predict?.reject(error)
		while (target.waiters.length > 0) {
			target.waiters.shift()?.reject(error)
		}
		target.queue.push({ done: true, error })
	}

	// Registers a one-shot abort listener for a request and returns its removal handle.
	#bindAbort(id: number, signal: AbortSignal | undefined): () => void {
		if (signal === undefined) return () => undefined
		const scope = new AbortController()
		signal.addEventListener(
			'abort',
			() => {
				this.#cancelJob(
					id,
					new InferError('The batch request was aborted.', {
						code: 'ABORT',
						cause: signal.reason,
					}),
					true,
				)
			},
			{ once: true, signal: scope.signal },
		)
		return () => scope.abort()
	}

	// Cancels one waiting or active job without perturbing sibling slots; frees resources immediately
	// if outside an in-flight batch forward, or defers release until the active batch forward returns.
	#cancelJob(id: number, error: unknown, reject: boolean): void {
		const waitIndex = this.#waiting.findIndex((entry) => entry.id === id)
		if (waitIndex !== -1) {
			const removed = this.#waiting.splice(waitIndex, 1)[0]
			removed?.cleanup()
			if (removed !== undefined && reject) this.#rejectPending(removed, error)
			return
		}
		const active = Array.from(this.#active.values()).find((entry) => entry.id === id)
		if (active === undefined) return
		this.#aborted.add(id)
		active.cleanup()
		if (reject) this.#rejectPending(active, error)
		if (!this.#inBatch) {
			this.#releaseSlot(active.slot)
			this.#notifyDrained()
		}
	}

	// Schedules cooperative microtask driving so concurrent async callers coalesce into one step.
	#scheduleDrive(): void {
		if (this.#destroyed || this.#scheduled || this.#driving) return
		this.#scheduled = true
		queueMicrotask(() => {
			this.#scheduled = false
			void this.#drive()
		})
	}

	// Drives coalesced steps cooperatively while any admitted or waiting request has consumer demand.
	async #drive(): Promise<void> {
		if (this.#driving || this.#destroyed) return
		this.#driving = true
		try {
			for (;;) {
				if (this.#destroyed || !this.#hasDemand()) break
				const rows = await this.#serialize(() => this.#runStep(undefined, false))
				if (rows === 0) break
				// Drain microtasks until all active non-aborted generator consumers re-arm their
				// next pull (async* generate + for-await takes 3+ microtask hops per yielded token)
				// so all active slots coalesce into one M=B batch step.
				await this.#yieldConsumers()
			}
		} catch {
			// Request-level failures are delivered directly to their callers inside `#runStep`.
		} finally {
			this.#driving = false
			if (!this.#destroyed && this.#hasDemand()) this.#scheduleDrive()
		}
	}

	// Yields microtask hops until every active generator slot has re-armed a pull waiter or a
	// bounded microtask budget expires, letting concurrent `for await` consumers coalesce.
	async #yieldConsumers(): Promise<void> {
		for (let hop = 0; hop < 8; hop += 1) {
			if (this.#destroyed || this.#allActiveHaveDemand()) return
			await Promise.resolve()
		}
	}

	// Reports whether every non-aborted active generator slot awaits a token.
	#allActiveHaveDemand(): boolean {
		if (this.#active.size === 0) return false
		for (const active of this.#active.values()) {
			if (this.#aborted.has(active.id)) continue
			if (active.mode === 'generate' && active.waiters.length === 0) return false
		}
		return true
	}

	// Reports whether a step can progress: an active request awaits a result, or a waiting one has a free slot.
	#hasDemand(): boolean {
		const waitingDemand =
			this.#fences.size === 0 &&
			this.#active.size < this.#slots &&
			this.#waiting.some((job) => job.mode === 'predict' || job.waiters.length > 0)
		if (waitingDemand) return true
		for (const active of this.#active.values()) {
			if (this.#aborted.has(active.id)) return true
			if (active.mode === 'predict') return true
			if (active.waiters.length > 0) return true
		}
		return false
	}

	// Waits for all active slots of the current epoch to finish while rejecting on abort or destroy.
	async #drainActive(signal: AbortSignal | undefined): Promise<void> {
		if (this.#active.size === 0) return
		this.#scheduleDrive()
		const waiter = Promise.withResolvers<void>()
		this.#drainers.add(waiter)
		const scope = new AbortController()
		signal?.addEventListener(
			'abort',
			() => {
				this.#drainers.delete(waiter)
				waiter.reject(
					new InferError('The adapter switch was aborted.', {
						code: 'ABORT',
						cause: signal.reason,
					}),
				)
			},
			{ once: true, signal: scope.signal },
		)
		try {
			await waiter.promise
		} finally {
			this.#drainers.delete(waiter)
			scope.abort()
		}
	}

	// Resolves pending adapt drain waiters once every active slot of the prior epoch has settled.
	#notifyDrained(): void {
		if (this.#active.size > 0) return
		for (const drainer of this.#drainers) drainer.resolve()
		this.#drainers.clear()
	}

	// Runs one coalesced continuous-batch iteration: purges aborts, admits waiting jobs into free
	// slots, packs active decode + chunked prefill spans up to `min(chunk, limit)`, runs `forward.batch`,
	// updates prefix cache, draws tokens, and frees completed/aborted slots immediately.
	async #runStep(signal: AbortSignal | undefined, explicit: boolean): Promise<number> {
		this.#check(signal, 'The batch step')
		const metered = this.#emitter.count('metric') > 0
		const begun = metered ? performance.now() : 0
		this.#purgeAborted()
		this.#admitWaiting()
		this.#drainForced(explicit)
		const budget = Math.min(this.#chunk, this.#limit, FORWARD_CHUNK)
		const candidates = Array.from(this.#active.values()).filter(
			(active) =>
				!this.#aborted.has(active.id) &&
				(explicit || active.mode === 'predict' || active.waiters.length > 0),
		)
		const decoders = candidates.filter((active) => active.state.phase === 'decoding')
		const prefillers = candidates.filter((active) => active.state.phase === 'prefilling')
		const packed: Array<{
			readonly active: (typeof candidates)[number]
			readonly entries: readonly SequenceEntry[]
			readonly positions: readonly RotaryPosition[]
			readonly past: number
			readonly rows: number
			readonly readout: boolean
		}> = []
		let decodeRows = 0
		for (let index = 0; index < decoders.length && decodeRows < budget; index += 1) {
			const active = decoders[index]
			if (active === undefined) continue
			const past = active.progress[0] ?? 0
			const totalRows = active.promptRows + (active.progress[1] ?? 0)
			const pending = totalRows - past
			const rows = Math.min(pending, budget - decodeRows)
			if (rows <= 0) continue
			const startIndex = active.sequence.length - pending
			const entries = active.sequence.slice(startIndex, startIndex + rows)
			const lastPos = active.positions[active.positions.length - 1]
			const nextPromptPos =
				lastPos === undefined ? 0 : Math.max(lastPos[0], lastPos[1], lastPos[2]) + 1
			const basePos = nextPromptPos + (past - active.promptRows)
			const positions: RotaryPosition[] = Array.from({ length: rows }, (_, offset) => [
				basePos + offset,
				basePos + offset,
				basePos + offset,
			])
			packed.push({
				active,
				entries,
				positions,
				past,
				rows,
				readout: past + rows === totalRows,
			})
			decodeRows += rows
		}
		let prefillRows = 0
		for (
			let index = 0;
			index < prefillers.length && decodeRows + prefillRows < budget;
			index += 1
		) {
			const active = prefillers[index]
			if (active === undefined) continue
			const past = active.progress[0] ?? 0
			const remaining = budget - decodeRows - prefillRows
			const boundary = active.boundaries?.find((rows) => rows > past)
			// A chunk that would cross one of the caller's prefix boundaries stops on it, so a snapshot
			// lands there.
			const slice = this.#sliceEntries(
				active.prompt,
				past,
				boundary === undefined ? remaining : Math.min(remaining, boundary - past),
			)
			if (slice.rows === 0) continue
			const endRow = past + slice.rows
			const totalRows = active.promptRows + (active.progress[1] ?? 0)
			packed.push({
				active,
				entries: slice.entries,
				positions: active.positions.slice(past, endRow),
				past,
				rows: slice.rows,
				readout: endRow === totalRows,
			})
			prefillRows += slice.rows
		}
		// Masks run before any page is prepared, so a job one of them ends holds no prepared page.
		const bitsets = new Map<number, { readonly masked: boolean; readonly bitset?: Uint32Array }>()
		for (const { active } of packed) {
			if (!this.#holds(active) || active.mask === undefined || active.maskState === undefined) {
				continue
			}
			const read = this.#bitsetMaskSafe(active.mask, active.maskState)
			if (!this.#holds(active)) continue
			if (!read.ok) {
				active.cleanup()
				this.#rejectPending(active, read.error)
				this.#releaseSlot(active.slot)
				continue
			}
			bitsets.set(active.id, read)
		}
		try {
			const selectCapable = isSelectForward(this.#forward)
			// The `select` read can run caller code, so the filter follows it.
			const live = packed.filter((item) => this.#holds(item.active))
			if (live.length === 0) {
				this.#notifyDrained()
				return 0
			}
			const usedRows = live.reduce((sum, item) => sum + item.rows, 0)
			const decodes = live.some((item) => item.active.state.phase === 'decoding')
			const prefills = live.some((item) => item.active.state.phase === 'prefilling')
			const spans: BatchSpan[] = live.map((item) => {
				const pages = this.#preparePages(item.active.pages, item.past, item.rows)
				const delta = this.#hybrid ? this.#deltaPool[item.active.slot] : undefined
				// Both forwards may mutate `span.delta` (the CPU forward ignores `writeback`), so mark dirty first.
				if (this.#hybrid) this.#deltaZeroed[item.active.slot] = 0
				// Past the last of a caller's prefix boundaries, a hybrid prompt keeps no prefix node, so its
				// rows stay on the device; before it, the radix pages must hold their rows on the host.
				const writeback =
					!this.#hybrid ||
					(this.#prefixCap > 0 &&
						item.past < item.active.promptRows &&
						item.past < (item.active.boundaries?.at(-1) ?? item.active.promptRows))
				const { masked, bitset } = bitsets.get(item.active.id) ?? { masked: false }
				// A span's selection carries no bias or penalty, so a sampler with either reads full logits.
				const adjustment = resolveSelectAdjustment(
					item.active.sampler instanceof Sampler ? item.active.sampler.options : undefined,
				)
				const selection =
					selectCapable &&
					item.readout &&
					item.active.mode === 'generate' &&
					(!masked || bitset !== undefined) &&
					adjustment.bias === undefined &&
					adjustment.penalty === undefined
						? item.active.sampler === undefined
							? 1
							: item.active.sampler instanceof Sampler
								? item.active.sampler.limit
								: undefined
						: undefined
				return {
					entries: item.entries,
					past: item.past,
					positions: item.positions,
					pages,
					...(delta === undefined ? {} : { delta }),
					readout: item.readout,
					...(writeback ? {} : { writeback: false }),
					...(selection === undefined ? {} : { selection }),
					...(selection !== undefined && bitset !== undefined ? { bitset } : {}),
				}
			})
			this.#inBatch = true
			const result = await this.#forward.batch({
				spans,
				check: () => this.#check(signal, 'The batch step'),
			})
			this.#inBatch = false
			const logitsList = result.logits
			const selectionsList = result.selections
			const readouts = live.filter((item) => item.readout)
			for (const item of live) {
				const cursor = readouts.indexOf(item)
				const logits = item.readout ? logitsList[cursor] : undefined
				const selection = item.readout ? selectionsList?.[cursor] : undefined
				if (!this.#holds(item.active)) {
					this.#releaseSlot(item.active.slot)
					continue
				}
				const prevProcessed = item.active.progress[0] ?? 0
				const nextProcessed = prevProcessed + item.rows
				item.active.progress[0] = nextProcessed
				this.#cachePrefixBlocks(item.active, prevProcessed, nextProcessed)
				if (!this.#holds(item.active)) continue
				if (nextProcessed >= item.active.promptRows && !this.#releaseHeld(item.active)) continue
				const prefillTotal = item.active.promptRows + (item.active.progress[1] ?? 0)
				if (
					item.active.state.phase === 'prefilling' &&
					nextProcessed === item.active.promptRows &&
					prefillTotal > item.active.promptRows
				) {
					this.#active.set(item.active.slot, {
						...item.active,
						state: { phase: 'decoding' },
					})
				}
				if (!item.readout) continue
				if (logits === undefined) {
					item.active.cleanup()
					this.#rejectPending(
						item.active,
						new InferError('The batch forward returned fewer logit rows than requested readouts.', {
							code: 'THREAD',
						}),
					)
					this.#releaseSlot(item.active.slot)
					continue
				}
				if (item.active.mode === 'predict') {
					item.active.cleanup()
					item.active.predict?.resolve(logits)
					this.#releaseSlot(item.active.slot)
					continue
				}
				const drawn =
					selection !== undefined
						? this.#selectSafe(selection, item.active.sampler)
						: this.#drawSafe(
								logits,
								item.active.history,
								item.active.sampler,
								item.active.mask,
								item.active.maskState,
							)
				if (!this.#holds(item.active)) continue
				if (!drawn.ok) {
					item.active.cleanup()
					this.#rejectPending(item.active, drawn.error)
					this.#releaseSlot(item.active.slot)
					continue
				}
				const token = drawn.token
				if (item.active.mask !== undefined && item.active.maskState !== undefined) {
					const advanced = this.#advanceMaskSafe(item.active.mask, item.active.maskState, token)
					if (!this.#holds(item.active)) continue
					if (!advanced.ok) {
						item.active.cleanup()
						this.#rejectPending(item.active, advanced.error)
						this.#releaseSlot(item.active.slot)
						continue
					}
					item.active.maskState = advanced.state
				}
				if (this.#tokenizer.ends.includes(token)) {
					item.active.cleanup()
					this.#deliver(item.active, { done: true, result: { reason: 'end' } })
					this.#releaseSlot(item.active.slot)
					continue
				}
				item.active.sequence.push(token)
				item.active.history.push(token)
				const generated = (item.active.progress[1] ?? 0) + 1
				item.active.progress[1] = generated
				this.#emitter.emit('token', item.active.slot, token, false)
				if (!this.#holds(item.active)) continue
				this.#deliver(item.active, { done: false, token })
				const totalRows = item.active.promptRows + generated
				const reachedLimit = generated >= item.active.maxTokens
				const reachedContext = totalRows >= this.#limit
				if (reachedLimit || reachedContext) {
					const reason: GenerationReason = reachedContext ? 'context' : 'limit'
					item.active.cleanup()
					this.#deliver(item.active, { done: true, result: { reason } })
					this.#releaseSlot(item.active.slot)
					continue
				}
				if (item.active.state.phase !== 'decoding') {
					this.#active.set(item.active.slot, {
						...item.active,
						state: { phase: 'decoding' },
					})
				}
			}
			this.#purgeAborted()
			if (metered && decodes) {
				this.#emitter.emit('metric', prefills ? 'stall' : 'gap', performance.now() - begun)
			}
			this.#emitter.emit('step', usedRows, this.#active.size)
			this.#notifyDrained()
			return usedRows
		} catch (error) {
			this.#inBatch = false
			this.#purgeAborted()
			for (const { active } of packed) {
				if (!this.#holds(active)) continue
				active.cleanup()
				this.#rejectPending(active, error)
				this.#releaseSlot(active.slot)
			}
			this.#notifyDrained()
			throw error
		}
	}

	// Releases any active slots marked aborted outside an in-flight batch forward.
	#purgeAborted(): void {
		for (const active of Array.from(this.#active.values())) {
			if (this.#aborted.has(active.id)) {
				this.#releaseSlot(active.slot)
			}
		}
	}

	// Reports and delivers the forced ids held while the prompt was unread, emptying the list, and
	// returns whether the job still runs, which a listener ends by aborting it.
	#releaseHeld(active: {
		readonly id: number
		readonly slot: number
		readonly held: number[]
		readonly queue: Array<
			| { readonly done: false; readonly token: number }
			| { readonly done: true; readonly result: GenerationResult }
			| { readonly done: true; readonly error: unknown }
		>
		readonly waiters: Array<
			PromiseWithResolvers<
				| { readonly done: false; readonly token: number }
				| { readonly done: true; readonly result: GenerationResult }
			>
		>
	}): boolean {
		for (const token of active.held.splice(0)) {
			this.#emitter.emit('token', active.slot, token, true)
			if (!this.#holds(active)) return false
			this.#deliver(active, { done: false, token })
		}
		return this.#holds(active)
	}

	// Checks that a job still runs: caller code that aborts it empties its slot at once.
	#holds(active: { readonly id: number; readonly slot: number }): boolean {
		return (
			!this.#destroyed &&
			!this.#aborted.has(active.id) &&
			this.#active.get(active.slot)?.id === active.id
		)
	}

	// Appends deterministic forced tokens to active generate slots with demand before forward packing,
	// delivering each at once after the prompt is read and holding it before.
	#drainForced(explicit: boolean): void {
		for (const active of Array.from(this.#active.values())) {
			if (this.#destroyed) return
			if (active.mode !== 'generate' || this.#aborted.has(active.id)) continue
			if (!explicit && active.waiters.length === 0) continue
			if (active.mask === undefined || active.maskState === undefined) continue
			for (let step = 0; step < this.#limit; step += 1) {
				if (!this.#holds(active)) break
				const generatedBefore = active.progress[1] ?? 0
				const totalBefore = active.promptRows + generatedBefore
				if (generatedBefore >= active.maxTokens || totalBefore >= this.#limit) {
					if (!this.#releaseHeld(active)) break
					const reason: GenerationReason = totalBefore >= this.#limit ? 'context' : 'limit'
					active.cleanup()
					this.#deliver(active, { done: true, result: { reason } })
					this.#releaseSlot(active.slot)
					break
				}
				const forcedResult = this.#forceMaskSafe(active.mask, active.maskState)
				if (!this.#holds(active)) break
				if (!forcedResult.ok) {
					active.cleanup()
					this.#rejectPending(active, forcedResult.error)
					this.#releaseSlot(active.slot)
					break
				}
				const forced = forcedResult.tokens
				if (forced === undefined || forced.length === 0) break
				for (let index = 0; index < forced.length; index += 1) {
					if (!this.#holds(active)) break
					const currentGenerated = active.progress[1] ?? 0
					const currentTotal = active.promptRows + currentGenerated
					if (currentGenerated >= active.maxTokens || currentTotal >= this.#limit) {
						if (!this.#releaseHeld(active)) break
						const reason: GenerationReason = currentTotal >= this.#limit ? 'context' : 'limit'
						active.cleanup()
						this.#deliver(active, { done: true, result: { reason } })
						this.#releaseSlot(active.slot)
						break
					}
					const token = forced[index]
					if (token === undefined) break
					if (matchesOutOfVocabulary(token, this.#architecture.vocabulary)) {
						active.cleanup()
						this.#rejectPending(
							active,
							new InferError(
								`The mask forced ${token}, which is no id of the ${this.#architecture.vocabulary}-token vocabulary.`,
								{ code: 'ARGUMENT', context: { token } },
							),
						)
						this.#releaseSlot(active.slot)
						break
					}
					const advanced = this.#advanceMaskSafe(active.mask, active.maskState, token)
					if (!this.#holds(active)) break
					if (!advanced.ok) {
						active.cleanup()
						this.#rejectPending(active, advanced.error)
						this.#releaseSlot(active.slot)
						break
					}
					active.maskState = advanced.state
					if (this.#tokenizer.ends.includes(token)) {
						if (!this.#releaseHeld(active)) break
						active.cleanup()
						this.#deliver(active, { done: true, result: { reason: 'end' } })
						this.#releaseSlot(active.slot)
						break
					}
					active.sequence.push(token)
					active.history.push(token)
					const generated = currentGenerated + 1
					active.progress[1] = generated
					active.held.push(token)
					if ((active.progress[0] ?? 0) >= active.promptRows && !this.#releaseHeld(active)) break
					const totalRows = active.promptRows + generated
					if (generated >= active.maxTokens || totalRows >= this.#limit) {
						if (!this.#releaseHeld(active)) break
						const reason: GenerationReason = totalRows >= this.#limit ? 'context' : 'limit'
						active.cleanup()
						this.#deliver(active, { done: true, result: { reason } })
						this.#releaseSlot(active.slot)
						break
					}
				}
			}
		}
	}

	// Admits waiting FIFO requests into free slots while not fenced behind an `adapt()` drain. A request
	// takes its slot before its mask runs, so an abort, a destroy, or a fence from the mask reaches it.
	#admitWaiting(): void {
		for (let slot = 0; slot < this.#slots; slot += 1) {
			while (!this.#active.has(slot)) {
				if (this.#fences.size > 0 || this.#destroyed) return
				const next = this.#waiting.shift()
				if (next === undefined) return
				const history = next.prompt.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
				this.#active.set(slot, {
					id: next.id,
					slot,
					mode: next.mode,
					prompt: next.prompt,
					promptRows: next.promptRows,
					positions: next.positions,
					sequence: Array.from(next.prompt),
					history,
					held: [],
					...(next.sampler === undefined ? {} : { sampler: next.sampler }),
					...(next.mask === undefined ? {} : { mask: next.mask }),
					maxTokens: next.maxTokens,
					...(next.boundaries === undefined ? {} : { boundaries: next.boundaries }),
					...(next.signal === undefined ? {} : { signal: next.signal }),
					cleanup: next.cleanup,
					...(next.predict === undefined ? {} : { predict: next.predict }),
					queue: next.queue,
					waiters: next.waiters,
					pages: [],
					prefixHashes: [],
					progress: new Int32Array(3),
					state: { phase: 'prefilling' },
				})
				const active = this.#active.get(slot)
				if (active === undefined) return
				if (active.mask !== undefined) {
					const cleared = this.#clearMaskSafe(active.mask)
					if (!this.#holds(active)) continue
					if (!cleared.ok) {
						active.cleanup()
						this.#rejectPending(active, cleared.error)
						this.#releaseSlot(slot)
						continue
					}
					active.maskState = cleared.state
				}
				const matched = this.#matchPrefix(active.prompt, active.promptRows, slot)
				active.pages.push(...matched.pages)
				active.prefixHashes.push(...matched.prefixHashes)
				active.progress[0] = matched.rows
				active.progress[2] = Math.floor(matched.rows / this.#block)
			}
		}
	}

	// Extracts a contiguous prefix slice of `entries` starting at row `fromRow` fitting within `maxRows`.
	#sliceEntries(
		entries: readonly SequenceEntry[],
		fromRow: number,
		maxRows: number,
	): { readonly entries: readonly SequenceEntry[]; readonly rows: number } {
		const collected: SequenceEntry[] = []
		let cursor = 0
		let taken = 0
		for (let index = 0; index < entries.length; index += 1) {
			const entry = entries[index]
			if (entry === undefined) continue
			const span = typeof entry === 'number' ? 1 : entry.grid.columns * entry.grid.rows
			if (cursor + span <= fromRow) {
				cursor += span
				continue
			}
			if (taken > 0 && taken + span > maxRows) break
			collected.push(entry)
			taken += span
			cursor += span
			if (taken >= maxRows) break
		}
		return { entries: collected, rows: taken }
	}

	// Matches the longest cached prefix strictly shorter than `promptRows`, retaining its physical
	// KV pages and copying any hybrid `DeltaState` snapshot into the slot's exclusive pool buffers.
	#matchPrefix(
		prompt: readonly SequenceEntry[],
		promptRows: number,
		slot: number,
	): { readonly rows: number; readonly pages: number[]; readonly prefixHashes: string[] } {
		const maxMatch = promptRows - 1
		if (maxMatch <= 0 || this.#prefixNodes.size === 0 || prompt.length !== promptRows) {
			this.#misses += 1
			this.#zeroDeltaSlot(slot)
			return { rows: 0, pages: [], prefixHashes: [] }
		}
		const adapterKey = this.#adapterKey(this.#adapter)
		const matched: Array<{
			readonly hash: string
			readonly pageId: number
			readonly depth: number
			readonly delta?: DeltaSnapshot
			readonly deltaBacking?: Float32Array
		}> = []
		const fullHashes: string[] = []
		const fullBlocks = Math.floor(maxMatch / this.#block)
		let priorHash = ''
		let cursor = 0
		for (let blockIndex = 0; blockIndex < fullBlocks; blockIndex += 1) {
			const slice = prompt.slice(cursor, cursor + this.#block)
			const hash = computePrefixHash(adapterKey, priorHash, slice)
			fullHashes.push(hash)
			const node = this.#prefixNodes.get(hash)
			if (
				node === undefined ||
				node.binding !== adapterKey ||
				!this.#matchesEntries(node.entries, slice)
			) {
				break
			}
			this.#touchPrefix(hash)
			cursor += this.#block
			priorHash = hash
			matched.push({
				hash,
				pageId: node.pageId,
				depth: cursor,
				...(node.delta === undefined ? {} : { delta: node.delta }),
				...(node.deltaBacking === undefined ? {} : { deltaBacking: node.deltaBacking }),
			})
		}
		// Probe cached partial tail blocks extending `priorHash` (enabling `partialPageCow`).
		const remMax = Math.min(this.#block - 1, maxMatch - cursor)
		for (let len = remMax; len >= 1; len -= 1) {
			const slice = prompt.slice(cursor, cursor + len)
			const hash = computePrefixHash(adapterKey, priorHash, slice)
			const node = this.#prefixNodes.get(hash)
			if (
				node === undefined ||
				node.binding !== adapterKey ||
				!this.#matchesEntries(node.entries, slice)
			) {
				continue
			}
			if (this.#hybrid && node.delta === undefined) continue
			this.#touchPrefix(hash)
			matched.push({
				hash,
				pageId: node.pageId,
				depth: cursor + len,
				...(node.delta === undefined ? {} : { delta: node.delta }),
				...(node.deltaBacking === undefined ? {} : { deltaBacking: node.deltaBacking }),
			})
			break
		}
		// On hybrid models, trim to the deepest matched boundary carrying a live `DeltaState` snapshot.
		const effectiveLength = this.#hybrid
			? matched.findLastIndex((entry) => entry.delta !== undefined) + 1
			: matched.length
		if (effectiveLength <= 0) {
			this.#misses += 1
			this.#zeroDeltaSlot(slot)
			return { rows: 0, pages: [], prefixHashes: fullHashes }
		}
		const kept = matched.slice(0, effectiveLength)
		const pages = kept.map((entry) => {
			this.#retainPage(entry.pageId)
			return entry.pageId
		})
		const deepest = kept[kept.length - 1]
		if (this.#hybrid && deepest?.delta !== undefined) {
			this.#copyDeltaIntoSlot(deepest.delta, deepest.deltaBacking, slot)
		}
		this.#hits += 1
		return { rows: deepest?.depth ?? 0, pages, prefixHashes: fullHashes }
	}

	// Inserts newly completed full `block`-token prefix pages and prompt-end partial tail pages into
	// the LRU radix cache, retaining their KV pages and snapshotting hybrid `DeltaState` boundaries.
	// A hybrid request with a caller's prefix boundaries keeps the blocks up to the last alone, with a
	// `DeltaState` snapshot at each boundary.
	#cachePrefixBlocks(
		active: {
			readonly id: number
			readonly slot: number
			readonly prompt: readonly SequenceEntry[]
			readonly promptRows: number
			readonly pages: readonly number[]
			readonly prefixHashes: string[]
			readonly progress: Int32Array
			readonly boundaries?: readonly number[]
		},
		prevProcessed: number,
		nextProcessed: number,
	): void {
		if (this.#prefixCap === 0) return
		if (active.prompt.length !== active.promptRows) return
		const end = Math.min(nextProcessed, active.promptRows)
		if (end <= prevProcessed) return
		const adapterKey = this.#adapterKey(this.#adapter)
		const fullCount = Math.floor(end / this.#block)
		const cachedBlocks = Math.min(active.progress[2] ?? 0, active.prefixHashes.length)
		// Blocks below the watermark ended at or before `prevProcessed`, so only a hybrid prompt-end
		// pass revisits them (to reinsert pruned ancestors and keep the radix chain intact).
		const startBlock = this.#hybrid && end === active.promptRows ? 0 : cachedBlocks
		let priorHash = startBlock === 0 ? '' : (active.prefixHashes[startBlock - 1] ?? '')
		const reach = this.#hybrid
			? (active.boundaries?.at(-1) ?? active.promptRows)
			: active.promptRows
		for (let blockIndex = startBlock; blockIndex < fullCount; blockIndex += 1) {
			const start = blockIndex * this.#block
			const hash =
				active.prefixHashes[blockIndex] ??
				computePrefixHash(adapterKey, priorHash, active.prompt.slice(start, start + this.#block))
			active.prefixHashes[blockIndex] = hash
			const blockEnd = start + this.#block
			const pageId = active.pages[blockIndex]
			if (
				pageId !== undefined &&
				blockEnd <= reach &&
				(blockEnd > prevProcessed || (this.#hybrid && end === active.promptRows)) &&
				!this.#prefixNodes.has(hash)
			) {
				const slice = active.prompt.slice(start, blockEnd)
				const snapshot =
					this.#hybrid &&
					blockEnd === nextProcessed &&
					(active.boundaries === undefined || active.boundaries.includes(blockEnd))
						? this.#snapshotDeltaSlot(active.slot, blockEnd)
						: undefined
				this.#insertPrefixNode(
					adapterKey,
					hash,
					priorHash,
					slice,
					this.#block,
					true,
					pageId,
					snapshot?.delta,
					snapshot?.backing,
				)
				if (!this.#holds(active)) return
			}
			priorHash = hash
		}
		if (fullCount > cachedBlocks) active.progress[2] = fullCount
		// Cache partial prompt-end tail page so sibling requests sharing the prompt prefix trigger COW.
		if (end === active.promptRows && end % this.#block !== 0 && end <= reach) {
			const start = fullCount * this.#block
			const slice = active.prompt.slice(start, end)
			const hash = computePrefixHash(adapterKey, priorHash, slice)
			const pageId = active.pages[fullCount]
			if (pageId !== undefined && !this.#prefixNodes.has(hash)) {
				const snapshot = this.#hybrid ? this.#snapshotDeltaSlot(active.slot, end) : undefined
				this.#insertPrefixNode(
					adapterKey,
					hash,
					priorHash,
					slice,
					slice.length,
					false,
					pageId,
					snapshot?.delta,
					snapshot?.backing,
				)
			}
		}
	}

	// Inserts one radix prefix node, retains its physical KV page, and enforces LRU eviction limits.
	#insertPrefixNode(
		binding: string,
		hash: string,
		parent: string,
		entries: readonly SequenceEntry[],
		rows: number,
		full: boolean,
		pageId: number,
		delta: DeltaSnapshot | undefined,
		deltaBacking: Float32Array | undefined,
	): void {
		this.#retainPage(pageId)
		this.#prefixOrder += 1
		this.#bindingClock += 1
		this.#bindingOrder.set(binding, this.#bindingClock)
		this.#prefixNodes.set(hash, {
			binding,
			hash,
			parent,
			entries: Array.from(entries),
			rows,
			full,
			pageId,
			...(delta === undefined ? {} : { delta }),
			...(deltaBacking === undefined ? {} : { deltaBacking }),
			order: this.#prefixOrder,
		})
		this.#evictBindings(binding)
		this.#evictPrefixes(binding, hash)
	}

	// Evicts oldest inactive bindings whenever distinct cached bindings exceed `#bindings`.
	#evictBindings(activeBinding: string): void {
		const evictedCount = { total: 0 }
		for (;;) {
			const present = new Set<string>()
			for (const node of this.#prefixNodes.values()) present.add(node.binding)
			if (present.size <= this.#bindings) break
			const victim = Array.from(present)
				.filter((key) => key !== activeBinding)
				.reduce<readonly [string, number] | undefined>((best, key) => {
					const order = this.#bindingOrder.get(key) ?? 0
					return best === undefined || order < best[1] ? [key, order] : best
				}, undefined)
			if (victim === undefined) break
			for (const [hash, node] of Array.from(this.#prefixNodes.entries())) {
				if (node.binding !== victim[0]) continue
				this.#prefixNodes.delete(hash)
				this.#releasePage(node.pageId)
				this.#recycleDeltaSnapshot(node.delta, node.deltaBacking)
				evictedCount.total += 1
			}
			this.#bindingOrder.delete(victim[0])
		}
		if (evictedCount.total > 0) this.#emitter.emit('evict', evictedCount.total)
	}

	// Evicts least-recently-used prefix nodes within `binding` when exceeding snapshot or cache capacity.
	#evictPrefixes(binding: string, protectedHash?: string): void {
		const evicted = this.#hybrid
			? this.#evictHybridSnapshots(binding, protectedHash) +
				this.#pruneHybridOrphans(binding, protectedHash)
			: this.#evictAttentionNodes(binding, protectedHash)
		if (evicted > 0) this.#emitter.emit('evict', evicted)
	}

	// Evicts oldest hybrid delta snapshots in `binding` beyond `#prefixCap`, freeing leaf nodes immediately.
	#evictHybridSnapshots(binding: string, protectedHash?: string): number {
		const count = { evicted: 0 }
		for (let guard = 0; guard < 1024; guard += 1) {
			const deltaNodes = Array.from(this.#prefixNodes.values()).filter(
				(node) => node.binding === binding && node.delta !== undefined,
			)
			if (deltaNodes.length <= this.#prefixCap) break
			const sorted = deltaNodes
				.filter((node) => node.hash !== protectedHash)
				.toSorted((left, right) => left.order - right.order)
			const victim = sorted[0]
			if (victim === undefined) break
			const hasChild = Array.from(this.#prefixNodes.values()).some(
				(node) => node.binding === binding && node.parent === victim.hash,
			)
			if (hasChild) {
				this.#prefixNodes.set(victim.hash, {
					binding: victim.binding,
					hash: victim.hash,
					parent: victim.parent,
					entries: victim.entries,
					rows: victim.rows,
					full: victim.full,
					pageId: victim.pageId,
					order: victim.order,
				})
			} else {
				this.#prefixNodes.delete(victim.hash)
				this.#releasePage(victim.pageId)
				count.evicted += 1
			}
			this.#recycleDeltaSnapshot(victim.delta, victim.deltaBacking)
		}
		return count.evicted
	}

	// Prunes orphan non-delta hybrid leaves in `binding` that no longer lead to any live delta snapshot.
	#pruneHybridOrphans(binding: string, protectedHash?: string): number {
		const count = { pruned: 0 }
		for (let guard = 0; guard < 1024; guard += 1) {
			const parents = new Set<string>()
			for (const node of this.#prefixNodes.values()) {
				if (node.binding === binding && node.parent.length > 0) parents.add(node.parent)
			}
			const orphan = Array.from(this.#prefixNodes.values()).find(
				(node) =>
					node.binding === binding &&
					node.delta === undefined &&
					node.hash !== protectedHash &&
					!parents.has(node.hash),
			)
			if (orphan === undefined) break
			this.#prefixNodes.delete(orphan.hash)
			this.#releasePage(orphan.pageId)
			count.pruned += 1
		}
		return count.pruned
	}

	// Evicts least-recently-used attention prefix nodes in `binding` beyond `#prefixCap`.
	#evictAttentionNodes(binding: string, protectedHash?: string): number {
		const count = { evicted: 0 }
		for (let guard = 0; guard < 1024; guard += 1) {
			const size = Array.from(this.#prefixNodes.values()).filter(
				(node) => node.binding === binding,
			).length
			if (size <= this.#prefixCap) break
			const victim = this.#findEvictionVictim(binding, protectedHash)
			if (victim === undefined) break
			this.#prefixNodes.delete(victim.hash)
			this.#releasePage(victim.pageId)
			count.evicted += 1
		}
		return count.evicted
	}

	// Picks the least-recently-used leaf prefix node in `binding` (excluding the newly inserted node).
	#findEvictionVictim(
		binding: string,
		protectedHash?: string,
	): { readonly hash: string; readonly pageId: number } | undefined {
		const parents = new Set<string>()
		for (const node of this.#prefixNodes.values()) {
			if (node.binding === binding && node.parent.length > 0) parents.add(node.parent)
		}
		const all = Array.from(this.#prefixNodes.values()).filter(
			(node) => node.binding === binding && node.hash !== protectedHash,
		)
		const leaves = all.filter((node) => !parents.has(node.hash))
		const pool = leaves.length > 0 ? leaves : all
		const sorted = pool.toSorted((left, right) => left.order - right.order)
		const chosen = sorted[0]
		return chosen === undefined ? undefined : { hash: chosen.hash, pageId: chosen.pageId }
	}

	// Updates a prefix node's and its binding's LRU timestamp on a cache hit.
	#touchPrefix(hash: string): void {
		const existing = this.#prefixNodes.get(hash)
		if (existing === undefined) return
		this.#prefixOrder += 1
		this.#bindingClock += 1
		this.#bindingOrder.set(existing.binding, this.#bindingClock)
		this.#prefixNodes.set(hash, { ...existing, order: this.#prefixOrder })
	}

	// Clears all radix prefix cache entries and decrements reference counts on their KV pages.
	#clearPrefixes(): void {
		for (const node of this.#prefixNodes.values()) {
			this.#releasePage(node.pageId)
		}
		this.#prefixNodes.clear()
		this.#bindingOrder.clear()
		this.#deltaSnapshotPool.length = 0
	}

	// Prepares physical KV pages covering positions `[0, past + rows)`, allocating new pages on
	// demand and performing copy-on-write on any shared (`refs > 1`) partial tail page before write.
	#preparePages(pageIds: number[], past: number, rows: number): readonly BatchPage[] {
		const firstWrite = Math.floor(past / this.#block)
		const lastWrite = Math.floor((past + rows - 1) / this.#block)
		for (let pageIndex = firstWrite; pageIndex <= lastWrite; pageIndex += 1) {
			const existingId = pageIds[pageIndex]
			if (existingId === undefined) {
				pageIds[pageIndex] = this.#allocatePage().id
				continue
			}
			const entry = this.#pages.get(existingId)
			if (entry !== undefined && entry.refs > 1) {
				pageIds[pageIndex] = this.#clonePageForCow(existingId).id
			}
		}
		return pageIds.slice(0, lastWrite + 1).map((id) => {
			const entry = this.#pages.get(id)
			if (entry === undefined) {
				throw new InferError(`Physical KV page ${id} is missing from the paged arena.`, {
					code: 'THREAD',
					context: { page: id },
				})
			}
			return entry.page
		})
	}

	// Allocates one fresh physical KV page with reference count 1.
	#allocatePage(): BatchPage {
		const id = this.#nextPageId
		this.#nextPageId = id + 1
		const page: BatchPage = {
			id,
			format: this.#cache,
			block: this.#block,
			buffer: new ArrayBuffer(this.#pageBytes),
			stride: this.#rowBytes,
		}
		this.#pages.set(id, { page, refs: 1 })
		return page
	}

	// Increments a physical KV page's reference count.
	#retainPage(id: number): void {
		const entry = this.#pages.get(id)
		if (entry === undefined) return
		this.#pages.set(id, { page: entry.page, refs: entry.refs + 1 })
	}

	// Decrements a physical KV page's reference count and frees it immediately when it reaches 0.
	#releasePage(id: number): void {
		const entry = this.#pages.get(id)
		if (entry === undefined) return
		const nextRefs = entry.refs - 1
		if (nextRefs <= 0) {
			this.#pages.delete(id)
			return
		}
		this.#pages.set(id, { page: entry.page, refs: nextRefs })
	}

	// Allocates a fresh KV page, copies `oldId`'s bytes into it, and decrements `oldId`'s ref count.
	#clonePageForCow(oldId: number): BatchPage {
		const fresh = this.#allocatePage()
		const oldEntry = this.#pages.get(oldId)
		if (oldEntry !== undefined) {
			new Uint8Array(fresh.buffer).set(new Uint8Array(oldEntry.page.buffer))
		}
		this.#releasePage(oldId)
		return fresh
	}

	// Releases an active slot and decrements its KV page reference counts; the delta slot stays
	// dirty (`#deltaZeroed` is `0`) until the next admission zeroes it lazily or a prefix hit overwrites it.
	#releaseSlot(slot: number): void {
		const active = this.#active.get(slot)
		if (active === undefined) return
		this.#active.delete(slot)
		this.#aborted.delete(active.id)
		for (const pageId of active.pages) this.#releasePage(pageId)
		if (this.#waiting.length > 0) this.#scheduleDrive()
	}

	// Zeroes an exclusive hybrid `DeltaState` slot once per dirty period; fresh and zeroed slots return early.
	#zeroDeltaSlot(slot: number): void {
		if (!this.#hybrid || this.#deltaZeroed[slot] === 1) return
		const backing = this.#deltaPoolBacking[slot]
		if (backing === undefined) return
		backing.fill(0)
		this.#deltaZeroed[slot] = 1
	}

	// Restores a cached resting `DeltaSnapshot` into an exclusive active slot's live `F32` buffers,
	// copying the contiguous backing in one call when the snapshot carries one.
	#copyDeltaIntoSlot(
		snapshot: DeltaSnapshot,
		backing: Float32Array | undefined,
		slot: number,
	): void {
		const target = this.#deltaPool[slot]
		if (target === undefined) return
		this.#deltaZeroed[slot] = 0
		const targetBacking = this.#deltaPoolBacking[slot]
		if (snapshot.format === 'F32' && backing !== undefined && targetBacking !== undefined) {
			targetBacking.set(backing)
			return
		}
		decodeDeltaSnapshot(snapshot, target)
	}

	// Allocates one contiguous `F32` delta buffer with disjoint per-block window and matrix views.
	#allocateDeltaBuffers(): {
		readonly backing: Float32Array
		readonly windows: readonly Float32Array[]
		readonly matrices: readonly Float32Array[]
	} {
		const backing = new Float32Array(this.#deltaSlotElems)
		const windowSize = this.#deltaWindowSize
		const matrixSize = this.#deltaMatrixSize
		const windowSpan = this.#deltaCount * windowSize
		return {
			backing,
			windows: Array.from({ length: this.#deltaCount }, (_, index) =>
				backing.subarray(index * windowSize, (index + 1) * windowSize),
			),
			matrices: Array.from({ length: this.#deltaCount }, (_, index) =>
				backing.subarray(windowSpan + index * matrixSize, windowSpan + (index + 1) * matrixSize),
			),
		}
	}

	// Returns an evicted contiguous `F32` snapshot's buffers to the bounded recycle pool; the evicted
	// node no longer references them, so each backing sits in one node or in the pool, never both.
	#recycleDeltaSnapshot(delta: DeltaSnapshot | undefined, backing: Float32Array | undefined): void {
		if (delta === undefined || backing === undefined || delta.format !== 'F32') return
		if (this.#deltaSnapshotPool.length >= this.#prefixCap) return
		this.#deltaSnapshotPool.push({ backing, windows: delta.windows, matrices: delta.matrices })
	}

	// Snapshots an active slot's `DeltaState`, narrowing once to `'F16'` (with `'F32'` overflow
	// fallback) under quantized KV modes while preserving exact `'F32'` under `cache: 'F32'`, where the
	// copy lands in one recycled or fresh contiguous backing.
	#snapshotDeltaSlot(
		slot: number,
		past: number,
	): { readonly delta: DeltaSnapshot; readonly backing?: Float32Array } {
		if (this.#cache === 'F32') {
			const entry = this.#deltaSnapshotPool.pop() ?? this.#allocateDeltaBuffers()
			const slab = this.#deltaPoolBacking[slot]
			if (slab === undefined) entry.backing.fill(0)
			else entry.backing.set(slab)
			return {
				delta: { past, format: 'F32', windows: entry.windows, matrices: entry.matrices },
				backing: entry.backing,
			}
		}
		const source = this.#deltaPool[slot]
		return {
			delta: encodeDeltaSnapshot({
				past,
				windows: source?.windows ?? [],
				matrices: source?.matrices ?? [],
			}),
		}
	}

	// Draws one token id safely from GPU-selected top-k candidates or validates vocabulary bounds.
	#selectSafe(
		selection: SelectResult,
		sampler: SamplerInterface | undefined,
	):
		| { readonly ok: true; readonly token: number }
		| { readonly ok: false; readonly error: unknown } {
		try {
			const { vocabulary } = this.#architecture
			const token = sampler instanceof Sampler ? sampler.select(selection) : (selection.ids[0] ?? 0)
			if (matchesOutOfVocabulary(token, vocabulary)) {
				throw new InferError(
					`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
					{ code: 'ARGUMENT', context: { token } },
				)
			}
			return { ok: true, token }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Draws one token id safely from logits using optional mask, sampler, or greedy argmax.
	#drawSafe(
		logits: Float32Array,
		history: readonly number[],
		sampler: SamplerInterface | undefined,
		mask: MaskInterface | undefined,
		maskState: MaskState | undefined,
	):
		| { readonly ok: true; readonly token: number }
		| { readonly ok: false; readonly error: unknown } {
		try {
			const { vocabulary } = this.#architecture
			const scores = this.#applyMask(logits, mask, maskState)
			const token =
				sampler === undefined
					? (computeTopK(scores, 1)[0] ?? 0)
					: sampler.sample(scores, sampler instanceof Sampler ? history : Array.from(history))
			if (matchesOutOfVocabulary(token, vocabulary)) {
				throw new InferError(
					`The sampler drew ${token}, which is no id of the ${vocabulary}-token vocabulary.`,
					{ code: 'ARGUMENT', context: { token } },
				)
			}
			return { ok: true, token }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Returns logits unchanged unless an active non-free mask requires a mutable copy.
	#applyMask(
		logits: Float32Array,
		mask: MaskInterface | undefined,
		maskState: MaskState | undefined,
	): Float32Array {
		if (mask === undefined || maskState === undefined || maskState.free) return logits
		const scores = new Float32Array(logits)
		mask.mask(maskState, scores)
		return scores
	}

	// Initializes a sequence's token mask safely when admitting a waiting request.
	#clearMaskSafe(
		mask: MaskInterface,
	):
		| { readonly ok: true; readonly state: MaskState }
		| { readonly ok: false; readonly error: unknown } {
		try {
			return { ok: true, state: mask.clear() }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Advances a sequence's token mask safely after a token is drawn.
	#advanceMaskSafe(
		mask: MaskInterface,
		state: MaskState,
		token: number,
	):
		| { readonly ok: true; readonly state: MaskState }
		| { readonly ok: false; readonly error: unknown } {
		try {
			return { ok: true, state: mask.advance(state, token) }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Queries deterministic forced token ids safely from an active mask state.
	#forceMaskSafe(
		mask: MaskInterface,
		state: MaskState,
	):
		| { readonly ok: true; readonly tokens: readonly number[] | undefined }
		| { readonly ok: false; readonly error: unknown } {
		try {
			const tokens = mask.force?.(state)
			return { ok: true, tokens: tokens === undefined ? undefined : Array.from(tokens) }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Reads safely whether a mask state constrains the next token, and its bitset when it does.
	#bitsetMaskSafe(
		mask: MaskInterface,
		state: MaskState,
	):
		| { readonly ok: true; readonly masked: boolean; readonly bitset?: Uint32Array }
		| { readonly ok: false; readonly error: unknown } {
		try {
			if (state.free) return { ok: true, masked: false }
			const bitset = mask.bitset?.(state, this.#architecture.vocabulary)
			return { ok: true, masked: true, ...(bitset === undefined ? {} : { bitset }) }
		} catch (error) {
			return { ok: false, error }
		}
	}

	// Builds the canonical adapter binding string included in every prefix block hash.
	#adapterKey(adapter: AdapterInterface | undefined): string {
		if (adapter === undefined || adapter.scale === 0) return 'none'
		return `${adapter.digest}:${adapter.scale === 0 ? 0 : adapter.scale}`
	}

	// Checks exact entry-by-entry equality between a cached prefix slice and a prompt slice.
	#matchesEntries(left: readonly SequenceEntry[], right: readonly SequenceEntry[]): boolean {
		if (left.length !== right.length) return false
		for (let index = 0; index < left.length; index += 1) {
			const a = left[index]
			const b = right[index]
			if (typeof a === 'number' && typeof b === 'number') {
				if (a !== b) return false
				continue
			}
			if (typeof a === 'number' || typeof b === 'number') return false
			if (
				a === undefined ||
				b === undefined ||
				a.digest !== b.digest ||
				a.grid.columns !== b.grid.columns ||
				a.grid.rows !== b.grid.rows
			) {
				return false
			}
		}
		return true
	}
}
