import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdaptCommand,
	AdvanceCommand,
	AdvanceResult,
	BatchCommand,
	BatchForwardInterface,
	BatchResult,
	CacheState,
	DeltaState,
	Digest,
	EmbedCommand,
	EvictCommand,
	ExecutorContext,
	ForwardBatchValue,
	ForwardCall,
	ForwardCommand,
	ForwardFaultReply,
	ForwardPort,
	ForwardValueReply,
	LoadCommand,
	PackedCacheWire,
	PortForwardOptions,
	PredictCommand,
	PrefillResult,
	PrefixesCommand,
	RestoreCommand,
	RoundCommand,
	RoundResult,
	SaveCommand,
	ScoreCommand,
	ScoreResult,
	SectionCommand,
	SelectCommand,
	SelectForwardInterface,
	SelectResult,
	SequenceEntry,
	ShiftCommand,
} from '../types.js'
import {
	arrayOf,
	isArray,
	isFiniteNumber,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	isSharedArrayBuffer,
	isString,
	isUndefined,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
	unionOf,
} from '@orkestrel/contract'
import { isTimeoutSignal } from '@orkestrel/timeout'
import { FORWARD_IMAGE_LIMIT } from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	adapterToOptions,
	applyBatchPageRows,
	checkCount,
	checkDestroyed,
	collectBuffers,
	computeDeltaStamp,
	computeMixers,
	countSequenceRows,
	createLazyPackedCacheState,
	matchesDeltaStamp,
	readPackedCache,
	renderNumber,
	resolveThreadTimeout,
	sectionToOptions,
} from '../helpers.js'
import {
	isAdvanceResult,
	isCacheState,
	isForwardReply,
	isPackedCacheWire,
	isPrefillResult,
	isRoundResult,
	isScoreResult,
	isSelectResult,
	isUnsharedFloat32Array,
} from '../validators.js'

/**
 * Runs a backbone's whole forward pass in a forward worker on the far side of a message port: the
 * calling side of the seam, which posts each command as one request and settles it on the worker's
 * reply.
 *
 * @remarks
 * The worker, a `ForwardWorker` over the port's other end, has started and answered ready before
 * the forward is constructed. Every request carries its command's input as a copy, and the forward
 * transfers only buffers it allocated itself: page row copies, delta copies, projected adapter and
 * section arrays, token copies, and image value copies. It never transfers a caller's
 * `CacheState`, `DeltaState`, or `ImageEmbedding.values`. A reply's arrays are fresh arrays the
 * caller owns, transferred from the worker. Every reply is read through `isForwardReply` and the
 * command's own guard; a reply outside the protocol fails the forward with the `THREAD` code.
 *
 * An image embedding's values cross the port a single time: the forward and the worker each keep a
 * first-in, first-out cache of `FORWARD_IMAGE_LIMIT` digests, each recording a digest only beside a
 * value reply, and a later request naming the same digest sends only its `digest` and `grid`.
 *
 * A command's `check` runs before the request is posted, on each `block` or `pass` reply, and when
 * its value arrives. When `check` throws on a progress reply, the forward stores the request's id in
 * the shared stop slot where `options.stop` exists, or posts an `abort` request naming it, and the
 * request rejects with that error when the worker's reply arrives: a request never settles ahead of
 * its forward. A fault the worker reports rejects the request with an `InferError` of the fault's
 * code, message, and context. When `options.signal` aborts, every request in flight and every later
 * command rejects with its reason, as an `InferError` of the `THREAD` code where the reason is no
 * infer error.
 *
 * A `batch` reply names the delta slots the worker evicted, and the forward forgets each before its
 * next call, so a later span over that state uploads it again. A `batch` that rejects forgets every
 * delta slot its spans named, on both sides of the port.
 *
 * `destroy` posts the worker a destroy, waits for its reply for at most `options.timeout`, closes
 * the port, and calls `options.terminate`; every request still in flight, and every later command,
 * rejects with the `DESTROYED` code. A second call does nothing.
 *
 * @example
 * ```ts
 * const forward = new PortForward({ port, context, terminate: () => worker.terminate() })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * await forward.destroy()
 * ```
 */
export class PortForward implements SelectForwardInterface, BatchForwardInterface {
	readonly #port: ForwardPort
	readonly #context: ExecutorContext
	readonly #stop: Int32Array<SharedArrayBuffer> | undefined
	readonly #terminate: (() => void | Promise<void>) | undefined
	readonly #timeout: number
	readonly #scope = new AbortController()
	readonly #listener: (event: MessageEvent) => void
	readonly #destroyListener: (event: MessageEvent) => void
	#destroyId: number | undefined
	readonly #calls = new Map<number, ForwardCall>()
	readonly #images = new Set<Digest>()
	readonly #pageOrder = new Map<number, ArrayBuffer>()
	readonly #deltaStates = new Map<number, DeltaState>()
	readonly #adapters = new Map<Digest, readonly Digest[]>()
	readonly #adapterLimit: number
	readonly #bindingLimit: number
	#pages = new WeakMap<ArrayBuffer, { readonly id: number; readonly rows: number }>()
	#deltas = new WeakMap<
		DeltaState,
		{ readonly id: number; readonly past: number; readonly stamp: Float32Array }
	>()
	#nextDelta = 0
	#count = 0
	#epoch = 0
	#adapter: Digest | undefined
	#failure: InferError | undefined
	#destroyed = false

	/**
	 * Creates the calling side of a forward worker that has answered ready.
	 *
	 * @param options - The port, the calling side's context, the initial adapter's digest and
	 * member digests, the pooled adapter and binding cache bounds (each default `1`), the stop slot,
	 * the worker's failure signal, its termination, and the destroy's bound (default
	 * `THREAD_TIMEOUT`)
	 */
	constructor(options: PortForwardOptions) {
		const resolved = resolveOptions(
			options,
			{
				port: requiredOption(
					(value): value is ForwardPort =>
						isObject(value) && 'postMessage' in value && 'addEventListener' in value,
				),
				context: requiredOption(
					(value): value is ExecutorContext =>
						isObject(value) &&
						'memory' in value &&
						'strict' in value &&
						'architecture' in value &&
						'limit' in value,
				),
				adapter: optionalOption(isString),
				members: optionalOption(arrayOf(isString)),
				patch: optionalOption(isString),
				adapters: optionalOption(isNumber),
				bindings: optionalOption(isNumber),
				stop: optionalOption(isSharedArrayBuffer),
				signal: optionalOption(isTimeoutSignal),
				terminate: optionalOption((value): value is NonNullable<PortForwardOptions['terminate']> =>
					isFunction(value),
				),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<PortForwardOptions>,
			{
				door: 'PortForward',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'PortForward')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.adapters !== undefined)
						checkCount(candidate.adapters, 'A port forward', 'adapters')
					if (candidate.bindings !== undefined)
						checkCount(candidate.bindings, 'A port forward', 'bindings')
				},
				compute: (candidate) => ({
					timeout: resolveThreadTimeout(candidate.timeout),
				}),
			},
		)
		const { port, context, stop, signal } = resolved
		this.#port = port
		this.#context = context
		this.#adapterLimit = resolved.adapters ?? 1
		this.#bindingLimit = resolved.bindings ?? 1
		this.#stop = stop === undefined ? undefined : new Int32Array(stop)
		this.#terminate = resolved.terminate
		this.#timeout = resolved.timeout
		this.#adapter = resolved.adapter
		if (resolved.adapter !== undefined) {
			this.#adapters.set(
				resolved.adapter,
				resolved.members === undefined ? [] : Array.from(resolved.members),
			)
		}
		this.#listener = this.#receive.bind(this)
		this.#destroyListener = this.#receiveDestroy.bind(this)
		port.addEventListener('message', this.#listener)
		port.start?.()
		if (signal === undefined) return
		if (signal.aborted) {
			this.#fail(this.#coerce(signal.reason))
			return
		}
		signal.addEventListener('abort', () => this.#fail(this.#coerce(signal.reason)), {
			once: true,
			signal: this.#scope.signal,
		})
	}

	/**
	 * Runs a state cold through its first `depth` blocks on the worker and pools its final-normalized
	 * rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		const { tokens, depth, check } = command
		return this.#send('embed', { tokens: Array.from(tokens), depth }, check, isUnsharedFloat32Array)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block on the worker and projects its last
	 * row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		return this.#send(
			'predict',
			{ sequence, past: command.past },
			command.check,
			isUnsharedFloat32Array,
			transfer,
			fresh,
		)
	}

	/**
	 * Runs a sequence from `past` on and returns the top `limit` token ids and logits the worker's
	 * forward selects on its device.
	 *
	 * @remarks
	 * The worker selects on its forward's own device top-k where the forward has one. On the kernel
	 * rung it cuts the logits the forward predicts to the top candidates, so both rungs answer. The
	 * command's `bias` and `penalty` cross the channel as they are, and both rungs apply them before
	 * the cut.
	 *
	 * @param command - The sequence, the rows its caches hold, the candidate limit, the bias and
	 * penalties, and the stop check
	 * @returns The top candidate ids and logits
	 */
	async select(command: SelectCommand): Promise<SelectResult> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		const { bias, penalty, bitset } = command
		const wiredBitset = bitset === undefined ? undefined : bitset.slice()
		if (wiredBitset !== undefined) transfer.push(wiredBitset.buffer)
		return this.#send(
			'select',
			{
				sequence,
				past: command.past,
				limit: command.limit,
				...(bias === undefined ? {} : { bias }),
				...(penalty === undefined ? {} : { penalty }),
				...(wiredBitset === undefined ? {} : { bitset: wiredBitset }),
			},
			command.check,
			isSelectResult,
			transfer,
			fresh,
		)
	}

	/**
	 * Decodes `count` consecutive greedy tokens on the worker's forward in one readback.
	 *
	 * @remarks
	 * The worker decodes with its forward's own multi-step advance where the forward has one. On the
	 * kernel rung it predicts one row per token and takes the highest logit of each, so both rungs
	 * answer.
	 *
	 * @param command - The sequence, the rows its caches hold, the token count, and the stop check
	 * @returns The decoded ids and their winning logits
	 */
	async advance(command: AdvanceCommand): Promise<AdvanceResult> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		return this.#send(
			'advance',
			{ sequence, past: command.past, count: command.count },
			command.check,
			isAdvanceResult,
			transfer,
			fresh,
		)
	}

	/**
	 * Runs a verification round over a sequence's last `count` rows on the worker.
	 *
	 * @param command - The sequence, the rows its caches hold, the rows to check, the optional
	 * selection, and the stop check
	 * @returns Each checked row's final state and logits, and the delta state before them
	 */
	async verify(command: RoundCommand): Promise<RoundResult> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		return this.#send(
			'verify',
			{
				sequence,
				past: command.past,
				count: command.count,
				...(command.selection === undefined ? {} : { selection: command.selection }),
			},
			command.check,
			isRoundResult,
			transfer,
			fresh,
		)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block in one forward on the worker, keeps
	 * each row's final state, and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns Each row's final state, and the last row's logits
	 */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		return this.#send(
			'prefill',
			{ sequence, past: command.past },
			command.check,
			isPrefillResult,
			transfer,
			fresh,
		)
	}

	/**
	 * Writes a round's delta state back and reruns the first `count` of its kept rows on the worker,
	 * sending the state as a copy, so the caller's arrays keep their bytes.
	 *
	 * @param command - The round's delta state and the number of kept rows to rerun
	 */
	async restore(command: RestoreCommand): Promise<void> {
		const { state, count } = command
		await this.#send('restore', { state, count }, () => undefined, isUndefined)
	}

	/**
	 * Copies the cache rows the worker's blocks hold of a sequence's first `rows` rows.
	 *
	 * @remarks
	 * For packed `Q8_0` and `F16` caches with `rows > 0`, the worker returns a compact
	 * `PackedCacheWire` that this forward wraps through `createLazyPackedCacheState`, preserving the
	 * non-enumerable carrier so `keys` and `values` materialize lazily only when read.
	 *
	 * @param command - The number of cache rows to copy
	 * @returns A fresh copy of those rows, and of the delta blocks' state after them
	 */
	async save(command: SaveCommand): Promise<CacheState> {
		const raw = await this.#send(
			'save',
			{ rows: command.rows },
			() => undefined,
			unionOf(isCacheState, isPackedCacheWire),
		)
		return isPackedCacheWire(raw) ? createLazyPackedCacheState(raw) : raw
	}

	/**
	 * Writes a saved copy back through the worker, sending compact packed `Q8_0`/`F16` bytes when
	 * present so neither side materializes `Float32Array` key or value arrays.
	 *
	 * @param command - The copy to write back
	 */
	async load(command: LoadCommand): Promise<void> {
		const packed = readPackedCache(command.state)
		if (
			packed !== undefined &&
			packed.format !== 'F32' &&
			packed.rows > 0 &&
			packed.rows === command.state.rows
		) {
			const transfer: Transferable[] = []
			const delta =
				command.state.delta === undefined
					? undefined
					: {
							past: command.state.delta.past,
							windows: command.state.delta.windows.map((window) => {
								const copy = window.slice()
								transfer.push(copy.buffer)
								return copy
							}),
							matrices: command.state.delta.matrices.map((matrix) => {
								const copy = matrix.slice()
								transfer.push(copy.buffer)
								return copy
							}),
						}
			if (packed.layout === 'contiguous') {
				const buffer = packed.buffer.slice(0)
				transfer.push(buffer)
				const wire: PackedCacheWire = {
					packed: true,
					layout: 'contiguous',
					format: packed.format,
					rows: packed.rows,
					layers: packed.layers,
					span: packed.span,
					stride: packed.stride,
					buffer,
					...(delta === undefined ? {} : { delta }),
				}
				await this.#send('load', { state: wire }, () => undefined, isUndefined, transfer)
				return
			}
			const pages = packed.pages.map((page) => {
				const copy = page.slice()
				transfer.push(copy.buffer)
				return copy
			})
			const wire: PackedCacheWire = {
				packed: true,
				layout: 'pages',
				format: packed.format,
				rows: packed.rows,
				layers: packed.layers,
				span: packed.span,
				stride: packed.stride,
				pages,
				...(delta === undefined ? {} : { delta }),
			}
			await this.#send('load', { state: wire }, () => undefined, isUndefined, transfer)
			return
		}
		await this.#send('load', { state: command.state }, () => undefined, isUndefined)
	}

	/**
	 * Drops a run of cache rows after the kept ones on the worker and moves the later rows down.
	 *
	 * @param command - The kept rows, the dropped rows, and the rows the blocks hold
	 */
	async shift(command: ShiftCommand): Promise<void> {
		const { keep, discard, rows } = command
		await this.#send('shift', { keep, discard, rows }, () => undefined, isUndefined)
	}

	/**
	 * Applies, rescales, or clears the active LoRA adapter on the worker without mutating base
	 * weights.
	 *
	 * @remarks
	 * Tracks up to `options.adapters` (Default: 1) adapter digests in least-recently-used order so
	 * swapping back to a pooled adapter sends `{ digest, scale }` transferring zero weight bytes,
	 * evicting the oldest inactive entries when full. Otherwise projects the adapter through
	 * `adapterToOptions` and transfers the projected copies. Clearing sends `{}` and drops the
	 * pooled digest table when `options.adapters <= 1`, while keeping pooled digests resident when
	 * `options.adapters > 1`. Refuses a non-finite scale with the `ARGUMENT` code, and the worker
	 * refuses a rescale or rebind of an adapter it does not hold with the `BINDING` code. At
	 * `options.bindings <= 1` (Default: 1), every change forgets the batch pages and delta slots the
	 * worker held; at `options.bindings > 1`, the worker retains them while this forward advances its
	 * epoch.
	 *
	 * @param command - The adapter command
	 */
	async adapt(command: AdaptCommand): Promise<void> {
		this.#admit()
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new InferError(
				`A port forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		const { adapter } = command
		if (adapter === undefined) {
			if (this.#bindingLimit <= 1) this.#clear()
			else this.#epoch += 1
			await this.#send('adapt', {}, () => undefined, isUndefined)
			this.#adapter = undefined
			if (this.#adapterLimit <= 1) this.#adapters.clear()
			return
		}
		const scale = command.scale ?? adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new InferError(
				`A port forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		const resolved = scale === 0 ? 0 : scale
		const members = (adapter.members ?? []).map((member) => member.digest)
		if (this.#adapters.has(adapter.digest)) {
			if (this.#bindingLimit <= 1) this.#clear()
			else this.#epoch += 1
			await this.#send(
				'adapt',
				{ digest: adapter.digest, scale: resolved },
				() => undefined,
				isUndefined,
			)
			this.#adapter = adapter.digest
			this.#keepAdapter(adapter.digest, members)
			return
		}
		const options = adapterToOptions(adapter)
		if (this.#bindingLimit <= 1) this.#clear()
		else this.#epoch += 1
		await this.#send(
			'adapt',
			{ adapter: options, scale: resolved },
			() => undefined,
			isUndefined,
			collectBuffers(options),
		)
		this.#adapter = adapter.digest
		this.#keepAdapter(adapter.digest, members)
	}

	/**
	 * Drops the adapter weights the worker's forward keeps resident for the named digests.
	 *
	 * @remarks
	 * Drops both the named digests and any pooled compositions referencing an evicted member from
	 * the local digest pool before sending the request to the worker, keeping `PortForward`
	 * synchronized with `ForwardWorker` across overlapping `evict` and `adapt` calls. Resolves
	 * without work over a worker whose forward keeps no inactive adapter, such as the kernel rung.
	 * The batch pages and delta slots the worker holds stay.
	 *
	 * @param command - The digests of the adapters to drop
	 */
	async evict(command: EvictCommand): Promise<void> {
		const evicted = new Set(command.digests)
		for (const [digest, members] of Array.from(this.#adapters.entries())) {
			if (evicted.has(digest) || members.some((member) => evicted.has(member))) {
				this.#adapters.delete(digest)
			}
		}
		await this.#send(
			'evict',
			{ digests: Array.from(command.digests) },
			() => undefined,
			isUndefined,
		)
	}

	/**
	 * Binds or clears an immutable full-rank section patch on the worker, transferring the projected
	 * copies of its values.
	 *
	 * @param command - The section command
	 */
	async section(command: SectionCommand): Promise<void> {
		this.#admit()
		if (command.patch === undefined) {
			this.#clear()
			await this.#send('section', {}, () => undefined, isUndefined)
			return
		}
		const options = sectionToOptions(command.patch)
		this.#clear()
		await this.#send(
			'section',
			{ patch: options },
			() => undefined,
			isUndefined,
			collectBuffers(options),
		)
	}

	/**
	 * Evaluates teacher-forced cross-entropy loss and log-probabilities on the worker.
	 *
	 * @param command - The sequence, the prompt boundary, and the stop check
	 * @returns Mean cross-entropy loss, scored count, and per-position log-probabilities
	 */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const sequence = this.#wire(command.sequence, transfer, fresh)
		return this.#send(
			'score',
			{ sequence, prompt: command.prompt },
			command.check,
			isScoreResult,
			transfer,
			fresh,
		)
	}

	/**
	 * Computes mean-pooled prefix embeddings on the worker, transferring a copy of the token ids.
	 *
	 * @param command - The token ids, the layer depth, and the stop check
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		const tokens = command.tokens.slice()
		return this.#send(
			'prefixes',
			{ tokens, depth: command.depth },
			command.check,
			isUnsharedFloat32Array,
			[tokens.buffer],
		)
	}

	/**
	 * Runs one coalesced ragged iteration on the worker, uploading only the page rows and delta
	 * states the worker does not hold, and writes the returned rows and states back into the spans.
	 *
	 * @param command - The packed spans and the stop check
	 * @returns The readout logits per requesting span, and the selections where a span asked for them
	 */
	async batch(command: BatchCommand): Promise<BatchResult> {
		this.#admit()
		const { spans, check } = command
		if (spans.length === 0) return { logits: [] }
		const epoch = this.#epoch
		const rows = spans.map((span) => countSequenceRows(span.entries))
		const transfer: Transferable[] = []
		const fresh: Digest[] = []
		const ids: Array<number | undefined> = []
		const active = new Set<number>()
		const wired = spans.map((span) => {
			const block = span.pages[0]?.block ?? 1
			const prefix = span.past === 0 ? 0 : Math.ceil(span.past / block)
			const pages = span.pages.map((page, index) => {
				active.add(page.id)
				this.#pageOrder.delete(page.id)
				this.#pageOrder.set(page.id, page.buffer)
				const shape = {
					id: page.id,
					format: page.format,
					block: page.block,
					stride: page.stride,
					bytes: page.buffer.byteLength,
				}
				if (index >= prefix) return shape
				const needed = Math.min(page.block, span.past - index * page.block)
				const synced = this.#pages.get(page.buffer)
				if (synced !== undefined && synced.id === page.id && synced.rows >= needed) return shape
				const copy = page.buffer.slice(0)
				transfer.push(copy)
				return { ...shape, buffer: copy }
			})
			const wiredBitset = span.bitset === undefined ? undefined : span.bitset.slice()
			if (wiredBitset !== undefined) transfer.push(wiredBitset.buffer)
			const base = {
				entries: this.#wire(span.entries, transfer, fresh),
				past: span.past,
				positions: Array.from(span.positions),
				pages,
				readout: span.readout,
				...(span.writeback === undefined ? {} : { writeback: span.writeback }),
				...(span.selection === undefined ? {} : { selection: span.selection }),
				...(wiredBitset === undefined ? {} : { bitset: wiredBitset }),
			}
			if (span.delta === undefined) {
				ids.push(undefined)
				return base
			}
			const known = this.#deltas.get(span.delta)
			const id = known?.id ?? this.#nextDelta + 1
			if (known === undefined) {
				this.#nextDelta = id
				this.#deltas.set(span.delta, { id, past: -1, stamp: new Float32Array(0) })
				this.#deltaStates.set(id, span.delta)
			}
			ids.push(id)
			const upload =
				span.past > 0 &&
				(known === undefined ||
					known.past !== span.past ||
					!matchesDeltaStamp(span.delta, known.stamp))
			if (!upload) return { ...base, delta: { id } }
			const windows = span.delta.windows.map((window) => window.slice())
			const matrices = span.delta.matrices.map((matrix) => matrix.slice())
			for (const buffer of collectBuffers([windows, matrices])) transfer.push(buffer)
			return { ...base, delta: { id, state: { past: span.delta.past, windows, matrices } } }
		})
		// A batch that rejects may leave the worker's delta slots half written, so the forward forgets
		// every active slot, as the worker does, and the next span over that state uploads it again.
		const reply = await this.#send(
			'batch',
			{ spans: wired },
			check,
			(value: unknown): value is ForwardBatchValue =>
				isRecord(value) && isArray(value['evictedDeltas']),
			transfer,
			fresh,
		).catch((error: unknown) => {
			if (this.#epoch === epoch && !this.#destroyed) {
				for (const [index, span] of spans.entries()) {
					const id = ids[index]
					if (span.delta !== undefined) this.#deltas.delete(span.delta)
					if (id !== undefined) this.#deltaStates.delete(id)
				}
			}
			throw error
		})
		const current = this.#epoch === epoch && !this.#destroyed
		const evicted = new Set(reply.evictedDeltas)
		if (current) {
			for (const id of evicted) {
				const state = this.#deltaStates.get(id)
				if (state !== undefined) this.#deltas.delete(state)
				this.#deltaStates.delete(id)
			}
		}
		const layers = computeMixers(this.#context.architecture).filter(
			(mixer) => mixer === 'attention',
		).length
		for (const [index, span] of spans.entries()) {
			const count = rows[index] ?? 0
			const first = span.pages[0]
			if (count === 0) continue
			const bytes = reply.pages[index]
			if (bytes !== undefined && bytes.byteLength > 0) {
				applyBatchPageRows(span.pages, layers, span.past, count, bytes)
			}
			const end = span.past + count
			const touched = first === undefined ? 0 : Math.ceil(end / first.block)
			if (current) {
				for (const page of span.pages.slice(0, touched)) {
					const covered = Math.min(page.block, end - span.pages.indexOf(page) * page.block)
					const prior = this.#pages.get(page.buffer)
					this.#pages.set(page.buffer, {
						id: page.id,
						rows:
							prior !== undefined && prior.id === page.id ? Math.max(prior.rows, covered) : covered,
					})
				}
			}
			const id = ids[index]
			const update = reply.deltas[index]
			if (span.delta === undefined || id === undefined) continue
			if (update === undefined && span.writeback !== false) continue
			for (const [at, window] of (update?.windows ?? []).entries()) {
				span.delta.windows[at]?.set(window)
			}
			for (const [at, matrix] of (update?.matrices ?? []).entries()) {
				span.delta.matrices[at]?.set(matrix)
			}
			if (current && !evicted.has(id)) {
				this.#deltas.set(span.delta, { id, past: end, stamp: computeDeltaStamp(span.delta) })
				this.#deltaStates.set(id, span.delta)
			}
		}
		if (current && this.#pageOrder.size > 1024) {
			for (const [id, buffer] of this.#pageOrder) {
				if (this.#pageOrder.size <= 512) break
				if (active.has(id)) continue
				this.#pageOrder.delete(id)
				this.#pages.delete(buffer)
			}
		}
		return reply.selections === undefined
			? { logits: reply.logits }
			: { logits: reply.logits, selections: reply.selections }
	}

	/**
	 * Stops the worker's forward in flight, destroys it, closes the port, and ends the worker, so every
	 * later command rejects; a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		const live = this.#failure === undefined
		this.#destroyed = true
		const failure = new InferError('The port forward has been destroyed.', {
			code: 'DESTROYED',
		})
		for (const call of this.#calls.values()) call.reply.reject(failure)
		this.#calls.clear()
		this.#clear()
		this.#images.clear()
		this.#port.removeEventListener?.('message', this.#listener)
		try {
			if (live) {
				this.#destroyId = this.#count + 1
				this.#port.addEventListener('message', this.#destroyListener)
				const call = this.#post('destroy', {}, () => undefined, [])
				const deadline = AbortSignal.timeout(this.#timeout)
				await Promise.race([
					call.reply.promise.catch(() => undefined),
					new Promise<void>((resolve) => {
						deadline.addEventListener('abort', () => resolve(), { once: true })
					}),
				])
			}
		} finally {
			this.#destroyId = undefined
			this.#port.removeEventListener?.('message', this.#destroyListener)
			this.#scope.abort()
			this.#port.close?.()
			for (const call of this.#calls.values()) call.reply.reject(failure)
			this.#calls.clear()
			await this.#terminate?.()
		}
	}

	// Refuses a command after a destroy or a worker failure.
	#admit(): void {
		checkDestroyed(this.#destroyed, 'The port forward')
		if (this.#failure !== undefined) throw this.#failure
	}

	// Posts one command after the destroy, failure, and stop checks, waits for its settling reply,
	// and narrows its value by the command's guard: the error `check` threw on a progress reply
	// first, then the worker's fault, then `check` once more. A value reply records the image
	// digests the request sent in full, which the worker records beside the same reply, so a fault
	// leaves both caches without them.
	async #send<T>(
		command: ForwardCommand,
		input: unknown,
		check: () => void,
		guard: (value: unknown) => value is T,
		transfer: readonly Transferable[] = [],
		fresh: readonly Digest[] = [],
	): Promise<T> {
		this.#admit()
		check()
		const call = this.#post(command, input, check, transfer)
		const reply = await call.reply.promise
		if (this.#destroyed) {
			throw new InferError('The port forward has been destroyed.', { code: 'DESTROYED' })
		}
		if (reply.outcome === 'value') {
			for (const digest of fresh) {
				this.#images.add(digest)
				const [oldest] = this.#images
				if (this.#images.size > FORWARD_IMAGE_LIMIT && oldest !== undefined) {
					this.#images.delete(oldest)
				}
			}
		}
		if (call.stop.signal.aborted) throw call.stop.signal.reason
		if (reply.outcome === 'fault') {
			const { code, message, context } = reply.error
			throw new InferError(message, { code, ...(context === undefined ? {} : { context }) })
		}
		check()
		if (guard(reply.value)) return reply.value
		const failure = new InferError(
			`The forward worker answered a ${command} with a value of another shape.`,
			{ code: 'THREAD', context: { command } },
		)
		this.#fail(failure)
		throw failure
	}

	// Registers one request under the next id and posts it with the buffers the forward allocated; a
	// request that cannot cross the port leaves the registry and throws with the ARGUMENT code.
	#post(
		command: ForwardCommand,
		input: unknown,
		check: () => void,
		transfer: readonly Transferable[],
	): ForwardCall {
		const id = this.#count + 1
		this.#count = id
		const call: ForwardCall = {
			check,
			stop: new AbortController(),
			reply: Promise.withResolvers<ForwardValueReply | ForwardFaultReply>(),
		}
		this.#calls.set(id, call)
		try {
			this.#port.postMessage({ id, command, input }, [...transfer])
		} catch (cause) {
			this.#calls.delete(id)
			throw new InferError(`The ${command} command cannot cross to the forward worker.`, {
				code: 'ARGUMENT',
				context: { command },
				cause,
			})
		}
		return call
	}

	// Maps a sequence onto the wire: a token id as it stands, an image the worker holds as its digest
	// and grid, and any other image with a copy of its values the request transfers.
	#wire(
		sequence: readonly SequenceEntry[],
		transfer: Transferable[],
		fresh: Digest[],
	): readonly unknown[] {
		return sequence.map((entry) => {
			if (typeof entry === 'number') return entry
			const { grid, digest } = entry
			if (this.#images.has(digest) || fresh.includes(digest)) return { grid, digest }
			const values = entry.values.slice()
			transfer.push(values.buffer)
			fresh.push(digest)
			return { grid, values, digest }
		})
	}

	// Reads one message from the worker: a progress reply runs its request's check, a value or fault
	// reply settles its request, and a message outside the protocol fails the forward.
	#receive(event: MessageEvent): void {
		if (this.#destroyed) return
		const message: unknown = event.data
		if (!isForwardReply(message)) {
			this.#fail(
				new InferError('The forward worker posted a message outside its protocol.', {
					code: 'THREAD',
				}),
			)
			return
		}
		const call = this.#calls.get(message.id)
		if (call === undefined) return
		if (message.outcome === 'value' || message.outcome === 'fault') {
			this.#calls.delete(message.id)
			call.reply.resolve(message)
			return
		}
		this.#progress(call, message.id)
	}

	// Resolves only the in-flight destroy acknowledgment while rejecting no state and raising no fault.
	#receiveDestroy(event: MessageEvent): void {
		const target = this.#destroyId
		if (target === undefined) return
		const message: unknown = event.data
		if (!isRecord(message) || message['id'] !== target) return
		const outcome = message['outcome']
		if (outcome !== 'value' && outcome !== 'fault') return
		const call = this.#calls.get(target)
		if (call === undefined) return
		this.#calls.delete(target)
		call.reply.resolve(
			isForwardReply(message) && (message.outcome === 'value' || message.outcome === 'fault')
				? message
				: { id: target, outcome: 'value' },
		)
	}

	// Runs a request's check on a progress reply; on its first throw, records the error and stops
	// the request through the shared stop slot, or through an abort request where none exists.
	#progress(call: ForwardCall, id: number): void {
		if (call.stop.signal.aborted) return
		try {
			call.check()
		} catch (error) {
			call.stop.abort(error)
			if (this.#stop !== undefined) {
				Atomics.store(this.#stop, 0, id)
				return
			}
			const next = this.#count + 1
			this.#count = next
			this.#port.postMessage({ id: next, command: 'abort', target: id })
		}
	}

	// Records an adapter digest as most recently used, evicting oldest inactive entries past limit.
	#keepAdapter(digest: Digest, members: readonly Digest[]): void {
		this.#adapters.delete(digest)
		this.#adapters.set(digest, members)
		while (this.#adapters.size > this.#adapterLimit) {
			const victim = Array.from(this.#adapters.keys()).find((key) => key !== this.#adapter)
			if (victim === undefined) break
			this.#adapters.delete(victim)
		}
	}

	// Forgets every page and delta slot the worker held, which an adapter or a patch change clears.
	#clear(): void {
		this.#epoch += 1
		this.#pages = new WeakMap()
		this.#deltas = new WeakMap()
		this.#pageOrder.clear()
		this.#deltaStates.clear()
	}

	// Reads a failure signal's reason as an infer error, the THREAD code standing for any other value.
	#coerce(reason: unknown): InferError {
		if (isInferError(reason)) return reason
		return new InferError(
			`The forward worker failed: ${reason instanceof Error ? reason.message : String(reason)}`,
			{ code: 'THREAD', cause: reason },
		)
	}

	// Rejects every request in flight with a worker's failure, which later commands then reject with,
	// or with the DESTROYED code once the forward is destroyed.
	#fail(error: InferError): void {
		if (this.#destroyed) {
			for (const [id, call] of this.#calls) {
				this.#calls.delete(id)
				call.reply.reject(
					new InferError('The port forward has been destroyed.', { code: 'DESTROYED' }),
				)
			}
			return
		}
		if (this.#failure === undefined) this.#failure = error
		for (const [id, call] of this.#calls) {
			this.#calls.delete(id)
			call.reply.reject(error)
		}
	}
}
