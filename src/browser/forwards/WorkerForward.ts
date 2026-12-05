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
	LoadCommand,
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
	ShiftCommand,
} from '@src/core'
import type {
	GraphicsWorkerBatchResult,
	GraphicsWorkerCall,
	GraphicsWorkerValue,
} from '../types.js'
import {
	isArray,
	isFiniteNumber,
	isRecord,
	isUint8Array,
	isUndefined,
	literalOf,
} from '@orkestrel/contract'
import {
	checkDestroyed,
	computeDeltaStamp,
	countSequenceRows,
	isCacheState,
	isPrefillResult,
	isRoundResult,
	isScoreResult,
	isSelectResult,
	isUnsharedFloat32Array,
	INFER_ERROR_CODES,
	InferError,
	matchesDeltaStamp,
	renderNumber,
	resolveThreadTimeout,
} from '@src/core'
import { applyBatchPageRows, projectAdapterOptions, projectSectionOptions } from '../helpers.js'

/**
 * Proxies every `ForwardInterface`, `SelectForwardInterface`, and `BatchForwardInterface` command to a `GraphicsForward`
 * hosted inside a dedicated Module Worker with zero main-thread WebGPU API calls and zero-copy
 * `Transferable` replies.
 *
 * @remarks
 * Created through `createWorkerForward`, which spawns the worker and awaits its readiness before
 * returning this proxy. Main-thread callers pay zero `navigator.gpu`, `writeBuffer`, `submit`, or
 * `mapAsync` cost. Calling `destroy()` destroys the worker's `GPUDevice` and terminates the worker.
 *
 * @example
 * ```ts
 * const forward = await createWorkerForward({ context, weights })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * await forward.destroy()
 * ```
 */
export class WorkerForward implements SelectForwardInterface, BatchForwardInterface {
	readonly #worker: Worker
	readonly #timeout: number
	readonly #calls = new Map<number, GraphicsWorkerCall>()
	readonly #revoke: (() => void) | undefined
	#batchPages = new WeakMap<ArrayBuffer, { readonly id: number; readonly rows: number }>()
	readonly #batchPageOrder = new Map<number, ArrayBuffer>()
	#batchDeltas = new WeakMap<
		DeltaState,
		{ readonly id: number; readonly past: number; readonly stamp: Float32Array }
	>()
	#nextDeltaId = 0
	#nextId = 0
	#adapterDigest: Digest | undefined
	#failure: InferError | undefined
	#destroyed = false

	/**
	 * Creates the main-thread proxy bound to a started graphics Module Worker.
	 *
	 * @param worker - The ready Module Worker hosting `GraphicsWorker`
	 * @param options - Timeout, optional initial adapter digest, and optional Blob URL revoker
	 */
	constructor(
		worker: Worker,
		options?: {
			readonly timeout?: number
			readonly adapter?: Digest
			readonly revoke?: () => void
		},
	) {
		this.#worker = worker
		this.#timeout = resolveThreadTimeout(options?.timeout)
		this.#adapterDigest = options?.adapter
		this.#revoke = options?.revoke
		worker.addEventListener('message', (event: MessageEvent) => this.#receive(event.data))
		worker.addEventListener('error', (event: ErrorEvent) => {
			event.preventDefault()
			this.#fail(
				new InferError(`The graphics worker raised an error: ${event.message}`, {
					code: 'THREAD',
					context: { message: event.message },
				}),
			)
		})
		worker.addEventListener('messageerror', () => {
			this.#fail(
				new InferError('The graphics worker sent a message the page could not deserialize.', {
					code: 'THREAD',
				}),
			)
		})
	}

	/** Runs `embed` on the worker's `GraphicsForward` and returns its transferred feature vector. */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#send(
			{ command: 'embed', tokens: Array.from(command.tokens), depth: command.depth },
			command.check,
			isUnsharedFloat32Array,
		)
	}

	/** Runs `predict` on the worker's `GraphicsForward` and returns its transferred logits. */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#send(
			{ command: 'predict', sequence: Array.from(command.sequence), past: command.past },
			command.check,
			isUnsharedFloat32Array,
		)
	}

	/** Runs GPU two-pass `select` on the worker's `GraphicsForward` (`8` B or `<= 512` B readback). */
	async select(command: SelectCommand): Promise<SelectResult> {
		return this.#send(
			{
				command: 'select',
				sequence: Array.from(command.sequence),
				past: command.past,
				limit: command.limit,
			},
			command.check,
			isSelectResult,
		)
	}

	/** Decodes `command.count` consecutive greedy tokens on the worker's `GraphicsForward` in one readback. */
	async advance(command: AdvanceCommand): Promise<AdvanceResult> {
		return this.#send(
			{
				command: 'advance',
				sequence: Array.from(command.sequence),
				past: command.past,
				count: command.count,
			},
			command.check,
			(value): value is AdvanceResult => isSelectResult(value),
		)
	}

	/** Runs a speculative verification round on the worker's `GraphicsForward`. */
	async verify(command: RoundCommand): Promise<RoundResult> {
		return this.#send(
			{
				command: 'verify',
				sequence: Array.from(command.sequence),
				past: command.past,
				count: command.count,
				...(command.selection === undefined ? {} : { selection: command.selection }),
			},
			command.check,
			isRoundResult,
		)
	}

	/** Runs drafted `prefill` on the worker's `GraphicsForward`. */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		return this.#send(
			{ command: 'prefill', sequence: Array.from(command.sequence), past: command.past },
			command.check,
			isPrefillResult,
		)
	}

	/** Restores a round's delta state on the worker's `GraphicsForward`. */
	async restore(command: RestoreCommand): Promise<void> {
		await this.#send(
			{ command: 'restore', state: command.state, count: command.count },
			() => undefined,
			isUndefined,
		)
	}

	/** Saves a slot's cache state from the worker's `GraphicsForward`. */
	async save(command: SaveCommand): Promise<CacheState> {
		return this.#send({ command: 'save', rows: command.rows }, () => undefined, isCacheState)
	}

	/** Loads a saved cache state into the worker's `GraphicsForward`. */
	async load(command: LoadCommand): Promise<void> {
		await this.#send({ command: 'load', state: command.state }, () => undefined, isUndefined)
	}

	/** Shifts attention KV caches on the worker's `GraphicsForward`. */
	async shift(command: ShiftCommand): Promise<void> {
		await this.#send(
			{ command: 'shift', keep: command.keep, discard: command.discard, rows: command.rows },
			() => undefined,
			isUndefined,
		)
	}

	/** Attaches, rescales, or clears the active LoRA adapter on the worker's `GraphicsForward`. */
	async adapt(command: AdaptCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new InferError(
				`A worker forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			await this.#send({ command: 'adapt' }, () => undefined, isUndefined)
			this.#adapterDigest = undefined
			this.#resetBatchTracking()
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new InferError(
				`A worker forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		if (this.#adapterDigest === command.adapter.digest) {
			await this.#send(
				{ command: 'adapt', digest: command.adapter.digest, scale },
				() => undefined,
				isUndefined,
			)
			this.#resetBatchTracking()
			return
		}
		await this.#send(
			{ command: 'adapt', adapter: projectAdapterOptions(command.adapter), scale },
			() => undefined,
			isUndefined,
		)
		this.#adapterDigest = command.adapter.digest
		this.#resetBatchTracking()
	}

	/** Attaches or clears an immutable full-rank `Section` patch on the worker's `GraphicsForward`. */
	async section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		await this.#send(
			{
				command: 'section',
				...(command.patch === undefined ? {} : { patch: projectSectionOptions(command.patch) }),
			},
			() => undefined,
			isUndefined,
		)
		this.#resetBatchTracking()
	}

	/** Evaluates teacher-forced cross-entropy `score` on the worker's `GraphicsForward`. */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		return this.#send(
			{ command: 'score', sequence: Array.from(command.sequence), prompt: command.prompt },
			command.check,
			isScoreResult,
		)
	}

	/** Evaluates single-pass `prefixes` embeddings on the worker's `GraphicsForward`. */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		const copy = command.tokens.slice()
		return this.#send(
			{ command: 'prefixes', tokens: copy, depth: command.depth },
			command.check,
			isUnsharedFloat32Array,
			[copy.buffer],
		)
	}

	/** Runs one coalesced ragged `batch` iteration on the worker's `GraphicsForward` with transferable replies. */
	async batch(command: BatchCommand): Promise<BatchResult> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		const { spans, check } = command
		if (spans.length === 0) return { logits: [] }
		const spanRows = spans.map((span) => countSequenceRows(span.entries))
		const transfer: Transferable[] = []
		const deltaIds: Array<number | undefined> = []
		const activePageIds = new Set<number>()
		const wireSpans = spans.map((span) => {
			const pageBlock = span.pages[0]?.block ?? 1
			const prefixPages = span.past === 0 ? 0 : Math.ceil(span.past / pageBlock)
			const wirePages = span.pages.map((page, pageIdx) => {
				activePageIds.add(page.id)
				this.#batchPageOrder.delete(page.id)
				this.#batchPageOrder.set(page.id, page.buffer)
				if (pageIdx < prefixPages) {
					const neededRows = Math.min(page.block, span.past - pageIdx * page.block)
					const synced = this.#batchPages.get(page.buffer)
					if (synced === undefined || synced.id !== page.id || synced.rows < neededRows) {
						const copy = page.buffer.slice(0)
						transfer.push(copy)
						return {
							id: page.id,
							format: page.format,
							block: page.block,
							stride: page.stride,
							bytes: page.buffer.byteLength,
							buffer: copy,
						}
					}
				}
				return {
					id: page.id,
					format: page.format,
					block: page.block,
					stride: page.stride,
					bytes: page.buffer.byteLength,
				}
			})
			if (span.delta === undefined) {
				deltaIds.push(undefined)
				return {
					entries: Array.from(span.entries),
					past: span.past,
					positions: Array.from(span.positions),
					pages: wirePages,
					readout: span.readout,
					...(span.writeback === undefined ? {} : { writeback: span.writeback }),
					...(span.selection === undefined ? {} : { selection: span.selection }),
				}
			}
			const existing = this.#batchDeltas.get(span.delta)
			const deltaId = existing !== undefined ? existing.id : ++this.#nextDeltaId
			if (existing === undefined) {
				this.#batchDeltas.set(span.delta, { id: deltaId, past: -1, stamp: new Float32Array(0) })
			}
			deltaIds.push(deltaId)
			const needsDeltaUpload =
				span.past > 0 &&
				(existing === undefined ||
					existing.past !== span.past ||
					!matchesDeltaStamp(span.delta, existing.stamp))
			if (!needsDeltaUpload) {
				return {
					entries: Array.from(span.entries),
					past: span.past,
					positions: Array.from(span.positions),
					pages: wirePages,
					delta: { id: deltaId },
					readout: span.readout,
					...(span.writeback === undefined ? {} : { writeback: span.writeback }),
					...(span.selection === undefined ? {} : { selection: span.selection }),
				}
			}
			const windows = span.delta.windows.map((win) => {
				const copy = win.slice()
				transfer.push(copy.buffer)
				return copy
			})
			const matrices = span.delta.matrices.map((mat) => {
				const copy = mat.slice()
				transfer.push(copy.buffer)
				return copy
			})
			return {
				entries: Array.from(span.entries),
				past: span.past,
				positions: Array.from(span.positions),
				pages: wirePages,
				delta: { id: deltaId, state: { past: span.delta.past, windows, matrices } },
				readout: span.readout,
				...(span.writeback === undefined ? {} : { writeback: span.writeback }),
				...(span.selection === undefined ? {} : { selection: span.selection }),
			}
		})
		const reply = await this.#send(
			{ command: 'batch', spans: wireSpans },
			check,
			(value): value is GraphicsWorkerBatchResult => this.#isBatchReply(value),
			transfer,
		)
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0) continue
			const pageBytes = reply.pages[index]
			const firstPage = span.pages[0]
			if (pageBytes !== undefined && pageBytes.byteLength > 0 && firstPage !== undefined) {
				const attnLayers = pageBytes.byteLength / (2 * count * firstPage.stride)
				if (Number.isInteger(attnLayers) && attnLayers > 0) {
					applyBatchPageRows(span.pages, attnLayers, span.past, count, pageBytes)
				}
			}
			const endPos = span.past + count
			if (firstPage !== undefined) {
				const touchedCount = Math.ceil(endPos / firstPage.block)
				for (let pIdx = 0; pIdx < touchedCount; pIdx += 1) {
					const page = span.pages[pIdx]
					if (page === undefined) continue
					const rowsCovered = Math.min(page.block, endPos - pIdx * page.block)
					const prev = this.#batchPages.get(page.buffer)
					const nextRows =
						prev !== undefined && prev.id === page.id
							? Math.max(prev.rows, rowsCovered)
							: rowsCovered
					this.#batchPages.set(page.buffer, { id: page.id, rows: nextRows })
				}
			}
			const deltaUpdate = reply.deltas[index]
			const deltaId = deltaIds[index]
			if (span.delta !== undefined && deltaId !== undefined) {
				if (deltaUpdate !== undefined) {
					for (let dIdx = 0; dIdx < deltaUpdate.windows.length; dIdx += 1) {
						const srcW = deltaUpdate.windows[dIdx]
						const dstW = span.delta.windows[dIdx]
						if (srcW !== undefined && dstW !== undefined) dstW.set(srcW)
						const srcM = deltaUpdate.matrices[dIdx]
						const dstM = span.delta.matrices[dIdx]
						if (srcM !== undefined && dstM !== undefined) dstM.set(srcM)
					}
					this.#batchDeltas.set(span.delta, {
						id: deltaId,
						past: endPos,
						stamp: computeDeltaStamp(span.delta),
					})
				} else if (span.writeback === false) {
					this.#batchDeltas.set(span.delta, {
						id: deltaId,
						past: endPos,
						stamp: computeDeltaStamp(span.delta),
					})
				}
			}
		}
		if (this.#batchPageOrder.size > 1024) {
			for (const [pageId, buffer] of this.#batchPageOrder) {
				if (this.#batchPageOrder.size <= 512) break
				if (!activePageIds.has(pageId)) {
					this.#batchPageOrder.delete(pageId)
					this.#batchPages.delete(buffer)
				}
			}
		}
		return reply.selections === undefined
			? { logits: reply.logits }
			: { logits: reply.logits, selections: reply.selections }
	}

	/** Destroys the worker's `GraphicsForward` and terminates the dedicated Module Worker. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		const stopError = new InferError('The worker forward has been destroyed.', {
			code: 'DESTROYED',
		})
		for (const [id, pending] of this.#calls) {
			this.#calls.delete(id)
			pending.reply.reject(stopError)
		}
		try {
			if (this.#failure === undefined) {
				const id = ++this.#nextId
				const pending = Promise.withResolvers<unknown>()
				this.#calls.set(id, { check: () => undefined, reply: pending })
				this.#worker.postMessage({ id, command: 'destroy' })
				await Promise.race([
					pending.promise.catch(() => undefined),
					new Promise<void>((resolve) => {
						setTimeout(resolve, Math.min(this.#timeout, 2_000))
					}),
				])
				this.#calls.delete(id)
			}
		} finally {
			this.#worker.terminate()
			this.#revoke?.()
		}
	}

	// Posts one command to the worker, registers its reply handler, and narrows the returned value.
	async #send<T extends GraphicsWorkerValue | undefined>(
		payload: Readonly<Record<string, unknown>>,
		check: () => void,
		guard: (value: unknown) => value is T,
		transfer: readonly Transferable[] = [],
	): Promise<T> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		check()
		const id = ++this.#nextId
		const reply = Promise.withResolvers<unknown>()
		this.#calls.set(id, { check, reply })
		this.#worker.postMessage({ id, ...payload }, [...transfer])
		const value = await reply.promise
		check()
		if (!guard(value)) {
			throw new InferError('The graphics worker returned a reply outside its protocol.', {
				code: 'THREAD',
			})
		}
		return value
	}

	// Routes one message posted by `GraphicsWorker` to its pending call.
	#receive(message: unknown): void {
		if (!isRecord(message)) return
		const id = message['id']
		const outcome = message['outcome']
		if (typeof id !== 'number' || typeof outcome !== 'string') return
		const pending = this.#calls.get(id)
		if (pending === undefined) return
		if (outcome === 'pass') {
			try {
				pending.check()
			} catch (cause) {
				this.#worker.postMessage({ id: ++this.#nextId, command: 'abort', target: id })
				this.#calls.delete(id)
				pending.reply.reject(cause)
			}
			return
		}
		this.#calls.delete(id)
		if (outcome === 'fault') {
			const fault = message['fault']
			if (isRecord(fault) && typeof fault['message'] === 'string') {
				const rawCode = fault['code']
				const code = literalOf(...INFER_ERROR_CODES)(rawCode) ? rawCode : 'DEVICE'
				const context = isRecord(fault['context']) ? fault['context'] : undefined
				pending.reply.reject(
					new InferError(fault['message'], {
						code,
						...(context === undefined ? {} : { context }),
					}),
				)
				return
			}
			pending.reply.reject(
				new InferError('The graphics worker reported an unknown fault.', { code: 'DEVICE' }),
			)
			return
		}
		if (outcome === 'value') {
			pending.reply.resolve(message['value'])
		}
	}

	// Clears batch KV/delta sync maps after adapter or section changes.
	#resetBatchTracking(): void {
		this.#batchPages = new WeakMap()
		this.#batchPageOrder.clear()
		this.#batchDeltas = new WeakMap()
	}

	// Narrows a worker `batch` reply carrying transferred logits, KV slices, and delta updates.
	#isBatchReply(value: unknown): value is GraphicsWorkerBatchResult {
		if (!isRecord(value)) return false
		if (!isArray(value.logits) || !isArray(value.pages) || !isArray(value.deltas)) return false
		if (!value.logits.every(isUnsharedFloat32Array)) return false
		if (!value.pages.every((entry) => isUint8Array(entry) && entry.buffer instanceof ArrayBuffer)) {
			return false
		}
		if (
			value.selections !== undefined &&
			(!isArray(value.selections) ||
				!value.selections.every((entry) => entry === undefined || isSelectResult(entry)))
		) {
			return false
		}
		return value.deltas.every(
			(entry) =>
				entry === undefined ||
				(isRecord(entry) &&
					typeof entry.past === 'number' &&
					isArray(entry.windows) &&
					entry.windows.every(isUnsharedFloat32Array) &&
					isArray(entry.matrices) &&
					entry.matrices.every(isUnsharedFloat32Array)),
		)
	}

	// Records a terminal worker error and rejects every pending call.
	#fail(error: InferError): void {
		if (this.#failure !== undefined) return
		this.#failure = error
		for (const [id, pending] of this.#calls) {
			this.#calls.delete(id)
			pending.reply.reject(error)
		}
	}
}
