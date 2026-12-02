import type {
	AdapterInterface,
	Architecture,
	BatchPage,
	BatchSpan,
	DeltaState,
	ExecutorContext,
	LearnErrorContext,
	RotaryPosition,
	SequenceEntry,
} from '@src/core'
import type {
	GraphicsWorkerBatchResult,
	GraphicsWorkerFault,
	GraphicsWorkerPort,
	GraphicsWorkerSetup,
	GraphicsWorkerValue,
} from '../types.js'
import { isArray, isArrayBuffer, isRecord } from '@orkestrel/contract'
import {
	Adapter,
	computeDeltaStateSizes,
	computeMixers,
	countSequenceRows,
	isCacheFormat,
	isLearnError,
	isPositiveInteger,
	isUnsharedFloat32Array,
	LearnError,
	MEMORY_PAGE,
	quoteFaultText,
	Section,
} from '@src/core'
import {
	collectGraphicsBuffers,
	extractBatchPageRows,
	readDeviceLimits,
	resolveRequiredFeatures,
	resolveRequiredLimits,
} from '../helpers.js'
import { GraphicsForward } from './GraphicsForward.js'

/**
 * Serves `WorkerForward` commands inside a dedicated Module Worker, owning the WebGPU `GPUDevice`
 * and `GraphicsForward` completely off the main browser UI thread.
 *
 * @remarks
 * Every `navigator.gpu`, `writeBuffer`, `submit`, and `mapAsync` call executes inside the worker.
 * Replies transfer backing `ArrayBuffer` instances zero-copy through `collectGraphicsBuffers`.
 *
 * @example
 * ```ts
 * const worker = new GraphicsWorker(port)
 * ```
 */
export class GraphicsWorker {
	readonly #port: GraphicsWorkerPort
	readonly #aborted = new Set<number>()
	readonly #batchPages = new Map<number, BatchPage>()
	readonly #batchDeltas = new Map<number, DeltaState>()
	#forward: GraphicsForward | undefined
	#architecture: Architecture | undefined
	#adapter: AdapterInterface | undefined
	#queue: Promise<void> = Promise.resolve()
	#destroyed = false

	/**
	 * Creates the worker-side host bound to a worker scope or `MessagePort`.
	 *
	 * @param port - The message port connecting to `WorkerForward`
	 */
	constructor(port: GraphicsWorkerPort) {
		this.#port = port
		port.addEventListener('message', (event: MessageEvent) => this.#receive(event.data))
	}

	/**
	 * Initializes the worker's WebGPU adapter, device, and `GraphicsForward` from the transferred
	 * weight bytes, warming up shaders in parallel and posting `{ ready: true }` or `{ error }`.
	 *
	 * @param setup - Serialized architecture, weight bytes, device request, limits, and options
	 */
	async initialize(setup: GraphicsWorkerSetup): Promise<void> {
		try {
			if (!('gpu' in navigator)) {
				throw new LearnError('The worker offers no WebGPU, which the graphics forward runs on.', {
					code: 'HOST',
					context: { capability: 'navigator.gpu' },
				})
			}
			const adapter = await navigator.gpu.requestAdapter(setup.request ?? {})
			if (adapter === null) {
				throw new LearnError('The worker offers no WebGPU adapter for the request.', {
					code: 'DEVICE',
					context: { request: setup.request ?? {} },
				})
			}
			const requiredFeatures = resolveRequiredFeatures(adapter, setup.features)
			const device = await adapter
				.requestDevice({
					requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), setup.limits),
					...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
				})
				.catch((cause: unknown) => {
					throw new LearnError('The WebGPU adapter refused a device with the requested limits.', {
						code: 'DEVICE',
						context: { limits: setup.limits ?? {} },
						cause,
					})
				})
			try {
				device.pushErrorScope('out-of-memory')
				device.pushErrorScope('validation')
				const pages = Math.max(1, Math.ceil(setup.weights.length / MEMORY_PAGE))
				const memory = new WebAssembly.Memory({ initial: pages })
				new Uint8Array(memory.buffer).set(setup.bytes, setup.offset)
				const context: ExecutorContext = {
					memory,
					strict: setup.strict,
					architecture: setup.architecture,
					limit: setup.limit,
				}
				const initialAdapter = setup.adapter === undefined ? undefined : new Adapter(setup.adapter)
				const initialPatch = setup.patch === undefined ? undefined : new Section(setup.patch)
				const forward = new GraphicsForward(device, {
					context,
					weights: setup.weights,
					...(setup.chunk === undefined ? {} : { chunk: setup.chunk }),
					...(setup.taper === undefined ? {} : { taper: setup.taper }),
					...(setup.features === undefined ? {} : { features: setup.features }),
					...(initialAdapter === undefined ? {} : { adapter: initialAdapter }),
					...(initialPatch === undefined ? {} : { patch: initialPatch }),
				})
				await device.queue.onSubmittedWorkDone()
				const invalid = await device.popErrorScope()
				const exhausted = await device.popErrorScope()
				const error = invalid ?? exhausted
				if (error !== null) {
					throw new LearnError(`The graphics device refused the base's weights: ${error.message}`, {
						code: 'DEVICE',
						cause: error,
					})
				}
				await forward.warmup()
				this.#forward = forward
				this.#architecture = setup.architecture
				this.#adapter = initialAdapter
				this.#port.postMessage({ ready: true })
			} catch (cause) {
				device.destroy()
				throw cause
			}
		} catch (cause) {
			this.#port.postMessage({
				error: cause instanceof Error ? cause.message : String(cause),
				code: isLearnError(cause) ? cause.code : 'DEVICE',
			})
		}
	}

	// Handles incoming requests, short-circuiting abort notifications ahead of queued commands.
	#receive(message: unknown): void {
		if (!isRecord(message)) return
		const id = message['id']
		const command = message['command']
		if (!isPositiveInteger(id) || typeof command !== 'string') return
		if (command === 'abort') {
			const target = message['target']
			if (isPositiveInteger(target)) this.#aborted.add(target)
			return
		}
		this.#queue = this.#queue.then(() => this.#serve(message))
	}

	// Serves one validated command on the worker's `GraphicsForward` and posts its zero-copy reply.
	async #serve(message: Readonly<Record<string, unknown>>): Promise<void> {
		const id = message['id']
		if (!isPositiveInteger(id)) return
		const forward = this.#forward
		if (forward === undefined) {
			this.#refuse(
				id,
				new LearnError('The graphics worker has not initialized a forward yet.', {
					code: 'DEVICE',
				}),
			)
			return
		}
		try {
			const value = await this.#dispatch(id, message, forward)
			const transfer = collectGraphicsBuffers(value)
			this.#port.postMessage({ id, outcome: 'value', ...(value === undefined ? {} : { value }) }, [
				...transfer,
			])
		} catch (error) {
			this.#refuse(id, error)
		} finally {
			this.#aborted.delete(id)
		}
	}

	// Dispatches one typed command against the worker's `GraphicsForward`.
	async #dispatch(
		id: number,
		message: Readonly<Record<string, unknown>>,
		forward: GraphicsForward,
	): Promise<GraphicsWorkerValue | undefined> {
		const command = message['command']
		const check = this.#createCheck(id)
		if (command === 'embed') {
			const tokens = Array.isArray(message['tokens']) ? message['tokens'] : []
			const depth = typeof message['depth'] === 'number' ? message['depth'] : 0
			return forward.embed({ tokens, depth, check })
		}
		if (command === 'predict') {
			const sequence = Array.isArray(message['sequence']) ? message['sequence'] : []
			const past = typeof message['past'] === 'number' ? message['past'] : 0
			return forward.predict({ sequence, past, check })
		}
		if (command === 'select') {
			const sequence = Array.isArray(message['sequence']) ? message['sequence'] : []
			const past = typeof message['past'] === 'number' ? message['past'] : 0
			const limit = typeof message['limit'] === 'number' ? message['limit'] : 1
			return forward.select({ sequence, past, limit, check })
		}
		if (command === 'verify') {
			const sequence = Array.isArray(message['sequence']) ? message['sequence'] : []
			const past = typeof message['past'] === 'number' ? message['past'] : 0
			const count = typeof message['count'] === 'number' ? message['count'] : 1
			return forward.verify({ sequence, past, count, check })
		}
		if (command === 'prefill') {
			const sequence = Array.isArray(message['sequence']) ? message['sequence'] : []
			const past = typeof message['past'] === 'number' ? message['past'] : 0
			return forward.prefill({ sequence, past, check })
		}
		if (command === 'restore') {
			const state = message['state']
			const count = typeof message['count'] === 'number' ? message['count'] : 0
			if (
				!isRecord(state) ||
				typeof state['past'] !== 'number' ||
				!Array.isArray(state['windows']) ||
				!Array.isArray(state['matrices'])
			) {
				throw new LearnError('The graphics worker received a malformed restore state.', {
					code: 'ARGUMENT',
				})
			}
			await forward.restore({
				state: {
					past: state['past'],
					windows: state['windows'],
					matrices: state['matrices'],
				},
				count,
			})
			return undefined
		}
		if (command === 'save') {
			const rows = typeof message['rows'] === 'number' ? message['rows'] : 0
			return forward.save({ rows })
		}
		if (command === 'load') {
			const state = message['state']
			if (
				!isRecord(state) ||
				typeof state['rows'] !== 'number' ||
				!Array.isArray(state['keys']) ||
				!Array.isArray(state['values'])
			) {
				throw new LearnError('The graphics worker received a malformed load state.', {
					code: 'ARGUMENT',
				})
			}
			const rawDelta = state['delta']
			const delta =
				isRecord(rawDelta) &&
				typeof rawDelta['past'] === 'number' &&
				Array.isArray(rawDelta['windows']) &&
				Array.isArray(rawDelta['matrices'])
					? {
							past: rawDelta['past'],
							windows: rawDelta['windows'],
							matrices: rawDelta['matrices'],
						}
					: undefined
			await forward.load({
				state: {
					rows: state['rows'],
					keys: state['keys'],
					values: state['values'],
					...(delta === undefined ? {} : { delta }),
				},
			})
			return undefined
		}
		if (command === 'shift') {
			const keep = typeof message['keep'] === 'number' ? message['keep'] : 0
			const discard = typeof message['discard'] === 'number' ? message['discard'] : 0
			const rows = typeof message['rows'] === 'number' ? message['rows'] : 0
			await forward.shift({ keep, discard, rows })
			return undefined
		}
		if (command === 'adapt') {
			this.#batchPages.clear()
			this.#batchDeltas.clear()
			const rawAdapter = message['adapter']
			const digest = message['digest']
			const scale = typeof message['scale'] === 'number' ? message['scale'] : undefined
			if (rawAdapter !== undefined && isRecord(rawAdapter)) {
				const next = new Adapter({
					digest: String(rawAdapter['digest']),
					family: rawAdapter['family'] === 'qwen35' ? 'qwen35' : 'llama',
					alpha: Number(rawAdapter['alpha']),
					...(typeof rawAdapter['scale'] === 'number' ? { scale: rawAdapter['scale'] } : {}),
					...(typeof rawAdapter['base'] === 'string' ? { base: rawAdapter['base'] } : {}),
					pairs: Array.isArray(rawAdapter['pairs']) ? rawAdapter['pairs'] : [],
				})
				await forward.adapt({ adapter: next, ...(scale === undefined ? {} : { scale }) })
				this.#adapter = scale === undefined || scale === next.scale ? next : next.scaled(scale)
				return undefined
			}
			if (typeof digest === 'string' && scale !== undefined) {
				const active = this.#adapter
				if (active === undefined || active.digest !== digest) {
					throw new LearnError(
						`The graphics worker holds no active adapter matching digest ${quoteFaultText(digest)}.`,
						{ code: 'BINDING', context: { digest, active: active?.digest } },
					)
				}
				await forward.adapt({ adapter: active, scale })
				this.#adapter = active.scale === scale ? active : active.scaled(scale)
				return undefined
			}
			await forward.adapt({})
			this.#adapter = undefined
			return undefined
		}
		if (command === 'section') {
			this.#batchPages.clear()
			this.#batchDeltas.clear()
			const rawPatch = message['patch']
			if (rawPatch !== undefined && isRecord(rawPatch)) {
				const next = new Section({
					digest: String(rawPatch['digest']),
					family: rawPatch['family'] === 'qwen35' ? 'qwen35' : 'llama',
					...(typeof rawPatch['base'] === 'string' ? { base: rawPatch['base'] } : {}),
					entries: Array.isArray(rawPatch['entries']) ? rawPatch['entries'] : [],
				})
				await forward.section({ patch: next })
				return undefined
			}
			await forward.section({})
			return undefined
		}
		if (command === 'score') {
			const sequence = Array.isArray(message['sequence']) ? message['sequence'] : []
			const prompt = typeof message['prompt'] === 'number' ? message['prompt'] : 1
			return forward.score({ sequence, prompt, check })
		}
		if (command === 'prefixes') {
			const tokens =
				message['tokens'] instanceof Uint32Array ? message['tokens'] : new Uint32Array(0)
			const depth = typeof message['depth'] === 'number' ? message['depth'] : 1
			return forward.prefixes({ tokens, depth, check })
		}
		if (command === 'batch') {
			return this.#runBatch(message, forward, check)
		}
		if (command === 'destroy') {
			this.#destroyed = true
			this.#adapter = undefined
			this.#batchPages.clear()
			this.#batchDeltas.clear()
			await forward.destroy()
			return undefined
		}
		throw new LearnError(
			`The graphics worker received an unknown command ${quoteFaultText(String(command))}.`,
			{ code: 'ARGUMENT', context: { command: String(command) } },
		)
	}

	// Reconstructs worker-side pages and delta slots, executes `forward.batch`, and packs transferable updates.
	async #runBatch(
		message: Readonly<Record<string, unknown>>,
		forward: GraphicsForward,
		check: () => void,
	): Promise<GraphicsWorkerBatchResult> {
		const architecture = this.#architecture
		const rawSpans = message['spans']
		if (architecture === undefined || !isArray(rawSpans)) {
			throw new LearnError('The graphics worker received a malformed batch command.', {
				code: 'ARGUMENT',
			})
		}
		const mixers = computeMixers(architecture)
		const attnCount = mixers.filter((mixer) => mixer === 'attention').length
		const deltaCount = mixers.filter((mixer) => mixer === 'delta').length
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const activePageIds = new Set<number>()
		const spans: BatchSpan[] = rawSpans.map((rawSpan) => {
			if (!isRecord(rawSpan) || !isArray(rawSpan['entries']) || !isArray(rawSpan['pages'])) {
				throw new LearnError('The graphics worker received a malformed batch span.', {
					code: 'ARGUMENT',
				})
			}
			const past = typeof rawSpan['past'] === 'number' ? rawSpan['past'] : 0
			const readout = rawSpan['readout'] === true
			const entries = this.#narrowEntries(rawSpan['entries'])
			const positions = isArray(rawSpan['positions'])
				? this.#narrowPositions(rawSpan['positions'])
				: []
			const pages: BatchPage[] = rawSpan['pages'].map((rawPage) => {
				if (
					!isRecord(rawPage) ||
					typeof rawPage['id'] !== 'number' ||
					!isCacheFormat(rawPage['format']) ||
					typeof rawPage['block'] !== 'number' ||
					typeof rawPage['stride'] !== 'number' ||
					typeof rawPage['bytes'] !== 'number'
				) {
					throw new LearnError('The graphics worker received a malformed batch KV page.', {
						code: 'ARGUMENT',
					})
				}
				const pageId = rawPage['id']
				activePageIds.add(pageId)
				const uploaded = rawPage['buffer']
				if (isArrayBuffer(uploaded)) {
					const page: BatchPage = {
						id: pageId,
						format: rawPage['format'],
						block: rawPage['block'],
						stride: rawPage['stride'],
						buffer: uploaded,
					}
					this.#batchPages.set(pageId, page)
					return page
				}
				const existing = this.#batchPages.get(pageId)
				if (existing !== undefined) {
					this.#batchPages.delete(pageId)
					this.#batchPages.set(pageId, existing)
					return existing
				}
				const fresh: BatchPage = {
					id: pageId,
					format: rawPage['format'],
					block: rawPage['block'],
					stride: rawPage['stride'],
					buffer: new ArrayBuffer(rawPage['bytes']),
				}
				this.#batchPages.set(pageId, fresh)
				return fresh
			})
			const deltaSpec = rawSpan['delta']
			if (!isRecord(deltaSpec) || typeof deltaSpec['id'] !== 'number') {
				return {
					entries,
					past,
					positions,
					pages,
					readout,
				}
			}
			const deltaId = deltaSpec['id']
			const rawDelta = deltaSpec['state']
			const existingDelta = this.#batchDeltas.get(deltaId)
			const delta: DeltaState = existingDelta ?? {
				past,
				windows: Array.from({ length: deltaCount }, () => new Float32Array(windowSize)),
				matrices: Array.from({ length: deltaCount }, () => new Float32Array(matrixSize)),
			}
			if (existingDelta === undefined) {
				this.#batchDeltas.set(deltaId, delta)
			}
			if (isRecord(rawDelta) && isArray(rawDelta['windows']) && isArray(rawDelta['matrices'])) {
				for (let dIdx = 0; dIdx < deltaCount; dIdx += 1) {
					const srcW = rawDelta['windows'][dIdx]
					const dstW = delta.windows[dIdx]
					if (isUnsharedFloat32Array(srcW) && dstW !== undefined) dstW.set(srcW)
					const srcM = rawDelta['matrices'][dIdx]
					const dstM = delta.matrices[dIdx]
					if (isUnsharedFloat32Array(srcM) && dstM !== undefined) dstM.set(srcM)
				}
			}
			return {
				entries,
				past,
				positions,
				pages,
				delta,
				readout,
			}
		})
		const spanRows = spans.map((span) => countSequenceRows(span.entries))
		const result = await forward.batch({ spans, check })
		const pages = spans.map((span, index) =>
			extractBatchPageRows(span.pages, attnCount, span.past, spanRows[index] ?? 0),
		)
		const deltas = spans.map((span) =>
			span.delta === undefined
				? undefined
				: {
						past: span.past + (spanRows[spans.indexOf(span)] ?? 0),
						windows: span.delta.windows.map((win) => win.slice()),
						matrices: span.delta.matrices.map((mat) => mat.slice()),
					},
		)
		if (this.#batchPages.size > 1024) {
			for (const pageId of this.#batchPages.keys()) {
				if (this.#batchPages.size <= 512) break
				if (!activePageIds.has(pageId)) this.#batchPages.delete(pageId)
			}
		}
		return { logits: result.logits, pages, deltas }
	}

	// Narrows wire-cloned sequence entries into typed `SequenceEntry` values.
	#narrowEntries(raw: readonly unknown[]): readonly SequenceEntry[] {
		const out: SequenceEntry[] = []
		for (const item of raw) {
			if (typeof item === 'number') {
				out.push(item)
				continue
			}
			if (
				isRecord(item) &&
				isRecord(item['grid']) &&
				typeof item['grid']['width'] === 'number' &&
				typeof item['grid']['height'] === 'number' &&
				typeof item['grid']['columns'] === 'number' &&
				typeof item['grid']['rows'] === 'number' &&
				item['values'] instanceof Float32Array &&
				typeof item['digest'] === 'string'
			) {
				out.push({
					grid: {
						width: item['grid']['width'],
						height: item['grid']['height'],
						columns: item['grid']['columns'],
						rows: item['grid']['rows'],
					},
					values: item['values'],
					digest: item['digest'],
				})
				continue
			}
			throw new LearnError('The graphics worker received a malformed batch sequence entry.', {
				code: 'ARGUMENT',
			})
		}
		return out
	}

	// Narrows wire-cloned rotary position tuples into typed `RotaryPosition` triples.
	#narrowPositions(raw: readonly unknown[]): readonly RotaryPosition[] {
		const out: RotaryPosition[] = []
		for (const item of raw) {
			if (
				isArray(item) &&
				typeof item[0] === 'number' &&
				typeof item[1] === 'number' &&
				typeof item[2] === 'number'
			) {
				out.push([item[0], item[1], item[2]])
			}
		}
		return out
	}

	// Returns a cooperative pass check callback bound to one pending worker command id.
	#createCheck(id: number): () => void {
		return () => {
			this.#port.postMessage({ id, outcome: 'pass' })
			if (this.#destroyed) {
				throw new LearnError('The graphics worker has been destroyed.', { code: 'DESTROYED' })
			}
			if (this.#aborted.has(id)) {
				throw new LearnError('The forward was stopped at its caller check.', { code: 'ABORT' })
			}
		}
	}

	// Posts a structured LearnError fault back to `WorkerForward`.
	#refuse(id: number, error: unknown): void {
		const safeContext =
			isLearnError(error) && error.context !== undefined
				? this.#safeContext(error.context)
				: undefined
		const fault: GraphicsWorkerFault = isLearnError(error)
			? {
					code: error.code,
					message: error.message,
					...(safeContext === undefined ? {} : { context: safeContext }),
				}
			: {
					code: 'THREAD',
					message: error instanceof Error ? error.message : String(error),
				}
		this.#port.postMessage({ id, outcome: 'fault', fault })
	}

	// Strips non-cloneable fields from a fault context so `postMessage` never throws.
	#safeContext(context: LearnErrorContext): LearnErrorContext | undefined {
		try {
			structuredClone(context)
			return context
		} catch {
			return undefined
		}
	}
}
