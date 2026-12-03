import type {
	BackwardInterface,
	BatchForwardInterface,
	ByteSourceInterface,
	EncoderInterface,
	SelectForwardInterface,
	ThreadHostInterface,
	ThreadHostOptions,
	VisionContext,
} from '@src/core'
import type {
	CachedSourceOptions,
	GraphicsBackwardOptions,
	GraphicsEncoderInput,
	GraphicsForwardOptions,
	GraphicsWorkerPort,
	GraphicsWorkerSetup,
	WorkerForwardOptions,
} from './types.js'
import { isRecord, literalOf } from '@orkestrel/contract'
import {
	checkCount,
	checkSignal,
	computeMemoryLayout,
	computeProjectorLayout,
	computeVisionLayout,
	ENCODER_LIMIT,
	INFER_ERROR_CODES,
	InferError,
	KERNEL_PAGES,
	MEMORY_PAGE,
	readGGUFFile,
	readProjector,
	resolveThreadTimeout,
	writeProjectorWeights,
} from '@src/core'
import { GraphicsBackward } from './backwards/GraphicsBackward.js'
import { GRAPHICS_WORKER_BOOTSTRAP } from './constants.js'
import { GraphicsEncoder } from './encoders/GraphicsEncoder.js'
import { GraphicsForward } from './forwards/GraphicsForward.js'
import { GraphicsWorker } from './forwards/GraphicsWorker.js'
import { WorkerForward } from './forwards/WorkerForward.js'
import {
	projectAdapterOptions,
	projectSectionOptions,
	readDeviceLimits,
	readShaderFeatures,
	resolveRequiredFeatures,
	resolveRequiredLimits,
} from './helpers.js'
import { WebThreadHost } from './hosts/WebThreadHost.js'
import { CachedSource } from './sources/CachedSource.js'

/**
 * Creates a byte source that reads a model file through an upstream source once and from the
 * page's IndexedDB after that.
 *
 * @remarks
 * The source opens its database at its first read and stores each piece the first time a read
 * covers it, as `CachedSource` states; a later source over the same `key` reads the file without
 * the upstream source once every piece is stored. Pass it to `createBackbone` in place of the
 * upstream source. Throws with the `ARGUMENT` code for an empty `key` and a `piece` that is not an
 * integer from 1 to `PIECE_LIMIT`, and with the `HOST` code on a page with no IndexedDB.
 *
 * @param source - The upstream source, such as an HTTP source, read on a miss
 * @param options - The file's key, the database's name, and the piece length
 * @returns The cached source
 *
 * @example
 * ```ts
 * const source = createCachedSource(await createHTTPSource(url), { key: url })
 * const backbone = await createBackbone(source, { executor: createSerialExecutor() })
 * ```
 */
export function createCachedSource(
	source: ByteSourceInterface,
	options: CachedSourceOptions,
): ByteSourceInterface {
	return new CachedSource(source, options)
}

/**
 * Creates a thread host over Web Workers, which starts only on a cross-origin isolated page.
 *
 * @param options - The host's size, default one fewer than `navigator.hardwareConcurrency` and at
 * least 1, and its start bound, default `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createWebThreadHost({ size: 7 }))
 * ```
 */
export function createWebThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new WebThreadHost(options)
}

/**
 * Creates the graphics half of the forward seam: requests the page's WebGPU adapter and a device
 * with the requested limits and optional `'subgroups'`/`'shader-f16'` features, writes the base's
 * weights to the device, and warms up core pipelines in parallel.
 *
 * @remarks
 * A fallback adapter is admitted, since it proves correctness, though not speed. Rejects with the
 * `HOST` code on a page with no WebGPU; with the `ARGUMENT` code for a `chunk` or a `taper` that is
 * no positive integer, as the forward's constructor refuses it; with the `DEVICE` code when the page
 * offers no adapter for the request, the adapter refuses the device, the device's limits cannot hold
 * the plan, or the weights' write reports a validation or an out-of-memory error; and with the
 * `ABORT` code when the signal aborts. On every rejection after the device is created, it destroys
 * that device first. Pass it to `createBackbone` through `BackboneInput.forward`, with the adapter,
 * the limits, the chunk, and the taper bound.
 *
 * @param options - The context and weights the forward runs over, the adapter request, the device
 * limits, optional shader feature overrides, the most rows one pass of a `predict` runs, and the
 * row at which such a pass runs half of them. Default chunk: `FORWARD_CHUNK`; default taper:
 * `FORWARD_TAPER`
 * @param signal - Cancels the creation
 * @returns The forward, which owns its device
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(source, {
 * 	executor: createSerialExecutor(),
 * 	forward: (options, signal) => createGraphicsForward({ ...options, request: { powerPreference: 'high-performance' } }, signal),
 * })
 * ```
 */
export async function createGraphicsForward(
	options: GraphicsForwardOptions,
	signal?: AbortSignal,
): Promise<SelectForwardInterface & BatchForwardInterface> {
	checkSignal(signal, 'The graphics forward')
	if (!('gpu' in navigator)) {
		throw new InferError('The page offers no WebGPU, which the graphics forward runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const adapter = await navigator.gpu.requestAdapter(options.request ?? {})
	if (adapter === null) {
		throw new InferError('The page offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: options.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics forward')
	const requiredFeatures = resolveRequiredFeatures(adapter, options.features)
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), options.limits),
			...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
		})
		.catch((cause: unknown) => {
			throw new InferError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: options.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const forward = new GraphicsForward(device, options)
		await forward.warmup()
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics forward')
		return forward
	} catch (cause) {
		device.destroy()
		throw cause
	}
}

/**
 * Creates a worker-side WebGPU forward host bound to a dedicated worker scope or `MessagePort`.
 *
 * @param port - The message port connecting the worker host to `WorkerForward`
 * @returns The started `GraphicsWorker` host
 *
 * @example
 * ```ts
 * const host = createGraphicsWorker(port)
 * ```
 */
export function createGraphicsWorker(port: GraphicsWorkerPort): GraphicsWorker {
	return new GraphicsWorker(port)
}

/**
 * Creates an off-main-thread WebGPU forward proxy (`WorkerForward`) hosting `GraphicsForward`
 * inside a dedicated Module Worker with zero main-thread WebGPU API calls.
 *
 * @remarks
 * Copies the base weights slice from `options.context.memory` and transfers its backing
 * `ArrayBuffer` zero-copy into the dedicated Module Worker, which acquires the WebGPU adapter and
 * `GPUDevice` entirely off the UI thread. Rejects with the `HOST` code when Web Workers or WebGPU
 * inside the worker are unavailable, `DEVICE` when adapter/device initialization fails, `THREAD`
 * when startup times out or crashes, and `ABORT` when `signal` aborts.
 *
 * @param options - Context, base weight layout, optional adapter/section, worker module URL, and
 * WebGPU device request options
 * @param signal - Cancels worker startup
 * @returns A `WorkerForward` proxy implementing `SelectForwardInterface`
 *
 * @example
 * ```ts
 * const forward = await createWorkerForward({ context, weights })
 * const logits = await forward.predict({ sequence: [1, 2], past: 0, check: () => undefined })
 * await forward.destroy()
 * ```
 */
export async function createWorkerForward(
	options: WorkerForwardOptions,
	signal?: AbortSignal,
): Promise<SelectForwardInterface & BatchForwardInterface> {
	checkSignal(signal, 'The graphics worker forward')
	if (typeof Worker !== 'function') {
		throw new InferError('The page offers no Web Workers, which the graphics worker runs on.', {
			code: 'HOST',
			context: { capability: 'Worker' },
		})
	}
	const timeout = resolveThreadTimeout(options.timeout)
	const { context, weights } = options
	const layout = computeMemoryLayout(context.architecture, context.limit)
	const offset = layout.weights
	const bytes = new Uint8Array(context.memory.buffer.slice(offset, weights.length))
	const setup: GraphicsWorkerSetup = {
		architecture: context.architecture,
		limit: context.limit,
		strict: context.strict,
		weights,
		offset,
		bytes,
		...(options.request === undefined ? {} : { request: options.request }),
		...(options.limits === undefined ? {} : { limits: options.limits }),
		...(options.chunk === undefined ? {} : { chunk: options.chunk }),
		...(options.taper === undefined ? {} : { taper: options.taper }),
		...(options.features === undefined ? {} : { features: options.features }),
		...(options.adapter === undefined ? {} : { adapter: projectAdapterOptions(options.adapter) }),
		...(options.patch === undefined ? {} : { patch: projectSectionOptions(options.patch) }),
	}
	const address = String(options.address ?? import.meta.url)
	const blob = new Blob([GRAPHICS_WORKER_BOOTSTRAP], { type: 'text/javascript' })
	const url = URL.createObjectURL(blob)
	const worker = new Worker(url, { type: 'module' })
	const handshake = new AbortController()
	try {
		await new Promise<void>((resolve, reject) => {
			const timer = setTimeout(() => {
				handshake.abort()
				reject(
					new InferError(`The graphics worker did not start within ${timeout} milliseconds.`, {
						code: 'THREAD',
						context: { timeout },
					}),
				)
			}, timeout)
			worker.addEventListener(
				'message',
				(event: MessageEvent) => {
					const data: unknown = event.data
					if (!isRecord(data)) return
					if (data.ready === true) {
						clearTimeout(timer)
						handshake.abort()
						resolve()
						return
					}
					if (isRecord(data.error)) {
						clearTimeout(timer)
						handshake.abort()
						const code = literalOf(INFER_ERROR_CODES)(data.error.code) ? data.error.code : 'THREAD'
						const message =
							typeof data.error.message === 'string'
								? data.error.message
								: 'The graphics worker failed to initialize.'
						reject(
							new InferError(message, {
								code,
								...(isRecord(data.error.context) ? { context: data.error.context } : {}),
							}),
						)
						return
					}
					if (typeof data.error === 'string') {
						clearTimeout(timer)
						handshake.abort()
						reject(new InferError(data.error, { code: 'THREAD' }))
					}
				},
				{ signal: handshake.signal },
			)
			worker.addEventListener(
				'error',
				(event: ErrorEvent) => {
					event.preventDefault()
					clearTimeout(timer)
					handshake.abort()
					reject(
						new InferError(`The graphics worker failed during startup: ${event.message}`, {
							code: 'THREAD',
							context: { message: event.message },
						}),
					)
				},
				{ signal: handshake.signal },
			)
			signal?.addEventListener(
				'abort',
				() => {
					clearTimeout(timer)
					handshake.abort()
					reject(
						new InferError('The graphics worker forward was aborted.', {
							code: 'ABORT',
							cause: signal.reason,
						}),
					)
				},
				{ once: true, signal: handshake.signal },
			)
			worker.postMessage({ address, setup }, [bytes.buffer])
		})
		checkSignal(signal, 'The graphics worker forward')
		return new WorkerForward(worker, {
			timeout,
			...(options.adapter === undefined ? {} : { adapter: options.adapter.digest }),
			revoke: () => URL.revokeObjectURL(url),
		})
	} catch (cause) {
		handshake.abort()
		worker.terminate()
		URL.revokeObjectURL(url)
		throw cause
	}
}

/**
 * Creates the browser WebGPU backward training engine (`GraphicsBackward`), requesting the page's
 * WebGPU adapter and device with optional `'subgroups'`/`'shader-f16'` features and uploading
 * immutable base weights.
 *
 * @remarks
 * Rejects with `HOST` when WebGPU is unavailable, `DEVICE` when no adapter or device satisfies the
 * limits or base weight upload fails, and `ABORT` when `signal` aborts. Destroys the device on any
 * error during startup.
 *
 * @param options - Executor context, base weight layout, optional base digest, adapter request,
 * device limits, and optional shader feature overrides
 * @param signal - Cancels engine creation
 * @returns The `GraphicsBackward` engine owning its WebGPU device
 *
 * @example
 * ```ts
 * const backward = await createGraphicsBackward({ context, weights })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * await backward.destroy()
 * ```
 */
export async function createGraphicsBackward(
	options: GraphicsBackwardOptions,
	signal?: AbortSignal,
): Promise<BackwardInterface> {
	checkSignal(signal, 'The graphics backward engine')
	if (!('gpu' in navigator)) {
		throw new InferError('The page offers no WebGPU, which the graphics backward engine runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const adapter = await navigator.gpu.requestAdapter(options.request ?? {})
	if (adapter === null) {
		throw new InferError('The page offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: options.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics backward engine')
	const requiredFeatures = resolveRequiredFeatures(adapter, options.features)
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), options.limits),
			...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
		})
		.catch((cause: unknown) => {
			throw new InferError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: options.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const backward = new GraphicsBackward(device, options)
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics backward engine')
		return backward
	} catch (cause) {
		device.destroy()
		throw cause
	}
}

/**
 * Loads a GGUF vision projector file directly onto a WebGPU device (`GraphicsEncoder`), avoiding
 * permanent CPU-WASM memory retention and accelerating patch/block/merger compute passes in
 * hardware WebGPU.
 *
 * @param source - Byte source supplying the GGUF projector file
 * @param input - Token limit, strict precision mode, WebGPU adapter request, limits, and abort signal
 * @returns A warmed-up `EncoderInterface` backed by `GraphicsEncoder`
 *
 * @example
 * ```ts
 * const encoder = await createGraphicsEncoder(source, { limit: 512 })
 * const embedding = await encoder.encode(image)
 * await encoder.destroy()
 * ```
 */
export async function createGraphicsEncoder(
	source: ByteSourceInterface,
	input: GraphicsEncoderInput = {},
): Promise<EncoderInterface> {
	const { signal } = input
	const strict = input.strict ?? false
	const limit = input.limit ?? ENCODER_LIMIT
	checkCount(limit, 'A graphics encoder', 'limit')
	checkSignal(signal, 'The graphics encoder load')
	if (!('gpu' in navigator)) {
		throw new InferError('The page offers no WebGPU, which the graphics encoder runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const [bytes, digest, header] = await readGGUFFile(source, 'The graphics encoder load', signal)
	const projector = readProjector(header.metadata)
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = computeVisionLayout(projector, limit).weights
	const weights =
		regions > most ? undefined : computeProjectorLayout(projector, limit, header.tensors)
	const pages = Math.ceil((weights?.length ?? regions) / MEMORY_PAGE)
	if (weights === undefined || pages > KERNEL_PAGES) {
		throw new InferError(
			`The projector at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: 'ARGUMENT', context: { limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeProjectorWeights(memory, bytes, header, weights)
	const context: VisionContext = { memory, strict, projector, limit }
	const adapter = await navigator.gpu.requestAdapter(input.request ?? {})
	if (adapter === null) {
		throw new InferError('The page offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: input.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics encoder load')
	const requiredFeatures = resolveRequiredFeatures(adapter, input.features)
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), input.limits),
			...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
		})
		.catch((cause: unknown) => {
			throw new InferError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: input.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const features = readShaderFeatures(device, strict, input.features)
		const encoder = new GraphicsEncoder(device, { context, weights, digest, features })
		await encoder.warmup()
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new InferError(`The graphics device refused the projector weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics encoder load')
		return encoder
	} catch (cause) {
		device.destroy()
		throw cause
	}
}
