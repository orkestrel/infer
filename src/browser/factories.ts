import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	ByteSourceInterface,
	ExecutorContext,
	ForwardSetup,
	SectionInterface,
	ThreadHostInterface,
	ThreadHostOptions,
	WeightLayout,
} from '@src/core'
import type { CachedSourceOptions, WorkerForwardOptions } from './types.js'
import {
	isArray,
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
import {
	adapterToOptions,
	checkSignal,
	computeMemoryLayout,
	FORWARD_RUNTIMES,
	INFER_ERROR_CODES,
	InferError,
	isCacheFormat,
	LITTLE_ENDIAN,
	PortForward,
	resolveThreadTimeout,
	sectionToOptions,
} from '@src/core'
import { WORKER_BOOTSTRAP } from './constants.js'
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
 * Creates a forward that runs in a dedicated Module Worker, off the main thread, behind a
 * `PortForward` with zero main-thread WebGPU API calls.
 *
 * @remarks
 * The worker runs a `ForwardWorker` on one rung of a three-tier ladder: `GraphicsForward` where its
 * device chooser admits an adapter, `KernelForward` over a thread executor of nested workers where
 * the page is cross-origin isolated, and `KernelForward` over a serial executor and unshared memory
 * otherwise. `options.runtime` forces a rung. A shared `options.context.memory` crosses by
 * reference; an unshared one crosses as a sliced copy of the base's weight bytes, transferred, and
 * the worker allocates its own memory. When `options.address` is absent, the worker imports this
 * module and the core entry beside it, which the module's own address locates. Rejects with the
 * `HOST` code when the page offers no Web Workers or the worker's host refuses, `DEVICE` when
 * adapter or device acquisition fails, `THREAD` when the worker's start times out, crashes, or
 * exports no `createForwardWorker`, `ARGUMENT` when `options.device` is set, and `ABORT` when
 * `signal` aborts.
 *
 * @param options - The context, the base weight layout, the optional adapter and patch, the rung,
 * the thread host options, the worker module's address, and the graphics rung's device request
 * @param signal - Aborts the worker's start
 * @returns A `PortForward` that implements the select, batch, and snapshot seams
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
): Promise<PortForward> {
	checkSignal(signal, 'The worker forward')
	if (isObject(options) && Reflect.get(options, 'device') !== undefined) {
		throw new InferError(
			'A worker forward cannot borrow a main-thread GPUDevice; omit options.device so the worker acquires its own device.',
			{ code: 'ARGUMENT', context: { field: 'device' } },
		)
	}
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
			chunk: optionalOption(isNumber),
			taper: optionalOption(isNumber),
			cap: optionalOption(isNumber),
			cache: optionalOption(isCacheFormat),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<WorkerForwardOptions['languages']> =>
					isArray(value) || isObject(value),
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			runtime: optionalOption(literalOf(FORWARD_RUNTIMES)),
			host: optionalOption((value): value is ThreadHostOptions => isRecord(value)),
			address: optionalOption(
				(value): value is string | URL => isString(value) || value instanceof URL,
			),
			timeout: optionalOption(isNumber),
		} satisfies OptionFieldsFor<WorkerForwardOptions>,
		{
			door: 'createWorkerForward',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWorkerForward')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				const format = candidate.cache
				if (format !== undefined && format !== 'F32') {
					const { head, groups } = candidate.context.architecture
					if (candidate.context.strict) {
						throw new InferError(
							`A worker forward rejects cache format ${format} in strict mode; use 'F32' or disable strict mode.`,
							{ code: 'ARGUMENT', context: { field: 'cache', cache: format } },
						)
					}
					if (!LITTLE_ENDIAN) {
						throw new InferError(
							`A worker forward rejects cache format ${format} on a big-endian host.`,
							{ code: 'ARGUMENT', context: { field: 'cache', cache: format } },
						)
					}
					if (format === 'F16' && head % 2 !== 0) {
						throw new InferError(
							`A worker forward requires an even attention head width for F16 cache; received ${head}.`,
							{ code: 'ARGUMENT', context: { field: 'cache', cache: format, head } },
						)
					}
					if (format === 'Q8_0' && (head % 32 !== 0 || (groups * head) % 64 !== 0)) {
						throw new InferError(
							`A worker forward requires 32-aligned head width and 64-aligned KV span for Q8_0 cache; received head ${head} and span ${groups * head}.`,
							{ code: 'ARGUMENT', context: { field: 'cache', cache: format, head, groups } },
						)
					}
				}
			},
			compute: (candidate) => ({
				timeout: resolveThreadTimeout(candidate.timeout),
			}),
		},
	)
	if (typeof Worker !== 'function') {
		throw new InferError('The page offers no Web Workers, which the worker forward runs on.', {
			code: 'HOST',
			context: { capability: 'Worker' },
		})
	}
	const { context, weights, timeout } = resolved
	const shared =
		typeof SharedArrayBuffer === 'function' && context.memory.buffer instanceof SharedArrayBuffer
	const offset = shared
		? undefined
		: computeMemoryLayout(context.architecture, context.limit).weights
	const bytes =
		offset === undefined
			? undefined
			: new Uint8Array(context.memory.buffer.slice(offset, weights.length))
	const setupContext = shared
		? context
		: {
				strict: context.strict,
				architecture: context.architecture,
				limit: context.limit,
				...pickDefined({ module: context.module, offset: context.offset }),
			}
	const transfer: Transferable[] = bytes === undefined ? [] : [bytes.buffer]
	const stop =
		typeof SharedArrayBuffer === 'function' && globalThis.crossOriginIsolated === true
			? new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
			: undefined
	const setup: ForwardSetup = {
		context: setupContext,
		weights,
		...pickDefined({
			bytes,
			offset: bytes === undefined ? undefined : offset,
			runtime: resolved.runtime,
			host: resolved.host,
			adapter: resolved.adapter === undefined ? undefined : adapterToOptions(resolved.adapter),
			patch: resolved.patch === undefined ? undefined : sectionToOptions(resolved.patch),
			stop,
			request: resolved.request,
			limits: resolved.limits,
			chunk: resolved.chunk,
			taper: resolved.taper,
			cap: resolved.cap,
			cache: resolved.cache,
			features: resolved.features,
			languages: resolved.languages === undefined ? undefined : Array.from(resolved.languages),
		}),
	}
	// A source address maps to the core entry's source and a built address to its built twin, each
	// one directory up and over from the module that holds this factory.
	const isSource = new URL(import.meta.url).pathname.endsWith('.ts')
	const entry = isSource ? '../core/index.ts' : '../core/index.js'
	const address = resolved.address === undefined ? import.meta.url : String(resolved.address)
	const core = resolved.address === undefined ? new URL(entry, address).href : undefined
	const url = URL.createObjectURL(new Blob([WORKER_BOOTSTRAP], { type: 'text/javascript' }))
	const worker = new Worker(url, { type: 'module' })
	const handshake = new AbortController()
	const crash = new AbortController()
	const watch = new AbortController()
	try {
		await new Promise<void>((resolve, reject) => {
			const timer = setTimeout(() => {
				handshake.abort()
				reject(
					new InferError(`The forward worker did not start within ${timeout} milliseconds.`, {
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
								: 'The forward worker failed to initialize.'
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
						const code = literalOf(INFER_ERROR_CODES)(data.code) ? data.code : 'THREAD'
						reject(
							new InferError(data.error, {
								code,
								...(isRecord(data.context) ? { context: data.context } : {}),
							}),
						)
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
						new InferError(`The forward worker failed during startup: ${event.message}`, {
							code: 'THREAD',
							context: { message: event.message },
						}),
					)
				},
				{ signal: handshake.signal },
			)
			worker.addEventListener(
				'messageerror',
				() => {
					clearTimeout(timer)
					handshake.abort()
					reject(
						new InferError('The forward worker sent a message the page cannot read.', {
							code: 'THREAD',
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
						new InferError('The worker forward was aborted.', {
							code: 'ABORT',
							cause: signal.reason,
						}),
					)
				},
				{ once: true, signal: handshake.signal },
			)
			const payload = { address, ...(core === undefined ? {} : { core }), setup }
			if (transfer.length === 0) worker.postMessage(payload)
			else worker.postMessage(payload, transfer)
		})
		checkSignal(signal, 'The worker forward')
		worker.addEventListener(
			'error',
			(event: ErrorEvent) => {
				event.preventDefault()
				crash.abort(
					new InferError(`The forward worker crashed: ${event.message}`, {
						code: 'THREAD',
						context: { message: event.message },
					}),
				)
			},
			{ signal: watch.signal },
		)
		worker.addEventListener(
			'messageerror',
			() =>
				crash.abort(
					new InferError('The forward worker sent a message the page cannot read.', {
						code: 'THREAD',
					}),
				),
			{ signal: watch.signal },
		)
		return new PortForward({
			port: {
				postMessage: (message, list) => {
					if (list === undefined || list.length === 0) worker.postMessage(message)
					else worker.postMessage(message, list)
				},
				addEventListener: (type, listener) => worker.addEventListener(type, listener),
				removeEventListener: (type, listener) => worker.removeEventListener(type, listener),
			},
			context,
			...pickDefined({
				adapter: resolved.adapter?.digest,
				patch: resolved.patch?.digest,
				stop,
			}),
			signal: crash.signal,
			terminate: () => {
				watch.abort()
				worker.terminate()
				URL.revokeObjectURL(url)
			},
			timeout,
		})
	} catch (cause) {
		handshake.abort()
		watch.abort()
		worker.terminate()
		URL.revokeObjectURL(url)
		throw cause
	}
}
