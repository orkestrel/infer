import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	BackwardInterface,
	ByteSourceInterface,
	ExecutorContext,
	ForwardSetup,
	SectionInterface,
	ThreadHostInterface,
	ThreadHostOptions,
	WeightLayout,
} from '@src/core'
import type { MessagePort } from 'node:worker_threads'
import type {
	BackwardSetup,
	BackwardWorkerInterface,
	FileSourceInput,
	RangeHandlerOptions,
	ThreadBackwardInput,
	ThreadForwardInput,
} from './types.js'
import {
	defaultOption,
	isArrayBuffer,
	isFiniteNumber,
	isNumber,
	isObject,
	isRecord,
	isString,
	literalOf,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptionFields,
	resolveOptions,
} from '@orkestrel/contract'
import { isTimeoutSignal } from '@orkestrel/timeout'
import {
	adapterToOptions,
	buildSourceError,
	checkAdapterBinding,
	checkSectionBinding,
	checkSignal,
	checkSourcePiece,
	checkThreadReply,
	computeMemoryLayout,
	createThreadDeadline,
	INFER_ERROR_CODES,
	InferError,
	PortForward,
	quoteFaultText,
	raceThreadStart,
	renderNumber,
	resolveThreadTimeout,
	sectionToOptions,
} from '@src/core'
import { once } from 'node:events'
import { stat } from 'node:fs/promises'
import { MessageChannel, receiveMessageOnPort, Worker } from 'node:worker_threads'
import { BACKWARD_BOOTSTRAP, FORWARD_BOOTSTRAP, RANGE_PIECE } from './constants.js'
import { BackwardWorker } from './backwards/BackwardWorker.js'
import { ThreadBackward } from './backwards/ThreadBackward.js'
import { serveRange } from './handlers.js'
import { NodeThreadHost } from './hosts/NodeThreadHost.js'
import { FileSource } from './sources/FileSource.js'

/**
 * Creates a byte source over a local file, reading its size first.
 *
 * @remarks
 * Rejects with the `SOURCE` code when the path names no readable regular file, carrying the host's
 * failure as the cause, and with the `ABORT` code when `input.signal` aborts.
 *
 * @param path - The file's path or `file:` URL
 * @param input - The signal that cancels the creation; it then rejects with the `ABORT` code
 * @returns The source
 *
 * @example
 * ```ts
 * const source = await createFileSource('tmp/models/smollm2.gguf')
 * const header = await readGGUF(source)
 * ```
 */
export async function createFileSource(
	path: string | URL,
	input?: FileSourceInput,
): Promise<FileSource> {
	const { signal } = resolveOptionFields(
		input,
		{
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<FileSourceInput>,
		{
			door: 'createFileSource',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createFileSource')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	checkSignal(signal, 'The read')
	const stats = await stat(path).catch((error: unknown) => {
		throw buildSourceError(
			error,
			`The file ${quoteFaultText(String(path))} cannot be read.`,
			signal,
		)
	})
	checkSignal(signal, 'The read')
	if (!stats.isFile()) {
		throw new InferError(`The path ${quoteFaultText(String(path))} names no regular file.`, {
			code: 'SOURCE',
			context: { path: String(path) },
		})
	}
	return new FileSource(path, { size: stats.size })
}

/**
 * Creates a thread host over `node:worker_threads`.
 *
 * @param options - The host's size, default one fewer than `availableParallelism()` and at least 1,
 * and its start bound, default `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * ```
 */
export function createNodeThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new NodeThreadHost(options)
}

/**
 * Creates a request handler that serves one model file whole or by byte range, through
 * `serveRange`.
 *
 * @remarks
 * Throws a `InferError` with the `ARGUMENT` code when `options.piece` is not an integer from 1 to
 * `PIECE_LIMIT`. Where the options name no piece, the handler reads its source `RANGE_PIECE` bytes
 * at a time, so an answer holds a megabyte of the file whatever the file's size; a handler that
 * relays an `HTTPSource` passes a larger piece, since each of its reads is one request upstream.
 * The handler copies `options.headers` at creation, and it serves any route of an
 * `@orkestrel/router` dispatcher.
 *
 * @param options - The file's source, the headers each answer adds, and the piece
 * @returns The handler
 *
 * @example
 * ```ts
 * const handler = createRangeHandler({ source: await createFileSource('model.gguf') })
 * const response = await handler(new Request('http://localhost/model.gguf'))
 * response.status // 200
 * ```
 */
export function createRangeHandler(
	options: RangeHandlerOptions,
): (request: Request) => Promise<Response> {
	const { source, headers, piece } = resolveOptions(
		options,
		{
			source: requiredOption(
				(value): value is ByteSourceInterface =>
					isObject(value) && 'size' in value && 'read' in value,
			),
			headers: optionalOption((value): value is Readonly<Record<string, string>> =>
				isRecord(value),
			),
			piece: defaultOption(isNumber, RANGE_PIECE),
		} satisfies OptionFieldsFor<RangeHandlerOptions>,
		{
			door: 'createRangeHandler',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createRangeHandler')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkSourcePiece(candidate.piece, 'A range handler')
			},
		},
	)
	const settled: RangeHandlerOptions = { source, headers: { ...headers }, piece }
	return (request) => serveRange(request, settled)
}

/**
 * Creates a forward seam that runs a backbone's forwards on a thread of its own: starts a forward
 * worker over a message channel and resolves when it reports ready.
 *
 * @remarks
 * The worker evaluates `FORWARD_BOOTSTRAP`, which imports the module at `input.address` and calls
 * its `createForwardWorker` on the channel's worker end, with that module's `createNodeThreadHost`
 * as the thread host's factory. By default the address is the built `@orkestrel/infer/server` entry
 * this factory runs from, and the bootstrap reads `createForwardWorker` from the built core entry
 * beside it; an address the caller passes names a module that exports `createForwardWorker`.
 *
 * Both a shared and an unshared context memory work. Over a shared memory, the setup carries the
 * context with its memory, so the worker's kernels read and write the bytes the caller holds, and a
 * fresh one-slot stop buffer. Over an unshared memory, the setup leaves the memory out, because a
 * structured clone refuses it, and carries the base's weight bytes, sliced a single time and
 * transferred, with the byte offset they start at; the worker then allocates a memory of its own and
 * the forward needs no stop buffer. The worker starts a thread executor of its own over a
 * `NodeThreadHost` of `input.host`, so the backbone's own executor needs no more than one kernel
 * worker, and answers ready. Pass it to `createBackbone` through `BackboneInput.forward`.
 *
 * Rejects before it creates a worker: with the `ARGUMENT` code when `input.timeout` is not a positive
 * integer up to `MAX_TIMEOUT_MS`, when the adapter's scale is not finite, or when the signal is not a
 * native `AbortSignal`, with the code the adapter or patch binding check gives when either does not
 * bind the context's architecture, and with the `ABORT` code when the signal has already aborted.
 * After the worker exists, it rejects with the `THREAD` code when the worker cannot load its module,
 * its executor fails to start, it raises or exits, or it misses the start bound, `input.timeout`,
 * and with the `ABORT` code when the signal aborts; the worker is terminated before it rejects. When
 * the worker raises or exits after it reported ready, every call in flight rejects with the
 * `THREAD` code.
 *
 * @param input - The context and weights the forward runs over, the kernel host's options, the
 * module the worker imports, and the bound of the worker's start and destroy
 * @param signal - Cancels the creation
 * @returns The forward, which owns its worker
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(await createFileSource('qwen35.gguf'), {
 * 	executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
 * 	forward: (options, signal) => createThreadForward({ ...options, host: { size: 8 } }, signal),
 * })
 * ```
 */
export async function createThreadForward(
	input: ThreadForwardInput,
	signal?: AbortSignal,
): Promise<PortForward> {
	const resolved = resolveOptions(
		input,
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
			host: defaultOption((value): value is ThreadHostOptions => isRecord(value), {}),
			address: optionalOption(
				(value): value is string | URL => isString(value) || value instanceof URL,
			),
			timeout: optionalOption(isNumber),
		} satisfies OptionFieldsFor<ThreadForwardInput>,
		{
			door: 'createThreadForward',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createThreadForward')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			compute: (candidate) => ({
				timeout: resolveThreadTimeout(candidate.timeout),
			}),
		},
	)
	const { context, weights, adapter, patch, host, timeout } = resolved
	if (adapter !== undefined) {
		if (!isFiniteNumber(adapter.scale)) {
			throw new InferError(
				`A thread forward adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: adapter.scale } },
			)
		}
		checkAdapterBinding(adapter, context.architecture)
	}
	if (patch !== undefined) {
		checkSectionBinding(patch, context.architecture)
	}
	const deadline = createThreadDeadline(timeout, signal)
	const shared = context.memory.buffer instanceof SharedArrayBuffer
	const { memory, ...restContext } = context
	const offset = computeMemoryLayout(context.architecture, context.limit).weights
	const bytes = shared ? undefined : new Uint8Array(memory.buffer.slice(offset, weights.length))
	const stop = shared ? new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT) : undefined
	const address = String(resolved.address ?? import.meta.url)
	const core =
		resolved.address === undefined
			? new URL(address.endsWith('.cjs') ? '../core/index.cjs' : '../core/index.js', address).href
			: undefined
	const channel = new MessageChannel()
	const worker = new Worker(FORWARD_BOOTSTRAP, {
		eval: true,
		workerData: { address, ...pickDefined({ core }), port: channel.port2 },
		transferList: [channel.port2],
	})
	const setup: ForwardSetup = {
		context: shared ? context : restContext,
		weights,
		runtime: 'kernel',
		host,
		...pickDefined({
			bytes,
			offset: bytes === undefined ? undefined : offset,
			stop,
			adapter: adapter === undefined ? undefined : adapterToOptions(adapter),
			patch: patch === undefined ? undefined : sectionToOptions(patch),
		}),
	}
	channel.port1.postMessage(setup, bytes === undefined ? [] : [bytes.buffer])
	await raceThreadStart(
		async (scope) => {
			const [reply]: readonly unknown[] = await Promise.race([
				once(channel.port1, 'message', { signal: scope }),
				once(worker, 'error', { signal: scope }).then((errors: readonly unknown[]) => {
					const [error] = errors
					throw new InferError(
						`The forward worker raised ${error instanceof Error ? error.message : String(error)} before it reported ready.`,
						{ code: 'THREAD', cause: error },
					)
				}),
				once(worker, 'exit', { signal: scope }).then((codes: readonly unknown[]) => {
					const pending = receiveMessageOnPort(channel.port1)
					if (
						pending !== undefined &&
						isRecord(pending.message) &&
						isRecord(pending.message['error']) &&
						isString(pending.message['error']['message'])
					) {
						return [pending.message]
					}
					throw new InferError(
						`The forward worker exited with code ${String(codes[0])} before it reported ready.`,
						{ code: 'THREAD', context: { exit: codes[0] } },
					)
				}),
			])
			const fault = isRecord(reply) ? reply['error'] : undefined
			if (isRecord(fault) && isString(fault['message'])) {
				const { code, context: detail } = fault
				throw new InferError(fault['message'], {
					code: literalOf(INFER_ERROR_CODES)(code) ? code : 'THREAD',
					...(isRecord(detail) ? { context: detail } : {}),
				})
			}
			checkThreadReply(reply, 0)
		},
		async () => {
			channel.port1.close()
			await worker.terminate()
		},
		deadline,
		signal,
	)
	const failure = new AbortController()
	const closing = [false]
	worker.once('error', (error: Error) => {
		if (closing[0]) return
		failure.abort(
			new InferError(`The forward worker raised ${error.name}: ${error.message}`, {
				code: 'THREAD',
				context: { name: error.name, message: error.message },
				cause: error,
			}),
		)
	})
	worker.once('exit', (code: number) => {
		if (closing[0]) return
		failure.abort(
			new InferError(`The forward worker exited with code ${code}.`, {
				code: 'THREAD',
				context: { exit: code },
			}),
		)
	})
	return new PortForward({
		port: {
			postMessage: (message, transfer) => {
				channel.port1.postMessage(message, transfer?.filter(isArrayBuffer) ?? [])
			},
			addEventListener: (_type, listener) => {
				channel.port1.on('message', (data: unknown) =>
					listener(new MessageEvent('message', { data })),
				)
			},
			start: () => channel.port1.start(),
			close: () => channel.port1.close(),
		},
		context,
		signal: failure.signal,
		timeout,
		terminate: async () => {
			closing[0] = true
			channel.port1.close()
			await worker.terminate()
		},
		...pickDefined({
			stop,
			adapter: adapter?.digest,
			members: adapter?.members?.map((member) => member.digest),
			patch: patch?.digest,
		}),
	})
}

/**
 * Creates a backward training seam that runs `KernelBackward` inside a dedicated Node worker
 * thread over shared WebAssembly memory, resolving once the worker reports ready.
 *
 * @param input - Shared-memory context, base weights, optional base digest, kernel host options,
 * module address, and timeout
 * @param signal - Cancels the worker start; it then rejects with the `ABORT` code
 * @returns The off-thread backward engine
 *
 * @example
 * ```ts
 * const backward = await createThreadBackward({ context, weights, host: { size: 4 } })
 * await backward.destroy()
 * ```
 */
export async function createThreadBackward(
	input: ThreadBackwardInput,
	signal?: AbortSignal,
): Promise<BackwardInterface> {
	const resolved = resolveOptions(
		input,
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
			base: optionalOption(isString),
			host: defaultOption((value): value is ThreadHostOptions => isRecord(value), {}),
			address: optionalOption(
				(value): value is string | URL => isString(value) || value instanceof URL,
			),
			timeout: optionalOption(isNumber),
		} satisfies OptionFieldsFor<ThreadBackwardInput>,
		{
			door: 'createThreadBackward',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createThreadBackward')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			compute: (candidate) => ({
				timeout: resolveThreadTimeout(candidate.timeout),
			}),
		},
	)
	const { context, weights, base, host, timeout } = resolved
	const address = resolved.address ?? import.meta.url
	if (!(context.memory.buffer instanceof SharedArrayBuffer)) {
		throw new InferError(
			'A thread backward runs over a shared memory, and the context memory is not shared.',
			{ code: 'ARGUMENT' },
		)
	}
	const deadline = createThreadDeadline(timeout, signal)
	const stop = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
	const worker = new Worker(BACKWARD_BOOTSTRAP, {
		eval: true,
		workerData: { address: String(address) },
	})
	const setup: BackwardSetup = {
		context,
		weights,
		host,
		stop,
		...pickDefined({ base }),
	}
	worker.postMessage(setup)
	await raceThreadStart(
		async (scope) => {
			const [reply]: readonly unknown[] = await Promise.race([
				once(worker, 'message', { signal: scope }),
				once(worker, 'exit', { signal: scope }).then((codes: readonly unknown[]) => {
					throw new InferError(
						`The backward worker exited with code ${String(codes[0])} before it reported ready.`,
						{ code: 'THREAD', context: { exit: codes[0] } },
					)
				}),
			])
			checkThreadReply(reply, 0)
		},
		() => worker.terminate(),
		deadline,
		signal,
	)
	return new ThreadBackward(worker, { stop, timeout })
}

/**
 * Creates the worker side of a thread backward over the worker's parent port.
 *
 * @param port - The worker's parent port
 * @returns The backward worker instance
 *
 * @example
 * ```ts
 * import { parentPort } from 'node:worker_threads'
 *
 * if (parentPort !== null) createBackwardWorker(parentPort)
 * ```
 */
export function createBackwardWorker(port: MessagePort): BackwardWorkerInterface {
	return new BackwardWorker(port)
}
