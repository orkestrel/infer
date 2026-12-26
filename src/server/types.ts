import type {
	AdapterOptions,
	BackwardInterface,
	ByteSourceInterface,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	ForwardFault,
	ForwardOptions,
	OptimizerStep,
	ParameterReading,
	ParameterState,
	SectionOptions,
	StepReading,
	ThreadHostOptions,
	TokenSpan,
	TrainPlan,
	WeightLayout,
} from '@src/core'
import type { open } from 'node:fs/promises'

/**
 * Configures a request handler that serves one model file by byte range.
 *
 * @remarks
 * The handler reads the `Range` header through `@orkestrel/server`'s `parseRange` against
 * `source.size`. It answers `206` with exactly the requested bytes and their `Content-Range`, `416`
 * with `Content-Range: bytes *` and the size when no requested byte lies in the file, and `200` with
 * the whole file when the request names no range, or one `parseRange` ignores. Each answer carries
 * `Accept-Ranges: bytes` and its `Content-Length`. `source` is the file's byte source, such as a
 * file source. `headers` are added to every answer, such as `Cross-Origin-Resource-Policy` for a
 * cross-origin isolated page, and a `Content-Type` among them replaces the default
 * `application/octet-stream`. `piece` is the most bytes one source read takes while an answer
 * streams, an integer from 1 to `PIECE_LIMIT`, and the most of the file an answer holds at a time.
 * Pass a larger piece where each source read costs a round trip of its own, as it does for a
 * handler that relays an `HTTPSource`, whose every read is one request upstream. Default:
 * `RANGE_PIECE`.
 *
 * @example
 * ```ts
 * const options: RangeHandlerOptions = { source, headers: { 'cross-origin-resource-policy': 'cross-origin' } }
 * ```
 */
export interface RangeHandlerOptions {
	/** Holds the byte source of the file the handler serves. */
	readonly source: ByteSourceInterface
	/** Holds the headers each answer adds. */
	readonly headers?: Readonly<Record<string, string>>
	/** Holds the most bytes one source read takes. */
	readonly piece?: number
}

/**
 * Configures a byte source over a local file: the file's length, the most bytes one host read
 * takes, and the function that opens the file.
 *
 * @remarks
 * `size` is the file's length in bytes, a non-negative integer. `createFileSource` reads it from the
 * file system. `piece` is the most bytes one host read takes, an integer from 1 to `PIECE_LIMIT`;
 * a longer read takes one host read per piece, in order. Default: `PIECE_LIMIT`. `open` replaces
 * `open` from `node:fs/promises`, the function each read opens the file through. Default: that
 * function.
 *
 * @example
 * ```ts
 * const options: FileSourceOptions = { size: 269_060_552 }
 * ```
 */
export interface FileSourceOptions {
	/** Holds the file's length in bytes. */
	readonly size: number
	/** Holds the most bytes one host read takes. */
	readonly piece?: number
	/** Holds the function each read opens the file through. */
	readonly open?: typeof open
}

/**
 * Carries what `createFileSource` reads a local file's size with: the read's signal.
 *
 * @remarks
 * `signal` cancels the read of the file's size.
 *
 * @example
 * ```ts
 * const input: FileSourceInput = { signal: AbortSignal.timeout(1_000) }
 * ```
 */
export interface FileSourceInput {
	/** Cancels the read of the file's size. */
	readonly signal?: AbortSignal
}

/**
 * Configures a thread forward's creation: the context and weights it runs over, the kernel host its
 * worker starts, the module its worker loads, and its bound.
 *
 * @remarks
 * `context` and `weights` are as `ForwardOptions` holds them, over a shared or an unshared memory.
 * A shared memory, as `createBackbone` makes it over a thread executor, passes to the forward
 * worker by reference. An unshared memory's weight bytes are sliced a single time and transferred,
 * and the worker allocates its own memory. `host` holds the options of the `NodeThreadHost` the
 * forward worker starts for its own kernels: `size` its kernel workers and `timeout` their start
 * bound. Default: `{}`, one fewer kernel worker than the host's logical processors. `address` is
 * the module the forward worker imports, which must export `createForwardWorker`. Default: the
 * built `@orkestrel/infer/server` entry the factory runs from; a consumer that bundles infer again,
 * or runs it from its TypeScript source, passes the address of a module that exports it. `timeout`
 * bounds, in milliseconds, the forward worker's start and its destroy, a positive integer up to
 * `MAX_TIMEOUT_MS`. Default: `THREAD_TIMEOUT`. It holds no `pager`, because an expert pager runs on
 * the calling thread and the worker's forward never calls one, so `createThreadForward` refuses a
 * `pager` key with the `ARGUMENT` code as an unknown option.
 *
 * @example
 * ```ts
 * const input: ThreadForwardInput = { context, weights, host: { size: 8 } }
 * ```
 */
export interface ThreadForwardInput extends Omit<ForwardOptions, 'pager'> {
	/** Holds the options of the kernel host the forward worker starts. */
	readonly host?: ThreadHostOptions
	/** Holds the address of the module the forward worker imports. */
	readonly address?: string | URL
	/** Holds the bound of the forward worker's start and destroy, in milliseconds. */
	readonly timeout?: number
}

/**
 * Configures a thread backward's creation: the shared-memory context and base weights, optional
 * base digest, kernel host options, worker module address, and start/destroy timeout.
 *
 * @example
 * ```ts
 * const input: ThreadBackwardInput = { context, weights, host: { size: 4 } }
 * ```
 */
export interface ThreadBackwardInput {
	/** Holds the context whose shared memory the backward worker's kernels run over. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in that memory. */
	readonly weights: WeightLayout
	/** Holds the optional 64-character lowercase SHA-256 digest of the bound base file. */
	readonly base?: Digest
	/** Holds the options of the kernel host the backward worker starts. */
	readonly host?: ThreadHostOptions
	/** Holds the address of the module the backward worker imports. */
	readonly address?: string | URL
	/** Holds the bound of the backward worker's start and destroy, in milliseconds. */
	readonly timeout?: number
}

/**
 * Configures a thread backward over a started backward worker: its shared stop slot and destroy
 * timeout bound.
 *
 * @example
 * ```ts
 * const options: ThreadBackwardOptions = { stop: new SharedArrayBuffer(4), timeout: 10_000 }
 * ```
 */
export interface ThreadBackwardOptions {
	/** Holds the shared stop slot the worker reads. */
	readonly stop: SharedArrayBuffer
	/** Holds the bound of the worker's destroy, in milliseconds. */
	readonly timeout?: number
}

/**
 * Carries the first message a thread backward posts its worker: the shared-memory context, base
 * weight layout, optional base digest, kernel host options, and shared stop slot.
 *
 * @example
 * ```ts
 * const setup: BackwardSetup = { context, weights, host: { size: 4 }, stop: new SharedArrayBuffer(4) }
 * ```
 */
export interface BackwardSetup {
	/** Holds the context whose shared memory the worker's kernels run over. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in that memory. */
	readonly weights: WeightLayout
	/** Holds the optional 64-character lowercase SHA-256 digest of the bound base file. */
	readonly base?: Digest
	/** Holds the options of the kernel host the worker starts. */
	readonly host: ThreadHostOptions
	/** Holds the shared stop slot the worker reads. */
	readonly stop: SharedArrayBuffer
}

/**
 * Maps each command a thread backward sends its worker to the input its request carries.
 *
 * @example
 * ```ts
 * const input: BackwardInputMap['zero'] = {}
 * ```
 */
export interface BackwardInputMap {
	/** Holds a `configure` request's training plan. */
	readonly configure: { readonly plan: TrainPlan }
	/** Holds a `zero` request's empty input. */
	readonly zero: Readonly<Record<string, never>>
	/** Holds an `accumulate` request's token span. */
	readonly accumulate: { readonly example: TokenSpan }
	/** Holds a `batch` request's ordered token spans. */
	readonly batch: { readonly examples: readonly TokenSpan[] }
	/** Holds a `step` request's optimizer update. */
	readonly step: { readonly update: OptimizerStep }
	/** Holds a `measure` request's optimizer update. */
	readonly measure: { readonly update: OptimizerStep }
	/** Holds a `snapshot` request's empty input. */
	readonly snapshot: Readonly<Record<string, never>>
	/** Holds a `restore` request's checkpoint states. */
	readonly restore: { readonly states: readonly ParameterState[] }
	/** Holds an `export` request's empty input. */
	readonly export: Readonly<Record<string, never>>
	/** Holds an `abort` request naming the in-flight request id to cancel. */
	readonly abort: { readonly target: number }
	/** Holds a `destroy` request's empty input. */
	readonly destroy: Readonly<Record<string, never>>
}

/**
 * Names a command a thread backward sends its worker.
 *
 * @example
 * ```ts
 * const command: BackwardCommand = 'accumulate'
 * ```
 */
export type BackwardCommand = keyof BackwardInputMap

/**
 * Carries one request a thread backward posts its worker: its id, its command, and its input.
 *
 * @example
 * ```ts
 * const request: BackwardRequest = { id: 1, command: 'zero', input: {} }
 * ```
 */
export type BackwardRequest = {
	readonly [C in BackwardCommand]: {
		readonly id: number
		readonly command: C
		readonly input: BackwardInputMap[C]
	}
}[BackwardCommand]

/**
 * Names the result of any command a backward worker answers with a value.
 *
 * @example
 * ```ts
 * const value: BackwardValue = { loss: 1.2, count: 4 }
 * ```
 */
export type BackwardValue =
	| StepReading
	| readonly StepReading[]
	| number
	| readonly ParameterReading[]
	| readonly ParameterState[]
	| AdapterOptions
	| SectionOptions

/**
 * Carries a backward worker's value answer to a request.
 *
 * @example
 * ```ts
 * const reply: BackwardValueReply = { id: 1, outcome: 'value', value: 0.5 }
 * ```
 */
export interface BackwardValueReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'value'
	/** Holds the command's result, where it returns one. */
	readonly value?: BackwardValue
}

/**
 * Carries a backward worker's fault answer to a request that failed.
 *
 * @example
 * ```ts
 * const reply: BackwardFaultReply = { id: 1, outcome: 'fault', fault: { code: 'ABORT', message: 'aborted' } }
 * ```
 */
export interface BackwardFaultReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'fault'
	/** Holds the failure. */
	readonly fault: ForwardFault
}

/**
 * Carries one reply a backward worker posts: a request's value or its fault.
 *
 * @example
 * ```ts
 * const reply: BackwardReply = { id: 1, outcome: 'value' }
 * ```
 */
export type BackwardReply = BackwardValueReply | BackwardFaultReply

/**
 * Carries one request a thread backward has in flight: the resolvers of its settling reply.
 *
 * @example
 * ```ts
 * const call: BackwardCall = { reply: Promise.withResolvers() }
 * ```
 */
export interface BackwardCall {
	/** Holds the resolvers of the request's value or fault reply. */
	readonly reply: PromiseWithResolvers<BackwardReply>
}

/**
 * Carries what a backward worker runs once its setup has started: the `KernelBackward` instance,
 * its started executor, and the shared stop slot.
 *
 * @example
 * ```ts
 * const started: WorkerBackward = { backward, executor, stop }
 * ```
 */
export interface WorkerBackward {
	/** Holds the CPU backward engine the worker runs each command on. */
	readonly backward: BackwardInterface
	/** Holds the started executor its kernels run on, which the worker destroys. */
	readonly executor: ExecutorInterface
	/** Holds the shared stop slot each worker request checks. */
	readonly stop: Int32Array<SharedArrayBuffer>
}

/**
 * Serves a thread backward's requests inside its Node worker thread over shared WebAssembly
 * memory, running a `KernelBackward` and a `ThreadExecutor` of its own.
 *
 * @example
 * ```ts
 * import { parentPort } from 'node:worker_threads'
 *
 * const worker: BackwardWorkerInterface | undefined =
 * 	parentPort === null ? undefined : createBackwardWorker(parentPort)
 * await worker?.destroy()
 * ```
 */
export interface BackwardWorkerInterface {
	/**
	 * Stops any in-flight backward work, destroys the backward engine and its executor, stops
	 * listening, and closes the port; a second call does nothing.
	 *
	 * @example
	 * ```ts
	 * const worker = createBackwardWorker(port)
	 * await worker.destroy()
	 * ```
	 */
	destroy(): Promise<void>
}
