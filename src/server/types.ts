import type {
	AdapterOptions,
	ByteSourceInterface,
	CacheState,
	Digest,
	EmbedCommand,
	ExecutorContext,
	ExecutorInterface,
	ForwardInterface,
	ForwardOptions,
	LearnErrorCode,
	LearnErrorContext,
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
	SectionOptions,
	ShiftCommand,
	ThreadHostOptions,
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
 * streams, an integer from 1 to `PIECE_LIMIT`. Default: `PIECE_LIMIT`.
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
 * `context` and `weights` are as `ForwardOptions` holds them, and the context's memory must be
 * shared, as `createBackbone` makes it over a thread executor. `host` holds the options of the
 * `NodeThreadHost` the forward worker starts for its own kernels: `size` its kernel workers and
 * `timeout` their start bound. Default: `{}`, one fewer kernel worker than the host's logical
 * processors. `address` is the module the forward worker imports, which must export
 * `createForwardWorker`. Default: the built `@orkestrel/learn/server` entry the factory runs from;
 * a consumer that bundles learn again, or runs it from its TypeScript source, passes the address of
 * a module that exports it. `timeout` bounds, in milliseconds, the forward worker's start and its
 * destroy, a positive integer up to `MAX_TIMEOUT_MS`. Default: `THREAD_TIMEOUT`.
 *
 * @example
 * ```ts
 * const input: ThreadForwardInput = { context, weights, host: { size: 8 } }
 * ```
 */
export interface ThreadForwardInput extends ForwardOptions {
	/** Holds the options of the kernel host the forward worker starts. */
	readonly host?: ThreadHostOptions
	/** Holds the address of the module the forward worker imports. */
	readonly address?: string | URL
	/** Holds the bound of the forward worker's start and destroy, in milliseconds. */
	readonly timeout?: number
}

/**
 * Configures a thread forward over a started forward worker: the shared stop slot the worker reads,
 * and the bound of its destroy.
 *
 * @remarks
 * `stop` is the one-slot buffer the setup carried to the worker, `Int32Array.BYTES_PER_ELEMENT`
 * bytes; the forward stores a request's id there when that request's `check` throws. `timeout` is
 * the longest wait, in milliseconds, for the worker's reply to a destroy before the forward
 * terminates it, a positive integer up to `MAX_TIMEOUT_MS`. Default: `THREAD_TIMEOUT`.
 *
 * @example
 * ```ts
 * const options: ThreadForwardOptions = { stop: new SharedArrayBuffer(4), timeout: 10_000 }
 * ```
 */
export interface ThreadForwardOptions {
	/** Holds the shared stop slot the worker reads. */
	readonly stop: SharedArrayBuffer
	/** Holds the bound of the worker's destroy, in milliseconds. */
	readonly timeout?: number
	/** Holds the digest of the initial adapter already loaded in the worker, when setup carried one. */
	readonly adapter?: Digest
	/** Holds the digest of the initial section patch already loaded in the worker, when setup carried one. */
	readonly patch?: Digest
}

/**
 * Carries the first message a thread forward posts its worker: the context and weights, the kernel
 * host's options, the shared stop slot, and an optional initial LoRA adapter descriptor.
 *
 * @remarks
 * `context` carries the backbone's shared memory and compiled module, so the worker's kernels read
 * and write the bytes the calling thread's backbone holds; `weights` locates the base's weights in
 * it. `host` configures the `NodeThreadHost` the worker starts, `stop` is the slot the worker's
 * `check` reads, and `adapter` holds an optional plain `AdapterOptions` descriptor loaded at start.
 *
 * @example
 * ```ts
 * const setup: ForwardSetup = { context, weights, host: { size: 8 }, stop: new SharedArrayBuffer(4) }
 * ```
 */
export interface ForwardSetup {
	/** Holds the context whose shared memory the worker's kernels run over. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in that memory. */
	readonly weights: WeightLayout
	/** Holds the options of the kernel host the worker starts. */
	readonly host: ThreadHostOptions
	/** Holds the shared stop slot the worker's `check` reads. */
	readonly stop: SharedArrayBuffer
	/** Holds the optional initial LoRA adapter descriptor loaded when the worker starts. */
	readonly adapter?: AdapterOptions
	/** Holds the optional initial section patch descriptor loaded when the worker starts. */
	readonly patch?: SectionOptions
}

/**
 * Carries a `section` request's input across the worker boundary: an empty record to clear the
 * active patch, or `{ patch }` carrying a full `SectionOptions` descriptor.
 *
 * @example
 * ```ts
 * const clear: ForwardSectionInput = {}
 * ```
 */
export type ForwardSectionInput =
	| Readonly<Record<string, never>>
	| { readonly patch: SectionOptions }

/**
 * Carries an `adapt` request's input across the worker boundary: an empty record to clear the
 * active adapter, a `{ digest, scale }` rescale transferring zero weight bytes when the worker
 * already holds that adapter, or `{ adapter, scale? }` carrying a full `AdapterOptions` descriptor.
 *
 * @example
 * ```ts
 * const rescale: ForwardAdaptInput = { digest: 'a'.repeat(64), scale: 0.5 }
 * ```
 */
export type ForwardAdaptInput =
	| Readonly<Record<string, never>>
	| { readonly digest: Digest; readonly scale: number }
	| { readonly adapter: AdapterOptions; readonly scale?: number }

/**
 * Maps each command a thread forward sends its worker to the input its request carries: the seam
 * command with its `check` left out.
 *
 * @remarks
 * A `check` is a function, which cannot cross a thread, so the calling thread keeps it and runs it
 * on each `block` reply. `adapt` carries a `ForwardAdaptInput`, and `destroy` carries an empty
 * input.
 *
 * @example
 * ```ts
 * const input: ForwardInputMap['predict'] = { sequence: [263, 0, 5], past: 0 }
 * ```
 */
export interface ForwardInputMap {
	/** Holds an `embed` request's tokens and depth. */
	readonly embed: Omit<EmbedCommand, 'check'>
	/** Holds a `predict` request's sequence and cached rows. */
	readonly predict: Omit<PredictCommand, 'check'>
	/** Holds a `verify` request's sequence, cached rows, and checked rows. */
	readonly verify: Omit<RoundCommand, 'check'>
	/** Holds a `prefill` request's sequence and cached rows. */
	readonly prefill: Omit<PredictCommand, 'check'>
	/** Holds a `restore` request's delta state and kept rows. */
	readonly restore: RestoreCommand
	/** Holds a `save` request's rows. */
	readonly save: SaveCommand
	/** Holds a `load` request's copy. */
	readonly load: LoadCommand
	/** Holds a `shift` request's kept, discarded, and cached rows. */
	readonly shift: ShiftCommand
	/** Holds an `adapt` request's clear, lightweight rescale, or full adapter descriptor. */
	readonly adapt: ForwardAdaptInput
	/** Holds a `section` request's clear or full section patch descriptor. */
	readonly section: ForwardSectionInput
	/** Holds a `score` request's sequence and prompt boundary. */
	readonly score: Omit<ScoreCommand, 'check'>
	/** Holds a `prefixes` request's token ids and layer depth. */
	readonly prefixes: Omit<PrefixesCommand, 'check'>
	/** Holds a `destroy` request's empty input. */
	readonly destroy: Readonly<Record<string, never>>
}

/**
 * Names a command a thread forward sends its worker: a seam operation, or `destroy`.
 *
 * @example
 * ```ts
 * const command: ForwardCommand = 'verify'
 * ```
 */
export type ForwardCommand = keyof ForwardInputMap

/**
 * Carries one request a thread forward posts its worker: its id, its command, and that command's
 * input.
 *
 * @remarks
 * `id` is a positive integer, one more than the forward's last request's, and every reply to the
 * request carries it.
 *
 * @example
 * ```ts
 * const request: ForwardRequest = { id: 3, command: 'save', input: { rows: 12 } }
 * ```
 */
export type ForwardRequest = {
	readonly [C in ForwardCommand]: {
		readonly id: number
		readonly command: C
		readonly input: ForwardInputMap[C]
	}
}[ForwardCommand]

/**
 * Carries a failure a forward worker reports in place of a value: a learn error's code, message, and
 * context.
 *
 * @remarks
 * The calling thread rebuilds it as a `LearnError` with the same code, message, and context. A
 * thrown value that is no learn error crosses with the `THREAD` code and its message.
 *
 * @example
 * ```ts
 * const fault: ForwardFault = { code: 'DESTROYED', message: 'The forward has been destroyed.' }
 * ```
 */
export interface ForwardFault {
	/** Holds the failure's code. */
	readonly code: LearnErrorCode
	/** Holds the failure's message. */
	readonly message: string
	/** Holds the failure's structured context, where it carried one. */
	readonly context?: LearnErrorContext
}

/**
 * Carries a forward worker's answer to a request: the command's value.
 *
 * @remarks
 * `value` is absent for `restore`, `load`, `shift`, `adapt`, and `destroy`, and is the seam
 * command's result for the others, its arrays transferred rather than copied; the calling thread
 * narrows it again by the command the request named.
 *
 * @example
 * ```ts
 * const reply: ForwardValueReply = { id: 3, outcome: 'value', value: logits }
 * ```
 */
export interface ForwardValueReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'value'
	/** Holds the command's result, where it returns one. */
	readonly value?: ForwardValue
}

/**
 * Carries a forward worker's answer to a request that failed: the failure.
 *
 * @example
 * ```ts
 * const reply: ForwardFaultReply = { id: 3, outcome: 'fault', fault: { code: 'ARGUMENT', message } }
 * ```
 */
export interface ForwardFaultReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'fault'
	/** Holds the failure. */
	readonly fault: ForwardFault
}

/**
 * Carries a forward worker's report that a request's forward reached a block after its first: the
 * calling thread runs the request's `check` on it.
 *
 * @remarks
 * The worker posts one before each block after the first, where the CPU half yields, and settles
 * nothing with it: the request's value or fault reply follows.
 *
 * @example
 * ```ts
 * const reply: ForwardBlockReply = { id: 3, outcome: 'block' }
 * ```
 */
export interface ForwardBlockReply {
	/** Holds the id of the request whose forward reached the block. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'block'
}

/**
 * Carries one reply a forward worker posts: a request's value, its fault, or a block its forward
 * reached.
 *
 * @example
 * ```ts
 * const reply: ForwardReply = { id: 3, outcome: 'block' }
 * ```
 */
export type ForwardReply = ForwardValueReply | ForwardFaultReply | ForwardBlockReply

/**
 * Names the result of any command a forward worker answers with a value.
 *
 * @example
 * ```ts
 * const value: ForwardValue = await forward.save({ rows: 12 })
 * ```
 */
export type ForwardValue =
	| Float32Array<ArrayBuffer>
	| RoundResult
	| PrefillResult
	| CacheState
	| ScoreResult

/**
 * Carries one request a thread forward has in flight: its stop check, the controller that records
 * the check's first throw, and the resolvers of its settling reply.
 *
 * @remarks
 * The forward keeps one per request in a registry keyed by the request's id, from the request's post
 * until its value or fault reply arrives, or until the worker fails or the forward is destroyed.
 * `stop` aborts with the error `check` threw on a `block` reply, and the request then rejects with
 * that error once its settling reply arrives.
 *
 * @example
 * ```ts
 * const call: ForwardCall = { check, stop: new AbortController(), reply: Promise.withResolvers() }
 * ```
 */
export interface ForwardCall {
	/** Throws when the request's forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
	/** Records the first error `check` threw on a block reply. */
	readonly stop: AbortController
	/** Holds the resolvers of the request's value or fault reply. */
	readonly reply: PromiseWithResolvers<ForwardValueReply | ForwardFaultReply>
}

/**
 * Carries what a forward worker runs once its setup has started: the CPU half of the forward seam,
 * its started executor, and the shared stop slot.
 *
 * @example
 * ```ts
 * const started: WorkerForward = { forward: new KernelForward({ context, weights, executor }), executor, stop }
 * ```
 */
export interface WorkerForward {
	/** Holds the CPU half the worker runs each command on. */
	readonly forward: Required<ForwardInterface>
	/** Holds the started executor its kernels run on, which the worker destroys. */
	readonly executor: ExecutorInterface
	/** Holds the shared stop slot each forward's check reads. */
	readonly stop: Int32Array<SharedArrayBuffer>
}
