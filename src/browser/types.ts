import type { ForwardRuntime, GraphicsForwardInput, ThreadHostOptions } from '@src/core'

/**
 * Configures a forward that runs in a dedicated Module Worker, off the main thread, behind a port
 * forward: the context and weights, the rung, the thread host, the worker's module, and its bound.
 *
 * @remarks
 * The worker runs one rung of a three-tier ladder. The graphics rung runs `GraphicsForward` where
 * the device chooser admits an adapter. Without one, the threaded kernel rung runs `KernelForward`
 * over a thread executor whose `WebThreadHost` starts nested workers where `crossOriginIsolated` is
 * `true`, and the serial kernel rung runs it over a serial executor and unshared memory otherwise.
 * `runtime` forces a rung; absent, the worker derives it from the host. `host` sizes the thread
 * host of the threaded kernel rung. `address` is the module the worker imports, which must export
 * `createForwardWorker`. Default: `import.meta.url`. `adapters` (inherited from
 * `GraphicsForwardInput`) bounds pooled adapter entries kept resident on both sides of the port
 * (Default: 1). `bindings` bounds worker-side batch page and delta cache slots retained across
 * adapter swaps (Default: 1). `timeout` bounds the worker's start and its destroy, in milliseconds.
 * Default: `THREAD_TIMEOUT`. It holds no `pager`, because an expert pager runs on the calling
 * thread and the worker's forward never calls one, and no `progress`, because a port carries no
 * function, so `createWorkerForward` refuses either key with the `ARGUMENT` code as an unknown
 * option.
 *
 * @example
 * ```ts
 * const options: WorkerForwardOptions = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface WorkerForwardOptions extends Omit<
	GraphicsForwardInput,
	'device' | 'pager' | 'progress'
> {
	/** Holds the rung the worker runs; absent, the worker derives it from the host. */
	readonly runtime?: ForwardRuntime
	/** Holds the options of the thread host the threaded kernel rung starts. */
	readonly host?: ThreadHostOptions
	/** Holds the address of the module the worker imports. Default: `import.meta.url`. */
	readonly address?: string | URL
	/** Holds the maximum binding cache slots retained across adapter swaps on the worker. Default: 1. */
	readonly bindings?: number
	/** Holds the worker startup and destroy timeout in milliseconds. Default: `THREAD_TIMEOUT`. */
	readonly timeout?: number
}

/**
 * Configures a byte source that keeps a model file in the page's IndexedDB and reads it from there
 * after the first load.
 *
 * @remarks
 * The cached source reads through an upstream byte source, such as an HTTP source, on a miss, and
 * stores the file's bytes under `key` through `@orkestrel/indexeddb`. `key` names the file's entry,
 * such as its URL. `name` is the database's name, passed to `createIndexedDBDatabase`. Default:
 * `'infer'`. `piece` is the most bytes one stored record holds and one upstream read asks for, an
 * integer from 1 to `PIECE_LIMIT`. Default: `CACHE_PIECE`. An entry is readable only once every
 * piece of it is stored, so a store aborted partway leaves no entry a later load reads, and an
 * entry whose bytes no longer match its digest is refused with the `SOURCE` code.
 *
 * @example
 * ```ts
 * const options: CachedSourceOptions = { key: 'https://example.com/qwen3.5-0.8b-q8_0.gguf' }
 * ```
 */
export interface CachedSourceOptions {
	/** Holds the name the file's entry is stored under. */
	readonly key: string
	/** Holds the name of the database the entries are stored in. */
	readonly name?: string
	/** Holds the most bytes one stored record holds. */
	readonly piece?: number
}
