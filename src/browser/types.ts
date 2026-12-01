import type { DeviceLimits, ForwardOptions } from '@src/core'

/**
 * Configures the graphics half of the forward seam: the context and weights it runs over, the
 * WebGPU adapter request and the device limits it asks for, and how many rows each pass runs.
 *
 * @remarks
 * `context`, `weights`, and optional LoRA `adapter` are as `ForwardOptions` holds them; the
 * graphics half uploads the weights' bytes from the context's memory to the device. `request` is
 * the request passed to `navigator.gpu.requestAdapter`, such as
 * `{ powerPreference: 'high-performance' }`; which WebGPU adapter it returns can also depend on how
 * the browser was launched. Default: `{}`. `limits` holds the device limits the graphics half
 * requests by their `DeviceLimits` names, each at most the adapter's value of it, whichever adapter
 * the request returns. Default: the adapter's value of each member. `createGraphicsForward` reads
 * `request` and `limits`.
 *
 * `chunk` is the most rows one pass of a `predict` runs, reached by a pass from row 0, and the most
 * row-blocks one submission of a `predict` holds, a positive integer. `taper` is the row at which a
 * pass runs half of `chunk`, a positive integer. A `predict` runs its rows in passes, each through
 * every block before the next starts; a pass from row `start` runs
 * `max(1, round(chunk × taper / (taper + start)))` rows, as `computeRowPasses` splits them, so
 * passes shorten as the cache grows. A pass of `count` rows submits `max(1, floor(chunk / count))`
 * blocks at a time, as `computePassSubmissions` groups them. An `embed` runs its rows in one pass
 * under the same grouping, so an `embed` of more than `chunk` rows submits one block at a time and
 * each of its submissions holds more than `chunk` row-blocks. Default: `FORWARD_CHUNK` and
 * `FORWARD_TAPER`. Thrown with the `ARGUMENT` code at construction for a `chunk` or a `taper` that
 * is no positive integer.
 *
 * @example
 * ```ts
 * const options: GraphicsForwardOptions = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface GraphicsForwardOptions extends ForwardOptions {
	/** Holds the WebGPU adapter request passed to `navigator.gpu.requestAdapter`. */
	readonly request?: GPURequestAdapterOptions
	/** Holds the device limits the graphics half requests. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds the most rows one pass of a `predict` runs and the most row-blocks one of its submissions holds. */
	readonly chunk?: number
	/** Holds the row at which a pass runs half of `chunk` rows. */
	readonly taper?: number
}

/**
 * Configures a byte source that keeps a model file in the page's IndexedDB and reads it from there
 * after the first load.
 *
 * @remarks
 * The cached source reads through an upstream byte source, such as an HTTP source, on a miss, and
 * stores the file's bytes under `key` through `@orkestrel/indexeddb`. `key` names the file's entry,
 * such as its URL. `name` is the database's name, passed to `createIndexedDBDatabase`. Default:
 * `'learn'`. `piece` is the most bytes one stored record holds and one upstream read asks for, an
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
