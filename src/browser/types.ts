/**
 * Configures a byte source that reads a model file through HTTP range requests.
 *
 * @remarks
 * `size` is the file's length in bytes, a non-negative integer; `createHTTPSource` takes these
 * options without it and reads the length from the server. `headers` are sent with every request,
 * such as an `authorization` header for a private host. `fetch` replaces the global `fetch`. Default:
 * `globalThis.fetch`. `signal` cancels the request that reads the file's size at creation.
 *
 * @example
 * ```ts
 * const options: HTTPSourceOptions = { size: 269_060_552, headers: { authorization: `Bearer ${token}` } }
 * ```
 */
export interface HTTPSourceOptions {
	/** Holds the file's length in bytes. */
	readonly size: number
	/** Holds the headers each request sends. */
	readonly headers?: Readonly<Record<string, string>>
	/** Holds the function each request is sent through. */
	readonly fetch?: typeof fetch
	/** Cancels the request that reads the file's size. */
	readonly signal?: AbortSignal
}
