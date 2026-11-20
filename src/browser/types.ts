/**
 * Configures a byte source that reads a model file through HTTP range requests.
 *
 * @remarks
 * `size` is the file's length in bytes, a non-negative integer; `createHTTPSource` reads it from the
 * server. `headers` are sent with every request, such as an `authorization` header for a private
 * host. `fetch` replaces the global `fetch`. Default: `globalThis.fetch`.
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
}

/**
 * Carries what `createHTTPSource` reads a file's size with: the request headers, the `fetch`
 * function, and the request's signal.
 *
 * @remarks
 * `headers` and `fetch` serve the one-byte range request that reads the file's size, and the source
 * keeps both for every later read, as `HTTPSourceOptions` states. `signal` cancels that first request
 * alone.
 *
 * @example
 * ```ts
 * const input: HTTPSourceInput = { headers: { authorization: `Bearer ${token}` }, signal }
 * ```
 */
export interface HTTPSourceInput {
	/** Holds the headers each request sends. */
	readonly headers?: Readonly<Record<string, string>>
	/** Holds the function each request is sent through. */
	readonly fetch?: typeof fetch
	/** Cancels the request that reads the file's size. */
	readonly signal?: AbortSignal
}
