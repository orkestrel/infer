import type { ByteSourceInterface } from '@src/core'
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
