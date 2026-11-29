import type { open } from 'node:fs/promises'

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
