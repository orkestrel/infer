import type { ByteSourceInterface } from '@src/core'
import type { FileSourceOptions } from '../types.js'
import { buildSourceError, checkRead, checkSignal, LearnError, renderQuoted } from '@src/core'
import { open } from 'node:fs/promises'

/**
 * Reads a model file from the local file system through `node:fs`.
 *
 * @remarks
 * Each read opens the file, reads its range, and closes it, so the source holds no handle and needs
 * no teardown. `size` is the length the file had when the source was created; a read the file no
 * longer holds rejects with the `SOURCE` code, as does a host failure, which the error carries as its
 * cause. A read past `size` rejects with the `SOURCE` code, a negative or fractional range with the
 * `ARGUMENT` code, and an aborted signal with the `ABORT` code. Create one through
 * `createFileSource`, which reads the size.
 *
 * @example
 * ```ts
 * const source = new FileSource('model.gguf', { size: 269_060_552 })
 * const magic = await source.read(0, 4)
 * ```
 */
export class FileSource implements ByteSourceInterface {
	readonly #path: string | URL
	readonly #size: number

	/**
	 * Creates a source over a file of a known length.
	 *
	 * @param path - The file's path or `file:` URL
	 * @param options - The file's length in bytes
	 */
	constructor(path: string | URL, options: FileSourceOptions) {
		const { size } = options
		if (!Number.isSafeInteger(size) || size < 0) {
			throw new LearnError(
				`A file source takes a non-negative integer size; it received ${String(size)}.`,
				{ code: 'ARGUMENT', context: { size } },
			)
		}
		this.#path = path
		this.#size = size
	}

	get size(): number {
		return this.#size
	}

	/**
	 * Reads `length` bytes starting at `offset`.
	 *
	 * @param offset - The first byte to read
	 * @param length - The number of bytes to read
	 * @param signal - Cancels the read; it then rejects with the `ABORT` code
	 * @returns A fresh array of exactly `length` bytes
	 */
	async read(
		offset: number,
		length: number,
		signal?: AbortSignal,
	): Promise<Uint8Array<ArrayBuffer>> {
		checkRead(offset, length, this.#size)
		checkSignal(signal, 'The read')
		const bytes = new Uint8Array(length)
		if (length === 0) return bytes
		const handle = await open(this.#path, 'r').catch((error: unknown) => {
			throw buildSourceError(
				error,
				`The file ${renderQuoted(String(this.#path))} cannot be opened.`,
				signal,
			)
		})
		try {
			const { bytesRead } = await handle.read(bytes, 0, length, offset)
			if (bytesRead !== length) {
				throw new LearnError(
					`The file ${renderQuoted(String(this.#path))} returned ${bytesRead} of the ${length} bytes at ${offset}; it is shorter than its ${this.#size}-byte size.`,
					{ code: 'SOURCE', context: { offset, length, read: bytesRead } },
				)
			}
		} catch (error) {
			throw buildSourceError(
				error,
				`The file ${renderQuoted(String(this.#path))} cannot be read.`,
				signal,
			)
		} finally {
			await handle.close()
		}
		checkSignal(signal, 'The read')
		return bytes
	}
}
