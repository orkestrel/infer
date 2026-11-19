import type { ByteSourceInterface } from '../types.js'
import { checkRead, checkSignal } from '../helpers.js'

/**
 * Reads a model file held in memory, on any host.
 *
 * @remarks
 * The source reads the caller's array in place and copies only what each read returns, so a
 * 269 MB base is held once. The caller keeps the array unchanged while the source is in use. A read
 * past `size` rejects with the `SOURCE` code, a negative or fractional range with the `ARGUMENT`
 * code, and an aborted signal with the `ABORT` code.
 *
 * @example
 * ```ts
 * const source = new MemorySource(bytes)
 * const header = await readGGUF(source)
 * ```
 */
export class MemorySource implements ByteSourceInterface {
	readonly #bytes: Uint8Array

	/**
	 * Creates a source over a file's bytes.
	 *
	 * @param bytes - The whole file
	 */
	constructor(bytes: Uint8Array) {
		this.#bytes = bytes
	}

	get size(): number {
		return this.#bytes.length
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
		checkRead(offset, length, this.#bytes.length)
		checkSignal(signal, 'The read')
		return new Uint8Array(this.#bytes.subarray(offset, offset + length))
	}
}
