import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ByteSourceInterface } from '@src/core'
import type { FileHandle } from 'node:fs/promises'
import type { FileSourceOptions } from '../types.js'
import {
	defaultOption,
	isFunction,
	isNumber,
	lazyOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import {
	buildSourceError,
	checkRead,
	checkSignal,
	checkSourcePiece,
	checkSourceSize,
	InferError,
	quoteFaultText,
	PIECE_LIMIT,
	computePieces,
} from '@src/core'
import { open } from 'node:fs/promises'

/**
 * Reads a model file from the local file system through `node:fs`.
 *
 * @remarks
 * Each read opens the file, reads its range in pieces of at most `piece` bytes (looping on partial
 * host reads until each piece fills or EOF), in order, into one array, and closes it, so the source
 * holds no handle and needs no teardown. A failing close leaves the read's own outcome in place.
 * `size` is the length the file had when the source was created; a read the file no longer holds
 * rejects with the `SOURCE` code, naming the piece that came up short, as does a host failure, which
 * the error carries as its cause. A read past `size` rejects with the `SOURCE` code, a negative or
 * fractional range with the `ARGUMENT` code, and an aborted signal with the `ABORT` code. A `size`
 * that is not a non-negative integer, or a `piece` that is not an integer from 1 to `PIECE_LIMIT`,
 * throws with the `ARGUMENT` code. Create one through `createFileSource`, which reads the size.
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
	readonly #piece: number
	readonly #open: typeof open

	/**
	 * Creates a source over a file of a known length.
	 *
	 * @param path - The file's path or `file:` URL
	 * @param options - The file's length in bytes, the most bytes one host read takes, and the
	 * function that opens the file
	 */
	constructor(path: string | URL, options: FileSourceOptions) {
		const resolved = resolveOptions(
			options,
			{
				size: requiredOption(isNumber),
				piece: defaultOption(isNumber, PIECE_LIMIT),
				open: lazyOption(
					(value): value is typeof open => isFunction(value),
					() => open,
				),
			} satisfies OptionFieldsFor<FileSourceOptions>,
			{
				door: 'FileSource',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'FileSource')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkSourceSize(candidate.size, 'A file source')
					checkSourcePiece(candidate.piece, 'A file source')
				},
			},
		)
		this.#path = path
		this.#size = resolved.size
		this.#piece = resolved.piece
		this.#open = resolved.open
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
		const handle = await this.#open(this.#path, 'r').catch((error: unknown) => {
			throw buildSourceError(
				error,
				`The file ${quoteFaultText(String(this.#path))} cannot be opened.`,
				signal,
			)
		})
		try {
			for (const [first, size] of computePieces(offset, length, this.#piece)) {
				await this.#fillPiece(handle, bytes, first - offset, first, size, signal)
			}
		} catch (error) {
			throw buildSourceError(
				error,
				`The file ${quoteFaultText(String(this.#path))} cannot be read.`,
				signal,
			)
		} finally {
			await handle.close().catch(() => undefined)
		}
		checkSignal(signal, 'The read')
		return bytes
	}

	// Fills one piece across partial host reads until `size` bytes arrive or EOF.
	async #fillPiece(
		handle: FileHandle,
		bytes: Uint8Array<ArrayBuffer>,
		target: number,
		position: number,
		size: number,
		signal?: AbortSignal,
	): Promise<void> {
		let read = 0
		for (let step = 0; step < size && read < size; step += 1) {
			checkSignal(signal, 'The read')
			const { bytesRead } = await handle.read(bytes, target + read, size - read, position + read)
			if (bytesRead <= 0) {
				throw new InferError(
					`The file ${quoteFaultText(String(this.#path))} returned ${read} of the ${size} bytes at ${position}; it is shorter than its ${this.#size}-byte size.`,
					{ code: 'SOURCE', context: { offset: position, length: size, read } },
				)
			}
			read += bytesRead
		}
	}
}
