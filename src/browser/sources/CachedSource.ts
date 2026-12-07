import type { OptionFieldsFor } from '@orkestrel/contract'
import type { IndexedDBDatabaseInterface } from '@orkestrel/indexeddb'
import type { ByteSourceInterface, Digest } from '@src/core'
import type { CachedSourceOptions } from '../types.js'
import {
	defaultOption,
	isNumber,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createIndexedDBDatabase, supportsIndexedDB } from '@orkestrel/indexeddb'
import {
	buildSourceError,
	checkRead,
	checkSignal,
	checkSourcePiece,
	computeCachedSpans,
	digestBytes,
	extractCachedDigests,
	extractPieceBytes,
	InferError,
	quoteFaultText,
} from '@src/core'
import { CACHE_NAME, CACHE_PIECE, CACHE_STORES } from '../constants.js'
import { buildPieceRange } from '../helpers.js'

/**
 * Reads a model file through an upstream byte source once and from the page's IndexedDB after
 * that, through `@orkestrel/indexeddb`.
 *
 * @remarks
 * The source splits the file into pieces of `piece` bytes, `CACHE_PIECE` by default, and stores
 * each piece the first time a read covers it: it reads the piece through the upstream source,
 * digests it, and writes it to the
 * `pieces` store of `CACHE_STORES`. Once every piece is stored, it writes the file's entry, its size,
 * its piece length, and each piece's digest, to the `entries` store, in one transaction that first
 * counts the file's stored pieces and writes nothing unless all are there. A later source over the
 * same `key` and database reads the file from those stores alone and sends the upstream source no
 * read. An entry is readable only once it is written, so a store aborted partway leaves none, and
 * the next source over that key removes the pieces it left and stores the file again. An entry
 * whose size or piece length differs from this source's is treated the same way. Each stored piece
 * a read takes is digested again and refused with the `SOURCE` code when it is missing or its bytes
 * no longer match the entry's digest; clearing both stores, or dropping the database, lets the next
 * source store the file again.
 *
 * The database opens at the first read. A read past `size` rejects with the `SOURCE` code, a
 * negative or fractional range with the `ARGUMENT` code, and an aborted signal with the `ABORT`
 * code; an upstream read rejects as the upstream source refuses, and an IndexedDB failure rejects
 * with the `SOURCE` code. The constructor throws with the `ARGUMENT` code for an empty `key` and a
 * `piece` that is not an integer from 1 to `PIECE_LIMIT`, and with the `HOST` code on a page with
 * no IndexedDB.
 *
 * @example
 * ```ts
 * const source = new CachedSource(await createHTTPSource(url), { key: url })
 * const header = await readGGUF(source)
 * ```
 */
export class CachedSource implements ByteSourceInterface {
	readonly #source: ByteSourceInterface
	readonly #key: string
	readonly #piece: number
	readonly #database: IndexedDBDatabaseInterface
	readonly #digests = new Map<number, Digest>()
	#opened: Promise<void> | undefined

	/**
	 * Creates a source that keeps an upstream source's file in the page's IndexedDB.
	 *
	 * @param source - The upstream source, read on a miss
	 * @param options - The file's key, the database's name, and the piece length
	 */
	constructor(source: ByteSourceInterface, options: CachedSourceOptions) {
		const resolved = resolveOptions(
			options,
			{
				key: requiredOption(isString),
				name: defaultOption(isString, CACHE_NAME),
				piece: defaultOption(isNumber, CACHE_PIECE),
			} satisfies OptionFieldsFor<CachedSourceOptions>,
			{
				door: 'CachedSource',
				refuse: (fault) => {
					if (fault.key === 'key' && !isString(fault.received)) {
						return new InferError(
							`A cached source takes a non-empty string key, such as the file's URL; it received ${quoteFaultText(String(fault.received))}.`,
							{ code: 'ARGUMENT', context: { key: String(fault.received) } },
						)
					}
					const cause = optionFaultToError(fault, 'CachedSource')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.key === '') {
						throw new InferError(
							`A cached source takes a non-empty string key, such as the file's URL; it received ${quoteFaultText(candidate.key)}.`,
							{ code: 'ARGUMENT', context: { key: candidate.key } },
						)
					}
					checkSourcePiece(candidate.piece, 'A cached source')
				},
			},
		)
		const { key, name, piece } = resolved
		if (!supportsIndexedDB()) {
			throw new InferError(
				'The page offers no IndexedDB, which a cached source stores its file in; read the upstream source directly.',
				{ code: 'HOST', context: { capability: 'indexedDB' } },
			)
		}
		this.#source = source
		this.#key = key
		this.#piece = piece
		this.#database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
	}

	get size(): number {
		return this.#source.size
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
		checkRead(offset, length, this.#source.size)
		checkSignal(signal, 'The read')
		const bytes = new Uint8Array(length)
		if (length === 0) return bytes
		await (this.#opened ??= this.#open())
		for (const [index, start, end] of computeCachedSpans(offset, length, this.#piece)) {
			checkSignal(signal, 'The read')
			const piece = await this.#take(index, signal)
			bytes.set(piece.subarray(start, end), index * this.#piece + start - offset)
		}
		return bytes
	}

	// Reads the file's entry; takes its digests when it describes this file, and otherwise removes
	// the entry and every piece stored under the key, so pieces of an unfinished store are never read.
	async #open(): Promise<void> {
		const { size } = this.#source
		const digests = await this.#database
			.store('entries')
			.get(this.#key)
			.then(
				(record) => extractCachedDigests(record, size, this.#piece),
				(cause: unknown) => {
					throw this.#fail(cause, 'cannot read its entry')
				},
			)
		if (digests !== undefined) {
			for (const [index, digest] of digests.entries()) this.#digests.set(index, digest)
			return
		}
		await this.#database
			.write(['entries', 'pieces'], async (transaction) => {
				const pieces = transaction.store('pieces')
				await transaction.store('entries').remove(this.#key)
				await pieces.remove(await pieces.keys(buildPieceRange(this.#key)))
			})
			.catch((cause: unknown) => {
				throw this.#fail(cause, 'cannot remove an unfinished store')
			})
	}

	// Takes one piece: from the stores when it is stored, and otherwise through the upstream source.
	async #take(index: number, signal: AbortSignal | undefined): Promise<Uint8Array<ArrayBuffer>> {
		const digest = this.#digests.get(index)
		return digest === undefined ? this.#store(index, signal) : this.#load(index, digest)
	}

	// Reads one stored piece and refuses it when it is missing or no longer matches its digest.
	async #load(index: number, digest: Digest): Promise<Uint8Array<ArrayBuffer>> {
		const length = this.#length(index)
		// The store reads an array argument as a list of keys, so the compound key goes inside one.
		const [record] = await this.#database
			.store('pieces')
			.get([[this.#key, index]])
			.catch((cause: unknown) => {
				throw this.#fail(cause, `cannot read piece ${index}`)
			})
		const bytes = extractPieceBytes(record, length)
		if (bytes === undefined) {
			throw new InferError(
				`The cache holds no ${length}-byte piece ${index} of ${quoteFaultText(this.#key)}; clear its stores so the next source stores the file again.`,
				{ code: 'SOURCE', context: { key: this.#key, index, length } },
			)
		}
		const found = await digestBytes(bytes)
		if (found !== digest) {
			throw new InferError(
				`Piece ${index} of ${quoteFaultText(this.#key)} no longer matches its entry's digest ${digest}: it digests ${found}. Clear the cache's stores so the next source stores the file again.`,
				{ code: 'SOURCE', context: { key: this.#key, index, digest, found } },
			)
		}
		return bytes
	}

	// Reads one piece through the upstream source, stores it, and writes the entry once every piece
	// is stored.
	async #store(index: number, signal: AbortSignal | undefined): Promise<Uint8Array<ArrayBuffer>> {
		const bytes = await this.#source.read(index * this.#piece, this.#length(index), signal)
		const digest = await digestBytes(bytes)
		await this.#database
			.store('pieces')
			.set({ key: this.#key, index, bytes })
			.catch((cause: unknown) => {
				throw this.#fail(cause, `cannot store piece ${index}`)
			})
		this.#digests.set(index, digest)
		if (this.#digests.size === this.#count()) await this.#publish()
		return bytes
	}

	// Writes the file's entry in one transaction that counts its stored pieces first and writes
	// nothing unless all are there.
	async #publish(): Promise<void> {
		const count = this.#count()
		const digests = Array.from({ length: count }, (_, index) => this.#digests.get(index)).filter(
			isString,
		)
		const entry = { key: this.#key, size: this.#source.size, piece: this.#piece, digests }
		await this.#database
			.write(['entries', 'pieces'], async (transaction) => {
				const stored = await transaction.store('pieces').count(buildPieceRange(this.#key))
				if (stored === count) await transaction.store('entries').set(entry)
			})
			.catch((cause: unknown) => {
				throw this.#fail(cause, 'cannot write its entry')
			})
	}

	// Counts the file's pieces.
	#count(): number {
		return Math.ceil(this.#source.size / this.#piece)
	}

	// Measures one piece: `piece` bytes, or fewer for the last.
	#length(index: number): number {
		return Math.min(this.#piece, this.#source.size - index * this.#piece)
	}

	// Builds the `SOURCE` error for an IndexedDB failure, naming the key and the step that failed.
	#fail(cause: unknown, step: string): InferError {
		return buildSourceError(
			cause,
			`The cache of ${quoteFaultText(this.#key)} ${step}: ${cause instanceof Error ? cause.message : String(cause)}`,
		)
	}
}
