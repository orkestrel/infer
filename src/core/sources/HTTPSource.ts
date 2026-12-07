import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ByteSourceInterface, HTTPSourceOptions } from '../types.js'
import {
	defaultOption,
	isFunction,
	isNumber,
	isRecord,
	lazyOption,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { PIECE_LIMIT } from '../constants.js'
import { InferError } from '../errors.js'
import {
	buildRangeHeaders,
	checkRead,
	checkSignal,
	checkSourcePiece,
	checkSourceSize,
	readResponseBytes,
	quoteFaultText,
	renderRangeResponse,
	requestRange,
	computePieces,
} from '../helpers.js'
import { parseRangeResponse } from '../parsers.js'

/**
 * Reads a model file over HTTP, one byte-range request per piece of a read.
 *
 * @remarks
 * A read of at most `piece` bytes sends one request, and a longer read sends one request per piece,
 * in order, into one array. Each request sends `Range: bytes=first-last` with the configured headers
 * and admits only a `206` response whose `Content-Range` names exactly that range of a file of `size`
 * bytes and whose body holds exactly that many bytes; anything else rejects with the `SOURCE` code,
 * so a server that ignores ranges or a file that changed length is refused rather than misread. A
 * cross-origin server must expose `Content-Range` through `Access-Control-Expose-Headers`. A read
 * past `size` rejects with the `SOURCE` code, a negative or fractional range with the `ARGUMENT`
 * code, and an aborted signal with the `ABORT` code. A `size` that is not a non-negative integer, or
 * a `piece` that is not an integer from 1 to `PIECE_LIMIT`, throws with the `ARGUMENT` code. Create
 * one through `createHTTPSource`, which reads the size.
 *
 * @example
 * ```ts
 * const source = new HTTPSource('/models/smollm2.gguf', { size: 269_060_552 })
 * const magic = await source.read(0, 4)
 * ```
 */
export class HTTPSource implements ByteSourceInterface {
	readonly #url: string
	readonly #size: number
	readonly #piece: number
	readonly #headers: Readonly<Record<string, string>> | undefined
	readonly #fetch: typeof fetch

	/**
	 * Creates a source over a file of a known length at a URL.
	 *
	 * @param url - The file's URL
	 * @param options - The file's length in bytes, the request headers, the `fetch` function, and the
	 * most bytes one request asks for
	 */
	constructor(url: string | URL, options: HTTPSourceOptions) {
		const resolved = resolveOptions(
			options,
			{
				size: requiredOption(isNumber),
				headers: optionalOption((value): value is Readonly<Record<string, string>> =>
					isRecord(value),
				),
				fetch: lazyOption(
					(value): value is typeof fetch => isFunction(value),
					() => globalThis.fetch,
				),
				piece: defaultOption(isNumber, PIECE_LIMIT),
			} satisfies OptionFieldsFor<HTTPSourceOptions>,
			{
				door: 'HTTPSource',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'HTTPSource')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkSourceSize(candidate.size, 'An HTTP source')
					checkSourcePiece(candidate.piece, 'An HTTP source')
				},
			},
		)
		this.#url = String(url)
		this.#size = resolved.size
		this.#piece = resolved.piece
		this.#headers = resolved.headers
		this.#fetch = resolved.fetch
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
		if (length === 0) return new Uint8Array(0)
		if (length <= this.#piece) return this.#readRange(offset, length, signal)
		const bytes = new Uint8Array(length)
		for (const [first, size] of computePieces(offset, length, this.#piece)) {
			bytes.set(await this.#readRange(first, size, signal), first - offset)
		}
		return bytes
	}

	// Sends one range request and admits exactly the requested bytes.
	async #readRange(
		offset: number,
		length: number,
		signal: AbortSignal | undefined,
	): Promise<Uint8Array<ArrayBuffer>> {
		const last = offset + length - 1
		const response = await requestRange(
			this.#fetch,
			this.#url,
			buildRangeHeaders(this.#headers, offset, last),
			signal,
		)
		const range = parseRangeResponse(response)
		if (
			range === undefined ||
			range[0] !== offset ||
			range[1] !== last ||
			range[2] !== this.#size
		) {
			await response.body?.cancel()
			throw new InferError(
				`The server answered the range ${offset}-${last} of ${quoteFaultText(this.#url)} with ${renderRangeResponse(response)}; a read admits 206 with exactly bytes ${offset}-${last}/${this.#size}.`,
				{ code: 'SOURCE', context: { offset, length, status: response.status } },
			)
		}
		const bytes = await readResponseBytes(response, signal)
		if (bytes.length !== length) {
			throw new InferError(
				`The server sent ${bytes.length} bytes for the ${length}-byte range at ${offset} of ${quoteFaultText(this.#url)}.`,
				{ code: 'SOURCE', context: { offset, length, received: bytes.length } },
			)
		}
		return bytes
	}
}
