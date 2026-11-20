import type { ByteSourceInterface } from '@src/core'
import type { HTTPSourceOptions } from '../types.js'
import { checkRead, checkSignal, LearnError, renderQuoted } from '@src/core'
import { buildRangeHeaders, readResponseBytes, requestRange } from '../helpers.js'
import { parseContentRange } from '../parsers.js'

/**
 * Reads a model file over HTTP, one byte-range request per read.
 *
 * @remarks
 * Each read sends `Range: bytes=first-last` with the configured headers and admits only a `206`
 * response whose `Content-Range` names exactly that range of a file of `size` bytes and whose body
 * holds exactly that many bytes; anything else rejects with the `SOURCE` code, so a server that
 * ignores ranges or a file that changed length is refused rather than misread. A cross-origin server
 * must expose `Content-Range` through `Access-Control-Expose-Headers`. A read past `size` rejects
 * with the `SOURCE` code, a negative or fractional range with the `ARGUMENT` code, and an aborted
 * signal with the `ABORT` code. Create one through `createHTTPSource`, which reads the size.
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
	readonly #headers: Readonly<Record<string, string>> | undefined
	readonly #fetch: typeof fetch

	/**
	 * Creates a source over a file of a known length at a URL.
	 *
	 * @param url - The file's URL
	 * @param options - The file's length in bytes, the request headers, and the `fetch` function
	 */
	constructor(url: string | URL, options: HTTPSourceOptions) {
		const { size } = options
		if (!Number.isSafeInteger(size) || size < 0) {
			throw new LearnError(
				`An HTTP source takes a non-negative integer size; it received ${String(size)}.`,
				{ code: 'ARGUMENT', context: { size } },
			)
		}
		this.#url = String(url)
		this.#size = size
		this.#headers = options.headers
		this.#fetch = options.fetch ?? globalThis.fetch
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
		const last = offset + length - 1
		const response = await requestRange(
			this.#fetch,
			this.#url,
			buildRangeHeaders(this.#headers, offset, last),
			signal,
		)
		const range = parseContentRange(response.headers.get('content-range'))
		if (
			response.status !== 206 ||
			range === undefined ||
			range[0] !== offset ||
			range[1] !== last ||
			range[2] !== this.#size
		) {
			await response.body?.cancel()
			throw new LearnError(
				`The server answered the range ${offset}-${last} of ${renderQuoted(this.#url)} with status ${response.status} and Content-Range ${renderQuoted(String(response.headers.get('content-range')))}; a read admits 206 with exactly bytes ${offset}-${last}/${this.#size}.`,
				{ code: 'SOURCE', context: { offset, length, status: response.status } },
			)
		}
		const bytes = await readResponseBytes(response, signal)
		if (bytes.length !== length) {
			throw new LearnError(
				`The server sent ${bytes.length} bytes for the ${length}-byte range at ${offset} of ${renderQuoted(this.#url)}.`,
				{ code: 'SOURCE', context: { offset, length, received: bytes.length } },
			)
		}
		return bytes
	}
}
