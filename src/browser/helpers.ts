import { buildSourceError, renderQuoted } from '@src/core'

/**
 * Builds the headers of one byte-range request: the caller's headers, without any `range` header of
 * theirs, plus the range.
 *
 * @param headers - The caller's headers, if any
 * @param first - The first byte to request
 * @param last - The last byte to request, inclusive
 * @returns The request headers
 *
 * @example
 * ```ts
 * buildRangeHeaders({ authorization: 'Bearer t', Range: 'x' }, 0, 3) // { authorization: 'Bearer t', range: 'bytes=0-3' }
 * ```
 */
export function buildRangeHeaders(
	headers: Readonly<Record<string, string>> | undefined,
	first: number,
	last: number,
): Readonly<Record<string, string>> {
	return {
		...Object.fromEntries(
			Object.entries(headers ?? {}).filter(([name]) => name.toLowerCase() !== 'range'),
		),
		range: `bytes=${first}-${last}`,
	}
}

/**
 * Sends one byte-range request and returns the response, mapping a failure to a learn error.
 *
 * @remarks
 * Rejects with the `ABORT` code when the signal aborts, and with the `SOURCE` code, carrying the
 * host's failure, when the request cannot be sent. The function is called with no receiver, so the
 * global `fetch` may be passed as is.
 *
 * @param fetcher - The function to send the request through
 * @param url - The file's URL
 * @param headers - The request headers, the range among them
 * @param signal - Cancels the request
 * @returns The response, whatever its status
 *
 * @example
 * ```ts
 * const response = await requestRange(fetch, url, buildRangeHeaders(undefined, 0, 0))
 * response.status // 206
 * ```
 */
export async function requestRange(
	fetcher: typeof fetch,
	url: string,
	headers: Readonly<Record<string, string>>,
	signal?: AbortSignal,
): Promise<Response> {
	try {
		return await fetcher(url, signal === undefined ? { headers } : { headers, signal })
	} catch (error) {
		throw buildSourceError(error, `The request for ${renderQuoted(url)} failed.`, signal)
	}
}

/**
 * Reads a response's whole body, mapping a failure to a learn error.
 *
 * @remarks
 * Rejects with the `ABORT` code when the signal aborts, and with the `SOURCE` code, carrying the
 * host's failure, when the body cannot be read.
 *
 * @param response - The response
 * @param signal - The signal the request ran under, if any
 * @returns The body's bytes
 *
 * @example
 * ```ts
 * const bytes = await readResponseBytes(response)
 * ```
 */
export async function readResponseBytes(
	response: Response,
	signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
	try {
		return new Uint8Array(await response.arrayBuffer())
	} catch (error) {
		throw buildSourceError(
			error,
			`The body of ${renderQuoted(response.url)} could not be read.`,
			signal,
		)
	}
}
