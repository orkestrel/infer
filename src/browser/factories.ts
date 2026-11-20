import type { ThreadHostInterface, ThreadHostOptions } from '@src/core'
import type { HTTPSourceOptions } from './types.js'
import { checkSignal, LearnError, renderQuoted } from '@src/core'
import { WebThreadHost } from './hosts/WebThreadHost.js'
import { buildRangeHeaders, requestRange } from './helpers.js'
import { parseContentRange } from './parsers.js'
import { HTTPSource } from './sources/HTTPSource.js'

/**
 * Creates a byte source over a file at a URL, reading its size from a one-byte range request.
 *
 * @remarks
 * Sends `Range: bytes=0-0` and reads the file's length from the `Content-Range` of the `206`
 * answer, which also proves the server serves ranges. It discards the answer's body. It rejects with
 * the `SOURCE` code when the server answers `200`, which means it ignores ranges and would send the
 * whole file to every read; when it answers any other status; or when the `Content-Range` is absent,
 * unreadable, or hidden from a cross-origin page by a missing `Access-Control-Expose-Headers`. It
 * rejects with the `ABORT` code when `options.signal` aborts.
 *
 * @param url - The file's URL
 * @param options - The request headers, the `fetch` function, and the signal for this request
 * @returns The source
 *
 * @example
 * ```ts
 * const source = await createHTTPSource('/models/smollm2.gguf')
 * const header = await readGGUF(source)
 * ```
 */
export async function createHTTPSource(
	url: string | URL,
	options?: Omit<HTTPSourceOptions, 'size'>,
): Promise<HTTPSource> {
	const signal = options?.signal
	checkSignal(signal, 'The read')
	const address = String(url)
	const response = await requestRange(
		options?.fetch ?? globalThis.fetch,
		address,
		buildRangeHeaders(options?.headers, 0, 0),
		signal,
	)
	await response.body?.cancel()
	const range = parseContentRange(response.headers.get('content-range'))
	if (response.status !== 206 || range === undefined || range[0] !== 0) {
		throw new LearnError(
			response.status === 200
				? `The server at ${renderQuoted(address)} ignores range requests; a byte source reads ranges.`
				: `The server at ${renderQuoted(address)} answered a one-byte range request with status ${response.status} and Content-Range ${renderQuoted(String(response.headers.get('content-range')))}; a byte source needs 206 with a readable Content-Range, exposed to a cross-origin page.`,
			{ code: 'SOURCE', context: { url: address, status: response.status } },
		)
	}
	return new HTTPSource(url, { ...options, size: range[2] })
}

/**
 * Creates a thread host over Web Workers, which starts only on a cross-origin isolated page.
 *
 * @param options - The host's size, default one fewer than `navigator.hardwareConcurrency` and at
 * least 1, and its start bound, default `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createWebThreadHost({ size: 7 }))
 * ```
 */
export function createWebThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new WebThreadHost(options)
}
