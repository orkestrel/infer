import type { RangeHandlerOptions } from './types.js'
import { computePieces } from '@src/core'
import { parseRange } from '@orkestrel/server'
import { RANGE_PIECE } from './constants.js'

/**
 * Answers one request for a model file, whole or by byte range.
 *
 * @remarks
 * Reads the `Range` header through `parseRange` and answers as `RangeHandlerOptions` states: `206`
 * with the requested bytes, `416` when no requested byte lies in the file, and `200` otherwise. A
 * `HEAD` request ignores `Range` and takes the `200` headers with no body. The body streams one
 * source read per piece, as the response is consumed, under the request's signal; a failing read
 * errors the body, after the status and headers are set. A piece is `options.piece` bytes at most,
 * and `RANGE_PIECE` where the options name none. `options.piece` is not checked here;
 * `createRangeHandler` checks it.
 *
 * @param request - The request
 * @param options - The file's source, the headers each answer adds, and the piece
 * @returns The response
 *
 * @example
 * ```ts
 * const request = new Request('http://localhost/model.gguf', { headers: { range: 'bytes=0-3' } })
 * const response = await serveRange(request, { source })
 * response.status // 206
 * ```
 */
export async function serveRange(
	request: Request,
	options: RangeHandlerOptions,
): Promise<Response> {
	const { source, piece = RANGE_PIECE } = options
	const head = request.method === 'HEAD'
	const range = head
		? undefined
		: parseRange(request.headers.get('range') ?? undefined, source.size)
	const headers = new Headers({ 'content-type': 'application/octet-stream' })
	for (const [name, value] of Object.entries(options.headers ?? {})) headers.set(name, value)
	headers.set('accept-ranges', 'bytes')
	if (range?.satisfiable === false) {
		headers.set('content-range', `bytes */${source.size}`)
		headers.set('content-length', '0')
		return new Response(null, { status: 416, headers })
	}
	const first = range?.start ?? 0
	const length = range === undefined ? source.size : range.end - range.start + 1
	if (range !== undefined) {
		headers.set('content-range', `bytes ${range.start}-${range.end}/${source.size}`)
	}
	headers.set('content-length', String(length))
	const status = range === undefined ? 200 : 206
	if (head) return new Response(null, { status, headers })
	const pieces = computePieces(first, length, piece).values()
	const body = new ReadableStream<Uint8Array>({
		async pull(controller) {
			const next = pieces.next()
			if (next.done === true) {
				controller.close()
				return
			}
			const [offset, size] = next.value
			controller.enqueue(await source.read(offset, size, request.signal))
		},
	})
	return new Response(body, { status, headers })
}
