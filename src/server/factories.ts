import type { ThreadHostInterface, ThreadHostOptions } from '@src/core'
import type { FileSourceInput, RangeHandlerOptions } from './types.js'
import {
	buildSourceError,
	checkSignal,
	checkSourcePiece,
	LearnError,
	PIECE_LIMIT,
	quoteFaultText,
} from '@src/core'
import { stat } from 'node:fs/promises'
import { serveRange } from './handlers.js'
import { NodeThreadHost } from './hosts/NodeThreadHost.js'
import { FileSource } from './sources/FileSource.js'

/**
 * Creates a byte source over a local file, reading its size first.
 *
 * @remarks
 * Rejects with the `SOURCE` code when the path names no readable regular file, carrying the host's
 * failure as the cause, and with the `ABORT` code when `input.signal` aborts.
 *
 * @param path - The file's path or `file:` URL
 * @param input - The signal that cancels the creation; it then rejects with the `ABORT` code
 * @returns The source
 *
 * @example
 * ```ts
 * const source = await createFileSource('tmp/models/smollm2.gguf')
 * const header = await readGGUF(source)
 * ```
 */
export async function createFileSource(
	path: string | URL,
	input?: FileSourceInput,
): Promise<FileSource> {
	const signal = input?.signal
	checkSignal(signal, 'The read')
	const stats = await stat(path).catch((error: unknown) => {
		throw buildSourceError(
			error,
			`The file ${quoteFaultText(String(path))} cannot be read.`,
			signal,
		)
	})
	checkSignal(signal, 'The read')
	if (!stats.isFile()) {
		throw new LearnError(`The path ${quoteFaultText(String(path))} names no regular file.`, {
			code: 'SOURCE',
			context: { path: String(path) },
		})
	}
	return new FileSource(path, { size: stats.size })
}

/**
 * Creates a thread host over `node:worker_threads`.
 *
 * @param options - The host's size, default one fewer than `availableParallelism()` and at least 1,
 * and its start bound, default `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * ```
 */
export function createNodeThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new NodeThreadHost(options)
}

/**
 * Creates a request handler that serves one model file whole or by byte range, through
 * `serveRange`.
 *
 * @remarks
 * Throws a `LearnError` with the `ARGUMENT` code when `options.piece` is not an integer from 1 to
 * `PIECE_LIMIT`. The handler copies `options.headers` at creation, and it serves any route of an
 * `@orkestrel/router` dispatcher.
 *
 * @param options - The file's source, the headers each answer adds, and the piece
 * @returns The handler
 *
 * @example
 * ```ts
 * const handler = createRangeHandler({ source: await createFileSource('model.gguf') })
 * const response = await handler(new Request('http://localhost/model.gguf'))
 * response.status // 200
 * ```
 */
export function createRangeHandler(
	options: RangeHandlerOptions,
): (request: Request) => Promise<Response> {
	const { source, headers, piece = PIECE_LIMIT } = options
	checkSourcePiece(piece, 'A range handler')
	const settled: RangeHandlerOptions = { source, headers: { ...headers }, piece }
	return (request) => serveRange(request, settled)
}
