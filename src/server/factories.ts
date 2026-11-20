import type { ThreadHostInterface, ThreadHostOptions } from '@src/core'
import type { FileSourceInput } from './types.js'
import { buildSourceError, checkSignal, LearnError, renderQuoted } from '@src/core'
import { stat } from 'node:fs/promises'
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
		throw buildSourceError(error, `The file ${renderQuoted(String(path))} cannot be read.`, signal)
	})
	checkSignal(signal, 'The read')
	if (!stats.isFile()) {
		throw new LearnError(`The path ${renderQuoted(String(path))} names no regular file.`, {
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
