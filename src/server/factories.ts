import { buildSourceError, checkAborted, LearnError, renderQuoted } from '@src/core'
import { stat } from 'node:fs/promises'
import { FileSource } from './sources/FileSource.js'

/**
 * Creates a byte source over a local file, reading its size first.
 *
 * @remarks
 * Rejects with the `SOURCE` code when the path names no readable regular file, carrying the host's
 * failure as the cause, and with the `ABORT` code when the signal aborts.
 *
 * @param path - The file's path or `file:` URL
 * @param signal - Cancels the creation; it then rejects with the `ABORT` code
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
	signal?: AbortSignal,
): Promise<FileSource> {
	checkAborted(signal)
	const stats = await stat(path).catch((error: unknown) => {
		throw buildSourceError(error, `The file ${renderQuoted(String(path))} cannot be read.`)
	})
	checkAborted(signal)
	if (!stats.isFile()) {
		throw new LearnError(`The path ${renderQuoted(String(path))} names no regular file.`, {
			code: 'SOURCE',
			context: { path: String(path) },
		})
	}
	return new FileSource(path, stats.size)
}
