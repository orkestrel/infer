import { LearnError, readGGUF, readGGUFHeader } from '@src/core'
import { FileSource } from '@src/server'
import { createScratch } from '@orkestrel/test/server'
import { truncateSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, beforeEach, describe, expect, it } from 'vitest'
import { buildHandGGUF, HAND_FILE } from '../../../setup.js'

describe('FileSource', () => {
	const bytes = Uint8Array.of(0, 1, 2, 3, 4, 5, 6, 7)
	const scratch = createScratch()
	const path = join(scratch.path, 'model.bin')

	beforeEach(() => {
		writeFileSync(path, bytes)
	})

	afterAll(() => {
		scratch.destroy()
	})

	it('reads a range of a real file into a fresh array', async () => {
		const source = new FileSource(path, { size: bytes.length })
		expect(source.size).toBe(8)
		expect(Array.from(await source.read(2, 3))).toStrictEqual([2, 3, 4])
		expect(Array.from(await source.read(0, 8))).toStrictEqual(Array.from(bytes))
		expect((await source.read(8, 0)).length).toBe(0)
	})

	it('reads through a file URL', async () => {
		expect(
			Array.from(await new FileSource(pathToFileURL(path), { size: 8 }).read(6, 2)),
		).toStrictEqual([6, 7])
	})

	it('reads a GGUF header from disk', async () => {
		const file = buildHandGGUF(HAND_FILE)
		writeFileSync(path, file)
		expect(await readGGUF(new FileSource(path, { size: file.length }))).toStrictEqual(
			readGGUFHeader(file),
		)
	})

	it('rejects a range past its size with SOURCE and a malformed range with ARGUMENT', async () => {
		const source = new FileSource(path, { size: bytes.length })
		await expect(source.read(4, 8)).rejects.toMatchObject({ code: 'SOURCE' })
		await expect(source.read(-1, 2)).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('rejects a file that shrank below its size with SOURCE', async () => {
		const source = new FileSource(path, { size: bytes.length })
		truncateSync(path, 4)
		await expect(source.read(2, 4)).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('rejects a missing file with SOURCE carrying the host failure', async () => {
		const failure = await new FileSource(join(scratch.path, 'absent.bin'), { size: 8 })
			.read(0, 1)
			.then(
				() => undefined,
				(error: unknown) => error,
			)
		expect(failure).toMatchObject({
			code: 'SOURCE',
			cause: expect.objectContaining({ code: 'ENOENT' }),
		})
	})

	it('rejects with ABORT for an aborted signal', async () => {
		await expect(
			new FileSource(path, { size: 8 }).read(0, 1, AbortSignal.abort()),
		).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it('rejects a failed open or a short read with ABORT and the caller reason when the signal aborts in flight', async () => {
		const reason = new LearnError('The caller stopped.', { code: 'FORMAT' })
		const source = new FileSource(path, { size: bytes.length })
		truncateSync(path, 4)
		const short = new AbortController()
		const shortRead = source.read(2, 4, short.signal)
		short.abort(reason)
		await expect(shortRead).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		const absent = new AbortController()
		const openRead = new FileSource(join(scratch.path, 'absent.bin'), { size: 8 }).read(
			0,
			1,
			absent.signal,
		)
		absent.abort(reason)
		await expect(openRead).rejects.toMatchObject({ code: 'ABORT', cause: reason })
	})

	it('keeps SOURCE for a failed open or a short read under a signal that never aborts', async () => {
		const live = new AbortController().signal
		truncateSync(path, 4)
		await expect(
			new FileSource(path, { size: bytes.length }).read(2, 4, live),
		).rejects.toMatchObject({
			code: 'SOURCE',
		})
		await expect(
			new FileSource(join(scratch.path, 'absent.bin'), { size: 8 }).read(0, 1, live),
		).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('refuses a size that is not a non-negative integer with ARGUMENT', () => {
		for (const size of [-1, 1.5, Number.NaN]) {
			expect(() => new FileSource(path, { size })).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { size },
					message: `A file source takes a non-negative integer size; it received ${String(size)}.`,
				}),
			)
		}
	})
})
