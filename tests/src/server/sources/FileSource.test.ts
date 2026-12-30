import { InferError, PIECE_LIMIT, readGGUF, readGGUFHeader } from '@src/core'
import { FileSource } from '@src/server'
import { createRecorder } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { rmSync, truncateSync, writeFileSync } from 'node:fs'
import { open } from 'node:fs/promises'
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
		const reason = new InferError('The caller stopped.', { code: 'FORMAT' })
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

	it('reads a long range one host read per piece, in order, into one array', async () => {
		const reads = createRecorder<[offset: number, length: number, position: number]>()
		const source = new FileSource(path, {
			size: bytes.length,
			piece: 3,
			open: async (file, flags) => {
				const handle = await open(file, flags)
				const read = handle.read.bind(handle)
				return Object.defineProperty(handle, 'read', {
					value: async (buffer: Uint8Array, offset: number, length: number, position: number) => {
						reads.handler(offset, length, position)
						return read(buffer, offset, length, position)
					},
				})
			},
		})
		expect(Array.from(await source.read(1, 7))).toStrictEqual([1, 2, 3, 4, 5, 6, 7])
		expect(Array.from(await source.read(2, 3))).toStrictEqual([2, 3, 4])
		expect(reads.calls).toStrictEqual([
			[0, 3, 1],
			[3, 3, 4],
			[6, 1, 7],
			[0, 3, 2],
		])
	})

	it('names the piece that came up short on a file that shrank below its size', async () => {
		const source = new FileSource(path, { size: bytes.length, piece: 4 })
		truncateSync(path, 6)
		await expect(source.read(0, 8)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { offset: 4, length: 4, read: 2 },
		})
	})

	it('keeps the read outcome when the close fails', async () => {
		const failure = new Error('The close failed.')
		const closes = createRecorder<[]>()
		const source = new FileSource(path, {
			size: bytes.length,
			open: async (file, flags) => {
				const handle = await open(file, flags)
				const close = handle.close.bind(handle)
				return Object.defineProperty(handle, 'close', {
					value: async () => {
						closes.handler()
						await close()
						throw failure
					},
				})
			},
		})
		expect(Array.from(await source.read(2, 3))).toStrictEqual([2, 3, 4])
		truncateSync(path, 4)
		await expect(source.read(2, 4)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { offset: 2, length: 4, read: 2 },
		})
		expect(closes.count).toBe(2)
	})

	it('refuses a piece that is not an integer from 1 to PIECE_LIMIT with ARGUMENT', () => {
		expect(new FileSource(path, { size: 8, piece: PIECE_LIMIT }).size).toBe(8)
		for (const piece of [0, 1.5, PIECE_LIMIT + 1]) {
			expect(() => new FileSource(path, { size: 8, piece })).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { piece },
					message: `A file source takes a piece from 1 to ${PIECE_LIMIT} bytes; it received ${String(piece)}.`,
				}),
			)
		}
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

	it('fills a piece across multiple partial host reads in order', async () => {
		const reads = createRecorder<[offset: number, length: number, position: number, read: number]>()
		const source = new FileSource(path, {
			size: bytes.length,
			piece: 5,
			open: async (file, flags) => {
				const handle = await open(file, flags)
				const read = handle.read.bind(handle)
				return Object.defineProperty(handle, 'read', {
					value: async (buffer: Uint8Array, offset: number, length: number, position: number) => {
						const chunk = Math.min(2, length)
						const result = await read(buffer, offset, chunk, position)
						reads.handler(offset, length, position, result.bytesRead)
						return result
					},
				})
			},
		})
		expect(Array.from(await source.read(1, 7))).toStrictEqual([1, 2, 3, 4, 5, 6, 7])
		expect(reads.calls).toStrictEqual([
			[0, 5, 1, 2],
			[2, 3, 3, 2],
			[4, 1, 5, 1],
			[5, 2, 6, 2],
		])
	})

	it('rejects with SOURCE when a partial piece hits EOF before completion', async () => {
		const calls = createRecorder<[]>()
		const source = new FileSource(path, {
			size: bytes.length,
			piece: 4,
			open: async (file, flags) => {
				const handle = await open(file, flags)
				const read = handle.read.bind(handle)
				return Object.defineProperty(handle, 'read', {
					value: async (buffer: Uint8Array, offset: number, length: number, position: number) => {
						calls.handler()
						if (calls.count === 1) return read(buffer, offset, Math.min(2, length), position)
						return { bytesRead: 0, buffer }
					},
				})
			},
		})
		await expect(source.read(0, 4)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { offset: 0, length: 4, read: 2 },
		})
	})

	it('reads a pattern written past 2 GiB in under 5 seconds and removes the scratch file', async () => {
		const bigPath = join(scratch.path, 'past-2gib.bin')
		const offset = 2 ** 31 + 16
		const pattern = Uint8Array.of(0xde, 0xad, 0xbe, 0xef, 0x42, 0x99)
		const started = performance.now()
		try {
			const handle = await open(bigPath, 'w')
			try {
				await handle.write(pattern, 0, pattern.length, offset)
			} finally {
				await handle.close()
			}
			const source = new FileSource(bigPath, { size: offset + pattern.length })
			const actual = await source.read(offset, pattern.length)
			expect(Array.from(actual)).toStrictEqual(Array.from(pattern))
			expect(performance.now() - started).toBeLessThan(5_000)
		} finally {
			rmSync(bigPath, { force: true })
		}
	})
})
