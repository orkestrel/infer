import {
	createHTTPSource,
	HTTPSource,
	PIECE_LIMIT,
	readGGUF,
	readGGUFHeader,
	readGGUFTensor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildHandGGUF, createRangeFetch, HAND_FILE } from '../../../setup.js'

describe('HTTPSource', () => {
	const bytes = Uint8Array.from({ length: 64 }, (_, index) => index)
	const url = 'https://models.test/model.gguf'

	it('reads each range with one range request', async () => {
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, { size: bytes.length, fetch: fixture.fetch })
		expect(source.size).toBe(64)
		expect(Array.from(await source.read(10, 4))).toStrictEqual([10, 11, 12, 13])
		expect(Array.from(await source.read(63, 1))).toStrictEqual([63])
		expect(fixture.recorder.calls.map(([range]) => range)).toStrictEqual([
			'bytes=10-13',
			'bytes=63-63',
		])
	})

	it('reads a long range one range request per piece, in order, into one array', async () => {
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, { size: bytes.length, fetch: fixture.fetch, piece: 3 })
		expect(Array.from(await source.read(10, 8))).toStrictEqual([10, 11, 12, 13, 14, 15, 16, 17])
		expect(Array.from(await source.read(20, 3))).toStrictEqual([20, 21, 22])
		expect(fixture.recorder.calls.map(([range]) => range)).toStrictEqual([
			'bytes=10-12',
			'bytes=13-15',
			'bytes=16-17',
			'bytes=20-22',
		])
	})

	it('refuses a long read whose piece the server answers short with SOURCE, naming the piece', async () => {
		const source = new HTTPSource(url, {
			size: 64,
			fetch: createRangeFetch(bytes, { truncate: 1 }).fetch,
			piece: 4,
		})
		await expect(source.read(4, 8)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { offset: 4, length: 4 },
		})
	})

	it('refuses a piece that is not an integer from 1 to PIECE_LIMIT with ARGUMENT', () => {
		expect(new HTTPSource(url, { size: 64, piece: PIECE_LIMIT }).size).toBe(64)
		for (const piece of [0, 1.5, PIECE_LIMIT + 1]) {
			expect(() => new HTTPSource(url, { size: 64, piece })).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { piece },
					message: `An HTTP source takes a piece from 1 to ${PIECE_LIMIT} bytes; it received ${String(piece)}.`,
				}),
			)
		}
	})

	it('reads a GGUF header and a tensor over ranges', async () => {
		const file = buildHandGGUF(HAND_FILE)
		const source = new HTTPSource(url, { size: file.length, fetch: createRangeFetch(file).fetch })
		const header = await readGGUF(source)
		expect(header).toStrictEqual(readGGUFHeader(file))
		const [weights] = header.tensors
		if (weights === undefined) throw new Error('The hand file holds a tensor.')
		expect(Array.from(await readGGUFTensor(source, header, weights))).toStrictEqual([
			1, 2, 3, 4, 5, 6,
		])
	})

	it('sends the configured headers and replaces any range of theirs', async () => {
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, {
			size: bytes.length,
			fetch: fixture.fetch,
			headers: { authorization: 'Bearer token', Range: 'bytes=0-63' },
		})
		await source.read(1, 2)
		const [call] = fixture.recorder.calls
		expect(call?.[0]).toBe('bytes=1-2')
		expect(call?.[1].get('authorization')).toBe('Bearer token')
	})

	it('reads an empty range without a request', async () => {
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, { size: 64, fetch: fixture.fetch })
		expect((await source.read(64, 0)).length).toBe(0)
		expect(fixture.recorder.count).toBe(0)
	})

	it('refuses a range past its size with SOURCE and a malformed range with ARGUMENT, before any request', async () => {
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, { size: 64, fetch: fixture.fetch })
		await expect(source.read(60, 8)).rejects.toMatchObject({ code: 'SOURCE' })
		await expect(source.read(-1, 1)).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(fixture.recorder.count).toBe(0)
	})

	it('refuses an answer that is not exactly the requested range with SOURCE', async () => {
		for (const options of [
			{ ranges: false },
			{ expose: false },
			{ truncate: 1 },
			{ skew: 1 },
			{ status: 404 },
			{ status: 500 },
		]) {
			const source = new HTTPSource(url, {
				size: 64,
				fetch: createRangeFetch(bytes, options).fetch,
			})
			await expect(source.read(4, 8)).rejects.toMatchObject({ code: 'SOURCE' })
		}
		const resized = new HTTPSource(url, { size: 60, fetch: createRangeFetch(bytes).fetch })
		await expect(resized.read(0, 4)).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('refuses a request the host cannot send with SOURCE carrying the failure', async () => {
		const failure = new TypeError('Failed to fetch')
		const source = new HTTPSource(url, {
			size: 64,
			fetch: async () => {
				throw failure
			},
		})
		await expect(source.read(0, 1)).rejects.toMatchObject({ code: 'SOURCE', cause: failure })
	})

	it('rejects with ABORT for a signal aborted before or during the request', async () => {
		const source = new HTTPSource(url, {
			size: 64,
			fetch: createRangeFetch(bytes, { hold: true }).fetch,
		})
		await expect(source.read(0, 1, AbortSignal.abort())).rejects.toMatchObject({ code: 'ABORT' })
		const controller = new AbortController()
		const pending = source.read(0, 1, controller.signal)
		const reason = new Error('stop')
		controller.abort(reason)
		await expect(pending).rejects.toMatchObject({ code: 'ABORT', cause: reason })
	})

	it('refuses a size that is not a non-negative integer with ARGUMENT', () => {
		for (const size of [-1, 1.5, Number.NaN]) {
			expect(() => new HTTPSource(url, { size })).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { size },
					message: `An HTTP source takes a non-negative integer size; it received ${String(size)}.`,
				}),
			)
		}
	})

	it('reads ranges past 2 GiB (D130) with 64-bit safe Content-Range parsing and multi-piece reassembly', async () => {
		const totalSize = 3 * 2 ** 30 + 64
		const seenRanges: string[] = []
		const discovered = await createHTTPSource(url, {
			fetch: async (_input, init): Promise<Response> => {
				const rangeHeader = new Headers(init?.headers).get('range') ?? ''
				seenRanges.push(rangeHeader)
				const match = /^bytes=(\d+)-(\d+)$/u.exec(rangeHeader)
				if (!match) return new Response(null, { status: 416 })
				const first = Number(match[1])
				const last = Number(match[2])
				const payload = Uint8Array.from(
					{ length: last - first + 1 },
					(_, offset) => (first + offset) % 251,
				)
				return new Response(payload, {
					status: 206,
					headers: { 'content-range': `bytes ${first}-${last}/${totalSize}` },
				})
			},
		})
		expect(discovered.size).toBe(totalSize)
		const crossingOffset = 2 ** 31 - 16
		const crossing = await discovered.read(crossingOffset, 32)
		expect(Array.from(crossing)).toStrictEqual(
			Array.from({ length: 32 }, (_, index) => (crossingOffset + index) % 251),
		)
		const paged = new HTTPSource(url, {
			size: totalSize,
			piece: 16,
			fetch: async (_input, init): Promise<Response> => {
				const rangeHeader = new Headers(init?.headers).get('range') ?? ''
				seenRanges.push(rangeHeader)
				const match = /^bytes=(\d+)-(\d+)$/u.exec(rangeHeader)
				if (!match) return new Response(null, { status: 416 })
				const first = Number(match[1])
				const last = Number(match[2])
				const payload = Uint8Array.from(
					{ length: last - first + 1 },
					(_, offset) => (first + offset) % 251,
				)
				return new Response(payload, {
					status: 206,
					headers: { 'content-range': `bytes ${first}-${last}/${totalSize}` },
				})
			},
		})
		const tailOffset = 3 * 2 ** 30 + 16
		const tail = await paged.read(tailOffset, 48)
		expect(Array.from(tail)).toStrictEqual(
			Array.from({ length: 48 }, (_, index) => (tailOffset + index) % 251),
		)
		expect(seenRanges).toStrictEqual([
			'bytes=0-0',
			`bytes=${crossingOffset}-${crossingOffset + 31}`,
			`bytes=${tailOffset}-${tailOffset + 15}`,
			`bytes=${tailOffset + 16}-${tailOffset + 31}`,
			`bytes=${tailOffset + 32}-${tailOffset + 47}`,
		])
	})
})
