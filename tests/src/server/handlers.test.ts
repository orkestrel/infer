import type { LoopbackInterface } from '@orkestrel/test/server'
import { createHTTPSource, HTTPSource, InferError } from '@src/core'
import { createFileSource, createRangeHandler, RANGE_PIECE, serveRange } from '@src/server'
import { requireValue, waitForDelay } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { executeSync } from '@orkestrel/process/server'
import { statSync, truncateSync, writeFileSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { createRecordingSource } from '../../setup.js'
import { serveLoopback } from '../../setupServer.js'

const bytes = Uint8Array.from({ length: 100 }, (_, index) => index)
const address = 'http://127.0.0.1/model.gguf'

describe('serveRange', () => {
	const { source } = createRecordingSource(bytes)

	it('answers a satisfiable range with 206, the exact bytes, and their headers', async () => {
		for (const [range, first, last] of [
			['bytes=0-0', 0, 0],
			['bytes=10-19', 10, 19],
			['bytes=99-99', 99, 99],
			['bytes=90-', 90, 99],
			['bytes=-5', 95, 99],
			['bytes=95-500', 95, 99],
		] as const) {
			const response = await serveRange(new Request(address, { headers: { range } }), { source })
			expect(response.status).toBe(206)
			expect(response.headers.get('content-range')).toBe(`bytes ${first}-${last}/100`)
			expect(response.headers.get('content-length')).toBe(String(last - first + 1))
			expect(response.headers.get('accept-ranges')).toBe('bytes')
			expect(response.headers.get('content-type')).toBe('application/octet-stream')
			expect(Array.from(new Uint8Array(await response.arrayBuffer()))).toStrictEqual(
				Array.from(bytes.subarray(first, last + 1)),
			)
		}
	})

	it('answers an unsatisfiable range with 416 and the size, reading nothing', async () => {
		const recording = createRecordingSource(bytes)
		for (const range of ['bytes=100-', 'bytes=200-300', 'bytes=-0']) {
			const response = await serveRange(new Request(address, { headers: { range } }), {
				source: recording.source,
			})
			expect(response.status).toBe(416)
			expect(response.headers.get('content-range')).toBe('bytes */100')
			expect(response.headers.get('content-length')).toBe('0')
			expect(response.headers.get('accept-ranges')).toBe('bytes')
			expect((await response.arrayBuffer()).byteLength).toBe(0)
		}
		expect(recording.recorder.count).toBe(0)
	})

	it('answers the whole file with 200 for no range and for one it ignores', async () => {
		for (const headers of [
			{},
			{ range: 'bytes=0-1, 4-5' },
			{ range: 'items=0-1' },
			{ range: 'bytes=9-2' },
		]) {
			const response = await serveRange(new Request(address, { headers }), { source })
			expect(response.status).toBe(200)
			expect(response.headers.get('content-range')).toBeNull()
			expect(response.headers.get('content-length')).toBe('100')
			expect(response.headers.get('accept-ranges')).toBe('bytes')
			expect(new Uint8Array(await response.arrayBuffer())).toStrictEqual(bytes)
		}
	})

	it('answers an empty file with 200 and no bytes, and a range of it with 416', async () => {
		const empty = createRecordingSource(new Uint8Array(0)).source
		const whole = await serveRange(new Request(address), { source: empty })
		expect(whole.status).toBe(200)
		expect(whole.headers.get('content-length')).toBe('0')
		expect((await whole.arrayBuffer()).byteLength).toBe(0)
		const ranged = await serveRange(new Request(address, { headers: { range: 'bytes=0-0' } }), {
			source: empty,
		})
		expect(ranged.status).toBe(416)
		expect(ranged.headers.get('content-range')).toBe('bytes */0')
	})

	it('answers a HEAD request with the whole file headers and no body, ignoring the range', async () => {
		const recording = createRecordingSource(bytes)
		const response = await serveRange(
			new Request(address, { method: 'HEAD', headers: { range: 'bytes=0-3' } }),
			{ source: recording.source },
		)
		expect(response.status).toBe(200)
		expect(response.headers.get('content-length')).toBe('100')
		expect(response.body).toBeNull()
		expect(recording.recorder.count).toBe(0)
	})

	it('streams one source read per piece, in order', async () => {
		const recording = createRecordingSource(bytes)
		const response = await serveRange(new Request(address, { headers: { range: 'bytes=5-29' } }), {
			source: recording.source,
			piece: 10,
		})
		expect(new Uint8Array(await response.arrayBuffer())).toStrictEqual(bytes.slice(5, 30))
		expect(recording.recorder.calls).toStrictEqual([
			[5, 10],
			[15, 10],
			[25, 5],
		])
	})

	it('reads one megabyte piece at a time, in order, for a whole file whose options name no piece', async () => {
		const file = Uint8Array.from({ length: 2 * RANGE_PIECE + 1 }, (_, index) => index % 251)
		const recording = createRecordingSource(file)
		const response = await serveRange(new Request(address), { source: recording.source })
		expect(response.status).toBe(200)
		expect(Buffer.from(await response.arrayBuffer()).equals(file)).toBe(true)
		expect(RANGE_PIECE).toBe(1_048_576)
		expect(recording.recorder.calls).toStrictEqual([
			[0, 1_048_576],
			[1_048_576, 1_048_576],
			[2_097_152, 1],
		])
	})

	it('reads a piece only as its consumer asks for the body, so an answer holds no more than the piece it gave and the one it queued', async () => {
		const file = Uint8Array.from({ length: 5 * RANGE_PIECE }, (_, index) => index % 251)
		const recording = createRecordingSource(file)
		const response = await serveRange(new Request(address), { source: recording.source })
		const reader = requireValue(response.body, 'the body').getReader()
		const first = await reader.read()
		// No event ends a read the body does not make, so the wait gives a read ahead 50 ms to land.
		await waitForDelay(50)
		const taken = recording.recorder.calls.length
		await reader.cancel()
		expect(first.value?.byteLength).toBe(RANGE_PIECE)
		expect(taken).toBeLessThanOrEqual(2)
		expect(recording.recorder.calls.slice(0, 1)).toStrictEqual([[0, RANGE_PIECE]])
		expect(recording.recorder.calls.length).toBeLessThan(5)
	})

	it("reads megabyte pieces from a range's first byte when its options name no piece", async () => {
		const file = Uint8Array.from({ length: 2 * RANGE_PIECE + 1 }, (_, index) => index % 251)
		const recording = createRecordingSource(file)
		const response = await serveRange(
			new Request(address, { headers: { range: 'bytes=1048570-2097151' } }),
			{ source: recording.source },
		)
		expect(response.status).toBe(206)
		expect(
			Buffer.from(await response.arrayBuffer()).equals(file.subarray(1_048_570, 2_097_152)),
		).toBe(true)
		expect(recording.recorder.calls).toStrictEqual([
			[1_048_570, 1_048_576],
			[2_097_146, 6],
		])
	})

	it('adds the configured headers to every answer, a content type among them replacing the default', async () => {
		const headers = {
			'content-type': 'model/gguf',
			'cross-origin-resource-policy': 'cross-origin',
			'access-control-allow-origin': '*',
			'access-control-expose-headers': 'Content-Range, Content-Length',
			'content-length': '7',
		}
		for (const range of ['bytes=0-1', 'bytes=500-', 'items=0-1']) {
			const response = await serveRange(new Request(address, { headers: { range } }), {
				source,
				headers,
			})
			expect(response.headers.get('content-type')).toBe('model/gguf')
			expect(response.headers.get('cross-origin-resource-policy')).toBe('cross-origin')
			expect(response.headers.get('access-control-allow-origin')).toBe('*')
			expect(response.headers.get('access-control-expose-headers')).toBe(
				'Content-Range, Content-Length',
			)
			// The computed length replaces a configured one.
			expect(response.headers.get('content-length')).not.toBe('7')
		}
	})

	it('errors the body when a source read fails', async () => {
		const failure = new InferError('The disk failed.', { code: 'SOURCE' })
		const response = await serveRange(new Request(address), {
			source: {
				size: 4,
				read: async () => {
					throw failure
				},
			},
		})
		expect(response.status).toBe(200)
		await expect(response.arrayBuffer()).rejects.toBe(failure)
	})
})

describe('serveRange via createRangeHandler over a listening socket', () => {
	const scratch = createScratch()
	const path = join(scratch.path, 'model.gguf')
	// The file's length passes 2^32 and its marked bytes sit past that offset.
	const size = 2 ** 32 + 2 ** 20
	const mark = 2 ** 32 + 100
	const marked = Uint8Array.from({ length: 64 }, (_, index) => 255 - index)
	const head = Uint8Array.from({ length: 64 }, (_, index) => index + 1)
	const loopbacks: LoopbackInterface[] = []

	beforeAll(async () => {
		writeFileSync(path, '')
		// NTFS allocates a truncated file's whole length unless `fsutil` flags it sparse first.
		executeSync({ file: 'fsutil', arguments: ['sparse', 'setflag', path] }, { strict: false })
		truncateSync(path, size)
		const handle = await open(path, 'r+')
		try {
			await handle.write(head, 0, head.length, 0)
			await handle.write(marked, 0, marked.length, mark)
			await handle.write(head, 0, head.length, size - head.length)
		} finally {
			await handle.close()
		}
		const file = await createFileSource(path)
		loopbacks.push(
			await serveLoopback(
				createRangeHandler({
					source: file,
					piece: 7,
					headers: {
						'cross-origin-resource-policy': 'cross-origin',
						'access-control-allow-origin': '*',
						'access-control-expose-headers': 'Content-Range, Content-Length',
					},
				}),
			),
		)
	})

	afterAll(async () => {
		await Promise.all(loopbacks.map((loopback) => loopback.destroy()))
		scratch.destroy()
	})

	it('reads through HTTPSource the bytes FileSource reads at the first, last, boundary, and large ranges', async () => {
		expect(statSync(path).blocks * 512).toBeLessThan(2 ** 22)
		const url = `${loopbacks[0]?.url}/model.gguf`
		const file = await createFileSource(path)
		const remote = await createHTTPSource(url)
		const pieced = new HTTPSource(url, { size: remote.size, piece: 16 })
		expect(remote.size).toBe(size)
		for (const [offset, length] of [
			[0, 1],
			[size - 1, 1],
			[6, 2],
			[7, 7],
			[15, 2],
			[5, 50],
			[mark, marked.length],
			[mark - 3, 10],
		] as const) {
			const expected = await file.read(offset, length)
			expect(await remote.read(offset, length)).toStrictEqual(expected)
			expect(await pieced.read(offset, length)).toStrictEqual(expected)
		}
		expect(await remote.read(mark, 4)).toStrictEqual(marked.slice(0, 4))
	})

	it('exposes the cross-origin headers a cross-origin isolated page needs', async () => {
		const response = await fetch(`${loopbacks[0]?.url}/model.gguf`, {
			headers: { range: 'bytes=0-3', origin: 'http://page.example' },
		})
		expect(response.status).toBe(206)
		expect(response.headers.get('cross-origin-resource-policy')).toBe('cross-origin')
		expect(response.headers.get('access-control-allow-origin')).toBe('*')
		expect(response.headers.get('access-control-expose-headers')).toBe(
			'Content-Range, Content-Length',
		)
		expect(response.headers.get('content-range')).toBe(`bytes 0-3/${size}`)
		expect(response.headers.get('content-length')).toBe('4')
		expect(new Uint8Array(await response.arrayBuffer())).toStrictEqual(head.slice(0, 4))
	})

	it('is refused by HTTPSource when a handler answers the whole body to a ranged request', async () => {
		const handler = createRangeHandler({ source: createRecordingSource(bytes).source })
		// The control: the same handler never sees the range, so it answers the whole body.
		const loopback = await serveLoopback((request) => handler(new Request(request.url)))
		loopbacks.push(loopback)
		const remote = new HTTPSource(`${loopback.url}/model.gguf`, { size: bytes.length })
		await expect(remote.read(10, 4)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { offset: 10, length: 4, status: 200 },
		})
	})
})
