import { LearnError, MemorySource, PIECE_LIMIT } from '@src/core'
import {
	createFileSource,
	createNodeThreadHost,
	createRangeHandler,
	NodeThreadHost,
} from '@src/server'
import { createScratch } from '@orkestrel/test/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'

describe('createFileSource', () => {
	const scratch = createScratch()

	afterAll(() => {
		scratch.destroy()
	})

	it('creates a source sized to the file', async () => {
		const path = join(scratch.path, 'model.bin')
		writeFileSync(path, Uint8Array.of(9, 8, 7))
		const source = await createFileSource(path)
		expect(source.size).toBe(3)
		expect(Array.from(await source.read(1, 2))).toStrictEqual([8, 7])
	})

	it('rejects a missing path and a directory with SOURCE', async () => {
		await expect(createFileSource(join(scratch.path, 'absent.bin'))).rejects.toMatchObject({
			code: 'SOURCE',
		})
		const directory = join(scratch.path, 'folder')
		mkdirSync(directory, { recursive: true })
		await expect(createFileSource(directory)).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('rejects with ABORT for an aborted signal', async () => {
		await expect(
			createFileSource(scratch.path, { signal: AbortSignal.abort() }),
		).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it('rejects a failed stat with ABORT and the caller reason when the signal aborts in flight, and SOURCE under a live one', async () => {
		const reason = new LearnError('The caller stopped.', { code: 'FORMAT' })
		const controller = new AbortController()
		const created = createFileSource(join(scratch.path, 'absent.bin'), {
			signal: controller.signal,
		})
		controller.abort(reason)
		await expect(created).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		await expect(
			createFileSource(join(scratch.path, 'absent.bin'), { signal: new AbortController().signal }),
		).rejects.toMatchObject({ code: 'SOURCE' })
	})
})

describe('createRangeHandler', () => {
	const source = new MemorySource(Uint8Array.of(9, 8, 7))

	it('answers requests through the source with the headers it copied at creation', async () => {
		const headers = { 'x-probe': 'first' }
		const handler = createRangeHandler({ source, headers })
		headers['x-probe'] = 'second'
		const response = await handler(
			new Request('http://127.0.0.1/model.bin', { headers: { range: 'bytes=1-2' } }),
		)
		expect(response.status).toBe(206)
		expect(response.headers.get('x-probe')).toBe('first')
		expect(Array.from(new Uint8Array(await response.arrayBuffer()))).toStrictEqual([8, 7])
	})

	it('refuses a piece that is not an integer from 1 to PIECE_LIMIT with ARGUMENT', () => {
		for (const piece of [0, 1.5, PIECE_LIMIT + 1]) {
			expect(() => createRangeHandler({ source, piece })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { piece } }),
			)
		}
	})
})

describe('server factories', () => {
	it('creates a worker_threads host of the size asked for', () => {
		const host = createNodeThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(NodeThreadHost)
		expect(host.size).toBe(3)
	})
})
