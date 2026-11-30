import {
	createBackbone,
	createKernelForward,
	createSerialExecutor,
	LearnError,
	MemorySource,
	PIECE_LIMIT,
} from '@src/core'
import {
	createFileSource,
	createForwardWorker,
	createNodeThreadHost,
	createRangeHandler,
	createThreadForward,
	ForwardWorker,
	NodeThreadHost,
	ThreadForward,
} from '@src/server'
import { requireValue } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { MessageChannel } from 'node:worker_threads'
import { afterAll, describe, expect, it, onTestFinished } from 'vitest'
import { matchesBits } from '../../setup.js'
import {
	buildForwardBases,
	FORWARD_EMPTY_ENTRY,
	FORWARD_ENTRY,
	FORWARD_SILENT_ENTRY,
	loadRecordedBackbone,
	loadThreadBackbone,
} from '../../setupServer.js'

const [LLAMA] = buildForwardBases()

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

describe('createThreadForward', () => {
	it('rejects a context over a memory that is not shared with ARGUMENT, before it starts a worker', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createSerialExecutor()
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({ ...options, address: FORWARD_SILENT_ENTRY, timeout: 60_000 }),
		).rejects.toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('shared memory') })
	})

	it('rejects a start bound that is no positive integer with ARGUMENT, and an aborted signal with ABORT', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		await expect(createThreadForward({ ...options, timeout: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			createThreadForward({ ...options, address: FORWARD_SILENT_ENTRY }, AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('rejects a worker that never answers its setup with THREAD at its start bound', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({ ...options, address: FORWARD_SILENT_ENTRY, timeout: 500 }),
		).rejects.toMatchObject({ code: 'THREAD', context: { timeout: 500 } })
	})

	it('rejects a module that exports no createForwardWorker with THREAD, naming the address option', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({ ...options, address: FORWARD_EMPTY_ENTRY }),
		).rejects.toMatchObject({ code: 'THREAD', message: expect.stringContaining('address option') })
	})

	it("creates a thread forward over the fixture entry that predicts the serial CPU half's bits", async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		const forward = await createThreadForward({
			...options,
			address: FORWARD_ENTRY,
			host: { size: 2 },
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(ThreadForward)
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		const logits = await forward.predict({ sequence: [263, 0, 5], past: 0, check: () => undefined })
		expect(matchesBits(logits, await lone.predict([263, 0, 5]))).toBe(true)
	})
})

describe('createForwardWorker', () => {
	it('creates the worker side of a thread forward over a port', () => {
		const channel = new MessageChannel()
		onTestFinished(() => {
			channel.port1.close()
			channel.port2.close()
		})
		expect(createForwardWorker(channel.port1)).toBeInstanceOf(ForwardWorker)
	})
})
