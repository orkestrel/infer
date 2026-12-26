import {
	createBackbone,
	createKernelForward,
	createSerialExecutor,
	createThreadExecutor,
	InferError,
	MemorySource,
	PIECE_LIMIT,
	PortForward,
} from '@src/core'
import {
	createFileSource,
	createNodeThreadHost,
	createRangeHandler,
	createThreadForward,
	NodeThreadHost,
	RANGE_PIECE,
} from '@src/server'
import { requireValue } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it, onTestFinished } from 'vitest'
import { createRecordingSource, matchesBits } from '../../setup.js'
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
		const reason = new InferError('The caller stopped.', { code: 'FORMAT' })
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

	it('serves a whole file in megabyte source reads, in order, for options that name no piece', async () => {
		const file = Uint8Array.from({ length: 2 * RANGE_PIECE + 1 }, (_, index) => index % 251)
		const recording = createRecordingSource(file)
		const handler = createRangeHandler({ source: recording.source })
		const response = await handler(new Request('http://127.0.0.1/model.bin'))
		expect(response.status).toBe(200)
		expect(Buffer.from(await response.arrayBuffer()).equals(file)).toBe(true)
		expect(recording.recorder.calls).toStrictEqual([
			[0, 1_048_576],
			[1_048_576, 1_048_576],
			[2_097_152, 1],
		])
	})

	it('still reads the piece its options name, PIECE_LIMIT among them', async () => {
		const recording = createRecordingSource(Uint8Array.from({ length: 100 }, (_, index) => index))
		const whole = createRangeHandler({ source: recording.source, piece: PIECE_LIMIT })
		await (await whole(new Request('http://127.0.0.1/model.bin'))).arrayBuffer()
		const cut = createRangeHandler({ source: recording.source, piece: 40 })
		await (await cut(new Request('http://127.0.0.1/model.bin'))).arrayBuffer()
		expect(recording.recorder.calls).toStrictEqual([
			[0, 100],
			[0, 40],
			[40, 40],
			[80, 20],
		])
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

describe('createThreadForward', { timeout: 30_000 }, () => {
	it("creates a thread forward over an unshared serial executor memory that predicts the serial CPU half's bits", async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createSerialExecutor()
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		expect(options.context.memory.buffer).not.toBeInstanceOf(SharedArrayBuffer)
		const forward = await createThreadForward({
			...options,
			address: FORWARD_ENTRY,
			host: { size: 1 },
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		const logits = await forward.predict({ sequence: [263, 0, 5], past: 0, check: () => undefined })
		expect(matchesBits(logits, await lone.predict([263, 0, 5]))).toBe(true)
	})

	it('rejects a start bound that is no positive integer and a pager with ARGUMENT, and an aborted signal with ABORT', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: (forwardOptions) =>
				Promise.resolve(createKernelForward({ ...forwardOptions, executor })),
		})
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({ context: options.context, weights: options.weights, timeout: 0 }),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			Reflect.apply(createThreadForward, undefined, [
				{ context: options.context, weights: options.weights, pager: { stage: () => undefined } },
			]),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'pager' } })
		await expect(
			createThreadForward(
				{ context: options.context, weights: options.weights, address: FORWARD_SILENT_ENTRY },
				AbortSignal.abort(),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('rejects a worker that never answers its setup with THREAD at its start bound', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: (forwardOptions) =>
				Promise.resolve(createKernelForward({ ...forwardOptions, executor })),
		})
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({
				context: options.context,
				weights: options.weights,
				address: FORWARD_SILENT_ENTRY,
				timeout: 500,
			}),
		).rejects.toMatchObject({ code: 'THREAD', context: { timeout: 500 } })
	})

	it('rejects a module that exports no createForwardWorker with THREAD, naming the address option', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: (forwardOptions) =>
				Promise.resolve(createKernelForward({ ...forwardOptions, executor })),
		})
		onTestFinished(() => backbone.destroy())
		await expect(
			createThreadForward({
				context: options.context,
				weights: options.weights,
				address: FORWARD_EMPTY_ENTRY,
			}),
		).rejects.toMatchObject({ code: 'THREAD', message: expect.stringContaining('address option') })
	})

	it('keeps the bootstrap fault when the worker exits before the channel delivers its message', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: (forwardOptions) =>
				Promise.resolve(createKernelForward({ ...forwardOptions, executor })),
		})
		onTestFinished(() => backbone.destroy())
		const pending = createThreadForward({
			context: options.context,
			weights: options.weights,
			address: FORWARD_EMPTY_ENTRY,
		})
		Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 250)
		await expect(pending).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('address option'),
		})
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
		expect(forward).toBeInstanceOf(PortForward)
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
