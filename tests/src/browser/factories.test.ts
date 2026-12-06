import { createIndexedDBDatabase } from '@orkestrel/indexeddb'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	CACHE_STORES,
	CachedSource,
	createCachedSource,
	createGraphicsWorker,
	createWebThreadHost,
	createWorkerForward,
	GraphicsWorker,
	WebThreadHost,
	WorkerForward,
} from '@src/browser'
import {
	createBackbone,
	createGraphicsBackward,
	createGraphicsForward,
	createSerialExecutor,
	digestBytes,
	GraphicsBackward,
	GraphicsForward,
	HTTPSource,
	resolveGraphicsDevice,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyBase, createBackboneOptions, createRangeFetch } from '../../setup.js'

// The factory's refusal of a page with no `navigator.gpu` is not driven here: every page this
// project's browser runs offers WebGPU, and replacing the platform's `gpu` member would test a fake.
describe('browser factories', () => {
	it('creates a Web Worker host of the size asked for', () => {
		const host = createWebThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(WebThreadHost)
		expect(host.size).toBe(3)
	})

	it('creates a graphics forward over the page adapter, which predicts a full row of logits', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward({
			...options,
			request: { powerPreference: 'high-performance' },
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(GraphicsForward)
		const logits = await forward.predict({ sequence: [3, 0, 5], past: 0, check: () => undefined })
		expect(logits.length).toBe(options.context.architecture.vocabulary)
		expect(logits.every(Number.isFinite)).toBe(true)
	})

	it('rejects with DEVICE when the limits asked for pass the adapter limits', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		await expect(
			createGraphicsForward({
				...options,
				limits: { buffer: 2 * adapter.limits.maxBufferSize },
			}),
		).rejects.toMatchObject({ code: 'DEVICE' })
	})

	it('rejects with ABORT when its signal has aborted, before it requests an adapter', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const controller = new AbortController()
		controller.abort()
		await expect(createGraphicsForward(options, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it('creates a cached source a backbone loads through twice, the second load sending no range request', async () => {
		const name = 'cache-backbone'
		onTestFinished(() => createIndexedDBDatabase({ name, stores: CACHE_STORES }).drop())
		const base = buildTinyBase()
		const fixture = createRangeFetch(base)
		const upstream = new HTTPSource('https://example.com/base.gguf', {
			size: base.length,
			fetch: fixture.fetch,
		})
		const options = { key: 'base.gguf', name, piece: 256 }
		const loads = createRecorder<[bytes: number, size: number]>()
		const source = createCachedSource(upstream, options)
		expect(source).toBeInstanceOf(CachedSource)
		const first = await createBackbone(source, {
			executor: createSerialExecutor(),
			on: { load: loads.handler },
		})
		onTestFinished(() => first.destroy())
		expect(fixture.recorder.count).toBe(Math.ceil(base.length / 256))
		expect(loads.calls.at(-1)).toStrictEqual([base.length, base.length])
		const second = await createBackbone(createCachedSource(upstream, options), {
			executor: createSerialExecutor(),
		})
		onTestFinished(() => second.destroy())
		expect(fixture.recorder.count).toBe(Math.ceil(base.length / 256))
		expect(second.digest).toBe(first.digest)
		expect(first.digest).toBe(await digestBytes(base))
	})

	it('creates a GraphicsWorker host and a GraphicsBackward training engine', async () => {
		const channel = new MessageChannel()
		const host = createGraphicsWorker(channel.port1)
		expect(host).toBeInstanceOf(GraphicsWorker)
		channel.port1.close()
		channel.port2.close()

		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		expect(backward).toBeInstanceOf(GraphicsBackward)
		await backward.configure({ mode: 'adapter', adapter: { rank: 2, alpha: 4 } })
		const reading = await backward.accumulate({ tokens: Uint32Array.of(3, 0, 5, 2), prompt: 2 })
		expect(reading.count).toBe(2)
		expect(Number.isFinite(reading.loss)).toBe(true)
	})

	it('creates a WorkerForward off-main-thread WebGPU proxy and refuses options.device with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const borrowed = await adapter.requestDevice()
		onTestFinished(() => borrowed.destroy())
		await expect(
			Reflect.apply(createWorkerForward, undefined, [{ ...options, device: borrowed }]),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
		const forward = await createWorkerForward(options)
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(WorkerForward)
		const logits = await forward.predict({ sequence: [3, 0, 5], past: 0, check: () => undefined })
		expect(logits.length).toBe(options.context.architecture.vocabulary)
		expect(logits.every(Number.isFinite)).toBe(true)

		const [resolved, owned, languages] = await resolveGraphicsDevice(
			{ device: borrowed },
			'The graphics forward',
		)
		expect(resolved).toBe(borrowed)
		expect(owned).toBe(false)
		expect(languages).toBe(navigator.gpu.wgslLanguageFeatures)
	})
})
