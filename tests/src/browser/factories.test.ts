import { createIndexedDBDatabase } from '@orkestrel/indexeddb'
import { pickDefined } from '@orkestrel/contract'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	CACHE_STORES,
	CachedSource,
	createCachedSource,
	createWebThreadHost,
	createWorkerForward,
	readDevice,
	WebThreadHost,
	WORKER_BOOTSTRAP,
} from '@src/browser'
import {
	compileKernel,
	createBackbone,
	createForwardWorker,
	createGraphicsBackward,
	createGraphicsForward,
	createSerialExecutor,
	createSharedBackbone,
	createSharedWeights,
	digestBytes,
	ForwardWorker,
	GraphicsBackward,
	GraphicsForward,
	HTTPSource,
	KernelForward,
	MEMORY_PAGE,
	MemorySource,
	planPassBanks,
	PortForward,
	resolveGraphicsDevice,
	UPLOAD_CHUNK,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildFixtureTokens,
	buildFixtureTypes,
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	createRangeFetch,
	matchesBits,
	PASS_BLOCK_TOKENS,
	pickGraphicsForwardInput,
	TINY_HYBRID_LIMIT,
} from '../../setup.js'
import { openPassDevice, recordDevice } from '../../setupBrowser.js'

// The factory's refusal of a page with no `navigator.gpu` is not driven here: every page this
// project's browser runs offers WebGPU, and replacing the platform's `gpu` member would test a fake.
describe('browser factories', () => {
	it('creates a Web Worker host of the size asked for', () => {
		const host = createWebThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(WebThreadHost)
		expect(host.size).toBe(3)
	})

	it('holds a bootstrap that imports the module, names createForwardWorker, and posts a THREAD fault', () => {
		expect(WORKER_BOOTSTRAP).toContain('import(address)')
		expect(WORKER_BOOTSTRAP).toContain('createForwardWorker')
		expect(WORKER_BOOTSTRAP).toContain("code: 'THREAD'")
	})

	it('creates a graphics forward over the page adapter, which predicts a full row of logits', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(
			pickGraphicsForwardInput({
				...options,
				request: { powerPreference: 'high-performance' },
			}),
		)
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
			createGraphicsForward(
				pickGraphicsForwardInput({
					...options,
					limits: { buffer: 2 * adapter.limits.maxBufferSize },
				}),
			),
		).rejects.toMatchObject({ code: 'DEVICE' })
	})

	it('rejects with ABORT when its signal has aborted, before it requests an adapter', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const controller = new AbortController()
		controller.abort()
		await expect(
			createGraphicsForward(pickGraphicsForwardInput(options), controller.signal),
		).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	// A cap one embedding matrix fits splits the tiny base's weights over several banks.
	it('stops the upload at the segment in flight and rejects with ABORT when its signal aborts during the upload, leaving a borrowed device alive', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice()
		onTestFinished(() => device.destroy())
		const controller = new AbortController()
		const reports = createRecorder<readonly [bytes: number, size: number]>()
		await expect(
			createGraphicsForward(
				{
					...pickGraphicsForwardInput({ ...options, device }),
					cap: 17_000,
					progress: (bytes, size) => {
						reports.handler(bytes, size)
						controller.abort()
					},
				},
				controller.signal,
			),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(reports.count).toBe(1)
		const [bytes, size] = requireValue(reports.calls[0], 'the one report')
		expect(bytes).toBeLessThan(size)
		const forward = await createGraphicsForward(pickGraphicsForwardInput({ ...options, device }))
		onTestFinished(() => forward.destroy())
		const logits = await forward.predict({ sequence: [3, 0, 5], past: 0, check: () => undefined })
		expect(logits.every(Number.isFinite)).toBe(true)
	})

	it('queues no write after its signal aborts inside progress on a bank longer than one segment', async () => {
		const tokens = buildFixtureTokens()
		const types = buildFixtureTypes()
		const options = await createBackboneOptions(
			buildTinyHybridBase(
				13,
				40_000,
				[
					[
						'tokenizer.ggml.tokens',
						{
							encoding: 'array',
							element: 'string',
							value: Array.from({ length: 40_000 }, (_, id) => tokens[id] ?? `token${id}`),
						},
					],
					[
						'tokenizer.ggml.token_type',
						{
							encoding: 'array',
							element: 'int32',
							value: Array.from({ length: 40_000 }, (_, id) => types[id] ?? 1),
						},
					],
				],
				'F32',
			),
			TINY_HYBRID_LIMIT,
		)
		await options.executor.destroy()
		const { device, limits } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const [bank] = planPassBanks(options.weights, limits)
		const { start, end } = requireValue(bank, 'the first bank')
		expect(end - start).toBeGreaterThan(UPLOAD_CHUNK)
		const { writes } = recordDevice(device)
		const controller = new AbortController()
		const queued = createRecorder<readonly [count: number]>()
		await expect(
			createGraphicsForward(
				{
					...pickGraphicsForwardInput({ ...options, device }),
					progress: () => {
						controller.abort()
						queued.handler(writes.count)
					},
				},
				controller.signal,
			),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(queued.count).toBe(1)
		expect(writes.count).toBe(queued.calls[0]?.[0])
	})

	it.for([
		['microtask', queueMicrotask],
		['task', setTimeout],
	] as const)(
		'rejects with ABORT when its signal aborts one %s after the last progress report, on a device it owns',
		async ([, defer]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const controller = new AbortController()
			await expect(
				createGraphicsForward(
					{
						...pickGraphicsForwardInput(options),
						progress: (bytes, size) => {
							if (bytes === size) defer(() => controller.abort())
						},
					},
					controller.signal,
				),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(controller.signal.aborted).toBe(true)
		},
	)

	it('emits upload after the last load event through createBackbone', async () => {
		const events = createRecorder<readonly [name: string, bytes: number, size: number]>()
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			limit: 12,
			on: {
				load: (bytes, size) => events.handler('load', bytes, size),
				upload: (bytes, size) => events.handler('upload', bytes, size),
			},
			forward: (options, signal, progress) =>
				createGraphicsForward({ ...options, cap: 17_000, ...pickDefined({ progress }) }, signal),
		})
		onTestFinished(() => backbone.destroy())
		const names = events.calls.map(([name]) => name)
		const uploads = events.calls.filter(([name]) => name === 'upload')
		expect(uploads.length).toBeGreaterThan(1)
		expect(names.indexOf('upload')).toBe(names.lastIndexOf('load') + 1)
		const size = requireValue(uploads.at(-1), 'the last upload')[2]
		expect(uploads.at(-1)).toStrictEqual(['upload', size, size])
		expect(uploads.filter(([, bytes]) => bytes === size).length).toBe(1)
	})

	it('emits upload for each bind through createSharedBackbone', async () => {
		const shared = await createSharedWeights(new MemorySource(buildTinyBase()), {
			slots: 2,
			limit: 12,
		})
		for (const slot of [0, 1]) {
			const uploads = createRecorder<readonly [bytes: number, size: number]>()
			const backbone = await createSharedBackbone(shared, {
				slot,
				executor: createSerialExecutor(),
				on: { upload: uploads.handler },
				forward: (options, signal, progress) =>
					createGraphicsForward({ ...options, ...pickDefined({ progress }) }, signal),
			})
			onTestFinished(() => backbone.destroy())
			const [, size = 0] = requireValue(uploads.calls.at(-1), 'the last upload')
			expect(size).toBeGreaterThan(0)
			expect(uploads.calls.at(-1)).toStrictEqual([size, size])
		}
	})

	it("exposes the forward's device reading on the backbone and leaves it out over a CPU forward", async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const graphics = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			limit: 12,
			forward: createGraphicsForward,
		})
		onTestFinished(() => graphics.destroy())
		const { vendor, architecture, tier } = readDevice(adapter)
		expect(graphics.device).toMatchObject({ vendor, architecture, tier })
		const kernel = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			limit: 12,
		})
		onTestFinished(() => kernel.destroy())
		expect(kernel.device).toBeUndefined()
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

	it('creates a ForwardWorker host and a GraphicsBackward training engine', async () => {
		const channel = new MessageChannel()
		const host = createForwardWorker({
			port: {
				postMessage: (message, list) => channel.port1.postMessage(message, list ?? []),
				addEventListener: (type, listener) => channel.port1.addEventListener(type, listener),
				removeEventListener: (type, listener) => channel.port1.removeEventListener(type, listener),
				start: () => channel.port1.start(),
				close: () => channel.port1.close(),
			},
		})
		expect(host).toBeInstanceOf(ForwardWorker)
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

	it.for([
		['the default rung', {}],
		['the forced graphics rung', { runtime: 'graphics' }],
	] as const)(
		'creates a PortForward on %s that predicts the main-thread logits bit for bit with zero main-thread adapter requests',
		async ([, extra]) => {
			const base = buildTinyBase()
			const mainOpts = await createBackboneOptions(base, 12)
			await mainOpts.executor.destroy()
			const reference = await createGraphicsForward(pickGraphicsForwardInput(mainOpts))
			onTestFinished(() => reference.destroy())
			const workerOpts = await createBackboneOptions(base, 12)
			await workerOpts.executor.destroy()
			// The recorder wraps the page's adapter request only after the reference forward has made its own.
			const request = navigator.gpu.requestAdapter.bind(navigator.gpu)
			const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: (req?: GPURequestAdapterOptions) => {
					mainGpuCalls.handler(req)
					return request(req)
				},
			})
			onTestFinished(() => {
				Object.defineProperty(navigator.gpu, 'requestAdapter', {
					configurable: true,
					value: request,
				})
			})
			const forward = await createWorkerForward({
				context: workerOpts.context,
				weights: workerOpts.weights,
				...extra,
			})
			onTestFinished(() => forward.destroy())
			expect(forward).toBeInstanceOf(PortForward)
			const expected = await reference.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => undefined,
			})
			const logits = await forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => undefined,
			})
			expect(logits.length).toBe(workerOpts.context.architecture.vocabulary)
			expect(logits.every(Number.isFinite)).toBe(true)
			expect(matchesBits(expected, logits)).toBe(true)
			expect(mainGpuCalls.count).toBe(0)
		},
	)

	it('creates a PortForward on the threaded kernel rung over shared memory that predicts the strict CPU forward bit for bit with zero main-thread adapter requests', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 12)
		await cpuOpts.executor.destroy()
		const cpuContext = {
			...cpuOpts.context,
			module: requireValue(compileKernel(true, false), 'a strict kernel module'),
		}
		const cpuExecutor = createSerialExecutor()
		await cpuExecutor.start(cpuContext)
		const cpu = new KernelForward({
			context: cpuContext,
			weights: cpuOpts.weights,
			executor: cpuExecutor,
		})
		onTestFinished(async () => {
			await cpu.destroy()
			await cpuExecutor.destroy()
		})
		const unshared = await createBackboneOptions(base, 12)
		await unshared.executor.destroy()
		const pages = unshared.context.memory.buffer.byteLength / MEMORY_PAGE
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
		new Uint8Array(memory.buffer).set(new Uint8Array(unshared.context.memory.buffer))
		const module = requireValue(compileKernel(true, true), 'a shared strict kernel module')
		const context = { ...unshared.context, memory, module }
		const request = navigator.gpu.requestAdapter.bind(navigator.gpu)
		const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
		Object.defineProperty(navigator.gpu, 'requestAdapter', {
			configurable: true,
			value: (req?: GPURequestAdapterOptions) => {
				mainGpuCalls.handler(req)
				return request(req)
			},
		})
		onTestFinished(() => {
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: request,
			})
		})
		const forward = await createWorkerForward({
			context,
			weights: unshared.weights,
			runtime: 'kernel',
			host: { size: 2 },
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
		const expected = await cpu.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const logits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(expected, logits)).toBe(true)
		expect(mainGpuCalls.count).toBe(0)
	})

	it('creates a PortForward on the serial kernel rung from a module that exports no thread host, predicting the strict CPU forward bit for bit', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 12)
		await cpuOpts.executor.destroy()
		const cpuContext = {
			...cpuOpts.context,
			module: requireValue(compileKernel(true, false), 'a strict kernel module'),
		}
		const cpuExecutor = createSerialExecutor()
		await cpuExecutor.start(cpuContext)
		const cpu = new KernelForward({
			context: cpuContext,
			weights: cpuOpts.weights,
			executor: cpuExecutor,
		})
		onTestFinished(async () => {
			await cpu.destroy()
			await cpuExecutor.destroy()
		})
		const options = await createBackboneOptions(base, 12)
		await options.executor.destroy()
		const core = new URL('../../../src/core/index.ts', import.meta.url).href
		const address = URL.createObjectURL(
			new Blob([`export { createForwardWorker } from ${JSON.stringify(core)}\n`], {
				type: 'text/javascript',
			}),
		)
		onTestFinished(() => URL.revokeObjectURL(address))
		const forward = await createWorkerForward({
			context: options.context,
			weights: options.weights,
			runtime: 'kernel',
			address,
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
		const expected = await cpu.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const logits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(expected, logits)).toBe(true)
	})

	it('creates a PortForward on the kernel rung at the default address over unshared memory, which transfers the weight bytes and predicts the strict CPU forward bit for bit', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 12)
		await cpuOpts.executor.destroy()
		const cpuContext = {
			...cpuOpts.context,
			module: requireValue(compileKernel(true, false), 'a strict kernel module'),
		}
		const cpuExecutor = createSerialExecutor()
		await cpuExecutor.start(cpuContext)
		const cpu = new KernelForward({
			context: cpuContext,
			weights: cpuOpts.weights,
			executor: cpuExecutor,
		})
		onTestFinished(async () => {
			await cpu.destroy()
			await cpuExecutor.destroy()
		})
		const options = await createBackboneOptions(base, 12)
		await options.executor.destroy()
		expect(options.context.memory.buffer).toBeInstanceOf(ArrayBuffer)
		const forward = await createWorkerForward({
			context: options.context,
			weights: options.weights,
			runtime: 'kernel',
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
		const expected = await cpu.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const logits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(expected, logits)).toBe(true)
	})

	it('rejects createWorkerForward with DEVICE and the limits asked for, never THREAD, when the worker cannot acquire a device', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const limits = { buffer: 2 * adapter.limits.maxBufferSize }
		const refusal = createWorkerForward({
			context: options.context,
			weights: options.weights,
			runtime: 'graphics',
			limits,
		})
		await expect(refusal).rejects.toMatchObject({ code: 'DEVICE', context: { limits } })
	})

	it('preserves the HOST code, message, and context of a structured and of a string startup fault reply', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const context = { capability: 'navigator.gpu' }
		const message = 'the worker host refuses the page'
		for (const reply of [
			{ error: { code: 'HOST', message, context } },
			{ error: message, code: 'HOST', context },
		]) {
			const source = `export function createForwardWorker(options) {
	options.port.addEventListener('message', () => options.port.postMessage(${JSON.stringify(reply)}), { once: true })
}
`
			const address = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }))
			onTestFinished(() => URL.revokeObjectURL(address))
			await expect(
				createWorkerForward({ context: options.context, weights: options.weights, address }),
			).rejects.toMatchObject({
				code: 'HOST',
				message,
				context,
			})
		}
	})

	it('rejects with THREAD when the module at the address exports no createForwardWorker function', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const source = 'export const stub = 1\n'
		const address = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }))
		onTestFinished(() => URL.revokeObjectURL(address))
		await expect(
			createWorkerForward({ context: options.context, weights: options.weights, address }),
		).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('it exports no createForwardWorker function'),
		})
	})

	it('aborts the port forward signal when the worker raises after it started, rejecting a call in flight with THREAD', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		// The stub reports ready, then raises on the first request the port forward posts.
		const source = `export function createForwardWorker(options) {
	const { port } = options
	port.addEventListener('message', () => {
		port.postMessage({ ready: true })
		port.addEventListener('message', () => setTimeout(() => { throw new Error('boom') }, 0))
	}, { once: true })
}
`
		const address = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }))
		onTestFinished(() => URL.revokeObjectURL(address))
		const forward = await createWorkerForward({
			context: options.context,
			weights: options.weights,
			address,
		})
		onTestFinished(() => forward.destroy().catch(() => undefined))
		expect(forward).toBeInstanceOf(PortForward)
		const call = forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		await expect(call).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('boom'),
		})
	})

	it('refuses options.device, options.pager, and options.progress with ARGUMENT and creates a PortForward over the worker', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const borrowed = await adapter.requestDevice()
		onTestFinished(() => borrowed.destroy())
		await expect(
			Reflect.apply(createWorkerForward, undefined, [
				{ context: options.context, weights: options.weights, device: borrowed },
			]),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
		await expect(
			Reflect.apply(createWorkerForward, undefined, [
				{ context: options.context, weights: options.weights, pager: { stage: () => undefined } },
			]),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'pager' } })
		await expect(
			Reflect.apply(createWorkerForward, undefined, [
				{ context: options.context, weights: options.weights, progress: () => undefined },
			]),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'progress' } })
		await expect(
			createWorkerForward({
				context: { ...options.context, strict: true },
				weights: options.weights,
				cache: 'F16',
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'cache' } })
		await expect(
			createWorkerForward({
				context: { ...options.context, strict: false },
				weights: options.weights,
				cache: 'Q8_0',
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { field: 'cache' } })
		const forward = await createWorkerForward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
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

	it('forwards WorkerForwardOptions.bindings into ForwardSetup and rejects invalid counts with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		for (const invalid of [0, -1, 1.5]) {
			await expect(
				createWorkerForward({
					context: options.context,
					weights: options.weights,
					bindings: invalid,
				}),
			).rejects.toMatchObject({ code: 'ARGUMENT', context: { bindings: invalid } })
		}
		const source = `export function createForwardWorker(options) {
	const { port } = options
	port.addEventListener('message', (event) => {
		const bindings = event.data?.bindings
		port.postMessage(bindings === 3 ? { ready: true } : { error: { code: 'ARGUMENT', message: 'bindings mismatch: ' + String(bindings) } })
		port.addEventListener('message', (req) => {
			if (req.data?.command === 'destroy') port.postMessage({ id: req.data.id, outcome: 'value' })
		})
	}, { once: true })
}
`
		const address = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }))
		onTestFinished(() => URL.revokeObjectURL(address))
		const forward = await createWorkerForward({
			context: options.context,
			weights: options.weights,
			bindings: 3,
			address,
		})
		onTestFinished(() => forward.destroy())
		expect(forward).toBeInstanceOf(PortForward)
	})
})
