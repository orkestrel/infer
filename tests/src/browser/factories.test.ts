import { requireValue } from '@orkestrel/test'
import {
	createGraphicsForward,
	createWebThreadHost,
	GraphicsForward,
	WebThreadHost,
} from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyBase, createBackboneOptions } from '../../setup.js'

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
			adapter: { powerPreference: 'high-performance' },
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
})
