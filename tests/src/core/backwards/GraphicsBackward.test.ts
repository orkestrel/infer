import { BACKWARD_LIMITS, createGraphicsBackward } from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildTinyBase, createBackboneOptions } from '../../../setup.js'

describe('GraphicsBackward', () => {
	it('rejects with HOST when neither options.device nor navigator.gpu exists in Node', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		await expect(
			createGraphicsBackward({ context: options.context, weights: options.weights }),
		).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	})

	it('rejects with ABORT before inspecting WebGPU availability when signal is already aborted', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const stop = new AbortController()
		stop.abort()
		await expect(
			createGraphicsBackward({ context: options.context, weights: options.weights }, stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('exposes BACKWARD_LIMITS with expanded uniform capacity from core', () => {
		expect(BACKWARD_LIMITS.uniformStride).toBe(256)
		expect(BACKWARD_LIMITS.uniformCapacity).toBe(16_384)
		expect(BACKWARD_LIMITS.scalarBytes).toBe(12)
	})
})
