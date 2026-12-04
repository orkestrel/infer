import { captureError } from '@orkestrel/test'
import { GraphicsForward } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	createBackboneOptions,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

describe('GraphicsForward', () => {
	it('refuses a mismatched options.device before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const mismatch = captureError(() =>
			Reflect.construct(GraphicsForward, [
				{},
				{ context: options.context, weights: options.weights, device: {} },
			]),
		)
		expect(mismatch).toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
	})

	it('refuses mixture-of-experts architectures and invalid chunk counts in the constructor', async () => {
		const moeOptions = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await moeOptions.executor.destroy()
		expect(
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: moeOptions.context, weights: moeOptions.weights },
				]),
			),
		).toMatchObject({ code: 'UNSUPPORTED' })

		const denseOptions = await createBackboneOptions(buildTinyBase(), 16)
		await denseOptions.executor.destroy()
		expect(
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: denseOptions.context, weights: denseOptions.weights, chunk: 0 },
				]),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})
