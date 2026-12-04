import { captureError } from '@orkestrel/test'
import { BACKWARD_LIMITS, GraphicsBackward, isInferError } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	createBackboneOptions,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

describe('GraphicsBackward', () => {
	it('refuses a mismatched options.device before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const mismatch = captureError(() =>
			Reflect.construct(GraphicsBackward, [
				{},
				{ context: options.context, weights: options.weights, device: {} },
			]),
		)
		expect(mismatch).toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
	})

	it('refuses head widths past BACKWARD_LIMITS.headLimit with UNSUPPORTED and admits a granitemoe architecture to the device limits', async () => {
		const denseOptions = await createBackboneOptions(buildTinyBase(), 16)
		await denseOptions.executor.destroy()
		const wideHeadContext = {
			...denseOptions.context,
			architecture: {
				...denseOptions.context.architecture,
				head: BACKWARD_LIMITS.headLimit + 64,
			},
		}
		expect(
			captureError(() =>
				Reflect.construct(GraphicsBackward, [
					undefined,
					{ context: wideHeadContext, weights: denseOptions.weights },
				]),
			),
		).toMatchObject({
			code: 'UNSUPPORTED',
			context: { head: BACKWARD_LIMITS.headLimit + 64, limit: BACKWARD_LIMITS.headLimit },
		})

		const moeOptions = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await moeOptions.executor.destroy()
		const admitted = captureError(() =>
			Reflect.construct(GraphicsBackward, [
				undefined,
				{ context: moeOptions.context, weights: moeOptions.weights },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
	})
})
