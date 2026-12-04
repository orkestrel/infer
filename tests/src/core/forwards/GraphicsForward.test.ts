import { captureError } from '@orkestrel/test'
import { GraphicsForward, isInferError } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	createBackboneOptions,
	stageNothing,
	TINY_MOE_ARCHITECTURE,
	verifyNothing,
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

	it('admits a scaled granitemoe architecture past its option checks to the device limits', async () => {
		const moeOptions = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await moeOptions.executor.destroy()
		const admitted = captureError(() =>
			Reflect.construct(GraphicsForward, [
				undefined,
				{ context: moeOptions.context, weights: moeOptions.weights },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
		expect(
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: moeOptions.context, weights: moeOptions.weights, chunk: 0 },
				]),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses a present pager that isExpertPager refuses before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await options.executor.destroy()
		const refusals = [
			undefined,
			null,
			{},
			{ stage: 'stage' },
			{ verify: verifyNothing },
			{ stage: stageNothing, verify: 1 },
		].map((pager) =>
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: options.context, weights: options.weights, pager },
				]),
			),
		)
		expect(
			refusals.map((error) => isInferError(error) && error.code === 'ARGUMENT' && error.context),
		).toStrictEqual(refusals.map(() => ({ field: 'pager' })))
		const admitted = captureError(() =>
			Reflect.construct(GraphicsForward, [
				undefined,
				{ context: options.context, weights: options.weights, pager: { stage: stageNothing } },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
	})

	it('refuses invalid chunk counts in the constructor with ARGUMENT', async () => {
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
