import { isRegression, isRegressionError } from '@src/core'
import { waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_GRADIENT_ARTIFACT,
	REGRESSION_GRADIENT_SAMPLES,
	REGRESSION_IDENTITY_SAMPLES,
	REGRESSION_LINEAR_ARTIFACT,
	REGRESSION_NONLINEAR_SAMPLES,
	RegressionDerivedError,
	createRegressionCycle,
	createRegressionOptions,
	createRegressionRevoked,
	flattenRegressionParameters,
	shiftRegressionParameter,
	waitForTurn,
} from './setup.js'

describe('regression fixtures', () => {
	it('provides valid artifacts and immutable fitting populations', async () => {
		expect(isRegression(REGRESSION_LINEAR_ARTIFACT)).toBe(true)
		expect(isRegression(REGRESSION_GRADIENT_ARTIFACT)).toBe(true)
		expect(REGRESSION_GRADIENT_SAMPLES.map((sample) => sample.input.length)).toEqual([2, 2, 2])
		expect(REGRESSION_IDENTITY_SAMPLES.map((sample) => sample.output)).toEqual([-1, 1])
		expect(REGRESSION_NONLINEAR_SAMPLES.some((sample) => sample.input[0] === 0.25)).toBe(false)
		expect(Object.isFrozen(REGRESSION_NONLINEAR_SAMPLES)).toBe(true)
		const options = createRegressionOptions({ epochs: 2 })
		expect(options.epochs).toBe(2)
		await expect(options.yield()).resolves.toBeUndefined()
	})

	it('yields past every pending microtask, unlike a resolved promise', async () => {
		const order: string[] = []
		const microtasks = Array.from({ length: 64 })
			.reduce<Promise<void>>((chain) => chain.then(() => undefined), Promise.resolve())
			.then(() => order.push('microtasks'))
		await waitForTurn()
		order.push('turn')
		await microtasks
		expect(order).toEqual(['microtasks', 'turn'])
	})

	it('lets a pending host timer fire between turns', async () => {
		const order: string[] = []
		const timer = waitForDelay(1).then(() => order.push('timer'))
		await Array.from({ length: 5000 }).reduce<Promise<void>>(
			(chain) => chain.then(waitForTurn),
			Promise.resolve(),
		)
		order.push('turns')
		await timer
		expect(order).toEqual(['timer', 'turns'])
	})

	it('changes exactly the requested coefficient and refuses an absent one', () => {
		const before = flattenRegressionParameters(REGRESSION_GRADIENT_ARTIFACT)
		const after = flattenRegressionParameters(
			shiftRegressionParameter(REGRESSION_GRADIENT_ARTIFACT, 4, 1),
		)
		const difference = after.map((value, index) => value - (before[index] ?? 0))
		expect(difference.filter((_value, index) => index !== 4)).toEqual([0, 0, 0, 0, 0, 0, 0, 0])
		expect(difference[4]).toBeCloseTo(1, 14)
		expect(() => shiftRegressionParameter(REGRESSION_GRADIENT_ARTIFACT, 9, 1)).toThrow(
			'Expected an existing coefficient index.',
		)
	})

	it('provides off-contract controls and a real subclass', () => {
		expect(isRegression(createRegressionCycle())).toBe(false)
		expect(isRegression(createRegressionRevoked())).toBe(false)
		expect(isRegressionError(new RegressionDerivedError('Invalid input.', 'INPUT'))).toBe(true)
	})
})
