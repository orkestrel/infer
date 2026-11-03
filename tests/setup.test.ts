import { isRegression, isRegressionError } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_GRADIENT_ARTIFACT,
	REGRESSION_GRADIENT_SAMPLES,
	REGRESSION_IDENTITY_SAMPLES,
	REGRESSION_LINEAR_ARTIFACT,
	REGRESSION_NONLINEAR_SAMPLES,
	RegressionDerivedError,
	createCostArtifact,
	createRegressionCycle,
	createRegressionOptions,
	createRegressionRevoked,
	flattenRegressionParameters,
	shiftRegressionParameter,
} from './setup.js'

describe('regression fixtures', () => {
	it('provides valid artifacts and immutable fitting populations', () => {
		expect(isRegression(REGRESSION_LINEAR_ARTIFACT)).toBe(true)
		expect(isRegression(REGRESSION_GRADIENT_ARTIFACT)).toBe(true)
		expect(REGRESSION_GRADIENT_SAMPLES.map((sample) => sample.input.length)).toEqual([2, 2, 2])
		expect(REGRESSION_IDENTITY_SAMPLES.map((sample) => sample.output)).toEqual([-1, 1])
		expect(REGRESSION_NONLINEAR_SAMPLES.some((sample) => sample.input[0] === 0.25)).toBe(false)
		expect(Object.isFrozen(REGRESSION_NONLINEAR_SAMPLES)).toBe(true)
		expect(createRegressionOptions({ epochs: 2 }).epochs).toBe(2)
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

	it('provides a valid constant cost artifact at the supplied target', () => {
		const artifact = createCostArtifact(2)
		expect(isRegression(artifact)).toBe(true)
		expect(artifact.target.mean).toBe(2)
	})

	it('provides off-contract controls and a real subclass', () => {
		expect(isRegression(createRegressionCycle())).toBe(false)
		expect(isRegression(createRegressionRevoked())).toBe(false)
		expect(isRegressionError(new RegressionDerivedError('Invalid input.', 'INPUT'))).toBe(true)
	})
})
