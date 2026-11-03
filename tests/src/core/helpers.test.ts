import {
	computeRegressionAffine,
	computeRegressionGradient,
	computeRegressionLoss,
	evaluateRegression,
	fitRegressionScale,
	RegressionError,
	resolveRegressionOptions,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_GRADIENT_ARTIFACT,
	REGRESSION_GRADIENT_SAMPLES,
	createRegressionOptions,
	flattenRegressionParameters,
	shiftRegressionParameter,
} from '../../setup.js'

describe('regression arithmetic', () => {
	it('computes an independently specified affine result', () => {
		expect(computeRegressionAffine({ weights: [2, -1], bias: 3 }, [4, 5])).toBe(6)
		expect(() => computeRegressionAffine({ weights: [2], bias: 3 }, [4, 5])).toThrow(
			RegressionError,
		)
	})

	it('preserves constant dimensions and refuses unrepresentable scales', () => {
		expect(fitRegressionScale([2, 2])).toEqual({ mean: 2, deviation: 1 })
		expect(fitRegressionScale([-1, 1])).toEqual({ mean: 0, deviation: 1 })
		expect(() => fitRegressionScale([])).toThrow(RegressionError)
		expect(() => fitRegressionScale([Number.NaN])).toThrow(RegressionError)
		expect(() => fitRegressionScale([-1e308, 1e308])).toThrow(RegressionError)
	})

	it('checks every hidden and output derivative against finite differences', () => {
		const artifact = REGRESSION_GRADIENT_ARTIFACT
		const analytic = flattenRegressionParameters(
			computeRegressionGradient(artifact, REGRESSION_GRADIENT_SAMPLES),
		)
		const epsilon = 1e-6
		for (const [index, derivative] of analytic.entries()) {
			const high = computeRegressionLoss(
				shiftRegressionParameter(artifact, index, epsilon),
				REGRESSION_GRADIENT_SAMPLES,
			)
			const low = computeRegressionLoss(
				shiftRegressionParameter(artifact, index, -epsilon),
				REGRESSION_GRADIENT_SAMPLES,
			)
			expect(derivative).toBeCloseTo((high - low) / (2 * epsilon), 7)
		}
		expect(analytic.length).toBe(9)
	})

	it('rejects the inverted-gradient negative control', () => {
		const artifact = REGRESSION_GRADIENT_ARTIFACT
		const gradient = flattenRegressionParameters(
			computeRegressionGradient(artifact, REGRESSION_GRADIENT_SAMPLES),
		)
		const ascent = gradient.reduce(
			(value, derivative, index) => shiftRegressionParameter(value, index, derivative * 0.001),
			artifact,
		)
		const descent = gradient.reduce(
			(value, derivative, index) => shiftRegressionParameter(value, index, -derivative * 0.001),
			artifact,
		)
		const original = computeRegressionLoss(artifact, REGRESSION_GRADIENT_SAMPLES)
		expect(computeRegressionLoss(ascent, REGRESSION_GRADIENT_SAMPLES)).toBeGreaterThan(original)
		expect(computeRegressionLoss(descent, REGRESSION_GRADIENT_SAMPLES)).toBeLessThan(original)
	})

	it('refuses empty loss populations and mismatched prediction inputs', () => {
		expect(() => computeRegressionLoss(REGRESSION_GRADIENT_ARTIFACT, [])).toThrow(RegressionError)
		expect(() => computeRegressionGradient(REGRESSION_GRADIENT_ARTIFACT, [])).toThrow(
			RegressionError,
		)
		expect(() => evaluateRegression(REGRESSION_GRADIENT_ARTIFACT, [1])).toThrow(RegressionError)
		expect(() => evaluateRegression(REGRESSION_GRADIENT_ARTIFACT, [1, Infinity])).toThrow(
			RegressionError,
		)
	})

	it('validates fitting bounds before allocating a fit', () => {
		expect(resolveRegressionOptions(createRegressionOptions()).hidden).toBe(0)
		expect(() => resolveRegressionOptions(createRegressionOptions({ hidden: -1 }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ epochs: 0 }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ rate: Number.NaN }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ seed: 0.5 }))).toThrow(
			RegressionError,
		)
	})
})
