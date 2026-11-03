import {
	REGRESSION_ERROR_BRAND,
	RegressionError,
	Regressor,
	isRegression,
	isRegressionError,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_LINEAR_ARTIFACT,
	RegressionDerivedError,
	createRegressionCycle,
	createRegressionRevoked,
} from '../../setup.js'

describe('Regressor', () => {
	it('predicts from a serialized artifact and retains an owned frozen snapshot', () => {
		const weights = [2, -1]
		const source = { ...REGRESSION_LINEAR_ARTIFACT, output: { weights, bias: 3 } }
		const predictor = new Regressor(source)
		weights[0] = 99
		expect(predictor.predict([4, 5])).toBe(6)
		expect(Object.isFrozen(predictor.artifact.output.weights)).toBe(true)
		const restored = new Regressor(JSON.parse(JSON.stringify(predictor.artifact)))
		expect(restored.predict([4, 5])).toBe(6)
		expect(restored.artifact).toEqual(predictor.artifact)
		expect(restored.artifact).not.toBe(predictor.artifact)
	})

	it('refuses nonfinite coefficients, incorrect widths, and unsupported versions', () => {
		expect(() => new Regressor({ ...REGRESSION_LINEAR_ARTIFACT, version: 2 })).toThrow(
			RegressionError,
		)
		expect(
			() => new Regressor({ ...REGRESSION_LINEAR_ARTIFACT, output: { weights: [2], bias: 3 } }),
		).toThrow(RegressionError)
		expect(
			() =>
				new Regressor({
					...REGRESSION_LINEAR_ARTIFACT,
					output: { weights: [Infinity, 1], bias: 3 },
				}),
		).toThrow(RegressionError)
		expect(
			() => new Regressor({ ...REGRESSION_LINEAR_ARTIFACT, target: { mean: 0, deviation: 0 } }),
		).toThrow(RegressionError)
		const predictor = new Regressor(REGRESSION_LINEAR_ARTIFACT)
		expect(() => predictor.predict([1])).toThrow(RegressionError)
		expect(() => predictor.predict([Number.NaN, 1])).toThrow(RegressionError)
	})

	it('keeps artifact guards total over cycles and inaccessible values', () => {
		expect(isRegression(REGRESSION_LINEAR_ARTIFACT)).toBe(true)
		expect(isRegression(createRegressionCycle())).toBe(false)
		expect(isRegression(createRegressionRevoked())).toBe(false)
		expect(() => new Regressor(createRegressionCycle())).toThrow(RegressionError)
		expect(() => new Regressor(createRegressionRevoked())).toThrow(RegressionError)
	})

	it('recognizes subclasses while refusing look-alikes and proxy identities', () => {
		const error = new RegressionError('Invalid input.', 'INPUT')
		expect(isRegressionError(error)).toBe(true)
		expect(isRegressionError(new RegressionDerivedError('Invalid input.', 'INPUT'))).toBe(true)
		expect(isRegressionError(Object.assign(new Error('Invalid input.'), { code: 'INPUT' }))).toBe(
			false,
		)
		expect(isRegressionError(new Proxy(error, {}))).toBe(false)
		const record = {}
		Object.defineProperty(record, REGRESSION_ERROR_BRAND, { value: record })
		expect(isRegressionError(record)).toBe(false)
	})
})
