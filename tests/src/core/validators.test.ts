import { isRegression, isRegressionSample, isRegressionScale, isRegressionUnit } from '@src/core'
import { describe, expect, it } from 'vitest'
import { REGRESSION_LINEAR_ARTIFACT, createRegressionRevoked } from '../../setup.js'

describe('regression guards', () => {
	it('requires a finite mean and a strictly positive deviation', () => {
		expect(isRegressionScale({ mean: -0, deviation: 1 })).toBe(true)
		expect(isRegressionScale({ mean: 0, deviation: -0 })).toBe(false)
		expect(isRegressionScale({ mean: 0, deviation: Infinity })).toBe(false)
		expect(isRegressionScale({ mean: 0, deviation: 1, extra: true })).toBe(false)
	})

	it('distinguishes unit shape from complete artifact dimensions', () => {
		expect(isRegressionUnit({ weights: [], bias: 2 })).toBe(true)
		expect(isRegressionUnit({ weights: new Array<number>(1), bias: 2 })).toBe(false)
		expect(isRegressionUnit({ weights: [Number.NaN], bias: 2 })).toBe(false)
		expect(isRegression({ ...REGRESSION_LINEAR_ARTIFACT, output: { weights: [], bias: 2 } })).toBe(
			false,
		)
		expect(
			isRegression({ ...REGRESSION_LINEAR_ARTIFACT, hidden: [{ weights: [1], bias: 0 }] }),
		).toBe(false)
	})

	it('requires a nonempty dense finite observation vector', () => {
		expect(isRegressionSample({ input: [-0], output: 0 })).toBe(true)
		expect(isRegressionSample({ input: [], output: 0 })).toBe(false)
		expect(isRegressionSample({ input: [1], output: Infinity })).toBe(false)
		expect(isRegressionSample({ input: new Array<number>(1), output: 1 })).toBe(false)
	})

	it('contains inaccessible values and throwing reads', () => {
		expect(isRegression(createRegressionRevoked())).toBe(false)
		expect(isRegressionScale(createRegressionRevoked())).toBe(false)
		expect(isRegressionUnit(createRegressionRevoked())).toBe(false)
		expect(isRegressionSample(createRegressionRevoked())).toBe(false)
		expect(
			isRegression({
				...REGRESSION_LINEAR_ARTIFACT,
				get features() {
					throw new Error('The source is unreadable.')
				},
			}),
		).toBe(false)
	})
})
