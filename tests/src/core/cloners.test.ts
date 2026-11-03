import { RegressionError, cloneRegression, cloneRegressionSamples } from '@src/core'
import { describe, expect, it } from 'vitest'
import { REGRESSION_LINEAR_ARTIFACT, createRegressionCycle } from '../../setup.js'

describe('regression snapshots', () => {
	it('copies and freezes artifact branches without retaining caller coefficients', () => {
		const weights = [2, -1]
		const source = { ...REGRESSION_LINEAR_ARTIFACT, output: { weights, bias: 3 } }
		const artifact = cloneRegression(source)
		weights[1] = 9
		expect(artifact.output.weights).toEqual([2, -1])
		expect(artifact.output).not.toBe(source.output)
		expect(Object.isFrozen(artifact)).toBe(true)
		expect(Object.isFrozen(artifact.features)).toBe(true)
		expect(Object.isFrozen(artifact.features[0])).toBe(true)
	})

	it('duplicates observation vectors and preserves the captured target', () => {
		const input = [2, 4]
		const captured = cloneRegressionSamples([{ input, output: 6 }])
		input[0] = 99
		expect(captured).toEqual([{ input: [2, 4], output: 6 }])
		expect(Object.isFrozen(captured)).toBe(true)
		expect(Object.isFrozen(captured[0]?.input)).toBe(true)
	})

	it('refuses cycles, missing observations, and incompatible widths', () => {
		expect(() => cloneRegression(createRegressionCycle())).toThrow(RegressionError)
		expect(() => cloneRegressionSamples(createRegressionCycle())).toThrow(RegressionError)
		expect(() => cloneRegressionSamples([])).toThrow(RegressionError)
		expect(() =>
			cloneRegressionSamples([
				{ input: [1], output: 1 },
				{ input: [1, 2], output: 2 },
			]),
		).toThrow(RegressionError)
	})
})
