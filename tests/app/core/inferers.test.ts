import type { Regression } from '@src/core'
import { describe, expect, it } from 'vitest'
import { predictCosts } from '@app/core'
import { Regressor, isRegression } from '@src/core'

describe('cost inference', () => {
	it('refuses elapsed-time overflow from an otherwise valid finite constant predictor', () => {
		const artifact: Regression = {
			version: 1,
			features: Array.from({ length: 5 }, () => ({ mean: 0, deviation: 1 })),
			target: { mean: 1000, deviation: 1 },
			hidden: [],
			output: { weights: [0, 0, 0, 0, 0], bias: 0 },
		}
		expect(isRegression(artifact)).toBe(true)
		expect(new Regressor(artifact).predict([0, 0, 0, 0, 0])).toBe(1000)
		expect(() => predictCosts(artifact, 8, 4)).toThrow(
			expect.objectContaining({
				name: 'CostError',
				code: 'INPUT',
				message: 'Predicted durations must remain finite after conversion from log milliseconds.',
			}),
		)
	})
})
