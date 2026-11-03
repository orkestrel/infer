import type { Regression } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	COST_EPOCHS,
	COST_TRAINING,
	computeCostFeatures,
	computeCostTarget,
	predictCosts,
} from '@app/core'
import { Regressor, isRegression } from '@src/core'
import { COST_DECISION_CASES, createCostArtifact, fitRegressor } from '../../setup.js'

describe('cost inference', () => {
	it('refuses elapsed-time overflow from an otherwise valid finite constant predictor', () => {
		const artifact: Regression = createCostArtifact(1000)
		expect(isRegression(artifact)).toBe(true)
		expect(new Regressor(artifact).predict([0, 0, 0, 0, 0])).toBe(1000)
		expect(() => predictCosts(new Regressor(artifact), 8, 4)).toThrow(
			expect.objectContaining({
				name: 'CostError',
				code: 'INPUT',
				message: 'Predicted durations must remain finite after conversion from log milliseconds.',
			}),
		)
	})

	it('converts a predicted logarithm back to milliseconds exactly', () => {
		const prediction = predictCosts(new Regressor(createCostArtifact(Math.log(3))), 8, 4)
		expect(prediction.inline).toBeCloseTo(3, 12)
		expect(prediction.worker).toBeCloseTo(3, 12)
		expect(prediction.choice).toBe('inline')
	})

	it('routes a declared cost surface correctly on both sides of its crossover after the full fit', async () => {
		const samples = COST_DECISION_CASES.flatMap(({ workload, pairs }) =>
			workload.split === 'test'
				? []
				: pairs.flatMap((pair) => [
						{
							input: computeCostFeatures(workload.count, workload.factors, 'inline'),
							output: computeCostTarget(pair.inline),
						},
						{
							input: computeCostFeatures(workload.count, workload.factors, 'worker'),
							output: computeCostTarget(pair.worker),
						},
					]),
		)
		const predictor = await fitRegressor(samples, {
			...COST_TRAINING,
			hidden: 8,
			epochs: COST_EPOCHS,
		})
		expect(predictCosts(predictor, 8, 4).choice).toBe('inline')
		expect(predictCosts(predictor, 32, 4).choice).toBe('inline')
		expect(predictCosts(predictor, 128, 4).choice).toBe('worker')
		expect(predictCosts(predictor, 256, 4).choice).toBe('worker')
		const estimate = predictCosts(predictor, 32, 4)
		expect(Math.abs(Math.log(estimate.inline / 128))).toBeLessThan(0.1)
		expect(Math.abs(Math.log(estimate.worker / 232))).toBeLessThan(0.1)
	})
})
