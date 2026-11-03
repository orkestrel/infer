import type { Regression } from '@src/core'
import type { CostPrediction } from './types.js'
import { Regressor } from '@src/core'
import { CostError } from './errors.js'
import { computeCostFeatures, selectCostVenue } from './helpers.js'

/** Predicts elapsed milliseconds and selects the smaller fitted estimate. */
export function predictCosts(artifact: Regression, count: number, factors: number): CostPrediction {
	const predictor = new Regressor(artifact)
	const inline = Math.max(
		0,
		Math.expm1(predictor.predict(computeCostFeatures(count, factors, 'inline'))),
	)
	const worker = Math.max(
		0,
		Math.expm1(predictor.predict(computeCostFeatures(count, factors, 'worker'))),
	)
	if (!Number.isFinite(inline) || !Number.isFinite(worker))
		throw new CostError(
			'Predicted durations must remain finite after conversion from log milliseconds.',
			'INPUT',
		)
	return { inline, worker, choice: selectCostVenue(inline, worker) }
}
