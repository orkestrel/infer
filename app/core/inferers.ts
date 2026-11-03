import type { RegressorInterface } from '@src/core'
import type { CostPrediction } from './types.js'
import { CostError } from './errors.js'
import { computeCostFeatures, selectCostVenue } from './helpers.js'

/**
 * Predicts elapsed milliseconds and selects the smaller fitted estimate.
 * @remarks
 * Takes a built predictor, so a caller deciding many workloads pays for one artifact import.
 */
export function predictCosts(
	predictor: RegressorInterface,
	count: number,
	factors: number,
): CostPrediction {
	const inline = Math.exp(predictor.predict(computeCostFeatures(count, factors, 'inline')))
	const worker = Math.exp(predictor.predict(computeCostFeatures(count, factors, 'worker')))
	if (!Number.isFinite(inline) || !Number.isFinite(worker))
		throw new CostError(
			'Predicted durations must remain finite after conversion from log milliseconds.',
			'INPUT',
		)
	return { inline, worker, choice: selectCostVenue(inline, worker) }
}
