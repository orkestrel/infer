import type { Regression, RegressionSample, RegressionScale, RegressionUnit } from './types.js'
import { arrayOf, holds, isFiniteNumber, literalOf, recordOf } from '@orkestrel/contract'
import { REGRESSION_LIMITS } from './constants.js'

/**
 * Checks whether a scale contains a finite mean and a positive finite deviation.
 * @returns True if the scale is usable; false otherwise.
 * @example
 * isRegressionScale({ mean: 0, deviation: 1 }) // true
 */
export function isRegressionScale(value: unknown): value is RegressionScale {
	return holds(() => {
		if (!recordOf({ mean: isFiniteNumber, deviation: isFiniteNumber })(value)) return false
		return value.deviation > 0
	})
}

/**
 * Checks whether an affine unit contains dense finite coefficients.
 * @returns True if the unit's coefficients are finite; false otherwise.
 * @example
 * isRegressionUnit({ weights: [2], bias: 1 }) // true
 */
export function isRegressionUnit(value: unknown): value is RegressionUnit {
	return recordOf({ weights: arrayOf(isFiniteNumber), bias: isFiniteNumber })(value)
}

/**
 * Checks whether a sample contains a bounded dense input and finite target.
 * @returns True if the observation can enter fitting; false otherwise.
 * @example
 * isRegressionSample({ input: [2, 4], output: 6 }) // true
 */
export function isRegressionSample(value: unknown): value is RegressionSample {
	return holds(() => {
		if (!recordOf({ input: arrayOf(isFiniteNumber), output: isFiniteNumber })(value)) return false
		return value.input.length > 0 && value.input.length <= REGRESSION_LIMITS.features
	})
}

/**
 * Checks whether an artifact has a supported version and consistent finite dimensions.
 * @returns True if the predictor can consume the artifact; false otherwise.
 * @example
 * isRegression(JSON.parse(JSON.stringify(predictor.artifact))) // true
 */
export function isRegression(value: unknown): value is Regression {
	return holds(() => {
		if (
			!recordOf({
				version: literalOf(1),
				features: arrayOf(isRegressionScale),
				target: isRegressionScale,
				hidden: arrayOf(isRegressionUnit),
				output: isRegressionUnit,
			})(value)
		) {
			return false
		}
		const width = value.features.length
		return (
			width > 0 &&
			width <= REGRESSION_LIMITS.features &&
			value.hidden.length <= REGRESSION_LIMITS.hidden &&
			value.hidden.every((unit) => unit.weights.length === width) &&
			value.output.weights.length === (value.hidden.length === 0 ? width : value.hidden.length)
		)
	})
}
