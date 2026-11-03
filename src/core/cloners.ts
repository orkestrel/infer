import type { Regression, RegressionSample } from './types.js'
import { arrayOf, cloneJSONValue } from '@orkestrel/contract'
import { REGRESSION_LIMITS } from './constants.js'
import { RegressionError, isRegressionError } from './errors.js'
import { isRegression, isRegressionSample } from './validators.js'

/**
 * Captures an artifact as an independent deeply frozen JSON snapshot.
 * @throws {RegressionError} Thrown when the artifact is malformed or inconsistent.
 * @example
 * const snapshot = cloneRegression(predictor.artifact)
 */
export function cloneRegression(value: unknown): Regression {
	try {
		const owned = cloneJSONValue(value)
		if (!isRegression(owned)) {
			throw new RegressionError(
				'Expected a version 1 artifact with consistent finite parameters.',
				'ARTIFACT',
			)
		}
		return owned
	} catch (error) {
		if (isRegressionError(error)) throw error
		throw new RegressionError(
			'Expected an acyclic JSON artifact with finite parameters.',
			'ARTIFACT',
		)
	}
}

/**
 * Captures compatible observations without retaining caller-owned arrays.
 * @throws {RegressionError} Thrown when samples are empty, malformed, or differently sized.
 * @example
 * const samples = cloneRegressionSamples([{ input: [2], output: 5 }])
 */
export function cloneRegressionSamples(value: unknown): readonly RegressionSample[] {
	try {
		const owned = cloneJSONValue(value)
		if (
			!arrayOf(isRegressionSample)(owned) ||
			owned.length === 0 ||
			owned.length > REGRESSION_LIMITS.samples
		) {
			throw new RegressionError(
				'Expected a nonempty bounded array of finite observations.',
				'INPUT',
			)
		}
		const first = owned[0]
		if (
			first === undefined ||
			!owned.every((sample) => sample.input.length === first.input.length)
		) {
			throw new RegressionError('Every observation must have the same feature count.', 'INPUT')
		}
		return owned
	} catch (error) {
		if (isRegressionError(error)) throw error
		throw new RegressionError('Expected dense acyclic observations with finite values.', 'INPUT')
	}
}
