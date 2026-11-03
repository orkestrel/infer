import type { Regression, RegressorInterface } from './types.js'
import { cloneRegression } from './cloners.js'
import { RegressionError } from './errors.js'
import { evaluateRegression } from './helpers.js'

/**
 * Owns a frozen scalar predictor and restores its fitted target scale.
 * @throws {RegressionError} Thrown when the supplied artifact is malformed.
 * @example
 * const predictor = new Regressor(artifact)
 * const value = predictor.predict([2, 4])
 */
export class Regressor implements RegressorInterface {
	readonly #artifact: Regression

	constructor(artifact: unknown) {
		this.#artifact = cloneRegression(artifact)
	}

	get artifact(): Regression {
		return this.#artifact
	}

	predict(input: readonly number[]): number {
		const evaluation = evaluateRegression(this.#artifact, input)
		const result = this.#artifact.target.mean + evaluation.output * this.#artifact.target.deviation
		if (!Number.isFinite(result))
			throw new RegressionError('Prediction exceeded the numerical range.', 'NUMERIC')
		return result
	}
}
