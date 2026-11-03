import type { Regression, RegressionSample, RegressionSettings, RegressionStep } from './types.js'
import { cloneRegression } from './cloners.js'
import { RegressionError } from './errors.js'
import { buildRegression, computeRegressionGradient, computeRegressionLoss } from './helpers.js'
import { isRegression } from './validators.js'

export class RegressionFit {
	readonly #samples: readonly RegressionSample[]
	readonly #settings: RegressionSettings
	#artifact: Regression

	constructor(samples: readonly RegressionSample[], settings: RegressionSettings) {
		this.#samples = samples
		this.#settings = settings
		this.#artifact = cloneRegression(buildRegression(samples, settings))
	}

	snapshot(epoch: number): RegressionStep {
		return Object.freeze({
			epoch,
			loss: computeRegressionLoss(this.#artifact, this.#samples),
			artifact: this.#artifact,
		})
	}

	step(epoch: number): RegressionStep {
		const gradient = computeRegressionGradient(this.#artifact, this.#samples)
		const artifact: Regression = {
			...this.#artifact,
			hidden: this.#artifact.hidden.map((unit, row) => {
				const derivative = gradient.hidden[row]
				if (derivative === undefined)
					throw new RegressionError('Hidden derivatives are incomplete.', 'NUMERIC')
				return {
					weights: unit.weights.map((weight, column) => {
						const slope = derivative.weights[column]
						if (slope === undefined)
							throw new RegressionError('Weight derivatives are incomplete.', 'NUMERIC')
						return weight - this.#settings.rate * (slope + this.#settings.decay * weight)
					}),
					bias: unit.bias - this.#settings.rate * derivative.bias,
				}
			}),
			output: {
				weights: this.#artifact.output.weights.map((weight, index) => {
					const slope = gradient.output.weights[index]
					if (slope === undefined)
						throw new RegressionError('Output derivatives are incomplete.', 'NUMERIC')
					return weight - this.#settings.rate * (slope + this.#settings.decay * weight)
				}),
				bias: this.#artifact.output.bias - this.#settings.rate * gradient.output.bias,
			},
		}
		if (!isRegression(artifact)) {
			throw new RegressionError(
				'Fitting exceeded the numerical range; lower the rate or rescale observations.',
				'NUMERIC',
			)
		}
		this.#artifact = cloneRegression(artifact)
		return this.snapshot(epoch)
	}
}
