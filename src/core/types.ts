import type { REGRESSION_ERROR_CODES } from './constants.js'

/**
 * Represents a finite feature vector and its scalar target.
 * @example
 * const sample: RegressionSample = { input: [2, 4], output: 6 }
 */
export interface RegressionSample {
	readonly input: readonly number[]
	readonly output: number
}

/**
 * Represents the location and positive scale fitted from training observations.
 * @example
 * const scale: RegressionScale = { mean: 3, deviation: 2 }
 */
export interface RegressionScale {
	readonly mean: number
	readonly deviation: number
}

/**
 * Represents an affine unit's ordered coefficients and intercept.
 * @example
 * const unit: RegressionUnit = { weights: [0.5, -0.25], bias: 1 }
 */
export interface RegressionUnit {
	readonly weights: readonly number[]
	readonly bias: number
}

/**
 * Represents a versioned scalar predictor with optional tanh hidden units.
 * @remarks
 * An empty hidden collection selects a linear output over normalized inputs.
 * @example
 * const artifact: Regression = {
 * 	version: 1,
 * 	features: [{ mean: 0, deviation: 1 }],
 * 	target: { mean: 0, deviation: 1 },
 * 	hidden: [],
 * 	output: { weights: [2], bias: 1 },
 * }
 */
export interface Regression {
	readonly version: 1
	readonly features: readonly RegressionScale[]
	readonly target: RegressionScale
	readonly hidden: readonly RegressionUnit[]
	readonly output: RegressionUnit
}

/**
 * Represents an epoch's normalized mean half-squared loss and owned artifact.
 * @remarks
 * Epoch zero records initialization; later epochs record completed updates.
 * @example
 * for await (const step of trainer.fit(samples)) console.log(step.epoch, step.loss)
 */
export interface RegressionStep {
	readonly epoch: number
	readonly loss: number
	readonly artifact: Regression
}

/**
 * Declares the yield awaited between fitting epochs.
 * @example
 * const yieldControl: RegressionYieldFunction = () => scheduler.yield()
 */
export type RegressionYieldFunction = () => Promise<void>

/**
 * Configures deterministic batch fitting and its cooperative scheduling boundary.
 * @remarks
 * Hidden is the hidden-unit count; zero fits a linear model. Epochs bounds updates.
 * Rate is the gradient step, seed fixes initialization, and decay penalizes weights.
 * A replacement yield must return control to the host. Default: `yieldRegressionTurn`.
 * Pass a plain record; anything else, a class instance included, is refused.
 * @example
 * const options: RegressionOptions = { hidden: 0, epochs: 80 }
 */
export interface RegressionOptions {
	readonly hidden?: number
	readonly epochs?: number
	readonly rate?: number
	readonly seed?: number
	readonly decay?: number
	readonly yield?: RegressionYieldFunction
}

/**
 * Represents validated fitting settings with defaults resolved.
 * @example
 * const settings = resolveRegressionOptions({ hidden: 0 })
 */
export interface RegressionSettings {
	readonly hidden: number
	readonly epochs: number
	readonly rate: number
	readonly seed: number
	readonly decay: number
	readonly yield: RegressionYieldFunction
}

/**
 * Declares immutable prediction and artifact access.
 * @example
 * predictor.predict([2, 4])
 */
export interface RegressorInterface {
	/** Returns the owned deeply frozen parameter artifact. */
	readonly artifact: Regression
	/** Predicts a finite scalar from a dense vector matching the fitted feature width. */
	predict(input: readonly number[]): number
}

/**
 * Declares a stream of completed fitting epochs with optional cancellation.
 * @example
 * for await (const step of trainer.fit(samples, signal)) console.log(step.loss)
 */
export interface RegressionTrainerInterface {
	/** Fits isolated parameters and yields initialization followed by completed epochs. */
	fit(
		samples: readonly RegressionSample[],
		signal?: AbortSignal,
	): AsyncGenerator<RegressionStep, void, void>
}

/**
 * Represents normalized features, hidden activations, and a normalized output.
 * @example
 * const evaluation = evaluateRegression(artifact, [2, 4])
 */
export interface RegressionEvaluation {
	readonly input: readonly number[]
	readonly hidden: readonly number[]
	readonly output: number
}

/**
 * Represents derivatives for every fitted weight and intercept.
 * @example
 * const gradient = computeRegressionGradient(artifact, samples)
 */
export interface RegressionGradient {
	readonly hidden: readonly RegressionUnit[]
	readonly output: RegressionUnit
}

/**
 * Names a refused input, artifact, setting, or numerical result.
 * @example
 * const code: RegressionErrorCode = 'INPUT'
 */
export type RegressionErrorCode = (typeof REGRESSION_ERROR_CODES)[number]
