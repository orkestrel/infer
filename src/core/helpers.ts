import type { AuditFault } from '@orkestrel/contract'
import type { ProgramResult } from '@orkestrel/program'
import type { Ambiguity, Recipe } from '@orkestrel/interpret'
import type {
	Regression,
	RegressionEvaluation,
	RegressionGradient,
	RegressionOptions,
	RegressionSample,
	RegressionScale,
	RegressionSettings,
	RegressionUnit,
} from './types.js'
import { createNarrator, findFieldDescription } from '@orkestrel/interpret'
import { formatField } from '@orkestrel/reason'
import { arrayOf, isFiniteNumber, isRecord } from '@orkestrel/contract'
import { REGRESSION_DEFAULTS, REGRESSION_LIMITS } from './constants.js'
import { RegressionError, isRegressionError } from './errors.js'

/**
 * Yields one event-loop turn, without the minimum delay a host timer adds.
 * @remarks
 * A long fit awaits this between epochs, so a timer's minimum delay would measure the host's clock
 * instead of the fit. Pending host timers and abort signals still run between turns.
 * @example
 * await yieldRegressionTurn()
 */
export function yieldRegressionTurn(): Promise<void> {
	return new Promise((resolve) => {
		const { port1, port2 } = new MessageChannel()
		port1.addEventListener(
			'message',
			() => {
				port1.close()
				resolve()
			},
			{ once: true },
		)
		port1.start()
		port2.postMessage(undefined)
	})
}

/**
 * Resolves and validates fitting controls without retaining the options record.
 * @throws {RegressionError} Thrown when a setting exceeds its declared range.
 * @example
 * resolveRegressionOptions({ hidden: 0 }).hidden // 0
 */
export function resolveRegressionOptions(options: RegressionOptions = {}): RegressionSettings {
	try {
		const supplied: unknown = options
		if (!isRecord(supplied)) {
			throw new RegressionError('Expected a record of fitting options.', 'OPTIONS')
		}
		const {
			hidden = REGRESSION_DEFAULTS.hidden,
			epochs = REGRESSION_DEFAULTS.epochs,
			rate = REGRESSION_DEFAULTS.rate,
			seed = REGRESSION_DEFAULTS.seed,
			decay = REGRESSION_DEFAULTS.decay,
			yield: yieldControl = yieldRegressionTurn,
		} = options
		const settings = {
			hidden,
			epochs,
			rate,
			seed,
			decay,
			yield: yieldControl,
		}
		if (
			!Number.isSafeInteger(settings.hidden) ||
			settings.hidden < 0 ||
			settings.hidden > REGRESSION_LIMITS.hidden ||
			!Number.isSafeInteger(settings.epochs) ||
			settings.epochs < 1 ||
			settings.epochs > REGRESSION_LIMITS.epochs ||
			!isFiniteNumber(settings.rate) ||
			settings.rate <= 0 ||
			settings.rate > 1 ||
			!Number.isSafeInteger(settings.seed) ||
			settings.seed < 0 ||
			settings.seed > 0xffffffff ||
			!isFiniteNumber(settings.decay) ||
			settings.decay < 0 ||
			settings.decay > 1 ||
			typeof settings.yield !== 'function'
		) {
			throw new RegressionError(
				'Use bounded integer dimensions, a positive rate, and a yield function.',
				'OPTIONS',
			)
		}
		return Object.freeze(settings)
	} catch (error) {
		if (isRegressionError(error)) throw error
		throw new RegressionError('Expected readable fitting options.', 'OPTIONS')
	}
}

/**
 * Fits a mean and population deviation while preserving constant dimensions.
 * @throws {RegressionError} Thrown when observations are empty or numerically unrepresentable.
 * @example
 * fitRegressionScale([2, 2]) // { mean: 2, deviation: 1 }
 */
export function fitRegressionScale(values: readonly number[]): RegressionScale {
	if (values.length === 0 || !arrayOf(isFiniteNumber)(values)) {
		throw new RegressionError('Expected finite observations to fit a scale.', 'INPUT')
	}
	const mean = values.reduce((sum, value) => sum + value / values.length, 0)
	const variance = values.reduce((sum, value) => sum + (value - mean) ** 2 / values.length, 0)
	const deviation = variance === 0 ? 1 : Math.sqrt(variance)
	if (!Number.isFinite(mean) || !Number.isFinite(deviation) || deviation <= 0) {
		throw new RegressionError(
			'Observation magnitudes exceed the supported numerical range.',
			'NUMERIC',
		)
	}
	return { mean, deviation }
}

/**
 * Derives a deterministic initialization coefficient without host randomness.
 * @example
 * computeRegressionWeight(42, 3, 2, 8) === computeRegressionWeight(42, 3, 2, 8) // true
 */
export function computeRegressionWeight(
	seed: number,
	index: number,
	input: number,
	output: number,
): number {
	const first = Math.imul((seed + Math.imul(index + 1, 0x9e3779b9)) ^ 0x85ebca6b, 0xc2b2ae35)
	const mixed = Math.imul(first ^ (first >>> 16), 0x85ebca6b)
	const unit = ((mixed ^ (mixed >>> 13)) >>> 0) / 0x100000000
	return (unit * 2 - 1) * Math.sqrt(6 / (input + output))
}

/**
 * Builds normalization and initial coefficients from owned compatible observations.
 * @remarks
 * Pass validated settings and observations captured by cloneRegressionSamples.
 * @example
 * const artifact = buildRegression(samples, resolveRegressionOptions())
 */
export function buildRegression(
	samples: readonly RegressionSample[],
	settings: RegressionSettings,
): Regression {
	const first = samples[0]
	if (first === undefined) throw new RegressionError('Expected at least one observation.', 'INPUT')
	const features = first.input.map((_value, column) =>
		fitRegressionScale(
			samples.map((sample) => {
				const value = sample.input[column]
				if (value === undefined)
					throw new RegressionError('Observation dimensions must match.', 'INPUT')
				return value
			}),
		),
	)
	const hidden = Array.from({ length: settings.hidden }, (_value, row) => ({
		weights: features.map((_feature, column) =>
			computeRegressionWeight(
				settings.seed,
				row * features.length + column,
				features.length,
				settings.hidden,
			),
		),
		bias: 0,
	}))
	return {
		version: 1,
		features,
		target: fitRegressionScale(samples.map((sample) => sample.output)),
		hidden,
		output: {
			weights:
				settings.hidden === 0
					? features.map(() => 0)
					: hidden.map((_unit, index) =>
							computeRegressionWeight(
								settings.seed,
								features.length * settings.hidden + index,
								settings.hidden,
								1,
							),
						),
			bias: 0,
		},
	}
}

/**
 * Computes an affine unit over a vector with matching dimensions.
 * @throws {RegressionError} Thrown when dimensions differ or the result is nonfinite.
 * @example
 * computeRegressionAffine({ weights: [2, -1], bias: 3 }, [4, 5]) // 6
 */
export function computeRegressionAffine(unit: RegressionUnit, input: readonly number[]): number {
	if (unit.weights.length !== input.length) {
		throw new RegressionError('Feature and coefficient dimensions must match.', 'INPUT')
	}
	const result = unit.weights.reduce((sum, weight, index) => {
		const value = input[index]
		if (value === undefined) throw new RegressionError('Expected a dense feature vector.', 'INPUT')
		return sum + weight * value
	}, unit.bias)
	if (!Number.isFinite(result))
		throw new RegressionError('Prediction exceeded the numerical range.', 'NUMERIC')
	return result
}

/**
 * Evaluates normalized features and optional tanh units for a validated artifact.
 * @remarks
 * The output remains normalized; Regressor.predict restores the target scale.
 * @example
 * const evaluation = evaluateRegression(predictor.artifact, [2, 4])
 */
export function evaluateRegression(
	artifact: Regression,
	input: readonly number[],
): RegressionEvaluation {
	if (!arrayOf(isFiniteNumber)(input) || input.length !== artifact.features.length) {
		throw new RegressionError(
			'Expected a finite feature vector matching the artifact width.',
			'INPUT',
		)
	}
	const normalized = artifact.features.map((scale, index) => {
		const value = input[index]
		if (value === undefined) throw new RegressionError('Expected a dense feature vector.', 'INPUT')
		const result = (value - scale.mean) / scale.deviation
		if (!Number.isFinite(result))
			throw new RegressionError('Features exceeded the numerical range.', 'NUMERIC')
		return result
	})
	const hidden = artifact.hidden.map((unit) => Math.tanh(computeRegressionAffine(unit, normalized)))
	return {
		input: normalized,
		hidden,
		output: computeRegressionAffine(artifact.output, hidden.length === 0 ? normalized : hidden),
	}
}

/**
 * Computes normalized mean half-squared error over compatible observations.
 * @remarks
 * This loss excludes the weight-decay penalty used by fitting.
 * @example
 * const loss = computeRegressionLoss(artifact, samples)
 */
export function computeRegressionLoss(
	artifact: Regression,
	samples: readonly RegressionSample[],
): number {
	if (samples.length === 0)
		throw new RegressionError('Expected observations to measure loss.', 'INPUT')
	const loss = samples.reduce((sum, sample) => {
		const predicted = evaluateRegression(artifact, sample.input).output
		const target = (sample.output - artifact.target.mean) / artifact.target.deviation
		return sum + (predicted - target) ** 2 / (2 * samples.length)
	}, 0)
	if (!Number.isFinite(loss))
		throw new RegressionError('Loss exceeded the numerical range.', 'NUMERIC')
	return loss
}

/**
 * Differentiates normalized mean half-squared error with respect to every coefficient.
 * @remarks
 * Feature and target scales are fixed during the derivative. The result excludes decay.
 * @example
 * const gradient = computeRegressionGradient(artifact, samples)
 */
export function computeRegressionGradient(
	artifact: Regression,
	samples: readonly RegressionSample[],
): RegressionGradient {
	if (samples.length === 0)
		throw new RegressionError('Expected observations to differentiate loss.', 'INPUT')
	const evaluations = samples.map((sample) => {
		const evaluation = evaluateRegression(artifact, sample.input)
		const target = (sample.output - artifact.target.mean) / artifact.target.deviation
		return { evaluation, error: evaluation.output - target }
	})
	return {
		hidden: artifact.hidden.map((unit, row) => {
			const coefficient = artifact.output.weights[row]
			if (coefficient === undefined)
				throw new RegressionError('Hidden and output dimensions must match.', 'ARTIFACT')
			const errors = evaluations.map((result) => {
				const activation = result.evaluation.hidden[row]
				if (activation === undefined)
					throw new RegressionError('Hidden activations are incomplete.', 'ARTIFACT')
				return {
					input: result.evaluation.input,
					error: result.error * coefficient * (1 - activation ** 2),
				}
			})
			return {
				weights: unit.weights.map((_weight, column) =>
					errors.reduce((sum, result) => {
						const value = result.input[column]
						if (value === undefined)
							throw new RegressionError('Feature dimensions must match.', 'INPUT')
						return sum + (result.error * value) / samples.length
					}, 0),
				),
				bias: errors.reduce((sum, result) => sum + result.error / samples.length, 0),
			}
		}),
		output: {
			weights: artifact.output.weights.map((_weight, column) =>
				evaluations.reduce((sum, result) => {
					const values =
						artifact.hidden.length === 0 ? result.evaluation.input : result.evaluation.hidden
					const value = values[column]
					if (value === undefined)
						throw new RegressionError('Output dimensions must match.', 'ARTIFACT')
					return sum + (result.error * value) / samples.length
				}, 0),
			),
			bias: evaluations.reduce((sum, result) => sum + result.error / samples.length, 0),
		},
	}
}

/**
 * Converts reached subject faults into questions using the recipe's field descriptions.
 * @example
 * buildDecisionModelQuestions(recipe, []).length // 0
 */
export function buildDecisionModelQuestions(
	recipe: Recipe,
	faults: readonly AuditFault[],
): readonly Ambiguity[] {
	const narrator = createNarrator()
	return faults.map((fault) => ({
		field:
			recipe.mappings.find((mapping) => formatField(mapping.field) === formatField(fault.path))
				?.field ?? fault.path,
		question:
			findFieldDescription(recipe.shape, fault.path) ??
			narrator.line('ambiguity.entity', { entity: formatField(fault.path) }),
		candidates: [],
		required: true,
		fault,
	}))
}

/**
 * Describes the findings and authority limits that explain a program outcome.
 * @example
 * buildDecisionModelReasons(result) // ['Two years in business are required.']
 */
export function buildDecisionModelReasons(
	result: ProgramResult,
	faults: readonly AuditFault[] = [],
): readonly string[] {
	const findings = result.qualification.findings.flatMap((finding) =>
		(finding.state === 'met' || (finding.state === 'unread' && faults.length > 0)) &&
		finding.message !== undefined &&
		finding.message.length > 0
			? [finding.message]
			: [],
	)
	const limits = result.determinations.flatMap((determination) =>
		determination.effect === 'limit' && determination.state === 'met'
			? [
					determination.message ??
						`The authority limit ${JSON.stringify(determination.id.slice(0, 120))} applies.`,
				]
			: [],
	)
	const authored = [...new Set([...findings, ...limits])]
	const errors =
		faults.length > 0 && authored.length > 0
			? []
			: result.errors.map((error) => `The program could not decide: ${error}`)
	const reasons = [...authored, ...errors]
	if (reasons.length > 0) return reasons
	if (result.status === 'unrated') return ['The declared rating produced no rated line.']
	if (result.decision === 'approved')
		return ['The declared rules and authority approve this request.']
	if (result.decision === 'denied') return ['The declared rules and authority deny this request.']
	if (result.decision === 'submitted')
		return ['The declared rules require this request to be submitted for review.']
	return ['The declared rules and authority produced no decision.']
}
