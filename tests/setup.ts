import type { CostCase, CostPair } from '@app/core'
import type { Regression, RegressionGradient, RegressionOptions, RegressionSample } from '@src/core'
import { collect } from '@orkestrel/test'
import { RegressionError, RegressionTrainer, Regressor } from '@src/core'

/** Carries a declared workload and its paired costs before they become a row. */
export interface CostDecisionCase {
	readonly workload: CostCase
	readonly pairs: readonly CostPair[]
}

/** Supplies artificial paired costs for helper proofs, not hardware performance evidence. */
export const COST_DECISION_CASES: readonly CostDecisionCase[] = Object.freeze(
	[8, 32, 64, 128, 256].map((count): CostDecisionCase =>
		Object.freeze({
			workload: Object.freeze({
				id: `case-${count}`,
				family: `size-${count}`,
				split: count === 64 || count === 256 ? 'test' : 'train',
				count,
				factors: 4,
			}),
			pairs: Object.freeze<CostPair[]>([
				{ inline: count * 4, worker: 200 + count, order: ['inline', 'worker'] },
			]),
		}),
	),
)

/** Supplies a line with an independently known output. */
export const REGRESSION_LINEAR_ARTIFACT: Regression = Object.freeze({
	version: 1,
	features: Object.freeze([
		{ mean: 0, deviation: 1 },
		{ mean: 0, deviation: 1 },
	]),
	target: Object.freeze({ mean: 0, deviation: 1 }),
	hidden: Object.freeze([]),
	output: Object.freeze({ weights: Object.freeze([2, -1]), bias: 3 }),
})

/** Supplies nonzero parameters for independent finite differences. */
export const REGRESSION_GRADIENT_ARTIFACT: Regression = Object.freeze({
	version: 1,
	features: Object.freeze([
		{ mean: -0.2, deviation: 1.3 },
		{ mean: 0.7, deviation: 0.6 },
	]),
	target: Object.freeze({ mean: 2, deviation: 1.7 }),
	hidden: Object.freeze([
		Object.freeze({ weights: Object.freeze([0.2, -0.3]), bias: 0.1 }),
		Object.freeze({ weights: Object.freeze([0.5, 0.4]), bias: -0.2 }),
	]),
	output: Object.freeze({ weights: Object.freeze([0.7, -0.6]), bias: 0.3 }),
})

/** Supplies observations with differing feature and target scales. */
export const REGRESSION_GRADIENT_SAMPLES: readonly RegressionSample[] = Object.freeze([
	Object.freeze({ input: Object.freeze([0.1, 0.2]), output: 0.7 }),
	Object.freeze({ input: Object.freeze([-0.5, 1.4]), output: -0.3 }),
	Object.freeze({ input: Object.freeze([1.3, -0.2]), output: 1.1 }),
])

/** Supplies an identity line whose first full-batch update is exact. */
export const REGRESSION_IDENTITY_SAMPLES: readonly RegressionSample[] = Object.freeze([
	Object.freeze({ input: Object.freeze([-1]), output: -1 }),
	Object.freeze({ input: Object.freeze([1]), output: 1 }),
])

/** Supplies a bounded nonlinear function with independent intermediate queries. */
export const REGRESSION_NONLINEAR_SAMPLES: readonly RegressionSample[] = Object.freeze(
	Array.from({ length: 9 }, (_value, index) => (index - 4) / 2).map((input) =>
		Object.freeze({
			input: Object.freeze([input]),
			output: 2 * Math.tanh(1.4 * input - 0.3) + 0.5,
		}),
	),
)

/** Creates a five-feature artifact that predicts one constant target for every workload. */
export function createCostArtifact(target: number): Regression {
	return {
		version: 1,
		features: Array.from({ length: 5 }, () => ({ mean: 0, deviation: 1 })),
		target: { mean: target, deviation: 1 },
		hidden: [],
		output: { weights: [0, 0, 0, 0, 0], bias: 0 },
	}
}

/** Creates a one-epoch linear fit whose first full-batch update is exact. */
export function createRegressionOptions(
	overrides: Partial<RegressionOptions> = {},
): RegressionOptions {
	return { hidden: 0, epochs: 1, rate: 1, decay: 0, ...overrides }
}

/** Resolves at once, as a supplied yield that a test can compare by identity. */
export function yieldAtOnce(): Promise<void> {
	return Promise.resolve()
}

/** Fits to completion and returns a predictor over the final artifact. */
export async function fitRegressor(
	samples: readonly RegressionSample[],
	options?: RegressionOptions,
): Promise<Regressor> {
	const final = (await collect(new RegressionTrainer(options).fit(samples))).at(-1)
	if (final === undefined) throw new Error('Expected fitting progress.')
	return new Regressor(final.artifact)
}

/** Flattens every trainable coefficient for an independent derivative comparison. */
export function flattenRegressionParameters(artifact: RegressionGradient): readonly number[] {
	return [
		...artifact.hidden.flatMap((unit) => [...unit.weights, unit.bias]),
		...artifact.output.weights,
		artifact.output.bias,
	]
}

/** Shifts one coefficient without using the training update implementation. */
export function shiftRegressionParameter(
	artifact: Regression,
	index: number,
	delta: number,
): Regression {
	const width = artifact.features.length + 1
	const start = width * artifact.hidden.length
	if (!Number.isInteger(index) || index < 0 || index > start + artifact.output.weights.length) {
		throw new Error('Expected an existing coefficient index.')
	}
	return {
		...artifact,
		hidden: artifact.hidden.map((unit, row) => ({
			weights: unit.weights.map(
				(weight, column) => weight + (index === row * width + column ? delta : 0),
			),
			bias: unit.bias + (index === row * width + unit.weights.length ? delta : 0),
		})),
		output: {
			weights: artifact.output.weights.map(
				(weight, column) => weight + (index === start + column ? delta : 0),
			),
			bias: artifact.output.bias + (index === start + artifact.output.weights.length ? delta : 0),
		},
	}
}

/** Creates a cyclic value outside the artifact contract. */
export function createRegressionCycle(): unknown {
	const cycle: unknown[] = []
	cycle.push(cycle)
	return cycle
}

/** Creates an inaccessible value for a guard's totality proof. */
export function createRegressionRevoked(): unknown {
	const pair = Proxy.revocable({}, {})
	pair.revoke()
	return pair.proxy
}

/** Extends the real error to exercise the subclass recognition contract. */
export class RegressionDerivedError extends RegressionError {}
