// Round 2 parts: the scale-free target, the mixes, the refusal signals, and paired scoring. Throwaway
// instrument; `designs/headtohead.md` in the campaign folder fixes what it measures.
import type { CostRow } from '@app/core'
import type { Regression } from '@src/core'
import { COST_TRAINING, computeCostFeatures } from '@app/core'
import { RegressionTrainer, Regressor } from '@src/core'
import type { Chooser, Cost } from './lab.js'
import { drainSteps } from './lab.js'

/** Reads a predicted log cost for one option. */
export type Estimator = (a: number, b: number, venue: 'inline' | 'worker') => number

async function fitSamples(
	samples: readonly { readonly input: readonly number[]; readonly output: number }[],
	hidden: number,
	epochs: number,
	rate: number,
	seed: number,
): Promise<Regression> {
	const trainer = new RegressionTrainer({
		hidden,
		epochs,
		rate,
		seed,
		decay: COST_TRAINING.decay,
		yield: () => Promise.resolve(),
	})
	const steps = trainer.fit(samples)
	const first = await steps.next()
	if (first.done) throw new Error('The trainer returned no artifact.')
	return drainSteps(steps, first.value.artifact)
}

/** Builds the log-cost samples: a change of unit shifts the target and moves no decision. */
export function buildLogSamples(rows: readonly CostRow[]) {
	return rows.flatMap((row) => [
		{ input: computeCostFeatures(row.count, row.factors, 'inline'), output: Math.log(Math.max(row.inline, 1e-9)) },
		{ input: computeCostFeatures(row.count, row.factors, 'worker'), output: Math.log(Math.max(row.worker, 1e-9)) },
	])
}

/** Fits one regressor on log cost and returns its estimator. */
export async function fitEstimator(
	rows: readonly CostRow[],
	hidden: number,
	epochs: number,
	rate: number,
	seed: number,
): Promise<Estimator> {
	const predictor = new Regressor(await fitSamples(buildLogSamples(rows), hidden, epochs, rate, seed))
	return (a, b, venue) => predictor.predict(computeCostFeatures(a, b, venue))
}

/** Fits a dense model on what the linear model leaves unexplained, and adds the two. */
export async function fitResidual(
	rows: readonly CostRow[],
	linear: Estimator,
	epochs: number,
	rate: number,
	seed: number,
): Promise<Estimator> {
	const residuals = rows.flatMap((row) => [
		{
			input: computeCostFeatures(row.count, row.factors, 'inline'),
			output: Math.log(Math.max(row.inline, 1e-9)) - linear(row.count, row.factors, 'inline'),
		},
		{
			input: computeCostFeatures(row.count, row.factors, 'worker'),
			output: Math.log(Math.max(row.worker, 1e-9)) - linear(row.count, row.factors, 'worker'),
		},
	])
	const predictor = new Regressor(await fitSamples(residuals, 8, epochs, rate, seed))
	return (a, b, venue) => linear(a, b, venue) + predictor.predict(computeCostFeatures(a, b, venue))
}

/** Averages two estimators. */
export function blendEstimators(left: Estimator, right: Estimator): Estimator {
	return (a, b, venue) => (left(a, b, venue) + right(a, b, venue)) / 2
}

/** Chooses the option with the lower estimate; an exact tie takes A. */
export function chooseEstimate(estimator: Estimator): Chooser {
	return (a, b) => (estimator(a, b, 'inline') <= estimator(a, b, 'worker') ? 'A' : 'B')
}

function standardize(train: readonly Cost[]): (a: number, b: number) => readonly [number, number] {
	const xs = train.map((cell) => Math.log1p(cell.a))
	const ys = train.map((cell) => Math.log1p(cell.b))
	const mean = (values: readonly number[]) => values.reduce((sum, value) => sum + value, 0) / values.length
	const spread = (values: readonly number[], center: number) =>
		Math.sqrt(values.reduce((sum, value) => sum + (value - center) ** 2, 0) / values.length) || 1
	const mx = mean(xs)
	const my = mean(ys)
	const sx = spread(xs, mx)
	const sy = spread(ys, my)
	return (a, b) => [(Math.log1p(a) - mx) / sx, (Math.log1p(b) - my) / sy]
}

/** Flags a case farther from its training rows than any training row is from the rest. */
export function createDistanceSignal(train: readonly Cost[]): (a: number, b: number) => boolean {
	const project = standardize(train)
	const points = train.map((cell) => project(cell.a, cell.b))
	const distance = (left: readonly [number, number], right: readonly [number, number]) =>
		Math.hypot(left[0] - right[0], left[1] - right[1])
	const limit = Math.max(
		...points.map((point, index) =>
			Math.min(...points.filter((_, other) => other !== index).map((other) => distance(point, other))),
		),
	)
	return (a, b) => {
		const point = project(a, b)
		return Math.min(...points.map((other) => distance(point, other))) > limit
	}
}

/** Scores a chooser on the cells a predicate admits, normalized by the whole test set's oracle mean. */
export function scoreSubset(
	chooser: Chooser,
	test: readonly Cost[],
	include: (cell: Cost) => boolean,
	oracleMean: number,
): { readonly count: number; readonly regret: number | null; readonly accuracy: number | null } {
	const cells = test.filter(include)
	if (cells.length === 0) return { count: 0, regret: null, accuracy: null }
	const regret = cells.reduce(
		(sum, cell) => sum + (chooser(cell.a, cell.b) === 'A' ? cell.A : cell.B) - Math.min(cell.A, cell.B),
		0,
	)
	const right = cells.filter((cell) => cell.A === cell.B || chooser(cell.a, cell.b) === (cell.A < cell.B ? 'A' : 'B'))
	return {
		count: cells.length,
		regret: (regret / cells.length / oracleMean) * 100,
		accuracy: (right.length / cells.length) * 100,
	}
}
