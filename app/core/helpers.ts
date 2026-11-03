import type {
	CostCase,
	CostFormula,
	CostLine,
	CostPair,
	CostPrediction,
	CostRow,
	CostRule,
	CostSelection,
	CostMetric,
	CostPolicy,
	CostVenue,
	CostWork,
} from './types.js'
import type { QuantitativeDefinition } from '@orkestrel/reason'
import { COST_COUNTS, COST_FACTORS, COST_FIELDS, COST_HOLDOUT, COST_VENUES } from './constants.js'
import { CostError } from './errors.js'

/** Builds the declared cases with complete size groups held out from fitting. */
export function buildCostCases(): readonly CostCase[] {
	return Object.freeze(
		COST_COUNTS.flatMap((count) =>
			COST_FACTORS.map((factors) =>
				Object.freeze({
					id: `subjects-${count}-factors-${factors}`,
					family: `subjects-${count}`,
					split: COST_HOLDOUT.includes(count) ? ('test' as const) : ('train' as const),
					count,
					factors,
				}),
			),
		),
	)
}

/** Builds bounded fictional shipment subjects and a real quantitative definition. */
export function buildCostWork(count: number, factors: number): CostWork {
	if (
		!Number.isSafeInteger(count) ||
		count < 1 ||
		count > 512 ||
		!Number.isSafeInteger(factors) ||
		factors < 1 ||
		factors > 48
	) {
		throw new CostError('Use 1–512 subjects and 1–48 factors for this bounded workload.', 'INPUT')
	}
	const definition: QuantitativeDefinition = {
		reasoning: 'quantitative',
		id: 'shipment',
		name: 'Shipment score',
		aggregation: 'sum',
		precision: 4,
		groups: [
			{
				id: 'charges',
				name: 'Shipment factors',
				aggregation: 'sum',
				factors: Array.from({ length: factors }, (_, index) => ({
					id: `factor-${index}`,
					name: `Shipment factor ${index}`,
					source: {
						origin: 'field' as const,
						field: COST_FIELDS[index % COST_FIELDS.length] ?? 'distance',
					},
					transforms: [
						{ operation: 'multiply' as const, operand: 0.02 + (index % 5) * 0.01 },
						{ operation: 'add' as const, operand: index % 3 },
						{ operation: 'maximum' as const, operand: 1 },
					],
					checks: [{ field: 'active', operator: 'equals' as const, value: true }],
				})),
			},
		],
	}
	return {
		definition,
		subjects: Array.from({ length: count }, (_, index) => ({
			id: `shipment-${index}`,
			distance: 20 + ((index * 17) % 800),
			weight: 1 + ((index * 7) % 50),
			volume: 2 + ((index * 11) % 40),
			active: index % 11 !== 0,
		})),
	}
}

/** Divides independent subjects into ordered nonempty partitions. */
export function partitionCostWork(work: CostWork, count: number): readonly CostWork[] {
	if (!Number.isSafeInteger(count) || count < 1)
		throw new CostError('Partition count must be a positive integer.', 'INPUT')
	const width = Math.ceil(work.subjects.length / count)
	return Array.from({ length: count }, (_, index) => ({
		definition: work.definition,
		subjects: work.subjects.slice(index * width, (index + 1) * width),
	})).filter((partition) => partition.subjects.length > 0)
}

/** Computes the shared feature layout before prediction. */
export function computeCostFeatures(
	count: number,
	factors: number,
	venue: CostVenue,
): readonly number[] {
	if (!Number.isFinite(count) || count < 1 || !Number.isFinite(factors) || factors < 1)
		throw new CostError('Prediction needs positive subject and factor counts.', 'INPUT')
	const subjects = Math.log1p(count)
	const complexity = Math.log1p(factors)
	const worker = Number(venue === 'worker')
	return [subjects, complexity, worker, subjects * worker, complexity * worker]
}

/** Computes the median of finite nonnegative elapsed times. */
export function computeCostMedian(values: readonly number[]): number {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value) || value < 0))
		throw new CostError('A timing sample must contain finite nonnegative durations.', 'INPUT')
	const ordered = values.toSorted((left, right) => left - right)
	const middle = Math.floor(ordered.length / 2)
	const upper = ordered[middle]
	const lower = ordered[middle - 1]
	if (upper === undefined) throw new CostError('A timing sample has no median.', 'INPUT')
	return ordered.length % 2 === 0 && lower !== undefined ? (lower + upper) / 2 : upper
}

/** Captures owned frozen evidence after every complete-output comparison has passed. */
export function buildCostRow(workload: CostCase, pairs: readonly CostPair[]): CostRow {
	const captured = Object.freeze(
		pairs.map((pair) =>
			Object.freeze({
				inline: pair.inline,
				worker: pair.worker,
				order: Object.freeze([...pair.order]),
			}),
		),
	)
	const inline = Object.freeze(captured.map((pair) => pair.inline))
	const worker = Object.freeze(captured.map((pair) => pair.worker))
	return Object.freeze({
		id: workload.id,
		family: workload.family,
		split: workload.split,
		count: workload.count,
		factors: workload.factors,
		inline: computeCostMedian(inline),
		worker: computeCostMedian(worker),
		samples: Object.freeze({ inline, worker }),
		pairs: captured,
		parity: true,
	})
}

/** Compares complete structured-clone results while preserving NaN and signed zero. */
export function matchesCostResults(left: unknown, right: unknown): boolean {
	if (Object.is(left, right)) return true
	if (Array.isArray(left) && Array.isArray(right))
		return (
			left.length === right.length &&
			left.every((value: unknown, index) => matchesCostResults(value, right[index]))
		)
	if (
		typeof left !== 'object' ||
		left === null ||
		typeof right !== 'object' ||
		right === null ||
		Array.isArray(left) ||
		Array.isArray(right)
	)
		return false
	const keys = Object.keys(left)
	return (
		keys.length === Object.keys(right).length &&
		keys.every(
			(key) =>
				Object.hasOwn(right, key) &&
				matchesCostResults(Reflect.get(left, key), Reflect.get(right, key)),
		)
	)
}

/** Aggregates one policy's held-out paired replay without changing measured durations. */
export function summarizeCostSelections(
	policy: CostPolicy,
	selections: readonly CostSelection[],
): CostMetric {
	if (
		selections.length === 0 ||
		Array.from(selections).some(
			(selection) =>
				selection === undefined ||
				![selection.duration, selection.regret, selection.overhead].every(
					(value) => Number.isFinite(value) && value >= 0,
				) ||
				selection.regret < selection.overhead ||
				selection.duration < selection.regret,
		)
	)
		throw new CostError('Replay needs nonempty finite selections with consistent costs.', 'INPUT')
	const ordered = selections
		.map((selection) => selection.regret)
		.toSorted((left, right) => left - right)
	const maximum = ordered.at(-1)
	const p95 = ordered[Math.ceil(ordered.length * 0.95) - 1]
	if (maximum === undefined || p95 === undefined)
		throw new CostError('Replay has no regret observations.', 'STATE')
	const regret = selections.reduce((sum, selection) => sum + selection.regret, 0)
	const duration = selections.reduce((sum, selection) => sum + selection.duration, 0)
	const overhead = selections.reduce((sum, selection) => sum + selection.overhead, 0)
	if (![regret, duration, overhead].every(Number.isFinite))
		throw new CostError('Replay totals exceeded the numerical range.', 'INPUT')
	return Object.freeze({
		policy,
		duration,
		regret,
		overhead,
		correct: selections.filter((selection) => selection.correct).length,
		count: selections.length,
		route: selections.reduce((sum, selection) => sum + selection.regret - selection.overhead, 0),
		mean: regret / selections.length,
		median: computeCostMedian(ordered),
		p95,
		maximum,
		selections: Object.freeze(selections.map((selection) => Object.freeze({ ...selection }))),
	})
}

/** Reads only training observations; test timings cannot influence fitted controls. */
export function readCostTraining(rows: readonly CostRow[]): readonly CostRow[] {
	if (Array.from(rows).some((row) => row === undefined))
		throw new CostError('Training observations must form a dense collection.', 'INPUT')
	const training = rows.filter((row) => row.split === 'train')
	if (
		training.length === 0 ||
		training.some(
			(row) =>
				!Number.isSafeInteger(row.count) ||
				row.count < 1 ||
				row.count > 512 ||
				!Number.isSafeInteger(row.factors) ||
				row.factors < 1 ||
				row.factors > 48 ||
				![row.inline, row.worker].every((value) => Number.isFinite(value) && value >= 0),
		)
	)
		throw new CostError(
			'Baselines need bounded training workloads and finite nonnegative timings.',
			'INPUT',
		)
	return Object.freeze(training)
}

/** Selects a legal route from a fitted rule without reading any measured outcome. */
export function selectCostRule(rule: CostRule, count: number, factors: number): CostVenue {
	if (
		!Number.isSafeInteger(count) ||
		count < 1 ||
		count > 512 ||
		!Number.isSafeInteger(factors) ||
		factors < 1 ||
		factors > 48
	)
		throw new CostError('Rule selection needs bounded integer workload dimensions.', 'INPUT')
	return rule.strategy === 'fixed'
		? rule.choice
		: count * factors <= rule.limit
			? rule.lower
			: rule.upper
}

/** Fits a cost-minimizing threshold, admitting fixed policies and both boundary orientations. */
export function fitCostRule(rows: readonly CostRow[]): CostRule {
	const training = readCostTraining(rows)
	const limits = [...new Set(training.map((row) => row.count * row.factors))]
		.toSorted((left, right) => left - right)
		.slice(0, -1)
	const candidates: readonly CostRule[] = [
		{ strategy: 'fixed', choice: 'inline' },
		{ strategy: 'fixed', choice: 'worker' },
		...limits.flatMap((limit) =>
			COST_VENUES.map((lower): CostRule => ({
				strategy: 'threshold',
				limit,
				lower,
				upper: lower === 'inline' ? 'worker' : 'inline',
			})),
		),
	]
	const chosen = candidates
		.map((rule) => ({
			rule,
			cost: training.reduce(
				(sum, row) => sum + row[selectCostRule(rule, row.count, row.factors)] / training.length,
				0,
			),
		}))
		.toSorted((left, right) => left.cost - right.cost)[0]
	if (chosen === undefined) throw new CostError('No baseline rule was fitted.', 'STATE')
	return Object.freeze(chosen.rule)
}

/** Fits one ordinary least-squares line over operation count using training rows only. */
export function fitCostLine(rows: readonly CostRow[], venue: CostVenue): CostLine {
	const training = readCostTraining(rows)
	const mean = training.reduce((sum, row) => sum + (row.count * row.factors) / training.length, 0)
	const duration = training.reduce((sum, row) => sum + row[venue] / training.length, 0)
	const variance = training.reduce(
		(sum, row) => sum + (row.count * row.factors - mean) ** 2 / training.length,
		0,
	)
	const covariance = training.reduce(
		(sum, row) =>
			sum + ((row.count * row.factors - mean) * (row[venue] - duration)) / training.length,
		0,
	)
	const rate = variance === 0 ? 0 : covariance / variance
	const offset = duration - rate * mean
	if (!Number.isFinite(rate) || !Number.isFinite(offset))
		throw new CostError('Cost-line fitting exceeded the numerical range.', 'INPUT')
	return Object.freeze({ offset, rate })
}

/** Selects the venue with the smaller estimate; an exact tie stays inline. */
export function selectCostVenue(inline: number, worker: number): CostVenue {
	return inline <= worker ? 'inline' : 'worker'
}

/** Predicts costs from the affine control; negative extrapolations are clipped to zero. */
export function predictCostFormula(
	formula: CostFormula,
	count: number,
	factors: number,
): CostPrediction {
	if (
		!Number.isSafeInteger(count) ||
		count < 1 ||
		count > 512 ||
		!Number.isSafeInteger(factors) ||
		factors < 1 ||
		factors > 48
	)
		throw new CostError('Formula prediction needs bounded integer workload dimensions.', 'INPUT')
	const inline = Math.max(0, formula.inline.offset + formula.inline.rate * count * factors)
	const worker = Math.max(0, formula.worker.offset + formula.worker.rate * count * factors)
	if (!Number.isFinite(inline) || !Number.isFinite(worker))
		throw new CostError('Cost-formula prediction exceeded the numerical range.', 'INPUT')
	return Object.freeze({ inline, worker, choice: selectCostVenue(inline, worker) })
}

/** Charges decision overhead once and records the oracle-relative route outcome. */
export function buildCostSelection(
	row: CostRow,
	choice: CostVenue,
	overhead: number,
): CostSelection {
	if (![row.inline, row.worker, overhead].every((value) => Number.isFinite(value) && value >= 0))
		throw new CostError('Replay needs finite nonnegative timings and decision overhead.', 'INPUT')
	const observed = row[choice]
	const best = Math.min(row.inline, row.worker)
	const duration = observed + overhead
	const regret = observed - best + overhead
	if (!Number.isFinite(duration) || !Number.isFinite(regret))
		throw new CostError('Replay cost exceeded the numerical range.', 'INPUT')
	return Object.freeze({
		id: row.id,
		choice,
		duration,
		regret,
		overhead,
		correct: observed === best,
	})
}
