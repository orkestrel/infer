import type { CostCase, CostRow, CostSelection, CostVenue } from '@app/core'
import { describe, expect, it } from 'vitest'
import {
	buildCostCases,
	buildCostSelection,
	findCostDisputes,
	fitCostRule,
	readCostTraining,
	selectCostRule,
	selectCostVenue,
	buildCostRow,
	buildCostWork,
	computeCostFeatures,
	computeCostMedian,
	computeCostTarget,
	matchesCostResults,
	partitionCostWork,
	summarizeCostSelections,
	tallyCostAgreement,
} from '@app/core'
import { COST_DECISION_CASES } from '../../setup.js'

const DECISION_ROWS: readonly CostRow[] = Object.freeze(
	COST_DECISION_CASES.map(({ workload, pairs }) => buildCostRow(workload, pairs)),
)

describe('cost workload helpers', () => {
	it('holds out complete size groups before measurements exist', () => {
		const cases = buildCostCases()
		expect([
			...new Set(cases.filter((entry) => entry.split === 'test').map((entry) => entry.count)),
		]).toEqual([64, 256])
		expect(
			cases
				.filter((entry) => entry.split === 'train')
				.every((entry) => entry.count !== 64 && entry.count !== 256),
		).toBe(true)
		expect(new Set(cases.map((entry) => entry.id)).size).toBe(cases.length)
	})

	it('partitions real subjects in original order without changing the definition', () => {
		const work = buildCostWork(9, 4)
		const partitions = partitionCostWork(work, 2)
		expect(partitions.map((partition) => partition.subjects.length)).toEqual([5, 4])
		expect(partitions.flatMap((partition) => partition.subjects)).toEqual(work.subjects)
		expect(partitions.every((partition) => partition.definition === work.definition)).toBe(true)
		expect(partitionCostWork(work, 20)).toHaveLength(9)
		expect(() => partitionCostWork(work, 0)).toThrow('Partition count must be a positive integer.')
	})

	it('bounds a workload before allocating its subject and factor collections', () => {
		expect(() => buildCostWork(513, 4)).toThrow('Use 1–512 subjects and 1–48 factors')
		expect(() => buildCostWork(2, 49)).toThrow('Use 1–512 subjects and 1–48 factors')
		expect(() => buildCostWork(Number.NaN, 4)).toThrow('Use 1–512 subjects and 1–48 factors')
		expect(() => buildCostWork(1.5, 4)).toThrow('Use 1–512 subjects and 1–48 factors')
	})

	it('preserves route-specific count and factor features for the linear baseline', () => {
		const inline = computeCostFeatures(8, 4, 'inline')
		const worker = computeCostFeatures(8, 4, 'worker')
		expect(inline).toEqual([Math.log1p(8), Math.log1p(4), 0, 0, 0])
		expect(worker).toEqual([Math.log1p(8), Math.log1p(4), 1, Math.log1p(8), Math.log1p(4)])
		expect(() => computeCostFeatures(0, 4, 'worker')).toThrow(
			'Prediction needs positive subject and factor counts.',
		)
	})

	it('takes the natural log of a cost, so a change of unit only shifts the target', () => {
		expect(computeCostTarget(3)).toBe(Math.log(3))
		expect(computeCostTarget(3000) - computeCostTarget(3)).toBeCloseTo(Math.log(1000), 12)
	})

	it('keeps a zero clock reading finite and beside its neighbors', () => {
		expect(computeCostTarget(0)).toBe(Math.log(0.05))
		expect(computeCostTarget(0.04)).toBe(computeCostTarget(0))
		expect(computeCostTarget(0.1)).toBe(Math.log(0.1))
		for (const value of [-1, Number.NaN, Infinity]) {
			expect(() => computeCostTarget(value)).toThrow('finite nonnegative duration')
		}
	})

	it('retains paired timings and computes a median without replacing raw evidence', () => {
		const row = buildCostRow({ id: 'case', family: 'size', split: 'test', count: 8, factors: 4 }, [
			{ inline: 7, worker: 4, order: ['inline', 'worker'] },
			{ inline: 2, worker: 6, order: ['worker', 'inline'] },
			{ inline: 3, worker: 5, order: ['inline', 'worker'] },
		])
		expect(row.inline).toBe(3)
		expect(row.worker).toBe(5)
		expect(row.samples.inline).toEqual([7, 2, 3])
		expect(row.pairs).toHaveLength(3)
		expect(computeCostMedian([2, 8])).toBe(5)
		expect(() => computeCostMedian([])).toThrow(
			'A timing sample must contain finite nonnegative durations.',
		)
		expect(() => computeCostMedian([Infinity])).toThrow(
			'A timing sample must contain finite nonnegative durations.',
		)
	})

	it('captures independent frozen evidence without freezing its caller-owned inputs', () => {
		const workload: CostCase = { id: 'case', family: 'size', split: 'train', count: 8, factors: 4 }
		const order: CostVenue[] = ['inline', 'worker']
		const pair = { inline: 7, worker: 4, order }
		const pairs = [pair]
		const row = buildCostRow(workload, pairs)
		expect(row.pairs).not.toBe(pairs)
		expect(row.pairs[0]).not.toBe(pair)
		expect(row.pairs[0]?.order).not.toBe(order)
		expect([workload, pairs, pair, order].some(Object.isFrozen)).toBe(false)
		expect(Reflect.set(workload, 'count', 32)).toBe(true)
		expect(Reflect.set(pair, 'inline', 99)).toBe(true)
		expect(Reflect.set(order, '0', 'worker')).toBe(true)
		pairs.push({ inline: 100, worker: 200, order: ['worker', 'inline'] })
		expect(row.count).toBe(8)
		expect(row.inline).toBe(7)
		expect(row.samples.inline).toEqual([7])
		expect(row.pairs).toEqual([{ inline: 7, worker: 4, order: ['inline', 'worker'] }])
		expect(
			[
				row,
				row.samples,
				row.samples.inline,
				row.samples.worker,
				row.pairs,
				...row.pairs.flatMap((entry) => [entry, entry.order]),
			].every(Object.isFrozen),
		).toBe(true)
	})

	it('compares complete structure including trace text, NaN, and signed zero', () => {
		expect(
			matchesCostResults(
				{ value: Number.NaN, trace: ['retained'] },
				{ value: Number.NaN, trace: ['retained'] },
			),
		).toBe(true)
		expect(matchesCostResults({ value: 1, trace: ['left'] }, { value: 1, trace: ['right'] })).toBe(
			false,
		)
		expect(matchesCostResults({ value: -0 }, { value: 0 })).toBe(false)
		expect(matchesCostResults([1, 2], [2, 1])).toBe(false)
		expect(matchesCostResults({ value: 1 }, { value: 1, omitted: true })).toBe(false)
	})

	it('charges measured decision overhead to paired replay totals', () => {
		expect(
			summarizeCostSelections('dense', [
				{ id: 'slow', choice: 'worker', duration: 4.2, regret: 1.2, overhead: 0.2, correct: false },
				{ id: 'fast', choice: 'inline', duration: 2.1, regret: 0.1, overhead: 0.1, correct: true },
			]),
		).toMatchObject({ policy: 'dense', duration: 6.300000000000001, correct: 1, count: 2 })
	})
})

it('selects the smaller estimate and keeps an exact tie inline', () => {
	expect(selectCostVenue(1, 2)).toBe('inline')
	expect(selectCostVenue(2, 1)).toBe('worker')
	expect(selectCostVenue(2, 2)).toBe('inline')
})

it('the declared paired fixture has untouched test size groups', () => {
	const rows = DECISION_ROWS
	expect(readCostTraining(rows).map((row) => row.count)).toEqual([8, 32, 128])
	expect(rows.filter((row) => row.split === 'test').map((row) => row.count)).toEqual([64, 256])
	expect(rows.map((row) => row.inline)).toEqual([32, 128, 256, 512, 1024])
	expect(rows.map((row) => row.worker)).toEqual([208, 232, 264, 328, 456])
	expect(rows.every(Object.isFrozen)).toBe(true)
})

it('the threshold fits cost and exposes an imperfect withheld boundary', () => {
	const rows = DECISION_ROWS
	const rule = fitCostRule(rows)
	expect(rule).toEqual({ strategy: 'threshold', limit: 128, lower: 'inline', upper: 'worker' })
	expect(selectCostRule(rule, 32, 4)).toBe('inline')
	expect(selectCostRule(rule, 64, 4)).toBe('worker')
	const held = rows.find((row) => row.count === 64)
	if (held === undefined) throw new Error('The declared held-out case is missing.')
	expect(buildCostSelection(held, selectCostRule(rule, 64, 4), 0).regret).toBe(8)
})

it('the threshold admits reverse orientations rather than assuming bigger means parallel', () => {
	const rows = DECISION_ROWS.map((row) => ({ ...row, inline: row.worker, worker: row.inline }))
	expect(fitCostRule(rows)).toEqual({
		strategy: 'threshold',
		limit: 128,
		lower: 'worker',
		upper: 'inline',
	})
})

it('exact training ties prefer the simpler fixed-inline policy', () => {
	const rows = DECISION_ROWS.map((row) => ({ ...row, worker: row.inline }))
	expect(fitCostRule(rows)).toEqual({ strategy: 'fixed', choice: 'inline' })
})

it('a uniformly faster worker route can win without a numeric sentinel threshold', () => {
	const rows = DECISION_ROWS.map((row) => ({ ...row, worker: 0 }))
	expect(fitCostRule(rows)).toEqual({ strategy: 'fixed', choice: 'worker' })
})

it('fitted rules are independent of row ordering and caller mutation', () => {
	const rows = DECISION_ROWS
	const before = JSON.stringify(rows)
	const rule = fitCostRule(rows)
	expect(rule).toEqual(fitCostRule(rows.toReversed()))
	expect(JSON.stringify(rows)).toBe(before)
	expect(Object.isFrozen(rule)).toBeTruthy()
})

it('test outcomes are never read by baseline fitting', () => {
	const rows = DECISION_ROWS
	const poisoned = rows.map((row) =>
		row.split === 'train'
			? row
			: Object.defineProperties(
					{ ...row },
					{
						inline: {
							get() {
								throw new Error('Test outcome leakage')
							},
						},
						worker: {
							get() {
								throw new Error('Test outcome leakage')
							},
						},
					},
				),
	)
	expect(fitCostRule(poisoned)).toEqual(fitCostRule(rows))
})

it('missing training data is rejected rather than fitted from test rows', () => {
	expect(() => fitCostRule([])).toThrow(/training workloads/)
	expect(() => fitCostRule(DECISION_ROWS.filter((row) => row.split === 'test'))).toThrow(
		/training workloads/,
	)
})

it('sparse observation collections cannot silently drop missing cases', () => {
	expect(() => readCostTraining(new Array<CostRow>(2))).toThrow(/dense collection/)
})

it('nonfinite or negative training costs are refused', () => {
	for (const value of [NaN, Infinity, -1]) {
		expect(() => fitCostRule(DECISION_ROWS.map((row) => ({ ...row, inline: value })))).toThrow(
			/finite nonnegative/,
		)
	}
})

it('bounded dimensions are enforced before a baseline is fitted', () => {
	for (const count of [0, 513, 1.5, Infinity]) {
		expect(() => fitCostRule(DECISION_ROWS.map((row) => ({ ...row, count })))).toThrow(
			/bounded training/,
		)
	}
})

it('the rule survives JSON restoration', () => {
	const rule = fitCostRule(DECISION_ROWS)
	expect(JSON.parse(JSON.stringify(rule))).toEqual(rule)
})

it('invalid dimensions fail before a route is selected', () => {
	const rule = fitCostRule(DECISION_ROWS)
	expect(() => selectCostRule(rule, 1.5, 4)).toThrow(/bounded integer/)
	expect(() => selectCostRule(rule, 8, 49)).toThrow(/bounded integer/)
})

it('finds the workloads two policies routed differently', () => {
	const held = DECISION_ROWS.filter((row) => row.split === 'test')
	const inline = summarizeCostSelections(
		'linear',
		held.map((row) => buildCostSelection(row, 'inline', 0)),
	)
	const split = summarizeCostSelections('dense', [
		...held.slice(0, -1).map((row) => buildCostSelection(row, 'inline', 0)),
		...held.slice(-1).map((row) => buildCostSelection(row, 'worker', 0)),
	])
	expect(findCostDisputes(inline, inline)).toEqual([])
	expect(findCostDisputes(inline, split)).toEqual(['case-256'])
	expect(Object.isFrozen(findCostDisputes(inline, split))).toBe(true)
})

it('refuses a dispute over different workloads, which would compare nothing', () => {
	const [first, second] = DECISION_ROWS.filter((row) => row.split === 'test')
	if (first === undefined || second === undefined) throw new Error('Expected two held-out rows.')
	const left = summarizeCostSelections('linear', [buildCostSelection(first, 'inline', 0)])
	const right = summarizeCostSelections('dense', [buildCostSelection(second, 'inline', 0)])
	const both = summarizeCostSelections('dense', [
		buildCostSelection(first, 'inline', 0),
		buildCostSelection(second, 'inline', 0),
	])
	const reversed = summarizeCostSelections('dense', [
		buildCostSelection(second, 'inline', 0),
		buildCostSelection(first, 'inline', 0),
	])
	expect(() => findCostDisputes(left, right)).toThrow(/same workloads/)
	expect(() => findCostDisputes(left, both)).toThrow(/same workloads/)
	expect(() => findCostDisputes(both, reversed)).toThrow(/same workloads/)
})

it('refuses a tally that a repeated workload or an unknown dispute would miscount', () => {
	const [first, second] = DECISION_ROWS.filter((row) => row.split === 'test')
	if (first === undefined || second === undefined) throw new Error('Expected two held-out rows.')
	const repeated = summarizeCostSelections('dense', [
		buildCostSelection(first, 'inline', 0),
		buildCostSelection(first, 'worker', 0),
	])
	const metric = summarizeCostSelections('dense', [
		buildCostSelection(first, 'inline', 0),
		buildCostSelection(second, 'inline', 0),
	])
	expect(() => tallyCostAgreement(repeated, [first.id])).toThrow(/unique workloads/)
	expect(() => tallyCostAgreement(metric, ['absent'])).toThrow(/unique workloads/)
})

it('counts a policy record separately where the models agreed and disagreed', () => {
	const held = DECISION_ROWS.filter((row) => row.split === 'test')
	const metric = summarizeCostSelections(
		'dense',
		held.map((row) => buildCostSelection(row, 'inline', 0)),
	)
	expect(metric.selections.map((selection) => selection.correct)).toEqual([true, false])
	expect(tallyCostAgreement(metric, [])).toEqual({
		agreed: { correct: 1, count: 2 },
		disputed: { correct: 0, count: 0 },
	})
	expect(tallyCostAgreement(metric, ['case-256'])).toEqual({
		agreed: { correct: 1, count: 1 },
		disputed: { correct: 0, count: 1 },
	})
	expect(tallyCostAgreement(metric, ['case-64'])).toEqual({
		agreed: { correct: 0, count: 1 },
		disputed: { correct: 1, count: 1 },
	})
})

it('decision overhead is charged exactly once and route errors remain separate', () => {
	const row = buildCostRow({ id: 'held', family: 'held', split: 'test', count: 64, factors: 4 }, [
		{ inline: 2, worker: 5, order: ['inline', 'worker'] },
	])
	expect(buildCostSelection(row, 'worker', 0.25)).toEqual({
		id: 'held',
		choice: 'worker',
		duration: 5.25,
		regret: 3.25,
		overhead: 0.25,
		correct: false,
	})
	const metric = summarizeCostSelections('threshold', [
		buildCostSelection(row, 'worker', 0.25),
		buildCostSelection(row, 'inline', 0.25),
	])
	expect(metric.route).toBe(3)
	expect(metric.overhead).toBe(0.5)
	expect(metric.regret).toBe(3.5)
	expect(metric.duration).toBe(7.5)
	expect(metric.correct).toBe(1)
	expect(metric.mean).toBe(1.75)
	expect(metric.median).toBe(1.75)
	expect(metric.p95).toBe(3.25)
	expect(metric.maximum).toBe(3.25)
	expect(Object.isFrozen(metric.selections)).toBeTruthy()
	expect(metric.selections.every(Object.isFrozen)).toBeTruthy()
})

it('nearest-rank p95 is descriptive and equals the maximum on a small evaluation', () => {
	const selections = Array.from({ length: 6 }, (_, index): CostSelection => ({
		id: String(index),
		choice: 'inline',
		duration: index + 1,
		regret: index,
		overhead: 0,
		correct: index === 0,
	}))
	const metric = summarizeCostSelections('threshold', selections)
	expect(metric.p95).toBe(5)
	expect(metric.maximum).toBe(5)
	expect(metric.median).toBe(2.5)
})

it('all-equal route costs count both routes as correct, without erasing overhead', () => {
	const row = buildCostRow({ id: 'ties', family: 'ties', split: 'test', count: 8, factors: 4 }, [
		{ inline: 2, worker: 2, order: ['inline', 'worker'] },
	])
	expect(buildCostSelection(row, 'worker', 0.1).correct).toBe(true)
	expect(buildCostSelection(row, 'worker', 0.1).regret).toBe(0.1)
})

it('invalid replay entries and total overflow are refused', () => {
	expect(() => summarizeCostSelections('inline', [])).toThrow(/nonempty/)
	expect(() => summarizeCostSelections('inline', new Array<CostSelection>(1))).toThrow(/nonempty/)
	expect(() =>
		summarizeCostSelections('inline', [
			{ id: 'bad', choice: 'inline', duration: 1, regret: 0, overhead: 1, correct: true },
		]),
	).toThrow(/consistent costs/)
	expect(() =>
		summarizeCostSelections(
			'inline',
			Array.from({ length: 2 }, (_, index): CostSelection => ({
				id: String(index),
				choice: 'inline',
				duration: Number.MAX_VALUE,
				regret: 0,
				overhead: 0,
				correct: true,
			})),
		),
	).toThrow(/totals exceeded/)
})
