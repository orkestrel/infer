import * as study from './setupStudy.js'
import { describe, expect, it } from 'vitest'
import { createDecisionModel } from '@orkestrel/learn'
import { createLoanRecipe } from './setup.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { isRecord } from '@orkestrel/contract'
import { join } from 'node:path'
import { writeFile } from 'node:fs/promises'
import {
	DECISION_STUDY_ARMS,
	assertDecisionStudyEndpoint,
	buildDecisionStudyAnswers,
	continueDecisionStudy,
	loadDecisionStudyScorer,
	computeDecisionStudyIntervals,
	meetsDecisionStudyBar,
	summarizeDecisionStudyTiming,
	scoreDecisionStudyTrace,
} from './setupStudy.js'

describe('decision study infrastructure', () => {
	it('keeps A extra answers limited to current questions', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('Please help me, amount 5009.')
			expect(initial.basis).toEqual([])
			const trace = await continueDecisionStudy(
				model,
				initial,
				{
					id: 'hand-extra',
					recipe,
					subject: { amount: 9002, income: 120000, years: 3 },
				},
				{},
			)
			expect(trace.extraAnswers).toEqual({ income: 120000, years: 3 })
		} finally {
			model.destroy()
		}
	})
	it.each([{}, { years: 3 }])(
		'refuses recorded answers without a round before either path-loaded scorer',
		async (supplied) => {
			const scratch = createScratch({ prefix: 'decision-corrupt-' })
			const recipe = createLoanRecipe()
			const model = createDecisionModel({ recipes: [recipe] })
			try {
				const initial = await model.decide('please help')
				for (const name of ['first', 'second']) {
					const path = join(scratch.path, `${name}.ts`)
					await writeFile(
						path,
						['scoreTrace', 'scoreOutside', 'computeTruth']
							.map((entry) => `export function ${entry}() { throw new Error('must not run') }`)
							.join('\n'),
					)
					const scorer = await loadDecisionStudyScorer(path)
					for (const population of ['main', 'outside', 'challenge']) {
						const trace = {
							truth: { id: 'hand', recipe, subject: {} },
							initial,
							supplied,
							population,
						}
						expect(scoreDecisionStudyTrace(scorer, trace)).toBeUndefined()
						expect(scoreDecisionStudyTrace(scorer, { ...trace, extra: initial })).toBeUndefined()
						expect(() => scoreDecisionStudyTrace(scorer, { ...trace, final: initial })).toThrow(
							'must not run',
						)
					}
				}
			} finally {
				model.destroy()
				await destroyScratch(scratch)
			}
		},
	)
	it('retains initial, round and extra stage order in opaque outside scoring', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('please help')
			const final = await model.decide('loan: amount 50000, income 120000, years 3')
			const extra = await model.decide('please help', { recipe: 'none' })
			const output = scoreDecisionStudyTrace(
				{
					scoreTrace() {
						throw new Error('wrong scorer')
					},
					computeTruth() {
						throw new Error('wrong scorer')
					},
					scoreOutside(results) {
						return results.map((result) => result.status)
					},
				},
				{
					truth: { id: 'hand', recipe, subject: {} },
					population: 'outside',
					initial,
					final,
					extra,
				},
			)
			expect(output).toEqual(['asked', 'decided', 'undecided'])
		} finally {
			model.destroy()
		}
	})
	it('names each missing scorer export without calling the module', async () => {
		const scratch = createScratch({ prefix: 'decision-contract-' })
		try {
			for (const missing of ['scoreTrace', 'scoreOutside', 'computeTruth']) {
				const path = join(scratch.path, `${missing}.ts`)
				await writeFile(
					path,
					['scoreTrace', 'scoreOutside', 'computeTruth']
						.filter((name) => name !== missing)
						.map((name) => `export function ${name}() { throw new Error('must not run') }`)
						.join('\n'),
				)
				await expect(loadDecisionStudyScorer(path)).rejects.toThrow(missing)
			}
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('preserves paired recipe strata and fixes the nonscalar bar and timing quantiles', () => {
		const pairs = [
			{
				id: 'a',
				recipe: 'one',
				model: { direct: 1, round: 1, wrong: 0 },
				control: { direct: 0, round: 0, wrong: 0 },
			},
			{
				id: 'b',
				recipe: 'two',
				model: { direct: 0, round: 1, wrong: 0 },
				control: { direct: 0, round: 1, wrong: 0 },
			},
		]
		const intervals = computeDecisionStudyIntervals(pairs)
		expect(intervals.direct).toEqual({ point: 0.5, lower: 0.5, upper: 0.5 })
		expect(intervals.round).toEqual({ point: 0.5, lower: 0.5, upper: 0.5 })
		expect(computeDecisionStudyIntervals(pairs.toReversed())).toEqual(intervals)
		expect(meetsDecisionStudyBar(intervals, 2000)).toBe(true)
		expect(meetsDecisionStudyBar(intervals, 2001)).toBe(false)
		expect(
			meetsDecisionStudyBar({ ...intervals, wrong: { point: 0, lower: 0, upper: 0.0051 } }, 1000),
		).toBe(false)
		expect(
			meetsDecisionStudyBar(
				{ ...intervals, direct: { point: -0.011, lower: -0.02, upper: 0 } },
				1000,
			),
		).toBe(false)
		expect(summarizeDecisionStudyTiming([4, 1, 3, 2])).toEqual({
			count: 4,
			median: 2.5,
			p95: 4,
			maximum: 4,
		})
	})
	it('refuses every endpoint except the dedicated daemon', () => {
		expect(() => assertDecisionStudyEndpoint('http://127.0.0.1:11435')).not.toThrow()
		for (const endpoint of [
			'http://127.0.0.1:11434',
			'http://localhost:11435',
			'https://127.0.0.1:11435',
			'http://127.0.0.1:11435/',
			'http://127.0.0.1:11435@evil.example',
		])
			expect(() => assertDecisionStudyEndpoint(endpoint)).toThrow('dedicated')
	})

	it('limits A to asked fields and leaves an unasked wrong value unchanged', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('loan: amount 50000, income 120000')
			const truth = { id: 'hand', recipe, subject: { amount: 60000, income: 120000, years: 3 } }
			expect(buildDecisionStudyAnswers(initial, truth)).toEqual({ years: 3 })
			const a = await continueDecisionStudy(model, initial, truth, {})
			expect(a.supplied).toEqual({ years: 3 })
			expect(a.final?.status).toBe('decided')
			expect(a.extra).toBeUndefined()
		} finally {
			model.destroy()
		}
	})

	it('keeps recipe selection and a later field answer in separate rounds', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('please help')
			const truth = { id: 'hand', recipe, subject: { amount: 50000, income: 120000, years: 3 } }
			const trace = await continueDecisionStudy(model, initial, truth, {})
			expect(trace.selection).toBe('loan')
			expect(trace.final?.status).toBe('asked')
			expect(trace.extra?.status).toBe('decided')
			expect(trace.supplied).toBeUndefined()
			expect(trace.extraAnswers).toEqual(truth.subject)
			const outside = await continueDecisionStudy(model, initial, truth, {
				outside: true,
			})
			expect(outside.selection).toBe('none')
			expect(outside.final?.status).toBe('undecided')
		} finally {
			model.destroy()
		}
	})

	it('never intervenes in an initial decision', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('loan: amount 50000, income 120000, years 3')
			const trace = await continueDecisionStudy(
				model,
				initial,
				{ id: 'hand', recipe, subject: { amount: 60000, income: 120000, years: 3 } },
				{},
			)
			expect(trace.initial).toEqual(initial)
			expect(trace.final).toBeUndefined()
			expect(trace.supplied).toBeUndefined()
		} finally {
			model.destroy()
		}
	})

	it('holds the three A routes with controls first', () => {
		expect(DECISION_STUDY_ARMS).toEqual(['interpret/A', 'plain/A', '2b/A'])
	})
})

describe('M3 declared absolute readings', () => {
	it('fix row 12 separates supported points, missing timings, and incomplete runs', () => {
		const module: unknown = study
		if (!isRecord(module) || typeof module.buildDecisionStudyBars !== 'function')
			throw new Error('Missing bar readings.')
		const ids = Array.from({ length: 299 }, (_, index) => String(index))
		const arms = ['2b-a', 'interpret-a']
		const rows = arms.flatMap((arm) =>
			ids.map((id) => ({
				id,
				arm,
				recipe: 'hand',
				population: 'main',
				metadata: { outcome: 'approved' },
				operational: false,
				readerFailure: null,
				output: { score: { category: 'direct' } },
			})),
		)
		const receipts = arms.map((arm) => ({
			arm,
			trial: arm,
			scenario: 'main-1',
			cases: ids,
			status: 'sealed',
			failures: 0,
			operational: {
				measurements: ids.map((id) => ({
					id,
					automatic: 1000,
					choice: [200],
					fill: [500],
					remainder: 300,
				})),
			},
		}))
		const bars: unknown = module.buildDecisionStudyBars(rows, receipts, true)
		if (!Array.isArray(bars)) throw new Error('Missing bars.')
		expect(bars).toHaveLength(8)
		expect(bars.every((bar: unknown) => isRecord(bar) && bar.verdict === 'Met')).toBe(true)
		const incomplete: unknown = module.buildDecisionStudyBars(rows, receipts, false)
		if (!Array.isArray(incomplete)) throw new Error('Missing incomplete reading.')
		expect(incomplete.every((bar: unknown) => isRecord(bar) && bar.verdict === 'No reading')).toBe(
			true,
		)
		const missing = receipts.map((receipt) => ({
			...receipt,
			operational: { measurements: receipt.operational.measurements.slice(1) },
		}))
		expect(module.buildDecisionStudyBars(rows, missing, true)).toEqual(
			expect.arrayContaining([
				expect.objectContaining({
					name: 'automatic median',
					count: 298,
					scheduled: 299,
					verdict: 'No reading',
				}),
			]),
		)
	})
	it('fix row 12 reports exact binomial and median bounds', () => {
		const module: unknown = study
		if (
			!isRecord(module) ||
			typeof module.computeDecisionStudyBounds !== 'function' ||
			typeof module.computeDecisionStudyMedian !== 'function'
		)
			throw new Error('Missing absolute reading methods.')
		const first: unknown = module.computeDecisionStudyBounds(0, 299)
		const second: unknown = module.computeDecisionStudyBounds(0, 1710)
		if (!isRecord(first) || !isRecord(second)) throw new Error('Missing rate bounds.')
		expect(first.upper).toBeCloseTo(0.0099691468, 8)
		expect(second.upper).toBeCloseTo(0.0017503575, 7)
		expect(module.computeDecisionStudyMedian([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])).toMatchObject({
			median: 5.5,
			upper: 9,
		})
		expect(module.computeDecisionStudyMedian([1, 2, 3, 4])).toMatchObject({ upper: null })
	})
})
