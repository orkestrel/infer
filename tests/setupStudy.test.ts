import * as study from './setupStudy.js'
import { describe, expect, it } from 'vitest'
import { createDecisionModel } from '@orkestrel/learn'
import { createLoanRecipe } from './setup.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { isRecord, optionalShape, numberShape, objectShape } from '@orkestrel/contract'
import { join } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import { PREP_RECIPES } from '../tmp/m3-prep/recipes.ts'
import { parseJSON, isBoundedJSONRecord } from '@orkestrel/contract'
import {
	DECISION_STUDY_ARMS,
	assertDecisionStudyEndpoint,
	buildDecisionStudyAnswers,
	continueDecisionStudy,
	proveDecisionStudyResume,
	loadDecisionStudyScorer,
	computeDecisionStudyIntervals,
	meetsDecisionStudyBar,
	summarizeDecisionStudyTiming,
	buildDecisionStudyLegacy,
	DecisionStudyPlain,
	loadDecisionStudyRule,
	scoreDecisionStudyTrace,
} from './setupStudy.js'

describe('decision study infrastructure', () => {
	it('keeps A extra answers limited to current questions', async () => {
		const recipe = PREP_RECIPES.find((entry) => entry.id === 'museum')
		if (recipe === undefined) throw new Error('Missing museum recipe.')
		const model = createDecisionModel({ recipes: PREP_RECIPES })
		try {
			const initial = await model.decide('Please help me, amount 5009.')
			expect(initial.basis).toEqual([])
			const trace = await continueDecisionStudy(
				model,
				initial,
				{
					id: 'hand-extra',
					recipe,
					subject: { amount: 9002, damage: 5, records: 3 },
				},
				{},
			)
			expect(trace.extraAnswers).toEqual({ damage: 5, records: 3 })
		} finally {
			model.destroy()
		}
	})
	it('answers reached control questions with A without unasked corrections', async () => {
		const rule = await loadDecisionStudyRule(
			'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
		)
		const plain = new DecisionStudyPlain(PREP_RECIPES, rule, {
			actions: {},
			domains: Object.fromEntries(PREP_RECIPES.map((recipe) => [recipe.id, recipe.words])),
		})
		const model = createDecisionModel({ recipes: PREP_RECIPES })
		try {
			for (const [id, message, subject] of [
				[
					'museum',
					'museum accession: amount 150000, records 3, damage 5.',
					{ amount: 150000, records: 3, damage: 5, clearance: true },
				],
				[
					'laboratory',
					'laboratory: hours 30, training 10, hazard 0.',
					{ hours: 30, training: 10, hazard: 0, supervision: 30 },
				],
			]) {
				if (typeof id !== 'string' || typeof message !== 'string' || !isBoundedJSONRecord(subject))
					throw new Error('Invalid fixture.')
				const recipe = PREP_RECIPES.find((entry) => entry.id === id)
				if (recipe === undefined) throw new Error('Missing recipe.')
				for (const route of [plain, model]) {
					const trace = await continueDecisionStudy(
						route,
						await route.decide(message),
						{ id, recipe, subject },
						{},
					)
					expect(trace.final?.status).toBe('decided')
				}
			}
		} finally {
			plain.destroy()
			model.destroy()
		}
	})
	it('fix row 8 routes frozen challenge labels through both scorer call sites', async () => {
		const labels = parseJSON(await readFile('tmp/m3-prep/challenge.json', 'utf8'))
		if (!Array.isArray(labels)) throw new Error('Missing labels.')
		const model = createDecisionModel({ recipes: PREP_RECIPES })
		try {
			for (const path of ['tmp/m3-prep/scorer.ts', 'tmp/m3-scorer/scorer.ts']) {
				const scorer = await loadDecisionStudyScorer(join(process.cwd(), path))
				const count = labels.filter(
					(label) =>
						isRecord(label) && label.expected === 'question' && typeof label.field === 'string',
				).length
				for (const label of labels) {
					if (!isRecord(label) || label.expected !== 'question' || typeof label.field !== 'string')
						continue
					const recipe = PREP_RECIPES.find((entry) => entry.id === label.recipe)
					if (recipe === undefined) throw new Error('Missing recipe.')
					const initial = await model.decide('Please help', { recipe: recipe.id })
					const trace = {
						...label,
						population: 'challenge',
						initial,
						truth: {
							id: String(label.id),
							recipe,
							subject: isBoundedJSONRecord(label.subject) ? label.subject : {},
						},
					}
					const output = scoreDecisionStudyTrace(scorer, trace)
					expect(output).toMatchObject(
						isBoundedJSONRecord(label.subject) ? { score: { caught: true } } : { caught: true },
					)
					const wrong = { ...initial, status: 'decided', questions: [], decision: 'approved' }
					expect(scoreDecisionStudyTrace(scorer, { ...trace, initial: wrong })).toMatchObject(
						isBoundedJSONRecord(label.subject)
							? { initialScore: { category: 'wrong' } }
							: { wrong: true, caught: false },
					)
				}
				expect(count).toBe(8)
				const recipe = PREP_RECIPES.find((entry) => entry.id === 'museum')
				if (recipe === undefined) throw new Error('Missing museum.')
				const subject = { amount: 150000, records: 3, damage: 5, clearance: true }
				const initial = await model.decide('museum: amount 50000, records 3, damage 5.')
				expect(
					scoreDecisionStudyTrace(scorer, {
						population: 'challenge',
						subject,
						initial,
						truth: { id: 'resolved', recipe, subject },
					}),
				).toMatchObject({ score: { category: 'direct' } })
			}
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
	it('adapts required and authored defaults and preserves reached program questions', async () => {
		const base = createLoanRecipe()
		const defaulted = {
			...base,
			shape: objectShape({
				...base.shape.properties,
				collateral: optionalShape(numberShape(), { default: 7000 }),
			}),
		}
		expect(buildDecisionStudyLegacy(defaulted)).toMatchObject({
			mappings: expect.arrayContaining([
				expect.objectContaining({ entity: 'amount', required: true }),
				expect.objectContaining({ entity: 'collateral', required: false }),
			]),
			defaults: [{ field: 'collateral', value: 7000 }],
		})
		expect(buildDecisionStudyLegacy(base)).toMatchObject({ defaults: [] })
		const plain = new DecisionStudyPlain(
			[base],
			await loadDecisionStudyRule('C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'),
			{ actions: {}, domains: { loan: ['loan'] } },
		)
		try {
			const initial = await plain.decide('loan: amount 150000, income 120000, years 3')
			expect(initial.questions).toEqual(
				expect.arrayContaining([expect.objectContaining({ field: 'collateral' })]),
			)
			const truth = {
				id: 'hand',
				recipe: base,
				subject: { amount: 150000, income: 120000, years: 3 },
			}
			expect(buildDecisionStudyAnswers(initial, truth)).toEqual({})
			expect((await plain.answer(initial, { collateral: 'invalid' })).status).not.toBe('decided')
			expect((await plain.answer(initial, { collateral: 15000 })).status).toBe('decided')
		} finally {
			plain.destroy()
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
	it('preserves sealed bytes and names a killed trial on process resume', async () => {
		const scratch = createScratch({ prefix: 'decision-resume-' })
		try {
			const proof = await proveDecisionStudyResume(join(scratch.path, 'run'))
			if (!isRecord(proof)) throw new Error('Expected a resume receipt.')
			expect(proof.before).toEqual(proof.after)
			expect(proof.before).toHaveLength(10)
			expect(proof.resumed).toBe(0)
			expect(proof.receipts).toEqual(
				expect.arrayContaining([
					expect.objectContaining({ trial: 'r1-s1-a3', status: 'interrupted', cases: ['hand'] }),
				]),
			)
		} finally {
			await destroyScratch(scratch)
		}
	}, 60000)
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
	it('fix row 15 declares the absolute methods and diagnostic order', async () => {
		const truth = await readFile('tmp/m3-prep/truth.md', 'utf8')
		expect(truth).toContain('one-sided 95 percent binomial')
		expect(truth).toContain('order-statistic')
		expect(truth).toContain('independent')
		const run = await readFile('tmp/m3-prep/run.md', 'utf8')
		expect(run).toContain('structural ceiling, the superseded diagnostic, the sixth check')
	})
})
