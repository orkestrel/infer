import { describe, expect, it } from 'vitest'
import { createDecisionModel } from '@orkestrel/learn'
import { createLoanRecipe } from './setup.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { isRecord, optionalShape, numberShape, objectShape } from '@orkestrel/contract'
import { join } from 'node:path'
import { writeFile } from 'node:fs/promises'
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
			expect(buildDecisionStudyAnswers(initial, truth, 'B')).toEqual({})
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
					expect.objectContaining({ trial: 'r1-s1-a4', status: 'unexecuted', cases: ['hand'] }),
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

	it('limits A to questions and B to displayed corrections', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const initial = await model.decide('loan: amount 50000, income 120000')
			const truth = { id: 'hand', recipe, subject: { amount: 60000, income: 120000, years: 3 } }
			expect(buildDecisionStudyAnswers(initial, truth, 'A')).toEqual({ years: 3 })
			expect(buildDecisionStudyAnswers(initial, truth, 'B')).toEqual({ years: 3, amount: 60000 })
			const a = await continueDecisionStudy(model, initial, truth, { person: 'A' })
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
			const trace = await continueDecisionStudy(model, initial, truth, { person: 'A' })
			expect(trace.selection).toBe('loan')
			expect(trace.final?.status).toBe('asked')
			expect(trace.extra?.status).toBe('decided')
			expect(trace.supplied).toBeUndefined()
			expect(trace.extraAnswers).toEqual(truth.subject)
			const outside = await continueDecisionStudy(model, initial, truth, {
				person: 'A',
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
				{ person: 'B' },
			)
			expect(trace.initial).toEqual(initial)
			expect(trace.final).toBeUndefined()
			expect(trace.supplied).toBeUndefined()
		} finally {
			model.destroy()
		}
	})

	it('holds both people for each route', () => {
		expect(DECISION_STUDY_ARMS).toEqual([
			'2b/A',
			'2b/B',
			'4b/A',
			'4b/B',
			'interpret/A',
			'interpret/B',
			'plain/A',
			'plain/B',
		])
	})
})
