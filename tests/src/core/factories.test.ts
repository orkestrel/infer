import { createDecisionModel, isDecisionModelError, DecisionModelError } from '@src/core'
import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'
import {
	createAuthoredLoanInput,
	DECISION_MODEL_AUTHORING_MESSAGES,
	DECISION_MODEL_AMBIGUOUS_MESSAGES,
} from '../../setup.js'
import { createRecipe, createRestriction, createReferral } from '@src/core'
import {
	nullableShape,
	numberShape,
	objectShape,
	optionalShape,
	stringShape,
} from '@orkestrel/contract'
import { createAtom } from '@orkestrel/reason'
import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'

describe('recipe authoring', () => {
	it.each([
		...DECISION_MODEL_AUTHORING_MESSAGES,
		...DECISION_MODEL_AMBIGUOUS_MESSAGES,
		'loan: amount 50000, income 120000, years 3'.padEnd(INTERPRET_TEXT_LIMIT),
		'x'.repeat(INTERPRET_TEXT_LIMIT + 1),
	])('matches the complete visible result for message %#', async (message) => {
		const full = createDecisionModel({ recipes: [createLoanRecipe()] })
		const authored = createDecisionModel({ recipes: [createRecipe(createAuthoredLoanInput())] })
		try {
			for (const selection of [
				undefined,
				{ recipe: 'loan' },
				{ recipe: 'none' },
				{ recipe: 'typo' },
			]) {
				const baseline = await full.decide(message, selection)
				const candidate = await authored.decide(message, selection)
				const { result: _evidence, ...expected } = baseline
				const { result: _compiled, ...actual } = candidate
				expect(actual).toEqual(expected)
				expect(
					JSON.stringify([candidate.basis, candidate.questions, candidate.reasons]),
				).not.toContain('@learn:rule:')
				for (const answers of [
					{ years: 3, income: 120000, collateral: 50000 },
					{ years: -3 },
					{ yeers: 3 },
					{ amount: 450, years: 3 },
					{ recipe: 'loan' },
				]) {
					const { result: _left, ...left } = await full.answer(
						JSON.parse(JSON.stringify(baseline)),
						answers,
					)
					const { result: _right, ...right } = await authored.answer(
						JSON.parse(JSON.stringify(candidate)),
						answers,
					)
					expect(right).toEqual(left)
					expect(JSON.stringify([right.basis, right.questions, right.reasons])).not.toContain(
						'@learn:rule:',
					)
				}
			}
		} finally {
			full.destroy()
			authored.destroy()
		}
	})
	it('keeps the disabled cap and generated keys out of every person-facing field', async () => {
		const model = createDecisionModel({
			recipes: [createRecipe({ ...createAuthoredLoanInput(), limit: 'none' })],
		})
		try {
			for (const [message, decision] of [
				['loan: amount 5000000, income 120000, years 3, collateral 50000', 'approved'],
				['loan: amount 5000000, income 120000, years 1, collateral 50000', 'denied'],
				['loan: amount 5000000, income 5000, years 3, collateral 50000', 'submitted'],
				['loan: amount 5000000, income 120000, years 3', undefined],
			]) {
				const result = await model.decide(message)
				expect(result.decision).toBe(decision)
				expect(JSON.stringify([result.reasons, result.basis, result.questions])).not.toMatch(
					/@learn:rule:|disabled|Skipped rule|\bcap\b/,
				)
			}
		} finally {
			model.destroy()
		}
	})
	it('constructs restrictions and referrals without changing premises or messages', () => {
		const premises = [createAtom('years', 'below', 2)]
		expect(createRestriction('history', premises, 'Two years.')).toEqual({
			id: 'history',
			premises,
			message: 'Two years.',
			effect: 'restriction',
		})
		expect(createReferral('review', premises, 'Review.')).toEqual({
			id: 'review',
			premises,
			message: 'Review.',
			effect: 'referral',
		})
	})
	it("requires a finite limit or 'none' and refuses null", () => {
		const { limit: _limit, ...input } = createAuthoredLoanInput()
		for (const invalid of [
			input,
			{ ...input, limit: undefined },
			{ ...input, limit: null },
			{ ...input, limit: 'unlimited' },
			{ ...input, limit: Infinity },
			{ ...input, limit: NaN },
		])
			expect(() => Reflect.apply(createRecipe, undefined, [invalid])).toThrow(DecisionModelError)
		for (const invalid of [input, { ...input, limit: null }, { ...input, limit: 'unlimited' }])
			expect(() => Reflect.apply(createRecipe, undefined, [invalid])).toThrow(
				"Declare a finite limit or 'none' for no limit.",
			)
		expect(createRecipe({ ...input, limit: 0 }).authority.rules[0]?.enabled).not.toBe(false)
		expect(createRecipe({ ...input, limit: 'none' }).authority.rules[0]?.enabled).toBe(false)
	})
	it('requires a declared numeric total that cannot be absent or null', () => {
		const input = createAuthoredLoanInput()
		for (const total of ['missing', ''])
			expect(() => createRecipe({ ...input, total })).toThrow(DecisionModelError)
		for (const amount of [
			stringShape(),
			nullableShape(numberShape()),
			optionalShape(numberShape()),
		])
			expect(() =>
				createRecipe({ ...input, shape: objectShape({ ...input.shape.properties, amount }) }),
			).toThrow(DecisionModelError)
		expect(
			createRecipe({
				...input,
				shape: objectShape({
					...input.shape.properties,
					amount: optionalShape(numberShape(), { default: 7 }),
				}),
			}).rating.lines,
		).toHaveLength(1)
	})
	it('refuses malformed shapes, defaults, rules, and duplicate ids through creation', () => {
		const input = createAuthoredLoanInput()
		for (const invalid of [
			{
				...input,
				shape: { category: 'object', properties: { amount: { category: 'number', min: 'bad' } } },
			},
			{
				...input,
				shape: objectShape({
					...input.shape.properties,
					amount: optionalShape(numberShape({ min: 1 }), { default: -1 }),
				}),
			},
			{ ...input, rules: [...input.rules, ...input.rules] },
			{ ...input, rules: [] },
			{ ...input, rules: [{ id: 'bad', premises: [], effect: 'condition', message: 'No.' }] },
			{ ...input, rules: [{ id: 'bad', premises: [], effect: 'restriction', message: 'No.' }] },
			{ ...input, words: ['equipment loan'] },
		])
			expect(() => Reflect.apply(createRecipe, undefined, [invalid])).toThrow(DecisionModelError)
	})
	it('refuses generated conclusion keys in declared fields and premises', () => {
		const input = createAuthoredLoanInput()
		expect(() =>
			createRecipe({
				...input,
				shape: objectShape({ ...input.shape.properties, '@learn:rule:history': numberShape() }),
			}),
		).toThrow(DecisionModelError)
		for (const field of [
			'@learn:rule:history',
			['@learn:rule:history'],
			['qualification', 'gates', '@learn:rule:history'],
		])
			expect(() =>
				createRecipe({
					...input,
					rules: [
						...input.rules,
						createRestriction('other', [createAtom(field, 'equals', true)], 'No.'),
					],
				}),
			).toThrow(DecisionModelError)
	})
})

describe('model factory', () => {
	it('publishes the factory under the entity construction form', () => {
		expect(Reflect.get(entry, 'createDecisionModel')).toBeTypeOf('function')
		expect(Reflect.get(entry, 'createModel')).toBeUndefined()
	})
	it('creates an independent decision lifecycle for each caller', async () => {
		const first = createDecisionModel({ recipes: [createLoanRecipe()] })
		const second = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			first.destroy()
			expect((await first.decide('loan')).status).toBe('undecided')
			expect((await second.decide('loan: amount 50000, income 120000, years 3')).decision).toBe(
				'approved',
			)
		} finally {
			first.destroy()
			second.destroy()
		}
	})

	it('refuses empty and duplicate populations before accepting messages', () => {
		expect(() => createDecisionModel({ recipes: [] })).toThrow(DecisionModelError)
		const recipe = createLoanRecipe()
		expect(() => createDecisionModel({ recipes: [recipe, recipe] })).toThrow('unique')
		expect(isDecisionModelError(new DecisionModelError('Invalid population.'))).toBe(true)
	})
})
