import {
	createDecisionModel,
	isDecisionModelError,
	DecisionModelError,
	decisionModelResultContract,
	createRecipe,
} from '@src/core'
import {
	GUARD_DEPTH_LIMIT,
	isRecord,
	numberShape,
	objectShape,
	optionalShape,
} from '@orkestrel/contract'
import { createQualificationDefinition, createRuling } from '@orkestrel/qualifier'
import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'
import { createAtom, createLogicalDefinition, createRule } from '@orkestrel/reason'
import {
	createFailedLoanRecipe,
	createLoanRecipe as createHandBuiltLoanRecipe,
	DECISION_MODEL_AMBIGUOUS_MESSAGES,
	DECISION_MODEL_REFUSAL_CASES,
	createAuthoredLoanInput,
} from '../../setup.js'
import { describe, expect, it } from 'vitest'

describe.each([
	['family definitions', createHandBuiltLoanRecipe],
	['authoring form', () => createRecipe(createAuthoredLoanInput())],
] as const)('decision model with %s', (_form, createLoanRecipe) => {
	it.each(DECISION_MODEL_REFUSAL_CASES)(
		'carries the exact refused numbers for %s',
		async (message, refusals) => {
			const model = createDecisionModel({
				recipes: [{ ...createLoanRecipe(), aliases: { amount: ['value'] } }],
			})
			try {
				const result = await model.decide(message, { recipe: 'loan' })
				expect(result.status).toBe('asked')
				expect(result.refusals).toEqual(refusals)
			} finally {
				model.destroy()
			}
		},
	)
	it('recomputes JSON-held refusals and omits them when an answer decides', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 50000, income 120000, years 3 months')
			expect(asked.status).toBe('asked')
			expect(asked.refusals).toBeDefined()
			const restored: unknown = JSON.parse(JSON.stringify(asked))
			expect(decisionModelResultContract.is(restored)).toBe(true)
			const answers = { amount: 50000, income: 120000, years: 3, collateral: 0 }
			const answered = await model.answer(restored, answers)
			expect(answered.status).toBe('decided')
			expect(answered.decision).toBe('approved')
			expect(Object.hasOwn(answered, 'refusals')).toBe(false)
			const { refusals: _refusals, ...without } = asked
			const forged = {
				...asked,
				refusals: {
					items: [{ text: '"999"', start: 0, end: 1, reason: 'unanchored' }],
					omitted: 77,
				},
			}
			expect(await model.answer(forged, answers)).toEqual(await model.answer(without, answers))
			const incomplete = await model.decide('years 3 months', { recipe: 'loan' })
			const next = await model.answer(incomplete, { years: 3 })
			expect(next.status).toBe('asked')
			expect(next.refusals).toEqual(incomplete.refusals)
		} finally {
			model.destroy()
		}
	})
	it('retains a stray refusal when an answered doubt reaches an authority limit', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide(
				'loan: amount 5000000, income 120000, years 3 months, collateral 50000; 99',
			)
			expect(first.status).toBe('asked')
			const next = await model.answer(first, {
				amount: 5000000,
				income: 120000,
				years: 3,
				collateral: 50000,
			})
			expect(next.status).toBe('undecided')
			expect(next.refusals).toEqual({
				items: [
					{
						text: '"3"',
						start: 43,
						end: 44,
						reason: 'following-word',
						word: '"months,"',
						field: 'years',
					},
					{ text: '"99"', start: 71, end: 73, reason: 'unanchored' },
				],
				omitted: 0,
			})
			expect(next.reasons).toEqual(['The amount is above the limit of 2000000.'])
		} finally {
			model.destroy()
		}
	})
	it('caps refused numbers and omits records when no read refused a number', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const capped = await model.decide('7; '.repeat(40), { recipe: 'loan' })
			expect(capped.status).toBe('asked')
			expect(capped.refusals?.items).toHaveLength(32)
			expect(capped.refusals?.omitted).toBe(8)
			const plain = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(plain.decision).toBe('approved')
			const question = await model.decide('another request')
			expect(question.status).toBe('asked')
			const oversized = await model.decide('x'.repeat(INTERPRET_TEXT_LIMIT + 1))
			expect(oversized.status).toBe('undecided')
			for (const result of [plain, question, oversized])
				expect(Object.hasOwn(result, 'refusals')).toBe(false)
		} finally {
			model.destroy()
		}
	})
	it.each(['automatic', 'selected', 'answer'])(
		'accepts the text limit and refuses one more unit through %s',
		async (door) => {
			const model = createDecisionModel({ recipes: [createLoanRecipe()] })
			try {
				const message = 'loan: amount 50000, income 120000, years 3'.padEnd(INTERPRET_TEXT_LIMIT)
				const held = await model.decide('loan: amount 50000, income 120000')
				expect(held.status).toBe('asked')
				const accepted = await (door === 'answer'
					? model.answer({ ...held, message }, { years: 3 })
					: door === 'selected'
						? model.decide(message, { recipe: 'loan' })
						: model.decide(message))
				expect(accepted.status).toBe('decided')
				expect(accepted.decision).toBe('approved')
				expect(accepted.message).toBe(message)
				const refused = await (door === 'answer'
					? model.answer({ ...held, message: message + ' ' }, { years: 3 })
					: door === 'selected'
						? model.decide(message + ' ', { recipe: 'loan' })
						: model.decide(message + ' '))
				expect(refused).toEqual({
					status: 'undecided',
					message: '',
					answers: {},
					basis: [],
					questions: [],
					reasons: [`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`],
				})
			} finally {
				model.destroy()
			}
		},
	)
	it('refuses a declared-looking held result whose question contract is invalid', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 50000, income 120000')
			const invalid = { ...asked, questions: [{ field: 'years', question: 7, required: true }] }
			expect(await model.answer(invalid, { years: 3 })).toEqual({
				status: 'undecided',
				message: '',
				answers: {},
				basis: [],
				questions: [],
				reasons: ['Expected an asked result with a selected recipe.'],
			})
		} finally {
			model.destroy()
		}
	})
	it('refuses an unknown selected recipe instead of presenting another question', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const message = 'loan: amount 50000, income 120000, years 3'
			expect(await model.decide(message, { recipe: 'typo' })).toEqual({
				status: 'undecided',
				message,
				answers: {},
				basis: [],
				questions: [],
				reasons: ['The selected recipe does not exist. Choose a declared recipe id or none.'],
			})
		} finally {
			model.destroy()
		}
	})
	it('reports authored reasons for rulings, unread findings, conditions, limits, and an unrated outcome', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			expect((await model.decide('loan: amount 50000, income 120000, years 1')).reasons).toEqual([
				'Two years in business are required.',
			])
			expect((await model.decide('loan: amount 50000, income 5000, years 3')).reasons).toEqual([
				'Low income needs review.',
			])
			expect((await model.decide('loan: amount 500000, income 120000, years 3')).reasons).toEqual([
				'A large loan needs collateral.',
			])
		} finally {
			model.destroy()
		}
		const conditional = createDecisionModel({
			recipes: [
				{
					...recipe,
					qualification: {
						...recipe.qualification,
						rulings: [
							createRuling('review', 'gates', 'review', 'condition', {
								message: 'Low income carries a condition.',
							}),
						],
					},
				},
			],
		})
		try {
			const result = await conditional.decide('loan: amount 50000, income 5000, years 3')
			expect(result.status).toBe('decided')
			expect(result.decision).toBe('approved')
			expect(result.reasons).toEqual(['Low income carries a condition.'])
		} finally {
			conditional.destroy()
		}
		const unrated = createDecisionModel({
			recipes: [
				{
					...recipe,
					qualification: {
						...recipe.qualification,
						rulings: [
							createRuling('review', 'gates', 'review', 'restriction', {
								scope: 'amount',
								message: 'Low income removes the line.',
							}),
						],
					},
				},
			],
		})
		try {
			const result = await unrated.decide('loan: amount 50000, income 5000, years 3')
			expect(result.status).toBe('undecided')
			expect(result.decision).toBeUndefined()
			expect(result.reasons).toEqual(['Low income removes the line.'])
		} finally {
			unrated.destroy()
		}
		const limited = createDecisionModel({
			recipes: [
				{
					...recipe,
					authority: {
						...recipe.authority,
						rules: recipe.authority.rules.map((rule) => ({
							...rule,
							description: 'The amount is above the desk limit.',
						})),
					},
				},
			],
		})
		try {
			const result = await limited.decide(
				'loan: amount 5000000, income 120000, years 3, collateral 50000',
			)
			expect(result.status).toBe('undecided')
			expect(result.decision).toBeUndefined()
			expect(result.reasons).toEqual(['The amount is above the desk limit.'])
		} finally {
			limited.destroy()
		}
	})
	it('refuses answers beyond the JSON depth limit before returning a transportable result', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 50000, income 120000')
			const answers: unknown = JSON.parse(`{"years":${'['.repeat(8000)}3${']'.repeat(8000)}}`)
			const result = await model.answer(asked, answers)
			expect(() => JSON.stringify(result)).not.toThrow()
			expect(result.status).toBe('undecided')
			expect(result).toEqual({
				status: 'undecided',
				message: asked.message,
				answers: {},
				basis: [],
				questions: [],
				reasons: [`Answers must not exceed the JSON depth limit of ${GUARD_DEPTH_LIMIT}.`],
			})
			expect(decisionModelResultContract.is(result)).toBe(true)
			expect(JSON.parse(JSON.stringify(result))).toEqual(result)
			expect((await model.answer(asked, { years: 3 })).decision).toBe('approved')
		} finally {
			model.destroy()
		}
	})
	it('asks for a reached input beside a restriction and denies after the answer', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 500000, income 120000, years 1')
			expect(asked.status).toBe('asked')
			expect(asked.questions.map((question) => question.field)).toEqual(['collateral'])
			const answered = await model.answer(asked, { collateral: 50000 })
			expect(answered.status).toBe('decided')
			expect(answered.decision).toBe('denied')
			expect(answered.questions).toEqual([])
		} finally {
			model.destroy()
		}
	})
	it('refuses a qualification-scope fault that no declared answer can resolve', async () => {
		const recipe = createLoanRecipe()
		const first = createLogicalDefinition('a', 'First', [
			createRule(
				'flagged',
				[createAtom('collateral', 'below', 5)],
				createAtom('flag', 'equals', true),
			),
		])
		const second = createLogicalDefinition('b', 'Second', [
			createRule(
				'reads',
				[createAtom(['qualification', 'a', 'ghost'], 'equals', true)],
				createAtom('stop', 'equals', true),
			),
		])
		const model = createDecisionModel({
			recipes: [
				{
					...recipe,
					qualification: createQualificationDefinition('eligibility', 'E', [first, second], {
						rulings: [createRuling('r', 'b', 'reads', 'restriction', { message: 'Flagged.' })],
					}),
				},
			],
		})
		try {
			const result = await model.decide(
				'loan: amount 50000, income 120000, years 3, collateral 50000',
			)
			expect(result.status).toBe('undecided')
			expect(result.questions).toEqual([])
			expect(result.decision).toBeUndefined()
		} finally {
			model.destroy()
		}
	})
	it('closes answered doubts while retaining unanswered doubts and invalid answers', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({ recipes: [recipe] })
		try {
			const first = await model.decide('loan: amount 50000, income 120000, years 3; 99')
			expect(first.status).toBe('asked')
			const corrected = await model.answer(first, { amount: 60000 })
			expect(corrected.questions.map((question) => question.field)).toEqual(['collateral'])
			const closed = await model.answer(first, { collateral: 99 })
			expect(closed.status).toBe('decided')
			expect(closed.decision).toBe('approved')
			expect(closed.questions).toEqual([])
			const refused = await model.answer(first, { collateral: -1 })
			expect(refused.status).toBe('asked')
			expect(refused.questions.map((question) => [question.field, question.fault?.reason])).toEqual(
				[['collateral', 'constraint']],
			)
			const values: Readonly<Record<string, number>> = {
				amount: 50000,
				income: 120000,
				years: 3,
				collateral: 99,
			}
			for (const message of DECISION_MODEL_AMBIGUOUS_MESSAGES) {
				const forms = [await model.decide(message)]
				expect(forms[0]?.status).toBe('asked')
				for (const _ of Object.keys(recipe.shape.properties)) {
					const held = forms.at(-1)
					if (held?.status !== 'asked') break
					const answers = Object.fromEntries(
						held.questions.flatMap((question) =>
							typeof question.field === 'string' ? [[question.field, values[question.field]]] : [],
						),
					)
					forms.push(await model.answer(held, answers))
				}
				expect(forms.map((form) => form.status)).toEqual(['asked', 'decided'])
			}
		} finally {
			model.destroy()
		}
	})
	it('reads an object default through the same path with or without explicit selection', async () => {
		const recipe = createLoanRecipe()
		const model = createDecisionModel({
			recipes: [
				{
					...recipe,
					shape: objectShape({
						...recipe.shape.properties,
						details: optionalShape(objectShape({ a: numberShape() }), { default: { a: 1 } }),
					}),
				},
			],
		})
		try {
			const message = 'loan: amount 50000, income 120000, years 3'
			const selected = await model.decide(message, { recipe: 'loan' })
			expect(selected.status).toBe('decided')
			expect(selected.decision).toBe('approved')
			expect(selected.basis.find((entity) => entity.name === 'details')).toEqual({
				name: 'details',
				value: { a: 1 },
				provenance: { category: 'default' },
				confidence: 1,
			})
			expect(await model.decide(message)).toEqual(selected)
		} finally {
			model.destroy()
		}
	})
	it('emits completed results and resolves calls after destruction', async () => {
		const observed: string[] = []
		const model = createDecisionModel({
			recipes: [createLoanRecipe()],
			on: {
				decide: (result) => {
					observed.push(result.status)
				},
			},
		})
		const first = await model.decide('loan: amount 50000, income 120000')
		expect(observed).toEqual(['asked'])
		model.destroy()
		model.destroy()
		expect(model.emitter.destroyed).toBe(true)
		await expect(model.decide('loan')).resolves.toEqual({
			status: 'undecided',
			message: '',
			answers: {},
			basis: [],
			questions: [],
			reasons: ['The model has been destroyed.'],
		})
		await expect(model.answer(first, { years: 3 })).resolves.toEqual({
			status: 'undecided',
			message: '',
			answers: {},
			basis: [],
			questions: [],
			reasons: ['The model has been destroyed.'],
		})
	})
	it('returns promises and resolves unreadable data rather than rejecting', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const decision = model.decide(42)
			expect(decision).toBeInstanceOf(Promise)
			expect((await decision).status).toBe('undecided')
			const answered = model.answer(null, {})
			expect(answered).toBeInstanceOf(Promise)
			expect((await answered).status).toBe('undecided')
			await expect(
				model.decide('loan', {
					get recipe(): string {
						throw new Error('Unreadable selection')
					},
				}),
			).resolves.toEqual({
				status: 'undecided',
				message: '',
				answers: {},
				basis: [],
				questions: [],
				reasons: ['The message or selection could not be read.'],
			})
			await expect(
				model.answer(
					{
						get status(): string {
							throw new Error('Unreadable result')
						},
					},
					{},
				),
			).resolves.toEqual({
				status: 'undecided',
				message: '',
				answers: {},
				basis: [],
				questions: [],
				reasons: ['The held result or answers could not be read.'],
			})
		} finally {
			model.destroy()
		}
	})

	it('wraps invalid recipe definitions in the package error', () => {
		const recipe = createLoanRecipe()
		expect(() =>
			createDecisionModel({
				recipes: [{ ...recipe, qualification: { ...recipe.qualification, passes: [] } }],
			}),
		).toThrow(DecisionModelError)
		const error = new DecisionModelError('A recipe needs a pass.')
		expect(error.code).toBe('DEFINITION')
		expect(isDecisionModelError(error)).toBe(true)
		expect(isDecisionModelError(new Proxy(error, {}))).toBe(false)
		expect(
			isDecisionModelError(Object.assign(new Error('Lookalike'), { code: 'DEFINITION' })),
		).toBe(false)
	})
	it('preserves every unasked basis value and accepts a correction to a declared field', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 440, income 120000')
			const next = await model.answer(first, { years: 3 })
			expect(next.decision).toBe('approved')
			expect(next.basis.filter((entity) => entity.name !== 'years')).toEqual(first.basis)
			expect(next.basis).toContainEqual(
				expect.objectContaining({
					name: 'amount',
					value: 440,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
			)
			const corrected = await model.answer(first, { years: 3, amount: 450 })
			expect(corrected.decision).toBe('approved')
			expect(corrected.basis.filter((entity) => entity.name === 'amount')).toEqual([
				{
					name: 'amount',
					value: 450,
					provenance: { category: 'subject' },
					confidence: 1,
				},
			])
			expect(corrected.basis.find((entity) => entity.name === 'income')).toEqual(
				first.basis.find((entity) => entity.name === 'income'),
			)
		} finally {
			model.destroy()
		}
	})
	it('rebuilds JSON-held questions without trusting an edited subject or basis', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 50000, income 120000')
			const restored: unknown = JSON.parse(JSON.stringify(first))
			expect(decisionModelResultContract.is(restored)).toBe(true)
			expect((await model.answer(restored, { years: 3 })).decision).toBe('approved')
			const changed = {
				...first,
				subject: { amount: 5000000, income: 0, years: 0 },
				basis: first.basis.map((entity) => ({ ...entity, value: 5000000 })),
			}
			const next = await model.answer(changed, { years: 3 })
			expect(next.decision).toBe('approved')
			expect(next.basis).toContainEqual(expect.objectContaining({ name: 'amount', value: 50000 }))
			expect((await model.answer(next, { years: 1 })).status).toBe('undecided')
			expect(
				(await model.answer({ status: 'asked', recipe: 'loan', message: 'loan' }, { years: 3 }))
					.status,
			).toBe('undecided')
		} finally {
			model.destroy()
		}
	})
	it('never carries years from an earlier message on the same model', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			expect((await model.decide('loan: amount 50000, income 120000, years 5')).decision).toBe(
				'approved',
			)
			const next = await model.decide('loan: amount 50000, income 120000')
			expect(next.status).toBe('asked')
			expect(next.questions).toEqual([expect.objectContaining({ field: 'years' })])
			expect(next.basis.some((entity) => entity.name === 'years')).toBe(false)
		} finally {
			model.destroy()
		}
	})
	it('asks which recipe applies, honors explicit selection, and reserves none', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const message = 'amount 50000, income 120000, years 3'
			const first = await model.decide(message)
			expect(first).toEqual({
				status: 'asked',
				message,
				answers: {},
				basis: [],
				reasons: ['Choose a declared recipe, or none.'],
				questions: [
					{
						field: 'recipe',
						question: 'Which request applies? loan: Equipment loan; none: None of these',
						candidates: ['loan', 'none'],
						required: true,
					},
				],
			})
			for (const candidate of first.questions.flatMap((question) => question.candidates ?? [])) {
				const selected = await model.decide(message, { recipe: candidate })
				expect(selected.status).toBe(candidate === 'none' ? 'undecided' : 'decided')
				expect(selected.decision).toBe(candidate === 'none' ? undefined : 'approved')
			}
			expect(await model.answer(first, { recipe: 'loan' })).toEqual({
				status: 'undecided',
				message,
				answers: {},
				basis: [],
				questions: [],
				reasons: ['Choose a recipe by calling decide(message, { recipe: id }).'],
			})
			const none = await model.decide(message, { recipe: 'none' })
			expect(none.status).toBe('undecided')
			expect(none.reasons).toEqual(['None of the available recipes applies.'])
			expect((await model.decide('loan: ' + message, { recipe: 'typo' })).status).toBe('undecided')
			expect(() =>
				createDecisionModel({ recipes: [{ ...createLoanRecipe(), id: 'none' }] }),
			).toThrow('reserved')
		} finally {
			model.destroy()
		}
	})
	it('reports a limit and a non-input execution failure as undecided with reasons', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		const failed = createDecisionModel({ recipes: [createFailedLoanRecipe()] })
		try {
			const limit = await model.decide(
				'loan: amount 5000000, income 120000, years 5, collateral 50000',
			)
			expect(limit.status).toBe('undecided')
			expect(limit.reasons).toEqual(['The amount is above the limit of 2000000.'])
			expect(limit.questions).toEqual([])
			const result = await failed.decide('loan: amount 50000, income 120000, years 3')
			expect(result.status).toBe('undecided')
			expect(isRecord(result.result)).toBe(true)
			if (!isRecord(result.result)) throw new Error('Missing program evidence.')
			expect(result.result.success).toBe(false)
			expect(result.result.faults).toEqual([])
			expect(result.reasons).toEqual([
				'The program could not decide: overflow: Definition "overflow" produced non-finite value: Infinity',
				'The program could not decide: outcome.total: missing; expected number',
			])
			expect(result.questions).toEqual([])
			expect(result.decision).toBeUndefined()
		} finally {
			model.destroy()
			failed.destroy()
		}
	})
	it('asks again on a refused answer, keeps earlier answers, and names unknown fields', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 50000')
			const invalid = await model.answer(first, { income: 120000, years: -3 })
			expect(invalid.status).toBe('asked')
			expect(invalid.questions).toEqual([
				expect.objectContaining({
					field: 'years',
					fault: expect.objectContaining({ reason: 'constraint' }),
				}),
			])
			const valid = await model.answer(invalid, { years: 3 })
			expect(valid.decision).toBe('approved')
			expect(valid.answers).toEqual({ income: 120000, years: 3 })
			const unknown = await model.answer(first, { yeers: 3 })
			expect(unknown.status).toBe('undecided')
			expect(unknown.reasons).toEqual(['Answer field "yeers" is not declared.'])
		} finally {
			model.destroy()
		}
	})
	it('asks for an optional field a reached rule reads and retains its basis', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 500000, income 120000, years 5')
			expect(first.status).toBe('asked')
			expect(first.questions).toEqual([
				expect.objectContaining({
					field: 'collateral',
					fault: expect.objectContaining({ reason: 'missing' }),
				}),
			])
			expect(first.basis).toEqual([
				expect.objectContaining({
					name: 'amount',
					value: 500000,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
				expect.objectContaining({
					name: 'income',
					value: 120000,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
				expect.objectContaining({
					name: 'years',
					value: 5,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
			])
			const next = await model.answer(first, { collateral: 50000 })
			expect(next.status).toBe('decided')
			expect(next.decision).toBe('approved')
		} finally {
			model.destroy()
		}
	})
	it('asks for a required field with its existing basis and decides its answer', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 50000, income 120000')
			expect(first.status).toBe('asked')
			expect(first.questions).toEqual([expect.objectContaining({ field: 'years' })])
			expect(first.reasons).toEqual(['How many years has the business operated?'])
			expect(first.basis).toEqual([
				expect.objectContaining({
					name: 'amount',
					value: 50000,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
				expect.objectContaining({
					name: 'income',
					value: 120000,
					provenance: expect.objectContaining({ category: 'extracted' }),
				}),
			])
			const next = await model.answer(first, { years: 3 })
			expect(next.status).toBe('decided')
			expect(next.decision).toBe('approved')
			expect(next.basis).toContainEqual(
				expect.objectContaining({ name: 'years', value: 3, provenance: { category: 'subject' } }),
			)
		} finally {
			model.destroy()
		}
	})
	it.each([
		['loan: amount 50000, income 120000, years 1', 'denied'],
		['loan: amount 50000, income 5000, years 3', 'submitted'],
	])('preserves the ruling for %s as %s', async (message, decision) => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const result = await model.decide(message)
			expect(result.status).toBe('decided')
			expect(result.decision).toBe(decision)
			expect(isRecord(result.result)).toBe(true)
			if (!isRecord(result.result)) throw new Error('Missing program evidence.')
			expect(result.result.success).toBe(true)
			expect(result.result.faults).toEqual([])
			expect(result.result.decision).toBe(decision)
		} finally {
			model.destroy()
		}
	})
	it('decides a complete loan with its approval, reasons, and basis', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(result.questions).toEqual([])
			expect(result.status).toBe('decided')
			expect(result.recipe).toBe('loan')
			expect(result.answers).toEqual({})
			expect(result.message).toBe('loan: amount 50000, income 120000, years 3')
			expect(result.decision).toBe('approved')
			expect(result.reasons).toEqual(['The declared rules and authority approve this request.'])
			expect(result.basis).toEqual(
				expect.arrayContaining([expect.objectContaining({ name: 'years', value: 3 })]),
			)
		} finally {
			model.destroy()
		}
	})
})
