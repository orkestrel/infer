import {
	compileModelRecipe,
	createModel,
	isModelError,
	ModelError,
	modelResultContract,
} from '@src/core'
import { createExtractor, createGenerator, createInterpret } from '@orkestrel/interpret'
import { createFailedLoanRecipe, createLoanRecipe } from '../../setup.js'
import { describe, expect, it } from 'vitest'

describe('decision model', () => {
	it('emits completed results and resolves calls after destruction', async () => {
		const observed: string[] = []
		const model = createModel({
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
		await expect(model.decide('loan')).resolves.toMatchObject({ status: 'undecided' })
		await expect(model.answer(first, { years: 3 })).resolves.toMatchObject({ status: 'undecided' })
	})
	it('returns promises and resolves unreadable data rather than rejecting', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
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
			).resolves.toMatchObject({ status: 'undecided' })
			await expect(
				model.answer(
					{
						get status(): string {
							throw new Error('Unreadable result')
						},
					},
					{},
				),
			).resolves.toMatchObject({ status: 'undecided' })
		} finally {
			model.destroy()
		}
	})

	it('wraps invalid recipe definitions in the package error', () => {
		const recipe = createLoanRecipe()
		expect(() =>
			createModel({
				recipes: [{ ...recipe, qualification: { ...recipe.qualification, passes: [] } }],
			}),
		).toThrow(ModelError)
		const error = new ModelError('A recipe needs a pass.')
		expect(error.code).toBe('DEFINITION')
		expect(isModelError(error)).toBe(true)
		expect(isModelError(new Proxy(error, {}))).toBe(false)
		expect(isModelError(Object.assign(new Error('Lookalike'), { code: 'DEFINITION' }))).toBe(false)
	})
	it.each([
		'loan: amount 50000, income 120000, years 3',
		'loan: amount 50000, income 120000',
		'loan: amount 50000, income 120000, years 3; 99',
	])('matches the public interpretation stages for %s', async (message) => {
		const recipe = compileModelRecipe(createLoanRecipe())
		const interpret = createInterpret({
			recipes: [recipe],
			history: 0,
			extractor: createExtractor({ actions: {}, domains: { loan: ['loan'] } }),
		})
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const original = interpret.interpret(message)
			const selected = await model.decide(message, { recipe: 'loan' })
			expect(selected.basis).toEqual(original.entities)
			expect(selected.questions).toEqual(original.ambiguities)
			expect(
				selected.questions.length === 0
					? createGenerator().generate(selected.basis, recipe).subject
					: undefined,
			).toEqual(original.subject)
		} finally {
			model.destroy()
			interpret.destroy()
		}
	})
	it('preserves every unasked basis value and accepts a correction to a declared field', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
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
			expect(corrected.basis).toContainEqual(
				expect.objectContaining({
					name: 'amount',
					value: 450,
					provenance: { category: 'subject' },
				}),
			)
			expect(corrected.basis.find((entity) => entity.name === 'income')).toEqual(
				first.basis.find((entity) => entity.name === 'income'),
			)
		} finally {
			model.destroy()
		}
	})
	it('rebuilds JSON-held questions without trusting an edited subject or basis', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 50000, income 120000')
			const restored: unknown = JSON.parse(JSON.stringify(first))
			expect(modelResultContract.is(restored)).toBe(true)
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
		const model = createModel({ recipes: [createLoanRecipe()] })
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
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const message = 'amount 50000, income 120000, years 3'
			const first = await model.decide(message)
			expect(first.status).toBe('asked')
			expect(first.questions).toEqual([
				expect.objectContaining({
					field: 'recipe',
					candidates: ['loan: Equipment loan', 'none: None of these'],
				}),
			])
			expect((await model.decide(message, { recipe: 'loan' })).decision).toBe('approved')
			const none = await model.decide(message, { recipe: 'none' })
			expect(none.status).toBe('undecided')
			expect(none.reasons.length).toBeGreaterThan(0)
			expect((await model.decide('loan: ' + message, { recipe: 'typo' })).status).toBe('asked')
			expect(() => createModel({ recipes: [{ ...createLoanRecipe(), id: 'none' }] })).toThrow(
				'reserved',
			)
		} finally {
			model.destroy()
		}
	})
	it('reports a limit and a non-input execution failure as undecided with reasons', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
		const failed = createModel({ recipes: [createFailedLoanRecipe()] })
		try {
			const limit = await model.decide(
				'loan: amount 5000000, income 120000, years 5, collateral 50000',
			)
			expect(limit.status).toBe('undecided')
			expect(limit.reasons.length).toBeGreaterThan(0)
			expect(limit.questions).toEqual([])
			const result = await failed.decide('loan: amount 50000, income 120000, years 3')
			expect(result.status).toBe('undecided')
			expect(result.result).toMatchObject({ success: false, faults: [] })
			expect(result.reasons.length).toBeGreaterThan(0)
			expect(result.questions).toEqual([])
			expect(result.decision).toBeUndefined()
		} finally {
			model.destroy()
			failed.destroy()
		}
	})
	it('asks again on a refused answer, keeps earlier answers, and names unknown fields', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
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
			expect(unknown.reasons.join(' ')).toContain('yeers')
		} finally {
			model.destroy()
		}
	})
	it('asks for an optional field a reached rule reads and retains its basis', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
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
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const first = await model.decide('loan: amount 50000, income 120000')
			expect(first.status).toBe('asked')
			expect(first.questions).toEqual([expect.objectContaining({ field: 'years' })])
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
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const result = await model.decide(message)
			expect(result.status).toBe('decided')
			expect(result.decision).toBe(decision)
			expect(result.result).toMatchObject({ success: true })
		} finally {
			model.destroy()
		}
	})
	it('decides a complete loan with its approval, reasons, and basis', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(result.questions).toEqual([])
			expect(result).toMatchObject({ status: 'decided' })
			expect(result.decision).toBe('approved')
			expect(result.reasons.length).toBeGreaterThan(0)
			expect(result.basis).toEqual(
				expect.arrayContaining([expect.objectContaining({ name: 'years', value: 3 })]),
			)
		} finally {
			model.destroy()
		}
	})
})
