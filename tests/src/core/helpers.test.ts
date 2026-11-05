import type { Entity } from '@orkestrel/interpret'
import {
	buildDecisionModelQuestions,
	buildDecisionModelReasons,
	compileDecisionModelRecipe,
} from '@src/core'
import { buildProgramDefinition, createProgram } from '@orkestrel/program'
import { createRule } from '@orkestrel/reason'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'
import * as entry from '@src/core'
import { scanNumbers } from '@orkestrel/interpret'
import { numberShape, objectShape, optionalShape, stringShape } from '@orkestrel/contract'

describe('reader exact checks', () => {
	it('counts an interpreted value when a proposal leaves that field null', () => {
		const scan = entry.scanDecisionModelProposal
		const shape = objectShape({ amount: numberShape(), income: numberShape() })
		const assigned: readonly Entity[] = [
			{ name: 'amount', value: 25, confidence: 1, provenance: { category: 'extracted' } },
		]
		expect(
			scan(shape, { amount: null, income: 25 }, scanNumbers('amount 25'), assigned, {}),
		).toEqual([
			{ field: 'amount', failures: [] },
			{ field: 'income', failures: ['unshared'] },
		])
		expect(
			scan(
				shape,
				{ amount: null, income: 25 },
				scanNumbers('amount 25, income 25'),
				assigned,
				{},
			).flatMap((field) => field.failures),
		).toEqual([])
	})
	it.each([
		{ foreign: 'year' },
		{ reference: 'reference' },
		{ unit: 'hour' },
		{ yearish: true },
		{ phone: true },
		{ weak: true },
		{ loose: true },
	] as const)('sets aside a flagged optional remainder %#', (flags) => {
		const check = entry.hasDecisionModelRemainder
		expect(
			check(
				numberShape(),
				{},
				scanNumbers('amount 25').map((number) => ({ ...number, ...flags })),
			),
		).toBe(false)
	})
	it('lists only declared fields and questions nonnumeric proposals and missing values', () => {
		const scan = entry.scanDecisionModelProposal
		const shape = objectShape({
			amount: numberShape(),
			extra: optionalShape(numberShape({ min: 10 })),
			label: stringShape(),
		})
		expect(
			scan(
				shape,
				{ amount: null, extra: null, label: 'equipment' },
				scanNumbers('extra 15'),
				[],
				{},
			),
		).toEqual([
			{ field: 'amount', failures: ['missing'] },
			{ field: 'extra', failures: ['typed'] },
			{ field: 'label', failures: ['nonnumeric'] },
		])
		expect(
			scan(
				shape,
				{ amount: 25, extra: null, label: 'equipment', other: 999 },
				scanNumbers('amount 25'),
				[],
				{ label: 'equipment' },
			),
		).toEqual([
			{ field: 'amount', failures: [] },
			{ field: 'extra', failures: [] },
			{ field: 'label', failures: [] },
		])
	})
	it('requires agreement only when both readers hold a value', () => {
		const check = entry.matchesDecisionModelAgreement
		const entity: Entity = {
			name: 'amount',
			value: 25,
			confidence: 1,
			provenance: { category: 'extracted' },
		}
		expect(check(25, entity)).toBe(true)
		expect(check(26, entity)).toBe(false)
		expect(check(null, entity)).toBe(true)
		expect(check(26, undefined)).toBe(true)
	})
	it('requires an exact stated number', () => {
		const check = entry.matchesDecisionModelNumber
		expect(check(25, scanNumbers('amount 25'))).toBe(true)
		expect(check(26, scanNumbers('amount 25'))).toBe(false)
		expect(check(3, scanNumbers('amount 3_000'))).toBe(false)
	})
	it('requires enough stated occurrences for shared values', () => {
		const check = entry.matchesDecisionModelMultiplicity
		expect(check(25, { amount: 25, income: 25 }, scanNumbers('amount 25, income 25'))).toBe(true)
		expect(check(25, { amount: 25, income: 25 }, scanNumbers('amount 25'))).toBe(false)
	})
	it('asks about usable unclaimed occurrences within inclusive shape bounds', () => {
		const check = entry.hasDecisionModelRemainder
		const shape = numberShape({ min: 10, max: 20 })
		expect(check(shape, { amount: 10 }, scanNumbers('amount 10'))).toBe(false)
		expect(check(shape, {}, scanNumbers('amount 10'))).toBe(true)
		expect(check(shape, {}, scanNumbers('amount 20'))).toBe(true)
		expect(check(shape, {}, scanNumbers('amount 21'))).toBe(false)
		expect(check(shape, {}, scanNumbers('amount 3_000'))).toBe(true)
	})
	it('rejects a value only when every supporting occurrence is superseded', () => {
		const check = entry.matchesDecisionModelRevision
		const numbers = scanNumbers('amount 25')
		expect(
			check(
				25,
				numbers.map((number) => ({ ...number, suspect: true })),
			),
		).toBe(false)
		expect(
			check(
				25,
				numbers.map((number) => ({ ...number, changed: true })),
			),
		).toBe(false)
		expect(
			check(25, [...numbers, ...numbers.map((number) => ({ ...number, suspect: true }))]),
		).toBe(true)
	})
})

describe('model questions', () => {
	it('describes a real program finding and an unnamed authority limit without its trace', () => {
		const recipe = createLoanRecipe()
		const program = createProgram(
			buildProgramDefinition(recipe.id, recipe.name, recipe.qualification, recipe.rating, {
				shape: recipe.shape,
				authority: {
					...recipe.authority,
					rules: recipe.authority.rules.map(({ id, premises, conclusion }) =>
						createRule(id, premises, conclusion),
					),
				},
			}),
		)
		try {
			const denied = program.execute({ amount: 50000, income: 120000, years: 1 })
			expect(buildDecisionModelReasons(denied)).toEqual(['Two years in business are required.'])
			const limited = program.execute({
				amount: 5000000,
				income: 120000,
				years: 3,
				collateral: 50000,
			})
			expect(buildDecisionModelReasons(limited)).toEqual(['The authority limit "cap" applies.'])
		} finally {
			program.destroy()
		}
	})
	it('uses a field description and retains the reached fault', () => {
		const recipe = compileDecisionModelRecipe(createLoanRecipe())
		expect(
			buildDecisionModelQuestions(recipe, [
				{ reason: 'missing', path: ['years'], expected: 'number' },
			]),
		).toEqual([
			{
				field: 'years',
				question: 'How many years has the business operated?',
				candidates: [],
				required: true,
				fault: { reason: 'missing', path: ['years'], expected: 'number' },
			},
		])
	})

	it('uses the narrator when no description exists and preserves an empty fault list', () => {
		const recipe = compileDecisionModelRecipe(createLoanRecipe())
		expect(
			buildDecisionModelQuestions(recipe, [
				{ reason: 'missing', path: ['collateral'], expected: 'number' },
			])[0]?.question,
		).toBe('What is your collateral?')
		expect(buildDecisionModelQuestions(recipe, [])).toEqual([])
	})
})
