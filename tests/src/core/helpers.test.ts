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
import {
	numberShape,
	objectShape,
	optionalShape,
	stringShape,
	nullableShape,
	unionShape,
} from '@orkestrel/contract'

describe('vocabulary neighbors', () => {
	it.each<readonly [string, ReadonlyArray<readonly [string, number]>]>([
		[
			'a table for 5 people tonight',
			[
				['for', 5],
				['table for', 5],
				['people', 5],
				['people tonight', 5],
			],
		],
		[
			'table for two',
			[
				['for', 2],
				['table for', 2],
			],
		],
		['$75k deposit', [['deposit', 75000]]],
		[
			'2 nights 5',
			[
				['nights', 2],
				['nights', 5],
			],
		],
		[
			'table, for, 5',
			[
				['for', 5],
				['table for', 5],
			],
		],
		['stay 3 nights.', [['stay', 3]]],
		[
			'a table for 5.',
			[
				['for', 5],
				['table for', 5],
			],
		],
		['two-night stay', []],
		['5 6', []],
		['stay. 5', []],
		['5pm dinner', []],
		['3 or 4 nights', []],
		['twelve fifty people', []],
		['no numbers here', []],
		['', []],
	])('reads the plain words beside each readable number in %j', (text, expected) => {
		expect(entry.scanDecisionModelNeighbors(text)).toEqual(
			expected.map(([word, value]) => ({ text: word, value })),
		)
	})

	it('does not pair a word across a number or a token that is not plain', () => {
		expect(entry.scanDecisionModelNeighbors('table 5 for 6')).toEqual([
			{ text: 'table', value: 5 },
			{ text: 'for', value: 5 },
			{ text: 'for', value: 6 },
		])
		expect(entry.scanDecisionModelNeighbors('table 4th for 6')).toEqual([{ text: 'for', value: 6 }])
	})
})

describe('vocabulary order', () => {
	it('orders by support descending, then by text in code units', () => {
		const entries = [
			{ text: 'table', support: 1, contradiction: 0 },
			{ text: 'Zed', support: 1, contradiction: 9 },
			{ text: 'zed', support: 3, contradiction: 0 },
			{ text: 'alpha', support: 1, contradiction: 0 },
		]
		expect(entries.toSorted(entry.compareDecisionModelSupport).map(({ text }) => text)).toEqual([
			'zed',
			'Zed',
			'alpha',
			'table',
		])
		const tied = { text: 'table', support: 1, contradiction: 0 }
		expect(entry.compareDecisionModelSupport(tied, { ...tied, contradiction: 5 })).toBe(0)
	})
})

describe('reader exact checks', () => {
	it('refuses an unassigned field past the refusal cap but preserves interpreted and answered fields', () => {
		const shape = objectShape({ records: numberShape() })
		const numbers = scanNumbers('records 3')
		const refusals = {
			items: [{ start: 8, end: 9, text: '3', reason: 'unanchored' }],
			omitted: 1,
		} as const
		expect(
			entry.scanDecisionModelProposal(shape, { records: 3 }, numbers, [], {}, refusals),
		).toEqual([{ field: 'records', failures: ['support'] }])
		expect(
			entry.scanDecisionModelProposal(
				shape,
				{ records: 3 },
				numbers,
				[{ name: 'records', value: 3, confidence: 1, provenance: { category: 'extracted' } }],
				{},
				refusals,
			),
		).toEqual([{ field: 'records', failures: [] }])
		expect(
			entry.scanDecisionModelProposal(shape, { records: 3 }, numbers, [], { records: 3 }, refusals),
		).toEqual([{ field: 'records', failures: [] }])
	})
	it.each([
		'preceding-word',
		'following-word',
		'unreadable',
		'negation',
		'correction',
		'collection',
	] as const)('keeps a field doubt from %s on a different proposed number', (reason) => {
		const shape = objectShape({ records: numberShape() })
		const numbers = scanNumbers('records 1. 3.')
		for (const field of ['records', ['records']]) {
			const refusals = { items: [{ start: 8, end: 9, text: '1', field, reason }], omitted: 0 }
			expect(
				entry.scanDecisionModelProposal(shape, { records: 3 }, numbers, [], {}, refusals),
			).toEqual([{ field: 'records', failures: ['support'] }])
			expect(
				entry.scanDecisionModelProposal(
					shape,
					{ records: 3 },
					numbers,
					[{ name: 'records', value: 3, confidence: 1, provenance: { category: 'extracted' } }],
					{},
					refusals,
				),
			).toEqual([{ field: 'records', failures: [] }])
			expect(
				entry.scanDecisionModelProposal(
					shape,
					{ records: 3 },
					numbers,
					[],
					{ records: 3 },
					refusals,
				),
			).toEqual([{ field: 'records', failures: [] }])
		}
	})
	it.each(['anchor-tie', 'unanchored'] as const)('permits a field refusal for %s', (reason) => {
		expect(
			entry.scanDecisionModelProposal(
				objectShape({ records: numberShape() }),
				{ records: 3 },
				scanNumbers('records 1. 3.'),
				[],
				{},
				{ items: [{ start: 8, end: 9, text: '1', field: 'records', reason }], omitted: 0 },
			),
		).toEqual([{ field: 'records', failures: [] }])
	})
	it('limits field doubts to the named field and supplied refusals', () => {
		const shape = objectShape({ records: numberShape() })
		const numbers = scanNumbers('records 1. 3.')
		expect(entry.scanDecisionModelProposal(shape, { records: 3 }, numbers, [], {})).toEqual([
			{ field: 'records', failures: [] },
		])
		for (const field of [undefined, 'amount', ['amount'], ['records', 'count']]) {
			expect(
				entry.scanDecisionModelProposal(
					shape,
					{ records: 3 },
					numbers,
					[],
					{},
					{
						items: [
							{
								start: 8,
								end: 9,
								text: '1',
								...(field === undefined ? {} : { field }),
								reason: 'following-word',
							},
						],
						omitted: 0,
					},
				),
			).toEqual([{ field: 'records', failures: [] }])
		}
	})
	it.each([
		{ value: null, failure: 'missing' },
		{ value: '3', failure: 'nonnumeric' },
		{ value: 4, failure: 'appears' },
	])('preserves $failure ahead of field support', ({ value, failure }) => {
		expect(
			entry.scanDecisionModelProposal(
				objectShape({ records: numberShape() }),
				{ records: value },
				scanNumbers('records 1. 3.'),
				[],
				{},
				{
					items: [{ start: 8, end: 9, text: '1', field: 'records', reason: 'following-word' }],
					omitted: 0,
				},
			),
		).toEqual([{ field: 'records', failures: [failure] }])
	})
	it('keeps recorded unanchored support and refuses missing evidence past the cap', () => {
		const numbers = scanNumbers('amount 25')
		const claims = { amount: 25 }
		expect(entry.matchesDecisionModelSupport(25, claims, numbers)).toBe(true)
		expect(entry.matchesDecisionModelSupport(25, claims, numbers, { items: [], omitted: 1 })).toBe(
			false,
		)
		expect(
			entry.matchesDecisionModelSupport(25, claims, numbers, {
				items: [{ start: 7, end: 9, text: '25', reason: 'unanchored' }],
				omitted: 1,
			}),
		).toBe(true)
		expect(
			entry.matchesDecisionModelSupport(25, claims, numbers, {
				items: [{ start: 7, end: 9, text: '25', reason: 'following-word' }],
				omitted: 0,
			}),
		).toBe(false)
		expect(
			entry.matchesDecisionModelSupport(25, claims, scanNumbers('amount 25, amount 25'), {
				items: [{ start: 7, end: 9, text: '25', reason: 'following-word' }],
				omitted: 0,
			}),
		).toBe(true)
	})

	it.each([
		nullableShape(numberShape()),
		unionShape(
			numberShape({ min: 100, max: 200 }),
			nullableShape(numberShape({ min: 400, max: 600 })),
		),
	])('guards an empty wrapped numeric field %#', (inner) => {
		const shape = objectShape({ spare: optionalShape(inner, { default: 0 }) })
		expect(
			entry.scanDecisionModelProposal(shape, { spare: null }, scanNumbers('plus 500 more'), [], {}),
		).toEqual([{ field: 'spare', failures: ['typed'] }])
	})
	it('keeps each union numeric arm bounds', () => {
		const shape = objectShape({
			spare: optionalShape(
				unionShape(
					numberShape({ min: 100, max: 200 }),
					nullableShape(numberShape({ min: 400, max: 600 })),
				),
			),
		})
		expect(
			entry.scanDecisionModelProposal(shape, { spare: null }, scanNumbers('plus 300 more'), [], {}),
		).toEqual([{ field: 'spare', failures: [] }])
	})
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
