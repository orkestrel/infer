import { attempt, numberShape, objectShape } from '@orkestrel/contract'
import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'
import { createAtom } from '@orkestrel/reason'
import {
	createDecisionModel,
	createRecipe,
	createRestriction,
	inferDecisionModelVocabulary,
	isDecisionModelError,
} from '@src/core'
import { describe, expect, it } from 'vitest'

describe('recipe words', () => {
	it('counts a word on another recipe as contradiction and a word only here as none', () => {
		expect(
			inferDecisionModelVocabulary([
				{ message: 'reservation for a table', recipe: 'booking' },
				{ message: 'table for two', recipe: 'booking' },
				{ message: 'hotel reservation', recipe: 'hotel' },
			]),
		).toEqual([
			{
				recipe: 'booking',
				own: 2,
				others: 1,
				words: [
					{ text: 'for', support: 2, contradiction: 0 },
					{ text: 'table', support: 2, contradiction: 0 },
					{ text: 'a', support: 1, contradiction: 0 },
					{ text: 'reservation', support: 1, contradiction: 1 },
					{ text: 'two', support: 1, contradiction: 0 },
				],
				aliases: {},
			},
			{
				recipe: 'hotel',
				own: 1,
				others: 2,
				words: [
					{ text: 'hotel', support: 1, contradiction: 0 },
					{ text: 'reservation', support: 1, contradiction: 1 },
				],
				aliases: {},
			},
		])
	})

	it('shows a word that must refuse a recipe with the same counts as its own word, so only a person can flag it', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'cancel my table', recipe: 'booking' },
			{ message: 'cancel the table', recipe: 'booking' },
			{ message: 'train ticket', recipe: 'train' },
		])
		const cancel = booking?.words.find((word) => word.text === 'cancel')
		const table = booking?.words.find((word) => word.text === 'table')
		expect(cancel).toEqual({ text: 'cancel', support: 2, contradiction: 0 })
		expect({ ...cancel, text: '' }).toEqual({ ...table, text: '' })
	})

	it('counts a word once per record however often the record names it', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'table table table', recipe: 'booking' },
			{ message: 'table table', recipe: 'hotel' },
		])
		expect(booking?.words).toEqual([{ text: 'table', support: 1, contradiction: 1 }])
	})

	it('reads a word as the floor does, normalized and with its punctuation', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: "It's Table!", recipe: 'booking' },
			{ message: 'stay nights.', recipe: 'booking' },
			{ message: 'room 4th 5pm', recipe: 'booking' },
		])
		expect(booking?.words.map((word) => word.text)).toEqual(['is', 'it', 'room', 'stay', 'table'])
	})
})

describe('field aliases', () => {
	it('counts a differing number on a record that states its known value as contradiction', () => {
		const [hotel] = inferDecisionModelVocabulary([
			{ message: '2 person', recipe: 'hotel', fields: { guests: 2 } },
			{ message: '4 person and 5 guests', recipe: 'hotel', fields: { guests: 5 } },
		])
		expect(hotel?.aliases.guests).toContainEqual({
			text: 'person',
			support: 1,
			contradiction: 1,
			elsewhere: 0,
		})
	})

	it.each(['for 15', 'for 3', 'for $5.50'])(
		'takes nothing from "%s", which does not state the known value',
		(message) => {
			const [booking] = inferDecisionModelVocabulary([
				{ message: 'for 5', recipe: 'booking', fields: { party: 5 } },
				{ message, recipe: 'booking', fields: { party: 5 } },
			])
			expect(booking?.aliases.party).toEqual([
				{ text: 'for', support: 1, contradiction: 0, elsewhere: 0 },
			])
		},
	)

	it('reads a hyphen or an apostrophe inside a plain word as one word', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: "family-friendly 5 o'clock", recipe: 'booking', fields: { party: 5 } },
		])
		expect(booking?.words.map((word) => word.text)).toEqual(['family-friendly', "o'clock"])
		expect(booking?.aliases.party).toEqual([
			{ text: 'family-friendly', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: "o'clock", support: 1, contradiction: 0, elsewhere: 0 },
		])
	})

	it('keeps occurrences on another recipe in elsewhere and out of contradiction', () => {
		const [hotel, train] = inferDecisionModelVocabulary([
			{ message: '2 person', recipe: 'hotel', fields: { guests: 2 } },
			{ message: '3 person', recipe: 'train', fields: { riders: 3 } },
			{ message: '4 person', recipe: 'train', fields: { riders: 4 } },
		])
		expect(hotel?.aliases).toEqual({
			guests: [{ text: 'person', support: 1, contradiction: 0, elsewhere: 2 }],
		})
		expect(train?.aliases).toEqual({
			riders: [{ text: 'person', support: 2, contradiction: 0, elsewhere: 1 }],
		})
	})

	it('counts every occurrence on a record that is not this recipe in elsewhere', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'table for 5', recipe: 'booking', fields: { party: 5 } },
			{ message: 'room for 3', recipe: 'hotel' },
			{ message: 'wait for 6' },
			{ message: 'bus for 8', recipe: 'none' },
		])
		expect(booking?.aliases.party).toEqual([
			{ text: 'for', support: 1, contradiction: 0, elsewhere: 3 },
			{ text: 'table for', support: 1, contradiction: 0, elsewhere: 0 },
		])
	})

	it('treats a record of this recipe with no known value on the field as neutral', () => {
		const [hotel] = inferDecisionModelVocabulary([
			{ message: '2 person', recipe: 'hotel', fields: { guests: 2 } },
			{ message: '3 person', recipe: 'hotel' },
			{ message: '4 person', recipe: 'hotel', fields: { nights: 9 } },
			{ message: '5 person', recipe: 'hotel', fields: { guests: null } },
			{ message: '6 person', recipe: 'hotel', fields: { guests: 'six' } },
		])
		expect(hotel?.own).toBe(5)
		expect(hotel?.aliases).toEqual({
			guests: [{ text: 'person', support: 1, contradiction: 0, elsewhere: 0 }],
		})
	})

	it('takes nothing from a known value the message does not state', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'table please', recipe: 'booking', fields: { party: 5 } },
			{ message: 'table for 3', recipe: 'booking', fields: { party: 5 } },
		])
		expect(booking?.aliases).toEqual({})
	})

	it('counts a differing occurrence on a record stating its known value elsewhere in the message', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'for 5 then for 3', recipe: 'booking', fields: { party: 5 } },
		])
		expect(booking?.aliases.party).toContainEqual({
			text: 'for',
			support: 1,
			contradiction: 1,
			elsewhere: 0,
		})
	})

	it('proposes the plain word and the plain two words on each side of a number', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'a table for 5 people tonight', recipe: 'booking', fields: { party: 5 } },
		])
		expect(booking?.aliases.party).toEqual([
			{ text: 'for', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'people', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'people tonight', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'table for', support: 1, contradiction: 0, elsewhere: 0 },
		])
	})

	it('reads a word between two numbers as beside each of them', () => {
		const [hotel] = inferDecisionModelVocabulary([
			{ message: '2 nights 5', recipe: 'hotel', fields: { count: 2 } },
		])
		expect(hotel?.aliases.count).toEqual([
			{ text: 'nights', support: 1, contradiction: 1, elsewhere: 0 },
		])
	})

	it('does not read a form the floor keeps apart, such as nights., as nights', () => {
		const [stay, plain] = inferDecisionModelVocabulary([
			{ message: 'stay 3 nights.', recipe: 'stay', fields: { count: 3 } },
			{ message: 'stay 3 nights', recipe: 'tail', fields: { count: 3 } },
		])
		expect(stay?.aliases.count).toEqual([
			{ text: 'stay', support: 1, contradiction: 0, elsewhere: 1 },
		])
		expect(plain?.aliases.count).toEqual([
			{ text: 'nights', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'stay', support: 1, contradiction: 0, elsewhere: 1 },
		])
	})

	it('leaves out the field name as the floor reads it, and keeps it as a word', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'party 5 people', recipe: 'booking', fields: { Party: 5 } },
		])
		expect(booking?.aliases.Party).toEqual([
			{ text: 'people', support: 1, contradiction: 0, elsewhere: 0 },
		])
		expect(booking?.words.map((word) => word.text)).toContain('party')
	})

	it('leaves out a two-word field name', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'party size 5', recipe: 'booking', fields: { 'party size': 5 } },
		])
		expect(booking?.aliases['party size']).toEqual([
			{ text: 'size', support: 1, contradiction: 0, elsewhere: 0 },
		])
	})

	it('reads a spelled number and takes no neighbor from one the floor cannot read', () => {
		const [spelled, unreadable] = inferDecisionModelVocabulary([
			{ message: 'table for two', recipe: 'spelled', fields: { party: 2 } },
			{ message: 'stay 3 or 4 nights', recipe: 'unreadable', fields: { party: 3 } },
		])
		expect(spelled?.aliases.party).toEqual([
			{ text: 'for', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'table for', support: 1, contradiction: 0, elsewhere: 0 },
		])
		expect(unreadable?.aliases).toEqual({})
	})
})

describe('recipes and order', () => {
	it('counts none and an absent recipe against every recipe, with no entry of their own', () => {
		const result = inferDecisionModelVocabulary([
			{ message: 'table for 5', recipe: 'booking', fields: { party: 5 } },
			{ message: 'table for 5', recipe: 'none', fields: { party: 5 } },
			{ message: 'table for 5', fields: { party: 5 } },
		])
		expect(result.map((entry) => entry.recipe)).toEqual(['booking'])
		expect(result[0]?.own).toBe(1)
		expect(result[0]?.others).toBe(2)
		expect(result[0]?.words).toContainEqual({ text: 'table', support: 1, contradiction: 2 })
		expect(result[0]?.aliases.party).toEqual([
			{ text: 'for', support: 1, contradiction: 0, elsewhere: 2 },
			{ text: 'table for', support: 1, contradiction: 0, elsewhere: 2 },
		])
	})

	it('returns nothing for an empty list or for records that name no recipe', () => {
		expect(inferDecisionModelVocabulary([])).toEqual([])
		expect(inferDecisionModelVocabulary([{ message: 'hello' }])).toEqual([])
	})

	it('orders recipes, fields, and tied candidates the same across input order', () => {
		const records = [
			{ message: 'beta 1 zed', recipe: 'train', fields: { zone: 1, adults: 1 } },
			{ message: 'alpha 2 yak', recipe: 'train', fields: { zone: 2, adults: 2 } },
			{ message: 'gamma 3', recipe: 'hotel', fields: { nights: 3 } },
			{ message: 'delta 4', recipe: 'booking', fields: { party: 4 } },
		]
		const forward = inferDecisionModelVocabulary(records)
		const backward = inferDecisionModelVocabulary([...records].reverse())
		expect(JSON.stringify(backward)).toBe(JSON.stringify(forward))
		expect(forward.map((entry) => entry.recipe)).toEqual(['booking', 'hotel', 'train'])
		const train = forward[2]
		expect(Object.keys(train?.aliases ?? {})).toEqual(['adults', 'zone'])
		expect(train?.aliases.zone?.map((alias) => alias.text)).toEqual(['alpha', 'beta', 'yak', 'zed'])
		expect(train?.words.map((word) => word.text)).toEqual(['alpha', 'beta', 'yak', 'zed'])
	})

	it('puts higher support first, ahead of earlier text', () => {
		const [booking] = inferDecisionModelVocabulary([
			{ message: 'zed 5', recipe: 'booking', fields: { party: 5 } },
			{ message: 'zed 6', recipe: 'booking', fields: { party: 6 } },
			{ message: 'alpha 7', recipe: 'booking', fields: { party: 7 } },
		])
		expect(booking?.words.map((word) => word.text)).toEqual(['zed', 'alpha'])
		expect(booking?.aliases.party?.map((alias) => alias.text)).toEqual(['zed', 'alpha'])
	})
})

describe('the value crossing JSON', () => {
	it('is a plain value that survives transport, and leaves frozen input untouched', () => {
		const records = Object.freeze([
			Object.freeze({
				message: 'table for 5',
				recipe: 'booking',
				fields: Object.freeze({ party: 5 }),
			}),
		])
		const result = inferDecisionModelVocabulary(records)
		expect(JSON.parse(JSON.stringify(result))).toEqual(result)
		expect(records[0]?.fields).toEqual({ party: 5 })
	})

	it('holds a word or field named for an object member as data', () => {
		const [booking] = inferDecisionModelVocabulary(
			JSON.parse(
				'[{"message":"constructor 5 toString","recipe":"hasOwnProperty","fields":{"__proto__":5,"constructor":5}}]',
			),
		)
		expect(booking?.recipe).toBe('hasOwnProperty')
		expect(booking?.words.map((word) => word.text)).toEqual(['constructor', 'tostring'])
		expect(Object.keys(booking?.aliases ?? {}).sort()).toEqual(['__proto__', 'constructor'])
		expect(Object.getOwnPropertyDescriptor(booking?.aliases, '__proto__')?.value).toEqual([
			{ text: 'constructor', support: 1, contradiction: 0, elsewhere: 0 },
			{ text: 'tostring', support: 1, contradiction: 0, elsewhere: 0 },
		])
	})

	it('counts a generated list of 20,000 records exactly', () => {
		const records = Array.from({ length: 20000 }, (_, index) =>
			index % 2 === 0
				? {
						message:
							index % 4 === 0
								? 'hotel stay for 3 nights please'
								: 'hotel stay for 3 nights and 4 rooms please',
						recipe: 'hotel',
						fields: { count: index % 4 === 0 ? 3 : 4 },
					}
				: index % 4 === 1
					? { message: 'train for 3 nights', recipe: 'train', fields: { count: 3 } }
					: { message: 'hello for 3 nights' },
		)
		const [hotel, train] = inferDecisionModelVocabulary(records)
		expect(hotel?.own).toBe(10000)
		expect(hotel?.others).toBe(10000)
		expect(hotel?.words.find((word) => word.text === 'nights')).toEqual({
			text: 'nights',
			support: 10000,
			contradiction: 10000,
		})
		expect(hotel?.aliases.count?.find((alias) => alias.text === 'for')).toEqual({
			text: 'for',
			support: 5000,
			contradiction: 5000,
			elsewhere: 10000,
		})
		expect(train?.own).toBe(5000)
		expect(train?.aliases.count?.find((alias) => alias.text === 'nights')).toEqual({
			text: 'nights',
			support: 5000,
			contradiction: 0,
			elsewhere: 15000,
		})
	})
})

describe('invalid records', () => {
	const cycle: Record<string, unknown> = { message: 'a' }
	cycle.fields = cycle
	const replies = ['table', 5, 5, 5].values()
	const accessor = Object.defineProperty({}, 'message', {
		enumerable: true,
		get: () => replies.next().value,
	})

	it.each<readonly [string, unknown]>([
		['a list that is not an array', { message: 'a' }],
		['a null list', null],
		['a record that is not an object', ['a']],
		['a null record', [null]],
		['a hole in the list', new Array(1)],
		['a missing message', [{ recipe: 'booking' }]],
		['a message that is not text', [{ message: 5 }]],
		['an empty recipe', [{ message: 'a', recipe: '' }]],
		['a recipe that is not text', [{ message: 'a', recipe: 5 }]],
		['an undefined recipe member', [{ message: 'a', recipe: undefined }]],
		['fields that are not a record', [{ message: 'a', fields: [] }]],
		['a field that is not JSON', [{ message: 'a', fields: { party: Number.NaN } }]],
		['an undeclared member', [{ message: 'a', extra: 1 }]],
		['a cycle', [cycle]],
		['a member read through an accessor', [accessor]],
		['a message over the limit', [{ message: 'x'.repeat(INTERPRET_TEXT_LIMIT + 1) }]],
		[
			'a message the normalizer lengthens past the limit',
			[{ message: "it's".padEnd(INTERPRET_TEXT_LIMIT, ' x') }],
		],
	])('refuses %s', (_label, records) => {
		const outcome = attempt(() => Reflect.apply(inferDecisionModelVocabulary, undefined, [records]))
		expect(!outcome.success && isDecisionModelError(outcome.error)).toBe(true)
	})

	it('refuses a list whose own reads throw, through the package error', () => {
		const trapped = new Proxy([{ message: 'for 5' }], {
			get() {
				throw new Error('array trap')
			},
		})
		const outcome = attempt(() => Reflect.apply(inferDecisionModelVocabulary, undefined, [trapped]))
		expect(!outcome.success && isDecisionModelError(outcome.error)).toBe(true)
	})

	it('names a list member whose own read throws', () => {
		const list = Object.defineProperty([{ message: 'ok' }], '1', {
			enumerable: true,
			get() {
				throw new Error('index trap')
			},
		})
		const outcome = attempt(() => Reflect.apply(inferDecisionModelVocabulary, undefined, [list]))
		expect(!outcome.success && isDecisionModelError(outcome.error)).toBe(true)
		expect(outcome.success ? '' : String(outcome.error)).toContain('Record 1')
	})

	it.each([
		['fractional', 1.5],
		['fractional below one', 0.5],
		['negative', -1],
		['not a number', Number.NaN],
		['a string', '1'],
		['past the array limit', 2 ** 32],
	])('refuses a list reporting a length that is %s', (_label, length) => {
		const list = new Proxy([{ message: 'for 5', recipe: 'booking', fields: { party: 5 } }], {
			get: (target, key, receiver) =>
				key === 'length' ? length : Reflect.get(target, key, receiver),
		})
		const outcome = attempt(() => Reflect.apply(inferDecisionModelVocabulary, undefined, [list]))
		expect(!outcome.success && isDecisionModelError(outcome.error)).toBe(true)
	})

	it('reads a list length once', () => {
		const reads = { length: 0 }
		const list = new Proxy([{ message: 'for 5', recipe: 'booking', fields: { party: 5 } }], {
			get: (target, key, receiver) => {
				if (key !== 'length') return Reflect.get(target, key, receiver)
				reads.length += 1
				return reads.length === 1 ? 1 : 999
			},
		})
		expect(inferDecisionModelVocabulary(list).map((entry) => entry.own)).toEqual([1])
		expect(reads.length).toBe(1)
	})

	it('names the record it refuses and what the record needs', () => {
		const outcome = attempt(() =>
			Reflect.apply(inferDecisionModelVocabulary, undefined, [[{ message: 'a' }, { message: 5 }]]),
		)
		expect(outcome.success).toBe(false)
		const text = outcome.success ? '' : String(outcome.error)
		expect(text).toContain('Record 1')
		expect(text).toContain('message')
	})

	it('reads a message at the limit', () => {
		const message = `table for 5${' '.repeat(INTERPRET_TEXT_LIMIT - 11)}`
		expect(message).toHaveLength(INTERPRET_TEXT_LIMIT)
		const [booking] = inferDecisionModelVocabulary([{ message, recipe: 'booking' }])
		expect(booking?.words.map((word) => word.text)).toEqual(['for', 'table'])
	})
})

describe('the guide example', () => {
	it('proposes what the guide states, and binds as the guide states', async () => {
		const records = [
			{ message: 'a table for 5', recipe: 'booking', fields: { party: 5 } },
			{ message: 'a table for 2', recipe: 'booking', fields: { party: 2 } },
			{ message: 'cancel my table for 4', recipe: 'booking', fields: { party: 4 } },
			{ message: 'room for 3 person', recipe: 'hotel', fields: { guests: 3 } },
			{ message: 'what time do you open' },
		]
		const [booking] = inferDecisionModelVocabulary(records)
		expect(booking?.own).toBe(3)
		expect(booking?.others).toBe(2)
		expect(booking?.words.find((word) => word.text === 'table')).toEqual({
			text: 'table',
			support: 3,
			contradiction: 0,
		})
		expect(booking?.words.find((word) => word.text === 'cancel')).toEqual({
			text: 'cancel',
			support: 1,
			contradiction: 0,
		})
		expect(booking?.aliases.party?.slice(0, 2)).toEqual([
			{ text: 'for', support: 3, contradiction: 0, elsewhere: 1 },
			{ text: 'table for', support: 3, contradiction: 0, elsewhere: 0 },
		])

		const model = createDecisionModel({
			recipes: [
				createRecipe({
					id: 'booking',
					name: 'Table booking',
					words: ['table'],
					aliases: { party: ['table for'] },
					shape: objectShape({ party: numberShape({ min: 1 }) }),
					rules: [
						createRestriction(
							'size',
							[createAtom('party', 'above', 12)],
							'A party above 12 needs a private room.',
						),
					],
					total: 'party',
					limit: 'none',
				}),
			],
		})
		try {
			const bound = await model.decide('a table for 5')
			expect(bound.status).toBe('decided')
			expect(bound.basis.find((entity) => entity.name === 'party')?.value).toBe(5)
			const refused = await model.decide('a table for 5 at 6')
			expect(refused.status).toBe('asked')
			expect(refused.questions[0]?.field).toBe('party')
			expect(refused.refusals?.items[0]?.reason).toBe('following-word')
			const parted = await model.decide('a table for, 5')
			expect(parted.status).toBe('asked')
			expect(parted.basis).toEqual([])
			const [counted] = inferDecisionModelVocabulary([
				{ message: 'a table for, 5', recipe: 'booking', fields: { party: 5 } },
			])
			expect(counted?.aliases.party?.map((alias) => alias.text)).toEqual(['for', 'table for'])
		} finally {
			model.destroy()
		}
	})
})
