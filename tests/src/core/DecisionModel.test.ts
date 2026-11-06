import type { DecisionModelInterface, DecisionModelReaderRequest } from '@src/core'
import {
	createDecisionModel,
	isDecisionModelError,
	DecisionModelError,
	decisionModelResultContract,
	createRecipe,
	createRestriction,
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
	DECISION_MODEL_BASELINE_CASES,
} from '../../setup.js'
import { describe, expect, it } from 'vitest'
import { getEventListeners } from 'node:events'
import { DECISION_MODEL_READER_PROMPT } from '@src/core'
import { stringShape } from '@orkestrel/contract'

describe('host reader', () => {
	it('asks about records when the field doubt is omitted past the refusal cap', async () => {
		const model = createDecisionModel({
			recipes: [
				createRecipe({
					id: 'museum',
					name: 'Museum',
					words: ['museum'],
					shape: objectShape({ records: numberShape() }),
					rules: [
						createRestriction(
							'history',
							[createAtom('records', 'below', 2)],
							'Two records required.',
						),
					],
					total: 'records',
					limit: 'none',
				}),
			],
			reader: async () => '{"records":3}',
		})
		try {
			const result = await model.decide('museum: 3. ' + '99. '.repeat(31) + 'records 1 – 2.', {
				recipe: 'museum',
			})
			expect(result.refusals?.omitted).toBe(2)
			expect(result.refusals?.items.every((refusal) => refusal.reason === 'unanchored')).toBe(true)
			expect(result.status).toBe('asked')
			expect(result.decision).toBeUndefined()
			expect(result.questions.map((question) => question.field)).toEqual(['records'])
			expect(result.reader?.fields).toEqual([{ field: 'records', failures: ['support'] }])
			const answered = await model.answer(result, { records: 3 })
			expect(answered.decision).toBe('approved')
			expect(answered.reader?.fields).toEqual([{ field: 'records', failures: [] }])
		} finally {
			model.destroy()
		}
	})
	it('asks about records when a reader fills a field the floor doubted', async () => {
		const model = createDecisionModel({
			recipes: [
				createRecipe({
					id: 'museum',
					name: 'Museum',
					words: ['museum'],
					shape: objectShape({
						records: numberShape(),
						amount: numberShape(),
						damage: numberShape(),
					}),
					rules: [
						createRestriction(
							'history',
							[createAtom('records', 'below', 2)],
							'Two records are required.',
						),
					],
					total: 'amount',
					limit: 'none',
				}),
			],
			reader: async () => '{"records":3,"amount":50000,"damage":10}',
		})
		try {
			const result = await model.decide('museum: records 1 – 3. amount 50000. damage 10.', {
				recipe: 'museum',
			})
			expect(result.refusals?.items).toEqual(
				expect.arrayContaining([
					expect.objectContaining({
						start: 16,
						end: 17,
						field: 'records',
						reason: 'following-word',
					}),
					expect.objectContaining({ start: 20, end: 21, reason: 'unanchored' }),
				]),
			)
			expect(result.status).toBe('asked')
			expect(result.decision).toBeUndefined()
			expect(result.questions.map((question) => question.field)).toEqual(['records'])
			expect(result.reader?.fields.find((field) => field.field === 'records')?.failures).toEqual([
				'support',
			])
		} finally {
			model.destroy()
		}
	})
	it.each([undefined, async () => '{"recipe":"none"}'])(
		'codes only an explicit none selection as NO_RECIPE (%s)',
		async (reader) => {
			const model = createDecisionModel({
				recipes: [createHandBuiltLoanRecipe()],
				...(reader === undefined ? {} : { reader }),
			})
			try {
				const automatic = await model.decide('another request')
				expect(automatic.status).toBe('asked')
				expect(automatic.fault).toBeUndefined()
				const none = await model.decide('another request', { recipe: 'none' })
				expect(none).toMatchObject({
					status: 'undecided',
					message: 'another request',
					answers: {},
					basis: [],
					questions: [],
					reasons: ['None of the available recipes applies.'],
					fault: { code: 'NO_RECIPE' },
				})
				expect(decisionModelResultContract.is(none)).toBe(true)
				const invalid = await model.decide('another request', { recipe: 'unknown' })
				expect(invalid.status).toBe('undecided')
				expect(invalid.fault).toBeUndefined()
			} finally {
				model.destroy()
			}
		},
	)
	it('runs with a dependent signal and cancels with a native timeout signal', async () => {
		const model = createDecisionModel({ recipes: [createHandBuiltLoanRecipe()] })
		const pending = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => new Promise<string>(() => {}),
		})
		try {
			expect(
				(
					await model.decide('loan: amount 50000, income 120000, years 3', undefined, {
						signal: AbortSignal.any([]),
					})
				).decision,
			).toBe('approved')
			const signal = AbortSignal.timeout(0)
			const failure = await pending
				.decide('loan', { recipe: 'loan' }, { signal })
				.catch((error: unknown) => error)
			expect(signal.aborted).toBe(true)
			expect(failure).toBe(signal.reason)
		} finally {
			model.destroy()
			pending.destroy()
		}
	})
	it('releases the caller signal listener after a settled read', async () => {
		const controller = new AbortController()
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
		})
		try {
			await model.decide(
				'loan: amount 50000, income 120000, years 3',
				{ recipe: 'loan' },
				{ signal: controller.signal },
			)
			expect(getEventListeners(controller.signal, 'abort')).toEqual([])
		} finally {
			model.destroy()
		}
	})
	it('rejects post-read aborts on both calls before emitting', async () => {
		const events: string[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			on: {
				decide: (result) => {
					events.push(result.status)
				},
				answer: (result) => {
					events.push(result.status)
				},
			},
		})
		try {
			const held = await model.decide('loan: amount 50000, income 120000')
			const first = new AbortController()
			const pending = model.decide(
				'loan: amount 50000, income 120000, years 3',
				{ recipe: 'loan' },
				{ signal: first.signal },
			)
			first.abort('gap')
			await expect(pending).rejects.toBe('gap')
			const second = new AbortController()
			const answered = model.answer(held, { years: 3 }, { signal: second.signal })
			second.abort('answer gap')
			await expect(answered).rejects.toBe('answer gap')
			expect(events).toEqual(['asked'])
		} finally {
			model.destroy()
		}
	})
	it('keeps answers as the only basis entry beside an equal reader proposal', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
		})
		try {
			const held = await model.decide('loan: amount 50000, income 120000')
			const answered = await model.answer(held, { amount: 50000, years: 3 })
			expect(answered.basis.filter((field) => field.name === 'amount')).toEqual([
				{ name: 'amount', value: 50000, confidence: 1, provenance: { category: 'subject' } },
			])
		} finally {
			model.destroy()
		}
	})
	it('previews a thrown nonstring without coercing it', async () => {
		const error = Object.assign(
			{},
			{
				toString() {
					throw new Error('coercion')
				},
			},
		)
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => {
				throw error
			},
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(result.decision).toBe('approved')
			expect(result.reader).toEqual({ status: 'failed', fields: [], reason: 'object' })
		} finally {
			model.destroy()
		}
	})
	it('uses a failed field description as the question', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":50000,"income":120000,"years":99,"collateral":null}',
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			expect(result.questions.find((field) => field.field === 'years')).toEqual({
				field: 'years',
				question: 'How many years has the business operated?',
				candidates: [],
				required: true,
			})
		} finally {
			model.destroy()
		}
	})
	it('uses the typed remainder with a read reader and the clarifier remainder on failure', async () => {
		const recipe = createHandBuiltLoanRecipe()
		const model = createDecisionModel({
			recipes: [recipe],
			reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
		})
		const failed = createDecisionModel({
			recipes: [recipe],
			reader: async () => {
				throw 'offline'
			},
		})
		try {
			const message = 'extra 40 hours. loan: amount 50000, income 120000, years 3'
			expect(await model.decide(message, { recipe: 'loan' })).toMatchObject({
				decision: 'approved',
			})
			expect(
				(await failed.decide(message, { recipe: 'loan' })).questions.map((field) => field.field),
			).toEqual(['collateral'])
		} finally {
			model.destroy()
			failed.destroy()
		}
	})
	it('carries refused occurrences on reader decisions only', async () => {
		const recipe = createHandBuiltLoanRecipe()
		const model = createDecisionModel({
			recipes: [recipe],
			reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":0}',
		})
		const plain = createDecisionModel({ recipes: [recipe] })
		try {
			const message = 'loan: 7th. amount 50000, income 120000, years 3, collateral 0'
			const result = await model.decide(message, { recipe: 'loan' })
			expect(result).toMatchObject({ decision: 'approved' })
			expect(result.refusals?.items).toHaveLength(1)
			expect(result.normalized).toBe(message)
			expect(decisionModelResultContract.is(JSON.parse(JSON.stringify(result)))).toBe(true)
			const noReader = await plain.decide(message)
			expect(noReader.decision).toBe('approved')
			expect(noReader).not.toHaveProperty('refusals')
			expect(noReader).not.toHaveProperty('normalized')
		} finally {
			model.destroy()
			plain.destroy()
		}
	})

	it.each([
		{ signal: {} },
		{ signal: 5 },
		{
			get signal() {
				throw new Error('getter')
			},
		},
		new Proxy(
			{},
			{
				get() {
					throw new Error('proxy')
				},
			},
		),
		{ signal: Object.create(AbortSignal.prototype) },
	])('refuses an invalid signal without rejection %#', async (options) => {
		for (const withReader of [false, true]) {
			const model = withReader
				? createDecisionModel({
						recipes: [createHandBuiltLoanRecipe()],
						reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
					})
				: createDecisionModel({ recipes: [createHandBuiltLoanRecipe()] })
			try {
				const held = await model.decide('loan: amount 50000')
				const result = await Reflect.apply(model.decide, model, ['loan', undefined, options])
				expect(result.status).toBe('undecided')
				expect(result.fault).toEqual({ code: 'SIGNAL' })
				expect(decisionModelResultContract.is(result)).toBe(true)
				const answer = await Reflect.apply(model.answer, model, [held, { years: 3 }, options])
				expect(answer.status).toBe('undecided')
				expect(answer.fault).toEqual({ code: 'SIGNAL' })
			} finally {
				model.destroy()
			}
		}
	})

	it('reports only applicable checks for an absent proposal', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":60000,"income":120000,"years":3,"collateral":null}',
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			expect(result.reader?.fields.find((field) => field.field === 'amount')?.failures).toEqual([
				'appears',
				'disagreement',
			])
		} finally {
			model.destroy()
		}
	})

	it('codes text that expands beyond the interpretation limit on every door', async () => {
		const model = createDecisionModel({ recipes: [createHandBuiltLoanRecipe()] })
		try {
			const message = "don't ".repeat(10922)
			const held = { ...(await model.decide('loan')), message }
			for (const result of [
				await model.decide(message),
				await model.decide(message, { recipe: 'loan' }),
				await model.answer(held, {}),
			]) {
				expect(result.status).toBe('undecided')
				expect(result.fault).toEqual({ code: 'TEXT_LIMIT' })
				expect(result.reasons).toEqual([
					`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`,
				])
			}
		} finally {
			model.destroy()
		}
	})
	it('previews a reader error message without invoking hostile error getters outside containment', async () => {
		for (const [error, reason] of [
			[new Error('offline'), '"offline"'],
			[
				Object.defineProperty(new Error(), 'message', {
					get() {
						throw new Error('hostile')
					},
				}),
				'object',
			],
		]) {
			const model = createDecisionModel({
				recipes: [createHandBuiltLoanRecipe()],
				reader: async () => {
					throw error
				},
			})
			try {
				const result = await model.decide('loan: amount 50000, income 120000, years 3', {
					recipe: 'loan',
				})
				expect(result.decision).toBe('approved')
				expect(result.reader).toEqual({ status: 'failed', reason, fields: [] })
			} finally {
				model.destroy()
			}
		}
	})
	it.each([
		['3 миллиона', 'amount', 3],
		['3 mln', 'amount', 3],
		['3 crore', 'amount', 3],
		['50000 a month', 'amount', 50000],
		['1 – 3 years', 'years', 3],
	])('keeps the law doubt on %s', async (form, field, value) => {
		const message =
			field === 'years'
				? `loan: ${form}, amount 50000, income 120000`
				: `loan: amount ${form}, income 120000, years 3`
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () =>
				JSON.stringify({
					amount: 50000,
					income: 120000,
					years: 3,
					collateral: null,
					[field]: value,
				}),
		})
		try {
			const result = await model.decide(message, { recipe: 'loan' })
			expect(result.status).toBe('asked')
			expect(result.decision).toBeUndefined()
			expect(result.reader?.fields.find((entry) => entry.field === field)?.failures).toContain(
				'support',
			)
		} finally {
			model.destroy()
		}
	})
	it('keeps an aborted reader call independent of another call on the same model', async () => {
		const controller = new AbortController()
		const events: string[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) =>
				request.signal === controller.signal
					? new Promise<string>(() => {})
					: '{"amount":50000,"income":120000,"years":3,"collateral":null}',
			on: {
				decide: (result) => {
					events.push(result.status)
				},
			},
		})
		try {
			const pending = model.decide(
				'loan: amount 50000, income 120000, years 3',
				{ recipe: 'loan' },
				{ signal: controller.signal },
			)
			const completed = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			controller.abort('one call stopped')
			await expect(pending).rejects.toBe('one call stopped')
			expect(completed.decision).toBe('approved')
			expect(events).toEqual(['decided'])
		} finally {
			model.destroy()
		}
	})
	it('does not share one occurrence between interpreted and proposed fields', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":null,"income":50000,"years":3,"collateral":null}',
		})
		try {
			const result = await model.decide('loan: amount 50000, years 3', { recipe: 'loan' })
			expect(result.status).toBe('asked')
			expect(result.questions.map((question) => question.field)).toContain('income')
			expect(result.reader?.fields.find((field) => field.field === 'income')?.failures).toContain(
				'unshared',
			)
			expect((await model.answer(result, { income: 120000 })).decision).toBe('approved')
		} finally {
			model.destroy()
		}
	})
	it('bounds even valid JSON replies at the interpretation text limit', async () => {
		const reply = '{"amount":50000,"income":120000,"years":3,"collateral":null}'
		for (const [length, status] of [
			[INTERPRET_TEXT_LIMIT, 'read'],
			[INTERPRET_TEXT_LIMIT + 1, 'failed'],
		] as const) {
			const model = createDecisionModel({
				recipes: [createHandBuiltLoanRecipe()],
				reader: async () => reply.padEnd(length),
			})
			try {
				const result = await model.decide('loan: amount 50000, income 120000, years 3', {
					recipe: 'loan',
				})
				expect(result.decision).toBe('approved')
				expect(result.reader?.status).toBe(status)
			} finally {
				model.destroy()
			}
		}
	})
	it.each(DECISION_MODEL_BASELINE_CASES)(
		'keeps the complete pre-reader result for %s',
		async (message, serialized) => {
			const recipe = createRecipe({
				id: 'loan',
				name: 'Loan',
				words: ['loan'],
				shape: objectShape({ amount: numberShape({ min: 1 }) }),
				rules: [
					createRestriction(
						'minimum',
						[createAtom('amount', 'below', 10)],
						'At least ten is required.',
					),
				],
				total: 'amount',
				limit: 100,
			})
			const model = createDecisionModel({ recipes: [recipe] })
			try {
				const result = await model.decide(message)
				expect(result).toEqual(JSON.parse(serialized))
				expect(Object.hasOwn(result, 'reader')).toBe(false)
			} finally {
				model.destroy()
			}
		},
	)
	it('records a successful reader on an authority refusal and every early exit', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":5000000,"income":120000,"years":3,"collateral":50000}',
		})
		try {
			const limited = await model.decide(
				'loan: amount 5000000, income 120000, years 3, collateral 50000',
				{ recipe: 'loan' },
			)
			expect(limited.status).toBe('undecided')
			expect(limited.reader?.status).toBe('read')
			for (const result of [
				await model.decide(3),
				await model.decide('loan', { recipe: 'none' }),
				await model.decide('loan', { recipe: 'absent' }),
				await model.decide('x'.repeat(INTERPRET_TEXT_LIMIT + 1)),
				await model.answer({}, {}),
			]) {
				expect(result.reader).toMatchObject({ status: 'failed', fields: [] })
				expect(decisionModelResultContract.is(JSON.parse(JSON.stringify(result)))).toBe(true)
			}
		} finally {
			model.destroy()
		}
		expect((await model.decide('loan')).reader?.status).toBe('failed')
	})
	it('falls back after a failed choice without making a fill call', async () => {
		const requests: DecisionModelReaderRequest[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				requests.push(request)
				throw 'offline'
			},
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(result.decision).toBe('approved')
			expect(result.reader).toEqual({ status: 'failed', reason: '"offline"', fields: [] })
			expect(requests).toHaveLength(1)
		} finally {
			model.destroy()
		}
	})
	it('refuses a hostile nonstring reply without reading its properties', async () => {
		const hostile = new Proxy(
			{},
			{
				get(_target, key) {
					if (key === 'then') return undefined
					throw new Error('Reply was traversed.')
				},
			},
		)
		const model: DecisionModelInterface = Reflect.apply(createDecisionModel, undefined, [
			{ recipes: [createHandBuiltLoanRecipe()], reader: async () => hostile },
		])
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			expect(result.decision).toBe('approved')
			expect(result.reader).toEqual({
				status: 'failed',
				reason: '"The reader reply must be text within the interpretation limit."',
				fields: [],
			})
		} finally {
			model.destroy()
		}
	})
	it('checks a changed reply again when an answer arrives', async () => {
		const replies = [
			'{"amount":50000,"income":null,"years":3,"collateral":null}',
			'{"amount":60000,"income":null,"years":3,"collateral":null}',
		][Symbol.iterator]()
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => replies.next().value ?? '{}',
		})
		try {
			const first = await model.decide('loan: amount 50000, years 3', { recipe: 'loan' })
			expect(first.questions.map((question) => question.field)).toEqual(['income'])
			const second = await model.answer(first, { income: 120000 })
			expect(second.status).toBe('asked')
			expect(second.questions.map((question) => question.field)).toEqual(['amount', 'collateral'])
		} finally {
			model.destroy()
		}
	})
	it('rejects cancellation on answer and ignores an abort after a completed decision', async () => {
		const initial = createDecisionModel({ recipes: [createHandBuiltLoanRecipe()] })
		const held = await initial.decide('loan: amount 50000, income 120000')
		initial.destroy()
		const pending = new AbortController()
		const completed = new AbortController()
		const calls: string[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				if (request.signal === pending.signal) {
					pending.abort('answer stopped')
					return new Promise<string>(() => {})
				}
				return '{"amount":50000,"income":120000,"years":3,"collateral":null}'
			},
			on: {
				answer: () => {
					calls.push('answer')
				},
				decide: () => {
					calls.push('decide')
				},
			},
		})
		try {
			await expect(model.answer(held, { years: 3 }, { signal: pending.signal })).rejects.toBe(
				'answer stopped',
			)
			await expect(model.answer(held, { years: 3 }, { signal: pending.signal })).rejects.toBe(
				'answer stopped',
			)
			expect(calls).toEqual([])
			const result = await model.decide(
				'loan: amount 50000, income 120000, years 3',
				{ recipe: 'loan' },
				{ signal: completed.signal },
			)
			completed.abort('too late')
			expect(result.decision).toBe('approved')
			expect(calls).toEqual(['decide'])
		} finally {
			model.destroy()
		}
	})
	it('sends a required nullable schema and checked proposals through the explicit call', async () => {
		const requests: DecisionModelReaderRequest[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				requests.push(request)
				return '{"amount":50000,"income":120000,"years":3,"collateral":null}'
			},
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			expect(result.decision).toBe('approved')
			expect(requests).toHaveLength(1)
			expect(requests[0]?.system).toBe(DECISION_MODEL_READER_PROMPT)
			expect(requests[0]?.user).toBe(
				'Request: Equipment loan\n\nFields:\n- amount\n- income\n- years: How many years has the business operated?\n- collateral\n\nMessage: loan: amount 50000, income 120000, years 3',
			)
			expect(requests[0]?.schema).toMatchObject({
				required: ['amount', 'income', 'years', 'collateral'],
			})
			expect(result.basis.find((entity) => entity.name === 'amount')?.provenance).toEqual({
				category: 'proposed',
				detail: 'reader',
			})
			expect(result.reader).toEqual({
				status: 'read',
				fields: ['amount', 'income', 'years', 'collateral'].map((field) => ({
					field,
					failures: [],
				})),
			})
			expect(decisionModelResultContract.is(JSON.parse(JSON.stringify(result)))).toBe(true)
		} finally {
			model.destroy()
		}
	})
	it.each([
		[
			'absent',
			'loan: amount 50000, income 120000, years 3',
			'{"amount":60000,"income":120000,"years":3,"collateral":null}',
			'amount',
			'appears',
		],
		[
			'shared',
			'loan: amount 50000, years 3',
			'{"amount":50000,"income":50000,"years":3,"collateral":null}',
			'income',
			'unshared',
		],
		[
			'typed',
			'loan: amount 50000, income 120000, years 3; extra 40',
			'{"amount":50000,"income":120000,"years":3,"collateral":null}',
			'collateral',
			'typed',
		],
		[
			'superseded',
			'loan: amount 50000 sorry amount 60000, income 120000, years 3',
			'{"amount":50000,"income":120000,"years":3,"collateral":null}',
			'amount',
			'superseded',
		],
		[
			'disagreement',
			'loan: amount 50000, income 120000, years 3',
			'{"amount":120000,"income":50000,"years":3,"collateral":null}',
			'amount',
			'disagreement',
		],
		[
			'missing',
			'loan: amount 50000, income 120000',
			'{"amount":50000,"income":120000,"years":null,"collateral":null}',
			'years',
			'missing',
		],
	])(
		'asks when the %s field check fails and an answer resolves it',
		async (scenario, message, reply, field, failure) => {
			const model = createDecisionModel({
				recipes: [createHandBuiltLoanRecipe()],
				reader: async () => reply,
			})
			try {
				const result = await model.decide(message, { recipe: 'loan' })
				expect(result.status).toBe('asked')
				expect(result.questions.map((question) => question.field)).toContain(field)
				expect(result.reader?.fields.find((entry) => entry.field === field)?.failures).toEqual(
					scenario === 'absent'
						? ['appears', 'disagreement']
						: [...(scenario === 'superseded' ? ['support'] : []), failure],
				)
				const answered = await model.answer(result, {
					amount: 50000,
					income: 120000,
					years: 3,
					collateral: 0,
				})
				expect(answered.decision).toBe('approved')
				expect(answered.reader?.fields.every((entry) => entry.failures.length === 0)).toBe(true)
			} finally {
				model.destroy()
			}
		},
	)
	it('keeps interpreted values when the reader says null', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => '{"amount":null,"income":null,"years":null,"collateral":null}',
		})
		try {
			const result = await model.decide(
				'loan: amount 50000, income 120000, years 3, collateral 0',
				{
					recipe: 'loan',
				},
			)
			expect(result.decision).toBe('approved')
			expect(result.basis.find((entity) => entity.name === 'amount')?.provenance.category).toBe(
				'extracted',
			)
			expect(result.reader?.fields.flatMap((field) => field.failures)).toEqual([])
		} finally {
			model.destroy()
		}
	})
	it('asks for nonnumeric proposals until a validated answer supplies the field', async () => {
		const recipe = createHandBuiltLoanRecipe()
		const model = createDecisionModel({
			recipes: [
				{
					...recipe,
					shape: objectShape({
						...recipe.shape.properties,
						label: optionalShape(stringShape(), { default: 'unspecified' }),
					}),
				},
			],
			reader: async () =>
				'{"amount":50000,"income":120000,"years":3,"collateral":null,"label":"equipment"}',
		})
		try {
			const result = await model.decide(
				'loan: amount 50000, income 120000, years 3; label equipment',
				{ recipe: 'loan' },
			)
			expect(result.reader?.fields.find((field) => field.field === 'label')?.failures).toEqual([
				'nonnumeric',
			])
			expect(result.status).toBe('asked')
			expect((await model.answer(result, { label: 'equipment' })).decision).toBe('approved')
		} finally {
			model.destroy()
		}
	})
	it.each([
		['loan: amount 50000, income 120000, years 3', 'loan', 'decided', 2],
		['loan: amount 50000, income 120000, years 3', 'none', 'asked', 1],
		['an unrelated request', 'loan', 'asked', 1],
	])('requires recipe agreement for %s and %s', async (message, choice, status, count) => {
		const requests: DecisionModelReaderRequest[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				requests.push(request)
				return request.system === DECISION_MODEL_READER_PROMPT
					? '{"amount":50000,"income":120000,"years":3,"collateral":null}'
					: JSON.stringify({ recipe: choice })
			},
		})
		try {
			const result = await model.decide(message)
			expect(result.status).toBe(status)
			expect(requests).toHaveLength(count)
			expect(requests[0]?.user).toBe(
				`Requests:\n- loan: Equipment loan (amount, income, years, collateral)\n\nMessage: ${message}`,
			)
			expect(result.reader?.status).toBe('read')
			expect(result.questions[0]?.candidates).toEqual(
				status === 'asked' ? ['loan', 'none'] : undefined,
			)
		} finally {
			model.destroy()
		}
	})
	it.each([
		'{',
		'{"amount":1}',
		'{"amount":50000,"income":120000,"years":3,"collateral":null,"__proto__":{}}',
		'x'.repeat(INTERPRET_TEXT_LIMIT + 1),
		'['.repeat(1000) + '0' + ']'.repeat(1000),
	])('falls back on an unreadable reply %#', async (reply) => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => reply,
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3', {
				recipe: 'loan',
			})
			expect(result.decision).toBe('approved')
			expect(result.reader).toMatchObject({ status: 'failed', fields: [] })
			expect(result.reader?.status === 'failed' && result.reader.reason.length > 0).toBe(true)
			expect(decisionModelResultContract.is(JSON.parse(JSON.stringify(result)))).toBe(true)
		} finally {
			model.destroy()
		}
	})
	it('records a thrown reader failure on every outcome', async () => {
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => {
				throw 'offline'
			},
		})
		try {
			for (const [message, status] of [
				['loan: amount 50000, income 120000, years 3', 'decided'],
				['loan: amount 50000', 'asked'],
				['loan: amount 5000000, income 120000, years 3, collateral 50000', 'undecided'],
			]) {
				const result = await model.decide(message, { recipe: 'loan' })
				expect(result.status).toBe(status)
				expect(result.reader).toEqual({ status: 'failed', reason: '"offline"', fields: [] })
			}
		} finally {
			model.destroy()
		}
	})
	it('rechecks the original message and ignores forged proposal evidence on answer', async () => {
		const requests: DecisionModelReaderRequest[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				requests.push(request)
				return '{"amount":50000,"income":120000,"years":null,"collateral":null}'
			},
		})
		try {
			const result = await model.decide('loan: amount 50000, income 120000', { recipe: 'loan' })
			expect(result.status).toBe('asked')
			expect(result.basis.find((entity) => entity.name === 'amount')?.provenance.category).toBe(
				'proposed',
			)
			const held = JSON.parse(JSON.stringify(result))
			expect(decisionModelResultContract.is(held)).toBe(true)
			const answered = await model.answer(held, { years: 3 })
			const forged = await model.answer(
				{
					...result,
					reader: { status: 'read', fields: [] },
					basis: result.basis.map((entity) => ({ ...entity, value: 999 })),
				},
				{ years: 3 },
			)
			expect(forged).toEqual(answered)
			expect(answered.decision).toBe('approved')
			expect(requests).toHaveLength(3)
		} finally {
			model.destroy()
		}
	})
	it('rejects an already aborted call before invoking the host or emitting', async () => {
		const controller = new AbortController()
		controller.abort('stopped')
		const calls: string[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async () => {
				calls.push('reader')
				return '{}'
			},
			on: {
				decide: () => {
					calls.push('decide')
				},
			},
		})
		try {
			await expect(model.decide('loan', undefined, { signal: controller.signal })).rejects.toBe(
				'stopped',
			)
			expect(calls).toEqual([])
		} finally {
			model.destroy()
		}
	})
	it('rejects a pending reader with the caller reason even when the host never settles', async () => {
		const controller = new AbortController()
		const calls: string[] = []
		const model = createDecisionModel({
			recipes: [createHandBuiltLoanRecipe()],
			reader: async (request) => {
				calls.push('reader')
				expect(request.signal).toBe(controller.signal)
				controller.abort('stopped')
				return new Promise<string>(() => {})
			},
			on: {
				decide: () => {
					calls.push('decide')
				},
			},
		})
		try {
			await expect(
				model.decide('loan', { recipe: 'loan' }, { signal: controller.signal }),
			).rejects.toBe('stopped')
			expect(calls).toEqual(['reader'])
		} finally {
			model.destroy()
		}
	})
})

describe.each([
	['family definitions', createHandBuiltLoanRecipe],
	['authoring form', () => createRecipe(createAuthoredLoanInput())],
] as const)('decision model with %s', (_form, createLoanRecipe) => {
	it('carries normalized text only beside refused spans', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const result = await model.decide('loan:     amount      3rd')
			expect(result.status).toBe('asked')
			expect(result.normalized).toBe('loan: amount 3rd')
			const refusal = result.refusals?.items[0]
			if (refusal === undefined) throw new Error('Missing ordinal refusal.')
			expect(JSON.stringify(result.normalized?.slice(refusal.start, refusal.end))).toBe(
				refusal.text,
			)
			expect(decisionModelResultContract.is(JSON.parse(JSON.stringify(result)))).toBe(true)
			const answered = await model.answer(result, {
				amount: 50,
				income: 120000,
				years: 3,
				collateral: 0,
			})
			expect(answered.status).toBe('decided')
			expect(Object.hasOwn(answered, 'normalized')).toBe(false)
		} finally {
			model.destroy()
		}
	})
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
				expect(Object.hasOwn(accepted, 'fault')).toBe(false)
				const refused = await (door === 'answer'
					? model.answer({ ...held, message: message + ' ' }, { years: 3 })
					: door === 'selected'
						? model.decide(message + ' ', { recipe: 'loan' })
						: model.decide(message + ' '))
				expect(refused).toEqual({
					status: 'undecided',
					fault: { code: 'TEXT_LIMIT' },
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
	it('asks which recipe applies when a message about another request names a recipe word', async () => {
		const model = createDecisionModel({
			recipes: [
				createRecipe({
					id: 'booking',
					name: 'Table booking',
					words: ['table'],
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
				createRecipe({
					id: 'cancellation',
					name: 'Booking cancellation',
					words: ['cancel'],
					shape: objectShape({ party: numberShape({ min: 1 }) }),
					rules: [
						createRestriction(
							'size',
							[createAtom('party', 'above', 12)],
							'A party above 12 needs a staff member.',
						),
					],
					total: 'party',
					limit: 'none',
				}),
			],
		})
		try {
			const crossed = await model.decide('I need to cancel my table for 5')
			expect(crossed.status).toBe('asked')
			expect(crossed.questions).toEqual([
				expect.objectContaining({
					field: 'recipe',
					candidates: ['booking', 'cancellation', 'none'],
				}),
			])
			const cancelled = await model.decide('cancel: party 5')
			expect(cancelled.recipe).toBe('cancellation')
			expect(cancelled.status).toBe('decided')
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
