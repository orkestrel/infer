import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'
import {
	createDecisionModel,
	decisionModelRecordContract,
	decisionModelResultContract,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

describe('record contract', () => {
	it('admits a message with an optional recipe and JSON fields, and refuses other members', () => {
		expect(decisionModelRecordContract.is({ message: 'a table for 5' })).toBe(true)
		expect(
			decisionModelRecordContract.is({
				message: 'a table for 5',
				recipe: 'booking',
				fields: { party: 5, note: null, tags: ['a'] },
			}),
		).toBe(true)
		expect(decisionModelRecordContract.is({ message: 5 })).toBe(false)
		expect(decisionModelRecordContract.is({ recipe: 'booking' })).toBe(false)
		expect(decisionModelRecordContract.is({ message: 'a', recipe: '' })).toBe(false)
		expect(decisionModelRecordContract.is({ message: 'a', fields: [] })).toBe(false)
		expect(decisionModelRecordContract.is({ message: 'a', extra: 1 })).toBe(false)
		expect(decisionModelRecordContract.is(null)).toBe(false)
	})

	it('bounds a message at the interpretation limit', () => {
		expect(decisionModelRecordContract.is({ message: 'x'.repeat(INTERPRET_TEXT_LIMIT) })).toBe(true)
		expect(decisionModelRecordContract.is({ message: 'x'.repeat(INTERPRET_TEXT_LIMIT + 1) })).toBe(
			false,
		)
	})
})

describe('model result contract', () => {
	it('accepts transported questions and rejects malformed replay and provenance', async () => {
		const model = createDecisionModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 50000, income 120000')
			const transported: unknown = JSON.parse(JSON.stringify(asked))
			expect(decisionModelResultContract.is(transported)).toBe(true)
			expect(decisionModelResultContract.audit(transported)).toEqual([])
			expect(decisionModelResultContract.is({ ...asked, answers: [] })).toBe(false)
			expect(
				decisionModelResultContract.is({ ...asked, refusals: { items: [], omitted: -1 } }),
			).toBe(false)
			expect(
				decisionModelResultContract.is({
					...asked,
					refusals: { items: [{ text: '"3"', start: 0, end: 1, reason: 'invented' }], omitted: 0 },
				}),
			).toBe(false)
			expect(
				decisionModelResultContract.is({
					...asked,
					basis: [
						{ name: 'amount', value: 50000, confidence: 1, provenance: { category: 'invented' } },
					],
				}),
			).toBe(false)
			expect(decisionModelResultContract.is({ ...asked, status: 'approved' })).toBe(false)
			expect(
				decisionModelResultContract.is({
					...asked,
					reader: { status: 'read', fields: [{ field: 'amount', failures: ['invented'] }] },
				}),
			).toBe(false)
			expect(
				decisionModelResultContract.is({ ...asked, reader: { status: 'failed', fields: [] } }),
			).toBe(false)
			expect(decisionModelResultContract.is({ ...asked, fault: { code: 'invented' } })).toBe(false)
			expect(decisionModelResultContract.is({ ...asked, normalized: 3 })).toBe(false)
			expect(decisionModelResultContract.is(null)).toBe(false)
		} finally {
			model.destroy()
		}
	})
})
