import { createDecisionModel, decisionModelResultContract } from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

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
