import { createModel, modelResultContract } from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

describe('model result contract', () => {
	it('accepts transported questions and rejects malformed replay and provenance', async () => {
		const model = createModel({ recipes: [createLoanRecipe()] })
		try {
			const asked = await model.decide('loan: amount 50000, income 120000')
			const transported: unknown = JSON.parse(JSON.stringify(asked))
			expect(modelResultContract.is(transported)).toBe(true)
			expect(modelResultContract.audit(transported)).toEqual([])
			expect(modelResultContract.is({ ...asked, answers: [] })).toBe(false)
			expect(
				modelResultContract.is({
					...asked,
					basis: [
						{ name: 'amount', value: 50000, confidence: 1, provenance: { category: 'invented' } },
					],
				}),
			).toBe(false)
			expect(modelResultContract.is({ ...asked, status: 'approved' })).toBe(false)
			expect(modelResultContract.is(null)).toBe(false)
		} finally {
			model.destroy()
		}
	})
})
