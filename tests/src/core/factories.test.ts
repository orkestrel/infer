import { createModel, isModelError, ModelError } from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

describe('model factory', () => {
	it('creates an independent decision lifecycle for each caller', async () => {
		const first = createModel({ recipes: [createLoanRecipe()] })
		const second = createModel({ recipes: [createLoanRecipe()] })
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
		expect(() => createModel({ recipes: [] })).toThrow(ModelError)
		const recipe = createLoanRecipe()
		expect(() => createModel({ recipes: [recipe, recipe] })).toThrow('unique')
		expect(isModelError(new ModelError('Invalid population.'))).toBe(true)
	})
})
