import { createDecisionModel, isDecisionModelError, DecisionModelError } from '@src/core'
import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

describe('model factory', () => {
	it('publishes the factory under the entity construction form', () => {
		expect(Reflect.get(entry, 'createDecisionModel')).toBeTypeOf('function')
		expect(Reflect.get(entry, 'createModel')).toBeUndefined()
	})
	it('creates an independent decision lifecycle for each caller', async () => {
		const first = createDecisionModel({ recipes: [createLoanRecipe()] })
		const second = createDecisionModel({ recipes: [createLoanRecipe()] })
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
		expect(() => createDecisionModel({ recipes: [] })).toThrow(DecisionModelError)
		const recipe = createLoanRecipe()
		expect(() => createDecisionModel({ recipes: [recipe, recipe] })).toThrow('unique')
		expect(isDecisionModelError(new DecisionModelError('Invalid population.'))).toBe(true)
	})
})
