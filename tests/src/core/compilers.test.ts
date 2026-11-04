import { compileModelRecipe, ModelError } from '@src/core'
import { isRecipe } from '@orkestrel/interpret'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

describe('model recipe compiler', () => {
	it('derives anchors and the first pass without inventing domain vocabulary', () => {
		const recipe = { ...createLoanRecipe(), aliases: { amount: ['budget'] } }
		const compiled = compileModelRecipe(recipe)
		expect(isRecipe(compiled)).toBe(true)
		expect(compiled.domain).toBe('loan')
		expect(compiled.intents).toEqual([])
		expect(compiled.computations).toEqual([])
		expect(compiled.mappings).toEqual([
			{ entity: 'amount', field: 'amount', aliases: ['amount', 'budget'] },
			{ entity: 'income', field: 'income', aliases: ['income'] },
			{ entity: 'years', field: 'years', aliases: ['years'] },
			{ entity: 'collateral', field: 'collateral', aliases: ['collateral'] },
		])
		expect(compiled.definition).toEqual(recipe.qualification.passes[0])
		expect(compiled.shape).toEqual(recipe.shape)
		expect(compiled.shape).not.toBe(recipe.shape)
		expect(recipe.aliases.amount).toEqual(['budget'])
	})

	it('refuses a recipe without a qualification pass with the package error', () => {
		const recipe = createLoanRecipe()
		expect(() =>
			compileModelRecipe({ ...recipe, qualification: { ...recipe.qualification, passes: [] } }),
		).toThrow(ModelError)
	})
})
