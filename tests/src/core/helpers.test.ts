import {
	buildDecisionModelQuestions,
	buildDecisionModelReasons,
	compileDecisionModelRecipe,
} from '@src/core'
import { buildProgramDefinition, createProgram } from '@orkestrel/program'
import { createRule } from '@orkestrel/reason'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe } from '../../setup.js'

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
