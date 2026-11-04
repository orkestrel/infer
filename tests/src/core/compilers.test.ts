import {
	compileDecisionModelRecipe,
	createDecisionModel,
	isDecisionModelError,
	DecisionModelError,
} from '@src/core'
import { createExtractor, isRecipe } from '@orkestrel/interpret'
import {
	attempt,
	isError,
	numberShape,
	objectShape,
	optionalShape,
	stringShape,
} from '@orkestrel/contract'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe, DECISION_MODEL_INVALID_RECIPES } from '../../setup.js'

describe('model recipe compiler', () => {
	it.each(DECISION_MODEL_INVALID_RECIPES)(
		'refuses %s at construction with the model error',
		(_name, patch) => {
			const recipe = { ...createLoanRecipe(), ...patch }
			const outcome = attempt(() => createDecisionModel({ recipes: [recipe] }))
			if (outcome.success) outcome.value.destroy()
			expect(outcome.success).toBe(false)
			if (outcome.success) throw new Error('The malformed recipe was accepted.')
			expect(isDecisionModelError(outcome.error)).toBe(true)
			expect(isError(outcome.error) && outcome.error.message).not.toMatch(
				/Cannot read|is not a function|is not iterable/,
			)
		},
	)
	it('retains the program shape diagnostic for a RegExp pattern', () => {
		const recipe = createLoanRecipe()
		expect(() =>
			createDecisionModel({
				recipes: [
					{
						...recipe,
						shape: objectShape({
							...recipe.shape.properties,
							code: stringShape({ pattern: /^[A-Z]+$/ }),
						}),
					},
				],
			}),
		).toThrow('Field "code" carries a pattern, which does not survive JSON')
	})
	it('confirms recipe words match individual tokens', () => {
		expect(
			createExtractor({ actions: {}, domains: { loan: ['equipment loan'] } }).extract(
				'equipment loan',
			).intent,
		).toEqual({ confidence: 0 })
		expect(
			createExtractor({ actions: {}, domains: { loan: ['loan'] } }).extract('equipment loan')
				.intent,
		).toEqual({ domain: 'loan', confidence: 0.5 })
	})
	it.each(['toString', 'valueOf', 'hasOwnProperty', 'constructor'])(
		'compiles a field named %s beside aliases, reading only the aliases own entries',
		(field) => {
			const loan = createLoanRecipe()
			const compiled = compileDecisionModelRecipe({
				...loan,
				shape: objectShape({ ...loan.shape.properties, [field]: optionalShape(numberShape()) }),
				aliases: { amount: ['budget'] },
			})
			expect(compiled.mappings.find((mapping) => mapping.field === field)?.aliases).toEqual([field])
		},
	)
	it('derives anchors and the first pass without inventing domain vocabulary', () => {
		const recipe = { ...createLoanRecipe(), aliases: { amount: ['budget'] } }
		const compiled = compileDecisionModelRecipe(recipe)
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
			compileDecisionModelRecipe({
				...recipe,
				qualification: { ...recipe.qualification, passes: [] },
			}),
		).toThrow(DecisionModelError)
	})
})
