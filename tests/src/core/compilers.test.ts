import {
	compileDecisionModelRecipe,
	createDecisionModel,
	isDecisionModelError,
	DecisionModelError,
	compileRecipeDefinition,
	DECISION_MODEL_CONCLUSION_PREFIX,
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
import {
	createLoanRecipe,
	createAuthoredLoanInput,
	DECISION_MODEL_INVALID_RECIPES,
} from '../../setup.js'
import { createAtom } from '@orkestrel/reason'
import * as entry from '@src/core'
import { createContract, compileSchema } from '@orkestrel/contract'

describe('reader proposal compiler', () => {
	it('requires every nullable field and preserves declared constraints', () => {
		const compile = entry.compileDecisionModelProposal
		const shape = compile(
			objectShape({
				amount: numberShape({ min: 1 }),
				extra: optionalShape(numberShape(), { default: 0 }),
			}),
		)
		const contract = createContract(shape)
		expect(contract.is({ amount: 2, extra: null })).toBe(true)
		expect(contract.is({ amount: null, extra: null })).toBe(true)
		expect(contract.is({ amount: 2 })).toBe(false)
		expect(contract.is({ amount: 0, extra: null })).toBe(false)
		expect(contract.is({ amount: 2, extra: null, other: 5 })).toBe(false)
		expect(compileSchema(shape)).toMatchObject({ required: ['amount', 'extra'] })
	})
})

describe('authoring compiler', () => {
	it('derives stable ids and labels and keeps each conclusion separate', () => {
		const input = createAuthoredLoanInput()
		const recipe = compileRecipeDefinition(input)
		expect(recipe.qualification.id).toBe('eligibility')
		expect(recipe.qualification.name).toBe(input.name)
		expect(recipe.qualification.passes).toHaveLength(1)
		expect(recipe.qualification.passes[0]).toMatchObject({ id: 'gates', name: input.name })
		const pass = recipe.qualification.passes[0]
		if (pass?.reasoning !== 'logical') throw new Error('Expected a logical pass.')
		expect(pass.rules.map((rule) => [rule.id, rule.conclusion])).toEqual(
			input.rules.map((rule) => [
				rule.id,
				createAtom(DECISION_MODEL_CONCLUSION_PREFIX + rule.id, 'equals', true),
			]),
		)
		expect(
			recipe.qualification.rulings?.map((ruling) => [
				ruling.id,
				ruling.pass,
				ruling.rule,
				ruling.effect,
				ruling.message,
			]),
		).toEqual(input.rules.map((rule) => [rule.id, 'gates', rule.id, rule.effect, rule.message]))
		expect(recipe.rating).toMatchObject({
			id: 'rating',
			name: input.name,
			lines: [
				{
					id: 'amount',
					name: 'amount',
					rate: {
						id: 'amount',
						name: 'amount',
						aggregation: 'sum',
						groups: [
							{
								id: 'amount',
								aggregation: 'sum',
								factors: [{ id: 'amount', source: { origin: 'field', field: 'amount' } }],
							},
						],
					},
				},
			],
		})
		expect(recipe.authority).toMatchObject({ id: 'authority', name: input.name })
		expect(recipe.authority.rules).toEqual(createLoanRecipe().authority.rules)
	})
})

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
