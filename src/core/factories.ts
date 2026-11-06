import type {
	DecisionModelInterface,
	DecisionModelOptions,
	DecisionModelRecipe,
	DecisionModelRecipeInput,
	DecisionModelRule,
} from './types.js'
import type { Expression } from '@orkestrel/reason'
import {
	arrayOf,
	cloneJSONRecord,
	createContract,
	isArray,
	isError,
	isFiniteNumber,
	isRecord,
	isString,
} from '@orkestrel/contract'
import {
	buildProgramDefinition,
	createProgram,
	findAggregateGap,
	matchesNumberField,
} from '@orkestrel/program'
import { extractAtoms, isContractShape, isExpression } from '@orkestrel/reason'
import { compileDecisionModelRecipe, compileRecipeDefinition } from './compilers.js'
import { DECISION_MODEL_CONCLUSION_PREFIX } from './constants.js'
import { DecisionModelError, isDecisionModelError } from './errors.js'
import { DecisionModel } from './DecisionModel.js'

/**
 * Creates a model from explicitly authored decision recipes.
 * @throws Thrown when recipes cannot define a valid decision model.
 * @example Decide an equipment loan
 * ```ts
 * import { createDecisionModel } from '@orkestrel/learn'
 *
 * const model = createDecisionModel({ recipes: [recipe] })
 * try {
 * 	const decided = await model.decide('loan: amount 50000, income 120000, years 3')
 * 	const asked = await model.decide('loan: amount 50000, income 120000')
 * 	const answered = await model.answer(asked, { years: 3 })
 * 	const undecided = await model.decide('a different request', { recipe: 'none' })
 * 	console.log(decided.status, decided.decision) // decided approved
 * 	console.log(asked.status, asked.questions[0]?.field) // asked years
 * 	console.log(answered.status, answered.decision) // decided approved
 * 	console.log(undecided.status) // undecided
 * } finally {
 * 	model.destroy()
 * }
 * ```
 */
export function createDecisionModel(options: DecisionModelOptions): DecisionModelInterface {
	return new DecisionModel(options)
}

/**
 * Creates a restriction from its premises and authored message.
 * @example
 * createRestriction('history', [createAtom('years', 'below', 2)], 'Two years are required.').effect // 'restriction'
 */
export function createRestriction(
	id: string,
	premises: readonly Expression[],
	message: string,
): DecisionModelRule {
	return { id, premises, message, effect: 'restriction' }
}

/**
 * Creates a referral from its premises and authored message.
 * @example
 * createReferral('review', [createAtom('income', 'below', 10000)], 'Review is required.').effect // 'referral'
 */
export function createReferral(
	id: string,
	premises: readonly Expression[],
	message: string,
): DecisionModelRule {
	return { id, premises, message, effect: 'referral' }
}

/**
 * Creates a validated decision recipe from rules, one rated field, and an explicit limit.
 * @throws Thrown when the declaration cannot define a decision recipe.
 * @example Declare an equipment loan
 * ```ts
 * import { numberShape, objectShape, optionalShape } from '@orkestrel/contract'
 * import { createAtom } from '@orkestrel/reason'
 * import { createRecipe, createReferral, createRestriction } from '@orkestrel/learn'
 *
 * const recipe = createRecipe({
 * 	id: 'loan',
 * 	name: 'Equipment loan',
 * 	words: ['loan'],
 * 	shape: objectShape({
 * 		amount: numberShape({ min: 1 }),
 * 		income: numberShape({ min: 0 }),
 * 		years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
 * 		collateral: optionalShape(numberShape({ min: 0 })),
 * 	}),
 * 	rules: [
 * 		createRestriction(
 * 			'history',
 * 			[createAtom('years', 'below', 2)],
 * 			'Two years in business are required.',
 * 		),
 * 		createReferral('review', [createAtom('income', 'below', 10000)], 'Low income needs review.'),
 * 		createRestriction(
 * 			'security',
 * 			[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
 * 			'A large loan needs collateral.',
 * 		),
 * 	],
 * 	total: 'amount',
 * 	limit: 2000000,
 * })
 * ```
 */
export function createRecipe(input: DecisionModelRecipeInput): DecisionModelRecipe {
	try {
		const owned = cloneJSONRecord(input)
		const { id, name, words, aliases, shape, total, limit } = owned
		if (
			!isString(id) ||
			id.length === 0 ||
			id === 'none' ||
			!isString(name) ||
			name.length === 0 ||
			!arrayOf(isString)(words)
		)
			throw new DecisionModelError('Declare a nonempty id other than none, a name, and words.')
		if (!isContractShape(shape) || shape.category !== 'object')
			throw new DecisionModelError('Declare a valid object shape.')
		createContract(shape)
		if (limit !== 'none' && !isFiniteNumber(limit))
			throw new DecisionModelError("Declare a finite limit or 'none' for no limit.")
		if (
			!isString(total) ||
			total.length === 0 ||
			findAggregateGap(shape, total) !== undefined ||
			!matchesNumberField(shape, total)
		)
			throw new DecisionModelError(
				'Declare total as a numeric field that cannot be absent or null; an optional field needs a valid default.',
			)
		if (!isArray(owned.rules)) throw new DecisionModelError('Declare a rules array.')
		const rules = owned.rules.map((rule): DecisionModelRule => {
			if (
				!isRecord(rule) ||
				!isString(rule.id) ||
				!isString(rule.message) ||
				!arrayOf(isExpression)(rule.premises) ||
				(rule.effect !== 'restriction' && rule.effect !== 'referral')
			)
				throw new DecisionModelError(
					'Declare each rule with an id, premises, message, and restriction or referral effect.',
				)
			return { id: rule.id, premises: rule.premises, message: rule.message, effect: rule.effect }
		})
		const reads = rules.flatMap((rule) =>
			rule.premises
				.flatMap(extractAtoms)
				.flatMap((atom) =>
					typeof atom.check.field === 'string' ? [atom.check.field] : atom.check.field,
				),
		)
		if (
			[...Object.keys(shape.properties), ...reads].some((field) =>
				field?.startsWith(DECISION_MODEL_CONCLUSION_PREFIX),
			)
		)
			throw new DecisionModelError(
				'Declared fields and rule premises must not use the reserved conclusion prefix.',
			)
		if (aliases !== undefined && !isRecord(aliases))
			throw new DecisionModelError('Declare aliases as field names mapped to arrays of strings.')
		const recipe = compileRecipeDefinition({
			id,
			name,
			words,
			shape,
			rules,
			total,
			limit,
			...(aliases === undefined
				? {}
				: {
						aliases: Object.fromEntries(
							Object.entries(aliases).map(([field, values]) => {
								if (!arrayOf(isString)(values))
									throw new DecisionModelError('Each alias list must be an array of strings.')
								return [field, values]
							}),
						),
					}),
		})
		compileDecisionModelRecipe(recipe)
		const program = createProgram(
			buildProgramDefinition(id, name, recipe.qualification, recipe.rating, {
				shape,
				authority: recipe.authority,
			}),
		)
		program.destroy()
		return recipe
	} catch (error) {
		if (isDecisionModelError(error)) throw error
		throw new DecisionModelError(
			isError(error) ? error.message : 'The recipe declaration could not be read.',
		)
	}
}
