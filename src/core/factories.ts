import type { DecisionModelInterface, DecisionModelOptions } from './types.js'
import { DecisionModel } from './DecisionModel.js'

/**
 * Creates a model from explicitly authored decision recipes.
 * @throws Thrown when recipes cannot define a valid decision model.
 * @example Decide an equipment loan
 * ```ts
 * import type { DecisionModelRecipe } from '@orkestrel/learn'
 * import { createDecisionModel } from '@orkestrel/learn'
 * import { numberShape, objectShape, optionalShape } from '@orkestrel/contract'
 * import { createQualificationDefinition, createRuling } from '@orkestrel/qualifier'
 * import { buildLineDefinition, buildRatingDefinition } from '@orkestrel/rater'
 * import {
 * 	createAtom,
 * 	createFactorGroup,
 * 	createFieldFactor,
 * 	createLogicalDefinition,
 * 	createQuantitativeDefinition,
 * 	createRule,
 * } from '@orkestrel/reason'
 *
 * export function createLoanRecipe(): DecisionModelRecipe {
 * 	const shape = objectShape({
 * 		amount: numberShape({ min: 1 }),
 * 		income: numberShape({ min: 0 }),
 * 		years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
 * 		collateral: optionalShape(numberShape({ min: 0 })),
 * 	})
 * 	const gates = createLogicalDefinition('gates', 'Eligibility', [
 * 		createRule('young', [createAtom('years', 'below', 2)], createAtom('blocked', 'equals', true)),
 * 		createRule(
 * 			'review',
 * 			[createAtom('income', 'below', 10000)],
 * 			createAtom('reviewed', 'equals', true),
 * 		),
 * 		createRule(
 * 			'thin',
 * 			[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
 * 			createAtom('unsecured', 'equals', true),
 * 		),
 * 	])
 * 	const qualification = createQualificationDefinition('eligibility', 'Loan eligibility', [gates], {
 * 		rulings: [
 * 			createRuling('history', 'gates', 'young', 'restriction', {
 * 				message: 'Two years in business are required.',
 * 			}),
 * 			createRuling('review', 'gates', 'review', 'referral', {
 * 				message: 'Low income needs review.',
 * 			}),
 * 			createRuling('security', 'gates', 'thin', 'restriction', {
 * 				message: 'A large loan needs collateral.',
 * 			}),
 * 		],
 * 	})
 * 	const rating = buildRatingDefinition('rating', 'Loan amount', [
 * 		buildLineDefinition(
 * 			'amount',
 * 			'Amount',
 * 			createQuantitativeDefinition('amount', 'Amount', [
 * 				createFactorGroup('amount', 'sum', [createFieldFactor('amount', 'amount')]),
 * 			]),
 * 		),
 * 	])
 * 	const authority = createLogicalDefinition('authority', 'Loan authority', [
 * 		createRule(
 * 			'cap',
 * 			[
 * 				createAtom(['outcome', 'rated'], 'equals', true),
 * 				createAtom(['outcome', 'total'], 'above', 2000000),
 * 			],
 * 			createAtom('capped', 'equals', true),
 * 		),
 * 	])
 * 	return {
 * 		id: 'loan',
 * 		name: 'Equipment loan',
 * 		words: ['loan'],
 * 		shape,
 * 		qualification,
 * 		rating,
 * 		authority,
 * 	}
 * }
 *
 * const model = createDecisionModel({ recipes: [createLoanRecipe()] })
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
