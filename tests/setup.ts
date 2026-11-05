import type { NumberRefusals } from '@orkestrel/interpret'
import type { DecisionModelRecipe, DecisionModelRecipeInput, DecisionModelResult } from '@src/core'
import { numberShape, objectShape, optionalShape } from '@orkestrel/contract'
import { createQualificationDefinition, createRuling } from '@orkestrel/qualifier'
import { buildLineDefinition, buildRatingDefinition } from '@orkestrel/rater'
import {
	createAtom,
	createFactorGroup,
	createFieldFactor,
	createLogicalDefinition,
	createQuantitativeDefinition,
	createRule,
	createStaticFactor,
} from '@orkestrel/reason'
import { createDecisionModel, createRecipe, createRestriction, createReferral } from '@src/core'

/** Holds complete no-reader results captured from 23273c9 before the reader change. */
export const DECISION_MODEL_BASELINE_CASES: ReadonlyArray<readonly [string, string]> = [
	[
		'loan: amount 25',
		'{"status":"decided","message":"loan: amount 25","recipe":"loan","answers":{},"basis":[{"name":"amount","value":25,"provenance":{"category":"extracted","detail":"keyword"},"confidence":1}],"questions":[],"reasons":["The declared rules and authority approve this request."],"decision":"approved","result":{"id":"loan","name":"Loan","eligibility":"eligible","status":"eligible","decision":"approved","qualification":{"id":"eligibility","name":"Loan","eligibility":"eligible","scopes":{},"findings":[{"id":"minimum","pass":"gates","rule":"minimum","effect":"restriction","state":"unmet","message":"At least ten is required.","premises":[{"field":"amount","comparison":"below","expected":10,"actual":25,"state":"unmet"}]}],"derivations":[],"success":true,"trace":["gates: Forward chaining converged at iteration 1"],"errors":[],"faults":[],"repairs":[],"defaulted":[]},"rating":{"lines":[{"id":"amount","name":"amount","amount":25,"worksheet":{"id":"amount","name":"amount","aggregation":"sum","value":25,"groups":[{"id":"amount","name":"amount","applied":true,"value":25,"factors":[{"id":"amount","name":"amount","applied":true,"value":25,"evidence":[]}]}],"steps":[{"stage":"factor","id":"amount","name":"amount","value":25,"expression":"amount = 25"},{"stage":"group","id":"amount","name":"amount","value":25,"expression":"amount = 25"},{"stage":"total","id":"amount","name":"amount","value":25,"expression":"sum = 25"}],"trace":["Factor \\"amount\\": raw=25, value=25","Group \\"amount\\": 1/1 factors applied, value=25","Aggregated 1 groups with \\"sum\\": base=0, raw=25"],"errors":[],"success":true,"faults":[],"repairs":[],"defaulted":[]}}],"total":25,"success":true,"errors":[],"faults":[],"repairs":[],"defaulted":[]},"determinations":[],"success":true,"trace":["gates: Forward chaining converged at iteration 1","Factor \\"amount\\": raw=25, value=25","Group \\"amount\\": 1/1 factors applied, value=25","Aggregated 1 groups with \\"sum\\": base=0, raw=25","Forward chaining converged at iteration 1"],"errors":[],"faults":[],"repairs":[],"defaulted":[]}}',
	],
	[
		'loan: amount 5',
		'{"status":"decided","message":"loan: amount 5","recipe":"loan","answers":{},"basis":[{"name":"amount","value":5,"provenance":{"category":"extracted","detail":"keyword"},"confidence":1}],"questions":[],"reasons":["At least ten is required."],"decision":"denied","result":{"id":"loan","name":"Loan","eligibility":"ineligible","status":"ineligible","decision":"denied","qualification":{"id":"eligibility","name":"Loan","eligibility":"ineligible","scopes":{},"findings":[{"id":"minimum","pass":"gates","rule":"minimum","effect":"restriction","state":"met","message":"At least ten is required.","premises":[{"field":"amount","comparison":"below","expected":10,"actual":5,"state":"met"}]}],"derivations":[],"success":true,"trace":["gates: Rule \\"minimum\\" derived: @learn:rule:minimum=true (iteration 1)","gates: Forward chaining converged at iteration 2"],"errors":[],"faults":[],"repairs":[],"defaulted":[]},"determinations":[],"success":true,"trace":["gates: Rule \\"minimum\\" derived: @learn:rule:minimum=true (iteration 1)","gates: Forward chaining converged at iteration 2","Forward chaining converged at iteration 1"],"errors":[],"faults":[],"repairs":[],"defaulted":[]}}',
	],
	[
		'loan: amount 101',
		'{"status":"undecided","message":"loan: amount 101","answers":{},"basis":[{"name":"amount","value":101,"provenance":{"category":"extracted","detail":"keyword"},"confidence":1}],"questions":[],"reasons":["The amount is above the limit of 100."],"recipe":"loan","result":{"id":"loan","name":"Loan","eligibility":"eligible","status":"eligible","qualification":{"id":"eligibility","name":"Loan","eligibility":"eligible","scopes":{},"findings":[{"id":"minimum","pass":"gates","rule":"minimum","effect":"restriction","state":"unmet","message":"At least ten is required.","premises":[{"field":"amount","comparison":"below","expected":10,"actual":101,"state":"unmet"}]}],"derivations":[],"success":true,"trace":["gates: Forward chaining converged at iteration 1"],"errors":[],"faults":[],"repairs":[],"defaulted":[]},"rating":{"lines":[{"id":"amount","name":"amount","amount":101,"worksheet":{"id":"amount","name":"amount","aggregation":"sum","value":101,"groups":[{"id":"amount","name":"amount","applied":true,"value":101,"factors":[{"id":"amount","name":"amount","applied":true,"value":101,"evidence":[]}]}],"steps":[{"stage":"factor","id":"amount","name":"amount","value":101,"expression":"amount = 101"},{"stage":"group","id":"amount","name":"amount","value":101,"expression":"amount = 101"},{"stage":"total","id":"amount","name":"amount","value":101,"expression":"sum = 101"}],"trace":["Factor \\"amount\\": raw=101, value=101","Group \\"amount\\": 1/1 factors applied, value=101","Aggregated 1 groups with \\"sum\\": base=0, raw=101"],"errors":[],"success":true,"faults":[],"repairs":[],"defaulted":[]}}],"total":101,"success":true,"errors":[],"faults":[],"repairs":[],"defaulted":[]},"determinations":[{"id":"cap","effect":"limit","state":"met","message":"The amount is above the limit of 100.","premises":[{"field":["outcome","rated"],"comparison":"equals","expected":true,"actual":true,"state":"met"},{"field":["outcome","total"],"comparison":"above","expected":100,"actual":101,"state":"met"}]}],"success":true,"trace":["gates: Forward chaining converged at iteration 1","Factor \\"amount\\": raw=101, value=101","Group \\"amount\\": 1/1 factors applied, value=101","Aggregated 1 groups with \\"sum\\": base=0, raw=101","Rule \\"cap\\" derived: capped=true (iteration 1)","Forward chaining converged at iteration 2"],"errors":[],"faults":[],"repairs":[],"defaulted":[]}}',
	],
	[
		'loan',
		'{"status":"asked","message":"loan","recipe":"loan","answers":{},"basis":[],"questions":[{"field":"amount","question":"What is your amount?","candidates":[],"required":true,"fault":{"reason":"missing","path":["amount"],"expected":"number"}}],"reasons":["What is your amount?"]}',
	],
	[
		'another request',
		'{"status":"asked","message":"another request","answers":{},"basis":[],"reasons":["Choose a declared recipe, or none."],"questions":[{"field":"recipe","question":"Which request applies? loan: Loan; none: None of these","candidates":["loan","none"],"required":true}]}',
	],
]

/** Supplies the authoring comparison's decisions, questions, reader refusals, and selection paths. */
export const DECISION_MODEL_AUTHORING_MESSAGES: readonly string[] = Object.freeze([
	'loan: amount 50000, income 120000, years 3',
	'loan: amount 50000, income 120000, years 1',
	'loan: amount 50000, income 5000, years 3',
	'loan: amount 500000, income 120000, years 3, collateral 100',
	'loan: amount 5000000, income 120000, years 3, collateral 50000',
	'loan: amount 2000000, income 120000, years 3, collateral 50000',
	'loan: amount 2000001, income 120000, years 3, collateral 50000',
	'loan: amount 5000000, income 120000, years 1, collateral 50000',
	'loan: amount 5000000, income 5000, years 3, collateral 50000',
	'loan: amount 50000, income 120000',
	'loan: amount 500000, income 120000, years 5',
	'loan: amount 500000, income 120000, years 1',
	'loan: amount 440, income 120000',
	'loan: amount 50000',
	'loan: amount 3,000,000, income 120000, years 3, collateral 50000',
	'7; '.repeat(40),
	'amount 50000, income 120000, years 3',
	'another request',
])

/** Supplies the compact loan declaration beside its independent family-built comparison. */
export function createAuthoredLoanInput(): DecisionModelRecipeInput {
	return {
		id: 'loan',
		name: 'Equipment loan',
		words: ['loan'],
		shape: objectShape({
			amount: numberShape({ min: 1 }),
			income: numberShape({ min: 0 }),
			years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
			collateral: optionalShape(numberShape({ min: 0 })),
		}),
		rules: [
			createRestriction(
				'history',
				[createAtom('years', 'below', 2)],
				'Two years in business are required.',
			),
			createReferral('review', [createAtom('income', 'below', 10000)], 'Low income needs review.'),
			createRestriction(
				'security',
				[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
				'A large loan needs collateral.',
			),
		],
		total: 'amount',
		limit: 2000000,
	}
}

/** Supplies exact refusal evidence for the model's unchanged numeric reads. */
export const DECISION_MODEL_REFUSAL_CASES: ReadonlyArray<readonly [string, NumberRefusals]> = [
	[
		'years 3 months',
		{
			items: [
				{
					text: '"3"',
					start: 6,
					end: 7,
					reason: 'following-word',
					word: '"months"',
					field: 'years',
				},
			],
			omitted: 0,
		},
	],
	[
		'amount 3 000 000',
		{
			items: [
				{
					text: '"3 000 000"',
					start: 7,
					end: 16,
					reason: 'unreadable',
					unreadable: 'grouping',
					field: 'amount',
				},
			],
			omitted: 0,
		},
	],
	[
		'loan: amount 50000 income 120000 years',
		{
			items: [
				{ text: '"50000"', start: 13, end: 18, reason: 'anchor-tie', field: 'income' },
				{ text: '"120000"', start: 26, end: 32, reason: 'anchor-tie', field: 'income' },
			],
			omitted: 0,
		},
	],
	[
		'value 25, sorry, 30',
		{
			items: [
				{ text: '"25"', start: 6, end: 8, reason: 'correction', field: 'amount' },
				{ text: '"30"', start: 17, end: 19, reason: 'unanchored' },
			],
			omitted: 0,
		},
	],
]

/** Supplies the ambiguous messages whose requested answers must close. */
export const DECISION_MODEL_AMBIGUOUS_MESSAGES: readonly string[] = Object.freeze([
	'loan: amount 50000, income 120000, years 3; 99',
	'loan: amount 50000, income 120000, years 3, sorry, 4',
	'loan: amount 50000, income 120000, years 3 or 4',
	'loan: amount 50000, income 120000, years 3, years 1',
	'loan: amount 50000, income 120000, years 3; 7',
])

/** Supplies malformed vocabulary and missing decision components for constructor proofs. */
export const DECISION_MODEL_INVALID_RECIPES: ReadonlyArray<
	readonly [string, Readonly<Record<string, unknown>>]
> = Object.freeze([
	['undeclared alias field', { aliases: { yeers: ['term'] } }],
	['empty alias', { aliases: { years: [''] } }],
	['blank alias', { aliases: { years: ['   '] } }],
	['punctuation alias', { aliases: { years: ['--'] } }],
	['shared alias', { aliases: { amount: ['value'], income: ['value'] } }],
	['implicit field alias collision', { aliases: { amount: ['income'] } }],
	['string alias list', { aliases: { years: 'term' } }],
	['multi-word recipe word', { words: ['equipment loan'] }],
	['empty recipe word', { words: [''] }],
	['blank recipe word', { words: ['  '] }],
	['punctuation recipe word', { words: ['!!!'] }],
	['empty recipe words', { words: [] }],
	['string recipe words', { words: 'loan' }],
	['absent recipe words', { words: undefined }],
	['numeric recipe word', { words: [5] }],
	['absent rating', { rating: undefined }],
	['empty rating', { rating: { id: 'rating', name: 'Rating', lines: [] } }],
	['absent authority', { authority: undefined }],
])

/** Creates an equipment loan with declared eligibility rules and an authority limit. */
export function createLoanRecipe(): DecisionModelRecipe {
	const shape = objectShape({
		amount: numberShape({ min: 1 }),
		income: numberShape({ min: 0 }),
		years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
		collateral: optionalShape(numberShape({ min: 0 })),
	})
	const gates = createLogicalDefinition('gates', 'Eligibility', [
		createRule('young', [createAtom('years', 'below', 2)], createAtom('blocked', 'equals', true)),
		createRule(
			'review',
			[createAtom('income', 'below', 10000)],
			createAtom('reviewed', 'equals', true),
		),
		createRule(
			'thin',
			[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
			createAtom('unsecured', 'equals', true),
		),
	])
	const qualification = createQualificationDefinition('eligibility', 'Loan eligibility', [gates], {
		rulings: [
			createRuling('history', 'gates', 'young', 'restriction', {
				message: 'Two years in business are required.',
			}),
			createRuling('review', 'gates', 'review', 'referral', {
				message: 'Low income needs review.',
			}),
			createRuling('security', 'gates', 'thin', 'restriction', {
				message: 'A large loan needs collateral.',
			}),
		],
	})
	const rating = buildRatingDefinition('rating', 'Loan amount', [
		buildLineDefinition(
			'amount',
			'Amount',
			createQuantitativeDefinition('amount', 'Amount', [
				createFactorGroup('amount', 'sum', [createFieldFactor('amount', 'amount')]),
			]),
		),
	])
	const authority = createLogicalDefinition('authority', 'Loan authority', [
		createRule(
			'cap',
			[
				createAtom(['outcome', 'rated'], 'equals', true),
				createAtom(['outcome', 'total'], 'above', 2000000),
			],
			createAtom('capped', 'equals', true),
			{ description: 'The amount is above the limit of 2000000.' },
		),
	])
	return {
		id: 'loan',
		name: 'Equipment loan',
		words: ['loan'],
		shape,
		qualification,
		rating,
		authority,
	}
}

/** Runs approval, a question, a validated answer, and a refusal without a reader. */
export async function executeLoanExample(): Promise<readonly DecisionModelResult[]> {
	const model = createDecisionModel({ recipes: [createRecipe(createAuthoredLoanInput())] })
	try {
		const decided = await model.decide('loan: amount 50000, income 120000, years 3')
		const asked = await model.decide('loan: amount 50000, income 120000')
		const answered = await model.answer(asked, { years: 3 })
		const undecided = await model.decide('a different request', { recipe: 'none' })
		return [decided, asked, answered, undecided]
	} finally {
		model.destroy()
	}
}

/** Creates a valid recipe whose rated arithmetic overflows at execution. */
export function createFailedLoanRecipe(): DecisionModelRecipe {
	return {
		...createLoanRecipe(),
		rating: buildRatingDefinition('overflow', 'Overflow', [
			buildLineDefinition(
				'overflow',
				'Overflow',
				createQuantitativeDefinition('overflow', 'Overflow', [
					createFactorGroup('product', 'product', [
						createFieldFactor('amount', 'amount'),
						createStaticFactor('scale', 1e308),
					]),
				]),
			),
		]),
	}
}
