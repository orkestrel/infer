import type { CostCase, CostPair } from '@app/core'
import type { NumberRefusals } from '@orkestrel/interpret'
import type {
	DecisionModelRecipe,
	DecisionModelResult,
	Regression,
	RegressionGradient,
	RegressionOptions,
	RegressionSample,
} from '@src/core'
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
import { collect } from '@orkestrel/test'
import { createDecisionModel, RegressionError, RegressionTrainer, Regressor } from '@src/core'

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
	const model = createDecisionModel({ recipes: [createLoanRecipe()] })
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

/** Carries a declared workload and its paired costs before they become a row. */
export interface CostDecisionCase {
	readonly workload: CostCase
	readonly pairs: readonly CostPair[]
}

/** Supplies artificial paired costs for helper proofs, not hardware performance evidence. */
export const COST_DECISION_CASES: readonly CostDecisionCase[] = Object.freeze(
	[8, 32, 64, 128, 256].map((count): CostDecisionCase =>
		Object.freeze({
			workload: Object.freeze({
				id: `case-${count}`,
				family: `size-${count}`,
				split: count === 64 || count === 256 ? 'test' : 'train',
				count,
				factors: 4,
			}),
			pairs: Object.freeze<CostPair[]>([
				{ inline: count * 4, worker: 200 + count, order: ['inline', 'worker'] },
			]),
		}),
	),
)

/** Supplies a line with an independently known output. */
export const REGRESSION_LINEAR_ARTIFACT: Regression = Object.freeze({
	version: 1,
	features: Object.freeze([
		{ mean: 0, deviation: 1 },
		{ mean: 0, deviation: 1 },
	]),
	target: Object.freeze({ mean: 0, deviation: 1 }),
	hidden: Object.freeze([]),
	output: Object.freeze({ weights: Object.freeze([2, -1]), bias: 3 }),
})

/** Supplies nonzero parameters for independent finite differences. */
export const REGRESSION_GRADIENT_ARTIFACT: Regression = Object.freeze({
	version: 1,
	features: Object.freeze([
		{ mean: -0.2, deviation: 1.3 },
		{ mean: 0.7, deviation: 0.6 },
	]),
	target: Object.freeze({ mean: 2, deviation: 1.7 }),
	hidden: Object.freeze([
		Object.freeze({ weights: Object.freeze([0.2, -0.3]), bias: 0.1 }),
		Object.freeze({ weights: Object.freeze([0.5, 0.4]), bias: -0.2 }),
	]),
	output: Object.freeze({ weights: Object.freeze([0.7, -0.6]), bias: 0.3 }),
})

/** Supplies observations with differing feature and target scales. */
export const REGRESSION_GRADIENT_SAMPLES: readonly RegressionSample[] = Object.freeze([
	Object.freeze({ input: Object.freeze([0.1, 0.2]), output: 0.7 }),
	Object.freeze({ input: Object.freeze([-0.5, 1.4]), output: -0.3 }),
	Object.freeze({ input: Object.freeze([1.3, -0.2]), output: 1.1 }),
])

/** Supplies an identity line whose first full-batch update is exact. */
export const REGRESSION_IDENTITY_SAMPLES: readonly RegressionSample[] = Object.freeze([
	Object.freeze({ input: Object.freeze([-1]), output: -1 }),
	Object.freeze({ input: Object.freeze([1]), output: 1 }),
])

/** Supplies a bounded nonlinear function with independent intermediate queries. */
export const REGRESSION_NONLINEAR_SAMPLES: readonly RegressionSample[] = Object.freeze(
	Array.from({ length: 9 }, (_value, index) => (index - 4) / 2).map((input) =>
		Object.freeze({
			input: Object.freeze([input]),
			output: 2 * Math.tanh(1.4 * input - 0.3) + 0.5,
		}),
	),
)

/** Creates a five-feature artifact that predicts one constant target for every workload. */
export function createCostArtifact(target: number): Regression {
	return {
		version: 1,
		features: Array.from({ length: 5 }, () => ({ mean: 0, deviation: 1 })),
		target: { mean: target, deviation: 1 },
		hidden: [],
		output: { weights: [0, 0, 0, 0, 0], bias: 0 },
	}
}

/** Creates a one-epoch linear fit whose first full-batch update is exact. */
export function createRegressionOptions(
	overrides: Partial<RegressionOptions> = {},
): RegressionOptions {
	return { hidden: 0, epochs: 1, rate: 1, decay: 0, ...overrides }
}

/** Resolves at once, as a supplied yield that a test can compare by identity. */
export function yieldAtOnce(): Promise<void> {
	return Promise.resolve()
}

/** Fits to completion and returns a predictor over the final artifact. */
export async function fitRegressor(
	samples: readonly RegressionSample[],
	options?: RegressionOptions,
): Promise<Regressor> {
	const final = (await collect(new RegressionTrainer(options).fit(samples))).at(-1)
	if (final === undefined) throw new Error('Expected fitting progress.')
	return new Regressor(final.artifact)
}

/** Flattens every trainable coefficient for an independent derivative comparison. */
export function flattenRegressionParameters(artifact: RegressionGradient): readonly number[] {
	return [
		...artifact.hidden.flatMap((unit) => [...unit.weights, unit.bias]),
		...artifact.output.weights,
		artifact.output.bias,
	]
}

/** Shifts one coefficient without using the training update implementation. */
export function shiftRegressionParameter(
	artifact: Regression,
	index: number,
	delta: number,
): Regression {
	const width = artifact.features.length + 1
	const start = width * artifact.hidden.length
	if (!Number.isInteger(index) || index < 0 || index > start + artifact.output.weights.length) {
		throw new Error('Expected an existing coefficient index.')
	}
	return {
		...artifact,
		hidden: artifact.hidden.map((unit, row) => ({
			weights: unit.weights.map(
				(weight, column) => weight + (index === row * width + column ? delta : 0),
			),
			bias: unit.bias + (index === row * width + unit.weights.length ? delta : 0),
		})),
		output: {
			weights: artifact.output.weights.map(
				(weight, column) => weight + (index === start + column ? delta : 0),
			),
			bias: artifact.output.bias + (index === start + artifact.output.weights.length ? delta : 0),
		},
	}
}

/** Creates a cyclic value outside the artifact contract. */
export function createRegressionCycle(): unknown {
	const cycle: unknown[] = []
	cycle.push(cycle)
	return cycle
}

/** Creates an inaccessible value for a guard's totality proof. */
export function createRegressionRevoked(): unknown {
	const pair = Proxy.revocable({}, {})
	pair.revoke()
	return pair.proxy
}

/** Extends the real error to exercise the subclass recognition contract. */
export class RegressionDerivedError extends RegressionError {}
