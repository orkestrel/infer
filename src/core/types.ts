import type { JSONRecord, JSONValue, ObjectShape } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type { Ambiguity, Entity, NumberRefusals } from '@orkestrel/interpret'
import type { Decision } from '@orkestrel/program'
import type { QualificationDefinition } from '@orkestrel/qualifier'
import type { RatingDefinition } from '@orkestrel/rater'
import type { Expression, LogicalDefinition } from '@orkestrel/reason'
import type { DECISION_MODEL_STATUSES } from './constants.js'

/**
 * Declares a decision's vocabulary, subject, rules, rating, and authority.
 * @example
 * const recipe: DecisionModelRecipe = { id: 'loan', name: 'Equipment loan', words: ['loan'], shape, qualification, rating, authority }
 */
export interface DecisionModelRecipe {
	readonly id: string
	readonly name: string
	readonly words: readonly string[]
	readonly aliases?: Readonly<Record<string, readonly string[]>>
	readonly shape: ObjectShape
	readonly qualification: QualificationDefinition
	readonly rating: RatingDefinition
	readonly authority: LogicalDefinition
}

/**
 * Declares a restriction or referral with its premises and authored message.
 * @example
 * const rule: DecisionModelRule = createRestriction('history', [createAtom('years', 'below', 2)], 'Two years are required.')
 */
export interface DecisionModelRule {
	readonly id: string
	readonly premises: readonly Expression[]
	readonly effect: 'restriction' | 'referral'
	readonly message: string
}

/**
 * Declares a decision with one rated field and an explicit authority limit.
 * @example
 * const input: DecisionModelRecipeInput = { id: 'loan', name: 'Loan', words: ['loan'], shape, rules, total: 'amount', limit: null }
 */
export interface DecisionModelRecipeInput {
	readonly id: string
	readonly name: string
	readonly words: readonly string[]
	readonly aliases?: Readonly<Record<string, readonly string[]>>
	readonly shape: ObjectShape
	readonly rules: readonly DecisionModelRule[]
	readonly total: string
	readonly limit: number | null
}

/**
 * Configures the decisions available to one model.
 * @example
 * const options: DecisionModelOptions = { recipes: [recipe] }
 */
export interface DecisionModelOptions {
	readonly recipes: readonly DecisionModelRecipe[]
	readonly on?: EmitterHooks<DecisionModelEventMap>
	readonly error?: EmitterErrorHandler
}

/**
 * Names the completed model operations observers can receive.
 * @example
 * const event: keyof DecisionModelEventMap = 'decide'
 */
export type DecisionModelEventMap = {
	readonly decide: readonly [result: DecisionModelResult]
	readonly answer: readonly [result: DecisionModelResult]
}

/**
 * Selects a recipe explicitly, with `none` declining every recipe.
 * @example
 * const selection: DecisionModelSelection = { recipe: 'none' }
 */
export interface DecisionModelSelection {
	readonly recipe: string
}

/**
 * Carries a decision, questions, or reasons no decision could be made.
 * @example
 * const result: DecisionModelResult = await model.decide('loan: amount 50000, income 120000')
 * result.status // 'asked'
 */
export interface DecisionModelResult {
	readonly status: DecisionModelStatus
	readonly message: string
	readonly recipe?: string
	readonly answers: JSONRecord
	readonly basis: readonly Entity[]
	readonly refusals?: NumberRefusals
	readonly questions: readonly Ambiguity[]
	readonly reasons: readonly string[]
	readonly decision?: Decision
	readonly result?: JSONValue
}

/**
 * Defines message decisions and validated continuations without a reader.
 * @example
 * const model: DecisionModelInterface = createDecisionModel({ recipes: [recipe] })
 * await model.decide('loan: amount 50000, income 120000, years 3')
 * model.destroy()
 */
export interface DecisionModelInterface {
	readonly emitter: EmitterInterface<DecisionModelEventMap>
	/** Resolves a message to a decision, questions, or refusal reasons. */
	decide(message: unknown, selection?: DecisionModelSelection): Promise<DecisionModelResult>
	/** Rebuilds an asked result using validated answers and the original message. */
	answer(held: unknown, answers: unknown): Promise<DecisionModelResult>
	/** Releases program and observer resources. */
	destroy(): void
}

/**
 * Names the decision, clarification, or refusal outcome.
 * @example
 * const status: DecisionModelStatus = 'asked'
 */
export type DecisionModelStatus = (typeof DECISION_MODEL_STATUSES)[number]
