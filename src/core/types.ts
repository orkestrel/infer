import type { JSONRecord, JSONSchema, JSONValue, ObjectShape } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type { Ambiguity, Entity, InterpretErrorCode, NumberRefusals } from '@orkestrel/interpret'
import type { Decision } from '@orkestrel/program'
import type { QualificationDefinition } from '@orkestrel/qualifier'
import type { RatingDefinition } from '@orkestrel/rater'
import type { Expression, LogicalDefinition } from '@orkestrel/reason'
import type { DECISION_MODEL_READER_CHECKS, DECISION_MODEL_STATUSES } from './constants.js'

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
 * const input: DecisionModelRecipeInput = { id: 'loan', name: 'Loan', words: ['loan'], shape, rules, total: 'amount', limit: 'none' }
 */
export interface DecisionModelRecipeInput {
	readonly id: string
	readonly name: string
	readonly words: readonly string[]
	readonly aliases?: Readonly<Record<string, readonly string[]>>
	readonly shape: ObjectShape
	readonly rules: readonly DecisionModelRule[]
	readonly total: string
	readonly limit: number | 'none'
}

/**
 * Configures the decisions available to one model.
 * @example
 * const options: DecisionModelOptions = { recipes: [recipe] }
 */
export interface DecisionModelOptions {
	readonly recipes: readonly DecisionModelRecipe[]
	readonly reader?: DecisionModelReaderFunction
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
	readonly normalized?: string
	readonly fault?: DecisionModelFault
	readonly reader?: DecisionModelReaderResult
	readonly questions: readonly Ambiguity[]
	readonly reasons: readonly string[]
	readonly decision?: Decision
	readonly result?: JSONValue
}

/**
 * Defines message decisions and validated continuations with optional host proposals.
 * @example
 * const model: DecisionModelInterface = createDecisionModel({ recipes: [recipe] })
 * await model.decide('loan: amount 50000, income 120000, years 3')
 * model.destroy()
 */
export interface DecisionModelInterface {
	readonly emitter: EmitterInterface<DecisionModelEventMap>
	/** Resolves a message to a decision, questions, or refusal reasons. */
	decide(
		message: unknown,
		selection?: DecisionModelSelection,
		options?: DecisionModelCallOptions,
	): Promise<DecisionModelResult>
	/** Rebuilds an asked result using validated answers and the original message. */
	answer(
		held: unknown,
		answers: unknown,
		options?: DecisionModelCallOptions,
	): Promise<DecisionModelResult>
	/** Releases program and observer resources. */
	destroy(): void
}

/**
 * Names the decision, clarification, or refusal outcome.
 * @example
 * const status: DecisionModelStatus = 'asked'
 */
export type DecisionModelStatus = (typeof DECISION_MODEL_STATUSES)[number]

/**
 * Supplies a shape-derived request to a host's proposal reader.
 * @example Reader request
 * ```ts
 * import type { DecisionModelReaderRequest } from '@orkestrel/learn'
 *
 * const request: DecisionModelReaderRequest = {
 * 	system: 'Copy stated values.',
 * 	user: 'amount 50',
 * 	schema: {},
 * }
 * ```
 */
export interface DecisionModelReaderRequest {
	readonly system: string
	readonly user: string
	readonly schema: JSONSchema
	readonly signal?: AbortSignal
}

/**
 * Lets a host propose JSON text without deciding the request.
 * @example Host reader
 * ```ts
 * import type { DecisionModelReaderFunction } from '@orkestrel/learn'
 *
 * const reader: DecisionModelReaderFunction = async () => '{"amount":25}'
 * ```
 */
export type DecisionModelReaderFunction = (request: DecisionModelReaderRequest) => Promise<string>

/**
 * Supplies caller-owned cancellation for one model operation.
 * @example Cancel a call
 * ```ts
 * import type { DecisionModelCallOptions } from '@orkestrel/learn'
 *
 * const controller = new AbortController()
 * const options: DecisionModelCallOptions = { signal: controller.signal }
 * ```
 */
export interface DecisionModelCallOptions {
	readonly signal?: AbortSignal
}

/**
 * Carries a coded refusal beside the model's reasons.
 * @example Read a text refusal
 * ```ts
 * import type { DecisionModelFault } from '@orkestrel/learn'
 *
 * const fault: DecisionModelFault = { code: 'TEXT_LIMIT' }
 * ```
 */
export interface DecisionModelFault {
	readonly code: Extract<InterpretErrorCode, 'TEXT_LIMIT' | 'NO_RECIPE'> | 'SIGNAL'
}

/**
 * Names the exact checks that can refuse a reader's field proposal.
 * @example Name a failed check
 * ```ts
 * import type { DecisionModelReaderCheck } from '@orkestrel/learn'
 *
 * const check: DecisionModelReaderCheck = 'appears'
 * ```
 */
export type DecisionModelReaderCheck = (typeof DECISION_MODEL_READER_CHECKS)[number]

/**
 * Records a declared field's failed checks, with an empty list when none failed.
 * @example Read field evidence
 * ```ts
 * import type { DecisionModelReaderField } from '@orkestrel/learn'
 *
 * const field: DecisionModelReaderField = { field: 'amount', failures: ['appears'] }
 * ```
 */
export interface DecisionModelReaderField {
	readonly field: string
	readonly failures: readonly DecisionModelReaderCheck[]
}

/**
 * Records a reader's checked fields or a preview of its failure on every outcome.
 * @example Read a failure
 * ```ts
 * import type { DecisionModelReaderResult } from '@orkestrel/learn'
 *
 * const reader: DecisionModelReaderResult = { status: 'failed', reason: 'Unavailable', fields: [] }
 * ```
 */
export type DecisionModelReaderResult =
	| { readonly status: 'read'; readonly fields: readonly DecisionModelReaderField[] }
	| {
			readonly status: 'failed'
			readonly reason: string
			readonly fields: readonly DecisionModelReaderField[]
	  }

/**
 * Holds an owned proposal after the host reply crosses its contract.
 * @example Read an admitted proposal
 * ```ts
 * import type { DecisionModelProposalResult } from '@orkestrel/learn'
 *
 * const proposal: DecisionModelProposalResult = { status: 'read', value: { amount: 25 } }
 * ```
 */
export type DecisionModelProposalResult =
	| { readonly status: 'read'; readonly value: JSONRecord }
	| { readonly status: 'failed'; readonly reason: string }

/**
 * Carries a message a host keeps, with the recipe a person confirmed and the field values known for it.
 * @example
 * const record: DecisionModelRecord = { message: 'a table for 5', recipe: 'booking', fields: { party: 5 } }
 */
export interface DecisionModelRecord {
	readonly message: string
	readonly recipe?: string
	readonly fields?: JSONRecord
}

/**
 * Counts the records naming a word for a recipe and the records naming it that aren't the recipe's.
 * @example
 * const word: DecisionModelVocabularyWord = { text: 'table', support: 2, contradiction: 0 }
 */
export interface DecisionModelVocabularyWord {
	readonly text: string
	readonly support: number
	readonly contradiction: number
}

/**
 * Counts a candidate's occurrences beside a number, apart from the same occurrences on other recipes' records.
 * @example
 * const alias: DecisionModelVocabularyAlias = { text: 'table for', support: 2, contradiction: 0, elsewhere: 1 }
 */
export interface DecisionModelVocabularyAlias extends DecisionModelVocabularyWord {
	readonly elsewhere: number
}

/**
 * Lists one recipe's candidate words and field aliases with the counts of evidence for and against each.
 * @example
 * const vocabulary: DecisionModelVocabulary = { recipe: 'booking', own: 2, others: 1, words: [], aliases: {} }
 */
export interface DecisionModelVocabulary {
	readonly recipe: string
	readonly own: number
	readonly others: number
	readonly words: readonly DecisionModelVocabularyWord[]
	readonly aliases: Readonly<Record<string, readonly DecisionModelVocabularyAlias[]>>
}

/**
 * Pairs a plain word or two beside a stated number with the value the number reads as.
 * @example
 * const neighbor: DecisionModelNeighbor = { text: 'table for', value: 5 }
 */
export interface DecisionModelNeighbor {
	readonly text: string
	readonly value: number
}
