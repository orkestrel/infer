/**
 * Identifies model errors across installed copies and module formats.
 * @example
 * Symbol.keyFor(DECISION_MODEL_ERROR_BRAND) // '@orkestrel/learn.DecisionModelError'
 */
export const DECISION_MODEL_ERROR_BRAND = Symbol.for('@orkestrel/learn.DecisionModelError')

/**
 * Lists the outcomes a decision model can return.
 * @example
 * DECISION_MODEL_STATUSES.includes('asked') // true
 */
export const DECISION_MODEL_STATUSES = Object.freeze(['decided', 'asked', 'undecided'] as const)

/**
 * Names the reserved prefix for compiled rule conclusions.
 * @example
 * DECISION_MODEL_CONCLUSION_PREFIX + 'history' // '@learn:rule:history'
 */
export const DECISION_MODEL_CONCLUSION_PREFIX = '@learn:rule:'
/**
 * Copies the design's example-free field proposal instruction.
 * @example Read the fill instruction
 * ```ts
 * import { DECISION_MODEL_READER_PROMPT } from '@orkestrel/learn'
 *
 * DECISION_MODEL_READER_PROMPT.startsWith('You fill') // true
 * ```
 */
export const DECISION_MODEL_READER_PROMPT =
	'You fill a JSON object from one message. For each field, copy the number the message states for that field, or give null when the message does not state one. If the message changes a value, give the current value. Do not scale, convert, calculate, or estimate a number, and do not use one number for two fields.'

/**
 * Selects only a named request, as a proposal requiring recipe agreement.
 * @example Read the choice instruction
 * ```ts
 * import { DECISION_MODEL_CHOICE_PROMPT } from '@orkestrel/learn'
 *
 * DECISION_MODEL_CHOICE_PROMPT.startsWith('You choose') // true
 * ```
 */
export const DECISION_MODEL_CHOICE_PROMPT =
	'You choose which request a message is about, from a closed list. Give the id of the one request the message asks for. Give none when the message asks for none of them, or when you cannot tell.'

/**
 * Lists the exact checks that can refuse a proposed field.
 * @example Name an exact check
 * ```ts
 * import { DECISION_MODEL_READER_CHECKS } from '@orkestrel/learn'
 *
 * DECISION_MODEL_READER_CHECKS.includes('appears') // true
 * ```
 */
export const DECISION_MODEL_READER_CHECKS = Object.freeze([
	'appears',
	'support',
	'unshared',
	'typed',
	'superseded',
	'disagreement',
	'nonnumeric',
	'missing',
] as const)

/**
 * Matches a token that is a plain word: letters, with an apostrophe or hyphen only inside it.
 * @example
 * DECISION_MODEL_WORD_PATTERN.test('nights.') // false
 */
export const DECISION_MODEL_WORD_PATTERN = /^[a-z]+(?:['-][a-z]+)*$/
