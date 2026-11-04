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
