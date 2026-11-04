/**
 * Supplies fitting defaults used when an option is absent.
 * @example
 * REGRESSION_DEFAULTS.hidden // 8
 */
export const REGRESSION_DEFAULTS = Object.freeze({
	hidden: 8,
	epochs: 2000,
	rate: 0.1,
	seed: 20261102,
	decay: 0.0001,
})

/**
 * Bounds the predictor shape and the work admitted by one fit.
 * @example
 * REGRESSION_LIMITS.features // 64
 */
export const REGRESSION_LIMITS = Object.freeze({
	features: 64,
	hidden: 64,
	epochs: 10000,
	samples: 10000,
})

/**
 * Identifies errors across installed copies and module formats.
 * @example
 * Symbol.keyFor(REGRESSION_ERROR_BRAND) // '@orkestrel/learn.RegressionError'
 */
export const REGRESSION_ERROR_BRAND = Symbol.for('@orkestrel/learn.RegressionError')

/**
 * Lists the machine-readable reasons a numerical boundary can refuse work.
 * @example
 * REGRESSION_ERROR_CODES.includes('INPUT') // true
 */
export const REGRESSION_ERROR_CODES = Object.freeze([
	'INPUT',
	'ARTIFACT',
	'OPTIONS',
	'NUMERIC',
] as const)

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
