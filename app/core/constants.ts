/** Lists the execution locations admitted by this pilot. */
export const COST_VENUES = Object.freeze(['inline', 'worker'] as const)

/** Lists the fitted architectures compared by this pilot. */
export const COST_MODELS = Object.freeze(['linear', 'dense'] as const)

/**
 * Lists the policies compared by this pilot: the fixed routes regret is read against, the fitted
 * threshold the dense model is measured against, and the linear model that can dispute its choice.
 */
export const COST_POLICIES = Object.freeze([
	'inline',
	'worker',
	'threshold',
	'linear',
	'dense',
] as const)

/** Identifies the decision protocol independently of the scalar artifact version. */
export const COST_PROTOCOL = Object.freeze({
	id: 'reason-cost-v3',
	objective: 'selected milliseconds plus decision overhead, excluding artifact import',
	target: 'log(milliseconds), floored at 0.05 ms',
	selection:
		'models: minimum cost with inline ties; threshold: training-cost minimizer; disputed: models differ',
	split: 'subject-count groups; train 8,32,128; test 64,256',
	calibration: 'not fitted; point estimates are not probabilities',
})

/** Lists the failure conditions emitted by the application. */
export const COST_ERRORS = Object.freeze(['INPUT', 'PARITY', 'STATE', 'WORKER'] as const)

/** Identifies application errors across module copies. */
export const COST_ERROR_BRAND = Symbol.for('@orkestrel/learn.CostError')

/** Lists the subject counts admitted by the measured recipe. */
export const COST_COUNTS = Object.freeze([8, 32, 64, 128, 256])

/** Lists the counts held out from model fitting. */
export const COST_HOLDOUT = Object.freeze([64, 256])

/** Lists the factor counts admitted by the measured recipe. */
export const COST_FACTORS = Object.freeze([4, 12, 24])

/** Bounds paired repetitions for each workload. */
export const COST_REPETITIONS = 3

/** Bounds parallel workers in the pilot. */
export const COST_WORKERS = 2

/** Bounds fitting epochs for each architecture. */
export const COST_EPOCHS = 2000

/** Reports every this many fitting epochs, and divides `COST_EPOCHS` so the last epoch is reported. */
export const COST_STRIDE = 25

/** Pins the fitting controls this protocol measures, independently of the learner's defaults. */
export const COST_TRAINING = Object.freeze({ rate: 0.1, seed: 20261102, decay: 0.0001 })

/**
 * Floors a duration in milliseconds before its logarithm, at half of Chromium's coarsened 0.1 ms clock
 * tick, because a zero reading only means less than one tick and its logarithm is not finite.
 */
export const COST_FLOOR = 0.05

/** Names the shared feature layout carried by both model artifacts. */
export const COST_FEATURES = Object.freeze([
	'log1p(subjects)',
	'log1p(factors)',
	'worker',
	'worker × log1p(subjects)',
	'worker × log1p(factors)',
])

/** Lists the subject fields reused by the quantitative definition. */
export const COST_FIELDS = Object.freeze(['distance', 'weight', 'volume'])
