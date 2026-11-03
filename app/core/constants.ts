/** Lists the execution locations admitted by this pilot. */
export const COST_VENUES = Object.freeze(['inline', 'worker'] as const)

/** Lists the fitted architectures compared by this pilot. */
export const COST_MODELS = Object.freeze(['linear', 'dense'] as const)

/** Lists the fixed and fitted policies compared by this pilot. */
export const COST_POLICIES = Object.freeze([
	'inline',
	'worker',
	'threshold',
	'formula',
	'linear',
	'dense',
] as const)

/** Identifies the decision protocol independently of the scalar artifact version. */
export const COST_PROTOCOL = Object.freeze({
	id: 'reason-cost-v2',
	objective: 'selected milliseconds plus decision overhead',
	target: 'log1p(milliseconds)',
	selection: 'models/formula: minimum cost with inline ties; threshold: training-cost minimizer',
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
export const COST_EPOCHS = 160

/** Pins the fitting controls this protocol measures, independently of the learner's defaults. */
export const COST_TRAINING = Object.freeze({ rate: 0.03, seed: 20261102, decay: 0.0001 })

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
