import { CostNodeExecutor } from '@app/server'

/** Exercises model error recognition across distinct installed package copies. */
export const MODEL_CONSUMER_PROBE = `
import { createRequire } from 'node:module'
import { cpSync } from 'node:fs'
import * as imported from '@orkestrel/learn'

const required = createRequire(import.meta.url)('@orkestrel/learn')
cpSync(new URL('.', import.meta.resolve('@orkestrel/learn/package.json')), new URL('./model-copy/', import.meta.url), { recursive: true })
const copied = await import('./model-copy/dist/src/core/index.js')
const copies = [imported, required, copied]
const errors = copies.map((copy) => new copy.DecisionModelError('Invalid recipe.'))
class DerivedError extends imported.DecisionModelError {
	constructor() {
		super('Subclass recipe.')
		this.name = 'DerivedError'
	}
}
const derived = new DerivedError()
const lookalike = Object.assign(new Error('Lookalike'), { code: 'DEFINITION' })
const plain = { code: 'DEFINITION', message: 'Branded object' }
Object.defineProperty(plain, imported.DECISION_MODEL_ERROR_BRAND, { value: plain })
process.stdout.write(JSON.stringify({
	distinct: copies.every((left, index) => copies.every((right, other) => index === other || left.DecisionModelError !== right.DecisionModelError)),
	cross: copies.map((copy) => errors.map((error) => copy.isDecisionModelError(error))),
	subclass: copies.map((copy) => copy.isDecisionModelError(derived)),
	lookalike: copies.map((copy) => copy.isDecisionModelError(lookalike)),
	proxy: copies.map((copy) => copy.isDecisionModelError(new Proxy(errors[0], {}))),
	plain: copies.map((copy) => copy.isDecisionModelError(plain)),
}))
`

/** Exercises distinct installed module formats through the package's public entry. */
export const REGRESSION_CONSUMER_PROBE = `
import { createRequire } from 'node:module'
import { cpSync } from 'node:fs'
import { RegressionError, Regressor, isRegressionError } from '@orkestrel/learn'

const common = createRequire(import.meta.url)('@orkestrel/learn')
cpSync(new URL('.', import.meta.resolve('@orkestrel/learn/package.json')), new URL('./regression-copy/', import.meta.url), { recursive: true })
const copied = await import('./regression-copy/dist/src/core/index.js')
const artifact = {
	version: 1,
	features: [{ mean: 0, deviation: 1 }],
	target: { mean: 0, deviation: 1 },
	hidden: [],
	output: { weights: [2], bias: 1 },
}
const imported = new RegressionError('Imported copy', 'INPUT')
const required = new common.RegressionError('Required copy', 'INPUT')
const duplicate = new copied.RegressionError('Physical copy', 'INPUT')
process.stdout.write(JSON.stringify({
	distinct: RegressionError !== common.RegressionError && RegressionError !== copied.RegressionError && common.RegressionError !== copied.RegressionError,
	imported: common.isRegressionError(imported),
	required: isRegressionError(required),
	copied: [isRegressionError, common.isRegressionError, copied.isRegressionError].every((guard) => [imported, required, duplicate].every((error) => guard(error))),
	plain: isRegressionError(new Error('Unbranded')),
	importPrediction: new Regressor(JSON.parse(JSON.stringify(artifact))).predict([3]),
	requirePrediction: new common.Regressor(artifact).predict([3]),
}))
`

/** Creates the real executor over the separately built Node worker entry. */
export function createCostTestExecutor(): CostNodeExecutor {
	return new CostNodeExecutor({ script: new URL('../dist/app/server/worker.cjs', import.meta.url) })
}
