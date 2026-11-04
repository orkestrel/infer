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
