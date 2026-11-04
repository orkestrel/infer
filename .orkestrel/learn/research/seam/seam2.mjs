// Seam 2, end to end, against the checkouts' builds: what a missing field does at a gate.
// Every gate is a restriction ruling, and each has two live controls so a pass is not a dead rule. Run: node tmp/seam2/seam2.mjs
import { createRequire } from 'node:module'
import { buildProgramDefinition, createProgram } from 'file:///C:/Users/mikes/WebstormProjects/program/dist/src/core/index.js'
import { createQualificationDefinition, createRuling } from 'file:///C:/Users/mikes/WebstormProjects/qualifier/dist/src/core/index.js'
import { buildLineDefinition, buildRatingDefinition } from 'file:///C:/Users/mikes/WebstormProjects/rater/dist/src/core/index.js'
import {
	createAtom,
	createCompound,
	createFactorGroup,
	createFieldFactor,
	createLogicalDefinition,
	createQuantitativeDefinition,
	createRule,
	createStaticFactor,
} from 'file:///C:/Users/mikes/WebstormProjects/reason/dist/src/core/index.js'

const require = createRequire('file:///C:/Users/mikes/WebstormProjects/program/package.json')
const versions = ['program', 'qualifier', 'rater', 'reason'].map((name) => {
	const path = name === 'program' ? './package.json' : `@orkestrel/${name}/package.json`
	return `${name} ${require(path).version}`
})
console.log(`node ${process.version}; program checkout build; it resolves ${versions.join(', ')}`)

const BLOCKED = createAtom('blocked', 'equals', true)
const line = (factors = [createStaticFactor('minimum', 100)]) => buildLineDefinition('base', 'Base', createQuantitativeDefinition('base-rate', 'Base rate', [createFactorGroup('amount', 'sum', factors)]))
const authority = createLogicalDefinition('authority', 'Final authority', [
	createRule('manual', [createAtom(['outcome', 'status'], 'equals', 'conditional')], createAtom('limited', 'equals', true)),
])
function build(premise, factors) {
	const gates = createLogicalDefinition('gates', 'Gates', [createRule('gate', [premise], BLOCKED)])
	const qualification = createQualificationDefinition('q', 'Qualification', [gates], { rulings: [createRuling('gate', 'gates', 'gate', 'restriction')] })
	return createProgram(buildProgramDefinition('p', 'Program', qualification, buildRatingDefinition('r', 'Rating', [line(factors)]), { authority }))
}
const OK = createAtom('never', 'equals', 'never')
function brief(result) {
	return `${result.eligibility}/${result.status}/${result.decision ?? 'no decision'}, success ${result.success}, total ${result.rating?.total ?? 'none'}, errors ${result.errors.length}`
}

// Operator, its threshold, a value that fires it, and a value that does not. `pass` is what reading the source predicted for a missing field.
const OPERATORS = [
	['equals', 1, 1, 2, 'passes'],
	['above', 10, 11, 9, 'passes'],
	['below', 10, 9, 11, 'passes'],
	['from', 10, 10, 9, 'passes'],
	['to', 10, 10, 11, 'passes'],
	['any', [1, 2], 1, 3, 'passes'],
	['between', [5, 10], 7, 11, 'passes'],
	['not', 1, 2, 1, 'refuses'],
	['none', [1, 2], 3, 1, 'refuses'],
	['outside', [5, 10], 11, 7, 'refuses'],
]
const failures = []
console.log('\n=== a restriction on `x`: fires control, quiet control, then x missing, null, and a string of the firing value')
for (const [operator, value, fires, quiet, predicted] of OPERATORS) {
	const program = build(createAtom('x', operator, value))
	const firing = program.execute({ x: fires })
	const silent = program.execute({ x: quiet })
	const missing = program.execute({})
	const nothing = program.execute({ x: null })
	const text = program.execute({ x: String(fires) })
	const premise = missing.qualification.findings[0].premises[0]
	const read = missing.eligibility === 'eligible' ? 'passes' : 'refuses'
	if (firing.eligibility !== 'ineligible' || silent.eligibility !== 'eligible') failures.push(`${operator}: a control did not behave`)
	if (read !== predicted) failures.push(`${operator}: predicted ${predicted}, read ${read}`)
	console.log(`${operator.padEnd(8)} fires: ${firing.eligibility.padEnd(10)} quiet: ${silent.eligibility.padEnd(8)} | missing ${read.padEnd(7)} ${brief(missing)} | premise actual ${String(premise.actual)}, met ${premise.met}`)
	console.log(`${''.padEnd(8)} null ${nothing.eligibility}/${nothing.decision ?? 'no decision'}, string of the firing value ${text.eligibility}/${text.decision ?? 'no decision'}`)
	program.destroy()
}

console.log('\n=== the examples, as an author would write them')
const license = build(createAtom('licensed', 'equals', false))
console.log(`licensed equals false, licensed false:   ${brief(license.execute({ licensed: false }))}`)
console.log(`licensed equals false, licensed missing: ${brief(license.execute({}))}`)
console.log(`validate says: ${JSON.stringify(license.validate())}`)
const credit = build(createAtom('credit', 'below', 600))
console.log(`credit below 600, credit 550:            ${brief(credit.execute({ credit: 550 }))}`)
console.log(`credit below 600, credit missing:        ${brief(credit.execute({}))}`)
const negated = build(createCompound('not', [createAtom('licensed', 'equals', true)]))
console.log(`not(licensed equals true), missing:      ${brief(negated.execute({}))}`)
const both = build(createCompound('and', [createAtom('income', 'below', 30000), createAtom('debt', 'above', 1000)]))
console.log(`income below and debt above, both bad:   ${brief(both.execute({ income: 20000, debt: 5000 }))}`)
console.log(`income below and debt above, debt gone:  ${brief(both.execute({ income: 20000 }))}`)

console.log('\n=== factors, for contrast: a rated line reading `x`, and a derivation the gate reads')
const quietGate = (factor) => build(OK, [createStaticFactor('minimum', 100), factor])
console.log(`line, factor not required, x 50:         ${brief(quietGate(createFieldFactor('x', 'x')).execute({ x: 50 }))}`)
console.log(`line, factor not required, x missing:    ${brief(quietGate(createFieldFactor('x', 'x')).execute({}))}`)
console.log(`line, factor required, x missing:        ${brief(quietGate(createFieldFactor('x', 'x', { required: true })).execute({}))}`)
function derived(required) {
	const pass = createQuantitativeDefinition('score', 'Score', [createFactorGroup('sum', 'sum', [createFieldFactor('x', 'x', required ? { required: true } : {})])])
	const gates = createLogicalDefinition('gates', 'Gates', [createRule('gate', [createAtom(['qualification', 'score'], 'below', 10)], BLOCKED)])
	const qualification = createQualificationDefinition('q', 'Qualification', [pass, gates], { rulings: [createRuling('gate', 'gates', 'gate', 'restriction')] })
	return createProgram(buildProgramDefinition('p', 'Program', qualification, buildRatingDefinition('r', 'Rating', [line()]), { authority }))
}
console.log(`derived score below 10, not required, x missing: ${brief(derived(false).execute({}))}`)
console.log(`derived score below 10, required, x missing:     ${brief(derived(true).execute({}))}`)

console.log(failures.length === 0 ? '\nevery operator read as the source predicted, and every control behaved' : `\nDIFFERS FROM THE READING: ${failures.join('; ')}`)
process.exitCode = failures.length === 0 ? 0 : 1
