// Scores a decider on R1's corpus: right, asked, or silently wrong, per case and per cause.
// Run: node tmp/r1/score.mjs [--cell c1|c2|c3] [--rule <path to a module exporting decide(text, recipes, vocabulary)>] <writer> [<writer> ...]
// Today's interpret is the decider when no --rule is named. A rule is scored as it arrives, with no edits.
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { createExtractor, createInterpret, extractNumbers } from '@orkestrel/interpret'
import { readForms } from './forms.mjs'

const args = process.argv.slice(2)
const flag = (name) => {
	const at = args.indexOf(name)
	if (at < 0) return undefined
	const value = args[at + 1]
	args.splice(at, 2)
	return value
}
const cell = flag('--cell')
const rulePath = flag('--rule')
// --all gives a decider every recipe, R1's six first, as a host holding many would. Scoring stays on the corpus's own truth.
const all = args.includes('--all')
if (all) args.splice(args.indexOf('--all'), 1)
const writers = args
const folder = cell === undefined ? 'tmp/r1' : `tmp/cells/${cell}`
const sets = all
	? [await import('./recipes.mjs'), await import('../cells/recipes.mjs')]
	: [await import(cell === undefined ? './recipes.mjs' : '../cells/recipes.mjs')]
const ACTIONS = Object.assign({}, ...sets.map((set) => set.ACTIONS))
const DOMAINS = Object.assign({}, ...sets.map((set) => set.DOMAINS))
const RECIPES = sets.flatMap((set) => set.RECIPES)
const SPECS = sets.flatMap((set) => set.SPECS)
const truth = JSON.parse(readFileSync(`${folder}/truth.json`, 'utf8'))
const specs = new Map(SPECS.map((spec) => [spec.id, spec]))

// Names how a fact's true value appears in a message.
function formOf(value, digits, forms) {
	const written = forms.filter((form) => form.value === value)
	if (written.some((form) => form.form === 'shorthand')) return 'shorthand'
	if (digits.includes(value)) return 'digit'
	if (written.some((form) => form.form === 'word')) return 'word'
	return 'unfound'
}

function lowerBound(k, n) {
	if (k === 0) return 0
	const tail = (p) => {
		let sum = 0
		let term = (1 - p) ** n
		for (let i = 0; i <= n; i += 1) {
			if (i >= k) sum += term
			term *= ((n - i) / (i + 1)) * (p / (1 - p))
		}
		return sum
	}
	let low = 0
	let high = 1
	for (let i = 0; i < 60; i += 1) {
		const mid = (low + high) / 2
		if (tail(mid) < 0.05) low = mid
		else high = mid
	}
	return low
}

function decideInterpret(text) {
	const engine = createInterpret({
		extractor: createExtractor({ actions: ACTIONS, domains: DOMAINS }),
		recipes: RECIPES,
	})
	try {
		const result = engine.interpret(text)
		return {
			recipe: result.definition?.id,
			subject: result.subject,
			asks: result.ambiguities.map((ambiguity) => String(ambiguity.field)),
			failures: result.failures.map((failure) => failure.code ?? failure.stage ?? 'failure'),
			details: Object.fromEntries(result.mappings.map((mapping) => [mapping.field, mapping.provenance.detail ?? mapping.provenance.category])),
			intent: result.intent,
		}
	} finally {
		engine.destroy()
	}
}

function normalizeRule(result) {
	const recipe = typeof result?.recipe === 'string' ? result.recipe : result?.recipe?.id
	const asks = (result?.asks ?? []).map((ask) => (typeof ask === 'string' ? ask : String(ask?.field ?? ask?.id ?? ask)))
	return { recipe, subject: result?.subject ?? undefined, asks, failures: [], details: {}, intent: undefined }
}

// Reads each stated fact on its own, by the form it was written in. A miss that asks is the correct outcome for a form
// a reader cannot parse; a value taken from a misread of its own form is the silent wrong the cell exists to find.
function fieldOutcomes(entry, scored, text) {
	const forms = readForms(text)
	const spec = specs.get(entry.recipe)
	return entry.facts.map((fact) => {
		const form = scored.factForms.find((one) => one.field === fact.field)?.form ?? 'unfound'
		const raws = forms.filter((one) => one.form === 'shorthand' && one.value === fact.value).map((one) => one.raw)
		if (scored.outcome === 'threw') return { form, outcome: 'threw' }
		if (scored.subject === undefined || scored.recipeId === undefined) return { form, outcome: 'asked', why: 'no-subject' }
		if (scored.recipeId !== entry.recipe) return { form, outcome: scored.outcome === 'silent' ? 'silent' : 'asked', why: 'wrong-recipe' }
		if ((scored.ambiguities ?? []).includes(fact.field)) return { form, outcome: 'asked', why: 'asked-this-field' }
		const got = scored.subject[fact.field]
		if (Object.is(got, fact.value)) return { form, outcome: 'right' }
		const absent = spec.fields.find((field) => field.entity === fact.field)?.default
		const why = raws.includes(got) ? 'took-own-misread' : got === undefined || Object.is(got, absent) ? 'left-out' : 'other-value'
		return { form, outcome: 'silent', why }
	})
}

function scoreCase(decide, entry, text) {
	const spec = specs.get(entry.recipe)
	const digits = extractNumbers(text)
	const forms = readForms(text)
	const factForms = entry.facts.map((fact) => ({ field: fact.field, value: fact.value, form: formOf(fact.value, digits, forms) }))
	// The extra check: was the true value among the numbers the parser offers at all, and did it offer a misread?
	const reachable = entry.facts.every((fact) => digits.includes(fact.value))
	const misread = forms.filter((form) => form.form === 'shorthand' && digits.includes(form.raw)).map((form) => form.raw)
	const facts = { digits, factForms, reachable, misread }
	const started = performance.now()
	let decided
	try {
		decided = decide(text)
	} catch (error) {
		return { ...facts, outcome: 'threw', causes: [String(error)], ms: performance.now() - started }
	}
	const ms = performance.now() - started
	const asked = new Set(decided.asks)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	const base = { ...facts, ms, recipeId: decided.recipe, intent: decided.intent, ambiguities: decided.asks, failures: decided.failures, subject: decided.subject, details: decided.details }
	if (decided.subject === undefined || decided.recipe === undefined) {
		return { ...base, outcome: 'asked', causes: ['no-subject'] }
	}
	if (decided.recipe !== entry.recipe) {
		const complete = decided.asks.length === 0 && decided.failures.length === 0
		return { ...base, outcome: complete ? 'silent' : 'asked', causes: ['wrong-recipe'] }
	}
	const wrong = []
	for (const field of spec.fields) {
		if (asked.has(field.entity)) continue
		const got = decided.subject[field.entity]
		const has = given.has(field.entity)
		const expected = has ? given.get(field.entity) : field.default
		if (Object.is(got, expected)) continue
		const detail = decided.details[field.entity]
		const form = factForms.find((fact) => fact.field === field.entity)?.form
		const previous = entry.facts.find((fact) => fact.field === field.entity)?.previous
		let cause
		if (previous !== undefined && Object.is(got, previous)) cause = 'took-the-previous-value'
		else if (!has) cause = field.required === true ? 'filled-dropped-required' : 'filled-absent-optional'
		else if (form === 'shorthand') cause = 'number-shorthand'
		else if (form === 'word') cause = 'number-word'
		else if (form === 'unfound') cause = 'value-unfound-in-text'
		else if (got === undefined || Object.is(got, field.default)) cause = 'present-but-left-out'
		else cause = 'present-but-misassigned'
		wrong.push({ field: field.entity, expected, got, cause, detail, tookMisread: misread.includes(got) })
	}
	if (wrong.length > 0) {
		return { ...base, outcome: 'silent', causes: wrong.map((one) => one.cause), wrong, alsoAsked: asked.size > 0 }
	}
	if (decided.asks.length > 0 || decided.failures.length > 0) {
		const expectedAsk = entry.dropped !== null && asked.has(entry.dropped)
		return { ...base, outcome: 'asked', causes: [expectedAsk ? 'asked-dropped-required' : 'asked-unneeded'] }
	}
	return { ...base, outcome: 'right', causes: [] }
}

function tally(rows) {
	const count = (name) => rows.filter((row) => row.outcome === name).length
	return { cases: rows.length, right: count('right'), asked: count('asked'), silent: count('silent'), threw: count('threw') }
}

function line(label, rows) {
	const { cases, right, asked, silent, threw } = tally(rows)
	const percent = (value) => ((value / Math.max(1, cases)) * 100).toFixed(1).padStart(5)
	return `${label.padEnd(30)} ${String(cases).padStart(4)} | right ${String(right).padStart(4)} ${percent(right)}% | asked ${String(asked).padStart(4)} ${percent(asked)}% | silent ${String(silent).padStart(4)} ${percent(silent)}%${threw > 0 ? ` | threw ${threw}` : ''}`
}

let decide = decideInterpret
if (rulePath !== undefined) {
	const module = await import(pathToFileURL(resolve(rulePath)).href)
	decide = (text) => normalizeRule(module.decide(text, RECIPES, { actions: ACTIONS, domains: DOMAINS }))
}
const name = rulePath === undefined ? 'interpret' : 'rule'
const report = {}
for (const writer of writers) {
	const texts = new Map(
		readFileSync(`${folder}/out-${writer}.jsonl`, 'utf8')
			.split(/\r?\n/)
			.filter((row) => row.trim() !== '')
			.map((row) => {
				const parsed = JSON.parse(row)
				return [parsed.id, parsed.text]
			}),
	)
	const rows = truth.flatMap((entry) => {
		const text = texts.get(entry.id)
		if (text === undefined) return []
		const scored = scoreCase(decide, entry, text)
		return [{ id: entry.id, entry, text, ...scored, fields: fieldOutcomes(entry, scored, text) }]
	})
	console.log(`\n=== ${name} on ${writer}, ${RECIPES.length} recipes held: ${rows.length} of ${truth.length} cases written`)
	console.log(line('all', rows))
	const silent = rows.filter((row) => row.outcome === 'silent').length
	console.log(`silent, one-sided 95% lower bound: ${(lowerBound(silent, rows.length) * 100).toFixed(2)}%`)
	for (const spec of SPECS) {
		const held = rows.filter((row) => row.entry.recipe === spec.id)
		if (held.length > 0) console.log(line(`recipe ${spec.id}`, held))
	}
	for (const n of [0, 1, 2]) console.log(line(`incidental ${n}`, rows.filter((row) => row.entry.incidental === n)))
	console.log(line('required dropped', rows.filter((row) => row.entry.dropped !== null)))
	console.log(line('nothing dropped', rows.filter((row) => row.entry.dropped === null)))
	console.log(line('clean: no incidental, no drop', rows.filter((row) => row.entry.incidental === 0 && row.entry.dropped === null)))
	for (const shape of ['old-then-new', 'new-then-old', 'self-correction', 'comparison']) {
		const shaped = rows.filter((row) => row.entry.facts.some((fact) => fact.shape === shape))
		if (shaped.length > 0) console.log(line(`shape ${shape}`, shaped))
	}
	const causes = {}
	for (const row of rows) {
		for (const cause of row.outcome === 'right' ? ['(right)'] : row.causes) {
			const key = `${row.outcome} ${cause}`
			causes[key] = (causes[key] ?? 0) + 1
		}
	}
	console.log('causes (a case can hold several):')
	for (const [key, value] of Object.entries(causes).sort((a, b) => b[1] - a[1])) console.log(`  ${String(value).padStart(4)}  ${key}`)
	const facts = rows.flatMap((row) => row.factForms)
	console.log(`facts by written form: ${['digit', 'shorthand', 'word', 'unfound'].map((form) => `${form} ${facts.filter((fact) => fact.form === form).length}`).join(', ')} of ${facts.length}`)
	console.log('facts by form, each read on its own:')
	const fields = rows.flatMap((row) => row.fields ?? [])
	for (const form of ['digit', 'shorthand', 'word', 'unfound']) {
		const held = fields.filter((one) => one.form === form)
		if (held.length === 0) continue
		const count = (outcome, why) => held.filter((one) => one.outcome === outcome && (why === undefined || one.why === why)).length
		console.log(`  ${form.padEnd(10)} ${String(held.length).padStart(4)} | right ${String(count('right')).padStart(4)} | asked ${String(count('asked')).padStart(4)} (of it no subject ${count('asked', 'no-subject')}) | silent ${String(count('silent')).padStart(4)} (took a misread of its own form ${count('silent', 'took-own-misread')}, left out ${count('silent', 'left-out')}, another value ${count('silent', 'other-value')}, wrong recipe ${count('silent', 'wrong-recipe')})`)
	}
	const reachable = rows.filter((row) => row.reachable)
	const unreachable = rows.filter((row) => !row.reachable)
	console.log(line('every true value a candidate', reachable))
	console.log(line('a true value not a candidate', unreachable))
	const misreadRows = rows.filter((row) => row.misread.length > 0)
	console.log(line('holds a misread shorthand', misreadRows))
	console.log(`silent fields that took a misread number: ${rows.flatMap((row) => row.wrong ?? []).filter((one) => one.tookMisread).length}`)
	console.log('funnel:')
	if (rulePath === undefined) console.log(`  action found ${rows.filter((row) => row.intent?.action !== undefined).length}, domain found ${rows.filter((row) => row.intent?.domain !== undefined).length}, right domain ${rows.filter((row) => row.intent?.domain === specs.get(row.entry.recipe).domain).length}`)
	const expectedNumbers = (row) => row.entry.facts.length + row.entry.incidental
	console.log(`  a subject built ${rows.filter((row) => row.subject !== undefined).length}, the right recipe ${rows.filter((row) => row.recipeId === row.entry.recipe).length}`)
	console.log(`  number count as expected ${rows.filter((row) => row.digits.length === expectedNumbers(row)).length}`)
	console.log(`  mean words ${(rows.reduce((sum, row) => sum + row.text.split(/\s+/).length, 0) / Math.max(1, rows.length)).toFixed(1)}, mean decide ${(rows.reduce((sum, row) => sum + (row.ms ?? 0), 0) / Math.max(1, rows.length)).toFixed(2)} ms`)
	const details = {}
	for (const row of rows.filter((one) => one.outcome === 'silent')) {
		for (const one of row.wrong ?? []) {
			const key = `${one.cause} via ${one.detail ?? 'none'}`
			details[key] = (details[key] ?? 0) + 1
		}
	}
	console.log('silent fields by provenance:')
	for (const [key, value] of Object.entries(details).sort((a, b) => b[1] - a[1])) console.log(`  ${String(value).padStart(4)}  ${key}`)
	report[writer] = rows.map(({ entry, ...row }) => ({ ...row, recipe: entry.recipe, incidental: entry.incidental, dropped: entry.dropped, facts: entry.facts }))
}
writeFileSync(`${folder}/report-${name}${all ? '-all' : ''}.json`, JSON.stringify(report, null, 1))
