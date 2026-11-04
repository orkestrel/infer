// Scores a decider on R1's corpus: right, asked, or silently wrong, per case and per cause.
// Run: node tmp/r1/score.mjs [--rule <path to a module exporting decide(text, recipes)>] <writer> [<writer> ...]
// Today's interpret is the decider when no --rule is named. A rule is scored as it arrives, with no edits.
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { createExtractor, createInterpret, extractNumbers } from '@orkestrel/interpret'
import { ACTIONS, DOMAINS, RECIPES, SPECS } from './recipes.mjs'

const truth = JSON.parse(readFileSync('tmp/r1/truth.json', 'utf8'))
const specs = new Map(SPECS.map((spec) => [spec.id, spec]))

const UNITS = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19 }
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 }
const SCALES = { hundred: 100, thousand: 1000, million: 1000000 }
const COUNTS = { once: 1, twice: 2, thrice: 3, dozen: 12, couple: 2 }

// The scorer's own reader of the forms a person writes, used only to name a cause, never to decide.
// Returns each number the text states with the form it was written in.
export function readForms(text) {
	const forms = []
	const lower = text.toLowerCase()
	// A bare m or b needs a dollar sign, or apartment 6B and 10m of hose would read as money.
	for (const match of lower.matchAll(/\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|m|mm|bn|b)\b|(\d+(?:,\d{3})*(?:\.\d+)?)\s*-?\s*(k|grand|thousand|million|billion)\b/g)) {
		const base = Number((match[1] ?? match[3]).replace(/,/g, ''))
		const scale = { k: 1e3, grand: 1e3, thousand: 1e3, m: 1e6, mm: 1e6, million: 1e6, b: 1e9, bn: 1e9, billion: 1e9 }[match[2] ?? match[4]]
		forms.push({ value: Math.round(base * scale * 1e6) / 1e6, form: 'shorthand', raw: base })
	}
	const words = lower.split(/[^a-z-]+/).flatMap((word) => word.split('-')).filter((word) => word !== '')
	let current = 0
	let total = 0
	let live = false
	const flush = () => {
		if (live) forms.push({ value: total + current, form: 'word' })
		current = 0
		total = 0
		live = false
	}
	for (const word of words) {
		if (Object.hasOwn(COUNTS, word)) {
			flush()
			forms.push({ value: COUNTS[word], form: 'word' })
		} else if (Object.hasOwn(UNITS, word)) {
			current += UNITS[word]
			live = true
		} else if (Object.hasOwn(TENS, word)) {
			current += TENS[word]
			live = true
		} else if (Object.hasOwn(SCALES, word) && live) {
			if (SCALES[word] === 100) current *= 100
			else {
				total += current * SCALES[word]
				current = 0
			}
		} else if (word !== 'and' && word !== 'a') flush()
	}
	flush()
	return forms
}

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
		let cause
		if (!has) cause = field.required === true ? 'filled-dropped-required' : 'filled-absent-optional'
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

const args = process.argv.slice(2)
const ruleAt = args.indexOf('--rule')
const rulePath = ruleAt >= 0 ? args[ruleAt + 1] : undefined
const writers = args.filter((_, index) => ruleAt < 0 || (index !== ruleAt && index !== ruleAt + 1))
let decide = decideInterpret
if (rulePath !== undefined) {
	const module = await import(pathToFileURL(resolve(rulePath)).href)
	decide = (text) => normalizeRule(module.decide(text, RECIPES))
}
const name = rulePath === undefined ? 'interpret' : 'rule'
const report = {}
for (const writer of writers) {
	const texts = new Map(
		readFileSync(`tmp/r1/out-${writer}.jsonl`, 'utf8')
			.split(/\r?\n/)
			.filter((row) => row.trim() !== '')
			.map((row) => {
				const parsed = JSON.parse(row)
				return [parsed.id, parsed.text]
			}),
	)
	const rows = truth.flatMap((entry) => {
		const text = texts.get(entry.id)
		return text === undefined ? [] : [{ id: entry.id, entry, text, ...scoreCase(decide, entry, text) }]
	})
	console.log(`\n=== ${name} on ${writer}: ${rows.length} of ${truth.length} cases written`)
	console.log(line('all', rows))
	const silent = rows.filter((row) => row.outcome === 'silent').length
	console.log(`silent, one-sided 95% lower bound: ${(lowerBound(silent, rows.length) * 100).toFixed(2)}%`)
	for (const spec of SPECS) console.log(line(`recipe ${spec.id}`, rows.filter((row) => row.entry.recipe === spec.id)))
	for (const n of [0, 1, 2]) console.log(line(`incidental ${n}`, rows.filter((row) => row.entry.incidental === n)))
	console.log(line('required dropped', rows.filter((row) => row.entry.dropped !== null)))
	console.log(line('nothing dropped', rows.filter((row) => row.entry.dropped === null)))
	console.log(line('clean: no incidental, no drop', rows.filter((row) => row.entry.incidental === 0 && row.entry.dropped === null)))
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
writeFileSync(`tmp/r1/report-${name}.json`, JSON.stringify(report, null, 1))
