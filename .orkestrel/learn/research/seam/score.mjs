// Scores today's interpret on R1's corpus: right, asked, or silently wrong, per case and per cause.
// Run: node tmp/r1/score.mjs <writer> [<writer> ...]
import { readFileSync, writeFileSync } from 'node:fs'
import { createExtractor, createInterpret, extractNumbers } from '@orkestrel/interpret'
import { ACTIONS, DOMAINS, RECIPES, SPECS } from './recipes.mjs'

const truth = JSON.parse(readFileSync('tmp/r1/truth.json', 'utf8'))
const specs = new Map(SPECS.map((spec) => [spec.id, spec]))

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

function scoreCase(entry, text) {
	const spec = specs.get(entry.recipe)
	const engine = createInterpret({
		extractor: createExtractor({ actions: ACTIONS, domains: DOMAINS }),
		recipes: RECIPES,
	})
	const started = performance.now()
	let result
	try {
		result = engine.interpret(text)
	} catch (error) {
		return { outcome: 'threw', causes: [String(error)], ms: performance.now() - started, numbers: [] }
	} finally {
		engine.destroy()
	}
	const ms = performance.now() - started
	const numbers = extractNumbers(text)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	const recipeId = result.definition?.id
	const asked = new Set(result.ambiguities.map((ambiguity) => String(ambiguity.field)))
	const base = {
		ms,
		numbers,
		recipeId,
		intent: result.intent,
		ambiguities: result.ambiguities.map((ambiguity) => ambiguity.field),
		failures: result.failures.map((failure) => failure.code ?? failure.stage ?? 'failure'),
		mappings: result.mappings.map((mapping) => ({
			field: mapping.field,
			value: mapping.value,
			detail: mapping.provenance.detail ?? mapping.provenance.category,
		})),
		subject: result.subject,
	}
	if (result.subject === undefined || recipeId === undefined) {
		return { ...base, outcome: 'asked', causes: ['no-subject'] }
	}
	if (recipeId !== entry.recipe) {
		const complete = result.ambiguities.length === 0 && result.failures.length === 0
		return { ...base, outcome: complete ? 'silent' : 'asked', causes: ['wrong-recipe'] }
	}
	const wrong = []
	for (const field of spec.fields) {
		if (asked.has(field.entity)) continue
		const got = result.subject[field.entity]
		const has = given.has(field.entity)
		const expected = has ? given.get(field.entity) : field.default
		if (Object.is(got, expected)) continue
		const detail = result.mappings.find((mapping) => mapping.field === field.entity)?.provenance.detail
		let cause
		if (!has) cause = field.required === true ? 'filled-dropped-required' : 'filled-absent-optional'
		else if (!numbers.includes(expected)) cause = 'value-not-extractable'
		else if (got === undefined || Object.is(got, field.default)) cause = 'present-but-left-out'
		else cause = 'present-but-misassigned'
		wrong.push({ field: field.entity, expected, got, cause, detail })
	}
	if (wrong.length > 0) {
		return { ...base, outcome: 'silent', causes: wrong.map((one) => one.cause), wrong, alsoAsked: asked.size > 0 }
	}
	if (result.ambiguities.length > 0 || result.failures.length > 0) {
		const expectedAsk = entry.dropped !== null && asked.has(entry.dropped)
		return { ...base, outcome: 'asked', causes: [expectedAsk ? 'asked-dropped-required' : 'asked-unneeded'] }
	}
	return { ...base, outcome: 'right', causes: [] }
}

function tally(rows) {
	const count = (name) => rows.filter((row) => row.outcome === name).length
	return {
		cases: rows.length,
		right: count('right'),
		asked: count('asked'),
		silent: count('silent'),
		threw: count('threw'),
	}
}

function line(label, rows) {
	const { cases, right, asked, silent, threw } = tally(rows)
	const percent = (value) => ((value / Math.max(1, cases)) * 100).toFixed(1).padStart(5)
	return `${label.padEnd(30)} ${String(cases).padStart(4)} | right ${String(right).padStart(4)} ${percent(right)}% | asked ${String(asked).padStart(4)} ${percent(asked)}% | silent ${String(silent).padStart(4)} ${percent(silent)}%${threw > 0 ? ` | threw ${threw}` : ''}`
}

const report = {}
for (const writer of process.argv.slice(2)) {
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
		return text === undefined ? [] : [{ id: entry.id, entry, text, ...scoreCase(entry, text) }]
	})
	console.log(`\n=== ${writer}: ${rows.length} of ${truth.length} cases written`)
	console.log(line('all', rows))
	const silent = rows.filter((row) => row.outcome === 'silent').length
	console.log(`silent, one-sided 95% lower bound: ${(lowerBound(silent, rows.length) * 100).toFixed(2)}%`)
	for (const spec of SPECS) console.log(line(`recipe ${spec.id}`, rows.filter((row) => row.entry.recipe === spec.id)))
	for (const n of [0, 1, 2]) console.log(line(`incidental ${n}`, rows.filter((row) => row.entry.incidental === n)))
	console.log(line('required dropped', rows.filter((row) => row.entry.dropped !== null)))
	console.log(line('nothing dropped', rows.filter((row) => row.entry.dropped === null)))
	const causes = {}
	for (const row of rows) {
		for (const cause of row.outcome === 'right' ? ['(right)'] : row.causes) {
			const key = `${row.outcome} ${cause}`
			causes[key] = (causes[key] ?? 0) + 1
		}
	}
	console.log('causes (a case can hold several):')
	for (const [key, value] of Object.entries(causes).sort((a, b) => b[1] - a[1])) console.log(`  ${String(value).padStart(4)}  ${key}`)
	// The funnel: how far each case got before anything could assign a number.
	const expectedNumbers = (row) => row.entry.facts.length + row.entry.incidental
	const allValues = rows.filter((row) => row.entry.facts.every((fact) => row.numbers.includes(fact.value)))
	console.log('funnel:')
	console.log(`  action found ${rows.filter((row) => row.intent?.action !== undefined).length}, domain found ${rows.filter((row) => row.intent?.domain !== undefined).length}, right domain ${rows.filter((row) => row.intent?.domain === specs.get(row.entry.recipe).domain).length}`)
	console.log(`  a subject built ${rows.filter((row) => row.subject !== undefined).length}, the right recipe ${rows.filter((row) => row.recipeId === row.entry.recipe).length}`)
	console.log(`  every true value extracted ${allValues.length}, number count as expected ${rows.filter((row) => row.numbers.length === expectedNumbers(row)).length}`)
	console.log(`  mean words ${(rows.reduce((sum, row) => sum + row.text.split(/\s+/).length, 0) / Math.max(1, rows.length)).toFixed(1)}, mean interpret ${(rows.reduce((sum, row) => sum + row.ms, 0) / Math.max(1, rows.length)).toFixed(2)} ms`)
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
writeFileSync('tmp/r1/report.json', JSON.stringify(report, null, 1))
