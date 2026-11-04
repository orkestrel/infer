// Post hoc and no claim, written after T1c's figures, to name causes. Run: node tmp/t1c/why.mjs
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'
import { fit, STOP } from './fit.mjs'

const WRITERS = ['grok', 'haiku']
const lines = (path) => readFileSync(path, 'utf8').split(/\r?\n/).filter((row) => row.trim() !== '')
function corpus(folder) {
	const truth = JSON.parse(readFileSync(`${folder}/truth.json`, 'utf8'))
	return Object.fromEntries(WRITERS.map((writer) => {
		const texts = new Map(lines(`${folder}/out-${writer}.jsonl`).map((row) => {
			const parsed = JSON.parse(row)
			return [parsed.id, parsed.text]
		}))
		return [writer, truth.map((entry) => ({ entry, text: texts.get(entry.id) }))]
	}))
}
const C1 = corpus('tmp/cells/c1')
const R1 = corpus('tmp/r1')
const ALL = [...r1.RECIPES, ...cells.RECIPES]
const NINE = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const clear = (rows) => rows.filter((row) => row.entry.dropped === null)
const withLists = (raw, keep = false) => ALL.map((recipe) => ({ ...recipe, mappings: recipe.mappings.map((mapping) => ({ ...mapping, aliases: [...new Set([...(keep ? mapping.aliases : []), ...(raw[recipe.id]?.[mapping.field] ?? [])])] })) }))
function outcome({ entry, text }, recipes) {
	const decided = decide(text, recipes, NINE)
	if (decided.recipe === undefined) return { name: 'blocking', notes: ['(no recipe)'] }
	if (decided.recipe !== entry.recipe) return { name: decided.asks.some((field) => decided.why.fields[field] !== 'leftover') ? 'blocking' : 'silent', notes: [`(wrong ${decided.recipe})`] }
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	const blocked = []
	const wrong = []
	for (const field of SPECS.get(entry.recipe).fields) {
		const reason = decided.asks.includes(field.entity) ? decided.why.fields[field.entity] : undefined
		const expected = given.has(field.entity) ? given.get(field.entity) : field.default
		if (reason !== undefined && reason !== 'leftover') blocked.push(`${entry.recipe}.${field.entity} ${reason}`)
		else if (reason === undefined && !Object.is(decided.subject[field.entity], expected)) wrong.push(`${entry.recipe}.${field.entity} SILENT holds ${decided.subject[field.entity]} true ${expected}`)
	}
	return wrong.length > 0 ? { name: 'silent', notes: wrong } : { name: blocked.length > 0 ? 'blocking' : 'clean', notes: blocked }
}
function read(label, rows, recipes, top = 8) {
	const results = rows.map((row) => outcome(row, recipes))
	const notes = {}
	for (const one of results) for (const note of one.notes) {
		const key = note.replace(/ holds .*$/, ' SILENT').replace(/ SILENT SILENT$/, ' SILENT')
		notes[key] = (notes[key] ?? 0) + 1
	}
	const count = (name) => results.filter((one) => one.name === name).length
	console.log(`${label.padEnd(52)} n ${results.length} blocking ${((count('blocking') / results.length) * 100).toFixed(1)}% silent ${count('silent')}`)
	console.log(`    ${Object.entries(notes).sort((a, b) => b[1] - a[1]).slice(0, top).map(([key, value]) => `${key} ${value}`).join(' | ')}`)
}
const train = (writer) => [...clear(C1[writer]), ...clear(R1[writer])]
const fitted = Object.fromEntries(WRITERS.map((writer) => [writer, fit(train(writer), ALL)]))

console.log('=== the words kept for the fields that decide the figures')
for (const writer of WRITERS) for (const [id, field] of [['campaign', 'impressions'], ['campaign', 'cpm'], ['printing', 'unit'], ['solar', 'sun'], ['loan', 'amount'], ['loan', 'rate'], ['loan', 'term']]) {
	console.log(`${writer} ${id}.${field}: ${JSON.stringify(fitted[writer][id][field])}`)
}
console.log('\n=== one message per cause, read with the words trained on the other writer')
for (const [writer, trained, id, note] of [['haiku', 'grok', 'campaign', 'campaign.impressions conflict'], ['haiku', 'grok', 'printing', 'printing.unit missing'], ['grok', 'haiku', 'loan', 'loan.term missing'], ['haiku', 'grok', 'loan', 'loan.amount type']]) {
	const recipes = withLists(fitted[trained])
	const rows = clear(id === 'loan' ? R1[writer] : C1[writer]).filter((row) => row.entry.recipe === id)
	const found = rows.find((row) => outcome(row, recipes).notes.includes(note))
	console.log(`${note} (${trained} to ${writer}): ${found === undefined ? 'none' : found.text}`)
}

// The draw that read 19 silent values, by field, and its words.
const draw = (rows, size, shift) => {
	const cases = clear(rows)
	const moved = [...cases.slice(shift % cases.length), ...cases.slice(0, shift % cases.length)]
	return Array.from({ length: Math.min(size, moved.length) }, (_, index) => moved[Math.floor((index * moved.length) / Math.min(size, moved.length))])
}
const picked = ALL.flatMap((recipe) => draw((cells.RECIPES.includes(recipe) ? C1 : R1).grok.filter((row) => row.entry.recipe === recipe.id), 5, 0))
const small = fit(picked, ALL)
console.log('\n=== N 5, draw 0, grok to haiku, c1')
read('that draw', clear(C1.haiku).filter((row) => !picked.some((one) => one.entry.id === row.entry.id)), withLists(small))
for (const row of clear(C1.haiku).filter((one) => !picked.some((p) => p.entry.id === one.entry.id))) {
	const result = outcome(row, withLists(small))
	if (result.name === 'silent') {
		console.log(`    ${result.notes.join('; ')} <- ${row.text}`)
		break
	}
}
for (const id of ['solar', 'printing', 'campaign']) console.log(`    ${id}: ${JSON.stringify(small[id])}`)

// Named causes, one change at a time, off the diagonal.
const report = (name, options, keep = false) => {
	console.log(`\n--- post hoc: ${name}`)
	for (const trained of WRITERS) {
		const writer = trained === 'grok' ? 'haiku' : 'grok'
		const recipes = withLists(fit(train(trained), ALL, options), keep)
		read(`${trained} to ${writer}, c1`, clear(C1[writer]), recipes)
		read(`${trained} to ${writer}, r1`, clear(R1[writer]), recipes)
	}
}
report('touching the number only', { touch: true })
STOP.delete('each')
STOP.delete('per')
report('each and per no longer stop words', {})
report('touching only, each and per no longer stop words', { touch: true })
report('touching only, each and per no longer stop words, authored kept', { touch: true }, true)
