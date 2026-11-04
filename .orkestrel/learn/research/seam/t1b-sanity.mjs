// Written after T1b's figures, to test the scorer and not the procedure: T1's own lists through T1b's evaluate must read T1's figures.
// Also prints R1's words per lane, field by field, for the fields that moved. Run: node tmp/t1b/sanity.mjs
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

const ALL = [...r1.RECIPES, ...cells.RECIPES]
const VOCABULARY = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const load = (folder) => {
	const truth = JSON.parse(readFileSync(`${folder}/truth.json`, 'utf8'))
	return Object.fromEntries(['grok', 'haiku'].map((writer) => {
		const map = new Map(readFileSync(`${folder}/out-${writer}.jsonl`, 'utf8').split(/\r?\n/).filter((row) => row).map((row) => {
			const parsed = JSON.parse(row)
			return [parsed.id, parsed.text]
		}))
		return [writer, truth.map((entry) => ({ entry, text: map.get(entry.id) }))]
	}))
}
const R1 = load('tmp/r1')
const C1 = load('tmp/cells/c1')
const build = (words) => ALL.map((recipe) => ({ ...recipe, mappings: recipe.mappings.map((mapping) => ({ ...mapping, aliases: words(recipe.id, mapping.field) })) }))
function outcome({ entry, text }, recipes) {
	const decided = decide(text, recipes, VOCABULARY)
	if (decided.recipe === undefined) return { name: 'blocking', fields: ['(no recipe)'] }
	if (decided.recipe !== entry.recipe) return { name: decided.asks.some((field) => decided.why.fields[field] !== 'leftover') ? 'blocking' : 'silent', fields: [`(wrong ${decided.recipe})`] }
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	const blocked = []
	const wrong = []
	let advisory = 0
	for (const field of SPECS.get(entry.recipe).fields) {
		const reason = decided.asks.includes(field.entity) ? decided.why.fields[field.entity] : undefined
		const expected = given.has(field.entity) ? given.get(field.entity) : field.default
		if (reason !== undefined && reason !== 'leftover') {
			blocked.push(`${entry.recipe}.${field.entity} ${reason}`)
			continue
		}
		if (reason === 'leftover') {
			advisory += 1
			continue
		}
		if (!Object.is(decided.subject[field.entity], expected)) wrong.push(`${entry.recipe}.${field.entity} SILENT`)
	}
	if (wrong.length > 0) return { name: 'silent', fields: wrong }
	if (blocked.length > 0) return { name: 'blocking', fields: blocked }
	return { name: advisory > 0 ? 'advisory' : 'right', fields: [] }
}
function read(label, rows, recipes) {
	const results = rows.filter((row) => row.entry.dropped === null).map((row) => outcome(row, recipes))
	const count = (name) => results.filter((one) => one.name === name).length
	const fields = {}
	for (const one of results) for (const name of one.fields) fields[name] = (fields[name] ?? 0) + 1
	const top = Object.entries(fields).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([key, value]) => `${key} ${value}`).join(' | ')
	console.log(`${label.padEnd(44)} n ${results.length} right ${count('right')} blocking ${count('blocking')} (${((count('blocking') / results.length) * 100).toFixed(1)}%) advisory ${count('advisory')} silent ${count('silent')}`)
	console.log(`    ${top}`)
}
const t1 = { grok: JSON.parse(readFileSync('tmp/t1/lanes/out-grok.json', 'utf8')), haiku: JSON.parse(readFileSync('tmp/t1/lanes/out-haiku.json', 'utf8')) }
const t1b = { grok: JSON.parse(readFileSync('tmp/t1b/lanes/out-grok.json', 'utf8')), haiku: JSON.parse(readFileSync('tmp/t1b/lanes/out-haiku.json', 'utf8')) }
const t1Recipes = (lane) => build((id, field) => (t1[lane][id]?.[field] ?? []).slice(0, 8))
const onlyAliases = (lane) => build((id, field) => (t1b[lane][id]?.[field]?.aliases ?? []).slice(0, 8))
const together = (lane) => build((id, field) => [...(t1b[lane][id]?.[field]?.aliases ?? []).slice(0, 8), ...(t1b[lane][id]?.[field]?.units ?? []).slice(0, 4)])
for (const [lane, writer] of [['grok', 'haiku'], ['haiku', 'grok']]) {
	console.log(`\n=== ${lane} lane, ${writer} writer`)
	read('T1 lists, R1 (T1 read 20.8 and 12.2)', R1[writer], t1Recipes(lane))
	read('T1 lists, c1 (T1 read 38.1 and 48.5)', C1[writer], t1Recipes(lane))
	read('T1b aliases only, R1', R1[writer], onlyAliases(lane))
	read('T1b aliases and units, R1', R1[writer], together(lane))
}
console.log('\n=== loan.rate and payroll.wage, T1 list then T1b aliases then T1b units')
for (const lane of ['grok', 'haiku']) for (const [id, field] of [['loan', 'rate'], ['payroll', 'wage']]) {
	console.log(`${lane} ${id}.${field}: ${JSON.stringify(t1[lane][id]?.[field])} | ${JSON.stringify(t1b[lane][id]?.[field]?.aliases)} | ${JSON.stringify(t1b[lane][id]?.[field]?.units)}`)
}
