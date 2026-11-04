// Writes T1's silent rows for the reference reading: off the diagonal, c1, nothing dropped, 9 held, by the pinned definition.
// Truth stays in its own file, so the reading can stay blind. Run: node tmp/t1/silent-rows.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import { decide, read } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

const ALL = [...r1.RECIPES, ...cells.RECIPES]
const VOCABULARY = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const truth = JSON.parse(readFileSync('tmp/cells/c1/truth.json', 'utf8')).filter((entry) => entry.dropped === null)
const texts = (writer) => new Map(readFileSync(`tmp/cells/c1/out-${writer}.jsonl`, 'utf8').split(/\r?\n/).filter((row) => row).map((row) => {
	const parsed = JSON.parse(row)
	return [parsed.id, parsed.text]
}))
const rows = []
const facts = []
for (const [lane, writer] of [['grok', 'haiku'], ['haiku', 'grok']]) {
	const raw = JSON.parse(readFileSync(`tmp/t1/lanes/out-${lane}.json`, 'utf8'))
	const recipes = ALL.map((recipe) => ({
		...recipe,
		mappings: recipe.mappings.map((mapping) => ({ ...mapping, aliases: (raw[recipe.id]?.[mapping.field] ?? []).slice(0, 8) })),
	}))
	const map = texts(writer)
	for (const entry of truth) {
		const text = map.get(entry.id)
		const decided = decide(text, recipes, VOCABULARY)
		if (decided.recipe !== entry.recipe) continue
		const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
		const wrong = []
		for (const field of SPECS.get(entry.recipe).fields) {
			if (decided.asks.includes(field.entity)) continue
			const expected = given.has(field.entity) ? given.get(field.entity) : field.default
			const value = decided.subject[field.entity]
			if (Object.is(value, expected)) continue
			wrong.push({
				field: field.entity,
				holds: value,
				kind: value === undefined || Object.is(value, field.default) ? 'default' : 'value',
				aliases: recipes.find((recipe) => recipe.id === entry.recipe).mappings.find((mapping) => mapping.field === field.entity).aliases,
			})
		}
		if (wrong.length === 0) continue
		const key = `${lane}:${writer}:${entry.id}`
		rows.push({ key, lane, writer, id: entry.id, recipe: entry.recipe, text, wrong, numbers: read(text).numbers.map((number) => number.value).filter((value) => value !== undefined) })
		facts.push({ key, facts: Object.fromEntries(entry.facts.map((fact) => [fact.field, fact.value])), dropped: entry.dropped })
	}
}
writeFileSync('tmp/t1/residual-silent.jsonl', `${rows.map((row) => JSON.stringify(row)).join('\n')}\n`)
writeFileSync('tmp/t1/residual-silent-truth.jsonl', `${facts.map((row) => JSON.stringify(row)).join('\n')}\n`)
const tally = {}
for (const row of rows) for (const one of row.wrong) {
	const name = `${row.recipe}.${one.field} ${one.kind}`
	tally[name] = (tally[name] ?? 0) + 1
}
console.log(`silent rows ${rows.length}`, JSON.stringify(Object.entries(tally).sort((a, b) => b[1] - a[1])))
