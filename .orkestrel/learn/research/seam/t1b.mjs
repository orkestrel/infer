// T1b: directional, no bar, and it claims nothing. The frozen rule, no edits, with each lane's words as data.
// Written and frozen before either lane ran. Run: node tmp/t1b/t1b.mjs
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

const ALIAS_CAP = 8
const UNIT_CAP = 4
const LANES = ['grok', 'haiku']
const ALL = [...r1.RECIPES, ...cells.RECIPES]
const C1_IDS = cells.RECIPES.map((recipe) => recipe.id)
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
const C1 = load('tmp/cells/c1')
const R1 = load('tmp/r1')
const lists = Object.fromEntries(LANES.map((lane) => [lane, JSON.parse(readFileSync(`tmp/t1b/lanes/out-${lane}.json`, 'utf8'))]))

for (const lane of LANES) {
	const raw = lists[lane]
	let aliases = 0
	let units = 0
	const over = []
	const missing = []
	const shared = []
	for (const recipe of ALL) {
		const seen = new Map()
		for (const mapping of recipe.mappings) {
			const entry = raw[recipe.id]?.[mapping.field]
			if (entry === undefined) {
				missing.push(`${recipe.id}.${mapping.field}`)
				continue
			}
			aliases += entry.aliases?.length ?? 0
			units += entry.units?.length ?? 0
			if ((entry.aliases?.length ?? 0) > ALIAS_CAP || (entry.units?.length ?? 0) > UNIT_CAP) over.push(`${recipe.id}.${mapping.field}`)
			for (const unit of entry.units ?? []) {
				const key = String(unit).toLowerCase()
				seen.set(key, [...(seen.get(key) ?? []), mapping.field])
			}
		}
		for (const [unit, fields] of seen) if (fields.length > 1) shared.push(`${recipe.id}: ${unit} on ${fields.join(', ')}`)
	}
	console.log(`lane ${lane}: aliases ${aliases}, units ${units}, over a cap ${JSON.stringify(over)}, missing ${JSON.stringify(missing)}`)
	console.log(`  units shared by two fields in one recipe, ${shared.length}: ${shared.join(' | ')}`)
}

// Which words a list feeds the rule. The rule has no units member, so units reach it as aliases.
const FEEDS = {
	'aliases only': (entry) => entry.aliases ?? [],
	'aliases and units together': (entry) => [...(entry.aliases ?? []), ...(entry.units ?? [])],
}
function recipesFor(lane, feed, dropShared) {
	const raw = lists[lane]
	return ALL.map((recipe) => {
		const counts = new Map()
		for (const mapping of recipe.mappings) for (const unit of raw[recipe.id]?.[mapping.field]?.units ?? []) counts.set(String(unit).toLowerCase(), (counts.get(String(unit).toLowerCase()) ?? 0) + 1)
		return {
			...recipe,
			mappings: recipe.mappings.map((mapping) => {
				const entry = raw[recipe.id]?.[mapping.field] ?? {}
				const units = (entry.units ?? []).slice(0, UNIT_CAP).filter((unit) => !dropShared || counts.get(String(unit).toLowerCase()) === 1)
				return { ...mapping, aliases: feed({ aliases: (entry.aliases ?? []).slice(0, ALIAS_CAP), units }).map((word) => String(word)) }
			}),
		}
	})
}

function evaluate({ entry, text }, recipes) {
	const decided = decide(text, recipes, VOCABULARY)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	if (decided.recipe === undefined) return { outcome: 'blocking', noRecipe: true, reasons: {}, wrong: [] }
	if (decided.recipe !== entry.recipe) {
		const blocked = decided.asks.some((field) => decided.why.fields[field] !== 'leftover')
		return { outcome: blocked ? 'blocking' : 'silent', wrongRecipe: `${entry.recipe} -> ${decided.recipe}`, reasons: {}, wrong: [] }
	}
	const reasons = {}
	const wrong = []
	let blocking = 0
	let advisory = 0
	let advisoryWrong = 0
	for (const field of SPECS.get(entry.recipe).fields) {
		const reason = decided.asks.includes(field.entity) ? decided.why.fields[field.entity] : undefined
		const expected = given.has(field.entity) ? given.get(field.entity) : field.default
		if (reason !== undefined) reasons[field.entity] = reason
		if (reason !== undefined && reason !== 'leftover') {
			blocking += 1
			continue
		}
		const value = reason === 'leftover' ? field.default : decided.subject[field.entity]
		if (reason === 'leftover') {
			advisory += 1
			if (!Object.is(value, expected)) advisoryWrong += 1
		} else if (!Object.is(value, expected)) wrong.push({ field: field.entity, kind: value === undefined || Object.is(value, field.default) ? 'default' : 'value' })
	}
	return { outcome: wrong.length > 0 ? 'silent' : blocking > 0 ? 'blocking' : advisory > 0 ? 'advisory' : 'right', reasons, wrong, advisoryWrong }
}

const clear = (rows) => rows.filter((row) => row.entry.dropped === null)
const score = (rows, recipes) => rows.map((row) => ({ ...row, result: evaluate(row, recipes) }))
function line(label, rows) {
	const count = (name) => rows.filter((row) => row.result.outcome === name).length
	const n = rows.length
	const valueFields = rows.flatMap((row) => row.result.wrong).filter((one) => one.kind === 'value').length
	const conflicts = rows.filter((row) => Object.values(row.result.reasons).includes('conflict')).length
	return `${label.padEnd(30)} ${String(n).padStart(3)} | right ${String(count('right')).padStart(3)} | blocking ${String(count('blocking')).padStart(3)} (${((count('blocking') / Math.max(1, n)) * 100).toFixed(1)}%) | advisory ${String(count('advisory')).padStart(3)} | silent ${String(count('silent')).padStart(3)} [value fields ${valueFields}] | messages holding a conflict ${conflicts} | wrong recipe ${rows.filter((row) => row.result.wrongRecipe).length}, no recipe ${rows.filter((row) => row.result.noRecipe).length}`
}

function fields(rows) {
	const table = {}
	for (const row of rows) {
		for (const [field, reason] of Object.entries(row.result.reasons)) {
			if (reason === 'leftover') continue
			const key = `${row.entry.recipe}.${field} ${reason}`
			table[key] = (table[key] ?? 0) + 1
		}
		for (const one of row.result.wrong) {
			const key = `${row.entry.recipe}.${one.field} SILENT ${one.kind}`
			table[key] = (table[key] ?? 0) + 1
		}
	}
	return Object.entries(table).sort((a, b) => b[1] - a[1]).map(([key, value]) => `${key} ${value}`).join(' | ')
}

const READINGS = [
	['aliases only', FEEDS['aliases only'], false],
	['aliases and units together', FEEDS['aliases and units together'], false],
	['together, units unique in a recipe', FEEDS['aliases and units together'], true],
]
for (const [name, feed, dropShared] of READINGS) {
	console.log(`\n=== ${name}: c1, nothing dropped, 9 held, leftover advisory`)
	for (const lane of LANES) {
		const recipes = recipesFor(lane, feed, dropShared)
		for (const writer of ['grok', 'haiku']) {
			const rows = clear(score(C1[writer], recipes))
			console.log(line(`${lane} lane, ${writer} writer, ${lane === writer ? 'on' : 'OFF'}`, rows))
			if (lane !== writer) {
				for (const id of C1_IDS) console.log(line(`  ${id}`, rows.filter((row) => row.entry.recipe === id)))
				console.log(`    by field: ${fields(rows)}`)
			}
		}
	}
	console.log(`--- false fires, 9 held, on R1 and c1, all messages`)
	for (const lane of LANES) {
		const recipes = recipesFor(lane, feed, dropShared)
		for (const [label, corpus] of [['c1', C1], ['r1', R1]]) {
			for (const writer of ['grok', 'haiku']) {
				const rows = score(corpus[writer], recipes)
				const mistaken = {}
				for (const row of rows.filter((one) => one.result.wrongRecipe)) mistaken[row.result.wrongRecipe] = (mistaken[row.result.wrongRecipe] ?? 0) + 1
				console.log(`${lane} lane, ${label}, ${writer}: no recipe ${rows.filter((row) => row.result.noRecipe).length}, wrong recipe ${JSON.stringify(mistaken)}`)
			}
		}
	}
	console.log(`--- R1, nothing dropped, 9 held`)
	for (const lane of LANES) {
		const recipes = recipesFor(lane, feed, dropShared)
		for (const writer of ['grok', 'haiku']) console.log(line(`${lane} lane, ${writer} writer, ${lane === writer ? 'on' : 'OFF'}`, clear(score(R1[writer], recipes))))
	}
}
