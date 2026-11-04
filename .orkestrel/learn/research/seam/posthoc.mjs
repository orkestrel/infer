// Post hoc, after T1's frozen reading, and no claim: what the lanes' lists lack against the oracle's.
// The rule is unedited. Each line adds to a lane's list only what its label says.
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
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
const lanes = { grok: JSON.parse(readFileSync('tmp/t1/lanes/out-grok.json', 'utf8')), haiku: JSON.parse(readFileSync('tmp/t1/lanes/out-haiku.json', 'utf8')) }

function build(lane, extra) {
	return ALL.map((recipe) => ({
		...recipe,
		mappings: recipe.mappings.map((mapping) => ({
			...mapping,
			aliases: [...(lanes[lane][recipe.id]?.[mapping.field] ?? []).slice(0, 8), ...(extra[`${recipe.id}.${mapping.field}`] ?? [])],
		})),
	}))
}

function read(lane, writer, extra, recipesOnly) {
	const recipes = build(lane, extra)
	const map = texts(writer)
	let n = 0
	let blocking = 0
	let advisory = 0
	let silent = 0
	let right = 0
	const fields = {}
	for (const entry of truth) {
		if (recipesOnly !== undefined && !recipesOnly.includes(entry.recipe)) continue
		n += 1
		const decided = decide(map.get(entry.id), recipes, VOCABULARY)
		if (decided.recipe !== entry.recipe) {
			blocking += 1
			continue
		}
		const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
		let blocked = false
		let doubted = false
		let wrong = false
		for (const field of SPECS.get(entry.recipe).fields) {
			const reason = decided.asks.includes(field.entity) ? decided.why.fields[field.entity] : undefined
			if (reason !== undefined && reason !== 'leftover') {
				blocked = true
				const key = `${entry.recipe}.${field.entity} ${reason}`
				fields[key] = (fields[key] ?? 0) + 1
				continue
			}
			if (reason === 'leftover') {
				doubted = true
				continue
			}
			const expected = given.has(field.entity) ? given.get(field.entity) : field.default
			if (!Object.is(decided.subject[field.entity], expected)) wrong = true
		}
		if (wrong) silent += 1
		else if (blocked) blocking += 1
		else if (doubted) advisory += 1
		else right += 1
	}
	const percent = ((blocking / n) * 100).toFixed(1)
	return { text: `n ${n}, right ${right}, blocking ${blocking} (${percent}%), advisory ${advisory}, silent ${silent}`, fields }
}

const PAIRS = [['grok', 'haiku'], ['haiku', 'grok']]
const UNITS = { 'campaign.impressions': ['times', 'showings', 'shown'], 'solar.sun': ['hours', 'hours of full sun'] }
for (const [lane, writer] of PAIRS) {
	console.log(`\n${lane} lane on ${writer} writer, c1, nothing dropped, 9 held, leftover advisory`)
	console.log(`  as scored                         ${read(lane, writer, {}).text}`)
	console.log(`  solar and printing only           ${read(lane, writer, {}, ['solar', 'printing']).text}`)
	const added = read(lane, writer, UNITS)
	console.log(`  plus the unit words on 2 fields   ${added.text}`)
	console.log(`    blocking left: ${JSON.stringify(Object.entries(added.fields).sort((a, b) => b[1] - a[1]))}`)
}
