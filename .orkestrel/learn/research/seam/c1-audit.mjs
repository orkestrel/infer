// Reads back c1's silent rows under the rule, tallies the rule's stated reasons, and checks why both recipe sets agree.
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as cells from './recipes.mjs'
import * as r1 from '../r1/recipes.mjs'

const report = JSON.parse(readFileSync('tmp/cells/c1/report-rule.json', 'utf8'))
const vocabulary = { actions: cells.ACTIONS, domains: cells.DOMAINS }
for (const writer of ['grok', 'haiku']) {
	const rows = report[writer]
	console.log(`\n=== ${writer}`)
	const tally = {}
	const byRecipe = {}
	for (const row of rows) {
		const decided = decide(row.text, cells.RECIPES, vocabulary)
		for (const [field, why] of Object.entries(decided.why.fields ?? {})) {
			if (!decided.asks.includes(field)) continue
			const key = String(why).split(/[ :]/)[0]
			tally[key] = (tally[key] ?? 0) + 1
			const slot = `${row.recipe}.${field}.${key}`
			byRecipe[slot] = (byRecipe[slot] ?? 0) + 1
		}
	}
	console.log('ask reasons', JSON.stringify(Object.entries(tally).sort((a, b) => b[1] - a[1])))
	console.log('by recipe, field, reason:', Object.entries(byRecipe).sort((a, b) => b[1] - a[1]).slice(0, 14).map(([key, value]) => `${key} ${value}`).join(' | '))
	const silent = rows.filter((row) => row.outcome === 'silent')
	const fields = {}
	for (const row of silent) for (const one of row.wrong ?? []) fields[`${row.recipe}.${one.field} ${one.cause}`] = (fields[`${row.recipe}.${one.field} ${one.cause}`] ?? 0) + 1
	console.log('silent fields', JSON.stringify(fields))
	for (const row of silent) {
		console.log(`\n${row.id} | ${row.text}`)
		console.log(`  truth ${JSON.stringify(Object.fromEntries(row.facts.map((fact) => [fact.field, fact.value])))} dropped=${row.dropped}`)
		console.log(`  subject ${JSON.stringify(row.subject)} asks=${JSON.stringify(row.ambiguities)}`)
	}
	const campaign = rows.filter((row) => row.recipe === 'campaign').slice(0, 3)
	for (const row of campaign) {
		const decided = decide(row.text, cells.RECIPES, vocabulary)
		console.log(`\n[campaign] ${row.id} | ${row.text}`)
		console.log(`  truth ${JSON.stringify(Object.fromEntries(row.facts.map((fact) => [fact.field, fact.value])))}`)
		console.log(`  subject ${JSON.stringify(decided.subject)} why ${JSON.stringify(decided.why.fields)}`)
	}
	// Does the 9-recipe set actually reach the rule, and how often does a message name its domain keyword?
	const words = (text) => new Set(text.toLowerCase().match(/[a-z]+/g) ?? [])
	const named = rows.filter((row) => cells.SPECS.find((spec) => spec.id === row.recipe).keywords.some((keyword) => words(row.text).has(keyword))).length
	console.log(`\nmessages holding one of their recipe's keywords: ${named} of ${rows.length}`)
	const mixed = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }
	const nine = [...r1.RECIPES, ...cells.RECIPES]
	const differ = rows.filter((row) => JSON.stringify(decide(row.text, nine, mixed)) !== JSON.stringify(decide(row.text, cells.RECIPES, vocabulary))).length
	console.log(`rule output differing between 3 and 9 recipes: ${differ} of ${rows.length}`)
}
