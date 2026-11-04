// Tallies c2 and c3's silent fields under the rule and prints a sample of each kind for reading back.
import { readFileSync } from 'node:fs'
import { decide } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as cells from './recipes.mjs'

const vocabulary = { actions: cells.ACTIONS, domains: cells.DOMAINS }
for (const cell of ['c2', 'c3']) {
	const report = JSON.parse(readFileSync(`tmp/cells/${cell}/report-rule.json`, 'utf8'))
	for (const writer of ['grok', 'haiku']) {
		const rows = report[writer]
		console.log(`\n=== ${cell} ${writer}`)
		const tally = {}
		for (const row of rows) {
			const decided = decide(row.text, cells.RECIPES, vocabulary)
			for (const [field, why] of Object.entries(decided.why.fields ?? {})) {
				if (!decided.asks.includes(field)) continue
				const key = String(why).split(/[ :]/)[0]
				tally[key] = (tally[key] ?? 0) + 1
			}
		}
		console.log('ask reasons', JSON.stringify(Object.entries(tally).sort((a, b) => b[1] - a[1])))
		const fields = {}
		const samples = {}
		for (const row of rows.filter((one) => one.outcome === 'silent')) {
			for (const one of row.wrong ?? []) {
				const key = `${row.recipe}.${one.field} ${one.cause}`
				fields[key] = (fields[key] ?? 0) + 1
				samples[key] ??= `${row.id} | ${row.text.slice(0, 170)} | want ${one.expected} got ${one.got}`
			}
		}
		console.log('silent fields', JSON.stringify(Object.entries(fields).sort((a, b) => b[1] - a[1])))
		for (const [key, value] of Object.entries(samples)) console.log(`  [${key}] ${value}`)
		if (cell === 'c3') {
			for (const shape of ['old-then-new', 'new-then-old', 'self-correction', 'comparison']) {
				const shaped = rows.filter((row) => row.facts.some((fact) => fact.shape === shape))
				const field = (row) => row.facts.find((fact) => fact.shape === shape)
				const onField = shaped.map((row) => {
					const fact = field(row)
					if (row.ambiguities?.includes(fact.field) || row.recipeId === undefined) return 'asked'
					const got = row.subject?.[fact.field]
					return Object.is(got, fact.value) ? 'current' : Object.is(got, fact.previous) ? 'previous' : 'other'
				})
				const count = (name) => onField.filter((one) => one === name).length
				console.log(`  ${shape.padEnd(16)} on the corrected field: current ${count('current')}, asked ${count('asked')}, took the previous ${count('previous')}, other ${count('other')}`)
			}
		}
	}
}
