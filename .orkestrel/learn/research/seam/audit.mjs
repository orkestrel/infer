// Audits R1's score: the fairest subset, how confident the wrong values were, and rows to read by hand.
import { readFileSync } from 'node:fs'
import { assignEntities } from '@orkestrel/interpret'
import { DOMAINS, ACTIONS } from './recipes.mjs'

const report = JSON.parse(readFileSync('tmp/r1/report.json', 'utf8'))
const percent = (a, b) => `${a} of ${b} (${((a / Math.max(1, b)) * 100).toFixed(1)}%)`
for (const [writer, rows] of Object.entries(report)) {
	console.log(`\n=== ${writer}`)
	const clean = rows.filter((row) => row.incidental === 0 && row.dropped === null)
	const count = (set, name) => set.filter((row) => row.outcome === name).length
	console.log(`no incidental and nothing dropped: ${clean.length} cases, right ${count(clean, 'right')}, asked ${count(clean, 'asked')}, silent ${count(clean, 'silent')}`)
	const cleanRecipe = clean.filter((row) => row.recipeId === row.recipe)
	console.log(`  of those with the right recipe: ${cleanRecipe.length}, right ${count(cleanRecipe, 'right')}, asked ${count(cleanRecipe, 'asked')}, silent ${count(cleanRecipe, 'silent')}`)
	const silent = rows.filter((row) => row.outcome === 'silent')
	const recipeWrong = silent.filter((row) => row.causes.includes('wrong-recipe'))
	const fieldWrong = silent.filter((row) => !row.causes.includes('wrong-recipe'))
	console.log(`silent ${silent.length}: wrong recipe ${recipeWrong.length}, right recipe with a wrong field ${fieldWrong.length}, of which also asked about another field ${fieldWrong.filter((row) => row.alsoAsked).length}`)
	const high = fieldWrong.filter((row) => row.wrong.some((one) => one.detail === 'keyword' || one.detail === 'alias'))
	const onlyPositional = fieldWrong.filter((row) => row.wrong.every((one) => one.detail === 'positional'))
	const leftOnly = fieldWrong.filter((row) => row.wrong.every((one) => one.detail === undefined || one.detail === 'default'))
	console.log(`  holding a wrong value at confidence 0.9 or 1 (keyword or alias): ${percent(high.length, fieldWrong.length)}`)
	console.log(`  every wrong value positional: ${percent(onlyPositional.length, fieldWrong.length)}`)
	console.log(`  every wrong field merely left at its default or absent: ${percent(leftOnly.length, fieldWrong.length)}`)
	const swapped = fieldWrong.filter((row) =>
		row.wrong.some((one) => row.facts.some((fact) => fact.value === one.got && fact.field !== one.field)),
	)
	const took = fieldWrong.filter((row) =>
		row.wrong.some((one) => one.got !== undefined && !row.facts.some((fact) => fact.value === one.got) && row.numbers.includes(one.got)),
	)
	console.log(`  a wrong value that is another field's true number: ${swapped.length}; an incidental number taken as a field: ${took.length}`)
	const positionalAnywhere = rows.filter((row) => row.mappings?.some((mapping) => mapping.detail === 'positional'))
	console.log(`every case holding any positional value: ${positionalAnywhere.length}, right ${count(positionalAnywhere, 'right')}, silent ${count(positionalAnywhere, 'silent')}`)
	const domainWords = Object.values(DOMAINS).flat()
	const words = (text) => new Set(text.toLowerCase().match(/[a-z0-9']+/g) ?? [])
	const missDomain = rows.filter((row) => row.intent?.domain === undefined && [...words(row.text)].some((word) => domainWords.includes(word)))
	const missAction = rows.filter((row) => row.intent?.action === undefined && [...words(row.text)].some((word) => Object.hasOwn(ACTIONS, word)))
	console.log(`a keyword is in the text but its axis read empty: domain ${missDomain.length}, action ${missAction.length}`)
	for (const row of [...missDomain, ...missAction].slice(0, 3)) console.log(`  e.g. ${row.id}: ${row.text}`)
	const notExtracted = rows.filter((row) => !row.facts.every((fact) => row.numbers.includes(fact.value)))
	for (const row of notExtracted) console.log(`  value not extracted, ${row.id}: ${row.text} | ${JSON.stringify(row.facts.map((fact) => fact.value))} | ${JSON.stringify(row.numbers)}`)
	const digitless = rows.filter((row) => row.numbers.length === 0)
	console.log(`messages with no digit number at all: ${digitless.length}; holding k, m, thousand, million, or a number word: ${rows.filter((row) => /\b\d+(\.\d+)?\s?(k|m|grand|thousand|million)\b|\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|hundred|dozen)\b/i.test(row.text)).length}`)
	const seen = {}
	for (const row of silent) {
		const key = row.causes.includes('wrong-recipe') ? 'wrong-recipe' : row.wrong[0].cause + '/' + row.wrong[0].detail
		seen[key] = (seen[key] ?? 0) + 1
		if (seen[key] > 2) continue
		console.log(`\n[${key}] ${row.id}: ${row.text}`)
		console.log(`  truth ${JSON.stringify(Object.fromEntries(row.facts.map((fact) => [fact.field, fact.value])))} dropped=${row.dropped} incidental=${row.incidental}`)
		console.log(`  subject ${JSON.stringify(row.subject)} recipe=${row.recipeId} asked=${JSON.stringify(row.ambiguities)}`)
	}
}

console.log('\n=== direct checks on assignEntities at the default similarity 0.8')
const map = (entity, aliases) => ({ entity, aliases, field: entity })
const show = (numbers, mappings, text) => JSON.stringify(assignEntities(numbers, mappings, text, 0.8).map((one) => [one.name, one.value, one.provenance.detail, one.confidence]))
console.log('multi-word alias "per head":', show([45, 100], [map('price', ['per head']), map('guests', ['people'])], '45 per head and 100 people'))
console.log('entity word at sentence end:', show([100, 45], [map('guests', []), map('price', [])], 'I have 100 guests. It costs 45 for the price.'))
console.log('alias "per head", reversed order:', show([100, 45], [map('price', ['per head']), map('guests', ['people'])], '100 people at 45 per head'))
console.log('number before its anchor, two fields:', show([300000, 30], [map('amount', []), map('term', [])], '300000 is the amount and 30 is the term'))
console.log('number after its anchor, two fields:', show([300000, 30], [map('amount', []), map('term', [])], 'the amount is 300000 and the term is 30'))
console.log('incidental before the anchors:', show([2019, 300000, 30], [map('amount', []), map('term', [])], 'since 2019 the amount is 300000 and the term is 30'))
console.log('one anchored, one distractor, one absent optional:', show([2019, 300000], [map('amount', []), map('fee', [])], 'back in 2019 the amount is 300000'))
