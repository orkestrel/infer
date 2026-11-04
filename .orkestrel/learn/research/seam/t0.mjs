// T0: the frozen rule, no edits. Aliases reach it as data through its recipes argument, and every reading here is
// post-processing of its output. Run: node tmp/t0/t0.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import { assign, decide, read } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

const WRITERS = ['grok', 'haiku']
const load = (folder, writer) =>
	new Map(
		readFileSync(`${folder}/out-${writer}.jsonl`, 'utf8')
			.split(/\r?\n/)
			.filter((row) => row.trim() !== '')
			.map((row) => {
				const parsed = JSON.parse(row)
				return [parsed.id, parsed.text]
			}),
	)
const corpus = (folder) => {
	const truth = JSON.parse(readFileSync(`${folder}/truth.json`, 'utf8'))
	return Object.fromEntries(WRITERS.map((writer) => {
		const texts = load(folder, writer)
		return [writer, truth.map((entry) => ({ entry, text: texts.get(entry.id) }))]
	}))
}
const C1 = corpus('tmp/cells/c1')
const R1 = corpus('tmp/r1')
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const VOCABULARY3 = { actions: cells.ACTIONS, domains: cells.DOMAINS }
const VOCABULARY9 = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }

// One message under one recipe set, read by the draft's definitions.
function evaluate(row, recipes, vocabulary, leftoverAdvisory) {
	const { entry, text } = row
	const spec = SPECS.get(entry.recipe)
	const decided = decide(text, recipes, vocabulary)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	if (decided.recipe === undefined) return { outcome: 'blocking', recipeAsk: true, reasons: {}, wrong: [], chosen: undefined }
	if (decided.recipe !== entry.recipe) {
		const blocked = decided.asks.some((field) => !leftoverAdvisory || decided.why.fields[field] !== 'leftover')
		return { outcome: blocked ? 'blocking' : 'silent', wrongRecipe: true, reasons: decided.why.fields, wrong: [], chosen: decided.recipe }
	}
	const chosen = recipes.find((recipe) => recipe.id === decided.recipe)
	const unclaimed = assign(read(text), chosen, vocabulary).leftovers.map((number) => number.value)
	const reasons = decided.why.fields
	const wrong = []
	let blocking = 0
	let advisory = 0
	let advisoryReal = 0
	for (const field of spec.fields) {
		const reason = decided.asks.includes(field.entity) ? reasons[field.entity] : undefined
		const expected = given.has(field.entity) ? given.get(field.entity) : field.default
		if (reason !== undefined && (!leftoverAdvisory || reason !== 'leftover')) {
			blocking += 1
			continue
		}
		// A doubted default stands in subject at its default, as the draft states.
		const value = reason === 'leftover' ? field.default : decided.subject[field.entity]
		const right = Object.is(value, expected)
		if (reason === 'leftover') {
			advisory += 1
			if (!right) advisoryReal += 1
			continue
		}
		if (!right) {
			wrong.push({
				field: field.entity,
				expected,
				value,
				kind: value === undefined || Object.is(value, field.default) ? 'default' : 'value',
				unclaimedTrue: expected !== undefined && unclaimed.includes(expected),
			})
		}
	}
	const outcome = wrong.length > 0 ? 'silent' : blocking > 0 ? 'blocking' : advisory > 0 ? 'advisory' : 'right'
	return { outcome, blocking, advisory, advisoryReal, wrong, reasons: Object.fromEntries(decided.asks.map((field) => [field, reasons[field]])), chosen: decided.recipe }
}

function summarize(rows) {
	const count = (name) => rows.filter((row) => row.result.outcome === name).length
	const silent = rows.filter((row) => row.result.outcome === 'silent')
	return {
		n: rows.length,
		right: count('right'),
		blocking: count('blocking'),
		advisory: count('advisory'),
		advisoryNeedless: rows.filter((row) => row.result.outcome === 'advisory' && row.result.advisoryReal === 0).length,
		advisoryReal: rows.filter((row) => row.result.outcome === 'advisory' && row.result.advisoryReal > 0).length,
		silent: silent.length,
		silentNamedByUnclaimed: silent.filter((row) => (row.result.wrong ?? []).length > 0 && row.result.wrong.every((one) => one.unclaimedTrue)).length,
		wrongValueFields: rows.flatMap((row) => row.result.wrong ?? []).filter((one) => one.kind === 'value').length,
		wrongRecipe: rows.filter((row) => row.result.wrongRecipe).length,
	}
}
const pct = (a, b) => `${a} (${((a / Math.max(1, b)) * 100).toFixed(1)}%)`
function line(label, rows) {
	const s = summarize(rows)
	return `${label.padEnd(26)} ${String(s.n).padStart(4)} | right ${pct(s.right, s.n).padEnd(11)} | blocking ${pct(s.blocking, s.n).padEnd(11)} | advisory ${pct(s.advisory, s.n).padEnd(11)} [needless ${s.advisoryNeedless}, real ${s.advisoryReal}] | silent ${pct(s.silent, s.n).padEnd(10)} [true value unclaimed ${s.silentNamedByUnclaimed}, wrong-value fields ${s.wrongValueFields}, wrong recipe ${s.wrongRecipe}]`
}

function run(corpusRows, recipes, vocabulary, leftoverAdvisory) {
	return Object.fromEntries(WRITERS.map((writer) => [writer, corpusRows[writer].map((row) => ({ ...row, result: evaluate(row, recipes, vocabulary, leftoverAdvisory) }))]))
}

function report(title, results, spec) {
	console.log(`\n### ${title}`)
	for (const writer of WRITERS) {
		const rows = results[writer]
		const clear = rows.filter((row) => row.entry.dropped === null)
		console.log(line(`${writer} all`, rows))
		console.log(line(`${writer} nothing dropped`, clear))
		if (spec) {
			for (const id of spec) console.log(line(`  ${id}, nothing dropped`, clear.filter((row) => row.entry.recipe === id)))
		}
	}
}

function census(results, recipes) {
	for (const writer of WRITERS) {
		const rows = results[writer]
		const reasons = {}
		const byRecipe = {}
		const byField = {}
		let recipeAsks = 0
		for (const row of rows) {
			if (row.result.recipeAsk) recipeAsks += 1
			for (const [field, reason] of Object.entries(row.result.reasons ?? {})) {
				const name = String(reason)
				reasons[name] = (reasons[name] ?? 0) + 1
				const r = `${row.entry.recipe}`
				byRecipe[r] ??= {}
				byRecipe[r][name] = (byRecipe[r][name] ?? 0) + 1
				const f = `${row.entry.recipe}.${field}`
				byField[f] ??= {}
				byField[f][name] = (byField[f][name] ?? 0) + 1
			}
		}
		console.log(`${writer}: fields asked ${JSON.stringify(Object.entries(reasons).sort((a, b) => b[1] - a[1]))}; recipe not chosen ${recipeAsks}`)
		for (const recipe of recipes) console.log(`  ${recipe.padEnd(9)} ${JSON.stringify(Object.entries(byRecipe[recipe] ?? {}).sort((a, b) => b[1] - a[1]))}`)
		for (const [field, value] of Object.entries(byField).sort()) console.log(`    ${field.padEnd(22)} ${JSON.stringify(Object.entries(value).sort((a, b) => b[1] - a[1]))}`)
	}
}

// ---- Check: with leftover blocking, this must reproduce the rule's step 2 table exactly.
const ids = ['solar', 'printing', 'campaign']
const asScored = run(C1, cells.RECIPES, VOCABULARY3, false)
console.log('=== check: leftover blocking, authored aliases, against the scored table (Grok 21, 80, 19; Haiku 27, 72, 21)')
for (const writer of WRITERS) {
	const s = summarize(asScored[writer])
	console.log(`${writer}: right ${s.right}, asked ${s.blocking + s.advisory}, silent ${s.silent}`)
}

// ---- Item 1: the census.
console.log('\n=== item 1: reasons over c1 asks, authored aliases, by writer, recipe, and field')
census(asScored, ids)

// ---- Item 2: leftover advisory.
const advisory = run(C1, cells.RECIPES, VOCABULARY3, true)
report('item 2: leftover advisory, authored aliases, c1', advisory, ids)
const silentFields = {}
for (const writer of WRITERS) {
	for (const row of advisory[writer]) {
		for (const one of row.result.wrong ?? []) {
			const key = `${writer} ${row.entry.recipe}.${one.field} ${one.kind}${one.unclaimedTrue ? ' true-value-unclaimed' : ''}`
			silentFields[key] = (silentFields[key] ?? 0) + 1
		}
	}
}
console.log('silent fields under the new definition', JSON.stringify(Object.entries(silentFields).sort((a, b) => b[1] - a[1])))
report('item 2 beside: leftover advisory, authored aliases, R1 (flattered)', run(R1, r1.RECIPES, { actions: r1.ACTIONS, domains: r1.DOMAINS }, true))

// ---- Item 3: alias lists as data.
const STOP = new Set('a an the at of for per on in to is it its are be was were and or with by from my our i we you your me us this that these those each every total about over under into as so if do does did can could would will shall should may might must have has had get got need needs want wants please just only also still all any some no not but then than there here what whats how much many much who when where why which on off up out'.split(' '))
const NUMBERISH = /^[\d$,.%]+$/

function tokensOf(text) {
	return [...text.toLowerCase().matchAll(/\$?\d[\d,]*(?:\.\d+)?%?|[a-z]+(?:'[a-z]+)?|[^\sa-z\d]/g)].map((match) => match[0])
}
const parse = (token) => Number(token.replace(/[$,%]/g, ''))

// Phrases of one to three words touching each number, on either side, stopping at punctuation or another number.
function phrasesAround(tokens, index) {
	const out = []
	const isWord = (token) => token !== undefined && /^[a-z]/.test(token)
	for (let length = 1; length <= 3; length += 1) {
		const after = tokens.slice(index + 1, index + 1 + length)
		if (after.length === length && after.every(isWord)) out.push(after.join(' '))
		const before = tokens.slice(Math.max(0, index - length), index)
		if (before.length === length && before.every(isWord)) out.push(before.join(' '))
	}
	return out
}

// The oracle: every phrase touching a field's true number that never touches another field's number or an incidental one.
function buildOracle(writers) {
	const counts = new Map()
	const impure = new Map()
	for (const writer of writers) {
		for (const { entry, text } of C1[writer]) {
			const tokens = tokensOf(text)
			tokens.forEach((token, index) => {
				if (!NUMBERISH.test(token) || !/\d/.test(token)) return
				const value = parse(token)
				const owners = entry.facts.filter((fact) => fact.value === value)
				for (const phrase of phrasesAround(tokens, index)) {
					if (phrase.split(' ').every((word) => STOP.has(word))) continue
					if (owners.length === 1) {
						const key = `${entry.recipe}.${owners[0].field}`
						const map = counts.get(key) ?? new Map()
						map.set(phrase, (map.get(phrase) ?? 0) + 1)
						counts.set(key, map)
					}
					// A phrase touching an unrelated number or a different field's number marks it against every other field.
					const seen = impure.get(entry.recipe) ?? new Map()
					const fields = seen.get(phrase) ?? new Set()
					// Two facts sharing a value say nothing about whose phrase this is, so that touch marks nobody.
					if (owners.length === 0) fields.add('(incidental)')
					else if (owners.length === 1) fields.add(owners[0].field)
					seen.set(phrase, fields)
					impure.set(entry.recipe, seen)
				}
			})
		}
	}
	const oracle = {}
	for (const [key, map] of counts) {
		const [recipe, field] = key.split('.')
		const seen = impure.get(recipe)
		const pure = [...map.entries()].filter(([phrase]) => {
			const fields = seen.get(phrase)
			return fields.size === 1 && fields.has(field)
		})
		oracle[key] = pure.sort((a, b) => b[1] - a[1] || a[0].length - b[0].length).map(([phrase, count]) => ({ phrase, count }))
	}
	return oracle
}

function withAliases(recipes, choose) {
	return recipes.map((recipe) => ({
		...recipe,
		mappings: recipe.mappings.map((mapping) => ({ ...mapping, aliases: choose(recipe.id, mapping) })),
	}))
}

const oracleBoth = buildOracle(WRITERS)
const oracleOf = { grok: buildOracle(['grok']), haiku: buildOracle(['haiku']) }
const corpusWords = (oracle, cap) => (id, mapping) => {
	const words = (oracle[`${id}.${mapping.field}`] ?? []).map((one) => one.phrase)
	return [...new Set([...mapping.aliases, ...(cap === undefined ? words : words.slice(0, cap))])]
}
const VARIANTS = {
	'floor: entity names only': withAliases(cells.RECIPES, () => []),
	'authored aliases': cells.RECIPES,
	'oracle, top 8 per field': withAliases(cells.RECIPES, corpusWords(oracleBoth, 8)),
	'oracle, uncapped': withAliases(cells.RECIPES, corpusWords(oracleBoth)),
}
console.log('\n=== item 3: oracle alias list sizes and the top words per field')
for (const [key, list] of Object.entries(oracleBoth)) console.log(`  ${key.padEnd(22)} ${String(list.length).padStart(3)} pure phrases; top: ${list.slice(0, 6).map((one) => `${one.phrase} ${one.count}`).join(', ')}`)

for (const [name, recipes] of Object.entries(VARIANTS)) {
	const results = run(C1, recipes, VOCABULARY3, true)
	report(`item 3: ${name}, leftover advisory, 3 recipes held`, results, ids)
	const blockingFields = {}
	for (const writer of WRITERS) {
		for (const row of results[writer]) {
			if (row.entry.dropped !== null) continue
			for (const [field, reason] of Object.entries(row.result.reasons ?? {})) {
				if (reason === 'leftover') continue
				const key = `${row.entry.recipe}.${field}`
				blockingFields[key] ??= { grok: 0, haiku: 0, reasons: {} }
				blockingFields[key][writer] += 1
				blockingFields[key].reasons[reason] = (blockingFields[key].reasons[reason] ?? 0) + 1
			}
		}
	}
	console.log('  blocking by field, nothing dropped, Grok then Haiku:')
	for (const [key, value] of Object.entries(blockingFields).sort()) console.log(`    ${key.padEnd(22)} ${String(value.grok).padStart(3)} ${String(value.haiku).padStart(3)}  ${JSON.stringify(value.reasons)}`)
	const asBlocking = run(C1, recipes, VOCABULARY3, false)
	console.log('  with leftover still blocking, nothing dropped:', WRITERS.map((writer) => {
		const s = summarize(asBlocking[writer].filter((row) => row.entry.dropped === null))
		return `${writer} asked ${pct(s.blocking + s.advisory, s.n)}, silent ${s.silent}`
	}).join('; '))
	// False fires: all 9 recipes held, on c1's messages and on R1's, whose recipes these aliases were not written for.
	const nine = [...r1.RECIPES, ...recipes]
	const onC1 = run(C1, nine, VOCABULARY9, true)
	const onR1 = run(R1, nine, VOCABULARY9, true)
	const baseR1 = run(R1, r1.RECIPES, { actions: r1.ACTIONS, domains: r1.DOMAINS }, true)
	console.log('  false fires, 9 recipes held:', WRITERS.map((writer) => {
		const c = summarize(onC1[writer])
		const r = summarize(onR1[writer])
		const b = summarize(baseR1[writer])
		const taken = onR1[writer].filter((row) => ids.includes(row.result.chosen)).length
		return `${writer}: c1 wrong recipe ${c.wrongRecipe}, c1 recipe not chosen ${onC1[writer].filter((row) => row.result.recipeAsk).length}; R1 messages taken by a c1 recipe ${taken}, R1 silent ${r.silent} (6 recipes ${b.silent}), R1 blocking ${r.blocking} (6 recipes ${b.blocking})`
	}).join(' | '))
}

// Off-diagonal: aliases from the other writer's words only, the nearest thing to T1's reading.
console.log('\n=== item 3 beside: oracle built from the other writer only, read on this writer')
console.log('list sizes by writer:', WRITERS.map((writer) => `${writer} ${Object.values(oracleOf[writer]).reduce((sum, list) => sum + list.length, 0)} phrases over ${Object.keys(oracleOf[writer]).length} fields`).join('; '))
console.log('impressions words by writer:', WRITERS.map((writer) => `${writer}: ${(oracleOf[writer]['campaign.impressions'] ?? []).slice(0, 5).map((one) => `${one.phrase} ${one.count}`).join(', ')}`).join(' | '))
for (const writer of WRITERS) {
	const other = writer === 'grok' ? 'haiku' : 'grok'
	for (const [label, cap] of [['uncapped', undefined], ['top 8', 8]]) {
		const recipes = withAliases(cells.RECIPES, corpusWords(oracleOf[other], cap))
		const rows = C1[writer].map((row) => ({ ...row, result: evaluate(row, recipes, VOCABULARY3, true) }))
		console.log(line(`${writer}, ${label}, none drop`, rows.filter((row) => row.entry.dropped === null)))
		for (const id of ids) console.log(line(`  ${id}`, rows.filter((row) => row.entry.dropped === null && row.entry.recipe === id)))
		const blocked = {}
		for (const row of rows.filter((one) => one.entry.dropped === null)) {
			for (const [field, reason] of Object.entries(row.result.reasons ?? {})) {
				if (reason === 'leftover') continue
				const key = `${row.entry.recipe}.${field} ${reason}`
				blocked[key] = (blocked[key] ?? 0) + 1
			}
		}
		console.log('  blocking reasons', JSON.stringify(Object.entries(blocked).sort((a, b) => b[1] - a[1]).slice(0, 8)))
	}
}
writeFileSync('tmp/t0/oracle.json', JSON.stringify(oracleBoth, null, 1))
