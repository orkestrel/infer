// T1c's scorer, frozen before any scoring. The frozen rule, no edits, with fitted words as data, same report as T1.
// Development evidence on seen rows, and it claims nothing. Run: node tmp/t1c/t1c.mjs, or with --check for the scorer test alone.
import { readFileSync, writeFileSync } from 'node:fs'
import { assign, decide, read } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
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
const CORPORA = { c1: corpus('tmp/cells/c1'), r1: corpus('tmp/r1') }
const ALL = [...r1.RECIPES, ...cells.RECIPES]
const NINE = { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } }
const THREE = { actions: cells.ACTIONS, domains: cells.DOMAINS }
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const IDS = { c1: cells.RECIPES.map((recipe) => recipe.id), r1: r1.RECIPES.map((recipe) => recipe.id) }
const clear = (rows) => rows.filter((row) => row.entry.dropped === null)

const withLists = (recipes, raw, keep = false) => recipes.map((recipe) => ({
	...recipe,
	mappings: recipe.mappings.map((mapping) => ({
		...mapping,
		aliases: [...new Set([...(keep ? mapping.aliases : []), ...(raw[recipe.id]?.[mapping.field] ?? []).map((alias) => String(alias))])],
	})),
}))

function evaluate({ entry, text }, recipes, vocabulary, leftoverAdvisory) {
	const spec = SPECS.get(entry.recipe)
	const decided = decide(text, recipes, vocabulary)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	if (decided.recipe === undefined) return { outcome: 'blocking', recipeAsk: true, reasons: {}, wrong: [], advisoryWrong: 0 }
	if (decided.recipe !== entry.recipe) {
		const blocked = decided.asks.some((field) => !leftoverAdvisory || decided.why.fields[field] !== 'leftover')
		return { outcome: blocked ? 'blocking' : 'silent', wrongRecipe: true, chosen: decided.recipe, reasons: {}, wrong: [], advisoryWrong: 0 }
	}
	const chosen = recipes.find((recipe) => recipe.id === decided.recipe)
	const unclaimed = assign(read(text), chosen, vocabulary).leftovers.map((number) => number.value)
	const wrong = []
	const reasons = {}
	let blocking = 0
	let advisory = 0
	let advisoryWrong = 0
	for (const field of spec.fields) {
		const reason = decided.asks.includes(field.entity) ? decided.why.fields[field.entity] : undefined
		const expected = given.has(field.entity) ? given.get(field.entity) : field.default
		if (reason !== undefined) reasons[field.entity] = reason
		if (reason !== undefined && (!leftoverAdvisory || reason !== 'leftover')) {
			blocking += 1
			continue
		}
		const value = reason === 'leftover' ? field.default : decided.subject[field.entity]
		const right = Object.is(value, expected)
		if (reason === 'leftover') {
			advisory += 1
			if (!right) advisoryWrong += 1
			continue
		}
		if (!right) wrong.push({ field: field.entity, kind: value === undefined || Object.is(value, field.default) ? 'default' : 'value', fitsNamed: expected !== undefined && unclaimed.includes(expected) })
	}
	return { outcome: wrong.length > 0 ? 'silent' : blocking > 0 ? 'blocking' : advisory > 0 ? 'advisory' : 'right', reasons, wrong, advisoryWrong }
}

const score = (rows, recipes, vocabulary, advisory = true) => rows.map((row) => ({ ...row, result: evaluate(row, recipes, vocabulary, advisory) }))
function summarize(rows) {
	const count = (name) => rows.filter((row) => row.result.outcome === name).length
	const silent = rows.filter((row) => row.result.outcome === 'silent')
	return {
		n: rows.length,
		right: count('right'),
		blocking: count('blocking'),
		advisory: count('advisory'),
		advisoryReal: rows.filter((row) => row.result.outcome === 'advisory' && row.result.advisoryWrong > 0).length,
		silent: silent.length,
		fitsNamed: silent.filter((row) => row.result.wrong.length > 0 && row.result.wrong.every((one) => one.fitsNamed)).length,
		wrongInSubject: rows.filter((row) => row.result.wrong.length > 0 || row.result.advisoryWrong > 0 || row.result.wrongRecipe === true).length,
		valueFields: rows.flatMap((row) => row.result.wrong).filter((one) => one.kind === 'value').length,
		wrongRecipe: rows.filter((row) => row.result.wrongRecipe).length,
		recipeAsk: rows.filter((row) => row.result.recipeAsk).length,
		conflicts: rows.filter((row) => Object.values(row.result.reasons).includes('conflict')).length,
	}
}
const pct = (a, b) => `${a} (${((a / Math.max(1, b)) * 100).toFixed(1)}%)`
function line(label, rows) {
	const s = summarize(rows)
	return `${label.padEnd(36)} ${String(s.n).padStart(3)} | right ${pct(s.right, s.n).padEnd(11)} | blocking ${pct(s.blocking, s.n).padEnd(11)} | advisory ${String(s.advisory).padStart(3)} [real ${s.advisoryReal}] | silent ${String(s.silent).padStart(3)} [fits-named ${s.fitsNamed}, value fields ${s.valueFields}] | wrong in subject ${String(s.wrongInSubject).padStart(3)} | conflict msgs ${String(s.conflicts).padStart(2)} | wrong recipe ${s.wrongRecipe}, no recipe ${s.recipeAsk}`
}
function byField(rows) {
	const table = {}
	for (const row of rows) {
		for (const [field, reason] of Object.entries(row.result.reasons)) {
			if (reason === 'leftover') continue
			table[`${row.entry.recipe}.${field} ${reason}`] = (table[`${row.entry.recipe}.${field} ${reason}`] ?? 0) + 1
		}
		for (const one of row.result.wrong) table[`${row.entry.recipe}.${one.field} SILENT ${one.kind}`] = (table[`${row.entry.recipe}.${one.field} SILENT ${one.kind}`] ?? 0) + 1
	}
	return Object.entries(table).sort((a, b) => b[1] - a[1]).map(([key, value]) => `${key} ${value}`).join(' | ')
}
function falseFires(label, recipes) {
	for (const corpusName of ['c1', 'r1']) {
		for (const writer of WRITERS) {
			const rows = score(CORPORA[corpusName][writer], recipes, NINE)
			const mistaken = {}
			for (const row of rows.filter((one) => one.result.wrongRecipe)) mistaken[`${row.entry.recipe} -> ${row.result.chosen}`] = (mistaken[`${row.entry.recipe} -> ${row.result.chosen}`] ?? 0) + 1
			const s = summarize(rows)
			console.log(`  ${label}, ${corpusName}, ${writer}: wrong recipe ${s.wrongRecipe} ${JSON.stringify(mistaken)}, no recipe ${s.recipeAsk}, of ${s.n}`)
		}
	}
}
const trainRows = (writer) => [...clear(CORPORA.c1[writer]), ...clear(CORPORA.r1[writer])]
const sizes = (raw) => {
	const lists = ALL.flatMap((recipe) => recipe.mappings.map((mapping) => raw[recipe.id]?.[mapping.field] ?? []))
	return `${lists.reduce((sum, list) => sum + list.length, 0)} words, ${lists.filter((list) => list.length === 0).length} of ${lists.length} fields empty`
}

// ---- Scorer test: T1's lists must read T1's figures, on c1 38.1 and 48.5 percent, on R1 20.8 and 12.2.
console.log('=== scorer test: T1 lists, 9 held, nothing dropped, off the diagonal')
for (const [lane, writer] of [['grok', 'haiku'], ['haiku', 'grok']]) {
	const recipes = withLists(ALL, JSON.parse(readFileSync(`tmp/t1/lanes/out-${lane}.json`, 'utf8')))
	for (const corpusName of ['c1', 'r1']) console.log(line(`${lane} lane, ${writer} writer, ${corpusName}`, clear(score(CORPORA[corpusName][writer], recipes, NINE))))
}
console.log('fit runs:', WRITERS.map((writer) => `${writer} ${sizes(fit(trainRows(writer), ALL))}`).join('; '))
if (process.argv.includes('--check')) process.exit(0)

// ---- References, the bar's comparison.
console.log('\n=== references: c1 and R1, nothing dropped, 9 held, leftover advisory')
const authoredSilent = {}
for (const writer of WRITERS) {
	for (const corpusName of ['c1', 'r1']) console.log(line(`authored, ${writer}, ${corpusName}`, clear(score(CORPORA[corpusName][writer], ALL, NINE))))
	authoredSilent[writer] = summarize(clear(score(CORPORA.c1[writer], ALL, NINE))).silent
	console.log(line(`floor, ${writer}, c1`, clear(score(CORPORA.c1[writer], withLists(ALL, {}), NINE))))
}

// ---- The method, trained on all of one writer's clean rows.
const fitted = Object.fromEntries(WRITERS.map((writer) => [writer, fit(trainRows(writer), ALL)]))
for (const writer of WRITERS) writeFileSync(`tmp/t1c/lists-${writer}.json`, JSON.stringify(fitted[writer], null, 1))
const verdict = []
for (const trained of WRITERS) {
	const recipes = withLists(ALL, fitted[trained])
	console.log(`\n=== trained on ${trained}: ${sizes(fitted[trained])}`)
	for (const corpusName of ['c1', 'r1']) {
		for (const writer of WRITERS) {
			const side = writer === trained ? 'on, the rows it trained on' : 'OFF'
			const rows = clear(score(CORPORA[corpusName][writer], recipes, NINE))
			console.log(line(`${corpusName}, ${writer} writer, ${side}`, rows))
			const old = summarize(clear(score(CORPORA[corpusName][writer], recipes, NINE, false)))
			console.log(`    old definition, leftover blocking: asked ${pct(old.blocking + old.advisory, old.n)}, silent ${old.silent}, right ${old.right}`)
			for (const id of IDS[corpusName]) console.log(line(`  ${id}`, rows.filter((row) => row.entry.recipe === id)))
			if (writer !== trained) console.log(`    by field: ${byField(rows)}`)
			if (corpusName === 'c1' && writer !== trained) verdict.push({ trained, writer, blocking: summarize(rows).blocking / rows.length, silent: summarize(rows).silent })
		}
	}
	console.log('--- false fires, 9 held, all messages')
	falseFires(`trained on ${trained}`, recipes)
}
const worst = Math.max(...verdict.map((one) => one.blocking))
const silentOk = verdict.every((one) => one.silent <= authoredSilent[one.writer])
console.log(`\n=== the bar: off-diagonal worst voice at most 35% blocking on c1, silent no higher than authored ${JSON.stringify(authoredSilent)}`)
console.log(`${verdict.map((one) => `trained on ${one.trained}, read on ${one.writer}: ${(one.blocking * 100).toFixed(1)}% blocking, silent ${one.silent}`).join('; ')} -> worst ${(worst * 100).toFixed(1)}%, silent no higher ${silentOk}, bar ${worst <= 0.35 && silentOk ? 'MET' : 'MISSED'}`)

// ---- The curve: few examples per recipe, three evenly spaced draws, read only on the other writer's rows from other cases.
function draw(rows, size, shift) {
	const cases = rows.filter((row) => row.entry.dropped === null)
	const moved = [...cases.slice(shift % cases.length), ...cases.slice(0, shift % cases.length)]
	return Array.from({ length: Math.min(size, moved.length) }, (_, index) => moved[Math.floor((index * moved.length) / Math.min(size, moved.length))])
}
console.log('\n=== the curve: trained on N clean messages per recipe, read on the other writer, on cases not trained on, 9 held')
for (const size of [5, 10, 20]) {
	for (const shift of [0, 11, 22]) {
		for (const trained of WRITERS) {
			const writer = trained === 'grok' ? 'haiku' : 'grok'
			const picked = ALL.flatMap((recipe) => {
				const corpusName = IDS.c1.includes(recipe.id) ? 'c1' : 'r1'
				return draw(CORPORA[corpusName][trained].filter((row) => row.entry.recipe === recipe.id), size, shift)
			})
			const ids = new Set(picked.map((row) => row.entry.id))
			const raw = fit(picked, ALL)
			const recipes = withLists(ALL, raw)
			for (const corpusName of ['c1', 'r1']) {
				const rows = clear(score(CORPORA[corpusName][writer].filter((row) => !ids.has(row.entry.id)), recipes, NINE))
				console.log(line(`N ${size}, draw ${shift}, ${trained} to ${writer}, ${corpusName}`, rows))
				if (size === 10 && shift === 0 && corpusName === 'c1') console.log(`    by field: ${byField(rows)}`)
			}
		}
	}
}

// ---- Leak readings. Both writers saw the same field descriptions and task, so words they share may be the brief's and not people's.
const wordsOf = (text) => read(text).tokens.filter((token) => token.kind === 'word').map((token) => token.w).filter((word) => !STOP.has(word))
const OWN = new Map([...SPECS.values()].flatMap((spec) => spec.fields.map((field) => [`${spec.id}.${field.entity}`, new Set(wordsOf(field.describe))])))
const WHOLE = new Map([...SPECS.values()].map((spec) => [spec.id, new Set([...wordsOf(spec.task), ...spec.fields.flatMap((field) => wordsOf(field.describe))])]))
const excludeOwn = (id, field) => OWN.get(`${id}.${field}`)
const excludeWhole = (id) => WHOLE.get(id)
console.log('\n=== leak: how many kept words hold a word from the writers\' brief')
for (const trained of WRITERS) {
	for (const [corpusName, ids] of Object.entries(IDS)) {
		const kept = ids.flatMap((id) => Object.entries(fitted[trained][id]).flatMap(([field, list]) => list.map((phrase) => ({ id, field, words: phrase.split(' ') }))))
		const own = kept.filter((one) => one.words.some((word) => OWN.get(`${one.id}.${one.field}`).has(word))).length
		const whole = kept.filter((one) => one.words.some((word) => WHOLE.get(one.id).has(word))).length
		console.log(`trained on ${trained}, ${corpusName}: ${kept.length} kept, ${own} hold a word of the field's own description, ${whole} hold a word of any description or the task`)
	}
}
const VARIANTS = [
	['no word from the field\'s own description', { exclude: excludeOwn }],
	['no word from any description or the task', { exclude: excludeWhole }],
	['window 1', { window: 1 }],
	['window 5', { window: 5 }],
	['window 3, touching the number only', { touch: true }],
]
for (const [name, options] of VARIANTS) {
	console.log(`\n--- ${name}: off the diagonal, nothing dropped, 9 held`)
	for (const trained of WRITERS) {
		const writer = trained === 'grok' ? 'haiku' : 'grok'
		const recipes = withLists(ALL, fit(trainRows(trained), ALL, options))
		for (const corpusName of ['c1', 'r1']) {
			const rows = clear(score(CORPORA[corpusName][writer], recipes, NINE))
			console.log(line(`${trained} to ${writer}, ${corpusName}`, rows))
			if (corpusName === 'c1') console.log(`    by field: ${byField(rows)}`)
		}
	}
}

// ---- T0's generosity: T0 added its words to the authored aliases and held 3 recipes. Its builder is copied here unchanged.
function t0Tokens(text) {
	return [...text.toLowerCase().matchAll(/\$?\d[\d,]*(?:\.\d+)?%?|[a-z]+(?:'[a-z]+)?|[^\sa-z\d]/g)].map((match) => match[0])
}
function t0Phrases(tokens, index) {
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
function t0Build(writer) {
	const counts = new Map()
	const impure = new Map()
	for (const { entry, text } of CORPORA.c1[writer]) {
		const tokens = t0Tokens(text)
		tokens.forEach((token, index) => {
			if (!/^[\d$,.%]+$/.test(token) || !/\d/.test(token)) return
			const value = Number(token.replace(/[$,%]/g, ''))
			const owners = entry.facts.filter((fact) => fact.value === value)
			for (const phrase of t0Phrases(tokens, index)) {
				if (phrase.split(' ').every((word) => STOP.has(word))) continue
				if (owners.length === 1) {
					const key = `${entry.recipe}.${owners[0].field}`
					const map = counts.get(key) ?? new Map()
					map.set(phrase, (map.get(phrase) ?? 0) + 1)
					counts.set(key, map)
				}
				const seen = impure.get(entry.recipe) ?? new Map()
				const fields = seen.get(phrase) ?? new Set()
				if (owners.length === 0) fields.add('(incidental)')
				else if (owners.length === 1) fields.add(owners[0].field)
				seen.set(phrase, fields)
				impure.set(entry.recipe, seen)
			}
		})
	}
	const raw = {}
	for (const [key, map] of counts) {
		const [recipe, field] = key.split('.')
		const pure = [...map.entries()].filter(([phrase]) => {
			const fields = impure.get(recipe).get(phrase)
			return fields.size === 1 && fields.has(field)
		}).sort((a, b) => b[1] - a[1] || a[0].length - b[0].length)
		raw[recipe] ??= {}
		raw[recipe][field] = pure.slice(0, 8).map(([phrase]) => phrase)
	}
	return raw
}
console.log('\n=== T0 beside the method, off the diagonal on c1, nothing dropped. T0 read 11.3 and 40.2 percent')
for (const trained of WRITERS) {
	const writer = trained === 'grok' ? 'haiku' : 'grok'
	const rows = clear(CORPORA.c1[writer])
	const t0 = t0Build(trained)
	const readings = [
		['T0 as it ran: its words and authored, 3 held', withLists(cells.RECIPES, t0, true), THREE],
		['T0 words alone, 3 held', withLists(cells.RECIPES, t0), THREE],
		['T0 words alone, 9 held', withLists(ALL, t0), NINE],
		['method words and authored, 3 held', withLists(cells.RECIPES, fitted[trained], true), THREE],
		['method words alone, 3 held', withLists(cells.RECIPES, fitted[trained]), THREE],
		['method words and authored, 9 held', withLists(ALL, fitted[trained], true), NINE],
	]
	for (const [name, recipes, vocabulary] of readings) console.log(line(`${trained} to ${writer}: ${name}`.padEnd(66), score(rows, recipes, vocabulary)))
}
