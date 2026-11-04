// T1: the frozen rule, no edits, with each lane's aliases as data. Run: node tmp/t1/t1.mjs
// Written and frozen before either lane ran. A blocking ask is any ask but `leftover`, which is read both ways.
import { readFileSync, writeFileSync } from 'node:fs'
import { assign, decide, read } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

const WRITERS = ['grok', 'haiku']
const LANES = ['grok', 'haiku']
const CAP = 8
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
const SPECS = new Map([...r1.SPECS, ...cells.SPECS].map((spec) => [spec.id, spec]))
const VOCABULARY = {
	own: { c1: { actions: cells.ACTIONS, domains: cells.DOMAINS }, r1: { actions: r1.ACTIONS, domains: r1.DOMAINS } },
	nine: { actions: { ...r1.ACTIONS, ...cells.ACTIONS }, domains: { ...r1.DOMAINS, ...cells.DOMAINS } },
}
const ALL = [...r1.RECIPES, ...cells.RECIPES]
const C1_IDS = cells.RECIPES.map((recipe) => recipe.id)
const R1_IDS = r1.RECIPES.map((recipe) => recipe.id)

function loadLane(lane) {
	const raw = JSON.parse(readFileSync(`tmp/t1/lanes/out-${lane}.json`, 'utf8'))
	const notes = { fields: 0, aliases: 0, overCap: [], missing: [], unknown: [] }
	for (const recipe of ALL) {
		for (const mapping of recipe.mappings) {
			const list = raw[recipe.id]?.[mapping.field]
			if (!Array.isArray(list)) notes.missing.push(`${recipe.id}.${mapping.field}`)
			else {
				notes.fields += 1
				notes.aliases += list.length
				if (list.length > CAP) notes.overCap.push(`${recipe.id}.${mapping.field} ${list.length}`)
			}
		}
	}
	for (const [id, fields] of Object.entries(raw)) {
		const recipe = ALL.find((one) => one.id === id)
		if (recipe === undefined) notes.unknown.push(id)
		else for (const field of Object.keys(fields)) if (!recipe.mappings.some((mapping) => mapping.field === field)) notes.unknown.push(`${id}.${field}`)
	}
	return { raw, notes }
}

function withLane(recipes, raw) {
	return recipes.map((recipe) => ({
		...recipe,
		mappings: recipe.mappings.map((mapping) => ({
			...mapping,
			// A list over the cap is cut at the cap and reported, since the cap is a design requirement.
			aliases: (raw[recipe.id]?.[mapping.field] ?? []).slice(0, CAP).map((alias) => String(alias)),
		})),
	}))
}

// One message. `leftoverAdvisory` decides whether a `leftover` doubt blocks or stands as advice.
function evaluate({ entry, text }, recipes, vocabulary, leftoverAdvisory) {
	const spec = SPECS.get(entry.recipe)
	const decided = decide(text, recipes, vocabulary)
	const given = new Map(entry.facts.map((fact) => [fact.field, fact.value]))
	if (decided.recipe === undefined) return { outcome: 'blocking', recipeAsk: true, reasons: {}, wrong: [], advisoryWrong: 0, chosen: undefined }
	if (decided.recipe !== entry.recipe) {
		const blocked = decided.asks.some((field) => !leftoverAdvisory || decided.why.fields[field] !== 'leftover')
		return { outcome: blocked ? 'blocking' : 'silent', wrongRecipe: true, reasons: {}, wrong: [], advisoryWrong: 0, chosen: decided.recipe }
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
		if (!right) {
			wrong.push({
				field: field.entity,
				expected,
				value,
				kind: value === undefined || Object.is(value, field.default) ? 'default' : 'value',
				fitsNamed: expected !== undefined && unclaimed.includes(expected),
			})
		}
	}
	return {
		outcome: wrong.length > 0 ? 'silent' : blocking > 0 ? 'blocking' : advisory > 0 ? 'advisory' : 'right',
		reasons,
		wrong,
		blocking,
		advisory,
		advisoryWrong,
		chosen: decided.recipe,
		subject: decided.subject,
	}
}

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
	}
}
const pct = (a, b) => `${a} (${((a / Math.max(1, b)) * 100).toFixed(1)}%)`
function line(label, rows) {
	const s = summarize(rows)
	return `${label.padEnd(34)} ${String(s.n).padStart(3)} | right ${pct(s.right, s.n).padEnd(11)} | blocking ${pct(s.blocking, s.n).padEnd(11)} | advisory ${String(s.advisory).padStart(3)} [real ${s.advisoryReal}] | silent ${String(s.silent).padStart(3)} [fits-named ${s.fitsNamed}, value fields ${s.valueFields}] | wrong in subject ${String(s.wrongInSubject).padStart(3)} | wrong recipe ${s.wrongRecipe}, no recipe ${s.recipeAsk}`
}
const score = (rows, recipes, vocabulary, advisory) => rows.map((row) => ({ ...row, result: evaluate(row, recipes, vocabulary, advisory) }))
const clear = (rows) => rows.filter((row) => row.entry.dropped === null)

function fieldTable(rowsByWriter) {
	const table = {}
	for (const [writer, rows] of Object.entries(rowsByWriter)) {
		for (const row of clear(rows)) {
			for (const [field, reason] of Object.entries(row.result.reasons)) {
				if (reason === 'leftover') continue
				const key = `${row.entry.recipe}.${field}`
				table[key] ??= { grok: {}, haiku: {} }
				table[key][writer][reason] = (table[key][writer][reason] ?? 0) + 1
			}
		}
	}
	for (const [key, value] of Object.entries(table).sort()) console.log(`    ${key.padEnd(22)} grok ${JSON.stringify(value.grok).padEnd(32)} haiku ${JSON.stringify(value.haiku)}`)
}

function conflictTable(label, rows) {
	const byRecipe = {}
	for (const row of clear(rows)) {
		const conflicts = Object.values(row.result.reasons).filter((reason) => reason === 'conflict').length
		if (conflicts > 0) byRecipe[row.entry.recipe] = (byRecipe[row.entry.recipe] ?? 0) + 1
	}
	console.log(`    ${label} messages holding a conflict inside the recipe: ${JSON.stringify(byRecipe)}`)
}

const lanes = Object.fromEntries(LANES.map((lane) => [lane, loadLane(lane)]))
for (const lane of LANES) {
	const { notes } = lanes[lane]
	console.log(`lane ${lane}: fields ${notes.fields} of 43, aliases ${notes.aliases}, over the cap ${JSON.stringify(notes.overCap)}, missing ${JSON.stringify(notes.missing)}, unknown ${JSON.stringify(notes.unknown)}`)
}

// References: the frozen rule on the floor and on the authored aliases, the bar's comparison.
const FLOOR = ALL.map((recipe) => ({ ...recipe, mappings: recipe.mappings.map((mapping) => ({ ...mapping, aliases: [] })) }))
console.log('\n=== references: c1, nothing dropped, 9 recipes held, leftover advisory')
const authored = {}
for (const writer of WRITERS) {
	authored[writer] = score(CORPORA.c1[writer], ALL, VOCABULARY.nine, true)
	console.log(line(`authored, ${writer}`, clear(authored[writer])))
	console.log(line(`floor, ${writer}`, clear(score(CORPORA.c1[writer], FLOOR, VOCABULARY.nine, true))))
}

const verdict = []
for (const [corpusName, ids, ownRecipes] of [['c1', C1_IDS, cells.RECIPES], ['r1', R1_IDS, r1.RECIPES]]) {
	for (const lane of LANES) {
		const held = withLane(ALL, lanes[lane].raw)
		const own = withLane(ownRecipes, lanes[lane].raw)
		for (const [setName, recipes, vocabulary] of [['9 held', held, VOCABULARY.nine], ['own held', own, VOCABULARY.own[corpusName]]]) {
			console.log(`\n=== ${corpusName}, ${lane} lane, ${setName}, nothing dropped`)
			const results = {}
			for (const writer of WRITERS) {
				const side = writer === lane ? 'on the diagonal' : 'OFF the diagonal'
				const advisory = score(CORPORA[corpusName][writer], recipes, vocabulary, true)
				const blocking = score(CORPORA[corpusName][writer], recipes, vocabulary, false)
				results[writer] = advisory
				console.log(line(`${writer} writer, ${side}`, clear(advisory)))
				const b = summarize(clear(blocking))
				console.log(`    with leftover blocking: asked ${pct(b.blocking + b.advisory, b.n)}, silent ${b.silent}, right ${b.right}`)
				if (corpusName === 'c1' && writer !== lane) verdict.push({ setName, lane, writer, blocking: summarize(clear(advisory)).blocking / clear(advisory).length, silent: summarize(clear(advisory)).silent })
				for (const id of ids) console.log(line(`  ${id}`, clear(advisory).filter((row) => row.entry.recipe === id)))
				conflictTable(writer, advisory)
			}
			if (setName === '9 held') {
				console.log('  blocking by field, reasons, nothing dropped:')
				fieldTable(results)
			}
		}
	}
}

console.log('\n=== the bar: off-diagonal worst voice at most 35% blocking on c1, silent no higher than the authored list')
const authoredSilent = Object.fromEntries(WRITERS.map((writer) => [writer, summarize(clear(authored[writer])).silent]))
console.log(`authored silent of 97: ${JSON.stringify(authoredSilent)}`)
for (const setName of ['9 held', 'own held']) {
	const rows = verdict.filter((one) => one.setName === setName)
	const worst = Math.max(...rows.map((one) => one.blocking))
	const silentOk = rows.every((one) => one.silent <= authoredSilent[one.writer])
	console.log(`${setName}: ${rows.map((one) => `${one.lane} lane on ${one.writer} writer ${(one.blocking * 100).toFixed(1)}% blocking, silent ${one.silent}`).join('; ')} -> worst ${(worst * 100).toFixed(1)}%, silent no higher ${silentOk}, bar ${worst <= 0.35 && silentOk ? 'MET' : 'MISSED'}`)
}

// False fires across recipes: every recipe holding a lane's aliases, on every message.
console.log('\n=== false fires across recipes, 9 held, each lane on every message')
for (const lane of LANES) {
	const held = withLane(ALL, lanes[lane].raw)
	for (const corpusName of ['c1', 'r1']) {
		for (const writer of WRITERS) {
			const rows = score(CORPORA[corpusName][writer], held, VOCABULARY.nine, true)
			const s = summarize(rows)
			const mistaken = {}
			for (const row of rows.filter((one) => one.result.wrongRecipe)) {
				const key = `${row.entry.recipe} -> ${row.result.chosen}`
				mistaken[key] = (mistaken[key] ?? 0) + 1
			}
			console.log(`${lane} lane, ${corpusName}, ${writer}: wrong recipe ${s.wrongRecipe}, no recipe ${s.recipeAsk}, of ${s.n} ${JSON.stringify(mistaken)}`)
		}
	}
}

// Residual asks for the reference reading: off the diagonal, c1, nothing dropped, 9 held. Truth stays in its own file.
const residual = []
const residualTruth = []
for (const lane of LANES) {
	const held = withLane(ALL, lanes[lane].raw)
	const writer = lane === 'grok' ? 'haiku' : 'grok'
	for (const row of clear(score(CORPORA.c1[writer], held, VOCABULARY.nine, true))) {
		const asked = Object.entries(row.result.reasons)
		if (asked.length === 0 && !row.result.recipeAsk) continue
		const key = `${lane}:${writer}:${row.entry.id}`
		residual.push({
			key,
			lane,
			writer,
			id: row.entry.id,
			recipe: row.entry.recipe,
			text: row.text,
			asks: asked.map(([field, reason]) => ({ field, reason, blocking: reason !== 'leftover', aliases: held.find((recipe) => recipe.id === row.entry.recipe).mappings.find((mapping) => mapping.field === field).aliases })),
			recipeAsk: row.result.recipeAsk === true,
			numbers: read(row.text).numbers.map((number) => number.value).filter((value) => value !== undefined),
		})
		residualTruth.push({ key, facts: Object.fromEntries(row.entry.facts.map((fact) => [fact.field, fact.value])), dropped: row.entry.dropped })
	}
}
writeFileSync('tmp/t1/residual-asks.jsonl', `${residual.map((row) => JSON.stringify(row)).join('\n')}\n`)
writeFileSync('tmp/t1/residual-truth.jsonl', `${residualTruth.map((row) => JSON.stringify(row)).join('\n')}\n`)
console.log(`\nresidual rows ${residual.length}: blocking ${residual.filter((row) => row.recipeAsk || row.asks.some((ask) => ask.blocking)).length}, advisory only ${residual.filter((row) => !row.recipeAsk && row.asks.every((ask) => !ask.blocking)).length}`)
