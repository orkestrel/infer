// T1c's method, frozen before any scoring. Plain counting, no gradient: a recipe's words from labelled example messages.
// Near a number means within WINDOW words on either side, stopping at another number or a clause break.
// own: how often a phrase sits near this field's true number.
// against: how often it sits near any other number in a message that holds this field's number.
// score: own minus against. A phrase survives for a field only when its score beats 0 and beats its score on every
// other field of the recipe. A value two facts share marks nobody. Top CAP by score, then own, then fewer words, then spelling.
// Numbers and words come from the frozen rule's own reader, so training sees the text as reading does.
import { read } from 'file:///C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs'

export const WINDOW = 3
export const CAP = 8
// T0's stop list, unchanged: a phrase made only of these is no candidate.
export const STOP = new Set('a an the at of for per on in to is it its are be was were and or with by from my our i we you your me us this that these those each every total about over under into as so if do does did can could would will shall should may might must have has had get got need needs want wants please just only also still all any some no not but then than there here what whats how much many much who when where why which on off up out'.split(' '))
const BREAKS = new Set([',', '.', ';', '!', '?', '(', ')', '\n', 'and', 'but', 'plus', 'while', 'though', 'although'])
const MAX_WORDS = 3

function side(tokens, index, step, window) {
	const words = []
	for (let cursor = index + step; tokens[cursor] !== undefined && words.length < window; cursor += step) {
		const token = tokens[cursor]
		if (token.kind === 'num' || BREAKS.has(token.lower)) break
		if (token.kind === 'word') words.push(token.w)
	}
	return step < 0 ? words.reverse() : words
}

// Every phrase of one to three adjacent words inside the window. `touch` keeps only those touching the number.
function phrasesNear(tokens, index, window, touch) {
	const out = new Set()
	for (const [words, opensAtNumber] of [[side(tokens, index, -1, window), false], [side(tokens, index, 1, window), true]]) {
		for (let length = 1; length <= MAX_WORDS; length += 1) {
			for (let start = 0; start + length <= words.length; start += 1) {
				if (touch && (opensAtNumber ? start !== 0 : start + length !== words.length)) continue
				const phrase = words.slice(start, start + length)
				if (!phrase.every((word) => STOP.has(word))) out.add(phrase.join(' '))
			}
		}
	}
	return out
}

function tally(rows, recipe, window, touch) {
	const fields = recipe.mappings.map((mapping) => mapping.entity)
	const own = new Map(fields.map((field) => [field, new Map()]))
	const against = new Map(fields.map((field) => [field, new Map()]))
	const add = (table, field, phrase) => table.get(field).set(phrase, (table.get(field).get(phrase) ?? 0) + 1)
	for (const { entry, text } of rows.filter((row) => row.entry.recipe === recipe.id)) {
		const { tokens, numbers } = read(text)
		const held = fields.filter((field) => numbers.some((number) => entry.facts.some((fact) => fact.field === field && fact.value === number.value)))
		for (const number of numbers) {
			if (number.value === undefined) continue
			const owners = entry.facts.filter((fact) => fact.value === number.value).map((fact) => fact.field)
			if (owners.length > 1) continue
			for (const phrase of phrasesNear(tokens, number.index, window, touch)) {
				if (owners.length === 1) add(own, owners[0], phrase)
				for (const field of held) if (field !== owners[0]) add(against, field, phrase)
			}
		}
	}
	return { fields, own, against }
}

// Returns { recipe id: { field: [phrases] } }. `exclude` returns words a field's phrases may not hold, for the leak readings.
export function fit(rows, recipes, options = {}) {
	const window = options.window ?? WINDOW
	const cap = options.cap ?? CAP
	const lists = {}
	for (const recipe of recipes) {
		const { fields, own, against } = tally(rows, recipe, window, options.touch === true)
		const scoreOf = (field, phrase) => (own.get(field).get(phrase) ?? 0) - (against.get(field).get(phrase) ?? 0)
		lists[recipe.id] = {}
		for (const mapping of recipe.mappings) {
			const field = mapping.entity
			const banned = options.exclude?.(recipe.id, field) ?? new Set()
			const kept = [...own.get(field).keys()].filter((phrase) => {
				if (phrase === field || phrase === mapping.field) return false
				if (phrase.split(' ').some((word) => banned.has(word))) return false
				const rival = Math.max(0, ...fields.filter((other) => other !== field).map((other) => scoreOf(other, phrase)))
				return scoreOf(field, phrase) > rival
			})
			kept.sort((a, b) => scoreOf(field, b) - scoreOf(field, a)
				|| own.get(field).get(b) - own.get(field).get(a)
				|| a.split(' ').length - b.split(' ').length
				|| a.localeCompare(b))
			lists[recipe.id][mapping.field] = kept.slice(0, cap)
		}
	}
	return lists
}
