// Checks that each cell was written as instructed. Runs no decider and scores nothing.
import { readFileSync } from 'node:fs'
import { extractNumbers } from '@orkestrel/interpret'
import { readForms } from '../r1/forms.mjs'

function formOf(value, digits, forms) {
	const written = forms.filter((form) => form.value === value)
	if (written.some((form) => form.form === 'shorthand')) return 'shorthand'
	if (digits.includes(value)) return 'digit'
	if (written.some((form) => form.form === 'word')) return 'word'
	return 'unfound'
}

for (const cell of ['c1', 'c2', 'c3']) {
	const truth = JSON.parse(readFileSync(`tmp/cells/${cell}/truth.json`, 'utf8'))
	for (const writer of ['grok', 'haiku']) {
		const lines = readFileSync(`tmp/cells/${cell}/out-${writer}.jsonl`, 'utf8').split(/\r?\n/).filter((row) => row.trim() !== '')
		const parsed = lines.map((row) => JSON.parse(row))
		const texts = new Map(parsed.map((row) => [row.id, row.text]))
		const inOrder = parsed.every((row, index) => row.id === truth[index]?.id)
		const extraKeys = parsed.filter((row) => Object.keys(row).length !== 2).length
		const forms = { digit: 0, shorthand: 0, word: 0, unfound: 0 }
		const unfound = []
		let extraNumbers = 0
		let words = 0
		for (const entry of truth) {
			const text = texts.get(entry.id) ?? ''
			words += text.split(/\s+/).length
			const digits = extractNumbers(text)
			const read = readForms(text)
			for (const fact of entry.facts) {
				const form = formOf(fact.value, digits, read)
				forms[form] += 1
				if (form === 'unfound') unfound.push(`${entry.id}:${fact.value}`)
			}
			const stated = new Set([...entry.facts.map((fact) => fact.value), ...entry.facts.flatMap((fact) => (fact.previous === undefined ? [] : [fact.previous]))])
			const readValues = new Set([...digits, ...read.map((form) => form.value)])
			if (cell !== 'c1' && [...digits].some((value) => !stated.has(value) && !read.some((form) => form.raw === value))) extraNumbers += 1
			void readValues
		}
		console.log(`${cell} ${writer}: lines ${lines.length}, ids in order ${inOrder}, extra keys ${extraKeys}, mean words ${(words / lines.length).toFixed(1)}, facts ${JSON.stringify(forms)}${cell !== 'c1' ? `, messages holding a digit number no fact names ${extraNumbers}` : ''}`)
		if (unfound.length > 0) console.log(`  unfound: ${unfound.slice(0, 12).join(' ')}${unfound.length > 12 ? ` and ${unfound.length - 12} more` : ''}`)
		if (cell === 'c3') {
			const shapes = {}
			for (const entry of truth) {
				const fact = entry.facts.find((one) => one.previous !== undefined)
				const text = texts.get(entry.id) ?? ''
				const lower = text.replace(/,/g, '')
				const at = (value) => lower.search(new RegExp(`(?<![\\d.])${String(value).replace('.', '\\.')}(?:0*)(?![\\d])`))
				const current = at(fact.value)
				const previous = at(fact.previous)
				const shape = (shapes[fact.shape] ??= { both: 0, oneMissing: 0, previousFirst: 0, currentFirst: 0 })
				if (current < 0 || previous < 0) shape.oneMissing += 1
				else {
					shape.both += 1
					if (previous < current) shape.previousFirst += 1
					else shape.currentFirst += 1
				}
			}
			console.log(`  shapes ${JSON.stringify(shapes)}`)
		}
	}
}
