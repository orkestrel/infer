// Builds R1's cases deterministically: each holds the Subject a writer turns into text.
import { writeFileSync } from 'node:fs'
import { SPECS } from './recipes.mjs'

const PER_RECIPE = 40

function mix(a, b) {
	let h = Math.imul(a ^ 0x9e3779b1, 0x85ebca6b) ^ Math.imul(b + 0x5bd1e995, 0xc2b2ae35)
	h = Math.imul(h ^ (h >>> 13), 0x27d4eb2f)
	return (h ^ (h >>> 16)) >>> 0
}

function sample({ low, high, step }, seed) {
	const count = Math.floor((high - low) / step) + 1
	return low + (seed % count) * step
}

const cases = []
SPECS.forEach((spec, recipeIndex) => {
	for (let index = 0; index < PER_RECIPE; index += 1) {
		const seed = recipeIndex * 1000 + index
		const required = spec.fields.filter((field) => field.required === true)
		// 15 percent of cases leave out one required field, so the right outcome is to ask.
		const dropped =
			mix(seed, 1) % 100 < 15 ? required[mix(seed, 2) % required.length]?.entity : undefined
		const chosen = spec.fields.filter((field, position) =>
			field.required === true ? field.entity !== dropped : mix(seed, 10 + position) % 2 === 0,
		)
		// A writer's order must not follow the schema's, or positional assignment reads better than it is.
		const ordered = chosen
			.map((field, position) => ({ field, key: mix(seed, 50 + position) }))
			.sort((left, right) => left.key - right.key)
			.map(({ field }) => field)
		const roll = mix(seed, 3) % 100
		cases.push({
			id: `${spec.id}-${String(index).padStart(2, '0')}`,
			recipe: spec.id,
			task: spec.task,
			facts: ordered.map((field, position) => ({
				field: field.entity,
				description: field.describe,
				value: sample(field.values, mix(seed, 100 + position)),
			})),
			incidental: roll < 50 ? 0 : roll < 85 ? 1 : 2,
			dropped: dropped ?? null,
		})
	}
})
writeFileSync('tmp/r1/truth.json', JSON.stringify(cases, null, 1))
// What a writer receives: no field names, no recipe id, nothing a rule could key on but the description.
writeFileSync(
	'tmp/r1/cases.json',
	JSON.stringify(
		cases.map((entry) => ({
			id: entry.id,
			task: entry.task,
			facts: entry.facts.map(({ description, value }) => ({ description, value })),
			incidental: entry.incidental,
		})),
		null,
		1,
	),
)
console.log(`cases ${cases.length}, dropped required ${cases.filter((entry) => entry.dropped !== null).length}, incidental 0/1/2 ${[0, 1, 2].map((n) => cases.filter((entry) => entry.incidental === n).length).join('/')}, facts ${cases.reduce((sum, entry) => sum + entry.facts.length, 0)}`)
