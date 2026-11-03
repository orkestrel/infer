import { cloneJSONValue } from '@orkestrel/contract'
import { describe, it } from 'vitest'
import { mkdirSync, writeFileSync } from 'node:fs'
import { REAL_AS, REAL_BS, createRandom } from './lab.js'

// Measures the real populations for one process session. SESSION names the output file.
type Job = {
	readonly A: () => unknown
	readonly B: () => unknown
	readonly same: (left: unknown, right: unknown) => boolean
}

function buildMembership(a: number, b: number): Job {
	const size = a * 16
	const lookups = b * 8
	const items = Array.from({ length: size }, (_, index) => `key-${(index * 2654435761) >>> 0}`)
	const queries = Array.from({ length: lookups }, (_, index) =>
		index % 2 === 0 ? (items[(index * 7919) % size] ?? 'absent') : `absent-${index}`,
	)
	return {
		A: () => queries.filter((query) => items.includes(query)).length,
		B: () => {
			const members = new Set(items)
			return queries.filter((query) => members.has(query)).length
		},
		same: (left, right) => left === right,
	}
}

// A plain imperative insertion sort: the timing is the subject, so it carries no extra allocation.
function insertionSort(values: readonly number[]): readonly number[] {
	const out = values.slice()
	for (let position = 1; position < out.length; position += 1) {
		const value = out[position] as number
		let cursor = position - 1
		while (cursor >= 0 && (out[cursor] as number) > value) {
			out[cursor + 1] = out[cursor] as number
			cursor -= 1
		}
		out[cursor + 1] = value
	}
	return out
}

function buildSorting(a: number, b: number): Job {
	const size = a * 16
	const random = createRandom(a * 1000 + b)
	const swaps = Math.floor((size * b) / 100)
	const values = Array.from({ length: size }, (_, index) => index)
	for (const _ of Array.from({ length: swaps })) {
		const left = Math.floor(random() * size)
		const right = Math.floor(random() * size)
		const held = values[left] ?? 0
		values[left] = values[right] ?? 0
		values[right] = held
	}
	return {
		A: () => insertionSort(values),
		B: () => values.toSorted((left, right) => left - right),
		same: (left, right) => JSON.stringify(left) === JSON.stringify(right),
	}
}

function buildCloning(a: number, b: number): Job {
	const records = Array.from({ length: a * 2 }, (_, index) => ({
		id: index,
		label: 'x'.repeat(b * 16),
		active: index % 3 === 0,
		tags: ['alpha', 'beta', 'gamma'],
		nested: { weight: index / 7, note: 'y'.repeat(b * 4) },
	}))
	return {
		A: () => cloneJSONValue(records),
		B: () => structuredClone(records),
		same: (left, right) => JSON.stringify(left) === JSON.stringify(right),
	}
}

// Keeps the k smallest values: A sorts everything and slices, B keeps a bounded sorted window.
function buildTopK(a: number, b: number): Job {
	const size = a * 16
	const k = Math.min(size, b * 64)
	const random = createRandom(a * 2000 + b)
	const values = Array.from({ length: size }, () => random())
	return {
		A: () => values.toSorted((left, right) => left - right).slice(0, k),
		B: () => {
			const kept: number[] = []
			for (let index = 0; index < values.length; index += 1) {
				const value = values[index] as number
				if (kept.length === k && value >= (kept[k - 1] as number)) continue
				let cursor = kept.length === k ? k - 2 : kept.length - 1
				if (kept.length < k) kept.push(value)
				while (cursor >= 0 && (kept[cursor] as number) > value) {
					kept[cursor + 1] = kept[cursor] as number
					cursor -= 1
				}
				kept[cursor + 1] = value
			}
			return kept
		},
		same: (left, right) => JSON.stringify(left) === JSON.stringify(right),
	}
}

// Sorts integers in a known range: A compares, B counts.
function buildCounting(a: number, b: number): Job {
	const size = a * 16
	const range = b * 64
	const random = createRandom(a * 3000 + b)
	const values = Array.from({ length: size }, () => Math.floor(random() * range))
	return {
		A: () => values.toSorted((left, right) => left - right),
		B: () => {
			const counts = new Int32Array(range)
			for (let index = 0; index < values.length; index += 1) counts[values[index] as number] += 1
			const out = new Array<number>(values.length)
			let position = 0
			for (let value = 0; value < range; value += 1) {
				for (let times = counts[value] as number; times > 0; times -= 1) {
					out[position] = value
					position += 1
				}
			}
			return out
		},
		same: (left, right) => JSON.stringify(left) === JSON.stringify(right),
	}
}

function medianOf(values: readonly number[]): number {
	const ordered = values.toSorted((left, right) => left - right)
	return ordered[Math.floor(ordered.length / 2)] ?? 0
}

// Times one option as milliseconds per call, repeating until the batch clears the timer's noise.
function timeOption(step: () => unknown, iterations: number): number {
	const started = performance.now()
	for (let index = 0; index < iterations; index += 1) step()
	return (performance.now() - started) / iterations
}

function calibrate(step: () => unknown): number {
	const started = performance.now()
	step()
	const once = Math.max(performance.now() - started, 0.0005)
	return Math.min(4096, Math.max(1, Math.ceil(0.4 / once)))
}

function measureCell(job: Job, repeats: number): { readonly A: number; readonly B: number } {
	if (!job.same(job.A(), job.B())) throw new Error('The options returned different results.')
	for (const _ of Array.from({ length: 3 })) {
		job.A()
		job.B()
	}
	const countA = calibrate(job.A)
	const countB = calibrate(job.B)
	const pairs = Array.from({ length: repeats }, (_, repeat) =>
		repeat % 2 === 0
			? { A: timeOption(job.A, countA), B: timeOption(job.B, countB) }
			: (() => {
					const B = timeOption(job.B, countB)
					return { A: timeOption(job.A, countA), B }
				})(),
	)
	return { A: medianOf(pairs.map((pair) => pair.A)), B: medianOf(pairs.map((pair) => pair.B)) }
}

describe('collect', () => {
	it('measures every real population once', () => {
		const session = process.env.SESSION ?? 'scout'
		const repeats = Number(process.env.REPEATS ?? 5)
		mkdirSync('tmp/studies/policies', { recursive: true })
		const started = performance.now()
		const out: Record<string, unknown> = {}
		for (const [name, build] of Object.entries({
			membership: buildMembership,
			sorting: buildSorting,
			cloning: buildCloning,
			topk: buildTopK,
			counting: buildCounting,
		})) {
			const populationStart = performance.now()
			const cells = REAL_AS.flatMap((a) =>
				REAL_BS.map((b) => ({ a, b, ...measureCell(build(a, b), repeats) })),
			)
			out[name] = cells
			const aWins = cells.filter((cell) => cell.A < cell.B).length
			const least = cells.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0)
			const fixedA = cells.reduce((sum, cell) => sum + cell.A, 0)
			const fixedB = cells.reduce((sum, cell) => sum + cell.B, 0)
			console.log(
				`${name}: A wins ${aWins}/${cells.length}; value of choice ${(((Math.min(fixedA, fixedB) - least) / least) * 100).toFixed(1)}%; smallest cost ${Math.min(...cells.map((cell) => Math.min(cell.A, cell.B))).toFixed(5)} ms; largest ${Math.max(...cells.map((cell) => Math.max(cell.A, cell.B))).toFixed(3)} ms; ${((performance.now() - populationStart) / 1000).toFixed(1)} s`,
			)
		}
		writeFileSync(`tmp/studies/policies/real-${session}.json`, JSON.stringify(out))
		console.log(`session ${session} took ${((performance.now() - started) / 1000).toFixed(1)} s`)
	}, 900_000)
})
