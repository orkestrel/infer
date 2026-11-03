// Usage: node tmp/probes/posthoc.ts
// Post-hoc reading, outside the committed rulings: the direct comparisons the lead-arm chain never ran.
import { readFileSync } from 'node:fs'

const runs = readFileSync('tmp/studies/policies/round2b.ndjson', 'utf8')
	.split(/\r\n|\n/)
	.filter(Boolean)
	.map((line) => JSON.parse(line))
const decision = ['membership', 'sorting', 'topk', 'counting']
const pool = runs.filter((run) => decision.includes(run.name))

function meanOf(values: number[]): number {
	return values.reduce((sum, value) => sum + value, 0) / values.length
}
function createRandom(seed: number): () => number {
	const state = new Uint32Array([seed >>> 0])
	return () => {
		state[0] = (state[0] + 0x6d2b79f5) >>> 0
		const first = Math.imul(state[0] ^ (state[0] >>> 15), 1 | state[0])
		const second = (first + Math.imul(first ^ (first >>> 7), 61 | first)) ^ first
		return ((second ^ (second >>> 14)) >>> 0) / 4294967296
	}
}
function group(list: any[], key: (run: any) => string): Map<string, any[]> {
	const map = new Map<string, any[]>()
	for (const run of list) map.set(key(run), [...(map.get(key(run)) ?? []), run])
	return map
}
function interval(list: any[], value: (run: any) => number, seed: number): readonly [number, number, number] {
	const strata = [...group(list, (run) => `${run.name}|${run.split}|${run.rows}`).values()].map((members) => members.map(value))
	const random = createRandom(seed)
	const resamples: number[] = []
	for (let trial = 0; trial < 10000; trial += 1) {
		const means: number[] = []
		for (const stratum of strata) {
			let sum = 0
			for (let index = 0; index < stratum.length; index += 1) sum += stratum[Math.floor(random() * stratum.length)] as number
			means.push(sum / stratum.length)
		}
		resamples.push(meanOf(means))
	}
	const ordered = resamples.toSorted((left, right) => left - right)
	return [meanOf(strata.map(meanOf)), ordered[249] ?? Number.NaN, ordered[9749] ?? Number.NaN]
}
function read(left: string, right: string, metric: 'regret' | 'accuracy') {
	return (run: any) =>
		metric === 'regret'
			? run.scores[left].regret - run.scores[right].regret
			: run.scores[right].accuracy - run.scores[left].accuracy
}
function report(left: string, right: string, split: string, metric: 'regret' | 'accuracy', seed: number): string {
	const list = pool.filter((run) => run.split === split)
	const value = read(left, right, metric)
	const whole = interval(list, value, seed)
	const byPopulation = [...group(list, (run) => run.name).entries()].map(([name, members]) => ({ name, mean: meanOf(members.map(value)) }))
	const largest = byPopulation.toSorted((a, b) => b.mean - a.mean)[0]?.name
	const smallest = byPopulation.toSorted((a, b) => a.mean - b.mean)[0]?.name
	const without = interval(list.filter((run) => run.name !== largest), value, seed + 100)
	const sessions = [...group(list, (run) => String(run.fitSession)).values()].map((members) => meanOf(members.map(value)).toFixed(2))
	return `${right} better than ${left}, ${metric}, ${split.slice(0, 6)}: ${whole[0].toFixed(2)} [${whole[1].toFixed(2)}, ${whole[2].toFixed(2)}]; without ${largest} ${without[0].toFixed(2)} [${without[1].toFixed(2)}, ${without[2].toFixed(2)}]; sessions ${sessions.join(' ')}; by population ${byPopulation.map((entry) => `${entry.name} ${entry.mean.toFixed(1)}`).join(', ')}; worst for it ${smallest}`
}
let seed = 500
for (const [left, right] of [
	['dense*', 'residual'],
	['dense*', 'blend'],
	['dense*', 'dense*disagree'],
	['linear*', 'dense*'],
]) {
	for (const split of ['interpolate', 'extrapolate']) {
		for (const metric of ['regret', 'accuracy'] as const) {
			seed += 1
			console.log(report(left ?? '', right ?? '', split, metric, seed))
		}
	}
}
for (const arm of ['threshold', 'linear*', 'dense*', 'blend', 'residual', 'dense*disagree']) {
	const cells = runs.filter((run) => decision.includes(run.name))
	const within = cells.filter((run) => run.split === 'interpolate')
	const beyond = cells.filter((run) => run.split === 'extrapolate')
	const sorted = cells.map((run) => run.scores[arm].regret).toSorted((a, b) => a - b)
	console.log(`${arm.padEnd(16)} mean regret within ${meanOf(within.map((run) => run.scores[arm].regret)).toFixed(2)} beyond ${meanOf(beyond.map((run) => run.scores[arm].regret)).toFixed(2)}; mean accuracy within ${meanOf(within.map((run) => run.scores[arm].accuracy)).toFixed(1)} beyond ${meanOf(beyond.map((run) => run.scores[arm].accuracy)).toFixed(1)}; median run regret ${sorted[Math.floor(sorted.length / 2)]?.toFixed(2)}; 95th percentile ${sorted[Math.floor(sorted.length * 0.95)]?.toFixed(1)}; worst ${sorted.at(-1)?.toFixed(0)}`)
}
