// Usage: node tmp/probes/analyze2.ts
// Applies the rulings of the campaign folder's designs/headtohead.md, read once.
import { existsSync, readFileSync } from 'node:fs'

function readLines(path: string): any[] {
	return existsSync(path)
		? readFileSync(path, 'utf8').split(/\r\n|\n/).filter(Boolean).map((line) => JSON.parse(line))
		: []
}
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

const ORDER = ['linear*', 'dense*', 'blend', 'residual', 'dense*distance', 'dense*disagree']
const REPORTED = ['threshold', ...ORDER]
const fresh = readLines(process.env.ROUND2B ?? 'tmp/studies/policies/round2b.ndjson')
console.log(`part B runs ${fresh.length}`)
if (process.env.ROUND2B === undefined) {
	const keys = new Set(fresh.map((run) => `${run.name}|${run.rows}|${run.split}|${run.seed}`))
	const offSettings = fresh.filter((run) => run.settings?.starEpochs !== 2000 || run.settings?.plusEpochs !== 1000 || run.settings?.sessions !== '4,5,6' || run.settings?.seeds !== 15)
	if (fresh.length !== 450 || keys.size !== 450 || offSettings.length !== 0) throw new Error(`Part B is not the committed run: ${fresh.length} runs, ${keys.size} unique, ${offSettings.length} off settings.`)
	console.log('part B shape: 450 unique runs on the committed settings')
}
console.log(`controls: ${existsSync('tmp/studies/policies/round2-controls.txt') ? readFileSync('tmp/studies/policies/round2-controls.txt', 'utf8').trim() : 'none'}`)

const populations = [...new Set(fresh.map((run) => run.name))]
const decision = populations.filter((name) =>
	meanOf(fresh.filter((run) => run.name === name).map((run) => Math.max(run.scores.fixedA.accuracy, run.scores.fixedB.accuracy))) < 99,
)
console.log(`decision-bearing: ${JSON.stringify(decision)}; no decision: ${JSON.stringify(populations.filter((name) => !decision.includes(name)))}`)

function scoreOf(run: any, arm: string, metric: 'regret' | 'accuracy'): number {
	if (arm === 'dense+') return run.plus[metric]
	if (arm === 'repeat') return run.repeat[metric]
	return run.scores[arm][metric]
}

function group(runs: any[], keys: (run: any) => string): Map<string, any[]> {
	const map = new Map<string, any[]>()
	for (const run of runs) map.set(keys(run), [...(map.get(keys(run)) ?? []), run])
	return map
}

// A paired difference per run, resampled within population, split, and row count.
function interval(runs: any[], value: (run: any) => number, seed: number): readonly [number, number, number] {
	const strata = [...group(runs, (run) => `${run.name}|${run.split}|${run.rows}`).values()].map((members) => members.map(value))
	const estimate = meanOf(strata.map(meanOf))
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
	return [estimate, ordered[249] ?? Number.NaN, ordered[9749] ?? Number.NaN]
}

const decisionRuns = fresh.filter((run) => decision.includes(run.name))
const noDecisionRuns = fresh.filter((run) => !decision.includes(run.name))
const SPLITS = ['interpolate', 'extrapolate']

const cellsByPopulation = [...group(fresh, (run) => `${run.name}|${run.split}`).entries()].map(([key, runs]) => {
	const [name, split] = key.split('|')
	const regret = Object.fromEntries([...REPORTED, 'dense+'].map((arm) => [arm, meanOf(runs.map((run) => scoreOf(run, arm, 'regret')))]))
	const accuracy = Object.fromEntries([...REPORTED, 'dense+'].map((arm) => [arm, meanOf(runs.map((run) => scoreOf(run, arm, 'accuracy')))]))
	const aa = meanOf(runs.map((run) => run.repeat.regret))
	const worst = Object.fromEntries([...REPORTED, 'dense+'].map((arm) => [arm, Math.max(...runs.map((run) => scoreOf(run, arm, 'regret')))]))
	return {
		name,
		split,
		regret,
		accuracy,
		worst,
		aa,
		band: Math.max(1, aa),
		value: meanOf(runs.map((run) => Math.min(run.scores.fixedA.regret, run.scores.fixedB.regret))),
		base: meanOf(runs.map((run) => run.scores.fixedA.accuracy)),
		oracle: meanOf(runs.map((run) => run.oracleMean)),
	}
})

console.log('\n=== fresh populations: mean regret percent ===')
console.log(`${'population'.padEnd(26)}${[...REPORTED, 'dense+'].map((arm) => arm.padStart(15)).join('')}${'value'.padStart(8)}${'baseA'.padStart(7)}${'band'.padStart(7)}${'meanJob'.padStart(9)}`)
for (const cell of cellsByPopulation) {
	console.log(`${`${cell.name} ${cell.split?.slice(0, 6)}`.padEnd(26)}${[...REPORTED, 'dense+'].map((arm) => cell.regret[arm]?.toFixed(1).padStart(15)).join('')}${cell.value.toFixed(1).padStart(8)}${cell.base.toFixed(0).padStart(7)}${cell.band.toFixed(1).padStart(7)}${cell.oracle.toFixed(1).padStart(9)}`)
}
console.log('\n=== fresh populations: mean accuracy, then worst single run regret ===')
for (const cell of cellsByPopulation) {
	console.log(`${`${cell.name} ${cell.split?.slice(0, 6)}`.padEnd(26)}${[...REPORTED, 'dense+'].map((arm) => `${cell.accuracy[arm]?.toFixed(0)}/${cell.worst[arm]?.toFixed(0)}`.padStart(15)).join('')}`)
}

const verdicts = new Map<string, string>()

// A difference clears only when its interval, its interval with the largest population left out, and
// its sign in every fitting session all hold.
function clears(runs: any[], value: (run: any) => number, seed: number) {
	const whole = interval(runs, value, seed)
	const byPopulation = [...group(runs, (run) => run.name).entries()].map(([name, members]) => ({ name, mean: meanOf(members.map(value)) }))
	const largest = byPopulation.toSorted((left, right) => right.mean - left.mean)[0]?.name
	const rest = runs.filter((run) => run.name !== largest)
	const without = rest.length === 0 ? ([Number.NaN, Number.NaN, Number.NaN] as const) : interval(rest, value, seed + 100)
	const sessions = [...group(runs, (run) => String(run.fitSession)).entries()].map(([session, members]) => ({ session, mean: meanOf(members.map(value)) }))
	const pass = whole[1] > 0 && without[1] > 0 && sessions.length === 3 && sessions.every((entry) => entry.mean > 0)
	return { whole, largest, without, sessions, pass }
}

function renderClear(result: ReturnType<typeof clears>): string {
	return `${result.whole[0].toFixed(2)} [${result.whole[1].toFixed(2)}, ${result.whole[2].toFixed(2)}]; without ${result.largest} ${result.without[0].toFixed(2)} [${result.without[1].toFixed(2)}, ${result.without[2].toFixed(2)}]; sessions ${result.sessions.map((entry) => entry.mean.toFixed(2)).join(' ')}; ${result.pass ? 'clears' : 'fails'}`
}

function meanRegret(arm: string, name: string | undefined, split: string | undefined): number {
	return meanOf(fresh.filter((run) => run.name === name && run.split === split).map((run) => scoreOf(run, arm, 'regret')))
}

function ruleOn(arm: string): string {
	const within = decisionRuns.filter((run) => run.split === 'interpolate')
	const beyond = decisionRuns.filter((run) => run.split === 'extrapolate')
	const regretWithin = clears(within, (run) => scoreOf(run, 'threshold', 'regret') - scoreOf(run, arm, 'regret'), 11)
	const regretBeyond = clears(beyond, (run) => scoreOf(run, 'threshold', 'regret') - scoreOf(run, arm, 'regret'), 12)
	const accuracyWithin = clears(within, (run) => scoreOf(run, arm, 'accuracy') - scoreOf(run, 'threshold', 'accuracy'), 13)
	const accuracyBeyond = clears(beyond, (run) => scoreOf(run, arm, 'accuracy') - scoreOf(run, 'threshold', 'accuracy'), 14)
	const decisionCells = cellsByPopulation.filter((cell) => decision.includes(cell.name ?? ''))
	const worse = (split: string) =>
		decisionCells.filter((cell) => cell.split === split && meanRegret(arm, cell.name, split) > meanRegret('threshold', cell.name, split) + cell.band)
	const worseWithin = worse('interpolate')
	const worseBeyond = worse('extrapolate')
	const noDecisionOkay = cellsByPopulation
		.filter((cell) => !decision.includes(cell.name ?? ''))
		.every((cell) => meanRegret(arm, cell.name, cell.split) < meanRegret('threshold', cell.name, cell.split) + cell.band)
	const isWithin = regretWithin.pass && accuracyWithin.pass && worseWithin.length === 0 && noDecisionOkay
	const isBeyond = regretBeyond.pass && accuracyBeyond.pass && worseBeyond.length === 0
	const verdict = isWithin && isBeyond ? 'truly better' : isWithin ? 'better within range' : 'not shown'
	console.log(`${arm.padEnd(16)} ${verdict.toUpperCase()}`)
	console.log(`  regret within: ${renderClear(regretWithin)}`)
	console.log(`  regret beyond: ${renderClear(regretBeyond)}`)
	console.log(`  accuracy within: ${renderClear(accuracyWithin)}`)
	console.log(`  accuracy beyond: ${renderClear(accuracyBeyond)}`)
	console.log(`  worse past the band: within ${JSON.stringify(worseWithin.map((cell) => cell.name))} beyond ${JSON.stringify(worseBeyond.map((cell) => cell.name))}; no-decision ok ${noDecisionOkay}`)
	return verdict
}

console.log('\n=== controls on the verdict logic ===')
console.log(`threshold against itself must not qualify: ${ruleOn('threshold')}`)
console.log(`repeat reads each cell's measured cost, a reachable upper reference: ${ruleOn('repeat')}`)

console.log('\n=== rulings against threshold ===')
for (const arm of ORDER) verdicts.set(arm, ruleOn(arm))

const qualifying = ORDER.filter((arm) => verdicts.get(arm) !== 'not shown')
console.log(`\nqualifying in simplicity order: ${JSON.stringify(qualifying)}`)
const leader = qualifying[0]
if (leader !== undefined) {
	console.log(`leader before replacement: ${leader} (${verdicts.get(leader)})`)
	const finalists = qualifying.slice(1).reduce((current, arm) => {
		const claimed = verdicts.get(arm) === 'truly better' ? SPLITS : ['interpolate']
		const beats = claimed.map((split, index) => {
			const result = clears(decisionRuns.filter((run) => run.split === split), (run) => scoreOf(run, current, 'regret') - scoreOf(run, arm, 'regret'), 20 + index)
			console.log(`  ${arm} against ${current} on ${split}: ${renderClear(result)}`)
			return result.pass
		})
		const matched = verdicts.get(current) === 'better within range' || verdicts.get(arm) === 'truly better'
		return beats.every(Boolean) && matched ? arm : current
	}, leader)
	console.log(`LEAD ARM: ${finalists} (${verdicts.get(finalists)})`)
} else {
	console.log('LEAD ARM: none; threshold stands')
}

console.log('\n=== what the refusal signals know: dense* accuracy on kept against flagged cases ===')
for (const signal of ['distance', 'disagreement']) {
	for (const split of SPLITS) {
		const runs = decisionRuns.filter((run) => run.split === split)
		const keptCount = runs.reduce((sum, run) => sum + run.signals[signal].kept.count, 0)
		const flaggedCount = runs.reduce((sum, run) => sum + run.signals[signal].flagged.count, 0)
		const weighted = (part: string, metric: string) => {
			const usable = runs.filter((run) => run.signals[signal][part][metric] !== null)
			const weight = usable.reduce((sum, run) => sum + run.signals[signal][part].count, 0)
			return usable.reduce((sum, run) => sum + run.signals[signal][part][metric] * run.signals[signal][part].count, 0) / Math.max(weight, 1)
		}
		console.log(`${signal.padEnd(14)} ${split.slice(0, 6)}: flags ${((flaggedCount / (keptCount + flaggedCount)) * 100).toFixed(1)}%; dense* accuracy kept ${weighted('kept', 'accuracy').toFixed(1)} flagged ${flaggedCount === 0 ? 'n/a' : weighted('flagged', 'accuracy').toFixed(1)}; threshold accuracy flagged ${flaggedCount === 0 ? 'n/a' : weighted('flaggedThreshold', 'accuracy').toFixed(1)}`)
	}
}

console.log('\n=== absolute regret per decision, microseconds ===')
for (const cell of cellsByPopulation) {
	console.log(`${`${cell.name} ${cell.split?.slice(0, 6)}`.padEnd(26)}${REPORTED.map((arm) => (((cell.regret[arm] ?? 0) / 100) * cell.oracle).toFixed(1).padStart(15)).join('')}  over ${cell.oracle.toFixed(1)}`)
}

if (existsSync('tmp/studies/policies/round2-overhead.json')) console.log(`\nwarm decision cost, microseconds: ${readFileSync('tmp/studies/policies/round2-overhead.json', 'utf8')}`)
console.log('\n=== fit time, milliseconds, by row count ===')
for (const [rows, runs] of group(fresh, (run) => String(run.rows))) {
	console.log(`rows ${rows}: dense* ${meanOf(runs.map((run) => run.fit.denseMs)).toFixed(0)}; linear* ${meanOf(runs.map((run) => run.fit.linearMs)).toFixed(0)}; residual ${meanOf(runs.map((run) => run.fit.residualMs)).toFixed(0)}`)
}

// Part A: the round 1 battery with the new arms beside round 1's recorded arms.
const partA = readLines(process.env.ROUND2A ?? 'tmp/studies/policies/round2a.ndjson')
const roundOne = new Map(
	[...readLines('tmp/studies/policies/synthetic.ndjson'), ...readLines('tmp/studies/policies/real.ndjson')]
		.filter((run) => run.unit !== 'milliseconds')
		.map((run) => [`${run.kind}|${run.name}|${run.noise ?? '-'}|${run.rows}|${run.split}|${run.seed}`, run]),
)
const merged = partA
	.map((run) => ({ run, earlier: roundOne.get(`${run.kind}|${run.name}|${run.noise ?? '-'}|${run.rows}|${run.split}|${run.seed}`) }))
	.filter((entry) => entry.earlier !== undefined && entry.earlier.unit !== 'milliseconds')
console.log(`\npart A runs ${partA.length}, merged ${merged.length}`)
if (merged.length > 0) {
	const ARMS = ['inline', 'threshold', 'formula', 'linear', 'linear+', 'dense', 'dense+', ...ORDER]
	const value = (entry: any, arm: string) => (ORDER.includes(arm) ? entry.run.scores[arm].regret : entry.earlier.scores[arm].regret)
	const cells = [...group(merged, (entry) => `${entry.run.kind}|${entry.run.name}|${entry.run.noise ?? '-'}|${entry.run.rows}|${entry.run.split}`).entries()].map(([key, entries]) => {
		const regret = Object.fromEntries(ARMS.map((arm) => [arm, meanOf(entries.map((entry) => value(entry, arm)))]))
		const aa = entries[0].earlier.repeat === undefined ? undefined : meanOf(entries.map((entry) => entry.earlier.repeat.regret))
		const band = aa === undefined ? 1 : Math.max(1, aa)
		const lowest = Math.min(...ARMS.map((arm) => regret[arm] ?? Infinity))
		return { key, regret, band, lowest, winner: ARMS.find((arm) => (regret[arm] ?? Infinity) < lowest + band) }
	})
	const real = cells.filter((cell) => cell.key.startsWith('real'))
	console.log(`committed rule over ${cells.length} cells (${real.length} real):`)
	for (const arm of ARMS) {
		const misses = real.filter((cell) => (cell.regret[arm] ?? Infinity) >= cell.lowest + cell.band)
		console.log(`  ${arm.padEnd(16)} outside the band on ${misses.length}/${real.length} real cells; within on ${cells.filter((cell) => (cell.regret[arm] ?? Infinity) < cell.lowest + cell.band).length}/${cells.length} overall; wins ${cells.filter((cell) => cell.winner === arm).length}; mean regret ${meanOf(cells.map((cell) => cell.regret[arm] ?? 0)).toFixed(2)}`)
	}
	for (const [name, split] of [['membership', 'extrapolate'], ['sorting', 'extrapolate'], ['xor', 'extrapolate'], ['factors', 'extrapolate'], ['band', 'interpolate'], ['affine', 'extrapolate'], ['power', 'extrapolate'], ['band', 'extrapolate']]) {
		const rows = merged.filter((entry) => entry.run.name === name && entry.run.split === split)
		console.log(`  ${`${name} ${split?.slice(0, 6)}`.padEnd(22)} ${ARMS.filter((arm) => ['threshold', 'linear+', 'dense+', ...ORDER].includes(arm)).map((arm) => `${arm} ${meanOf(rows.map((entry) => value(entry, arm))).toFixed(1)}`).join('; ')}`)
	}
}
