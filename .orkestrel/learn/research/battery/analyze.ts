// Usage: node tmp/probes/analyze.ts
// Applies the rulings of the campaign folder's designs/policies.md, read once, to the battery's runs.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'

const FILES = ['tmp/studies/policies/synthetic.ndjson', 'tmp/studies/policies/real.ndjson']
const runs = FILES.flatMap((file) =>
	existsSync(file) ? readFileSync(file, 'utf8').split(/\r\n|\n/).filter(Boolean).map((line) => JSON.parse(line)) : [],
)
const ARMS = ['inline', 'threshold', 'formula', 'linear', 'linear+', 'dense', 'dense+']
const ALL = [...ARMS, 'selected']
const BAND = 1

function keyOf(run: any): string {
	return run.kind === 'real'
		? `real|${run.unit}|${run.name}|-|${run.rows}|${run.split}`
		: `synthetic|-|${run.name}|${run.noise}|${run.rows}|${run.split}`
}

function meanOf(values: number[]): number {
	return values.reduce((sum, value) => sum + value, 0) / values.length
}

const cells = new Map<string, any[]>()
for (const run of runs) cells.set(keyOf(run), [...(cells.get(keyOf(run)) ?? []), run])

const summary = [...cells.entries()].map(([key, group]) => {
	const regret = Object.fromEntries(ALL.map((arm) => [arm, meanOf(group.map((run) => run.scores[arm].regret))]))
	const accuracy = Object.fromEntries(ALL.map((arm) => [arm, meanOf(group.map((run) => run.scores[arm].accuracy))]))
	const value = meanOf(group.map((run) => Math.min(run.scores.fixedA.regret, run.scores.fixedB.regret)))
	const base = meanOf(group.map((run) => run.scores.fixedA.accuracy))
	const lowest = Math.min(...ARMS.map((arm) => regret[arm]))
	const aa = group[0].repeat === undefined ? undefined : meanOf(group.map((run) => run.repeat.regret))
	const band = aa === undefined ? BAND : Math.max(BAND, aa)
	const winner = ARMS.find((arm) => regret[arm] < lowest + band)
	const denominator = group[0].meanOracle === undefined ? undefined : meanOf(group.map((run) => run.meanOracle))
	return { key, group, regret, accuracy, value, base, lowest, aa, band, winner, denominator }
})

console.log(`runs ${runs.length}, cells ${summary.length}`)
const oracleBad = runs.filter((run) => run.scores.oracle.regret > 1e-9 || run.scores.oracle.accuracy < 100 - 1e-9).length
console.log(`control oracle: ${oracleBad} runs off regret 0 and accuracy 100`)
const worstBad = summary.filter(
	(cell) => cell.value >= BAND && ALL.some((arm) => meanOf(cell.group.map((run) => run.scores.worst.regret)) < cell.regret[arm]),
).length
console.log(`control worst: ${worstBad} cells with a decision where worst beats a real arm`)
const shuffledRuns = runs.filter((run) => run.shuffled !== undefined && run.unit !== 'milliseconds')
for (const population of [...new Set(shuffledRuns.map((run) => `${run.kind}|${run.name}`))]) {
	const group = shuffledRuns.filter((run) => `${run.kind}|${run.name}` === population)
	const gain = meanOf(group.map((run) => run.shuffled.accuracy - Math.max(run.scores.fixedA.accuracy, run.scores.fixedB.accuracy)))
	console.log(`control shuffled ${population}: ${gain.toFixed(1)} points over ${group.length} runs ${gain < BAND ? 'ok' : 'VIOLATED'}`)
}
for (const [name, arm] of [
	['constant', 'threshold'],
	['constant', 'formula'],
	['constant', 'linear+'],
	['constant', 'dense+'],
	['affine', 'formula'],
] as const) {
	const cell = summary.find((entry) => entry.key === `synthetic|-|${name}|0|108|interpolate`)
	console.log(`control ${name} ${arm}: regret ${cell?.regret[arm]?.toFixed(3)} ${cell !== undefined && cell.regret[arm] < BAND ? 'ok' : 'VIOLATED'}`)
}
const xor = summary.find((entry) => entry.key === 'synthetic|-|xor|0|108|interpolate')
console.log(`control xor: linear+ ${xor?.regret['linear+']?.toFixed(2)} dense+ ${xor?.regret['dense+']?.toFixed(2)} ${xor !== undefined && xor.regret['linear+'] > xor.regret['dense+'] ? 'ok' : 'VIOLATED'}`)

const heading = ALL.map((arm) => arm.padStart(10)).join('')
for (const kind of ['real|microseconds', 'real|milliseconds', 'synthetic|-']) {
	console.log(`\n=== ${kind}: mean regret percent ===`)
	console.log(`${'cell'.padEnd(36)}${heading}${'value'.padStart(8)}${'baseA'.padStart(7)}${'band'.padStart(7)}  winner`)
	for (const cell of summary.filter((entry) => entry.key.startsWith(kind))) {
		const [, , name, noise, rows, split] = cell.key.split('|')
		const label = `${name}${noise === '-' ? '' : ` s=${noise}`} n=${rows} ${split?.slice(0, 6)}`
		console.log(`${label.padEnd(36)}${ALL.map((arm) => cell.regret[arm].toFixed(1).padStart(10)).join('')}${cell.value.toFixed(1).padStart(8)}${cell.base.toFixed(0).padStart(7)}${cell.band.toFixed(1).padStart(7)}  ${cell.winner}`)
	}
}

const scope = summary.filter((cell) => !cell.key.startsWith('real|milliseconds'))
const realCells = summary.filter((cell) => cell.key.startsWith('real|microseconds'))
const groups: readonly (readonly [string, typeof summary])[] = [
	['all ruling cells', scope],
	['real cells', realCells],
	['synthetic cells', scope.filter((cell) => cell.key.startsWith('synthetic'))],
]
for (const [label, group] of groups) {
	console.log(`\n--- ${label} (${group.length}) ---`)
	console.log(`cell wins: ${JSON.stringify(Object.fromEntries(ARMS.map((arm) => [arm, group.filter((cell) => cell.winner === arm).length])))}`)
	console.log(`within the band of the best: ${JSON.stringify(Object.fromEntries(ALL.map((arm) => [arm, group.filter((cell) => cell.regret[arm] < cell.lowest + cell.band).length])))}`)
	console.log(`largest gap to the best: ${JSON.stringify(Object.fromEntries(ALL.map((arm) => [arm, Number(Math.max(...group.map((cell) => cell.regret[arm] - cell.lowest)).toFixed(1))])))}`)
	console.log(`mean regret: ${JSON.stringify(Object.fromEntries(ALL.map((arm) => [arm, Number(meanOf(group.map((cell) => cell.regret[arm])).toFixed(2))])))}`)
	console.log(`mean accuracy: ${JSON.stringify(Object.fromEntries(ALL.map((arm) => [arm, Number(meanOf(group.map((cell) => cell.accuracy[arm])).toFixed(1))])))}`)
}

console.log('\n=== consistent-winner ruling: within the band on every real cell, and the most cell wins ===')
for (const arm of ALL) {
	const misses = realCells.filter((cell) => cell.regret[arm] >= cell.lowest + cell.band)
	console.log(`${arm.padEnd(10)} real cells outside the band ${misses.length}/${realCells.length}; largest gap ${Math.max(0, ...realCells.map((cell) => cell.regret[arm] - cell.lowest)).toFixed(1)}`)
}
const picks = runs.filter((run) => run.unit !== 'milliseconds').reduce((tally: Record<string, number>, run) => ({ ...tally, [run.scores.selected.pick]: (tally[run.scores.selected.pick] ?? 0) + 1 }), {})
console.log(`selected picks: ${JSON.stringify(picks)}`)

if (existsSync('tmp/studies/policies/overhead.json')) {
	const overhead = JSON.parse(readFileSync('tmp/studies/policies/overhead.json', 'utf8'))
	console.log(`\nwarm overhead, microseconds: ${JSON.stringify(Object.fromEntries(Object.entries(overhead).map(([key, value]) => [key, Number((value as number).toFixed(2))])))}`)
	const cost: Record<string, number> = { inline: 0, threshold: overhead.threshold, formula: overhead.formula, linear: overhead.linearReused, 'linear+': overhead.linearReused, dense: overhead.denseReused, 'dense+': overhead.denseReused }
	console.log('=== real cells: absolute regret per decision (microseconds), overhead charged, and the matters ruling ===')
	console.log(`${'cell'.padEnd(30)}${'meanJob'.padStart(10)}${'value'.padStart(8)}${'A/A'.padStart(7)}  best charged  ${ARMS.map((arm) => arm.padStart(9)).join('')}  matters`)
	for (const cell of realCells) {
		const mean = cell.denominator ?? 1
		const charged = Object.fromEntries(Object.entries(cost).map(([arm, micro]) => [arm, cell.regret[arm] + (micro / mean) * 100]))
		const best = Object.entries(charged).toSorted((left, right) => left[1] - right[1])[0]
		const [, , name, , rows, split] = cell.key.split('|')
		const absolute = ARMS.map((arm) => ((cell.regret[arm] / 100) * mean).toFixed(1).padStart(9)).join('')
		console.log(`${`${name} n=${rows} ${split?.slice(0, 6)}`.padEnd(30)}${mean.toFixed(1).padStart(10)}${cell.value.toFixed(1).padStart(8)}${(cell.aa ?? 0).toFixed(1).padStart(7)}  ${`${best?.[0]} ${best?.[1]?.toFixed(1)}`.padEnd(12)}  ${absolute}  ${cell.value >= 5 && (best?.[1] ?? Infinity) < cell.value}`)
	}
}
writeFileSync('tmp/studies/policies/summary.json', JSON.stringify(summary.map(({ group, ...rest }) => rest)))
