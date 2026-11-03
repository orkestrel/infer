// Usage: node tmp/probes/rollup.ts
// Rolls the battery's cells up to population and split, for the report and the chart. Throwaway.
import { readFileSync, writeFileSync } from 'node:fs'

const summary = JSON.parse(readFileSync('tmp/studies/policies/summary.json', 'utf8'))
const ARMS = ['inline', 'threshold', 'formula', 'linear', 'linear+', 'dense', 'dense+']
const scope = summary.filter((cell: any) => !cell.key.startsWith('real|milliseconds'))
const groups = new Map<string, any[]>()
for (const cell of scope) {
	const [kind, , name, , , split] = cell.key.split('|')
	const key = `${kind}|${name}|${split}`
	groups.set(key, [...(groups.get(key) ?? []), cell])
}
const meanOf = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length
const rows = [...groups.entries()].map(([key, cells]) => {
	const [kind, name, split] = key.split('|')
	return {
		kind,
		name,
		split,
		cells: cells.length,
		value: meanOf(cells.map((cell) => cell.value)),
		base: meanOf(cells.map((cell) => cell.base)),
		regret: Object.fromEntries(ARMS.map((arm) => [arm, meanOf(cells.map((cell) => cell.regret[arm]))])),
		accuracy: Object.fromEntries(ARMS.map((arm) => [arm, meanOf(cells.map((cell) => cell.accuracy[arm]))])),
		wins: Object.fromEntries(ARMS.map((arm) => [arm, cells.filter((cell) => cell.winner === arm).length])),
	}
})
console.log(`${'population'.padEnd(24)}${ARMS.map((arm) => arm.padStart(10)).join('')}${'value'.padStart(8)}${'baseA'.padStart(7)}  most wins`)
for (const row of rows) {
	const top = Object.entries(row.wins as Record<string, number>).toSorted((left, right) => right[1] - left[1])[0]
	console.log(`${`${row.name} ${row.split.slice(0, 6)}`.padEnd(24)}${ARMS.map((arm) => row.regret[arm].toFixed(1).padStart(10)).join('')}${row.value.toFixed(1).padStart(8)}${row.base.toFixed(0).padStart(7)}  ${top?.[0]} ${top?.[1]}/${row.cells}`)
}
console.log('\naccuracy')
for (const row of rows.filter((entry) => entry.kind === 'real')) {
	console.log(`${`${row.name} ${row.split.slice(0, 6)}`.padEnd(24)}${ARMS.map((arm) => row.accuracy[arm].toFixed(1).padStart(10)).join('')}`)
}
writeFileSync('tmp/studies/policies/rollup.json', JSON.stringify(rows))
const ms = summary.filter((cell: any) => cell.key.startsWith('real|milliseconds'))
const us = summary.filter((cell: any) => cell.key.startsWith('real|microseconds'))
console.log(`\nunit sensitivity, mean regret over real cells: ${ARMS.map((arm) => `${arm} us ${meanOf(us.map((cell: any) => cell.regret[arm])).toFixed(1)} ms ${meanOf(ms.map((cell: any) => cell.regret[arm])).toFixed(1)}`).join('; ')}`)
