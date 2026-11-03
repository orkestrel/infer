import { describe, it } from 'vitest'
import { writeFileSync } from 'node:fs'
import {
	SYNTH_AS,
	SYNTH_BS,
	applyNoise,
	buildGrid,
	chooseModel,
	createRandom,
	fitArtifact,
	regretPercent,
	splitCells,
	toRows,
} from './lab.js'

// A development surface outside the battery, used only to pick the longer fit's settings.
const development = (a: number, b: number) => ({
	A: 1 + 0.03 * a ** 0.9 * b ** 0.7,
	B: 6 + 0.02 * a ** 0.6 * b,
})

describe('pilot', () => {
	it('picks the longer fit settings on a development surface', async () => {
		const grid = buildGrid(development, SYNTH_AS, SYNTH_BS)
		const lines: string[] = []
		for (const epochs of [160, 500, 1000, 2000, 4000]) {
			for (const rate of [0.03, 0.1, 0.3]) {
				const readings: { hidden: number; regret: number; ms: number }[] = []
				for (const seed of [1, 2, 3]) {
					const random = createRandom(seed * 7919)
					const { train, test } = splitCells(grid, 'interpolate', 54, random)
					const rows = toRows(applyNoise(train, 0.25, random))
					for (const hidden of [0, 8]) {
						const started = performance.now()
						const artifact = await fitArtifact(rows, hidden, epochs, rate, seed)
						readings.push({
							hidden,
							regret: regretPercent(chooseModel(artifact), test),
							ms: performance.now() - started,
						})
					}
				}
				const mean = (hidden: number, key: 'regret' | 'ms') =>
					readings.filter((entry) => entry.hidden === hidden).reduce((sum, entry) => sum + entry[key], 0) / 3
				const line = `epochs=${epochs} rate=${rate} linearRegret=${mean(0, 'regret').toFixed(2)} denseRegret=${mean(8, 'regret').toFixed(2)} linearMs=${mean(0, 'ms').toFixed(0)} denseMs=${mean(8, 'ms').toFixed(0)}`
				lines.push(line)
				console.log(line)
			}
		}
		writeFileSync('tmp/units/policies-pilot.txt', `${lines.join('\n')}\n`)
	}, 900_000)
})
