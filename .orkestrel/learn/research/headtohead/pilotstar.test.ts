import { describe, it } from 'vitest'
import { writeFileSync } from 'node:fs'
import { SYNTH_AS, SYNTH_BS, applyNoise, buildGrid, createRandom, regretPercent, splitCells, toRows } from './lab.js'
import { chooseStar, fitStar } from './labstar.js'

// The same development surface round 1's pilot used, outside the battery.
const development = (a: number, b: number) => ({
	A: 1 + 0.03 * a ** 0.9 * b ** 0.7,
	B: 6 + 0.02 * a ** 0.6 * b,
})

describe('pilot of the scale-free target', () => {
	it('checks whether a longer fit than 1000 epochs at rate 0.1 gains anything', async () => {
		const grid = buildGrid(development, SYNTH_AS, SYNTH_BS)
		const lines: string[] = []
		for (const rows of [18, 54]) {
			for (const [epochs, rate] of [
				[1000, 0.1],
				[2000, 0.1],
				[4000, 0.1],
			]) {
				const readings = await Promise.all(
					[1, 2, 3].map(async (seed) => {
						const random = createRandom(seed * 7919)
						const { train, test } = splitCells(grid, 'interpolate', rows, random)
						const fitted = toRows(applyNoise(train, 0.25, random))
						const started = performance.now()
						const artifact = await fitStar(fitted, epochs ?? 0, rate ?? 0, seed)
						return { regret: regretPercent(chooseStar(artifact), test), ms: performance.now() - started }
					}),
				)
				const line = `rows=${rows} epochs=${epochs} rate=${rate} regret=${(readings.reduce((sum, entry) => sum + entry.regret, 0) / 3).toFixed(2)} ms=${(readings.reduce((sum, entry) => sum + entry.ms, 0) / 3).toFixed(0)}`
				lines.push(line)
				console.log(line)
			}
		}
		writeFileSync('tmp/units/star-pilot.txt', `${lines.join('\n')}\n`)
	}, 300_000)
})
