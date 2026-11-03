import { computeCostFeatures, predictCosts, predictCostFormula, selectCostRule } from '@app/core'
import { Regressor } from '@src/core'
import { describe, it } from 'vitest'
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import type { Chooser, Cost } from './lab.js'
import {
	chooseModel,
	createRandom,
	fitArtifact,
	fitFormula,
	fitRule,
	scoreArms,
	scoreChooser,
	shuffle,
	splitCells,
	toRows,
} from './lab.js'

// The real part of the battery, with the A/A arm the amendment in designs/policies.md adds.
const PUSHED = { epochs: 1000, rate: 0.1 }
const SEEDS = Number(process.env.SEEDS ?? 5)
const OUT = process.env.OUT ?? 'tmp/studies/policies/real.ndjson'

function identify(text: string): number {
	return Array.from(text).reduce((hash, character) => Math.imul(hash ^ character.charCodeAt(0), 16777619) >>> 0, 2166136261)
}

function permuted(train: readonly Cost[], random: () => number): readonly Cost[] {
	const costs = shuffle(train.map((cell) => ({ A: cell.A, B: cell.B })), random)
	return train.map((cell, index) => ({ a: cell.a, b: cell.b, A: costs[index]?.A ?? cell.A, B: costs[index]?.B ?? cell.B }))
}

function medianMicro(step: () => unknown): number {
	for (let index = 0; index < 2000; index += 1) step()
	const readings: number[] = []
	for (let index = 0; index < 2001; index += 1) {
		const started = performance.now()
		step()
		readings.push(performance.now() - started)
	}
	return (readings.toSorted((left, right) => left - right)[1000] ?? 0) * 1000
}

describe('real battery', () => {
	it('runs the real population runs', async () => {
		mkdirSync('tmp/studies/policies', { recursive: true })
		const sessions = ['1', '2', '3'].map((session) =>
			JSON.parse(readFileSync(`tmp/studies/policies/real-${session}.json`, 'utf8')),
		)
		for (const unit of ['microseconds', 'milliseconds']) {
			const scale = unit === 'microseconds' ? 1000 : 1
			for (const name of ['membership', 'sorting', 'cloning']) {
				for (const rows of [12, 24, 40]) {
					for (const split of ['interpolate', 'extrapolate']) {
						for (const seed of Array.from({ length: SEEDS }, (_, index) => index + 1)) {
							const random = createRandom(identify(`${name}|${unit}|${rows}|${split}|${seed}`))
							const fitSession = seed % 3
							const fitCells: readonly Cost[] = sessions[fitSession][name].map((cell: Cost) => ({
								a: cell.a,
								b: cell.b,
								A: cell.A * scale,
								B: cell.B * scale,
							}))
							const others = sessions.filter((_, index) => index !== fitSession)
							const scoring = new Map(
								others[0][name].map((cell: Cost, index: number) => {
									const second = others[1][name][index]
									return [
										`${cell.a}x${cell.b}`,
										{ A: ((cell.A + second.A) / 2) * scale, B: ((cell.B + second.B) / 2) * scale },
									]
								}),
							)
							const measured = new Map(fitCells.map((cell) => [`${cell.a}x${cell.b}`, cell]))
							const { train, test } = splitCells(fitCells, split, rows, random)
							const held = test.map((cell) => ({
								a: cell.a,
								b: cell.b,
								...(scoring.get(`${cell.a}x${cell.b}`) as { A: number; B: number }),
							}))
							const meanOracle = held.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0) / held.length
							const scores = await scoreArms(train, held, seed, PUSHED, random)
							const repeat: Chooser = (a, b) => {
								const cell = measured.get(`${a}x${b}`)
								return cell !== undefined && cell.A <= cell.B ? 'A' : 'B'
							}
							const shuffledArtifact = await fitArtifact(toRows(permuted(train, random)), 8, PUSHED.epochs, PUSHED.rate, seed)
							appendFileSync(
								OUT,
								`${JSON.stringify({
									kind: 'real',
									unit,
									name,
									rows,
									split,
									seed,
									fitSession,
									meanOracle,
									testCells: held.length,
									scores,
									repeat: scoreChooser(repeat, held),
									shuffled: scoreChooser(chooseModel(shuffledArtifact), held),
								})}\n`,
							)
						}
					}
				}
				console.log(`real ${name} ${unit} done at ${new Date().toISOString()}`)
			}
		}
	}, 3_000_000)

	it('reads warm decision cost', async () => {
		const session = JSON.parse(readFileSync('tmp/studies/policies/real-1.json', 'utf8'))
		const cells: readonly Cost[] = session.membership.map((cell: Cost) => ({ a: cell.a, b: cell.b, A: cell.A * 1000, B: cell.B * 1000 }))
		const rows = toRows(cells.slice(0, 40))
		const rule = fitRule(rows)
		const formula = fitFormula(rows)
		const linear = await fitArtifact(rows, 0, PUSHED.epochs, PUSHED.rate, 1)
		const dense = await fitArtifact(rows, 8, PUSHED.epochs, PUSHED.rate, 1)
		const decide = (artifact: typeof linear): Chooser => {
			const predictor = new Regressor(artifact)
			return (a, b) => (predictor.predict(computeCostFeatures(a, b, 'inline')) <= predictor.predict(computeCostFeatures(a, b, 'worker')) ? 'A' : 'B')
		}
		const linearWarm = decide(linear)
		const denseWarm = decide(dense)
		const reading = {
			threshold: medianMicro(() => selectCostRule(rule, 256, 24)),
			formula: medianMicro(() => predictCostFormula(formula, 256, 24)),
			linearReused: medianMicro(() => linearWarm(256, 24)),
			denseReused: medianMicro(() => denseWarm(256, 24)),
			linearRebuilt: medianMicro(() => predictCosts(linear, 256, 24)),
			denseRebuilt: medianMicro(() => predictCosts(dense, 256, 24)),
		}
		console.log(JSON.stringify(reading))
		writeFileSync('tmp/studies/policies/overhead.json', JSON.stringify(reading))
	}, 600_000)
})
