import { computeCostFeatures, predictCosts, selectCostRule, predictCostFormula } from '@app/core'
import { Regressor } from '@src/core'
import { describe, it } from 'vitest'
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import type { Chooser, Cost } from './lab.js'
import {
	SYNTHETIC,
	SYNTH_AS,
	SYNTH_BS,
	applyNoise,
	buildGrid,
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

const PUSHED = { epochs: Number(process.env.PUSHED_EPOCHS ?? 2000), rate: Number(process.env.PUSHED_RATE ?? 0.1) }
const SEEDS = Number(process.env.SEEDS ?? 5)
const OUT = process.env.OUT ?? 'tmp/studies/policies/battery.ndjson'
const PART = process.env.PART ?? 'all'

function identify(text: string): number {
	return Array.from(text).reduce((hash, character) => Math.imul(hash ^ character.charCodeAt(0), 16777619) >>> 0, 2166136261)
}

function permuted(train: readonly Cost[], random: () => number): readonly Cost[] {
	const costs = shuffle(train.map((cell) => ({ A: cell.A, B: cell.B })), random)
	return train.map((cell, index) => ({ a: cell.a, b: cell.b, A: costs[index]?.A ?? cell.A, B: costs[index]?.B ?? cell.B }))
}

async function shuffledControl(train: readonly Cost[], test: readonly Cost[], seed: number, random: () => number) {
	const artifact = await fitArtifact(toRows(permuted(train, random)), 8, PUSHED.epochs, PUSHED.rate, seed)
	return scoreChooser(chooseModel(artifact), test)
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

describe('battery', () => {
	it('runs the synthetic population runs', async () => {
		if (PART !== 'all' && PART !== 'synthetic') return
		mkdirSync('tmp/studies/policies', { recursive: true })
		for (const [name, surface] of Object.entries(SYNTHETIC)) {
			const grid = buildGrid(surface, SYNTH_AS, SYNTH_BS)
			for (const noise of [0, 0.25]) {
				for (const rows of [18, 54, 108]) {
					for (const split of ['interpolate', 'extrapolate']) {
						for (const seed of Array.from({ length: SEEDS }, (_, index) => index + 1)) {
							const random = createRandom(identify(`${name}|${noise}|${rows}|${split}|${seed}`))
							const { train, test } = splitCells(grid, split, rows, random)
							const noisy = applyNoise(train, noise, random)
							const scores = await scoreArms(noisy, test, seed, PUSHED, random)
							const shuffled = noise === 0 ? await shuffledControl(noisy, test, seed, random) : undefined
							appendFileSync(
								OUT,
								`${JSON.stringify({ kind: 'synthetic', name, noise, rows, split, seed, scores, shuffled })}\n`,
							)
						}
					}
				}
			}
			console.log(`synthetic ${name} done at ${new Date().toISOString()}`)
		}
	}, 3_000_000)

	it('runs the real population runs', async () => {
		if (PART !== 'all' && PART !== 'real') return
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
							const { train, test } = splitCells(fitCells, split, rows, random)
							const held = test.map((cell) => ({ a: cell.a, b: cell.b, ...(scoring.get(`${cell.a}x${cell.b}`) as { A: number; B: number }) }))
							const meanOracle = held.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0) / held.length
							const scores = await scoreArms(train, held, seed, PUSHED, random)
							const shuffled = await shuffledControl(train, held, seed, random)
							appendFileSync(
								OUT,
								`${JSON.stringify({ kind: 'real', unit, name, rows, split, seed, fitSession, meanOracle, scores, shuffled })}\n`,
							)
						}
					}
				}
				console.log(`real ${name} ${unit} done at ${new Date().toISOString()}`)
			}
		}
	}, 3_000_000)

	it('reads warm decision cost', async () => {
		if (PART !== 'all' && PART !== 'real') return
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
