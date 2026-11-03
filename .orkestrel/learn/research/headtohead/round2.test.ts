import { describe, it } from 'vitest'
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import type { Chooser, Cost } from './lab.js'
import {
	SYNTHETIC,
	SYNTH_AS,
	SYNTH_BS,
	applyNoise,
	buildGrid,
	chooseModel,
	chooseThreshold,
	createRandom,
	fitArtifact,
	fitRule,
	scoreChooser,
	splitCells,
	toRows,
} from './lab.js'
import {
	blendEstimators,
	chooseEstimate,
	createDistanceSignal,
	fitEstimator,
	fitResidual,
	scoreSubset,
} from './labstar.js'

// Part A reruns round 1's exact splits with the new arms; part B is the fresh head-to-head.
const PART = process.env.PART ?? 'a'
const STAR = { epochs: Number(process.env.STAR_EPOCHS ?? 2000), rate: 0.1 }
const PLUS = { epochs: Number(process.env.PLUS_EPOCHS ?? 1000), rate: 0.1 }
const SEEDS = Number(process.env.SEEDS ?? 15)
const OUT = process.env.OUT ?? `tmp/studies/policies/round2${PART}.ndjson`

function identify(text: string): number {
	return Array.from(text).reduce((hash, character) => Math.imul(hash ^ character.charCodeAt(0), 16777619) >>> 0, 2166136261)
}

function readLines(path: string): readonly any[] {
	return existsSync(path)
		? readFileSync(path, 'utf8').split(/\r\n|\n/).filter(Boolean).map((line) => JSON.parse(line))
		: []
}

async function scoreArms2(train: readonly Cost[], test: readonly Cost[], seed: number) {
	const rows = toRows(train)
	const threshold = chooseThreshold(fitRule(rows))
	const startedDense = performance.now()
	const denseEstimate = await fitEstimator(rows, 8, STAR.epochs, STAR.rate, seed)
	const denseMs = performance.now() - startedDense
	const startedLinear = performance.now()
	const linearEstimate = await fitEstimator(rows, 0, STAR.epochs, STAR.rate, seed)
	const linearMs = performance.now() - startedLinear
	const startedResidual = performance.now()
	const residualEstimate = await fitResidual(rows, linearEstimate, STAR.epochs, STAR.rate, seed)
	const residualMs = performance.now() - startedResidual + linearMs
	const dense = chooseEstimate(denseEstimate)
	const linear = chooseEstimate(linearEstimate)
	const blend = chooseEstimate(blendEstimators(linearEstimate, denseEstimate))
	const residual = chooseEstimate(residualEstimate)
	const far = createDistanceSignal(train)
	const disagree = (a: number, b: number) => linear(a, b) !== dense(a, b)
	const denseOrThresholdByDistance: Chooser = (a, b) => (far(a, b) ? threshold(a, b) : dense(a, b))
	const denseOrThresholdByDisagreement: Chooser = (a, b) => (disagree(a, b) ? threshold(a, b) : dense(a, b))
	const oracleMean = test.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0) / test.length
	const readSignal = (flagged: (a: number, b: number) => boolean) => ({
		kept: scoreSubset(dense, test, (cell) => !flagged(cell.a, cell.b), oracleMean),
		flagged: scoreSubset(dense, test, (cell) => flagged(cell.a, cell.b), oracleMean),
		flaggedThreshold: scoreSubset(threshold, test, (cell) => flagged(cell.a, cell.b), oracleMean),
	})
	return {
		fit: { denseMs, linearMs, residualMs },
		oracleMean,
		testCells: test.length,
		scores: {
			threshold: scoreChooser(threshold, test),
			'dense*': scoreChooser(dense, test),
			'linear*': scoreChooser(linear, test),
			blend: scoreChooser(blend, test),
			residual: scoreChooser(residual, test),
			'dense*distance': scoreChooser(denseOrThresholdByDistance, test),
			'dense*disagree': scoreChooser(denseOrThresholdByDisagreement, test),
			fixedA: scoreChooser(() => 'A', test),
			fixedB: scoreChooser(() => 'B', test),
		},
		signals: { distance: readSignal(far), disagreement: readSignal(disagree) },
		dense,
	}
}

function sessionCells(session: any, name: string, scale: number): readonly Cost[] {
	return session[name].map((cell: Cost) => ({ a: cell.a, b: cell.b, A: cell.A * scale, B: cell.B * scale }))
}

function scoringCells(sessions: readonly any[], fitSession: number, name: string, scale: number) {
	const others = sessions.filter((_, index) => index !== fitSession)
	return new Map(
		others[0][name].map((cell: Cost, index: number) => {
			const second = others[1][name][index]
			return [`${cell.a}x${cell.b}`, { A: ((cell.A + second.A) / 2) * scale, B: ((cell.B + second.B) / 2) * scale }]
		}),
	)
}

describe('round 2', () => {
	it('part a: round 1 splits with the new arms', async () => {
		if (PART !== 'a' && PART !== 'a-real' && PART !== 'a-synthetic') return
		mkdirSync('tmp/studies/policies', { recursive: true })
		const first = new Map(
			[...readLines('tmp/studies/policies/synthetic.ndjson'), ...readLines('tmp/studies/policies/real.ndjson')].map(
				(run) => [`${run.kind}|${run.unit ?? '-'}|${run.name}|${run.noise ?? '-'}|${run.rows}|${run.split}|${run.seed}`, run],
			),
		)
		const report = { part: PART, thresholdWorst: 0, plusWorst: 0, unitMismatches: 0, unitChecks: 0, runs: 0 }
		const synthSeeds = Number(process.env.SYNTH_SEEDS ?? 3)
		if (PART !== 'a-real') {
			for (const [name, surface] of Object.entries(SYNTHETIC)) {
				const grid = buildGrid(surface, SYNTH_AS, SYNTH_BS)
				for (const noise of [0, 0.25]) {
					for (const rows of [18, 54, 108]) {
						for (const split of ['interpolate', 'extrapolate']) {
							for (const seed of Array.from({ length: synthSeeds }, (_, index) => index + 1)) {
								const random = createRandom(identify(`${name}|${noise}|${rows}|${split}|${seed}`))
								const { train, test } = splitCells(grid, split, rows, random)
								const noisy = applyNoise(train, noise, random)
								const { dense, ...scores } = await scoreArms2(noisy, test, seed)
								const earlier = first.get(`synthetic|-|${name}|${noise}|${rows}|${split}|${seed}`)
								if (earlier === undefined) throw new Error('A round 1 run is missing.')
								report.thresholdWorst = Math.max(report.thresholdWorst, Math.abs(scores.scores.threshold.regret - earlier.scores.threshold.regret))
								report.runs += 1
								appendFileSync(OUT, `${JSON.stringify({ kind: 'synthetic', name, noise, rows, split, seed, ...scores })}\n`)
							}
						}
					}
				}
				console.log(`synthetic ${name} done at ${new Date().toISOString()}`)
			}
		}
		if (PART !== 'a-synthetic') {
			const sessions = ['1', '2', '3'].map((session) => JSON.parse(readFileSync(`tmp/studies/policies/real-${session}.json`, 'utf8')))
			for (const name of ['membership', 'sorting', 'cloning']) {
				for (const rows of [12, 24, 40]) {
					for (const split of ['interpolate', 'extrapolate']) {
						for (const seed of [1, 2, 3, 4, 5]) {
							const random = createRandom(identify(`${name}|microseconds|${rows}|${split}|${seed}`))
							const fitSession = seed % 3
							const fitCells = sessionCells(sessions[fitSession], name, 1000)
							const scoring = scoringCells(sessions, fitSession, name, 1000)
							const { train, test } = splitCells(fitCells, split, rows, random)
							const held = test.map((cell) => ({ a: cell.a, b: cell.b, ...(scoring.get(`${cell.a}x${cell.b}`) as { A: number; B: number }) }))
							const { dense, ...scores } = await scoreArms2(train, held, seed)
							const plus = scoreChooser(chooseModel(await fitArtifact(toRows(train), 8, PLUS.epochs, PLUS.rate, seed)), held)
							const earlier = first.get(`real|microseconds|${name}|-|${rows}|${split}|${seed}`)
							if (earlier === undefined) throw new Error('A round 1 run is missing.')
							report.thresholdWorst = Math.max(report.thresholdWorst, Math.abs(scores.scores.threshold.regret - earlier.scores.threshold.regret))
							report.plusWorst = Math.max(report.plusWorst, Math.abs(plus.regret - earlier.scores['dense+'].regret))
							const inMilliseconds = chooseEstimate(
								await fitEstimator(toRows(train.map((cell) => ({ ...cell, A: cell.A / 1000, B: cell.B / 1000 }))), 8, STAR.epochs, STAR.rate, seed),
							)
							report.unitChecks += held.length
							report.unitMismatches += held.filter((cell) => inMilliseconds(cell.a, cell.b) !== dense(cell.a, cell.b)).length
							report.runs += 1
							appendFileSync(OUT, `${JSON.stringify({ kind: 'real', unit: 'microseconds', name, rows, split, seed, fitSession, ...scores, plus })}\n`)
						}
					}
				}
				console.log(`real ${name} done at ${new Date().toISOString()}`)
			}
		}
		console.log(`PART A CONTROLS ${JSON.stringify(report)}`)
		appendFileSync('tmp/studies/policies/round2-controls.txt', `${JSON.stringify(report)}\n`)
	}, 7_000_000)

	it('part b: the fresh head-to-head', async () => {
		if (PART !== 'b') return
		mkdirSync('tmp/studies/policies', { recursive: true })
		const labels = (process.env.SESSIONS ?? '4,5,6').split(',')
		const sessions = labels.map((session) => JSON.parse(readFileSync(`tmp/studies/policies/real-${session}.json`, 'utf8')))
		for (const name of ['membership', 'sorting', 'cloning', 'topk', 'counting']) {
			for (const rows of [12, 24, 40]) {
				for (const split of ['interpolate', 'extrapolate']) {
					for (const seed of Array.from({ length: SEEDS }, (_, index) => index + 1)) {
						const random = createRandom(identify(`fresh|${name}|${rows}|${split}|${seed}`))
						const fitSession = seed % 3
						const fitCells = sessionCells(sessions[fitSession], name, 1000)
						const scoring = scoringCells(sessions, fitSession, name, 1000)
						const measured = new Map(fitCells.map((cell) => [`${cell.a}x${cell.b}`, cell]))
						const { train, test } = splitCells(fitCells, split, rows, random)
						const held = test.map((cell) => ({ a: cell.a, b: cell.b, ...(scoring.get(`${cell.a}x${cell.b}`) as { A: number; B: number }) }))
						const { dense, ...scores } = await scoreArms2(train, held, seed)
						const plus = scoreChooser(chooseModel(await fitArtifact(toRows(train), 8, PLUS.epochs, PLUS.rate, seed)), held)
						const repeat: Chooser = (a, b) => {
							const cell = measured.get(`${a}x${b}`)
							return cell !== undefined && cell.A <= cell.B ? 'A' : 'B'
						}
						appendFileSync(
							OUT,
							`${JSON.stringify({
								kind: 'real',
								name,
								rows,
								split,
								seed,
								fitSession,
								settings: { starEpochs: STAR.epochs, plusEpochs: PLUS.epochs, sessions: labels.join(','), seeds: SEEDS },
								...scores,
								plus,
								repeat: scoreChooser(repeat, held),
							})}\n`,
						)
					}
				}
				console.log(`fresh ${name} n=${rows} done at ${new Date().toISOString()}`)
			}
		}
		// Warm decision cost, an input to the performance pass; no ruling charges it.
		const rows = toRows(sessionCells(sessions[0], 'counting', 1000).slice(0, 40))
		const linearEstimate = await fitEstimator(rows, 0, STAR.epochs, STAR.rate, 1)
		const denseEstimate = await fitEstimator(rows, 8, STAR.epochs, STAR.rate, 1)
		const residualEstimate = await fitResidual(rows, linearEstimate, STAR.epochs, STAR.rate, 1)
		const rule = chooseThreshold(fitRule(rows))
		const dense = chooseEstimate(denseEstimate)
		const linear = chooseEstimate(linearEstimate)
		const blend = chooseEstimate(blendEstimators(linearEstimate, denseEstimate))
		const residual = chooseEstimate(residualEstimate)
		const medianMicro = (step: () => unknown): number => {
			for (let index = 0; index < 2000; index += 1) step()
			const readings: number[] = []
			for (let index = 0; index < 2001; index += 1) {
				const started = performance.now()
				step()
				readings.push(performance.now() - started)
			}
			return (readings.toSorted((left, right) => left - right)[1000] ?? 0) * 1000
		}
		writeFileSync(
			'tmp/studies/policies/round2-overhead.json',
			JSON.stringify({
				threshold: medianMicro(() => rule(256, 24)),
				'linear*': medianMicro(() => linear(256, 24)),
				'dense*': medianMicro(() => dense(256, 24)),
				blend: medianMicro(() => blend(256, 24)),
				residual: medianMicro(() => residual(256, 24)),
			}),
		)
	}, 7_000_000)
})
