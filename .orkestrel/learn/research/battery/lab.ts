// Shared parts of the policy battery: populations, sampling, arms, and scoring. Throwaway instrument;
// `designs/policies.md` in the campaign folder fixes what it measures.
import type { CostFormula, CostRow, CostRule } from '@app/core'
import type { Regression } from '@src/core'
import {
	COST_EPOCHS,
	COST_TRAINING,
	buildCostRow,
	computeCostFeatures,
	fitCostLine,
	fitCostRule,
	predictCostFormula,
	predictCosts,
	selectCostRule,
} from '@app/core'
import { RegressionTrainer } from '@src/core'

export type Cost = { readonly a: number; readonly b: number; readonly A: number; readonly B: number }
export type Choice = 'A' | 'B'
export type Chooser = (a: number, b: number) => Choice

export const SYNTH_AS = Object.freeze([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512])
export const SYNTH_BS = Object.freeze([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48])
export const REAL_AS = Object.freeze([1, 4, 16, 64, 128, 256, 384, 512])
export const REAL_BS = Object.freeze([1, 2, 4, 8, 16, 24, 32, 48])
export const MAX_S = 512 * 48

/** Seeded generator, so a seed names a whole run. */
export function createRandom(seed: number): () => number {
	const state = new Uint32Array([seed >>> 0])
	return () => {
		state[0] = (state[0] + 0x6d2b79f5) >>> 0
		const first = Math.imul(state[0] ^ (state[0] >>> 15), 1 | state[0])
		const second = (first + Math.imul(first ^ (first >>> 7), 61 | first)) ^ first
		return ((second ^ (second >>> 14)) >>> 0) / 4294967296
	}
}

export function shuffle<T>(values: readonly T[], random: () => number): readonly T[] {
	return values
		.map((value) => ({ value, key: random() }))
		.toSorted((left, right) => left.key - right.key)
		.map((entry) => entry.value)
}

export function normalLog(a: number): number {
	return Math.log1p(a)
}

export const SYNTHETIC: Readonly<Record<string, (a: number, b: number) => { A: number; B: number }>> = Object.freeze({
	constant: (a, b) => ({ A: 1 + 0.002 * a * b, B: 3 + 0.004 * a * b }),
	reversed: (a, b) => ({ A: 3 + 0.004 * a * b, B: 1 + 0.002 * a * b }),
	affine: (a, b) => ({ A: 1 + 0.01 * a * b, B: 20 + 0.002 * a * b }),
	power: (a, b) => ({ A: 0.02 * (a * b) ** 1.3, B: 1.5 * (a * b) ** 0.6 }),
	factors: (a, b) => ({ A: 1 + 0.6 * b + 0.001 * a, B: 8 + 0.1 * b + 0.001 * a }),
	band: (a, b) => {
		const w = Math.log1p(a * b) / Math.log1p(MAX_S)
		const A = 2 + 30 * w
		return { A, B: A * (1.6 - 1.2 * Math.exp(-(((w - 0.55) / 0.15) ** 2))) }
	},
	xor: (a, b) => {
		const u = Math.log1p(a) / Math.log1p(512)
		const v = Math.log1p(b) / Math.log1p(48)
		const p = (u - 0.5) * (v - 0.5)
		return { A: 10 * Math.exp(3 * p), B: 10 * Math.exp(-3 * p) }
	},
	faint: (a, b) => ({ A: 5 + 0.002 * a * b, B: 5.2 + 0.00204 * a * b }),
})

export function buildGrid(
	surface: (a: number, b: number) => { A: number; B: number },
	as: readonly number[],
	bs: readonly number[],
): readonly Cost[] {
	return as.flatMap((a) => bs.map((b) => ({ a, b, ...surface(a, b) })))
}

export function splitCells(
	grid: readonly Cost[],
	split: string,
	rows: number,
	random: () => number,
): { readonly train: readonly Cost[]; readonly test: readonly Cost[] } {
	if (split === 'interpolate') {
		const mixed = shuffle(grid, random)
		return { train: mixed.slice(0, rows), test: mixed.slice(rows) }
	}
	const ordered = grid.toSorted((left, right) => left.a * left.b - right.a * right.b)
	const cut = Math.floor(ordered.length * 0.6)
	return {
		train: shuffle(ordered.slice(0, cut), random).slice(0, rows),
		test: ordered.slice(cut),
	}
}

export function applyNoise(cells: readonly Cost[], sigma: number, random: () => number): readonly Cost[] {
	if (sigma === 0) return cells
	const normal = () =>
		Math.sqrt(-2 * Math.log(Math.max(random(), 1e-12))) * Math.cos(2 * Math.PI * random())
	return cells.map((cell) => ({
		...cell,
		A: cell.A * Math.exp(sigma * normal()),
		B: cell.B * Math.exp(sigma * normal()),
	}))
}

export function toRows(cells: readonly Cost[]): readonly CostRow[] {
	return cells.map((cell, index) =>
		buildCostRow(
			{
				id: `row-${index}`,
				family: `row-${index}`,
				split: 'train',
				count: cell.a,
				factors: cell.b,
			},
			[{ inline: cell.A, worker: cell.B, order: ['inline', 'worker'] }],
		),
	)
}

export function toVenue(choice: string): Choice {
	return choice === 'inline' ? 'A' : 'B'
}

export async function fitArtifact(
	rows: readonly CostRow[],
	hidden: number,
	epochs: number,
	rate: number,
	seed: number,
): Promise<Regression> {
	const samples = rows.flatMap((row) => [
		{ input: computeCostFeatures(row.count, row.factors, 'inline'), output: Math.log1p(row.inline) },
		{ input: computeCostFeatures(row.count, row.factors, 'worker'), output: Math.log1p(row.worker) },
	])
	const trainer = new RegressionTrainer({
		hidden,
		epochs,
		rate,
		seed,
		decay: COST_TRAINING.decay,
		yield: () => Promise.resolve(),
	})
	const steps = trainer.fit(samples)
	const first = await steps.next()
	if (first.done) throw new Error('The trainer returned no artifact.')
	return drainSteps(steps, first.value.artifact)
}

export async function drainSteps(
	steps: AsyncGenerator<{ readonly artifact: Regression }, void, void>,
	initial: Regression,
): Promise<Regression> {
	const next = await steps.next()
	return next.done ? initial : drainSteps(steps, next.value.artifact)
}

export function chooseThreshold(rule: CostRule): Chooser {
	return (a, b) => toVenue(selectCostRule(rule, a, b))
}

export function chooseFormula(formula: CostFormula): Chooser {
	return (a, b) => toVenue(predictCostFormula(formula, a, b).choice)
}

export function chooseModel(artifact: Regression): Chooser {
	return (a, b) => toVenue(predictCosts(artifact, a, b).choice)
}

export function fitFormula(rows: readonly CostRow[]): CostFormula {
	return { inline: fitCostLine(rows, 'inline'), worker: fitCostLine(rows, 'worker') }
}

export function fitRule(rows: readonly CostRow[]): CostRule {
	return fitCostRule(rows)
}

export function regretPercent(chooser: Chooser, test: readonly Cost[]): number {
	const oracle = test.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0)
	const regret = test.reduce(
		(sum, cell) => sum + (chooser(cell.a, cell.b) === 'A' ? cell.A : cell.B) - Math.min(cell.A, cell.B),
		0,
	)
	return (regret / oracle) * 100
}

export function accuracyPercent(chooser: Chooser, test: readonly Cost[]): number {
	const right = test.filter((cell) => {
		const choice = chooser(cell.a, cell.b)
		return cell.A === cell.B || choice === (cell.A < cell.B ? 'A' : 'B')
	})
	return (right.length / test.length) * 100
}

export function scoreChooser(chooser: Chooser, test: readonly Cost[]): { regret: number; accuracy: number } {
	return { regret: regretPercent(chooser, test), accuracy: accuracyPercent(chooser, test) }
}

export const SHIPPED = Object.freeze({ epochs: COST_EPOCHS, rate: COST_TRAINING.rate })

/** Fits every arm on one training set and scores it on the test cells. */
export async function scoreArms(
	train: readonly Cost[],
	test: readonly Cost[],
	seed: number,
	pushed: { readonly epochs: number; readonly rate: number },
	random: () => number,
): Promise<Readonly<Record<string, { regret: number; accuracy: number; pick?: string }>>> {
	const rows = toRows(train)
	const rule = fitRule(rows)
	const formula = fitFormula(rows)
	const linear = await fitArtifact(rows, 0, SHIPPED.epochs, SHIPPED.rate, seed)
	const dense = await fitArtifact(rows, 8, SHIPPED.epochs, SHIPPED.rate, seed)
	const linearPushed = await fitArtifact(rows, 0, pushed.epochs, pushed.rate, seed)
	const densePushed = await fitArtifact(rows, 8, pushed.epochs, pushed.rate, seed)
	const inline: Chooser = () => 'A'
	const fullChoosers: Readonly<Record<string, Chooser>> = {
		inline,
		threshold: chooseThreshold(rule),
		formula: chooseFormula(formula),
		'linear+': chooseModel(linearPushed),
		'dense+': chooseModel(densePushed),
	}
	const mixed = shuffle(train, random)
	const third = Math.max(2, Math.floor(mixed.length / 3))
	const hold = mixed.slice(0, third)
	const rest = mixed.slice(third)
	const restRows = toRows(rest)
	const holdOracle = hold.reduce((sum, cell) => sum + Math.min(cell.A, cell.B), 0) / hold.length
	const trial: readonly (readonly [string, Chooser])[] = [
		['inline', inline],
		['threshold', chooseThreshold(fitRule(restRows))],
		['formula', chooseFormula(fitFormula(restRows))],
		['linear+', chooseModel(await fitArtifact(restRows, 0, pushed.epochs, pushed.rate, seed))],
		['dense+', chooseModel(await fitArtifact(restRows, 8, pushed.epochs, pushed.rate, seed))],
	]
	const held = trial.map(([name, chooser]) => ({
		name,
		regret:
			(hold.reduce(
				(sum, cell) =>
					sum + (chooser(cell.a, cell.b) === 'A' ? cell.A : cell.B) - Math.min(cell.A, cell.B),
				0,
			) /
				hold.length /
				holdOracle) *
			100,
	}))
	const lowest = Math.min(...held.map((entry) => entry.regret))
	const pick = held.find((entry) => entry.regret < lowest + 1)?.name ?? 'inline'
	const selected = fullChoosers[pick] ?? inline
	const oracle: Chooser = (a, b) => {
		const cell = test.find((entry) => entry.a === a && entry.b === b)
		return cell !== undefined && cell.A <= cell.B ? 'A' : 'B'
	}
	const worst: Chooser = (a, b) => (oracle(a, b) === 'A' ? 'B' : 'A')
	return {
		inline: scoreChooser(inline, test),
		threshold: scoreChooser(fullChoosers.threshold ?? inline, test),
		formula: scoreChooser(fullChoosers.formula ?? inline, test),
		linear: scoreChooser(chooseModel(linear), test),
		dense: scoreChooser(chooseModel(dense), test),
		'linear+': scoreChooser(fullChoosers['linear+'] ?? inline, test),
		'dense+': scoreChooser(fullChoosers['dense+'] ?? inline, test),
		selected: { ...scoreChooser(selected, test), pick },
		oracle: scoreChooser(oracle, test),
		worst: scoreChooser(worst, test),
		fixedA: scoreChooser(() => 'A', test),
		fixedB: scoreChooser(() => 'B', test),
	}
}
