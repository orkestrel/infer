// Rehearses ROADMAP.md item 34 (difference-form Compact WY, C = 64, Gated DeltaNet forward + backward)
// on one block of the Qwen3.5-0.8B shape (H = 16, D = 128, C = 64) against the exact sequential
// rank-1 recurrence, on the CPU and on WebGPU through Playwright Chromium, then rules GO or DROP.
// Writes tmp/units/u4-wy-rehearsal.json and prints a summary.
// Run from infer's root:
//   node --experimental-strip-types studies/generators/rehearseWY.ts
import { computeHostBusy, readHostLoad } from '@orkestrel/test/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { chromium } from 'playwright'
import { resolvePinnedBrowser } from '../../configs/browsers.ts'

const H = 16
const D = 128
const C = 64
const DD = D * D
const CC = C * C
const RUNS = 15
const CPU_WARMUPS = 2
const GPU_WARMUPS = 3
const TOLERANCE = 1e-4
const STIFF_LOG_DECAY = -4
const STIFF_FLOOR = -200
const STEP_PEAK_MIB = 1051.8
const TIME_GATE = 0.15
const MEMORY_GATE = 0.1
const TARGET = resolve('tmp', 'units', 'u4-wy-rehearsal.json')
const BROWSER_ARGUMENTS = [
	'--force_high_performance_gpu',
	'--enable-unsafe-webgpu',
	'--enable-features=WebGPU',
]
const PAGE_URL = 'https://rehearsal.local/'

type Floats = Float32Array | Float64Array
type Regime = 'normal' | 'stiff'
type DecayFunction = (t: number, s: number) => number

interface Inputs {
	readonly q: Float32Array
	readonly k: Float32Array
	readonly v: Float32Array
	readonly beta: Float32Array
	readonly g: Float32Array
	readonly dO: Float32Array
}

interface Outputs {
	readonly o: Float32Array
	readonly dq: Float32Array
	readonly dk: Float32Array
	readonly dv: Float32Array
	readonly dbeta: Float32Array
	readonly dg: Float32Array
	readonly state: Float32Array
}

interface SequentialScratch {
	readonly states: Float32Array
	readonly rows: Float32Array
	readonly grad: Float32Array
	readonly sk: Float64Array
	readonly dr: Float64Array
	readonly gr: Float64Array
	readonly pd: Float64Array
}

interface WyScratch {
	readonly lam: Float64Array
	readonly dlam: Float64Array
	readonly aa: Float32Array
	readonly kk: Float32Array
	readonly qk: Float32Array
	readonly tt: Float32Array
	readonly pp: Float32Array
	readonly dp: Float32Array
	readonly dl: Float32Array
	readonly ad: Float32Array
	readonly w2: Float32Array
	readonly rr: Float32Array
	readonly db: Float32Array
}

interface Kernel {
	readonly name: string
	readonly code: string
	readonly groups: number
}

interface GpuParity {
	readonly regime: string
	readonly seq: readonly number[]
	readonly wy: readonly number[]
}

interface GpuReport {
	readonly adapter: Readonly<Record<string, string>>
	readonly parity: readonly GpuParity[]
	readonly seqMs: readonly number[]
	readonly wyMs: readonly number[]
}

interface TensorErrors {
	readonly max: number
	readonly tensors: Readonly<Record<string, number>>
}

const TENSORS: ReadonlyArray<keyof Outputs> = ['o', 'dq', 'dk', 'dv', 'dbeta', 'dg', 'state']

// ---- numeric helpers -------------------------------------------------------------------------

function at(values: Floats, index: number): number {
	return values[index] ?? Number.NaN
}

function dot(
	a: Floats,
	ao: number,
	as: number,
	b: Floats,
	bo: number,
	bs: number,
	count: number,
): number {
	let sum = 0
	for (let i = 0; i < count; i += 1) sum += at(a, ao + i * as) * at(b, bo + i * bs)
	return sum
}

function dot3(
	a: Floats,
	ao: number,
	as: number,
	w: Floats,
	wo: number,
	b: Floats,
	bo: number,
	bs: number,
	count: number,
): number {
	let sum = 0
	for (let i = 0; i < count; i += 1) sum += at(a, ao + i * as) * at(w, wo + i) * at(b, bo + i * bs)
	return sum
}

function axpy(y: Floats, yo: number, c: number, x: Floats, xo: number, count: number): void {
	for (let i = 0; i < count; i += 1) y[yo + i] = at(y, yo + i) + c * at(x, xo + i)
}

function scaleAdd(
	dst: Floats,
	dstOffset: number,
	c1: number,
	src: Floats,
	srcOffset: number,
	c2: number,
	row: Floats,
	rowOffset: number,
	count: number,
): void {
	for (let i = 0; i < count; i += 1) {
		dst[dstOffset + i] = c1 * at(src, srcOffset + i) + c2 * at(row, rowOffset + i)
	}
}

function addStrided(a: Floats, ao: number, as: number, count: number): number {
	let total = 0
	for (let i = 0; i < count; i += 1) total += at(a, ao + i * as)
	return total
}

function computeMedian(values: readonly number[]): number {
	const sorted = values.toSorted((a, b) => a - b)
	const middle = sorted.length >> 1
	const low = sorted[middle - 1] ?? Number.NaN
	const high = sorted[middle] ?? Number.NaN
	return sorted.length % 2 === 1 ? high : (low + high) / 2
}

function round(value: number): number {
	return Number(value.toFixed(4))
}

// ---- deterministic inputs --------------------------------------------------------------------

function createRandom(seed: number): () => number {
	const state = new Uint32Array([seed])
	return () => {
		state[0] = (state[0] ?? 0) + 0x6d2b79f5
		const mixed = Math.imul((state[0] ?? 0) ^ ((state[0] ?? 0) >>> 15), 1 | (state[0] ?? 0))
		const folded = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed
		return ((folded ^ (folded >>> 14)) >>> 0) / 4294967296
	}
}

function fillRandom(target: Float32Array, random: () => number, low: number, high: number): void {
	for (let i = 0; i < target.length; i += 1) target[i] = low + (high - low) * random()
}

function normalizeRows(target: Float32Array): void {
	for (let row = 0; row < H * C; row += 1) {
		const norm = Math.sqrt(dot(target, row * D, 1, target, row * D, 1, D))
		for (let i = 0; i < D; i += 1) target[row * D + i] = at(target, row * D + i) / norm
	}
}

function createInputs(regime: Regime): Inputs {
	const random = createRandom(20261202)
	const q = new Float32Array(H * C * D)
	const k = new Float32Array(H * C * D)
	const v = new Float32Array(H * C * D)
	const beta = new Float32Array(H * C)
	const g = new Float32Array(H * C)
	const dO = new Float32Array(H * C * D)
	fillRandom(q, random, -1, 1)
	fillRandom(k, random, -1, 1)
	fillRandom(v, random, -1, 1)
	fillRandom(beta, random, 0.1, 0.9)
	fillRandom(g, random, -0.3, -0.01)
	fillRandom(dO, random, -1, 1)
	normalizeRows(q)
	normalizeRows(k)
	if (regime === 'stiff') g.fill(STIFF_LOG_DECAY)
	return { q, k, v, beta, g, dO }
}

function createOutputs(): Outputs {
	return {
		o: new Float32Array(H * C * D),
		dq: new Float32Array(H * C * D),
		dk: new Float32Array(H * C * D),
		dv: new Float32Array(H * C * D),
		dbeta: new Float32Array(H * C),
		dg: new Float32Array(H * C),
		state: new Float32Array(H * DD),
	}
}

// ---- exact sequential rank-1 recurrence ------------------------------------------------------

function createSequentialScratch(): SequentialScratch {
	return {
		states: new Float32Array(C * DD),
		rows: new Float32Array(C * D),
		grad: new Float32Array(DD),
		sk: new Float64Array(D),
		dr: new Float64Array(D),
		gr: new Float64Array(D),
		pd: new Float64Array(D),
	}
}

function runSequentialStep(
	input: Inputs,
	out: Outputs,
	ws: SequentialScratch,
	h: number,
	t: number,
): void {
	const row = h * C + t
	const a = Math.exp(at(input.g, row))
	const beta = at(input.beta, row)
	const slot = t * DD
	const prev = t === 0 ? 0 : (t - 1) * DD
	const decay = t === 0 ? 0 : a
	ws.sk.fill(0)
	if (t > 0)
		for (let i = 0; i < D; i += 1)
			axpy(ws.sk, 0, at(input.k, row * D + i), ws.states, prev + i * D, D)
	for (let j = 0; j < D; j += 1) {
		ws.rows[t * D + j] = at(input.v, row * D + j) - decay * at(ws.sk, j)
	}
	for (let i = 0; i < D; i += 1) {
		scaleAdd(
			ws.states,
			slot + i * D,
			decay,
			ws.states,
			prev + i * D,
			beta * at(input.k, row * D + i),
			ws.rows,
			t * D,
			D,
		)
	}
	ws.sk.fill(0)
	for (let i = 0; i < D; i += 1)
		axpy(ws.sk, 0, at(input.q, row * D + i), ws.states, slot + i * D, D)
	for (let j = 0; j < D; j += 1) out.o[row * D + j] = at(ws.sk, j)
}

function runSequentialForward(input: Inputs, out: Outputs, ws: SequentialScratch, h: number): void {
	for (let t = 0; t < C; t += 1) runSequentialStep(input, out, ws, h, t)
	out.state.set(ws.states.subarray((C - 1) * DD, C * DD), h * DD)
}

function runSequentialBackStep(
	input: Inputs,
	out: Outputs,
	ws: SequentialScratch,
	h: number,
	t: number,
): void {
	const row = h * C + t
	const a = Math.exp(at(input.g, row))
	const beta = at(input.beta, row)
	const slot = t * DD
	const prev = t === 0 ? 0 : (t - 1) * DD
	for (let i = 0; i < D; i += 1)
		axpy(ws.grad, i * D, at(input.q, row * D + i), input.dO, row * D, D)
	ws.dr.fill(0)
	for (let i = 0; i < D; i += 1) axpy(ws.dr, 0, at(input.k, row * D + i), ws.grad, i * D, D)
	for (let j = 0; j < D; j += 1) {
		ws.dr[j] = beta * at(ws.dr, j)
		out.dv[row * D + j] = at(ws.dr, j)
	}
	for (let i = 0; i < D; i += 1) {
		ws.gr[i] = dot(ws.grad, i * D, 1, ws.rows, t * D, 1, D)
		out.dq[row * D + i] = dot(ws.states, slot + i * D, 1, input.dO, row * D, 1, D)
		ws.pd[i] = t === 0 ? 0 : dot(ws.states, prev + i * D, 1, ws.dr, 0, 1, D)
		out.dk[row * D + i] = beta * at(ws.gr, i) - (t === 0 ? 0 : a) * at(ws.pd, i)
	}
	out.dbeta[row] = dot(input.k, row * D, 1, ws.gr, 0, 1, D)
	if (t === 0) return
	ws.sk.fill(0)
	for (let i = 0; i < D; i += 1)
		axpy(ws.sk, 0, at(input.k, row * D + i), ws.states, prev + i * D, D)
	const da = dot(ws.grad, 0, 1, ws.states, prev, 1, DD) - dot(ws.dr, 0, 1, ws.sk, 0, 1, D)
	out.dg[row] = a * da
	for (let i = 0; i < D; i += 1) {
		scaleAdd(ws.grad, i * D, a, ws.grad, i * D, -a * at(input.k, row * D + i), ws.dr, 0, D)
	}
}

function runSequentialBackward(
	input: Inputs,
	out: Outputs,
	ws: SequentialScratch,
	h: number,
): void {
	ws.grad.fill(0)
	out.dg[h * C] = 0
	for (let step = 0; step < C; step += 1) runSequentialBackStep(input, out, ws, h, C - 1 - step)
}

function runSequential(input: Inputs, out: Outputs, ws: SequentialScratch): void {
	for (let h = 0; h < H; h += 1) {
		runSequentialForward(input, out, ws, h)
		runSequentialBackward(input, out, ws, h)
	}
}

// ---- difference-form Compact WY --------------------------------------------------------------

function createWyScratch(): WyScratch {
	return {
		lam: new Float64Array(C),
		dlam: new Float64Array(C),
		aa: new Float32Array(CC),
		kk: new Float32Array(CC),
		qk: new Float32Array(CC),
		tt: new Float32Array(CC),
		pp: new Float32Array(CC),
		dp: new Float32Array(CC),
		dl: new Float32Array(CC),
		ad: new Float32Array(CC),
		w2: new Float32Array(CC),
		rr: new Float32Array(C * D),
		db: new Float32Array(C * D),
	}
}

function fillLambda(input: Inputs, ws: WyScratch, h: number): void {
	for (let t = 0; t < C; t += 1) {
		ws.lam[t] = (t === 0 ? 0 : at(ws.lam, t - 1)) + at(input.g, h * C + t)
	}
}

function createDifferenceDecay(ws: WyScratch): DecayFunction {
	return (t, s) => Math.exp(at(ws.lam, t) - at(ws.lam, s))
}

function createQuotientDecay(ws: WyScratch): DecayFunction {
	const scaled = Float32Array.from(ws.lam, (value) => Math.exp(value))
	return (t, s) => at(scaled, t) / at(scaled, s)
}

function solveEntry(input: Inputs, ws: WyScratch, h: number, t: number, c: number): number {
	let acc = 0
	for (let s = c; s < t; s += 1) {
		const e = t * C + s
		acc += at(input.beta, h * C + s) * at(ws.aa, e) * at(ws.kk, e) * at(ws.tt, s * C + c)
	}
	return acc
}

function runWyGram(input: Inputs, ws: WyScratch, h: number, decay: DecayFunction): void {
	for (let t = 0; t < C; t += 1) {
		for (let s = 0; s <= t; s += 1) {
			const e = t * C + s
			ws.aa[e] = decay(t, s)
			ws.kk[e] = dot(input.k, (h * C + t) * D, 1, input.k, (h * C + s) * D, 1, D)
			ws.qk[e] = dot(input.q, (h * C + t) * D, 1, input.k, (h * C + s) * D, 1, D)
			ws.pp[e] = at(ws.aa, e) * at(ws.qk, e)
		}
	}
}

function runWySolve(input: Inputs, ws: WyScratch, h: number): void {
	for (let t = 0; t < C; t += 1) {
		for (let c = 0; c <= t; c += 1) {
			ws.tt[t * C + c] = (t === c ? 1 : 0) - solveEntry(input, ws, h, t, c)
		}
	}
}

function runWyApply(input: Inputs, out: Outputs, ws: WyScratch, h: number): void {
	for (let t = 0; t < C; t += 1) {
		for (let j = 0; j < D; j += 1) {
			ws.rr[t * D + j] = dot(ws.tt, t * C, 1, input.v, h * C * D + j, D, t + 1)
		}
	}
	for (let t = 0; t < C; t += 1) {
		for (let j = 0; j < D; j += 1) {
			out.o[(h * C + t) * D + j] = dot3(ws.pp, t * C, 1, input.beta, h * C, ws.rr, j, D, t + 1)
		}
	}
	out.state.fill(0, h * DD, (h + 1) * DD)
	for (let s = 0; s < C; s += 1) {
		const weight = at(ws.aa, (C - 1) * C + s) * at(input.beta, h * C + s)
		for (let i = 0; i < D; i += 1) {
			axpy(out.state, h * DD + i * D, weight * at(input.k, (h * C + s) * D + i), ws.rr, s * D, D)
		}
	}
}

function runWyForward(
	input: Inputs,
	out: Outputs,
	ws: WyScratch,
	h: number,
	createDecay: (ws: WyScratch) => DecayFunction,
): void {
	fillLambda(input, ws, h)
	runWyGram(input, ws, h, createDecay(ws))
	runWySolve(input, ws, h)
	runWyApply(input, out, ws, h)
}

function readPairGradient(ws: WyScratch, t: number, s: number): number {
	const e = t * C + s
	return at(ws.ad, e) * at(ws.qk, e) + at(ws.w2, e) * at(ws.kk, e)
}

function runWyPairs(input: Inputs, ws: WyScratch, h: number): void {
	for (let t = 0; t < C; t += 1) {
		for (let s = 0; s <= t; s += 1) {
			const e = t * C + s
			ws.dp[e] = at(input.beta, h * C + s) * dot(input.dO, (h * C + t) * D, 1, ws.rr, s * D, 1, D)
			ws.ad[e] = at(ws.aa, e) * at(ws.dp, e)
		}
	}
}

function runWyAdjoint(input: Inputs, out: Outputs, ws: WyScratch, h: number): void {
	for (let s = 0; s < C; s += 1) {
		for (let j = 0; j < D; j += 1) {
			ws.db[s * D + j] = dot(ws.pp, s * C + s, C, input.dO, (h * C + s) * D + j, D, C - s)
		}
	}
	for (let s = 0; s < C; s += 1) {
		for (let j = 0; j < D; j += 1) {
			out.dv[(h * C + s) * D + j] = dot3(
				ws.tt,
				s * C + s,
				C,
				input.beta,
				h * C + s,
				ws.db,
				s * D + j,
				D,
				C - s,
			)
		}
	}
	for (let t = 0; t < C; t += 1) {
		for (let s = 0; s < t; s += 1) {
			const e = t * C + s
			ws.dl[e] = -dot(out.dv, (h * C + t) * D, 1, ws.rr, s * D, 1, D)
			ws.w2[e] = at(ws.dl, e) * at(input.beta, h * C + s) * at(ws.aa, e)
		}
	}
}

function readBetaGradient(ws: WyScratch, s: number): number {
	let acc = dot(ws.db, s * D, 1, ws.rr, s * D, 1, D)
	for (let t = s + 1; t < C; t += 1) {
		const e = t * C + s
		acc += at(ws.dl, e) * at(ws.aa, e) * at(ws.kk, e)
	}
	return acc
}

function runWyKeys(input: Inputs, out: Outputs, ws: WyScratch, h: number): void {
	for (let u = 0; u < C; u += 1) {
		for (let i = 0; i < D; i += 1) {
			const column = h * C * D + i
			out.dq[(h * C + u) * D + i] = dot(ws.ad, u * C, 1, input.k, column, D, u + 1)
			out.dk[(h * C + u) * D + i] =
				dot(ws.ad, u * C + u, C, input.q, (h * C + u) * D + i, D, C - u) +
				dot(ws.w2, u * C, 1, input.k, column, D, u) +
				dot(ws.w2, (u + 1) * C + u, C, input.k, (h * C + u + 1) * D + i, D, C - u - 1)
		}
	}
}

function runWyDecayGradient(out: Outputs, ws: WyScratch, h: number): void {
	for (let s = 0; s < C; s += 1) out.dbeta[h * C + s] = readBetaGradient(ws, s)
	for (let t = 0; t < C; t += 1) {
		let rows = 0
		for (let s = 0; s < t; s += 1) rows += readPairGradient(ws, t, s)
		let columns = 0
		for (let later = t + 1; later < C; later += 1) columns += readPairGradient(ws, later, t)
		ws.dlam[t] = rows - columns
	}
	for (let u = 0; u < C; u += 1) out.dg[h * C + u] = addStrided(ws.dlam, u, 1, C - u)
}

function runWyBackward(input: Inputs, out: Outputs, ws: WyScratch, h: number): void {
	runWyPairs(input, ws, h)
	runWyAdjoint(input, out, ws, h)
	runWyKeys(input, out, ws, h)
	runWyDecayGradient(out, ws, h)
}

function runWy(input: Inputs, out: Outputs, ws: WyScratch): void {
	for (let h = 0; h < H; h += 1) {
		runWyForward(input, out, ws, h, createDifferenceDecay)
		runWyBackward(input, out, ws, h)
	}
}

// ---- error and accounting --------------------------------------------------------------------

function computeScaledError(actual: Float32Array, reference: Float32Array): number {
	let worst = 0
	let scale = 0
	for (let i = 0; i < reference.length; i += 1) {
		const a = at(actual, i)
		if (!Number.isFinite(a)) return Number.POSITIVE_INFINITY
		worst = Math.max(worst, Math.abs(a - at(reference, i)))
		scale = Math.max(scale, Math.abs(at(reference, i)))
	}
	return scale === 0 ? worst : worst / scale
}

function compareOutputs(actual: Outputs, reference: Outputs): TensorErrors {
	const entries = TENSORS.map((name): [string, number] => [
		name,
		computeScaledError(actual[name], reference[name]),
	])
	return {
		max: Math.max(...entries.map((entry) => entry[1])),
		tensors: Object.fromEntries(entries),
	}
}

function countNonFinite(values: Float32Array): number {
	let count = 0
	for (let i = 0; i < values.length; i += 1) if (!Number.isFinite(at(values, i))) count += 1
	return count
}

function measureScratch(scratch: object): number {
	const arrays: ArrayBufferView[] = Object.values(scratch)
	return arrays.reduce((total, array) => total + array.byteLength, 0)
}

function describeBytes(perHead: number): Readonly<Record<string, number>> {
	const bytes = perHead * H
	return { perHeadBytes: perHead, bytes, MiB: bytes / (1024 * 1024), MB: bytes / 1e6 }
}

function describeNaive(control: {
	errors: number
	nonFinite: number
}): Readonly<Record<string, number | string>> {
	return {
		maxScaledError: Number.isFinite(control.errors) ? control.errors : 'non-finite',
		nonFiniteOutputs: control.nonFinite,
	}
}

function runNaiveControl(input: Inputs, reference: Outputs): { errors: number; nonFinite: number } {
	const out = createOutputs()
	const ws = createWyScratch()
	for (let h = 0; h < H; h += 1) runWyForward(input, out, ws, h, createQuotientDecay)
	return { errors: computeScaledError(out.o, reference.o), nonFinite: countNonFinite(out.o) }
}

// ---- WGSL ------------------------------------------------------------------------------------

function createPrelude(): string {
	const hcd = H * C * D
	const hc = H * C
	const hcc = H * CC
	const names: Readonly<Record<string, number>> = {
		Q: 0,
		K: hcd,
		V: 2 * hcd,
		BETA: 3 * hcd,
		G: 3 * hcd + hc,
		DO: 3 * hcd + 2 * hc,
		OO: 0,
		DQ: hcd,
		DK: 2 * hcd,
		DV: 3 * hcd,
		DBETA: 4 * hcd,
		DG: 4 * hcd + hc,
		ST: 4 * hcd + 2 * hc,
		SB: 0,
		RB: H * C * DD,
		GB: H * C * DD + hcd,
		LAM: 0,
		AA: hc,
		KK: hc + hcc,
		QK: hc + 2 * hcc,
		TT: hc + 3 * hcc,
		PP: hc + 4 * hcc,
		DP: hc + 5 * hcc,
		DL: hc + 6 * hcc,
		RR: hc + 7 * hcc,
		DB: hc + 7 * hcc + hcd,
	}
	const constants = Object.entries(names).map(([name, value]) => `const ${name}: u32 = ${value}u;`)
	return [
		'@group(0) @binding(0) var<storage, read> inp: array<f32>;',
		'@group(0) @binding(1) var<storage, read_write> out: array<f32>;',
		'@group(0) @binding(2) var<storage, read_write> work: array<f32>;',
		`const H: u32 = ${H}u;`,
		`const C: u32 = ${C}u;`,
		`const D: u32 = ${D}u;`,
		`const DD: u32 = ${DD}u;`,
		`const CC: u32 = ${CC}u;`,
		...constants,
	].join('\n')
}

function createFlatKernel(name: string, count: number, body: string): Kernel {
	const code = [
		createPrelude(),
		'@compute @workgroup_size(64)',
		'fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
		'let idx = gid.x;',
		`if (idx >= ${count}u) { return; }`,
		body,
		'}',
	].join('\n')
	return { name, code, groups: Math.ceil(count / 64) }
}

function createSequentialKernels(): readonly Kernel[] {
	const forward = `
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wid.x;
	let j = lid.x;
	for (var t = 0u; t < C; t = t + 1u) {
		let row = h * C + t;
		let a = exp(inp[G + row]);
		let beta = inp[BETA + row];
		let nb = SB + row * DD;
		var sk = 0.0;
		var pb = 0u;
		if (t > 0u) {
			pb = nb - DD;
			for (var i = 0u; i < D; i = i + 1u) { sk = sk + work[pb + i * D + j] * inp[K + row * D + i]; }
		}
		let r = inp[V + row * D + j] - a * sk;
		work[RB + row * D + j] = r;
		var o = 0.0;
		for (var i = 0u; i < D; i = i + 1u) {
			var prev = 0.0;
			if (t > 0u) { prev = work[pb + i * D + j]; }
			let s = a * prev + beta * inp[K + row * D + i] * r;
			work[nb + i * D + j] = s;
			o = o + s * inp[Q + row * D + i];
			if (t == C - 1u) { out[ST + h * DD + i * D + j] = s; }
		}
		out[OO + row * D + j] = o;
	}
}`
	const backward = `
var<workgroup> sR: array<f32, 128>;
var<workgroup> sDr: array<f32, 128>;
var<workgroup> sA: array<f32, 128>;
var<workgroup> sB: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wid.x;
	let j = lid.x;
	let gb = GB + h * DD;
	for (var i = 0u; i < D; i = i + 1u) { work[gb + i * D + j] = 0.0; }
	for (var step = 0u; step < C; step = step + 1u) {
		let t = C - 1u - step;
		let row = h * C + t;
		let a = exp(inp[G + row]);
		let beta = inp[BETA + row];
		let sb = SB + row * DD;
		sR[j] = work[RB + row * D + j];
		let doj = inp[DO + row * D + j];
		var dr = 0.0;
		var sk = 0.0;
		var gp = 0.0;
		for (var i = 0u; i < D; i = i + 1u) {
			let gi = work[gb + i * D + j] + inp[Q + row * D + i] * doj;
			work[gb + i * D + j] = gi;
			let ki = inp[K + row * D + i];
			dr = dr + gi * ki;
			if (t > 0u) {
				let p = work[sb - DD + i * D + j];
				sk = sk + p * ki;
				gp = gp + gi * p;
			}
		}
		dr = dr * beta;
		sDr[j] = dr;
		out[DV + row * D + j] = dr;
		sA[j] = gp - dr * sk;
		workgroupBarrier();
		var gr = 0.0;
		var pd = 0.0;
		var dq = 0.0;
		for (var jj = 0u; jj < D; jj = jj + 1u) {
			gr = gr + work[gb + j * D + jj] * sR[jj];
			dq = dq + work[sb + j * D + jj] * inp[DO + row * D + jj];
			if (t > 0u) { pd = pd + work[sb - DD + j * D + jj] * sDr[jj]; }
		}
		out[DK + row * D + j] = beta * gr - a * pd;
		out[DQ + row * D + j] = dq;
		sB[j] = inp[K + row * D + j] * gr;
		workgroupBarrier();
		for (var s = 64u; s > 0u; s = s >> 1u) {
			if (j < s) { sA[j] = sA[j] + sA[j + s]; sB[j] = sB[j] + sB[j + s]; }
			workgroupBarrier();
		}
		if (j == 0u) {
			out[DBETA + row] = sB[0];
			var dg = 0.0;
			if (t > 0u) { dg = a * sA[0]; }
			out[DG + row] = dg;
		}
		if (t > 0u) {
			for (var i = 0u; i < D; i = i + 1u) {
				work[gb + i * D + j] = a * work[gb + i * D + j] - a * inp[K + row * D + i] * dr;
			}
		}
	}
}`
	return [
		{ name: 'seq-forward', code: `${createPrelude()}\n${forward}`, groups: H },
		{ name: 'seq-backward', code: `${createPrelude()}\n${backward}`, groups: H },
	]
}

function createWyKernels(): readonly Kernel[] {
	const hc = H * C
	const hcc = H * CC
	const hcd = H * C * D
	const row = '(h * C + s)'
	return [
		createFlatKernel(
			'lambda',
			H,
			`
let h = idx;
var acc = 0.0;
for (var t = 0u; t < C; t = t + 1u) { acc = acc + inp[G + h * C + t]; work[LAM + h * C + t] = acc; }`,
		),
		createFlatKernel(
			'gram',
			hcc,
			`
let h = idx / CC; let r = idx % CC; let t = r / C; let s = r % C; let b = h * CC + r;
if (s > t) { work[KK + b] = 0.0; work[QK + b] = 0.0; work[AA + b] = 0.0; work[PP + b] = 0.0; return; }
let a = exp(work[LAM + h * C + t] - work[LAM + h * C + s]);
var kk = 0.0; var qk = 0.0;
for (var i = 0u; i < D; i = i + 1u) {
	let ks = inp[K + ${row} * D + i];
	kk = kk + inp[K + (h * C + t) * D + i] * ks;
	qk = qk + inp[Q + (h * C + t) * D + i] * ks;
}
work[KK + b] = kk; work[QK + b] = qk; work[AA + b] = a; work[PP + b] = a * qk;`,
		),
		createFlatKernel(
			'solve',
			hc,
			`
let h = idx / C; let c = idx % C;
for (var t = 0u; t < C; t = t + 1u) {
	let b = h * CC + t * C + c;
	if (t < c) { work[TT + b] = 0.0; continue; }
	var acc = 0.0;
	if (t == c) { acc = 1.0; }
	for (var s = c; s < t; s = s + 1u) {
		let e = h * CC + t * C + s;
		acc = acc - inp[BETA + h * C + s] * work[AA + e] * work[KK + e] * work[TT + h * CC + s * C + c];
	}
	work[TT + b] = acc;
}`,
		),
		createFlatKernel(
			'apply-u',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let t = r / D; let j = r % D;
var acc = 0.0;
for (var s = 0u; s <= t; s = s + 1u) { acc = acc + work[TT + h * CC + t * C + s] * inp[V + (h * C + s) * D + j]; }
work[RR + idx] = acc;`,
		),
		createFlatKernel(
			'output',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let t = r / D; let j = r % D;
var acc = 0.0;
for (var s = 0u; s <= t; s = s + 1u) { acc = acc + work[PP + h * CC + t * C + s] * inp[BETA + h * C + s] * work[RR + (h * C + s) * D + j]; }
out[OO + idx] = acc;`,
		),
		createFlatKernel(
			'state',
			H * DD,
			`
let h = idx / DD; let r = idx % DD; let i = r / D; let j = r % D;
var acc = 0.0;
for (var s = 0u; s < C; s = s + 1u) { acc = acc + work[AA + h * CC + (C - 1u) * C + s] * inp[BETA + h * C + s] * inp[K + ${row} * D + i] * work[RR + ${row} * D + j]; }
out[ST + idx] = acc;`,
		),
		createFlatKernel(
			'pair-p',
			hcc,
			`
let h = idx / CC; let r = idx % CC; let t = r / C; let s = r % C;
if (s > t) { work[DP + idx] = 0.0; return; }
var acc = 0.0;
for (var j = 0u; j < D; j = j + 1u) { acc = acc + inp[DO + (h * C + t) * D + j] * work[RR + ${row} * D + j]; }
work[DP + idx] = acc * inp[BETA + h * C + s];`,
		),
		createFlatKernel(
			'adjoint-b',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let s = r / D; let j = r % D;
var acc = 0.0;
for (var t = s; t < C; t = t + 1u) { acc = acc + work[PP + h * CC + t * C + s] * inp[DO + (h * C + t) * D + j]; }
work[DB + idx] = acc;`,
		),
		createFlatKernel(
			'adjoint-v',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let s = r / D; let j = r % D;
var acc = 0.0;
for (var t = s; t < C; t = t + 1u) { acc = acc + work[TT + h * CC + t * C + s] * inp[BETA + h * C + t] * work[DB + (h * C + t) * D + j]; }
out[DV + idx] = acc;`,
		),
		createFlatKernel(
			'adjoint-l',
			hcc,
			`
let h = idx / CC; let r = idx % CC; let t = r / C; let s = r % C;
if (s >= t) { work[DL + idx] = 0.0; return; }
var acc = 0.0;
for (var j = 0u; j < D; j = j + 1u) { acc = acc + out[DV + (h * C + t) * D + j] * work[RR + ${row} * D + j]; }
work[DL + idx] = -acc;`,
		),
		createFlatKernel(
			'grad-q',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let t = r / D; let i = r % D;
var acc = 0.0;
for (var s = 0u; s <= t; s = s + 1u) { let e = h * CC + t * C + s; acc = acc + work[AA + e] * work[DP + e] * inp[K + ${row} * D + i]; }
out[DQ + idx] = acc;`,
		),
		createFlatKernel(
			'grad-k',
			hcd,
			`
let h = idx / (C * D); let r = idx % (C * D); let u = r / D; let i = r % D;
var acc = 0.0;
for (var t = u; t < C; t = t + 1u) { let e = h * CC + t * C + u; acc = acc + work[AA + e] * work[DP + e] * inp[Q + (h * C + t) * D + i]; }
for (var s = 0u; s < u; s = s + 1u) { let e = h * CC + u * C + s; acc = acc + work[DL + e] * inp[BETA + h * C + s] * work[AA + e] * inp[K + ${row} * D + i]; }
for (var t = u + 1u; t < C; t = t + 1u) { let e = h * CC + t * C + u; acc = acc + work[DL + e] * inp[BETA + h * C + u] * work[AA + e] * inp[K + (h * C + t) * D + i]; }
out[DK + idx] = acc;`,
		),
		createFlatKernel(
			'grad-beta',
			hc,
			`
let h = idx / C; let s = idx % C;
var acc = 0.0;
for (var j = 0u; j < D; j = j + 1u) { acc = acc + work[DB + ${row} * D + j] * work[RR + ${row} * D + j]; }
for (var t = s + 1u; t < C; t = t + 1u) { let e = h * CC + t * C + s; acc = acc + work[DL + e] * work[AA + e] * work[KK + e]; }
out[DBETA + idx] = acc;`,
		),
		createFlatKernel(
			'grad-decay',
			hc,
			`
let h = idx / C; let u = idx % C;
var acc = 0.0;
for (var t = u; t < C; t = t + 1u) {
	for (var s = 0u; s < u; s = s + 1u) {
		let e = h * CC + t * C + s;
		acc = acc + (work[DP + e] * work[QK + e] + work[DL + e] * inp[BETA + h * C + s] * work[KK + e]) * work[AA + e];
	}
}
out[DG + idx] = acc;`,
		),
	]
}

// ---- WebGPU page -----------------------------------------------------------------------------

const PAGE_SOURCE = `(async (args) => {
	try {
		if (!navigator.gpu) return { error: 'navigator.gpu is undefined' }
		const adapter = await navigator.gpu.requestAdapter()
		if (adapter === null) return { error: 'requestAdapter returned null' }
		const device = await adapter.requestDevice()
		const info = adapter.info
		const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
		const create = (size) => device.createBuffer({ size, usage })
		const inp = create(args.bytes.inp)
		const outSeq = create(args.bytes.out)
		const outWy = create(args.bytes.out)
		const workSeq = create(args.bytes.seqWork)
		const workWy = create(args.bytes.wyWork)
		const stage = GPUShaderStage.COMPUTE
		const layout = device.createBindGroupLayout({ entries: [
			{ binding: 0, visibility: stage, buffer: { type: 'read-only-storage' } },
			{ binding: 1, visibility: stage, buffer: { type: 'storage' } },
			{ binding: 2, visibility: stage, buffer: { type: 'storage' } },
		] })
		const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
		const compile = async (kernel) => {
			const module = device.createShaderModule({ code: kernel.code })
			const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error')
			if (messages.length > 0) throw new Error(kernel.name + ': ' + messages.map((m) => m.lineNum + ': ' + m.message).join('; '))
			const pipeline = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint: 'main' } })
			return { pipeline, groups: kernel.groups }
		}
		const seq = await Promise.all(args.seq.map(compile))
		const wy = await Promise.all(args.wy.map(compile))
		const bind = (out, work) => device.createBindGroup({ layout, entries: [inp, out, work].map((buffer, binding) => ({ binding, resource: { buffer } })) })
		const seqGroup = bind(outSeq, workSeq)
		const wyGroup = bind(outWy, workWy)
		const submit = async (kernels, group) => {
			const encoder = device.createCommandEncoder()
			const pass = encoder.beginComputePass()
			for (const kernel of kernels) {
				pass.setPipeline(kernel.pipeline)
				pass.setBindGroup(0, group)
				pass.dispatchWorkgroups(kernel.groups)
			}
			pass.end()
			device.queue.submit([encoder.finish()])
			await device.queue.onSubmittedWorkDone()
		}
		const read = async (buffer, size) => {
			const copy = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
			const encoder = device.createCommandEncoder()
			encoder.copyBufferToBuffer(buffer, 0, copy, 0, size)
			device.queue.submit([encoder.finish()])
			await copy.mapAsync(GPUMapMode.READ)
			const values = Array.from(new Float32Array(copy.getMappedRange()))
			copy.unmap()
			copy.destroy()
			return values
		}
		const time = async (kernels, group) => {
			const start = performance.now()
			await submit(kernels, group)
			return performance.now() - start
		}
		const parity = []
		for (const regime of args.regimes) {
			device.queue.writeBuffer(inp, 0, new Float32Array(regime.input))
			await submit(seq, seqGroup)
			await submit(wy, wyGroup)
			parity.push({ regime: regime.name, seq: await read(outSeq, args.bytes.out), wy: await read(outWy, args.bytes.out) })
		}
		device.queue.writeBuffer(inp, 0, new Float32Array(args.regimes[0].input))
		for (const warm of Array.from({ length: args.warmups }, (_, i) => i)) {
			await submit(seq, seqGroup)
			await submit(wy, wyGroup)
		}
		const seqMs = []
		const wyMs = []
		for (const run of Array.from({ length: args.runs }, (_, i) => i)) {
			if (run % 2 === 0) {
				seqMs.push(await time(seq, seqGroup))
				wyMs.push(await time(wy, wyGroup))
			} else {
				wyMs.push(await time(wy, wyGroup))
				seqMs.push(await time(seq, seqGroup))
			}
		}
		return { adapter: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description }, parity, seqMs, wyMs }
	} catch (error) {
		return { error: String(error && error.stack ? error.stack : error) }
	}
})`

function isRecord(value: unknown): value is object {
	return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isNumbers(value: unknown): value is number[] {
	return Array.isArray(value) && value.every((item) => typeof item === 'number')
}

function readNumbers(record: object, key: string): readonly number[] {
	const value: unknown = Reflect.get(record, key)
	if (!isNumbers(value)) throw new Error(`WebGPU page returned no number list for ${key}`)
	return value
}

function readAdapter(record: object): Readonly<Record<string, string>> {
	const value: unknown = Reflect.get(record, 'adapter')
	if (!isRecord(value)) throw new Error('WebGPU page returned no adapter record')
	return Object.fromEntries(
		['vendor', 'architecture', 'device', 'description'].map((key) => {
			const field: unknown = Reflect.get(value, key)
			return [key, typeof field === 'string' ? field : '']
		}),
	)
}

function readParity(record: object): readonly GpuParity[] {
	const value: unknown = Reflect.get(record, 'parity')
	if (!Array.isArray(value)) throw new Error('WebGPU page returned no parity list')
	return value.map((entry: unknown) => {
		if (!isRecord(entry)) throw new Error('WebGPU parity entry is not a record')
		const regime: unknown = Reflect.get(entry, 'regime')
		return {
			regime: typeof regime === 'string' ? regime : '',
			seq: readNumbers(entry, 'seq'),
			wy: readNumbers(entry, 'wy'),
		}
	})
}

function readReport(value: unknown): GpuReport {
	if (!isRecord(value)) throw new Error('WebGPU page returned a non-record result')
	const failure: unknown = Reflect.get(value, 'error')
	if (typeof failure === 'string') throw new Error(failure)
	return {
		adapter: readAdapter(value),
		parity: readParity(value),
		seqMs: readNumbers(value, 'seqMs'),
		wyMs: readNumbers(value, 'wyMs'),
	}
}

function splitOutputs(flat: readonly number[]): Outputs {
	const hcd = H * C * D
	const hc = H * C
	const take = (start: number, length: number): Float32Array =>
		Float32Array.from(flat.slice(start, start + length))
	return {
		o: take(0, hcd),
		dq: take(hcd, hcd),
		dk: take(2 * hcd, hcd),
		dv: take(3 * hcd, hcd),
		dbeta: take(4 * hcd, hc),
		dg: take(4 * hcd + hc, hc),
		state: take(4 * hcd + 2 * hc, H * DD),
	}
}

function flattenInputs(input: Inputs): number[] {
	return [input.q, input.k, input.v, input.beta, input.g, input.dO].flatMap((part) =>
		Array.from(part),
	)
}

async function runWebGpu(normal: Inputs, stiff: Inputs): Promise<GpuReport> {
	const executable = resolvePinnedBrowser()
	const browser = await chromium.launch({
		...(executable === undefined ? {} : { executablePath: executable }),
		headless: true,
		args: BROWSER_ARGUMENTS,
	})
	try {
		const page = await browser.newPage()
		await page.route(PAGE_URL, (route) =>
			route.fulfill({ contentType: 'text/html', body: '<html><body></body></html>' }),
		)
		await page.goto(PAGE_URL)
		const hcd = H * C * D
		const hc = H * C
		const args = {
			seq: createSequentialKernels(),
			wy: createWyKernels(),
			bytes: {
				inp: (4 * hcd + 2 * hc) * 4,
				out: (4 * hcd + 2 * hc + H * DD) * 4,
				seqWork: (H * C * DD + hcd + H * DD) * 4,
				wyWork: (hc + 7 * H * CC + 2 * hcd) * 4,
			},
			regimes: [
				{ name: 'normal', input: flattenInputs(normal) },
				{ name: 'stiff', input: flattenInputs(stiff) },
			],
			runs: RUNS,
			warmups: GPU_WARMUPS,
		}
		await page.addScriptTag({ content: `globalThis.rehearse = ${PAGE_SOURCE}` })
		const result: unknown = await page.evaluate((payload) => {
			const run: unknown = Reflect.get(globalThis, 'rehearse')
			return typeof run === 'function' ? Reflect.apply(run, undefined, [payload]) : undefined
		}, args)
		return readReport(result)
	} finally {
		await browser.close()
	}
}

// ---- measurement and ruling ------------------------------------------------------------------

function timeOnce(run: () => void): { ms: number; busy: number } {
	const before = readHostLoad()
	const start = performance.now()
	run()
	const ms = performance.now() - start
	return { ms, busy: computeHostBusy(before, readHostLoad()) }
}

function measureCpu(
	sequential: () => void,
	wy: () => void,
): {
	seq: ReadonlyArray<{ ms: number; busy: number }>
	wy: ReadonlyArray<{ ms: number; busy: number }>
} {
	for (let i = 0; i < CPU_WARMUPS; i += 1) {
		sequential()
		wy()
	}
	const indexes = Array.from({ length: RUNS }, (_, index) => index)
	const pairs = indexes.map(() => ({ seq: timeOnce(sequential), wy: timeOnce(wy) }))
	return { seq: pairs.map((pair) => pair.seq), wy: pairs.map((pair) => pair.wy) }
}

function summarizeTimes(
	samples: ReadonlyArray<{ ms: number; busy: number }>,
): Readonly<Record<string, unknown>> {
	return {
		runsMs: samples.map((sample) => round(sample.ms)),
		medianMs: round(computeMedian(samples.map((sample) => sample.ms))),
		medianBusy: round(computeMedian(samples.map((sample) => sample.busy))),
	}
}

function evaluateGpuParity(report: GpuReport, reference: Readonly<Record<string, Outputs>>) {
	return report.parity.map((entry) => {
		const expected = reference[entry.regime]
		if (expected === undefined) throw new Error(`no reference for regime ${entry.regime}`)
		return {
			regime: entry.regime,
			sequential: compareOutputs(splitOutputs(entry.seq), expected),
			wy: compareOutputs(splitOutputs(entry.wy), expected),
		}
	})
}

async function main(): Promise<void> {
	const normal = createInputs('normal')
	const stiff = createInputs('stiff')
	const stiffLambda = addStrided(stiff.g, 0, 1, C)
	const referenceNormal = createOutputs()
	const referenceStiff = createOutputs()
	const sequentialScratch = createSequentialScratch()
	const wyScratch = createWyScratch()
	runSequential(normal, referenceNormal, sequentialScratch)
	runSequential(stiff, referenceStiff, sequentialScratch)
	const wyNormal = createOutputs()
	const wyStiff = createOutputs()
	runWy(normal, wyNormal, wyScratch)
	runWy(stiff, wyStiff, wyScratch)
	const cpuParity = {
		normal: compareOutputs(wyNormal, referenceNormal),
		stiff: compareOutputs(wyStiff, referenceStiff),
	}
	const naive = {
		normal: runNaiveControl(normal, referenceNormal),
		stiff: runNaiveControl(stiff, referenceStiff),
	}
	const controlPasses =
		stiffLambda < STIFF_FLOOR &&
		naive.normal.nonFinite === 0 &&
		naive.normal.errors < TOLERANCE &&
		(naive.stiff.nonFinite > 0 || naive.stiff.errors >= TOLERANCE)
	const sequentialBytes = describeBytes(measureScratch(sequentialScratch))
	const wyBytes = describeBytes(measureScratch(wyScratch))
	const savedMiB = Number(sequentialBytes.MiB) - Number(wyBytes.MiB)
	const projectedPeakMemGain = savedMiB / STEP_PEAK_MIB
	const timedOutputs = createOutputs()
	const cpuLoadBefore = readHostLoad()
	const cpu = measureCpu(
		() => runSequential(normal, timedOutputs, sequentialScratch),
		() => runWy(normal, timedOutputs, wyScratch),
	)
	const cpuBusy = computeHostBusy(cpuLoadBefore, readHostLoad())
	const gpuLoadBefore = readHostLoad()
	const gpu = await runWebGpu(normal, stiff)
	const gpuBusy = computeHostBusy(gpuLoadBefore, readHostLoad())
	const gpuParity = evaluateGpuParity(gpu, { normal: referenceNormal, stiff: referenceStiff })
	const seqGpuMs = computeMedian(gpu.seqMs)
	const wyGpuMs = computeMedian(gpu.wyMs)
	const webgpuTimeGain = (seqGpuMs - wyGpuMs) / seqGpuMs
	const cpuSeqMs = computeMedian(cpu.seq.map((sample) => sample.ms))
	const cpuWyMs = computeMedian(cpu.wy.map((sample) => sample.ms))
	const parityPasses =
		cpuParity.normal.max < TOLERANCE &&
		cpuParity.stiff.max < TOLERANCE &&
		gpuParity.every((entry) => entry.sequential.max < TOLERANCE && entry.wy.max < TOLERANCE)
	const timeGate = webgpuTimeGain >= TIME_GATE
	const memoryGate = projectedPeakMemGain >= MEMORY_GATE
	const verdict = parityPasses && controlPasses && (timeGate || memoryGate) ? 'GO' : 'DROP'
	const result = {
		item: 34,
		shape: { H, D, C, runs: RUNS, tolerance: TOLERANCE },
		scratch: {
			sequential: sequentialBytes,
			compactWy: wyBytes,
			savedMiB,
			stepPeakMiB: STEP_PEAK_MIB,
			projectedPeakMemGain,
		},
		cpu: {
			sequential: summarizeTimes(cpu.seq),
			compactWy: summarizeTimes(cpu.wy),
			speedup: (cpuSeqMs - cpuWyMs) / cpuSeqMs,
			batchBusy: round(cpuBusy),
		},
		webgpu: {
			adapter: gpu.adapter,
			arguments: BROWSER_ARGUMENTS,
			sequentialRunsMs: gpu.seqMs.map(round),
			compactWyRunsMs: gpu.wyMs.map(round),
			sequentialMedianMs: round(seqGpuMs),
			compactWyMedianMs: round(wyGpuMs),
			timeGain: webgpuTimeGain,
			batchBusy: round(gpuBusy),
			parity: gpuParity,
		},
		parity: { cpu: cpuParity, stiffLambda },
		naiveQuotientControl: {
			normal: describeNaive(naive.normal),
			stiff: describeNaive(naive.stiff),
			controlPasses,
		},
		webgpuScratchBytes: {
			sequential: (H * C * DD + H * C * D + H * DD) * 4,
			compactWy: (H * C + 7 * H * CC + 2 * H * C * D) * 4,
		},
		gates: { parityPasses, timeGate, memoryGate },
		verdict,
	}
	mkdirSync(dirname(TARGET), { recursive: true })
	writeFileSync(TARGET, `${JSON.stringify(result, null, '\t')}\n`)
	console.log(
		JSON.stringify(
			{
				verdict,
				cpuMs: { sequential: round(cpuSeqMs), compactWy: round(cpuWyMs), busy: round(cpuBusy) },
				webgpuMs: { sequential: round(seqGpuMs), compactWy: round(wyGpuMs), busy: round(gpuBusy) },
				timeGain: webgpuTimeGain,
				scratch: { sequential: sequentialBytes, compactWy: wyBytes, projectedPeakMemGain },
				parity: result.parity,
				naive: result.naiveQuotientControl,
				gpuParity: gpuParity.map((entry) => ({
					regime: entry.regime,
					sequential: entry.sequential.max,
					wy: entry.wy.max,
				})),
			},
			null,
			2,
		),
	)
	if (!parityPasses || !controlPasses) process.exitCode = 2
}

await main()
