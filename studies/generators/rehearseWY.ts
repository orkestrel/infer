// Rehearses ROADMAP.md item 34 (difference-form Compact WY, C = 64, Gated DeltaNet forward + backward)
// on one block of the Qwen3.5-0.8B shape (H = 16, D = 128, C = 64) against the exact sequential
// rank-1 recurrence, on the CPU and on WebGPU through Playwright Chromium, then rules GO or DROP.
// Writes tmp/units/u4-wy-rehearsal.json and prints a summary.
// Run from infer's root:
//   node --experimental-strip-types studies/generators/rehearseWY.ts
import { computeHostBusy, readHostLoad } from '@orkestrel/test/server'
import {
	createReadStream,
	existsSync,
	mkdirSync,
	readFileSync,
	readdirSync,
	statSync,
	writeFileSync,
} from 'node:fs'
import { createServer } from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { dirname, extname, resolve, sep } from 'node:path'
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
	'--enable-dawn-features=allow_unsafe_apis',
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
	aStride: number,
	b: Floats,
	bo: number,
	bs: number,
	count: number,
): number {
	let sum = 0
	for (let i = 0; i < count; i += 1) sum += at(a, ao + i * aStride) * at(b, bo + i * bs)
	return sum
}

function dot3(
	a: Floats,
	ao: number,
	aStride: number,
	w: Floats,
	wo: number,
	b: Floats,
	bo: number,
	bs: number,
	count: number,
): number {
	let sum = 0
	for (let i = 0; i < count; i += 1)
		sum += at(a, ao + i * aStride) * at(w, wo + i) * at(b, bo + i * bs)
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

function addStrided(a: Floats, ao: number, aStride: number, count: number): number {
	let total = 0
	for (let i = 0; i < count; i += 1) total += at(a, ao + i * aStride)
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

// ---- real GraphicsBackward step profile ------------------------------------------------------

const MODEL_PATH = resolve('tmp', 'ref', 'qwen35', 'model.gguf')
const STEP_SPAN = 256
const STEP_SEGMENT = 64
const STEP_RANK = 8
const STEP_TIMED = 3
const RECUR_ENTRIES: readonly string[] = ['fwdTraj', 'bwdHead', 'reduceGrouped']
const MIME: Readonly<Record<string, string>> = {
	'.js': 'text/javascript',
	'.json': 'application/json',
	'.html': 'text/html',
}

interface StepSample {
	readonly wallMs: number
	readonly passCount: number
	readonly invalidPasses: number
	readonly gpuTotalMs: number
	readonly byEntryMs: Readonly<Record<string, number>>
	readonly loss: number
}

interface StepReport {
	readonly adapter: Readonly<Record<string, string>>
	readonly features: readonly string[]
	readonly deviceErrors: readonly string[]
	readonly steps: readonly StepSample[]
}

// Installed before any page script: asks every device for 'timestamp-query', names each compute
// pipeline by entry point, and brackets every compute pass with timestampWrites while enabled.
const PROFILE_INIT = `(() => {
	const CAP = 4096
	const state = { enabled: false, feature: false, errors: [], sets: [], entries: new WeakMap(), encoders: new WeakMap(), passes: new WeakMap() }
	globalThis.__profile = state
	const request = GPUAdapter.prototype.requestDevice
	GPUAdapter.prototype.requestDevice = async function (descriptor) {
		state.feature = this.features.has('timestamp-query')
		if (!state.feature) return request.call(this, descriptor)
		const features = new Set((descriptor && descriptor.requiredFeatures) || [])
		features.add('timestamp-query')
		const device = await request.call(this, { ...descriptor, requiredFeatures: [...features] })
		device.addEventListener('uncapturederror', (event) => state.errors.push(String(event.error && event.error.message)))
		return device
	}
	const sync = GPUDevice.prototype.createComputePipeline
	GPUDevice.prototype.createComputePipeline = function (descriptor) {
		const pipeline = sync.call(this, descriptor)
		state.entries.set(pipeline, descriptor.compute.entryPoint)
		return pipeline
	}
	const asyncCreate = GPUDevice.prototype.createComputePipelineAsync
	GPUDevice.prototype.createComputePipelineAsync = async function (descriptor) {
		const pipeline = await asyncCreate.call(this, descriptor)
		state.entries.set(pipeline, descriptor.compute.entryPoint)
		return pipeline
	}
	const create = GPUDevice.prototype.createCommandEncoder
	GPUDevice.prototype.createCommandEncoder = function (descriptor) {
		const encoder = create.call(this, descriptor)
		state.encoders.set(encoder, { device: this, sets: [] })
		return encoder
	}
	const begin = GPUCommandEncoder.prototype.beginComputePass
	GPUCommandEncoder.prototype.beginComputePass = function (descriptor) {
		const held = state.encoders.get(this)
		if (!state.enabled || held === undefined) return begin.call(this, descriptor)
		let set = held.sets[held.sets.length - 1]
		if (set === undefined || set.count * 2 >= CAP) {
			set = {
				count: 0,
				entries: [],
				querySet: held.device.createQuerySet({ type: 'timestamp', count: CAP }),
				resolve: held.device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
				read: held.device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
			}
			held.sets.push(set)
		}
		const index = set.count
		set.count += 1
		const record = { set, index }
		set.entries[index] = 'unknown'
		const pass = begin.call(this, { ...descriptor, timestampWrites: { querySet: set.querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 } })
		state.passes.set(pass, record)
		return pass
	}
	const assign = GPUComputePassEncoder.prototype.setPipeline
	GPUComputePassEncoder.prototype.setPipeline = function (pipeline) {
		const record = state.passes.get(this)
		if (record !== undefined) record.set.entries[record.index] = state.entries.get(pipeline) || 'unknown'
		return assign.call(this, pipeline)
	}
	const finish = GPUCommandEncoder.prototype.finish
	GPUCommandEncoder.prototype.finish = function (descriptor) {
		const held = state.encoders.get(this)
		if (held !== undefined) {
			for (const set of held.sets) {
				this.resolveQuerySet(set.querySet, 0, set.count * 2, set.resolve, 0)
				this.copyBufferToBuffer(set.resolve, 0, set.read, 0, set.count * 16)
				state.sets.push(set)
			}
			held.sets = []
		}
		return finish.call(this, descriptor)
	}
})()`

const STEP_SOURCE = `(async (args) => {
	try {
		const state = globalThis.__profile
		const core = await import('/dist/src/core/index.js')
		const browser = await import('/dist/src/browser/index.js')
		if (!navigator.gpu) return { error: 'navigator.gpu is undefined' }
		const probe = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
		if (probe === null) return { error: 'requestAdapter returned null' }
		if (!probe.features.has('timestamp-query')) return { error: "adapter lacks 'timestamp-query'; features: " + [...probe.features].join(',') }
		const info = probe.info
		const source = await core.createHTTPSource(args.url)
		const size = source.size
		const piece = Math.min(core.PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / core.LOAD_PIECES))))
		const bytes = new Uint8Array(size)
		for (const [offset, length] of core.computePieces(0, size, piece)) bytes.set(await source.read(offset, length), offset)
		const header = core.readGGUFHeader(bytes)
		const architecture = core.readArchitecture(header.metadata)
		const weights = core.computeWeightLayout(architecture, args.limit, header.tensors)
		const pages = Math.ceil(weights.length / core.MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		core.writeWeights(memory, bytes, header, weights)
		const context = { memory, strict: false, architecture, limit: args.limit }
		const backward = await browser.createGraphicsBackward({ context, weights })
		if (!state.feature) return { error: "device was created without 'timestamp-query'" }
		const features = []
		try {
			await backward.configure({ mode: 'adapter', segment: args.segment, adapter: { rank: args.rank, alpha: 16, seed: 7 } })
			const span = { tokens: Uint32Array.from(args.tokens), prompt: args.prompt }
			const steps = []
			for (let step = 1; step <= args.timed + 1; step += 1) {
				const timed = step > 1
				state.enabled = timed
				state.sets.length = 0
				const started = performance.now()
				await backward.zero()
				const reading = await backward.accumulate(span)
				await backward.step({ step, rate: 1e-4, decay: 0.01, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 })
				const wallMs = performance.now() - started
				state.enabled = false
				if (!timed) continue
				const byEntryMs = {}
				let passCount = 0
				let invalidPasses = 0
				let totalNs = 0
				for (const set of state.sets) {
					await set.read.mapAsync(GPUMapMode.READ)
					const stamps = new BigUint64Array(set.read.getMappedRange().slice(0))
					set.read.unmap()
					for (let index = 0; index < set.count; index += 1) {
						const begin = stamps[index * 2]
						const end = stamps[index * 2 + 1]
						passCount += 1
						if (end <= begin) { invalidPasses += 1; continue }
						const ns = Number(end - begin)
						totalNs += ns
						const entry = set.entries[index]
						byEntryMs[entry] = (byEntryMs[entry] || 0) + ns / 1e6
					}
					set.querySet.destroy()
					set.resolve.destroy()
					set.read.destroy()
				}
				steps.push({ wallMs, passCount, invalidPasses, gpuTotalMs: totalNs / 1e6, byEntryMs, loss: reading.loss })
			}
			return { adapter: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description }, features, deviceErrors: state.errors, steps }
		} finally {
			await backward.destroy()
		}
	} catch (error) {
		return { error: String(error && error.stack ? error.stack : error) }
	}
})`

function resolveImportMap(): Readonly<Record<string, string>> {
	const root = resolve('node_modules', '@orkestrel')
	const entries = readdirSync(root).flatMap((name): Array<[string, string]> => {
		try {
			const manifest: unknown = JSON.parse(
				readFileSync(resolve(root, name, 'package.json'), 'utf8'),
			)
			const exported: unknown = isRecord(manifest) ? Reflect.get(manifest, 'exports') : undefined
			const entry: unknown = isRecord(exported) ? Reflect.get(exported, '.') : undefined
			const imported: unknown = isRecord(entry) ? Reflect.get(entry, 'import') : undefined
			const target: unknown = isRecord(imported) ? Reflect.get(imported, 'default') : imported
			const path = typeof target === 'string' ? target : undefined
			return path === undefined
				? []
				: [[`@orkestrel/${name}`, `/node_modules/@orkestrel/${name}/${path.replace(/^\.\//, '')}`]]
		} catch {
			return []
		}
	})
	return Object.fromEntries(entries)
}

function serveRange(request: IncomingMessage, response: ServerResponse): void {
	const size = statSync(MODEL_PATH).size
	const header = request.headers.range
	const match = header === undefined ? null : /^bytes=(\d+)-(\d*)$/.exec(header)
	if (match === null) {
		response.writeHead(200, { 'content-length': size, 'accept-ranges': 'bytes' })
		if (request.method === 'HEAD') response.end()
		else createReadStream(MODEL_PATH).pipe(response)
		return
	}
	const start = Number(match[1])
	const end =
		match[2] === '' || match[2] === undefined ? size - 1 : Math.min(Number(match[2]), size - 1)
	response.writeHead(206, {
		'content-type': 'application/octet-stream',
		'content-length': end - start + 1,
		'content-range': `bytes ${start}-${end}/${size}`,
		'accept-ranges': 'bytes',
	})
	if (request.method === 'HEAD') response.end()
	else createReadStream(MODEL_PATH, { start, end }).pipe(response)
}

function serveStep(request: IncomingMessage, response: ServerResponse, page: string): void {
	const path = decodeURIComponent((request.url ?? '/').split('?')[0] ?? '/')
	if (path === '/') {
		response.writeHead(200, { 'content-type': 'text/html' })
		response.end(page)
		return
	}
	if (path === '/model.gguf') {
		serveRange(request, response)
		return
	}
	const file = resolve(`.${path}`)
	const allowed = [resolve('dist'), resolve('node_modules')].some((root) =>
		file.startsWith(root + sep),
	)
	if (!allowed || !existsSync(file) || !statSync(file).isFile()) {
		response.writeHead(404)
		response.end()
		return
	}
	response.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream' })
	createReadStream(file).pipe(response)
}

function readStepSample(value: unknown): StepSample {
	if (!isRecord(value)) throw new Error('step sample is not a record')
	const byEntry: unknown = Reflect.get(value, 'byEntryMs')
	const numbers = ['wallMs', 'passCount', 'invalidPasses', 'gpuTotalMs', 'loss'].map((key) => {
		const field: unknown = Reflect.get(value, key)
		if (typeof field !== 'number') throw new Error(`step sample lacks ${key}`)
		return field
	})
	if (!isRecord(byEntry)) throw new Error('step sample lacks byEntryMs')
	return {
		wallMs: numbers[0] ?? Number.NaN,
		passCount: numbers[1] ?? Number.NaN,
		invalidPasses: numbers[2] ?? Number.NaN,
		gpuTotalMs: numbers[3] ?? Number.NaN,
		loss: numbers[4] ?? Number.NaN,
		byEntryMs: Object.fromEntries(
			Object.entries(byEntry).filter(
				(entry): entry is [string, number] => typeof entry[1] === 'number',
			),
		),
	}
}

function readStepReport(value: unknown): StepReport {
	if (!isRecord(value)) throw new Error('step page returned a non-record result')
	const failure: unknown = Reflect.get(value, 'error')
	if (typeof failure === 'string') throw new Error(failure)
	const steps: unknown = Reflect.get(value, 'steps')
	const errors: unknown = Reflect.get(value, 'deviceErrors')
	if (!Array.isArray(steps)) throw new Error('step page returned no steps')
	return {
		adapter: readAdapter(value),
		features: [],
		deviceErrors: Array.isArray(errors) ? errors.map(String) : [],
		steps: steps.map(readStepSample),
	}
}

async function runStepProfile(): Promise<StepReport> {
	const map = JSON.stringify({ imports: resolveImportMap() })
	const page = `<html><head><script type="importmap">${map}</script></head><body></body></html>`
	const server = createServer((request, response) => serveStep(request, response, page))
	await new Promise<void>((done) => server.listen(0, '127.0.0.1', done))
	const address = server.address()
	if (address === null || typeof address === 'string') throw new Error('server has no port')
	const base = `http://127.0.0.1:${address.port}`
	const executable = resolvePinnedBrowser()
	const browser = await chromium.launch({
		...(executable === undefined ? {} : { executablePath: executable }),
		headless: true,
		args: BROWSER_ARGUMENTS,
	})
	try {
		const tab = await browser.newPage()
		tab.on('pageerror', (error) => console.error('pageerror', error.message))
		await tab.addInitScript({ content: PROFILE_INIT })
		await tab.goto(`${base}/`)
		const tokens = Array.from({ length: STEP_SPAN }, (_, index) => 1000 + ((index * 37) % 5000))
		await tab.addScriptTag({ content: `globalThis.profileStep = ${STEP_SOURCE}` })
		const result: unknown = await tab.evaluate(
			(payload) => {
				const run: unknown = Reflect.get(globalThis, 'profileStep')
				return typeof run === 'function' ? Reflect.apply(run, undefined, [payload]) : undefined
			},
			{
				url: `${base}/model.gguf`,
				limit: STEP_SPAN,
				tokens,
				prompt: STEP_SEGMENT,
				segment: STEP_SEGMENT,
				rank: STEP_RANK,
				timed: STEP_TIMED,
			},
		)
		return readStepReport(result)
	} finally {
		await browser.close()
		server.close()
	}
}

function sumRecur(sample: StepSample): number {
	return RECUR_ENTRIES.reduce((total, entry) => total + (sample.byEntryMs[entry] ?? 0), 0)
}

function summarizeStep(report: StepReport, seqGpuMs: number, wyGpuMs: number, savedMiB: number) {
	const medianOf = (pick: (sample: StepSample) => number): number =>
		computeMedian(report.steps.map(pick))
	const fullStepMedianMs = medianOf((sample) => sample.wallMs)
	const gpuTotalPassMs = medianOf((sample) => sample.gpuTotalMs)
	const deltaRecurBwdMedianMs = medianOf(sumRecur)
	const byEntryMedianMs = Object.fromEntries(
		RECUR_ENTRIES.map((entry) => [
			entry,
			round(medianOf((sample) => sample.byEntryMs[entry] ?? 0)),
		]),
	)
	const deltaRecurShare = deltaRecurBwdMedianMs / gpuTotalPassMs
	const deltaRecurShareOfWall = deltaRecurBwdMedianMs / fullStepMedianMs
	const wyRatio = wyGpuMs / seqGpuMs
	const projectedStepTimeGain = deltaRecurShareOfWall * (1 - wyRatio)
	const projectedStepTimeGainOfPasses = deltaRecurShare * (1 - wyRatio)
	const projectedPeakMemGain = savedMiB / STEP_PEAK_MIB
	const totals: Record<string, number> = {}
	for (const sample of report.steps) {
		for (const [entry, ms] of Object.entries(sample.byEntryMs)) {
			totals[entry] = (totals[entry] ?? 0) + ms / report.steps.length
		}
	}
	const topEntriesMs = Object.fromEntries(
		Object.entries(totals)
			.toSorted((a, b) => b[1] - a[1])
			.slice(0, 12)
			.map(([entry, ms]) => [entry, round(ms)]),
	)
	return {
		shape: { L: STEP_SPAN, K: STEP_SEGMENT, r: STEP_RANK, timedSteps: STEP_TIMED },
		stepWallMs: report.steps.map((sample) => round(sample.wallMs)),
		stepGpuPassMs: report.steps.map((sample) => round(sample.gpuTotalMs)),
		passCounts: report.steps.map((sample) => sample.passCount),
		invalidPasses: report.steps.map((sample) => sample.invalidPasses),
		losses: report.steps.map((sample) => sample.loss),
		deviceErrors: report.deviceErrors,
		fullStepMedianMs: round(fullStepMedianMs),
		gpuTotalPassMs: round(gpuTotalPassMs),
		deltaRecurBwdMedianMs: round(deltaRecurBwdMedianMs),
		deltaRecurBwdByEntryMedianMs: byEntryMedianMs,
		deltaRecurShare,
		deltaRecurShareOfWall,
		wyOverSeqGpu: wyRatio,
		maxTheoreticalStepGain: deltaRecurShareOfWall,
		projectedStepTimeGain,
		projectedStepTimeGainOfPasses,
		webgpuSavedMiB: savedMiB,
		projectedPeakMemGain,
		topEntriesMeanMs: topEntriesMs,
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
	const pairs = indexes.map((index) =>
		index % 2 === 0
			? { seq: timeOnce(sequential), wy: timeOnce(wy) }
			: { wy: timeOnce(wy), seq: timeOnce(sequential) },
	)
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
	const cpuSavedMiB = Number(sequentialBytes.MiB) - Number(wyBytes.MiB)
	const webgpuScratchBytes = {
		sequential: (H * C * DD + H * C * D + H * DD) * 4,
		compactWy: (H * C + 7 * H * CC + 2 * H * C * D) * 4,
	}
	const webgpuSavedMiB =
		(webgpuScratchBytes.sequential - webgpuScratchBytes.compactWy) / (1024 * 1024)
	const cpuPeakMemGain = cpuSavedMiB / STEP_PEAK_MIB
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
	const stepReport = await runStepProfile()
	const step = summarizeStep(stepReport, seqGpuMs, wyGpuMs, webgpuSavedMiB)
	const { projectedPeakMemGain } = step
	const cpuSeqMs = computeMedian(cpu.seq.map((sample) => sample.ms))
	const cpuWyMs = computeMedian(cpu.wy.map((sample) => sample.ms))
	const parityPasses =
		cpuParity.normal.max < TOLERANCE &&
		cpuParity.stiff.max < TOLERANCE &&
		gpuParity.every((entry) => entry.sequential.max < TOLERANCE && entry.wy.max < TOLERANCE)
	const timeGate = step.projectedStepTimeGain >= TIME_GATE
	const memoryGate = projectedPeakMemGain >= MEMORY_GATE
	const verdict = parityPasses && controlPasses && (timeGate || memoryGate) ? 'GO' : 'DROP'
	const result = {
		item: 34,
		shape: { H, D, C, runs: RUNS, tolerance: TOLERANCE },
		cpuHostScratchBytes: {
			sequential: sequentialBytes,
			compactWy: wyBytes,
			savedMiB: cpuSavedMiB,
			stepPeakMiB: STEP_PEAK_MIB,
			cpuPeakMemGain,
		},
		graphicsBackwardStep: step,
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
		webgpuScratchBytes: { ...webgpuScratchBytes, savedMiB: webgpuSavedMiB },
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
				cpuHostScratchBytes: { sequential: sequentialBytes, compactWy: wyBytes, cpuPeakMemGain },
				webgpuScratchBytes: result.webgpuScratchBytes,
				graphicsBackwardStep: step,
				gates: result.gates,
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
