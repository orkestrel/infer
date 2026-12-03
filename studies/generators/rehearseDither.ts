// Rehearses ROADMAP.md item 33 (D108: counter-seeded BF16 and Q8_0 stochastic rounding of LISA
// overlays) over the built package: sub-ulp accumulation, unbiased expectation and bounded variance,
// fixed-point and zero-delta invariance, synthetic LISA delta cosine against exact F32 accumulation,
// and the finite overflow clamp. Every draw is seeded, so two runs print the same JSON.
// Build first, then run: npm run build && node studies/generators/rehearseDither.ts
// Write the report too:  node studies/generators/rehearseDither.ts --out tmp/units/s7a-dither.json
import type { CompactDither } from '@orkestrel/infer'
import { seededRandom } from '@orkestrel/contract'
import { decodeCompactTensor, encodeCompactTensor, SEED_LIMIT } from '@orkestrel/infer'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

/** Holds the BF16 unit in the last place over [1, 2). */
const ULP = 2 ** -7

/** Holds the sub-ulp increment the accumulation claim adds each step. */
const INCREMENT = 5e-5

/** Holds the number of increments the accumulation claim adds. */
const ACCUMULATION_STEPS = 100

/** Holds the most distance the accumulated mean may sit from its exact value. */
const ACCUMULATION_LIMIT = 0.002

/** Holds the number of element indices the expectation claim draws. */
const EXPECTATION_COUNT = 2 ** 16

/** Holds the slack the variance claim adds over a quarter ulp squared. */
const VARIANCE_SLACK = 1e-12

/** Holds the number of rotation steps the synthetic LISA claim runs. */
const LISA_STEPS = 256

/** Holds the least cosine the dithered LISA delta keeps against exact F32 accumulation. */
const LISA_COSINE = 0.97

/** Holds the largest finite BF16, 0x7f7f widened. */
const BF16_LARGEST = 3.3895313892515355e38

/** Holds the largest block peak whose Q8_0 scale stays inside the finite F16 range. */
const Q8_CEILING = 65_504 * 127

/** Holds the seed and step pairs the invariance and clamp claims sweep. */
const PAIRS: ReadonlyArray<readonly [seed: number, step: number]> = Object.freeze([
	[0, 1],
	[1, 2],
	[7, 99],
	[2026, 1_000_000],
	[SEED_LIMIT, 3],
])

function roundBF16(values: Float32Array, dither?: CompactDither): Float32Array {
	return decodeCompactTensor(encodeCompactTensor(values, 1, values.length, 'BF16', dither))
}

function computeMean(values: Float32Array): number {
	return values.reduce((sum, value) => sum + value, 0) / values.length
}

function computeVariance(values: Float32Array, mean: number): number {
	return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length
}

function computeCosine(left: Float32Array, right: Float32Array): number {
	const dot = left.reduce((sum, value, index) => sum + value * (right[index] ?? 0), 0)
	const leftNorm = Math.sqrt(left.reduce((sum, value) => sum + value * value, 0))
	const rightNorm = Math.sqrt(right.reduce((sum, value) => sum + value * value, 0))
	return leftNorm === 0 || rightNorm === 0 ? 0 : dot / (leftNorm * rightNorm)
}

function countFlippedBytes(left: Uint8Array, right: Uint8Array): number {
	return left.length !== right.length
		? Math.max(left.length, right.length)
		: left.reduce((sum, item, index) => sum + (item === right[index] ? 0 : 1), 0)
}

function readBytes(view: ArrayBufferView | undefined): Uint8Array {
	return view === undefined
		? new Uint8Array(0)
		: new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
}

function roundValue(value: number): number {
	return Number(value.toPrecision(6))
}

function runAccumulation(): {
	readonly dithered: number
	readonly nearest: number
	readonly expected: number
	readonly ok: boolean
} {
	const count = 4096
	const steps = Array.from({ length: ACCUMULATION_STEPS }, (_, index) => index + 1)
	const start: Float32Array = new Float32Array(count).fill(1)
	const dithered = steps.reduce(
		(state, step) =>
			roundBF16(
				Float32Array.from(state, (item) => item + INCREMENT),
				{ seed: 11, step, tensor: 0 },
			),
		start,
	)
	const nearest = steps.reduce(
		(state) => roundBF16(Float32Array.from(state, (item) => item + INCREMENT)),
		start,
	)
	const expected = 1 + ACCUMULATION_STEPS * INCREMENT
	const ditheredMean = computeMean(dithered)
	const nearestMean = computeMean(nearest)
	return {
		dithered: roundValue(ditheredMean),
		nearest: roundValue(nearestMean),
		expected,
		ok: Math.abs(ditheredMean - expected) <= ACCUMULATION_LIMIT && nearestMean === 1,
	}
}

function readExpectation(fraction: number): {
	readonly fraction: number
	readonly error: number
	readonly bound: number
	readonly variance: number
	readonly limit: number
	readonly ok: boolean
} {
	const value = Math.fround(1 + fraction * ULP)
	const dithered = roundBF16(new Float32Array(EXPECTATION_COUNT).fill(value), {
		seed: 23,
		step: 5,
		tensor: 9,
	})
	const mean = computeMean(dithered)
	const variance = computeVariance(dithered, mean)
	const bound = (4 * Math.sqrt(variance)) / Math.sqrt(EXPECTATION_COUNT)
	const limit = ULP ** 2 / 4 + VARIANCE_SLACK
	return {
		fraction,
		error: Number((mean - value).toExponential(3)),
		bound: Number(bound.toExponential(3)),
		variance: Number(variance.toExponential(3)),
		limit: Number(limit.toExponential(3)),
		ok: Math.abs(mean - value) <= bound && variance <= limit,
	}
}

function runInvariance(): {
	readonly bf16Flipped: number
	readonly q8Flipped: number
	readonly ok: boolean
} {
	const random = seededRandom(108)
	const halves = Uint16Array.from({ length: 4096 }, () => {
		const bits = Math.floor(random() * 65_536)
		return ((bits >>> 7) & 0xff) === 0xff ? bits & 0xbfff : bits
	})
	const values = decodeCompactTensor({ format: 'BF16', rows: 1, columns: halves.length, halves })
	const bf16Flipped = PAIRS.reduce(
		(sum, [seed, step]) =>
			sum +
			countFlippedBytes(
				readBytes(
					encodeCompactTensor(values, 1, values.length, 'BF16', { seed, step, tensor: 4 }).halves,
				),
				readBytes(halves),
			),
		0,
	)
	const blocks = Float32Array.from({ length: 4096 }, (_, index) =>
		index < 32 ? 0 : Math.sin(index * 0.37) * (1 + (index % 7)),
	)
	const compact = encodeCompactTensor(blocks, 128, 32, 'Q8_0')
	const decoded = decodeCompactTensor(compact)
	const q8Flipped = PAIRS.reduce(
		(sum, [seed, step]) =>
			sum +
			countFlippedBytes(
				readBytes(encodeCompactTensor(decoded, 128, 32, 'Q8_0', { seed, step, tensor: 4 }).bytes),
				readBytes(compact.bytes),
			),
		0,
	)
	return { bf16Flipped, q8Flipped, ok: bf16Flipped === 0 && q8Flipped === 0 }
}

function runLisa(): {
	readonly dithered: number
	readonly nearest: number
	readonly ok: boolean
} {
	const count = 4096
	const random = seededRandom(33)
	const start = roundBF16(Float32Array.from({ length: count }, () => 0.5 + random() * 0.5))
	const updates = Float32Array.from({ length: count }, () => (random() * 2 - 1) * 0.3 * 2 ** -8)
	const steps = Array.from({ length: LISA_STEPS }, (_, index) => index + 1)
	const exact = steps.reduce(
		(state) => Float32Array.from(state, (item, index) => item + (updates[index] ?? 0)),
		start,
	)
	const dithered = steps.reduce(
		(state, step) =>
			roundBF16(
				Float32Array.from(state, (item, index) => item + (updates[index] ?? 0)),
				{ seed: 7, step, tensor: 12 },
			),
		start,
	)
	const nearest = steps.reduce(
		(state) => roundBF16(Float32Array.from(state, (item, index) => item + (updates[index] ?? 0))),
		start,
	)
	const exactDelta = Float32Array.from(exact, (item, index) => item - (start[index] ?? 0))
	const ditheredCosine = computeCosine(
		Float32Array.from(dithered, (item, index) => item - (start[index] ?? 0)),
		exactDelta,
	)
	const nearestCosine = computeCosine(
		Float32Array.from(nearest, (item, index) => item - (start[index] ?? 0)),
		exactDelta,
	)
	return {
		dithered: roundValue(ditheredCosine),
		nearest: roundValue(nearestCosine),
		ok: ditheredCosine >= LISA_COSINE && ditheredCosine > nearestCosine,
	}
}

function runClamp(): {
	readonly bf16Finite: boolean
	readonly bf16Largest: boolean
	readonly nearestOverflows: boolean
	readonly q8Finite: boolean
	readonly q8Saturated: boolean
	readonly ok: boolean
} {
	const values = new Float32Array(
		Uint32Array.of(0x7f7f_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f7f_8000, 0x7f7f_0001).buffer,
	)
	const rounded = PAIRS.map(([seed, step]) => roundBF16(values, { seed, step, tensor: 3 }))
	const bf16Finite = rounded.every((item) => item.every(Number.isFinite))
	const bf16Largest = rounded.every((item) =>
		item.every((entry) => Math.abs(entry) === BF16_LARGEST),
	)
	const nearestOverflows = !roundBF16(values).every(Number.isFinite)
	const blocks = Float32Array.from(
		{ length: 64 },
		(_, index) => (index % 2 === 0 ? 1 : -1) * Q8_CEILING * (1 - (index % 5) * 0.137),
	)
	const encoded = PAIRS.map(([seed, step]) =>
		decodeCompactTensor(encodeCompactTensor(blocks, 2, 32, 'Q8_0', { seed, step, tensor: 3 })),
	)
	const q8Finite = encoded.every((item) => item.every(Number.isFinite))
	const q8Saturated = encoded.every((item) =>
		item.every((entry) => Math.abs(entry) <= Q8_CEILING * (1 + 2 ** -10)),
	)
	return {
		bf16Finite,
		bf16Largest,
		nearestOverflows,
		q8Finite,
		q8Saturated,
		ok: bf16Finite && bf16Largest && nearestOverflows && q8Finite && q8Saturated,
	}
}

function readFinding(): { readonly q8PastF16Scale: string } {
	try {
		const decoded = decodeCompactTensor(
			encodeCompactTensor(new Float32Array(32).fill(BF16_LARGEST), 1, 32, 'Q8_0', {
				seed: 1,
				step: 1,
				tensor: 0,
			}),
		)
		return { q8PastF16Scale: String(decoded[0]) }
	} catch (error) {
		return { q8PastF16Scale: error instanceof Error ? error.message : String(error) }
	}
}

function main(): void {
	const { values } = parseArgs({ options: { out: { type: 'string' } } })
	const accumulation = runAccumulation()
	const expectation = [0.25, 0.5, 0.1].map(readExpectation)
	const invariance = runInvariance()
	const lisa = runLisa()
	const clamp = runClamp()
	const report = {
		decision: 'D108',
		accumulation,
		expectation,
		invariance,
		lisa,
		clamp,
		finding: readFinding(),
		ok:
			accumulation.ok &&
			expectation.every((item) => item.ok) &&
			invariance.ok &&
			lisa.ok &&
			clamp.ok,
	}
	const text = `${JSON.stringify(report, undefined, '\t')}\n`
	if (values.out !== undefined) {
		const target = resolve(values.out)
		mkdirSync(dirname(target), { recursive: true })
		writeFileSync(target, text)
	}
	console.info(text)
	process.exitCode = report.ok ? 0 : 1
}

main()
