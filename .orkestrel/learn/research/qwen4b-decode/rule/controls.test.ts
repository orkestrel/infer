// Controls of the nearest-level rule's own paths, over blocks built by hand: the half-step bound, the
// end-level case on both sides, the zero-step count, and each refusal. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-read/controls.test.ts
import { describe, expect, it } from 'vitest'
import { buildDecodeBlock, buildDecodeReference } from './blocks.js'
import { readDecodeTensor } from './rule.js'

describe('readDecodeTensor', () => {
	it('passes a gap of half a step with the Q8_0 allowance and fails a wider one', () => {
		const block = buildDecodeBlock('Q8_0', [[0, 0x3c00]])
		const tally = readDecodeTensor(
			{ name: 'bound', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
			block,
			buildDecodeReference(32, [
				[0, 0.5622],
				[1, -0.5622],
				[2, 0.5624],
				[3, -0.5624],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 2, ends: 0, blocks: [0] })
	})

	it('passes a Q6_K end code whose reference lies beyond that end and fails an interior code', () => {
		// d = 1 and each sub-block scale 1; element 0 holds code 31, element 1 code 0, the rest -32.
		const block = buildDecodeBlock('Q6_K', [
			[208, 0x3c00],
			...Array.from({ length: 16 }, (_, sub) => [192 + sub, 1] as const),
			[0, 0x000f],
			[128, 0x0203],
		])
		const truth = Array.from({ length: 253 }, (_, index) => [index + 3, -32] as const)
		const tally = readDecodeTensor(
			{ name: 'ends', dimensions: [256, 1], format: 'Q6_K', offset: 0 },
			block,
			buildDecodeReference(256, [...truth, [0, 40], [1, 5], [2, -50]]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 256, failed: 1, ends: 2, strays: 0 })
	})

	it('passes a Q5_0 reference beyond the high end alone', () => {
		// d = 1; element 0 holds code 15, every other element code -16.
		const block = buildDecodeBlock('Q5_0', [
			[0, 0x3c00],
			[2, 0x0001],
			[6, 0x000f],
		])
		const truth = Array.from({ length: 30 }, (_, index) => [index + 2, -16] as const)
		const tally = readDecodeTensor(
			{ name: 'high', dimensions: [32, 1], format: 'Q5_0', offset: 0 },
			block,
			buildDecodeReference(32, [...truth, [0, 15.9], [1, -17]]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 1, ends: 1, strays: 0 })
	})

	it('counts Q4_K zero-step sub-blocks apart and judges both ends of the others', () => {
		// d = 1, dmin = 0, sub-block 0 scale 1; elements 0 to 2 hold codes 15, 0, and 7.
		const block = buildDecodeBlock('Q4_K', [
			[0, 0x3c00],
			[4, 0x0001],
			[16, 0x000f],
			[18, 0x0007],
		])
		const tally = readDecodeTensor(
			{ name: 'zero', dimensions: [256, 1], format: 'Q4_K', offset: 0 },
			block,
			buildDecodeReference(256, [
				[0, 20],
				[1, -3],
				[2, 9],
				[200, 5],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, zero: 7, uneven: 0, failed: 1, ends: 2 })
	})

	it('passes a Q4_K midpoint tie that single precision rounds away and fails a wider miss', () => {
		// d = 1, dmin = 1, sub-block 0 scale 2 and minimum 1: step 2, shift 1, so codes 0 and 1 meet at
		// 0. The quantizer computes (x + 1) / 2 in single precision, which is 0.5 for x = 1e-9, and
		// rounds that tie to code 0, level -1. A miss of 1e-6 stays a failure.
		const block = buildDecodeBlock('Q4_K', [
			[0, 0x3c00],
			[2, 0x3c00],
			[4, 0x0002],
			[8, 0x0001],
		])
		const level = Array.from({ length: 30 }, (_, index) => [index + 2, -1] as const)
		const tally = readDecodeTensor(
			{ name: 'tie', dimensions: [256, 1], format: 'Q4_K', offset: 0 },
			block,
			buildDecodeReference(256, [...level, [0, 1e-9], [1, 1e-6]]),
			'F32',
		)
		expect(Math.fround(Math.fround(Math.fround(1e-9) + 1) / 2)).toBe(0.5)
		expect(tally).toMatchObject({ checked: 32, zero: 7, failed: 1, ends: 0, strays: 0 })
	})

	it('passes a Q8_0 maximum whose subnormal scale rounded down and fails a wider miss', () => {
		// The block maximum is 127 d with d = 20.49 spacings of 2^-24, which stores as h = 20 of them.
		const half = 20 * 2 ** -24
		const scale = half + 0.49 * 2 ** -24
		const block = buildDecodeBlock('Q8_0', [
			[0, 0x0014],
			[2, 0x7f7f],
		])
		const tally = readDecodeTensor(
			{ name: 'subnormal', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
			block,
			buildDecodeReference(32, [
				[0, 127 * scale],
				[1, 127 * half + 5e-6],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 1, ends: 0, strays: 0 })
	})

	it('refuses a verdict on a reference value that is not finite', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'nan', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', [[0, 0x3c00]]),
				buildDecodeReference(32, [[5, Number.NaN]]),
				'F32',
			),
		).toThrow('Refused')
	})

	it('refuses a verdict on a scale that is not finite', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'scale', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', [[0, 0x7c00]]),
				buildDecodeReference(32, []),
				'F32',
			),
		).toThrow('non-finite scale')
	})

	it('refuses a verdict on a tensor with no judged element', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'flat', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', []),
				buildDecodeReference(32, []),
				'F32',
			),
		).toThrow('Refused')
	})

	it('refuses a verdict on an empty tensor', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'empty', dimensions: [32, 0], format: 'Q8_0', offset: 0 },
				new Uint8Array(0),
				new Uint8Array(0),
				'F32',
			),
		).toThrow('Refused')
	})
})
