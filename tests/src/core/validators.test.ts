import {
	buildCompletion,
	checkProviderOptions,
	isAbsent,
	isCacheState,
	isDeltaState,
	isUnsharedFloat32Array,
	isForwardResult,
	isIntegerList,
	isJinjaComparison,
	isPositiveInteger,
	isPositiveNumber,
	isPrefillResult,
	isRoundResult,
	isSeed,
	isStop,
	isTemperature,
	isThreadProgram,
	isTopP,
	KERNEL_PROGRAM,
	SEED_LIMIT,
	UTF8_ENCODER,
} from '@src/core'
import { captureError, createHostileValues } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import { MALFORMED_PROGRAMS, SLOT_PROGRAM } from '../../setup.js'

describe('validators', () => {
	it('recognizes absence as undefined or null only', () => {
		expect([undefined, null].every((value) => isAbsent(value))).toBe(true)
		expect([0, '', false, Number.NaN, {}].some((value) => isAbsent(value))).toBe(false)
	})

	it('recognizes positive safe integers', () => {
		expect([1, 576, Number.MAX_SAFE_INTEGER].every((value) => isPositiveInteger(value))).toBe(true)
		expect(
			[0, -0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53, '1', 1n].some((value) =>
				isPositiveInteger(value),
			),
		).toBe(false)
	})

	it('recognizes positive finite numbers', () => {
		expect([1e-5, 0.5, 100_000].every((value) => isPositiveNumber(value))).toBe(true)
		expect(
			[0, -0, -1e-5, Number.NaN, Number.POSITIVE_INFINITY, '1'].some((value) =>
				isPositiveNumber(value),
			),
		).toBe(false)
	})

	it('recognizes lists of non-negative safe integers', () => {
		expect(isIntegerList([])).toBe(true)
		expect(isIntegerList([0, 576, 49152])).toBe(true)
		expect(
			[[-1], [1.5], [2 ** 53], ['1'], [Number.NaN], 'x', {}].some((value) => isIntegerList(value)),
		).toBe(false)
	})

	it('recognizes a thread program record whose only member is a non-empty source', () => {
		expect(
			[KERNEL_PROGRAM, SLOT_PROGRAM, { source: ' ' }].every((value) => isThreadProgram(value)),
		).toBe(true)
		expect(MALFORMED_PROGRAMS.map(([value]) => isThreadProgram(value))).toStrictEqual(
			MALFORMED_PROGRAMS.map(() => false),
		)
	})

	it('stays total over hostile values', () => {
		const guards = [isAbsent, isPositiveInteger, isPositiveNumber, isIntegerList, isThreadProgram]
		for (const value of createHostileValues()) {
			expect(() => guards.map((guard) => guard(value))).not.toThrow()
		}
	})
})

describe('sampler guards', () => {
	it('recognizes seeds from 0 to 2³² − 1', () => {
		expect([0, -0, 7, SEED_LIMIT].every((value) => isSeed(value))).toBe(true)
		expect(
			[-1, 0.5, 2 ** 32, Number.NaN, Number.POSITIVE_INFINITY, '7', 7n].some((value) =>
				isSeed(value),
			),
		).toBe(false)
	})

	it('recognizes temperatures as finite numbers of at least 0', () => {
		expect([0, -0, 0.8, 100, Number.MAX_VALUE].every((value) => isTemperature(value))).toBe(true)
		expect(
			[-1e-9, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, Number.NaN, '1'].some((value) =>
				isTemperature(value),
			),
		).toBe(false)
	})

	it('recognizes top-p thresholds above 0 and at most 1', () => {
		expect([1, 0.9, Number.MIN_VALUE].every((value) => isTopP(value))).toBe(true)
		expect(
			[0, -0, 1.0000001, -0.5, Number.NaN, Number.POSITIVE_INFINITY, '0.9'].some((value) =>
				isTopP(value),
			),
		).toBe(false)
	})

	it('stays total over hostile values', () => {
		for (const value of createHostileValues()) {
			expect(() => [isSeed, isTemperature, isTopP].map((guard) => guard(value))).not.toThrow()
		}
	})
})

describe('isStop', () => {
	it('recognizes strings of at least one character in well-formed UTF-16', () => {
		expect(['\nUser:', 'a', ' ', '\n\n', '😀', 'Done 😀'].every((value) => isStop(value))).toBe(
			true,
		)
	})

	it('refuses the empty string, a lone or reversed surrogate, and non-strings', () => {
		expect(
			[
				'',
				'\uD800',
				'\uDC00x',
				'User:\uD83D',
				'\uDE00\uD83D',
				5,
				null,
				undefined,
				['a'],
				{ length: 1 },
				new String('a'),
			].some((value) => isStop(value)),
		).toBe(false)
	})

	it('refuses exactly the stop strings buildCompletion and checkProviderOptions refuse', () => {
		const stops = ['\nUser:', '', '\uD800', ' ', '\uDE00\uD83D', '😀']
		expect(stops.map((stop) => isStop(stop))).toStrictEqual([true, false, false, true, false, true])
		expect(captureError(() => checkProviderOptions({ stop: stops }))).toMatchObject({
			code: 'ARGUMENT',
			context: { stop: [1, 2, 4] },
		})
		expect(
			stops.map((stop) =>
				captureError(() => buildCompletion(UTF8_ENCODER.encode('Done.'), [stop])),
			),
		).toMatchObject([
			undefined,
			{ code: 'ARGUMENT', context: { index: 0 } },
			{ code: 'ARGUMENT', context: { index: 0 } },
			undefined,
			{ code: 'ARGUMENT', context: { index: 0 } },
			undefined,
		])
	})

	it('stays total over hostile values', () => {
		for (const value of createHostileValues()) {
			expect(() => isStop(value)).not.toThrow()
		}
	})
})

describe('isJinjaComparison', () => {
	it('recognizes the comparison operators Jinja writes as one token', () => {
		expect(['==', '!=', '<', '>', '<=', '>='].every((value) => isJinjaComparison(value))).toBe(true)
	})

	it('refuses the named comparisons, the other operators, and non-strings', () => {
		expect(
			['in', 'not in', '=', '+', '~', '=>', '', 1, null, undefined, ['==']].some((value) =>
				isJinjaComparison(value),
			),
		).toBe(false)
	})

	it('stays total over hostile values', () => {
		for (const value of createHostileValues()) {
			expect(() => isJinjaComparison(value)).not.toThrow()
		}
	})

	it('recognizes a Float32Array over an ArrayBuffer of its own, and refuses one over shared memory or another array', () => {
		expect(isUnsharedFloat32Array(new Float32Array(4))).toBe(true)
		expect(isUnsharedFloat32Array(new Float32Array(new ArrayBuffer(16), 4, 2))).toBe(true)
		expect(
			[
				new Float32Array(new SharedArrayBuffer(16)),
				new Float64Array(4),
				[0.5],
				new Proxy(new Float32Array(4), {}),
				undefined,
			].some((value) => isUnsharedFloat32Array(value)),
		).toBe(false)
	})

	it('recognizes the forward results a seam returns, and refuses each with a member changed or added', () => {
		const row = new Float32Array(4)
		const state = { past: 2, windows: [row], matrices: [row] }
		expect(isDeltaState(state)).toBe(true)
		expect(isForwardResult({ states: [row], logits: [row] })).toBe(true)
		expect(isRoundResult({ states: [row], logits: [row] })).toBe(true)
		expect(isRoundResult({ states: [], logits: [], state })).toBe(true)
		expect(isPrefillResult({ states: [row], logits: new Float32Array(9) })).toBe(true)
		expect(isCacheState({ rows: 2, keys: [row], values: [row] })).toBe(true)
		expect(isCacheState({ rows: 2, keys: [], values: [], delta: state })).toBe(true)
		expect(
			[
				isDeltaState({ ...state, past: -1 }),
				isDeltaState({ ...state, windows: [[0]] }),
				isDeltaState({ ...state, extra: 1 }),
				isForwardResult({ states: [row] }),
				isForwardResult({ states: [], logits: [[0.5]] }),
				isRoundResult({ states: [], logits: [], state: undefined }),
				isRoundResult({ states: [], logits: [], state: { ...state, past: 0.5 } }),
				isPrefillResult({ states: [], logits: [row] }),
				isPrefillResult({ states: [], logits: new Float32Array(new SharedArrayBuffer(16)) }),
				isCacheState({ rows: 0, keys: [], values: [] }),
				isCacheState({ rows: 2, keys: [], values: [], delta: {} }),
				isCacheState({ rows: 2, keys: [], values: [], extra: 1 }),
			].some(Boolean),
		).toBe(false)
	})

	it('reads hostile values as no forward result, without throwing', () => {
		const guards = [
			isUnsharedFloat32Array,
			isDeltaState,
			isForwardResult,
			isRoundResult,
			isPrefillResult,
			isCacheState,
		]
		expect(createHostileValues().some((value) => guards.some((guard) => guard(value)))).toBe(false)
	})
})
