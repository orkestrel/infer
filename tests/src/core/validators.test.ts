import {
	isAbsent,
	isIntegerList,
	isJinjaComparison,
	isPositiveInteger,
	isPositiveNumber,
	isSeed,
	isTemperature,
	isThreadProgram,
	isTopP,
	KERNEL_PROGRAM,
	SEED_LIMIT,
} from '@src/core'
import { createHostileValues } from '@orkestrel/test'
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
})
