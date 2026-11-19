import {
	isAbsent,
	isIntegerList,
	isPositiveInteger,
	isPositiveNumber,
	isThreadProgram,
	KERNEL_PROGRAM,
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
