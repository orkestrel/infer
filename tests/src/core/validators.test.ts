import { isDecisionModelSignal } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('isDecisionModelSignal', () => {
	it('brands native, dependent and timeout signals and refuses forged receivers', () => {
		for (const signal of [
			new AbortController().signal,
			AbortSignal.any([]),
			AbortSignal.timeout(0),
		])
			expect(isDecisionModelSignal(signal)).toBe(true)
		for (const value of [
			undefined,
			null,
			5,
			{},
			Object.create(AbortSignal.prototype),
			new Proxy(
				{},
				{
					get() {
						throw new Error('trap')
					},
				},
			),
		])
			expect(isDecisionModelSignal(value)).toBe(false)
	})
})
