import { BACKWARD_LIMITS, createPassBindCache, PassBindCache } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('PassBindCache', () => {
	it('constructs with or without options and clears storage, uniform, or all entries cleanly', () => {
		const unbounded = new PassBindCache()
		const bounded = createPassBindCache({ limit: BACKWARD_LIMITS.bindGroupCapacity })
		expect(unbounded).toBeInstanceOf(PassBindCache)
		expect(bounded).toBeInstanceOf(PassBindCache)
		expect(() => unbounded.clear('storage')).not.toThrow()
		expect(() => unbounded.clear('uniform')).not.toThrow()
		expect(() => bounded.clear()).not.toThrow()
	})
})
