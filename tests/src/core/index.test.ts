import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'

describe('src core entry', () => {
	it('exposes the decision model and its result contract', () => {
		expect(entry.createDecisionModel).toBeTypeOf('function')
		expect(entry.DecisionModel).toBeTypeOf('function')
		expect(entry.isDecisionModelError).toBeTypeOf('function')
		expect(entry.decisionModelResultContract.is(null)).toBe(false)
	})
})
