import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'

describe('src core entry', () => {
	it('exposes the learner and guards while keeping fit state internal', () => {
		expect(entry.Regressor).toBeTypeOf('function')
		expect(entry.RegressionTrainer).toBeTypeOf('function')
		expect(entry.isRegression).toBeTypeOf('function')
		expect(entry.createDecisionModel).toBeTypeOf('function')
		expect(entry.DecisionModel).toBeTypeOf('function')
		expect(entry.isDecisionModelError).toBeTypeOf('function')
		expect(entry.decisionModelResultContract.is(null)).toBe(false)
		expect('RegressionFit' in entry).toBe(false)
	})
})
