import * as entry from '@app/core'
import { describe, expect, it } from 'vitest'

describe('app core entry', () => {
	it('exposes the shared workload, study, error guard, and prediction boundary', () => {
		expect(typeof entry.CostEngine).toBe('function')
		expect(typeof entry.CostStudy).toBe('function')
		expect(typeof entry.isCostError).toBe('function')
		expect(typeof entry.predictCosts).toBe('function')
	})
})
