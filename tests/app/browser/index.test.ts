import * as entry from '@app/browser'
import { describe, expect, it } from 'vitest'

describe('app browser entry', () => {
	it('exposes the real browser application and its chart and inspection contracts', () => {
		expect(typeof entry.CostApplication).toBe('function')
		expect(typeof entry.CostSession).toBe('function')
		expect(typeof entry.CostChart).toBe('function')
		expect(entry.parseCostInspection('64', '12')).toEqual({ count: 64, factors: 12 })
	})
})
