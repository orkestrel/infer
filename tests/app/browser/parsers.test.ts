import { parseCostInspection } from '@app/browser'
import { COST_COUNTS, COST_FACTORS } from '@app/core'
import { describe, expect, it } from 'vitest'

describe('cost inspection input', () => {
	it('accepts every measured workload and no unmeasured subject count', () => {
		for (const count of COST_COUNTS) {
			for (const factors of COST_FACTORS) {
				expect(parseCostInspection(String(count), String(factors))).toEqual({ count, factors })
			}
		}
		for (const count of ['', '0', '-8', '9', '64.5', '257', 'NaN', 'Infinity', 'words']) {
			expect(parseCostInspection(count, '12')).toBeUndefined()
		}
		for (const factors of ['', '0', '5', '12.5', 'NaN', 'Infinity', 'words']) {
			expect(parseCostInspection('64', factors)).toBeUndefined()
		}
	})
})
