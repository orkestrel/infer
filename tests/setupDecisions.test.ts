import { describe, expect, it } from 'vitest'
import { buildDecisionRows } from './setupDecisions.js'

describe('decision-study data', () => {
	it('declares paired deterministic costs and preserves untouched size groups', () => {
		const rows = buildDecisionRows()
		expect(rows.map((row) => row.count)).toEqual([8, 32, 64, 128, 256])
		expect(rows.filter((row) => row.split === 'train').map((row) => row.count)).toEqual([8, 32, 128])
		expect(rows.filter((row) => row.split === 'test').map((row) => row.count)).toEqual([64, 256])
		expect(rows.map((row) => row.inline)).toEqual([32, 128, 256, 512, 1024])
		expect(rows.map((row) => row.worker)).toEqual([208, 232, 264, 328, 456])
		expect(rows.every(Object.isFrozen)).toBe(true)
	})
})
