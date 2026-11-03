import { describe, expect, it } from 'vitest'
import { CostEngine, buildCostWork, matchesCostResults } from '@app/core'

describe('CostEngine', () => {
	it('executes actual Orkestrel quantitative definitions with complete deterministic results', () => {
		const engine = new CostEngine()
		const work = buildCostWork(2, 3)
		const before = structuredClone(work)
		try {
			const results = engine.execute(work)
			expect(results).toHaveLength(2)
			expect(results[0]).toMatchObject({ reasoning: 'quantitative', value: 0, success: true })
			expect(results[1]).toMatchObject({ reasoning: 'quantitative', value: 4.76, success: true })
			expect(matchesCostResults(results, engine.execute(work))).toBe(true)
			expect(work).toEqual(before)
			expect(results[1]?.trace.length).toBeGreaterThan(0)
		} finally {
			engine.destroy()
		}
	})

	it('does not continue through a destroyed reasoning engine', () => {
		const engine = new CostEngine()
		engine.destroy()
		expect(() => engine.execute(buildCostWork(2, 3))).toThrow('Reason has been destroyed')
	})
})
