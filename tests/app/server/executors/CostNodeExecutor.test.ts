import { describe, expect, it } from 'vitest'
import { CostEngine, buildCostWork, matchesCostResults } from '@app/core'
import { createCostTestExecutor } from '../../../setupServer.js'

describe('CostNodeExecutor', () => {
	it('preserves complete ordered results through real workers and detects a different workload', async () => {
		const executor = createCostTestExecutor()
		const engine = new CostEngine()
		const controller = new AbortController()
		try {
			const work = buildCostWork(9, 4)
			const expected = engine.execute(work)
			const actual = await executor.execute(work, controller.signal)
			expect(matchesCostResults(expected, actual)).toBe(true)
			const different = await executor.execute(buildCostWork(9, 12), controller.signal)
			expect(matchesCostResults(expected, different)).toBe(false)
			expect(actual).toHaveLength(9)
		} finally {
			engine.destroy()
			await executor.destroy()
		}
	})

	it('propagates abort and exposes the real worker cleanup barrier', async () => {
		const executor = createCostTestExecutor()
		const controller = new AbortController()
		const reason = new Error('Requested stop')
		const pending = executor.execute(buildCostWork(256, 24), controller.signal)
		controller.abort(reason)
		await expect(pending).rejects.toBe(reason)
		const destruction = executor.destroy()
		expect(executor.destroy()).toBe(destruction)
		await destruction
		await expect(
			executor.execute(buildCostWork(2, 3), new AbortController().signal),
		).rejects.toThrow('queue is destroyed')
	})
})
