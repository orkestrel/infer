import { buildCostWork } from '@app/core'
import { describe, expect, it } from 'vitest'
import { createCostTestExecutor } from './setupServer.js'

describe('server fixtures', () => {
	it('creates a real compiled worker executor and closes it', async () => {
		const executor = createCostTestExecutor()
		try {
			const results = await executor.execute(buildCostWork(1, 1), new AbortController().signal)
			expect(results).toHaveLength(1)
		} finally {
			await executor.destroy()
		}
	})
})
