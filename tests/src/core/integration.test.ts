import { decisionModelResultContract } from '@src/core'
import { executeLoanExample } from '../../setup.js'
import { describe, expect, it } from 'vitest'

describe('reader-free guide example on Node', () => {
	it('decides, asks, accepts an answer, and declines a request through the public contract', async () => {
		const results = await executeLoanExample()
		expect(results.map((result) => result.status)).toEqual([
			'decided',
			'asked',
			'decided',
			'undecided',
		])
		expect(results.map((result) => decisionModelResultContract.is(result))).toEqual([
			true,
			true,
			true,
			true,
		])
		expect(results[1]?.questions).toEqual([expect.objectContaining({ field: 'years' })])
		expect(results[2]?.decision).toBe('approved')
	})
})
