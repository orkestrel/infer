import {
	createDecisionModel,
	compileDecisionModelRecipe,
	decisionModelResultContract,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { createLoanRecipe, createFailedLoanRecipe, executeLoanExample } from './setup.js'
import * as server from './setupServer.js'

describe('model fixtures', () => {
	it('provides only the installed-model consumer probe from server setup', () => {
		expect(Object.keys(server)).toEqual(['MODEL_CONSUMER_PROBE'])
		expect(server.MODEL_CONSUMER_PROBE).toBeTypeOf('string')
	})

	it('provides an independent valid equipment-loan recipe', () => {
		const recipe = createLoanRecipe()
		expect(compileDecisionModelRecipe(recipe).domain).toBe('loan')
		expect(createLoanRecipe()).not.toBe(recipe)
	})

	it('runs approval, clarification, continuation, and refusal examples', async () => {
		const results = await executeLoanExample()
		expect(results.map((result) => result.status)).toEqual([
			'decided',
			'asked',
			'decided',
			'undecided',
		])
		expect(results[0]?.decision).toBe('approved')
		expect(results[1]?.questions[0]?.field).toBe('years')
		expect(results[2]?.decision).toBe('approved')
		expect(results.every((result) => decisionModelResultContract.is(result))).toBe(true)
	})

	it('provides a valid recipe that refuses overflowing arithmetic at execution', async () => {
		const model = createDecisionModel({ recipes: [createFailedLoanRecipe()] })
		try {
			const result = await model.decide('loan: amount 50000, income 120000, years 3')
			expect(result.status).toBe('undecided')
			expect(result.reasons.length).toBeGreaterThan(0)
		} finally {
			model.destroy()
		}
	})
})
