import { createContract } from '@orkestrel/contract'
import { modelResultShape } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('model result shape', () => {
	it('publishes the replay inputs, evidence, questions, and decision domains in JSON Schema', () => {
		const contract = createContract(modelResultShape)
		expect(contract.schema).toMatchObject({
			type: 'object',
			required: expect.arrayContaining([
				'status',
				'message',
				'answers',
				'basis',
				'questions',
				'reasons',
			]),
			properties: {
				status: { enum: ['decided', 'asked', 'undecided'] },
				decision: { enum: ['approved', 'denied', 'submitted'] },
				basis: { type: 'array' },
				questions: { type: 'array' },
			},
		})
	})
})
