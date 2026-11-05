import { createContract } from '@orkestrel/contract'
import { decisionModelResultShape, decisionModelReaderShape } from '@src/core'
import { describe, expect, it } from 'vitest'
import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'

describe('model result shape', () => {
	it('bounds normalized evidence independently of the original message', () => {
		const contract = createContract(decisionModelResultShape)
		const base = {
			status: 'asked',
			message: '',
			answers: {},
			basis: [],
			questions: [],
			reasons: [],
		}
		expect(contract.is({ ...base, normalized: 'x'.repeat(INTERPRET_TEXT_LIMIT) })).toBe(true)
		expect(contract.is({ ...base, normalized: 'x'.repeat(INTERPRET_TEXT_LIMIT + 1) })).toBe(false)
	})
	it('closes reader statuses and field failures', () => {
		const contract = createContract(decisionModelReaderShape)
		expect(
			contract.is({ status: 'read', fields: [{ field: 'amount', failures: ['appears'] }] }),
		).toBe(true)
		expect(contract.is({ status: 'failed', reason: 'offline', fields: [] })).toBe(true)
		expect(
			contract.is({ status: 'read', fields: [{ field: 'amount', failures: ['invented'] }] }),
		).toBe(false)
		expect(contract.is({ status: 'failed', fields: [] })).toBe(false)
	})
	it('publishes the replay inputs, evidence, questions, and decision domains in JSON Schema', () => {
		const contract = createContract(decisionModelResultShape)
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
				refusals: { type: 'object' },
				questions: { type: 'array' },
			},
		})
	})
})
