import { createContract } from '@orkestrel/contract'
import {
	decisionModelRecordShape,
	decisionModelResultShape,
	decisionModelReaderShape,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { INTERPRET_TEXT_LIMIT } from '@orkestrel/interpret'

describe('record shape', () => {
	it('declares a required bounded message beside an optional recipe and fields', () => {
		expect(decisionModelRecordShape.category).toBe('object')
		expect(createContract(decisionModelRecordShape).schema.required).toEqual(['message'])
	})
})

describe('model result shape', () => {
	it('admits the declared refusal codes and rejects other interpret failures', () => {
		const contract = createContract(decisionModelResultShape)
		const base = {
			status: 'undecided',
			message: 'another request',
			answers: {},
			basis: [],
			questions: [],
			reasons: ['None of the available recipes applies.'],
		}
		for (const code of ['NO_RECIPE', 'TEXT_LIMIT', 'SIGNAL'])
			expect(contract.is({ ...base, fault: { code } })).toBe(true)
		expect(contract.is({ ...base, fault: { code: 'DESTROYED' } })).toBe(false)
	})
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
