import { describe, expect, it } from 'vitest'
import {
	COST_ERROR_BRAND,
	CostEngine,
	CostError,
	buildCostWork,
	isCostError,
	isCostReply,
	isCostRequest,
	isCostResults,
	isCostWork,
} from '@app/core'
import { createRegressionRevoked } from '../../setup.js'

describe('cost protocol guards', () => {
	it('accepts actual work and complete results and refuses malformed envelopes', () => {
		const work = buildCostWork(2, 3)
		const engine = new CostEngine()
		try {
			const results = engine.execute(work)
			expect(isCostWork(work)).toBe(true)
			expect(isCostResults(results)).toBe(true)
			expect(isCostRequest({ id: 'request', work })).toBe(true)
			expect(isCostReply({ id: 'request', success: true, results })).toBe(true)
			expect(isCostReply({ id: 'request', success: false, message: 'Rejected' })).toBe(true)
			expect(isCostReply({ id: 'request', success: true, results: [{}] })).toBe(false)
			expect(isCostWork({ subjects: [], definition: {} })).toBe(false)
			expect(isCostRequest({ id: 1, work })).toBe(false)
			expect(isCostReply(null)).toBe(false)
		} finally {
			engine.destroy()
		}
	})

	it('refuses missing subject and result elements before accepting an envelope', () => {
		const work = buildCostWork(2, 3)
		const subjects = new Array<unknown>(2)
		const results = new Array<unknown>(2)
		expect(isCostWork({ ...work, subjects })).toBe(false)
		expect(isCostRequest({ id: 'request', work: { ...work, subjects } })).toBe(false)
		expect(isCostResults(results)).toBe(false)
		expect(isCostReply({ id: 'request', success: true, results })).toBe(false)
	})

	it('accepts the subject limit and refuses an oversized array before reading elements', () => {
		const work = buildCostWork(2, 3)
		expect(isCostWork({ ...work, subjects: Array.from({ length: 512 }, () => ({})) })).toBe(true)
		const reads: string[] = []
		const subjects = new Proxy(
			Array.from({ length: 513 }, () => ({})),
			{
				get(target, key, receiver) {
					if (key === '0') reads.push(key)
					return Reflect.get(target, key, receiver)
				},
			},
		)
		expect(isCostWork({ ...work, subjects })).toBe(false)
		expect(reads).toEqual([])
	})

	it('requires exact plain envelopes and contains inaccessible values', () => {
		const work = buildCostWork(2, 3)
		const inherited: unknown = Object.create({ id: 'request', work })
		const inaccessible = Proxy.revocable({}, {})
		inaccessible.revoke()
		expect(isCostRequest(inherited)).toBe(false)
		expect(isCostRequest({ id: 'request', work, extra: true })).toBe(false)
		expect(isCostWork({ ...work, subjects: [new Date()] })).toBe(false)
		expect(isCostWork({ ...work, extra: true })).toBe(false)
		expect(isCostReply({ id: 'request', success: false, message: 'Refused', results: [] })).toBe(
			false,
		)
		for (const guard of [isCostWork, isCostRequest, isCostReply, isCostResults]) {
			expect(guard(inaccessible.proxy)).toBe(false)
		}
		expect(
			isCostRequest({
				id: 'request',
				get work() {
					throw new Error('The source is unreadable.')
				},
			}),
		).toBe(false)
	})

	it('recognizes a branded error and rejects look-alikes and transparent proxies', () => {
		const failure = new CostError('Refused', 'INPUT')
		expect(isCostError(failure)).toBe(true)
		expect(isCostError(Object.assign(new Error('Refused'), { code: 'INPUT' }))).toBe(false)
		expect(isCostError(new Proxy(failure, {}))).toBe(false)
		expect(isCostError({ code: 'INPUT' })).toBe(false)
	})

	it('recognizes a subclass and stays total over values that only resemble the brand', () => {
		expect(isCostError(new (class extends CostError {})('Refused', 'INPUT'))).toBe(true)
		const record = { code: 'INPUT', message: 'Refused' }
		expect(isCostError(Object.defineProperty(record, COST_ERROR_BRAND, { value: record }))).toBe(
			false,
		)
		const plain = Object.assign(new Error('Refused'), { code: 'INPUT' })
		expect(isCostError(Object.defineProperty(plain, COST_ERROR_BRAND, { value: plain }))).toBe(
			false,
		)
		const writable = Object.assign(new (class extends Error {})('Refused'), { code: 'INPUT' })
		expect(
			isCostError(
				Object.defineProperty(writable, COST_ERROR_BRAND, { value: writable, writable: true }),
			),
		).toBe(false)
		expect(
			isCostError(
				Object.defineProperty(new CostError('Refused', 'INPUT'), 'code', {
					get: () => {
						throw new Error('Refused')
					},
				}),
			),
		).toBe(false)
		expect(
			isCostError(
				Object.defineProperty(new CostError('Refused', 'INPUT'), 'message', { value: 7 }),
			),
		).toBe(false)
		expect(isCostError(createRegressionRevoked())).toBe(false)
	})
})
