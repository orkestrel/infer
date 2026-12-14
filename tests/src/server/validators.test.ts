import { createHostileValues } from '@orkestrel/test'
import { createSerialExecutor, createThreadExecutor } from '@src/core'
import {
	createNodeThreadHost,
	isBackwardReply,
	isBackwardRequest,
	isBackwardSetup,
} from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyBase, createBackwardOptions } from '../../setup.js'

const DIGEST = 'a'.repeat(64)
const PLAN = { mode: 'adapter', adapter: { rank: 2, alpha: 4 } }
const UPDATE = {
	step: 1,
	rate: 0.001,
	decay: 0.01,
	first: 0.9,
	second: 0.999,
	epsilon: 1e-8,
	clip: 1,
}
const STATE = {
	name: 'blk.0.attn_q.lora_a',
	shape: [2, 4],
	values: new Float32Array(8),
	first: new Float32Array(8),
	second: new Float32Array(8),
}

describe('isBackwardSetup', () => {
	it('recognizes a setup over a shared memory and a stop slot, with or without a base digest', async () => {
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const options = await createBackwardOptions(buildTinyBase(), 16, executor)
		onTestFinished(() => options.executor.destroy())
		const { context, weights } = options
		const stop = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
		expect(isBackwardSetup({ context, weights, host: {}, stop })).toBe(true)
		expect(isBackwardSetup({ context, weights, host: { size: 4, timeout: 500 }, stop })).toBe(true)
		expect(isBackwardSetup({ context, weights, base: DIGEST, host: {}, stop })).toBe(true)
	})

	it('refuses a setup over a private memory, a private or short stop slot, a malformed member, or a missing one', async () => {
		const shared = await createBackwardOptions(
			buildTinyBase(),
			16,
			createThreadExecutor(createNodeThreadHost({ size: 1 })),
		)
		onTestFinished(() => shared.executor.destroy())
		const serial = await createBackwardOptions(buildTinyBase(), 16, createSerialExecutor())
		onTestFinished(() => serial.executor.destroy())
		const { context, weights } = shared
		const stop = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
		expect(
			[
				{ context: serial.context, weights, host: {}, stop },
				{ context, weights, host: {}, stop: new ArrayBuffer(4) },
				{ context, weights, host: {}, stop: new SharedArrayBuffer(2) },
				{ context, weights, host: { size: '4' }, stop },
				{ context, weights, base: 'short', host: {}, stop },
				{ context: { ...context, strict: 1 }, weights, host: {}, stop },
				{ context, weights: { ...weights, length: '8' }, host: {}, stop },
				{ context, weights, host: {} },
				{ weights, host: {}, stop },
				undefined,
			].some((value) => isBackwardSetup(value)),
		).toBe(false)
	})
})

describe('isBackwardRequest', () => {
	it('recognizes each command a thread backward sends, with the input that command carries', () => {
		expect(
			[
				{ id: 1, command: 'configure', input: { plan: PLAN } },
				{ id: 2, command: 'zero', input: {} },
				{
					id: 3,
					command: 'accumulate',
					input: { example: { tokens: Uint32Array.of(1, 2, 3, 4), prompt: 2 } },
				},
				{
					id: 11,
					command: 'batch',
					input: {
						examples: [
							{ tokens: Uint32Array.of(1, 2, 3, 4), prompt: 2 },
							{ tokens: Uint32Array.of(2, 3, 4, 5), prompt: 1, scale: 0.5 },
						],
					},
				},
				{ id: 12, command: 'batch', input: { examples: [] } },
				{ id: 4, command: 'step', input: { update: UPDATE } },
				{ id: 5, command: 'snapshot', input: {} },
				{ id: 6, command: 'restore', input: { states: [STATE] } },
				{ id: 7, command: 'restore', input: { states: [] } },
				{ id: 8, command: 'export', input: {} },
				{ id: 9, command: 'abort', input: { target: 3 } },
				{ id: 10, command: 'destroy', input: {} },
			].every((value) => isBackwardRequest(value)),
		).toBe(true)
	})

	it('refuses a request with a bad id, another command, a member missing or added, or an input of another command', () => {
		expect(
			[
				{ id: 0, command: 'zero', input: {} },
				{ id: 1.5, command: 'zero', input: {} },
				{ id: '1', command: 'zero', input: {} },
				{ id: 1, command: 'run', input: {} },
				{ id: 1, command: 'zero', input: { now: true } },
				{ id: 1, command: 'zero' },
				{ id: 1, command: 'abort', input: {} },
				{ id: 1, command: 'abort', input: { target: 0 } },
				{ id: 1, command: 'step', input: { update: { ...UPDATE, step: '1' } } },
				{ id: 1, command: 'accumulate', input: { example: { tokens: [1, 2], prompt: 1 } } },
				{ id: 1, command: 'batch', input: { examples: [{ tokens: [1, 2], prompt: 1 }] } },
				{ id: 1, command: 'batch', input: { examples: 'bad' } },
				{ id: 1, command: 'restore', input: { states: [{ ...STATE, values: [0] }] } },
				{ id: 1, command: 'configure', input: { plan: { mode: 'other' } } },
				{ command: 'destroy', input: {} },
			].some((value) => isBackwardRequest(value)),
		).toBe(false)
	})
})

describe('isBackwardReply', () => {
	it('recognizes a value reply of each value shape, an empty value reply, and a fault reply', () => {
		expect(
			[
				{ id: 1, outcome: 'value' },
				{ id: 2, outcome: 'value', value: { loss: 1.5, count: 4 } },
				{
					id: 7,
					outcome: 'value',
					value: [
						{ loss: 1.5, count: 4 },
						{ loss: 0.75, count: 2 },
					],
				},
				{ id: 8, outcome: 'value', value: [] },
				{ id: 3, outcome: 'value', value: 0.25 },
				{ id: 4, outcome: 'value', value: [STATE] },
				{ id: 5, outcome: 'fault', fault: { code: 'ABORT', message: 'stopped' } },
				{
					id: 6,
					outcome: 'fault',
					fault: { code: 'ARGUMENT', message: 'bad', context: { scale: 1 } },
				},
			].every((value) => isBackwardReply(value)),
		).toBe(true)
	})

	it('refuses a reply with a bad id, another outcome, a non-finite value, or a fault of another shape', () => {
		expect(
			[
				{ id: 0, outcome: 'value' },
				{ id: 1, outcome: 'block' },
				{ id: 1, outcome: 'answer' },
				{ id: 1, outcome: 'value', value: Number.NaN },
				{ id: 1, outcome: 'value', value: 'loss' },
				{ id: 1, outcome: 'value', value: [{ loss: 1.5, count: 0 }] },
				{ id: 1, outcome: 'value', value: [{ ...STATE, shape: 'wide' }] },
				{ id: 1, outcome: 'fault', fault: { code: 'LOST', message: 'gone' } },
				{ id: 1, outcome: 'fault', fault: { code: 'ABORT' } },
				{ id: 1, outcome: 'fault', error: { code: 'ABORT', message: 'stopped' } },
				{ id: 1, outcome: 'fault', fault: 'stopped' },
				{ outcome: 'value' },
			].some((value) => isBackwardReply(value)),
		).toBe(false)
	})
})

describe('hostile values', () => {
	it('reads every hostile value without throwing, and recognizes none as a setup, a request, or a reply', () => {
		const guards = [isBackwardSetup, isBackwardRequest, isBackwardReply]
		expect(() =>
			createHostileValues().map((value) => guards.map((guard) => guard(value))),
		).not.toThrow()
		expect(createHostileValues().some((value) => guards.some((guard) => guard(value)))).toBe(false)
	})
})
