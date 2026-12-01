import { createHostileValues, requireValue } from '@orkestrel/test'
import { createKernelForward, createSerialExecutor } from '@src/core'
import {
	isExecutorContext,
	isForwardReply,
	isForwardRequest,
	isForwardSequence,
	isForwardSetup,
	isMatrixLayout,
	isWeightLayout,
} from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildAdapterPair, TINY_ARCHITECTURE } from '../../setup.js'
import { buildForwardBases, loadRecordedBackbone, loadThreadBackbone } from '../../setupServer.js'

const BASES = buildForwardBases()
const [LLAMA] = BASES
const STATE = { past: 2, windows: [new Float32Array(4)], matrices: [new Float32Array(8)] }
const CACHE = { rows: 2, keys: [new Float32Array(8)], values: [new Float32Array(8)] }
const ADAPTER = {
	digest: 'a'.repeat(64),
	family: 'llama' as const,
	alpha: 4,
	scale: 1,
	pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)],
}

describe('validators', () => {
	it.for(BASES)(
		"recognizes a backbone's context and weight layout on %s, and refuses each with a member changed or added",
		async ([, base, limit]) => {
			const { backbone, options } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const { context, weights } = options
			expect(isExecutorContext(context)).toBe(true)
			expect(isWeightLayout(weights)).toBe(true)
			expect(isMatrixLayout(weights.embedding)).toBe(true)
			expect(
				[
					{ ...context, memory: context.memory.buffer },
					{ ...context, strict: 1 },
					{ ...context, architecture: { ...context.architecture, family: 'gpt2' } },
					{ ...context, architecture: { ...context.architecture, extra: 1 } },
					{ ...context, extra: 1 },
				].some((value) => isExecutorContext(value)),
			).toBe(false)
			expect(
				[
					{ ...weights, blocks: [{ mixer: 'conv' }] },
					{ ...weights, embedding: { ...weights.embedding, format: 'F16' } },
					{ ...weights, embedding: { ...weights.embedding, format: 'Q2_K_X' } },
					{ ...weights, length: '8' },
					{ ...weights, extra: 1 },
				].some((value) => isWeightLayout(value)),
			).toBe(false)
		},
	)

	it('recognizes a setup over a shared memory and a stop slot, and refuses one over a private memory or a short or private slot', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		const executor = createSerialExecutor()
		const serial = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => serial.backbone.destroy())
		const stop = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
		expect(isForwardSetup({ ...options, host: { size: 8 }, stop })).toBe(true)
		expect(isForwardSetup({ ...options, host: {}, stop })).toBe(true)
		expect(isForwardSetup({ ...options, host: {}, stop, adapter: ADAPTER })).toBe(true)
		expect(
			[
				{ ...serial.options, host: {}, stop },
				{ ...options, host: {}, stop: new ArrayBuffer(4) },
				{ ...options, host: {}, stop: new SharedArrayBuffer(2) },
				{ ...options, host: { size: '8' }, stop },
				{ ...options, host: {}, stop, adapter: { ...ADAPTER, pairs: [] } },
				{ ...options, stop },
			].some((value) => isForwardSetup(value)),
		).toBe(false)
	})

	it('recognizes a sequence of token ids and image embeddings, and refuses another entry', () => {
		const image = {
			grid: { width: 28, height: 28, columns: 2, rows: 2 },
			values: new Float32Array(4),
			digest: 'ab',
		}
		expect(isForwardSequence([263, 0, 5])).toBe(true)
		expect(isForwardSequence([1, image, 2])).toBe(true)
		expect(isForwardSequence([])).toBe(true)
		expect(
			[[263, '0'], [{ ...image, values: [0] }], [{ ...image, extra: 1 }], 263].some((value) =>
				isForwardSequence(value),
			),
		).toBe(false)
	})

	it('recognizes each command a thread forward sends, and refuses one with a check, a member missing, or another command', () => {
		expect(
			[
				{ id: 1, command: 'embed', input: { tokens: [1, 2], depth: 2 } },
				{ id: 2, command: 'predict', input: { sequence: [1, 2], past: 0 } },
				{ id: 3, command: 'prefill', input: { sequence: [1, 2], past: 0 } },
				{ id: 4, command: 'verify', input: { sequence: [1, 2, 3], past: 1, count: 2 } },
				{ id: 5, command: 'restore', input: { state: STATE, count: 1 } },
				{ id: 6, command: 'save', input: { rows: 2 } },
				{ id: 7, command: 'load', input: { state: CACHE } },
				{ id: 8, command: 'destroy', input: {} },
				{ id: 9, command: 'shift', input: { keep: 1, discard: 2, rows: 5 } },
				{ id: 10, command: 'adapt', input: {} },
				{ id: 11, command: 'adapt', input: { digest: ADAPTER.digest, scale: 0.5 } },
				{ id: 12, command: 'adapt', input: { adapter: ADAPTER } },
				{ id: 13, command: 'adapt', input: { adapter: ADAPTER, scale: 0 } },
			].every((value) => isForwardRequest(value)),
		).toBe(true)
		expect(
			[
				{ id: 1, command: 'predict', input: { sequence: [1], past: 0, check: 1 } },
				{ id: 1, command: 'verify', input: { sequence: [1], past: 0 } },
				{ id: 0, command: 'save', input: { rows: 2 } },
				{ id: 1, command: 'run', input: {} },
				{ id: 1, command: 'destroy', input: { now: true } },
				{ id: 1, command: 'load', input: { state: { ...CACHE, rows: 0 } } },
				{ id: 1, command: 'shift', input: { keep: 1, discard: 2 } },
				{ id: 1, command: 'adapt', input: { digest: 'short', scale: 1 } },
				{ id: 1, command: 'adapt', input: { digest: ADAPTER.digest, scale: Number.NaN } },
				{ id: 1, command: 'adapt', input: { adapter: { ...ADAPTER, pairs: [] } } },
				{ id: 1, command: 'adapt', input: { scale: 1 } },
			].some((value) => isForwardRequest(value)),
		).toBe(false)
	})

	it('recognizes a value, a fault, and a block reply, and refuses a reply outside the protocol', () => {
		expect(
			[
				{ id: 1, outcome: 'value', value: new Float32Array(9) },
				{ id: 1, outcome: 'value', value: CACHE },
				{ id: 1, outcome: 'value', value: { states: [], logits: [], state: STATE } },
				{ id: 1, outcome: 'value', value: { states: [], logits: new Float32Array(9) } },
				{ id: 1, outcome: 'value' },
				{ id: 1, outcome: 'fault', fault: { code: 'ABORT', message: 'stopped' } },
				{ id: 1, outcome: 'fault', fault: { code: 'ARGUMENT', message: 'm', context: { a: 1 } } },
				{ id: 1, outcome: 'block' },
			].every((value) => isForwardReply(value)),
		).toBe(true)
		expect(
			[
				{ id: 1, outcome: 'value', value: [0.5] },
				{ id: 1, outcome: 'value', value: new Float32Array(new SharedArrayBuffer(16)) },
				{ id: 1, outcome: 'fault', fault: { code: 'LOST', message: 'gone' } },
				{ id: 1, outcome: 'block', value: new Float32Array(1) },
				{ id: 1, outcome: 'answer' },
				{ id: -1, outcome: 'block' },
			].some((value) => isForwardReply(value)),
		).toBe(false)
	})

	it('reads every hostile value without throwing', () => {
		const guards = [
			isMatrixLayout,
			isWeightLayout,
			isExecutorContext,
			isForwardSequence,
			isForwardSetup,
			isForwardRequest,
			isForwardReply,
		]
		expect(() =>
			createHostileValues().map((value) => guards.map((guard) => guard(value))),
		).not.toThrow()
		expect(
			createHostileValues().some((value) =>
				[isMatrixLayout, isForwardSetup, isForwardRequest, isForwardReply].some((guard) =>
					guard(value),
				),
			),
		).toBe(false)
	})
})
