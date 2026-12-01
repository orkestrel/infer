import type { ForwardOptions } from '@src/core'
import { isRecord } from '@orkestrel/contract'
import { requireValue, waitForCondition } from '@orkestrel/test'
import {
	createAdapter,
	createBackbone,
	createKernelForward,
	createSerialExecutor,
	createThreadExecutor,
	isUnsharedFloat32Array,
	MemorySource,
} from '@src/core'
import { adapterToOptions, createNodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyAdapterGGUF, matchesBits } from '../../../setup.js'
import {
	buildForwardBases,
	loadRecordedBackbone,
	openForwardChannel,
} from '../../../setupServer.js'

const [LLAMA] = buildForwardBases()
const TWO: readonly number[] = [263, 0, 5]

describe('ForwardWorker', () => {
	it('answers ready to a setup, then a predict with a block reply before each block after the first and its logits', async () => {
		const [, base, limit, layers] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({ ...options, host: { size: 1 }, stop: channel.stop.buffer })
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		channel.port.postMessage({ id: 1, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the predict is answered', () => channel.replies.count === layers + 1)
		const [ready, ...rest] = channel.replies.calls.map(([message]) => message)
		expect(ready).toStrictEqual({ ready: true })
		expect(rest.slice(0, layers - 1)).toStrictEqual(
			Array.from({ length: layers - 1 }, () => ({ id: 1, outcome: 'block' })),
		)
		const answer = rest.at(-1)
		expect(answer).toMatchObject({ id: 1, outcome: 'value' })
		const expected = await lone.predict(TWO)
		expect(
			isRecord(answer) &&
				isUnsharedFloat32Array(answer['value']) &&
				matchesBits(answer['value'], expected),
		).toBe(true)
		channel.port.postMessage({ id: 2, command: 'destroy', input: {} })
		await waitForCondition('the destroy is answered', () => channel.replies.count === layers + 2)
		expect(channel.replies.calls.at(-1)).toStrictEqual([{ id: 2, outcome: 'value' }])
	})

	it('answers a malformed setup with the reason it cannot start, and each request after it with THREAD', async () => {
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({ context: {}, weights: {}, host: {}, stop: channel.stop.buffer })
		await waitForCondition('the worker refuses its setup', () => channel.replies.count === 1)
		channel.port.postMessage({ id: 1, command: 'save', input: { rows: 1 } })
		await waitForCondition('the request is refused', () => channel.replies.count === 2)
		const [refusal, fault] = channel.replies.calls.map(([message]) => message)
		expect(refusal).toStrictEqual({ error: expect.stringContaining('received no setup') })
		expect(fault).toMatchObject({ id: 1, outcome: 'fault', fault: { code: 'THREAD' } })
	})

	it('refuses a request outside the protocol with ARGUMENT, drops one with no id, and stops a forward whose id the stop slot holds with ABORT', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({ ...options, host: { size: 1 }, stop: channel.stop.buffer })
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		channel.port.postMessage({
			id: 1,
			command: 'predict',
			input: { sequence: TWO, past: 0, check: 1 },
		})
		channel.port.postMessage({ command: 'save', input: { rows: 1 } })
		Atomics.store(channel.stop, 0, 3)
		channel.port.postMessage({ id: 3, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the requests are answered', () => channel.replies.count === 4)
		const [, refusal, block, stopped] = channel.replies.calls.map(([message]) => message)
		expect(refusal).toMatchObject({ id: 1, outcome: 'fault', fault: { code: 'ARGUMENT' } })
		expect(block).toStrictEqual({ id: 3, outcome: 'block' })
		expect(stopped).toMatchObject({ id: 3, outcome: 'fault', fault: { code: 'ABORT' } })
		channel.port.postMessage({ id: 4, command: 'destroy', input: {} })
		await waitForCondition('the destroy is answered', () => channel.replies.count === 5)
		channel.port.postMessage({ id: 5, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the predict after it is answered', () => channel.replies.count === 6)
		expect(channel.replies.calls.slice(4)).toStrictEqual([
			[{ id: 4, outcome: 'value' }],
			[{ id: 5, outcome: 'fault', fault: { code: 'DESTROYED', message: expect.any(String) } }],
		])
	})

	it('loads an initial adapter from setup, rescales by digest alone without weights, rejects unknown digests with BINDING, and clears to base bits', async () => {
		const [, base, limit, layers] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(
					options.context.architecture,
					[
						[0, 'attn_q'],
						[1, 'ffn_gate'],
					],
					{ seed: 19 },
				),
			),
		)
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
			adapter,
		})
		onTestFinished(() => lone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({
			...options,
			host: { size: 1 },
			stop: channel.stop.buffer,
			adapter: adapterToOptions(adapter),
		})
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		expect(channel.replies.calls[0]).toStrictEqual([{ ready: true }])
		channel.port.postMessage({ id: 1, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'initial adapted predict finishes',
			() => channel.replies.count === layers + 1,
		)
		const initialAnswer = channel.replies.calls.at(-1)?.[0]
		const expectedInitial = await lone.predict(TWO)
		expect(
			isRecord(initialAnswer) &&
				isUnsharedFloat32Array(initialAnswer['value']) &&
				matchesBits(initialAnswer['value'], expectedInitial),
		).toBe(true)

		// Rescale using digest + scale only (zero weight bytes on the wire).
		const beforeRescale = channel.replies.count
		channel.port.postMessage({
			id: 2,
			command: 'adapt',
			input: { digest: adapter.digest, scale: 0.5 },
		})
		await waitForCondition(
			'rescale adapt finishes',
			() => channel.replies.count === beforeRescale + 1,
		)
		expect(channel.replies.calls.at(-1)).toStrictEqual([{ id: 2, outcome: 'value' }])
		await requireValue(lone.adapt, 'lone adapt').call(lone, adapter, { scale: 0.5 })
		const beforeHalf = channel.replies.count
		channel.port.postMessage({ id: 3, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'rescaled predict finishes',
			() => channel.replies.count === beforeHalf + layers,
		)
		const halfAnswer = channel.replies.calls.at(-1)?.[0]
		const expectedHalf = await lone.predict(TWO)
		expect(
			isRecord(halfAnswer) &&
				isUnsharedFloat32Array(halfAnswer['value']) &&
				matchesBits(halfAnswer['value'], expectedHalf),
		).toBe(true)
		expect(matchesBits(expectedInitial, expectedHalf)).toBe(false)

		// Unknown digest fails closed with BINDING.
		const beforeBad = channel.replies.count
		channel.port.postMessage({
			id: 4,
			command: 'adapt',
			input: { digest: 'f'.repeat(64), scale: 1 },
		})
		await waitForCondition('mismatched digest fails', () => channel.replies.count === beforeBad + 1)
		expect(channel.replies.calls.at(-1)?.[0]).toMatchObject({
			id: 4,
			outcome: 'fault',
			fault: { code: 'BINDING' },
		})

		// Clear returns to exact base bits.
		const beforeClear = channel.replies.count
		channel.port.postMessage({ id: 5, command: 'adapt', input: {} })
		await waitForCondition('clear adapt finishes', () => channel.replies.count === beforeClear + 1)
		await requireValue(lone.adapt, 'lone adapt').call(lone, undefined)
		const beforeBase = channel.replies.count
		channel.port.postMessage({ id: 6, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'cleared predict finishes',
			() => channel.replies.count === beforeBase + layers,
		)
		const clearedAnswer = channel.replies.calls.at(-1)?.[0]
		expect(
			isRecord(clearedAnswer) &&
				isUnsharedFloat32Array(clearedAnswer['value']) &&
				matchesBits(clearedAnswer['value'], await lone.predict(TWO)),
		).toBe(true)

		const beforeDestroy = channel.replies.count
		channel.port.postMessage({ id: 7, command: 'destroy', input: {} })
		await waitForCondition('destroy finishes', () => channel.replies.count === beforeDestroy + 1)
	})
})
