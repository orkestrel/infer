import type { ForwardOptions } from '@src/core'
import { isRecord } from '@orkestrel/contract'
import { requireValue, waitForCondition } from '@orkestrel/test'
import {
	createBackbone,
	createKernelForward,
	createSerialExecutor,
	createThreadExecutor,
	isUnsharedFloat32Array,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import { matchesBits } from '../../../setup.js'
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
})
