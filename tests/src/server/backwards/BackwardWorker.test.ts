import type { BackwardWorkerInterface } from '@src/server'
import { once } from 'node:events'
import { MessageChannel } from 'node:worker_threads'
import { createThreadExecutor } from '@src/core'
import { BackwardWorker, createBackwardWorker, createNodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyBase, createBackwardOptions } from '../../../setup.js'

const BASE = buildTinyBase()
const SPAN = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 } as const

describe('BackwardWorker', { timeout: 30_000 }, () => {
	it('creates a backward worker that implements BackwardWorkerInterface and offers destroy alone', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port2.close())
		const worker: BackwardWorkerInterface = createBackwardWorker(port1)
		expect(worker).toBeInstanceOf(BackwardWorker)
		expect(Object.getOwnPropertyNames(BackwardWorker.prototype).toSorted()).toStrictEqual([
			'constructor',
			'destroy',
		])
		expect(port1.listenerCount('message')).toBe(1)
		const closed = once(port2, 'close')
		await Promise.all([worker.destroy(), worker.destroy()])
		await worker.destroy()
		await closed
		expect(port1.listenerCount('message')).toBe(0)
	})

	it('posts an error reply and resolves destroy cleanly when startup fails or setup is malformed', async () => {
		const sharedExecutor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const options = await createBackwardOptions(BASE, 16, sharedExecutor)
		onTestFinished(() => sharedExecutor.destroy())

		const badHostChannel = new MessageChannel()
		onTestFinished(() => badHostChannel.port2.close())
		const badHostWorker = createBackwardWorker(badHostChannel.port1)
		const badHostReply = once(badHostChannel.port2, 'message')
		badHostChannel.port2.postMessage({
			context: options.context,
			weights: options.weights,
			base: options.digest,
			host: { size: 0 },
			stop: new SharedArrayBuffer(4),
		})
		const [badHostMessage]: readonly unknown[] = await badHostReply
		expect(badHostMessage).toMatchObject({
			error: expect.stringContaining("The backward worker's executor failed to start:"),
		})
		await expect(badHostWorker.destroy()).resolves.toBeUndefined()
		expect(badHostChannel.port1.listenerCount('message')).toBe(0)

		const malformedChannel = new MessageChannel()
		onTestFinished(() => malformedChannel.port2.close())
		const malformedWorker = createBackwardWorker(malformedChannel.port1)
		const malformedReply = once(malformedChannel.port2, 'message')
		malformedChannel.port2.postMessage({ invalid: true })
		const [malformedMessage]: readonly unknown[] = await malformedReply
		expect(malformedMessage).toMatchObject({
			error: expect.stringContaining('The backward worker received no setup:'),
		})
		await expect(malformedWorker.destroy()).resolves.toBeUndefined()
		expect(malformedChannel.port1.listenerCount('message')).toBe(0)
	})

	it('serves requests, keeps the port open for a wire destroy acknowledgement, refuses later non-destroy commands with DESTROYED, and releases resources on destroy', async () => {
		const sharedExecutor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const options = await createBackwardOptions(BASE, 16, sharedExecutor)
		onTestFinished(() => sharedExecutor.destroy())

		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port2.close())
		const worker = createBackwardWorker(port1)
		onTestFinished(() => worker.destroy())

		const ready = once(port2, 'message')
		port2.postMessage({
			context: options.context,
			weights: options.weights,
			base: options.digest,
			host: { size: 1 },
			stop: new SharedArrayBuffer(4),
		})
		expect((await ready)[0]).toStrictEqual({ ready: true })

		const configured = once(port2, 'message')
		port2.postMessage({
			id: 1,
			command: 'configure',
			input: { plan: { mode: 'adapter', segment: 4, adapter: { rank: 2, alpha: 4, seed: 5 } } },
		})
		expect((await configured)[0]).toStrictEqual({ id: 1, outcome: 'value' })

		const emptyBatch = once(port2, 'message')
		port2.postMessage({ id: 10, command: 'batch', input: { examples: [] } })
		expect((await emptyBatch)[0]).toStrictEqual({ id: 10, outcome: 'value', value: [] })

		const wireBatch = once(port2, 'message')
		port2.postMessage({
			id: 11,
			command: 'batch',
			input: { examples: [SPAN, { ...SPAN, scale: 0.5 }] },
		})
		const [batchReply] = await wireBatch
		expect(batchReply).toMatchObject({
			id: 11,
			outcome: 'value',
			value: [
				{ count: SPAN.tokens.length - SPAN.prompt },
				{ count: SPAN.tokens.length - SPAN.prompt },
			],
		})

		const wireDestroyed = once(port2, 'message')
		port2.postMessage({ id: 2, command: 'destroy', input: {} })
		expect((await wireDestroyed)[0]).toStrictEqual({ id: 2, outcome: 'value' })

		const afterConfigure = once(port2, 'message')
		port2.postMessage({
			id: 3,
			command: 'configure',
			input: { plan: { mode: 'adapter', segment: 4, adapter: { rank: 2, alpha: 4, seed: 5 } } },
		})
		expect((await afterConfigure)[0]).toMatchObject({
			id: 3,
			outcome: 'fault',
			fault: { code: 'DESTROYED' },
		})

		const afterZero = once(port2, 'message')
		port2.postMessage({ id: 4, command: 'zero', input: {} })
		expect((await afterZero)[0]).toMatchObject({
			id: 4,
			outcome: 'fault',
			fault: { code: 'DESTROYED' },
		})

		const closed = once(port2, 'close')
		await worker.destroy()
		await worker.destroy()
		await closed
		expect(port1.listenerCount('message')).toBe(0)
	})

	it('aborts an in-flight accumulate with DESTROYED and cleans up when destroy runs during startup or work', async () => {
		const sharedExecutor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const options = await createBackwardOptions(BASE, 16, sharedExecutor)
		onTestFinished(() => sharedExecutor.destroy())

		const inFlightChannel = new MessageChannel()
		onTestFinished(() => inFlightChannel.port2.close())
		const inFlightWorker = createBackwardWorker(inFlightChannel.port1)
		onTestFinished(() => inFlightWorker.destroy())

		const ready = once(inFlightChannel.port2, 'message')
		inFlightChannel.port2.postMessage({
			context: options.context,
			weights: options.weights,
			base: options.digest,
			host: { size: 1 },
			stop: new SharedArrayBuffer(4),
		})
		expect((await ready)[0]).toStrictEqual({ ready: true })

		const configured = once(inFlightChannel.port2, 'message')
		inFlightChannel.port2.postMessage({
			id: 1,
			command: 'configure',
			input: { plan: { mode: 'adapter', segment: 4, adapter: { rank: 2, alpha: 4, seed: 5 } } },
		})
		expect((await configured)[0]).toStrictEqual({ id: 1, outcome: 'value' })

		const replies: unknown[] = []
		const settled = new Promise<void>((resolve) => {
			inFlightChannel.port2.on('message', (message: unknown) => {
				replies.push(message)
				if (replies.length === 2) resolve()
			})
		})
		inFlightChannel.port2.postMessage({
			id: 2,
			command: 'accumulate',
			input: { example: SPAN },
		})
		inFlightChannel.port2.postMessage({ id: 3, command: 'destroy', input: {} })
		await settled
		expect(replies).toContainEqual({ id: 3, outcome: 'value' })
		const accumulateReply = replies.find(
			(reply) => typeof reply === 'object' && reply !== null && 'id' in reply && reply.id === 2,
		)
		expect(accumulateReply).toMatchObject({
			id: 2,
			outcome: 'fault',
			fault: { code: 'DESTROYED' },
		})

		const startupChannel = new MessageChannel()
		onTestFinished(() => startupChannel.port2.close())
		const startupWorker = createBackwardWorker(startupChannel.port1)
		const startupClosed = once(startupChannel.port2, 'close')
		startupChannel.port2.postMessage({
			context: options.context,
			weights: options.weights,
			base: options.digest,
			host: { size: 1 },
			stop: new SharedArrayBuffer(4),
		})
		startupChannel.port2.postMessage({ id: 1, command: 'zero', input: {} })
		await new Promise((resolve) => setImmediate(resolve))
		await startupWorker.destroy()
		await startupClosed
		expect(startupChannel.port1.listenerCount('message')).toBe(0)
	})
})
