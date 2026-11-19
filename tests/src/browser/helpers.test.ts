import { createRecorder, waitForCondition } from '@orkestrel/test'
import { THREAD_STATUS_SLOTS } from '@src/core'
import { buildRangeHeaders, readResponseBytes, requestRange, watchThreadWorker } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import { createRangeFetch } from '../../setup.js'

// A page that is not cross-origin isolated still runs Web Workers; it withholds only
// SharedArrayBuffer, so these cases hand the listeners a status buffer over an ordinary ArrayBuffer,
// which Atomics also writes on the calling thread.
describe('watchThreadWorker', () => {
	it('records a worker that raises and cancels its error event, keeping the first failure', async () => {
		const url = URL.createObjectURL(
			new Blob(["throw new Error('worker raised as it loaded')"], { type: 'text/javascript' }),
		)
		const worker = new Worker(url)
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const status = new Int32Array(Object.keys(THREAD_STATUS_SLOTS).length)
		watchThreadWorker(worker, status, 2)
		const events = createRecorder<readonly [cancelled: boolean]>()
		worker.addEventListener('error', (event: ErrorEvent) => events.handler(event.defaultPrevented))
		await waitForCondition('the worker raises', () => events.count === 1, { budget: 10_000 })
		expect(events.calls).toStrictEqual([[true]])
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(3)
		worker.dispatchEvent(new MessageEvent('messageerror'))
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(3)
	})

	it('records a worker whose message the page cannot read, and nothing before it', () => {
		const url = URL.createObjectURL(new Blob([''], { type: 'text/javascript' }))
		const worker = new Worker(url)
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const status = new Int32Array(Object.keys(THREAD_STATUS_SLOTS).length)
		watchThreadWorker(worker, status, 0)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(0)
		worker.dispatchEvent(new MessageEvent('messageerror'))
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(1)
	})
})

describe('browser range helpers', () => {
	it('builds range headers that keep the caller headers and replace their range', () => {
		expect(buildRangeHeaders(undefined, 0, 3)).toStrictEqual({ range: 'bytes=0-3' })
		expect(
			buildRangeHeaders({ authorization: 'Bearer t', RANGE: 'x', range: 'y' }, 4, 4),
		).toStrictEqual({
			authorization: 'Bearer t',
			range: 'bytes=4-4',
		})
	})

	it('sends a range request through the given function with no receiver', async () => {
		const fixture = createRangeFetch(Uint8Array.of(1, 2, 3))
		const response = await requestRange(fixture.fetch, 'https://models.test/a', {
			range: 'bytes=1-2',
		})
		expect(response.status).toBe(206)
		expect(Array.from(await readResponseBytes(response))).toStrictEqual([2, 3])
		const global = await requestRange(
			globalThis.fetch,
			'data:application/octet-stream;base64,AQID',
			{
				range: 'bytes=0-0',
			},
		)
		expect(Array.from(await readResponseBytes(global))).toStrictEqual([1, 2, 3])
	})

	it('maps a failed request to SOURCE and an aborted one to ABORT', async () => {
		const failure = new TypeError('Failed to fetch')
		await expect(
			requestRange(
				async () => {
					throw failure
				},
				'https://models.test/a',
				{},
			),
		).rejects.toMatchObject({ code: 'SOURCE', cause: failure })
		const fixture = createRangeFetch(Uint8Array.of(1), { hold: true })
		await expect(
			requestRange(fixture.fetch, 'https://models.test/a', {}, AbortSignal.abort()),
		).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it('maps an unreadable body to SOURCE', async () => {
		const response = new Response('body')
		await response.text()
		await expect(readResponseBytes(response)).rejects.toMatchObject({ code: 'SOURCE' })
	})
})
