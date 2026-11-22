import { createRecorder, waitForCondition } from '@orkestrel/test'
import { THREAD_STATUS_SLOTS } from '@src/core'
import { watchThreadWorker } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'

// These cases hand the listeners a status buffer over an ordinary ArrayBuffer, which Atomics also
// writes on the calling thread, so they hold whether or not a page is cross-origin isolated.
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
