import { createRecorder, waitForCondition } from '@orkestrel/test'
import { THREAD_STATUS_SLOTS } from '@src/core'
import {
	buildRangeHeaders,
	createHTTPSource,
	HTTPSource,
	readResponseBytes,
	renderRangeResponse,
	requestRange,
	watchThreadWorker,
} from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import { createRangeFetch } from '../../setup.js'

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

describe('renderRangeResponse', () => {
	it('renders the status and the quoted Content-Range, null when the response carries none', () => {
		expect(renderRangeResponse(new Response(null, { status: 200 }))).toBe(
			'status 200 and Content-Range "null"',
		)
		expect(
			renderRangeResponse(
				new Response(null, { status: 206, headers: { 'content-range': 'bytes 0-0/100' } }),
			),
		).toBe('status 206 and Content-Range "bytes 0-0/100"')
		expect(
			renderRangeResponse(
				new Response(null, {
					status: 206,
					headers: { 'content-range': `bytes ${'9'.repeat(80)}` },
				}),
			),
		).toBe(`status 206 and Content-Range "bytes ${'9'.repeat(57)}…"`)
	})

	it('words the refusals of the source factory and of a read alike', async () => {
		const bytes = Uint8Array.from({ length: 100 }, (_, index) => index)
		const { fetch } = createRangeFetch(bytes, { skew: 1 })
		await expect(createHTTPSource('https://models.test/a', { fetch })).rejects.toMatchObject({
			code: 'SOURCE',
			message:
				'The server at "https://models.test/a" answered a one-byte range request with status 206 and Content-Range "bytes 1-1/100"; a byte source needs 206 with a readable Content-Range, exposed to a cross-origin page.',
		})
		await expect(
			new HTTPSource('https://models.test/a', { size: 100, fetch }).read(10, 5),
		).rejects.toMatchObject({
			code: 'SOURCE',
			message:
				'The server answered the range 10-14 of "https://models.test/a" with status 206 and Content-Range "bytes 11-15/100"; a read admits 206 with exactly bytes 10-14/100.',
		})
	})
})
