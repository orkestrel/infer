import { buildRangeHeaders, readResponseBytes, requestRange } from '@src/browser'
import { describe, expect, it } from 'vitest'
import { createRangeFetch } from '../../setup.js'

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
