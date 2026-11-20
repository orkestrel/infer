import { createHTTPSource, createWebThreadHost, WebThreadHost } from '@src/browser'
import { describe, expect, it } from 'vitest'
import { createRangeFetch } from '../../setup.js'

describe('createHTTPSource', () => {
	const bytes = Uint8Array.from({ length: 64 }, (_, index) => index)
	const url = new URL('https://models.test/model.gguf')

	it('reads the size from a one-byte range request', async () => {
		const fixture = createRangeFetch(bytes)
		const source = await createHTTPSource(url, {
			fetch: fixture.fetch,
			headers: { authorization: 'Bearer t' },
		})
		expect(source.size).toBe(64)
		expect(fixture.recorder.calls[0]?.[0]).toBe('bytes=0-0')
		expect(fixture.recorder.calls[0]?.[1].get('authorization')).toBe('Bearer t')
		expect(Array.from(await source.read(5, 2))).toStrictEqual([5, 6])
		expect(fixture.recorder.calls[1]?.[0]).toBe('bytes=5-6')
		expect(fixture.recorder.calls[1]?.[1].get('authorization')).toBe('Bearer t')
	})

	it('refuses a server that ignores ranges, hides Content-Range, or answers an error, with SOURCE', async () => {
		for (const options of [{ ranges: false }, { expose: false }, { status: 404 }, { skew: 1 }]) {
			await expect(
				createHTTPSource(url, { fetch: createRangeFetch(bytes, options).fetch }),
			).rejects.toMatchObject({
				code: 'SOURCE',
			})
		}
		await expect(
			createHTTPSource(url, { fetch: createRangeFetch(new Uint8Array(0)).fetch }),
		).rejects.toMatchObject({
			code: 'SOURCE',
		})
	})

	it('rejects with ABORT for an aborted signal', async () => {
		const fixture = createRangeFetch(bytes, { hold: true })
		await expect(
			createHTTPSource(url, { fetch: fixture.fetch, signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ code: 'ABORT' })
		const controller = new AbortController()
		const pending = createHTTPSource(url, { fetch: fixture.fetch, signal: controller.signal })
		controller.abort()
		await expect(pending).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('browser factories', () => {
	it('creates a Web Worker host of the size asked for', () => {
		const host = createWebThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(WebThreadHost)
		expect(host.size).toBe(3)
	})
})
