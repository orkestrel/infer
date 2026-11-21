import { parseContentRange, parseRangeResponse } from '@src/browser'
import { describe, expect, it } from 'vitest'
import { createRangeFetch } from '../../setup.js'

describe('parseContentRange', () => {
	it('parses a satisfied range and its full length', () => {
		expect(parseContentRange('bytes 0-3/100')).toStrictEqual([0, 3, 100])
		expect(parseContentRange('Bytes 99-99/100')).toStrictEqual([99, 99, 100])
		expect(parseContentRange(' bytes 0-0/269060552 ')).toStrictEqual([0, 0, 269_060_552])
	})

	it('refuses an absent, unsatisfied, unknown-length, malformed, or inverted range', () => {
		for (const value of [
			null,
			'',
			'bytes */100',
			'bytes 0-3/*',
			'bytes 5-3/100',
			'bytes 0-100/100',
			'bytes=0-3/100',
			'items 0-3/100',
			'bytes 0-3/100, bytes 5-6/100',
			`bytes 0-1/${'9'.repeat(20)}`,
		]) {
			expect(parseContentRange(value)).toBeUndefined()
		}
	})
})

describe('parseRangeResponse', () => {
	it('parses the Content-Range of a 206 response', async () => {
		const bytes = Uint8Array.from({ length: 100 }, (_, index) => index)
		const response = await createRangeFetch(bytes).fetch('https://models.test/a', {
			headers: { range: 'bytes=10-14' },
		})
		expect(parseRangeResponse(response)).toStrictEqual([10, 14, 100])
		expect(
			parseRangeResponse(
				new Response(null, { status: 206, headers: { 'content-range': 'bytes 0-0/269060552' } }),
			),
		).toStrictEqual([0, 0, 269_060_552])
	})

	it('refuses a status other than 206, and a 206 whose Content-Range is absent or unreadable', async () => {
		const bytes = Uint8Array.of(1, 2, 3)
		for (const options of [
			{ ranges: false },
			{ expose: false },
			{ status: 416 },
			{ status: 500 },
		]) {
			const response = await createRangeFetch(bytes, options).fetch('https://models.test/a', {
				headers: { range: 'bytes=0-0' },
			})
			expect(parseRangeResponse(response)).toBeUndefined()
		}
		expect(
			parseRangeResponse(
				new Response(null, { status: 200, headers: { 'content-range': 'bytes 0-0/3' } }),
			),
		).toBeUndefined()
		expect(
			parseRangeResponse(
				new Response(null, { status: 206, headers: { 'content-range': 'bytes 5-3/100' } }),
			),
		).toBeUndefined()
	})
})
