import {
	parseContentRange,
	parseGoFloat,
	parseGoInteger,
	parseRangeResponse,
	parseUTF8Lead,
} from '@src/core'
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

describe('parseGoInteger', () => {
	it("parses a signed base-10 integer of 64 bits as Go's ParseInt does, and refuses the rest", () => {
		expect(
			['+007', '-0', '9223372036854775807', '-9223372036854775808'].map((text) =>
				parseGoInteger(text),
			),
		).toStrictEqual([7, 0, 2 ** 63, -(2 ** 63)])
		for (const text of ['9223372036854775808', '7.0', '1e3', '0x10', ' 7', '', '1_000']) {
			expect(parseGoInteger(text)).toBeUndefined()
		}
	})
})

describe('parseGoFloat', () => {
	it("parses decimals, hexadecimals, and the named values as Go's ParseFloat does", () => {
		expect(
			['1.', '.5', '+2e3', '0x1.8p1', 'INF', '-infinity', '1e-400'].map((text) =>
				parseGoFloat(text),
			),
		).toStrictEqual([1, 0.5, 2000, 3, Infinity, -Infinity, 0])
		expect(parseGoFloat('NaN')).toBeNaN()
	})

	it('refuses a number past the 64-bit range and text Go refuses', () => {
		for (const text of ['1e400', '-1e400', '+nan', 'infin', '0x1.8', '1_0', '', '.', 'e5']) {
			expect(parseGoFloat(text)).toBeUndefined()
		}
	})
})

describe('parseUTF8Lead', () => {
	it.each([
		[0x41, undefined],
		[0xc1, undefined],
		[0xc2, [1, 0x80, 0xbf, false]],
		[0xdf, [1, 0x80, 0xbf, false]],
		[0xe0, [2, 0xa0, 0xbf, false]],
		[0xe1, [2, 0x80, 0xbf, false]],
		[0xec, [2, 0x80, 0xbf, false]],
		[0xed, [2, 0x80, 0x9f, false]],
		[0xee, [2, 0x80, 0xbf, false]],
		[0xef, [2, 0x80, 0xbf, false]],
		[0xf0, [3, 0x90, 0xbf, true]],
		[0xf1, [3, 0x80, 0xbf, true]],
		[0xf3, [3, 0x80, 0xbf, true]],
		[0xf4, [3, 0x80, 0x8f, true]],
		[0xf5, undefined],
	])('parses the UTF-8 lead byte %i', (byte, lead) => {
		expect(parseUTF8Lead(byte)).toStrictEqual(lead)
	})
})
