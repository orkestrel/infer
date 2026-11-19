import { parseContentRange } from '@src/browser'
import { describe, expect, it } from 'vitest'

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
