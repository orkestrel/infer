import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the HTTP source, its factory, and its range helpers', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'CONTENT_RANGE_PATTERN',
				'HTTPSource',
				'buildRangeHeaders',
				'createHTTPSource',
				'parseContentRange',
				'readBody',
				'requestRange',
			].toSorted(),
		)
	})
})
