import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the HTTP source, the Web Worker host, their factories, and their helpers', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'CONTENT_RANGE_PATTERN',
				'HTTPSource',
				'WEB_THREAD_BOOTSTRAP',
				'WebThreadHost',
				'buildRangeHeaders',
				'createHTTPSource',
				'createWebThreadHost',
				'parseContentRange',
				'parseRangeResponse',
				'readResponseBytes',
				'renderRangeResponse',
				'requestRange',
				'watchThreadWorker',
			].toSorted(),
		)
	})
})
