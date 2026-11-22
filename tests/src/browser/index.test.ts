import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, its factory, its helper, and its bootstrap line', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'WebThreadHost',
				'createWebThreadHost',
				'watchThreadWorker',
			].toSorted(),
		)
	})
})
