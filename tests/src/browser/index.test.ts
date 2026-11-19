import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, its factory, and its worker source', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			['WEB_THREAD_SOURCE', 'WebThreadHost', 'createWebThreadHost'].toSorted(),
		)
	})
})
