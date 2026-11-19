import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exports the file source and its factory', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			['FileSource', 'createFileSource'].toSorted(),
		)
	})
})
