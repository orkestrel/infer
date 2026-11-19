import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'

describe('src core entry', () => {
	it('exports the error class, its guard, and the constants the types name', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'GGUF_ENCODINGS',
				'GGUF_FORMATS',
				'LEARN_ERROR_BRAND',
				'LEARN_ERROR_CODES',
				'LearnError',
				'isLearnError',
			].toSorted(),
		)
	})
})
