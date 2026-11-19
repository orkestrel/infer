import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exports the worker_threads host, its factory, and its worker source', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			['NODE_THREAD_SOURCE', 'NodeThreadHost', 'createNodeThreadHost'].toSorted(),
		)
	})
})
