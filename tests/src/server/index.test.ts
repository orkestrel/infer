import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exports the file source, the worker_threads host, the range handler, their factories, and the worker source', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'FileSource',
				'NODE_THREAD_BOOTSTRAP',
				'NodeThreadHost',
				'createFileSource',
				'createNodeThreadHost',
				'createRangeHandler',
				'serveRange',
			].toSorted(),
		)
	})
})
