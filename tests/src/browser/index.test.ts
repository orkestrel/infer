import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, the cached source, their factories, their helpers, and their constants', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'WORKER_BOOTSTRAP',
				'CACHE_NAME',
				'CACHE_PIECE',
				'CACHE_STORES',
				'WebThreadHost',
				'CachedSource',
				'createWebThreadHost',
				'createWorkerForward',
				'createCachedSource',
				'watchThreadWorker',
				'readDevice',
				'readWebHost',
				'buildPieceRange',
				'decodeWebImage',
			].toSorted(),
		)
	})
})
