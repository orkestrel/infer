import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, the graphics forward, the cached source, their factories, their helpers, and their constants', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'GRAPHICS_WORKER_BOOTSTRAP',
				'CACHE_NAME',
				'CACHE_PIECE',
				'CACHE_STORES',
				'WebThreadHost',
				'GraphicsWorker',
				'WorkerForward',
				'GraphicsEncoder',
				'CachedSource',
				'createWebThreadHost',
				'createGraphicsWorker',
				'createWorkerForward',
				'createGraphicsEncoder',
				'createCachedSource',
				'watchThreadWorker',
				'readDevice',
				'projectAdapterOptions',
				'projectSectionOptions',
				'collectGraphicsBuffers',
				'computeCachedSpans',
				'extractCachedDigests',
				'extractPieceBytes',
				'buildPieceRange',
				'extractBatchPageRows',
				'applyBatchPageRows',
			].toSorted(),
		)
	})
})
