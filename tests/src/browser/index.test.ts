import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, the graphics forward, the cached source, their factories, their helpers, and their constants', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'PASS_USAGE',
				'FORWARD_CHUNK',
				'FORWARD_TAPER',
				'CACHE_NAME',
				'CACHE_PIECE',
				'CACHE_STORES',
				'WebThreadHost',
				'GraphicsForward',
				'CachedSource',
				'createWebThreadHost',
				'createGraphicsForward',
				'createCachedSource',
				'watchThreadWorker',
				'readDevice',
				'readDeviceLimits',
				'resolveRequiredLimits',
				'buildPassUniforms',
				'createPassBuffer',
				'createPassPipeline',
				'encodePass',
				'computeCachedSpans',
				'extractCachedDigests',
				'extractPieceBytes',
				'buildPieceRange',
			].toSorted(),
		)
	})
})
