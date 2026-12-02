import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, the graphics forward, the cached source, their factories, their helpers, and their constants', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'GRAPHICS_WORKER_BOOTSTRAP',
				'BACKWARD_LIMITS',
				'PASS_USAGE',
				'FORWARD_CHUNK',
				'FORWARD_TAPER',
				'CACHE_NAME',
				'CACHE_PIECE',
				'CACHE_STORES',
				'WebThreadHost',
				'GraphicsForward',
				'GraphicsWorker',
				'WorkerForward',
				'GraphicsBackward',
				'CachedSource',
				'createWebThreadHost',
				'createGraphicsForward',
				'createGraphicsWorker',
				'createWorkerForward',
				'createGraphicsBackward',
				'createCachedSource',
				'watchThreadWorker',
				'readDevice',
				'readDeviceLimits',
				'resolveRequiredLimits',
				'resolveRequiredFeatures',
				'readShaderFeatures',
				'projectAdapterOptions',
				'projectSectionOptions',
				'collectGraphicsBuffers',
				'buildPassUniforms',
				'createPassBuffer',
				'createPassPipeline',
				'encodePass',
				'computeCachedSpans',
				'extractCachedDigests',
				'extractPieceBytes',
				'buildPieceRange',
				'computeDeltaStamp',
				'matchesDeltaStamp',
				'extractBatchPageRows',
				'applyBatchPageRows',
			].toSorted(),
		)
	})
})
