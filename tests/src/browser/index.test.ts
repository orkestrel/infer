import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exports the Web Worker host, the graphics forward, their factories, their helpers, and their constants', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'WEB_THREAD_BOOTSTRAP',
				'PASS_USAGE',
				'WebThreadHost',
				'GraphicsForward',
				'createWebThreadHost',
				'createGraphicsForward',
				'watchThreadWorker',
				'readDeviceLimits',
				'resolveRequiredLimits',
				'buildPassUniforms',
				'createPassBuffer',
				'createPassPipeline',
				'encodePass',
			].toSorted(),
		)
	})
})
