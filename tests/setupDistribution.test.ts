import { describe, expect, it } from 'vitest'
import {
	createDistributionConsumerManifest,
	resolveDistributionPackageTarget,
} from './setupDistribution.js'

describe('distribution fixtures', () => {
	it('declares required peers in the isolated module consumer', () => {
		const manifest: unknown = JSON.parse(
			createDistributionConsumerManifest({ '@orkestrel/contract': '^0.0.21' }),
		)
		expect(manifest).toMatchObject({
			private: true,
			type: 'module',
			dependencies: { '@orkestrel/contract': '^0.0.21' },
		})
	})

	it('selects the requested module format and skips escaping fallback targets', () => {
		expect(
			resolveDistributionPackageTarget({ import: './dist/main.js', require: './dist/main.cjs' }, [
				'require',
			]),
		).toEqual({ target: './dist/main.cjs' })
		expect(
			resolveDistributionPackageTarget(['../escape.js', './dist/main.js'], ['import']),
		).toEqual({ target: './dist/main.js' })
	})
})
