import {
	// These exports remain available to proofs emitted by earlier scaffold releases.
	buildDistributionCases,
	createDistributionSuite,
	runDistributionNode,
	writeDistributionFile,
} from './setupDistribution.js'
import { REGRESSION_CONSUMER_PROBE } from './setupServer.js'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { join } from 'node:path'

const DISTRIBUTION_SUITE = createDistributionSuite()

beforeAll(() => DISTRIBUTION_SUITE.start())

afterAll(() => DISTRIBUTION_SUITE.destroy())

describe('installed package consumer', () => {
	for (const row of buildDistributionCases(DISTRIBUTION_SUITE)) {
		it(`${row.label}`, async (context) => {
			const observation = await row.observe(context)
			expect(observation.actual).toStrictEqual(observation.expected)
		})
	}
	it('publishes no browser face this proof cannot drive [requires the registry]', (context) => {
		const faces = DISTRIBUTION_SUITE.read(context).entries.filter((entry) => entry.browsable)
		expect(faces.map((entry) => entry.subpath)).toStrictEqual([])
	})
	it('recognizes branded errors across installed ESM, CommonJS, and a physical copy', (context) => {
		const stage = DISTRIBUTION_SUITE.read(context)
		const probe = join(stage.consumer, 'regression.mjs')
		writeDistributionFile(probe, REGRESSION_CONSUMER_PROBE)
		const result = runDistributionNode([probe], stage.consumer)
		expect(result.status).toBe(0)
		const observation: unknown = JSON.parse(result.stdout)
		expect(observation).toEqual({
			distinct: true,
			imported: true,
			required: true,
			copied: true,
			plain: false,
			importPrediction: 7,
			requirePrediction: 7,
		})
	})
})
