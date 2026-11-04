import {
	// These exports remain available to proofs emitted by earlier scaffold releases.
	buildDistributionCases,
	createDistributionSuite,
	runDistributionNode,
	writeDistributionFile,
} from './setupDistribution.js'
import { MODEL_CONSUMER_PROBE, REGRESSION_CONSUMER_PROBE } from './setupServer.js'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { join } from 'node:path'

const DISTRIBUTION_SUITE = createDistributionSuite()

beforeAll(() => DISTRIBUTION_SUITE.start())

afterAll(() => DISTRIBUTION_SUITE.destroy())

describe('installed package consumer', () => {
	it('recognizes model errors across distinct formats and physical copies', (context) => {
		const stage = DISTRIBUTION_SUITE.read(context)
		const probe = join(stage.consumer, 'model.mjs')
		writeDistributionFile(probe, MODEL_CONSUMER_PROBE)
		const result = runDistributionNode([probe], stage.consumer)
		expect({ status: result.status, stderr: result.stderr }).toEqual({ status: 0, stderr: '' })
		const observation: unknown = JSON.parse(result.stdout)
		expect(observation).toEqual({
			distinct: true,
			cross: [
				[true, true, true],
				[true, true, true],
				[true, true, true],
			],
			subclass: [true, true, true],
			lookalike: [false, false, false],
			proxy: [false, false, false],
			plain: [false, false, false],
		})
	})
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
