import {
	// These exports remain available to proofs emitted by earlier scaffold releases.
	buildDistributionCases,
	checkDistributionBrowser,
	createDistributionSuite,
} from './setupDistribution.js'
import { createBackbone, createSerialExecutor, MemorySource } from '@src/core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { buildTinyBase } from './setup.js'
import { FORWARD_DRIVERS, readInstalledForward } from './setupServer.js'

const DISTRIBUTION_SUITE = createDistributionSuite()

describe('installed package consumer', () => {
	const cases = buildDistributionCases(DISTRIBUTION_SUITE).map((row) => [row.label, row] as const)

	beforeAll(() => DISTRIBUTION_SUITE.start())

	afterAll(() => DISTRIBUTION_SUITE.destroy())

	it.for(cases)('proves the package %s', async ([, row], context) => {
		const observation = await row.observe(context)
		expect(observation.actual).toStrictEqual(observation.expected)
	})
	it('publishes what it declares to a real browser [requires a browser]', async (context) => {
		expect(await checkDistributionBrowser(DISTRIBUTION_SUITE.read(context), context)).toStrictEqual(
			[],
		)
	})
	it("runs a thread forward at its default address from the installed import and require entries to a serial backbone's bits", async (context) => {
		const stage = DISTRIBUTION_SUITE.read(context)
		const base = buildTinyBase()
		const state = [263, 0, 5]
		const serial = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		const logits = await serial.predict(state)
		await serial.destroy()
		const bits = Array.from(new Uint32Array(logits.buffer))
		expect(
			FORWARD_DRIVERS.map((driver) => readInstalledForward(stage.consumer, driver, base, state)),
		).toStrictEqual(FORWARD_DRIVERS.map(() => ({ exit: 0, bits, error: '' })))
	})
})
