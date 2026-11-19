import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	computeParity,
	flipTensorBit,
	PARITY_DIGEST,
	PARITY_STATES,
} from '../../setup.js'

const BASE = buildTinyBase()

// Claim 3, the Chromium half: this page runs the same `computeParity` the Node half runs in
// `tests/src/core/integration.test.ts`, over the same base built in the page, and asserts the same
// committed `PARITY_DIGEST`. That file states what the pair proves and what it leaves unproved:
// other engines, the fast mode across CPUs, and the isolated Web Worker path, which the on-demand
// probe `node tmp/probes/thread-program/run.ts` proves because it needs the COOP and COEP headers
// the vendored browser test configuration cannot serve.
describe('the strict forward and a head on the serial executor, in Chromium', () => {
	it('reads the feature bytes and decisions the committed parity digest names', async () => {
		const parity = await computeParity(BASE)
		expect(parity.decisions).toHaveLength(PARITY_STATES.length)
		expect(new Set(parity.decisions).size).toBeGreaterThan(1)
		expect(parity.digest).toBe(PARITY_DIGEST)
	})

	it('reads another digest when one bit of one weight flips', async () => {
		const parity = await computeParity(BASE)
		const flipped = await computeParity(flipTensorBit(BASE, 'blk.0.attn_q.weight', 22))
		expect(flipped.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped.digest).not.toBe(parity.digest)
		expect(flipped.digest).not.toBe(PARITY_DIGEST)
	})
})
