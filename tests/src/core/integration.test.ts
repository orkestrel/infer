import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	computeParity,
	flipTensorBit,
	PARITY_DIGEST,
	PARITY_STATES,
} from '../../setup.js'

const BASE = buildTinyBase()

// Claim 3, the Node half: one base file and one head file give the same decisions in Node and in
// Chromium. `tests/src/browser/integration.test.ts` runs the same `computeParity` in Chromium, and
// both halves assert the one committed `PARITY_DIGEST`, which covers every state's feature bytes
// and every decision, so both passing proves the hosts read equal bits. The proof runs the strict
// mode, which uses no relaxed SIMD operation and no host exponential, on the serial executor.
//
// What this does not prove: another engine than V8 (Firefox's SpiderMonkey, Safari's
// JavaScriptCore), and the fast mode across CPUs, where relaxed multiply-add may fuse differently.
// The isolated browser thread path, Web Workers sharing one memory, is proved by the on-demand
// probe `node tmp/probes/thread-program/run.ts`, which runs this digest through `ThreadExecutor` on
// `WebThreadHost` in an isolated page, because the vendored browser test configuration cannot
// serve the COOP and COEP headers that make a page cross-origin isolated.
describe('the strict forward and a head on the serial executor, in Node', () => {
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
