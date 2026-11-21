import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	buildTinyChatBase,
	computeGenerationParity,
	computeParity,
	flipTensorBit,
	GENERATION_DIGEST,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	PARITY_DIGEST,
	PARITY_STATES,
} from '../../setup.js'

const BASE = buildTinyBase()
const CHAT = buildTinyChatBase()

// Claim 3, the Node half: one base file and one head file give the same decisions in Node and in
// Chromium. `tests/src/browser/integration.test.ts` runs the same `computeParity` in Chromium, and
// both halves assert the one committed `PARITY_DIGEST`, which covers every state's feature bytes
// and every decision, so both passing proves the hosts read equal bits. The proof runs the strict
// mode, which uses no relaxed SIMD operation and no host exponential, on the serial executor.
//
// What this does not prove: another engine than V8 (Firefox's SpiderMonkey, Safari's
// JavaScriptCore), and the fast mode across CPUs, where relaxed multiply-add may fuse differently.
// The Chromium half also runs this digest through `ThreadExecutor` on `WebThreadHost`, whose Web
// Workers share one memory on the cross-origin isolated page `tests/setupIsolation.ts` holds.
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

// C24, the Node serial reading: Node threads in `tests/src/server/integration.test.ts`, and Chromium
// serial and threaded in `tests/src/browser/integration.test.ts`, assert the same
// `GENERATION_DIGEST`. The planted controls run here, beside the reading they control.
describe('the strict generations on the serial executor, in Node', () => {
	it('writes the tokens and reasons the committed generation digest names', async () => {
		expect(await computeGenerationParity(CHAT)).toStrictEqual({
			digest: GENERATION_DIGEST,
			generations: GENERATION_DIGEST_OUTPUTS,
		})
	})

	it('reads another generation digest when one bit of one weight flips', async () => {
		const reading = await computeGenerationParity(CHAT)
		const flipped = await computeGenerationParity(flipTensorBit(CHAT, 'blk.0.attn_q.weight', 22))
		expect(flipped.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped.digest).not.toBe(reading.digest)
		expect(flipped.digest).not.toBe(GENERATION_DIGEST)
	})

	it('reads another generation digest when each seed moves by one', async () => {
		const reading = await computeGenerationParity(CHAT)
		const reseeded = await computeGenerationParity(
			CHAT,
			GENERATION_DIGEST_CASES.map((entry) =>
				entry.sampler?.seed === undefined
					? entry
					: { ...entry, sampler: { ...entry.sampler, seed: entry.sampler.seed + 1 } },
			),
		)
		expect(reseeded.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(reseeded.digest).not.toBe(reading.digest)
		expect(reseeded.digest).not.toBe(GENERATION_DIGEST)
	})
})
