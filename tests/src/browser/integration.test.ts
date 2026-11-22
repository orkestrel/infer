import {
	compileKernel,
	createThreadExecutor,
	HTTPSource,
	readGGUF,
	readGGUFHeader,
	readGGUFTensor,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { describe, expect, it } from 'vitest'
import {
	buildHandGGUF,
	buildTinyBase,
	buildTinyChatBase,
	computeGenerationParity,
	computeParity,
	createRangeFetch,
	flipTensorBit,
	GENERATION_DIGEST,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	HAND_FILE,
	PARITY_DIGEST,
	PARITY_STATES,
} from '../../setup.js'

const BASE = buildTinyBase()
const CHAT = buildTinyChatBase()

// Claim 3, the Chromium half: this page runs the same `computeParity` the Node half runs in
// `tests/src/core/integration.test.ts`, over the same base built in the page, and asserts the same
// committed `PARITY_DIGEST`, on the serial executor and through `ThreadExecutor` on Web Workers
// sharing the page's memory, which `tests/setupIsolation.ts` allows by holding the page cross-origin
// isolated. That file states what the pair leaves unproved: other engines and the fast mode across
// CPUs.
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

describe('the strict forward and a head through ThreadExecutor on Web Workers, in Chromium', () => {
	it('reads the committed parity digest running KERNEL_PROGRAM on three Web Workers', async () => {
		const parity = await computeParity(BASE, createThreadExecutor(new WebThreadHost({ size: 3 })))
		expect(parity.decisions).toHaveLength(PARITY_STATES.length)
		expect(parity.digest).toBe(PARITY_DIGEST)
	})
})

// The byte source's Chromium reading: the case `tests/src/core/sources/HTTPSource.test.ts` runs on
// Node, run through the page's own `Response`, `Headers`, and `AbortSignal`.
describe('HTTPSource, in Chromium', () => {
	const url = 'https://models.test/model.gguf'

	it('reads a GGUF header and a tensor over ranges', async () => {
		const file = buildHandGGUF(HAND_FILE)
		const source = new HTTPSource(url, { size: file.length, fetch: createRangeFetch(file).fetch })
		const header = await readGGUF(source)
		expect(header).toStrictEqual(readGGUFHeader(file))
		const [weights] = header.tensors
		if (weights === undefined) throw new Error('The hand file holds a tensor.')
		expect(Array.from(await readGGUFTensor(source, header, weights))).toStrictEqual([
			1, 2, 3, 4, 5, 6,
		])
	})
})

// C24, the Chromium readings, which `tests/src/core/integration.test.ts` states beside its
// controls: the same generations over the chat base built in this cross-origin isolated page.
describe('the strict generations in Chromium', () => {
	it('writes the committed generation digest on the serial executor', async () => {
		expect(await computeGenerationParity(CHAT)).toStrictEqual({
			digest: GENERATION_DIGEST,
			generations: GENERATION_DIGEST_OUTPUTS,
		})
	})

	it('writes the committed generation digest running KERNEL_PROGRAM on three Web Workers', async () => {
		expect(compileKernel(true, true)).toBeInstanceOf(WebAssembly.Module)
		const reading = await computeGenerationParity(CHAT, GENERATION_DIGEST_CASES, () =>
			createThreadExecutor(new WebThreadHost({ size: 3 })),
		)
		expect(reading).toStrictEqual({
			digest: GENERATION_DIGEST,
			generations: GENERATION_DIGEST_OUTPUTS,
		})
	})
})
