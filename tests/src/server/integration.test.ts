import type { BackboneInterface } from '@src/core'
import {
	buildHeadGGUF,
	compileKernel,
	computeActivationOffset,
	createBackbone,
	createHead,
	createInferJudge,
	createSerialExecutor,
	createThreadExecutor,
	MemorySource,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createNodeThreadHost } from '@src/server'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	buildHeadFixture,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	buildTinyWeights,
	collectGeneration,
	computeGenerationParity,
	computeHybridMemory,
	computeHybridParity,
	HYBRID_DIGEST,
	HYBRID_MEMORY_DIGEST,
	computeParity,
	computeReferenceFeature,
	computeReferenceLogits,
	computeRelativeError,
	GENERATION_DIGEST,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	JUDGE_QUESTIONS,
	matchesBits,
	PARITY_DIGEST,
	PREDICT_STEPS,
	TINY_ARCHITECTURE,
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	BLOCK_MATRICES,
	buildCompressedBase,
	COMPRESSED_DIGESTS,
	COMPRESSED_FIXTURES,
	computeCompressedDigest,
	createBlockContext,
	readRegion,
} from '../../setup.js'

// The block multiplies across Node workers: each format's planted matrix, multiplied through
// KERNEL_PROGRAM on four workers, writes the bits the serial executor writes, the activation
// quantizer running on the calling thread before the shares.
describe('the block multiplies over Node worker threads', () => {
	it.for(BLOCK_MATRICES)(
		'multiplies %s blocks on four workers to the serial bits, at 5 and 64 tokens',
		async ([format]) => {
			for (const count of [5, BLOCK_LIMIT]) {
				const shared = createBlockContext(format, count, { shared: true })
				const single = createBlockContext(format, count)
				const threaded = createThreadExecutor(createNodeThreadHost({ size: 4 }))
				const serial = createSerialExecutor()
				try {
					await threaded.start(shared.context)
					await serial.start(single.context)
					threaded.multiply(shared.command)
					serial.multiply(single.command)
				} finally {
					await threaded.destroy()
					await serial.destroy()
				}
				const output =
					computeActivationOffset(BLOCK_ARCHITECTURE, BLOCK_LIMIT) + shared.command.output
				const length = count * shared.command.rows
				expect(
					matchesBits(
						readRegion(shared.context.memory, output, length),
						readRegion(single.context.memory, output, length),
					),
				).toBe(true)
			}
		},
	)
})

// K6, the Node-worker half: each compressed fixture reads the digest the serial executor reads,
// through KERNEL_PROGRAM on three Node workers.
describe('the strict forward over compressed fixtures on Node worker threads', () => {
	it.for(COMPRESSED_FIXTURES)(
		'reads the committed digest of the %s fixture on three Node workers',
		async ([name, plan]) => {
			const { compressed } = buildCompressedBase(plan)
			const digest = await computeCompressedDigest(
				compressed,
				createThreadExecutor(createNodeThreadHost({ size: 3 })),
			)
			expect(digest).toBe(COMPRESSED_DIGESTS[name])
		},
	)
})

const BASE = buildTinyBase()
const CHAT = buildTinyChatBase()
const STATES: ReadonlyArray<readonly number[]> = [
	[72],
	[263, 0, 5, 200, 33, 17, 90],
	[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
]

describe('a backbone and a judge over Node worker threads', () => {
	const held: {
		threaded?: BackboneInterface
		serial?: BackboneInterface
		fast?: BackboneInterface
	} = {}

	beforeAll(async () => {
		held.threaded = await createBackbone(new MemorySource(BASE), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 3 })),
			strict: true,
			limit: 12,
		})
		held.serial = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
		})
		held.fast = await createBackbone(new MemorySource(BASE), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 3 })),
			limit: 12,
		})
	})

	afterAll(async () => {
		await Promise.all([held.threaded?.destroy(), held.serial?.destroy(), held.fast?.destroy()])
	})

	it('embeds every state at every depth to the bits of the serial executor in the strict mode', async () => {
		const threaded = requireValue(held.threaded, 'the threaded backbone')
		const serial = requireValue(held.serial, 'the serial backbone')
		for (const tokens of STATES) {
			for (const depth of [1, 2, 3]) {
				expect(
					matchesBits(await threaded.embed(tokens, depth), await serial.embed(tokens, depth)),
				).toBe(true)
			}
		}
	})

	it('embeds within 1e-5 of the independent forward in the fast mode', async () => {
		const fast = requireValue(held.fast, 'the fast backbone')
		const weights = buildTinyWeights()
		for (const tokens of STATES) {
			expect(
				computeRelativeError(
					computeReferenceFeature(weights, TINY_ARCHITECTURE, tokens, 3),
					await fast.embed(tokens, 3),
				),
			).toBeLessThan(1e-5)
		}
	})

	it('predicts every step over the cache to the bits of the serial executor in the strict mode, and within 1e-5 of the independent forward in the fast mode', async () => {
		const threaded = requireValue(held.threaded, 'the threaded backbone')
		const serial = requireValue(held.serial, 'the serial backbone')
		const fast = requireValue(held.fast, 'the fast backbone')
		const weights = buildTinyWeights()
		for (const [tokens] of PREDICT_STEPS) {
			expect(matchesBits(await threaded.predict(tokens), await serial.predict(tokens))).toBe(true)
			expect(
				computeRelativeError(
					computeReferenceLogits(weights, TINY_ARCHITECTURE, tokens),
					await fast.predict(tokens),
				),
			).toBeLessThan(1e-5)
		}
	})

	it('generates greedily through threads token for token as through one thread, to the end of the limit', async () => {
		const threaded = requireValue(held.threaded, 'the threaded backbone')
		const serial = requireValue(held.serial, 'the serial backbone')
		const prompt = serial.tokenizer.encode('hello world')
		const alone = await collectGeneration(serial.generate(prompt))
		expect(await collectGeneration(threaded.generate(prompt))).toStrictEqual(alone)
		expect([prompt.length + alone[0].length, alone[1]]).toStrictEqual([threaded.limit, 'context'])
	})

	it('answers a request through threads exactly as through one thread', async () => {
		const threaded = requireValue(held.threaded, 'the threaded backbone')
		const serial = requireValue(held.serial, 'the serial backbone')
		const fixtures = await Promise.all([
			buildHeadFixture(JUDGE_QUESTIONS.choice, threaded.digest, 2, 11),
			buildHeadFixture(JUDGE_QUESTIONS.score, threaded.digest, 3, 21),
			buildHeadFixture(JUDGE_QUESTIONS.noul, threaded.digest, 1, 31),
		])
		const files = fixtures.map((fixture) => buildHeadGGUF(fixture.record, fixture.weights))
		const [threads, single] = await Promise.all(
			[threaded, serial].map(async (backbone) =>
				createInferJudge({
					backbone,
					heads: await Promise.all(
						files.map(async (bytes) => createHead(new MemorySource(bytes), { backbone })),
					),
				}),
			),
		)
		const request = { state: 'hello world', questions: JUDGE_QUESTIONS }
		const signal = new AbortController().signal
		const answered = await requireValue(threads, 'a threaded judge').ask(request, signal)
		expect(answered.refusals).toBeUndefined()
		expect(answered).toStrictEqual(
			await requireValue(single, 'a serial judge').ask(request, signal),
		)
	})

	it('reads the committed hybrid digest and hybrid memory digest with KERNEL_PROGRAM on Node workers', async () => {
		expect(
			await computeHybridParity(
				buildTinyHybridBase(),
				createThreadExecutor(createNodeThreadHost({ size: 3 })),
			),
		).toBe(HYBRID_DIGEST)
		expect(
			await computeHybridMemory(
				buildTinyHybridBase(),
				createThreadExecutor(createNodeThreadHost({ size: 3 })),
			),
		).toBe(HYBRID_MEMORY_DIGEST)
	})

	it('reads the committed parity digest with KERNEL_PROGRAM on Node workers', async () => {
		const parity = await computeParity(
			BASE,
			createThreadExecutor(createNodeThreadHost({ size: 3 })),
		)
		expect(parity.digest).toBe(PARITY_DIGEST)
	})

	// C24, the Node threads reading, which `tests/src/core/integration.test.ts` states beside its
	// controls. The host must compile the strict kernel for `ThreadExecutor` to run it on workers.
	it('writes the committed generation digest with KERNEL_PROGRAM on Node workers', async () => {
		expect(compileKernel(true, true)).toBeInstanceOf(WebAssembly.Module)
		const reading = await computeGenerationParity(CHAT, GENERATION_DIGEST_CASES, () =>
			createThreadExecutor(createNodeThreadHost({ size: 3 })),
		)
		expect(reading).toStrictEqual({
			digest: GENERATION_DIGEST,
			generations: GENERATION_DIGEST_OUTPUTS,
		})
	})
})
