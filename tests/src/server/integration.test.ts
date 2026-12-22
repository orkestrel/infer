import type { BackboneInterface, PDFJobPoolInterface } from '@src/core'
import { createPNGDecoder, createPNGEncoder, readPNGFile, unfilterPNG } from '@orkestrel/image'
import type { createPDFNodeWorker } from '@orkestrel/pdf/server'
import {
	buildHeadGGUF,
	compileKernel,
	computeActivationOffset,
	createBackbone,
	createDiffuser,
	createHead,
	createInferJudge,
	createKernelForward,
	createSerialExecutor,
	createThreadExecutor,
	GraphicsForward,
	MemorySource,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createNodeThreadHost } from '@src/server'
import { inflateSync } from 'node:zlib'
import { afterAll, beforeAll, describe, expect, expectTypeOf, it } from 'vitest'
import {
	buildDiffuserFixture,
	buildHeadFixture,
	buildMoEBase,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	buildTinyWeights,
	collectGeneration,
	computeGenerationParity,
	computeHybridMemory,
	computeHybridParity,
	computeMoEReference,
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
	QUANT_MOE_ARCHITECTURE,
	TINY_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	BLOCK_MATRICES,
	buildCompressedBase,
	COMPRESSED_DIGESTS,
	COMPRESSED_FIXTURES,
	computeCompressedDigest,
	createBlockContext,
	createMockGraphicsDevice,
	pickGraphicsForwardOptions,
	readRegion,
	TINY_HYBRID_LIMIT,
} from '../../setup.js'
import { countRetainedTargets } from '../../setupServer.js'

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

describe('granitemoe MoE over Node worker threads', () => {
	it('matches serial strict bits and FP64 reference logits across F32 and Q4_K/Q6_K bases over four Node workers', async () => {
		const sequence = [1, 5, 9, 3, 12]
		for (const [architecture, format, seed, tolerance] of [
			[TINY_MOE_ARCHITECTURE, 'F32', 17, 1e-4],
			[QUANT_MOE_ARCHITECTURE, 'Q4_K', 29, 2e-2],
		] as const) {
			const bytes = buildMoEBase({ architecture, format, seed })
			const reference = Float32Array.from(
				requireValue(computeMoEReference(bytes, sequence).at(-1), 'moe reference logits'),
			)
			const serial = await createBackbone(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 16,
			})
			const threaded = await createBackbone(new MemorySource(bytes), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 4 })),
				strict: true,
				limit: 16,
			})
			try {
				const serialLogits = await serial.predict(sequence)
				const threadedLogits = await threaded.predict(sequence)
				expect(matchesBits(threadedLogits, serialLogits)).toBe(true)
				expect(computeRelativeError(reference, threadedLogits)).toBeLessThan(tolerance)
			} finally {
				await serial.destroy()
				await threaded.destroy()
			}
		}
	})
})

describe('end-to-end diffusion image generation and PNG verification in Node', () => {
	it('generates matching 8-bit RGB rasters from HF DiffuserSource and GGUF and round-trips through @orkestrel/image PNG codec and node:zlib', async () => {
		const sd1 = buildDiffuserFixture('sd1', 'F16', 17)
		const sdxs = buildDiffuserFixture('sdxs', 'F16', 23)
		const [sd1HF, sd1GGUF, sdxsHF, sdxsGGUF] = await Promise.all([
			createDiffuser(sd1.source, { limit: 32, strict: true }),
			createDiffuser(new MemorySource(sd1.gguf), { limit: 32, strict: true }),
			createDiffuser(sdxs.source, { limit: 32, strict: true }),
			createDiffuser(new MemorySource(sdxs.gguf), { limit: 32, strict: true }),
		])
		try {
			const [sd1HFRes, sd1GGUFRes, sdxsHFRes, sdxsGGUFRes] = await Promise.all([
				sd1HF.generate({ prompt: 'a red apple', negative: 'cat', steps: 2, seed: 42 }),
				sd1GGUF.generate({ prompt: 'a red apple', negative: 'cat', steps: 2, seed: 42 }),
				sdxsHF.generate({ prompt: 'a red apple', steps: 1, seed: 42 }),
				sdxsGGUF.generate({ prompt: 'a red apple', steps: 1, seed: 42 }),
			])
			expect(Array.from(sd1GGUFRes.raster.samples)).toStrictEqual(
				Array.from(sd1HFRes.raster.samples),
			)
			expect(Array.from(sdxsGGUFRes.raster.samples)).toStrictEqual(
				Array.from(sdxsHFRes.raster.samples),
			)
			for (const result of [sd1HFRes, sdxsGGUFRes]) {
				const png = createPNGEncoder(result.raster).encode()
				const decoded = createPNGDecoder(png).decode()
				expect(decoded.width).toBe(32)
				expect(decoded.height).toBe(32)
				expect(Array.from(decoded.samples)).toStrictEqual(Array.from(result.raster.samples))
				const parsed = readPNGFile(png)
				const inflated = inflateSync(parsed.stream)
				const filtered = new Uint8Array(inflated.buffer, inflated.byteOffset, inflated.byteLength)
				expect(unfilterPNG(filtered, 0, 32, 32 * 3, 3)).toStrictEqual(result.raster.samples)
			}
		} finally {
			await Promise.all([sd1HF.destroy(), sd1GGUF.destroy(), sdxsHF.destroy(), sdxsGGUF.destroy()])
		}
	})
})

describe('createBackbone memory reclaim over a graphics forward', () => {
	it.for([
		['llama', buildTinyBase(), 16],
		['qwen35', buildTinyHybridBase(), TINY_HYBRID_LIMIT],
	] as const)(
		'leaves the loaded %s memory collectable while the backbone lives',
		async ([, base, limit]) => {
			const mock = createMockGraphicsDevice({
				maxBufferSize: 2 ** 26,
				maxStorageBufferBindingSize: 2 ** 26,
			})
			const loaded: Array<WeakRef<object>> = []
			const backbone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
				forward: async (input) => {
					loaded.push(new WeakRef(input.context.memory), new WeakRef(input.context.memory.buffer))
					return Reflect.construct(GraphicsForward, [
						mock.device,
						pickGraphicsForwardOptions(input),
					])
				},
			})
			expect(loaded).toHaveLength(2)
			expect(await countRetainedTargets(loaded)).toBe(0)
			expect(backbone.limit).toBe(limit)
			await backbone.destroy()
		},
	)

	it('retains the loaded memory of a kernel forward, which reads its weights there', async () => {
		const loaded: Array<WeakRef<object>> = []
		const executor = createSerialExecutor()
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor,
			strict: true,
			limit: 16,
			forward: async (input) => {
				loaded.push(new WeakRef(input.context.memory))
				return createKernelForward({ ...input, executor })
			},
		})
		expect(await countRetainedTargets(loaded, 3)).toBe(1)
		expect(await backbone.predict([1, 2, 3])).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		await backbone.destroy()
	})
})

describe('PDFJobPoolInterface Node worker assignability', () => {
	it('accepts QueueInterface returned by createPDFNodeWorker without casts', () => {
		expectTypeOf<ReturnType<typeof createPDFNodeWorker>>().toExtend<PDFJobPoolInterface>()
	})
})
