import type { BackboneInterface } from '@src/core'
import { seededRandom } from '@orkestrel/contract'
import {
	buildHeadGGUF,
	compileKernel,
	computeActivationOffset,
	createBackbone,
	createDiffuser,
	createHead,
	createInferJudge,
	createSerialExecutor,
	createThreadExecutor,
	decodePNG,
	DEFLATE_BLOCK,
	deflate,
	deflateRaw,
	encodePNG,
	joinBytes,
	MemorySource,
	readPNGFile,
	unfilterPNG,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createNodeThreadHost } from '@src/server'
import { inflateRawSync, inflateSync } from 'node:zlib'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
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

describe('pure-TypeScript deflate and PNG encoding against node:zlib', () => {
	it('interoperates with node:zlib inflateRawSync across empty, repetitive, multi-chunk, mixed, and high-entropy inputs', () => {
		const random = seededRandom(0x9e3779b9)
		const noise = Uint8Array.from({ length: DEFLATE_BLOCK + 2048 }, () =>
			Math.floor(random() * 256),
		)
		const randomTail = seededRandom(0x13579bdf)
		const mixed = joinBytes([
			Uint8Array.from({ length: DEFLATE_BLOCK }, (_, index) => (index % 23) & 0xff),
			Uint8Array.from({ length: 4096 }, () => Math.floor(randomTail() * 256)),
		])
		const samples: readonly Uint8Array[] = [
			new Uint8Array(0),
			Uint8Array.of(42),
			new Uint8Array(8192).fill(0x5a),
			Uint8Array.from(
				{ length: DEFLATE_BLOCK * 2 + 1500 },
				(_, index) => ((index % 113) + Math.floor(index / 512)) & 0xff,
			),
			noise,
			mixed,
		]
		for (const plain of samples) {
			const inflated = inflateRawSync(deflateRaw(plain))
			expect(
				new Uint8Array(inflated.buffer, inflated.byteOffset, inflated.byteLength),
			).toStrictEqual(plain)
		}
	})

	it('interoperates with node:zlib inflateSync including RFC 1950 header, Adler-32 trailer, and PNG IDAT scanlines', () => {
		const plain = Uint8Array.from(
			{ length: DEFLATE_BLOCK + 4096 },
			(_, index) => ((index * 7) ^ (index >>> 5)) & 0xff,
		)
		const inflated = inflateSync(deflate(plain))
		expect(new Uint8Array(inflated.buffer, inflated.byteOffset, inflated.byteLength)).toStrictEqual(
			plain,
		)
		expect(inflateSync(deflate(new Uint8Array(0)))).toHaveLength(0)

		const width = 128
		const height = 96
		const random = seededRandom(0x2468ace1)
		const samples = Uint8Array.from({ length: width * height * 3 }, (_, index) => {
			const pixel = Math.floor(index / 3)
			const channel = index % 3
			const x = pixel % width
			const y = Math.floor(pixel / width)
			const jitter = Math.floor(random() * 16)
			return (
				(channel === 0 ? x * 2 + jitter : channel === 1 ? y * 2 + jitter : (x + y) ^ jitter) & 0xff
			)
		})
		const parsed = readPNGFile(encodePNG({ width, height, samples }))
		const idat = inflateSync(parsed.data)
		const filtered = new Uint8Array(idat.buffer, idat.byteOffset, idat.byteLength)
		expect(unfilterPNG(filtered, 0, height, width * 3, 3)).toStrictEqual(samples)
	})
})

describe('end-to-end diffusion image generation and PNG verification in Node', () => {
	it('generates matching 8-bit RGB rasters from HF DiffuserSource and GGUF and round-trips through encodePNG, decodePNG, and node:zlib', async () => {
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
				const png = encodePNG(result.raster)
				const decoded = decodePNG(png)
				expect(decoded.width).toBe(32)
				expect(decoded.height).toBe(32)
				expect(Array.from(decoded.samples)).toStrictEqual(Array.from(result.raster.samples))
				const parsed = readPNGFile(png)
				const inflated = inflateSync(parsed.data)
				const filtered = new Uint8Array(inflated.buffer, inflated.byteOffset, inflated.byteLength)
				expect(unfilterPNG(filtered, 0, 32, 32 * 3, 3)).toStrictEqual(result.raster.samples)
			}
		} finally {
			await Promise.all([sd1HF.destroy(), sd1GGUF.destroy(), sdxsHF.destroy(), sdxsGGUF.destroy()])
		}
	})
})
