import type { AgentChunk } from '@orkestrel/agent'
import {
	compileKernel,
	computeActivationOffset,
	createBackbone,
	createLearnProvider,
	createQwen35Format,
	createSerialExecutor,
	createThreadExecutor,
	finishSHA256,
	HTTPSource,
	SHA256_START,
	updateSHA256,
	UTF8_ENCODER,
	MemorySource,
	readGGUF,
	readGGUFHeader,
	readGGUFTensor,
	decodeJPEG,
	decodePNG,
	digestBytes,
	inflate,
	inflateRaw,
	isLearnError,
	prepareImage,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { createAgent } from '@orkestrel/agent'
import { describe, expect, it } from 'vitest'
import {
	collectDrafterGeneration,
	computeDrafterGenerations,
	createScriptedDrafter,
	DRAFTER_GENERATIONS,
	DRAFTER_PROMPT,
	createRecordingBackbone,
	createScriptedBackbone,
	QWEN35_PARSES,
	QWEN35_REFUND_REPLY,
	QWEN35_RENDERS,
	QWEN35_ROUND_LIMIT,
	buildHandGGUF,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	buildTinyHybridChatBase,
	createRecordingExecutor,
	HYBRID_CHAT_LIMIT,
	HYBRID_CHAT_PROMPT,
	HYBRID_CHAT_REPLY,
	HYBRID_CHAT_SAMPLINGS,
	HYBRID_OPTION_TEMPLATE,
	PROVIDER_MESSAGES,
	TINY_HYBRID_ARCHITECTURE,
	computeGenerationParity,
	computeHybridLogits,
	computeHybridMemory,
	computeHybridParity,
	computeParity,
	createRangeFetch,
	HYBRID_DIGEST,
	HYBRID_MEMORY_DIGEST,
	HYBRID_SEQUENCES,
	predictCold,
	TINY_HYBRID_LIMIT,
	flipTensorBit,
	GENERATION_DIGEST,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	HAND_FILE,
	PARITY_DIGEST,
	PARITY_STATES,
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	BLOCK_MATRICES,
	buildCompressedBase,
	COMPRESSED_DIGESTS,
	COMPRESSED_FIXTURES,
	computeCompressedDigest,
	createBlockContext,
	matchesBits,
	readRegion,
	drawIntegers,
	SHA256_VECTORS,
	buildRotaryHybridBase,
	computeRoundDigest,
	ROUND_DIGEST,
	IMAGE_DIGEST,
	IMAGE_PROJECTOR,
	readPNGFixture,
	JPEG_REFUSALS,
	createImageChat,
	createJPEGChat,
	IMAGE_CHAT_REPLY,
	JPEG_CHAT_REPLY,
} from '../../setup.js'
import { decodeBase64, encodeHex } from '@orkestrel/codec'
import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import manifest from '../../fixtures/png/manifest.json' with { type: 'json' }
import jpegManifest from '../../fixtures/jpeg/manifest.json' with { type: 'json' }
import { seededRandom } from '@orkestrel/contract'

// The block multiplies across Web Workers: each format's planted matrix, multiplied through
// KERNEL_PROGRAM on four workers in this cross-origin isolated page, writes the bits the serial
// executor writes in the same page.
describe('the block multiplies through ThreadExecutor on Web Workers, in Chromium', () => {
	for (const [format] of BLOCK_MATRICES) {
		it(`multiplies ${format} blocks on four workers to the serial bits, at 5 tokens`, async () => {
			const shared = createBlockContext(format, 5, { shared: true })
			const single = createBlockContext(format, 5)
			const threaded = createThreadExecutor(new WebThreadHost({ size: 4 }))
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
			const length = 5 * shared.command.rows
			expect(
				matchesBits(
					readRegion(shared.context.memory, output, length),
					readRegion(single.context.memory, output, length),
				),
			).toBe(true)
		})
	}
})

// K6, the Chromium half: each compressed fixture, built in this page, reads the digest Node's
// serial executor reads, on the page's serial executor and through KERNEL_PROGRAM on three Web
// Workers.
describe('the strict forward over compressed fixtures, in Chromium', () => {
	for (const [name, plan] of COMPRESSED_FIXTURES) {
		it(`reads the committed digest of the ${name} fixture serially and on three Web Workers`, async () => {
			const { compressed } = buildCompressedBase(plan)
			expect(await computeCompressedDigest(compressed)).toBe(COMPRESSED_DIGESTS[name])
			const threaded = await computeCompressedDigest(
				compressed,
				createThreadExecutor(new WebThreadHost({ size: 3 })),
			)
			expect(threaded).toBe(COMPRESSED_DIGESTS[name])
		})
	}
})

const BASE = buildTinyBase()
const CHAT = buildTinyChatBase()
const HYBRID = buildTinyHybridBase()
const HYBRID_CHAT = buildTinyHybridChatBase()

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

// The hybrid forward in Chromium: the strict digest and memory digest
// `tests/src/core/integration.test.ts` reads in Node, on the serial executor and beside three Web
// Workers, and the promoted reference's bits on the serial executor's TypeScript kernels.
describe('the strict hybrid forward, in Chromium', () => {
	it('reads the committed hybrid digest and hybrid memory digest on the serial executor and running KERNEL_PROGRAM on three Web Workers', async () => {
		expect(await computeHybridParity(HYBRID)).toBe(HYBRID_DIGEST)
		expect(await computeHybridMemory(HYBRID)).toBe(HYBRID_MEMORY_DIGEST)
		expect(
			await computeHybridParity(HYBRID, createThreadExecutor(new WebThreadHost({ size: 3 }))),
		).toBe(HYBRID_DIGEST)
		expect(
			await computeHybridMemory(HYBRID, createThreadExecutor(new WebThreadHost({ size: 3 }))),
		).toBe(HYBRID_MEMORY_DIGEST)
	})

	it("predicts the promoted reference forward's bits on the serial executor's TypeScript kernels", async () => {
		for (const tokens of HYBRID_SEQUENCES) {
			expect(
				matchesBits(
					await predictCold(HYBRID, tokens, TINY_HYBRID_LIMIT),
					computeHybridLogits(HYBRID, tokens, true),
				),
			).toBe(true)
		}
	})
})

// The provider on the tiny hybrid chat base in Chromium: `createAgent` with its default options
// answers one user turn under the template option, and a greedy reply reads the committed
// `HYBRID_CHAT_REPLY` that `tests/src/core/providers/LearnProvider.test.ts` reads in Node.
describe('createAgent with a learn provider on the tiny hybrid chat base, in Chromium', () => {
	for (const [name, options] of HYBRID_CHAT_SAMPLINGS) {
		it(`answers one user turn under the template option, ${name}, its deltas joining to its content and its usage equal to the counts`, async () => {
			const recording = createRecordingExecutor(createSerialExecutor())
			const backbone = await createBackbone(new MemorySource(HYBRID_CHAT), {
				executor: recording.executor,
				strict: true,
				limit: HYBRID_CHAT_LIMIT,
			})
			try {
				const provider = createLearnProvider({
					backbone,
					template: HYBRID_OPTION_TEMPLATE,
					...options,
				})
				const run = createAgent(provider).stream({ prompt: { content: 'hi' } })
				const deltas: string[] = []
				for await (const chunk of run.events) {
					if (chunk.category === 'token') deltas.push(chunk.content)
				}
				const result = await run.result
				const prompt = backbone.tokenizer.encode(HYBRID_CHAT_PROMPT).length
				const forwards = recording.multiplies.count / (4 * TINY_HYBRID_ARCHITECTURE.layers + 1)
				expect(recording.multiplies.calls[0]?.[0].count).toBe(prompt)
				expect(forwards).toBeGreaterThan(0)
				expect(deltas.join('')).toBe(result.content)
				expect(result.partial).toBe(false)
				expect(result.usage).toStrictEqual({
					prompt,
					completion: forwards,
					total: prompt + forwards,
				})
			} finally {
				await backbone.destroy()
			}
		})
	}

	it('writes the committed greedy reply that Node writes', async () => {
		const backbone = await createBackbone(new MemorySource(HYBRID_CHAT), {
			executor: createSerialExecutor(),
			strict: true,
			limit: HYBRID_CHAT_LIMIT,
		})
		try {
			const provider = createLearnProvider({
				backbone,
				template: HYBRID_OPTION_TEMPLATE,
				sampler: { temperature: 0 },
				limit: 8,
			})
			expect(
				await provider.generate(PROVIDER_MESSAGES, new AbortController().signal),
			).toStrictEqual(HYBRID_CHAT_REPLY)
		} finally {
			await backbone.destroy()
		}
	})
})

describe('Qwen35Format, in Chromium', () => {
	it.each(QWEN35_RENDERS)('writes $name byte for byte, as Node writes it', (fixture) => {
		expect(
			createQwen35Format().render(fixture.messages, {
				...(fixture.tools === undefined ? {} : { tools: fixture.tools }),
				...(fixture.think === undefined ? {} : { think: fixture.think }),
			}),
		).toBe(fixture.expected)
	})

	it.each(QWEN35_PARSES)('parses $name, as Node parses it', (fixture) => {
		const parser = createQwen35Format().parse([], {
			think: fixture.think,
			...(fixture.tools === undefined ? {} : { tools: fixture.tools }),
		})
		for (const step of fixture.steps) parser.read(step.text)
		parser.stop()
		expect(parser.result.content).toBe(fixture.steps.map((step) => step.content).join(''))
		expect(parser.result.thinking).toBe(fixture.steps.map((step) => step.thinking).join(''))
		expect(parser.result.calls.map((call) => [call.name, call.arguments])).toStrictEqual(
			fixture.steps.flatMap((step) => step.calls),
		)
	})

	it('runs one tool round trip through createAgent with default options on the tiny hybrid chat base', async () => {
		const inner = await createBackbone(new MemorySource(HYBRID_CHAT), {
			executor: createSerialExecutor(),
			strict: true,
			limit: QWEN35_ROUND_LIMIT,
		})
		try {
			const recording = createRecordingBackbone(inner)
			const provider = createLearnProvider({
				backbone: createScriptedBackbone(recording.backbone, QWEN35_REFUND_REPLY),
				format: createQwen35Format(),
				sampler: { temperature: 0 },
				limit: 8,
			})
			const executions = createRecorder<readonly [Readonly<Record<string, unknown>>]>()
			const agent = createAgent(provider)
			agent.context.tools.add({
				name: 'refund',
				description: 'Refunds an order',
				parameters: {
					type: 'object',
					properties: { order: { type: 'integer' } },
					required: ['order'],
				},
				execute: (args) => {
					executions.handler(args)
					return 'refund 7 sent'
				},
			})
			const run = agent.stream({ prompt: { content: 'Refund order 7.' } })
			const chunks: AgentChunk[] = []
			for await (const chunk of run.events) chunks.push(chunk)
			const result = await run.result
			const [tool] = chunks.flatMap((chunk) => (chunk.category === 'tool' ? [chunk] : []))
			const answer = tool?.result.success === false ? tool.result.error : undefined
			const [second] = recording.generations.calls
			expect(tool?.call).toMatchObject({ name: 'refund', arguments: { order: 7 } })
			expect(executions.calls).toStrictEqual([])
			expect(inner.tokenizer.decode(second?.[0] ?? [])).toContain(
				`<tool_call>\n<function=refund>\n<parameter=order>\n7\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n${answer ?? ''}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n`,
			)
			expect(result.partial).toBe(false)
		} finally {
			await inner.destroy()
		}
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
// The PNG decoder's committed results, read in Chromium as `tests/src/core/helpers.test.ts` reads
// them in Node: the streams node:zlib wrote, every fixture's samples and refusals, and one prepared
// image's digest.
describe('inflate, in Chromium', () => {
	it.each(manifest.streams)(
		'inflates the $name stream to its plain bytes',
		({ packed, plain, raw }) => {
			const bytes = requireValue(decodeBase64(packed))
			expect(raw ? inflateRaw(bytes) : inflate(bytes)).toStrictEqual(
				requireValue(decodeBase64(plain)),
			)
		},
	)
})

describe('decodePNG, in Chromium', () => {
	const files = import.meta.glob<string>('../../fixtures/png/*.png', {
		query: '?inline',
		import: 'default',
		eager: true,
	})

	it.each(manifest.images)(
		'decodes $file to the samples it was written from',
		({ file, width, height, samples }) => {
			const raster = decodePNG(readPNGFixture(requireValue(files[`../../fixtures/png/${file}`])))
			expect([raster.width, raster.height]).toStrictEqual([width, height])
			expect(raster.samples).toStrictEqual(requireValue(decodeBase64(samples)))
		},
	)

	it.each(manifest.refusals)('refuses %s with the FORMAT code', (file) => {
		const error = captureError(() =>
			decodePNG(readPNGFixture(requireValue(files[`../../fixtures/png/${file}`]))),
		)
		expect(isLearnError(error) ? error.code : error).toBe('FORMAT')
	})
})

describe('decodeJPEG, in Chromium', () => {
	const files = import.meta.glob<string>('../../fixtures/jpeg/*.jpg', {
		query: '?inline',
		import: 'default',
		eager: true,
	})

	it.each(jpegManifest.files)(
		'decodes $file to the samples whose digest Node reads',
		async ({ file, frame, decoded }) => {
			const raster = decodeJPEG(readPNGFixture(requireValue(files[`../../fixtures/jpeg/${file}`])))
			expect([
				raster.width,
				raster.height,
				await digestBytes(new Uint8Array(raster.samples)),
			]).toStrictEqual([frame.width, frame.height, decoded])
		},
	)

	it.each(jpegManifest.variants)(
		'decodes $file with byte $offset set to $value to the samples whose digest Node reads',
		async ({ file, offset, value, decoded }) => {
			const bytes = readPNGFixture(requireValue(files[`../../fixtures/jpeg/${file}`]))
			const changed = Uint8Array.from(bytes, (byte, index) => (index === offset ? value : byte))
			expect(await digestBytes(new Uint8Array(decodeJPEG(changed).samples))).toBe(decoded)
		},
	)

	it('decodes progressive.jpg to the samples of its baseline twin', () => {
		const baseline = decodeJPEG(
			readPNGFixture(requireValue(files['../../fixtures/jpeg/baseline.jpg'])),
		)
		const progressive = decodeJPEG(
			readPNGFixture(requireValue(files['../../fixtures/jpeg/progressive.jpg'])),
		)
		expect(progressive.samples).toStrictEqual(baseline.samples)
	})

	it.each(JPEG_REFUSALS)('refuses %s with the FORMAT code', (file) => {
		const error = captureError(() =>
			decodeJPEG(readPNGFixture(requireValue(files[`../../fixtures/jpeg/${file}`]))),
		)
		expect(isLearnError(error) ? error.code : error).toBe('FORMAT')
	})
})

describe('prepareImage, in Chromium', () => {
	it('prepares the rgb8 fixture to the values whose digest Node reads', async () => {
		const files = import.meta.glob<string>('../../fixtures/png/rgb8.png', {
			query: '?inline',
			import: 'default',
			eager: true,
		})
		const image = prepareImage(
			decodePNG(readPNGFixture(requireValue(files['../../fixtures/png/rgb8.png']))),
			IMAGE_PROJECTOR,
		)
		expect(image.grid).toStrictEqual({ width: 128, height: 96, columns: 4, rows: 3 })
		expect(await digestBytes(new Uint8Array(Float32Array.from(image.values).buffer))).toBe(
			IMAGE_DIGEST,
		)
	})
})

describe('LearnProvider, in Chromium', () => {
	it('answers a user turn with two images through createAgent with the committed reply Node writes', async () => {
		const files = import.meta.glob<string>('../../fixtures/png/{rgb8,palette8}.png', {
			query: '?inline',
			import: 'default',
			eager: true,
		})
		const { backbone, encoder } = await createImageChat()
		try {
			const provider = createLearnProvider({
				backbone,
				encoder,
				format: createQwen35Format(),
				sampler: { temperature: 0 },
				limit: 8,
			})
			const images = ['rgb8', 'palette8'].map((name) => {
				const url = requireValue(files[`../../fixtures/png/${name}.png`])
				return url.slice(url.indexOf(',') + 1)
			})
			const result = await createAgent(provider).stream({
				prompt: { content: 'Compare them.', images },
			}).result
			expect(result).toMatchObject(IMAGE_CHAT_REPLY)
		} finally {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		}
	})

	it('answers a user turn with a JPEG image through createAgent with the committed reply Node writes', async () => {
		const files = import.meta.glob<string>('../../fixtures/jpeg/restart.jpg', {
			query: '?inline',
			import: 'default',
			eager: true,
		})
		const { backbone, encoder } = await createJPEGChat()
		try {
			const provider = createLearnProvider({
				backbone,
				encoder,
				format: createQwen35Format(),
				sampler: { temperature: 0 },
				limit: 8,
			})
			const url = requireValue(files['../../fixtures/jpeg/restart.jpg'])
			const result = await createAgent(provider).stream({
				prompt: { content: 'What is this?', images: [url.slice(url.indexOf(',') + 1)] },
			}).result
			expect(result).toMatchObject(JPEG_CHAT_REPLY)
		} finally {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		}
	})
})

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

	it('reads a long range one range request per piece, in order, into one array', async () => {
		const bytes = Uint8Array.from({ length: 64 }, (_, index) => index)
		const fixture = createRangeFetch(bytes)
		const source = new HTTPSource(url, { size: bytes.length, fetch: fixture.fetch, piece: 3 })
		expect(Array.from(await source.read(10, 8))).toStrictEqual([10, 11, 12, 13, 14, 15, 16, 17])
		expect(fixture.recorder.calls.map(([range]) => range)).toStrictEqual([
			'bytes=10-12',
			'bytes=13-15',
			'bytes=16-17',
		])
	})
})

// The host-free SHA-256's Chromium reading: the cases `tests/src/core/helpers.test.ts` runs on Node,
// against the page's own `crypto.subtle`.
describe('updateSHA256, in Chromium', () => {
	it('gives the digest of each standard example through finishSHA256', () => {
		expect(
			SHA256_VECTORS.map(([text, repeat]) =>
				finishSHA256(updateSHA256(SHA256_START, UTF8_ENCODER.encode(text.repeat(repeat)))),
			),
		).toStrictEqual(SHA256_VECTORS.map(([, , digest]) => digest))
	})

	it('gives the crypto.subtle digest of seeded bytes at every length from 0 to 256 bytes', async () => {
		const random = seededRandom(7)
		const inputs = Array.from({ length: 257 }, (_, length) =>
			Uint8Array.from(drawIntegers(random, length, 0, 255)),
		)
		const expected = await Promise.all(
			inputs.map(async (bytes) =>
				encodeHex(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))),
			),
		)
		expect(inputs.map((bytes) => finishSHA256(updateSHA256(SHA256_START, bytes)))).toStrictEqual(
			expected,
		)
	})

	it('returns the one-call state for an input split at every offset', () => {
		const bytes = Uint8Array.from(drawIntegers(seededRandom(11), 200, 0, 255))
		const whole = updateSHA256(SHA256_START, bytes)
		expect(
			Array.from({ length: 201 }, (_, at) =>
				updateSHA256(updateSHA256(SHA256_START, bytes.subarray(0, at)), bytes.subarray(at)),
			),
		).toStrictEqual(Array.from({ length: 201 }, () => whole))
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

// A round over an image and its rollback reads the digest `tests/src/core/integration.test.ts` reads
// in Node.
describe('Drafter, in Chromium', () => {
	it('reads the committed drafter generations on the serial executor and running KERNEL_PROGRAM on three Web Workers', async () => {
		expect(await computeDrafterGenerations()).toStrictEqual(DRAFTER_GENERATIONS)
		expect(
			await computeDrafterGenerations(() => createThreadExecutor(new WebThreadHost({ size: 3 }))),
		).toStrictEqual(DRAFTER_GENERATIONS)
	})

	it('keeps every proposal of a drafter that proposes the continuation and yields the same tokens', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		try {
			const [[tokens = []] = []] = DRAFTER_GENERATIONS
			const { drafter } = createScriptedDrafter(backbone.digest, 4, [...DRAFTER_PROMPT, ...tokens])
			const [drafted, result] = await collectDrafterGeneration(
				backbone.generate(DRAFTER_PROMPT, { drafter }),
			)
			expect(drafted).toStrictEqual(tokens)
			expect(result.drafter?.accepted).toBe(result.drafter?.generated)
			expect(result.drafter?.generated).toBeGreaterThan(0)
		} finally {
			await backbone.destroy()
		}
	})
})

describe('verify()', () => {
	it('reads the committed round digest on the serial executor and running KERNEL_PROGRAM on three Web Workers', async () => {
		expect(await computeRoundDigest(buildRotaryHybridBase())).toBe(ROUND_DIGEST)
		expect(
			await computeRoundDigest(
				buildRotaryHybridBase(),
				createThreadExecutor(new WebThreadHost({ size: 3 })),
			),
		).toBe(ROUND_DIGEST)
	})
})
