import {
	compileKernel,
	computeActivationOffset,
	createBackbone,
	createLearnProvider,
	createSerialExecutor,
	createThreadExecutor,
	HTTPSource,
	MemorySource,
	QWEN35_CHAT_TEMPLATE,
	readGGUF,
	readGGUFHeader,
	readGGUFTensor,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { createAgent } from '@orkestrel/agent'
import { describe, expect, it } from 'vitest'
import {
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
} from '../../setup.js'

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
					template: QWEN35_CHAT_TEMPLATE,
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
				template: QWEN35_CHAT_TEMPLATE,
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
