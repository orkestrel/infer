import type { AgentChunk } from '@orkestrel/agent'
import type { BackboneInterface } from '@src/core'
import { createAgent } from '@orkestrel/agent'
import { requireValue } from '@orkestrel/test'
import {
	absorbSHA256,
	computeTopK,
	createBackbone,
	createDrafter,
	createInferProvider,
	createQwen35Format,
	createSerialExecutor,
	createThreadExecutor,
	finishSHA256,
	readGGUFHeader,
	readNamedTensor,
	SHA256_LIMIT,
	SHA256_PIECE,
	SHA256_START,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	collectGeneration,
	computeLogits,
	matchesBits,
	rankToken,
	recoverLastState,
	SERVICE_QUESTION,
	SPEED_TEXT,
	UNCLEAN_TEXT,
} from '../../setup.js'
import {
	callHarnessPage,
	HARNESS_WORKERS,
	openHarnessPage,
	parsePageGeneration,
	serveModelFile,
} from '../../setupModels.js'
import {
	QWEN35_DIGEST,
	QWEN35_DRAFT_DIGEST,
	QWEN35_ROOT,
	SMOLLM2_Q4KM_PIN,
	SMOLLM2_Q8_PIN,
} from '../../setupServer.js'

const P3_PROMPT = 'The capital of France is'
const SMOLLM2_PROMPT_TOKENS: readonly number[] = Object.freeze([504, 3575, 282, 4649, 314])
const SMOLLM2_Q8_GOLDEN: readonly number[] = Object.freeze([
	7042, 30, 7042, 314, 260, 3995, 2240, 281, 4649, 284, 260, 3575, 282, 260, 3432, 6151,
])
const SMOLLM2_Q4KM_GOLDEN: readonly number[] = Object.freeze([
	7042, 30, 7042, 314, 260, 3995, 2240, 281, 4649, 284, 260, 1796, 768, 35488, 2240, 281,
])
const QWEN35_PROMPT_TOKENS: readonly number[] = Object.freeze([760, 6511, 314, 9338, 369])
const QWEN35_GOLDEN: readonly number[] = Object.freeze([
	11751, 13, 198, 760, 6511, 314, 9338, 369, 11751, 13, 198, 760, 6511, 314, 9338, 369,
])
const QWEN35_TOKENIZER_GOLDENS: ReadonlyArray<{
	readonly text: string
	readonly ids: readonly number[]
}> = Object.freeze([
	{ text: 'Hello, world!', ids: [9419, 11, 1814, 0] },
	{ text: 'The capital of France is Paris.', ids: [760, 6511, 314, 9338, 369, 11751, 13] },
	{
		text: 'function add(a: number, b: number) { return a + b; }',
		ids: [1628, 884, 2784, 25, 1324, 11, 292, 25, 1324, 8, 313, 460, 264, 478, 292, 26, 333],
	},
	{
		text: 'Prices: $1,234.56 (EUR 99.9%) — done?!',
		ids: [
			60605, 25, 393, 16, 11, 17, 18, 19, 13, 20, 21, 318, 52897, 220, 24, 24, 13, 24, 11007, 1892,
			2725, 25153,
		],
	},
	{ text: '日本語テスト中文한국어', ids: [247359, 181801, 99986, 174675, 30061] },
	{
		text: '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n',
		ids: [248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198],
	},
	{
		text: '{"verdict":"met","score":0.95}',
		ids: [4754, 415, 8217, 3147, 3923, 2129, 11985, 763, 15, 13, 24, 20, 92],
	},
])

describe('SmolLM2-135M-Instruct q8_0 smoke proofs', () => {
	const modelPath = join(SMOLLM2_Q8_PIN.root, 'model.gguf')
	const expectedDigest = requireValue(SMOLLM2_Q8_PIN.digests.get('model.gguf'))
	const held: { backbone?: BackboneInterface; bytes?: Uint8Array<ArrayBuffer> } = {}

	beforeAll(async () => {
		const source = await createFileSource(modelPath)
		held.bytes = await source.read(0, source.size)
		held.backbone = await createBackbone(source, {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: true,
			limit: 128,
		})
	}, 120_000)

	afterAll(() => held.backbone?.destroy())

	it('matches the pinned digest and strict 16-token golden (P3)', async () => {
		const backbone = requireValue(held.backbone, 'the q8_0 backbone')
		expect([backbone.digest, backbone.strict]).toStrictEqual([expectedDigest, true])
		const prompt = Array.from(backbone.tokenizer.encode(P3_PROMPT))
		expect(prompt).toStrictEqual(SMOLLM2_PROMPT_TOKENS)
		const history = [...prompt]
		const generated: number[] = []
		for (let step = 0; step < SMOLLM2_Q8_GOLDEN.length; step += 1) {
			const logits = await backbone.predict(history)
			const pick = requireValue(computeTopK(logits, 1)[0], 'top greedy token')
			generated.push(pick)
			history.push(pick)
		}
		expect(generated).toStrictEqual(SMOLLM2_Q8_GOLDEN)
		expect(backbone.tokenizer.decode(generated)).toBe(
			' Paris. Paris is the largest city in France and the capital of the French department',
		)
	})

	it('ranks " Paris" in the top 5 after France and below " Berlin" after Germany', async () => {
		const backbone = requireValue(held.backbone, 'the q8_0 backbone')
		const bytes = requireValue(held.bytes, 'the q8_0 bytes')
		const embedding = readNamedTensor(
			bytes,
			readGGUFHeader(bytes),
			'token_embd.weight',
			[576, 49_152],
		)
		const paris = backbone.tokenizer.encode(' Paris')
		const berlin = backbone.tokenizer.encode(' Berlin')
		expect([paris.length, berlin.length]).toStrictEqual([1, 1])
		const franceTokens = backbone.tokenizer.encode(P3_PROMPT)
		const franceLogits = computeLogits(
			embedding,
			recoverLastState(
				await backbone.embed(franceTokens, 30),
				await backbone.embed(franceTokens.slice(0, -1), 30),
				franceTokens.length,
			),
		)
		const germanyTokens = backbone.tokenizer.encode('The capital of Germany is')
		const germanyLogits = computeLogits(
			embedding,
			recoverLastState(
				await backbone.embed(germanyTokens, 30),
				await backbone.embed(germanyTokens.slice(0, -1), 30),
				germanyTokens.length,
			),
		)
		const parisFrance = rankToken(franceLogits, paris[0] ?? -1)
		const berlinFrance = rankToken(franceLogits, berlin[0] ?? -1)
		const parisGermany = rankToken(germanyLogits, paris[0] ?? -1)
		const berlinGermany = rankToken(germanyLogits, berlin[0] ?? -1)
		expect(parisFrance).toBeLessThan(5)
		expect(parisFrance).toBeLessThan(berlinFrance)
		expect(berlinGermany).toBeLessThan(parisGermany)
	})

	it('matches a fresh backbone bit for bit on strict KV-prefix extension and divergence', async () => {
		const backbone = requireValue(held.backbone, 'the q8_0 backbone')
		const tokens = backbone.tokenizer.encode(SPEED_TEXT)
		await backbone.predict(tokens.slice(0, 24))
		for (const length of [40, 41]) {
			const fresh = await createBackbone(await createFileSource(modelPath), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 128,
			})
			onTestFinished(() => fresh.destroy())
			const sequence = tokens.slice(0, length)
			expect(matchesBits(await backbone.predict(sequence), await fresh.predict(sequence))).toBe(
				true,
			)
		}
		const cached = await backbone.predict(tokens.slice(0, 40))
		const diverged = [
			...tokens.slice(0, 12),
			...backbone.tokenizer.encode(' and nothing else came of it.'),
		]
		expect(diverged[12]).not.toBe(tokens[12])
		const fresh = await createBackbone(await createFileSource(modelPath), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 128,
		})
		onTestFinished(() => fresh.destroy())
		const logits = await backbone.predict(diverged)
		expect(matchesBits(logits, await fresh.predict(diverged))).toBe(true)
		expect(matchesBits(logits, cached)).toBe(false)
	})

	it('streams through createAgent and caps output cleanly at limit 4', async () => {
		const backbone = requireValue(held.backbone, 'the q8_0 backbone')
		const provider = createInferProvider({ backbone, sampler: { temperature: 0 } })
		const stream = createAgent(provider).stream({ prompt: { content: SERVICE_QUESTION } })
		const chunks: AgentChunk[] = []
		for await (const chunk of stream.events) chunks.push(chunk)
		const result = await stream.result
		const deltas = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
		expect(deltas.length).toBeGreaterThan(0)
		expect(deltas.join('')).toBe(result.content)
		expect(result.content).not.toMatch(UNCLEAN_TEXT)
		expect(result.partial).toBe(false)
		const streamUsage = requireValue(result.usage, 'streamed usage')
		expect(streamUsage.total).toBe(streamUsage.prompt + streamUsage.completion)

		const capped = await createInferProvider({ backbone, limit: 4 }).generate(
			[{ id: 'q', role: 'user', content: SERVICE_QUESTION }],
			new AbortController().signal,
		)
		expect(capped.content).not.toMatch(UNCLEAN_TEXT)
		const cappedUsage = requireValue(capped.usage, 'capped usage')
		expect(cappedUsage.completion).toBeLessThanOrEqual(4)
		expect(cappedUsage.total).toBe(cappedUsage.prompt + cappedUsage.completion)
	})
})

describe('SmolLM2-135M-Instruct q4_K_M smoke proofs', () => {
	const modelPath = join(SMOLLM2_Q4KM_PIN.root, 'model.gguf')
	const expectedDigest = requireValue(SMOLLM2_Q4KM_PIN.digests.get('model.gguf'))
	const held: { backbone?: BackboneInterface } = {}

	beforeAll(async () => {
		held.backbone = await createBackbone(await createFileSource(modelPath), {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: true,
			limit: 128,
		})
	}, 120_000)

	afterAll(() => held.backbone?.destroy())

	it('matches the strict 16-token golden (P3) covering Q4_K, Q5_0, Q6_K, and Q8_0 tensors', async () => {
		const backbone = requireValue(held.backbone, 'the q4_K_M backbone')
		expect([backbone.digest, backbone.strict]).toStrictEqual([expectedDigest, true])
		const prompt = Array.from(backbone.tokenizer.encode(P3_PROMPT))
		expect(prompt).toStrictEqual(SMOLLM2_PROMPT_TOKENS)
		const history = [...prompt]
		const generated: number[] = []
		for (let step = 0; step < SMOLLM2_Q4KM_GOLDEN.length; step += 1) {
			const logits = await backbone.predict(history)
			const pick = requireValue(computeTopK(logits, 1)[0], 'top greedy token')
			generated.push(pick)
			history.push(pick)
		}
		expect(generated).toStrictEqual(SMOLLM2_Q4KM_GOLDEN)
		expect(backbone.tokenizer.decode(generated)).toBe(
			' Paris. Paris is the largest city in France and the second most populous city in',
		)
	})

	it('streams a clean reply through createAgent (P4)', async () => {
		const backbone = requireValue(held.backbone, 'the q4_K_M backbone')
		const stream = createAgent(
			createInferProvider({ backbone, sampler: { temperature: 0 } }),
		).stream({ prompt: { content: SERVICE_QUESTION } })
		const chunks: AgentChunk[] = []
		for await (const chunk of stream.events) chunks.push(chunk)
		const result = await stream.result
		const deltas = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
		expect(deltas.length).toBeGreaterThan(0)
		expect(deltas.join('')).toBe(result.content)
		expect(result.content).not.toMatch(UNCLEAN_TEXT)
		expect(result.partial).toBe(false)
	})

	it('matches the CPU strict 16-token golden on Chromium WebGPU (readPageGeneration)', async () => {
		const source = await createFileSource(modelPath)
		const served = await serveModelFile(source)
		const host = await openHarnessPage({ switched: true, timeout: 120_000 })
		try {
			const reply = requireValue(
				parsePageGeneration(
					await callHarnessPage(
						host,
						'readPageGeneration',
						{
							url: served.url,
							limit: 64,
							prompt: SMOLLM2_PROMPT_TOKENS,
							tokens: SMOLLM2_Q4KM_GOLDEN.length,
							workers: 1,
							graphics: true,
							strict: true,
						},
						120_000,
					),
				),
				'the WebGPU q4_K_M generation reply',
			)
			expect(reply.adapter?.fallback).toBe(false)
			expect(reply.tokens).toStrictEqual(SMOLLM2_Q4KM_GOLDEN)
		} finally {
			await host.destroy()
			await served.destroy()
		}
	})
})

describe('Qwen3.5-0.8B q8_0 smoke proofs', () => {
	const modelPath = join(QWEN35_ROOT, 'model.gguf')
	const draftPath = join(QWEN35_ROOT, 'draft.gguf')
	const held: { backbone?: BackboneInterface } = {}

	beforeAll(async () => {
		held.backbone = await createBackbone(await createFileSource(modelPath), {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: true,
			limit: 128,
		})
	}, 120_000)

	afterAll(() => held.backbone?.destroy())

	it('matches all 7 248K tokenizer golden IDs and exact round-trips (P2)', () => {
		const { tokenizer } = requireValue(held.backbone, 'the qwen35 backbone')
		for (const entry of QWEN35_TOKENIZER_GOLDENS) {
			const ids = Array.from(tokenizer.encode(entry.text, { special: true }))
			expect(ids).toStrictEqual(entry.ids)
			expect(tokenizer.decode(ids)).toBe(entry.text)
		}
	})

	it('matches the strict 16-token golden (P3)', async () => {
		const backbone = requireValue(held.backbone, 'the qwen35 backbone')
		expect([backbone.digest, backbone.strict]).toStrictEqual([QWEN35_DIGEST, true])
		const prompt = Array.from(backbone.tokenizer.encode(P3_PROMPT))
		expect(prompt).toStrictEqual(QWEN35_PROMPT_TOKENS)
		const history = [...prompt]
		const generated: number[] = []
		for (let step = 0; step < QWEN35_GOLDEN.length; step += 1) {
			const logits = await backbone.predict(history)
			const pick = requireValue(computeTopK(logits, 1)[0], 'top greedy token')
			generated.push(pick)
			history.push(pick)
		}
		expect(generated).toStrictEqual(QWEN35_GOLDEN)
		expect(backbone.tokenizer.decode(generated)).toBe(
			' Paris.\nThe capital of France is Paris.\nThe capital of France is',
		)
	})

	it('answers one greedy user turn through createAgent with createQwen35Format and thinking off', async () => {
		const backbone = requireValue(held.backbone, 'the qwen35 backbone')
		const provider = createInferProvider({
			backbone,
			format: createQwen35Format(),
			sampler: { temperature: 0 },
			think: false,
			limit: 64,
		})
		const stream = createAgent(provider).stream({
			prompt: { content: 'Name the capital of France in one sentence.' },
		})
		const chunks: AgentChunk[] = []
		for await (const chunk of stream.events) chunks.push(chunk)
		const result = await stream.result
		const deltas = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
		expect(deltas.length).toBeGreaterThan(0)
		expect(deltas.join('')).toBe(result.content)
		expect(result.content).not.toMatch(UNCLEAN_TEXT)
		expect(result.content).toContain('Paris')
	})

	it('matches greedy token output with draft.gguf enabled and disabled', async () => {
		const backbone = requireValue(held.backbone, 'the qwen35 backbone')
		const drafter = await createDrafter(await createFileSource(draftPath), {
			backbone,
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			count: 2,
		})
		onTestFinished(() => drafter.destroy())
		expect(drafter.digest).toBe(QWEN35_DRAFT_DIGEST)
		const prompt = backbone.tokenizer.encode(P3_PROMPT)
		const [plainTokens, plainReason] = await collectGeneration(
			backbone.generate(prompt, { limit: 16 }),
		)
		const [draftedTokens, draftedReason] = await collectGeneration(
			backbone.generate(prompt, { limit: 16, drafter }),
		)
		expect([draftedTokens, draftedReason]).toStrictEqual([plainTokens, plainReason])
	})
})

describe('streaming SHA-256 past 2 GiB', () => {
	it('matches node:crypto across SHA256_LIMIT + 64 zero bytes without allocating the whole buffer', async () => {
		const totalSize = SHA256_LIMIT + 64
		const chunk = new Uint8Array(SHA256_PIECE)
		const hasher = createHash('sha256')
		let state = SHA256_START
		for (let offset = 0; offset < totalSize; offset += SHA256_PIECE) {
			const length = Math.min(SHA256_PIECE, totalSize - offset)
			const slice = length === chunk.length ? chunk : chunk.subarray(0, length)
			hasher.update(slice)
			state = await absorbSHA256(state, slice)
		}
		expect(finishSHA256(state)).toBe(hasher.digest('hex'))
	})
})
