import type { AgentChunk } from '@orkestrel/agent'
import type { BackboneInterface, TokenizerInterface } from '@src/core'
import { createAgent } from '@orkestrel/agent'
import { requireValue } from '@orkestrel/test'
import { join } from 'node:path'
import {
	buildCompletion,
	computeTopK,
	createBackbone,
	createChatTemplate,
	createLearnProvider,
	createQwen35Format,
	createThreadExecutor,
	createTokenizer,
	digestBytes,
	importBase,
	joinBytes,
	MemorySource,
	readGGUFHeader,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildSpeedShape,
	collectGeneration,
	computeGenerationParity,
	createRecordingBackbone,
	INSTRUCT_360M_GENERATION_CASES,
	readGenerationSpeed,
	scanSlowMeasures,
	SERVICE_MESSAGES,
	SERVICE_PROMPT,
	SERVICE_QUESTION,
	SPEED_PREFILL,
	SPEED_TOKENS,
	UNCLEAN_TEXT,
} from '../../setup.js'
import {
	INSTRUCT_360M_BASE_DIGEST,
	INSTRUCT_360M_ROOT,
	INSTRUCT_MODELS,
	QWEN35_DIGEST,
	QWEN35_ROOT,
	readCheckpointFiles,
	readModelFiles,
	SERVICE_EXECUTORS,
	SPEED_FLOOR,
} from '../../setupServer.js'

describe.each(INSTRUCT_MODELS)(
	'greedy generation on $name in the strict mode over 15 Node workers',
	(model) => {
		const held: { backbone?: BackboneInterface } = {}

		beforeAll(async () => {
			const files = await readCheckpointFiles(model.root)
			held.backbone = await createBackbone(
				new MemorySource(importBase(files.weights, files.tokenizer, files.config, files.settings)),
				{
					executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
					strict: true,
					limit: 256,
				},
			)
		})

		afterAll(() => held.backbone?.destroy())

		it('answers the rendered chat prompt and ends with end on <|im_end|>, its text decoding cleanly', async () => {
			const backbone = requireValue(held.backbone, 'the backbone')
			const { tokenizer } = backbone
			const template = createChatTemplate({
				source: requireValue(tokenizer.template, 'the chat template the Instruct file carries'),
				bosToken: tokenizer.decode([requireValue(tokenizer.begin, 'the begin token')]),
				eosToken: tokenizer.decode([requireValue(tokenizer.end, 'the end token')]),
			})
			expect(backbone.digest).toBe(model.digest)
			const prompt = tokenizer.encode(
				template.render(SERVICE_MESSAGES, { addGenerationPrompt: true }),
			)
			const [tokens, reason] = await collectGeneration(backbone.generate(prompt, { limit: 64 }))
			const text = tokenizer.decode(tokens)
			console.info(
				`greedy reply on ${model.name} after a ${prompt.length}-token prompt: ${JSON.stringify(text)}, ${tokens.length} tokens, ${reason}`,
			)
			expect(reason).toBe('end')
			expect(
				Array.from(computeTopK(await backbone.predict([...prompt, ...tokens]), 1)),
			).toStrictEqual([tokenizer.encode('<|im_end|>')[0]])
			expect(tokens.length).toBeGreaterThan(0)
			expect(
				tokens.some((token) => tokenizer.ends.includes(token) || token === tokenizer.begin),
			).toBe(false)
			expect(text).not.toMatch(UNCLEAN_TEXT)
			expect(text.trim().length).toBeGreaterThan(0)
			expect(
				buildCompletion(joinBytes(tokens.map((token) => tokenizer.bytes(token))), [], reason),
			).toStrictEqual({ text, reason: 'end' })
		})
	},
)

// C24 on the larger base, Node's half: the greedy and the seeded generation from the rendered chat
// prompt write the tokens and reasons the cases declare, on the serial executor and on 15 Node
// workers; the Chromium probe page reads the same file against the same cases.
describe('host identity of greedy and seeded generation on SmolLM2-360M-Instruct from the rendered chat prompt, in the strict mode', () => {
	const held: { base?: Uint8Array<ArrayBuffer>; tokenizer?: TokenizerInterface } = {}

	beforeAll(async () => {
		const files = await readCheckpointFiles(INSTRUCT_360M_ROOT)
		const base = importBase(files.weights, files.tokenizer, files.config, files.settings)
		held.base = base
		held.tokenizer = createTokenizer(readGGUFHeader(base).metadata)
	})

	it('imports the pinned file, whose chat template renders the service conversation to the prompt every case reads', async () => {
		const base = requireValue(held.base, 'the base')
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		expect(await digestBytes(base)).toBe(INSTRUCT_360M_BASE_DIGEST)
		const template = createChatTemplate({
			source: requireValue(tokenizer.template, 'the chat template the Instruct file carries'),
			bosToken: tokenizer.decode([requireValue(tokenizer.begin, 'the begin token')]),
			eosToken: tokenizer.decode([requireValue(tokenizer.end, 'the end token')]),
		})
		expect(template.render(SERVICE_MESSAGES, { addGenerationPrompt: true })).toBe(SERVICE_PROMPT)
		expect(INSTRUCT_360M_GENERATION_CASES.map((entry) => entry.prompt)).toStrictEqual([
			SERVICE_PROMPT,
			SERVICE_PROMPT,
		])
		expect(
			INSTRUCT_360M_GENERATION_CASES.map((entry) => entry.sampler === undefined),
		).toStrictEqual([true, false])
	})

	it.each(SERVICE_EXECUTORS)(
		'writes the tokens and reasons the cases declare %s',
		async (label, create) => {
			const base = requireValue(held.base, 'the base')
			const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
			const reading = await computeGenerationParity(base, INSTRUCT_360M_GENERATION_CASES, create)
			console.info(
				`generations on SmolLM2-360M-Instruct ${label}: ${reading.generations.map(([tokens, reason]) => `${JSON.stringify(tokenizer.decode(tokens))} (${tokens.length} tokens, ${reason})`).join('; ')}, digest ${reading.digest}`,
			)
			expect(reading.generations).toStrictEqual(
				INSTRUCT_360M_GENERATION_CASES.map((entry) => [entry.tokens, entry.reason]),
			)
		},
	)

	it('writes other tokens under a moved seed, so the comparison can fail', async () => {
		const base = requireValue(held.base, 'the base')
		const seeded = requireValue(INSTRUCT_360M_GENERATION_CASES[1], 'the seeded case')
		const sampler = requireValue(seeded.sampler, "the seeded case's sampler")
		const seed = requireValue(sampler.seed, "the seeded case's seed")
		const reading = await computeGenerationParity(base, [
			{ ...seeded, sampler: { ...sampler, seed: seed + 1 } },
		])
		expect(reading.generations).toHaveLength(1)
		expect(reading.generations[0]).not.toStrictEqual([seeded.tokens, seeded.reason])
	})
})

// The Qwen3.5 file's live turn: `createAgent` streams one user turn, with thinking off, from a learn
// provider with the Qwen3.5 format, greedy, through a backbone at its defaults, so the turn's length
// limit is the backbone's 128-token context. The recording backbone runs every call on that backbone
// and records the generation's prompt, tokens, and reason. The rate is an observation and holds no
// bar.
describe('one user turn on Qwen3.5-0.8B q8_0 through createAgent with thinking off, over 15 Node workers', () => {
	it(
		'answers greedily under the Qwen3.5 format, its content decoding cleanly and ending on <|im_end|>',
		{ timeout: 240_000 },
		async () => {
			const begun = performance.now()
			const inner = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			})
			const loaded = performance.now() - begun
			onTestFinished(() => inner.destroy())
			expect([inner.digest, inner.strict, inner.limit]).toStrictEqual([QWEN35_DIGEST, false, 128])
			const { backbone, generations } = createRecordingBackbone(inner)
			const { tokenizer } = backbone
			const provider = createLearnProvider({
				backbone,
				format: createQwen35Format(),
				sampler: { temperature: 0 },
			})
			const asked = performance.now()
			const run = createAgent(provider).stream({
				prompt: { content: SERVICE_QUESTION },
				think: false,
			})
			const received: Array<readonly [chunk: AgentChunk, at: number]> = []
			for await (const chunk of run.events) received.push([chunk, performance.now()])
			const arrivals = received.flatMap(([chunk, at]) =>
				chunk.category === 'token' ? [[chunk.content, at] as const] : [],
			)
			const result = await run.result
			const elapsed = performance.now() - asked
			const [sent, tokens, reason] = requireValue(
				generations.calls.at(-1),
				'the recorded generation',
			)
			const [, first] = requireValue(arrivals[0], 'the first token chunk')
			const [, last] = requireValue(arrivals.at(-1), 'the last token chunk')
			const rate = ((tokens.length - 1) / (last - first)) * 1000
			console.info(
				`createAgent turn on Qwen3.5-0.8B q8_0, greedy: ${JSON.stringify(result.content)}, prompt ${sent.length} tokens, answer ${tokens.length} tokens, ${reason}, usage ${JSON.stringify(result.usage)}; ${rate.toFixed(2)} tokens/s after the first, first token chunk ${(first - asked).toFixed(1)} ms, whole turn ${elapsed.toFixed(1)} ms, load ${loaded.toFixed(1)} ms`,
			)
			expect(generations.count).toBe(1)
			expect(sent).toStrictEqual(
				tokenizer.encode(
					`<|im_start|>user\n${SERVICE_QUESTION}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
				),
			)
			// The provider sets no token cap, and the reply must end on an end token, not at the limit.
			expect(reason).toBe('end')
			expect(arrivals.map(([content]) => content).join('')).toBe(result.content)
			expect(result.content).toBe(tokenizer.decode(tokens))
			expect(result.content).not.toMatch(UNCLEAN_TEXT)
			expect(result.content.trim().length).toBeGreaterThan(0)
			const completion = tokens.length + 1
			expect(result.usage).toStrictEqual({
				prompt: sent.length,
				completion,
				total: sent.length + completion,
			})
			expect(result.partial).toBe(false)
			expect(result.stop?.layer).toBeUndefined()
			// The end token is `<|im_end|>`: it is the greedy draw that follows the reply.
			const stop = tokenizer.encode('<|im_end|>')
			expect(stop).toHaveLength(1)
			expect(
				Array.from(computeTopK(await backbone.predict([...sent, ...tokens]), 1)),
			).toStrictEqual(stop)
		},
	)
})

// C25: § Design's speed shape on 15 Node workers, on each Instruct checkpoint in each mode, against
// the readings recorded on this host; a median below `SPEED_FLOOR` of a recorded speed fails, as the
// judge's latency case bounds its p50. Each case loads its own backbone, so no other backbone's
// workers are alive while it reads.
describe.each(INSTRUCT_MODELS)('generation speed on $name over 15 Node workers', (model) => {
	describe.each(model.speeds)('strict $strict', (recorded) => {
		it(
			'generates 256 greedy tokens after a 64-token prompt, and predicts 1,024 tokens, each median within 0.8 of the recorded speed',
			{ timeout: 900_000 },
			async () => {
				const [files, card] = await Promise.all([readCheckpointFiles(model.root), readModelFiles()])
				const backbone = await createBackbone(
					new MemorySource(
						importBase(files.weights, files.tokenizer, files.config, files.settings),
					),
					{
						executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
						strict: recorded.strict,
						limit: SPEED_PREFILL,
					},
				)
				onTestFinished(() => backbone.destroy())
				expect(backbone.digest).toBe(model.digest)
				const reading = await readGenerationSpeed(
					backbone,
					buildSpeedShape(backbone.tokenizer, card.readme),
				)
				console.info(
					`generation speed on ${model.name}, strict ${recorded.strict}, 15 Node workers: median ${reading.rate.toFixed(2)} tokens/s (runs ${reading.runs.map((run) => run.rate.toFixed(2)).join(', ')}; recorded ${recorded.rate}), prefill at ${SPEED_PREFILL} tokens ${reading.prefill.toFixed(1)} ms (runs ${reading.runs.map((run) => run.prefill.toFixed(1)).join(', ')}; recorded ${recorded.prefill}), first token ${reading.first.toFixed(1)} ms (runs ${reading.runs.map((run) => run.first.toFixed(1)).join(', ')}; recorded ${recorded.first})`,
				)
				expect(
					reading.runs.every((run) => run.tokens.length === SPEED_TOKENS && run.reason === 'limit'),
				).toBe(true)
				expect(new Set(reading.runs.map((run) => run.tokens.join(','))).size).toBe(1)
				expect(scanSlowMeasures(reading, recorded, SPEED_FLOOR)).toStrictEqual([])
			},
		)
	})
})
