import { requireValue } from '@orkestrel/test'
import {
	buildCompletion,
	computeTopK,
	createBackbone,
	createChatTemplate,
	createThreadExecutor,
	createTokenizer,
	digestBytes,
	importBase,
	joinBytes,
	MemorySource,
	readGGUFHeader,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { afterAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildSpeedShape,
	collectGeneration,
	computeGenerationParity,
	INSTRUCT_360M_GENERATION_CASES,
	readGenerationSpeed,
	SERVICE_MESSAGES,
	SERVICE_PROMPT,
	SPEED_PREFILL,
	SPEED_TOKENS,
	UNCLEAN_TEXT,
} from '../setup.js'
import {
	INSTRUCT_360M_BASE_DIGEST,
	INSTRUCT_360M_ROOT,
	INSTRUCT_MODELS,
	readCheckpointFiles,
	readModelFiles,
	SERVICE_EXECUTORS,
	SPEED_FLOOR,
} from '../setupServer.js'

describe.each(INSTRUCT_MODELS)(
	'greedy generation on $name in the strict mode over 15 Node workers',
	async (model) => {
		const files = await readCheckpointFiles(model.root)
		const backbone = await createBackbone(
			new MemorySource(importBase(files.weights, files.tokenizer, files.config, files.settings)),
			{
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit: 256,
			},
		)
		const { tokenizer } = backbone
		const template = createChatTemplate({
			source: requireValue(tokenizer.template, 'the chat template the Instruct file carries'),
			bosToken: tokenizer.decode([requireValue(tokenizer.begin, 'the begin token')]),
			eosToken: tokenizer.decode([requireValue(tokenizer.end, 'the end token')]),
		})

		afterAll(() => backbone.destroy())

		it('answers the rendered chat prompt and ends with end on <|im_end|>, its text decoding cleanly', async () => {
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
describe('host identity of greedy and seeded generation on SmolLM2-360M-Instruct from the rendered chat prompt, in the strict mode', async () => {
	const files = await readCheckpointFiles(INSTRUCT_360M_ROOT)
	const base = importBase(files.weights, files.tokenizer, files.config, files.settings)
	const tokenizer = createTokenizer(readGGUFHeader(base).metadata)

	it('imports the pinned file, whose chat template renders the service conversation to the prompt every case reads', async () => {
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
				// A time bounded at the recorded time over the floor is a speed bounded at the floor times
				// the recorded speed.
				expect(reading.rate).toBeGreaterThanOrEqual(SPEED_FLOOR * recorded.rate)
				expect(reading.prefill).toBeLessThanOrEqual(recorded.prefill / SPEED_FLOOR)
				expect(reading.first).toBeLessThanOrEqual(recorded.first / SPEED_FLOOR)
			},
		)
	})
})
