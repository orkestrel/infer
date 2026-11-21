import { requireValue } from '@orkestrel/test'
import {
	buildCompletion,
	computeTopK,
	createBackbone,
	createChatTemplate,
	createThreadExecutor,
	importBase,
	joinBytes,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { afterAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildSpeedShape,
	collectGeneration,
	readGenerationSpeed,
	SERVICE_MESSAGES,
	SPEED_PREFILL,
	SPEED_TOKENS,
	UNCLEAN_TEXT,
} from '../setup.js'
import {
	INSTRUCT_BASE_DIGEST,
	INSTRUCT_ROOT,
	readCheckpointFiles,
	readModelFiles,
	SPEED_FLOOR,
	SPEED_READINGS,
} from '../setupServer.js'

describe('greedy generation on SmolLM2-135M-Instruct in the strict mode over 15 Node workers', async () => {
	const files = await readCheckpointFiles(INSTRUCT_ROOT)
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
		expect(backbone.digest).toBe(INSTRUCT_BASE_DIGEST)
		const prompt = tokenizer.encode(
			template.render(SERVICE_MESSAGES, { addGenerationPrompt: true }),
		)
		const [tokens, reason] = await collectGeneration(backbone.generate(prompt, { limit: 64 }))
		const text = tokenizer.decode(tokens)
		console.info(
			`greedy reply on SmolLM2-135M-Instruct after a ${prompt.length}-token prompt: ${JSON.stringify(text)}, ${tokens.length} tokens, ${reason}`,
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
})

// C25: § Design's speed shape on 15 Node workers, in each mode, against the readings recorded on this
// host; a median below `SPEED_FLOOR` of a recorded speed fails, as the judge's latency case bounds its
// p50. Each case loads its own backbone, so no other backbone's workers are alive while it reads.
describe.each(SPEED_READINGS)(
	'generation speed on SmolLM2-135M-Instruct over 15 Node workers, strict $strict',
	(recorded) => {
		it(
			'generates 256 greedy tokens after a 64-token prompt, and predicts 1,024 tokens, each median within 0.8 of the recorded speed',
			{ timeout: 900_000 },
			async () => {
				const [files, model] = await Promise.all([
					readCheckpointFiles(INSTRUCT_ROOT),
					readModelFiles(),
				])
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
				const reading = await readGenerationSpeed(
					backbone,
					buildSpeedShape(backbone.tokenizer, model.readme),
				)
				console.info(
					`generation speed, strict ${recorded.strict}, 15 Node workers: median ${reading.rate.toFixed(2)} tokens/s (runs ${reading.runs.map((run) => run.rate.toFixed(2)).join(', ')}; recorded ${recorded.rate}), prefill at ${SPEED_PREFILL} tokens ${reading.prefill.toFixed(1)} ms (runs ${reading.runs.map((run) => run.prefill.toFixed(1)).join(', ')}; recorded ${recorded.prefill}), first token ${reading.first.toFixed(1)} ms (runs ${reading.runs.map((run) => run.first.toFixed(1)).join(', ')}; recorded ${recorded.first})`,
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
	},
)
