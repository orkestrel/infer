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
	createSerialExecutor,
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
	buildTinyChatBase,
	collectGeneration,
	computeGenerationParity,
	createRecordingBackbone,
	INSTRUCT_360M_GENERATION_CASES,
	readGenerationSpeed,
	readSpeedRun,
	scanSlowMeasures,
	SERVICE_MESSAGES,
	SERVICE_PROMPT,
	SERVICE_QUESTION,
	SPEED_PREFILL,
	SPEED_RUNS,
	SPEED_TOKENS,
	UNCLEAN_TEXT,
} from '../../setup.js'
import {
	INSTRUCT_360M_BASE_DIGEST,
	INSTRUCT_360M_ROOT,
	INSTRUCT_MODELS,
	QWEN35_DIGEST,
	QWEN35_ROOT,
	computeFirstFloor,
	FIRST_BAND,
	FIRST_FLOOR,
	INSTRUCT_ROOT,
	OLLAMA_MODELS,
	readCheckpointFiles,
	readModelFiles,
	SERVICE_EXECUTORS,
	SPEED_FLOOR,
} from '../../setupServer.js'
import {
	COMPRESSED_FLOORS,
	HARNESS_IMAGE_GRID,
	HARNESS_LIMIT,
	HARNESS_PROMPTS,
	HARNESS_ROUNDS,
	HARNESS_WORKERS,
	readCompressedSpeed,
	readCpuArm,
	readHarnessSmoke,
	readCpuRounds,
	readImageArm,
} from '../../setupOllama.js'
import { createStudyGenerationFixture, STUDY_QWEN35_PROJECTOR_DIGEST } from '../../setupStudy.js'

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
// the readings recorded on this host; a rate or prefill median below `SPEED_FLOOR` of a recorded speed
// fails, as the judge's latency case bounds its p50, and a first-token median below `FIRST_FLOOR`,
// the floor row FT fixed. Each case loads its own backbone, so no other backbone's workers are alive
// while it reads.
describe.each(INSTRUCT_MODELS)('generation speed on $name over 15 Node workers', (model) => {
	describe.each(model.speeds)('strict $strict', (recorded) => {
		it(
			'generates 256 greedy tokens after a 64-token prompt, and predicts 1,024 tokens, the rate and prefill medians within 0.8 of the recorded speed and the first-token median within 0.85',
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
				expect([
					...scanSlowMeasures(reading, recorded, SPEED_FLOOR).filter(
						(measure) => measure !== 'first',
					),
					...scanSlowMeasures(reading, recorded, FIRST_FLOOR).filter(
						(measure) => measure === 'first',
					),
				]).toStrictEqual([])
			},
		)
	})
})

// `s2-harness`'s row FT, ruling 2's reading, run `--solo`: SmolLM2-135M-Instruct in the strict mode on
// 15 Node workers against itself, first-token time through `readSpeedRun`'s measure, one untimed warm
// run, then 5 paired runs, then 15 paired runs, the two identical sides alternating which runs first
// in each pair. Each run reads a 64-row sequence and generates 2 tokens, enough to read the first
// token's time. The bands fix the first-token floor through `computeFirstFloor` by FT's outcomes; the
// case holds no bar.
describe('first-token time against itself on SmolLM2-135M-Instruct, strict, over 15 Node workers', () => {
	it(
		'reads the identical-sides band of first-token time at 5 and at 15 paired runs',
		{ timeout: 280_000 },
		async () => {
			const [files, card] = await Promise.all([
				readCheckpointFiles(INSTRUCT_ROOT),
				readModelFiles(),
			])
			const backbone = await createBackbone(
				new MemorySource(importBase(files.weights, files.tokenizer, files.config, files.settings)),
				{
					executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
					strict: true,
					limit: SPEED_PREFILL,
				},
			)
			onTestFinished(() => backbone.destroy())
			const full = buildSpeedShape(backbone.tokenizer, card.readme)
			const shape = { ...full, sequence: full.sequence.slice(0, 64), tokens: 2, runs: 1 }
			await readSpeedRun(backbone, shape)
			const readings: Array<readonly [count: number, ratios: readonly number[]]> = []
			for (const count of [5, 15]) {
				const ratios: number[] = []
				for (const pair of Array.from({ length: count }, (_, index) => index)) {
					const first = await readSpeedRun(backbone, shape)
					const second = await readSpeedRun(backbone, shape)
					// Side A runs first in an even pair and second in an odd one, so the exponent turns each ratio to A over B.
					ratios.push((first.first / second.first) ** (1 - 2 * (pair % 2)))
				}
				readings.push([count, ratios])
			}
			for (const [count, ratios] of readings) {
				console.info(
					`FT, ${count} paired runs: band ${Math.min(...ratios).toFixed(3)} to ${Math.max(...ratios).toFixed(3)}, floor ${String(computeFirstFloor(ratios))}; ratios ${ratios.map((ratio) => ratio.toFixed(3)).join(', ')}`,
				)
			}
			expect(readings.map(([count, ratios]) => [count, ratios.length])).toStrictEqual([
				[5, 5],
				[15, 15],
			])
		},
	)
})

// Claim 5, the harness's CPU arm, which extends the speed shape above to a comparison: learn against a
// dedicated CPU-only Ollama daemon on the same file, interleaved round by round under one host load
// (`readCpuRounds`), with learn against itself as the calibration and one worker as the control. One
// case reads one model, so each fits one solo ticket. SmolLM2-135M's decode factor is recorded with
// no bar, by the user's ruling of 2026-11-29 (design § 6, decision 3); every other factor holds the
// bar of 3. Both models' calibration medians sit in `FIRST_BAND` and their one-worker controls read
// apart, while SmolLM2-135M's decode calibration prints with no band asserted.
describe('learn against a dedicated Ollama daemon over 15 Node workers', () => {
	// The arm's smoke: one model's whole reading over `readHarnessSmoke` rounds after the warm one,
	// timed with the daemon's start and both loads, with no bar and no spread asserted.
	it.for([
		['Qwen3.5-0.8B q8_0', 'qwen'],
		['SmolLM2-135M-Instruct q8_0', 'smol'],
	] as const)(
		'runs the CPU arm whole on %s against the dedicated daemon over LEARN_HARNESS_SMOKE rounds, and times it',
		{ timeout: 290_000 },
		async ([name, family]) => {
			const rounds = readHarnessSmoke()
			const started = performance.now()
			const arm = await readCpuArm(family, rounds)
			console.info(
				`smoke, claim 5 on ${name}: ${rounds} rounds after the warm one in ${((performance.now() - started) / 1000).toFixed(1)} s with the daemon's start and both loads; ${JSON.stringify(arm)}`,
			)
			expect(arm.stopped).toBe(true)
			expect(arm.placed).toBe(true)
			expect(arm.mismatched).toStrictEqual([])
			expect([arm.prefill.count, arm.decodes.length]).toStrictEqual([rounds, 3])
		},
	)

	it(
		'reads Qwen3.5-0.8B q8_0 within 3 times Ollama on prefill, decode, and drafted decode, its identical sides in band and its one-worker controls apart',
		{ timeout: 600_000 },
		async () => {
			const arm = await readCpuArm('qwen', HARNESS_ROUNDS)
			console.info(`claim 5, Qwen3.5-0.8B: ${JSON.stringify(arm)}`)
			expect(arm.stopped).toBe(true)
			expect(arm.placed).toBe(true)
			expect(arm.mismatched).toStrictEqual([])
			expect(arm.prefill.median).toBeLessThanOrEqual(3)
			expect(arm.decodes.map((spread) => spread.median <= 3)).toStrictEqual([true, true, true])
			expect(arm.drafted.map((spread) => spread.median <= 3)).toStrictEqual([true, true, true])
			expect(
				arm.prefillCalibration.median >= FIRST_BAND.low &&
					arm.prefillCalibration.median <= FIRST_BAND.high,
			).toBe(true)
			expect(
				arm.calibration.map(
					(spread) => spread.median >= FIRST_BAND.low && spread.median <= FIRST_BAND.high,
				),
			).toStrictEqual([true, true, true])
			expect(
				arm.control.map(
					(spread, index) => spread.low > (arm.calibration[index]?.high ?? Number.NaN),
				),
			).toStrictEqual([true, true, true])
		},
	)

	it(
		'reads SmolLM2-135M-Instruct q8_0 within 3 times Ollama on prefill, its prefill identical sides in band, its decode recorded, its one-worker controls apart',
		{ timeout: 600_000 },
		async () => {
			const arm = await readCpuArm('smol', HARNESS_ROUNDS)
			console.info(`claim 5, SmolLM2-135M: ${JSON.stringify(arm)}`)
			expect(arm.stopped).toBe(true)
			expect(arm.placed).toBe(true)
			expect(arm.mismatched).toStrictEqual([])
			expect(arm.prefill.median).toBeLessThanOrEqual(3)
			expect(arm.decodes).toHaveLength(3)
			expect([
				arm.prefillCalibration.median >= FIRST_BAND.low,
				arm.prefillCalibration.median <= FIRST_BAND.high,
			]).toStrictEqual([true, true])
			expect(arm.prefillControl?.low ?? Number.NaN).toBeGreaterThan(arm.prefillCalibration.high)
			expect(
				arm.control.map(
					(spread, index) => spread.low > (arm.calibration[index]?.high ?? Number.NaN),
				),
			).toStrictEqual([true, true, true])
		},
	)
})

// Claim 8's first-token row, beside claim 5's CPU arm and against the same kind of dedicated CPU-only
// daemon, run `--solo`: the sealed `images-004` request, whose one image prepares to a 640 × 480 grid,
// with its user turn opened by each round's label, timed from the request's start to its first token
// on learn over 15 Node workers in the fast mode and on Ollama, with learn against itself as the
// identical side, interleaved over the read rounds after one unread round (`readImageArm`). The verdict
// is read from the printed lines; the case asserts equal prompt counts and an identical-sides band
// that holds 1.
describe('the 640 × 480 image prompt’s first token against a dedicated Ollama daemon over 15 Node workers', () => {
	// The row's smoke: the whole reading over `readHarnessSmoke` rounds after the unread one, timed with
	// the daemon's start and the loads, with no band asserted.
	it(
		'runs the first-token row whole on the sealed images-004 request over LEARN_HARNESS_SMOKE rounds, its prompt counts equal, and times it',
		{ timeout: 290_000 },
		async () => {
			const rounds = readHarnessSmoke()
			const started = performance.now()
			const arm = await readImageArm(rounds)
			console.info(
				`smoke, claim 8's first token: ${rounds} rounds after the unread one in ${((performance.now() - started) / 1000).toFixed(1)} s with the daemon's start and the loads; ${JSON.stringify(arm)}`,
			)
			expect(arm.stopped).toBe(true)
			expect(arm.placed).toBe(true)
			expect(arm.digests).toStrictEqual([QWEN35_DIGEST, STUDY_QWEN35_PROJECTOR_DIGEST])
			expect(arm.grid).toStrictEqual(HARNESS_IMAGE_GRID)
			expect(arm.counts.filter((counts) => new Set(counts).size !== 1)).toStrictEqual([])
			expect([arm.ratio.count, arm.ollama.length]).toStrictEqual([rounds, rounds + 1])
		},
	)

	it(
		'reads learn’s first token on the 640 × 480 image prompt over Ollama’s, its prompt counts equal and its identical sides holding 1',
		{ timeout: 900_000 },
		async () => {
			const arm = await readImageArm(HARNESS_ROUNDS)
			console.info(
				`claim 8's first token: learn over Ollama median ${arm.ratio.median.toFixed(3)}, lowest ${arm.ratio.low.toFixed(3)}, highest ${arm.ratio.high.toFixed(3)}; identical sides ${arm.identical.low.toFixed(3)} to ${arm.identical.high.toFixed(3)}; learn ${arm.learn.median.toFixed(1)} ms, Ollama by round ${arm.ollama.map((value) => value.toFixed(1)).join(', ')} ms; the host busy ${arm.busy.toFixed(3)}`,
			)
			console.info(`claim 8's first token: ${JSON.stringify(arm)}`)
			expect(arm.stopped).toBe(true)
			expect(arm.placed).toBe(true)
			expect(arm.digests).toStrictEqual([QWEN35_DIGEST, STUDY_QWEN35_PROJECTOR_DIGEST])
			expect(arm.grid).toStrictEqual(HARNESS_IMAGE_GRID)
			expect(arm.counts.filter((counts) => new Set(counts).size !== 1)).toStrictEqual([])
			expect(arm.ratio.count).toBe(HARNESS_ROUNDS)
			expect(
				arm.identical.median >= FIRST_BAND.low && arm.identical.median <= FIRST_BAND.high,
			).toBe(true)
		},
	)
})

// Claim 18's speed gates: each of Ollama's three compressed SmolLM2-135M-Instruct files read through
// the speed shape on 15 Node workers in the fast mode (`readCompressedSpeed`). The smoke case reads
// `readHarnessSmoke` timed runs and holds no bar; at `SPEED_RUNS` runs it is the floors' reading, three
// solo runs a file. The gate bars each file's median rate at its `COMPRESSED_FLOORS` floor (`q8` 45,
// `q4km` 40, and `q6_K` amended on 2026-11-30 to `Math.floor(SPEED_FLOOR * 52.25) = 41`).
describe('the rate of Ollama’s compressed SmolLM2-135M-Instruct files over 15 Node workers', () => {
	it.for(OLLAMA_MODELS)(
		'runs the speed reading whole on the $name file over LEARN_HARNESS_SMOKE timed runs, its tokens repeating, and times it',
		{ timeout: 290_000 },
		async (model) => {
			const runs = readHarnessSmoke()
			const started = performance.now()
			const { digest, reading, busy, free } = await readCompressedSpeed(model, runs)
			const rates = reading.runs.map((run) => run.rate)
			console.info(
				`speed reading on the ${model.name} file: median ${reading.rate.toFixed(2)} tokens/s, lowest ${Math.min(...rates).toFixed(2)}, highest ${Math.max(...rates).toFixed(2)} (runs ${rates.map((rate) => rate.toFixed(2)).join(', ')}); prefill ${reading.prefill.toFixed(1)} ms, first token ${reading.first.toFixed(1)} ms; ${runs} timed runs in ${((performance.now() - started) / 1000).toFixed(1)} s with the load; the host busy ${busy.toFixed(3)}, ${(free / 2 ** 30).toFixed(1)} GiB free`,
			)
			expect(digest).toBe(model.digest)
			expect(reading.runs.map((run) => [run.tokens.length, run.reason])).toStrictEqual(
				reading.runs.map(() => [SPEED_TOKENS, 'limit']),
			)
			expect(reading.runs).toHaveLength(runs)
			expect(new Set(reading.runs.map((run) => run.tokens.join(','))).size).toBe(1)
		},
	)

	it.for(OLLAMA_MODELS)(
		'reads the $name file’s median rate at or above its floor',
		{ timeout: 290_000 },
		async (model) => {
			const floor = requireValue(COMPRESSED_FLOORS[model.key], `the ${model.name} file’s floor`)
			const { digest, reading, busy, free } = await readCompressedSpeed(model, SPEED_RUNS)
			const rates = reading.runs.map((run) => run.rate)
			console.info(
				`speed gate on the ${model.name} file: median ${reading.rate.toFixed(2)} tokens/s against the floor ${floor}, lowest ${Math.min(...rates).toFixed(2)}, highest ${Math.max(...rates).toFixed(2)} (runs ${rates.map((rate) => rate.toFixed(2)).join(', ')}); the host busy ${busy.toFixed(3)}, ${(free / 2 ** 30).toFixed(1)} GiB free`,
			)
			expect(digest).toBe(model.digest)
			expect(reading.runs.map((run) => [run.tokens.length, run.reason])).toStrictEqual(
				reading.runs.map(() => [SPEED_TOKENS, 'limit']),
			)
			expect(reading.rate).toBeGreaterThanOrEqual(floor)
		},
	)
})

// The CPU arm's rehearsal: `readCpuRounds` whole, over every round and prompt, against
// `createStudyGenerationFixture`'s Ollama protocol fixture, with a tiny base in place of each model on
// both sides, so its own cost reads apart from the models'.
describe('learn against the Ollama protocol fixture on a tiny base, rehearsed', () => {
	it(
		'reads every round, prompt, and arm the CPU arm reads, each placement on the CPU',
		{ timeout: 280_000 },
		async () => {
			const base = buildTinyChatBase()
			const answering = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: false,
				limit: HARNESS_LIMIT,
			})
			const daemon = await createStudyGenerationFixture(answering)
			const backbone = await createBackbone(new MemorySource(base), {
				executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
				strict: false,
				limit: HARNESS_LIMIT,
			})
			const single = await createBackbone(new MemorySource(base), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
				strict: false,
				limit: HARNESS_LIMIT,
			})
			try {
				const started = performance.now()
				const reading = await readCpuRounds(
					daemon.url,
					[{ family: 'smol', name: 's2-read:smol', backbone, single }],
					(await readModelFiles()).readme,
					HARNESS_ROUNDS,
				)
				console.info(
					`rehearsal of the CPU arm: ${reading.rows.length} rows in ${((performance.now() - started) / 1000).toFixed(1)} s`,
				)
				expect(reading.rows).toHaveLength(
					(HARNESS_ROUNDS + 1) * (3 + HARNESS_PROMPTS.length * (3 * 3 + 3)),
				)
				expect(reading.placements).toHaveLength(HARNESS_ROUNDS + 1)
				expect(reading.placements.flat().map((placement) => placement.vram)).toStrictEqual(
					reading.placements.map(() => 0),
				)
			} finally {
				await Promise.all([backbone.destroy(), single.destroy(), daemon.destroy()])
				await answering.destroy()
			}
		},
	)
})
