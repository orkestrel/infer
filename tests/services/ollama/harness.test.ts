import type { TokenizerInterface } from '@src/core'
import type { StudyAgreementReplay } from '../../../studies/generation/index.js'
import type { HarnessPage } from '../../setupOllama.js'
import { requireValue } from '@orkestrel/test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	createBackbone,
	createThreadExecutor,
	createTokenizer,
	MemorySource,
	readGGUF,
	readGGUFHeader,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import {
	judgeStudyAgreementStratum,
	readStudyGenerationSettings,
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_FLOOR,
	STUDY_AGREEMENT_STRATA,
} from '../../../studies/generation/index.js'
import {
	buildTinyHybridBase,
	computeMedian,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../setup.js'
import {
	buildAgreementRequests,
	callHarnessPage,
	findUndecided,
	fitAgreementRequests,
	HARNESS_DECODE,
	HARNESS_LIMIT,
	HARNESS_PREFILL,
	HARNESS_PROMPTS,
	HARNESS_ROUNDS,
	HARNESS_WORKERS,
	openHarnessPage,
	parseAgreementReply,
	parseGenerationReply,
	parseGreedyReply,
	parseKernelRows,
	parseNumberLists,
	parsePageAdapter,
	parseSpeedRows,
	readAgreementPart,
	readAgreementReplay,
	readHarnessSmoke,
	readSpeedValues,
	renderQwenPrompt,
	renderSmolPrompt,
	selectAgreementPart,
	serveModelFile,
	summarizeRatio,
	summarizeSpread,
	writeAgreementPart,
} from '../../setupOllama.js'
import {
	FIRST_BAND,
	OLLAMA_MODELS,
	QWEN35_DIGEST,
	QWEN35_ROOT,
	readModelFiles,
} from '../../setupServer.js'
import {
	computeStudyAgreementStrata,
	flipStudyScales,
	readStudyProfile,
	STUDY_QWEN_FILE,
	STUDY_QWEN_TENSOR,
} from '../../setupStudy.js'

// The harness's page arms, `s2-read`'s real-file reads in a page: a Node test serves the file by
// byte range through `createRangeHandler`, opens the page host (`openHarnessPage`, the pinned
// Chromium launched with `HARNESS_SWITCH` on a cross-origin isolated page), and calls one page arm of
// `tests/setupBrowser.ts` per case. Each arm is its own describe, selected alone by its title, and
// loads only its own file in `beforeAll`. Every page reading records its adapter, and every arm
// asserts a hardware adapter, never a vendor's name. The `rehearsal` describe runs each arm whole on
// tiny bases, so the harness's own cost reads apart from the real file's.

describe('harness agreement', () => {
	const held: {
		host?: HarnessPage
		served?: { readonly url: string; readonly destroy: () => Promise<void> }
		replay?: StudyAgreementReplay
		limit?: number
		tokenizer?: TokenizerInterface
	} = {}

	beforeAll(async () => {
		const path = join(QWEN35_ROOT, 'model.gguf')
		const source = await createFileSource(path)
		held.tokenizer = createTokenizer((await readGGUF(source)).metadata)
		held.replay = await readAgreementReplay()
		held.limit = readStudyGenerationSettings(await readStudyProfile(STUDY_QWEN_FILE.profile)).limit
		held.served = await serveModelFile(source)
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
		await held.served?.destroy()
	})

	// The arm's smoke: the control subset's first scenarios alone, sized by `readHarnessSmoke`, whole on
	// the real file and timed per scenario, with no bar, so it holds at any size.
	it(
		'reads the control subset’s first LEARN_HARNESS_SMOKE scenarios whole on the graphics half, and times each',
		{ timeout: 280_000 },
		async () => {
			const replay = requireValue(held.replay, 'the replay')
			const { criteria, continuations } = replay.recording
			const ids = selectAgreementPart(criteria, continuations, 'subset').slice(
				0,
				readHarnessSmoke(),
			)
			const reply = requireValue(
				parseAgreementReply(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageAgreement',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: requireValue(held.limit, 'the limit'),
							requests: buildAgreementRequests(
								replay,
								ids,
								requireValue(held.tokenizer, 'the tokenizer'),
								248_320,
							),
						},
						270_000,
					),
				),
				'the page’s smoke read',
			)
			console.info(
				`smoke, agreement on ${JSON.stringify(reply.adapter)}: ${ids.length} scenarios (${ids.join(', ')}), load ${(reply.load / 1000).toFixed(1)} s, read ${(reply.read / 1000).toFixed(1)} s, ${(reply.read / ids.length / 1000).toFixed(2)} s a scenario`,
			)
			expect(reply.adapter?.fallback).toBe(false)
			expect(reply.custody).toBe(QWEN35_DIGEST)
			expect([reply.rows.readings.size, reply.rows.harness.size]).toStrictEqual([ids.length, 0])
		},
	)

	it(
		'reads the control subset on the graphics half at the bar in every stratum, its one-position shift below it',
		{ timeout: 280_000 },
		async () => {
			const replay = requireValue(held.replay, 'the replay')
			const { criteria, continuations } = replay.recording
			const ids = selectAgreementPart(criteria, continuations, 'subset')
			const reply = requireValue(
				parseAgreementReply(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageAgreement',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: requireValue(held.limit, 'the limit'),
							requests: buildAgreementRequests(
								replay,
								ids,
								requireValue(held.tokenizer, 'the tokenizer'),
								248_320,
							),
						},
						270_000,
					),
				),
				'the page’s agreement read',
			)
			const rows = { continuations, ...reply.rows }
			const clean = computeStudyAgreementStrata(criteria, 'subset', rows)
			const shifted = computeStudyAgreementStrata(criteria, 'subset-shifted', rows)
			console.info(
				`control subset on ${JSON.stringify(reply.adapter)}: load ${(reply.load / 1000).toFixed(1)} s, read ${(reply.read / 1000).toFixed(1)} s, ${clean.map((stratum) => `${stratum.stratum} ${stratum.settled}/${stratum.decisive}`).join(', ')}; shifted ${shifted.map((stratum) => `${stratum.settled}/${stratum.decisive}`).join(', ')}`,
			)
			await writeAgreementPart('subset', reply.rows)
			expect(reply.adapter?.fallback).toBe(false)
			expect(reply.custody).toBe(QWEN35_DIGEST)
			expect([reply.rows.readings.size, reply.rows.harness.size]).toStrictEqual([ids.length, 0])
			expect(clean.map((stratum) => stratum.stratum)).toStrictEqual(STUDY_AGREEMENT_STRATA)
			for (const stratum of clean) {
				expect(stratum.decisive).toBeGreaterThan(0)
				expect(stratum.settled).toBeGreaterThanOrEqual(STUDY_AGREEMENT_BAR * stratum.decisive)
			}
			for (const stratum of shifted) {
				expect(stratum.settled).toBeLessThan(STUDY_AGREEMENT_BAR * stratum.decisive)
			}
		},
	)

	it(
		'reads the planted exponent flip below the bar in every stratum of the control subset',
		{ timeout: 290_000 },
		async () => {
			const replay = requireValue(held.replay, 'the replay')
			const { criteria, continuations } = replay.recording
			const bytes = new Uint8Array(await readFile(join(QWEN35_ROOT, 'model.gguf')))
			const plant = flipStudyScales(bytes, readGGUFHeader(bytes), STUDY_QWEN_TENSOR)
			const faulted = await serveModelFile(new MemorySource(plant.bytes))
			try {
				const ids = selectAgreementPart(criteria, continuations, 'subset').filter(
					(id) => !id.startsWith('long'),
				)
				const reply = requireValue(
					parseAgreementReply(
						await callHarnessPage(
							requireValue(held.host, 'the page host'),
							'readPageAgreement',
							{
								url: faulted.url,
								limit: requireValue(held.limit, 'the limit'),
								requests: buildAgreementRequests(
									replay,
									ids,
									requireValue(held.tokenizer, 'the tokenizer'),
									248_320,
								),
							},
							270_000,
						),
					),
					'the page’s faulted read',
				)
				const readings = computeStudyAgreementStrata(criteria, 'subset', {
					continuations,
					...reply.rows,
				})
				const control = computeStudyAgreementStrata(criteria, 'subset', {
					continuations,
					...(await readAgreementPart('subset')),
				})
				console.info(
					`exponent flip in ${STUDY_QWEN_TENSOR}: ${readings.map((stratum) => `${stratum.stratum} ${stratum.settled}/${stratum.decisive}`).join(', ')}`,
				)
				expect(plant.named).toBe(65_536)
				expect(reply.custody).not.toBe(QWEN35_DIGEST)
				for (const [index, stratum] of readings.entries()) {
					expect(stratum.settled).toBeLessThan(STUDY_AGREEMENT_BAR * stratum.decisive)
					expect(stratum.settled).toBeLessThan(
						requireValue(control[index], 'the clean stratum').settled,
					)
				}
			} finally {
				await faulted.destroy()
			}
		},
	)

	it.for(['first', 'second'] as const)(
		'reads the %s half of the sealed set on the graphics half and keeps its reads for the verdict',
		{ timeout: 290_000 },
		async (part) => {
			const replay = requireValue(held.replay, 'the replay')
			const ids = selectAgreementPart(
				replay.recording.criteria,
				replay.recording.continuations,
				part,
			)
			const reply = requireValue(
				parseAgreementReply(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageAgreement',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: requireValue(held.limit, 'the limit'),
							requests: buildAgreementRequests(
								replay,
								ids,
								requireValue(held.tokenizer, 'the tokenizer'),
								248_320,
							),
						},
						280_000,
					),
				),
				`the page’s read of the ${part} half`,
			)
			console.info(
				`${part} half on ${JSON.stringify(reply.adapter)}: ${reply.rows.readings.size} scenarios, load ${(reply.load / 1000).toFixed(1)} s, read ${(reply.read / 1000).toFixed(1)} s`,
			)
			await writeAgreementPart(part, reply.rows)
			expect(reply.adapter?.fallback).toBe(false)
			expect(reply.custody).toBe(QWEN35_DIGEST)
			expect([reply.rows.readings.size, reply.rows.harness.size]).toStrictEqual([ids.length, 0])
		},
	)

	it('meets the bar over both halves in every stratum that holds its decisive floor, the shift below it', async () => {
		const replay = requireValue(held.replay, 'the replay')
		const { criteria, continuations } = replay.recording
		const first = await readAgreementPart('first')
		const second = await readAgreementPart('second')
		const rows = {
			continuations,
			readings: new Map([...first.readings, ...second.readings]),
			harness: new Set([...first.harness, ...second.harness]),
		}
		const verdicts = criteria
			.filter((criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'))
			.map((criterion) => judgeStudyAgreementStratum(criterion, rows))
		const strata = computeStudyAgreementStrata(criteria, 'bar', rows)
		console.info(
			`sealed set on the graphics half: ${strata.map((stratum) => `${stratum.stratum} ${stratum.settled}/${stratum.decisive}`).join(', ')}`,
		)
		expect(strata.reduce((sum, stratum) => sum + stratum.decisive, 0)).toBeGreaterThanOrEqual(384)
		expect(verdicts.map((judgment) => judgment.verdict)).toStrictEqual(
			strata.map((stratum) => (stratum.decisive >= STUDY_AGREEMENT_FLOOR ? 'achieved' : 'unknown')),
		)
		for (const stratum of computeStudyAgreementStrata(criteria, 'shifted', rows)) {
			expect(stratum.settled).toBeLessThan(STUDY_AGREEMENT_BAR * stratum.decisive)
		}
	})

	it(
		'writes the greedy reply the page’s CPU half writes, up to the CPU’s first non-decisive position',
		{ timeout: 290_000 },
		async () => {
			const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
			const prompts = HARNESS_PROMPTS.map((entry) => [
				...tokenizer.encode(renderQwenPrompt(entry.question)),
			])
			const { readings, adapter } = requireValue(
				parseGreedyReply(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageGreedy',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: HARNESS_LIMIT,
							prompts,
							tokens: HARNESS_DECODE,
							workers: HARNESS_WORKERS,
						},
						280_000,
					),
				),
				'the page’s greedy readings',
			)
			console.info(`greedy replies on ${JSON.stringify(adapter)}`)
			expect(adapter?.fallback).toBe(false)
			expect(readings).toHaveLength(HARNESS_PROMPTS.length)
			for (const reading of readings) {
				const undecided = findUndecided(reading.margins, 1)
				console.info(
					`greedy reply equal for ${undecided} of ${reading.cpu.length} positions before the first non-decisive one`,
				)
				expect(reading.graphics.slice(0, undecided)).toStrictEqual(reading.cpu.slice(0, undecided))
			}
		},
	)
})

describe('harness speed page', () => {
	const held: {
		host?: HarnessPage
		served?: { readonly url: string; readonly destroy: () => Promise<void> }
		prompts?: number[][]
		prefill?: number[]
	} = {}

	beforeAll(async () => {
		const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
		const tokenizer = createTokenizer((await readGGUF(source)).metadata)
		const readme = (await readModelFiles()).readme
		held.prompts = HARNESS_PROMPTS.map((entry) => [
			...tokenizer.encode(renderQwenPrompt(entry.question)),
		])
		held.prefill = [...tokenizer.encode(readme)].slice(0, HARNESS_PREFILL)
		held.served = await serveModelFile(source)
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
		await held.served?.destroy()
	})

	// The arm's smoke: both sides whole in one page over `readHarnessSmoke` rounds after the warm one,
	// timed per round from the rows, with no spread asserted, since one round's single identical-sides
	// ratio cannot span 1.
	it(
		'runs the graphics half and 15 Web Workers whole in one page over LEARN_HARNESS_SMOKE rounds, and times each',
		{ timeout: 290_000 },
		async () => {
			const rounds = readHarnessSmoke()
			const started = performance.now()
			const reply = await callHarnessPage(
				requireValue(held.host, 'the page host'),
				'readPageSpeed',
				{
					url: requireValue(held.served, 'the served file').url,
					limit: HARNESS_LIMIT,
					rounds,
					prompts: requireValue(held.prompts, 'the prompts'),
					prefill: requireValue(held.prefill, 'the prefill'),
					decode: HARNESS_DECODE,
					workers: HARNESS_WORKERS,
				},
				280_000,
			)
			const elapsed = performance.now() - started
			const rows = requireValue(parseSpeedRows(reply), 'the speed rows')
			const adapter = parsePageAdapter(Reflect.get(Object(reply), 'adapter'))
			// A prefill row holds tokens a second, a first row milliseconds, and a decode row tokens a second after the first.
			const busy = rows.reduce(
				(sum, row) =>
					sum +
					(row.measure === 'first'
						? row.value
						: (1000 * (row.measure === 'prefill' ? HARNESS_PREFILL : HARNESS_DECODE - 1)) /
							row.value),
				0,
			)
			console.info(
				`smoke, speed on ${JSON.stringify(adapter)}: ${rounds} rounds after the warm one in ${(elapsed / 1000).toFixed(1)} s with both loads, ${(busy / (rounds + 1) / 1000).toFixed(1)} s of reading a round`,
			)
			expect(adapter?.fallback).toBe(false)
			expect(rows.length).toBe((rounds + 1) * 3 * (1 + 2 * HARNESS_PROMPTS.length))
		},
	)

	it(
		'reads the graphics half against 15 Web Workers in one page over the interleaved rounds, its identical sides inside their spread',
		{ timeout: 900_000 },
		async () => {
			const rounds = HARNESS_ROUNDS
			const reply = await callHarnessPage(
				requireValue(held.host, 'the page host'),
				'readPageSpeed',
				{
					url: requireValue(held.served, 'the served file').url,
					limit: HARNESS_LIMIT,
					rounds,
					prompts: requireValue(held.prompts, 'the prompts'),
					prefill: requireValue(held.prefill, 'the prefill'),
					decode: HARNESS_DECODE,
					workers: HARNESS_WORKERS,
				},
				880_000,
			)
			const rows = requireValue(parseSpeedRows(reply), 'the speed rows')
			const adapter = parsePageAdapter(Reflect.get(Object(reply), 'adapter'))
			console.info(`speed on ${JSON.stringify(adapter)}`)
			expect(adapter?.fallback).toBe(false)
			const measures = [
				['prefill', -1] as const,
				...HARNESS_PROMPTS.map((_, index) => ['decode', index] as const),
			]
			for (const [measure, prompt] of measures) {
				const lead = summarizeRatio(
					readSpeedValues(rows, 'graphics', measure, prompt),
					readSpeedValues(rows, 'workers', measure, prompt),
				)
				const calibration = summarizeRatio(
					readSpeedValues(rows, 'again', measure, prompt),
					readSpeedValues(rows, 'graphics', measure, prompt),
				)
				console.info(
					`${measure} ${prompt}: graphics over workers ${JSON.stringify(lead)}; identical sides ${JSON.stringify(calibration)}`,
				)
				expect(lead.count).toBe(rounds)
				expect(calibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
				expect(calibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
			}
			expect(rows.length).toBe((rounds + 1) * 3 * (1 + 2 * HARNESS_PROMPTS.length))
		},
	)
})

describe('harness judge page', () => {
	const held: {
		host?: HarnessPage
		served?: { readonly url: string; readonly destroy: () => Promise<void> }
		readme?: string
	} = {}

	beforeAll(async () => {
		held.readme = (await readModelFiles()).readme
		held.served = await serveModelFile(await createFileSource(join(QWEN35_ROOT, 'model.gguf')))
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
		await held.served?.destroy()
	})

	// The arm's smoke: one repeat of `readHarnessSmoke` timed calls at depth 12, whole on the real file,
	// with no bar.
	it(
		'answers LEARN_HARNESS_SMOKE judge calls whole on the graphics half at 128 tokens and depth 12, and times each',
		{ timeout: 290_000 },
		async () => {
			const calls = readHarnessSmoke()
			const started = performance.now()
			const reply: unknown = await callHarnessPage(
				requireValue(held.host, 'the page host'),
				'readPageJudge',
				{
					url: requireValue(held.served, 'the served file').url,
					limit: 128,
					depth: 12,
					readme: requireValue(held.readme, 'the model card'),
					repeats: 1,
					calls,
				},
				280_000,
			)
			const elapsed = performance.now() - started
			const repeats = requireValue(
				parseNumberLists(Reflect.get(Object(reply), 'repeats')),
				'the judge repeat',
			)
			const adapter = parsePageAdapter(Reflect.get(Object(reply), 'adapter'))
			console.info(
				`smoke, judge on ${JSON.stringify(adapter)}: timed calls ${repeats
					.flat()
					.map((time) => time.toFixed(1))
					.join(
						', ',
					)} ms; the repeat whole, with its load and two untimed calls, ${(elapsed / 1000).toFixed(1)} s`,
			)
			expect(adapter?.fallback).toBe(false)
			expect(repeats.map((times) => times.length)).toStrictEqual([calls])
		},
	)

	it(
		'answers one judge call at 128 tokens and depth 12 on the graphics half with the slowest of three p50s within 450 ms, and slower at depth 24',
		{ timeout: 600_000 },
		async () => {
			const readings: Array<readonly number[]> = []
			const adapters: unknown[] = []
			for (const depth of [12, 24]) {
				const reply: unknown = await callHarnessPage(
					requireValue(held.host, 'the page host'),
					'readPageJudge',
					{
						url: requireValue(held.served, 'the served file').url,
						limit: 128,
						depth,
						readme: requireValue(held.readme, 'the model card'),
						repeats: 3,
						calls: 41,
					},
					280_000,
				)
				const repeats = requireValue(
					parseNumberLists(Reflect.get(Object(reply), 'repeats')),
					`the judge repeats at depth ${depth}`,
				)
				readings.push(repeats.map((calls) => computeMedian(calls)))
				adapters.push(parsePageAdapter(Reflect.get(Object(reply), 'adapter')))
			}
			const [shallow = [], deep = []] = readings
			expect(adapters).toMatchObject([{ fallback: false }, { fallback: false }])
			console.info(
				`judge p50s on the graphics half: depth 12 ${shallow.join(', ')} ms; depth 24 ${deep.join(', ')} ms`,
			)
			expect(shallow).toHaveLength(3)
			expect(Math.max(...shallow)).toBeLessThanOrEqual(450)
			expect(Math.max(...deep)).toBeGreaterThan(Math.max(...shallow))
		},
	)
})

describe('harness kernels page', () => {
	const held: { host?: HarnessPage } = {}

	beforeAll(async () => {
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
	})

	// The arm's smoke: every format's multiply at 1 and 64 tokens over `readHarnessSmoke` repeats, whole,
	// with no order between the counts asserted.
	it(
		'times each format’s multiply whole at 1 and 64 tokens over LEARN_HARNESS_SMOKE repeats on the CPU and on the graphics device',
		{ timeout: 290_000 },
		async () => {
			const started = performance.now()
			const reply: unknown = await callHarnessPage(
				requireValue(held.host, 'the page host'),
				'readPageKernels',
				{ counts: [1, 64], repeats: readHarnessSmoke() },
				280_000,
			)
			const elapsed = performance.now() - started
			const rows = requireValue(parseKernelRows(reply), 'the kernel rows')
			const adapter = parsePageAdapter(Reflect.get(Object(reply), 'adapter'))
			console.info(
				`smoke, kernels on ${JSON.stringify(adapter)}: ${rows.length} rows in ${(elapsed / 1000).toFixed(1)} s; ${rows.map((row) => `${row.side} ${row.format} at ${row.count} ${summarizeSpread(row.times).median.toFixed(3)} ms`).join(', ')}`,
			)
			expect(adapter?.fallback).toBe(false)
			expect(
				new Set(rows.filter((row) => row.side === 'graphics').map((row) => row.format)),
			).toStrictEqual(new Set(['F32', 'BF16', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K']))
			expect(
				new Set(rows.filter((row) => row.side === 'cpu').map((row) => row.format)),
			).toStrictEqual(new Set(['F32', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K']))
		},
	)

	it(
		'times each format’s multiply at 1 and 64 tokens on the CPU and on the graphics device, the larger count the slower on the CPU',
		{ timeout: 290_000 },
		async () => {
			const reply: unknown = await callHarnessPage(
				requireValue(held.host, 'the page host'),
				'readPageKernels',
				{ counts: [1, 64], repeats: 9 },
				280_000,
			)
			const rows = requireValue(parseKernelRows(reply), 'the kernel rows')
			const adapter = parsePageAdapter(Reflect.get(Object(reply), 'adapter'))
			console.info(`kernels on ${JSON.stringify(adapter)}`)
			expect(adapter?.fallback).toBe(false)
			for (const row of rows) {
				console.info(
					`${row.side} ${row.format} ${row.rows}x${row.columns} at ${row.count}: median ${summarizeSpread(row.times).median.toFixed(3)} ms`,
				)
			}
			expect(
				new Set(rows.filter((row) => row.side === 'graphics').map((row) => row.format)),
			).toStrictEqual(new Set(['F32', 'BF16', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K']))
			expect(
				new Set(rows.filter((row) => row.side === 'cpu').map((row) => row.format)),
			).toStrictEqual(new Set(['F32', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K']))
			for (const row of rows.filter((entry) => entry.side === 'cpu' && entry.count === 64)) {
				const one = requireValue(
					rows.find(
						(entry) =>
							entry.side === row.side &&
							entry.format === row.format &&
							entry.rows === row.rows &&
							entry.columns === row.columns &&
							entry.count === 1,
					),
					'the 1-token row',
				)
				expect(summarizeSpread(row.times).median).toBeGreaterThan(summarizeSpread(one.times).median)
			}
		},
	)
})

describe('harness compressed page', () => {
	const held: { host?: HarnessPage } = {}

	beforeAll(async () => {
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
	})

	it.for(OLLAMA_MODELS.map((model) => [model.name, model.path] as const))(
		'generates SmolLM2-135M-Instruct’s %s file in the page to Node’s strict tokens on the CPU half, and reads it on the graphics half',
		{ timeout: 290_000 },
		async ([, path]) => {
			const source = await createFileSource(path)
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const [prompt = [], other = []] = HARNESS_PROMPTS.map((entry) => [
				...tokenizer.encode(renderSmolPrompt(entry.question, 'Amber 00')),
			])
			const node = await createBackbone(source, {
				executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
				strict: true,
				limit: HARNESS_LIMIT,
			})
			const expected: number[] = []
			const unexpected: number[] = []
			try {
				for await (const token of node.generate(prompt, { limit: HARNESS_DECODE }))
					expected.push(token)
				for await (const token of node.generate(other, { limit: HARNESS_DECODE }))
					unexpected.push(token)
			} finally {
				await node.destroy()
			}
			const served = await serveModelFile(source)
			try {
				const host = requireValue(held.host, 'the page host')
				const input = {
					url: served.url,
					limit: HARNESS_LIMIT,
					prompt,
					tokens: HARNESS_DECODE,
					workers: HARNESS_WORKERS,
				}
				const cpu = requireValue(
					parseGenerationReply(
						await callHarnessPage(
							host,
							'readPageGeneration',
							{ ...input, graphics: false, strict: true },
							120_000,
						),
					),
					'the page’s CPU generation',
				)
				const graphics = requireValue(
					parseGenerationReply(
						await callHarnessPage(
							host,
							'readPageGeneration',
							{ ...input, graphics: true, strict: false },
							120_000,
						),
					),
					'the page’s graphics generation',
				)
				console.info(
					`${path}: CPU ${cpu.rate.toFixed(1)} tokens/s, first ${cpu.first.toFixed(1)} ms; graphics on ${JSON.stringify(graphics.adapter)} ${graphics.rate.toFixed(1)} tokens/s, first ${graphics.first.toFixed(1)} ms`,
				)
				expect(cpu.tokens).toStrictEqual(expected)
				expect(cpu.tokens).not.toStrictEqual(unexpected)
				expect(graphics.adapter?.fallback).toBe(false)
				expect(graphics.tokens).toHaveLength(expected.length)
			} finally {
				await served.destroy()
			}
		},
	)
})

describe('harness rehearsal', () => {
	const held: {
		host?: HarnessPage
		served?: { readonly url: string; readonly destroy: () => Promise<void> }
	} = {}

	beforeAll(async () => {
		held.served = await serveModelFile(new MemorySource(buildTinyHybridBase()))
		held.host = await openHarnessPage({ switched: true, timeout: 120_000 })
	}, 180_000)

	afterAll(async () => {
		await held.host?.destroy()
		await held.served?.destroy()
	})

	it(
		'runs the agreement arm whole over the sealed set’s scenario count on a tiny base',
		{ timeout: 290_000 },
		async () => {
			const replay = await readAgreementReplay()
			const { criteria, continuations } = replay.recording
			const tokenizer = createTokenizer(
				(await readGGUF(await createFileSource(join(QWEN35_ROOT, 'model.gguf')))).metadata,
			)
			const ids = [
				...selectAgreementPart(criteria, continuations, 'first'),
				...selectAgreementPart(criteria, continuations, 'second'),
			]
			const requests = fitAgreementRequests(
				buildAgreementRequests(replay, ids, tokenizer, 248_320),
				TINY_HYBRID_ARCHITECTURE.vocabulary,
				TINY_HYBRID_LIMIT,
			)
			const started = performance.now()
			const reply = requireValue(
				parseAgreementReply(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageAgreement',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: TINY_HYBRID_LIMIT,
							requests,
						},
						280_000,
					),
				),
				'the rehearsal’s agreement read',
			)
			console.info(
				`rehearsal agreement: ${reply.rows.readings.size} scenarios in ${((performance.now() - started) / 1000).toFixed(1)} s, the page's read ${(reply.read / 1000).toFixed(1)} s`,
			)
			expect(reply.rows.readings.size).toBe(ids.length)
		},
	)

	it(
		'runs the speed arm whole over the interleaved rounds on a tiny base',
		{ timeout: 290_000 },
		async () => {
			const started = performance.now()
			const rows = requireValue(
				parseSpeedRows(
					await callHarnessPage(
						requireValue(held.host, 'the page host'),
						'readPageSpeed',
						{
							url: requireValue(held.served, 'the served file').url,
							limit: TINY_HYBRID_LIMIT,
							rounds: HARNESS_ROUNDS,
							prompts: HARNESS_PROMPTS.map((_, index) => [1 + index, 2, 3]),
							prefill: Array.from({ length: 16 }, (_, index) => 1 + (index % 8)),
							decode: 8,
							workers: HARNESS_WORKERS,
						},
						280_000,
					),
				),
				'the rehearsal’s speed rows',
			)
			console.info(
				`rehearsal speed: ${rows.length} rows in ${((performance.now() - started) / 1000).toFixed(1)} s`,
			)
			expect(rows).toHaveLength((HARNESS_ROUNDS + 1) * 3 * (1 + 2 * HARNESS_PROMPTS.length))
		},
	)

	it(
		'runs the judge arm whole over its three repeats on a tiny base',
		{ timeout: 290_000 },
		async () => {
			const started = performance.now()
			const repeats = requireValue(
				parseNumberLists(
					Reflect.get(
						Object(
							await callHarnessPage(
								requireValue(held.host, 'the page host'),
								'readPageJudge',
								{
									url: requireValue(held.served, 'the served file').url,
									limit: 8,
									depth: 1,
									readme: 'One two three four five six seven eight nine ten eleven twelve.',
									repeats: 3,
									calls: 41,
								},
								280_000,
							),
						),
						'repeats',
					),
				),
				'the rehearsal’s judge repeats',
			)
			console.info(
				`rehearsal judge: ${repeats.length} repeats in ${((performance.now() - started) / 1000).toFixed(1)} s`,
			)
			expect(repeats.map((calls) => calls.length)).toStrictEqual([41, 41, 41])
		},
	)
})
