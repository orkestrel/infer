import type { StudyDefinition } from '@orkestrel/study'
import type { StudyAgreementPools } from '../../studies/generation/index.js'
import type { StudyGenerationSeries } from '../setupStudy.js'
import { isRecord, seededRandom } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	computeTopK,
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	MemorySource,
	readGGUFHeader,
	readMetadataIntegers,
	TOKEN_TYPES,
} from '@src/core'
import { StudyGenerationDaemon } from '../../studies/generation/daemons/StudyGenerationDaemon.js'
import {
	StudyAgreementReader,
	StudyGenerationAdapter,
	buildStudyAgreementDeclaration,
	buildStudyAgreementSet,
	buildStudyAgreementVocabulary,
	collectStudyAgreementPools,
	collectStudyAgreementRecording,
	collectStudyAgreementRows,
	collectStudyAgreementSilent,
	computeStudyAgreementStratum,
	computeStudyAgreementTokens,
	countStudyAgreementDecisive,
	extractStudyGuideBlocks,
	findStudyAgreementChoice,
	matchesStudyAgreementPrinted,
	readStudyAgreementClean,
	flipStudyAgreementBit,
	isStudyAgreementContinuation,
	isStudyAgreementReading,
	judgeStudyAgreement,
	judgeStudyAgreementPrompt,
	judgeStudyAgreementStratum,
	mapStudyAgreementTokens,
	matchesStudyGenerationPlacement,
	parseStudyAgreementEntry,
	parseStudyAgreementReplay,
	readStudyAgreementContinuation,
	renderStudyAgreementEntry,
	renderStudyAgreementReplay,
	extractStudyAgreementSupplement,
	extractStudyGenerationPlacement,
	filterStudyAgreementPool,
	readStudyAgreementSize,
	selectStudyAgreementScenarios,
	shuffleStudyItems,
} from '../../studies/generation/index.js'
import { buildTinyChatBase } from '../setup.js'
import {
	STUDY_AGREEMENT_ASSERTION,
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_DECISIVE,
	STUDY_AGREEMENT_DEFINITION,
	STUDY_AGREEMENT_MAIN,
	STUDY_AGREEMENT_RESERVE,
	STUDY_AGREEMENT_SCENARIOS,
	STUDY_GENERATION_BOUNDS,
	STUDY_GENERATION_FLIP,
	buildStudyAgreementContinuation,
	buildStudyAgreementDraw,
	buildStudyAgreementEvidence,
	buildStudyGenerationManifest,
	buildStudyGenerationProfile,
	buildStudyGenerationRubric,
	createStudyGenerationFixture,
	executeStudyGenerationSeries,
	readStudyGenerationRow,
	writeStudyGenerationStore,
} from '../setupStudy.js'

describe('the reserve rule', () => {
	it('reads the main scenarios alone when they reach the decisive floor', () => {
		const continuations = new Map(
			STUDY_AGREEMENT_MAIN.map(
				(id) => [id, buildStudyAgreementContinuation(STUDY_AGREEMENT_DECISIVE)] as const,
			),
		)
		expect(selectStudyAgreementScenarios(STUDY_AGREEMENT_ASSERTION, continuations)).toEqual({
			scenarios: STUDY_AGREEMENT_MAIN,
			missing: [],
			decisive: 512,
			positions: 512,
		})
	})

	it('draws reserve scenarios in order only until the floor is reached', () => {
		const sparse = Array.from({ length: 32 }, (_, position) => (position < 20 ? 2 : 0.5))
		const continuations = new Map(
			[...STUDY_AGREEMENT_MAIN, ...STUDY_AGREEMENT_RESERVE].map(
				(id) => [id, buildStudyAgreementContinuation(sparse)] as const,
			),
		)
		const selection = selectStudyAgreementScenarios(STUDY_AGREEMENT_ASSERTION, continuations)
		expect(selection.scenarios).toEqual([
			...STUDY_AGREEMENT_MAIN,
			'reserve-0',
			'reserve-1',
			'reserve-2',
			'reserve-3',
		])
		expect(selection.decisive).toBe(400)
	})

	it('draws the whole reserve, and stays under the floor, when the reserve falls short', () => {
		const few = Array.from({ length: 32 }, (_, position) => (position < 4 ? 2 : 0.5))
		const continuations = new Map(
			[...STUDY_AGREEMENT_MAIN, ...STUDY_AGREEMENT_RESERVE].map(
				(id) => [id, buildStudyAgreementContinuation(few)] as const,
			),
		)
		const selection = selectStudyAgreementScenarios(STUDY_AGREEMENT_ASSERTION, continuations)
		expect(selection.scenarios).toEqual([...STUDY_AGREEMENT_MAIN, ...STUDY_AGREEMENT_RESERVE])
		expect(selection.decisive).toBe(96)
	})

	it('names a selected scenario no continuation answers as missing', () => {
		const full = new Map(
			STUDY_AGREEMENT_MAIN.slice(1).map(
				(id) => [id, buildStudyAgreementContinuation(STUDY_AGREEMENT_DECISIVE)] as const,
			),
		)
		expect(selectStudyAgreementScenarios(STUDY_AGREEMENT_ASSERTION, full).missing).toEqual([
			'main-0',
		])
		const short = new Map(
			STUDY_AGREEMENT_MAIN.slice(1).map(
				(id) => [id, buildStudyAgreementContinuation([2, 2, 0.5])] as const,
			),
		)
		expect(selectStudyAgreementScenarios(STUDY_AGREEMENT_ASSERTION, short).missing).toEqual([
			'main-0',
			...STUDY_AGREEMENT_RESERVE,
		])
	})
})

describe('a stratum reading', () => {
	it('keeps a scenario whose read retained a harness fault apart from every count', () => {
		const continuations = new Map([
			['main-0', buildStudyAgreementContinuation([2, 2])],
			['main-1', buildStudyAgreementContinuation([2, 2])],
		])
		const readings = new Map([['main-0', { prompt: 4, tokens: [0, 1], picks: [0, 1, 9] }]])
		const assertion = { ...STUDY_AGREEMENT_ASSERTION, main: ['main-0', 'main-1'], reserve: [] }
		expect(
			computeStudyAgreementStratum(assertion, continuations, readings, new Set(['main-1'])),
		).toMatchObject({ missing: [], harness: ['main-1'], positions: 2, decisive: 2, settled: 2 })
		expect(computeStudyAgreementStratum(assertion, continuations, readings)).toMatchObject({
			missing: ['main-1'],
			harness: [],
		})
	})

	it('compares learn’s pick at the same position, and the shifted control one position later', () => {
		const continuations = new Map([['main-0', buildStudyAgreementContinuation([2, 2, 0.5, 2])]])
		const readings = new Map([
			['main-0', { prompt: 4, tokens: [0, 1, 2, 3], picks: [0, 1, 7, 3, 9] }],
		])
		const assertion = { ...STUDY_AGREEMENT_ASSERTION, main: ['main-0'], reserve: [] }
		expect(computeStudyAgreementStratum(assertion, continuations, readings)).toMatchObject({
			positions: 4,
			agreed: 3,
			decisive: 3,
			settled: 3,
		})
		expect(
			computeStudyAgreementStratum({ ...assertion, shift: 1 }, continuations, readings),
		).toMatchObject({ positions: 4, agreed: 0, decisive: 3, settled: 0 })
	})
})

describe('an agreement judgment', () => {
	const manifest = buildStudyGenerationManifest(
		STUDY_AGREEMENT_DEFINITION,
		STUDY_AGREEMENT_SCENARIOS,
		STUDY_GENERATION_BOUNDS,
	)
	const anchor = manifest.schedule.find((trial) => trial.scenario === 'main-0')

	it.each([
		[
			'every decisive position agrees',
			[],
			'achieved',
			'512 of 512 decisive positions agree (100.00%)',
		],
		[
			'two decisive misses leave 99.61%',
			[3, 9],
			'achieved',
			'510 of 512 decisive positions agree (99.61%)',
		],
		[
			'three decisive misses leave 99.41%',
			[3, 9, 17],
			'unsuccessful',
			'509 of 512 decisive positions agree (99.41%)',
		],
	] as const)('reads the bar when %s', (_, misses, verdict, reason) => {
		if (anchor === undefined) throw new Error('No anchor trial')
		const evidence = Object.fromEntries(
			manifest.schedule.map((trial) => [
				trial.id,
				buildStudyAgreementEvidence(
					STUDY_AGREEMENT_DECISIVE,
					trial.scenario === 'main-0' ? misses : [],
				),
			]),
		)
		const judgment = judgeStudyAgreement(
			{
				trial: anchor,
				criterion: STUDY_AGREEMENT_BAR,
				attempt: undefined,
				evidence: evidence[anchor.id] ?? [],
			},
			{ manifest, evidence },
		)
		expect(judgment.verdict).toBe(verdict)
		expect(judgment.reason).toContain(reason)
		expect(judgment.references).toEqual([{ file: 'evidence', row: 0 }])
	})

	it.each([
		[
			'refuses the shifted-position control',
			{ shift: 1 },
			'learn',
			STUDY_AGREEMENT_DECISIVE,
			'unsuccessful',
		],
		['leaves a bar short of the floor unknown', {}, 'learn', [2, 2, 0.5], 'unknown'],
		[
			'achieves the floor over the main scenarios',
			{},
			'ollama',
			STUDY_AGREEMENT_DECISIVE,
			'achieved',
		],
		['fails a floor the reserve cannot reach', {}, 'ollama', [2, 2, 0.5], 'unsuccessful'],
	] as const)('judges a criterion and %s', (_, change, goal, margins, verdict) => {
		if (anchor === undefined) throw new Error('No anchor trial')
		const evidence = Object.fromEntries(
			manifest.schedule.map((trial) => [trial.id, buildStudyAgreementEvidence(margins)]),
		)
		const criterion = {
			...STUDY_AGREEMENT_BAR,
			goal,
			assertion: { ...STUDY_AGREEMENT_ASSERTION, ...change },
		}
		expect(
			judgeStudyAgreement(
				{ trial: anchor, criterion, attempt: undefined, evidence: evidence[anchor.id] ?? [] },
				{ manifest, evidence },
			).verdict,
		).toBe(verdict)
	})

	it.each([
		[
			'retains a continuation',
			'ollama',
			[],
			'achieved',
			'32 positions emitted, 32 before a merged entry, 32 of them decisive',
		],
		[
			'agrees at every decisive position',
			'learn',
			[],
			'achieved',
			'32 of 32 decisive positions agree',
		],
		[
			'misses one decisive position',
			'learn',
			[7],
			'unsuccessful',
			'31 of 32 decisive positions agree',
		],
	] as const)('judges a prompt that %s', (_, goal, misses, verdict, reason) => {
		if (anchor === undefined) throw new Error('No anchor trial')
		const evidence = buildStudyAgreementEvidence(STUDY_AGREEMENT_DECISIVE, misses)
		const judgment = judgeStudyAgreement(
			{
				trial: anchor,
				criterion: { ...STUDY_AGREEMENT_BAR, goal, assertion: { stratum: 'prose' } },
				attempt: undefined,
				evidence,
			},
			{ manifest, evidence: { [anchor.id]: evidence } },
		)
		expect([judgment.verdict, judgment.reason.includes(reason)]).toEqual([verdict, true])
		expect(
			judgeStudyAgreementPrompt({
				trial: anchor,
				criterion: { ...STUDY_AGREEMENT_BAR, goal, assertion: { stratum: 'prose' } },
				attempt: undefined,
				evidence: [],
			}).verdict,
		).toBe('unknown')
	})

	it('leaves a floor with no retained continuation unknown', () => {
		if (anchor === undefined) throw new Error('No anchor trial')
		const criterion = { ...STUDY_AGREEMENT_BAR, goal: 'ollama' }
		expect(
			judgeStudyAgreement(
				{ trial: anchor, criterion, attempt: undefined, evidence: [] },
				{ manifest, evidence: {} },
			).verdict,
		).toBe('unknown')
	})
})

describe('reading Ollama’s reply', () => {
	const reply = {
		model: 'learn-smollm2:135m-instruct',
		response: ' Paris',
		done: true,
		done_reason: 'length',
		prompt_eval_count: 5,
		eval_count: 1,
		logprobs: [
			{
				token: ' Paris',
				logprob: -0.7580788135528564,
				bytes: [32, 80, 97, 114, 105, 115],
				top_logprobs: [
					{ token: ' Paris', logprob: -0.7580788135528564, bytes: [32, 80, 97, 114, 105, 115] },
					{ token: ' the', logprob: -1.3184244632720947, bytes: [32, 116, 104, 101] },
				],
			},
		],
	}

	it('owns the entries a real reply carries, and refuses a malformed one', () => {
		const continuation = readStudyAgreementContinuation(reply)
		expect(isStudyAgreementContinuation(continuation)).toBe(true)
		expect(continuation.entries[0]?.top[1]?.bytes).toEqual([32, 116, 104, 101])
		expect(readStudyAgreementContinuation({ ...reply, logprobs: undefined }).entries).toEqual([])
		const [entry] = reply.logprobs
		const empty = readStudyAgreementContinuation({
			...reply,
			logprobs: [{ ...entry, top_logprobs: [{ token: '', logprob: -7.114431381225586 }] }],
		})
		expect(empty.entries[0]?.top).toEqual([{ bytes: [], logprob: -7.114431381225586 }])
		expect(() => readStudyAgreementContinuation({ ...reply, prompt_eval_count: '5' })).toThrow(
			/malformed/,
		)
		expect(() =>
			readStudyAgreementContinuation({ ...reply, logprobs: [{ bytes: [300], logprob: 0 }] }),
		).toThrow(/malformed/)
	})

	it('reads the entries before the first one Ollama merged, and counts the floor over them alone', () => {
		const merged = {
			prompt: 4,
			completion: 4,
			reason: 'length',
			entries: [
				{
					bytes: [33],
					logprob: 0,
					top: [
						{ bytes: [33], logprob: 0 },
						{ bytes: [34], logprob: -3 },
					],
				},
				{
					bytes: [60, 82],
					logprob: 0,
					top: [
						{ bytes: [82], logprob: 0 },
						{ bytes: [69], logprob: -3 },
					],
				},
				{
					bytes: [34],
					logprob: 0,
					top: [
						{ bytes: [34], logprob: 0 },
						{ bytes: [33], logprob: -3 },
					],
				},
			],
		}
		expect(readStudyAgreementClean(merged).map((entry) => entry.bytes)).toEqual([[33]])
		const vocabulary = new Map([
			['33', [33]],
			['34', [34]],
		])
		expect(computeStudyAgreementTokens(4, merged, vocabulary)).toEqual({
			success: true,
			value: [33],
		})
		expect(computeStudyAgreementTokens(5, merged, vocabulary)).toEqual({
			success: false,
			error: 'Learn reads 5 prompt tokens where Ollama evaluated 4',
		})
		expect(countStudyAgreementDecisive(['merged'], new Map([['merged', merged]]))).toBe(1)
	})

	it.each([
		[
			'stops before a merged non-ASCII entry, whose bytes carry the end of a character begun a token earlier',
			[
				[[72], [72]],
				[[0xe2, 0x80, 0x94], [0x94]],
				[[33], [33]],
			],
			1,
		],
		[
			'stops before a merged stop prefix, whose bytes carry the held-back `<` ahead of its own',
			[
				[[72], [72]],
				[[105], [105]],
				[[60, 124], [124]],
			],
			2,
		],
		[
			'reads a clean run whole',
			[
				[[72], [72]],
				[
					[0xe2, 0x80, 0x94],
					[0xe2, 0x80, 0x94],
				],
				[[33], [33]],
			],
			3,
		],
		['reads an entry that reports no alternative as merged', [[[72], undefined]], 0],
	] as const)('reads the clean entries of a reply and %s', (_, rows, clean) => {
		const entries = rows.map(([bytes, top]) => ({
			bytes,
			logprob: 0,
			top: top === undefined ? [] : [{ bytes: top, logprob: 0 }],
		}))
		expect(readStudyAgreementClean({ prompt: 3, reason: 'length', entries })).toEqual(
			entries.slice(0, clean),
		)
	})

	it('maps tokens to learn’s ids by their bytes, and refuses a missing or ambiguous match', () => {
		const vocabulary = new Map([
			['33', [33]],
			['34', [34, 35]],
		])
		expect(mapStudyAgreementTokens([{ bytes: [33] }], vocabulary)).toEqual([33])
		expect(() => mapStudyAgreementTokens([{ bytes: [33] }, { bytes: [99] }], vocabulary)).toThrow(
			'position 1 maps to 0',
		)
		expect(() => mapStudyAgreementTokens([{ bytes: [34] }], vocabulary)).toThrow(
			'position 0 maps to 2',
		)
	})
})

describe('a zero-byte alternative', () => {
	const header = readGGUFHeader(buildTinyChatBase())
	const tokenizer = createTokenizer(header.metadata)
	const vocabulary = buildStudyAgreementVocabulary(tokenizer, 266)
	const types = requireValue(
		readMetadataIntegers(header.metadata, 'tokenizer.ggml.token_type'),
		'the token types',
	)
	const controls = new Set(types.flatMap((type, id) => (type === TOKEN_TYPES.control ? [id] : [])))
	const silent = collectStudyAgreementSilent(tokenizer, 266, controls)
	const line = requireValue(vocabulary.get('10')?.[0], 'the line break’s token')
	const space = requireValue(vocabulary.get('32')?.[0], 'the space’s token')
	const hash = requireValue(vocabulary.get('35')?.[0], 'the number sign’s token')
	const letter = requireValue(vocabulary.get('83')?.[0], 'the letter S’s token')
	const lead = requireValue(vocabulary.get('195')?.[0], 'the token of the lead byte 195')
	// Ollama's alternatives at q6_K sealed-229 position 3: a line break, one zero-byte entry, a space,
	// and two words.
	const entry = {
		bytes: [10],
		logprob: -1.397,
		top: [
			{ bytes: [10], logprob: -1.397 },
			{ bytes: [], logprob: -1.467 },
			{ bytes: [32], logprob: -2.363 },
			{ bytes: [32, 83, 116, 97, 121], logprob: -3.971 },
			{ bytes: [32, 35], logprob: -4.069 },
		],
	}

	it('reads a complete leading character as printed, and a partial or absent one as silent', () => {
		expect(
			[[32, 195], [227, 129, 130], [97], [195], [129], [240, 159], []].map((bytes) =>
				matchesStudyAgreementPrinted(bytes),
			),
		).toEqual([true, true, true, false, false, false, false])
	})

	it('collects each control token and each token that opens inside a character as silent', () => {
		expect([264, 265, lead, line, space, letter].map((id) => silent.has(id))).toEqual([
			true,
			true,
			true,
			false,
			false,
			false,
		])
	})

	it('matches a silent pick to the one zero-byte alternative while learn ranks no other silent token', () => {
		expect(
			findStudyAgreementChoice(entry, [265, line, space, hash, letter], tokenizer, silent),
		).toEqual({ bytes: [], logprob: -1.467 })
	})

	it('matches a pick with bytes by its bytes alone, and never to the zero-byte alternative', () => {
		expect(
			findStudyAgreementChoice(entry, [line, 265, space, hash, letter], tokenizer, silent),
		).toEqual({ bytes: [10], logprob: -1.397 })
		expect(
			findStudyAgreementChoice(entry, [letter, 265, line, space, hash], tokenizer, silent),
		).toBeUndefined()
	})

	it('never matches a zero-byte alternative that may stand for another silent token learn ranks', () => {
		expect(
			findStudyAgreementChoice(entry, [265, 264, line, space, hash], tokenizer, silent),
		).toBeUndefined()
		expect(
			findStudyAgreementChoice(entry, [265, line, lead, space, hash], tokenizer, silent),
		).toBeUndefined()
		expect(
			findStudyAgreementChoice(entry, [265, line, space, hash, 264], tokenizer, silent),
		).toBeUndefined()
	})

	it('never matches a silent pick where Ollama lists two zero-byte alternatives or none', () => {
		const ranked = [265, line, space, hash, letter]
		const twice = { ...entry, top: [...entry.top.slice(0, 4), { bytes: [], logprob: -4.069 }] }
		const none = { ...entry, top: entry.top.filter((choice) => choice.bytes.length > 0) }
		expect(findStudyAgreementChoice(twice, ranked, tokenizer, silent)).toBeUndefined()
		expect(findStudyAgreementChoice(none, ranked, tokenizer, silent)).toBeUndefined()
	})

	it('never matches where learn ranks fewer choices than Ollama lists', () => {
		expect(findStudyAgreementChoice(entry, [265, line], tokenizer, silent)).toBeUndefined()
		expect(findStudyAgreementChoice(entry, [], tokenizer, silent)).toBeUndefined()
	})
})

describe('the planted weight fault', () => {
	it('flips one bit of one F32 element in a copy, and refuses a target it cannot flip', () => {
		const bytes = buildTinyChatBase()
		const header = readGGUFHeader(bytes)
		const before = bytes.slice()
		const base = flipStudyAgreementBit(bytes, header, { ...STUDY_GENERATION_FLIP, bit: 31 })
		expect(base.fault.after).toBe(-base.fault.before)
		expect(bytes).toEqual(before)
		expect(base.bytes).not.toEqual(before)
		for (const flip of [
			{ tensor: 'missing.weight', element: 0, bit: 0 },
			{ tensor: 'output_norm.weight', element: 1_000_000, bit: 0 },
			{ ...STUDY_GENERATION_FLIP, element: STUDY_GENERATION_FLIP.element + 1 },
		])
			expect(() => flipStudyAgreementBit(bytes, header, flip)).toThrow(
				expect.objectContaining({ code: 'CONFIG' }),
			)
	})
})

describe('an agreement series over the protocol fixture and the tiny chat base', () => {
	const prompts = [
		'Refund my order',
		'The parcel left on Monday and',
		'Ship it to the depot',
		'Count this prompt wrong',
	]
	const scenarios = prompts.map((prompt, index) => ({
		id: `fixture-${index}`,
		goals: [
			{ id: 'ollama', input: { prompt } },
			{ id: 'learn', input: {} },
		],
	}))
	const definition: StudyDefinition = {
		...STUDY_AGREEMENT_DEFINITION,
		arms: ['learn', 'flipped'],
		order: [['learn', 'flipped']],
		scenarios: scenarios.map((scenario) => scenario.id),
	}
	const scratch = createScratch({ prefix: 'learn-study-agreement-' })
	const runs: { series?: StudyGenerationSeries; refused?: StudyGenerationSeries } = {}
	const tables: { vocabulary?: ReadonlyMap<string, readonly number[]> } = {}

	beforeAll(async () => {
		const { store, digest } = writeStudyGenerationStore(scratch.path)
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 2048,
		})
		tables.vocabulary = buildStudyAgreementVocabulary(
			backbone.tokenizer,
			backbone.architecture.vocabulary,
		)
		const fixture = await createStudyGenerationFixture(backbone, {
			plants: new Map([['Ship it', { position: 5, token: 72 }]]),
			miscount: 'Count this prompt wrong',
		})
		const placed = await createStudyGenerationFixture(backbone, { vram: 1 })
		try {
			runs.series = await executeStudyGenerationSeries({
				profile: buildStudyGenerationProfile({
					url: fixture.url,
					store,
					digest,
					flip: STUDY_GENERATION_FLIP,
				}),
				definition,
				scenarios,
				directory: join(scratch.path, 'agreement'),
			})
			runs.refused = await executeStudyGenerationSeries({
				profile: buildStudyGenerationProfile({
					url: placed.url,
					store,
					digest,
					flip: STUDY_GENERATION_FLIP,
				}),
				definition: {
					...definition,
					arms: ['learn'],
					order: [['learn']],
					scenarios: ['fixture-0'],
				},
				scenarios: scenarios.slice(0, 1),
				directory: join(scratch.path, 'placed'),
			})
		} finally {
			await fixture.destroy()
			await placed.destroy()
			await backbone.destroy()
		}
	}, 120_000)

	afterAll(() => destroyScratch(scratch))

	it('retains Ollama’s continuation, a CPU placement, and learn’s read on every trial', () => {
		const { series } = runs
		const { vocabulary } = tables
		if (series === undefined || vocabulary === undefined) throw new Error('The series did not run')
		expect(series.result.attempts.map((attempt) => attempt.failure)).toEqual(
			series.result.manifest.schedule.map(() => undefined),
		)
		const read = series.result.manifest.schedule.filter((trial) => trial.scenario !== 'fixture-3')
		expect(read).toHaveLength(6)
		for (const trial of read) {
			const continuation = readStudyGenerationRow(series.evidence, trial, 'continuation', 'ollama')
			const reading = readStudyGenerationRow(series.evidence, trial, 'reading', 'learn')
			if (!isStudyAgreementContinuation(continuation) || !isStudyAgreementReading(reading))
				throw new Error(`Trial ${trial.id} retained no continuation and reading`)
			expect(readStudyGenerationRow(series.evidence, trial, 'placement', 'ollama')).toEqual({
				models: [{ name: 'learn-tiny:chat', vram: 0 }],
			})
			expect(reading.prompt).toBe(continuation.prompt)
			expect(reading.tokens).toEqual(mapStudyAgreementTokens(continuation.entries, vocabulary))
			expect(reading.picks).toHaveLength(reading.tokens.length + 1)
		}
	})

	it('reads learn’s forced picks equal to its own greedy generation, apart from the planted position', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const misses = series.result.manifest.schedule
			.filter((trial) => trial.arm === 'learn')
			.map((trial) => {
				const reading = readStudyGenerationRow(series.evidence, trial, 'reading', 'learn')
				return isStudyAgreementReading(reading)
					? reading.tokens.flatMap((token, position) =>
							reading.picks[position] === token ? [] : [position],
						)
					: undefined
			})
		expect(misses).toEqual([[], [], [5], undefined])
	})

	it('keeps a prompt whose count differs from Ollama’s apart, as a harness fault the trial survives', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const trial = series.result.manifest.schedule.find(
			(entry) => entry.scenario === 'fixture-3' && entry.arm === 'learn',
		)
		if (trial === undefined) throw new Error('No miscounted trial')
		const harness = readStudyGenerationRow(series.evidence, trial, 'harness', 'learn')
		expect(harness).toEqual({
			reason: expect.stringMatching(/^Learn reads \d+ prompt tokens where Ollama evaluated \d+$/),
		})
		const [judgment] = new StudyGenerationAdapter().grade({
			manifest: series.result.manifest,
			rubric: buildStudyGenerationRubric([
				{
					...STUDY_AGREEMENT_BAR,
					id: 'fixture-3-read',
					scenario: 'fixture-3',
					assertion: { stratum: 'prose' },
				},
			]),
			attempts: series.result.attempts,
			evidence: series.evidence,
		})
		expect([judgment?.verdict, judgment?.reason.startsWith('harness fault: Learn reads')]).toEqual([
			'unknown',
			true,
		])
	})

	it('loads the flipped arm with its fault, which moves learn’s picks off Ollama’s tokens', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const flipped = series.result.manifest.schedule.filter((trial) => trial.arm === 'flipped')
		expect(
			flipped.map((trial) => readStudyGenerationRow(series.evidence, trial, 'fault', 'learn')),
		).toEqual(flipped.map(() => expect.objectContaining(STUDY_GENERATION_FLIP)))
		const misses = flipped.flatMap((trial) => {
			const reading = readStudyGenerationRow(series.evidence, trial, 'reading', 'learn')
			return isStudyAgreementReading(reading)
				? reading.tokens.filter((token, position) => reading.picks[position] !== token)
				: []
		})
		expect(misses.length).toBeGreaterThan(0)
	})

	it('grades a stratum criterion unknown while the fixture holds fewer decisive positions than the floor', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const judgments = new StudyGenerationAdapter().grade({
			manifest: series.result.manifest,
			rubric: buildStudyGenerationRubric([
				{
					...STUDY_AGREEMENT_BAR,
					scenario: 'fixture-0',
					assertion: {
						...STUDY_AGREEMENT_ASSERTION,
						main: ['fixture-0', 'fixture-1', 'fixture-2'],
						reserve: [],
					},
				},
			]),
			attempts: series.result.attempts,
			evidence: series.evidence,
		})
		expect(
			judgments.map((judgment) => [
				judgment.verdict,
				judgment.reason.startsWith('shift 0; prose:'),
			]),
		).toEqual([
			['unknown', true],
			['unknown', true],
		])
	})

	it('fails a trial whose model reports video memory, before learn reads', () => {
		const attempt = runs.refused?.result.attempts[0]
		expect(attempt?.failure?.message).toBe('The model is not loaded on the CPU alone')
		expect(attempt?.observations.map((observation) => observation.executed)).toEqual([true, false])
	})

	it('collects, outside Study, the reads the sessions retained, from the sealed result as a recording', async () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const recording = collectStudyAgreementRecording(
			[{ manifest: series.result.manifest, evidence: series.evidence }],
			buildStudyGenerationRubric([
				{
					...STUDY_AGREEMENT_BAR,
					scenario: 'fixture-0',
					assertion: {
						...STUDY_AGREEMENT_ASSERTION,
						main: ['fixture-0', 'fixture-1', 'fixture-2', 'fixture-3'],
						reserve: [],
					},
				},
			]),
			[],
		)
		expect([...recording.prompts.keys()]).toEqual(scenarios.map((scenario) => scenario.id))
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 2048,
		})
		try {
			const rows = await new StudyAgreementReader({ backbone, computeTopK }).collect(recording)
			const retained = series.result.manifest.schedule
				.filter((trial) => trial.arm === 'learn' && trial.scenario !== 'fixture-3')
				.map((trial) => [
					trial.scenario,
					readStudyGenerationRow(series.evidence, trial, 'reading', 'learn'),
				])
			expect([...rows.readings]).toEqual(retained)
			expect([...rows.harness]).toEqual(['fixture-3'])
		} finally {
			await backbone.destroy()
		}
	})

	it('renders the sealed series as a replay that parses to rows equal to the recording’s, and reads a changed log-probability apart', async () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const replay = {
			sources: [
				{
					result: series.result.manifest.id,
					seal: series.result.seal.id,
					date: series.result.manifest.created,
				},
			],
			recording: collectStudyAgreementRecording(
				[{ manifest: series.result.manifest, evidence: series.evidence }],
				buildStudyGenerationRubric([
					{
						...STUDY_AGREEMENT_BAR,
						scenario: 'fixture-0',
						assertion: {
							...STUDY_AGREEMENT_ASSERTION,
							main: ['fixture-0', 'fixture-1', 'fixture-2', 'fixture-3'],
							reserve: [],
						},
					},
				]),
				[],
			),
		}
		const text = renderStudyAgreementReplay(replay)
		const planted = text.replace(/=(-?[0-9][^ "]*)/, '=-12.5')
		expect(planted).not.toBe(text)
		const parsed = parseStudyAgreementReplay(text)
		const changed = parseStudyAgreementReplay(planted)
		if (parsed === undefined || changed === undefined)
			throw new Error('A rendered replay did not parse')
		expect(parsed.sources).toEqual(replay.sources)
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 2048,
		})
		try {
			const reader = new StudyAgreementReader({ backbone, computeTopK })
			const rows = await reader.collect(replay.recording)
			expect(await reader.collect(parsed.recording)).toEqual(rows)
			expect(await reader.collect(changed.recording)).not.toEqual(rows)
		} finally {
			await backbone.destroy()
		}
	})
})

describe('the replay text', () => {
	it.each([
		['a chosen token and its alternatives', '33=-0.1 33=-0.1 34=-2.5', true],
		['a token whose text is empty', '=-7.114431381225586 32=-0.2', true],
		['a byte past 255', '300=-0.1', false],
		['a log-probability that is not a number', '33=low', false],
		['a byte written with a leading zero', '033=-0.1', false],
		['no equals sign', '33', false],
		['no text', '', false],
	])('parses a position that holds %s only when the renderer writes it', (_, text, admitted) => {
		const entry = parseStudyAgreementEntry(text)
		expect(entry === undefined ? undefined : renderStudyAgreementEntry(entry)).toBe(
			admitted ? text : undefined,
		)
	})

	it('refuses a replay with a missing, malformed, or undeclared member', () => {
		const text = renderStudyAgreementReplay({
			sources: [{ result: 'a'.repeat(64), seal: 'b'.repeat(64), date: '2026-11-20T12:00:00.000Z' }],
			recording: {
				continuations: new Map([['main-0', buildStudyAgreementContinuation([2, 2])]]),
				prompts: new Map([['main-0', 'The capital of France is']]),
				criteria: [{ id: 'prose-bar', goal: 'learn', assertion: STUDY_AGREEMENT_ASSERTION }],
			},
		})
		expect(parseStudyAgreementReplay(text)?.recording.continuations.get('main-0')).toEqual(
			buildStudyAgreementContinuation([2, 2]),
		)
		expect(parseStudyAgreementReplay('{}')).toBeUndefined()
		expect(parseStudyAgreementReplay('not json')).toBeUndefined()
		expect(
			parseStudyAgreementReplay(text.replace('"version": "1"', '"version": "2"')),
		).toBeUndefined()
		expect(
			parseStudyAgreementReplay(text.replace('"sources"', '"extra": 1,\n\t"sources"')),
		).toBeUndefined()
		expect(
			parseStudyAgreementReplay(text.replace('"reason": "length"', '"reason": 7')),
		).toBeUndefined()
	})
})

describe('a recording for the forced read', () => {
	const supplements = ['supplement-0', 'supplement-1']
	const definition: StudyDefinition = {
		...STUDY_AGREEMENT_DEFINITION,
		scenarios: [...STUDY_AGREEMENT_SCENARIOS.map((scenario) => scenario.id), ...supplements],
	}
	const manifest = buildStudyGenerationManifest(
		definition,
		[
			...STUDY_AGREEMENT_SCENARIOS,
			...supplements.map((id) => ({
				id,
				goals: [
					{ id: 'ollama', input: { prompt: id } },
					{ id: 'learn', input: {} },
				],
			})),
		],
		STUDY_GENERATION_BOUNDS,
	)
	const evidence = Object.fromEntries(
		manifest.schedule.map((trial) => [
			trial.id,
			buildStudyAgreementEvidence(STUDY_AGREEMENT_DECISIVE),
		]),
	)
	const rubric = buildStudyGenerationRubric([
		STUDY_AGREEMENT_BAR,
		{
			...STUDY_AGREEMENT_BAR,
			id: 'code-bar',
			assertion: { ...STUDY_AGREEMENT_ASSERTION, stratum: 'code' },
		},
		{ ...STUDY_AGREEMENT_BAR, id: 'main-0-read', assertion: { stratum: 'prose' } },
	])

	it('draws each supplement into the reserve of the stratum it extends, after the sealed reserve', () => {
		const recording = collectStudyAgreementRecording([{ manifest, evidence }], rubric, [
			{ stratum: 'prose', scenarios: ['supplement-0'] },
			{ stratum: 'prose', scenarios: ['supplement-1'] },
		])
		expect(
			recording.criteria.map((criterion) => [criterion.id, criterion.assertion.reserve]),
		).toEqual([
			['prose-bar', [...STUDY_AGREEMENT_RESERVE, 'supplement-0', 'supplement-1']],
			['code-bar', STUDY_AGREEMENT_RESERVE],
		])
		expect(recording.continuations.size).toBe(26)
		expect(recording.prompts.get('supplement-1')).toBe('supplement-1')
	})

	it('reads a supplement’s single stratum from its rubric, and refuses a rubric of two', () => {
		const prose = buildStudyGenerationRubric([
			{ ...STUDY_AGREEMENT_BAR, id: 'b-read', scenario: 'b', assertion: { stratum: 'prose' } },
			{ ...STUDY_AGREEMENT_BAR, id: 'a-read', scenario: 'a', assertion: { stratum: 'prose' } },
		])
		const scenarios = ['b', 'a'].map((id) => ({ id, goals: [] }))
		expect(extractStudyAgreementSupplement({ scenarios }, prose)).toEqual({
			stratum: 'prose',
			scenarios: ['a', 'b'],
		})
		const mixed = buildStudyGenerationRubric([
			...prose.criteria,
			{ ...STUDY_AGREEMENT_BAR, id: 'c-read', scenario: 'c', assertion: { stratum: 'code' } },
		])
		expect(() => extractStudyAgreementSupplement({ scenarios }, mixed)).toThrow(
			'A supplement rubric assigns no single stratum',
		)
	})

	it('judges a stratum over an arm’s rows as the Study grade does', () => {
		const anchor = manifest.schedule.find((trial) => trial.scenario === 'main-0')
		if (anchor === undefined) throw new Error('No anchor trial')
		const recording = collectStudyAgreementRecording([{ manifest, evidence }], rubric, [])
		const rows = collectStudyAgreementRows({ manifest, evidence }, 'learn')
		const [criterion] = recording.criteria
		if (criterion === undefined) throw new Error('No stratum criterion')
		const graded = judgeStudyAgreement(
			{
				trial: anchor,
				criterion: STUDY_AGREEMENT_BAR,
				attempt: undefined,
				evidence: evidence[anchor.id] ?? [],
			},
			{ manifest, evidence },
		)
		expect(judgeStudyAgreementStratum(criterion, rows)).toEqual({
			verdict: graded.verdict,
			reason: graded.reason,
		})
		expect(graded.verdict).toBe('achieved')
		expect(judgeStudyAgreementStratum(criterion, { ...rows, readings: new Map() }).verdict).toBe(
			'unknown',
		)
	})
})

describe('the CPU-only placement', () => {
	it.each([
		['loads the model alone at no video memory', [{ name: 'model', size_vram: 0 }], true],
		['loads the model with video memory', [{ name: 'model', size_vram: 512 }], false],
		[
			'loads another model with video memory beside it',
			[
				{ name: 'model', size_vram: 0 },
				{ name: 'other', size_vram: 1 },
			],
			false,
		],
		['does not load the model', [{ name: 'other', size_vram: 0 }], false],
		['reports no size', [{ name: 'model' }], false],
		['lists no model', [], false],
	] as const)('reads a daemon that %s', (_, models, expected) => {
		expect(
			matchesStudyGenerationPlacement(extractStudyGenerationPlacement({ models }), 'model'),
		).toBe(expected)
	})

	it('reads a malformed reply as no placement', () => {
		expect(extractStudyGenerationPlacement({ models: 'none' })).toEqual([])
		expect(extractStudyGenerationPlacement(undefined)).toEqual([])
	})

	it.each([
		['the shared port', 'http://127.0.0.1:11434'],
		['a host other than the loopback address', 'http://localhost:11436'],
		['no explicit port', 'http://127.0.0.1'],
	])('refuses a daemon on %s', (_, url) => {
		expect(
			() =>
				new StudyGenerationDaemon({
					executable: 'ollama',
					url,
					store: 'tmp/studies/store',
					workspace: '.',
				}),
		).toThrow('is no dedicated loopback origin on a port other than 11434')
	})
})

describe('the set builders’ draws', () => {
	it('shuffles a list the same way for one seed, and another way for a moved seed', () => {
		const items = Array.from({ length: 40 }, (_, index) => `passage-${index}`)
		const once = shuffleStudyItems(items, seededRandom(7))
		expect(shuffleStudyItems(items, seededRandom(7))).toEqual(once)
		expect(once.toSorted()).toEqual(items.toSorted())
		expect(once).not.toEqual(items)
		expect(shuffleStudyItems(items, seededRandom(8))).not.toEqual(once)
		expect(items[0]).toBe('passage-0')
		expect(shuffleStudyItems([], seededRandom(7))).toEqual([])
		expect(shuffleStudyItems(['only'], seededRandom(7))).toEqual(['only'])
	})

	it('reads one draw per position after the first, from the last position down', () => {
		const draws = [0.99, 0, 0.5].values()
		expect(shuffleStudyItems(['a', 'b', 'c', 'd'], () => draws.next().value ?? 1)).toEqual([
			'c',
			'b',
			'a',
			'd',
		])
		expect(draws.next().done).toBe(true)
	})

	it('splits a guide into text runs and fences, an unclosed one ending at the last line', () => {
		expect(
			extractStudyGuideBlocks(
				'# Title\r\nFirst line\nsecond line\n\n```ts\nconst a = 1\n\nconst b = 2\n```\nAfter\n```\nopen',
			),
		).toEqual([
			{ fence: false, lines: ['# Title', 'First line', 'second line'] },
			{ fence: true, lines: ['const a = 1', '', 'const b = 2'] },
			{ fence: false, lines: ['After'] },
			{ fence: true, lines: ['open'] },
		])
		expect(extractStudyGuideBlocks('')).toEqual([])
	})
})

describe('the set builders’ options', () => {
	const pools: StudyAgreementPools = {
		prose: Array.from({ length: 4 }, (_, index) => `prose ${index}`),
		code: Array.from({ length: 4 }, (_, index) => `code ${index}`),
		digits: Array.from({ length: 4 }, (_, index) => `digits ${index}`),
		unicode: Array.from({ length: 4 }, (_, index) => `unicode ${index}`),
		chat: Array.from({ length: 4 }, (_, index) => `chat ${index}`),
		whitespace: Array.from({ length: 4 }, (_, index) => `whitespace ${index}`),
		long: Array.from({ length: 4 }, (_, index) => `long ${index}`),
	}
	const size = { main: 2, reserve: 1 }

	it('numbers a set by its prefix, sizes a stratum by its own entry, and writes its rubric to its directory', () => {
		const files = buildStudyAgreementSet(pools, {
			random: seededRandom(7),
			size,
			sizes: { unicode: { main: 1, reserve: 1 } },
			naming: { prefix: 'fresh', directory: 'fresh' },
			consumer: false,
			subset: 1,
		})
		const paths = files.map((file) => file.path)
		expect(paths).toHaveLength(20 + 1)
		expect(
			paths.filter((path) => path.startsWith('studies/generation/scenarios/fresh-')),
		).toHaveLength(20)
		expect(paths.at(-1)).toBe('studies/fresh/rubric.json')
		expect(paths.some((path) => path.includes('consumer'))).toBe(false)
		const rubric = files.at(-1)?.value
		const criteria = isRecord(rubric) && Array.isArray(rubric.criteria) ? rubric.criteria : []
		const byId = new Map(criteria.filter(isRecord).map((criterion) => [criterion.id, criterion]))
		expect(byId.get('unicode-bar')?.assertion).toMatchObject({
			main: [expect.any(String)],
			reserve: [expect.any(String)],
		})
		expect(byId.get('prose-subset')?.assertion).toMatchObject({
			main: [expect.any(String)],
			reserve: [],
			shift: 0,
		})
		expect(byId.get('prose-subset-shifted')?.assertion).toMatchObject({ reserve: [], shift: 1 })
		expect(byId.get('prose-subset')).toMatchObject({ goal: 'learn', critical: false })
	})

	it('draws item 2’s names, consumer conversations, and criteria when the draw sets no option', () => {
		const files = buildStudyAgreementSet(pools, { random: seededRandom(7), size })
		const paths = files.map((file) => file.path)
		expect(paths).toHaveLength(21 + 24 + 2)
		expect(paths).toContain('studies/generation/scenarios/agreement-021.json')
		expect(paths).toContain('studies/generation/scenarios/consumer-24.json')
		expect(paths.slice(-2)).toEqual([
			'studies/agreement/rubric.json',
			'studies/consumer/rubric.json',
		])
		expect(JSON.stringify(files.at(-2)?.value)).not.toContain('-subset')
	})

	it('reads a stratum’s size from its entry or the default, and filters a pool in order', () => {
		const draw = { size, sizes: { code: { main: 5, reserve: 0 } } }
		expect(readStudyAgreementSize(draw, 'code')).toEqual({ main: 5, reserve: 0 })
		expect(readStudyAgreementSize(draw, 'prose')).toEqual(size)
		expect(filterStudyAgreementPool(['a', 'b', 'c'], new Set(['b']))).toEqual(['a', 'c'])
		expect(filterStudyAgreementPool(['a'], new Set())).toEqual(['a'])
	})

	it('refuses a draw whose pool is short of its stratum’s own size', () => {
		const draw = buildStudyAgreementDraw(7, buildTinyChatBase(), [])
		expect(() =>
			collectStudyAgreementPools({ ...draw, sizes: { prose: { main: 2, reserve: 1 } } }),
		).toThrow('The prose pool holds 0 prompts where a stratum draws 3')
	})

	it('builds a declaration of the learn arm alone over the scenarios in order', () => {
		expect(
			buildStudyAgreementDeclaration({
				name: 'fresh',
				question: 'What?',
				scenarios: ['fresh-001', 'fresh-002'],
			}),
		).toEqual({
			path: 'studies/fresh/study.json',
			value: {
				name: 'fresh',
				version: '1',
				question: 'What?',
				purpose: 'mechanism',
				driver: 'generation',
				arms: ['learn'],
				order: [['learn']],
				scenarios: ['fresh-001', 'fresh-002'],
				retries: 0,
				rubric: 'rubric.json',
			},
		})
	})
})
