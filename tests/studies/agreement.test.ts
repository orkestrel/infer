import type { StudyDefinition } from '@orkestrel/study'
import type { StudyGenerationSeries } from '../setupStudy.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { createBackbone, createSerialExecutor, MemorySource, readGGUFHeader } from '@src/core'
import {
	StudyGenerationAdapter,
	buildStudyAgreementVocabulary,
	computeStudyAgreementStratum,
	computeStudyAgreementTokens,
	countStudyAgreementDecisive,
	readStudyAgreementClean,
	flipStudyAgreementBit,
	isStudyAgreementContinuation,
	isStudyAgreementReading,
	judgeStudyAgreement,
	judgeStudyAgreementPrompt,
	mapStudyAgreementTokens,
	readStudyAgreementContinuation,
	selectStudyAgreementScenarios,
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
	] as const)('%s', (_, change, goal, margins, verdict) => {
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
})
