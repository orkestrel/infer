import type {
	StudyAgreementPools,
	StudyAgreementRecording,
	StudyAgreementRows,
	StudyAgreementSource,
	StudySetFile,
} from '../../../studies/generation/index.js'
import { isRecord, isString } from '@orkestrel/contract'
import { computeStudySetDigest, hashStudyBytes } from '@orkestrel/study/server'
import { readFile } from 'node:fs/promises'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	computeTopK,
	createBackbone,
	createThreadExecutor,
	MemorySource,
	readGGUFHeader,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import {
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_STRATA,
	StudyAgreementReader,
	buildStudyAgreementSet,
	buildStudyAgreementSupplement,
	collectStudyAgreementPools,
	computeStudyAgreementStratum,
	flipStudyAgreementBit,
	judgeStudyAgreementStratum,
	parseStudyAgreementReplay,
	readStudyGenerationSettings,
	renderStudySetFile,
} from '../../../studies/generation/index.js'
import {
	STUDY_AGREEMENT_FIGURES,
	STUDY_AGREEMENT_REPLAY,
	STUDY_AGREEMENT_SEALS,
	STUDY_AGREEMENT_SEED,
	STUDY_AGREEMENT_SOURCES,
	buildStudyAgreementDraw,
	importStudyInstruct,
	readStudyGuideFixture,
	readStudyProfile,
	readStudySetFiles,
	toStudySetEntries,
} from '../../setupStudy.js'

// These proofs read the pinned SmolLM2-135M-Instruct checkpoint under tmp/ref, which
// tests/setupServices.ts requires, the committed guides
// tests/services/ollama/fixtures/guides.json.gz, and the committed replay
// tests/services/ollama/fixtures/recording.json, distilled from the 2026-11-20 reading's three
// sealed recordings, which carries each recording's result id, seal digest, and date and is checked
// by its own digest. Learn reads the base its own import writes, the file whose SHA-256 the 135M
// profile pins as the blob Ollama loaded.

describe('item 2’s sealed set, drawn again by the promoted builders', () => {
	const drawn: {
		pools?: StudyAgreementPools
		set?: readonly StudySetFile[]
		moved?: readonly StudySetFile[]
	} = {}

	beforeAll(async () => {
		const base = await importStudyInstruct()
		const guides = await readStudyGuideFixture()
		const draw = buildStudyAgreementDraw(STUDY_AGREEMENT_SEED, base, guides)
		drawn.pools = collectStudyAgreementPools(draw)
		drawn.set = buildStudyAgreementSet(drawn.pools, draw)
		const other = buildStudyAgreementDraw(STUDY_AGREEMENT_SEED + 1, base, guides)
		drawn.moved = buildStudyAgreementSet(collectStudyAgreementPools(other), other)
	}, 300_000)

	it('draws from item 2’s seed the values of the 194 committed files, whose bytes carry item 2’s sealed digest', async () => {
		const set = drawn.set ?? []
		expect(set).toHaveLength(194)
		const committed = await readStudySetFiles(set.map((file) => file.path))
		expect(set.map((file) => file.value)).toEqual(committed.map((file) => file.value))
		expect(computeStudySetDigest(toStudySetEntries(committed))).toBe(STUDY_AGREEMENT_SEALS.main)
	})

	it('draws another set from a moved seed, which the committed files refuse', async () => {
		const set = drawn.set ?? []
		const moved = drawn.moved ?? []
		expect(moved).toHaveLength(194)
		const committed = await readStudySetFiles(set.map((file) => file.path))
		expect(moved.map((file) => file.value)).not.toEqual(committed.map((file) => file.value))
		expect(
			computeStudySetDigest(
				moved.map((file) => ({ path: file.path, bytes: renderStudySetFile(file) })),
			),
		).not.toBe(
			computeStudySetDigest(
				set.map((file) => ({ path: file.path, bytes: renderStudySetFile(file) })),
			),
		)
	})

	it('draws the prose supplement from the prose pool after the 24 passages the stratum holds', async () => {
		const [declaration] = await readStudySetFiles(['studies/supplement-prose/study.json'])
		const question = isRecord(declaration?.value) ? declaration.value.question : undefined
		if (!isString(question)) throw new Error('The prose supplement declares no question')
		const files = buildStudyAgreementSupplement({
			name: 'supplement-prose',
			question,
			stratum: 'prose',
			first: 201,
			prompts: (drawn.pools?.prose ?? []).slice(24, 32),
		})
		const committed = await readStudySetFiles(files.map((file) => file.path))
		expect(files.map((file) => file.value)).toEqual(committed.map((file) => file.value))
		expect(
			computeStudySetDigest(
				toStudySetEntries(committed.filter((file) => !file.path.endsWith('study.json'))),
			),
		).toBe(STUDY_AGREEMENT_SEALS['supplement-prose'])
	})

	it('builds each non-ASCII supplement from its prompts as item 2 sealed it', async () => {
		for (const [name, first] of [
			['supplement', 169],
			['supplement-2', 181],
		] as const) {
			const [declaration] = await readStudySetFiles([`studies/${name}/study.json`])
			const value = declaration?.value
			const scenarios = isRecord(value) && Array.isArray(value.scenarios) ? value.scenarios : []
			const sources = await readStudySetFiles(
				scenarios.filter(isString).map((id) => `studies/generation/scenarios/${id}.json`),
			)
			const prompts = sources.map((source) => {
				const goals = isRecord(source.value) ? source.value.goals : undefined
				const [goal] = Array.isArray(goals) ? goals : []
				const input = isRecord(goal) ? goal.input : undefined
				return isRecord(input) && isString(input.prompt) ? input.prompt : ''
			})
			const files = buildStudyAgreementSupplement({
				name,
				question: isRecord(value) && isString(value.question) ? value.question : '',
				stratum: 'unicode',
				first,
				prompts,
			})
			const committed = await readStudySetFiles(files.map((file) => file.path))
			expect(files.map((file) => file.value)).toEqual(committed.map((file) => file.value))
			expect(
				computeStudySetDigest(
					toStudySetEntries(committed.filter((file) => !file.path.endsWith('study.json'))),
				),
			).toBe(STUDY_AGREEMENT_SEALS[name])
		}
	})
})

describe('item 2’s SmolLM2-135M-Instruct recording, read by the promoted reader', () => {
	const read: {
		digest?: string
		sources?: readonly StudyAgreementSource[]
		recording?: StudyAgreementRecording
		arms?: ReadonlyMap<string, StudyAgreementRows>
	} = {}

	beforeAll(async () => {
		const settings = readStudyGenerationSettings(await readStudyProfile('smollm2-135m'))
		const text = await readFile(STUDY_AGREEMENT_REPLAY, 'utf8')
		read.digest = hashStudyBytes(text)
		const replay = parseStudyAgreementReplay(text)
		if (replay === undefined) throw new Error(`${STUDY_AGREEMENT_REPLAY} holds no replay`)
		read.sources = replay.sources
		const recording = replay.recording
		const bytes = await importStudyInstruct()
		if (hashStudyBytes(bytes) !== settings.digest)
			throw new Error('Learn’s import differs from the blob the 135M profile pins')
		const flipped = flipStudyAgreementBit(bytes, readGGUFHeader(bytes), settings.flip)
		const arms: Array<readonly [string, StudyAgreementRows]> = []
		for (const [arm, base] of [
			['learn', bytes],
			['flipped', flipped.bytes],
		] as const) {
			const backbone = await createBackbone(new MemorySource(base), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit: settings.limit,
			})
			try {
				arms.push([
					arm,
					await new StudyAgreementReader({ backbone, computeTopK }).collect(recording),
				])
			} finally {
				await backbone.destroy()
			}
		}
		read.recording = recording
		read.arms = new Map(arms)
	}, 3_600_000)

	it('reads the committed replay under its pinned digest, distilled from item 2’s three sealed recordings', () => {
		expect(read.digest).toBe(STUDY_AGREEMENT_SEALS.replay)
		expect(read.sources?.map((source) => source.result)).toEqual(STUDY_AGREEMENT_SOURCES)
		expect(read.recording?.continuations.size).toBe(200)
	})

	it('reads every stratum’s decisive positions, each agreeing, as item 2 committed them', () => {
		const rows = read.arms?.get('learn')
		const criteria = (read.recording?.criteria ?? []).filter(
			(criterion) => criterion.goal === 'learn' && criterion.assertion.shift === 0,
		)
		if (rows === undefined) throw new Error('The learn arm was not read')
		const readings = criteria.map((criterion) =>
			computeStudyAgreementStratum(
				criterion.assertion,
				rows.continuations,
				rows.readings,
				rows.harness,
			),
		)
		expect(
			Object.fromEntries(
				readings.map((reading) => [
					reading.stratum,
					{ decisive: reading.decisive, settled: reading.settled, missing: reading.missing },
				]),
			),
		).toEqual(
			Object.fromEntries(
				STUDY_AGREEMENT_STRATA.map((stratum) => [
					stratum,
					{
						decisive: STUDY_AGREEMENT_FIGURES[stratum],
						settled: STUDY_AGREEMENT_FIGURES[stratum],
						missing: [],
					},
				]),
			),
		)
		expect(
			Object.fromEntries(
				criteria.map((criterion) => [
					criterion.assertion.stratum,
					judgeStudyAgreementStratum(criterion, rows).verdict,
				]),
			),
		).toEqual({
			prose: 'achieved',
			code: 'achieved',
			digits: 'achieved',
			unicode: 'unknown',
			chat: 'achieved',
			whitespace: 'achieved',
			long: 'achieved',
		})
	})

	it('reads the flipped arm, and the learn arm shifted one position, below the bar in every stratum', () => {
		const controls = [
			['flipped', 0],
			['learn', 1],
		] as const
		for (const [arm, shift] of controls) {
			const rows = read.arms?.get(arm)
			if (rows === undefined) throw new Error(`The ${arm} arm was not read`)
			const readings = (read.recording?.criteria ?? [])
				.filter((criterion) => criterion.goal === 'learn' && criterion.assertion.shift === shift)
				.map((criterion) =>
					computeStudyAgreementStratum(
						criterion.assertion,
						rows.continuations,
						rows.readings,
						rows.harness,
					),
				)
			expect(readings.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
			for (const reading of readings) {
				expect(reading.decisive).toBeGreaterThan(0)
				expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
			}
		}
	})
})
