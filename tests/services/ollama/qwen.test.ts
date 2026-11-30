import type { TokenizerInterface } from '@src/core'
import type {
	StudyAgreementReplay,
	StudyAgreementRows,
	StudyAgreementStratum,
} from '../../../studies/generation/index.js'
import type { StudyQwenRows } from '../../setupStudy.js'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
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
	STUDY_AGREEMENT_FLOOR,
	STUDY_AGREEMENT_STRATA,
	StudyAgreementReader,
	describeStudyAgreementStratum,
	judgeStudyAgreementStratum,
	parseStudyAgreementReplay,
	readStudyAgreementClean,
	readStudyGenerationSettings,
} from '../../../studies/generation/index.js'
import { QWEN35_DIGEST, QWEN35_PIN } from '../../setupServer.js'
import {
	STUDY_QWEN_FILE,
	STUDY_QWEN_NAMING,
	STUDY_QWEN_REPLAY,
	STUDY_QWEN_ROWS,
	STUDY_QWEN_SEALS,
	STUDY_QWEN_TENSOR,
	buildStudyAgreementContinuation,
	collectStudyAgreementMiscounts,
	collectStudyAgreementMisses,
	computeStudyAgreementStrata,
	computeStudyRowsDigest,
	flipStudyByte,
	flipStudyScales,
	parseStudyQwenRows,
	readStudyProfile,
	readStudyPrompts,
	readStudySealedDigests,
	scanStudyFault,
} from '../../setupStudy.js'

// These proofs read Ollama's `qwen3.5:0.8b-q8_0` blob, which tests/setupServices.ts requires by
// digest; the committed replay tests/services/ollama/fixtures/qwen.json, rendered on 2026-11-25
// from the sealed set's 310 recordings, one sealed result a scenario; and learn's forced rows over
// it, in the committed fixture tests/services/ollama/fixtures/qwenRows.json that `STUDY_QWEN_ROWS`
// names. The rows were computed in the strict mode on 15 Node workers under the limit the `qwen`
// profile names, in pieces, and their digests were recorded before any score. Reading every row
// takes longer than one run of this file holds, so the file's rows are scored under those digests,
// and learn reads part of both arms again here: the control subset, the first four main scenarios
// of each stratum, less the `long` stratum, and on the clean arm the first `long` scenario too. The
// planted file fault is built in memory from the clean blob.

describe('Qwen3.5-0.8B q8_0, read from Ollama’s own file against Ollama’s recording of the sealed set', () => {
	const read: {
		digest?: string
		replay?: StudyAgreementReplay
		held?: StudyQwenRows
		custody?: string
		strict?: boolean
		tokenizer?: TokenizerInterface
		scan?: ReturnType<typeof scanStudyFault> & { readonly named: number }
		faulted?: string
		live?: { readonly clean: StudyAgreementRows; readonly flipped: StudyAgreementRows }
		duration?: number
	} = {}

	beforeAll(async () => {
		const settings = readStudyGenerationSettings(await readStudyProfile(STUDY_QWEN_FILE.profile))
		const text = await readFile(STUDY_QWEN_REPLAY.path, 'utf8')
		read.digest = createHash('sha256').update(text).digest('hex')
		const replay = parseStudyAgreementReplay(text)
		if (replay === undefined) throw new Error(`${STUDY_QWEN_REPLAY.path} holds no replay`)
		read.replay = replay
		const held = parseStudyQwenRows(await readFile(STUDY_QWEN_ROWS.path, 'utf8'))
		if (held === undefined) throw new Error(`${STUDY_QWEN_ROWS.path} holds no rows`)
		read.held = held
		const subset = replay.recording.criteria.filter((criterion) => criterion.id.endsWith('-subset'))
		const bytes = new Uint8Array(await readFile(join(QWEN35_PIN.root, 'model.gguf')))
		const plant = flipStudyScales(bytes, readGGUFHeader(bytes), STUDY_QWEN_TENSOR)
		read.scan = { ...scanStudyFault(bytes, plant, flipStudyByte), named: plant.named }
		const started = performance.now()
		const backbone = await createBackbone(new MemorySource(bytes), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			strict: true,
			limit: settings.limit,
		})
		read.custody = backbone.digest
		read.strict = backbone.strict
		read.tokenizer = backbone.tokenizer
		const clean = await new StudyAgreementReader({ backbone, computeTopK })
			.collect({
				...replay.recording,
				criteria: subset.map((criterion) =>
					criterion.assertion.stratum === 'long'
						? {
								...criterion,
								assertion: { ...criterion.assertion, main: criterion.assertion.main.slice(0, 1) },
							}
						: criterion,
				),
			})
			.finally(() => backbone.destroy())
		const faulted = await createBackbone(new MemorySource(plant.bytes), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			strict: true,
			limit: settings.limit,
		})
		try {
			read.faulted = faulted.digest
			read.live = {
				clean,
				flipped: await new StudyAgreementReader({ backbone: faulted, computeTopK }).collect({
					...replay.recording,
					criteria: subset.filter((criterion) => criterion.assertion.stratum !== 'long'),
				}),
			}
		} finally {
			await faulted.destroy()
		}
		read.duration = performance.now() - started
	}, 280_000)

	it('reads the committed replay under its pinned digest: one sealed result a scenario, each prompt its sealed scenario’s, under the set’s seals', async () => {
		const replay = requireValue(read.replay, 'the replay')
		expect(read.digest).toBe(STUDY_QWEN_REPLAY.digest)
		expect(new Set(replay.sources.map((source) => source.result)).size).toBe(310)
		expect(replay.sources).toHaveLength(310)
		expect(replay.recording.continuations.size).toBe(310)
		expect(replay.recording.criteria).toHaveLength(35)
		const sealed = await readStudyPrompts(STUDY_QWEN_NAMING.prefix)
		expect([...replay.recording.prompts].toSorted(([a], [b]) => a.localeCompare(b))).toEqual(
			sealed.map((scenario) => [scenario.id, scenario.prompt]),
		)
		expect(await readStudySealedDigests(STUDY_QWEN_NAMING)).toEqual(STUDY_QWEN_SEALS)
	})

	it('loads Ollama’s blob in the strict mode under the digest Ollama’s registry names it by', () => {
		expect(read.custody).toBe(QWEN35_DIGEST)
		expect(QWEN35_DIGEST).toBe(STUDY_QWEN_FILE.blob)
		expect(read.strict).toBe(true)
	})

	it('counts every one of the 310 sealed prompts as Ollama’s prompt_eval_count', () => {
		const { recording } = requireValue(read.replay, 'the replay')
		const miscounts = collectStudyAgreementMiscounts(
			recording,
			requireValue(read.tokenizer, 'the tokenizer'),
		)
		const tokens = [...recording.continuations.values()].reduce(
			(sum, continuation) => sum + continuation.prompt,
			0,
		)
		console.info(
			`Token counts: ${recording.continuations.size} prompts, ${tokens} tokens by Ollama’s counts, ${miscounts.length} where learn counts otherwise: ${JSON.stringify(miscounts)}`,
		)
		expect(recording.continuations.size).toBe(310)
		expect(miscounts).toEqual([])
	})

	it('scores learn’s rows only under the digests recorded before any score, one read a selected scenario', () => {
		const held = requireValue(read.held, 'the rows file')
		console.info(
			`Rows: clean ${held.clean.readings.size} reads, ${held.clean.harness.size} harness faults, digest ${computeStudyRowsDigest(held.clean)}; flipped ${held.flipped.readings.size} reads, ${held.flipped.harness.size} harness faults, digest ${computeStudyRowsDigest(held.flipped)}`,
		)
		expect(computeStudyRowsDigest(held.clean)).toBe(STUDY_QWEN_ROWS.clean)
		expect(computeStudyRowsDigest(held.flipped)).toBe(STUDY_QWEN_ROWS.flipped)
		expect([held.clean.readings.size, held.clean.harness.size]).toEqual([197, 0])
		expect([held.flipped.readings.size, held.flipped.harness.size]).toEqual([28, 0])
	})

	it('reads again, from this source, the rows the file holds for both arms, and the two arms differ', () => {
		const held = requireValue(read.held, 'the rows file')
		const live = requireValue(read.live, 'the live reads')
		console.info(
			`Live reads: ${live.clean.readings.size} clean and ${live.flipped.readings.size} flipped scenarios, both loads and both reads in ${((read.duration ?? 0) / 1000).toFixed(1)} s`,
		)
		expect([live.clean.readings.size, live.clean.harness.size]).toEqual([25, 0])
		expect([live.flipped.readings.size, live.flipped.harness.size]).toEqual([24, 0])
		for (const arm of ['clean', 'flipped'] as const)
			for (const [id, reading] of live[arm].readings)
				expect(reading).toStrictEqual(held[arm].readings.get(id))
		expect(
			[...live.flipped.readings].filter(
				([id, reading]) =>
					JSON.stringify(reading.picks) !== JSON.stringify(live.clean.readings.get(id)?.picks),
			).length,
		).toBeGreaterThan(0)
	})

	it('meets the bar in every stratum that holds its decisive floor, and reports the rest unread', () => {
		const replay = requireValue(read.replay, 'the replay')
		const rows = {
			continuations: replay.recording.continuations,
			...requireValue(read.held, 'the rows file').clean,
		}
		const { criteria } = replay.recording
		const readings = computeStudyAgreementStrata(criteria, 'bar', rows)
		for (const reading of readings) console.info(describeStudyAgreementStratum(reading))
		expect(readings.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
		expect(readings.map((reading) => reading.decisive)).toEqual(
			STUDY_AGREEMENT_STRATA.map((stratum) => STUDY_QWEN_REPLAY.decisive[stratum]),
		)
		expect(
			readings.every((reading) => reading.missing.length === 0 && reading.harness.length === 0),
		).toBe(true)
		const verdicts = criteria
			.filter((criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'))
			.map((criterion) => judgeStudyAgreementStratum(criterion, rows))
		expect(verdicts.map((judgment) => judgment.verdict)).toEqual(
			STUDY_AGREEMENT_STRATA.map((stratum) =>
				(STUDY_QWEN_REPLAY.decisive[stratum] ?? 0) >= STUDY_AGREEMENT_FLOOR
					? 'achieved'
					: 'unknown',
			),
		)
	})

	it('reads the one-position shift below the bar in every stratum, over the stratum and over the control subset', () => {
		const replay = requireValue(read.replay, 'the replay')
		const rows = {
			continuations: replay.recording.continuations,
			...requireValue(read.held, 'the rows file').clean,
		}
		const groups: ReadonlyArray<readonly [string, readonly StudyAgreementStratum[]]> = [
			['over the stratum', computeStudyAgreementStrata(replay.recording.criteria, 'shifted', rows)],
			[
				'over the control subset',
				computeStudyAgreementStrata(replay.recording.criteria, 'subset-shifted', rows),
			],
		]
		for (const [label, readings] of groups) {
			expect(readings.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
			for (const reading of readings) {
				console.info(`Shifted one position, ${label}: ${describeStudyAgreementStratum(reading)}`)
				expect(reading.decisive).toBeGreaterThan(0)
				expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
			}
		}
	})

	it('reads the exponent flip below the bar in every stratum of the control subset, each under the clean reading of the same subset', () => {
		const replay = requireValue(read.replay, 'the replay')
		const held = requireValue(read.held, 'the rows file')
		const scan = requireValue(read.scan, 'the fault’s scan')
		expect(scan.exact).toBe(true)
		expect(scan.named).toBe(65_536)
		expect(scan.changed).toBe(65_536)
		expect(read.faulted).not.toBe(QWEN35_DIGEST)
		const { criteria, continuations } = replay.recording
		const clean = computeStudyAgreementStrata(criteria, 'subset', { continuations, ...held.clean })
		const faulted = computeStudyAgreementStrata(criteria, 'subset', {
			continuations,
			...held.flipped,
		})
		expect(faulted.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
		for (const [index, reading] of faulted.entries()) {
			const control = requireValue(clean[index], 'the clean reading')
			console.info(
				`Exponent flip in ${STUDY_QWEN_TENSOR} (${scan.named} bytes named, ${scan.changed} changed): ${describeStudyAgreementStratum(reading)}; the clean reading of the subset: ${control.settled} of ${control.decisive}`,
			)
			expect([reading.missing, reading.harness]).toEqual([[], []])
			expect(reading.decisive).toBe(control.decisive)
			expect(reading.decisive).toBeGreaterThan(0)
			expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
			expect(reading.settled).toBeLessThan(control.settled)
		}
	})

	it('lists every disagreement with Ollama’s margin to learn’s pick, or the least it can be', () => {
		const replay = requireValue(read.replay, 'the replay')
		const rows = {
			continuations: replay.recording.continuations,
			...requireValue(read.held, 'the rows file').clean,
		}
		const tokenizer = requireValue(read.tokenizer, 'the tokenizer')
		const misses = replay.recording.criteria
			.filter((criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'))
			.flatMap((criterion) =>
				collectStudyAgreementMisses(criterion, rows, tokenizer).map((miss) => {
					// A pick outside Ollama's alternatives lies at least as far below the top as the last one.
					const entry = readStudyAgreementClean(rows.continuations.get(miss.scenario))[
						miss.position
					]
					const least = (entry?.top[0]?.logprob ?? 0) - (entry?.top.at(-1)?.logprob ?? 0)
					return {
						stratum: criterion.assertion.stratum,
						...miss,
						...(miss.margin === undefined ? { least } : {}),
					}
				}),
			)
		console.info(
			`${misses.length} disagreements, ${misses.filter((miss) => miss.decisive).length} decisive: ${JSON.stringify(misses)}`,
		)
		const readings = computeStudyAgreementStrata(replay.recording.criteria, 'bar', rows)
		expect(misses).toHaveLength(
			readings.reduce((sum, reading) => sum + reading.positions - reading.agreed, 0),
		)
		expect(misses.filter((miss) => miss.decisive)).toHaveLength(
			readings.reduce((sum, reading) => sum + reading.decisive - reading.settled, 0),
		)
		expect(misses.every((miss) => miss.margin === undefined || Number.isFinite(miss.margin))).toBe(
			true,
		)
		expect(
			misses.every((miss) => !miss.decisive || miss.margin === undefined || miss.margin >= 1),
		).toBe(true)
	})
})

describe('the instruments the Qwen3.5 reading counts prompts and reads its rows file with', () => {
	it('lists a prompt learn counts otherwise, and one the recording holds no prompt for, and no other', () => {
		const continuation = buildStudyAgreementContinuation([2])
		const recording = {
			continuations: new Map([
				['a', { ...continuation, prompt: 3 }],
				['b', { ...continuation, prompt: 4 }],
				['c', { ...continuation, prompt: 1 }],
			]),
			prompts: new Map([
				['a', 'abc'],
				['b', 'abc'],
			]),
		}
		expect(
			collectStudyAgreementMiscounts(recording, {
				encode: (text: string) => Array.from(text, (_, index) => index),
			}),
		).toEqual([
			{ scenario: 'b', learned: 3, ollama: 4 },
			{ scenario: 'c', learned: undefined, ollama: 1 },
		])
	})

	it('parses a rows file it was written as, and refuses a short read, a repeated id, and an undeclared member', () => {
		const reading = { prompt: 2, tokens: [5], picks: [5, 6] }
		const arm = { readings: [['a', reading]], harness: ['b'] }
		const parsed = parseStudyQwenRows(JSON.stringify({ version: '1', clean: arm, flipped: arm }))
		expect([parsed?.clean.readings.get('a'), [...(parsed?.flipped.harness ?? [])]]).toEqual([
			reading,
			['b'],
		])
		expect(
			[
				{ readings: [['a', { ...reading, picks: [5] }]], harness: [] },
				{
					readings: [
						['a', reading],
						['a', reading],
					],
					harness: [],
				},
				{ ...arm, extra: 1 },
			].map((flipped) => parseStudyQwenRows(JSON.stringify({ version: '1', clean: arm, flipped }))),
		).toEqual([undefined, undefined, undefined])
		expect(parseStudyQwenRows('{')).toBeUndefined()
	})
})
