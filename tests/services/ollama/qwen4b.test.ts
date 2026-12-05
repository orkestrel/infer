import type { ByteSourceInterface, TokenizerInterface } from '@src/core'
import type {
	StudyAgreementRecording,
	StudyAgreementReplay,
	StudyAgreementRows,
} from '../../../studies/generation/index.js'
import type { StudyQwenRows } from '../../setupStudy.js'
import { hashStudyBytes } from '@orkestrel/study/server'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	SHA256_PIECE,
	computePieces,
	computeTopK,
	createBackbone,
	createThreadExecutor,
	MemorySource,
	readGGUFHeader,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import {
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_FLOOR,
	StudyAgreementReader,
	computeStudyAgreementStratum,
	describeStudyAgreementStratum,
	judgeStudyAgreementStratum,
	parseStudyAgreementReplay,
	readStudyAgreementClean,
	readStudyGenerationSettings,
} from '../../../studies/generation/index.js'
import { WORKSPACE_ROOT } from '../../setupServer.js'
import {
	STUDY_FAULT_REGIONS,
	STUDY_QWEN4B_AGREEMENT,
	STUDY_QWEN4B_FILE,
	STUDY_QWEN4B_NAMING,
	STUDY_QWEN4B_REPLAY,
	STUDY_QWEN4B_ROWS,
	STUDY_QWEN4B_SEALS,
	STUDY_QWEN4B_SWAP,
	STUDY_QWEN4B_TENSOR,
	collectStudyAgreementMiscounts,
	collectStudyAgreementMisses,
	computeStudyRowsDigest,
	flipStudyByte,
	flipStudyScales,
	parseStudyQwenRows,
	readStudyProfile,
	readStudyPrompts,
	readStudySealedDigests,
	scanStudyFault,
	swapStudyByte,
	swapStudyNibbles,
} from '../../setupStudy.js'

// These proofs read Ollama's `qwen3.5:4b-q4_K_M` blob, saved git-ignored as
// tmp/ref/qwen35-4b/model.gguf; the committed replay tests/services/ollama/fixtures/qwen4b.json of
// Ollama's recording of the sealed `qwen4b` set; and learn's forced rows over it in
// tests/services/ollama/fixtures/qwen4bRows.json, computed in the strict mode on 15 Node workers
// under the limit the `qwen4b` profile names, in pieces, with their digests recorded before any
// score. Reading every row takes longer than one run of this file holds, so the file's rows are
// scored under those digests, and learn reads the control subset of both arms again here. Each
// planted file fault is built in memory from the blob's bytes: the exponent flip, whose control
// passed, and the nibble swap that replaces it. Each nested suite loads its own models, so a `-t`
// filter runs one alone.

describe('createBackbone on the qwen3.5:4b-q4_K_M file', () => {
	const read: {
		limit?: number
		source?: ByteSourceInterface
		subset?: StudyAgreementRecording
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
		swapped?: {
			readonly tensors: number
			readonly scan: ReturnType<typeof scanStudyFault> & { readonly named: number }
			readonly range: string
			readonly digest: string
			readonly rows: StudyAgreementRows
			readonly duration: number
		}
	} = {}

	beforeAll(async () => {
		const settings = readStudyGenerationSettings(await readStudyProfile(STUDY_QWEN4B_FILE.profile))
		read.limit = settings.limit
		const text = await readFile(STUDY_QWEN4B_REPLAY.path, 'utf8')
		read.digest = hashStudyBytes(text)
		const replay = parseStudyAgreementReplay(text)
		if (replay === undefined) throw new Error(`${STUDY_QWEN4B_REPLAY.path} holds no replay`)
		read.replay = replay
		const held = parseStudyQwenRows(await readFile(STUDY_QWEN4B_ROWS.path, 'utf8'))
		if (held === undefined) throw new Error(`${STUDY_QWEN4B_ROWS.path} holds no rows`)
		read.held = held
		read.subset = {
			...replay.recording,
			criteria: replay.recording.criteria.filter((criterion) => criterion.id.endsWith('-subset')),
		}
		read.source = await createFileSource(
			join(WORKSPACE_ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf'),
		)
	})

	describe('createBackbone with the file and its exponent flip read live', () => {
		beforeAll(async () => {
			const source = requireValue(read.source, 'the file’s source')
			const subset = requireValue(read.subset, 'the control subset')
			const limit = requireValue(read.limit, 'the profile’s limit')
			const started = performance.now()
			const backbone = await createBackbone(source, {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit,
			})
			read.custody = backbone.digest
			read.strict = backbone.strict
			read.tokenizer = backbone.tokenizer
			const clean = await new StudyAgreementReader({ backbone, computeTopK })
				.collect(subset)
				.finally(() => backbone.destroy())
			const bytes = await source.read(0, source.size)
			const plant = flipStudyScales(bytes, readGGUFHeader(bytes), STUDY_QWEN4B_TENSOR)
			read.scan = { ...scanStudyFault(bytes, plant, flipStudyByte), named: plant.named }
			const faulted = await createBackbone(new MemorySource(plant.bytes), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit,
			})
			try {
				read.faulted = faulted.digest
				read.live = {
					clean,
					flipped: await new StudyAgreementReader({ backbone: faulted, computeTopK }).collect(
						subset,
					),
				}
			} finally {
				await faulted.destroy()
			}
			read.duration = performance.now() - started
		}, 280_000)

		it('reads the committed replay under its pinned digest, one sealed result a scenario, under the set’s seals', async () => {
			const replay = requireValue(read.replay, 'the replay')
			expect(read.digest).toBe(STUDY_QWEN4B_REPLAY.digest)
			expect(new Set(replay.sources.map((source) => source.result)).size).toBe(40)
			expect(replay.sources).toHaveLength(40)
			expect(replay.recording.continuations.size).toBe(40)
			expect(replay.recording.criteria.map((criterion) => criterion.id)).toEqual([
				'mixed-floor',
				'mixed-bar',
				'mixed-shifted',
				'mixed-subset',
				'mixed-subset-shifted',
			])
			const sealed = await readStudyPrompts(STUDY_QWEN4B_NAMING.prefix)
			expect([...replay.recording.prompts].toSorted(([a], [b]) => a.localeCompare(b))).toEqual(
				sealed.map((scenario) => [scenario.id, scenario.prompt]),
			)
			expect(await readStudySealedDigests(STUDY_QWEN4B_NAMING)).toEqual(STUDY_QWEN4B_SEALS)
		})

		it('loads Ollama’s file in the strict mode under the digest Ollama names it by', () => {
			expect(read.custody).toBe(STUDY_QWEN4B_FILE.blob)
			expect(read.strict).toBe(true)
		})

		it('counts every sealed prompt as Ollama’s prompt_eval_count', () => {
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
			expect(recording.continuations.size).toBe(40)
			expect(miscounts).toEqual([])
		})

		it('scores learn’s rows only under the digests recorded before any score, one read a selected scenario', () => {
			const held = requireValue(read.held, 'the rows file')
			console.info(
				`Rows: clean ${held.clean.readings.size} reads, ${held.clean.harness.size} harness faults, digest ${computeStudyRowsDigest(held.clean)}; flipped ${held.flipped.readings.size} reads, ${held.flipped.harness.size} harness faults, digest ${computeStudyRowsDigest(held.flipped)}`,
			)
			expect(computeStudyRowsDigest(held.clean)).toBe(STUDY_QWEN4B_ROWS.clean)
			expect(computeStudyRowsDigest(held.flipped)).toBe(STUDY_QWEN4B_ROWS.flipped)
			expect([held.clean.readings.size, held.clean.harness.size]).toEqual([30, 0])
			expect([held.flipped.readings.size, held.flipped.harness.size]).toEqual([4, 0])
		})

		it('reads again, from this source, the rows the file holds for both arms, which differ', () => {
			const held = requireValue(read.held, 'the rows file')
			const live = requireValue(read.live, 'the live reads')
			console.info(
				`Live reads: ${live.clean.readings.size} clean and ${live.flipped.readings.size} flipped scenarios, both loads, the fault, and both reads in ${((read.duration ?? 0) / 1000).toFixed(1)} s`,
			)
			expect([live.clean.readings.size, live.clean.harness.size]).toEqual([4, 0])
			expect([live.flipped.readings.size, live.flipped.harness.size]).toEqual([4, 0])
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

		it('meets the rubric’s bar at 640 of 641 decisive positions of the set, past the decisive floor', () => {
			const replay = requireValue(read.replay, 'the replay')
			const held = requireValue(read.held, 'the rows file')
			const rows = { continuations: replay.recording.continuations, ...held.clean }
			const criterion = requireValue(
				replay.recording.criteria.find((entry) => entry.id === 'mixed-bar'),
				'the bar’s criterion',
			)
			const reading = computeStudyAgreementStratum(
				criterion.assertion,
				rows.continuations,
				rows.readings,
				rows.harness,
			)
			console.info(describeStudyAgreementStratum(reading))
			expect([reading.missing, reading.harness]).toEqual([[], []])
			expect(reading.decisive).toBe(STUDY_QWEN4B_REPLAY.decisive.mixed)
			expect(reading.decisive).toBeGreaterThanOrEqual(STUDY_AGREEMENT_FLOOR)
			expect(reading.settled).toBe(STUDY_QWEN4B_AGREEMENT.settled)
			expect(judgeStudyAgreementStratum(criterion, rows).verdict).toBe('achieved')
		})

		it('reads the one-position shift below the bar, over the set and over the control subset', () => {
			const replay = requireValue(read.replay, 'the replay')
			const held = requireValue(read.held, 'the rows file')
			const readings = replay.recording.criteria
				.filter((criterion) => criterion.id.endsWith('-shifted'))
				.map((criterion) => ({
					id: criterion.id,
					...computeStudyAgreementStratum(
						criterion.assertion,
						replay.recording.continuations,
						held.clean.readings,
						held.clean.harness,
					),
				}))
			expect(readings.map((reading) => reading.id)).toEqual([
				'mixed-shifted',
				'mixed-subset-shifted',
			])
			for (const reading of readings) {
				console.info(
					`Shifted one position, ${reading.id}: ${describeStudyAgreementStratum(reading)}`,
				)
				expect(reading.decisive).toBeGreaterThan(0)
				expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
			}
		})

		it('reads the exponent flip at the clean reading of the control subset, so that control passes', () => {
			const replay = requireValue(read.replay, 'the replay')
			const held = requireValue(read.held, 'the rows file')
			const scan = requireValue(read.scan, 'the fault’s scan')
			expect(scan.exact).toBe(true)
			expect(scan.named).toBe(2560)
			expect(scan.changed).toBe(2560)
			expect(read.faulted).not.toBe(STUDY_QWEN4B_FILE.blob)
			const { assertion } = requireValue(
				replay.recording.criteria.find((entry) => entry.id === 'mixed-subset'),
				'the control subset’s criterion',
			)
			const clean = computeStudyAgreementStratum(
				assertion,
				replay.recording.continuations,
				held.clean.readings,
				held.clean.harness,
			)
			const faulted = computeStudyAgreementStratum(
				assertion,
				replay.recording.continuations,
				held.flipped.readings,
				held.flipped.harness,
			)
			console.info(
				`Exponent flip in ${STUDY_QWEN4B_TENSOR} (${scan.named} bytes named, ${scan.changed} changed): ${describeStudyAgreementStratum(faulted)}; the clean reading of the subset: ${clean.settled} of ${clean.decisive}`,
			)
			expect([faulted.missing, faulted.harness]).toEqual([[], []])
			expect(faulted.decisive).toBe(clean.decisive)
			expect(faulted.decisive).toBeGreaterThan(0)
			expect(clean.settled).toBe(clean.decisive)
			expect(faulted.settled).toBe(clean.settled)
		})

		it('lists every disagreement with Ollama’s margin to learn’s pick, one of them at a decisive position', () => {
			const replay = requireValue(read.replay, 'the replay')
			const rows = {
				continuations: replay.recording.continuations,
				...requireValue(read.held, 'the rows file').clean,
			}
			const criterion = requireValue(
				replay.recording.criteria.find((entry) => entry.id === 'mixed-bar'),
				'the bar’s criterion',
			)
			const misses = collectStudyAgreementMisses(
				criterion,
				rows,
				requireValue(read.tokenizer, 'the tokenizer'),
			).map((miss) => {
				// A pick outside Ollama's alternatives lies at least as far below the top as the last one.
				const entry = readStudyAgreementClean(rows.continuations.get(miss.scenario))[miss.position]
				const least = (entry?.top[0]?.logprob ?? 0) - (entry?.top.at(-1)?.logprob ?? 0)
				return { ...miss, ...(miss.margin === undefined ? { least } : {}) }
			})
			console.info(`${misses.length} disagreements: ${JSON.stringify(misses)}`)
			const reading = computeStudyAgreementStratum(
				criterion.assertion,
				rows.continuations,
				rows.readings,
				rows.harness,
			)
			expect(misses).toHaveLength(reading.positions - reading.agreed)
			expect(
				misses
					.filter((miss) => miss.decisive)
					.map(({ scenario, position }) => ({ scenario, position })),
			).toEqual([STUDY_QWEN4B_AGREEMENT.miss])
			expect(
				misses.every((miss) => miss.margin === undefined || Number.isFinite(miss.margin)),
			).toBe(true)
		})
	})

	describe('createBackbone under the nibble swap, the replacement control', () => {
		beforeAll(async () => {
			const source = requireValue(read.source, 'the file’s source')
			const subset = requireValue(read.subset, 'the control subset')
			const limit = requireValue(read.limit, 'the profile’s limit')
			const started = performance.now()
			const bytes = await source.read(0, source.size)
			const header = readGGUFHeader(bytes)
			const plant = swapStudyNibbles(bytes, header, STUDY_FAULT_REGIONS.nibble)
			const scan = { ...scanStudyFault(bytes, plant, swapStudyByte), named: plant.named }
			const range = computePieces(
				STUDY_QWEN4B_SWAP.first,
				STUDY_QWEN4B_SWAP.end - STUDY_QWEN4B_SWAP.first,
				SHA256_PIECE,
			)
				.reduce(
					(hash, [start, length]) => hash.update(plant.bytes.subarray(start, start + length)),
					createHash('sha256'),
				)
				.digest('hex')
			const faulted = await createBackbone(new MemorySource(plant.bytes), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit,
			})
			try {
				const rows = await new StudyAgreementReader({ backbone: faulted, computeTopK }).collect(
					subset,
				)
				read.swapped = {
					tensors: header.tensors.filter(
						(tensor) => tensor.format === STUDY_FAULT_REGIONS.nibble.format,
					).length,
					scan,
					range,
					digest: faulted.digest,
					rows,
					duration: performance.now() - started,
				}
			} finally {
				await faulted.destroy()
			}
		}, 280_000)

		it('plants the nibble swap on its pinned bytes alone, the planted range under its pinned digest', () => {
			const swapped = requireValue(read.swapped, 'the swapped read')
			expect(swapped.tensors).toBe(STUDY_QWEN4B_SWAP.tensors)
			expect(swapped.scan.exact).toBe(true)
			expect(swapped.scan.named).toBe(STUDY_QWEN4B_SWAP.named)
			expect(swapped.scan.changed).toBe(STUDY_QWEN4B_SWAP.changed)
			expect(swapped.range).toBe(STUDY_QWEN4B_SWAP.digest)
			expect(swapped.digest).not.toBe(STUDY_QWEN4B_FILE.blob)
		})

		it('reads the nibble swap below the bar over the control subset, under the clean reading of it', () => {
			const replay = requireValue(read.replay, 'the replay')
			const held = requireValue(read.held, 'the rows file')
			const swapped = requireValue(read.swapped, 'the swapped read')
			const { assertion } = requireValue(
				replay.recording.criteria.find((entry) => entry.id === STUDY_QWEN4B_SWAP.criterion),
				'the control subset’s criterion',
			)
			const clean = computeStudyAgreementStratum(
				assertion,
				replay.recording.continuations,
				held.clean.readings,
				held.clean.harness,
			)
			const faulted = computeStudyAgreementStratum(
				assertion,
				replay.recording.continuations,
				swapped.rows.readings,
				swapped.rows.harness,
			)
			console.info(
				`Nibble swap (${swapped.scan.named} bytes named, ${swapped.scan.changed} changed), rows digest ${computeStudyRowsDigest(swapped.rows)}, ${(swapped.duration / 1000).toFixed(1)} s: ${describeStudyAgreementStratum(faulted)}; the clean reading of the subset: ${clean.settled} of ${clean.decisive}`,
			)
			expect([faulted.missing, faulted.harness]).toEqual([[], []])
			expect(faulted.decisive).toBe(clean.decisive)
			expect(faulted.decisive).toBeGreaterThan(0)
			expect(clean.settled).toBe(clean.decisive)
			expect(faulted.settled).toBeLessThan(STUDY_AGREEMENT_BAR * faulted.decisive)
			expect(faulted.settled).toBeLessThan(clean.settled)
		})
	})
})
