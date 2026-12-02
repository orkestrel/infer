import type { AgentChunk } from '@orkestrel/agent'
import type { BackboneInterface, TokenizerInterface } from '@src/core'
import type { StudyAgreementReplay, StudyAgreementRows } from '../../../studies/generation/index.js'
import { createAgent } from '@orkestrel/agent'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	computeTopK,
	createBackbone,
	createChatTemplate,
	createInferProvider,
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
	readStudyGenerationSettings,
} from '../../../studies/generation/index.js'
import {
	computeGenerationParity,
	createRecordingBackbone,
	SERVICE_MESSAGES,
	SERVICE_QUESTION,
	UNCLEAN_TEXT,
} from '../../setup.js'
import { OLLAMA_MODELS, SERVICE_EXECUTORS } from '../../setupServer.js'
import {
	STUDY_COMPRESSED_FAULTS,
	STUDY_COMPRESSED_GENERATION,
	STUDY_COMPRESSED_REPLAYS,
	STUDY_SEALED_FILES,
	buildStudyAgreementContinuation,
	collectStudyAgreementMisses,
	flipStudyByte,
	swapStudyByte,
	computeStudyAgreementStrata,
	computeStudyRowsDigest,
	readStudyProfile,
	scanStudyFault,
} from '../../setupStudy.js'

// These proofs read the three Ollama files of SmolLM2-135M-Instruct, whose blobs
// tests/setupServices.ts requires by digest, and the three committed replays
// tests/services/ollama/fixtures/compressed{Q8,Q6K,Q4KM}.json, rendered on 2026-11-22 from the
// fresh sealed set's three recordings, each checked by its own digest. Learn loads each blob as
// Ollama wrote it, reads its rows in the strict mode on 15 Node workers under the limit the sealed
// profile names, and scores them against Ollama's recorded continuations. Each planted file fault
// is built in memory from the clean blob and read on the control subset, the first four main
// scenarios of each stratum.

describe.each(OLLAMA_MODELS)(
	'SmolLM2-135M-Instruct $name, read from Ollama’s own file against Ollama’s recording',
	(model) => {
		const sealed = requireValue(STUDY_SEALED_FILES[model.key], `the sealed ${model.key} file`)
		const replayed = requireValue(STUDY_COMPRESSED_REPLAYS[model.key], `the ${model.key} replay`)
		const faults = requireValue(STUDY_COMPRESSED_FAULTS[model.key], `the ${model.key} faults`)
		const read: {
			digest?: string
			replay?: StudyAgreementReplay
			custody?: string
			rows?: StudyAgreementRows
			tokenizer?: TokenizerInterface
			duration?: number
			arms?: ReadonlyMap<string, StudyAgreementRows>
			scans?: ReadonlyMap<string, ReturnType<typeof scanStudyFault> & { readonly named: number }>
		} = {}

		beforeAll(async () => {
			const settings = readStudyGenerationSettings(await readStudyProfile(sealed.profile))
			const text = await readFile(replayed.path, 'utf8')
			read.digest = createHash('sha256').update(text).digest('hex')
			const replay = parseStudyAgreementReplay(text)
			if (replay === undefined) throw new Error(`${replayed.path} holds no replay`)
			read.replay = replay
			const bytes = new Uint8Array(await readFile(model.path))
			const header = readGGUFHeader(bytes)
			const planted = faults.map((fault) => ({
				name: fault.name,
				plant: fault.plant(bytes, header),
				rule: fault.rule,
			}))
			read.scans = new Map(
				planted.map((entry) => [
					entry.name,
					{ ...scanStudyFault(bytes, entry.plant, entry.rule), named: entry.plant.named },
				]),
			)
			const backbone = await createBackbone(new MemorySource(bytes), {
				executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
				strict: true,
				limit: settings.limit,
			})
			try {
				read.custody = backbone.digest
				read.tokenizer = backbone.tokenizer
				const started = performance.now()
				read.rows = await new StudyAgreementReader({ backbone, computeTopK }).collect(
					replay.recording,
				)
				read.duration = performance.now() - started
			} finally {
				await backbone.destroy()
			}
			const subset = {
				...replay.recording,
				criteria: replay.recording.criteria.filter((criterion) => criterion.id.endsWith('-subset')),
			}
			const arms: Array<readonly [string, StudyAgreementRows]> = []
			for (const entry of planted) {
				const faulted = await createBackbone(new MemorySource(entry.plant.bytes), {
					executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
					strict: true,
					limit: settings.limit,
				})
				try {
					arms.push([
						entry.name,
						await new StudyAgreementReader({ backbone: faulted, computeTopK }).collect(subset),
					])
				} finally {
					await faulted.destroy()
				}
			}
			read.arms = new Map(arms)
		}, 3_600_000)

		it('reads the committed replay under its pinned digest, rendered from the sealed result', () => {
			expect(read.digest).toBe(replayed.digest)
			expect(read.replay?.sources.map((source) => source.result)).toEqual([replayed.result])
			expect(read.replay?.recording.continuations.size).toBe(282)
			expect(read.replay?.recording.criteria).toHaveLength(35)
		})

		it('loads Ollama’s blob under its census digest, the digest the sealed profile and Ollama’s registry name', () => {
			expect(read.custody).toBe(model.digest)
			expect(model.digest).toBe(sealed.blob)
			expect(model.pin.digests.get('model.gguf')).toBe(model.digest)
		})

		it('reads learn’s rows under the digest recorded before any score was read', () => {
			const rows = requireValue(read.rows, 'the rows')
			console.info(
				`learn’s rows on ${model.name}: ${rows.readings.size} reads, ${rows.harness.size} harness faults, digest ${computeStudyRowsDigest(rows)}, forced read ${((read.duration ?? 0) / 1000).toFixed(1)} s`,
			)
			expect(rows.harness.size).toBe(0)
			expect(computeStudyRowsDigest(rows)).toBe(replayed.rows)
		})

		it('meets the bar in every stratum that holds its decisive floor, and reports the rest unread', () => {
			const rows = requireValue(read.rows, 'the rows')
			const criteria = requireValue(read.replay, 'the replay').recording.criteria
			const readings = computeStudyAgreementStrata(criteria, 'bar', rows)
			for (const reading of readings)
				console.info(`${model.name}, ${describeStudyAgreementStratum(reading)}`)
			expect(readings.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
			expect(readings.map((reading) => reading.decisive)).toEqual(
				STUDY_AGREEMENT_STRATA.map((stratum) => replayed.decisive[stratum]),
			)
			expect(
				readings.every((reading) => reading.missing.length === 0 && reading.harness.length === 0),
			).toBe(true)
			expect(
				criteria
					.filter((criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'))
					.map((criterion) => judgeStudyAgreementStratum(criterion, rows).verdict),
			).toEqual(
				STUDY_AGREEMENT_STRATA.map((stratum) =>
					(replayed.decisive[stratum] ?? 0) >= STUDY_AGREEMENT_FLOOR ? 'achieved' : 'unknown',
				),
			)
		})

		it('reads the shifted read below the bar in every stratum, over the stratum and over the control subset', () => {
			const rows = requireValue(read.rows, 'the rows')
			const criteria = requireValue(read.replay, 'the replay').recording.criteria
			const readings = [
				...computeStudyAgreementStrata(criteria, 'shifted', rows),
				...computeStudyAgreementStrata(criteria, 'subset-shifted', rows),
			]
			expect(readings.map((reading) => reading.stratum)).toEqual([
				...STUDY_AGREEMENT_STRATA,
				...STUDY_AGREEMENT_STRATA,
			])
			for (const reading of readings) {
				console.info(
					`${model.name}, shifted one position: ${describeStudyAgreementStratum(reading)}`,
				)
				expect(reading.decisive).toBeGreaterThan(0)
				expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
			}
		})

		it('reads each planted file fault below the bar in every stratum it reads, each under the clean reading of the same subset', () => {
			const rows = requireValue(read.rows, 'the rows')
			const criteria = requireValue(read.replay, 'the replay').recording.criteria
			const clean = computeStudyAgreementStrata(criteria, 'subset', rows)
			expect([...(read.arms ?? new Map()).keys()]).toEqual(faults.map((fault) => fault.name))
			for (const [name, arm] of read.arms ?? new Map<string, StudyAgreementRows>()) {
				const scan = requireValue(read.scans?.get(name), `the ${name} fault’s scan`)
				expect(scan.exact).toBe(true)
				expect(scan.changed).toBeGreaterThan(0)
				expect(scan.changed).toBeLessThanOrEqual(scan.named)
				const faulted = computeStudyAgreementStrata(criteria, 'subset', arm)
				expect(faulted.map((reading) => reading.stratum)).toEqual(STUDY_AGREEMENT_STRATA)
				for (const [index, reading] of faulted.entries()) {
					const control = requireValue(clean[index], 'the clean reading')
					console.info(
						`${model.name}, ${name} fault (${scan.named} bytes named, ${scan.changed} changed): ${describeStudyAgreementStratum(reading)}; the clean reading of the subset: ${control.settled} of ${control.decisive}`,
					)
					expect(reading.decisive).toBe(control.decisive)
					expect(reading.decisive).toBeGreaterThan(0)
					expect(reading.settled).toBeLessThan(STUDY_AGREEMENT_BAR * reading.decisive)
					expect(reading.settled).toBeLessThan(control.settled)
				}
			}
		})

		it('lists every disagreement with Ollama’s margin to learn’s pick', () => {
			const rows = requireValue(read.rows, 'the rows')
			const tokenizer = requireValue(read.tokenizer, 'the tokenizer')
			const criteria = requireValue(read.replay, 'the replay').recording.criteria.filter(
				(criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'),
			)
			const misses = criteria.flatMap((criterion) =>
				collectStudyAgreementMisses(criterion, rows, tokenizer).map((miss) => ({
					stratum: criterion.assertion.stratum,
					...miss,
				})),
			)
			console.info(
				`${model.name}: ${misses.length} disagreements, ${misses.filter((miss) => miss.decisive).length} decisive: ${JSON.stringify(misses)}`,
			)
			expect(
				misses.every((miss) => miss.margin === undefined || Number.isFinite(miss.margin)),
			).toBe(true)
			expect(
				misses.every((miss) => !miss.decisive || miss.margin === undefined || miss.margin >= 1),
			).toBe(true)
		})

		it('writes the same 16 greedy tokens on 15 Node workers and on the serial executor', async () => {
			const bytes = new Uint8Array(await readFile(model.path))
			const readings: Array<
				readonly [string, Awaited<ReturnType<typeof computeGenerationParity>>['generations']]
			> = []
			for (const [label, create] of SERVICE_EXECUTORS) {
				const reading = await computeGenerationParity(bytes, [STUDY_COMPRESSED_GENERATION], create)
				console.info(`${model.name} ${label}: ${JSON.stringify(reading.generations)}`)
				readings.push([label, reading.generations])
			}
			expect(readings.map(([label]) => label)).toEqual(SERVICE_EXECUTORS.map(([label]) => label))
			expect(
				readings.map(([, generations]) =>
					generations.map(([tokens, reason]) => [tokens.length, reason]),
				),
			).toEqual(SERVICE_EXECUTORS.map(() => [[16, 'limit']]))
			expect(readings[0]?.[1]).toEqual(readings[1]?.[1])
		}, 1_800_000)
	},
)

describe('an infer provider on Ollama’s SmolLM2-135M-Instruct q4_K_M file through createAgent with default options, over 15 Node workers', () => {
	const model = requireValue(
		OLLAMA_MODELS.find((entry) => entry.key === 'q4km'),
		'the q4_K_M file',
	)
	const held: { inner?: BackboneInterface } = {}

	beforeAll(async () => {
		held.inner = await createBackbone(
			new MemorySource(new Uint8Array(await readFile(model.path))),
			{ executor: createThreadExecutor(createNodeThreadHost({ size: 15 })) },
		)
	}, 600_000)

	afterAll(() => held.inner?.destroy())

	it('streams a reply whose token chunks join to its content, the text of its draws, with usage counting the prompt and every draw', async () => {
		const inner = requireValue(held.inner, 'the backbone')
		const { backbone, generations } = createRecordingBackbone(inner)
		const { tokenizer } = backbone
		const prompt = tokenizer.encode(
			createChatTemplate({
				source: requireValue(tokenizer.template, 'the chat template the file carries'),
				bosToken: tokenizer.decode([requireValue(tokenizer.begin, 'the begin token')]),
				eosToken: tokenizer.decode([requireValue(tokenizer.end, 'the end token')]),
			}).render(SERVICE_MESSAGES, { addGenerationPrompt: true }),
		)
		expect([inner.digest, inner.strict, inner.limit]).toStrictEqual([model.digest, false, 128])
		const run = createAgent(createInferProvider({ backbone })).stream({
			prompt: { content: SERVICE_QUESTION },
		})
		const chunks: AgentChunk[] = []
		for await (const chunk of run.events) chunks.push(chunk)
		const result = await run.result
		const deltas = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
		const [sent, tokens, reason] = requireValue(generations.calls.at(-1), 'the recorded generation')
		console.info(
			`createAgent reply on the q4_K_M file at the provider’s default sampler: ${JSON.stringify(result.content)}, ${deltas.length} token chunks, ${tokens.length} tokens, ${reason}, usage ${JSON.stringify(result.usage)}`,
		)
		expect(generations.count).toBe(1)
		expect(sent).toStrictEqual(prompt)
		expect(deltas.length).toBeGreaterThan(0)
		expect(deltas.join('')).toBe(result.content)
		expect(result.content).toBe(tokenizer.decode(tokens))
		expect(result.content).not.toMatch(UNCLEAN_TEXT)
		const completion = tokens.length + (reason === 'end' ? 1 : 0)
		expect(result.usage).toStrictEqual({
			prompt: prompt.length,
			completion,
			total: prompt.length + completion,
		})
		expect(result.partial).toBe(false)
	})
})

describe('the instruments the reading plants its faults and lists its disagreements with', () => {
	it('swaps a byte’s nibbles and flips its exponent bit', () => {
		expect([
			swapStudyByte(0x1f),
			swapStudyByte(0xa0),
			flipStudyByte(0x3c),
			flipStudyByte(0x7c),
		]).toEqual([0xf1, 0x0a, 0x7c, 0x3c])
	})

	it('scans a faulted copy exact, and refuses one that moved a byte it does not name or left a named byte alone', () => {
		const bytes = Uint8Array.from([0x12, 0x34, 0x56, 0x78])
		const mask = Uint8Array.from([1, 0, 1, 0])
		const fault = {
			bytes: Uint8Array.from([0x21, 0x34, 0x65, 0x78]),
			mask,
			named: 2,
		}
		expect(scanStudyFault(bytes, fault, swapStudyByte)).toEqual({ exact: true, changed: 2 })
		const moved = { ...fault, bytes: Uint8Array.from([0x21, 0x35, 0x65, 0x78]) }
		expect(scanStudyFault(bytes, moved, swapStudyByte).exact).toBe(false)
		const left = { ...fault, bytes: Uint8Array.from([0x21, 0x34, 0x56, 0x78]) }
		expect(scanStudyFault(bytes, left, swapStudyByte).exact).toBe(false)
	})

	it('reads one digest for rows whatever order they were collected in, and another for one changed pick', () => {
		const first = { prompt: 4, tokens: [1, 2], picks: [1, 2, 3] }
		const second = { prompt: 5, tokens: [7], picks: [7, 8] }
		const rows = {
			readings: new Map([
				['a', first],
				['b', second],
			]),
			harness: new Set<string>(),
		}
		const reversed = {
			readings: new Map([
				['b', second],
				['a', first],
			]),
			harness: new Set<string>(),
		}
		const changed = {
			readings: new Map([
				['a', { ...first, picks: [1, 9, 3] }],
				['b', second],
			]),
			harness: new Set<string>(),
		}
		expect(computeStudyRowsDigest(rows)).toBe(computeStudyRowsDigest(reversed))
		expect(computeStudyRowsDigest(changed)).not.toBe(computeStudyRowsDigest(rows))
	})

	it('lists a disagreement’s margin from Ollama’s alternatives, and none for a pick outside them', () => {
		const rows = {
			continuations: new Map([['a', buildStudyAgreementContinuation([2, 0.5, 3])]]),
			readings: new Map([['a', { prompt: 4, tokens: [0, 1, 2], picks: [0, 999, 998, 0] }]]),
			harness: new Set<string>(),
		}
		const criterion = {
			id: 'prose-bar',
			goal: 'learn',
			assertion: { stratum: 'prose', main: ['a'], reserve: [], shift: 0 },
		}
		expect(
			collectStudyAgreementMisses(criterion, rows, {
				bytes: (id: number) => (id === 999 ? Uint8Array.of(255) : Uint8Array.of(id % 256)),
			}),
		).toEqual([
			{ scenario: 'a', position: 1, decisive: false, margin: 0.5 },
			{ scenario: 'a', position: 2, decisive: true },
		])
	})
})
