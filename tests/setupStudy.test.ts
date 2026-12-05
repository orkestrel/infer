import { isRecord, parseJSON, seededRandom } from '@orkestrel/contract'
import { createLoopback, createScratch, destroyScratch } from '@orkestrel/test/server'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createBackbone, createSerialExecutor, MemorySource, readGGUFHeader } from '@src/core'
import {
	isStudyAgreementContinuation,
	isStudyAgreementReading,
	isStudyConsumerTurn,
	readStudyGenerationSettings,
} from '../studies/generation/index.js'
import { buildTinyChatBase } from './setup.js'
import {
	STUDY_AGREEMENT_DECISIVE,
	STUDY_AGREEMENT_DEFINITION,
	STUDY_AGREEMENT_SCENARIOS,
	STUDY_AGREEMENT_SIZE,
	STUDY_GENERATION_BOUNDS,
	STUDY_GENERATION_FLIP,
	STUDY_GENERATION_MODEL,
	STUDY_GUIDES_FIXTURE,
	STUDY_SEALED_NAMING,
	STUDY_SEALED_SEED,
	STUDY_SEALED_SIZES,
	STUDY_SEALED_SUBSET,
	answerStudyGenerationRequest,
	buildStudyAgreementContinuation,
	buildStudyAgreementDraw,
	buildStudyAgreementEvidence,
	buildStudyConsumerTurn,
	buildStudyGenerationManifest,
	buildStudyGenerationProfile,
	buildStudyGenerationRubric,
	buildStudySealedDraw,
	computeStudyPrefix,
	createStudyCorruptSource,
	createStudyGenerationFixture,
	readStudyGenerationRow,
	readStudyFreePort,
	readStudyGuideFixture,
	readStudyGuides,
	readStudyOllamaExecutable,
	readStudyPort,
	readStudyProfile,
	readStudyPrompts,
	readStudySetFiles,
	writeStudyGenerationStore,
} from './setupStudy.js'

describe('setupStudy harness', () => {
	it('writes the tiny chat base as the store blob its SHA-256 names, under a profile the driver admits', async () => {
		const scratch = createScratch({ prefix: 'learn-setup-study-' })
		try {
			const { store, digest } = writeStudyGenerationStore(scratch.path)
			const bytes = readFileSync(join(store, 'blobs', `sha256-${digest}`))
			expect(createHash('sha256').update(bytes).digest('hex')).toBe(digest)
			expect(bytes).toEqual(Buffer.from(buildTinyChatBase()))
			const profile = buildStudyGenerationProfile({
				url: 'http://127.0.0.1:9',
				store,
				digest,
				flip: STUDY_GENERATION_FLIP,
			})
			expect(readStudyGenerationSettings(profile)).toMatchObject({
				store,
				digest,
				predict: 6,
				reply: 8,
			})
		} finally {
			await destroyScratch(scratch)
		}
	})

	it('schedules each scenario of a declaration once per arm', () => {
		const manifest = buildStudyGenerationManifest(
			STUDY_AGREEMENT_DEFINITION,
			STUDY_AGREEMENT_SCENARIOS,
			STUDY_GENERATION_BOUNDS,
		)
		expect(manifest.schedule.map((trial) => trial.scenario)).toEqual(
			STUDY_AGREEMENT_SCENARIOS.map((scenario) => scenario.id),
		)
	})

	it('answers a raw generate request from the backbone’s greedy generation, with a plant in place', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 2048,
		})
		try {
			const body = JSON.stringify({
				model: STUDY_GENERATION_MODEL.name,
				prompt: 'Refund my order',
				raw: true,
				options: { num_predict: 4 },
			})
			const reply = await answerStudyGenerationRequest(backbone, body)
			const entries = isRecord(reply) && Array.isArray(reply.logprobs) ? reply.logprobs : []
			expect(reply).toMatchObject({
				done: true,
				prompt_eval_count: backbone.tokenizer.encode('Refund my order').length,
			})
			expect(entries.length).toBeLessThanOrEqual(4)
			const planted = await answerStudyGenerationRequest(backbone, body, { position: 0, token: 72 })
			const first =
				isRecord(planted) && Array.isArray(planted.logprobs) ? planted.logprobs[0] : undefined
			expect(first).toMatchObject({ bytes: Array.from(backbone.tokenizer.bytes(72)), logprob: 0 })
			const fixture = await createStudyGenerationFixture(backbone, { vram: 3 })
			try {
				const ps: unknown = parseJSON(await (await fetch(`${fixture.url}/api/ps`)).text())
				expect(ps).toEqual({ models: [{ name: STUDY_GENERATION_MODEL.name, size_vram: 3 }] })
			} finally {
				await fixture.destroy()
			}
		} finally {
			await backbone.destroy()
		}
	})

	it('builds synthetic evidence the study guards admit', () => {
		const evidence = buildStudyAgreementEvidence(STUDY_AGREEMENT_DECISIVE, [2])
		expect(isStudyAgreementContinuation(evidence[0]?.value)).toBe(true)
		expect(isStudyAgreementReading(evidence[1]?.value)).toBe(true)
		expect(
			buildStudyAgreementContinuation([2, 0.5]).entries.map((entry) => entry.top[1]?.logprob),
		).toEqual([-2, -0.5])
		expect(
			isStudyConsumerTurn(buildStudyConsumerTurn({ ollama: [1], learned: [1], ended: 'end' })),
		).toBe(true)
		const trial = { id: 'r1-s1-a1', scenario: 'main-0', arm: 'learn', repetition: 1 }
		expect(readStudyGenerationRow({ [trial.id]: evidence }, trial, 'reading', 'learn')).toBe(
			evidence[1]?.value,
		)
		expect(buildStudyGenerationRubric([]).criteria).toEqual([])
	})

	it('reads only the Markdown guides of a directory, each with its text', async () => {
		const scratch = createScratch({ prefix: 'learn-setup-guides-' })
		try {
			writeFileSync(join(scratch.path, 'cedar.md'), '# Cedar\n')
			writeFileSync(join(scratch.path, 'notes.txt'), 'skipped')
			expect(await readStudyGuides(scratch.path)).toEqual([{ name: 'cedar.md', text: '# Cedar\n' }])
		} finally {
			await destroyScratch(scratch)
		}
	})

	it('reads 53 guides from the committed fixture and refuses a copy with one byte changed', async () => {
		const scratch = createScratch({ prefix: 'learn-setup-guide-fixture-' })
		try {
			expect(await readStudyGuideFixture()).toHaveLength(53)
			const bytes = readFileSync(STUDY_GUIDES_FIXTURE)
			bytes.writeUInt8(bytes.readUInt8(bytes.length - 1) ^ 1, bytes.length - 1)
			const copy = join(scratch.path, 'guides.json.gz')
			writeFileSync(copy, bytes)
			await expect(readStudyGuideFixture(copy)).rejects.toThrow(
				`${copy} differs from the committed guides' pinned digest`,
			)
		} finally {
			await destroyScratch(scratch)
		}
	})

	it('builds the fresh set’s draw: its seed, sizes, authored lists, naming, and control subset', async () => {
		const held = (await readStudyPrompts('agreement')).map((row) => row.prompt)
		const draw = buildStudySealedDraw(buildTinyChatBase(), [], held)
		expect(draw.exclude).toBe(held)
		expect(draw).toMatchObject({
			sizes: STUDY_SEALED_SIZES,
			naming: STUDY_SEALED_NAMING,
			consumer: false,
			subset: STUDY_SEALED_SUBSET,
		})
		expect(draw.authored?.unicode).toHaveLength(146)
		expect([draw.random()]).toEqual([seededRandom(STUDY_SEALED_SEED)()])
		expect(held).toHaveLength(208)
		expect(held.every((prompt) => prompt !== '')).toBe(true)
		expect((await readStudyPrompts('absent-prefix')).length).toBe(0)
	})

	it('builds a draw whose generator the seed fixes and whose template renders a chat', () => {
		const first = buildStudyAgreementDraw(7, buildTinyChatBase(), [])
		const second = buildStudyAgreementDraw(7, buildTinyChatBase(), [])
		expect([first.random(), first.random()]).toEqual([second.random(), second.random()])
		expect(first.size).toEqual(STUDY_AGREEMENT_SIZE)
		expect(
			first.template.render([{ id: 'u', role: 'user', content: 'Hi' }], {
				addGenerationPrompt: true,
			}),
		).toContain('Hi')
		expect(first.tokenizer.encode('Hi').length).toBeGreaterThan(0)
	})

	it('reads a committed file as bytes and as JSON, and a profile by its name', async () => {
		const [file] = await readStudySetFiles(['studies/agreement/study.json'])
		expect(isRecord(file?.value) ? file.value.name : undefined).toBe('agreement')
		expect(file?.bytes.length).toBeGreaterThan(0)
		expect((await readStudyProfile('smollm2-135m')).settings).toMatchObject({
			store: 'tmp/studies/store',
		})
	})

	it('reads the Ollama binary from STUDY_OLLAMA when a test asks, and refuses it unset or naming no file', () => {
		const executable = process.env.STUDY_OLLAMA
		const inherited = executable === undefined ? {} : { STUDY_OLLAMA: executable }
		try {
			delete process.env.STUDY_OLLAMA
			expect(() => readStudyOllamaExecutable()).toThrow('Set STUDY_OLLAMA to the path')
			process.env.STUDY_OLLAMA = join(process.cwd(), 'tmp', 'no-such-ollama')
			expect(() => readStudyOllamaExecutable()).toThrow('Set STUDY_OLLAMA to the path')
			process.env.STUDY_OLLAMA = process.execPath
			expect(readStudyOllamaExecutable()).toBe(process.execPath)
		} finally {
			Reflect.deleteProperty(process.env, 'STUDY_OLLAMA')
			Object.assign(process.env, inherited)
		}
	})

	it('reads a free loopback port the host leaves unclaimed', async () => {
		const port = await readStudyFreePort()
		expect(port).toBeGreaterThan(0)
		expect(await readStudyPort(port)).toBe(true)
	})

	it('reads a held loopback port as taken and the freed port as free', async () => {
		const loopback = await createLoopback(createServer())
		expect(await readStudyPort(loopback.port)).toBe(false)
		await loopback.destroy()
		expect(await readStudyPort(loopback.port)).toBe(true)
	})

	it('measures the leading common prefix of two texts', () => {
		expect(computeStudyPrefix('abc', 'abc')).toBe(3)
		expect(computeStudyPrefix('abc', 'abd')).toBe(2)
		expect(computeStudyPrefix('abc', 'xyz')).toBe(0)
		expect(computeStudyPrefix('', 'abc')).toBe(0)
	})

	it('flips only the target Q4_K tensor scale high bytes with 0x40 in createStudyCorruptSource', async () => {
		const raw = new Uint8Array(640)
		for (let i = 0; i < raw.length; i++) raw[i] = i & 0xff
		const baseHeader = readGGUFHeader(buildTinyChatBase())
		const offset = 256
		const blockBytes = 144
		const fakeHeader = {
			...baseHeader,
			offset,
			tensors: [
				{
					name: 'blk.0.ffn_down_exps.weight',
					dimensions: [256, 2] as const,
					format: 'Q4_K' as const,
					offset: 0,
				},
			],
		}
		const corrupt = createStudyCorruptSource(
			new MemorySource(raw),
			fakeHeader,
			'blk.0.ffn_down_exps.weight',
		)
		expect(corrupt.mutated()).toBe(0)
		const slice = await corrupt.source.read(0, raw.length)
		expect(corrupt.mutated()).toBe(2)
		for (let i = 0; i < raw.length; i++) {
			const isScaleByte = i === offset + 1 || i === offset + blockBytes + 1
			expect(slice[i]).toBe(isScaleByte ? (raw[i] ?? 0) ^ 0x40 : raw[i])
		}
	})
})
