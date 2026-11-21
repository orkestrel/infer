import { isRecord, parseJSON } from '@orkestrel/contract'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createBackbone, createSerialExecutor, MemorySource } from '@src/core'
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
	STUDY_GENERATION_BOUNDS,
	STUDY_GENERATION_FLIP,
	STUDY_GENERATION_MODEL,
	answerStudyGenerationRequest,
	buildStudyAgreementContinuation,
	buildStudyAgreementEvidence,
	buildStudyConsumerTurn,
	buildStudyGenerationManifest,
	buildStudyGenerationProfile,
	buildStudyGenerationRubric,
	createStudyGenerationFixture,
	readStudyGenerationRow,
	writeStudyGenerationStore,
} from './setupStudy.js'

describe('the study harness', () => {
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
})
