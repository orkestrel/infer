import type { StudyDefinition } from '@orkestrel/study'
import type { StudyGenerationSeries } from '../setupStudy.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { createBackbone, createSerialExecutor, MemorySource } from '@src/core'
import {
	StudyGenerationAdapter,
	compareStudyConsumerTurn,
	isStudyConsumerTurn,
	judgeStudyConsumer,
	scanStudyConsumerReply,
} from '../../studies/generation/index.js'
import { buildTinyChatBase } from '../setup.js'
import {
	STUDY_GENERATION_FLIP,
	buildStudyConsumerTurn,
	buildStudyGenerationProfile,
	buildStudyGenerationRubric,
	createStudyGenerationFixture,
	executeStudyGenerationSeries,
	readStudyGenerationRow,
	writeStudyGenerationStore,
} from '../setupStudy.js'

describe('a consumer turn comparison', () => {
	it.each([
		[
			'both reach the cap together',
			{ ollama: [1, 2, 3], learned: [1, 2, 3], ended: 'limit' as const },
			{ compared: 3, index: undefined, margin: undefined },
		],
		[
			'both end on an end token together',
			{ ollama: [1, 2], reason: 'stop', completion: 3, learned: [1, 2], ended: 'end' as const },
			{ compared: 3, index: undefined, margin: undefined },
		],
		[
			'learn ends where Ollama goes on',
			{ ollama: [1, 2, 3], margins: [4, 4, 0.25], learned: [1, 2], ended: 'end' as const },
			{ compared: 3, index: 2, margin: 0.25 },
		],
		[
			'Ollama ends where learn goes on',
			{
				ollama: [1, 2],
				reason: 'stop',
				completion: 3,
				learned: [1, 2, 3],
				ended: 'limit' as const,
			},
			{ compared: 3, index: 2, margin: undefined },
		],
		[
			'a stop string ends learn early',
			{ ollama: [1, 2, 3, 4], learned: [1, 2], ended: undefined },
			{ compared: 2, index: undefined, margin: undefined },
		],
		[
			'Ollama merged an entry, which ends the comparison before it',
			{
				ollama: [1, 2],
				margins: [4, 4, 4, 4],
				reason: 'stop',
				completion: 5,
				learned: [1, 2, 9],
				ended: 'end' as const,
			},
			{ compared: 2, index: undefined, margin: undefined },
		],
		[
			'a token differs mid-turn',
			{ ollama: [1, 2, 3], learned: [1, 9, 3], ended: 'limit' as const },
			{ compared: 3, index: 1, margin: 4 },
		],
	])('reads the first divergence when %s', (_, options, divergence) => {
		expect(compareStudyConsumerTurn(buildStudyConsumerTurn(options))).toEqual(divergence)
	})
})

describe('the provider invariants', () => {
	it.each([
		['hold for a faithful reply', {}, []],
		[
			'refuse deltas that do not join',
			{ deltas: ['a'] },
			['the deltas do not join to the content'],
		],
		[
			'refuse a truncation the reason does not name',
			{ truncated: true },
			['truncated is true for reason end'],
		],
		[
			'refuse usage that differs from the counts',
			{ usage: { prompt: 2, completion: 2, total: 5 } },
			[
				'usage counts 2 prompt tokens for 3',
				'usage counts 2 completion tokens for 3',
				'usage total differs from its sum',
			],
		],
	] as const)('scans a reply whose invariants %s', (_, reply, findings) => {
		expect(
			scanStudyConsumerReply(
				buildStudyConsumerTurn({ ollama: [1, 2], learned: [1, 2], ended: 'end', reply }),
			),
		).toEqual(findings)
	})
})

describe('a consumer judgment', () => {
	it.each([
		[
			'achieves a turn with no divergence',
			{ ollama: [1, 2], learned: [1, 2], ended: 'limit' as const },
			'divergence',
			'achieved',
		],
		[
			'achieves a divergence where Ollama hesitates',
			{ ollama: [1, 2], margins: [4, 0.5], learned: [1, 9], ended: 'limit' as const },
			'divergence',
			'achieved',
		],
		[
			'fails a divergence at a decisive position',
			{ ollama: [1, 2], learned: [7, 2], ended: 'limit' as const },
			'divergence',
			'unsuccessful',
		],
		[
			'leaves a divergence at Ollama’s end draw unknown',
			{ ollama: [1], reason: 'stop', completion: 2, learned: [1, 2], ended: 'limit' as const },
			'divergence',
			'unknown',
		],
		[
			'fails broken invariants',
			{ ollama: [1], learned: [1], ended: 'end' as const, reply: { content: 'a' } },
			'invariants',
			'unsuccessful',
		],
	] as const)('judges a recorded turn and %s', (_, options, property, verdict) => {
		const turn = buildStudyConsumerTurn(options)
		expect(isStudyConsumerTurn(JSON.parse(JSON.stringify(turn)))).toBe(true)
		expect(
			judgeStudyConsumer({
				trial: { id: 'r1-s1-a1', scenario: 'consumer-01', arm: 'agent', repetition: 1 },
				criterion: {
					id: 'consumer-01-turn-1-divergence',
					scenario: 'consumer-01',
					goal: 'turn-1',
					method: 'state',
					critical: true,
					assertion: { stratum: 'plain', property },
				},
				attempt: undefined,
				evidence: [{ event: 'turn', goal: 'turn-1', value: JSON.parse(JSON.stringify(turn)) }],
			}).verdict,
		).toBe(verdict)
	})

	it.each([
		['leaves a turn with a harness fault unknown', 'divergence', 'unknown'],
		['still judges that turn’s provider invariants', 'invariants', 'achieved'],
	] as const)('reads a faulted turn and %s', (_, property, verdict) => {
		const turn = {
			...buildStudyConsumerTurn({ ollama: [1, 2], learned: [7, 2], ended: 'limit' }),
			tokens: [],
			harness: 'Learn reads 3 prompt tokens where Ollama evaluated 4',
		}
		const value = JSON.parse(JSON.stringify(turn))
		expect(isStudyConsumerTurn(value)).toBe(true)
		const judgment = judgeStudyConsumer({
			trial: { id: 'r1-s1-a1', scenario: 'consumer-01', arm: 'agent', repetition: 1 },
			criterion: {
				id: `consumer-01-turn-1-${property}`,
				scenario: 'consumer-01',
				goal: 'turn-1',
				method: 'state',
				critical: true,
				assertion: { stratum: 'plain', property },
			},
			attempt: undefined,
			evidence: [{ event: 'turn', goal: 'turn-1', value }],
		})
		expect(judgment.verdict).toBe(verdict)
	})
})

describe('a consumer series over the protocol fixture and the tiny chat base', () => {
	const scenarios = [
		{
			id: 'consumer-system',
			goals: ['Where is my refund?', 'And the parcel?', 'Thanks'].map((content, index) => ({
				id: `turn-${index + 1}`,
				input: { content, system: 'You are brief.' },
			})),
		},
		{
			id: 'consumer-stop',
			goals: ['List two colors', 'List two cities'].map((content, index) => ({
				id: `turn-${index + 1}`,
				input: { content, stop: ['\n'] },
			})),
		},
		{
			id: 'consumer-planted',
			goals: [{ id: 'turn-1', input: { content: 'Plant this turn' } }],
		},
	]
	const definition: StudyDefinition = {
		name: 'consumer',
		version: '1',
		question: 'consumer',
		purpose: 'mechanism',
		driver: 'generation',
		arms: ['agent'],
		scenarios: scenarios.map((scenario) => scenario.id),
		order: [['agent']],
		retries: 0,
		rubric: 'rubric.json',
	}
	const scratch = createScratch({ prefix: 'learn-study-consumer-' })
	const runs: { series?: StudyGenerationSeries } = {}

	beforeAll(async () => {
		const { store, digest } = writeStudyGenerationStore(scratch.path)
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 2048,
		})
		const fixture = await createStudyGenerationFixture(backbone, {
			plants: new Map([['Plant this turn', { position: 0, token: 72 }]]),
		})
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
				directory: join(scratch.path, 'consumer'),
			})
		} finally {
			await fixture.destroy()
			await backbone.destroy()
		}
	}, 120_000)

	afterAll(() => destroyScratch(scratch))

	it('retains every turn with learn’s reply generated from the text Ollama read', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		expect(series.result.attempts.map((attempt) => attempt.failure)).toEqual([
			undefined,
			undefined,
			undefined,
		])
		const turns = series.result.manifest.schedule.flatMap((trial) =>
			series.result.manifest.scenarios
				.filter((scenario) => scenario.id === trial.scenario)
				.flatMap((scenario) => scenario.goals)
				.map((goal) => readStudyGenerationRow(series.evidence, trial, 'turn', goal.id)),
		)
		expect(turns).toHaveLength(6)
		for (const turn of turns) {
			if (!isStudyConsumerTurn(turn)) throw new Error('A turn was not retained')
			expect(turn.reply.prompt.length).toBe(turn.ollama.prompt)
			expect(scanStudyConsumerReply(turn)).toEqual([])
		}
	})

	it('grades every faithful turn achieved and the planted turn unsuccessful', () => {
		const { series } = runs
		if (series === undefined) throw new Error('The series did not run')
		const criteria = series.result.manifest.scenarios.flatMap((scenario) =>
			scenario.goals.flatMap((goal) =>
				(['divergence', 'invariants'] as const).map((property) => ({
					id: `${scenario.id}-${goal.id}-${property}`,
					scenario: scenario.id,
					goal: goal.id,
					method: 'state' as const,
					critical: property === 'divergence',
					assertion: { stratum: 'plain', property },
				})),
			),
		)
		const judgments = new StudyGenerationAdapter().grade({
			manifest: series.result.manifest,
			rubric: buildStudyGenerationRubric(criteria),
			attempts: series.result.attempts,
			evidence: series.evidence,
		})
		expect(
			judgments
				.filter((judgment) => judgment.verdict !== 'achieved')
				.map((judgment) => judgment.criterion),
		).toEqual(['consumer-planted-turn-1-divergence'])
		expect(judgments).toHaveLength(12)
	})
})
