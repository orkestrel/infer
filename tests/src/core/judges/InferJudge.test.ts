import type { JudgeQuestion, JudgeRequest } from '@orkestrel/agent'
import type { BackboneInterface, HeadInterface } from '@src/core'
import type { HeadFixture } from '../../../setup.js'
import {
	collectQuestionKeys,
	isJudgeAbortError,
	isJudgeError,
	measureAnswer,
	requireJudgeResult,
	scanJudgmentTies,
} from '@orkestrel/agent'
import { captureError, requireValue } from '@orkestrel/test'
import {
	Adapter,
	buildHeadGGUF,
	digestBytes,
	createBackbone,
	createBackbonePool,
	createHead,
	Head,
	INFER_MODEL_PREFIX,
	InferJudge,
	MemorySource,
	SerialExecutor,
} from '@src/core'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildHeadFixture,
	buildTinyBase,
	buildTinyWeights,
	computeReferenceDistribution,
	computeReferenceFeature,
	computeReferenceReadoutAnswer,
	createRecordingExecutor,
	JUDGE_QUESTIONS,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const BASE = buildTinyBase()
const WEIGHTS = buildTinyWeights()
const STATE = 'hello world'
const SIGNAL = new AbortController().signal

describe('InferJudge', () => {
	const recording = createRecordingExecutor(new SerialExecutor())
	const held: {
		setup?: {
			readonly backbone: BackboneInterface
			readonly fixtures: readonly HeadFixture[]
			readonly files: ReadonlyArray<Uint8Array<ArrayBuffer>>
			readonly heads: readonly HeadInterface[]
			readonly judge: InferJudge
		}
	} = {}
	const request: JudgeRequest = { state: STATE, questions: JUDGE_QUESTIONS }

	beforeAll(async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			strict: true,
			limit: 12,
		})
		const fixtures = await Promise.all([
			buildHeadFixture(JUDGE_QUESTIONS.choice, backbone.digest, 1, 11),
			buildHeadFixture(JUDGE_QUESTIONS.score, backbone.digest, 3, 21),
			buildHeadFixture(JUDGE_QUESTIONS.noul, backbone.digest, 1, 31),
		])
		const files = fixtures.map((fixture) => buildHeadGGUF(fixture.record, fixture.weights))
		const heads = await Promise.all(
			files.map(async (bytes) => createHead(new MemorySource(bytes), { backbone })),
		)
		const judge = new InferJudge({ backbone, heads })
		held.setup = { backbone, fixtures, files, heads, judge }
	})

	afterAll(() => held.setup?.backbone.destroy())

	it('answers a choice, a score, and a noul with the distributions of an independent forward and head', async () => {
		const { backbone, fixtures, judge } = requireValue(held.setup, 'the judge setup')
		const result = await judge.ask(request, SIGNAL)
		const tokens = backbone.tokenizer.encode(STATE)
		expect(() => requireJudgeResult(request, result)).not.toThrow()
		expect(result.refusals).toBeUndefined()
		for (const [index, [id, question]] of Object.entries(JUDGE_QUESTIONS).entries()) {
			const fixture = requireValue(fixtures[index], `a head fixture for ${id}`)
			const answer = requireValue(result.answers[id], `an answer to ${id}`)
			expect(scanJudgmentTies(question, answer)).toStrictEqual([])
			const reference = computeReferenceDistribution(
				fixture.weights,
				fixture.record.calibration,
				computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, tokens, fixture.record.depth),
			)
			const expected = collectQuestionKeys(question).map(
				(key) => reference[fixture.record.labels.indexOf(key)] ?? Number.NaN,
			)
			const actual =
				answer.form === 'noul'
					? [answer.noul, 1 - answer.noul]
					: answer.form === 'score'
						? answer.probabilities
						: Object.values(answer.probabilities)
			expect(actual).toHaveLength(expected.length)
			expect(actual.every((value, lane) => Math.abs(value - (expected[lane] ?? 0)) < 1e-4)).toBe(
				true,
			)
			expect(measureAnswer(answer).probability).toBeGreaterThan(0)
		}
	})

	it('embeds the state once per depth its bound heads read', async () => {
		const { judge } = requireValue(held.setup, 'the judge setup')
		const before = recording.multiplies.count
		await judge.ask(request, SIGNAL)
		expect(recording.multiplies.count - before).toBe(4 * 1 + 4 * 3)
		const shallow = recording.multiplies.count
		await judge.ask({ state: STATE, questions: { noul: JUDGE_QUESTIONS.noul } }, SIGNAL)
		expect(recording.multiplies.count - shallow).toBe(4)
	})

	it('names the base digest and the head digests in its model, and defaults its id and name', async () => {
		const { backbone, files, heads, judge } = requireValue(held.setup, 'the judge setup')
		const digests = await Promise.all(files.map(async (bytes) => digestBytes(bytes)))
		expect(judge.model).toBe(
			`${INFER_MODEL_PREFIX}${[backbone.digest, ...digests.toSorted()].join('+')}`,
		)
		expect((await judge.ask(request, SIGNAL)).model).toBe(judge.model)
		expect(judge.name).toBe('infer')
		expect(judge.id).toMatch(
			/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
		)
		expect(new InferJudge({ backbone, heads }).id).not.toBe(judge.id)
		const named = new InferJudge({
			id: 'triage-1',
			name: 'triage',
			backbone,
			heads: heads.slice(1),
		})
		expect([named.id, named.name]).toStrictEqual(['triage-1', 'triage'])
		expect(named.model).not.toBe(judge.model)
	})

	it('binds a question by its content: another id binds, and a change to what it asks is refused by its key', async () => {
		const { judge } = requireValue(held.setup, 'the judge setup')
		const renamed = await judge.ask(
			{ state: STATE, questions: { ticket: JUDGE_QUESTIONS.choice } },
			SIGNAL,
		)
		const original = await judge.ask(
			{ state: STATE, questions: { choice: JUDGE_QUESTIONS.choice } },
			SIGNAL,
		)
		expect(renamed.answers['ticket']).toStrictEqual(original.answers['choice'])
		const changed: Readonly<Record<string, JudgeQuestion>> = {
			worded: { ...JUDGE_QUESTIONS.choice, instructions: 'Which queue fits this ticket?' },
			reordered: {
				form: 'choice',
				instructions: 'Which label fits this ticket?',
				criteria: { bug: null, billing: 'Payments and refunds', other: 'Anything else' },
			},
			described: {
				form: 'score',
				instructions: 'How severe is the reported issue?',
				criteria: ['Cosmetic', 'Degraded', 'Blocking'],
			},
			bare: { form: 'noul' },
		}
		const result = await judge.ask({ state: STATE, questions: changed }, SIGNAL)
		expect(result.answers).toStrictEqual({})
		expect(result.refusals).toStrictEqual(
			Object.fromEntries(
				Object.entries(changed).map(([id, question]) => [
					id,
					{ missing: collectQuestionKeys(question) },
				]),
			),
		)
		expect(() => requireJudgeResult({ state: STATE, questions: changed }, result)).not.toThrow()
	})

	it('refuses a question whose bound head carries other labels than its candidate keys', async () => {
		const { backbone, fixtures } = requireValue(held.setup, 'the judge setup')
		const fixture = requireValue(fixtures[1], 'the score head fixture')
		const mislabelled = new Head({
			digest: 'f'.repeat(64),
			record: { ...fixture.record, labels: ['low', 'middle', 'high'] },
			weights: fixture.weights,
			strict: true,
		})
		const result = await new InferJudge({ backbone, heads: [mislabelled] }).ask(
			{ state: STATE, questions: { severity: JUDGE_QUESTIONS.score } },
			SIGNAL,
		)
		expect(result.refusals).toStrictEqual({ severity: { missing: ['0', '1', '2'] } })
	})

	it('answers a JSON state as its JSON text', async () => {
		const { backbone, judge } = requireValue(held.setup, 'the judge setup')
		const state = { a: 7 }
		expect(backbone.tokenizer.encode(JSON.stringify(state)).length).toBeLessThanOrEqual(12)
		const asRecord = await judge.ask({ state, questions: JUDGE_QUESTIONS }, SIGNAL)
		const asText = await judge.ask(
			{ state: JSON.stringify(state), questions: JUDGE_QUESTIONS },
			SIGNAL,
		)
		expect(asRecord.answers).toStrictEqual(asText.answers)
		expect(asRecord.answers).not.toStrictEqual((await judge.ask(request, SIGNAL)).answers)
	})

	it('admits a state at the limit and refuses one past it with QUESTION before any inference', async () => {
		const { judge } = requireValue(held.setup, 'the judge setup')
		const at = await judge.ask({ state: 'abcdefghijkl', questions: JUDGE_QUESTIONS }, SIGNAL)
		expect(Object.keys(at.answers)).toStrictEqual(['choice', 'noul', 'score'])
		const before = recording.multiplies.count
		const error = await judge
			.ask({ state: 'abcdefghijklm', questions: JUDGE_QUESTIONS }, SIGNAL)
			.catch((caught: unknown) => caught)
		expect(isJudgeError(error)).toBe(true)
		expect(error).toMatchObject({ code: 'QUESTION', context: { tokens: 13, limit: 12 } })
		expect(recording.multiplies.count).toBe(before)
	})

	it('refuses a state past limit times span UTF-8 bytes with QUESTION before encoding, and encodes one at the bound', async () => {
		const { backbone, judge } = requireValue(held.setup, 'the judge setup')
		const { span } = backbone.tokenizer
		const bound = backbone.limit * span
		const before = recording.multiplies.count
		const over = await judge
			.ask({ state: 'a'.repeat(bound + 1), questions: JUDGE_QUESTIONS }, SIGNAL)
			.catch((caught: unknown) => caught)
		expect(isJudgeError(over)).toBe(true)
		expect(over).toMatchObject({ code: 'QUESTION', context: { limit: 12, span } })
		expect(String(over)).toContain(String(bound))
		const at = await judge
			.ask({ state: 'a'.repeat(bound), questions: JUDGE_QUESTIONS }, SIGNAL)
			.catch((caught: unknown) => caught)
		expect(at).toMatchObject({ code: 'QUESTION', context: { tokens: bound, limit: 12 } })
		expect(recording.multiplies.count).toBe(before)
	})

	it('refuses a malformed request with QUESTION, naming a malformed question by its id', async () => {
		const { judge } = requireValue(held.setup, 'the judge setup')
		for (const [malformed, text] of [
			[{ state: STATE, questions: {} }, 'judge error: no questions'],
			[{ state: '', questions: JUDGE_QUESTIONS }, 'judge error: state is not a judge entry'],
			[
				{ state: STATE, questions: { lonely: { form: 'choice', criteria: { only: null } } } },
				'lonely',
			],
		] as const) {
			const error = await judge.ask(malformed, SIGNAL).catch((caught: unknown) => caught)
			expect(isJudgeError(error)).toBe(true)
			expect(error).toMatchObject({ code: 'QUESTION' })
			expect(String(error)).toContain(text)
		}
	})

	it('throws a JudgeAbortError with an empty partial for a signal aborted before the call', async () => {
		const { judge } = requireValue(held.setup, 'the judge setup')
		const error = await judge.ask(request, AbortSignal.abort()).catch((caught: unknown) => caught)
		expect(isJudgeAbortError(error)).toBe(true)
		expect(error).toMatchObject({ code: 'ABORT', partial: { model: judge.model, answers: {} } })
	})

	it('throws a JudgeAbortError carrying the refusals and the answers of the depths that finished', async () => {
		const { files } = requireValue(held.setup, 'the judge setup')
		const controller = new AbortController()
		const stopping = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === 5) controller.abort()
		})
		const aborting = await createBackbone(new MemorySource(BASE), {
			executor: stopping.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => aborting.destroy())
		const bound = await Promise.all(
			files.map(async (bytes) => createHead(new MemorySource(bytes), { backbone: aborting })),
		)
		const cancelled = new InferJudge({ backbone: aborting, heads: bound })
		const error = await cancelled
			.ask(
				{ state: STATE, questions: { ...JUDGE_QUESTIONS, bare: { form: 'noul' } } },
				controller.signal,
			)
			.catch((caught: unknown) => caught)
		expect(isJudgeAbortError(error)).toBe(true)
		expect(error).toMatchObject({
			partial: { model: cancelled.model, refusals: { bare: { missing: ['true', 'false'] } } },
		})
		expect(error).not.toHaveProperty('cause')
		expect(error).toHaveProperty(['partial', 'answers', 'choice', 'form'], 'choice')
		expect(error).toHaveProperty(['partial', 'answers', 'noul', 'form'], 'noul')
		expect(error).not.toHaveProperty(['partial', 'answers', 'score'])
		expect(stopping.multiplies.count).toBe(8)
	})

	it('refuses heads that do not fit its backbone, and two heads of one signature, with BINDING', async () => {
		const { backbone, fixtures, heads } = requireValue(held.setup, 'the judge setup')
		const { record, weights } = requireValue(fixtures[0], 'the choice head fixture')
		for (const changed of [
			{ ...record, base: 'f'.repeat(64) },
			{ ...record, depth: TINY_ARCHITECTURE.layers + 1 },
		]) {
			expect(
				captureError(
					() =>
						new InferJudge({
							backbone,
							heads: [new Head({ digest: 'f'.repeat(64), record: changed, weights, strict: true })],
						}),
				),
			).toMatchObject({ code: 'BINDING' })
		}
		const twin = new Head({
			digest: 'f'.repeat(64),
			record: { ...record, seed: 99 },
			weights,
			strict: true,
		})
		expect(
			captureError(() => new InferJudge({ backbone, heads: [heads[0] ?? twin, twin] })),
		).toMatchObject({
			code: 'BINDING',
		})
	})

	it("answers concurrent asks over a pool of backbones with the lone judge's answers and model", async () => {
		const { heads, judge } = requireValue(held.setup, 'the judge setup')
		const pool = await createBackbonePool({
			create: async () =>
				createBackbone(new MemorySource(BASE), {
					executor: new SerialExecutor(),
					strict: true,
					limit: 12,
				}),
			size: 2,
		})
		onTestFinished(() => pool.destroy())
		const pooled = new InferJudge({ backbone: pool, heads })
		const other: JudgeRequest = { state: 'hi there', questions: JUDGE_QUESTIONS }
		const answers = await Promise.all([pooled.ask(request, SIGNAL), pooled.ask(other, SIGNAL)])
		const alone = await Promise.all([judge.ask(request, SIGNAL), judge.ask(other, SIGNAL)])
		expect(answers).toStrictEqual(alone)
		expect(pooled.model).toBe(judge.model)
	})

	it('answers unbound choice, score, and noul questions through constrained readout matching step-by-step score', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 96,
		})
		onTestFinished(() => backbone.destroy())
		const judge = new InferJudge({ backbone, readout: true })
		expect(judge.model).toBe(`${INFER_MODEL_PREFIX}${backbone.digest}`)
		const result = await judge.ask(request, SIGNAL)
		expect(() => requireJudgeResult(request, result)).not.toThrow()
		expect(result.refusals).toBeUndefined()
		for (const [id, question] of Object.entries(JUDGE_QUESTIONS)) {
			const expected = await computeReferenceReadoutAnswer(backbone, STATE, question)
			const actual = requireValue(result.answers[id], `a readout answer for ${id}`)
			expect(scanJudgmentTies(question, actual)).toStrictEqual([])
			const actualProbs =
				actual.form === 'noul'
					? [actual.noul, 1 - actual.noul]
					: actual.form === 'score'
						? actual.probabilities
						: Object.values(actual.probabilities)
			const expectedProbs =
				expected.form === 'noul'
					? [expected.noul, 1 - expected.noul]
					: expected.form === 'score'
						? expected.probabilities
						: Object.values(expected.probabilities)
			expect(actualProbs).toHaveLength(expectedProbs.length)
			expect(
				actualProbs.every((value, lane) => Math.abs(value - (expectedProbs[lane] ?? 0)) < 1e-4),
			).toBe(true)
			expect(measureAnswer(actual).probability).toBeGreaterThan(0)
		}
	})

	it('combines bound fitted heads with constrained readout for unbound questions and supports pools', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 96,
		})
		onTestFinished(() => backbone.destroy())
		const choiceFixture = await buildHeadFixture(JUDGE_QUESTIONS.choice, backbone.digest, 1, 11)
		const choiceHead = await createHead(
			new MemorySource(buildHeadGGUF(choiceFixture.record, choiceFixture.weights)),
			{ backbone },
		)
		const hybrid = new InferJudge({ backbone, heads: [choiceHead], readout: true })
		const headOnly = new InferJudge({ backbone, heads: [choiceHead] })
		const readoutOnly = new InferJudge({ backbone, readout: true })
		const combined = await hybrid.ask(request, SIGNAL)
		expect(combined.refusals).toBeUndefined()
		expect(combined.answers['choice']).toStrictEqual(
			(await headOnly.ask({ state: STATE, questions: { choice: JUDGE_QUESTIONS.choice } }, SIGNAL))
				.answers['choice'],
		)
		expect(combined.answers['noul']).toStrictEqual(
			(await readoutOnly.ask({ state: STATE, questions: { noul: JUDGE_QUESTIONS.noul } }, SIGNAL))
				.answers['noul'],
		)

		const pool = await createBackbonePool({
			create: async () =>
				createBackbone(new MemorySource(BASE), {
					executor: new SerialExecutor(),
					strict: true,
					limit: 96,
				}),
			size: 2,
		})
		onTestFinished(() => pool.destroy())
		const pooled = new InferJudge({ backbone: pool, readout: true })
		expect(
			await pooled.ask({ state: STATE, questions: { noul: JUDGE_QUESTIONS.noul } }, SIGNAL),
		).toStrictEqual(
			await readoutOnly.ask({ state: STATE, questions: { noul: JUDGE_QUESTIONS.noul } }, SIGNAL),
		)
	})

	it('refuses a readout prompt past the backbone limit with QUESTION before scoring and preserves partial answers on abort', async () => {
		const tightRecording = createRecordingExecutor(new SerialExecutor())
		const tight = await createBackbone(new MemorySource(BASE), {
			executor: tightRecording.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => tight.destroy())
		const tightJudge = new InferJudge({ backbone: tight, readout: true })
		const overflow = await tightJudge.ask(request, SIGNAL).catch((caught: unknown) => caught)
		expect(isJudgeError(overflow)).toBe(true)
		expect(overflow).toMatchObject({ code: 'QUESTION' })
		expect(tightRecording.multiplies.count).toBe(0)

		const controller = new AbortController()
		const stopping = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === 30) controller.abort()
		})
		const aborting = await createBackbone(new MemorySource(BASE), {
			executor: stopping.executor,
			strict: true,
			limit: 96,
		})
		onTestFinished(() => aborting.destroy())
		const cancelled = new InferJudge({ backbone: aborting, readout: true })
		const abortError = await cancelled
			.ask(
				{ state: STATE, questions: { noul: JUDGE_QUESTIONS.noul, choice: JUDGE_QUESTIONS.choice } },
				controller.signal,
			)
			.catch((caught: unknown) => caught)
		expect(isJudgeAbortError(abortError)).toBe(true)
		expect(abortError).toHaveProperty(['partial', 'answers', 'noul', 'form'], 'noul')
		expect(abortError).not.toHaveProperty(['partial', 'answers', 'choice'])
	})

	it('updates live model with active non-zero-scale adapter digest and scale without > or #', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const judge = new InferJudge({ backbone, readout: true })
		const baseModel = `${INFER_MODEL_PREFIX}${backbone.digest}`
		expect(judge.model).toBe(baseModel)
		const adapter = new Adapter({
			digest: 'c'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: backbone.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')],
		})
		await backbone.adapt?.(adapter.scaled(0))
		expect(judge.model).toBe(baseModel)
		await backbone.adapt?.(adapter)
		expect(judge.model).toBe(`${baseModel}+${adapter.digest}`)
		expect(judge.model).not.toMatch(/[>#]/)
		await backbone.adapt?.(adapter.scaled(0.5))
		expect(judge.model).toBe(`${baseModel}+${adapter.digest}@0.5`)
		expect(judge.model).not.toMatch(/[>#]/)
		await backbone.adapt?.(undefined)
		expect(judge.model).toBe(baseModel)
	})
})
