import type { StudyRubric } from '@orkestrel/study'
import { seededRandom } from '@orkestrel/contract'
import {
	computeStudyFixtureDigest,
	computeStudySetDigest,
	encodeStudyJSON,
	hashStudyBytes,
	readStudyDeclaration,
} from '@orkestrel/study/server'
import { beforeAll, describe, expect, it } from 'vitest'
import { createQwen35Format, readGGUFHeader } from '@src/core'
import {
	STUDY_AGREEMENT_QUESTIONS,
	STUDY_AGREEMENT_STRATA,
	STUDY_AGREEMENT_UNICODE,
	STUDY_QWEN_QUESTIONS,
	STUDY_QWEN_UNICODE,
	STUDY_SEALED_QUESTIONS,
	STUDY_SEALED_UNICODE,
	isStudyAgreementAssertion,
	isStudyAgreementInput,
	readStudyGenerationSettings,
	scanStudyGenerationDeclaration,
} from '../../studies/generation/index.js'
import { buildHybridBase } from '../setup.js'
import { WORKSPACE_ROOT } from '../setupServer.js'
import {
	STUDY_QWEN_FILE,
	STUDY_QWEN_NAMING,
	STUDY_QWEN_SEALS,
	STUDY_QWEN_SIZES,
	STUDY_QWEN_TENSOR,
	STUDY_SEALED_SUBSET,
	buildStudyQwenDraw,
	flipStudyScales,
	readStudyProfile,
	readStudyPrompts,
	readStudySealedDigests,
	readStudySetFiles,
	toStudySetEntries,
} from '../setupStudy.js'

describe('the sealed Qwen3.5 set', () => {
	const read: {
		declaration?: Awaited<ReturnType<typeof readStudyDeclaration>>
		rubric?: StudyRubric
	} = {}

	beforeAll(async () => {
		read.declaration = await readStudyDeclaration(WORKSPACE_ROOT, STUDY_QWEN_NAMING.directory)
		read.rubric = read.declaration.rubric
	})

	it('carries its three sealed digests, and each moves when the set changes', async () => {
		const { declaration, rubric } = read
		if (declaration === undefined || rubric === undefined) throw new Error('The set was not read')
		expect(await readStudySealedDigests(STUDY_QWEN_NAMING)).toEqual(STUDY_QWEN_SEALS)
		expect(
			computeStudyFixtureDigest(
				declaration.definition,
				declaration.fixtures.map((fixture, index) =>
					index === 0 ? { ...fixture, digest: 'f'.repeat(64) } : fixture,
				),
			),
		).not.toBe(STUDY_QWEN_SEALS.fixtures)
		expect(hashStudyBytes(encodeStudyJSON({ ...rubric, version: '2' }))).not.toBe(
			STUDY_QWEN_SEALS.rubric,
		)
		const files = await readStudySetFiles([
			...declaration.definition.scenarios.map((id) => `studies/generation/scenarios/${id}.json`),
			`studies/${STUDY_QWEN_NAMING.directory}/rubric.json`,
		])
		const [first, ...rest] = files
		if (first === undefined) throw new Error('The set holds no file')
		expect(
			computeStudySetDigest(
				toStudySetEntries([{ ...first, bytes: new Uint8Array([...first.bytes, 10]) }, ...rest]),
			),
		).not.toBe(STUDY_QWEN_SEALS.files)
	})

	it('fits the generation family the driver runs, one trial a scenario', () => {
		const { declaration } = read
		if (declaration === undefined) throw new Error('The set was not read')
		expect(scanStudyGenerationDeclaration(declaration)).toEqual([])
		expect(declaration.definition.arms).toEqual(['learn'])
		expect(declaration.definition.scenarios).toHaveLength(310)
		expect(
			declaration.definition.scenarios.every((id) => id.startsWith(`${STUDY_QWEN_NAMING.prefix}-`)),
		).toBe(true)
	})

	it('holds each stratum at its size, with its floor, bar, shifted control, and control subset', () => {
		const { rubric, declaration } = read
		if (rubric === undefined || declaration === undefined) throw new Error('The set was not read')
		const assertions = new Map(
			rubric.criteria.flatMap((criterion) =>
				isStudyAgreementAssertion(criterion.assertion)
					? [[criterion.id, { ...criterion, assertion: criterion.assertion }] as const]
					: [],
			),
		)
		const members: string[] = []
		for (const stratum of STUDY_AGREEMENT_STRATA) {
			const bar = assertions.get(`${stratum}-bar`)
			const size = STUDY_QWEN_SIZES[stratum]
			if (bar === undefined) throw new Error(`No ${stratum} bar`)
			expect([bar.assertion.main.length, bar.assertion.reserve.length]).toEqual([
				size.main,
				size.reserve,
			])
			expect(bar.assertion.main).toEqual(bar.assertion.main.toSorted())
			members.push(...bar.assertion.main, ...bar.assertion.reserve)
			expect(bar).toMatchObject({ goal: 'learn', critical: true })
			const whole = { stratum, main: bar.assertion.main, reserve: bar.assertion.reserve }
			expect(assertions.get(`${stratum}-floor`)).toMatchObject({
				goal: 'ollama',
				assertion: { ...whole, shift: 0 },
			})
			expect(assertions.get(`${stratum}-shifted`)?.assertion).toEqual({ ...whole, shift: 1 })
			for (const [id, shift] of [
				[`${stratum}-subset`, 0],
				[`${stratum}-subset-shifted`, 1],
			] as const) {
				const subset = assertions.get(id)
				expect(subset).toMatchObject({ goal: 'learn', critical: false })
				expect(subset?.assertion).toEqual({
					stratum,
					main: bar.assertion.main.slice(0, STUDY_SEALED_SUBSET),
					reserve: [],
					shift,
				})
			}
		}
		expect(members.toSorted()).toEqual([...declaration.definition.scenarios].toSorted())
		expect(new Set(members).size).toBe(310)
	})

	it('holds prompts apart from both preceding sets and from each other', async () => {
		const held = new Set(
			[...(await readStudyPrompts('agreement')), ...(await readStudyPrompts('sealed'))].map(
				(row) => row.prompt,
			),
		)
		const fresh = (await readStudyPrompts(STUDY_QWEN_NAMING.prefix)).map((row) => row.prompt)
		expect(held.size).toBe(490)
		expect(fresh).toHaveLength(310)
		expect(new Set(fresh).size).toBe(310)
		expect(fresh.filter((prompt) => prompt === '' || held.has(prompt))).toEqual([])
	})

	it('draws the non-ASCII stratum from the fresh authored list, none of it authored before', () => {
		const { rubric, declaration } = read
		if (rubric === undefined || declaration === undefined) throw new Error('The set was not read')
		const preceding = [...STUDY_AGREEMENT_UNICODE, ...STUDY_SEALED_UNICODE]
		expect(STUDY_QWEN_UNICODE).toHaveLength(146)
		expect(new Set(STUDY_QWEN_UNICODE).size).toBe(146)
		expect(STUDY_QWEN_UNICODE.filter((prompt) => preceding.includes(prompt))).toEqual([])
		expect(
			STUDY_QWEN_UNICODE.filter(
				(prompt) =>
					!prompt.isWellFormed() ||
					prompt.includes('<|') ||
					Array.from(prompt).every((character) => (character.codePointAt(0) ?? 0) <= 127),
			),
		).toEqual([])
		const members = rubric.criteria.flatMap((criterion) =>
			criterion.id === 'unicode-bar' && isStudyAgreementAssertion(criterion.assertion)
				? [...criterion.assertion.main, ...criterion.assertion.reserve]
				: [],
		)
		const prompts = declaration.scenarios.flatMap((scenario) => {
			const input = scenario.goals[0]?.input
			return members.includes(scenario.id) && isStudyAgreementInput(input) ? [input.prompt] : []
		})
		expect(prompts.toSorted()).toEqual(STUDY_QWEN_UNICODE.toSorted())
	})

	it('holds each chat prompt of a fresh question as the Qwen3.5 format writes it with thinking off', () => {
		const { rubric, declaration } = read
		if (rubric === undefined || declaration === undefined) throw new Error('The set was not read')
		const preceding = [...STUDY_AGREEMENT_QUESTIONS, ...STUDY_SEALED_QUESTIONS]
		expect(new Set(STUDY_QWEN_QUESTIONS).size).toBe(STUDY_QWEN_QUESTIONS.length)
		expect(STUDY_QWEN_QUESTIONS.filter((question) => preceding.includes(question))).toEqual([])
		const members = rubric.criteria.flatMap((criterion) =>
			criterion.id === 'chat-bar' && isStudyAgreementAssertion(criterion.assertion)
				? [...criterion.assertion.main, ...criterion.assertion.reserve]
				: [],
		)
		const prompts = declaration.scenarios.flatMap((scenario) => {
			const input = scenario.goals[0]?.input
			return members.includes(scenario.id) && isStudyAgreementInput(input) ? [input.prompt] : []
		})
		expect(prompts).toHaveLength(30)
		const turns = prompts.map((prompt) => {
			const match =
				/^(?:<\|im_start\|>system\n([^\n]+)<\|im_end\|>\n)?<\|im_start\|>user\n([^\n]+)<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n<\/think>\n\n$/.exec(
					prompt,
				)
			return { system: match?.[1], question: match?.[2] ?? '' }
		})
		const asked = turns.map((turn) => turn.question)
		expect(asked.filter((question) => !STUDY_QWEN_QUESTIONS.includes(question))).toEqual([])
		expect(new Set(asked).size).toBe(30)
		const format = createQwen35Format()
		expect(
			turns.map(({ system, question }) =>
				format.render(
					[
						...(system === undefined
							? []
							: [{ id: 's', role: 'system' as const, content: system }]),
						{ id: 'u', role: 'user' as const, content: question },
					],
					{ think: false },
				),
			),
		).toEqual(prompts)
		expect(prompts.some((prompt) => prompt.startsWith('<|im_start|>system\n'))).toBe(true)
		expect(prompts.some((prompt) => prompt.startsWith('<|im_start|>user\n'))).toBe(true)
	})

	it('builds its draw: the date’s seed, the sizes, the authored lists, and the chat lines Ollama read', () => {
		const held = ['held']
		const draw = buildStudyQwenDraw(buildHybridBase(), [], held)
		expect(draw.exclude).toBe(held)
		expect(draw).toMatchObject({
			sizes: STUDY_QWEN_SIZES,
			authored: { unicode: STUDY_QWEN_UNICODE, questions: STUDY_QWEN_QUESTIONS },
			naming: STUDY_QWEN_NAMING,
			consumer: false,
			subset: STUDY_SEALED_SUBSET,
		})
		expect(draw.random()).toBe(seededRandom(20_261_125)())
		expect(draw.tokenizer.encode('Hi').length).toBeGreaterThan(0)
		// The forward probe sent Ollama this text, and its runner's ids equalled the tokenizer's.
		expect(
			draw.template.render(
				[
					{ id: 's', role: 'system', content: 'You are a helpful assistant.' },
					{ id: 'u', role: 'user', content: 'Name three rivers in France.' },
				],
				{ addGenerationPrompt: true },
			),
		).toBe(
			'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nName three rivers in France.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		)
	})

	it('plants the exponent flip in the first block’s delta output, a tensor the planter reads by name', () => {
		expect(STUDY_QWEN_TENSOR).toBe('blk.0.ssm_out.weight')
		const base = buildHybridBase()
		// The tiny base holds that matrix as F32, so the planter refuses it under the name it was given.
		expect(() => flipStudyScales(base, readGGUFHeader(base), STUDY_QWEN_TENSOR)).toThrow(
			'blk.0.ssm_out.weight is absent or neither Q8_0 nor Q5_0',
		)
		expect(() => flipStudyScales(base, readGGUFHeader(base))).toThrow(
			'blk.0.attn_q.weight is absent or neither Q8_0 nor Q5_0',
		)
	})
})

describe('the profile of the Qwen3.5 set', () => {
	it('pins the file’s model and blob, on a dedicated port, with room for the longest prompt', async () => {
		const profile = await readStudyProfile(STUDY_QWEN_FILE.profile)
		expect(profile.name).toBe(STUDY_QWEN_FILE.profile)
		expect(profile.provider?.model).toBe(STUDY_QWEN_FILE.model)
		expect(profile.provider?.digest.model).toBe(STUDY_QWEN_FILE.inventory)
		const settings = readStudyGenerationSettings(profile)
		expect(settings).toMatchObject({ digest: STUDY_QWEN_FILE.blob, limit: 2048, predict: 32 })
		// The long rule admits 1,980 tokens, under Study's ceiling of context less predict less safety.
		expect(profile.room.context - settings.predict - profile.room.safety).toBeGreaterThanOrEqual(
			1980,
		)
		const port = Number(new URL(profile.provider?.url ?? '').port)
		expect(port).toBeGreaterThan(0)
		expect([11434, 11436]).not.toContain(port)
	})
})
