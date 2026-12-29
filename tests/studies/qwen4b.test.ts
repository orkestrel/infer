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
import { readGGUFHeader } from '@src/core'
import {
	STUDY_AGREEMENT_QUESTIONS,
	STUDY_AGREEMENT_UNICODE,
	STUDY_QWEN4B_QUESTIONS,
	STUDY_QWEN4B_UNICODE,
	STUDY_QWEN_QUESTIONS,
	STUDY_QWEN_UNICODE,
	STUDY_SEALED_QUESTIONS,
	STUDY_SEALED_UNICODE,
	isStudyAgreementAssertion,
	readStudyGenerationSettings,
	scanStudyGenerationDeclaration,
} from '../../studies/generation/index.js'
import { buildHybridBase, buildTinyHybridBase } from '../setup.js'
import { WORKSPACE_ROOT } from '../setupServer.js'
import {
	STUDY_QWEN4B_FILE,
	STUDY_QWEN4B_NAMING,
	STUDY_QWEN4B_SEALS,
	STUDY_QWEN4B_SIZES,
	STUDY_QWEN4B_TENSOR,
	STUDY_QWEN_FILE,
	STUDY_SEALED_SUBSET,
	buildStudyQwen4bDraw,
	flipStudyByte,
	flipStudyScales,
	readStudyProfile,
	readStudyPrompts,
	readStudySealedDigests,
	readStudySetFiles,
	scanStudyFault,
	toStudySetEntries,
} from '../setupStudy.js'

describe('the sealed qwen4b set', () => {
	const read: {
		declaration?: Awaited<ReturnType<typeof readStudyDeclaration>>
		rubric?: StudyRubric
	} = {}

	beforeAll(async () => {
		read.declaration = await readStudyDeclaration(WORKSPACE_ROOT, STUDY_QWEN4B_NAMING.directory)
		read.rubric = read.declaration.rubric
	})

	it('carries its three sealed digests, and each moves when the set changes', async () => {
		const { declaration, rubric } = read
		if (declaration === undefined || rubric === undefined) throw new Error('The set was not read')
		expect(await readStudySealedDigests(STUDY_QWEN4B_NAMING)).toEqual(STUDY_QWEN4B_SEALS)
		expect(
			computeStudyFixtureDigest(
				declaration.definition,
				declaration.fixtures.map((fixture, index) =>
					index === 0 ? { ...fixture, digest: 'f'.repeat(64) } : fixture,
				),
			),
		).not.toBe(STUDY_QWEN4B_SEALS.fixtures)
		expect(hashStudyBytes(encodeStudyJSON({ ...rubric, version: '2' }))).not.toBe(
			STUDY_QWEN4B_SEALS.rubric,
		)
		const files = await readStudySetFiles([
			...declaration.definition.scenarios.map((id) => `studies/generation/scenarios/${id}.json`),
			`studies/${STUDY_QWEN4B_NAMING.directory}/rubric.json`,
		])
		const [first, ...rest] = files
		if (first === undefined) throw new Error('The set holds no file')
		expect(
			computeStudySetDigest(
				toStudySetEntries([{ ...first, bytes: new Uint8Array([...first.bytes, 10]) }, ...rest]),
			),
		).not.toBe(STUDY_QWEN4B_SEALS.files)
	})

	it('fits the generation family the driver runs, one trial a scenario', () => {
		const { declaration } = read
		if (declaration === undefined) throw new Error('The set was not read')
		expect(scanStudyGenerationDeclaration(declaration)).toEqual([])
		expect(declaration.definition.arms).toEqual(['learn'])
		expect(declaration.definition.scenarios).toHaveLength(40)
		expect(
			declaration.definition.scenarios.every((id) =>
				id.startsWith(`${STUDY_QWEN4B_NAMING.prefix}-`),
			),
		).toBe(true)
	})

	it('holds one mixed stratum of 30 main and 10 reserve, with its floor, bar, shifted control, control subset, and two criteria a prompt', () => {
		const { rubric, declaration } = read
		if (rubric === undefined || declaration === undefined) throw new Error('The set was not read')
		const strata = rubric.criteria.flatMap((criterion) =>
			isStudyAgreementAssertion(criterion.assertion)
				? [{ ...criterion, assertion: criterion.assertion }]
				: [],
		)
		expect(strata.map((criterion) => criterion.id)).toEqual([
			'mixed-floor',
			'mixed-bar',
			'mixed-shifted',
			'mixed-subset',
			'mixed-subset-shifted',
		])
		const bar = strata.find((criterion) => criterion.id === 'mixed-bar')
		if (bar === undefined) throw new Error('No mixed bar')
		const { main, reserve } = bar.assertion
		expect([main.length, reserve.length]).toEqual([30, 10])
		expect(main).toEqual(main.toSorted())
		expect(reserve).toEqual(reserve.toSorted())
		expect([...main, ...reserve].toSorted()).toEqual(
			[...declaration.definition.scenarios].toSorted(),
		)
		const whole = { stratum: 'mixed', main, reserve }
		expect(strata).toMatchObject([
			{ goal: 'ollama', critical: false, assertion: { ...whole, shift: 0 } },
			{ goal: 'learn', critical: true, assertion: { ...whole, shift: 0 } },
			{ goal: 'learn', critical: false, assertion: { ...whole, shift: 1 } },
			{ goal: 'learn', critical: false },
			{ goal: 'learn', critical: false },
		])
		const subset = { stratum: 'mixed', main: main.slice(0, STUDY_SEALED_SUBSET), reserve: [] }
		expect(strata.slice(3).map((criterion) => criterion.assertion)).toEqual([
			{ ...subset, shift: 0 },
			{ ...subset, shift: 1 },
		])
		expect(strata.every((criterion) => criterion.scenario === main[0])).toBe(true)
		expect(
			rubric.criteria
				.filter((criterion) => !isStudyAgreementAssertion(criterion.assertion))
				.map(({ id, scenario, goal, assertion }) => ({ id, scenario, goal, assertion })),
		).toEqual(
			[...main, ...reserve].flatMap((id) => [
				{
					id: `${id}-continuation`,
					scenario: id,
					goal: 'ollama',
					assertion: { stratum: 'mixed' },
				},
				{ id: `${id}-read`, scenario: id, goal: 'learn', assertion: { stratum: 'mixed' } },
			]),
		)
	})

	it('holds prompts apart from every preceding set and from each other', async () => {
		const held = new Set(
			(await Promise.all(['agreement', 'sealed', 'qwen'].map((prefix) => readStudyPrompts(prefix))))
				.flat()
				.map((row) => row.prompt),
		)
		const fresh = (await readStudyPrompts(STUDY_QWEN4B_NAMING.prefix)).map((row) => row.prompt)
		expect(held.size).toBe(800)
		expect(fresh).toHaveLength(40)
		expect(new Set(fresh).size).toBe(40)
		expect(fresh.filter((prompt) => prompt === '' || held.has(prompt))).toEqual([])
	})

	it('draws the non-ASCII and chat prompts from fresh authored lists, each at its share of main and reserve', async () => {
		const { rubric } = read
		if (rubric === undefined) throw new Error('The set was not read')
		const bar = rubric.criteria.find((criterion) => criterion.id === 'mixed-bar')?.assertion
		if (!isStudyAgreementAssertion(bar)) throw new Error('No mixed bar')
		const rows = await readStudyPrompts(STUDY_QWEN4B_NAMING.prefix)
		const unicode = rows.filter((row) => STUDY_QWEN4B_UNICODE.includes(row.prompt))
		const chat = rows.filter((row) => row.prompt.startsWith('<|im_start|>'))
		expect(unicode.map((row) => row.prompt).toSorted()).toEqual(STUDY_QWEN4B_UNICODE.toSorted())
		expect([
			unicode.filter((row) => bar.main.includes(row.id)).length,
			unicode.filter((row) => bar.reserve.includes(row.id)).length,
			chat.filter((row) => bar.main.includes(row.id)).length,
			chat.filter((row) => bar.reserve.includes(row.id)).length,
		]).toEqual([5, 2, 4, 2])
		const preceding = [...STUDY_AGREEMENT_UNICODE, ...STUDY_SEALED_UNICODE, ...STUDY_QWEN_UNICODE]
		expect(new Set(STUDY_QWEN4B_UNICODE).size).toBe(7)
		expect(STUDY_QWEN4B_UNICODE.filter((prompt) => preceding.includes(prompt))).toEqual([])
		expect(
			STUDY_QWEN4B_UNICODE.filter(
				(prompt) =>
					!prompt.isWellFormed() ||
					prompt.includes('<|') ||
					Array.from(prompt).every((character) => (character.codePointAt(0) ?? 0) <= 127),
			),
		).toEqual([])
		const earlier = [
			...STUDY_AGREEMENT_QUESTIONS,
			...STUDY_SEALED_QUESTIONS,
			...STUDY_QWEN_QUESTIONS,
		]
		expect(STUDY_QWEN4B_QUESTIONS.filter((question) => earlier.includes(question))).toEqual([])
		const asked = chat.map((row) => {
			const match =
				/^(?:<\|im_start\|>system\n[^\n]+<\|im_end\|>\n)?<\|im_start\|>user\n([^\n]+)<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n<\/think>\n\n$/.exec(
					row.prompt,
				)
			return match?.[1] ?? ''
		})
		expect(asked.toSorted()).toEqual(STUDY_QWEN4B_QUESTIONS.toSorted())
	})

	it('builds its draw: the date’s seed, each class’s share, the authored lists, and a qwen35 tokenizer', () => {
		const held = ['held']
		const draw = buildStudyQwen4bDraw(readGGUFHeader(buildHybridBase()).metadata, [], held)
		expect(draw.exclude).toBe(held)
		expect(draw).toMatchObject({
			sizes: STUDY_QWEN4B_SIZES,
			authored: { unicode: STUDY_QWEN4B_UNICODE, questions: STUDY_QWEN4B_QUESTIONS },
			naming: STUDY_QWEN4B_NAMING,
			consumer: false,
			subset: STUDY_SEALED_SUBSET,
		})
		expect(STUDY_QWEN4B_SIZES).toEqual({
			prose: { main: 5, reserve: 1 },
			code: { main: 4, reserve: 2 },
			digits: { main: 3, reserve: 1 },
			unicode: { main: 5, reserve: 2 },
			chat: { main: 4, reserve: 2 },
			whitespace: { main: 5, reserve: 1 },
			long: { main: 4, reserve: 1 },
		})
		expect(draw.random()).toBe(seededRandom(20_261_128)())
		expect(draw.tokenizer.encode('Hi').length).toBeGreaterThan(0)
		expect(
			draw.template.render([{ id: 'u', role: 'user', content: 'Why does ice float on water?' }], {
				addGenerationPrompt: true,
			}),
		).toBe(
			'<|im_start|>user\nWhy does ice float on water?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		)
	})

	it('plants the exponent flip in the first delta block’s beta projection, one byte a block', () => {
		expect(STUDY_QWEN4B_TENSOR).toBe('blk.0.ssm_beta.weight')
		const base = buildTinyHybridBase()
		const fault = flipStudyScales(base, readGGUFHeader(base), STUDY_QWEN4B_TENSOR)
		// The tiny hybrid base's beta projection is 32 by 4 in Q8_0, whose blocks hold 32 elements.
		expect(fault.named).toBe(4)
		expect(scanStudyFault(base, fault, flipStudyByte)).toEqual({ exact: true, changed: 4 })
	})
})

describe('the profile of the qwen4b set', () => {
	it('pins the file’s model and blob, on its own dedicated port, with room for the longest prompt', async () => {
		const profile = await readStudyProfile(STUDY_QWEN4B_FILE.profile)
		expect(profile.name).toBe(STUDY_QWEN4B_FILE.profile)
		expect(profile.provider?.model).toBe(STUDY_QWEN4B_FILE.model)
		expect(profile.provider?.digest.model).toBe(STUDY_QWEN4B_FILE.inventory)
		const settings = readStudyGenerationSettings(profile)
		expect(settings).toMatchObject({ digest: STUDY_QWEN4B_FILE.blob, limit: 2048, predict: 32 })
		// The long rule admits 1,980 tokens, under Study's ceiling of context less predict less safety.
		expect(profile.room.context - settings.predict - profile.room.safety).toBeGreaterThanOrEqual(
			1980,
		)
		const port = Number(new URL(profile.provider?.url ?? '').port)
		const preceding = await readStudyProfile(STUDY_QWEN_FILE.profile)
		expect(port).toBeGreaterThan(0)
		expect([11434, 11436, Number(new URL(preceding.provider?.url ?? '').port)]).not.toContain(port)
	})
})
