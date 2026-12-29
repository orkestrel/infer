import type { StudyRubric } from '@orkestrel/study'
import {
	computeStudyFixtureDigest,
	computeStudySetDigest,
	hashStudyBytes,
	encodeStudyJSON,
	readStudyDeclaration,
} from '@orkestrel/study/server'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	STUDY_AGREEMENT_QUESTIONS,
	STUDY_AGREEMENT_STRATA,
	STUDY_AGREEMENT_UNICODE,
	STUDY_SEALED_QUESTIONS,
	STUDY_SEALED_UNICODE,
	isStudyAgreementAssertion,
	readStudyGenerationSettings,
	scanStudyGenerationDeclaration,
} from '../../studies/generation/index.js'
import { WORKSPACE_ROOT } from '../setupServer.js'
import {
	STUDY_SEALED_FILES,
	STUDY_SEALED_NAMING,
	STUDY_SEALED_SEALS,
	STUDY_SEALED_SIZES,
	STUDY_SEALED_SUBSET,
	readStudyProfile,
	readStudyPrompts,
	readStudySealedDigests,
	readStudySetFiles,
	toStudySetEntries,
} from '../setupStudy.js'

describe('the fresh sealed set', () => {
	const read: {
		declaration?: Awaited<ReturnType<typeof readStudyDeclaration>>
		rubric?: StudyRubric
	} = {}

	beforeAll(async () => {
		read.declaration = await readStudyDeclaration(WORKSPACE_ROOT, STUDY_SEALED_NAMING.directory)
		read.rubric = read.declaration.rubric
	})

	it('carries its three sealed digests, and each moves when one byte of the set changes', async () => {
		const { declaration, rubric } = read
		if (declaration === undefined || rubric === undefined) throw new Error('The set was not read')
		expect(await readStudySealedDigests()).toEqual(STUDY_SEALED_SEALS)
		expect(Object.keys(STUDY_SEALED_SEALS).toSorted()).toEqual(['files', 'fixtures', 'rubric'])
		expect(
			computeStudyFixtureDigest(
				declaration.definition,
				declaration.fixtures.map((fixture, index) =>
					index === 0 ? { ...fixture, digest: 'f'.repeat(64) } : fixture,
				),
			),
		).not.toBe(STUDY_SEALED_SEALS.fixtures)
		expect(hashStudyBytes(encodeStudyJSON({ ...rubric, version: '2' }))).not.toBe(
			STUDY_SEALED_SEALS.rubric,
		)
		const files = await readStudySetFiles([
			...declaration.definition.scenarios.map((id) => `studies/generation/scenarios/${id}.json`),
			`studies/${STUDY_SEALED_NAMING.directory}/rubric.json`,
		])
		const [first, ...rest] = files
		if (first === undefined) throw new Error('The set holds no file')
		expect(
			computeStudySetDigest(
				toStudySetEntries([{ ...first, bytes: new Uint8Array([...first.bytes, 10]) }, ...rest]),
			),
		).not.toBe(STUDY_SEALED_SEALS.files)
	})

	it('fits the generation family the driver runs', () => {
		const { declaration } = read
		if (declaration === undefined) throw new Error('The set was not read')
		expect(scanStudyGenerationDeclaration(declaration)).toEqual([])
		expect(declaration.definition.arms).toEqual(['learn'])
		expect(declaration.definition.scenarios).toHaveLength(282)
		expect(
			declaration.definition.scenarios.every((id) =>
				id.startsWith(`${STUDY_SEALED_NAMING.prefix}-`),
			),
		).toBe(true)
	})

	it('holds each stratum at its size, its main and reserve apart, and the control subset as the first main scenarios', () => {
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
			const size = STUDY_SEALED_SIZES[stratum]
			if (bar === undefined) throw new Error(`No ${stratum} bar`)
			expect([bar.assertion.main.length, bar.assertion.reserve.length]).toEqual([
				size.main,
				size.reserve,
			])
			expect(bar.assertion.main).toEqual(bar.assertion.main.toSorted())
			members.push(...bar.assertion.main, ...bar.assertion.reserve)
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
		expect(new Set(members).size).toBe(282)
	})

	it('holds prompts apart from item 2’s 208 and from each other, and the authored lists apart from item 2’s', async () => {
		const held = new Set((await readStudyPrompts('agreement')).map((row) => row.prompt))
		const fresh = (await readStudyPrompts(STUDY_SEALED_NAMING.prefix)).map((row) => row.prompt)
		expect(held.size).toBe(208)
		expect(fresh).toHaveLength(282)
		expect(new Set(fresh).size).toBe(282)
		expect(fresh.filter((prompt) => held.has(prompt))).toEqual([])
		expect(STUDY_SEALED_UNICODE).toHaveLength(146)
		expect(new Set(STUDY_SEALED_UNICODE).size).toBe(146)
		expect(
			STUDY_SEALED_UNICODE.filter((prompt) => STUDY_AGREEMENT_UNICODE.includes(prompt)),
		).toEqual([])
		expect(
			STUDY_SEALED_UNICODE.every((prompt) => prompt.isWellFormed() && !prompt.includes('<|')),
		).toBe(true)
		expect(
			STUDY_SEALED_UNICODE.every((prompt) =>
				Array.from(prompt).some((character) => (character.codePointAt(0) ?? 0) > 127),
			),
		).toBe(true)
		expect(new Set(STUDY_SEALED_QUESTIONS).size).toBe(STUDY_SEALED_QUESTIONS.length)
		expect(
			STUDY_SEALED_QUESTIONS.filter((question) => STUDY_AGREEMENT_QUESTIONS.includes(question)),
		).toEqual([])
	})
})

describe('the three profiles of the fresh set', () => {
	it.each(Object.entries(STUDY_SEALED_FILES))(
		'pins the %s file’s model and blob, on a dedicated port',
		async (_, file) => {
			const profile = await readStudyProfile(file.profile)
			expect(profile.name).toBe(file.profile)
			expect(profile.provider?.model).toBe(file.model)
			expect(profile.provider?.digest.model).toBe(file.inventory)
			const settings = readStudyGenerationSettings(profile)
			expect(settings.digest).toBe(file.blob)
			expect(settings.store).toBe('tmp/studies/store')
			const port = Number(new URL(profile.provider?.url ?? '').port)
			expect(port).toBeGreaterThan(0)
			expect([11434, 11436]).not.toContain(port)
		},
	)

	it('names three distinct files, models, and blobs', () => {
		const files = Object.values(STUDY_SEALED_FILES)
		expect(new Set(files.map((file) => file.blob)).size).toBe(3)
		expect(new Set(files.map((file) => file.model)).size).toBe(3)
		expect(new Set(files.map((file) => file.inventory)).size).toBe(3)
	})
})
