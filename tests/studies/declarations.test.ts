import type {
	StudyAgreementAssertion,
	StudyConsumerAssertion,
} from '../../studies/generation/index.js'
import { parseJSON } from '@orkestrel/contract'
import { parseStudyProfile } from '@orkestrel/study'
import { readStudyDeclaration } from '@orkestrel/study/server'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { loadStudyAdapter } from '../setupStudy.js'
import {
	StudyGenerationAdapter,
	isStudyAgreementAssertion,
	isStudyConsumerAssertion,
	readStudyGenerationSettings,
	scanStudyGenerationDeclaration,
} from '../../studies/generation/index.js'

describe('the sealed declarations', () => {
	const profile = parseStudyProfile(
		parseJSON(readFileSync(resolve('studies/generation/profiles/smollm2-135m.json'), 'utf8')),
	)

	it('admits the agreement declaration, whose strata partition its scenarios', async () => {
		const declaration = await readStudyDeclaration(resolve('.'), 'agreement')
		expect(() => new StudyGenerationAdapter().validate({ ...declaration, profile })).not.toThrow()
		const assertions: readonly StudyAgreementAssertion[] = declaration.rubric.criteria.flatMap(
			(criterion) => (isStudyAgreementAssertion(criterion.assertion) ? [criterion.assertion] : []),
		)
		expect(assertions).toHaveLength(21)
		expect(
			declaration.scenarios.flatMap((scenario) =>
				scenario.goals.filter(
					(goal) =>
						!declaration.rubric.criteria.some(
							(criterion) => criterion.scenario === scenario.id && criterion.goal === goal.id,
						),
				),
			),
		).toEqual([])
		const strata = new Map(assertions.map((assertion) => [assertion.stratum, assertion]))
		expect([...strata.keys()]).toEqual([
			'prose',
			'code',
			'digits',
			'unicode',
			'chat',
			'whitespace',
			'long',
		])
		const members = [...strata.values()].flatMap((assertion) => [
			...assertion.main,
			...assertion.reserve,
		])
		expect([...members].sort()).toEqual([...declaration.definition.scenarios].sort())
		expect(
			[...strata.values()].map((assertion) => [assertion.main.length, assertion.reserve.length]),
		).toEqual([...strata.keys()].map(() => [16, 8]))
	})

	it('admits the consumer declaration: 24 conversations of 3 turns in five strata', async () => {
		const declaration = await readStudyDeclaration(resolve('.'), 'consumer')
		expect(() => new StudyGenerationAdapter().validate({ ...declaration, profile })).not.toThrow()
		expect(declaration.scenarios.map((scenario) => scenario.goals.length)).toEqual(
			declaration.scenarios.map(() => 3),
		)
		const assertions: readonly StudyConsumerAssertion[] = declaration.rubric.criteria.flatMap(
			(criterion) => (isStudyConsumerAssertion(criterion.assertion) ? [criterion.assertion] : []),
		)
		expect(assertions).toHaveLength(144)
		expect(
			Object.fromEntries(
				['system', 'plain', 'followup', 'unicode', 'stop'].map((stratum) => [
					stratum,
					assertions.filter((assertion) => assertion.stratum === stratum).length / 6,
				]),
			),
		).toEqual({ system: 5, plain: 5, followup: 5, unicode: 5, stop: 4 })
	})

	it('admits every declaration under the 360M profile, which differs from 135M only in its model, digests, and planted bit', async () => {
		const larger = parseStudyProfile(
			parseJSON(readFileSync(resolve('studies/generation/profiles/smollm2-360m.json'), 'utf8')),
		)
		for (const name of [
			'agreement',
			'consumer',
			'supplement',
			'supplement-2',
			'supplement-prose',
		]) {
			const declaration = await readStudyDeclaration(resolve('.'), name)
			expect(() =>
				new StudyGenerationAdapter().validate({ ...declaration, profile: larger }),
			).not.toThrow()
		}
		expect(readStudyGenerationSettings(larger)).toEqual({
			...readStudyGenerationSettings(profile),
			digest: '79023712387a8f94ac3ab35d8cb7c2d5c651a542e42db6937499957549eceb8d',
			flip: { tensor: 'output_norm.weight', element: 348, bit: 26 },
		})
		expect({
			...larger,
			name: profile.name,
			provider: profile.provider,
			settings: profile.settings,
		}).toEqual(profile)
		expect(larger.provider?.model).toBe('learn-smollm2:360m-instruct')
	})

	it('refuses a declaration the generation driver cannot run, naming each fault', async () => {
		const declaration = await readStudyDeclaration(resolve('.'), 'agreement')
		const [scenario] = declaration.scenarios
		const [criterion] = declaration.rubric.criteria
		if (scenario === undefined || criterion === undefined) throw new Error('Empty declaration')
		expect(
			scanStudyGenerationDeclaration({
				definition: { ...declaration.definition, driver: 'chat' },
				scenarios: [{ ...scenario, goals: scenario.goals.slice(0, 1) }],
				rubric: {
					version: '1',
					criteria: [{ ...criterion, assertion: { stratum: 'prose', shift: 2 } }],
				},
			}),
		).toEqual([
			'driver "chat" with arms ["learn","flipped"] is no generation family',
			`scenario ${scenario.id} has goals the family cannot run`,
			`criterion ${criterion.id} is no agreement criterion`,
		])
		expect(() =>
			new StudyGenerationAdapter().validate({
				...declaration,
				profile: { ...profile, settings: { ...profile.settings, limit: 16 } },
			}),
		).toThrow('Generation profile differs from its settings')
	})

	it('loads the bundle’s adapter code through Study’s artifact loader, the daemon class left out', async () => {
		const adapter = await loadStudyAdapter(resolve('studies/generation'))
		const exports = typeof adapter === 'object' && adapter !== null ? Object.keys(adapter) : []
		expect(exports).toContain('createStudyAdapter')
		expect(exports).not.toContain('StudyGenerationDaemon')
	}, 120_000)
})
