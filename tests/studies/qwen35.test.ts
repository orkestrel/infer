import { computeStudyFixtureDigest, encodeStudyJSON, hashStudyBytes } from '@orkestrel/study/server'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { computeStudySetDigest } from '../../studies/generation/index.js'
import {
	StudyQwen35Adapter,
	judgeStudyQwen35,
	scanStudyQwen35Declaration,
} from '../../studies/qwen35/index.js'
import {
	STUDY_QWEN35_ADDENDA,
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_PRESENCE,
	STUDY_QWEN35_PRESENCE_SEALS,
	STUDY_QWEN35_SEALS,
	STUDY_QWEN35_SETS,
	collectStudyQwen35Classes,
	createStudyQwen35Trial,
	loadStudyAdapter,
	readStudyQwen35Profile,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Strata,
} from '../setupStudy.js'

// Step 1's sealed sets (claims 3 to 7) and the driver that records Ollama's answers to them. No case
// asks Ollama or learn anything: the driver's cases answer from a protocol server.
describe('the sealed qwen35 sets', () => {
	it.for(STUDY_QWEN35_SETS)('pins the three digests of the %s set', async (name) => {
		const { digests } = await readStudyQwen35Set(name)
		expect(digests).toEqual(STUDY_QWEN35_SEALS[name])
	})

	it('pins the three digests of the addenda supplement', async () => {
		const { digests } = await readStudyQwen35Set(STUDY_QWEN35_ADDENDA)
		expect(digests).toEqual(STUDY_QWEN35_ADDENDA_SEALS)
	})

	it('pins the three digests of the presence set', async () => {
		const { digests } = await readStudyQwen35Set(STUDY_QWEN35_PRESENCE)
		expect(digests).toEqual(STUDY_QWEN35_PRESENCE_SEALS)
	})

	it.for(STUDY_QWEN35_SETS)('moves each digest of the %s set when a file changes', async (name) => {
		const { declaration, files, digests } = await readStudyQwen35Set(name)
		const fixtures = declaration.fixtures.map((fixture, index) =>
			index === 0 ? { ...fixture, digest: 'f'.repeat(64) } : fixture,
		)
		expect(computeStudyFixtureDigest(declaration.definition, fixtures)).not.toBe(digests.fixtures)
		expect(hashStudyBytes(encodeStudyJSON({ ...declaration.rubric, version: '2' }))).not.toBe(
			digests.rubric,
		)
		expect(
			computeStudySetDigest(files.map((file) => ({ ...file, bytes: `${file.path}\n` }))),
		).not.toBe(digests.files)
	})

	it.for(STUDY_QWEN35_SETS)(
		'declares the Ollama goal alone in each scenario of the %s set, which the driver admits',
		async (name) => {
			const { declaration } = await readStudyQwen35Set(name)
			const profile = await readStudyQwen35Profile()
			expect(scanStudyQwen35Declaration({ ...declaration, profile })).toEqual([])
			expect(
				declaration.scenarios.map((scenario) => scenario.goals.map((goal) => goal.id)),
			).toEqual(declaration.scenarios.map(() => ['ollama']))
		},
	)

	it.for(STUDY_QWEN35_SETS)(
		'names every scenario of the %s set once across its strata, with a reserve beside each read stratum',
		async (name) => {
			const { declaration } = await readStudyQwen35Set(name)
			const strata = readStudyQwen35Strata(declaration.rubric.criteria)
			expect(
				strata
					.flatMap((stratum) => [
						...stratum.main,
						...stratum.reserve,
						...stratum.open,
						...stratum.control,
					])
					.toSorted(),
			).toEqual([...declaration.definition.scenarios].toSorted())
			expect(
				strata.filter((stratum) => stratum.main.length > 0).map((stratum) => stratum.reserve),
			).not.toContainEqual([])
			expect(strata.flatMap((stratum) => stratum.open).toSorted()).toEqual(
				declaration.definition.scenarios.filter((id) => id.startsWith(`${name}-open-`)).toSorted(),
			)
		},
	)

	it('asks every row greedy on one batch and context, with the penalty and the draft stated', async () => {
		const requests = await readStudyQwen35Requests()
		expect([
			...new Set(
				requests.map(({ options }) =>
					[
						options.temperature,
						options.top_k,
						options.repeat_penalty,
						options.num_batch,
						options.num_ctx,
					].join(' '),
				),
			),
		]).toEqual(['0 1 1 512 8192'])
		expect(
			Object.fromEntries(
				Map.groupBy(requests, (request) => request.set)
					.entries()
					.map(([name, rows]) => [
						name,
						{
							penalty: [...new Set(rows.map((row) => row.options.presence_penalty))],
							draft: [...new Set(rows.map((row) => row.options.draft_num_predict))],
						},
					]),
			),
		).toEqual({
			renders: { penalty: [0], draft: [0] },
			replies: { penalty: [0], draft: [0] },
			images: { penalty: [0], draft: [0] },
			draft: { penalty: [0], draft: [2, 0] },
			penalty: { penalty: [1.5, 0], draft: [0] },
		})
	})

	it('sends pictures in every size class, two in one turn, and one in an earlier turn', async () => {
		const requests = (await readStudyQwen35Requests()).filter(
			(request) => request.route === '/api/generate' && request.set === 'images',
		)
		const prompts = requests.map((request) => String(request.body.prompt))
		expect(collectStudyQwen35Classes(requests)).toEqual([
			'grown',
			'landscape',
			'large',
			'portrait',
			'unresized',
		])
		expect(prompts).toContainEqual(expect.stringContaining('[img-0][img-1] '))
		expect(prompts).toContainEqual(
			expect.stringMatching(/\[img-0\] [^\n]*<\|im_end\|>\n<\|im_start\|>assistant\n[^<]/),
		)
	})

	it('loads the driver’s adapter code through Study’s artifact loader', async () => {
		const adapter = await loadStudyAdapter(resolve('studies/qwen35'))
		expect(Object.keys(Object(adapter))).toContain('createStudyAdapter')
	}, 120_000)

	it('refuses a declaration the driver cannot run, naming each fault', async () => {
		const { declaration } = await readStudyQwen35Set('draft')
		const profile = await readStudyQwen35Profile()
		const input = {
			definition: { ...declaration.definition, driver: 'generation' },
			scenarios: declaration.scenarios.slice(0, 1).map((scenario) => ({ ...scenario, goals: [] })),
			rubric: {
				version: '1',
				criteria: declaration.rubric.criteria
					.slice(0, 1)
					.map((criterion) => ({ ...criterion, assertion: {} })),
			},
			profile,
		}
		expect(scanStudyQwen35Declaration(input)).toEqual([
			'driver "generation" with arms ["ollama"] is no Qwen3.5 family',
			'scenario draft-001 has goals the driver cannot run',
			'criterion rule-tokens is no Qwen3.5 criterion',
		])
		expect(() => new StudyQwen35Adapter().validate(input)).toThrow('is no Qwen3.5 family')
	})

	it('judges a retained reply by its status, and leaves every other rule unknown', () => {
		const verdicts = [
			{ status: 200, rule: 'recorded' },
			{ status: 500, rule: 'recorded' },
			{ status: 200, rule: 'tokens' },
		].map(
			({ status, rule }) =>
				judgeStudyQwen35({
					trial: { id: 'r1-s1-a1', scenario: 'draft-001', arm: 'ollama', repetition: 1 },
					criterion: {
						id: 'draft-001-recorded',
						scenario: 'draft-001',
						goal: 'ollama',
						method: 'state',
						critical: false,
						assertion: { rule },
					},
					attempt: undefined,
					evidence: [{ event: 'reply', goal: 'ollama', value: { status, body: {} } }],
				}).verdict,
		)
		expect(verdicts).toEqual(['achieved', 'unsuccessful', 'unknown'])
	})

	it('retains the identity, reply, placement, and draft lines of a drafted trial', async () => {
		const trial = await createStudyQwen35Trial()
		try {
			const body = JSON.stringify({ model: trial.model, options: { draft_num_predict: 2 } })
			await expect(
				trial.session.execute(
					{ id: 'ollama', input: { route: '/api/generate', body } },
					trial.context,
				),
			).resolves.toEqual({ value: { status: 200 }, partial: false })
			expect(trial.rows.calls.map(([row]) => row.event)).toEqual([
				'identity',
				'reply',
				'placement',
				'draft',
			])
			expect(trial.rows.calls.at(-1)?.[0].value).toMatchObject({
				lines: [{ accepted: 3, generated: 6 }],
			})
		} finally {
			await trial.destroy()
		}
	})

	it.for([
		{
			refusal: 'a daemon that lists another digest',
			options: { digest: 'a'.repeat(64) },
			code: 'CUSTODY',
		},
		{ refusal: 'a model the daemon holds in video memory', options: { vram: 1 }, code: 'FAULT' },
	])('refuses $refusal', async ({ options, code }) => {
		const trial = await createStudyQwen35Trial(options)
		try {
			const body = JSON.stringify({ model: trial.model })
			await expect(
				trial.session.execute({ id: 'ollama', input: { route: '/api/chat', body } }, trial.context),
			).rejects.toMatchObject({ code })
		} finally {
			await trial.destroy()
		}
	})
})
