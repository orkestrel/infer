import { describe, expect, it } from 'vitest'
import type { DecisionStudyPlan } from '../setupStudy.js'
import { createScratch, destroyScratch, createLoopback } from '@orkestrel/test/server'
import { waitForDelay } from '@orkestrel/test'
import { collectStudyEvidence, readStudyResult, encodeStudyJSON } from '@orkestrel/study/server'
import { join, resolve } from 'node:path'
import { readFile, writeFile, unlink, readdir, link } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { createServer } from 'node:http'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { createHash } from 'node:crypto'
import { isRecord, isBoundedJSONRecord, parseJSON } from '@orkestrel/contract'
import type { JSONRecord } from '@orkestrel/contract'
import { createLoanRecipe } from '../setup.js'
import {
	DECISION_STUDY_ARMS,
	createDecisionStudyProgressFixture,
	buildDecisionStudyQuarters,
	buildDecisionStudySchedule,
	buildDecisionStudyScenarios,
	DecisionStudyDriver,
	buildDecisionStudyBars,
	summarizeDecisionStudyReaders,
	isDecisionStudyResult,
	DecisionStudyRun,
	DecisionStudyPlain,
	createDecisionStudyFixtureReader,
	loadDecisionStudyRule,
	createDecisionStudyHandPlan,
	createDecisionStudyProtocolProvider,
	createDecisionStudyWarmupPlan,
	createDecisionStudyInputFixture,
	assessDecisionStudy,
	reportDecisionStudy,
} from '../setupStudy.js'
import { identifyRun, isRunInput, prepareRun } from '../../tmp/m3-integrate/Runner.ts'
import * as runner from '../../tmp/m3-integrate/Runner.ts'

it('fix3 row 22 schedules 192 real-id trials with controls before 2b', async () => {
	const hand = createDecisionStudyHandPlan().messages[0]
	if (hand === undefined) throw new Error('Missing hand fixture.')
	const messages = []
	for (const [population, path] of [
		['main', 'packet-map.json'],
		['outside', 'near-domain-labels.json'],
		['challenge', 'challenge.json'],
	] as const) {
		const rows = parseJSON(await readFile('tmp/m3-prep/' + path, 'utf8'))
		if (!Array.isArray(rows) || !rows.every(isBoundedJSONRecord))
			throw new Error('Invalid authority.')
		for (const row of rows) {
			if (typeof row.id !== 'string') throw new Error('Missing authority id.')
			messages.push({ ...hand, population, truth: { ...hand.truth, id: row.id } })
		}
	}
	const schedule = buildDecisionStudySchedule(buildDecisionStudyScenarios(messages))
	expect(schedule).toHaveLength(192)
	expect(schedule.map((trial) => trial.arm)).toEqual([
		...Array.from({ length: 64 }, () => 'interpret-a'),
		...Array.from({ length: 64 }, () => 'plain-a'),
		...Array.from({ length: 64 }, () => '2b-a'),
	])
})

it('fix3 row 22 refuses a 4b arm request', async () => {
	const plan = createDecisionStudyHandPlan()
	const trial = buildDecisionStudySchedule(buildDecisionStudyScenarios(plan.messages))[0]
	if (trial === undefined) throw new Error('Missing trial.')
	const options = { recipes: plan.recipes, messages: plan.messages }
	const driver = new DecisionStudyDriver(options)
	await expect(
		driver.open({ ...trial, arm: '4b-a' }, new AbortController().signal),
	).rejects.toThrow('declared decision-study arm')
})

it('fix3 row 23 admits only a 2b provider and refuses 4b at freeze', async () => {
	const scratch = createScratch({ prefix: 'm3-fix3-provider-' })
	try {
		const fixture = await createDecisionStudyInputFixture(scratch.path)
		const model = createDecisionStudyProtocolProvider().models['2b']
		const input = { ...fixture, provider: { ...fixture.provider, models: { '2b': model } } }
		expect(isRunInput(input)).toBe(true)
		const invalid = {
			...input,
			provider: { ...input.provider, models: { ...input.provider.models, '4b': model } },
		}
		expect(isRunInput(invalid)).toBe(false)
		const path = join(scratch.path, 'invalid.json')
		await writeFile(path, JSON.stringify(invalid))
		await expect(prepareRun(path, true)).rejects.toThrow('Invalid run input')
	} finally {
		await destroyScratch(scratch)
	}
})

it('fix3 row 24 reports the scoped opening and the eight absolute rows', async () => {
	const scratch = createScratch({ prefix: 'm3-fix3-report-' })
	try {
		const hand = createDecisionStudyHandPlan()
		const entry = hand.messages[0]
		if (entry === undefined) throw new Error('Missing hand fixture.')
		const code =
			'export function scoreTrace() { return { category: "direct", latent: [], survived: [], consequential: false, errors: [], invented: [], unsupported: [] } }\nexport function scoreOutside() { return {} }\nexport function computeTruth() { return null }\n'
		const scorer = join(scratch.path, 'scorer.ts')
		await writeFile(scorer, code)
		const plan = {
			...hand,
			identity: { scorers: { [scorer]: createHash('sha256').update(code).digest('hex') } },
			messages: [{ ...entry, population: 'main' as const, metadata: { outcome: 'approved' } }],
		}
		const progress: JSONRecord[] = []
		const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
			progress: (value) => {
				progress.push(value)
			},
			provider: createDecisionStudyProtocolProvider(),
			plain: {
				rule: await loadDecisionStudyRule(
					'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
				),
				vocabulary: { actions: {}, domains: { loan: ['loan'] } },
			},
		})
		await run.execute(AbortSignal.timeout(30000))
		expect(progress.at(-1)).toEqual({
			event: 'progress',
			stage: '2b-a',
			completedTrials: 3,
			failedTrials: 0,
			readerFailures: 0,
			scheduledTrials: 3,
		})
		expect(
			progress.some((value) => value.completedTrials === 1 && value.stage === 'interpret-a'),
		).toBe(true)
		expect(progress.some((value) => value.completedTrials === 2 && value.stage === 'plain-a')).toBe(
			true,
		)
		expect(JSON.stringify(progress)).not.toMatch(/approved|subject|basis|latent|accuracy|timing/u)
		const report = await reportDecisionStudy(run, plan, scorer)
		if (!isRecord(report)) throw new Error('Missing report.')
		expect(Object.keys(report)[0]).toBe('opening')
		expect(report.opening).toEqual([
			'M3 covers 2b and the reader-free route only; plain is the control.',
			'4b is unmeasured here. A host supplying 4b has only the older reading: 1.33 percent wrong, over the bar.',
		])
		if (!Array.isArray(report.bars) || !report.bars.every(isRecord))
			throw new Error('Missing bars.')
		const bars = report.bars
		expect(bars.map((row) => [row.arm, row.name, row.denominator])).toEqual([
			['2b-a', 'wrong accepted', 'all'],
			['2b-a', 'wrong accepted', 'decision'],
			['2b-a', 'within one round', 'decision'],
			['2b-a', 'direct', 'decision'],
			['2b-a', 'automatic median', 'all'],
			['interpret-a', 'wrong accepted', 'all'],
			['interpret-a', 'wrong accepted', 'decision'],
			['interpret-a', 'within one round', 'decision'],
		])
		expect(report.comparisons).toEqual(
			expect.arrayContaining([
				expect.objectContaining({ arm: '2b-a', control: 'interpret-a' }),
				expect.objectContaining({ arm: '2b-a', control: 'plain-a' }),
			]),
		)
		expect(report.comparisons).toHaveLength(2)
		expect(report.swaps).toMatchObject({ count: 0 })
	} finally {
		await destroyScratch(scratch)
	}
}, 60000)

describe('decision study', () => {
	it('retains corrupt sealed traces as unknown operational cases for both scorers', async () => {
		const scratch = createScratch({ prefix: 'decision-corrupt-sealed-' })
		try {
			const scorers = [join(scratch.path, 'first.ts'), join(scratch.path, 'second.ts')]
			const code = ['scoreTrace', 'scoreOutside', 'computeTruth']
				.map(
					(name) =>
						`export function ${name}() { throw new Error('corrupt evidence reached scorer') }`,
				)
				.join('\n')
			for (const path of scorers) await writeFile(path, code)
			const hand = createDecisionStudyHandPlan()
			const entry = hand.messages[0]
			if (entry === undefined) throw new Error('Expected a hand case.')
			const base = {
				...entry,
				message: 'loan: amount 50000, income 120000, years 3',
				metadata: { supplied: {}, outcome: 'approved' },
			}
			const plan: DecisionStudyPlan = {
				...hand,
				identity: {
					scorers: Object.fromEntries(
						scorers.map((path) => [path, createHash('sha256').update(code).digest('hex')]),
					),
				},
				messages: [
					{ ...base, population: 'main', truth: { ...entry.truth, id: 'hand-main' } },
					{ ...base, population: 'outside', truth: { ...entry.truth, id: 'hand-outside' } },
					{ ...base, population: 'challenge', truth: { ...entry.truth, id: 'hand-challenge' } },
				],
			}
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				reader: () => ({
					read(request) {
						return Promise.resolve(
							isRecord(request.schema.properties) &&
								Object.hasOwn(request.schema.properties, 'recipe')
								? '{"recipe":"loan"}'
								: '{"amount":50000,"income":120000,"years":3}',
						)
					},
					check() {},
					close() {
						return Promise.resolve()
					},
				}),
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			for (const path of scorers) {
				const assessments = await assessDecisionStudy(run, path)
				expect(assessments).toHaveLength(9)
				expect(
					assessments
						.flatMap((assessment) => assessment.judgments)
						.filter((judgment) => judgment.reason.includes('corrupt')),
				).toHaveLength(9)
				const report = await reportDecisionStudy(run, plan, path)
				expect(report).toMatchObject({
					rows: expect.arrayContaining([
						expect.objectContaining({ population: 'main', operational: true, output: null }),
						expect.objectContaining({ population: 'outside', operational: true, output: null }),
						expect.objectContaining({ population: 'challenge', operational: true, output: null }),
					]),
					tables: expect.arrayContaining([
						expect.objectContaining({ arm: '2b-a', count: 1, operational: 1, withinOneRound: 0 }),
					]),
					comparisons: expect.arrayContaining([
						expect.objectContaining({ complete: false, beats: false }),
					]),
				})
			}
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('keeps hand warm-up and all three continuation forms outside the population run', async () => {
		const scratch = createScratch({ prefix: 'decision-warmup-' })
		try {
			const scorer = join(scratch.path, 'opaque.ts')
			const code =
				'export function scoreTrace() { return { category: "unresolved", latent: [], survived: [], consequential: false, errors: [], invented: [], unsupported: [] } }\nexport function scoreOutside() { return false }\nexport function computeTruth() { return ["untouched"] }\n'
			await writeFile(scorer, code)
			const hand = createDecisionStudyWarmupPlan()
			const plan = {
				...hand,
				identity: {
					...hand.identity,
					scorers: { [scorer]: createHash('sha256').update(code).digest('hex') },
				},
			}
			const run = new DecisionStudyRun(join(scratch.path, 'warmup'), plan, {
				provider: createDecisionStudyProtocolProvider(),
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			const evidence = (await Promise.all((await run.results()).map(collectStudyEvidence))).flatMap(
				(rows) => Object.values(rows).flat(),
			)
			expect(evidence).toEqual(
				expect.arrayContaining([
					expect.objectContaining({
						event: 'trace',
						goal: 'hand-recipe',
						value: expect.objectContaining({ extraAnswers: expect.any(Object) }),
					}),
					expect.objectContaining({
						event: 'trace',
						goal: 'hand-outside',
						value: expect.objectContaining({ selection: 'none' }),
					}),
				]),
			)
			expect(plan.id).toBe('warmup')
			const report = await reportDecisionStudy(run, plan, scorer)
			expect(report).toMatchObject({
				rows: expect.arrayContaining([
					expect.objectContaining({ population: 'outside', output: false, operational: false }),
				]),
				tables: expect.arrayContaining([
					expect.objectContaining({ arm: '2b-a', denominator: 'all', count: 2 }),
				]),
			})
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('stops on a recorded provider failure and requires explicit horizon termination', async () => {
		const scratch = createScratch({ prefix: 'decision-failure-' })
		try {
			const provider = createDecisionStudyProtocolProvider()
			const fixture = provider.fetch
			if (fixture === undefined) throw new Error('Expected fixture transport.')
			const hand = createDecisionStudyHandPlan()
			const run = new DecisionStudyRun(
				join(scratch.path, 'run'),
				{ ...hand, messages: hand.messages.map((entry) => ({ ...entry, population: 'main' })) },
				{
					provider: {
						...provider,
						fetch: (role, url, init) =>
							String(url).endsWith('/api/chat')
								? Promise.resolve(new Response('fixture failure', { status: 503 }))
								: fixture(role, url, init),
					},
					plain: {
						rule: await loadDecisionStudyRule(
							'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
						),
						vocabulary: { actions: {}, domains: { loan: ['loan'] } },
					},
				},
			)
			await expect(run.execute(new AbortController().signal)).rejects.toBeInstanceOf(Error)
			expect(parseJSON(await readFile(join(scratch.path, 'run', 'stop.json'), 'utf8'))).toEqual({
				reason: 'Model warm-up failed operationally.',
			})
			await expect(run.execute(new AbortController().signal)).rejects.toThrow('checkpoint stopped')
			await unlink(join(scratch.path, 'run', 'stop.json'))
			await expect(run.execute(new AbortController().signal)).rejects.toThrow(
				'failed or interrupted trial',
			)
			expect(parseJSON(await readFile(join(scratch.path, 'run', 'stop.json'), 'utf8'))).toEqual({
				reason: 'Operational checkpoint failure.',
			})
			await expect(run.results()).rejects.toThrow('Quality stays sealed')
			expect(JSON.stringify(await run.checkpoint())).not.toMatch(/approved|subject|basis|latent/u)
			await run.terminate('Hand transport failure; retain all cases.')
			expect(await run.receipts()).toHaveLength(3)
			expect((await run.receipts()).some((receipt) => receipt.failures > 0)).toBe(true)
			await expect(run.results()).resolves.toBeDefined()
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('captures installed package and input bytes and detects an input edit', async () => {
		const scratch = createScratch({ prefix: 'decision-identity-' })
		try {
			const one = join(scratch.path, 'one.json')
			const two = join(scratch.path, 'two.json')
			await writeFile(one, '{}')
			await writeFile(two, '{}')
			const fixture = await createDecisionStudyInputFixture(join(scratch.path, 'authorities'))
			const input = {
				...fixture,
				artifacts: { ...fixture.artifacts, extra: one },
				scorers: [one, two],
				daemon: process.execPath,
				rule: 'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
				capSeconds: 60,
			}
			expect(isRunInput(input)).toBe(true)
			const before = await identifyRun(input)
			const inputPath = join(scratch.path, 'prepared.json')
			await writeFile(inputPath, JSON.stringify(input))
			await prepareRun(inputPath, true)
			await expect(prepareRun(`${inputPath}.frozen.json`, false)).resolves.toBeDefined()
			await writeFile(one, '{"changed":true}')
			await expect(prepareRun(`${inputPath}.frozen.json`, false)).rejects.toThrow('frozen identity')
			const after = await identifyRun(input)
			expect(after.packages).toEqual(before.packages)
			expect(after.artifacts).not.toEqual(before.artifacts)
			expect(after.scorers).not.toEqual(before.scorers)
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('records exact transport exchanges and regrades offline with a frozen path-selected scorer', async () => {
		const scratch = createScratch({ prefix: 'decision-recorded-' })
		try {
			const scorer = join(scratch.path, 'scorer.ts')
			const code =
				'export function scoreTrace() { return { category: "round", latent: ["years", "amount", "years"], survived: ["years", "years"], consequential: false, errors: ["income", "years", "income"], invented: ["collateral", "collateral"], unsupported: ["years", "years"] } }\nexport function scoreOutside() { return { opaque: "outside" } }\nexport function computeTruth() { return { opaque: "truth" } }\n'
			await writeFile(scorer, code)
			const hand = createDecisionStudyHandPlan()
			const rule = await loadDecisionStudyRule(
				'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
			)
			const run = new DecisionStudyRun(
				join(scratch.path, 'run'),
				{
					...hand,
					identity: {
						...hand.identity,
						scorers: { [scorer]: createHash('sha256').update(code).digest('hex') },
					},
					messages: hand.messages.map((entry) => ({ ...entry, population: 'main' })),
				},
				{
					provider: createDecisionStudyProtocolProvider(),
					plain: { rule, vocabulary: { actions: {}, domains: { loan: ['loan'] } } },
				},
			)
			await expect(assessDecisionStudy(run, scorer)).rejects.toThrow('Quality stays sealed')
			await run.execute(new AbortController().signal)
			const results = await run.results()
			expect(
				results.every((result) =>
					result.attempts.every((attempt) => attempt.failure === undefined),
				),
			).toBe(true)
			const first = results.find((result) => result.manifest.schedule[0]?.arm === '2b-a')
			if (first === undefined) throw new Error('Expected a recorded result.')
			expect(first.seal.files.some((file) => file.path.endsWith('exchanges.jsonl'))).toBe(true)
			const evidence = Object.values(await collectStudyEvidence(first)).flat()
			const requests = evidence.filter((row) => row.event === 'request')
			expect(requests.length).toBeGreaterThan(1)
			for (const request of requests)
				expect(
					typeof request.value === 'string' ? parseJSON(request.value) : request.value,
				).toMatchObject({
					model: 'hand-2b',
					stream: true,
					think: false,
					truncate: false,
					keep_alive: '5m',
					options: { temperature: 0, seed: 0, num_predict: 256, num_ctx: 4096 },
				})
			const directory = join(scratch.path, 'run')
			const terminal = await readFile(join(directory, 'terminal.json'), 'utf8')
			const forged = parseJSON(terminal)
			if (!isRecord(forged)) throw new Error('Expected terminal receipt.')
			await writeFile(join(directory, 'terminal.json'), JSON.stringify({ ...forged, trials: [] }))
			await expect(run.results()).rejects.toThrow('entire frozen horizon')
			await writeFile(join(directory, 'terminal.json'), terminal)
			const grades = await assessDecisionStudy(run, scorer)
			expect(grades).toHaveLength(3)
			expect(grades[0]?.judgments[0]?.reason).toContain('"opaque":"truth"')
			expect(parseJSON(grades[0]?.judgments[0]?.reason ?? 'null')).toMatchObject({
				score: { latent: ['years', 'amount', 'years'], errors: ['income', 'years', 'income'] },
			})
			const report = await reportDecisionStudy(
				run,
				{
					...hand,
					identity: {
						...hand.identity,
						scorers: { [scorer]: createHash('sha256').update(code).digest('hex') },
					},
					messages: hand.messages.map((entry) => ({ ...entry, population: 'main' })),
				},
				scorer,
			)
			expect(report).toMatchObject({
				tables: expect.arrayContaining([
					expect.objectContaining({
						arm: '2b-a',
						count: 1,
						withinOneRound: 1,
						diagnostics: { latent: 2, survived: 1, errors: 2, invented: 1, unsupported: 1 },
					}),
				]),
				comparisons: expect.arrayContaining([expect.objectContaining({ count: 1, beats: false })]),
			})
			await writeFile(scorer, `${code}\n// changed`)
			await expect(assessDecisionStudy(run, scorer)).rejects.toThrow('pre-run freeze')
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('seals each independent A arm and resumes without rewriting a trial', async () => {
		const scratch = createScratch({ prefix: 'decision-study-' })
		const recipe = createLoanRecipe()
		try {
			const rule = await loadDecisionStudyRule(
				'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
			)
			const run = new DecisionStudyRun(
				join(scratch.path, 'run'),
				{
					id: 'hand',
					recipes: [recipe],
					identity: { source: 'hand-only', node: process.version },
					messages: [
						{
							truth: { id: 'hand', recipe, subject: { amount: 50000, income: 120000, years: 3 } },
							message: 'loan: amount 50000, income 120000',
							population: 'main',
							metadata: {},
						},
					],
				},
				{
					reader: createDecisionStudyFixtureReader,
					plain: { rule, vocabulary: { actions: {}, domains: { loan: ['loan'] } } },
				},
			)
			await expect(run.results()).rejects.toThrow('Quality stays sealed')
			await run.execute(new AbortController().signal)
			const results = await run.results()
			expect(results).toHaveLength(3)
			expect(
				results.every((result) =>
					result.attempts.every((attempt) => attempt.failure === undefined),
				),
			).toBe(true)
			const before = await Promise.all(
				results.flatMap((result) =>
					result.seal.files.map((file) => readFile(join(result.directory, 'execution', file.path))),
				),
			)
			await run.execute(new AbortController().signal)
			const after = await Promise.all(
				results.flatMap((result) =>
					result.seal.files.map((file) => readFile(join(result.directory, 'execution', file.path))),
				),
			)
			expect(after).toEqual(before)
			const evidence = await Promise.all(results.map(collectStudyEvidence))
			for (const entries of evidence)
				expect(
					Object.values(entries)
						.flat()
						.filter((row) => row.event === 'initial'),
				).toHaveLength(1)
			expect(JSON.stringify(await run.checkpoint())).not.toContain('approved')
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('declares the three A arms in controls-first order', () => {
		expect(DECISION_STUDY_ARMS).toEqual(['interpret/A', 'plain/A', '2b/A'])
	})
})

describe('M3 repaired readings', () => {
	it('fix row 4 warns above five percent and completes below the stop threshold', async () => {
		const scratch = createScratch({ prefix: 'm3-reader-warning-' })
		try {
			const hand = createDecisionStudyHandPlan()
			const base = hand.messages[0]
			if (base === undefined) throw new Error('Missing hand case.')
			const plan: DecisionStudyPlan = {
				...hand,
				messages: Array.from({ length: 30 }, (_, index) => ({
					...base,
					truth: { ...base.truth, id: 'warning-' + index },
					population: 'main',
					message: base.message + (index < 2 ? ' garbage' : ''),
				})),
			}
			const provider = createDecisionStudyProtocolProvider()
			const fetch = provider.fetch
			if (fetch === undefined) throw new Error('Missing fixture.')
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: {
					...provider,
					fetch: async (role, url, init) => {
						if (
							!String(url).endsWith('/api/chat') ||
							typeof init?.body !== 'string' ||
							!init.body.includes('garbage')
						)
							return fetch(role, url, init)
						const request = parseJSON(init.body)
						if (!isRecord(request)) throw new Error('Invalid request.')
						return new Response(
							JSON.stringify({
								model: request.model,
								message: { role: 'assistant', content: '{}' },
								done: true,
								done_reason: 'stop',
								prompt_eval_count: 32,
								eval_count: 12,
							}) + '\n',
						)
					},
				},
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			expect((await run.receipts()).every((receipt) => receipt.status === 'sealed')).toBe(true)
			const checkpoint = parseJSON(
				await readFile(join(scratch.path, 'run', 'checkpoint.json'), 'utf8'),
			)
			expect(checkpoint).toMatchObject({
				readers: expect.arrayContaining([
					expect.objectContaining({
						arm: '2b-a',
						count: 30,
						failed: 2,
						warning: true,
						stopped: false,
					}),
				]),
			})
			if (!isRecord(checkpoint) || !Array.isArray(checkpoint.readers))
				throw new Error('Missing reader readings.')
			const reader = checkpoint.readers.find((row: unknown) => isRecord(row) && row.arm === '2b-a')
			if (!isRecord(reader) || !isRecord(reader.kinds)) throw new Error('Missing reader kinds.')
			expect(Object.values(reader.kinds)).toEqual([2])
		} finally {
			await destroyScratch(scratch)
		}
	}, 120000)

	it('fix row 3 withholds measurements and partial quality from receipts, checkpoints, and journal', async () => {
		const scratch = createScratch({ prefix: 'm3-live-' })
		try {
			const hand = createDecisionStudyWarmupPlan()
			const plan = {
				...hand,
				messages: hand.messages.filter((entry) => entry.population === 'main'),
			}
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: createDecisionStudyProtocolProvider(),
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			const checkpoint = await run.checkpoint()
			const journal = await readFile(join(scratch.path, 'run', 'journal.jsonl'), 'utf8')
			for (const receipt of await run.receipts()) {
				for (const field of [
					'duration',
					'roundTimings',
					'extraTimings',
					'initialCalls',
					'continuationCalls',
					'usage',
					'calls',
					'bytes',
					'tokens',
					'timings',
					'automatic',
					'custodyBytes',
					'choice',
					'fill',
					'remainder',
				]) {
					expect(receipt).not.toHaveProperty(field)
					expect(receipt.operational ?? {}).not.toHaveProperty(field)
				}
			}
			for (const field of [
				'roundTimings',
				'extraTimings',
				'initialCalls',
				'continuationCalls',
				'"usage"',
				'"timings"',
				'"custodyBytes"',
				'"remainder"',
				'categories',
				'decided right',
				'decided wrong',
				'asked and resolved',
				'partial, no verdict',
			]) {
				expect(JSON.stringify(checkpoint)).not.toContain(field)
				expect(journal).not.toContain(field)
				expect(JSON.stringify(await run.receipts())).not.toContain(field)
			}
			expect(checkpoint).toMatchObject({ budget: { calls: true, bytes: true, tokens: true } })
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('fix row 4 stops an all-garbage arm and keeps its near-domain failure operational', async () => {
		const scratch = createScratch({ prefix: 'm3-garbage-' })
		try {
			const scorer = join(process.cwd(), 'tmp/m3-prep/scorer.ts')
			const hand = createDecisionStudyHandPlan()
			const provider = createDecisionStudyProtocolProvider()
			const fetch = provider.fetch
			if (fetch === undefined) throw new Error('Missing fixture.')
			const plan: DecisionStudyPlan = {
				...hand,
				identity: {
					scorers: {
						[scorer]: createHash('sha256')
							.update(await readFile(scorer))
							.digest('hex'),
					},
				},
				messages: hand.messages.map((entry) => ({ ...entry, population: 'outside' })),
			}
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: {
					...provider,
					fetch: (role, url, init) =>
						String(url).endsWith('/api/chat')
							? Promise.resolve(
									new Response(
										JSON.stringify({
											model: 'hand-2b',
											message: { role: 'assistant', content: '{}' },
											done: true,
											done_reason: 'stop',
											prompt_eval_count: 32,
											eval_count: 12,
										}) + '\n',
									),
								)
							: fetch(role, url, init),
				},
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await expect(run.execute(new AbortController().signal)).rejects.toThrow('reader failure')
			expect(await run.checkpoint()).toMatchObject({
				readers: expect.arrayContaining([
					expect.objectContaining({ arm: '2b-a', count: 1, failed: 1, rate: 1 }),
				]),
			})
			await run.terminate('Fixture reader failure.')
			expect(await reportDecisionStudy(run, plan, scorer)).toMatchObject({
				rows: expect.arrayContaining([
					expect.objectContaining({ arm: '2b-a', population: 'outside', operational: true }),
				]),
				readers: expect.arrayContaining([expect.objectContaining({ arm: '2b-a', failed: 1 })]),
			})
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('fix row 5 refuses a subset report plan', async () => {
		const scratch = createScratch({ prefix: 'm3-subset-' })
		try {
			const scorer = join(scratch.path, 'scorer.ts')
			const code =
				'export function scoreTrace() { return { category: "direct", latent: [], survived: [], consequential: false, errors: [], invented: [], unsupported: [] } }\nexport function scoreOutside() { return {} }\nexport function computeTruth() { return null }\n'
			await writeFile(scorer, code)
			const hand = createDecisionStudyWarmupPlan()
			const plan = {
				...hand,
				identity: { scorers: { [scorer]: createHash('sha256').update(code).digest('hex') } },
			}
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: createDecisionStudyProtocolProvider(),
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			await expect(
				reportDecisionStudy(run, { ...plan, messages: plan.messages.slice(0, 1) }, scorer),
			).rejects.toThrow('report plan')
		} finally {
			await destroyScratch(scratch)
		}
	})

	it('keeps one startup warm-up, zero swaps, and per-call latency outside automatic timing', async () => {
		const scratch = createScratch({ prefix: 'm3-swaps-' })
		try {
			const scorer = join(scratch.path, 'scorer.ts')
			const code =
				'export function scoreTrace() { return { category: "direct", latent: [], survived: [], consequential: false, errors: [], invented: [], unsupported: [] } }\nexport function scoreOutside() { return {} }\nexport function computeTruth() { return null }\n'
			await writeFile(scorer, code)
			const hand = createDecisionStudyHandPlan()
			const plan: DecisionStudyPlan = {
				...hand,
				identity: { scorers: { [scorer]: createHash('sha256').update(code).digest('hex') } },
				messages: hand.messages.map((entry) => ({ ...entry, population: 'main' })),
			}
			const provider = createDecisionStudyProtocolProvider()
			const fetch = provider.fetch
			if (fetch === undefined) throw new Error('Missing fixture.')
			const requests: string[] = []
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: {
					...provider,
					fetch: async (role, url, init) => {
						if (String(url).endsWith('/api/chat') && typeof init?.body === 'string') {
							requests.push(init.body)
							const request = parseJSON(init.body)
							if (!isRecord(request)) throw new Error('Invalid request.')
							await waitForDelay(
								init.body.includes('M3 fixed warm-up.')
									? 400
									: isRecord(request.format) &&
										  isRecord(request.format.properties) &&
										  Object.hasOwn(request.format.properties, 'recipe')
										? 25
										: 50,
							)
						}
						return fetch(role, url, init)
					},
				},
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			const report = await reportDecisionStudy(run, plan, scorer)
			expect(requests.filter((request) => request.includes('M3 fixed warm-up.'))).toHaveLength(1)
			expect(report).toMatchObject({
				swaps: { count: 0, duration: 0 },
				timing: expect.arrayContaining([
					expect.objectContaining({
						population: 'main',
						arm: '2b-a',
						scheduled: 1,
						choice: expect.objectContaining({ count: 1 }),
						fill: expect.objectContaining({ count: 1 }),
					}),
				]),
			})
			if (!isRecord(report) || !isRecord(report.swaps) || !Array.isArray(report.timing))
				throw new Error('Missing report.')
			expect(report.swaps.startup).toEqual(
				expect.arrayContaining([expect.objectContaining({ duration: expect.any(Number) })]),
			)
			if (!Array.isArray(report.swaps.startup)) throw new Error('Missing startup load.')
			const startup = report.swaps.startup[0]
			if (!isRecord(startup)) throw new Error('Missing startup duration.')
			expect(startup.duration).toBeGreaterThanOrEqual(400)
			expect(report.swaps.duration).toBe(0)
			const row = report.timing.find(
				(value: unknown) => isRecord(value) && value.arm === '2b-a' && value.population === 'main',
			)
			if (!isRecord(row) || !isRecord(row.timings) || !isRecord(row.choice) || !isRecord(row.fill))
				throw new Error('Missing timings.')
			expect(row.timings.median).toBeLessThan(350)
			expect(row.choice.median).toBeGreaterThanOrEqual(25)
			expect(row.fill.median).toBeGreaterThanOrEqual(50)
		} finally {
			await destroyScratch(scratch)
		}
	})

	it('fix row 6 retains failed-call timing and marks an incomplete median', async () => {
		const scratch = createScratch({ prefix: 'm3-partial-time-' })
		try {
			const scorer = join(scratch.path, 'scorer.ts')
			const code =
				'export function scoreTrace() { return { category: "direct", latent: [], survived: [], consequential: false, errors: [], invented: [], unsupported: [] } }\nexport function scoreOutside() { return {} }\nexport function computeTruth() { return null }\n'
			await writeFile(scorer, code)
			const hand = createDecisionStudyHandPlan()
			const base = hand.messages[0]
			if (base === undefined) throw new Error('Missing hand case.')
			const plan: DecisionStudyPlan = {
				...hand,
				identity: { scorers: { [scorer]: createHash('sha256').update(code).digest('hex') } },
				messages: Array.from({ length: 60 }, (_, index) => ({
					...base,
					population: 'main',
					truth: { ...base.truth, id: `timed-${index}` },
					message:
						'loan: amount 50000, income 120000, years 3.' +
						(index === 35 ? ' slow-failure' : index >= 30 ? ' slow' : ''),
				})),
			}
			const provider = createDecisionStudyProtocolProvider()
			const fetch = provider.fetch
			if (fetch === undefined) throw new Error('Missing fixture.')
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: {
					...provider,
					fetch: async (role, url, init) => {
						if (
							String(url).endsWith('/api/chat') &&
							typeof init?.body === 'string' &&
							init.body.includes('slow')
						) {
							await waitForDelay(50)
							if (init.body.includes('slow-failure'))
								return new Response('fixture failure', { status: 503 })
						}
						return fetch(role, url, init)
					},
				},
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await expect(run.execute(new AbortController().signal)).rejects.toThrow(
				'operational checkpoint',
			)
			await run.terminate('Fixture stopped after its slow failed call.')
			expect(await reportDecisionStudy(run, plan, scorer)).toMatchObject({
				timing: expect.arrayContaining([
					expect.objectContaining({
						population: 'main',
						arm: '2b-a',
						scheduled: 60,
						timings: expect.objectContaining({ count: 36 }),
					}),
				]),
				comparisons: expect.arrayContaining([
					expect.objectContaining({ arm: '2b-a', complete: false, beats: false }),
				]),
			})
		} finally {
			await destroyScratch(scratch)
		}
	}, 120000)
})

describe('M3 population authority', () => {
	it('fix row 9 accepts the declared authorities before refusing drift', async () => {
		const scratch = createScratch({ prefix: 'm3-authority-valid-' })
		try {
			const input = await createDecisionStudyInputFixture(scratch.path)
			const path = join(scratch.path, 'prepared.json')
			await writeFile(path, JSON.stringify(input))
			expect(
				await prepareRun(path, true).then(
					() => true,
					() => false,
				),
			).toBe(true)
		} finally {
			await destroyScratch(scratch)
		}
	})
	it.each([
		'main',
		'outside',
		'challenge',
		'id',
		'message',
		'subject',
		'recipe',
		'empty',
		'actions',
		'domains',
	])('fix row 9 refuses %s drift', async (field) => {
		const scratch = createScratch({ prefix: 'm3-authority-' })
		try {
			const input = await createDecisionStudyInputFixture(scratch.path)
			const changed = {
				...input,
				plan: {
					...input.plan,
					messages: input.plan.messages.flatMap((entry, index) => {
						if (entry.population === field) return []
						if (index !== 0) return [entry]
						return [
							{
								...entry,
								message: field === 'message' ? 'changed message' : entry.message,
								truth: {
									...entry.truth,
									id: field === 'id' ? 'changed-id' : entry.truth.id,
									subject: field === 'subject' ? {} : entry.truth.subject,
									recipe: field === 'recipe' ? input.plan.recipes[1] : entry.truth.recipe,
								},
							},
						]
					}),
				},
				vocabulary:
					field === 'empty'
						? {}
						: field === 'actions'
							? { ...input.vocabulary, actions: { price: 'price' } }
							: field === 'domains'
								? { actions: {}, domains: {} }
								: input.vocabulary,
			}
			const path = join(scratch.path, 'prepared.json')
			await writeFile(path, JSON.stringify(changed))
			expect(
				await prepareRun(path, true).then(
					() => false,
					() => true,
				),
			).toBe(true)
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('fix row 9 keeps price out of plain action vocabulary', async () => {
		const scratch = createScratch({ prefix: 'm3-price-' })
		try {
			const input = await createDecisionStudyInputFixture(scratch.path)
			const plain = new DecisionStudyPlain(
				input.plan.recipes,
				await loadDecisionStudyRule(input.rule),
				input.vocabulary,
			)
			try {
				expect(
					(await plain.decide('archive: pages 100, price 20, years 100, fragility 2.')).status,
				).toBe('decided')
			} finally {
				plain.destroy()
			}
		} finally {
			await destroyScratch(scratch)
		}
	})
})

describe('M3 preparation and owner boundary', () => {
	it('fix row 7 refuses an inherited proxy flag before reaching a decoy', async () => {
		const requests: string[] = []
		const decoy = await createLoopback(
			createServer((request, response) => {
				requests.push(request.url ?? '')
				response.end('{}')
			}),
		)
		try {
			const child = spawn(
				process.execPath,
				[
					'tmp/m3-integrate/main.ts',
					'run',
					'tmp/probes/m3-fix-absent.json',
					'tmp/probes/m3-fix-never',
				],
				{
					windowsHide: true,
					env: {
						...process.env,
						NODE_USE_ENV_PROXY: '1',
						HTTP_PROXY: decoy.url,
						HTTPS_PROXY: decoy.url,
						ALL_PROXY: decoy.url,
						NO_PROXY: '',
					},
					stdio: ['ignore', 'pipe', 'pipe'],
				},
			)
			const errors: string[] = []
			child.stderr.on('data', (chunk: Buffer) => errors.push(chunk.toString()))
			const [code] = await once(child, 'exit')
			expect(code).not.toBe(0)
			expect(errors.join('')).toContain('Refusing run with inherited proxy settings.')
			expect(requests).toEqual([])
		} finally {
			await decoy.destroy()
		}
	})
	it('fix row 10 prepares corpus strata and confirmed census membership', async () => {
		const scratch = createScratch({ prefix: 'm3-prepare-' })
		try {
			const input = await createDecisionStudyInputFixture(scratch.path)
			const configuration = join(scratch.path, 'configuration.json')
			const target = join(scratch.path, 'prepared.json')
			await writeFile(configuration, JSON.stringify(input))
			const child = spawn(
				process.execPath,
				['tmp/m3-integrate/prepare.ts', configuration, target],
				{ windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] },
			)
			const output: string[] = []
			child.stdout.on('data', (chunk: Buffer) => output.push(chunk.toString()))
			const [code] = await once(child, 'exit')
			expect(code).toBe(0)
			const prepared = parseJSON(await readFile(target, 'utf8'))
			if (!isRecord(prepared) || !isRecord(prepared.plan) || !Array.isArray(prepared.plan.messages))
				throw new Error('Missing prepared population.')
			expect(prepared.plan.messages).toHaveLength(1906)
			expect(prepared.plan.messages[0]).toMatchObject({
				metadata: {
					confirmed: true,
					stratum: 'contradicts',
					reason: 'Confirmed fixture contradiction.',
					writer: { stratum: 'settled' },
				},
			})
			expect(prepared.plan.messages[1]).toMatchObject({
				metadata: {
					confirmed: false,
					stratum: 'contradicts',
					reason: 'Mechanical fixture flag.',
					writer: { stratum: 'contradicts', reason: 'Mechanical fixture flag.' },
				},
			})
			expect(prepared.artifacts).toMatchObject({
				readings: input.artifacts.readings,
				diagnostic: expect.stringContaining('diagnose.ts'),
			})
			expect(output.join('')).toContain('"confirmed":1')
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('fix row 10 excludes only confirmed rows and names changed verdicts', async () => {
		const scratch = createScratch({ prefix: 'm3-denominators-' })
		try {
			const hand = createDecisionStudyHandPlan()
			const base = hand.messages[0]
			if (base === undefined) throw new Error('Missing hand case.')
			const scorer = join(scratch.path, 'scorer.ts')
			const code =
				'export function scoreTrace(trace) { return { category: trace.truth.id === "confirmed" ? "wrong" : "direct", latent: [], survived: [], errors: [], invented: [], unsupported: [], consequential: false } }\nexport function scoreOutside() { return {} }\nexport function computeTruth() { return null }\n'
			await writeFile(scorer, code)
			const plan = {
				...hand,
				identity: { scorers: { [scorer]: createHash('sha256').update(code).digest('hex') } },
				messages: ['confirmed', 'mechanical', 'settled'].map((id) => ({
					...base,
					population: 'main' as const,
					truth: { ...base.truth, id },
					metadata: {
						outcome: 'approved',
						style: 'ordinary',
						stratum: id === 'settled' ? 'settled' : 'contradicts',
						confirmed: id === 'confirmed',
					},
				})),
			}
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: createDecisionStudyProtocolProvider(),
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await run.execute(new AbortController().signal)
			const report = await reportDecisionStudy(run, plan, scorer)
			expect(report).toMatchObject({
				tables: expect.arrayContaining([
					expect.objectContaining({ arm: '2b-a', denominator: 'all', count: 2 }),
				]),
				comparisons: expect.arrayContaining([expect.objectContaining({ arm: '2b-a', count: 2 })]),
				allRows: {
					tables: expect.arrayContaining([
						expect.objectContaining({ arm: '2b-a', denominator: 'all', count: 3 }),
					]),
					comparisons: expect.arrayContaining([expect.objectContaining({ arm: '2b-a', count: 3 })]),
				},
				writerQuality: [{ recipe: 'loan', style: 'ordinary', confirmed: 1 }],
				bars: expect.arrayContaining([
					expect.objectContaining({
						arm: '2b-a',
						name: 'wrong accepted',
						denominator: 'all',
						verdict: 'Met on the point only',
						allRowsVerdict: 'Missed',
						differs: true,
					}),
				]),
			})
		} finally {
			await destroyScratch(scratch)
		}
	}, 120000)
})

describe('M3 saved-reply diagnostic', () => {
	it('fix row 13 refuses early access and replays named checks without requests', async () => {
		expect(existsSync('tmp/m3-integrate/diagnose.ts')).toBe(true)
		const module: unknown = await import(
			pathToFileURL(resolve('tmp/m3-integrate/diagnose.ts')).href
		)
		if (!isRecord(module) || typeof module.diagnoseRun !== 'function')
			throw new Error('Missing diagnostic.')
		const scratch = createScratch({ prefix: 'm3-diagnostic-' })
		try {
			const hand = createDecisionStudyHandPlan()
			const base = hand.messages[0]
			if (base === undefined) throw new Error('Missing hand case.')
			const scorer = resolve('tmp/m3-prep/scorer.ts')
			const plan = {
				...hand,
				identity: {
					scorers: {
						[scorer]: createHash('sha256')
							.update(await readFile(scorer))
							.digest('hex'),
					},
				},
				messages: [
					{
						...base,
						population: 'main' as const,
						truth: {
							...base.truth,
							id: 'superseded',
							subject: { amount: 50000, income: 120000, years: 3 },
						},
						message: 'loan: amount 50000, income 120000, years 1 sorry years 3',
						metadata: { outcome: 'approved' },
					},
					{
						...base,
						population: 'challenge' as const,
						truth: { ...base.truth, id: 'support' },
						message: 'loan: amount 50000 a month, income 120000, years 3',
						metadata: { field: 'amount', expected: 'question', alternatives: [50000, 600000] },
					},
				],
			}
			const provider = createDecisionStudyProtocolProvider()
			const fetch = provider.fetch
			if (fetch === undefined) throw new Error('Missing fixture.')
			const requests: string[] = []
			const run = new DecisionStudyRun(join(scratch.path, 'run'), plan, {
				provider: {
					...provider,
					fetch: async (role, url, init) => {
						requests.push(String(url))
						if (!String(url).endsWith('/api/chat') || typeof init?.body !== 'string')
							return fetch(role, url, init)
						const request = parseJSON(init.body)
						if (
							!isRecord(request) ||
							!isRecord(request.format) ||
							!isRecord(request.format.properties)
						)
							throw new Error('Invalid request.')
						const content = Object.hasOwn(request.format.properties, 'recipe')
							? { recipe: 'loan' }
							: {
									amount: 50000,
									income: 120000,
									years: init.body.includes('years 1 sorry years 3') ? 1 : 3,
								}
						return new Response(
							JSON.stringify({
								model: request.model,
								message: { role: 'assistant', content: JSON.stringify(content) },
								done: true,
								done_reason: 'stop',
								prompt_eval_count: 32,
								eval_count: 12,
							}) + '\n',
						)
					},
				},
				plain: {
					rule: await loadDecisionStudyRule(
						'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
					),
					vocabulary: { actions: {}, domains: { loan: ['loan'] } },
				},
			})
			await expect(
				module.diagnoseRun(run, plan, scorer, join(scratch.path, 'early')),
			).rejects.toThrow('sealed')
			await run.execute(new AbortController().signal)
			const before = requests.length
			const report: unknown = await module.diagnoseRun(
				run,
				plan,
				scorer,
				join(scratch.path, 'diagnostic'),
			)
			expect(requests).toHaveLength(before)
			expect(report).toMatchObject({
				rows: expect.arrayContaining([
					expect.objectContaining({ check: 'superseded', reader: '2b', wrongAdded: 1 }),
					expect.objectContaining({ check: 'support', reader: '2b', wrongAdded: 1 }),
				]),
			})
		} finally {
			await destroyScratch(scratch)
		}
	}, 120000)
})

describe('M3 owner environment', () => {
	it('fix row 7 clears every proxy spelling before ownership transfers', async () => {
		const module: unknown = runner
		if (!isRecord(module) || typeof module.clearRunProxy !== 'function')
			throw new Error('Missing owner proxy boundary.')
		const source = {
			NODE_USE_ENV_PROXY: '1',
			node_use_env_proxy: '1',
			HTTP_PROXY: 'http://127.0.0.1:1',
			http_proxy: 'http://127.0.0.1:1',
			HTTPS_PROXY: 'http://127.0.0.1:1',
			https_proxy: 'http://127.0.0.1:1',
			ALL_PROXY: 'http://127.0.0.1:1',
			all_proxy: 'http://127.0.0.1:1',
			NO_PROXY: '*',
			no_proxy: '*',
			KEEP: 'retained',
		}
		const environment: unknown = module.clearRunProxy(source)
		expect(environment).toEqual({ KEEP: 'retained' })
		expect(source.NODE_USE_ENV_PROXY).toBe('1')
		const direct: string[] = []
		const forwarded: string[] = []
		const target = await createLoopback(
			createServer((request, response) => {
				direct.push(request.url ?? '')
				response.end('direct')
			}),
		)
		const decoy = await createLoopback(
			createServer((request, response) => {
				forwarded.push(request.url ?? '')
				response.end('proxy')
			}),
		)
		try {
			const clean: unknown = module.clearRunProxy({
				...process.env,
				NODE_USE_ENV_PROXY: '1',
				HTTP_PROXY: decoy.url,
				http_proxy: decoy.url,
				HTTPS_PROXY: decoy.url,
				https_proxy: decoy.url,
				ALL_PROXY: decoy.url,
				all_proxy: decoy.url,
				NO_PROXY: '',
				no_proxy: '',
			})
			if (
				!isRecord(clean) ||
				!Object.values(clean).every((value) => value === undefined || typeof value === 'string')
			)
				throw new Error('Invalid child environment.')
			const child = spawn(process.execPath, ['tmp/m3-integrate/proxy-fixture.ts', target.url], {
				env: Object.fromEntries(
					Object.entries(clean).filter(
						(entry): entry is [string, string] => typeof entry[1] === 'string',
					),
				),
				windowsHide: true,
				stdio: 'ignore',
			})
			const [code] = await once(child, 'close')
			expect(code).toBe(0)
			expect(direct).toHaveLength(1)
			expect(forwarded).toEqual([])
		} finally {
			await target.destroy()
			await decoy.destroy()
		}
	})
})

it('fix2 row 16 accepts real limit truth and excludes ninety decision rows', async () => {
	const scratch = createScratch({ prefix: 'm3-fix2-limit-' })
	try {
		const input = await createDecisionStudyInputFixture(scratch.path)
		const truths = parseJSON(await readFile('tmp/m3-prep/truth.json', 'utf8'))
		if (!Array.isArray(truths) || !truths.every(isRecord)) throw new Error('Invalid real truth.')
		const packet = truths.map((truth) => ({ id: `packet-${truth.id}`, origin: truth.id }))
		const corpus = (await readFile(join(scratch.path, 'corpus.jsonl'), 'utf8'))
			.trim()
			.split('\n')
			.map((line) => parseJSON(line))
		const rows = [
			...packet.map((entry) => ({
				id: entry.id,
				message: 'Synthetic request.',
				stratum: 'settled',
			})),
			...corpus.slice(1800),
		]
		await writeFile(join(scratch.path, 'truth.json'), JSON.stringify(truths))
		await writeFile(join(scratch.path, 'packet-map.json'), JSON.stringify(packet))
		await writeFile(
			join(scratch.path, 'corpus.jsonl'),
			rows.map((row) => JSON.stringify(row)).join('\n'),
		)
		await writeFile(join(scratch.path, 'ruled.jsonl'), '')
		const population = await runner.buildRunPopulation(input.artifacts)
		expect(isRunInput({ ...input, plan: { ...input.plan, messages: population.messages } })).toBe(
			true,
		)
		const reports = population.messages
			.filter((entry) => entry.population === 'main')
			.map((entry) => ({
				id: entry.truth.id,
				recipe: entry.truth.recipe.id,
				population: entry.population,
				metadata: entry.metadata,
				arm: '2b-a',
				operational: false,
				readerFailure: null,
				output: {},
			}))
		expect(reports.filter((row) => row.metadata.outcome === 'limit')).toHaveLength(90)
		expect(
			buildDecisionStudyBars(reports, [], true).find((bar) => bar.name === 'within one round')
				?.count,
		).toBe(1710)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix2 row 17 refuses invalid study ids at freeze', async () => {
	const scratch = createScratch({ prefix: 'm3-fix2-id-' })
	try {
		const input = await createDecisionStudyInputFixture(scratch.path)
		const path = join(scratch.path, 'challenge.json')
		const labels = parseJSON(await readFile(path, 'utf8'))
		if (!Array.isArray(labels) || !labels.every(isRecord)) throw new Error('Invalid labels.')
		await writeFile(
			path,
			JSON.stringify(
				labels.map((label, index) => ({
					...label,
					id: index === 0 ? 'invalid-м' : `valid-${index}`,
				})),
			),
		)
		const population = await runner.buildRunPopulation(input.artifacts)
		const prepared = join(scratch.path, 'prepared.json')
		await writeFile(
			prepared,
			JSON.stringify({ ...input, plan: { ...input.plan, messages: population.messages } }),
		)
		const refusal = await prepareRun(prepared, true).then(
			() => 'accepted',
			(error: unknown) => (error instanceof Error ? error.message : String(error)),
		)
		expect(refusal).toBe('Invalid study population')
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix2 row 18 refuses proxy routing through either Node flag spelling', async () => {
	const hits: string[] = []
	const decoy = await createLoopback(
		createServer((request, response) => {
			hits.push(request.url ?? '')
			response.end('{}')
		}),
	)
	try {
		for (const command of ['run', 'warmup'])
			for (const flag of ['environment', 'argument']) {
				const child = spawn(
					process.execPath,
					[
						...(flag === 'argument' ? ['--use-env-proxy'] : []),
						'tmp/m3-integrate/main.ts',
						command,
						'tmp/probes/m3-fix2-absent.json',
						'tmp/probes/m3-fix2-never',
					],
					{
						windowsHide: true,
						env: {
							...runner.clearRunProxy(process.env),
							NODE_OPTIONS: flag === 'environment' ? '--use-env-proxy' : '',
							HTTP_PROXY: decoy.url,
						},
						stdio: ['ignore', 'pipe', 'pipe'],
					},
				)
				const errors: string[] = []
				child.stderr.on('data', (chunk: Buffer) => errors.push(chunk.toString()))
				const [exit] = await once(child, 'close')
				expect(exit).toBe(1)
				expect(errors.join('')).toContain('Refusing run')
			}
		expect(hits).toEqual([])
	} finally {
		await decoy.destroy()
	}
}, 120000)

it('fix2 row 19 reads growing sealed trials once and matches a full reread', async () => {
	const scratch = createScratch({ prefix: 'm3-fix2-custody-' })
	try {
		const hand = createDecisionStudyWarmupPlan()
		const entry = hand.messages.find((message) => message.population === 'main')
		if (entry === undefined) throw new Error('Missing main hand fixture.')
		const plan = {
			...hand,
			messages: Array.from({ length: 31 }, (_, index) => ({
				...entry,
				truth: { ...entry.truth, id: `hand-${index}` },
			})),
		}
		const directory = join(scratch.path, 'run')
		const run = new DecisionStudyRun(directory, plan, {
			provider: createDecisionStudyProtocolProvider(),
			plain: {
				rule: await loadDecisionStudyRule(
					'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
				),
				vocabulary: { actions: {}, domains: { loan: ['loan'] } },
			},
		})
		await run.execute(AbortSignal.timeout(120000))
		const first = await run.custody()
		expect(Object.values(first.reads).every((count) => count === 1)).toBe(true)
		const cached = await run.readers()
		const fresh = []
		for (const receipt of await run.receipts()) {
			const result = await readStudyResult(join(directory, receipt.trial))
			if (result.status !== 'sealed') throw new Error('Expected sealed result.')
			const evidence = await collectStudyEvidence(result)
			for (const row of Object.values(evidence).flat())
				if (row.event === 'initial' && isDecisionStudyResult(row.value))
					fresh.push({ arm: receipt.arm, result: row.value })
		}
		expect(encodeStudyJSON(cached)).toEqual(encodeStudyJSON(summarizeDecisionStudyReaders(fresh)))
		expect(await run.custody()).toEqual(first)
		const child = spawn(process.execPath, ['tmp/m3-integrate/custody-reader.ts', directory], {
			windowsHide: true,
			stdio: ['ignore', 'pipe', 'pipe'],
		})
		const output: Buffer[] = []
		const errors: Buffer[] = []
		child.stdout.on('data', (chunk: Buffer) => output.push(chunk))
		child.stderr.on('data', (chunk: Buffer) => errors.push(chunk))
		const [exit] = await once(child, 'close')
		expect(Buffer.concat(errors).toString()).toBe('')
		expect(exit).toBe(0)
		const resumed = parseJSON(Buffer.concat(output).toString())
		if (!isRecord(resumed) || !isRecord(resumed.custody) || !isRecord(resumed.custody.reads))
			throw new Error('Missing new-process custody.')
		expect(resumed.readers).toEqual(cached)
		expect(Object.keys(resumed.custody.reads)).toHaveLength((await run.receipts()).length)
		expect(Object.values(resumed.custody.reads).every((count) => count === 1)).toBe(true)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix2 row 17 freezes the renamed real challenge ids', async () => {
	const scratch = createScratch({ prefix: 'm3-fix2-renamed-' })
	try {
		const input = await createDecisionStudyInputFixture(scratch.path)
		const prepared = join(scratch.path, 'prepared.json')
		await writeFile(prepared, JSON.stringify(input))
		const frozen = await prepareRun(prepared, true)
		expect(
			frozen.plan.messages.filter((entry) => entry.truth.id.startsWith('support-milliona-')),
		).toHaveLength(4)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix4 row 27 publishes a finished arm with the first frozen scorer and keeps early verdict refusals', async () => {
	const scratch = createScratch({ prefix: 'm3-progress-arm-' })
	try {
		const fixture = await createDecisionStudyProgressFixture(scratch.path, true)
		const stop = new AbortController()
		const run = new DecisionStudyRun(fixture.directory, fixture.plan, {
			...fixture.ports,
			tally: fixture.first,
			progress: (value) => {
				if (value.event === 'tally' && value.arm === 'interpret-a') stop.abort()
			},
		})
		await expect(run.execute(stop.signal)).rejects.toThrow(/abort/iu)
		const snapshot = await readFile(join(fixture.directory, 'progress.json'), 'utf8')
		const value = parseJSON(snapshot)
		expect(value).toMatchObject({
			arms: [
				{
					arm: 'interpret-a',
					label: 'arm results, no verdict',
					populations: expect.arrayContaining([
						{
							population: 'main',
							count: 31,
							operational: 0,
							failedReplies: 0,
							categories: { direct: 0, round: 0, wrong: 31, unresolved: 0, limit: 0 },
							opaque: [],
						},
					]),
				},
			],
			quarters: [],
		})
		expect((await readdir(fixture.directory)).filter((name) => name.endsWith('.part'))).toEqual([])
		await expect(run.results()).rejects.toThrow('Quality stays sealed')
		await expect(assessDecisionStudy(run, fixture.first)).rejects.toThrow('Quality stays sealed')
		await expect(reportDecisionStudy(run, fixture.plan, fixture.first)).rejects.toThrow(
			'Quality stays sealed',
		)
		const prior = join(scratch.path, 'prior-progress.json')
		await link(join(fixture.directory, 'progress.json'), prior)
		await run.execute(new AbortController().signal)
		expect(await readFile(prior, 'utf8')).toBe(snapshot)
		await expect(
			new DecisionStudyRun(fixture.directory, fixture.plan, { tally: fixture.second }).execute(
				new AbortController().signal,
			),
		).rejects.toThrow('first frozen scorer')
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix5 row 32 separates limits and failed replies into six exhaustive tally lines', async () => {
	const scratch = createScratch({ prefix: 'm3-progress-limit-' })
	try {
		const fixture = await createDecisionStudyProgressFixture(scratch.path, true)
		const code = (await readFile(fixture.first, 'utf8')).replace(
			"category:'wrong'",
			"category:['direct','wrong','round','unresolved','limit','unresolved'][Number(t.truth.id.slice(5))]",
		)
		await writeFile(fixture.first, code)
		const plan = {
			...fixture.plan,
			messages: fixture.plan.messages.slice(0, 6),
			identity: {
				...fixture.plan.identity,
				scorers: {
					...fixture.plan.identity.scorers,
					[fixture.first]: createHash('sha256').update(code).digest('hex'),
				},
			},
		}
		const run = new DecisionStudyRun(fixture.directory, plan, {
			plain: fixture.ports.plain,
			tally: fixture.first,
			reader: (route, context, goal) => {
				const reader = createDecisionStudyFixtureReader(route, context, goal)
				if (goal !== 'hand-5') return reader
				return { ...reader, read: () => Promise.resolve('garbage') }
			},
		})
		await run.execute(new AbortController().signal)
		const progress = parseJSON(await readFile(join(fixture.directory, 'progress.json'), 'utf8'))
		if (!isRecord(progress) || !Array.isArray(progress.quarters))
			throw new Error('Missing quarters.')
		const last = progress.quarters.at(-1)
		if (!isRecord(last) || !isRecord(last.tally)) throw new Error('Missing tally.')
		expect(last.tally).toEqual({
			'decided right': 1,
			'decided wrong': 1,
			'asked and resolved': 1,
			unresolved: 1,
			'failed replies': 1,
			limit: 1,
		})
		expect(
			Object.values(last.tally).reduce<number>(
				(sum, value) => sum + (typeof value === 'number' ? value : 0),
				0,
			),
		).toBe(6)
		expect(last.populations).toEqual(
			expect.arrayContaining([
				expect.objectContaining({
					population: 'main',
					count: 6,
					categories: { direct: 1, wrong: 1, round: 1, unresolved: 2, limit: 1 },
				}),
			]),
		)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix4 row 28 publishes four partial quarter tallies and no partial numbers in operational channels', async () => {
	expect(buildDecisionStudyQuarters(64)).toEqual([16, 32, 48, 64])
	const scratch = createScratch({ prefix: 'm3-progress-quarters-' })
	try {
		const fixture = await createDecisionStudyProgressFixture(scratch.path, true)
		const events: unknown[] = []
		const run = new DecisionStudyRun(fixture.directory, fixture.plan, {
			...fixture.ports,
			tally: fixture.first,
			progress: (value) => {
				events.push(value)
			},
		})
		await run.execute(new AbortController().signal)
		const value = parseJSON(await readFile(join(fixture.directory, 'progress.json'), 'utf8'))
		expect(value).toMatchObject({
			arms: expect.any(Array),
			quarters: [1, 2, 3, 4].map((quarter) =>
				expect.objectContaining({
					quarter,
					label: 'partial, no verdict',
					arm: '2b-a',
					tally: expect.objectContaining({
						'decided wrong': expect.any(Number),
						'decided right': 0,
						'asked and resolved': 0,
						unresolved: 0,
						'failed replies': 0,
					}),
					operational: expect.objectContaining({
						progress: expect.objectContaining({ projectedFinish: expect.any(String) }),
						budget: { calls: true, bytes: true, tokens: true },
					}),
				}),
			),
		})
		for (const text of [
			JSON.stringify(await run.checkpoint()),
			JSON.stringify(await run.receipts()),
			await readFile(join(fixture.directory, 'journal.jsonl'), 'utf8'),
			JSON.stringify(events),
		])
			expect(text).not.toMatch(/decided wrong|categories|partial, no verdict|"wrong":/u)
		expect(events.filter((event) => isRecord(event) && event.event === 'tally')).toHaveLength(6)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix4 row 29 never stops for all-wrong quality and progress cannot change verdict numbers', async () => {
	const scratch = createScratch({ prefix: 'm3-progress-verdict-' })
	try {
		const fixture = await createDecisionStudyProgressFixture(scratch.path, false)
		const run = new DecisionStudyRun(fixture.directory, fixture.plan, fixture.ports)
		await run.execute(new AbortController().signal)
		const before = await reportDecisionStudy(run, fixture.plan, fixture.first)
		const enabled = new DecisionStudyRun(fixture.directory, fixture.plan, { tally: fixture.first })
		await enabled.execute(new AbortController().signal)
		expect(await enabled.complete()).toBe(true)
		const progress = parseJSON(await readFile(join(fixture.directory, 'progress.json'), 'utf8'))
		expect(progress).toMatchObject({
			quarters: expect.arrayContaining([
				expect.objectContaining({
					tally: {
						'decided right': 0,
						'decided wrong': 1,
						'asked and resolved': 0,
						unresolved: 0,
						'failed replies': 0,
						limit: 0,
					},
				}),
			]),
		})
		await writeFile(
			join(fixture.directory, 'progress.json'),
			JSON.stringify({ categories: { wrong: 999999 }, verdict: 'corrupt progress' }),
		)
		expect(await reportDecisionStudy(enabled, fixture.plan, fixture.first)).toEqual(before)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)

it('fix4 row 30 finishes tally work before timed reader calls and rebuilds once in a fresh process', async () => {
	const scratch = createScratch({ prefix: 'm3-progress-order-' })
	try {
		const fixture = await createDecisionStudyProgressFixture(scratch.path, true)
		const events: string[] = []
		const state = { pending: false, overlap: false }
		const run = new DecisionStudyRun(fixture.directory, fixture.plan, {
			plain: fixture.ports.plain,
			tally: fixture.first,
			reader: (route, context, goal) => {
				// This synchronous boundary precedes model construction and the timed decide.
				events.push('decide-boundary')
				if (state.pending) state.overlap = true
				return createDecisionStudyFixtureReader(route, context, goal)
			},
			progress: async (value) => {
				if (value.event === 'tally') {
					state.pending = true
					events.push('tally-start')
					await waitForDelay(50)
					events.push('tally-finish')
					state.pending = false
				}
			},
		})
		await run.execute(new AbortController().signal)
		await waitForDelay(60)
		expect(events).toContain('tally-finish')
		expect(state.overlap).toBe(false)
		expect(events.indexOf('tally-finish')).toBeLessThan(events.indexOf('decide-boundary'))
		const progress = parseJSON(await readFile(join(fixture.directory, 'progress.json'), 'utf8'))
		if (!isRecord(progress) || !isRecord(progress.cost) || !Array.isArray(progress.cost.trials))
			throw new Error('Missing tally measurements.')
		expect(progress.cost.trials).toHaveLength(12)
		expect(progress.cost).toMatchObject({ arms: 2, quarters: 4 })
		expect((await readFile(fixture.calls, 'utf8')).trim().split('\n')).toHaveLength(96)
		const child = spawn(
			process.execPath,
			['tmp/m3-integrate/progress-reader.ts', fixture.directory, fixture.first],
			{ windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] },
		)
		const output: Buffer[] = []
		const errors: Buffer[] = []
		child.stdout.on('data', (data: Buffer) => output.push(data))
		child.stderr.on('data', (data: Buffer) => errors.push(data))
		const [exit] = await once(child, 'close')
		expect({ exit, errors: Buffer.concat(errors).toString('utf8') }).toEqual({
			exit: 0,
			errors: '',
		})
		const restored = parseJSON(Buffer.concat(output).toString('utf8'))
		if (!isRecord(restored) || !isRecord(restored.cost) || !Array.isArray(restored.cost.trials))
			throw new Error('Missing resumed tally.')
		expect(restored.progress).toMatchObject({ arms: progress.arms })
		expect(restored.cost.trials).toHaveLength(12)
		expect(restored.cost.trials.every((value) => isRecord(value) && value.reads === 1)).toBe(true)
		if (!isRecord(restored.custody) || !isRecord(restored.custody.reads))
			throw new Error('Missing resumed custody reads.')
		expect(Object.values(restored.custody.reads)).toHaveLength(12)
		expect(Object.values(restored.custody.reads).every((reads) => reads === 1)).toBe(true)
		expect((await readFile(fixture.calls, 'utf8')).trim().split('\n')).toHaveLength(192)
	} finally {
		await destroyScratch(scratch)
	}
}, 120000)
