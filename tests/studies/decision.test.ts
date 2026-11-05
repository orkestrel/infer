import { describe, expect, it } from 'vitest'
import type { DecisionStudyPlan } from '../setupStudy.js'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { collectStudyEvidence } from '@orkestrel/study/server'
import { join } from 'node:path'
import { readFile, writeFile, unlink } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { createLoanRecipe } from '../setup.js'
import {
	DECISION_STUDY_ARMS,
	DecisionStudyRun,
	createDecisionStudyFixtureReader,
	loadDecisionStudyRule,
	createDecisionStudyHandPlan,
	createDecisionStudyProtocolProvider,
	createDecisionStudyWarmupPlan,
	assessDecisionStudy,
	reportDecisionStudy,
} from '../setupStudy.js'
import { identifyRun, isRunInput, prepareRun } from '../../tmp/m3-integrate/Runner.ts'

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
				expect(assessments).toHaveLength(24)
				expect(
					assessments
						.flatMap((assessment) => assessment.judgments)
						.filter((judgment) => judgment.reason.includes('corrupt')),
				).toHaveLength(24)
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
			await expect(run.execute(new AbortController().signal)).rejects.toThrow(
				'operational checkpoint',
			)
			await expect(run.execute(new AbortController().signal)).rejects.toThrow('checkpoint stopped')
			await unlink(join(scratch.path, 'run', 'stop.json'))
			await expect(run.execute(new AbortController().signal)).rejects.toThrow(
				'operational checkpoint',
			)
			await expect(run.results()).rejects.toThrow('Quality stays sealed')
			expect(JSON.stringify(await run.checkpoint())).not.toMatch(/approved|subject|basis|latent/u)
			await run.terminate('Hand transport failure; retain all cases.')
			expect(await run.receipts()).toHaveLength(8)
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
			const input = {
				plan: createDecisionStudyHandPlan(),
				provider: createDecisionStudyProtocolProvider(),
				vocabulary: {},
				artifacts: { truth: one, corpus: one, packet: one },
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
			const first = results[0]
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
			expect(grades).toHaveLength(8)
			expect(grades[0]?.judgments[0]?.reason).toContain('"opaque":"truth"')
			expect(parseJSON(grades[0]?.judgments[0]?.reason ?? 'null')).toMatchObject({
				score: { latent: ['years', 'amount', 'years'], errors: ['income', 'years', 'income'] },
			})
			const report = await reportDecisionStudy(
				run,
				{ ...hand, messages: hand.messages.map((entry) => ({ ...entry, population: 'main' })) },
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
	it('seals each arm, shares initial exchanges, and resumes without rewriting a trial', async () => {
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
			expect(results).toHaveLength(8)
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
			for (const pair of [
				[0, 1],
				[2, 3],
				[4, 5],
				[6, 7],
			]) {
				const initial = pair.map((position) =>
					Object.values(evidence[position ?? 0] ?? {})
						.flat()
						.filter((row) => row.event === 'initial')
						.map((row) => row.value),
				)
				expect(initial[1]).toEqual(initial[0])
			}
			expect(JSON.stringify(await run.checkpoint())).not.toContain('approved')
		} finally {
			await destroyScratch(scratch)
		}
	})
	it('declares paired readers and controls', () => {
		expect(DECISION_STUDY_ARMS).toEqual([
			'2b/A',
			'2b/B',
			'4b/A',
			'4b/B',
			'interpret/A',
			'interpret/B',
			'plain/A',
			'plain/B',
		])
	})
})
