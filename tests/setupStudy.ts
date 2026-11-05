import type { JSONRecord, JSONValue } from '@orkestrel/contract'
import type { Scorer } from '../tmp/m3-integrate/types.ts'
import type {
	DecisionModelInterface,
	DecisionModelRecipe,
	DecisionModelReaderRequest,
	DecisionModelResult,
	DecisionModelSelection,
} from '@orkestrel/learn'
import type {
	StudyContext,
	StudyDefinition,
	StudyDriverInterface,
	StudyGoal,
	StudyManifest,
	StudyAssessment,
	StudyProduct,
	StudyRubric,
	StudySessionInterface,
	StudyTrial,
} from '@orkestrel/study'
import type {
	StudyOllamaTransportOptions,
	StudySealedResult,
	StudyExchangeDestination,
	StudyExchangeSinkInterface,
} from '@orkestrel/study/server'
import { arrayOf, isBoundedJSONRecord, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { findFieldDescription } from '@orkestrel/interpret'
import {
	buildDecisionModelQuestions,
	buildDecisionModelReasons,
	compileDecisionModelRecipe,
	createDecisionModel,
	decisionModelResultContract,
	createRecipe,
	createRestriction,
} from '@orkestrel/learn'
import { buildProgramDefinition, createProgram, projectProgramResult } from '@orkestrel/program'
import { createAtom } from '@orkestrel/reason'
import { numberShape, objectShape } from '@orkestrel/contract'
import { StudyError, StudySeries, buildStudySchedule } from '@orkestrel/study'
import {
	StudyOllamaTransport,
	StudyResultStore,
	StudyAssessmentStore,
	StudyExchangeSink,
	collectStudyEvidence,
	encodeStudyJSON,
	gradeStudyEvidence,
	hashStudyBytes,
	readStudyResult,
	valueToWire,
	writeStudyBytes,
} from '@orkestrel/study/server'
import { createHash } from 'node:crypto'
import { spawn, spawnSync } from 'node:child_process'
import { once } from 'node:events'
import { existsSync } from 'node:fs'
import { appendFile, mkdir, open, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

/** Holds the simulator truth without exposing it to a reader. */
export interface DecisionStudyCase {
	readonly id: string
	readonly recipe: DecisionModelRecipe
	readonly subject: JSONRecord
	readonly omitted?: readonly string[]
}

/** Holds an initial result and strictly separated continuations. */
export interface DecisionStudyTrace {
	readonly truth: DecisionStudyCase
	readonly initial: DecisionModelResult
	readonly final?: DecisionModelResult
	readonly supplied?: JSONRecord
	readonly extra?: DecisionModelResult
	readonly extraAnswers?: JSONRecord
	readonly selection?: string
	readonly invented: readonly string[]
	readonly timing: Readonly<Record<string, number>>
}

/** Selects the person and explicit no-recipe truth for a continuation. */
export interface DecisionStudyPerson {
	readonly person: 'A' | 'B'
	readonly outside?: boolean
}

/** Holds one message and its separately retained simulator data. */
export interface DecisionStudyMessage {
	readonly truth: DecisionStudyCase
	readonly message: string
	readonly population: 'main' | 'outside' | 'challenge'
	readonly metadata: JSONRecord
}

/** Supplies per-goal reader resources, including their failure latch and cleanup. */
export interface DecisionStudyReaderInterface {
	read(request: DecisionModelReaderRequest): Promise<string>
	check(): void
	close(): Promise<void>
}

/** Binds a selected trial to its messages and fresh per-goal reader. */
export interface DecisionStudyDriverOptions {
	readonly recipes: readonly DecisionModelRecipe[]
	readonly messages: readonly DecisionStudyMessage[]
	readonly initial: ReadonlyMap<string, DecisionModelResult>
	readonly plain?: { readonly rule: DecisionStudyRule; readonly vocabulary: JSONValue }
	readonly recorded?: {
		readonly destination: StudyExchangeDestination
		readonly transport: StudyOllamaTransportOptions
		readonly model: string
	}
	readonly reader?: (
		route: string,
		context: StudyContext,
		goal: string,
	) => DecisionStudyReaderInterface
}

/** Pins the preflight daemon version and both served reader model identities. */
export interface DecisionStudyProvider {
	readonly url: string
	readonly version: string
	readonly models: Readonly<Record<string, { readonly name: string; readonly digest: string }>>
	readonly fetch?: StudyOllamaTransportOptions['fetch']
}

/** Freezes the execution population and identity independently from scorer outputs. */
export interface DecisionStudyPlan {
	readonly id: string
	readonly recipes: readonly DecisionModelRecipe[]
	readonly messages: readonly DecisionStudyMessage[]
	readonly identity: JSONRecord
}

/** Loads only the CLI-selected scorer module and refuses missing exports by name. */
export async function loadDecisionStudyScorer(path: string): Promise<Scorer> {
	const module: unknown = await import(pathToFileURL(path).href)
	for (const name of ['scoreTrace', 'scoreOutside', 'computeTruth']) {
		if (!isRecord(module) || typeof module[name] !== 'function')
			throw new StudyError('CONFIG', `Scorer ${path} lacks callable export ${name}.`)
	}
	if (!isDecisionStudyScorer(module))
		throw new StudyError('CONFIG', 'The scorer module is invalid.')
	return module
}

/** Checks the agreed callable scorer interface without inspecting implementation text. */
export function isDecisionStudyScorer(value: unknown): value is Scorer {
	return (
		isRecord(value) &&
		typeof value.scoreTrace === 'function' &&
		typeof value.scoreOutside === 'function' &&
		typeof value.computeTruth === 'function'
	)
}

/** Regrades a fully terminated run offline and retains the scorer's outputs verbatim. */
export async function assessDecisionStudy(
	run: DecisionStudyRun,
	path: string,
): Promise<readonly StudyAssessment[]> {
	const results = await run.results()
	const digest = createHash('sha256')
		.update(await readFile(path))
		.digest('hex')
	run.scorer(path, digest)
	const scorer = await loadDecisionStudyScorer(path)
	const assessments: StudyAssessment[] = []
	for (const result of results) {
		const evidence = await collectStudyEvidence(result)
		const declaration: StudyRubric = {
			version: 'm3',
			criteria: result.manifest.scenarios.flatMap((scenario) =>
				scenario.goals.map((goal) => ({
					id: `${scenario.id}-${goal.id}`,
					scenario: scenario.id,
					goal: goal.id,
					method: 'trace',
					critical: false,
					assertion: digest,
				})),
			),
		}
		const rubric = encodeStudyJSON(valueToWire(declaration))
		const judgments = gradeStudyEvidence(
			{ manifest: result.manifest, rubric: declaration, attempts: result.attempts, evidence },
			(target) => {
				const row = target.evidence.find(
					(entry) => entry.event === 'trace' && entry.goal === target.criterion.goal,
				)
				const output = row === undefined ? undefined : scoreDecisionStudyTrace(scorer, row.value)
				if (row === undefined || output === undefined)
					return {
						verdict: 'unknown',
						method: 'trace',
						reason: 'Missing or corrupt trace; retain as an unknown operational case.',
						references: [],
					}
				return {
					verdict: 'unknown' as const,
					method: 'trace' as const,
					reason: JSON.stringify(output),
					references: [{ file: 'evidence', row: target.evidence.indexOf(row) }],
				}
			},
		)
		const assessment: StudyAssessment = {
			result: result.seal.id,
			rubric: hashStudyBytes(rubric),
			grader: digest,
			instrument: digest,
			attempts: result.attempts.map((attempt) => attempt.trial.id),
			labels: undefined,
			judgments,
		}
		const store = new StudyAssessmentStore({ result, rubric })
		const id = await store.write(assessment)
		const retained = await store.read(id)
		if (retained === undefined)
			throw new StudyError('CUSTODY', 'The offline assessment was not retained.')
		assessments.push(retained)
	}
	return assessments
}

/** Admits a trace before invoking a scorer, preserving result stages in their recorded order. */
export function scoreDecisionStudyTrace(scorer: Scorer, value: unknown): JSONValue | undefined {
	if (!isDecisionStudyTrace(value)) return undefined
	const initialTrace = Object.fromEntries(
		Object.entries(value).filter(
			([name]) => !['final', 'supplied', 'extra', 'extraAnswers'].includes(name),
		),
	)
	if (!isDecisionStudyTrace(initialTrace)) throw new StudyError('CUSTODY', 'Invalid initial trace.')
	return value.population === 'main'
		? valueToWire({
				score: scorer.scoreTrace(value),
				initialScore: scorer.scoreTrace(initialTrace),
				truth: scorer.computeTruth(value.truth),
			})
		: valueToWire(
				scorer.scoreOutside([
					value.initial,
					...(value.final === undefined ? [] : [value.final]),
					...(value.extra === undefined ? [] : [value.extra]),
				]),
			)
}

/** Aggregates only main scores, leaving the outside and challenge scorer returns opaque. */
export async function reportDecisionStudy(
	run: DecisionStudyRun,
	plan: DecisionStudyPlan,
	path: string,
): Promise<JSONValue> {
	const assessments = await assessDecisionStudy(run, path)
	const results = await run.results()
	const receipts = await run.receipts()
	const rows = plan.messages.flatMap((entry) =>
		DECISION_STUDY_ARMS.map((label) => {
			const arm = label.replace('/', '-').toLowerCase()
			const receipt = receipts.find(
				(item) => item.arm === arm && item.cases.includes(entry.truth.id),
			)
			const result = results.find((item) => item.manifest.schedule[0]?.id === receipt?.trial)
			const assessment = assessments.find((item) => item.result === result?.seal.id)
			const judgment = assessment?.judgments.find(
				(item) => item.criterion === `${receipt?.scenario}-${entry.truth.id}`,
			)
			const parsed = judgment === undefined ? undefined : parseJSON(judgment.reason)
			const output = isRecord(parsed) ? parsed : undefined
			return {
				id: entry.truth.id,
				recipe: entry.truth.recipe.id,
				population: entry.population,
				metadata: entry.metadata,
				arm,
				operational:
					judgment === undefined ||
					parsed === undefined ||
					(entry.population === 'main' && (output === undefined || !isRecord(output.score))),
				output: parsed ?? null,
			}
		}),
	)
	const main = rows.filter((row) => row.population === 'main')
	const tables = DECISION_STUDY_ARMS.flatMap((label) => {
		const arm = label.replace('/', '-').toLowerCase()
		return ['all', 'decision'].map((denominator) => {
			const members = main.filter(
				(row) => row.arm === arm && (denominator === 'all' || row.metadata.outcome !== 'limited'),
			)
			const scores = members.flatMap((row) =>
				isRecord(row.output) && isRecord(row.output.score) ? [row.output.score] : [],
			)
			return {
				arm,
				denominator,
				count: members.length,
				operational: members.filter((row) => row.operational).length,
				categories: Object.fromEntries(
					['direct', 'round', 'wrong', 'unresolved', 'limit'].map((category) => [
						category,
						scores.filter((score) => score.category === category).length,
					]),
				),
				withinOneRound: scores.filter(
					(score) => score.category === 'direct' || score.category === 'round',
				).length,
				directWrong: members.filter(
					(row) =>
						isRecord(row.output) &&
						isRecord(row.output.initialScore) &&
						row.output.initialScore.category === 'wrong',
				).length,
				introducedWrong: members.filter(
					(row) =>
						isRecord(row.output) &&
						isRecord(row.output.score) &&
						row.output.score.category === 'wrong' &&
						isRecord(row.output.initialScore) &&
						row.output.initialScore.category !== 'wrong',
				).length,
				diagnostics: Object.fromEntries(
					['latent', 'survived', 'errors', 'invented', 'unsupported'].map((name) => [
						name,
						scores.reduce(
							(sum, score) => sum + (Array.isArray(score[name]) ? new Set(score[name]).size : 0),
							0,
						),
					]),
				),
				consequential: scores.filter((score) => score.consequential === true).length,
				extra: {
					right: scores.filter((score) => isRecord(score.extra) && score.extra.right === true)
						.length,
					wrong: scores.filter((score) => isRecord(score.extra) && score.extra.wrong === true)
						.length,
				},
			}
		})
	})
	const comparisons = ['2b-a', '4b-a'].flatMap((arm) =>
		['interpret-a', 'plain-a'].map((control) => {
			const pairs = plan.messages
				.filter((entry) => entry.population === 'main' && entry.metadata.outcome !== 'limited')
				.map((entry) => ({
					id: entry.truth.id,
					recipe: entry.truth.recipe.id,
					model: readDecisionStudyOutcome(
						main.find((row) => row.arm === arm && row.id === entry.truth.id)?.output,
					),
					control: readDecisionStudyOutcome(
						main.find((row) => row.arm === control && row.id === entry.truth.id)?.output,
					),
				}))
			const timings = receipts
				.filter((receipt) => receipt.arm === arm && receipt.scenario.startsWith('main-'))
				.flatMap((receipt) =>
					isRecord(receipt.operational) && Array.isArray(receipt.operational.timings)
						? receipt.operational.timings.filter(
								(value: unknown): value is number => typeof value === 'number',
							)
						: [],
				)
			const timing = timings.length > 0 ? summarizeDecisionStudyTiming(timings) : null
			const intervals = pairs.length > 0 ? computeDecisionStudyIntervals(pairs) : null
			const complete = main
				.filter((row) => row.arm === arm || row.arm === control)
				.every((row) => !row.operational)
			return {
				arm,
				control,
				count: pairs.length,
				intervals,
				timing,
				complete,
				beats:
					complete &&
					intervals !== null &&
					isRecord(timing) &&
					typeof timing.median === 'number' &&
					meetsDecisionStudyBar(intervals, timing.median),
			}
		}),
	)
	const costs = ['main', 'outside', 'challenge'].flatMap((population) =>
		['2b', '4b', 'interpret', 'plain'].map((route) => {
			const selected = receipts.filter(
				(receipt) =>
					receipt.arm.startsWith(`${route}-`) && receipt.scenario.startsWith(`${population}-`),
			)
			const initial = selected.reduce(
				(sum, receipt) =>
					sum +
					(isRecord(receipt.operational) && typeof receipt.operational.initialCalls === 'number'
						? receipt.operational.initialCalls
						: 0),
				0,
			)
			const a = selected
				.filter((receipt) => receipt.arm.endsWith('-a'))
				.reduce(
					(sum, receipt) =>
						sum +
						(isRecord(receipt.operational) &&
						typeof receipt.operational.continuationCalls === 'number'
							? receipt.operational.continuationCalls
							: 0),
					0,
				)
			const b = selected
				.filter((receipt) => receipt.arm.endsWith('-b'))
				.reduce(
					(sum, receipt) =>
						sum +
						(isRecord(receipt.operational) &&
						typeof receipt.operational.continuationCalls === 'number'
							? receipt.operational.continuationCalls
							: 0),
					0,
				)
			return {
				population,
				route,
				complete: selected.every(
					(receipt) => receipt.status === 'sealed' && receipt.failures === 0,
				),
				recordedInitial: initial,
				recordedContinuationsA: a,
				recordedContinuationsB: b,
				actualRecorded: initial + a + b,
				missingInterruptedUsage: selected.some((receipt) => receipt.status === 'interrupted'),
				standaloneA: initial + a,
				standaloneB: initial + b,
				savedBySharing: initial,
			}
		}),
	)
	const timing = ['main', 'outside', 'challenge'].flatMap((population) =>
		DECISION_STUDY_ARMS.map((label) => {
			const arm = label.replace('/', '-').toLowerCase()
			const selected = receipts.filter(
				(receipt) => receipt.arm === arm && receipt.scenario.startsWith(`${population}-`),
			)
			return {
				population,
				arm,
				sharedAutomaticFrom: arm.endsWith('-b') ? `${arm.slice(0, -1)}a` : null,
				...Object.fromEntries(
					['timings', 'roundTimings', 'extraTimings'].map((field) => {
						const values = selected.flatMap((receipt) =>
							isRecord(receipt.operational) && Array.isArray(receipt.operational[field])
								? receipt.operational[field].filter(
										(value: unknown): value is number => typeof value === 'number',
									)
								: [],
						)
						return [field, values.length === 0 ? null : summarizeDecisionStudyTiming(values)]
					}),
				),
			}
		}),
	)
	return valueToWire({
		bar: DECISION_STUDY_BAR,
		resampling: DECISION_STUDY_RESAMPLING,
		rows,
		tables,
		comparisons,
		costs,
		timing,
		receipts,
		assessments,
	})
}

/** Projects the agreed main score categories into paired correctness indicators. */
export function readDecisionStudyOutcome(output: unknown): {
	readonly direct: number
	readonly round: number
	readonly wrong: number
} {
	const category = isRecord(output) && isRecord(output.score) ? output.score.category : undefined
	return {
		direct: category === 'direct' ? 1 : 0,
		round: category === 'direct' || category === 'round' ? 1 : 0,
		wrong: category === 'wrong' ? 1 : 0,
	}
}

/** Checks only the trace fields execution owns and leaves scorer metadata untouched. */
export function isDecisionStudyTrace(
	value: unknown,
): value is DecisionStudyTrace & { readonly population: string } {
	return (
		isRecord(value) &&
		isString(value.population) &&
		isRecord(value.truth) &&
		isString(value.truth.id) &&
		isBoundedJSONRecord(value.truth.subject) &&
		isRecord(value.truth.recipe) &&
		isString(value.truth.recipe.id) &&
		isDecisionStudyResult(value.initial) &&
		(value.supplied === undefined ||
			(isBoundedJSONRecord(value.supplied) && value.final !== undefined)) &&
		(value.final === undefined || isDecisionStudyResult(value.final)) &&
		(value.extra === undefined || isDecisionStudyResult(value.extra))
	)
}

/** Records a terminal trial without opening its decision products. */
export interface DecisionStudyReceipt {
	readonly trial: string
	readonly arm: string
	readonly scenario: string
	readonly cases: readonly string[]
	readonly status: 'sealed' | 'interrupted' | 'unexecuted'
	readonly seal?: string
	readonly duration: number
	readonly failures: number
	readonly operational?: JSONValue
}

/** Owns immutable bounded trial results and records killed work without retrying it. */
export class DecisionStudyRun {
	readonly #directory: string
	readonly #plan: DecisionStudyPlan
	readonly #ports: Pick<DecisionStudyDriverOptions, 'reader' | 'plain'> & {
		readonly provider?: DecisionStudyProvider
	}

	constructor(
		directory: string,
		plan: DecisionStudyPlan,
		ports: Pick<DecisionStudyDriverOptions, 'reader' | 'plain'> & {
			readonly provider?: DecisionStudyProvider
		} = {},
	) {
		if (
			plan.messages.length === 0 ||
			new Set(plan.messages.map((entry) => entry.truth.id)).size !== plan.messages.length
		)
			throw new StudyError('CONFIG', 'Declare a nonempty population with unique case ids.')
		this.#directory = directory
		this.#plan = structuredClone(plan)
		this.#ports = ports
	}

	async execute(signal: AbortSignal): Promise<void> {
		await mkdir(this.#directory, { recursive: true })
		if (existsSync(join(this.#directory, 'terminal.json'))) {
			await this.results()
			return
		}
		if (existsSync(join(this.#directory, 'stop.json')))
			throw new StudyError(
				'FAULT',
				'The checkpoint stopped this run; terminate its remaining horizon explicitly.',
			)
		const declaration = encodeStudyJSON(
			valueToWire({
				...this.#plan,
				resampling: DECISION_STUDY_RESAMPLING,
				bar: DECISION_STUDY_BAR,
			}),
		)
		const declarationPath = join(this.#directory, 'plan.json')
		if (existsSync(declarationPath)) {
			if (hashStudyBytes(await readFile(declarationPath)) !== hashStudyBytes(declaration))
				throw new StudyError('CUSTODY', 'The resumed plan or identity differs from its freeze.')
		} else await writeStudyBytes(declarationPath, declaration)
		const scenarios = buildDecisionStudyScenarios(this.#plan.messages)
		const definition = buildDecisionStudyDefinition(scenarios.map((scenario) => scenario.id))
		const schedule = buildStudySchedule(definition, scenarios)
		for (const trial of schedule) {
			signal.throwIfAborted()
			await this.#checkpoint()
			const receipt = join(this.#directory, `${trial.id}.json`)
			if (existsSync(receipt)) {
				await this.#verify(trial.id)
				continue
			}
			const scenario = scenarios.find((entry) => entry.id === trial.scenario)
			if (scenario === undefined) throw new StudyError('CONFIG', 'The trial has no scenario.')
			const cases = scenario.goals.map((goal) => goal.id)
			const directory = join(this.#directory, trial.id)
			if (existsSync(directory) || existsSync(join(this.#directory, `${trial.id}.started.json`))) {
				if (existsSync(join(directory, 'seal.json'))) {
					const result = await readStudyResult(directory)
					if (result.status !== 'sealed')
						throw new StudyError('CUSTODY', 'A sealed trial lost its custody.')
					await this.#retain(trial, cases, result)
					continue
				}
				await this.#write({
					trial: trial.id,
					arm: trial.arm,
					scenario: trial.scenario,
					cases,
					status: 'interrupted',
					duration: 0,
					failures: 1,
				})
				continue
			}
			const initial = await this.#initial(trial, schedule)
			if (initial === undefined) {
				await this.#write({
					trial: trial.id,
					arm: trial.arm,
					scenario: trial.scenario,
					cases,
					status: 'unexecuted',
					duration: 0,
					failures: 1,
				})
				continue
			}
			const digest = hashStudyBytes(declaration)
			const provider = this.#ports.provider
			const model = provider?.models[trial.arm.slice(0, -2)]
			const record = { bytes: 16777216, calls: 180, duration: 32400000 }
			const manifest: StudyManifest = {
				id: `${this.#plan.id}-${trial.id}`,
				created: new Date().toISOString(),
				definition,
				scenarios,
				selection: { trial: trial.id, goals: undefined, seed: undefined },
				schedule: [trial],
				identity: {
					runtime: hashStudyBytes(
						encodeStudyJSON(
							valueToWire({ node: process.version, packages: this.#plan.identity.packages }),
						),
					),
					content: hashStudyBytes(encodeStudyJSON(valueToWire(this.#plan.messages))),
					agent: hashStudyBytes(
						encodeStudyJSON(
							valueToWire({ models: this.#plan.identity.models, bounds: DECISION_STUDY_BOUNDS }),
						),
					),
					subject: hashStudyBytes(
						encodeStudyJSON(
							valueToWire({ recipes: this.#plan.recipes, packages: this.#plan.identity.packages }),
						),
					),
					provider:
						provider === undefined
							? undefined
							: hashStudyBytes(
									encodeStudyJSON(
										valueToWire({
											daemon: this.#plan.identity.daemon,
											url: provider.url,
											models: provider.models,
										}),
									),
								),
					instrument: hashStudyBytes(
						encodeStudyJSON(valueToWire(this.#plan.identity.artifacts ?? this.#plan.identity)),
					),
					fixtures: hashStudyBytes(encodeStudyJSON(valueToWire(this.#plan.identity))),
					profile: digest,
				},
				bounds: DECISION_STUDY_BOUNDS,
				qualification: undefined,
				...(model === undefined ? {} : { record }),
				host: {
					node: process.version,
					execution: 'Selected bounded trial; host fingerprints are not captured-loader isolation.',
				},
			}
			const store = new StudyResultStore({ directory, manifest })
			await writeStudyBytes(
				join(this.#directory, `${trial.id}.started.json`),
				encodeStudyJSON({ trial: trial.id, pid: process.pid }),
			)
			await store.create()
			const recorded =
				model === undefined || provider === undefined
					? undefined
					: {
							destination: await store.exchanges(trial, {
								phase: 'declaration',
								trial: trial.id,
								version: provider.version,
								models: { reader: model },
								metadata: { calls: 8, bytes: 1048576, duration: 30000 },
								record,
								goals: cases,
								configuration: digest,
								maintenance: [],
							}),
							model: model.name,
							transport: buildDecisionStudyTransport(provider, trial.arm.slice(0, -2), signal),
						}
			await appendFile(
				join(this.#directory, 'journal.jsonl'),
				`${JSON.stringify({ event: 'start', trial: trial.id, pid: process.pid })}\n`,
			)
			try {
				await new StudySeries({
					manifest,
					store,
					signal,
					driver: new DecisionStudyDriver({
						...this.#ports,
						...(recorded === undefined ? {} : { recorded }),
						recipes: this.#plan.recipes,
						messages: this.#plan.messages.filter((entry) => cases.includes(entry.truth.id)),
						initial,
					}),
				}).execute()
				await store.seal()
			} catch (error) {
				if (existsSync(join(directory, 'seal.json'))) throw error
				await this.#write({
					trial: trial.id,
					arm: trial.arm,
					scenario: trial.scenario,
					cases,
					status: 'interrupted',
					duration: 0,
					failures: 1,
					operational: { failure: error instanceof Error ? error.message : String(error) },
				})
				continue
			}
			const result = await readStudyResult(directory)
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'The trial did not seal.')
			await this.#retain(trial, cases, result)
		}
		await this.#checkpoint()
		if (!existsSync(join(this.#directory, 'terminal.json')))
			await writeStudyBytes(
				join(this.#directory, 'terminal.json'),
				encodeStudyJSON({
					plan: hashStudyBytes(declaration),
					trials: schedule.map((trial) => trial.id),
				}),
			)
	}

	async #checkpoint(): Promise<void> {
		const main = this.#plan.messages.filter((entry) => entry.population === 'main').length
		const receipts = await this.receipts()
		if (
			main === 0 ||
			!DECISION_STUDY_ARMS.every(
				(label) =>
					receipts
						.filter(
							(entry) =>
								entry.arm === label.replace('/', '-').toLowerCase() &&
								entry.scenario.startsWith('main-'),
						)
						.reduce((sum, entry) => sum + entry.cases.length, 0) >= Math.ceil(main * 0.05),
			)
		)
			return
		if (!existsSync(join(this.#directory, 'checkpoint.json')))
			await writeStudyBytes(
				join(this.#directory, 'checkpoint.json'),
				encodeStudyJSON(await this.checkpoint()),
			)
		if (receipts.some((entry) => entry.failures > 0)) {
			if (!existsSync(join(this.#directory, 'stop.json')))
				await writeStudyBytes(
					join(this.#directory, 'stop.json'),
					encodeStudyJSON({ reason: 'Operational checkpoint failure.' }),
				)
			throw new StudyError(
				'FAULT',
				'The operational checkpoint found a failed or interrupted trial.',
			)
		}
	}

	async receipts(): Promise<readonly DecisionStudyReceipt[]> {
		const scenarios = buildDecisionStudyScenarios(this.#plan.messages)
		const schedule = buildStudySchedule(
			buildDecisionStudyDefinition(scenarios.map((entry) => entry.id)),
			scenarios,
		)
		const receipts: DecisionStudyReceipt[] = []
		for (const trial of schedule) {
			const path = join(this.#directory, `${trial.id}.json`)
			if (!existsSync(path)) continue
			const value = parseJSON(await readFile(path, 'utf8'))
			const expectedCases = scenarios
				.find((scenario) => scenario.id === trial.scenario)
				?.goals.map((goal) => goal.id)
			if (
				!isDecisionStudyReceipt(value) ||
				value.trial !== trial.id ||
				value.arm !== trial.arm ||
				value.scenario !== trial.scenario ||
				JSON.stringify(value.cases) !== JSON.stringify(expectedCases)
			)
				throw new StudyError('CUSTODY', 'The trial receipt is invalid.')
			receipts.push(value)
		}
		return receipts
	}

	async checkpoint(): Promise<JSONValue> {
		const receipts = await this.receipts()
		return valueToWire({
			identity: this.#plan.identity,
			node: process.version,
			receipts,
			failures: receipts.reduce((sum, receipt) => sum + receipt.failures, 0),
			scheduled: this.#plan.messages.length * 8,
			terminated: receipts.reduce((sum, receipt) => sum + receipt.cases.length, 0),
			bounds: DECISION_STUDY_BOUNDS,
		})
	}

	async results(): Promise<readonly StudySealedResult[]> {
		if (!existsSync(join(this.#directory, 'terminal.json')))
			throw new StudyError(
				'CUSTODY',
				'Quality stays sealed until the scheduled population terminates.',
			)
		const receipts = await this.receipts()
		const scenarios = buildDecisionStudyScenarios(this.#plan.messages)
		const schedule = buildStudySchedule(
			buildDecisionStudyDefinition(scenarios.map((scenario) => scenario.id)),
			scenarios,
		)
		const terminal = parseJSON(await readFile(join(this.#directory, 'terminal.json'), 'utf8'))
		const digest = hashStudyBytes(await readFile(join(this.#directory, 'plan.json')))
		const expected = hashStudyBytes(
			encodeStudyJSON(
				valueToWire({
					...this.#plan,
					resampling: DECISION_STUDY_RESAMPLING,
					bar: DECISION_STUDY_BAR,
				}),
			),
		)
		if (
			digest !== expected ||
			receipts.length !== schedule.length ||
			!isRecord(terminal) ||
			terminal.plan !== digest ||
			JSON.stringify(terminal.trials) !== JSON.stringify(schedule.map((trial) => trial.id))
		)
			throw new StudyError(
				'CUSTODY',
				'Quality requires the entire frozen horizon and its terminal receipt.',
			)
		const results: StudySealedResult[] = []
		for (const receipt of receipts) {
			await this.#verify(receipt.trial)
			if (receipt.status !== 'sealed') continue
			const result = await readStudyResult(join(this.#directory, receipt.trial))
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'The trial lost its seal.')
			results.push(result)
		}
		return results
	}

	async terminate(reason: string): Promise<void> {
		if (reason.length === 0)
			throw new StudyError('CONFIG', 'Name why the remaining horizon is unexecuted.')
		const scenarios = buildDecisionStudyScenarios(this.#plan.messages)
		const schedule = buildStudySchedule(
			buildDecisionStudyDefinition(scenarios.map((scenario) => scenario.id)),
			scenarios,
		)
		for (const trial of schedule) {
			if (existsSync(join(this.#directory, `${trial.id}.json`))) continue
			const directory = join(this.#directory, trial.id)
			const cases =
				scenarios
					.find((scenario) => scenario.id === trial.scenario)
					?.goals.map((goal) => goal.id) ?? []
			if (existsSync(join(directory, 'seal.json'))) {
				const result = await readStudyResult(directory)
				if (result.status === 'sealed') {
					await this.#retain(trial, cases, result)
					continue
				}
			}
			await this.#write({
				trial: trial.id,
				arm: trial.arm,
				scenario: trial.scenario,
				cases,
				status:
					existsSync(directory) || existsSync(join(this.#directory, `${trial.id}.started.json`))
						? 'interrupted'
						: 'unexecuted',
				duration: 0,
				failures: 1,
			})
		}
		await writeStudyBytes(
			join(this.#directory, 'terminal.json'),
			encodeStudyJSON({
				plan: hashStudyBytes(await readFile(join(this.#directory, 'plan.json'))),
				trials: schedule.map((trial) => trial.id),
				reason,
			}),
		)
	}

	scorer(path: string, digest: string): void {
		const scorers = this.#plan.identity.scorers
		if (!isRecord(scorers) || scorers[path] !== digest)
			throw new StudyError('CUSTODY', `Scorer ${path} differs from the pre-run freeze.`)
	}

	async #initial(
		trial: StudyTrial,
		schedule: readonly StudyTrial[],
	): Promise<ReadonlyMap<string, DecisionModelResult> | undefined> {
		if (trial.arm.endsWith('-a')) return new Map()
		const source = schedule.find(
			(entry) => entry.scenario === trial.scenario && entry.arm === `${trial.arm.slice(0, -1)}a`,
		)
		if (source === undefined) throw new StudyError('CONFIG', 'Person B has no paired person A.')
		const receipt = (await this.receipts()).find((entry) => entry.trial === source.id)
		if (receipt?.status !== 'sealed') return undefined
		await this.#verify(source.id)
		const result = await readStudyResult(join(this.#directory, source.id))
		if (result.status !== 'sealed') return undefined
		const evidence = await collectStudyEvidence(result)
		const rows = evidence[source.id] ?? []
		return new Map(
			rows.flatMap((row) =>
				row.event === 'initial' && isDecisionStudyResult(row.value) ? [[row.goal, row.value]] : [],
			),
		)
	}

	async #retain(
		trial: StudyTrial,
		cases: readonly string[],
		result: StudySealedResult,
	): Promise<void> {
		const evidence = await collectStudyEvidence(result)
		const timings = Object.values(evidence)
			.flat()
			.flatMap((row) =>
				row.event === 'timing' && isRecord(row.value) && typeof row.value.automatic === 'number'
					? [row.value.automatic]
					: [],
			)
		const observations = result.attempts.flatMap((attempt) => attempt.observations)
		const usage = observations.flatMap((observation) => observation.usage)
		const rows = Object.values(evidence).flat()
		const requestRows = rows.filter((row) => row.event === 'request')
		const initialCalls = requestRows.filter((row) => {
			const initial = rows.findIndex(
				(entry) => entry.goal === row.goal && entry.event === 'initial',
			)
			return initial >= 0 && rows.indexOf(row) < initial
		}).length
		await this.#write({
			trial: trial.id,
			arm: trial.arm,
			scenario: trial.scenario,
			cases,
			status: 'sealed',
			seal: result.seal.id,
			duration: result.attempts.reduce((sum, attempt) => sum + attempt.duration, 0),
			failures:
				result.attempts.filter((attempt) => attempt.failure !== undefined).length +
				observations.filter((observation) => observation.failure !== undefined).length,
			operational: valueToWire({
				automatic: timings.length === 0 ? null : summarizeDecisionStudyTiming(timings),
				timings,
				usage,
				initialCalls,
				continuationCalls: requestRows.length - initialCalls,
				roundTimings: rows.flatMap((row) =>
					row.event === 'trace' &&
					isRecord(row.value) &&
					isRecord(row.value.timing) &&
					typeof row.value.timing.round === 'number'
						? [row.value.timing.round]
						: [],
				),
				extraTimings: rows.flatMap((row) =>
					row.event === 'trace' &&
					isRecord(row.value) &&
					isRecord(row.value.timing) &&
					typeof row.value.timing.extra === 'number'
						? [row.value.timing.extra]
						: [],
				),
				calls: usage.reduce((sum, item) => sum + item.calls, 0),
				bytes: usage.every((item) => item.bytes !== undefined)
					? usage.reduce((sum, item) => sum + (item.bytes ?? 0), 0)
					: null,
				tokens: usage.every((item) => item.tokens !== undefined)
					? usage.reduce((sum, item) => sum + (item.tokens ?? 0), 0)
					: null,
				custodyBytes: result.seal.files.reduce((sum, file) => sum + file.bytes, 0),
			}),
		})
	}

	async #write(receipt: DecisionStudyReceipt): Promise<void> {
		await writeStudyBytes(
			join(this.#directory, `${receipt.trial}.json`),
			encodeStudyJSON(valueToWire(receipt)),
		)
		await appendFile(
			join(this.#directory, 'journal.jsonl'),
			`${JSON.stringify({ event: 'terminal', ...receipt })}\n`,
		)
	}

	async #verify(id: string): Promise<void> {
		const receipt = (await this.receipts()).find((entry) => entry.trial === id)
		if (receipt?.status !== 'sealed') return
		const result = await readStudyResult(join(this.#directory, id))
		if (result.status !== 'sealed' || receipt.seal !== result.seal.id)
			throw new StudyError('CUSTODY', 'The completed trial differs from its immutable receipt.')
	}
}

/** Checks the declared receipt fields before they influence resume. */
export function isDecisionStudyReceipt(value: unknown): value is DecisionStudyReceipt {
	return (
		isRecord(value) &&
		isString(value.trial) &&
		isString(value.arm) &&
		isString(value.scenario) &&
		arrayOf(isString)(value.cases) &&
		['sealed', 'interrupted', 'unexecuted'].includes(String(value.status)) &&
		typeof value.duration === 'number' &&
		typeof value.failures === 'number' &&
		(value.seal === undefined || isString(value.seal))
	)
}

/** Checks a retained model result against its published contract. */
export function isDecisionStudyResult(value: unknown): value is DecisionModelResult {
	return decisionModelResultContract.is(value)
}

/** Splits each population into bounded scenarios without merging denominators. */
export function buildDecisionStudyScenarios(messages: readonly DecisionStudyMessage[]) {
	return ['main', 'outside', 'challenge'].flatMap((population) => {
		const members = messages.filter((entry) => entry.population === population)
		return Array.from({ length: Math.ceil(members.length / 30) }, (_, batch) => ({
			id: `${population}-${batch + 1}`,
			goals: members
				.slice(batch * 30, (batch + 1) * 30)
				.map((entry) => ({ id: entry.truth.id, input: entry.message })),
		}))
	})
}

/** Bounds each request and its complete enclosing selected trial. */
export const DECISION_STUDY_BOUNDS = Object.freeze({
	request: Object.freeze({ duration: 180000, calls: 1, tokens: 8192, bytes: 1048576 }),
	goal: Object.freeze({ duration: 1080000, calls: 6, tokens: 49152, bytes: 8388608 }),
	trial: Object.freeze({ duration: 32400000, calls: 180, tokens: 1474560, bytes: 268435456 }),
	series: Object.freeze({ duration: 32400000, calls: 180, tokens: 1474560, bytes: 536870912 }),
})

/** Freezes recipe-stratified paired percentile intervals before any quality opens. */
export const DECISION_STUDY_RESAMPLING = Object.freeze({
	seed: 1295201842,
	count: 10000,
	method: 'recipe-stratified-paired-percentile-95',
})

/** Declares the nonscalar comparison used for both frozen controls. */
export const DECISION_STUDY_BAR =
	'Under person A, the model beats a control when direct or within-one-round correctness improves with paired 95% lower bound above zero, the other is no more than one percentage point lower, the paired 95% upper bound on extra wrong decisions is at most half a percentage point, and median complete automatic decide is at most 2 seconds. Otherwise state the trade and name no winner.'

/** Holds paired outcomes for one main-population case. */
export interface DecisionStudyPair {
	readonly id: string
	readonly recipe: string
	readonly model: { readonly direct: number; readonly round: number; readonly wrong: number }
	readonly control: { readonly direct: number; readonly round: number; readonly wrong: number }
}

/** Holds fractional paired effects and their percentile interval. */
export interface DecisionStudyInterval {
	readonly point: number
	readonly lower: number
	readonly upper: number
}

/** Owns the fixed xorshift32 sequence for one independent resampling call. */
export class DecisionStudyRandom {
	#state = DECISION_STUDY_RESAMPLING.seed

	next(size: number): number {
		this.#state ^= this.#state << 13
		this.#state ^= this.#state >>> 17
		this.#state ^= this.#state << 5
		return Math.floor(((this.#state >>> 0) / 4294967296) * size)
	}
}

/** Resamples case pairs together within each recipe, using one frozen seed and count. */
export function computeDecisionStudyIntervals(
	pairs: readonly DecisionStudyPair[],
): Readonly<Record<'direct' | 'round' | 'wrong', DecisionStudyInterval>> {
	if (pairs.length === 0 || new Set(pairs.map((pair) => pair.id)).size !== pairs.length)
		throw new StudyError('CONFIG', 'Supply nonempty unique case pairs.')
	const strata = [...new Set(pairs.map((pair) => pair.recipe))]
		.sort()
		.map((recipe) =>
			pairs
				.filter((pair) => pair.recipe === recipe)
				.toSorted((left, right) => left.id.localeCompare(right.id)),
		)
	const random = new DecisionStudyRandom()
	const samples = Array.from({ length: DECISION_STUDY_RESAMPLING.count }, () => {
		const selected = strata.flatMap((stratum) =>
			Array.from({ length: stratum.length }, () => {
				const pair = stratum[random.next(stratum.length)]
				if (pair === undefined)
					throw new StudyError('FAULT', 'The frozen resampling selected no pair.')
				return pair
			}),
		)
		return {
			direct:
				selected.reduce((sum, pair) => sum + pair.model.direct - pair.control.direct, 0) /
				pairs.length,
			round:
				selected.reduce((sum, pair) => sum + pair.model.round - pair.control.round, 0) /
				pairs.length,
			wrong:
				selected.reduce((sum, pair) => sum + pair.model.wrong - pair.control.wrong, 0) /
				pairs.length,
		}
	})
	return {
		direct: readDecisionStudyInterval(
			samples.map((sample) => sample.direct),
			pairs.reduce((sum, pair) => sum + pair.model.direct - pair.control.direct, 0) / pairs.length,
		),
		round: readDecisionStudyInterval(
			samples.map((sample) => sample.round),
			pairs.reduce((sum, pair) => sum + pair.model.round - pair.control.round, 0) / pairs.length,
		),
		wrong: readDecisionStudyInterval(
			samples.map((sample) => sample.wrong),
			pairs.reduce((sum, pair) => sum + pair.model.wrong - pair.control.wrong, 0) / pairs.length,
		),
	}
}

/** Selects the declared equal-tail percentile interval without inspecting whether it passes. */
export function readDecisionStudyInterval(
	samples: readonly number[],
	point: number,
): DecisionStudyInterval {
	const sorted = samples.toSorted((left, right) => left - right)
	const lower = sorted[Math.floor(sorted.length * 0.025)]
	const upper = sorted[Math.ceil(sorted.length * 0.975) - 1]
	if (lower === undefined || upper === undefined)
		throw new StudyError('CONFIG', 'Supply resampling results.')
	return { point, lower, upper }
}

/** Applies the predeclared comparison in fractions and complete-decide milliseconds. */
export function meetsDecisionStudyBar(
	intervals: Readonly<Record<'direct' | 'round' | 'wrong', DecisionStudyInterval>>,
	median: number,
): boolean {
	return (
		((intervals.direct.lower > 0 && intervals.round.point >= -0.01) ||
			(intervals.round.lower > 0 && intervals.direct.point >= -0.01)) &&
		intervals.wrong.upper <= 0.005 &&
		median <= 2000
	)
}

/** Reports automatic decide timing with nearest-rank p95 and an unrounded maximum. */
export function summarizeDecisionStudyTiming(values: readonly number[]): JSONValue {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value) || value < 0))
		throw new StudyError('CONFIG', 'Supply finite nonnegative complete-decide timings.')
	const sorted = values.toSorted((left, right) => left - right)
	const low = sorted[Math.floor((sorted.length - 1) / 2)]
	const high = sorted[Math.floor(sorted.length / 2)]
	if (low === undefined || high === undefined) throw new StudyError('CONFIG', 'Supply timings.')
	return {
		count: sorted.length,
		median: (low + high) / 2,
		p95: sorted[Math.ceil(sorted.length * 0.95) - 1] ?? high,
		maximum: sorted.at(-1) ?? high,
	}
}

/** Describes the frozen rule's exports without importing or rewriting its module. */
export interface DecisionStudyRule {
	readonly decide: (text: string, recipes: readonly unknown[], vocabulary: JSONValue) => unknown
	readonly read: (text: string) => unknown
	readonly assign: (reading: unknown, recipe: unknown, vocabulary: JSONValue) => unknown
	readonly gate: (assignment: unknown, recipe: unknown) => unknown
}

/** Loads the frozen plain rule by its declared path and validates every required export. */
export async function loadDecisionStudyRule(path: string): Promise<DecisionStudyRule> {
	const module: unknown = await import(pathToFileURL(path).href)
	if (!isDecisionStudyRule(module))
		throw new StudyError('CONFIG', 'The plain rule needs decide, read, assign, and gate exports.')
	return module
}

/** Checks the foreign control's callable module contract. */
export function isDecisionStudyRule(value: unknown): value is DecisionStudyRule {
	return (
		isRecord(value) &&
		typeof value.decide === 'function' &&
		typeof value.read === 'function' &&
		typeof value.assign === 'function' &&
		typeof value.gate === 'function'
	)
}

/** Supplies inert hand replies at the external reader boundary without any network request. */
export function createDecisionStudyFixtureReader(
	_route: string,
	context: StudyContext,
	goal: string,
): DecisionStudyReaderInterface {
	return {
		async read(request) {
			await context.evidence.append({
				event: 'hand-request',
				goal,
				value: valueToWire({ system: request.system, user: request.user, schema: request.schema }),
			})
			const reply =
				isRecord(request.schema.properties) && Object.hasOwn(request.schema.properties, 'recipe')
					? '{"recipe":"loan"}'
					: '{"amount":50000,"income":120000,"years":null,"collateral":null}'
			await context.evidence.append({ event: 'hand-response', goal, value: reply })
			return reply
		},
		check() {
			context.signal.throwIfAborted()
		},
		close() {
			return Promise.resolve()
		},
	}
}

/** Builds fresh hand messages for process proofs, never from a study population. */
export function createDecisionStudyHandPlan(): DecisionStudyPlan {
	const recipe = createRecipe({
		id: 'loan',
		name: 'Hand loan',
		words: ['loan'],
		shape: objectShape({
			amount: numberShape({ min: 1 }),
			income: numberShape({ min: 0 }),
			years: numberShape({ min: 0 }),
		}),
		rules: [createRestriction('history', [createAtom('years', 'below', 2)], 'Two years required.')],
		total: 'amount',
		limit: 1000000,
	})
	return {
		id: 'hand',
		recipes: [recipe],
		identity: { population: 'hand-only' },
		messages: [
			{
				truth: { id: 'hand', recipe, subject: { amount: 50000, income: 120000, years: 3 } },
				message: 'loan: amount 50000, income 120000',
				population: 'outside',
				metadata: {},
			},
		],
	}
}

/** Keeps fixed warm-up messages separate from every scored population and timing bar. */
export function createDecisionStudyWarmupPlan(): DecisionStudyPlan {
	const hand = createDecisionStudyHandPlan()
	const entry = hand.messages[0]
	if (entry === undefined) throw new StudyError('CONFIG', 'The hand fixture is missing.')
	return {
		...hand,
		id: 'warmup',
		messages: [
			{
				...entry,
				population: 'main',
				metadata: { outcome: 'approved' },
				truth: { ...entry.truth, id: 'hand-fields' },
			},
			{
				...entry,
				population: 'main',
				metadata: { outcome: 'approved' },
				message: 'Please help me.',
				truth: { ...entry.truth, id: 'hand-recipe' },
			},
			{
				...entry,
				population: 'outside',
				message: 'Please review a parking permit.',
				truth: { ...entry.truth, id: 'hand-outside', subject: {} },
			},
		],
	}
}

/** Kills a hand reader mid-trial and proves immutable sealed bytes survive process resume. */
export function stopDecisionStudyProcess(pid: number): readonly number[] {
	if (!Number.isSafeInteger(pid) || pid <= 1 || pid === process.pid)
		throw new StudyError('CONFIG', 'Use only the recorded child pid.')
	if (process.platform !== 'win32') {
		process.kill(pid, 'SIGKILL')
		return [pid]
	}
	const rows = spawnSync(
		'powershell.exe',
		[
			'-NoProfile',
			'-Command',
			'Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress',
		],
		{ encoding: 'utf8', windowsHide: true },
	)
	if (rows.status !== 0) throw new StudyError('FAULT', 'Cannot list the owned process tree.')
	const parsed = parseJSON(rows.stdout)
	if (!Array.isArray(parsed)) throw new StudyError('FAULT', 'Invalid process inventory.')
	const ids = new Set([pid])
	for (const parent of ids) {
		for (const row of parsed) {
			if (isRecord(row) && row.ParentProcessId === parent && typeof row.ProcessId === 'number')
				ids.add(row.ProcessId)
		}
	}
	if (ids.has(1) || ids.has(process.pid))
		throw new StudyError('FAULT', 'The owned tree contains its parent.')
	console.log(JSON.stringify({ event: 'kill', pid, descendants: [...ids] }))
	const killed = spawnSync('taskkill.exe', ['/pid', String(pid), '/T', '/F'], {
		encoding: 'utf8',
		windowsHide: true,
	})
	if (killed.status !== 0)
		throw new StudyError('FAULT', `Cannot terminate the owned tree: ${killed.stderr}`)
	const remaining = spawnSync(
		'powershell.exe',
		[
			'-NoProfile',
			'-Command',
			`Get-Process -Id ${[...ids].join(',')} -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id`,
		],
		{ encoding: 'utf8', windowsHide: true },
	)
	if (remaining.stdout.trim().length > 0)
		throw new StudyError('FAULT', `Owned descendants remain: ${remaining.stdout}`)
	return [...ids]
}

/** Kills a hand reader mid-trial and proves immutable sealed bytes survive process resume. */
export async function proveDecisionStudyResume(directory: string): Promise<JSONValue> {
	const entry = join(process.cwd(), 'tmp/m3-integrate/hand.ts')
	const implementation = Object.fromEntries(
		await Promise.all(
			[
				'tests/setupStudy.ts',
				'tmp/m3-integrate/hand.ts',
				'tmp/m3-integrate/HandReader.ts',
				'dist/src/core/index.js',
			].map(async (path) => [path, hashStudyBytes(await readFile(path))]),
		),
	)
	const child = spawn(process.execPath, [entry, directory, '--hold'], {
		windowsHide: true,
		stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
	})
	const errors: string[] = []
	child.stderr?.on('data', (chunk: Buffer) => errors.push(chunk.toString('utf8')))
	const exit = once(child, 'exit')
	try {
		const [message] = await once(child, 'message', { signal: AbortSignal.timeout(20000) })
		if (!isRecord(message) || message.event !== 'held' || message.pid !== child.pid)
			throw new StudyError('FAULT', 'The hand child did not name its interrupted boundary.')
		const run = new DecisionStudyRun(directory, createDecisionStudyHandPlan())
		const receipts = await run.receipts()
		const before: Array<{ readonly path: string; readonly digest: string }> = []
		for (const receipt of receipts) {
			if (receipt.status !== 'sealed') continue
			const result = await readStudyResult(join(directory, receipt.trial))
			if (result.status !== 'sealed')
				throw new StudyError('CUSTODY', 'Expected a completed hand trial.')
			for (const path of [
				join(result.directory, 'seal.json'),
				join(directory, `${receipt.trial}.json`),
			])
				before.push({ path, digest: hashStudyBytes(await readFile(path)) })
			for (const file of result.seal.files) {
				const path = join(result.directory, 'execution', file.path)
				before.push({ path, digest: hashStudyBytes(await readFile(path)) })
			}
		}
		if (before.length === 0) throw new StudyError('FAULT', 'The kill proof needs a sealed prefix.')
		if (child.pid === undefined) throw new StudyError('FAULT', 'The child has no recorded pid.')
		const descendants = stopDecisionStudyProcess(child.pid)
		await exit
		const resumed = spawn(process.execPath, [entry, directory], {
			windowsHide: true,
			stdio: ['ignore', 'pipe', 'pipe'],
		})
		resumed.stderr?.on('data', (chunk: Buffer) => errors.push(chunk.toString('utf8')))
		const [code] = await once(resumed, 'exit', { signal: AbortSignal.timeout(30000) }).finally(
			() => {
				if (resumed.pid !== undefined && resumed.exitCode === null && resumed.signalCode === null)
					stopDecisionStudyProcess(resumed.pid)
			},
		)
		if (code !== 0) throw new StudyError('FAULT', `Resume exited ${code}: ${errors.join('')}`)
		const after = await Promise.all(
			before.map(async (file) => ({
				path: file.path,
				digest: hashStudyBytes(await readFile(file.path)),
			})),
		)
		if (JSON.stringify(before) !== JSON.stringify(after))
			throw new StudyError('CUSTODY', 'Resume rewrote a sealed trial.')
		return valueToWire({
			implementation,
			pid: child.pid,
			descendants,
			killed: true,
			resumed: code,
			before,
			after,
			receipts: await run.receipts(),
		})
	} finally {
		if (child.exitCode === null && child.signalCode === null) {
			if (child.pid !== undefined) stopDecisionStudyProcess(child.pid)
			await exit
		}
	}
}

/** Adapts shape-owned required flags and defaults to the frozen rule's legacy inputs. */
export function buildDecisionStudyLegacy(recipe: DecisionModelRecipe): unknown {
	const compiled = compileDecisionModelRecipe(recipe)
	return {
		...compiled,
		mappings: compiled.mappings.map((mapping) => ({
			...mapping,
			required: recipe.shape.properties[mapping.entity]?.category !== 'optional',
		})),
		defaults: Object.entries(recipe.shape.properties).flatMap(([field, shape]) =>
			shape.category === 'optional' && shape.default !== undefined
				? [{ field, value: shape.default }]
				: [],
		),
	}
}

/** Executes the frozen control's subject through the same program and reached-fault questions. */
export function executeDecisionStudySubject(
	message: string,
	recipe: DecisionModelRecipe,
	subject: JSONRecord,
	asks: readonly string[],
	answers: JSONRecord = {},
): DecisionModelResult {
	const program = createProgram(
		buildProgramDefinition(recipe.id, recipe.name, recipe.qualification, recipe.rating, {
			shape: recipe.shape,
			authority: recipe.authority,
		}),
	)
	try {
		const result = program.execute(subject)
		const compiled = compileDecisionModelRecipe(recipe)
		const questions = [
			...asks.map((field) => ({
				field,
				question: `Supply ${field}.`,
				candidates: [],
				required: true,
			})),
			...buildDecisionModelQuestions(compiled, result.faults).filter(
				(question) =>
					!asks.includes(
						typeof question.field === 'string' ? question.field : question.field.join('.'),
					),
			),
		]
		const projected = projectProgramResult(result)
		if (projected === undefined)
			throw new StudyError('FAULT', 'The plain program has no JSON projection.')
		return {
			status:
				questions.length > 0
					? 'asked'
					: result.success && result.decision !== undefined
						? 'decided'
						: 'undecided',
			message,
			recipe: recipe.id,
			answers,
			basis: Object.entries(subject).map(([name, value]) => ({
				name,
				value,
				confidence: 1,
				provenance: {
					category: Object.hasOwn(answers, name) ? 'subject' : 'extracted',
					detail: 'plain-rule',
				},
			})),
			questions,
			reasons: buildDecisionModelReasons(result, result.faults),
			...(questions.length === 0 && result.success && result.decision !== undefined
				? { decision: result.decision }
				: {}),
			result: projected,
		}
	} finally {
		program.destroy()
	}
}

/** Validates the frozen rule's subject and asks before executing them. */
export function readDecisionStudyRule(value: unknown): {
	readonly subject: JSONRecord
	readonly asks: readonly string[]
} {
	if (!isRecord(value) || !isBoundedJSONRecord(value.subject) || !arrayOf(isString)(value.asks))
		throw new StudyError('CONFIG', 'The frozen plain rule returned an invalid subject or asks.')
	return { subject: value.subject, asks: value.asks }
}

/** Preserves the frozen rule on every control round and validates answers through the model. */
export class DecisionStudyPlain {
	readonly #recipes: readonly DecisionModelRecipe[]
	readonly #rule: DecisionStudyRule
	readonly #vocabulary: JSONValue
	readonly #model: DecisionModelInterface

	constructor(
		recipes: readonly DecisionModelRecipe[],
		rule: DecisionStudyRule,
		vocabulary: JSONValue,
	) {
		this.#recipes = recipes
		this.#rule = rule
		this.#vocabulary = vocabulary
		this.#model = createDecisionModel({ recipes })
	}

	async decide(message: unknown, selection?: DecisionModelSelection): Promise<DecisionModelResult> {
		if (typeof message !== 'string') throw new StudyError('CONFIG', 'Supply a text message.')
		if (selection?.recipe === 'none') return this.#model.decide(message, selection)
		const chosen =
			selection === undefined
				? this.#rule.decide(message, this.#recipes.map(buildDecisionStudyLegacy), this.#vocabulary)
				: { recipe: selection.recipe }
		const recipe = isRecord(chosen)
			? this.#recipes.find((entry) => entry.id === chosen.recipe)
			: undefined
		if (recipe === undefined)
			return {
				status: 'asked',
				message,
				answers: {},
				basis: [],
				reasons: ['Choose a recipe.'],
				questions: [
					{
						field: 'recipe',
						question: 'Which recipe?',
						candidates: [...this.#recipes.map((entry) => entry.id), 'none'],
						required: true,
					},
				],
			}
		const legacy = buildDecisionStudyLegacy(recipe)
		const retained = readDecisionStudyRule(
			selection === undefined
				? chosen
				: this.#rule.gate(
						this.#rule.assign(this.#rule.read(message), legacy, this.#vocabulary),
						legacy,
					),
		)
		return executeDecisionStudySubject(message, recipe, retained.subject, retained.asks)
	}

	async answer(held: unknown, answers: unknown): Promise<DecisionModelResult> {
		if (!isRecord(held) || !isBoundedJSONRecord(answers))
			throw new StudyError('CONFIG', 'Supply a held result and answer record.')
		const validated = await this.#model.answer(held, answers)
		const recipe = this.#recipes.find((entry) => entry.id === held.recipe)
		if (
			recipe === undefined ||
			!Array.isArray(held.basis) ||
			!Array.isArray(held.questions) ||
			typeof held.message !== 'string'
		)
			throw new StudyError('CONFIG', 'The control continuation requires a selected recipe.')
		const subject = Object.fromEntries(
			held.basis.flatMap((entry: unknown) =>
				isRecord(entry) && isString(entry.name) ? [[entry.name, entry.value]] : [],
			),
		)
		if (!isBoundedJSONRecord(subject))
			throw new StudyError('CONFIG', 'The control basis is not JSON.')
		const asks = held.questions.flatMap((question: unknown) =>
			isRecord(question) && isString(question.field) && !Object.hasOwn(answers, question.field)
				? [question.field]
				: [],
		)
		if (validated.message === '') return validated
		return executeDecisionStudySubject(held.message, recipe, { ...subject, ...answers }, asks, {
			...validated.answers,
		})
	}

	destroy(): void {
		this.#model.destroy()
	}
}

/** Opens one declared arm without copying simulator truth into goal input. */
export class DecisionStudyDriver implements StudyDriverInterface {
	readonly #options: DecisionStudyDriverOptions

	constructor(options: DecisionStudyDriverOptions) {
		this.#options = options
	}

	async open(trial: StudyTrial, signal: AbortSignal): Promise<StudySessionInterface> {
		signal.throwIfAborted()
		if (!DECISION_STUDY_ARMS.map((arm) => arm.replace('/', '-').toLowerCase()).includes(trial.arm))
			throw new StudyError('CONFIG', 'Select a declared decision-study arm.')
		const record = this.#options.recorded
		if (record === undefined) return new DecisionStudySession(this.#options, trial.arm)
		const file = await open(record.destination.path, 'wx')
		const sink = new StudyExchangeSink({ file, record: record.destination.declaration.record })
		await sink.append(record.destination.declaration)
		return new DecisionStudyRecordedSession(this.#options, trial.arm, sink)
	}
}

/** Keeps transport preflight, goal binding, postflight and sidecar custody in one trial lifetime. */
export class DecisionStudyRecordedSession implements StudySessionInterface {
	readonly #transport: StudyOllamaTransport
	readonly #sink: StudyExchangeSinkInterface
	readonly #session: DecisionStudySession
	readonly #goals: readonly string[]
	#verified = false

	constructor(options: DecisionStudyDriverOptions, arm: string, sink: StudyExchangeSinkInterface) {
		const record = options.recorded
		if (record === undefined) throw new StudyError('CONFIG', 'Supply recording custody.')
		assertDecisionStudyEndpoint(record.transport.url)
		this.#sink = sink
		this.#goals = record.destination.declaration.goals
		this.#transport = new StudyOllamaTransport({ ...record.transport, exchanges: sink })
		this.#session = new DecisionStudySession(
			{
				...options,
				reader: (_route, context, goal) =>
					new DecisionStudyReader(
						{ transport: record.transport, model: record.model, instance: this.#transport },
						context,
						goal,
					),
			},
			arm,
		)
	}

	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		this.#transport.prepare({ goal: goal.id, context, checkpoint: undefined })
		try {
			if (!this.#verified) {
				await this.#transport.verify()
				this.#verified = true
			}
			const result = await this.#session.execute(goal, context)
			this.#transport.check()
			if (goal.id === this.#goals.at(-1)) await this.#transport.verify()
			return result
		} finally {
			this.#transport.clear()
		}
	}

	async close(): Promise<void> {
		try {
			await this.#transport.close()
		} finally {
			await this.#sink.close()
		}
	}
}

/** Executes hand or frozen messages through the real model and person continuations. */
export class DecisionStudySession implements StudySessionInterface {
	readonly #options: DecisionStudyDriverOptions
	readonly #arm: string

	constructor(options: DecisionStudyDriverOptions, arm: string) {
		this.#options = options
		this.#arm = arm
	}

	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		const entry = this.#options.messages.find((message) => message.truth.id === goal.id)
		if (entry === undefined || goal.input !== entry.message)
			throw new StudyError('CONFIG', 'The goal differs from its frozen message.')
		const route = this.#arm.slice(0, -2)
		const person = this.#arm.endsWith('-a') ? 'A' : 'B'
		const reader =
			route === 'interpret' || route === 'plain'
				? undefined
				: this.#options.reader?.(route, context, goal.id)
		if (route !== 'interpret' && route !== 'plain' && reader === undefined)
			throw new StudyError('CONFIG', 'Supply the declared reader.')
		if (route === 'plain' && this.#options.plain === undefined)
			throw new StudyError('CONFIG', 'Supply the frozen plain-rule adapter.')
		const model =
			route === 'plain' && this.#options.plain !== undefined
				? new DecisionStudyPlain(
						this.#options.recipes,
						this.#options.plain.rule,
						this.#options.plain.vocabulary,
					)
				: createDecisionModel({
						recipes: this.#options.recipes,
						...(reader === undefined ? {} : { reader: reader.read.bind(reader) }),
					})
		try {
			const started = performance.now()
			const shared = this.#options.initial.get(entry.truth.id)
			if (person === 'B' && shared === undefined)
				throw new StudyError('CONFIG', 'Person B requires the sealed initial exchange.')
			const initial = shared ?? (await model.decide(entry.message))
			const automatic = performance.now() - started
			reader?.check()
			await context.evidence.append({
				event: 'timing',
				goal: goal.id,
				value: shared === undefined ? { automatic } : { shared: true },
			})
			await context.evidence.append({
				event: 'initial',
				goal: goal.id,
				value: valueToWire(initial),
			})
			const trace = await continueDecisionStudy(model, initial, entry.truth, {
				person,
				outside: entry.population === 'outside',
			})
			reader?.check()
			const value = valueToWire({
				...entry.metadata,
				...trace,
				arm: this.#arm,
				population: entry.population,
				display: initial.basis.map((basis) => ({
					...basis,
					description: findFieldDescription(entry.truth.recipe.shape, basis.name),
				})),
				timing: {
					...trace.timing,
					...(shared === undefined ? { automatic } : {}),
					shared: shared !== undefined,
				},
			})
			await context.evidence.append({ event: 'trace', goal: goal.id, value })
			return { value, partial: false }
		} finally {
			model.destroy()
			await reader?.close()
		}
	}

	close(): Promise<void> {
		return Promise.resolve()
	}
}

/** Builds the complete declared arm order for independently sealed trial selections. */
export function buildDecisionStudyDefinition(scenarios: readonly string[]): StudyDefinition {
	const arms = DECISION_STUDY_ARMS.map((arm) => arm.replace('/', '-').toLowerCase())
	return {
		name: 'decision',
		version: 'm3',
		question: 'Does the frozen decision model meet its declared correctness and cost bars?',
		purpose: 'mechanism',
		driver: 'decision',
		arms,
		scenarios,
		order: [arms],
		retries: 0,
		rubric: 'decision',
	}
}

/** Supplies pinned Study transport settings for the model reader. */
export interface DecisionStudyReaderOptions {
	readonly transport: StudyOllamaTransportOptions
	readonly model: string
	readonly instance?: StudyOllamaTransport
}

/** Records exact Ollama requests while delegating bounds and custody to Study. */
export class DecisionStudyReader {
	readonly #transport: StudyOllamaTransport
	readonly #model: string
	readonly #url: string
	readonly #context: StudyContext
	readonly #goal: string
	readonly #shared: boolean

	constructor(options: DecisionStudyReaderOptions, context: StudyContext, goal: string) {
		assertDecisionStudyEndpoint(options.transport.url)
		this.#transport = options.instance ?? new StudyOllamaTransport(options.transport)
		this.#shared = options.instance !== undefined
		this.#model = options.model
		this.#url = options.transport.url
		this.#context = context
		this.#goal = goal
		if (!this.#shared) this.#transport.prepare({ goal, context, checkpoint: undefined })
	}

	async read(request: DecisionModelReaderRequest): Promise<string> {
		const body = JSON.stringify({
			model: this.#model,
			messages: [
				{ role: 'system', content: request.system },
				{ role: 'user', content: request.user },
			],
			stream: true,
			keep_alive: '5m',
			think: false,
			truncate: false,
			options: { temperature: 0, seed: 0, num_predict: 256, num_ctx: 4096 },
			format: request.schema,
		})
		await this.#context.evidence.append({ event: 'request', goal: this.#goal, value: body })
		const response = await this.#transport.fetch('agent', `${this.#url}/api/chat`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body,
			...(request.signal === undefined ? {} : { signal: request.signal }),
		})
		const raw = await response.text()
		await this.#context.evidence.append({
			event: 'response',
			goal: this.#goal,
			value: { status: response.status, raw },
		})
		return readDecisionStudyReply(raw)
	}

	check(): void {
		this.#transport.check()
	}

	async close(): Promise<void> {
		if (!this.#shared) await this.#transport.close()
	}
}

/** Builds the frozen request policy that produced the historical reader replies. */
export function buildDecisionStudyTransport(
	provider: DecisionStudyProvider,
	route: string,
	signal: AbortSignal,
): StudyOllamaTransportOptions {
	assertDecisionStudyEndpoint(provider.url)
	const model = provider.models[route]
	if (model === undefined) throw new StudyError('CONFIG', `No pinned model for ${route}.`)
	return {
		url: provider.url,
		models: { reader: model },
		signal,
		room: { context: 4096, safety: 128 },
		limit: { duration: 180000, bytes: 1048576 },
		roles: {
			agent: {
				model: model.name,
				options: { temperature: 0, seed: 0, num_predict: 256, num_ctx: 4096 },
				think: false,
				strict: false,
				length: false,
			},
		},
		metadata: { calls: 8, bytes: 1048576, duration: 30000 },
		observe: true,
		timing: () => undefined,
		...(provider.fetch === undefined ? {} : { fetch: provider.fetch }),
	}
}

/** Supplies a protocol-faithful in-memory Ollama peer for recorded hand-message tests. */
export function createDecisionStudyProtocolProvider(): DecisionStudyProvider {
	return {
		url: 'http://127.0.0.1:11435',
		version: '0.40.14',
		models: {
			'2b': { name: 'hand-2b', digest: 'a'.repeat(64) },
			'4b': { name: 'hand-4b', digest: 'b'.repeat(64) },
		},
		fetch: async (_role, input, init) => {
			const url = String(input)
			if (url.endsWith('/api/version')) return Response.json({ version: '0.40.14' })
			if (url.endsWith('/api/tags'))
				return Response.json({
					models: [
						{ name: 'hand-2b', digest: 'a'.repeat(64) },
						{ name: 'hand-4b', digest: 'b'.repeat(64) },
					],
				})
			if (url.endsWith('/api/show'))
				return Response.json({
					model_info: { 'general.architecture': 'qwen3', 'qwen3.context_length': 131072 },
				})
			if (url !== 'http://127.0.0.1:11435/api/chat' || typeof init?.body !== 'string')
				throw new Error('Unexpected fixture request.')
			const request = parseJSON(init.body)
			if (!isRecord(request) || !isRecord(request.format) || !isRecord(request.format.properties))
				throw new Error('Expected structured chat.')
			const values: JSONRecord = { amount: 50000, income: 120000, years: null }
			const content = Object.hasOwn(request.format.properties, 'recipe')
				? { recipe: 'loan' }
				: Object.fromEntries(
						Object.keys(request.format.properties).map((key) => [key, values[key] ?? null]),
					)
			return new Response(
				`${JSON.stringify({ model: request.model, message: { role: 'assistant', content: JSON.stringify(content) }, done: true, done_reason: 'stop', prompt_eval_count: 32, eval_count: 12 })}\n`,
				{ headers: { 'content-type': 'application/x-ndjson' } },
			)
		},
	}
}

/** Reads the concatenated content of complete Ollama stream rows. */
export function readDecisionStudyReply(raw: string): string {
	const rows = raw
		.split('\n')
		.filter((line) => line.length > 0)
		.map((line) => parseJSON(line))
	const terminal = rows.at(-1)
	if (!isRecord(terminal) || terminal.done !== true)
		throw new StudyError('FAULT', 'The daemon response has no terminal row.')
	return rows
		.map((row) => {
			if (!isRecord(row) || !isRecord(row.message) || !isString(row.message.content))
				throw new StudyError('FAULT', 'The daemon response has no message content.')
			return row.message.content
		})
		.join('')
}

/** Returns only operational progress, never any retained product or truth. */
export function readDecisionStudyCheckpoint(
	completed: readonly string[],
	interrupted: readonly string[],
	scheduled: readonly string[],
	identity: JSONValue,
): JSONValue {
	return valueToWire({
		completed,
		interrupted,
		unexecuted: scheduled.filter((id) => !completed.includes(id) && !interrupted.includes(id)),
		identity,
	})
}

/** Refuses any daemon origin except the dedicated study daemon. */
export function assertDecisionStudyEndpoint(endpoint: string): void {
	if (endpoint !== 'http://127.0.0.1:11435')
		throw new Error('Use the dedicated daemon at http://127.0.0.1:11435.')
}

/** Collects only asked fields and, for person B, displayed incorrect fields. */
export function buildDecisionStudyAnswers(
	held: DecisionModelResult,
	truth: DecisionStudyCase,
	person: 'A' | 'B',
): JSONRecord {
	const asked = held.questions.flatMap((question) =>
		typeof question.field === 'string' && Object.hasOwn(truth.subject, question.field)
			? [question.field]
			: [],
	)
	const corrections =
		person === 'B'
			? held.basis
					.filter(
						(entry) =>
							Object.hasOwn(truth.recipe.shape.properties, entry.name) &&
							Object.hasOwn(truth.subject, entry.name) &&
							JSON.stringify(entry.value) !== JSON.stringify(truth.subject[entry.name]),
					)
					.map((entry) => entry.name)
			: []
	return Object.fromEntries(
		[...new Set([...asked, ...corrections])].flatMap((field) => {
			const value = truth.subject[field]
			return value === undefined ? [] : [[field, value]]
		}),
	)
}

/** Drives the real answer API while keeping the extra round separate. */
export async function continueDecisionStudy(
	model: Pick<DecisionModelInterface, 'decide' | 'answer'>,
	initial: DecisionModelResult,
	truth: DecisionStudyCase,
	options: DecisionStudyPerson,
): Promise<DecisionStudyTrace> {
	const base = {
		truth,
		initial,
		invented: initial.basis
			.filter(
				(entry) =>
					Object.hasOwn(truth.recipe.shape.properties, entry.name) &&
					!Object.hasOwn(truth.subject, entry.name),
			)
			.map((entry) => entry.name),
		timing: {},
	}
	if (initial.status !== 'asked') return base
	const started = performance.now()
	if (options.outside || initial.questions.some((question) => question.field === 'recipe')) {
		const selection = options.outside ? 'none' : truth.recipe.id
		const final = await model.decide(initial.message, { recipe: selection })
		const round = performance.now() - started
		if (final.status !== 'asked' || options.outside)
			return { ...base, selection, final, timing: { round } }
		const extraAnswers = buildDecisionStudyAnswers(final, truth, options.person)
		if (Object.keys(extraAnswers).length === 0)
			return { ...base, selection, final, timing: { round } }
		const extraStarted = performance.now()
		const extra = await model.answer(final, extraAnswers)
		return {
			...base,
			selection,
			final,
			extra,
			extraAnswers,
			timing: { round, extra: performance.now() - extraStarted },
		}
	}
	const supplied = buildDecisionStudyAnswers(initial, truth, options.person)
	if (Object.keys(supplied).length === 0) return base
	const final = await model.answer(initial, supplied)
	return { ...base, final, supplied, timing: { round: performance.now() - started } }
}

/** Declares paired reader and control arms before execution. */
export const DECISION_STUDY_ARMS: readonly string[] = Object.freeze([
	'2b/A',
	'2b/B',
	'4b/A',
	'4b/B',
	'interpret/A',
	'interpret/B',
	'plain/A',
	'plain/B',
])
