import type { JSONRecord, JSONValue } from '@orkestrel/contract'
import type { RunInput } from '../tmp/m3-integrate/Runner.ts'
import { PREP_RECIPES } from '../tmp/m3-prep/recipes.ts'
import type { Scorer, ProgressCase, ProgressTrial } from '../tmp/m3-integrate/types.ts'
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
	StudyScenario,
	StudyEvidence,
	StudyUsage,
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
	readStudyProgress,
	valueToWire,
	writeStudyBytes,
} from '@orkestrel/study/server'
import { createHash, randomUUID } from 'node:crypto'
import { spawn, spawnSync } from 'node:child_process'
import { once } from 'node:events'
import { existsSync } from 'node:fs'
import { appendFile, mkdir, open, readFile, stat, writeFile, rename, rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'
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

/** Selects fixed quarter boundaries; a 64-trial arm yields 16, 32, 48, and 64. */
export function buildDecisionStudyQuarters(count: number): readonly number[] {
	return [1, 2, 3, 4].map((quarter) => Math.ceil((count * quarter) / 4))
}

/** Counts the existing category vocabulary and preserves noncategory scorer returns verbatim. */
export function buildDecisionStudyProgressTables(
	rows: readonly ProgressCase[],
): readonly JSONRecord[] {
	return ['main', 'outside', 'challenge'].map((population) => {
		const selected = rows.filter((row) => row.population === population)
		return {
			population,
			count: selected.length,
			operational: selected.filter((row) => row.operational).length,
			failedReplies: selected.filter((row) => row.failed).length,
			categories: Object.fromEntries(
				['direct', 'round', 'wrong', 'unresolved', 'limit'].map((category) => [
					category,
					selected.filter((row) => row.category === category).length,
				]),
			),
			opaque: selected.flatMap((row) => (row.opaque === undefined ? [] : [row.opaque])),
		}
	})
}

/** Selects explicit no-recipe truth for the A continuation. */
export interface DecisionStudyContinuation {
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
	readonly warmup?: { readonly previous: string | null; readonly model: string }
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

/** Pins the preflight daemon version and the served 2b model identity. */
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
	return value.population === 'main' ||
		(value.population === 'challenge' && value.subject !== undefined)
		? valueToWire({
				score: scorer.scoreTrace(value),
				initialScore: scorer.scoreTrace(initialTrace),
				truth: scorer.computeTruth(value.truth),
			})
		: valueToWire(
				scorer.scoreOutside(
					[
						value.initial,
						...(value.final === undefined ? [] : [value.final]),
						...(value.extra === undefined ? [] : [value.extra]),
					],
					value.field,
				),
			)
}

/** Aggregates only main scores, leaving the outside and challenge scorer returns opaque. */
export async function reportDecisionStudy(
	run: DecisionStudyRun,
	plan: DecisionStudyPlan,
	path: string,
): Promise<JSONValue> {
	await run.validate(plan)
	const assessments = await assessDecisionStudy(run, path)
	const results = await run.results()
	const receipts = await run.measure()
	const completeHorizon = await run.complete()
	const swaps = await run.swaps()
	const failures: Array<{
		readonly trial: string
		readonly goal: string
		readonly reason: string
	}> = []
	for (const result of results) {
		const evidence = await collectStudyEvidence(result)
		for (const [trial, entries] of Object.entries(evidence))
			failures.push(
				...entries.flatMap((row) =>
					row.event === 'initial' &&
					isDecisionStudyResult(row.value) &&
					row.value.reader?.status === 'failed'
						? [
								{
									trial,
									goal: row.goal,
									reason: row.value.reader.reason ?? 'Unspecified reader failure.',
								},
							]
						: [],
				),
			)
	}
	const rows: readonly DecisionStudyReportRow[] = plan.messages.flatMap((entry) =>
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
			const readerFailure =
				failures.find(
					(failure) => failure.trial === receipt?.trial && failure.goal === entry.truth.id,
				)?.reason ?? null
			return {
				id: entry.truth.id,
				recipe: entry.truth.recipe.id,
				population: entry.population,
				metadata: entry.metadata,
				arm,
				readerFailure,
				operational:
					judgment === undefined ||
					parsed === undefined ||
					(entry.population === 'outside' && readerFailure !== null) ||
					((entry.population === 'main' ||
						(entry.population === 'challenge' && isBoundedJSONRecord(entry.metadata.subject))) &&
						(output === undefined || !isRecord(output.score))),
				output: parsed === undefined ? null : valueToWire(parsed),
			}
		}),
	)

	const primary = aggregateDecisionStudyPopulation(plan, rows, receipts, false, completeHorizon)
	const allRows = aggregateDecisionStudyPopulation(plan, rows, receipts, true, completeHorizon)
	const bars = primary.bars.map((bar) => {
		const companion = allRows.bars.find(
			(row) => row.arm === bar.arm && row.name === bar.name && row.denominator === bar.denominator,
		)
		const differs = companion?.verdict !== bar.verdict
		return {
			...bar,
			...(bar.name === 'automatic median' ? { swaps } : {}),
			allRows: companion ?? null,
			allRowsVerdict: companion?.verdict ?? 'No reading',
			differs,
			line:
				String(bar.arm) +
				' ' +
				String(bar.name) +
				' (' +
				String(bar.denominator) +
				'): ' +
				String(bar.verdict) +
				'; all rows: ' +
				String(companion?.verdict) +
				(differs ? '; the verdicts differ.' : '.'),
			limits: DECISION_STUDY_LIMITS,
		}
	})
	const comparisons = primary.comparisons.map((row) => {
		const companion = allRows.comparisons.find(
			(entry) => entry.arm === row.arm && entry.control === row.control,
		)
		return {
			...row,
			allRows: companion ?? null,
			differs: companion?.beats !== row.beats,
			line:
				row.arm +
				' versus ' +
				row.control +
				': ' +
				(row.complete ? (row.beats ? 'win' : 'no win') : 'No reading') +
				'; all rows: ' +
				(companion?.complete ? (companion.beats ? 'win' : 'no win') : 'No reading') +
				(companion?.beats !== row.beats ? '; the verdicts differ.' : '.'),
			limits: DECISION_STUDY_LIMITS,
		}
	})
	const writerQuality = plan.recipes.flatMap((recipe) =>
		[
			...new Set(
				plan.messages
					.filter((entry) => entry.population === 'main' && entry.truth.recipe.id === recipe.id)
					.map((entry) => String(entry.metadata.style)),
			),
		].map((style) => ({
			recipe: recipe.id,
			style,
			confirmed: plan.messages.filter(
				(entry) =>
					entry.population === 'main' &&
					entry.truth.recipe.id === recipe.id &&
					String(entry.metadata.style) === style &&
					entry.metadata.confirmed === true,
			).length,
		})),
	)
	const costs = ['main', 'outside', 'challenge'].flatMap((population) =>
		['interpret', 'plain', '2b'].map((route) => {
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
			return {
				population,
				route,
				complete: selected.every(
					(receipt) => receipt.status === 'sealed' && receipt.failures === 0,
				),
				recordedInitial: initial,
				recordedContinuations: a,
				actualRecorded: initial + a,
				missingInterruptedUsage: selected.some((receipt) => receipt.status === 'interrupted'),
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
				scheduled: plan.messages.filter((entry) => entry.population === population).length,
				...Object.fromEntries(
					['timings', 'roundTimings', 'extraTimings', 'choice', 'fill', 'remainder'].map(
						(field) => {
							const values = selected.flatMap((receipt) =>
								isRecord(receipt.operational) && Array.isArray(receipt.operational[field])
									? receipt.operational[field].filter(
											(value: unknown): value is number => typeof value === 'number',
										)
									: [],
							)
							return [field, values.length === 0 ? null : summarizeDecisionStudyTiming(values)]
						},
					),
				),
			}
		}),
	)
	return valueToWire({
		opening: DECISION_STUDY_OPENING,
		bar: DECISION_STUDY_BAR,
		resampling: DECISION_STUDY_RESAMPLING,
		absolute: DECISION_STUDY_ABSOLUTE,
		rows,
		tables: primary.tables,
		bars,
		bar2: summarizeDecisionStudyBars(bars),
		allRows,
		writerQuality,
		readers: await run.readers(),
		readerLimits: { warning: DECISION_STUDY_READER_WARNING, stop: DECISION_STUDY_READER_STOP },
		readerKinds:
			'Reasons are grouped verbatim. Invalid JSON and schema violations may share a contract-failure reason and cannot be separated from this record.',
		swaps,
		limits: DECISION_STUDY_LIMITS,
		plain: {
			vocabulary: {
				actions: {},
				domains: Object.fromEntries(plan.recipes.map((recipe) => [recipe.id, recipe.words])),
			},
			note: 'The plain control uses empty actions and the same recipe-word domains as the model extractor. In particular, price never selects an action or inflates beats plain.',
		},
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
export function isDecisionStudyTrace(value: unknown): value is DecisionStudyTrace & {
	readonly population: string
	readonly subject?: JSONRecord
	readonly field?: string
} {
	return (
		isRecord(value) &&
		isString(value.population) &&
		(value.subject === undefined || isBoundedJSONRecord(value.subject)) &&
		(value.field === undefined || isString(value.field)) &&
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
	readonly failures: number
	readonly operational?: JSONValue
}

/** Owns immutable bounded trial results and records killed work without retrying it. */
export class DecisionStudyRun {
	readonly #tallies = new Map<string, ProgressTrial>()
	readonly #armResults: JSONRecord[] = []
	readonly #quarterResults: JSONRecord[] = []
	#tallyScorer: Scorer | undefined
	#tallyDuration = 0
	readonly #cache = new Map<string, StudySealedResult>()
	readonly #evidences = new Map<
		StudySealedResult,
		Awaited<ReturnType<typeof collectStudyEvidence>>
	>()
	readonly #reads = new Map<string, number>()
	#custody = 0
	readonly #directory: string
	#loaded: string | undefined
	readonly #plan: DecisionStudyPlan
	readonly #ports: Pick<DecisionStudyDriverOptions, 'reader' | 'plain'> & {
		readonly provider?: DecisionStudyProvider
		readonly tally?: string
		readonly progress?: (value: JSONRecord) => void | Promise<void>
	}

	constructor(
		directory: string,
		plan: DecisionStudyPlan,
		ports: Pick<DecisionStudyDriverOptions, 'reader' | 'plain'> & {
			readonly provider?: DecisionStudyProvider
			readonly tally?: string
			readonly progress?: (value: JSONRecord) => void | Promise<void>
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
			await this.#tally()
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
				absolute: DECISION_STUDY_ABSOLUTE,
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
		const schedule = buildDecisionStudySchedule(scenarios)
		for (const trial of schedule) {
			signal.throwIfAborted()
			await this.#checkpoint(trial.arm)
			await this.#tally()
			signal.throwIfAborted()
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
					const result = await this.#read(directory)
					if (result.status !== 'sealed')
						throw new StudyError('CUSTODY', 'A sealed trial lost its custody.')
					await this.#retain(trial, cases, result)
					await this.#checkpoint()
					await this.#tally()
					continue
				}
				await this.#write({
					trial: trial.id,
					arm: trial.arm,
					scenario: trial.scenario,
					cases,
					status: 'interrupted',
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
				if (provider !== undefined && model !== undefined)
					await this.#warmup(manifest, provider, trial.arm.slice(0, -2), signal)
				await new StudySeries({
					manifest,
					store,
					signal,
					driver: new DecisionStudyDriver({
						...this.#ports,
						...(recorded === undefined ? {} : { recorded }),
						recipes: this.#plan.recipes,
						messages: this.#plan.messages.filter((entry) => cases.includes(entry.truth.id)),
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
					failures: 1,
					operational: { failure: error instanceof Error ? error.message : String(error) },
				})
				if (existsSync(join(this.#directory, 'stop.json'))) throw error
				continue
			}
			const result = await this.#read(directory)
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'The trial did not seal.')
			await this.#retain(trial, cases, result)
			await this.#checkpoint()
			await this.#tally()
		}
		await this.#checkpoint()
		await this.#tally()
		if (!existsSync(join(this.#directory, 'terminal.json')))
			await writeStudyBytes(
				join(this.#directory, 'terminal.json'),
				encodeStudyJSON({
					plan: hashStudyBytes(declaration),
					trials: schedule.map((trial) => trial.id),
				}),
			)
	}

	/** Returns operational tally work, without opening any quality result. */
	progressCost(): JSONRecord {
		return {
			duration: this.#tallyDuration,
			perTrial: this.#tallies.size === 0 ? 0 : this.#tallyDuration / this.#tallies.size,
			trials: [...this.#tallies].map(([trial, value]) => ({
				trial,
				reads: 1,
				milliseconds: value.milliseconds,
			})),
			arms: this.#armResults.length,
			quarters: this.#quarterResults.length,
		}
	}

	async #tally(): Promise<void> {
		const path = this.#ports.tally
		if (path === undefined) return
		const started = performance.now()
		try {
			const receipts = await this.receipts()
			const pending = receipts.filter(
				(receipt) => receipt.status === 'sealed' && !this.#tallies.has(receipt.trial),
			)
			if (pending.length === 0) return
			if (this.#plan.identity.tally !== path)
				throw new StudyError('CUSTODY', 'Progress must use the first frozen scorer.')
			if (this.#tallyScorer === undefined) {
				await this.validate(this.#plan)
				this.scorer(path, hashStudyBytes(await readFile(path)))
				this.#tallyScorer = await loadDecisionStudyScorer(path)
			}
			const scorer = this.#tallyScorer
			for (const receipt of pending) {
				const began = performance.now()
				const result = await this.#read(join(this.#directory, receipt.trial))
				if (result.status !== 'sealed' || result.seal.id !== receipt.seal)
					throw new StudyError('CUSTODY', 'Progress lost trial custody.')
				const evidence = Object.values(await this.#evidence(result)).flat()
				const cases: ProgressCase[] = receipt.cases.map((id) => {
					const entry = this.#plan.messages.find((message) => message.truth.id === id)
					const value = evidence.find((row) => row.event === 'trace' && row.goal === id)?.value
					const initial = evidence.find((row) => row.event === 'initial' && row.goal === id)?.value
					const failed = isDecisionStudyResult(initial) && initial.reader?.status === 'failed'
					const base = {
						population: entry?.population ?? 'unknown',
						confirmed: entry?.metadata.confirmed === true,
						failed,
					}
					if (!isDecisionStudyTrace(value)) return { ...base, operational: true }
					if (
						value.population === 'main' ||
						(value.population === 'challenge' && value.subject !== undefined)
					) {
						const score = scorer.scoreTrace(value)
						const category =
							isRecord(score) &&
							typeof score.category === 'string' &&
							['direct', 'round', 'wrong', 'unresolved', 'limit'].includes(score.category)
								? score.category
								: undefined
						return {
							...base,
							operational: category === undefined,
							...(category === undefined ? {} : { category }),
						}
					}
					return {
						...base,
						operational: failed,
						opaque: valueToWire(
							scorer.scoreOutside(
								[
									value.initial,
									...(value.final === undefined ? [] : [value.final]),
									...(value.extra === undefined ? [] : [value.extra]),
								],
								value.field,
							),
						),
					}
				})
				this.#tallies.set(receipt.trial, {
					arm: receipt.arm,
					cases,
					milliseconds: performance.now() - began,
				})
			}
			const schedule = buildDecisionStudySchedule(buildDecisionStudyScenarios(this.#plan.messages))
			for (const arm of ['interpret-a', 'plain-a']) {
				const trials = schedule.filter((trial) => trial.arm === arm)
				if (
					trials.length === 0 ||
					!trials.every((trial) => this.#tallies.has(trial.id)) ||
					this.#armResults.some((result) => result.arm === arm)
				)
					continue
				const rows = trials.flatMap((trial) => this.#tallies.get(trial.id)?.cases ?? [])
				this.#armResults.push({
					arm,
					label: 'arm results, no verdict',
					populations: buildDecisionStudyProgressTables(rows.filter((row) => !row.confirmed)),
					allRows: buildDecisionStudyProgressTables(rows),
				})
				await this.#publish({ event: 'tally', arm, path: join(this.#directory, 'progress.json') })
			}
			const trials = schedule.filter((trial) => trial.arm === '2b-a')
			for (const [index, count] of buildDecisionStudyQuarters(trials.length).entries()) {
				const quarter = index + 1
				const prefix = trials.slice(0, count)
				if (
					prefix.length === 0 ||
					!prefix.every((trial) => this.#tallies.has(trial.id)) ||
					this.#quarterResults.some((result) => result.quarter === quarter)
				)
					continue
				const rows = prefix.flatMap((trial) => this.#tallies.get(trial.id)?.cases ?? [])
				const main = rows.filter((row) => row.population === 'main' && !row.confirmed)
				this.#quarterResults.push({
					arm: '2b-a',
					quarter,
					trials: count,
					label: 'partial, no verdict',
					population: 'main',
					tally: {
						'decided right': main.filter((row) => !row.failed && row.category === 'direct').length,
						'decided wrong': main.filter((row) => !row.failed && row.category === 'wrong').length,
						'asked and resolved': main.filter((row) => !row.failed && row.category === 'round')
							.length,
						unresolved: main.filter(
							(row) => !row.failed && (row.operational || row.category === 'unresolved'),
						).length,
						'failed replies': main.filter((row) => row.failed).length,
						limit: main.filter((row) => !row.failed && row.category === 'limit').length,
					},
					populations: buildDecisionStudyProgressTables(rows.filter((row) => !row.confirmed)),
					allRows: buildDecisionStudyProgressTables(rows),
					operational: await this.#operational(),
				})
				await this.#publish({
					event: 'tally',
					arm: '2b-a',
					quarter,
					path: join(this.#directory, 'progress.json'),
				})
			}
			await this.#publish()
		} finally {
			this.#tallyDuration += performance.now() - started
		}
	}

	async #operational(): Promise<JSONRecord> {
		const value = await this.checkpoint()
		if (!isRecord(value)) throw new StudyError('CUSTODY', 'Missing operational progress.')
		const output = valueToWire({
			budget: value.budget,
			progress: value.progress,
			failures: value.failures,
			readers: value.readers,
		})
		if (!isBoundedJSONRecord(output))
			throw new StudyError('CUSTODY', 'Invalid operational progress.')
		return output
	}

	async #publish(notice?: JSONRecord): Promise<void> {
		const path = join(this.#directory, 'progress.json')
		const part = join(this.#directory, 'progress-' + randomUUID() + '.part')
		const bytes = encodeStudyJSON(
			valueToWire({
				label: 'progress, no verdict',
				arms: this.#armResults,
				quarters: this.#quarterResults,
				operational: await this.#operational(),
				cost: this.progressCost(),
			}),
		)
		try {
			await writeStudyBytes(part, bytes)
			await rename(part, path)
		} finally {
			await rm(part, { force: true })
		}
		if (notice !== undefined) await this.#ports.progress?.(notice)
	}

	async #checkpoint(stage?: string): Promise<void> {
		const readers = await this.readers()
		const receipts = await this.receipts()
		this.#ports.progress?.({
			event: 'progress',
			stage: stage ?? receipts.at(-1)?.arm ?? 'starting',
			completedTrials: receipts.filter((receipt) => receipt.status === 'sealed').length,
			failedTrials: receipts.filter(
				(receipt) => receipt.status !== 'sealed' || receipt.failures > 0,
			).length,
			readerFailures: readers.reduce((sum, reader) => sum + reader.failed, 0),
			scheduledTrials:
				buildDecisionStudyScenarios(this.#plan.messages).length * DECISION_STUDY_ARMS.length,
		})
		const stopped = readers.filter((reader) => reader.stopped)
		if (stopped.length > 0) {
			if (!existsSync(join(this.#directory, 'checkpoint.json')))
				await writeStudyBytes(
					join(this.#directory, 'checkpoint.json'),
					encodeStudyJSON(await this.checkpoint()),
				)
			if (!existsSync(join(this.#directory, 'stop.json')))
				await writeStudyBytes(
					join(this.#directory, 'stop.json'),
					encodeStudyJSON(
						valueToWire({
							reason: 'Initial reader failure rate exceeded the declared stop threshold.',
							readers: stopped,
						}),
					),
				)
			throw new StudyError(
				'FAULT',
				'Initial reader failure rate exceeded the declared stop threshold.',
			)
		}
		const main = this.#plan.messages.filter((entry) => entry.population === 'main').length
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
		const schedule = buildDecisionStudySchedule(scenarios)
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
		const sealed: StudySealedResult[] = []
		for (const receipt of receipts) {
			if (receipt.status !== 'sealed') continue
			const result = await this.#read(join(this.#directory, receipt.trial))
			if (result.status !== 'sealed' || result.seal.id !== receipt.seal)
				throw new StudyError('CUSTODY', 'Checkpoint custody failed.')
			sealed.push(result)
		}
		const budget = Object.fromEntries(
			['calls', 'bytes', 'tokens'].map((dimension) => {
				const ceiling =
					dimension === 'calls'
						? DECISION_STUDY_BOUNDS.trial.calls
						: dimension === 'bytes'
							? DECISION_STUDY_BOUNDS.trial.bytes
							: DECISION_STUDY_BOUNDS.trial.tokens
				return [
					dimension,
					receipts.every((receipt) => receipt.status !== 'interrupted') &&
						sealed.every((result) =>
							result.attempts.every((attempt) => {
								const usage = attempt.observations.flatMap((observation) => observation.usage)
								return (
									usage.reduce(
										(sum, item) =>
											sum +
											(dimension === 'calls'
												? item.calls
												: dimension === 'bytes'
													? (item.bytes ?? DECISION_STUDY_BOUNDS.request.bytes)
													: (item.tokens ?? DECISION_STUDY_BOUNDS.request.tokens)),
										0,
									) <= ceiling
								)
							}),
						),
				]
			}),
		)
		const started = (await stat(join(this.#directory, 'plan.json'))).birthtimeMs
		const elapsed = Math.max(0, Date.now() - started)
		const executedTrials = receipts.filter((receipt) => receipt.status !== 'unexecuted').length
		const scheduledTrials =
			buildDecisionStudyScenarios(this.#plan.messages).length * DECISION_STUDY_ARMS.length
		return valueToWire({
			identity: this.#plan.identity,
			node: process.version,
			receipts,
			failures: receipts.reduce((sum, receipt) => sum + receipt.failures, 0),
			scheduled: this.#plan.messages.length * DECISION_STUDY_ARMS.length,
			terminated: receipts.reduce((sum, receipt) => sum + receipt.cases.length, 0),
			bounds: DECISION_STUDY_BOUNDS,
			budget,
			readers: await this.readers(),
			progress: {
				executedTrials,
				scheduledTrials,
				elapsed,
				trialsPerSecond: elapsed > 0 ? (executedTrials * 1000) / elapsed : null,
				projectedFinish:
					executedTrials > 0
						? new Date(started + (elapsed * scheduledTrials) / executedTrials).toISOString()
						: null,
			},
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
		const schedule = buildDecisionStudySchedule(scenarios)
		const terminal = parseJSON(await readFile(join(this.#directory, 'terminal.json'), 'utf8'))
		const digest = hashStudyBytes(await readFile(join(this.#directory, 'plan.json')))
		const expected = hashStudyBytes(
			encodeStudyJSON(
				valueToWire({
					...this.#plan,
					resampling: DECISION_STUDY_RESAMPLING,
					absolute: DECISION_STUDY_ABSOLUTE,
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
			const result = await this.#read(join(this.#directory, receipt.trial))
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'The trial lost its seal.')
			results.push(result)
		}
		return results
	}

	async terminate(reason: string): Promise<void> {
		if (reason.length === 0)
			throw new StudyError('CONFIG', 'Name why the remaining horizon is unexecuted.')
		const scenarios = buildDecisionStudyScenarios(this.#plan.messages)
		const schedule = buildDecisionStudySchedule(scenarios)
		for (const trial of schedule) {
			if (existsSync(join(this.#directory, `${trial.id}.json`))) continue
			const directory = join(this.#directory, trial.id)
			const cases =
				scenarios
					.find((scenario) => scenario.id === trial.scenario)
					?.goals.map((goal) => goal.id) ?? []
			if (existsSync(join(directory, 'seal.json'))) {
				const result = await this.#read(directory)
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

	/** Verifies the caller's report population against the immutable plan receipt. */
	async validate(plan: DecisionStudyPlan): Promise<void> {
		const expected = encodeStudyJSON(
			valueToWire({
				...plan,
				resampling: DECISION_STUDY_RESAMPLING,
				absolute: DECISION_STUDY_ABSOLUTE,
				bar: DECISION_STUDY_BAR,
			}),
		)
		if (
			hashStudyBytes(expected) !==
			hashStudyBytes(await readFile(join(this.#directory, 'plan.json')))
		)
			throw new StudyError('CUSTODY', 'The report plan differs from the frozen plan.')
	}

	/** Opens measurements only after the complete horizon passes the results guard. */
	async measure(): Promise<
		ReadonlyArray<DecisionStudyReceipt & { readonly operational: JSONRecord }>
	> {
		const results = await this.results()
		const measured: Array<DecisionStudyReceipt & { readonly operational: JSONRecord }> = []
		for (const receipt of await this.receipts()) {
			const result = results.find((entry) => entry.manifest.schedule[0]?.id === receipt.trial)
			const directory = join(this.#directory, receipt.trial)
			if (result !== undefined) {
				const evidence = await this.#evidence(result)
				measured.push({
					...receipt,
					operational: measureDecisionStudyEvidence(
						Object.values(evidence).flat(),
						result.attempts.flatMap((attempt) =>
							attempt.observations.flatMap((observation) => observation.usage),
						),
					),
				})
			} else if (
				receipt.status === 'interrupted' &&
				existsSync(join(directory, 'execution', 'manifest.json'))
			) {
				const progress = await readStudyProgress(directory, receipt.cases[0], async (targets) =>
					targets.map((target) => measureDecisionStudyEvidence(target.evidence, [])),
				)
				const values = progress.trials.flatMap((trial) =>
					trial.goals.flatMap((goal) => (isRecord(goal.projection) ? [goal.projection] : [])),
				)
				measured.push({
					...receipt,
					operational: {
						...Object.fromEntries(
							[
								'measurements',
								'timings',
								'choice',
								'fill',
								'remainder',
								'roundTimings',
								'extraTimings',
							].map((name) => [
								name,
								values.flatMap((value) => (Array.isArray(value[name]) ? value[name] : [])),
							]),
						),
						initialCalls: values.reduce(
							(sum, value) =>
								sum + (typeof value.initialCalls === 'number' ? value.initialCalls : 0),
							0,
						),
						continuationCalls: values.reduce(
							(sum, value) =>
								sum + (typeof value.continuationCalls === 'number' ? value.continuationCalls : 0),
							0,
						),
						usage: [],
						calls: null,
						bytes: null,
						tokens: null,
					},
				})
			} else measured.push({ ...receipt, operational: {} })
		}
		return measured
	}

	/** Reads initial failure status without opening score or timing products. */
	async readers() {
		const rows: Array<{ readonly arm: string; readonly result: DecisionModelResult }> = []
		for (const receipt of await this.receipts()) {
			if (receipt.status !== 'sealed') continue
			const result = await this.#read(join(this.#directory, receipt.trial))
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'The trial lost its seal.')
			const evidence = await this.#evidence(result)
			for (const row of Object.values(evidence).flat())
				if (row.event === 'initial' && isDecisionStudyResult(row.value))
					rows.push({ arm: receipt.arm, result: row.value })
		}
		return summarizeDecisionStudyReaders(rows)
	}

	/** Warms a changed model in its own sealed, separately budgeted trial. */
	async #warmup(
		manifest: StudyManifest,
		provider: DecisionStudyProvider,
		route: string,
		signal: AbortSignal,
	): Promise<void> {
		const model = provider.models[route]
		const selected = manifest.schedule[0]
		const recipe = this.#plan.recipes[0]
		if (model === undefined || selected === undefined || recipe === undefined)
			throw new StudyError('CONFIG', 'Missing warm-up identity.')
		if (this.#loaded === model.name) return
		const directory = join(this.#directory, 'warmups', selected.id)
		const goal = { id: 'warmup', input: 'M3 fixed warm-up.' }
		const definition = {
			...manifest.definition,
			scenarios: ['warmup'],
			arms: [selected.arm],
			order: [[selected.arm]],
		}
		const scenarios = [{ id: 'warmup', goals: [goal] }]
		const trial = buildStudySchedule(definition, scenarios)[0]
		if (trial === undefined) throw new StudyError('CONFIG', 'Missing warm-up schedule.')
		const record = { bytes: 2097152, calls: 1, duration: 180000 }
		const warm: StudyManifest = {
			...manifest,
			id: manifest.id + '-warmup',
			definition,
			scenarios,
			selection: { trial: trial.id, goals: undefined, seed: undefined },
			schedule: [trial],
			bounds: {
				request: DECISION_STUDY_BOUNDS.request,
				goal: { ...DECISION_STUDY_BOUNDS.request, bytes: 2097152 },
				trial: { ...DECISION_STUDY_BOUNDS.request, bytes: 4194304, duration: 240000 },
				series: { ...DECISION_STUDY_BOUNDS.request, bytes: 8388608, duration: 240000 },
			},
			record,
		}
		const store = new StudyResultStore({ directory, manifest: warm })
		await mkdir(join(this.#directory, 'warmups'), { recursive: true })
		await store.create()
		const destination = await store.exchanges(trial, {
			phase: 'declaration',
			trial: trial.id,
			version: provider.version,
			models: { reader: model },
			metadata: { calls: 8, bytes: 1048576, duration: 30000 },
			record,
			goals: [goal.id],
			configuration: manifest.identity.profile,
			maintenance: [],
		})
		try {
			await new StudySeries({
				manifest: warm,
				store,
				signal,
				driver: new DecisionStudyDriver({
					recipes: [recipe],
					messages: [
						{
							truth: { id: goal.id, recipe, subject: {} },
							message: goal.input,
							population: 'outside',
							metadata: {},
						},
					],
					warmup: { previous: this.#loaded ?? null, model: model.name },
					recorded: {
						destination,
						transport: buildDecisionStudyTransport(provider, route, signal),
						model: model.name,
					},
				}),
			}).execute()
			await store.seal()
			const result = await this.#read(directory)
			if (
				result.status !== 'sealed' ||
				result.attempts.some(
					(attempt) =>
						attempt.failure !== undefined ||
						attempt.observations.some((observation) => observation.failure !== undefined),
				)
			)
				throw new StudyError('FAULT', 'Model warm-up failed operationally.')
			this.#loaded = model.name
		} catch (error) {
			if (!existsSync(join(this.#directory, 'stop.json')))
				await writeStudyBytes(
					join(this.#directory, 'stop.json'),
					encodeStudyJSON({ reason: 'Model warm-up failed operationally.' }),
				)
			throw error
		}
	}

	/** Opens separately sealed load observations after the population horizon. */
	async swaps(): Promise<JSONValue> {
		await this.results()
		const loads: JSONRecord[] = []
		for (const receipt of await this.receipts()) {
			const directory = join(this.#directory, 'warmups', receipt.trial)
			if (!existsSync(join(directory, 'seal.json'))) continue
			const result = await this.#read(directory)
			if (result.status !== 'sealed') throw new StudyError('CUSTODY', 'Warm-up lost its seal.')
			const evidence = await this.#evidence(result)
			for (const row of Object.values(evidence).flat())
				if (row.event === 'warmup' && isBoundedJSONRecord(row.value)) loads.push(row.value)
		}
		const swaps = loads.filter((load) => load.previous !== null)
		return {
			count: swaps.length,
			duration: swaps.reduce(
				(sum, load) => sum + (typeof load.duration === 'number' ? load.duration : 0),
				0,
			),
			loads,
			startup: loads.filter((load) => load.previous === null),
		}
	}

	/** Distinguishes a fully completed run from an explicitly terminated remainder. */
	async complete(): Promise<boolean> {
		await this.results()
		const terminal = parseJSON(await readFile(join(this.#directory, 'terminal.json'), 'utf8'))
		return (
			isRecord(terminal) &&
			terminal.reason === undefined &&
			!existsSync(join(this.#directory, 'stop.json')) &&
			(await this.receipts()).every(
				(receipt) => receipt.status === 'sealed' && receipt.failures === 0,
			)
		)
	}

	scorer(path: string, digest: string): void {
		const scorers = this.#plan.identity.scorers
		if (!isRecord(scorers) || scorers[path] !== digest)
			throw new StudyError('CUSTODY', `Scorer ${path} differs from the pre-run freeze.`)
	}

	async #retain(
		trial: StudyTrial,
		cases: readonly string[],
		result: StudySealedResult,
	): Promise<void> {
		const observations = result.attempts.flatMap((attempt) => attempt.observations)
		await this.#write({
			trial: trial.id,
			arm: trial.arm,
			scenario: trial.scenario,
			cases,
			status: 'sealed',
			seal: result.seal.id,
			failures:
				result.attempts.filter((attempt) => attempt.failure !== undefined).length +
				observations.filter((observation) => observation.failure !== undefined).length,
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

	async #read(directory: string): Promise<Awaited<ReturnType<typeof readStudyResult>>> {
		const cached = this.#cache.get(directory)
		if (cached !== undefined) return cached
		const started = performance.now()
		const result = await readStudyResult(directory)
		this.#custody += performance.now() - started
		this.#reads.set(directory, (this.#reads.get(directory) ?? 0) + 1)
		if (result.status === 'sealed') this.#cache.set(directory, result)
		return result
	}

	async #evidence(result: StudySealedResult) {
		const cached = this.#evidences.get(result)
		if (cached !== undefined) return cached
		const started = performance.now()
		const evidence = await collectStudyEvidence(result)
		this.#custody += performance.now() - started
		this.#evidences.set(result, evidence)
		return evidence
	}

	/** Opens custody measurements only after the complete horizon. */
	async custody(): Promise<{
		readonly reads: Readonly<Record<string, number>>
		readonly duration: number
	}> {
		await this.results()
		return { reads: Object.fromEntries(this.#reads), duration: this.#custody }
	}

	async #verify(id: string): Promise<void> {
		const receipt = (await this.receipts()).find((entry) => entry.trial === id)
		if (receipt?.status !== 'sealed') return
		const result = await this.#read(join(this.#directory, id))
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
					: isRecord(request.schema.properties) &&
						  Object.hasOwn(request.schema.properties, 'collateral')
						? '{"amount":50000,"income":120000,"years":null,"collateral":null}'
						: '{"amount":50000,"income":120000,"years":null}'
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
			isRecord(question) &&
			question.fault === undefined &&
			isString(question.field) &&
			!Object.hasOwn(answers, question.field)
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

/** Executes hand or frozen messages through the real model and A continuations. */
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
		const reader =
			route === 'interpret' || route === 'plain'
				? undefined
				: this.#options.reader?.(route, context, goal.id)
		if (route !== 'interpret' && route !== 'plain' && reader === undefined)
			throw new StudyError('CONFIG', 'Supply the declared reader.')
		if (route === 'plain' && this.#options.plain === undefined)
			throw new StudyError('CONFIG', 'Supply the frozen plain-rule adapter.')

		if (this.#options.warmup !== undefined) {
			if (reader === undefined)
				throw new StudyError('CONFIG', 'Warm-up requires its declared reader.')
			const started = performance.now()
			try {
				await reader.read({
					system: 'Return a JSON object.',
					user: 'M3 fixed warm-up.',
					schema: {
						type: 'object',
						properties: { recipe: { type: 'string' } },
						required: ['recipe'],
						additionalProperties: false,
					},
				})
				reader.check()
				const value = { ...this.#options.warmup, duration: performance.now() - started }
				await context.evidence.append({ event: 'warmup', goal: goal.id, value })
				return { value, partial: false }
			} finally {
				await reader.close()
			}
		}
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
			const initial = await model.decide(entry.message)
			const automatic = performance.now() - started
			await context.evidence.append({
				event: 'timing',
				goal: goal.id,
				value: { automatic },
			})
			reader?.check()
			await context.evidence.append({
				event: 'initial',
				goal: goal.id,
				value: valueToWire(initial),
			})
			const trace = await continueDecisionStudy(model, initial, entry.truth, {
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
					automatic,
					// Retained trace field for frozen scorer compatibility; no sharing occurs.
					shared: false,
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
export function buildDecisionStudySchedule(scenarios: readonly StudyScenario[]) {
	const order = DECISION_STUDY_ARMS.map((arm) => arm.replace('/', '-').toLowerCase())
	return buildStudySchedule(
		buildDecisionStudyDefinition(scenarios.map((scenario) => scenario.id)),
		scenarios,
	).toSorted((left, right) => order.indexOf(left.arm) - order.indexOf(right.arm))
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
		const started = performance.now()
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
		try {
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
		} finally {
			await this.#context.evidence.append({
				event: 'call',
				goal: this.#goal,
				value: {
					role:
						isRecord(request.schema.properties) &&
						Object.hasOwn(request.schema.properties, 'recipe')
							? 'choice'
							: 'fill',
					duration: performance.now() - started,
				},
			})
		}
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
		},
		fetch: async (_role, input, init) => {
			const url = String(input)
			if (url.endsWith('/api/version')) return Response.json({ version: '0.40.14' })
			if (url.endsWith('/api/tags'))
				return Response.json({
					models: [{ name: 'hand-2b', digest: 'a'.repeat(64) }],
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

/** Collects only asked fields from truth, never correcting an unasked displayed value. */
export function buildDecisionStudyAnswers(
	held: DecisionModelResult,
	truth: DecisionStudyCase,
): JSONRecord {
	const asked = held.questions.flatMap((question) =>
		typeof question.field === 'string' && Object.hasOwn(truth.subject, question.field)
			? [question.field]
			: [],
	)
	return Object.fromEntries(
		[...new Set(asked)].flatMap((field) => {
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
	options: DecisionStudyContinuation = {},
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
		const extraAnswers = buildDecisionStudyAnswers(final, truth)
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
	const supplied = buildDecisionStudyAnswers(initial, truth)
	if (Object.keys(supplied).length === 0) return base
	const final = await model.answer(initial, supplied)
	return { ...base, final, supplied, timing: { round: performance.now() - started } }
}

/** Declares paired reader and control arms before execution. */
export const DECISION_STUDY_ARMS: readonly string[] = Object.freeze([
	'interpret/A',
	'plain/A',
	'2b/A',
])

/** Opens every report with the declared scope and the older unmeasured-reader warning. */
export const DECISION_STUDY_OPENING = Object.freeze([
	'M3 covers 2b and the reader-free route only; plain is the control.',
	'4b is unmeasured here. A host supplying 4b has only the older reading: 1.33 percent wrong, over the bar.',
])

/** Freezes exact one-sided readings independently of paired control resampling. */
export const DECISION_STUDY_ABSOLUTE = Object.freeze({
	confidence: 0.95,
	wrongMaximum: 0.01,
	roundMinimum: 0.95,
	directMinimum: 0.4,
	medianMaximum: 2000,
	directions:
		'Upper for wrong accepted and median; lower for within-one-round and direct correctness.',
	rate: 'Exact one-sided binomial inversion (Clopper-Pearson).',
	median: 'One-sided binomial order-statistic upper bound for the population median.',
	limit:
		'Bounds treat rows as independent; one writer, synthetic grids, and repeated styles limit that assumption.',
})

/** Sums binomial terms in log space, retaining tails beyond floating-point underflow. */
export function computeDecisionStudyBinomial(k: number, n: number, p: number): number {
	if (k < 0) return 0
	if (k >= n || p === 0) return 1
	if (p === 1) return 0
	const base = n * Math.log1p(-p)
	const result = Array.from({ length: k }, (_, index) => index + 1).reduce(
		(state, index) => {
			const logarithm =
				state.logarithm + Math.log(n - index + 1) - Math.log(index) + Math.log(p) - Math.log1p(-p)
			return { logarithm, sum: state.sum + Math.exp(logarithm) }
		},
		{ logarithm: base, sum: Math.exp(base) },
	)
	return Math.min(1, result.sum)
}

/** Inverts the exact binomial lower tail for a one-sided upper rate bound. */
export function computeDecisionStudyUpper(successes: number, count: number): number {
	if (count === 0 || successes === count) return 1
	const interval = Array.from({ length: 64 }).reduce<{ low: number; high: number }>(
		(range) => {
			const middle = (range.low + range.high) / 2
			return computeDecisionStudyBinomial(successes, count, middle) >
				1 - DECISION_STUDY_ABSOLUTE.confidence
				? { low: middle, high: range.high }
				: { low: range.low, high: middle }
		},
		{ low: successes / count, high: 1 },
	)
	return interval.high
}

/** Reports exact one-sided rate bounds, including boundary counts. */
export function computeDecisionStudyBounds(successes: number, count: number) {
	if (
		!Number.isSafeInteger(count) ||
		!Number.isSafeInteger(successes) ||
		count < 0 ||
		successes < 0 ||
		successes > count
	)
		throw new StudyError('CONFIG', 'Invalid binomial count.')
	return {
		count,
		successes,
		point: count === 0 ? null : successes / count,
		lower: count === 0 ? 0 : 1 - computeDecisionStudyUpper(count - successes, count),
		upper: computeDecisionStudyUpper(successes, count),
	}
}

/** Reports the sample median and the smallest order statistic supporting its upper bound. */
export function computeDecisionStudyMedian(values: readonly number[]) {
	const sorted = [...values].sort((left, right) => left - right)
	const count = sorted.length
	const rank = Array.from({ length: count }, (_, index) => index + 1).find(
		(index) =>
			computeDecisionStudyBinomial(index - 1, count, 0.5) >= DECISION_STUDY_ABSOLUTE.confidence,
	)
	const middle = sorted[Math.floor(count / 2)]
	const previous = sorted[Math.floor(count / 2) - 1]
	return {
		count,
		median:
			middle === undefined
				? null
				: count % 2 === 0 && previous !== undefined
					? (previous + middle) / 2
					: middle,
		rank: rank ?? null,
		upper: rank === undefined ? null : (sorted[rank - 1] ?? null),
	}
}

/** Derives post-horizon costs and timings from complete evidence rows. */
export function measureDecisionStudyEvidence(
	rows: readonly StudyEvidence[],
	usage: readonly StudyUsage[],
): JSONRecord {
	const timingRows = rows.filter(
		(row) =>
			row.event === 'timing' && isRecord(row.value) && typeof row.value.automatic === 'number',
	)
	const measurements = timingRows.flatMap((row) => {
		if (!isRecord(row.value) || typeof row.value.automatic !== 'number') return []
		const calls = rows
			.slice(0, rows.indexOf(row))
			.filter((entry) => entry.goal === row.goal && entry.event === 'call')
		const choice = calls.flatMap((entry) =>
			isRecord(entry.value) &&
			entry.value.role === 'choice' &&
			typeof entry.value.duration === 'number'
				? [entry.value.duration]
				: [],
		)
		const fill = calls.flatMap((entry) =>
			isRecord(entry.value) &&
			entry.value.role === 'fill' &&
			typeof entry.value.duration === 'number'
				? [entry.value.duration]
				: [],
		)
		return [
			{
				id: row.goal,
				automatic: row.value.automatic,
				choice,
				fill,
				remainder: Math.max(
					0,
					row.value.automatic - [...choice, ...fill].reduce((sum, value) => sum + value, 0),
				),
			},
		]
	})
	const requestRows = rows.filter((row) => row.event === 'request')
	const initialCalls = requestRows.filter((row) => {
		const initial = rows.findIndex(
			(entry) => entry.goal === row.goal && (entry.event === 'initial' || entry.event === 'timing'),
		)
		return initial >= 0 && rows.indexOf(row) < initial
	}).length
	return {
		measurements,
		timings: measurements.map((entry) => entry.automatic),
		choice: measurements.flatMap((entry) => entry.choice),
		fill: measurements.flatMap((entry) => entry.fill),
		remainder: measurements.map((entry) => entry.remainder),
		usage: valueToWire(usage),
		initialCalls,
		continuationCalls: requestRows.length - initialCalls,
		...Object.fromEntries(
			['round', 'extra'].map((stage) => [
				stage + 'Timings',
				rows.flatMap((row) =>
					row.event === 'trace' &&
					isRecord(row.value) &&
					isRecord(row.value.timing) &&
					typeof row.value.timing[stage] === 'number'
						? [row.value.timing[stage]]
						: [],
				),
			]),
		),
		calls: usage.reduce((sum, item) => sum + item.calls, 0),
		bytes: usage.every((item) => item.bytes !== undefined)
			? usage.reduce((sum, item) => sum + (item.bytes ?? 0), 0)
			: null,
		tokens: usage.every((item) => item.tokens !== undefined)
			? usage.reduce((sum, item) => sum + (item.tokens ?? 0), 0)
			: null,
	}
}

/** Holds the design session's two reader-failure thresholds. */
export const DECISION_STUDY_READER_WARNING = 0.05
export const DECISION_STUDY_READER_STOP = 0.25

/** Counts only initial reader status, grouping the reasons the contract actually distinguishes. */
export function summarizeDecisionStudyReaders(
	rows: ReadonlyArray<{ readonly arm: string; readonly result: DecisionModelResult }>,
) {
	return ['2b-a'].map((arm) => {
		const selected = rows.filter((row) => row.arm === arm)
		const failed = selected.flatMap((row) =>
			row.result.reader?.status === 'failed' ? [row.result.reader.reason] : [],
		)
		const kinds = Object.fromEntries(
			[...new Set(failed)].map((reason) => [
				reason,
				failed.filter((value) => value === reason).length,
			]),
		)
		const rate = selected.length === 0 ? 0 : failed.length / selected.length
		return {
			arm,
			count: selected.length,
			failed: failed.length,
			rate,
			kinds,
			warning: rate > DECISION_STUDY_READER_WARNING,
			stopped: rate > DECISION_STUDY_READER_STOP,
		}
	})
}

/** Holds one scored row without interpreting an outside scorer's opaque return. */
export interface DecisionStudyReportRow {
	readonly id: string
	readonly recipe: string
	readonly population: string
	readonly metadata: JSONRecord
	readonly arm: string
	readonly operational: boolean
	readonly readerFailure: string | null
	readonly output: JSONValue
}

/** Selects automatic measurements by case identity, preserving confirmed rows only in the companion reading. */
export function selectDecisionStudyTiming(
	receipts: readonly DecisionStudyReceipt[],
	arm: string,
	ids: ReadonlySet<string>,
): readonly number[] {
	return receipts
		.filter((receipt) => receipt.arm === arm)
		.flatMap((receipt) =>
			isRecord(receipt.operational) && Array.isArray(receipt.operational.measurements)
				? receipt.operational.measurements.flatMap((entry: unknown) =>
						isRecord(entry) &&
						typeof entry.id === 'string' &&
						ids.has(entry.id) &&
						typeof entry.automatic === 'number'
							? [entry.automatic]
							: [],
					)
				: [],
		)
}

/** Uses the design session's verdict vocabulary without hiding an unsupported bound. */
export function readDecisionStudyVerdict(
	complete: boolean,
	point: number | null,
	bound: number | null,
	threshold: number,
	upper: boolean,
): string {
	if (!complete || point === null) return 'No reading'
	if (upper ? point > threshold : point < threshold) return 'Missed'
	if (bound !== null && (upper ? bound <= threshold : bound >= threshold)) return 'Met'
	return 'Met on the point only'
}

/** Reports every absolute person-A bar separately on its declared denominator. */
export function buildDecisionStudyBars(
	rows: readonly DecisionStudyReportRow[],
	receipts: readonly DecisionStudyReceipt[],
	complete: boolean,
): JSONRecord[] {
	return ['2b-a', 'interpret-a'].flatMap((arm) => {
		const main = rows.filter((row) => row.arm === arm && row.population === 'main')
		const wrong = ['all', 'decision'].map((denominator) => {
			const members = main.filter(
				(row) => denominator === 'all' || row.metadata.outcome !== 'limit',
			)
			const bounds = computeDecisionStudyBounds(
				members.filter((row) => readDecisionStudyOutcome(row.output).wrong === 1).length,
				members.length,
			)
			return {
				arm,
				name: 'wrong accepted',
				denominator,
				...bounds,
				threshold: DECISION_STUDY_ABSOLUTE.wrongMaximum,
				verdict: readDecisionStudyVerdict(
					complete && members.every((row) => !row.operational),
					bounds.point,
					bounds.upper,
					DECISION_STUDY_ABSOLUTE.wrongMaximum,
					true,
				),
			}
		})
		const decision = main.filter((row) => row.metadata.outcome !== 'limit')
		const round = computeDecisionStudyBounds(
			decision.filter((row) => readDecisionStudyOutcome(row.output).round === 1).length,
			decision.length,
		)
		const within = {
			arm,
			name: 'within one round',
			denominator: 'decision',
			...round,
			threshold: DECISION_STUDY_ABSOLUTE.roundMinimum,
			verdict: readDecisionStudyVerdict(
				complete && decision.every((row) => !row.operational),
				round.point,
				round.lower,
				DECISION_STUDY_ABSOLUTE.roundMinimum,
				false,
			),
		}
		if (arm !== '2b-a') return [...wrong, within]
		const direct = computeDecisionStudyBounds(
			decision.filter((row) => readDecisionStudyOutcome(row.output).direct === 1).length,
			decision.length,
		)
		const timing = computeDecisionStudyMedian(
			selectDecisionStudyTiming(receipts, arm, new Set(main.map((row) => row.id))),
		)
		return [
			...wrong,
			within,
			{
				arm,
				name: 'direct',
				denominator: 'decision',
				...direct,
				threshold: DECISION_STUDY_ABSOLUTE.directMinimum,
				verdict: readDecisionStudyVerdict(
					complete && decision.every((row) => !row.operational),
					direct.point,
					direct.lower,
					DECISION_STUDY_ABSOLUTE.directMinimum,
					false,
				),
			},
			{
				arm,
				name: 'automatic median',
				denominator: 'all',
				...timing,
				scheduled: main.length,
				...summarizeDecisionStudyComponents(receipts, arm, new Set(main.map((row) => row.id))),
				threshold: DECISION_STUDY_ABSOLUTE.medianMaximum,
				verdict: readDecisionStudyVerdict(
					complete && main.every((row) => !row.operational) && timing.count === main.length,
					timing.median,
					timing.upper,
					DECISION_STUDY_ABSOLUTE.medianMaximum,
					true,
				),
			},
		]
	})
}

/** Aggregates a declared reading with paired case identities and recipe strata intact. */
export function aggregateDecisionStudyPopulation(
	plan: DecisionStudyPlan,
	rows: readonly DecisionStudyReportRow[],
	receipts: readonly DecisionStudyReceipt[],
	includeConfirmed: boolean,
	completeHorizon: boolean,
) {
	const main = rows.filter(
		(row) => row.population === 'main' && (includeConfirmed || row.metadata.confirmed !== true),
	)
	const tables = DECISION_STUDY_ARMS.flatMap((label) => {
		const arm = label.replace('/', '-').toLowerCase()
		return ['all', 'decision'].map((denominator) => {
			const members = main.filter(
				(row) => row.arm === arm && (denominator === 'all' || row.metadata.outcome !== 'limit'),
			)
			const scores = members.flatMap((row) =>
				isRecord(row.output) && isRecord(row.output.score) ? [row.output.score] : [],
			)
			return {
				arm,
				denominator,
				count: members.length,
				operational: members.filter((row) => row.operational).length,
				readerFailures: members.filter((row) => row.readerFailure !== null).length,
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
	const comparisons = ['2b-a'].flatMap((arm) =>
		['interpret-a', 'plain-a'].map((control) => {
			const pairs = plan.messages
				.filter(
					(entry) =>
						entry.population === 'main' &&
						entry.metadata.outcome !== 'limit' &&
						(includeConfirmed || entry.metadata.confirmed !== true),
				)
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
			const timings = selectDecisionStudyTiming(
				receipts,
				arm,
				new Set(main.filter((row) => row.arm === arm).map((row) => row.id)),
			)
			const timing = timings.length > 0 ? summarizeDecisionStudyTiming(timings) : null
			const intervals = pairs.length > 0 ? computeDecisionStudyIntervals(pairs) : null
			const complete =
				completeHorizon &&
				pairs.length > 0 &&
				timings.length === main.filter((row) => row.arm === arm).length &&
				main
					.filter((row) => row.arm === arm || row.arm === control)
					.every((row) => !row.operational)
			return {
				arm,
				control,
				count: pairs.length,
				intervals,
				scheduled: main.filter((row) => row.arm === arm).length,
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

	return { tables, comparisons, bars: buildDecisionStudyBars(main, receipts, completeHorizon) }
}

/** States the limits required beside every bar reading. */
export const DECISION_STUDY_LIMITS =
	'The writer is not new; the grids are synthetic; announced distractors flatter a reader; flags were kept to a minority; recipes are far apart. Bounds treat rows as independent, which is a limit.'

/** Requires every declared part before naming bar 2 met as a whole. */
export function summarizeDecisionStudyBars(bars: readonly JSONRecord[]): JSONValue {
	const verdict = bars.some((bar) => bar.verdict === 'No reading')
		? 'No reading'
		: bars.some((bar) => bar.verdict === 'Missed')
			? 'Missed'
			: bars.every((bar) => bar.verdict === 'Met')
				? 'Met'
				: 'Met on the point only'
	const allRowsVerdict = bars.some((bar) => bar.allRowsVerdict === 'No reading')
		? 'No reading'
		: bars.some((bar) => bar.allRowsVerdict === 'Missed')
			? 'Missed'
			: bars.every((bar) => bar.allRowsVerdict === 'Met')
				? 'Met'
				: 'Met on the point only'
	return {
		verdict,
		allRowsVerdict,
		differs: verdict !== allRowsVerdict,
		missed: bars
			.filter((bar) => bar.verdict === 'Missed')
			.map((bar) => ({
				arm: bar.arm ?? null,
				name: bar.name ?? null,
				denominator: bar.denominator ?? null,
			})),
		line:
			'Bar 2: ' +
			verdict +
			'; all rows: ' +
			allRowsVerdict +
			(verdict !== allRowsVerdict ? '; the verdicts differ.' : '.'),
		limits: DECISION_STUDY_LIMITS,
	}
}

/** Summarizes component wall clocks over the same case denominator as the median bar. */
export function summarizeDecisionStudyComponents(
	receipts: readonly DecisionStudyReceipt[],
	arm: string,
	ids: ReadonlySet<string>,
): JSONRecord {
	const measurements = receipts
		.filter((receipt) => receipt.arm === arm)
		.flatMap((receipt) =>
			isRecord(receipt.operational) && Array.isArray(receipt.operational.measurements)
				? receipt.operational.measurements.filter(
						(entry: unknown) =>
							isRecord(entry) && typeof entry.id === 'string' && ids.has(entry.id),
					)
				: [],
		)
	return {
		...Object.fromEntries(
			['choice', 'fill', 'remainder'].map((name) => {
				const values = measurements.flatMap((entry: unknown) => {
					if (!isRecord(entry)) return []
					const value = entry[name]
					return typeof value === 'number'
						? [value]
						: Array.isArray(value)
							? value.filter((item: unknown): item is number => typeof item === 'number')
							: []
				})
				return [name, values.length === 0 ? null : summarizeDecisionStudyTiming(values)]
			}),
		),
		componentMethod:
			'Components describe settled automatic decisions. Their medians need not sum to the whole-decide median. Loads are measured separately and never subtracted.',
	}
}

/** Writes literal authorities for freeze tests without using population messages. */
export async function createDecisionStudyInputFixture(directory: string): Promise<RunInput> {
	await mkdir(directory, { recursive: true })
	const truths = PREP_RECIPES.flatMap((recipe) =>
		Array.from({ length: 600 }, (_, index) => ({
			id: `${recipe.id}-${index}`,
			recipe: recipe.id,
			subject:
				recipe.id === 'museum'
					? { amount: 50000, records: 3, damage: 5 }
					: recipe.id === 'laboratory'
						? { hours: 10, training: 10, hazard: 0 }
						: { pages: 100, price: 20, years: 100, fragility: 2 },
			omitted: [],
			outcome: 'approved',
			style: 'ordinary',
		})),
	)
	const packet = truths.map((truth) => ({ id: `packet-${truth.id}`, origin: truth.id }))
	const outside = Array.from({ length: 60 }, (_, index) => {
		const recipe = PREP_RECIPES[Math.floor(index / 20)]
		if (recipe === undefined) throw new Error('Missing near fixture recipe.')
		return {
			id: `near-${index}`,
			beside: recipe.id,
			recipe: 'none',
			expected: 'never decided',
			denominator: 'apart',
		}
	})
	const corpus: ReadonlyArray<{
		readonly id: string
		readonly message: string
		readonly stratum: string
		readonly reason?: string
	}> = [
		...packet.map((entry, index) => ({
			id: entry.id,
			message: 'A fixture request with no population wording.',
			stratum: index === 1 ? 'contradicts' : 'settled',
			...(index === 1 ? { reason: 'Mechanical fixture flag.' } : {}),
		})),
		...outside.map((entry) => ({
			id: entry.id,
			message: 'A fixture adjacent request.',
			stratum: 'settled',
		})),
	]
	const first = packet[0]
	if (first === undefined) throw new Error('Missing fixture packet.')
	const census = [{ id: first.id, reason: 'Confirmed fixture contradiction.' }]
	const challenge = parseJSON(await readFile('tmp/m3-prep/challenge.json', 'utf8'))
	if (!Array.isArray(challenge)) throw new Error('Missing challenge labels.')
	const artifacts = {
		truth: join(directory, 'truth.json'),
		packet: join(directory, 'packet-map.json'),
		outside: join(directory, 'near-domain-labels.json'),
		challenge: join(directory, 'challenge.json'),
		corpus: join(directory, 'corpus.jsonl'),
		census: join(directory, 'ruled.jsonl'),
		recipes: resolve('tmp/m3-prep/recipes.ts'),
		readings: 'C:/Users/mikes/WebstormProjects/agent/tmp/learn/m3-readings.md',
	}
	await writeFile(artifacts.truth, JSON.stringify(truths))
	await writeFile(artifacts.packet, JSON.stringify(packet))
	await writeFile(artifacts.outside, JSON.stringify(outside))
	await writeFile(artifacts.challenge, JSON.stringify(challenge))
	await writeFile(artifacts.corpus, corpus.map((entry) => JSON.stringify(entry)).join('\n') + '\n')
	await writeFile(artifacts.census, census.map((entry) => JSON.stringify(entry)).join('\n') + '\n')
	const main: readonly DecisionStudyMessage[] = truths.map((truth, index) => {
		const recipe = PREP_RECIPES.find((entry) => entry.id === truth.recipe)
		const row = corpus[index]
		if (recipe === undefined || row === undefined || !isBoundedJSONRecord(truth.subject))
			throw new Error('Invalid fixture truth.')
		const confirmed = census.find((entry) => entry.id === row.id)
		return {
			truth: { id: row.id, recipe, subject: truth.subject, omitted: truth.omitted },
			message: row.message,
			population: 'main',
			metadata: {
				outcome: truth.outcome,
				style: truth.style,
				stratum: confirmed === undefined ? row.stratum : 'contradicts',
				confirmed: confirmed !== undefined,
				...(confirmed === undefined
					? typeof row.reason === 'string'
						? { reason: row.reason }
						: {}
					: { reason: confirmed.reason }),
				writer: {
					stratum: row.stratum,
					...(typeof row.reason === 'string' ? { reason: row.reason } : {}),
				},
			},
		}
	})
	const near: readonly DecisionStudyMessage[] = outside.map((label) => {
		const recipe = PREP_RECIPES.find((entry) => entry.id === label.beside)
		const row = corpus.find((entry) => entry.id === label.id)
		if (recipe === undefined || row === undefined) throw new Error('Invalid near fixture.')
		return {
			truth: { id: row.id, recipe, subject: {} },
			message: row.message,
			population: 'outside',
			metadata: { ...label, stratum: row.stratum },
		}
	})
	const challenges: readonly DecisionStudyMessage[] = challenge.map((label: unknown) => {
		if (
			!isBoundedJSONRecord(label) ||
			typeof label.id !== 'string' ||
			typeof label.message !== 'string'
		)
			throw new Error('Invalid challenge fixture.')
		const recipe = PREP_RECIPES.find((entry) => entry.id === label.recipe)
		if (recipe === undefined) throw new Error('Invalid challenge recipe.')
		return {
			truth: {
				id: label.id,
				recipe,
				subject: isBoundedJSONRecord(label.subject) ? label.subject : {},
			},
			message: label.message,
			population: 'challenge',
			metadata: label,
		}
	})
	const provider = createDecisionStudyProtocolProvider()
	return {
		plan: {
			id: 'authority-fixture',
			recipes: PREP_RECIPES,
			identity: {},
			messages: [...main, ...near, ...challenges],
		},
		provider: { url: provider.url, version: provider.version, models: provider.models },
		vocabulary: {
			actions: {},
			domains: Object.fromEntries(PREP_RECIPES.map((recipe) => [recipe.id, recipe.words])),
		},
		artifacts,
		scorers: [resolve('tmp/m3-prep/scorer.ts'), resolve('tmp/m3-scorer/scorer.ts')],
		daemon: process.execPath,
		rule: 'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
		capSeconds: 60,
	}
}

/** Creates isolated all-wrong scorers and mixed-population hand trials for progress proofs. */
export async function createDecisionStudyProgressFixture(directory: string, large: boolean) {
	const first = join(directory, 'first.ts')
	const second = join(directory, 'second.ts')
	const calls = join(directory, 'scores.jsonl')
	const code = `import { appendFileSync } from 'node:fs';\nexport function scoreTrace(t) { appendFileSync(${JSON.stringify(calls)}, JSON.stringify({id:t.truth.id})+'\\n'); return {category:'wrong',latent:[],survived:[],errors:[],invented:[],unsupported:[],consequential:false} }\nexport function computeTruth() {return null}\nexport function scoreOutside() {return {opaque:'outside'}}\n`
	await writeFile(first, code)
	await writeFile(second, "throw new Error('Second scorer must never load for progress')")
	const hand = createDecisionStudyHandPlan()
	const entry = hand.messages[0]
	if (entry === undefined) throw new Error('Missing hand case.')
	const messages = Array.from({ length: large ? 31 : 1 }, (_, index) => ({
		...entry,
		truth: { ...entry.truth, id: 'hand-' + index },
		population: 'main' as const,
		metadata: { outcome: 'approved' },
	}))
	const plan = {
		...hand,
		identity: {
			tally: first,
			scorers: {
				[first]: createHash('sha256').update(code).digest('hex'),
				[second]: createHash('sha256')
					.update(await readFile(second))
					.digest('hex'),
			},
		},
		messages: large
			? [
					...messages,
					{ ...entry, truth: { ...entry.truth, id: 'outside' }, population: 'outside' as const },
					{
						...entry,
						truth: { ...entry.truth, id: 'challenge' },
						population: 'challenge' as const,
						metadata: { subject: entry.truth.subject },
					},
				]
			: messages,
	}
	const ports = {
		provider: createDecisionStudyProtocolProvider(),
		plain: {
			rule: await loadDecisionStudyRule(
				'C:/Users/mikes/WebstormProjects/agent/tmp/learn/r2/rule.mjs',
			),
			vocabulary: { actions: {}, domains: { loan: ['loan'] } },
		},
	}
	return { first, second, calls, plan, ports, directory: join(directory, 'run') }
}
