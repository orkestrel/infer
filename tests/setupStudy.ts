import type { JSONValue } from '@orkestrel/contract'
import type {
	StudyAssessment,
	StudyBounds,
	StudyContext,
	StudyCriterion,
	StudyDefinition,
	StudyDriverInterface,
	StudyEvidence,
	StudyGoal,
	StudyManifest,
	StudyProduct,
	StudyRubric,
	StudyScenario,
	StudySessionInterface,
	StudyTrial,
} from '@orkestrel/study'
import type {
	ArtifactLoaderOptions,
	StudyGradeTarget,
	StudyGradeVerdict,
	StudyReference,
	StudySealedResult,
} from '@orkestrel/study/server'
import type { Regression } from '@src/core'
import {
	arrayOf,
	canonicalStringify,
	isFiniteNumber,
	isString,
	parseJSON,
	recordOf,
} from '@orkestrel/contract'
import { StudyError, StudySeries, buildStudySchedule } from '@orkestrel/study'
import {
	ArtifactLoader,
	StudyAssessmentStore,
	StudyResultStore,
	collectStudyEvidence,
	computeArtifactContentDigest,
	computeArtifactRuntimeDigest,
	computeStudyInstrumentDigest,
	encodeStudyJSON,
	gradeStudyEvidence,
	hashStudyBytes,
	readArtifact,
	readStudyResult,
	valueToWire,
} from '@orkestrel/study/server'
import { collect, waitForDelay } from '@orkestrel/test'
import { RegressionTrainer, Regressor, isRegression, isRegressionSample } from '@src/core'
import { randomUUID } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { REGRESSION_LINEAR_ARTIFACT, REGRESSION_NONLINEAR_SAMPLES } from './setup.js'

/** Declares the complete comparison before execution. */
export const REGRESSION_STUDY_DEFINITION: StudyDefinition = Object.freeze({
	name: 'regression',
	version: '1',
	question:
		'Does a fixed longer fit meet the declared curve accuracy and preserve its predictions after JSON restoration?',
	purpose: 'mechanism',
	driver: 'regression',
	arms: Object.freeze(['initial', 'baseline', 'trained']),
	scenarios: Object.freeze(['curve']),
	order: Object.freeze([Object.freeze(['initial', 'baseline', 'trained'])]),
	retries: 0,
	rubric: 'regression',
})

/** Bounds cooperative execution and retained JSON without implying model usage. */
export const REGRESSION_STUDY_BOUNDS: StudyBounds = Object.freeze({
	request: Object.freeze({ duration: 5000, calls: 1, tokens: 1, bytes: 65_536 }),
	goal: Object.freeze({ duration: 5000, calls: 1, tokens: 1, bytes: 65_536 }),
	trial: Object.freeze({ duration: 15_000, calls: 3, tokens: 3, bytes: 262_144 }),
	series: Object.freeze({ duration: 30_000, calls: 9, tokens: 9, bytes: 1_048_576 }),
})

/** Fixes fitting settings independently of the grading truth. */
export const REGRESSION_STUDY_PROFILE = Object.freeze({
	epochs: Object.freeze({ initial: 0, baseline: 220, trained: 880 }),
	options: Object.freeze({ hidden: 4, rate: 0.05, seed: 12, decay: 0 }),
	bounds: REGRESSION_STUDY_BOUNDS,
})

/** Supplies withheld inputs without exposing their grading population or targets. */
export const REGRESSION_STUDY_QUERIES: readonly number[] = Object.freeze([
	-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75,
])

/** Declares training followed by prediction and restoration over the same artifact. */
export const REGRESSION_STUDY_SCENARIOS: readonly StudyScenario[] = Object.freeze([
	Object.freeze({
		id: 'curve',
		goals: Object.freeze([
			Object.freeze({ id: 'fit', input: valueToWire(REGRESSION_NONLINEAR_SAMPLES) }),
			Object.freeze({ id: 'predict', input: REGRESSION_STUDY_QUERIES }),
			Object.freeze({ id: 'restore', input: REGRESSION_STUDY_QUERIES }),
		]),
	}),
])

/** Keeps development and reserved confirmation truth outside executed goal input. */
export const REGRESSION_STUDY_RUBRIC: StudyRubric = Object.freeze({
	version: '1',
	criteria: Object.freeze([
		...[
			{ id: 'development', input: [-1.75, -0.75, 0.25, 1.25] },
			{ id: 'confirmation', input: [-1.25, -0.25, 0.75, 1.75] },
		].map(({ id, input }): StudyCriterion =>
			Object.freeze({
				id,
				scenario: 'curve',
				goal: 'predict',
				method: 'state',
				critical: true,
				assertion: Object.freeze({
					input: Object.freeze(input),
					output: Object.freeze(input.map((value) => 2 * Math.tanh(1.4 * value - 0.3) + 0.5)),
					tolerance: 0.15,
				}),
			}),
		),
		Object.freeze({
			id: 'restoration',
			scenario: 'curve',
			goal: 'restore',
			method: 'state',
			critical: true,
			assertion: REGRESSION_STUDY_QUERIES,
		}),
		Object.freeze({
			id: 'complete',
			scenario: 'curve',
			goal: 'fit',
			method: 'state',
			critical: true,
			assertion: Object.freeze(['fit', 'predict', 'restore']),
		}),
	]),
})

/** Opens isolated learner state for each declared arm. */
export class RegressionStudyDriver implements StudyDriverInterface {
	open(trial: StudyTrial, signal: AbortSignal): Promise<StudySessionInterface> {
		signal.throwIfAborted()
		if (
			trial.scenario !== 'curve' ||
			(trial.arm !== 'initial' && trial.arm !== 'baseline' && trial.arm !== 'trained')
		)
			throw new StudyError('CONFIG', 'Use a declared regression study arm and curve scenario.')
		return Promise.resolve(new RegressionStudySession(REGRESSION_STUDY_PROFILE.epochs[trial.arm]))
	}
}

/** Retains a fitted artifact across one trial's declared goals. */
export class RegressionStudySession implements StudySessionInterface {
	readonly #epochs: number
	#artifact: Regression | undefined

	constructor(epochs: number) {
		this.#epochs = epochs
	}

	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		context.signal.throwIfAborted()
		const value = goal.id === 'fit' ? await this.#fit(goal, context) : this.#predict(goal)
		context.signal.throwIfAborted()
		await context.evidence.append({ event: goal.id, goal: goal.id, value })
		return { value, partial: false }
	}

	close(): Promise<void> {
		this.#artifact = undefined
		return Promise.resolve()
	}

	async #fit(goal: StudyGoal, context: StudyContext): Promise<JSONValue> {
		if (!arrayOf(isRegressionSample)(goal.input))
			throw new StudyError('CONFIG', 'Supply the declared regression training samples.')
		const iterator = new RegressionTrainer({
			...REGRESSION_STUDY_PROFILE.options,
			epochs: Math.max(1, this.#epochs),
			yield: () => waitForDelay(0),
		}).fit(goal.input, context.signal)
		try {
			const first = await iterator.next()
			if (first.done) throw new StudyError('FAULT', 'The learner returned no initial artifact.')
			const steps = this.#epochs === 0 ? [first.value] : [first.value, ...(await collect(iterator))]
			const final = steps.at(-1)
			if (final === undefined)
				throw new StudyError('FAULT', 'The learner returned no retained artifact.')
			this.#artifact = final.artifact
			return valueToWire({
				artifact: final.artifact,
				steps: steps.map(({ epoch, loss }) => ({ epoch, loss })),
			})
		} finally {
			await iterator.return()
		}
	}

	#predict(goal: StudyGoal): JSONValue {
		if (
			(goal.id !== 'predict' && goal.id !== 'restore') ||
			!arrayOf(isFiniteNumber)(goal.input) ||
			this.#artifact === undefined
		)
			throw new StudyError('CONFIG', 'Fit an artifact before the declared prediction goals.')
		const serialized = JSON.stringify(this.#artifact)
		const predictor = new Regressor(goal.id === 'restore' ? parseJSON(serialized) : this.#artifact)
		return valueToWire({
			input: goal.input,
			output: goal.input.map((input) => predictor.predict([input])),
			...(goal.id === 'restore' ? { serialized, artifact: predictor.artifact } : {}),
		})
	}
}

/** Grades retained observations without executing the learner again. */
export function gradeRegressionStudy(target: StudyGradeTarget): StudyGradeVerdict {
	if (target.criterion.method !== 'state')
		throw new StudyError('CONFIG', 'Use state criteria for the regression mechanism study.')
	const absent: StudyGradeVerdict = {
		verdict: 'unknown',
		method: 'state',
		reason: 'Required retained evidence is unavailable.',
		references: [],
	}
	if (target.attempt === undefined) return absent
	const fit = target.evidence.find((row) => row.goal === 'fit' && row.event === 'fit')
	const prediction = target.evidence.find(
		(row) => row.goal === 'predict' && row.event === 'predict',
	)
	const restoration = target.evidence.find(
		(row) => row.goal === 'restore' && row.event === 'restore',
	)
	if (target.criterion.id === 'development' || target.criterion.id === 'confirmation') {
		if (prediction === undefined) return absent
		const expected = target.criterion.assertion
		if (
			!recordOf({
				input: arrayOf(isFiniteNumber),
				output: arrayOf(isFiniteNumber),
				tolerance: isFiniteNumber,
			})(expected) ||
			expected.input.length === 0 ||
			expected.input.length !== expected.output.length ||
			expected.tolerance < 0
		)
			throw new StudyError(
				'CONFIG',
				'Declare matched regression targets and a nonnegative tolerance.',
			)
		const observed = prediction.value
		const references: readonly StudyReference[] = [
			{ file: 'evidence', row: target.evidence.indexOf(prediction) },
		]
		if (
			!recordOf({ input: arrayOf(isFiniteNumber), output: arrayOf(isFiniteNumber) })(observed) ||
			observed.input.length !== observed.output.length ||
			new Set(observed.input).size !== observed.input.length
		)
			return {
				verdict: 'unsuccessful',
				method: 'state',
				reason: 'Retained prediction inputs and outputs are malformed.',
				references,
			}
		const errors = expected.input.map((input, position) => {
			const output = observed.output[observed.input.indexOf(input)]
			const truth = expected.output[position]
			return output === undefined || truth === undefined ? undefined : Math.abs(output - truth)
		})
		if (errors.some((error) => error === undefined)) return absent
		return {
			verdict: errors.every((error) => error !== undefined && error <= expected.tolerance)
				? 'achieved'
				: 'unsuccessful',
			method: 'state',
			reason: `Absolute errors ${errors.join(', ')}; declared limit ${expected.tolerance}.`,
			references,
		}
	}
	if (fit === undefined || prediction === undefined || restoration === undefined) return absent
	const fitted = fit.value
	const predicted = prediction.value
	const restored = restoration.value
	const references: readonly StudyReference[] = [fit, prediction, restoration].map((row) => ({
		file: 'evidence',
		row: target.evidence.indexOf(row),
	}))
	if (target.criterion.id === 'restoration') {
		const achieved =
			recordOf({
				artifact: isRegression,
				steps: arrayOf(recordOf({ epoch: isFiniteNumber, loss: isFiniteNumber })),
			})(fitted) &&
			recordOf({ input: arrayOf(isFiniteNumber), output: arrayOf(isFiniteNumber) })(predicted) &&
			recordOf({
				input: arrayOf(isFiniteNumber),
				output: arrayOf(isFiniteNumber),
				serialized: isString,
				artifact: isRegression,
			})(restored) &&
			canonicalStringify(predicted.input) === canonicalStringify(target.criterion.assertion) &&
			predicted.output.length === predicted.input.length &&
			canonicalStringify(restored.input) === canonicalStringify(predicted.input) &&
			canonicalStringify(restored.output) === canonicalStringify(predicted.output) &&
			canonicalStringify(restored.artifact) === canonicalStringify(fitted.artifact) &&
			canonicalStringify(parseJSON(restored.serialized)) === canonicalStringify(fitted.artifact)
		return {
			verdict: achieved ? 'achieved' : 'unsuccessful',
			method: 'state',
			reason:
				'Compares the retained JSON artifact and restored predictions with their original values.',
			references,
		}
	}
	if (target.criterion.id !== 'complete')
		throw new StudyError('CONFIG', 'Use a declared regression criterion.')
	const goals = target.criterion.assertion
	const achieved =
		arrayOf(isString)(goals) &&
		canonicalStringify(target.attempt.observations.map((observation) => observation.goal)) ===
			canonicalStringify(goals) &&
		target.attempt.executed &&
		target.attempt.failure === undefined &&
		target.evidence.length === goals.length &&
		target.attempt.observations.every((observation, position) => {
			const row = target.evidence[position]
			return (
				observation.executed &&
				observation.failure === undefined &&
				observation.product !== undefined &&
				!observation.product.partial &&
				row?.goal === observation.goal &&
				row.event === observation.goal &&
				canonicalStringify(row.value) === canonicalStringify(observation.product.value)
			)
		}) &&
		recordOf({
			artifact: isRegression,
			steps: arrayOf(recordOf({ epoch: isFiniteNumber, loss: isFiniteNumber })),
		})(fitted) &&
		fitted.steps.length > 0 &&
		fitted.steps.every((step, position) => step.epoch === position) &&
		recordOf({ input: arrayOf(isFiniteNumber), output: arrayOf(isFiniteNumber) })(predicted) &&
		canonicalStringify(predicted.input) === canonicalStringify(REGRESSION_STUDY_QUERIES) &&
		predicted.output.length === REGRESSION_STUDY_QUERIES.length
	return {
		verdict: achieved ? 'achieved' : 'unsuccessful',
		method: 'state',
		reason: 'Checks the complete executed goal horizon and its retained finite observations.',
		references: [...references, { file: 'attempt' }],
	}
}

/** Executes the declared source study into an absent caller-selected custody directory. */
export async function executeRegressionStudy(
	directory: string,
	signal: AbortSignal,
): Promise<StudySealedResult> {
	const root = realpathSync(fileURLToPath(new URL('..', import.meta.url)))
	const consumer = createRequire(join(root, 'package.json'))
	const study = createRequire(consumer.resolve('@orkestrel/study/package.json'))
	const studyRoot = dirname(realpathSync(consumer.resolve('@orkestrel/study/package.json')))
	const roots = [
		...new Set([
			...['study', 'tool', 'budget', 'abort', 'timeout'].map((name) =>
				dirname(realpathSync(study.resolve(`@orkestrel/${name}/package.json`))),
			),
			...['contract', 'test'].map((name) =>
				dirname(realpathSync(consumer.resolve(`@orkestrel/${name}/package.json`))),
			),
		]),
	]
	const options: ArtifactLoaderOptions = {
		roots,
		entries: [
			join(studyRoot, 'dist/src/core/index.js'),
			join(studyRoot, 'dist/src/server/index.js'),
		],
		source: { root: join(root, 'src/core'), entry: join(root, 'src/core/index.ts') },
	}
	const code = new ArtifactLoader(options)
	const instrument = new ArtifactLoader({
		...options,
		assets: ['tests/setupStudy.ts', 'tests/setup.ts', 'tests/studies/regression.test.ts'].map(
			(path) => join(root, path),
		),
	})
	const inventory = code.inspect()
	const entry = readArtifact(join(studyRoot, 'dist/bin/main.js')).digest
	const manifest: StudyManifest = {
		id: randomUUID(),
		created: new Date().toISOString(),
		definition: REGRESSION_STUDY_DEFINITION,
		scenarios: REGRESSION_STUDY_SCENARIOS,
		identity: {
			runtime: computeArtifactRuntimeDigest(inventory),
			content: computeArtifactContentDigest(inventory, entry),
			agent: inventory.digest,
			subject: inventory.digest,
			provider: undefined,
			instrument: computeStudyInstrumentDigest(entry, instrument.inspect().digest),
			fixtures: hashStudyBytes(
				encodeStudyJSON({
					definition: REGRESSION_STUDY_DEFINITION,
					scenarios: REGRESSION_STUDY_SCENARIOS,
				}),
			),
			profile: hashStudyBytes(encodeStudyJSON(REGRESSION_STUDY_PROFILE)),
		},
		schedule: buildStudySchedule(REGRESSION_STUDY_DEFINITION, REGRESSION_STUDY_SCENARIOS),
		bounds: REGRESSION_STUDY_BOUNDS,
		qualification: undefined,
		host: {
			node: process.version,
			execution:
				'In-process source study; fingerprints do not claim captured loading, portable replay, or process isolation.',
		},
	}
	const store = new StudyResultStore({ directory, manifest })
	await store.create()
	await new StudySeries({ manifest, driver: new RegressionStudyDriver(), store, signal }).execute()
	code.verify()
	instrument.verify()
	await store.seal()
	const result = await readStudyResult(directory)
	if (result.status !== 'sealed')
		throw new StudyError('CUSTODY', 'The regression study did not retain a sealed result.')
	return result
}

/** Retains independent grading over reopened execution evidence. */
export async function assessRegressionStudy(result: StudySealedResult): Promise<StudyAssessment> {
	const rubric = encodeStudyJSON(REGRESSION_STUDY_RUBRIC)
	const assessment: StudyAssessment = {
		result: result.seal.id,
		rubric: hashStudyBytes(rubric),
		grader: 'regression-analytic-v1',
		instrument: hashStudyBytes(
			encodeStudyJSON([
				readArtifact(fileURLToPath(import.meta.url)).digest,
				result.manifest.identity.instrument,
			]),
		),
		attempts: result.attempts.map((attempt) => attempt.trial.id),
		labels: undefined,
		judgments: gradeStudyEvidence(
			{
				manifest: result.manifest,
				rubric: REGRESSION_STUDY_RUBRIC,
				attempts: result.attempts,
				evidence: await collectStudyEvidence(result),
			},
			gradeRegressionStudy,
		),
	}
	const store = new StudyAssessmentStore({ result, rubric })
	const id = await store.write(assessment)
	const retained = await store.read(id)
	if (retained === undefined)
		throw new StudyError('CUSTODY', 'The regression assessment was not retained.')
	return retained
}

/** Builds inert retained observations for testing the grader's numerical decisions. */
export function buildRegressionStudyTarget(criterion: string): StudyGradeTarget {
	const selected = REGRESSION_STUDY_RUBRIC.criteria.find((entry) => entry.id === criterion)
	if (selected === undefined)
		throw new StudyError('CONFIG', 'Select a declared regression criterion.')
	const output = REGRESSION_STUDY_QUERIES.map((input) => 2 * Math.tanh(1.4 * input - 0.3) + 0.5)
	const evidence: readonly StudyEvidence[] = [
		{
			event: 'fit',
			goal: 'fit',
			value: valueToWire({
				artifact: REGRESSION_LINEAR_ARTIFACT,
				steps: [{ epoch: 0, loss: 0.5 }],
			}),
		},
		{ event: 'predict', goal: 'predict', value: { input: REGRESSION_STUDY_QUERIES, output } },
		{
			event: 'restore',
			goal: 'restore',
			value: valueToWire({
				input: REGRESSION_STUDY_QUERIES,
				output,
				artifact: REGRESSION_LINEAR_ARTIFACT,
				serialized: JSON.stringify(REGRESSION_LINEAR_ARTIFACT),
			}),
		},
	]
	const trial: StudyTrial = { id: 'r1-s1-a1', scenario: 'curve', arm: 'initial', repetition: 1 }
	return {
		trial,
		criterion: selected,
		evidence,
		attempt: {
			trial,
			executed: true,
			failure: undefined,
			duration: 0,
			observations: evidence.map((row) => ({
				goal: row.goal,
				executed: true,
				failure: undefined,
				duration: 0,
				usage: [],
				product: { value: row.value, partial: false },
			})),
		},
	}
}
