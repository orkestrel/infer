import type { Regression, RegressionSample, RegressionStep } from '@src/core'
import type {
	CostEvent,
	CostExecutorInterface,
	CostFormula,
	CostMetric,
	CostModel,
	CostPair,
	CostPolicy,
	CostResult,
	CostRow,
	CostRule,
	CostSelection,
	CostStudyOptions,
	CostTraining,
	CostTrial,
	CostVenue,
	CostWork,
} from './types.js'
import { RegressionTrainer, cloneRegression } from '@src/core'
import { COST_EPOCHS, COST_FEATURES, COST_PROTOCOL, COST_REPETITIONS } from './constants.js'
import { CostEngine } from './CostEngine.js'
import { CostError } from './errors.js'
import {
	buildCostCases,
	buildCostRow,
	buildCostSelection,
	buildCostWork,
	computeCostFeatures,
	fitCostLine,
	fitCostRule,
	matchesCostResults,
	predictCostFormula,
	selectCostRule,
	summarizeCostSelections,
} from './helpers.js'
import { predictCosts } from './inferers.js'

/** Measures real execution paths and fits frozen regressors from training rows alone. */
export class CostStudy {
	readonly #executor: CostExecutorInterface
	readonly #profile: string
	readonly #engine: CostEngine
	#started = false

	constructor(options: CostStudyOptions) {
		this.#executor = options.executor
		this.#profile = options.profile
		this.#engine = new CostEngine()
	}

	async *execute(signal: AbortSignal): AsyncGenerator<CostEvent, void, void> {
		if (this.#started)
			throw new CostError(
				'Create another study before collecting another measurement series.',
				'STATE',
			)
		this.#started = true
		const started = performance.now()
		const rows: CostRow[] = []
		try {
			signal.throwIfAborted()
			const warm = buildCostWork(4, 4)
			const reference = this.#engine.execute(warm)
			const parallel = await this.#executor.execute(warm, signal)
			if (!matchesCostResults(reference, parallel))
				throw new CostError('Worker warmup returned a different complete result.', 'PARITY')
			const cases = buildCostCases()
			for (const [position, workload] of cases.entries()) {
				const work = buildCostWork(workload.count, workload.factors)
				const pairs: CostPair[] = []
				for (const repetition of Array.from({ length: COST_REPETITIONS }, (_, index) => index)) {
					await this.#yield(signal)
					pairs.push(await this.#measure(work, (position + repetition) % 2 === 0, signal))
				}
				const row = buildCostRow(workload, pairs)
				rows.push(row)
				yield Object.freeze({ phase: 'measure', row, completed: position + 1, total: cases.length })
			}
			const samples = rows
				.filter((row) => row.split === 'train')
				.flatMap((row): readonly RegressionSample[] => [
					{
						input: computeCostFeatures(row.count, row.factors, 'inline'),
						output: Math.log1p(row.inline),
					},
					{
						input: computeCostFeatures(row.count, row.factors, 'worker'),
						output: Math.log1p(row.worker),
					},
				])
			const linear = yield* this.#train('linear', 0, samples, signal)
			const dense = yield* this.#train('dense', 8, samples, signal)
			const baselines = Object.freeze({
				threshold: fitCostRule(rows),
				formula: Object.freeze({
					inline: fitCostLine(rows, 'inline'),
					worker: fitCostLine(rows, 'worker'),
				}),
			})
			const held = rows.filter((row) => row.split === 'test')
			const metrics = Object.freeze([
				this.#gradeFixed('inline', held),
				this.#gradeFixed('worker', held),
				...this.#gradeControls(held, baselines.threshold, baselines.formula),
				this.#gradeModel('linear', linear.artifact, held),
				this.#gradeModel('dense', dense.artifact, held),
			])
			const result: CostResult = Object.freeze({
				version: 2,
				protocol: COST_PROTOCOL,
				method: 'paired-replay',
				profile: this.#profile,
				date: new Date().toISOString(),
				duration: performance.now() - started,
				features: Object.freeze([...COST_FEATURES]),
				rows: Object.freeze([...rows]),
				losses: Object.freeze([...linear.losses, ...dense.losses]),
				metrics,
				artifacts: Object.freeze({
					linear: cloneRegression(linear.artifact),
					dense: cloneRegression(dense.artifact),
				}),
				baselines,
				parity: true,
			})
			signal.throwIfAborted()
			yield Object.freeze({ phase: 'complete', result })
		} finally {
			this.#engine.destroy()
			await this.#executor.destroy()
		}
	}

	async #measure(work: CostWork, inline: boolean, signal: AbortSignal): Promise<CostPair> {
		const order: readonly CostVenue[] = inline ? ['inline', 'worker'] : ['worker', 'inline']
		const trials: CostTrial[] = []
		for (const venue of order) {
			signal.throwIfAborted()
			const started = performance.now()
			const results =
				venue === 'inline' ? this.#engine.execute(work) : await this.#executor.execute(work, signal)
			trials.push({ venue, duration: performance.now() - started, results })
		}
		const local = trials.find((trial) => trial.venue === 'inline')
		const parallel = trials.find((trial) => trial.venue === 'worker')
		if (local === undefined || parallel === undefined)
			throw new CostError('A paired measurement did not execute both locations.', 'STATE')
		if (!matchesCostResults(local.results, parallel.results))
			throw new CostError('The worker result differs from the complete inline result.', 'PARITY')
		return { inline: local.duration, worker: parallel.duration, order }
	}

	async *#train(
		model: CostModel,
		hidden: number,
		samples: readonly RegressionSample[],
		signal: AbortSignal,
	): AsyncGenerator<CostEvent, CostTraining, void> {
		const trainer = new RegressionTrainer({
			hidden,
			epochs: COST_EPOCHS,
			rate: 0.03,
			seed: 20261102,
			decay: 0.0001,
			yield: () => this.#yield(signal),
		})
		const steps: RegressionStep[] = []
		for await (const step of trainer.fit(samples, signal)) {
			steps.push(step)
			yield Object.freeze({
				phase: 'train',
				model,
				epoch: step.epoch,
				loss: step.loss,
				artifact: step.artifact,
			})
		}
		const final = steps.at(-1)
		if (final === undefined)
			throw new CostError('Training returned no parameter artifact.', 'STATE')
		return Object.freeze({
			artifact: final.artifact,
			losses: Object.freeze(
				steps.map((step) => Object.freeze({ model, epoch: step.epoch, loss: step.loss })),
			),
		})
	}

	#gradeFixed(venue: CostVenue, rows: readonly CostRow[]): CostMetric {
		return summarizeCostSelections(
			venue,
			rows.map((row) => buildCostSelection(row, venue, 0)),
		)
	}

	#gradeControls(
		rows: readonly CostRow[],
		rule: CostRule,
		formula: CostFormula,
	): readonly CostMetric[] {
		return ['threshold', 'formula'].map((policy) => {
			const selections = rows.map((row) => {
				const started = performance.now()
				const choice =
					policy === 'threshold'
						? selectCostRule(rule, row.count, row.factors)
						: predictCostFormula(formula, row.count, row.factors).choice
				return buildCostSelection(row, choice, performance.now() - started)
			})
			return summarizeCostSelections(policy === 'threshold' ? 'threshold' : 'formula', selections)
		})
	}

	#gradeModel(policy: CostPolicy, artifact: Regression, rows: readonly CostRow[]): CostMetric {
		const selections = rows.map((row): CostSelection => {
			const started = performance.now()
			const prediction = predictCosts(artifact, row.count, row.factors)
			const overhead = performance.now() - started
			return buildCostSelection(row, prediction.choice, overhead)
		})
		return summarizeCostSelections(policy, selections)
	}

	async #yield(signal: AbortSignal): Promise<void> {
		signal.throwIfAborted()
		await new Promise((resolve) => setTimeout(resolve, 0))
		signal.throwIfAborted()
	}
}
