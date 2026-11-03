import type { CostEvent, CostRow } from '@app/core'
import { describe, expect, it } from 'vitest'
import {
	COST_EPOCHS,
	COST_FEATURES,
	COST_FLOOR,
	COST_STRIDE,
	CostStudy,
	buildCostCases,
	buildCostWork,
	computeCostFeatures,
} from '@app/core'
import { isRegression } from '@src/core'
import { createCostTestExecutor } from '../../setupServer.js'

describe('CostStudy', () => {
	it('fits only declared training rows and retains held-out paired evidence with real workers', async () => {
		const study = new CostStudy({
			executor: createCostTestExecutor(),
			profile: 'Node integration test',
		})
		const events: CostEvent[] = []
		const observations: CostRow[] = []
		const mutations: Array<readonly boolean[]> = []
		for await (const event of study.execute(new AbortController().signal)) {
			events.push(event)
			expect(Object.isFrozen(event)).toBe(true)
			if (event.phase === 'measure') {
				observations.push(structuredClone(event.row))
				const first = event.row.pairs[0]
				if (first === undefined) throw new Error('A measured row must contain paired evidence.')
				mutations.push([
					Reflect.set(event.row, 'inline', Number.MAX_VALUE),
					Reflect.set(event.row, 'split', 'test'),
					Reflect.set(event.row, 'count', 512),
					Reflect.set(event.row.samples.inline, '0', Number.MAX_VALUE),
					Reflect.set(first, 'worker', Number.MAX_VALUE),
					Reflect.set(first.order, '0', 'changed'),
				])
			}
		}
		const complete = events.find((event) => event.phase === 'complete')
		if (complete === undefined) throw new Error('The study must produce a completed report.')
		const result = complete.result
		expect(result.version).toBe(3)
		expect(result.protocol.id).toBe('reason-cost-v3')
		expect(result.method).toBe('paired-replay')
		expect(result.rows).toHaveLength(buildCostCases().length)
		expect(result.rows).toEqual(observations)
		expect(mutations).toHaveLength(result.rows.length)
		expect(mutations.every((attempts) => attempts.every((changed) => !changed))).toBe(true)
		expect(
			result.rows.every(
				(row) =>
					row.parity &&
					row.pairs.length === 3 &&
					Number.isFinite(row.inline) &&
					Number.isFinite(row.worker),
			),
		).toBe(true)
		expect(result.rows.filter((row) => row.split === 'test')).toHaveLength(6)
		expect(
			result.metrics.every(
				(metric) => metric.count === 6 && metric.duration >= 0 && metric.overhead >= 0,
			),
		).toBe(true)
		expect(isRegression(result.artifacts.linear)).toBe(true)
		expect(result.metrics.map((metric) => metric.policy)).toEqual([
			'inline',
			'worker',
			'threshold',
			'linear',
			'dense',
		])
		for (const metric of result.metrics) {
			expect(metric.selections.map((selection) => selection.id)).toEqual(
				result.rows.filter((row) => row.split === 'test').map((row) => row.id),
			)
			expect(metric.route + metric.overhead).toBeCloseTo(metric.regret, 9)
			expect(metric.mean * metric.count).toBeCloseTo(metric.regret, 9)
			expect(metric.p95).toBe(metric.maximum)
			expect(Object.isFrozen(metric.selections)).toBe(true)
			expect(metric.selections.every(Object.isFrozen)).toBe(true)
		}
		expect(Object.isFrozen(result.threshold)).toBe(true)
		expect(Object.isFrozen(result.disputed)).toBe(true)
		const linearChoices = result.metrics.find((metric) => metric.policy === 'linear')?.selections
		const denseChoices = result.metrics.find((metric) => metric.policy === 'dense')?.selections
		expect(result.disputed).toEqual(
			linearChoices
				?.filter((selection, index) => selection.choice !== denseChoices?.[index]?.choice)
				.map((selection) => selection.id),
		)
		expect(isRegression(result.artifacts.dense)).toBe(true)
		expect(result.losses.every((loss) => Number.isFinite(loss.loss))).toBe(true)
		const reported = Array.from(
			{ length: COST_EPOCHS / COST_STRIDE + 1 },
			(_, index) => index * COST_STRIDE,
		)
		expect(reported.at(-1)).toBe(COST_EPOCHS)
		for (const model of ['linear', 'dense']) {
			expect(
				result.losses.filter((loss) => loss.model === model).map((loss) => loss.epoch),
			).toEqual(reported)
		}
		expect(events.filter((event) => event.phase === 'train')).toHaveLength(result.losses.length)
		const [training, contaminated] = [
			result.rows.filter((row) => row.split === 'train'),
			result.rows,
		].map((rows) => {
			const samples = rows.flatMap((row) => [
				[
					...computeCostFeatures(row.count, row.factors, 'inline'),
					Math.log(Math.max(row.inline, COST_FLOOR)),
				],
				[
					...computeCostFeatures(row.count, row.factors, 'worker'),
					Math.log(Math.max(row.worker, COST_FLOOR)),
				],
			])
			return Array.from({ length: COST_FEATURES.length + 1 }, (_, column) => {
				const values = samples.map((sample) => {
					const value = sample[column]
					if (value === undefined) throw new Error('Expected a complete normalization column.')
					return value
				})
				const mean = values.reduce((sum, value) => sum + value, 0) / values.length
				const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length
				return { mean, deviation: variance === 0 ? 1 : Math.sqrt(variance) }
			})
		})
		if (training === undefined || contaminated === undefined)
			throw new Error('Expected training and held-out contamination controls.')
		expect(training[0]).not.toEqual(contaminated[0])
		for (const artifact of Object.values(result.artifacts)) {
			for (const [column, scale] of [...artifact.features, artifact.target].entries()) {
				const expected = training[column]
				if (expected === undefined) throw new Error('Expected a training normalization scale.')
				expect(scale.mean).toBeCloseTo(expected.mean, 12)
				expect(scale.deviation).toBeCloseTo(expected.deviation, 12)
			}
			expect(artifact.features).not.toEqual(contaminated.slice(0, COST_FEATURES.length))
		}
		expect(
			[
				result,
				result.features,
				result.rows,
				...result.rows.flatMap((row) => [
					row,
					row.samples,
					row.samples.inline,
					row.samples.worker,
					row.pairs,
					...row.pairs.flatMap((pair) => [pair, pair.order]),
				]),
				result.losses,
				...result.losses,
				result.metrics,
				...result.metrics,
				result.artifacts,
				...Object.values(result.artifacts).flatMap((artifact) => [
					artifact,
					artifact.features,
					...artifact.features,
					artifact.target,
					artifact.hidden,
					...artifact.hidden.flatMap((unit) => [unit, unit.weights]),
					artifact.output,
					artifact.output.weights,
				]),
			].every(Object.isFrozen),
		).toBe(true)
		await expect(study.execute(new AbortController().signal).next()).rejects.toThrow(
			'Create another study',
		)
	}, 30000)

	it('stops training at the next epoch when observation aborts, and releases its workers', async () => {
		const executor = createCostTestExecutor()
		const controller = new AbortController()
		const study = new CostStudy({ executor, profile: 'Node training abort test' })
		const epochs: number[] = []
		const failure: unknown = await Array.fromAsync(study.execute(controller.signal), (event) => {
			if (event.phase !== 'train') return
			epochs.push(event.epoch)
			controller.abort()
		}).catch((error: unknown) => error)
		expect(failure).toMatchObject({ name: 'AbortError' })
		expect(epochs).toEqual([0])
		await expect(
			executor.execute(buildCostWork(2, 3), new AbortController().signal),
		).rejects.toThrow('queue is destroyed')
	}, 10000)

	it('cleans real worker resources when observation is aborted between bounded measurements', async () => {
		const executor = createCostTestExecutor()
		const controller = new AbortController()
		const study = new CostStudy({ executor, profile: 'Node abort test' })
		const iterator = study.execute(controller.signal)
		const first = await iterator.next()
		expect(first.value).toMatchObject({ phase: 'measure' })
		controller.abort()
		await expect(iterator.next()).rejects.toMatchObject({ name: 'AbortError' })
		await expect(
			executor.execute(buildCostWork(2, 3), new AbortController().signal),
		).rejects.toThrow('queue is destroyed')
	}, 10000)
})
