import { RegressionError, RegressionTrainer, Regressor, yieldRegressionTurn } from '@src/core'
import { collect, createRecorder } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_IDENTITY_SAMPLES,
	REGRESSION_NONLINEAR_SAMPLES,
	createRegressionOptions,
	fitRegressor,
} from '../../setup.js'

describe('RegressionTrainer', () => {
	it('rejects a supplied null option at the JavaScript boundary', () => {
		expect(() =>
			Reflect.construct(RegressionTrainer, [{ ...createRegressionOptions(), hidden: null }]),
		).toThrow(RegressionError)
	})

	it('fits the documented line with an exact complete parameter update', async () => {
		const trainer = new RegressionTrainer(createRegressionOptions())
		const steps = await collect(trainer.fit(REGRESSION_IDENTITY_SAMPLES))
		expect(steps.map((step) => step.loss)).toEqual([0.5, 0])
		const final = steps.at(-1)
		if (final === undefined) throw new Error('Expected a fitted artifact.')
		expect(new Regressor(final.artifact).predict([2])).toBe(2)
		expect(Object.isFrozen(final.artifact.output.weights)).toBe(true)
	})

	it('learns a nonlinear analytic function and reproduces a seeded fit', async () => {
		const options = createRegressionOptions({ hidden: 4, epochs: 220, rate: 0.05, seed: 12 })
		const first = await collect(new RegressionTrainer(options).fit(REGRESSION_NONLINEAR_SAMPLES))
		const second = await collect(new RegressionTrainer(options).fit(REGRESSION_NONLINEAR_SAMPLES))
		const initial = first[0]
		const final = first.at(-1)
		if (initial === undefined || final === undefined) throw new Error('Expected fitting progress.')
		expect(final.loss).toBeLessThan(initial.loss * 0.05)
		expect(second.at(-1)?.artifact).toEqual(final.artifact)
		const prediction = new Regressor(final.artifact).predict([0.25])
		expect(Math.abs(prediction - (2 * Math.tanh(1.4 * 0.25 - 0.3) + 0.5))).toBeLessThan(0.15)
	})

	it('fits a curve at withheld inputs with no options at all', async () => {
		const steps = await collect(new RegressionTrainer().fit(REGRESSION_NONLINEAR_SAMPLES))
		const final = steps.at(-1)
		if (final === undefined) throw new Error('Expected fitting progress.')
		expect(steps).toHaveLength(2001)
		expect(final.loss).toBeLessThan(0.001)
		const predictor = new Regressor(final.artifact)
		for (const input of [-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]) {
			expect(
				Math.abs(predictor.predict([input]) - (2 * Math.tanh(1.4 * input - 0.3) + 0.5)),
			).toBeLessThan(0.15)
		}
	})

	it('refuses a bare number in place of options', () => {
		expect(() => Reflect.construct(RegressionTrainer, [1000])).toThrow(RegressionError)
	})

	it('holds the next epoch until the supplied yield resolves', async () => {
		const gate = Promise.withResolvers<void>()
		const order: string[] = []
		const fit = new RegressionTrainer(createRegressionOptions({ yield: () => gate.promise })).fit(
			REGRESSION_IDENTITY_SAMPLES,
		)
		await fit.next()
		const epoch = fit.next().then(() => order.push('epoch'))
		await yieldRegressionTurn()
		expect(order).toEqual([])
		gate.resolve()
		await epoch
		expect(order).toEqual(['epoch'])
	})

	it('calls a supplied yield once between each pair of epochs', async () => {
		const recorder = createRecorder<readonly []>()
		const steps = await collect(
			new RegressionTrainer(
				createRegressionOptions({
					epochs: 3,
					yield: () => {
						recorder.handler()
						return Promise.resolve()
					},
				}),
			).fit(REGRESSION_IDENTITY_SAMPLES),
		)
		expect(steps.map((step) => step.epoch)).toEqual([0, 1, 2, 3])
		expect(recorder.calls).toHaveLength(3)
	})

	it('moves predictions by a shift of the target and nothing else, unlike log1p', async () => {
		const options = createRegressionOptions({ hidden: 4, epochs: 200, rate: 0.1, seed: 12 })
		const costs = REGRESSION_NONLINEAR_SAMPLES.map((sample) => ({
			input: sample.input,
			cost: Math.exp(sample.output) / 1000,
		}))
		const inputs = [-1.5, -0.5, 0.5, 1.5]
		const unit = Math.log(1000)
		const logSmall = await fitRegressor(
			costs.map(({ input, cost }) => ({ input, output: Math.log(cost) })),
			options,
		)
		const logLarge = await fitRegressor(
			costs.map(({ input, cost }) => ({ input, output: Math.log(cost * 1000) })),
			options,
		)
		for (const input of inputs) {
			expect(logLarge.predict([input]) - logSmall.predict([input])).toBeCloseTo(unit, 6)
		}
		const log1pSmall = await fitRegressor(
			costs.map(({ input, cost }) => ({ input, output: Math.log1p(cost) })),
			options,
		)
		const log1pLarge = await fitRegressor(
			costs.map(({ input, cost }) => ({ input, output: Math.log1p(cost * 1000) })),
			options,
		)
		const gaps = inputs.map((input) => log1pLarge.predict([input]) - log1pSmall.predict([input]))
		expect(Math.max(...gaps) - Math.min(...gaps)).toBeGreaterThan(0.1)
	})

	it('isolates concurrent fits and their caller-owned inputs', async () => {
		const trainer = new RegressionTrainer(createRegressionOptions())
		const samples = [
			{ input: [-1], output: -1 },
			{ input: [1], output: 1 },
		]
		const iterator = trainer.fit(samples)
		const initial = await iterator.next()
		expect(initial.done).toBe(false)
		const first = samples[0]
		if (first === undefined) throw new Error('Expected an observation.')
		first.input.push(7)
		const [continued, parallel] = await Promise.all([
			collect(iterator),
			collect(
				trainer.fit(
					REGRESSION_IDENTITY_SAMPLES.map((sample) => ({
						input: sample.input,
						output: sample.output * 2,
					})),
				),
			),
		])
		const left = continued.at(-1)
		const right = parallel.at(-1)
		if (left === undefined || right === undefined)
			throw new Error('Expected independent artifacts.')
		expect(new Regressor(left.artifact).predict([2])).toBe(2)
		expect(new Regressor(right.artifact).predict([2])).toBe(4)
		expect(samples[0]?.input).toEqual([-1, 7])
	})

	it('honors an abort before fitting and between epochs', async () => {
		const controller = new AbortController()
		const reason = new Error('Stop fitting.')
		const trainer = new RegressionTrainer(createRegressionOptions({ epochs: 3 }))
		const iterator = trainer.fit(REGRESSION_IDENTITY_SAMPLES, controller.signal)
		const first = await iterator.next()
		expect(first.done).toBe(false)
		controller.abort(reason)
		await expect(iterator.next()).rejects.toBe(reason)
		await expect(collect(trainer.fit(REGRESSION_IDENTITY_SAMPLES, controller.signal))).rejects.toBe(
			reason,
		)
	})

	it('rejects empty, sparse, and differently sized observations', async () => {
		const trainer = new RegressionTrainer(createRegressionOptions())
		await expect(collect(trainer.fit([]))).rejects.toThrow(RegressionError)
		await expect(
			collect(trainer.fit([{ input: new Array<number>(2), output: 1 }])),
		).rejects.toThrow(RegressionError)
		await expect(
			collect(
				trainer.fit([
					{ input: [1], output: 1 },
					{ input: [1, 2], output: 2 },
				]),
			),
		).rejects.toThrow(RegressionError)
	})
})
