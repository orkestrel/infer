import { RegressionError, RegressionTrainer, Regressor } from '@src/core'
import { collect } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_IDENTITY_SAMPLES,
	REGRESSION_NONLINEAR_SAMPLES,
	createRegressionOptions,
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
