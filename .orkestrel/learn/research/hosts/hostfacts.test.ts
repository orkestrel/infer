import type { Regression, RegressionSample } from '@src/core'
import {
	RegressionTrainer,
	Regressor,
	cloneRegression,
	computeRegressionGradient,
	computeRegressionLoss,
	isRegression,
} from '@src/core'
import { collect } from '@orkestrel/test'
import { it } from 'vitest'

async function digest(text: string): Promise<string> {
	const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
	return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, '0'))
		.join('')
		.slice(0, 16)
}

function buildSamples(): readonly RegressionSample[] {
	return [8, 32, 128].flatMap((count) =>
		[4, 12, 24].flatMap((factors) => {
			const subjects = Math.log1p(count)
			const complexity = Math.log1p(factors)
			return [
				{
					input: [subjects, complexity, 0, 0, 0],
					output: Math.log(0.02 * count * factors + 0.3),
				},
				{
					input: [subjects, complexity, 1, subjects, complexity],
					output: Math.log(0.012 * count * factors + 4),
				},
			]
		}),
	)
}

function mean(iterations: number, action: () => void): number {
	const started = performance.now()
	for (let index = 0; index < iterations; index += 1) action()
	return ((performance.now() - started) * 1000) / iterations
}

async function fit(samples: readonly RegressionSample[], hidden: number): Promise<Regression> {
	const steps = await collect(new RegressionTrainer({ hidden }).fit(samples))
	const final = steps.at(-1)
	if (final === undefined) throw new Error('no artifact')
	return final.artifact
}

it('reports host facts', { timeout: 120000 }, async () => {
	const samples = buildSamples()
	const inputs = Array.from({ length: 400 }, (_, index) => {
		const subjects = Math.log1p(1 + index)
		const complexity = Math.log1p(1 + (index % 48))
		const worker = index % 2
		return [subjects, complexity, worker, subjects * worker, complexity * worker]
	})
	const curve = Array.from({ length: 20000 }, (_, index) => (index - 10000) / 997)
	const started = performance.now()
	const dense = await fit(samples, 8)
	const denseFit = performance.now() - started
	const startedLinear = performance.now()
	const linear = await fit(samples, 0)
	const linearFit = performance.now() - startedLinear
	const predictor = new Regressor(dense)
	const json = JSON.stringify(dense)
	const first = inputs[0]
	if (first === undefined) throw new Error('no input')
	const warm = mean(5000, () => predictor.predict(first))
	const warmSecond = mean(20000, () => predictor.predict(first))
	console.log(
		`HOSTFACT ${JSON.stringify({
			host: typeof document === 'undefined' ? 'node' : 'chromium',
			agent: typeof navigator === 'undefined' ? '' : navigator.userAgent.slice(-40),
			dense: await digest(json),
			linear: await digest(JSON.stringify(linear)),
			predictions: await digest(JSON.stringify(inputs.map((input) => predictor.predict(input)))),
			tanh: await digest(JSON.stringify(curve.map(Math.tanh))),
			exp: await digest(JSON.stringify(curve.map(Math.exp))),
			log: await digest(JSON.stringify(curve.map((value) => Math.log(Math.abs(value) + 1)))),
			bytes: json.length,
			fit: { dense: denseFit, linear: linearFit },
			perEpochUs: {
				gradient: mean(500, () => computeRegressionGradient(dense, samples)),
				loss: mean(500, () => computeRegressionLoss(dense, samples)),
				valid: mean(5000, () => isRegression(dense)),
				clone: mean(5000, () => cloneRegression(dense)),
			},
			importUs: mean(2000, () => new Regressor(dense)),
			predictUs: { warm, warmSecond },
		})}`,
	)
})
