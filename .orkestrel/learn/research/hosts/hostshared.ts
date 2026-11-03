import type { Regression, RegressionSample } from '@src/core'
import { RegressionTrainer, Regressor } from '@src/core'
import { collect } from '@orkestrel/test'

export function buildSamples(): readonly RegressionSample[] {
	return [8, 32, 128].flatMap((count) =>
		[4, 12, 24].flatMap((factors) => {
			const subjects = Math.log1p(count)
			const complexity = Math.log1p(factors)
			return [
				{ input: [subjects, complexity, 0, 0, 0], output: Math.log(0.02 * count * factors + 0.3) },
				{
					input: [subjects, complexity, 1, subjects, complexity],
					output: Math.log(0.012 * count * factors + 4),
				},
			]
		}),
	)
}

export async function fit(hidden: number): Promise<Regression> {
	const steps = await collect(new RegressionTrainer({ hidden }).fit(buildSamples()))
	const final = steps.at(-1)
	if (final === undefined) throw new Error('no artifact')
	return final.artifact
}

export function predictGrid(artifact: Regression): readonly number[] {
	const predictor = new Regressor(artifact)
	const values: number[] = []
	for (let count = 1; count <= 512; count += 1) {
		const subjects = Math.log1p(count)
		for (let factors = 1; factors <= 48; factors += 1) {
			const complexity = Math.log1p(factors)
			values.push(predictor.predict([subjects, complexity, 0, 0, 0]))
			values.push(predictor.predict([subjects, complexity, 1, subjects, complexity]))
		}
	}
	return values
}

export function sampleMath(): Record<string, readonly number[]> {
	const curve = Array.from({ length: 20000 }, (_, index) => (index - 10000) / 997)
	return {
		tanh: curve.map(Math.tanh),
		exp: curve.map(Math.exp),
		log: curve.map((value) => Math.log(Math.abs(value) + 1)),
		log1p: curve.map((value) => Math.log1p(Math.abs(value))),
		sqrt: curve.map((value) => Math.sqrt(Math.abs(value))),
	}
}
