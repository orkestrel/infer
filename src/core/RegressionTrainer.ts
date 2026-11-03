import type {
	RegressionOptions,
	RegressionSample,
	RegressionSettings,
	RegressionStep,
	RegressionTrainerInterface,
} from './types.js'
import { cloneRegressionSamples } from './cloners.js'
import { resolveRegressionOptions } from './helpers.js'
import { RegressionFit } from './RegressionFit.js'

/**
 * Fits isolated deterministic predictors and streams immutable epoch snapshots.
 * @remarks
 * Each iterator owns its parameters. The caller supplies a real host yield and can abort.
 * @example Fit a line
 * ```ts
 * import { Regressor, RegressionTrainer } from '@orkestrel/learn'
 *
 * const trainer = new RegressionTrainer({
 * 	hidden: 0,
 * 	epochs: 1,
 * 	rate: 1,
 * 	decay: 0,
 * 	yield: () => new Promise<void>((resolve) => setTimeout(resolve, 0)),
 * })
 * const steps = await Array.fromAsync(
 * 	trainer.fit([
 * 		{ input: [-1], output: -1 },
 * 		{ input: [1], output: 1 },
 * 	]),
 * )
 * const final = steps.at(-1)
 * if (final === undefined) throw new Error('Fitting produced no artifact.')
 * console.log(new Regressor(final.artifact).predict([2])) // 2
 * ```
 */
export class RegressionTrainer implements RegressionTrainerInterface {
	readonly #settings: RegressionSettings

	constructor(options: RegressionOptions) {
		this.#settings = resolveRegressionOptions(options)
	}

	async *fit(
		samples: readonly RegressionSample[],
		signal?: AbortSignal,
	): AsyncGenerator<RegressionStep, void, void> {
		signal?.throwIfAborted()
		const owned = cloneRegressionSamples(samples)
		const fit = new RegressionFit(owned, this.#settings)
		yield fit.snapshot(0)
		for (const epoch of Array.from(
			{ length: this.#settings.epochs },
			(_value, index) => index + 1,
		)) {
			await this.#settings.yield()
			signal?.throwIfAborted()
			yield fit.step(epoch)
		}
	}
}
