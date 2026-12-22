import type {
	ForwardInterface,
	PredictCommand,
	RoundCommand,
	SelectCommand,
} from '@orkestrel/infer'
import { countSequenceRows, isSelectForward } from '@orkestrel/infer'

/**
 * Counts the rows a forward computes, so a run can show which prompt rows its cache kept.
 *
 * @remarks
 * `watch` gives the forward its own `predict`, `select`, and `verify`, each of which calls the
 * forward's method and then adds the rows after the command's `past`. A method that calls another
 * watched one counts its rows a single time. Calls must run one after another, as a backbone runs
 * them. `take` returns the rows since the last `take` and starts the count again.
 *
 * @example
 * ```ts
 * const meter = new ForwardMeter()
 * const forward = meter.watch(createKernelForward({ ...options, executor }))
 * meter.take() // 0
 * ```
 */
export class ForwardMeter {
	#rows = 0

	/** Returns the forward, counting each row its `predict`, `select`, and `verify` compute. */
	watch<T extends ForwardInterface>(forward: T): T {
		const predict = forward.predict.bind(forward)
		const verify = forward.verify?.bind(forward)
		Object.defineProperty(forward, 'predict', {
			configurable: true,
			value: (command: PredictCommand) => this.#count(command, () => predict(command)),
		})
		if (verify !== undefined) {
			Object.defineProperty(forward, 'verify', {
				configurable: true,
				value: (command: RoundCommand) => this.#count(command, () => verify(command)),
			})
		}
		if (isSelectForward(forward)) {
			const select = forward.select.bind(forward)
			Object.defineProperty(forward, 'select', {
				configurable: true,
				value: (command: SelectCommand) => this.#count(command, () => select(command)),
			})
		}
		return forward
	}

	/** Returns the rows counted since the last call, and starts the count again. */
	take(): number {
		const rows = this.#rows
		this.#rows = 0
		return rows
	}

	// Sets the count from its value before the call, because the kernel forward's `select` runs its own
	// watched `predict`, whose rows are the same ones.
	async #count<T>(
		command: Pick<PredictCommand, 'sequence' | 'past'>,
		run: () => Promise<T>,
	): Promise<T> {
		const before = this.#rows
		const result = await run()
		this.#rows = before + countSequenceRows(command.sequence) - command.past
		return result
	}
}
