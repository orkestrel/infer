import type { CostEvent } from '@app/core'
import type { CostSessionOptions, CostSnapshot } from './types.js'
import { COST_COUNTS, COST_EPOCHS, COST_FACTORS, CostStudy } from '@app/core'
import { createBrowserExecutor } from './factories.js'

/** Owns one browser study and retains its evidence after completion or abort.
 * @example
 * const session = new CostSession({ profile: 'Browser', change: console.log })
 * await session.execute()
 */
export class CostSession {
	readonly #options: CostSessionOptions
	readonly #controller = new AbortController()
	#snapshot: CostSnapshot = {
		phase: 'measure',
		rows: [],
		losses: [],
		message: 'Preparing real browser workers and warming both execution paths.',
		completed: 0,
		total: COST_COUNTS.length * COST_FACTORS.length,
	}
	#started = false
	#page = 0

	constructor(options: CostSessionOptions) {
		this.#options = options
	}

	/** Reads the evidence retained by this session. */
	get snapshot(): CostSnapshot {
		return this.#snapshot
	}

	/** Reads the selected observation page. */
	get page(): number {
		return this.#page
	}

	/** Moves to a nonnegative observation page without changing measurements. */
	select(page: number): void {
		this.#page = Math.max(0, Math.trunc(page))
	}

	/** Executes the session once and publishes each actual observation or trainer step. */
	async execute(): Promise<void> {
		if (this.#started) return
		this.#started = true
		this.#options.change(this.#snapshot)
		try {
			const study = new CostStudy({
				executor: createBrowserExecutor(),
				profile: this.#options.profile,
			})
			for await (const event of study.execute(this.#controller.signal)) {
				if (this.#controller.signal.aborted) break
				this.#accept(event)
				this.#options.change(this.#snapshot)
			}
			if (this.#controller.signal.aborted) {
				this.#snapshot = {
					...this.#snapshot,
					phase: 'aborted',
					message: `Study aborted. ${this.#snapshot.rows.length} complete observations remain available; no final comparison was produced.`,
				}
				this.#options.change(this.#snapshot)
			}
		} catch (error) {
			this.#snapshot = {
				...this.#snapshot,
				phase: this.#controller.signal.aborted ? 'aborted' : 'failed',
				message: this.#controller.signal.aborted
					? `Study aborted. ${this.#snapshot.rows.length} complete observations remain available; no final comparison was produced.`
					: `Study stopped: ${error instanceof Error ? error.message : 'The browser operation failed.'} Collected observations remain available.`,
			}
			this.#options.change(this.#snapshot)
		}
	}

	/** Propagates an abort to execution and training. */
	abort(): void {
		if (this.#snapshot.phase === 'measure' || this.#snapshot.phase === 'train')
			this.#controller.abort()
	}

	#accept(event: CostEvent): void {
		if (event.phase === 'measure') {
			this.#snapshot = {
				...this.#snapshot,
				phase: 'measure',
				rows: [...this.#snapshot.rows, event.row],
				completed: event.completed,
				total: event.total,
				message: `Measured ${event.completed} of ${event.total} workloads. Complete inline and worker outputs match.`,
			}
		} else if (event.phase === 'train') {
			this.#snapshot = {
				...this.#snapshot,
				phase: 'train',
				losses: [
					...this.#snapshot.losses,
					{ model: event.model, epoch: event.epoch, loss: event.loss },
				],
				completed: (event.model === 'dense' ? COST_EPOCHS : 0) + event.epoch,
				total: COST_EPOCHS * 2,
				message: `Fitting the ${event.model === 'dense' ? 'small dense' : 'linear'} model: epoch ${event.epoch} of ${COST_EPOCHS}. Held-out rows stay outside fitting.`,
			}
		} else {
			this.#snapshot = {
				phase: 'complete',
				rows: event.result.rows,
				losses: event.result.losses,
				result: event.result,
				completed: 1,
				total: 1,
				message:
					'Study complete. Inspect the held-out paired measurements, compare the policies, or export the exact evidence.',
			}
		}
	}
}
