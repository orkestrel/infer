import type { ReasonResult } from '@orkestrel/reason'
import type { CostExecutorInterface, CostWork } from '@app/core'
import { COST_WORKERS, CostError, isCostWork, partitionCostWork } from '@app/core'
import { CostBrowserJob } from './CostBrowserJob.js'

/** Partitions work over a bounded pair of real browser workers. */
export class CostBrowserExecutor implements CostExecutorInterface {
	readonly #workers: readonly Worker[]
	readonly #jobs = new Set<CostBrowserJob>()
	#destroyed = false

	constructor() {
		this.#workers = Array.from(
			{ length: COST_WORKERS },
			(_, index) =>
				new Worker(new URL('../workers/main.ts', import.meta.url), {
					type: 'module',
					name: `cost-${index}`,
				}),
		)
	}

	async execute(work: CostWork, signal: AbortSignal): Promise<readonly ReasonResult[]> {
		signal.throwIfAborted()
		if (this.#destroyed)
			throw new CostError('Create another browser executor after destruction.', 'STATE')
		if (this.#jobs.size > 0)
			throw new CostError('Wait for the active batch before dispatching another.', 'STATE')
		if (!isCostWork(work))
			throw new CostError('The workload does not match the study contract.', 'INPUT')
		const jobs = partitionCostWork(work, this.#workers.length).map((partition, index) => {
			const worker = this.#workers[index]
			if (worker === undefined)
				throw new CostError('A worker partition has no execution resource.', 'STATE')
			const job = new CostBrowserJob(worker, partition, signal)
			this.#jobs.add(job)
			return job
		})
		try {
			const outcomes = await Promise.allSettled(jobs.map((job) => job.promise))
			const failure = outcomes.find((outcome) => outcome.status === 'rejected')
			if (failure !== undefined) throw failure.reason
			return outcomes.flatMap((outcome) => (outcome.status === 'fulfilled' ? outcome.value : []))
		} finally {
			for (const job of jobs) this.#jobs.delete(job)
		}
	}

	destroy(): Promise<void> {
		if (!this.#destroyed) {
			this.#destroyed = true
			for (const job of this.#jobs) job.abort()
			for (const worker of this.#workers) worker.terminate()
			this.#jobs.clear()
		}
		return Promise.resolve()
	}
}
