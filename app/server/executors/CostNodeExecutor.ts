import type { ReasonResult } from '@orkestrel/reason'
import type { CostExecutorInterface, CostWork } from '@app/core'
import type { CostNodeExecutorOptions } from '../types.js'
import { createNodeWorker } from '@orkestrel/worker/server'
import { COST_WORKERS, CostError, isCostResults, isCostWork, partitionCostWork } from '@app/core'

/** Executes ordered partitions through the existing Orkestrel Node worker pool. */
export class CostNodeExecutor implements CostExecutorInterface {
	readonly #queue: ReturnType<typeof createNodeWorker<CostWork, readonly ReasonResult[]>>

	constructor(options: CostNodeExecutorOptions) {
		this.#queue = createNodeWorker({
			script: options.script,
			input: isCostWork,
			result: isCostResults,
			concurrency: COST_WORKERS,
			retries: 0,
			timeout: 30000,
		})
	}

	async execute(work: CostWork, signal: AbortSignal): Promise<readonly ReasonResult[]> {
		signal.throwIfAborted()
		if (!isCostWork(work))
			throw new CostError('The workload does not match the study contract.', 'INPUT')
		try {
			const results = await Promise.all(
				partitionCostWork(work, COST_WORKERS).map((partition) =>
					this.#queue.enqueue(partition, { signal }),
				),
			)
			signal.throwIfAborted()
			return results.flat()
		} catch (error) {
			signal.throwIfAborted()
			throw error
		}
	}

	destroy(): Promise<void> {
		return this.#queue.destroy()
	}
}
