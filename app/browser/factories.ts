import type { CostExecutorInterface } from '@app/core'
import { CostError } from '@app/core'
import { CostBrowserExecutor } from './executors/CostBrowserExecutor.js'

/** Creates a bounded browser executor for a single study lifetime. */
export function createBrowserExecutor(): CostExecutorInterface {
	if (typeof Worker !== 'function')
		throw new CostError('This browser does not provide dedicated workers.', 'WORKER')
	return new CostBrowserExecutor()
}
