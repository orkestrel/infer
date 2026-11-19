import type { ExecutorInterface, ThreadHostInterface } from './types.js'
import { SerialExecutor } from './executors/SerialExecutor.js'
import { ThreadExecutor } from './executors/ThreadExecutor.js'

/**
 * Creates an executor that runs the forward's kernels on the calling thread alone.
 *
 * @example
 * ```ts
 * const executor = createSerialExecutor()
 * executor.shared // false
 * ```
 */
export function createSerialExecutor(): ExecutorInterface {
	return new SerialExecutor()
}

/**
 * Creates an executor that runs the forward's kernels across a thread host's workers, and owns that
 * host.
 *
 * @remarks
 * Throws with the `HOST` code where the host withholds `SharedArrayBuffer`.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * executor.shared // true
 * ```
 */
export function createThreadExecutor(host: ThreadHostInterface): ExecutorInterface {
	return new ThreadExecutor(host)
}
