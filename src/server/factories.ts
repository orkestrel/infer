import type { ThreadHostInterface, ThreadHostOptions } from '@src/core'
import { NodeThreadHost } from './hosts/NodeThreadHost.js'

/**
 * Creates a thread host over `node:worker_threads`.
 *
 * @param options - The host's size; default: one fewer than `availableParallelism()`, and at least 1
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * ```
 */
export function createNodeThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new NodeThreadHost(options)
}
