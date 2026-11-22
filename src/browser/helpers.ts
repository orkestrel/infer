import { recordThreadFault } from '@src/core'

/**
 * Records the first failure among a host's Web Workers in the host's status buffer, listening to one
 * worker for its life.
 *
 * @remarks
 * An `error` event, which the worker fires when it raises, records the worker and is cancelled, so
 * the page reports no uncaught error of its own. A `messageerror` event, which the worker fires when
 * the calling thread cannot read a message it sent, records the worker too. Each records through
 * `recordThreadFault`, so the first failure wins. A host calls it on each worker it creates, before
 * the worker can fail.
 *
 * @param worker - The worker to listen to
 * @param status - The host's status buffer
 * @param index - The worker's index in its host
 *
 * @example
 * ```ts
 * watchThreadWorker(new Worker(url), status, 0)
 * ```
 */
export function watchThreadWorker(worker: Worker, status: Int32Array, index: number): void {
	worker.addEventListener('error', (event: ErrorEvent) => {
		event.preventDefault()
		recordThreadFault(status, index)
	})
	worker.addEventListener('messageerror', () => recordThreadFault(status, index))
}
