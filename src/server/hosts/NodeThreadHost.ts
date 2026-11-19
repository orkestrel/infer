import type { ThreadContext, ThreadHostInterface, ThreadHostOptions } from '@src/core'
import { once } from 'node:events'
import { availableParallelism } from 'node:os'
import { Worker } from 'node:worker_threads'
import { linkSignal } from '@orkestrel/abort'
import {
	checkSignal,
	LearnError,
	matchesReady,
	renderThreadFault,
	resolveThreadSize,
	THREAD_TIMEOUT,
	wrapThreadError,
} from '@src/core'
import { NODE_THREAD_SOURCE } from '../constants.js'

/**
 * Starts, waits on, and destroys `node:worker_threads` workers for a thread executor.
 *
 * @remarks
 * The server face of the thread seam. Each worker evaluates `NODE_THREAD_SOURCE`, receives the
 * context with its index and the host's size, instantiates the kernel module over the shared
 * memory, and reports ready. `start` resolves once every worker reports ready, and rejects with the
 * `THREAD` code when a worker reports a failure, raises, exits, or misses `THREAD_TIMEOUT`, and with
 * the `ABORT` code when the caller's signal aborts; it terminates every worker it started before it
 * rejects. A second `start` throws with the `ARGUMENT` code, so destroy a host whose start failed.
 * `wait` blocks the calling thread in `Atomics.wait`, which Node allows on its main thread. After
 * `destroy`, `start` rejects with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(new NodeThreadHost({ size: 15 }))
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export class NodeThreadHost implements ThreadHostInterface {
	readonly #size: number
	#workers: readonly Worker[] | undefined
	#destroyed = false

	/**
	 * Creates a host of `size` workers.
	 *
	 * @param options - The host's size; default: one fewer than `availableParallelism()`, and at
	 * least 1
	 */
	constructor(options?: ThreadHostOptions) {
		this.#size = resolveThreadSize(options?.size, availableParallelism())
	}

	/** Holds the number of worker threads the host starts. */
	get size(): number {
		return this.#size
	}

	/**
	 * Starts every worker on a context and resolves once each reports ready.
	 *
	 * @param context - The executor context and the control buffer to send each worker
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: ThreadContext, signal?: AbortSignal): Promise<void> {
		if (this.#destroyed) {
			throw new LearnError('The thread host has been destroyed.', { code: 'DESTROYED' })
		}
		if (this.#workers !== undefined) {
			throw new LearnError('The thread host has already started; destroy it and create another.', {
				code: 'ARGUMENT',
			})
		}
		checkSignal(signal, 'The thread start')
		const workers = Array.from(
			{ length: this.#size },
			() => new Worker(NODE_THREAD_SOURCE, { eval: true }),
		)
		this.#workers = workers
		const scope = new AbortController()
		const bounded = linkSignal(
			AbortSignal.any([scope.signal, AbortSignal.timeout(THREAD_TIMEOUT)]),
			signal,
		)
		try {
			await Promise.all(
				workers.map((worker, index) => this.#ready(worker, context, index, bounded)),
			)
		} catch (error) {
			await Promise.allSettled(workers.map((worker) => worker.terminate()))
			throw wrapThreadError(error, signal)
		} finally {
			scope.abort()
		}
	}

	/**
	 * Blocks the calling thread in `Atomics.wait` while `control[index]` holds `value`, for at most
	 * `timeout` milliseconds.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void {
		Atomics.wait(control, index, value, timeout)
	}

	/** Terminates every worker; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		const workers = this.#workers ?? []
		this.#workers = undefined
		await Promise.all(workers.map((worker) => worker.terminate()))
	}

	// Posts one worker its setup and resolves on its ready reply, rejecting on a failure reply, an
	// error, an exit, or the bounded signal.
	async #ready(
		worker: Worker,
		context: ThreadContext,
		index: number,
		signal: AbortSignal,
	): Promise<void> {
		worker.postMessage({ ...context, index, size: this.#size })
		const [reply]: readonly unknown[] = await Promise.race([
			once(worker, 'message', { signal }),
			once(worker, 'exit', { signal }).then((codes: readonly unknown[]) => {
				throw new LearnError(
					`Worker thread ${index} exited with code ${String(codes[0])} before it reported ready.`,
					{ code: 'THREAD', context: { worker: index } },
				)
			}),
		])
		if (!matchesReady(reply)) {
			throw new LearnError(`Worker thread ${index} failed to start: ${renderThreadFault(reply)}`, {
				code: 'THREAD',
				context: { worker: index },
			})
		}
	}
}
