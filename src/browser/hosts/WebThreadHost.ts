import type { ThreadContext, ThreadHostInterface, ThreadHostOptions } from '@src/core'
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
import { WEB_THREAD_SOURCE } from '../constants.js'

/**
 * Starts, waits on, and destroys Web Workers for a thread executor on a cross-origin isolated page.
 *
 * @remarks
 * The browser face of the thread seam. `start` refuses with the `HOST` code unless the page is
 * `crossOriginIsolated`, which a page earns by serving its document with the
 * `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
 * headers; only an isolated page can share a memory with workers. Each worker runs
 * `WEB_THREAD_SOURCE` from a `Blob`, receives the context with its index and the host's size,
 * instantiates the kernel module over the shared memory, and reports ready. `start` resolves once
 * every worker reports ready, and rejects with the `THREAD` code when a worker reports a failure,
 * raises, or misses `THREAD_TIMEOUT`, and with the `ABORT` code when the caller's signal aborts; it
 * terminates every worker it started before it rejects. A second `start` throws with the `ARGUMENT`
 * code. A page's main thread may not call `Atomics.wait`, so `wait` spins on `Atomics.load` until
 * the slot changes or the timeout passes. After `destroy`, `start` rejects with the `DESTROYED`
 * code.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(new WebThreadHost({ size: 7 }))
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export class WebThreadHost implements ThreadHostInterface {
	readonly #size: number
	#workers: readonly Worker[] | undefined
	#destroyed = false

	/**
	 * Creates a host of `size` workers.
	 *
	 * @param options - The host's size; default: one fewer than `navigator.hardwareConcurrency`, and
	 * at least 1
	 */
	constructor(options?: ThreadHostOptions) {
		this.#size = resolveThreadSize(options?.size, globalThis.navigator.hardwareConcurrency)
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
		if (globalThis.crossOriginIsolated !== true || typeof SharedArrayBuffer !== 'function') {
			throw new LearnError(
				'Web Workers can share a memory only on a crossOriginIsolated page: serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.',
				{ code: 'HOST', context: { isolated: globalThis.crossOriginIsolated === true } },
			)
		}
		const url = URL.createObjectURL(new Blob([WEB_THREAD_SOURCE], { type: 'text/javascript' }))
		const workers = Array.from({ length: this.#size }, () => new Worker(url))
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
			for (const worker of workers) worker.terminate()
			throw wrapThreadError(error, signal)
		} finally {
			scope.abort()
			URL.revokeObjectURL(url)
		}
	}

	/**
	 * Spins on `Atomics.load` while `control[index]` holds `value`, for at most `timeout`
	 * milliseconds.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void {
		const deadline = performance.now() + timeout
		for (;;) {
			if (Atomics.load(control, index) !== value || performance.now() >= deadline) return
		}
	}

	/** Terminates every worker; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		const workers = this.#workers ?? []
		this.#workers = undefined
		for (const worker of workers) worker.terminate()
	}

	// Posts one worker its setup and resolves on its ready reply, rejecting on a failure reply, an
	// error event, or the bounded signal.
	#ready(
		worker: Worker,
		context: ThreadContext,
		index: number,
		signal: AbortSignal,
	): Promise<void> {
		return new Promise((resolve, reject) => {
			worker.addEventListener(
				'message',
				(event: MessageEvent<unknown>) => {
					if (matchesReady(event.data)) resolve()
					else {
						reject(
							new LearnError(
								`Worker thread ${index} failed to start: ${renderThreadFault(event.data)}`,
								{ code: 'THREAD', context: { worker: index } },
							),
						)
					}
				},
				{ once: true, signal },
			)
			worker.addEventListener(
				'error',
				(event: ErrorEvent) => {
					reject(
						new LearnError(`Worker thread ${index} raised: ${event.message}`, {
							code: 'THREAD',
							context: { worker: index },
						}),
					)
				},
				{ once: true, signal },
			)
			signal.addEventListener('abort', () => reject(signal.reason), { once: true })
			worker.postMessage({ ...context, index, size: this.#size })
		})
	}
}
