import type { ThreadHostInterface, ThreadHostOptions, ThreadProgram, ThreadSetup } from '@src/core'
import {
	checkThreadFault,
	checkThreadProgram,
	createThreadDeadline,
	createThreadStatus,
	LearnError,
	matchesReady,
	rejectOnAbort,
	renderThreadFault,
	resolveThreadSize,
	resolveThreadTimeout,
	THREAD_STATUS_SLOTS,
	wrapThreadError,
} from '@src/core'
import { WEB_THREAD_BOOTSTRAP } from '../constants.js'
import { watchThreadWorker } from '../helpers.js'

/**
 * Starts, waits on, and destroys Web Workers for a thread program on a cross-origin isolated page.
 *
 * @remarks
 * The browser face of the thread seam. `start` refuses a malformed program record, and a signal
 * that is not a native `AbortSignal`, with the `ARGUMENT` code, then refuses with the `HOST` code
 * unless the page is `crossOriginIsolated`, which a page earns by serving its document with the
 * `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
 * headers; only an isolated page can share a memory with workers. Every refusal comes before any
 * worker exists. Each worker runs the program's source followed by `WEB_THREAD_BOOTSTRAP` from a
 * `Blob`, receives the setup with its index and the host's size, and reports ready. A thread
 * executor runs `KERNEL_PROGRAM` here; another package runs its own program the same way. The
 * program is the caller's own code and runs with the caller's authority, so never pass it untrusted
 * text. `start` resolves once every worker reports ready, and rejects with the `THREAD` code when a
 * worker reports a failure, raises, sends a reply the page cannot read, or misses the start bound,
 * which the `timeout` option sets and a `@orkestrel/timeout` deadline enforces, and with the `ABORT`
 * code when the caller's signal aborts; it terminates every worker it started before it rejects. A
 * second `start` throws with the `ARGUMENT` code. A page's main thread may not call `Atomics.wait`,
 * so `wait` spins on `Atomics.load` until the slot changes or the timeout passes. A worker that
 * raises, or sends a message the page cannot read, after the start reports no uncaught error to the
 * page: the host records the first such worker, a spinning wait returns immediately, and that wait
 * and every later one throw with the `THREAD` code until `destroy`. After `destroy`, `start` rejects
 * with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(new WebThreadHost({ size: 7 }))
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export class WebThreadHost implements ThreadHostInterface {
	readonly #size: number
	readonly #timeout: number
	#started:
		| { readonly workers: readonly Worker[]; readonly status: Int32Array<SharedArrayBuffer> }
		| undefined
	#destroyed = false

	/**
	 * Creates a host of `size` workers.
	 *
	 * @param options - The host's size, default one fewer than `navigator.hardwareConcurrency` and at
	 * least 1, and its start bound, default `THREAD_TIMEOUT`
	 */
	constructor(options?: ThreadHostOptions) {
		this.#size = resolveThreadSize(options?.size, globalThis.navigator.hardwareConcurrency)
		this.#timeout = resolveThreadTimeout(options?.timeout)
	}

	/** Holds the number of worker threads the host starts. */
	get size(): number {
		return this.#size
	}

	/**
	 * Starts every worker on a program and its setup, and resolves once each reports ready.
	 *
	 * @param program - The program each worker runs
	 * @param setup - The record each worker receives, with its index and the host's size added
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(program: ThreadProgram, setup: ThreadSetup, signal?: AbortSignal): Promise<void> {
		if (this.#destroyed) {
			throw new LearnError('The thread host has been destroyed.', { code: 'DESTROYED' })
		}
		if (this.#started !== undefined) {
			throw new LearnError('The thread host has already started; destroy it and create another.', {
				code: 'ARGUMENT',
			})
		}
		checkThreadProgram(program)
		const deadline = createThreadDeadline(this.#timeout, signal)
		if (globalThis.crossOriginIsolated !== true || typeof SharedArrayBuffer !== 'function') {
			throw new LearnError(
				'Web Workers can share a memory only on a crossOriginIsolated page: serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.',
				{ code: 'HOST', context: { isolated: globalThis.crossOriginIsolated === true } },
			)
		}
		const status = createThreadStatus()
		const url = URL.createObjectURL(
			new Blob([program.source, '\n', WEB_THREAD_BOOTSTRAP, '\n'], { type: 'text/javascript' }),
		)
		const workers = Array.from({ length: this.#size }, () => new Worker(url))
		this.#started = { workers, status }
		for (const [index, worker] of workers.entries()) watchThreadWorker(worker, status, index)
		const scope = new AbortController()
		deadline.start()
		try {
			await Promise.race([
				Promise.all(
					workers.map((worker, index) => this.#ready(worker, setup, status, index, scope.signal)),
				),
				rejectOnAbort(deadline.signal, scope.signal),
				...(signal === undefined ? [] : [rejectOnAbort(signal, scope.signal)]),
			])
		} catch (error) {
			const failure = wrapThreadError(error, signal, deadline.expired ? this.#timeout : undefined)
			for (const worker of workers) worker.terminate()
			throw failure
		} finally {
			deadline.clear()
			scope.abort()
			URL.revokeObjectURL(url)
		}
	}

	/**
	 * Spins on `Atomics.load` while `control[index]` holds `value`, for at most `timeout`
	 * milliseconds.
	 *
	 * @remarks
	 * Thrown with the `THREAD` code, naming the worker in `context.worker`, when a worker has failed
	 * after the host started. The spin returns as soon as a worker records its failure.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void {
		const status = this.#started?.status
		const deadline = performance.now() + timeout
		for (;;) {
			if (
				Atomics.load(control, index) !== value ||
				performance.now() >= deadline ||
				(status !== undefined && Atomics.load(status, THREAD_STATUS_SLOTS.fault) !== 0)
			) {
				break
			}
		}
		if (status !== undefined) checkThreadFault(status)
	}

	/** Terminates every worker; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		const workers = this.#started?.workers ?? []
		this.#started = undefined
		for (const worker of workers) worker.terminate()
	}

	// Posts one worker its setup and the host's status buffer, and resolves on its ready reply,
	// rejecting on a failure reply, an error event, an unreadable reply, or the scope's end.
	#ready(
		worker: Worker,
		setup: ThreadSetup,
		status: Int32Array<SharedArrayBuffer>,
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
			worker.addEventListener(
				'messageerror',
				() => {
					reject(
						new LearnError(`Worker thread ${index} sent a reply the page cannot read.`, {
							code: 'THREAD',
							context: { worker: index },
						}),
					)
				},
				{ once: true, signal },
			)
			worker.postMessage({ setup: { ...setup, index, size: this.#size }, status: status.buffer })
		})
	}
}
