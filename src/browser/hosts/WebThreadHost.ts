import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ThreadHostInterface, ThreadHostOptions, ThreadProgram, ThreadSetup } from '@src/core'
import { isNumber, optionalOption, optionFaultToError, resolveOptions } from '@orkestrel/contract'
import {
	buildThreadMessage,
	checkIsolation,
	checkStart,
	checkThreadFault,
	checkThreadProgram,
	checkThreadReply,
	createThreadDeadline,
	createThreadStatus,
	InferError,
	raceThreadStart,
	resolveThreadSize,
	resolveThreadTimeout,
	THREAD_STATUS_SLOTS,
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
 * so there `wait` spins on `Atomics.load` until the slot changes or the timeout passes. Inside a
 * worker scope, over a control buffer on a `SharedArrayBuffer`, `wait` parks with `Atomics.wait` in
 * slices of at most 50 milliseconds and reads the fault slot between slices. A worker that raises,
 * or sends a message the page cannot read, after the start reports no uncaught error to the page:
 * the host records the first such worker, a wait returns at its next read of the fault slot, and
 * that wait and every later one throw with the `THREAD` code until `destroy`, naming the worker in
 * `context.worker` and, when it raised, the error's name and message in `context.name` and
 * `context.message`. After `destroy`, `start` rejects with the `DESTROYED` code.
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
	 * @param options - The host's size, default
	 * `resolveThreadSize(undefined, navigator.hardwareConcurrency)` (one fewer than the logical
	 * processors, and at least 1), and its start bound, default `THREAD_TIMEOUT`
	 */
	constructor(options?: ThreadHostOptions) {
		const resolved = resolveOptions(
			options,
			{
				size: optionalOption(isNumber),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<ThreadHostOptions>,
			{
				door: 'WebThreadHost',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'WebThreadHost')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				compute: (candidate) => ({
					size: resolveThreadSize(candidate.size, globalThis.navigator.hardwareConcurrency),
					timeout: resolveThreadTimeout(candidate.timeout),
				}),
			},
		)
		this.#size = resolved.size
		this.#timeout = resolved.timeout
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
		checkStart(this.#destroyed, this.#started !== undefined, 'The thread host')
		checkThreadProgram(program)
		const deadline = createThreadDeadline(this.#timeout, signal)
		checkIsolation(
			globalThis.crossOriginIsolated === true && typeof SharedArrayBuffer === 'function',
		)
		const status = createThreadStatus()
		const url = URL.createObjectURL(
			new Blob([program.source, '\n', WEB_THREAD_BOOTSTRAP, '\n'], { type: 'text/javascript' }),
		)
		const workers = Array.from({ length: this.#size }, () => new Worker(url))
		this.#started = { workers, status }
		for (const [index, worker] of workers.entries()) watchThreadWorker(worker, status, index)
		try {
			await raceThreadStart(
				(scope) =>
					Promise.all(
						workers.map((worker, index) => this.#ready(worker, setup, status, index, scope)),
					),
				() => {
					for (const worker of workers) worker.terminate()
				},
				deadline,
				signal,
			)
		} finally {
			URL.revokeObjectURL(url)
		}
	}

	/**
	 * Blocks while `control[index]` holds `value`, for at most `timeout` milliseconds: inside a worker
	 * scope over a shared control buffer it parks with `Atomics.wait` in slices of at most 50
	 * milliseconds, and elsewhere it spins on `Atomics.load`.
	 *
	 * @remarks
	 * Thrown with the `THREAD` code, naming the worker in `context.worker`, when a worker has failed
	 * after the host started. Each wait returns as soon as it reads a recorded failure: the spin on
	 * every read, and the parked wait between its slices.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void {
		const status = this.#started?.status
		const deadline = performance.now() + timeout
		// The browser tsconfig carries no WebWorker lib, so the scope's constructor is read by name.
		const workerScope: unknown = Reflect.get(globalThis, 'WorkerGlobalScope')
		const canWait =
			typeof workerScope === 'function' &&
			globalThis instanceof workerScope &&
			typeof SharedArrayBuffer === 'function' &&
			control.buffer instanceof SharedArrayBuffer
		if (canWait) {
			for (;;) {
				if (
					Atomics.load(control, index) !== value ||
					(status !== undefined && Atomics.load(status, THREAD_STATUS_SLOTS.fault) !== 0)
				) {
					break
				}
				const remaining = deadline - performance.now()
				if (remaining <= 0) break
				Atomics.wait(control, index, value, Math.min(50, remaining))
			}
			if (status !== undefined) checkThreadFault(status)
			return
		}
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
	// rejecting on a failure reply, an error event, or an unreadable reply; it never settles after
	// the scope ends.
	async #ready(
		worker: Worker,
		setup: ThreadSetup,
		status: Int32Array<SharedArrayBuffer>,
		index: number,
		signal: AbortSignal,
	): Promise<void> {
		const reply = await new Promise<unknown>((resolve, reject) => {
			worker.addEventListener('message', (event: MessageEvent<unknown>) => resolve(event.data), {
				once: true,
				signal,
			})
			worker.addEventListener(
				'error',
				(event: ErrorEvent) => {
					reject(
						new InferError(`Worker thread ${index} raised: ${event.message}`, {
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
						new InferError(`Worker thread ${index} sent a reply the page cannot read.`, {
							code: 'THREAD',
							context: { worker: index },
						}),
					)
				},
				{ once: true, signal },
			)
			worker.postMessage(buildThreadMessage(setup, index, this.#size, status))
		})
		checkThreadReply(reply, index)
	}
}
