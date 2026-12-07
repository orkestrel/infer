import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ThreadHostInterface, ThreadHostOptions, ThreadProgram, ThreadSetup } from '@src/core'
import { isNumber, optionalOption, optionFaultToError, resolveOptions } from '@orkestrel/contract'
import { once } from 'node:events'
import { availableParallelism } from 'node:os'
import { Worker } from 'node:worker_threads'
import {
	buildThreadMessage,
	checkStart,
	checkThreadFault,
	checkThreadProgram,
	checkThreadReply,
	createThreadDeadline,
	createThreadStatus,
	InferError,
	raceThreadStart,
	recordThreadFault,
	resolveThreadSize,
	resolveThreadTimeout,
	THREAD_STATUS_SLOTS,
} from '@src/core'
import { NODE_THREAD_BOOTSTRAP } from '../constants.js'

/**
 * Starts, waits on, and destroys `node:worker_threads` workers for a thread program.
 *
 * @remarks
 * The server face of the thread seam. Each worker evaluates the program's source followed by
 * `NODE_THREAD_BOOTSTRAP`, receives the setup with its index and the host's size, and reports ready.
 * A thread executor runs `KERNEL_PROGRAM` here; another package runs its own program the same way.
 * The program is the caller's own code and runs with the caller's authority, so never pass it
 * untrusted text. `start` refuses a malformed program record, and a signal that is not a native
 * `AbortSignal`, with the `ARGUMENT` code before it creates a worker. It resolves once every worker
 * reports ready, and rejects with the `THREAD` code when a worker reports a failure, raises, exits,
 * or misses the start bound, which the `timeout` option sets and a `@orkestrel/timeout` deadline
 * enforces, and with the `ABORT` code when the caller's signal aborts; it terminates every worker it
 * started before it rejects. A second `start` throws with the `ARGUMENT` code, so destroy a host
 * whose start failed. `wait` blocks the calling thread in `Atomics.wait`, which Node allows on its
 * main thread. A worker that raises or exits with a nonzero code after the start crashes nothing:
 * the host records the first such worker, a wait on a slot of the setup's control buffer wakes
 * immediately, and that wait and every later one throw with the `THREAD` code until `destroy`,
 * naming the worker in `context.worker` and, when it raised, the error's name and message in
 * `context.name` and `context.message`. An exit with code 0 is a normal end and records nothing. After `destroy`, `start` rejects with the
 * `DESTROYED` code.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(new NodeThreadHost({ size: 15 }))
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export class NodeThreadHost implements ThreadHostInterface {
	readonly #size: number
	readonly #timeout: number
	#started:
		| {
				readonly workers: readonly Worker[]
				readonly control: SharedArrayBuffer
				readonly status: Int32Array<SharedArrayBuffer>
		  }
		| undefined
	#destroyed = false

	/**
	 * Creates a host of `size` workers.
	 *
	 * @param options - The host's size, default `resolveThreadSize(undefined, availableParallelism())`
	 * (one fewer than the logical processors, and at least 1), and its start bound, default
	 * `THREAD_TIMEOUT`
	 */
	constructor(options?: ThreadHostOptions) {
		const resolved = resolveOptions(
			options,
			{
				size: optionalOption(isNumber),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<ThreadHostOptions>,
			{
				door: 'NodeThreadHost',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'NodeThreadHost')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				compute: (candidate) => ({
					size: resolveThreadSize(candidate.size, availableParallelism()),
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
		const source = `${program.source}\n${NODE_THREAD_BOOTSTRAP}\n`
		const status = createThreadStatus()
		const workers = Array.from({ length: this.#size }, () => new Worker(source, { eval: true }))
		this.#started = { workers, control: setup.control, status }
		for (const [index, worker] of workers.entries()) {
			worker.on('error', () => recordThreadFault(status, index))
			worker.on('exit', (code: number) => {
				if (code !== 0) recordThreadFault(status, index)
			})
		}
		await raceThreadStart(
			(scope) =>
				Promise.all(
					workers.map((worker, index) => this.#ready(worker, setup, status, index, scope)),
				),
			() => Promise.allSettled(workers.map((worker) => worker.terminate())),
			deadline,
			signal,
		)
	}

	/**
	 * Blocks the calling thread in `Atomics.wait` while `control[index]` holds `value`, for at most
	 * `timeout` milliseconds.
	 *
	 * @remarks
	 * Thrown with the `THREAD` code, naming the worker in `context.worker`, when a worker has failed
	 * after the host started. A wait on a slot of the setup's control buffer returns as soon as a
	 * worker fails.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void {
		const started = this.#started
		if (started === undefined) {
			Atomics.wait(control, index, value, timeout)
			return
		}
		const { status } = started
		// The worker's bootstrap reads the slot after it records its failure, and this wait records the
		// slot before it reads the failure, so either the wait sees the failure or the worker sees the
		// slot and changes it.
		const watch =
			control.buffer === started.control
				? control.byteOffset / Int32Array.BYTES_PER_ELEMENT + index + 1
				: 0
		Atomics.store(status, THREAD_STATUS_SLOTS.value, value)
		Atomics.store(status, THREAD_STATUS_SLOTS.watch, watch)
		if (Atomics.load(status, THREAD_STATUS_SLOTS.fault) === 0) {
			Atomics.wait(control, index, value, timeout)
		}
		Atomics.store(status, THREAD_STATUS_SLOTS.watch, 0)
		checkThreadFault(status)
	}

	/** Terminates every worker; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		const workers = this.#started?.workers ?? []
		this.#started = undefined
		await Promise.all(workers.map((worker) => worker.terminate()))
	}

	// Posts one worker its setup and the host's status buffer, and resolves on its ready reply,
	// rejecting on a failure reply, an error, an exit, or the scope's end.
	async #ready(
		worker: Worker,
		setup: ThreadSetup,
		status: Int32Array<SharedArrayBuffer>,
		index: number,
		signal: AbortSignal,
	): Promise<void> {
		worker.postMessage(buildThreadMessage(setup, index, this.#size, status))
		const [reply]: readonly unknown[] = await Promise.race([
			once(worker, 'message', { signal }),
			once(worker, 'exit', { signal }).then((codes: readonly unknown[]) => {
				throw new InferError(
					`Worker thread ${index} exited with code ${String(codes[0])} before it reported ready.`,
					{ code: 'THREAD', context: { worker: index } },
				)
			}),
		])
		checkThreadReply(reply, index)
	}
}
