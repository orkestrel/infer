import type {
	AttendCommand,
	ExecutorContext,
	ExecutorInterface,
	GateCommand,
	MultiplyCommand,
	ThreadContext,
	ThreadHostInterface,
} from '../types.js'
import {
	CONTROL_SLOTS,
	KERNEL_BAND,
	KERNEL_PROGRAM,
	MEMORY_ALIGNMENT,
	THREAD_OPCODES,
	THREAD_TIMEOUT,
} from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildAttendArguments,
	buildGateArguments,
	buildMultiplyArguments,
	checkSignal,
	computeShare,
	matchesCount,
} from '../helpers.js'
import { Kernel } from '../kernels/Kernel.js'

/**
 * Runs the forward's kernels across the worker threads of a host, over one shared memory.
 *
 * @remarks
 * The executor owns its host: `start` starts the host's workers on `KERNEL_PROGRAM` with the context
 * and a control buffer the executor holds, and `destroy` stops them and destroys the host. Each `multiply` hands every
 * worker a share of whole two-row bands of weight rows, each `attend` a share of the items, and each
 * `gate` a share of whole runs of `MEMORY_ALIGNMENT` elements, then blocks the calling thread
 * through the host's `wait` until every share is done. A share that throws
 * on its worker fails the call with the `THREAD` code, as does a call made while not every worker is
 * running, a call whose shares miss `THREAD_TIMEOUT`, and a call that a worker's failure after the
 * start interrupts or precedes, which the host's `wait` reports with the worker in
 * `context.worker`; then destroy the executor. A context with no compiled module runs the
 * TypeScript reference kernels on the calling thread and starts no worker. Construction refuses a
 * host without `SharedArrayBuffer` with the `HOST` code, and `start` refuses a compiled module over
 * an unshared memory with the `ARGUMENT` code. A second `start` throws with the `ARGUMENT` code;
 * after a failed start, destroy the executor.
 *
 * @example
 * ```ts
 * const executor = new ThreadExecutor(host)
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 }, signal)
 * executor.multiply({ weight: 0, rows: 1536, columns: 576, input: 0, output: 9216, count: 16 })
 * await executor.destroy()
 * ```
 */
export class ThreadExecutor implements ExecutorInterface {
	readonly #host: ThreadHostInterface
	readonly #control: Int32Array<SharedArrayBuffer>
	#kernel: Kernel | undefined
	#destroyed = false

	/**
	 * Creates an executor over a thread host it then owns.
	 *
	 * @param host - The host whose workers run the shares
	 */
	constructor(host: ThreadHostInterface) {
		if (typeof SharedArrayBuffer !== 'function') {
			throw new LearnError(
				'The thread executor needs SharedArrayBuffer, which this host withholds; a page must be crossOriginIsolated.',
				{ code: 'HOST' },
			)
		}
		if (!matchesCount(host.size, 1)) {
			throw new LearnError(
				`A thread host needs a positive integer size; ${host.size} is not one.`,
				{
					code: 'ARGUMENT',
					context: { size: host.size },
				},
			)
		}
		this.#host = host
		this.#control = new Int32Array(
			new SharedArrayBuffer((CONTROL_SLOTS.bounds + host.size + 1) * 4),
		)
	}

	/** True: the workers read the memory the calling thread writes. */
	get shared(): boolean {
		return true
	}

	/**
	 * Starts the host's workers over a context's memory and kernel.
	 *
	 * @param context - The memory, kernel, mode, and shape to run
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: ExecutorContext, signal?: AbortSignal): Promise<void> {
		this.#check()
		if (this.#kernel !== undefined) {
			throw new LearnError('The executor has already started; destroy it and create another.', {
				code: 'ARGUMENT',
			})
		}
		checkSignal(signal, 'The executor start')
		if (context.module !== undefined && !(context.memory.buffer instanceof SharedArrayBuffer)) {
			throw new LearnError(
				'The thread executor needs a shared memory: create it with `shared: true` and compile its module for a shared memory.',
				{ code: 'ARGUMENT' },
			)
		}
		this.#kernel = new Kernel(context)
		if (context.module !== undefined) {
			const setup: ThreadContext = { ...context, control: this.#control.buffer }
			await this.#host.start(KERNEL_PROGRAM, setup, signal)
		}
	}

	/**
	 * Runs a matrix multiply, one share of weight rows per worker, and returns when every share is
	 * done.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void {
		const kernel = this.#require()
		if (kernel.context.module === undefined) kernel.multiply(command, 0, command.rows)
		else {
			this.#dispatch(
				THREAD_OPCODES.multiply,
				buildMultiplyArguments(kernel.context, command),
				command.rows,
				KERNEL_BAND,
			)
		}
	}

	/**
	 * Runs a causal attention pass, one share of query heads and tokens per worker, and returns when
	 * every share is done.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand): void {
		const kernel = this.#require()
		const total = command.count * kernel.context.architecture.queries
		if (kernel.context.module === undefined) kernel.attend(command, 0, total)
		else {
			this.#dispatch(THREAD_OPCODES.attend, buildAttendArguments(kernel.context, command), total, 1)
		}
	}

	/**
	 * Runs a SwiGLU gate, one share of elements per worker, and returns when every share is done.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void {
		const kernel = this.#require()
		const total = command.count * command.width
		if (kernel.context.module === undefined) kernel.gate(command, 0, total)
		else {
			this.#dispatch(
				THREAD_OPCODES.gate,
				buildGateArguments(kernel.context, command),
				total,
				MEMORY_ALIGNMENT,
			)
		}
	}

	/** Stops every worker and destroys the host; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#kernel = undefined
		this.#send(THREAD_OPCODES.stop)
		await this.#host.destroy()
	}

	#check(): void {
		if (this.#destroyed) {
			throw new LearnError('The executor has been destroyed.', { code: 'DESTROYED' })
		}
	}

	#require(): Kernel {
		this.#check()
		const kernel = this.#kernel
		if (kernel === undefined) {
			throw new LearnError('The executor has not started; call start with a context first.', {
				code: 'ARGUMENT',
			})
		}
		return kernel
	}

	// Writes a command's arguments and every worker's share bounds, wakes the workers, and blocks
	// until each share is done.
	#dispatch(opcode: number, values: readonly number[], total: number, band: number): void {
		const control = this.#control
		const size = this.#host.size
		const ready = Atomics.load(control, CONTROL_SLOTS.ready)
		if (ready !== size) {
			throw new LearnError(
				`${ready} of ${size} worker threads are running; start the executor again after destroying it.`,
				{ code: 'THREAD', context: { ready, size } },
			)
		}
		for (const [index, value] of values.entries()) {
			Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
		}
		Atomics.store(control, CONTROL_SLOTS.arity, values.length)
		for (let index = 0; index <= size; index += 1) {
			Atomics.store(control, CONTROL_SLOTS.bounds + index, computeShare(total, index, size, band))
		}
		Atomics.store(control, CONTROL_SLOTS.done, 0)
		Atomics.store(control, CONTROL_SLOTS.fault, 0)
		this.#send(opcode)
		this.#settle(size)
	}

	// Raises the generation after writing the opcode, so a worker that wakes reads the whole command.
	#send(opcode: number): void {
		Atomics.store(this.#control, CONTROL_SLOTS.opcode, opcode)
		Atomics.add(this.#control, CONTROL_SLOTS.generation, 1)
		Atomics.notify(this.#control, CONTROL_SLOTS.generation)
	}

	// Blocks through the host's wait until every worker has counted itself done, then reports a fault.
	#settle(size: number): void {
		const control = this.#control
		// No timer fires while this thread blocks, so the bound reads the clock between waits.
		const deadline = performance.now() + THREAD_TIMEOUT
		for (;;) {
			const done = Atomics.load(control, CONTROL_SLOTS.done)
			if (done >= size) break
			const remaining = deadline - performance.now()
			if (remaining <= 0) {
				throw new LearnError(
					`${done} of ${size} worker threads finished their share within ${THREAD_TIMEOUT} ms.`,
					{ code: 'THREAD', context: { done, size } },
				)
			}
			this.#host.wait(control, CONTROL_SLOTS.done, done, remaining)
		}
		const fault = Atomics.load(control, CONTROL_SLOTS.fault)
		if (fault !== 0) {
			throw new LearnError(`Worker thread ${fault - 1} raised while running its share.`, {
				code: 'THREAD',
				context: { worker: fault - 1 },
			})
		}
	}
}
