import type {
	AttendCommand,
	ExecutorContext,
	ExecutorInterface,
	GateCommand,
	MultiplyCommand,
} from '../types.js'
import { LearnError } from '../errors.js'
import { checkSignal } from '../helpers.js'
import { Kernel } from '../kernels/Kernel.js'

/**
 * Runs the forward's kernels on the calling thread alone, over a shared or an unshared memory.
 *
 * @remarks
 * The one-thread executor `src/core` ships, so a forward runs on any host with no host face. It runs
 * the context's compiled SIMD module when the context carries one, and the TypeScript reference
 * kernels otherwise. `start` binds one context; a second `start` throws with the `ARGUMENT` code.
 * `multiply`, `attend`, and `gate` before `start` throw with the `ARGUMENT` code, and every call
 * after `destroy` with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const executor = new SerialExecutor()
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * executor.multiply({ weight: 0, rows: 1536, columns: 576, input: 0, output: 9216, count: 16 })
 * await executor.destroy()
 * ```
 */
export class SerialExecutor implements ExecutorInterface {
	#kernel: Kernel | undefined
	#destroyed = false

	/** False: the calling thread alone reads the memory. */
	get shared(): boolean {
		return false
	}

	/**
	 * Binds the executor to a context's memory and kernel.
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
		this.#kernel = new Kernel(context)
	}

	/**
	 * Runs a matrix multiply over every weight row on the calling thread.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void {
		this.#require().multiply(command, 0, command.rows)
	}

	/**
	 * Runs a causal attention pass over every query head and token on the calling thread.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand): void {
		const kernel = this.#require()
		kernel.attend(command, 0, command.count * kernel.context.architecture.queries)
	}

	/**
	 * Runs a SwiGLU gate over every element on the calling thread.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void {
		this.#require().gate(command, 0, command.count * command.width)
	}

	/** Releases the kernel; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		this.#kernel = undefined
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
}
