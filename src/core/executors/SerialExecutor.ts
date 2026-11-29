import type {
	AttendCommand,
	ConvolveCommand,
	ExecutorContext,
	ExecutorInterface,
	GateCommand,
	MultiplyCommand,
	RecurCommand,
	VisionAttendCommand,
	VisionContext,
} from '../types.js'
import {
	buildVisionAttendArguments,
	checkSignal,
	checkStart,
	checkVisionCommand,
	computeChannels,
	requireKernel,
} from '../helpers.js'
import { Kernel } from '../kernels/Kernel.js'

/**
 * Runs the forward's kernels on the calling thread alone, over a shared or an unshared memory.
 *
 * @remarks
 * The one-thread executor `src/core` ships, so a forward runs on any host with no host face. It runs
 * the context's compiled SIMD module when the context carries one, and the TypeScript reference
 * kernels otherwise. `start` binds one context; a second `start` throws with the `ARGUMENT` code. `multiply`,
 * `attend`, `gate`, `convolve`, and `recur` before `start` throw with the `ARGUMENT` code, and every
 * call after `destroy` with the `DESTROYED` code. Started on a vision encoder's `VisionContext`, it
 * runs `multiply` and the attention pass of a `VisionAttendCommand`, and a decoder's `attend`,
 * `gate`, `convolve`, and `recur` throw with the `ARGUMENT` code.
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
	 * @param context - The memory, kernel, mode, and shape to run: a decoder's, or a vision encoder's
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: ExecutorContext | VisionContext, signal?: AbortSignal): Promise<void> {
		checkStart(this.#destroyed, this.#kernel !== undefined, 'The executor')
		checkSignal(signal, 'The executor start')
		this.#kernel = new Kernel(context)
	}

	/**
	 * Quantizes the multiply's input rows where its format pairs quantized activations, then runs it
	 * over every weight row, both on the calling thread.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		kernel.quantize(command)
		kernel.multiply(command, 0, command.rows)
	}

	/**
	 * Runs a decoder's or a vision encoder's attention pass over every item on the calling thread.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand | VisionAttendCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		if ('patches' in command) {
			const [, , , , , heads] = buildVisionAttendArguments(context, command, 0)
			kernel.attend(command, 0, command.patches * heads)
			return
		}
		checkVisionCommand(context, 'attend')
		kernel.attend(command, 0, command.count * context.architecture.queries)
	}

	/**
	 * Runs a SwiGLU gate over every element on the calling thread.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void {
		requireKernel(this.#kernel, this.#destroyed).gate(command, 0, command.count * command.width)
	}

	/**
	 * Runs a delta block's causal convolution over every channel on the calling thread.
	 *
	 * @param command - The convolution to run
	 */
	convolve(command: ConvolveCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'convolve')
		const { delta } = context.architecture
		kernel.convolve(command, 0, delta === undefined ? 0 : computeChannels(delta))
	}

	/**
	 * Runs the gated delta rule over every value head on the calling thread.
	 *
	 * @param command - The pass to run
	 */
	recur(command: RecurCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'recur')
		kernel.recur(command, 0, context.architecture.delta?.values ?? 0)
	}

	/** Releases the kernel; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		this.#kernel = undefined
	}
}
