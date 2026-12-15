import type {
	ActivateCommand,
	AddCommand,
	AttendCommand,
	BiasCommand,
	CenterCommand,
	ConvolveCommand,
	CopyCommand,
	DecayCommand,
	ExecutorContext,
	ExecutorInterface,
	ExpertCommand,
	GateCommand,
	KernelInterface,
	ModulateCommand,
	MultiplyCommand,
	NormalizeCommand,
	RecurCommand,
	RotateCommand,
	UnitCommand,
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
	#kernel: KernelInterface | undefined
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

	/**
	 * Runs a transposed matrix multiply `dX += dY * W` over every column on the calling thread.
	 *
	 * @param command - The transposed multiply to run
	 */
	multiplyTranspose(command: MultiplyCommand): void {
		requireKernel(this.#kernel, this.#destroyed).multiplyTranspose(command, 0, command.columns)
	}

	/**
	 * Runs RMS normalization over every row on the calling thread.
	 *
	 * @param command - The normalization command
	 */
	normalize(command: NormalizeCommand): void {
		requireKernel(this.#kernel, this.#destroyed).normalize(command, 0, command.rows)
	}

	/**
	 * Runs rotary pair turns over every head on the calling thread.
	 *
	 * @param command - The rotation command
	 */
	rotate(command: RotateCommand): void {
		requireKernel(this.#kernel, this.#destroyed).rotate(command, 0, command.count * command.heads)
	}

	/**
	 * Scales contiguous heads to unit L2 norm on the calling thread.
	 *
	 * @param command - The unit normalization command
	 */
	unit(command: UnitCommand): void {
		requireKernel(this.#kernel, this.#destroyed).unit(command, 0, command.count * command.rows)
	}

	/**
	 * Applies sigmoid and decay over every delta-block value head on the calling thread.
	 *
	 * @param command - The decay command
	 */
	decay(command: DecayCommand): void {
		requireKernel(this.#kernel, this.#destroyed).decay(command, 0, command.count * command.values)
	}

	/**
	 * Adds a source float slice into a target float slice in place on the calling thread.
	 *
	 * @param command - The addition command
	 */
	add(command: AddCommand): void {
		requireKernel(this.#kernel, this.#destroyed).add(command, 0, command.length)
	}

	/**
	 * Replaces each `gate` element with its sigmoid and scales `target` by it on the calling thread.
	 *
	 * @param command - The modulation command
	 */
	modulate(command: ModulateCommand): void {
		requireKernel(this.#kernel, this.#destroyed).modulate(command, 0, command.length)
	}

	/**
	 * Copies strided rows of kernel memory on the calling thread, keeping every bit pattern.
	 *
	 * @param command - The row copy command
	 */
	copy(command: CopyCommand): void {
		requireKernel(this.#kernel, this.#destroyed).copy(command, 0, command.count)
	}

	/**
	 * Applies the table GELU in place over a vision encoder's slice on the calling thread.
	 *
	 * @param command - The activation command
	 */
	activate(command: ActivateCommand): void {
		requireKernel(this.#kernel, this.#destroyed).activate(command, 0, command.length)
	}

	/**
	 * Adds a bias vector in place to every row on the calling thread.
	 *
	 * @param command - The bias command
	 */
	bias(command: BiasCommand): void {
		requireKernel(this.#kernel, this.#destroyed).bias(command, 0, command.count)
	}

	/**
	 * Runs layer normalization with gain and bias over every row on the calling thread.
	 *
	 * @param command - The layer normalization command
	 */
	center(command: CenterCommand): void {
		requireKernel(this.#kernel, this.#destroyed).center(command, 0, command.rows)
	}

	/**
	 * Quantizes shared MoE input rows once, then runs every routed `(token, slot)` expert pass on
	 * the calling thread.
	 *
	 * @param command - The mixture-of-experts pass to run
	 */
	experts(command: ExpertCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		kernel.quantize(command)
		kernel.experts(command, 0, command.count * command.active)
		if (command.weights !== undefined && command.target !== undefined) {
			kernel.scatterExperts(command, 0, command.count)
		}
	}

	/** Releases the kernel; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		this.#kernel = undefined
	}
}
