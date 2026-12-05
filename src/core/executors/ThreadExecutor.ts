import type {
	AddCommand,
	AttendCommand,
	ConvolveCommand,
	DecayCommand,
	ExecutorContext,
	ExecutorInterface,
	ExpertCommand,
	GateCommand,
	MultiplyCommand,
	NormalizeCommand,
	RecurCommand,
	RotateCommand,
	ThreadContext,
	ThreadHostInterface,
	UnitCommand,
	VisionAttendCommand,
	VisionContext,
} from '../types.js'
import {
	ACTIVATION_FORMATS,
	ATTEND_TILE,
	CONTROL_SLOTS,
	GGUF_BLOCKS,
	KERNEL_BAND,
	KERNEL_PROGRAM,
	MEMORY_ALIGNMENT,
	QUANTIZE_PARALLEL_THRESHOLD,
	THREAD_OPCODES,
	THREAD_SPIN_MS,
	THREAD_TIMEOUT,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	buildAddArguments,
	buildAttendArguments,
	buildConvolveArguments,
	buildDecayArguments,
	buildExpertArguments,
	buildGateArguments,
	buildMultiplyArguments,
	buildMultiplyTransposeArguments,
	buildNormalizeArguments,
	buildQuantizeArguments,
	buildRecurArguments,
	buildRotateArguments,
	buildUnitArguments,
	buildVisionAttendArguments,
	buildVisionTileArguments,
	checkCount,
	checkIsolation,
	checkSignal,
	checkStart,
	checkVisionCommand,
	computeShare,
	renderMultiplyExport,
	renderMultiplyTransposeExport,
	requireKernel,
} from '../helpers.js'
import { Kernel } from '../kernels/Kernel.js'

/**
 * Runs the forward's kernels across the worker threads of a host, over one shared memory.
 *
 * @remarks
 * The executor owns its host: `start` starts the host's workers on `KERNEL_PROGRAM` with the context
 * and a control buffer the executor holds, and `destroy` stops them and destroys the host. Each `multiply` hands every
 * worker a share of whole two-row bands of weight rows, each decoder `attend` a share of the items,
 * each vision `attend` a share of every tile's heads through the `attendTile` export in one
 * dispatch, a tile holding up to `ATTEND_TILE` patches, each
 * `gate` a share of whole runs of `MEMORY_ALIGNMENT` elements, each `convolve` a share of whole runs
 * of `MEMORY_ALIGNMENT` channels, and each `recur` a share of whole value heads, so each value head
 * runs whole on one worker, then blocks the calling thread
 * through the host's `wait` until every share is done. A call fails with the `THREAD` code when not
 * every worker is running, when its shares miss `THREAD_TIMEOUT`, and when a worker fails after the
 * start, before or during the call, a share that throws on its worker included: the host's `wait`
 * reports that failure with the worker in `context.worker` and, when the worker raised, the error's
 * name and message in `context.name` and `context.message`. Then destroy the executor. A context with no compiled module runs the
 * TypeScript reference kernels on the calling thread and starts no worker. Construction refuses a
 * host without `SharedArrayBuffer` with the `HOST` code, and `start` refuses a compiled module over
 * an unshared memory with the `ARGUMENT` code. A second `start` throws with the `ARGUMENT` code;
 * after a failed start, destroy the executor. Started on a vision encoder's `VisionContext`, its
 * workers run `KERNEL_PROGRAM` over the encoder's memory, it runs `multiply` and the attention pass
 * of a `VisionAttendCommand`, and a decoder's `attend`, `gate`, `convolve`, and `recur` throw with
 * the `ARGUMENT` code. Each executor owns its host and its memory, so a backbone's executor and an
 * encoder's run side by side in one process, each over its own workers.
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
		checkIsolation(typeof SharedArrayBuffer === 'function')
		checkCount(host.size, 'A thread host', 'size')
		this.#host = host
		this.#control = new Int32Array(
			new SharedArrayBuffer((CONTROL_SLOTS.bounds + 2 * host.size + 3) * 4),
		)
	}

	/** True: the workers read the memory the calling thread writes. */
	get shared(): boolean {
		return true
	}

	/**
	 * Starts the host's workers over a context's memory and kernel.
	 *
	 * @param context - The memory, kernel, mode, and shape to run: a decoder's, or a vision encoder's
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: ExecutorContext | VisionContext, signal?: AbortSignal): Promise<void> {
		checkStart(this.#destroyed, this.#kernel !== undefined, 'The executor')
		checkSignal(signal, 'The executor start')
		if (context.module !== undefined && !(context.memory.buffer instanceof SharedArrayBuffer)) {
			throw new InferError(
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
	 * Quantizes the multiply's input rows on the calling thread where its format pairs quantized
	 * activations, then runs it, one share of weight rows per worker, and returns when every share is
	 * done.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const activation = ACTIVATION_FORMATS[command.format]
		if (
			kernel.context.module !== undefined &&
			activation !== 'F32' &&
			command.count >= QUANTIZE_PARALLEL_THRESHOLD &&
			command.count * command.columns >= 32_768
		) {
			const [input, output, columns, count] = buildQuantizeArguments(kernel.context, command)
			this.#dispatch(
				activation === 'Q8_0' ? THREAD_OPCODES.quantizeQ8_0Share : THREAD_OPCODES.quantizeQ8_KShare,
				[input, output, columns],
				count,
				1,
			)
		} else {
			kernel.quantize(command)
		}
		if (kernel.context.module === undefined) kernel.multiply(command, 0, command.rows)
		else {
			const workers =
				command.count === 1 && this.#host.size >= 4
					? Math.ceil(this.#host.size / 2)
					: command.count <= 8 && this.#host.size >= 12
						? this.#host.size - 3
						: this.#host.size
			this.#dispatch(
				THREAD_OPCODES[renderMultiplyExport(command.format)],
				buildMultiplyArguments(kernel.context, command),
				command.rows,
				KERNEL_BAND,
				workers,
			)
		}
	}

	/**
	 * Runs a decoder's attention pass, one share of query heads and tokens per worker, or a vision
	 * encoder's, one share of every tile's heads per worker, a tile holding up to `ATTEND_TILE`
	 * patches, and returns when every share is done.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand | VisionAttendCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		if ('patches' in command) {
			const [, , , , , heads] = buildVisionAttendArguments(context, command, 0)
			if (context.module === undefined) kernel.attend(command, 0, command.patches * heads)
			else {
				const values = buildVisionTileArguments(context, command, 0, command.patches)
				const total = Math.ceil(command.patches / ATTEND_TILE) * heads
				this.#dispatch(THREAD_OPCODES.attendTile, values, total, 1)
			}
			return
		}
		checkVisionCommand(context, 'attend')
		const total = command.count * context.architecture.queries
		if (context.module === undefined || (command.count === 1 && command.past < 256)) {
			kernel.attend(command, 0, total)
		} else {
			this.#dispatch(THREAD_OPCODES.attend, buildAttendArguments(context, command), total, 1)
		}
	}

	/**
	 * Runs a SwiGLU gate, one share of elements per worker, and returns when every share is done.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'gate')
		const total = command.count * command.width
		if (context.module === undefined || total < 4096) kernel.gate(command, 0, total)
		else {
			const workers =
				total < 32_768 && this.#host.size >= 4 ? Math.ceil(this.#host.size / 2) : this.#host.size
			this.#dispatch(
				THREAD_OPCODES.gate,
				buildGateArguments(context, command),
				total,
				MEMORY_ALIGNMENT,
				workers,
			)
		}
	}

	/**
	 * Runs a delta block's causal convolution, one share of whole runs of channels per worker, and
	 * returns when every share is done.
	 *
	 * @param command - The convolution to run
	 */
	convolve(command: ConvolveCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'convolve')
		const values = buildConvolveArguments(context, command)
		const [, , , , channels] = values
		if (context.module === undefined || command.count === 1) kernel.convolve(command, 0, channels)
		else this.#dispatch(THREAD_OPCODES.convolve, values, channels, MEMORY_ALIGNMENT)
	}

	/**
	 * Runs the gated delta rule, one share of whole value heads per worker, and returns when every
	 * share is done.
	 *
	 * @param command - The pass to run
	 */
	recur(command: RecurCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'recur')
		const values = buildRecurArguments(context, command)
		const [, , , , , heads] = values
		if (context.module === undefined) kernel.recur(command, 0, heads)
		else this.#dispatch(THREAD_OPCODES.recur, values, heads, 1)
	}

	/**
	 * Runs a transposed matrix multiply `dX += dY * W`, splitting columns across workers in whole
	 * block units, and returns when every share is done.
	 *
	 * @param command - The transposed multiply to run
	 */
	multiplyTranspose(command: MultiplyCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		const band =
			command.format === 'F32' || command.format === 'BF16'
				? 4
				: GGUF_BLOCKS[command.format].elements
		if (context.module === undefined) kernel.multiplyTranspose(command, 0, command.columns)
		else {
			this.#dispatch(
				THREAD_OPCODES[renderMultiplyTransposeExport(command.format)],
				buildMultiplyTransposeArguments(context, command),
				command.columns,
				band,
			)
		}
	}

	/**
	 * Runs RMS normalization over rows, dispatching across workers when `rows * width >= 16384` and
	 * running the WASM kernel inline on the calling thread for smaller slabs.
	 *
	 * @param command - The normalization command
	 */
	normalize(command: NormalizeCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		if (context.module === undefined || command.rows * command.width < 16_384) {
			kernel.normalize(command, 0, command.rows)
			return
		}
		this.#dispatch(
			THREAD_OPCODES.normalize,
			buildNormalizeArguments(context, command),
			command.rows,
			1,
		)
	}

	/**
	 * Runs rotary pair turns over heads, dispatching across workers when `count * heads >= 32`.
	 *
	 * @param command - The rotation command
	 */
	rotate(command: RotateCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		const total = command.count * command.heads
		if (context.module === undefined || total < 32) {
			kernel.rotate(command, 0, total)
			return
		}
		this.#dispatch(THREAD_OPCODES.rotate, buildRotateArguments(context, command), total, 1)
	}

	/**
	 * Scales contiguous heads to unit L2 norm in place, dispatching across workers when
	 * `count * rows >= 32`.
	 *
	 * @param command - The unit normalization command
	 */
	unit(command: UnitCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		const total = command.count * command.rows
		if (context.module === undefined || total < 32) {
			kernel.unit(command, 0, total)
			return
		}
		this.#dispatch(THREAD_OPCODES.unit, buildUnitArguments(context, command), total, 1)
	}

	/**
	 * Applies sigmoid and decay over delta-block value heads, dispatching across workers when
	 * `count * values >= 32`.
	 *
	 * @param command - The decay command
	 */
	decay(command: DecayCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		const total = command.count * command.values
		if (context.module === undefined || total < 32) {
			kernel.decay(command, 0, total)
			return
		}
		this.#dispatch(THREAD_OPCODES.decay, buildDecayArguments(context, command), total, 1)
	}

	/**
	 * Adds a source float slice into a target float slice in place, dispatching across workers when
	 * `length >= 16384`.
	 *
	 * @param command - The addition command
	 */
	add(command: AddCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		if (context.module === undefined || command.length < 16_384) {
			kernel.add(command, 0, command.length)
			return
		}
		this.#dispatch(
			THREAD_OPCODES.add,
			buildAddArguments(context, command),
			command.length,
			MEMORY_ALIGNMENT,
		)
	}

	/**
	 * Quantizes shared MoE input rows once, then fans all `count * active` routed `(token, slot)`
	 * expert evaluations across worker threads in a single wakeup.
	 *
	 * @param command - The mixture-of-experts pass to run
	 */
	experts(command: ExpertCommand): void {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		const { context } = kernel
		checkVisionCommand(context, 'experts')
		kernel.quantize(command)
		const total = command.count * command.active
		if (context.module === undefined) {
			kernel.experts(command, 0, total)
			return
		}
		this.#dispatch(THREAD_OPCODES.experts, buildExpertArguments(context, command), total, 1)
	}

	/** Stops every worker and destroys the host; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#kernel = undefined
		this.#send(THREAD_OPCODES.stop, this.#host.size)
		await this.#host.destroy()
	}

	// Writes a command's arguments, share bounds, and active worker count, advances per-worker wake
	// slots for `[0, active)` so inactive trailing workers stay asleep, and blocks until each active
	// share is done.
	#dispatch(
		opcode: number,
		values: readonly number[],
		total: number,
		band: number,
		workers: number = this.#host.size,
	): void {
		const control = this.#control
		const size = this.#host.size
		const active = Math.max(1, Math.min(size, workers))
		const ready = Atomics.load(control, CONTROL_SLOTS.ready)
		if (ready !== size) {
			throw new InferError(
				`${ready} of ${size} worker threads are running; start the executor again after destroying it.`,
				{ code: 'THREAD', context: { ready, size } },
			)
		}
		for (const [index, value] of values.entries()) {
			Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
		}
		Atomics.store(control, CONTROL_SLOTS.arity, values.length)
		for (let index = 0; index <= size; index += 1) {
			const bound = index <= active ? computeShare(total, index, active, band) : total
			Atomics.store(control, CONTROL_SLOTS.bounds + index, bound)
		}
		Atomics.store(control, CONTROL_SLOTS.bounds + size + 1, active)
		Atomics.store(control, CONTROL_SLOTS.done, 0)
		this.#send(opcode, active)
		this.#settle(active)
	}

	// Raises the generation after writing the opcode, increments per-worker wake slots for `[0, target)`,
	// and notifies each targeted sleeper (falling back to global `generation` notify for legacy workers
	// whose `sleepersSlot` fast-path marker bit is unset).
	#send(opcode: number, active: number = this.#host.size): void {
		const control = this.#control
		const size = this.#host.size
		const target = opcode === THREAD_OPCODES.stop ? size : active
		const sleepersSlot = CONTROL_SLOTS.bounds + size + 2
		const wakeBase = sleepersSlot + 1
		Atomics.store(control, CONTROL_SLOTS.opcode, opcode)
		Atomics.add(control, CONTROL_SLOTS.generation, 1)
		for (let index = 0; index < target; index += 1) {
			Atomics.add(control, wakeBase + index, 1)
		}
		const sleepers = Atomics.load(control, sleepersSlot)
		if ((sleepers & (1 << 31)) === 0) {
			Atomics.notify(control, CONTROL_SLOTS.generation)
			return
		}
		for (let index = 0; index < target; index += 1) {
			if (opcode === THREAD_OPCODES.stop || index >= 31 || (sleepers & (1 << index)) !== 0) {
				Atomics.notify(control, wakeBase + index, 1)
			}
		}
	}

	// Blocks through the host's wait until every active worker has counted itself done. A worker
	// whose share throws never counts itself, so the host's wait refuses the call instead.
	#settle(active: number): void {
		const control = this.#control
		if (active < this.#host.size || this.#host.size <= 4) {
			if (Atomics.load(control, CONTROL_SLOTS.done) >= active) return
			const spinStart = performance.now()
			for (let spins = 0; ; spins += 1) {
				if (Atomics.load(control, CONTROL_SLOTS.done) >= active) return
				if ((spins & 255) === 255 && performance.now() - spinStart >= THREAD_SPIN_MS) break
			}
		}
		// No timer fires while this thread blocks, so the bound reads the clock between waits.
		const deadline = performance.now() + THREAD_TIMEOUT
		for (;;) {
			const done = Atomics.load(control, CONTROL_SLOTS.done)
			if (done >= active) break
			const remaining = deadline - performance.now()
			if (remaining <= 0) {
				throw new InferError(
					`${done} of ${active} worker threads finished their share within ${THREAD_TIMEOUT} ms.`,
					{ code: 'THREAD', context: { done, size: active } },
				)
			}
			this.#host.wait(control, CONTROL_SLOTS.done, done, remaining)
		}
	}
}
