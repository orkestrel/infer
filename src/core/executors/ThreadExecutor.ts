import type { AnyFunction } from '@orkestrel/contract'
import { isFunction } from '@orkestrel/contract'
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
	RING_FIELDS,
	RING_LIMIT,
	RING_SLOTS,
	RING_STRIDE,
	THREAD_OPCODES,
	THREAD_SPIN_MS,
	THREAD_TIMEOUT,
} from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	buildActivateArguments,
	buildAddArguments,
	buildAttendArguments,
	buildBiasArguments,
	buildCenterArguments,
	buildConvolveArguments,
	buildCopyArguments,
	buildDecayArguments,
	buildExpertArguments,
	buildGateArguments,
	buildModulateArguments,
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
	computeMemoryLayout,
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
 * each vision `attend` a share of every tile's heads per thread through the `attendTile` export in
 * one dispatch, the calling thread running the tail share, a tile holding up to `ATTEND_TILE`
 * patches, each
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
 * `start` maps each opcode to its export and the export's arity, and every share on the calling
 * thread runs through that table by a direct call, with no argument array. `activate`, `bias`,
 * `center`, and `copy` run on the calling thread below 16384 elements, and a `copy` whose source and
 * target rows overlap always runs there; larger ones split across `size + 1` shares. `defer` opens
 * recording: each later command validates, then writes one descriptor into the command ring, and
 * `execute` runs the recorded commands in order and closes recording. A ring of commands the calling
 * thread runs alone wakes no worker, a ring of one command runs as a single dispatch, and any other
 * ring wakes the workers once, each command waiting for the one before it. A full ring of
 * `RING_LIMIT` commands executes and recording continues. A command that fails validation while
 * recording discards the ring, closes recording, and throws, so no recorded command runs. A fault
 * inside a ring latches the executor as a dispatch fault does, and a ring whose command progress
 * stalls past `THREAD_TIMEOUT` throws with the `THREAD` code and `context.progress` and
 * `context.length`.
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
	readonly #ring: SharedArrayBuffer
	readonly #ringView: Int32Array<SharedArrayBuffer>
	readonly #plan: Int32Array
	#kernel: KernelInterface | undefined
	#instance: WebAssembly.Instance | undefined
	#fns: ReadonlyArray<AnyFunction | undefined> | undefined
	#arity: Int32Array | undefined
	#fault: InferError | undefined
	#destroyed = false
	#recording = false
	#count = 0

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
		this.#ring = new SharedArrayBuffer(RING_LIMIT * RING_STRIDE * 4)
		this.#ringView = new Int32Array(this.#ring)
		// A plan entry holds the command index, opcode, shares, start, end, and twelve arguments.
		this.#plan = new Int32Array(RING_LIMIT * (RING_STRIDE + 1))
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
			const instance = new WebAssembly.Instance(context.module, {
				env: { memory: context.memory, exp: Math.exp },
			})
			this.#instance = instance
			const length = Math.max(...Object.values(THREAD_OPCODES)) + 1
			const fns: Array<AnyFunction | undefined> = Array.from({ length }, () => undefined)
			const arity = new Int32Array(length).fill(-1)
			for (const [name, code] of Object.entries(THREAD_OPCODES)) {
				if (code === THREAD_OPCODES.stop || code === THREAD_OPCODES.ring) continue
				const value: unknown = instance.exports[name]
				if (!isFunction(value)) continue
				fns[code] = value
				arity[code] = value.length - 2
			}
			this.#fns = fns
			this.#arity = arity
			const setup: ThreadContext = { ...context, control: this.#control.buffer, ring: this.#ring }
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
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.quantize(command)
			kernel.multiply(command, 0, command.rows)
			return
		}
		const activation = ACTIVATION_FORMATS[command.format]
		const parallel =
			activation !== 'F32' &&
			command.count >= QUANTIZE_PARALLEL_THRESHOLD &&
			command.count * command.columns >= 32_768
		const quantizer =
			activation === 'Q8_0' ? THREAD_OPCODES.quantizeQ8_0Share : THREAD_OPCODES.quantizeQ8_KShare
		const size = this.#host.size
		const baseRequested =
			command.count === 1 && size >= 4
				? Math.ceil(size / 2)
				: command.count <= 8 && size >= 12
					? size - 3
					: size + 1
		const requested =
			command.count === 1 && (command.rows * command.columns <= 1_048_576 || command.columns <= 256)
				? Math.min(baseRequested, 4)
				: baseRequested
		if (!this.#recording) {
			if (parallel) {
				const [input, output, columns, count] = buildQuantizeArguments(context, command)
				this.#dispatch(quantizer, [input, output, columns], count, 1, size, false)
			} else {
				kernel.quantize(command)
			}
			const opcode = THREAD_OPCODES[renderMultiplyExport(command.format)]
			const values = buildMultiplyArguments(context, command)
			this.#dispatch(opcode, values, command.rows, KERNEL_BAND, requested, true)
			return
		}
		const quantized =
			activation === 'F32' ? undefined : this.#guard(() => buildQuantizeArguments(context, command))
		const values = this.#guard(() => buildMultiplyArguments(context, command))
		const opcode = THREAD_OPCODES[renderMultiplyExport(command.format)]
		this.#reserve(quantized === undefined ? 1 : 2)
		if (quantized !== undefined) {
			const [input, output, columns, count] = quantized
			this.#record(quantizer, [input, output, columns], count, 1, parallel ? size : 1, !parallel)
		}
		this.#record(opcode, values, command.rows, KERNEL_BAND, requested, true)
	}

	/**
	 * Runs a decoder's attention pass, one share of query heads and tokens per thread, or a vision
	 * encoder's, one share of every tile's heads per thread, a tile holding up to `ATTEND_TILE`
	 * patches, and returns when every share is done.
	 *
	 * @remarks
	 * A vision pass numbers its items in tile-heads, `0` to `Math.ceil(patches / ATTEND_TILE) *
	 * heads`, so the calling thread runs its tail share through its own instance's `attendTile`
	 * export, not through `Kernel.attend`, which numbers its items in patch-heads.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand | VisionAttendCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if ('patches' in command) {
			const [, , , , , heads] = this.#guard(() => buildVisionAttendArguments(context, command, 0))
			if (context.module === undefined || this.#instance === undefined) {
				kernel.attend(command, 0, command.patches * heads)
				return
			}
			const values = this.#guard(() =>
				buildVisionTileArguments(context, command, 0, command.patches),
			)
			const total = Math.ceil(command.patches / ATTEND_TILE) * heads
			this.#submit(THREAD_OPCODES.attendTile, values, total, 1, this.#host.size + 1, false, true)
			return
		}
		const decoder = this.#requireDecoder(context, 'attend')
		const total = command.count * decoder.architecture.queries
		if (decoder.module === undefined) {
			kernel.attend(command, 0, total)
			return
		}
		const values = this.#guard(() => buildAttendArguments(decoder, command))
		const inline = command.count === 1 && command.past < 256
		const requested =
			command.count === 1 &&
			(decoder.architecture.dimension <= 256 ||
				total * command.past * decoder.architecture.head < 524_288)
				? Math.min(this.#host.size + 1, 4)
				: this.#host.size + 1
		this.#submit(THREAD_OPCODES.attend, values, total, 1, requested, inline, true)
	}

	/**
	 * Runs a SwiGLU gate, one share of elements per thread, and returns when every share is done.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const decoder = this.#requireDecoder(context, 'gate')
		const total = command.count * command.width
		if (decoder.module === undefined) {
			kernel.gate(command, 0, total)
			return
		}
		const values = this.#guard(() => buildGateArguments(decoder, command))
		const requested =
			total < 32_768 && this.#host.size >= 4 ? Math.ceil(this.#host.size / 2) : this.#host.size + 1
		const inline = total < 4096
		this.#submit(THREAD_OPCODES.gate, values, total, MEMORY_ALIGNMENT, requested, inline, true)
	}

	/**
	 * Runs a delta block's causal convolution, one share of whole runs of channels per thread, and
	 * returns when every share is done.
	 *
	 * @param command - The convolution to run
	 */
	convolve(command: ConvolveCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const decoder = this.#requireDecoder(context, 'convolve')
		const values = this.#guard(() => buildConvolveArguments(decoder, command))
		const [, , , , channels] = values
		if (decoder.module === undefined) {
			kernel.convolve(command, 0, channels)
			return
		}
		this.#submit(
			THREAD_OPCODES.convolve,
			values,
			channels,
			MEMORY_ALIGNMENT,
			this.#host.size + 1,
			command.count === 1,
			true,
		)
	}

	/**
	 * Runs the gated delta rule, one share of whole value heads per thread, and returns when every
	 * share is done.
	 *
	 * @param command - The pass to run
	 */
	recur(command: RecurCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const decoder = this.#requireDecoder(context, 'recur')
		const values = this.#guard(() => buildRecurArguments(decoder, command))
		const [, , , , , heads] = values
		if (decoder.module === undefined) {
			kernel.recur(command, 0, heads)
			return
		}
		const requested =
			command.count === 1 && this.#host.size >= 4
				? Math.ceil(this.#host.size / 2)
				: this.#host.size + 1
		this.#submit(THREAD_OPCODES.recur, values, heads, 1, requested, false, true)
	}

	/**
	 * Runs a transposed matrix multiply `dX += dY * W`, splitting columns across threads in whole
	 * block units, and returns when every share is done.
	 *
	 * @param command - The transposed multiply to run
	 */
	multiplyTranspose(command: MultiplyCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.multiplyTranspose(command, 0, command.columns)
			return
		}
		const values = this.#guard(() => buildMultiplyTransposeArguments(context, command))
		const band =
			command.format === 'F32' || command.format === 'BF16'
				? 4
				: GGUF_BLOCKS[command.format].elements
		const inline = command.rows * command.columns <= 4096
		this.#submit(
			THREAD_OPCODES[renderMultiplyTransposeExport(command.format)],
			values,
			command.columns,
			band,
			this.#host.size + 1,
			inline,
			true,
		)
	}

	/**
	 * Runs RMS normalization over rows, dispatching across threads when `rows * width >= 16384` and
	 * running the WASM kernel inline on the calling thread for smaller slabs.
	 *
	 * @param command - The normalization command
	 */
	normalize(command: NormalizeCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.normalize(command, 0, command.rows)
			return
		}
		const values = this.#guard(() => buildNormalizeArguments(context, command))
		const inline = command.rows * command.width < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.normalize, values, command.rows, 1, requested, inline, true)
	}

	/**
	 * Runs rotary pair turns over heads, dispatching across threads when `count * heads > 32`.
	 *
	 * @param command - The rotation command
	 */
	rotate(command: RotateCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const total = command.count * command.heads
		if (context.module === undefined) {
			kernel.rotate(command, 0, total)
			return
		}
		const values = this.#guard(() => buildRotateArguments(context, command))
		this.#submit(THREAD_OPCODES.rotate, values, total, 1, this.#host.size + 1, total <= 32, true)
	}

	/**
	 * Scales contiguous heads to unit L2 norm in place, dispatching across threads when
	 * `count * rows > 32`.
	 *
	 * @param command - The unit normalization command
	 */
	unit(command: UnitCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const total = command.count * command.rows
		if (context.module === undefined) {
			kernel.unit(command, 0, total)
			return
		}
		const values = this.#guard(() => buildUnitArguments(context, command))
		this.#submit(THREAD_OPCODES.unit, values, total, 1, this.#host.size + 1, total <= 32, true)
	}

	/**
	 * Applies sigmoid and decay over delta-block value heads, dispatching across threads when
	 * `count * values > 32`.
	 *
	 * @param command - The decay command
	 */
	decay(command: DecayCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		const total = command.count * command.values
		if (context.module === undefined) {
			kernel.decay(command, 0, total)
			return
		}
		const values = this.#guard(() => buildDecayArguments(context, command))
		this.#submit(THREAD_OPCODES.decay, values, total, 1, this.#host.size + 1, total <= 32, true)
	}

	/**
	 * Adds a source float slice into a target float slice in place, dispatching across threads when
	 * `length >= 16384`.
	 *
	 * @param command - The addition command
	 */
	add(command: AddCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.add(command, 0, command.length)
			return
		}
		const values = this.#guard(() => buildAddArguments(context, command))
		const { length } = command
		const inline = length < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.add, values, length, MEMORY_ALIGNMENT, requested, inline, true)
	}

	/**
	 * Replaces each `gate` element with its sigmoid and scales `target` by it in place, dispatching
	 * across threads when `length >= 16384`.
	 *
	 * @param command - The modulation command
	 */
	modulate(command: ModulateCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.modulate(command, 0, command.length)
			return
		}
		const values = this.#guard(() => buildModulateArguments(context, command))
		const { length } = command
		const inline = length < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.modulate, values, length, MEMORY_ALIGNMENT, requested, inline, true)
	}

	/**
	 * Applies the table GELU in place over a vision encoder's slice, dispatching across threads when
	 * `length >= 16384` in whole runs of `MEMORY_ALIGNMENT` elements.
	 *
	 * @param command - The activation command
	 */
	activate(command: ActivateCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.activate(command, 0, command.length)
			return
		}
		const values = this.#guard(() => buildActivateArguments(context, command))
		const inline = command.length < 16_384
		const requested = this.#host.size + 1
		this.#submit(
			THREAD_OPCODES.activate,
			values,
			command.length,
			MEMORY_ALIGNMENT,
			requested,
			inline,
			true,
		)
	}

	/**
	 * Adds a bias vector in place to each row, dispatching rows across threads when
	 * `count * width >= 16384`.
	 *
	 * @param command - The bias command
	 */
	bias(command: BiasCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.bias(command, 0, command.count)
			return
		}
		const values = this.#guard(() => buildBiasArguments(context, command))
		const inline = command.count * command.width < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.bias, values, command.count, 1, requested, inline, true)
	}

	/**
	 * Runs layer normalization with gain and bias over rows, dispatching rows across threads when
	 * `rows * width >= 16384`.
	 *
	 * @param command - The layer normalization command
	 */
	center(command: CenterCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.center(command, 0, command.rows)
			return
		}
		const values = this.#guard(() => buildCenterArguments(context, command))
		const inline = command.rows * command.width < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.center, values, command.rows, 1, requested, inline, true)
	}

	/**
	 * Copies strided rows of kernel memory, keeping every bit pattern, dispatching rows across
	 * threads when `count * width >= 16384` and the source and target rows do not overlap.
	 *
	 * @remarks
	 * Overlapping rows copy in ascending order on the calling thread alone, so every source word is
	 * read before it is written over.
	 *
	 * @param command - The row copy command
	 */
	copy(command: CopyCommand): void {
		const kernel = this.#requireKernel()
		const { context } = kernel
		if (context.module === undefined) {
			kernel.copy(command, 0, command.count)
			return
		}
		const values = this.#guard(() => buildCopyArguments(context, command))
		const extent = (command.count - 1) * command.stride + command.width
		const reach = (command.count - 1) * command.pitch + command.width
		const overlaps =
			command.target < command.source + extent && command.source < command.target + reach
		const inline = overlaps || command.count * command.width < 16_384
		const requested = this.#host.size + 1
		this.#submit(THREAD_OPCODES.copy, values, command.count, 1, requested, inline, true)
	}

	/**
	 * Opens command recording, so each later command validates and queues in the command ring until
	 * `execute`; a no-op while recording is open or when the context carries no module.
	 */
	defer(): void {
		const kernel = this.#requireKernel()
		if (kernel.context.module === undefined || this.#recording) return
		this.#recording = true
		this.#count = 0
	}

	/**
	 * Runs every recorded command to completion, in order, and closes recording; a no-op when no
	 * command is recorded.
	 */
	execute(): void {
		this.#requireKernel()
		this.#flush(false)
	}

	/**
	 * Quantizes shared MoE input rows once, then fans all `count * active` routed `(token, slot)`
	 * expert evaluations across threads in a single wakeup.
	 *
	 * @remarks
	 * While recording is open, it executes the recorded commands first, which closes recording.
	 *
	 * @param command - The mixture-of-experts pass to run
	 */
	experts(command: ExpertCommand): void {
		const kernel = this.#requireKernel()
		const decoder = this.#requireDecoder(kernel.context, 'experts')
		if (this.#recording) this.execute()
		kernel.quantize(command)
		const total = command.count * command.active
		if (decoder.module === undefined) {
			kernel.experts(command, 0, total)
			if (command.weights !== undefined && command.target !== undefined) {
				kernel.scatterExperts(command, 0, command.count)
			}
			return
		}
		const values = buildExpertArguments(decoder, command)
		this.#dispatch(THREAD_OPCODES.experts, values, total, 1, this.#host.size + 1, true)
		if (command.weights !== undefined && command.target !== undefined) {
			if (command.count > 1) {
				const layout = computeMemoryLayout(decoder.architecture, decoder.limit, decoder.offset)
				this.#dispatch(
					THREAD_OPCODES.scatterExperts,
					[
						4 * (layout.activations + command.output),
						4 * (layout.activations + command.weights),
						4 * (layout.activations + command.target),
						command.dimension,
						command.active,
					],
					command.count,
					1,
					this.#host.size + 1,
					true,
				)
			} else {
				kernel.scatterExperts(command, 0, command.count)
			}
		}
	}

	/**
	 * Discards any open recording, stops every worker, and destroys the host; a second call does
	 * nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#recording = false
		this.#count = 0
		this.#fns = undefined
		this.#arity = undefined
		this.#kernel = undefined
		this.#instance = undefined
		this.#fault = undefined
		this.#send(THREAD_OPCODES.stop, this.#host.size)
		await this.#host.destroy()
	}

	// Returns the started kernel unless destroyed or latched fail-closed by a prior fault.
	#requireKernel(): KernelInterface {
		const kernel = requireKernel(this.#kernel, this.#destroyed)
		if (this.#fault !== undefined) throw this.#fault
		return kernel
	}

	// Checks that a command runs on a decoder context, discarding an open recording when it does not.
	#requireDecoder(context: ExecutorContext | VisionContext, name: string): ExecutorContext {
		try {
			checkVisionCommand(context, name)
		} catch (error) {
			this.#discard()
			throw error
		}
		return context
	}

	// Builds a command's arguments; while recording, a refusal discards the open ring first.
	#guard<T>(build: () => T): T {
		if (!this.#recording) return build()
		try {
			return build()
		} catch (error) {
			this.#discard()
			throw error
		}
	}

	// Closes recording and drops every recorded command without running it.
	#discard(): void {
		this.#recording = false
		this.#count = 0
	}

	// Executes the recorded commands and reopens recording when `needed` more overflow the ring.
	#reserve(needed: number): void {
		if (this.#count + needed > RING_LIMIT) this.#flush(true)
	}

	// Writes one command descriptor into the ring, with the share count `#dispatch` would pick:
	// positive when the calling thread runs the tail share, negative when workers run every share.
	#record(
		opcode: number,
		values: readonly number[],
		total: number,
		band: number,
		requested: number,
		caller: boolean,
	): void {
		const size = this.#host.size
		const maxShares = Math.max(1, Math.min(Math.ceil(total / band), caller ? size + 1 : size))
		const shares = Math.max(1, Math.min(maxShares, requested))
		const view = this.#ringView
		const base = this.#count * RING_STRIDE
		view[base + RING_FIELDS.opcode] = opcode
		view[base + RING_FIELDS.shares] = caller ? shares : -shares
		view[base + RING_FIELDS.total] = total
		view[base + RING_FIELDS.band] = band
		for (const [index, value] of values.entries()) {
			view[base + RING_FIELDS.arguments + index] = value
		}
		this.#count += 1
	}

	// Records a validated command while recording, else runs it: on the calling thread alone when
	// `inline`, otherwise through the single-command protocol.
	#submit(
		opcode: number,
		values: readonly number[],
		total: number,
		band: number,
		requested: number,
		inline: boolean,
		caller: boolean,
	): void {
		if (this.#recording) {
			this.#reserve(1)
			this.#record(opcode, values, total, band, inline ? 1 : requested, inline || caller)
			return
		}
		if (inline) {
			try {
				this.#call(opcode, values, 0, 0, total)
			} catch (error) {
				const fault = this.#toCallerFault(error)
				this.#fault = fault
				throw fault
			}
		} else this.#dispatch(opcode, values, total, band, requested, caller)
	}

	// Runs one share on the calling thread through the export table by a direct call of the export's
	// fixed arity, reading the arguments from `source` at `base`.
	#call(
		opcode: number,
		source: Int32Array | readonly number[],
		at: number,
		start: number,
		end: number,
	): void {
		const fn = this.#fns?.[opcode]
		const count = this.#arity?.[opcode]
		if (fn === undefined || count === undefined || count < 0) {
			throw new InferError(`The kernel module exports no function for opcode ${opcode}.`, {
				code: 'ARGUMENT',
				context: { opcode },
			})
		}
		switch (count) {
			case 1:
				fn(source[at] ?? 0, start, end)
				return
			case 2:
				fn(source[at] ?? 0, source[at + 1] ?? 0, start, end)
				return
			case 3:
				fn(source[at] ?? 0, source[at + 1] ?? 0, source[at + 2] ?? 0, start, end)
				return
			case 5:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					start,
					end,
				)
				return
			case 6:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					source[at + 5] ?? 0,
					start,
					end,
				)
				return
			case 7:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					source[at + 5] ?? 0,
					source[at + 6] ?? 0,
					start,
					end,
				)
				return
			case 8:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					source[at + 5] ?? 0,
					source[at + 6] ?? 0,
					source[at + 7] ?? 0,
					start,
					end,
				)
				return
			case 9:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					source[at + 5] ?? 0,
					source[at + 6] ?? 0,
					source[at + 7] ?? 0,
					source[at + 8] ?? 0,
					start,
					end,
				)
				return
			case 12:
				fn(
					source[at] ?? 0,
					source[at + 1] ?? 0,
					source[at + 2] ?? 0,
					source[at + 3] ?? 0,
					source[at + 4] ?? 0,
					source[at + 5] ?? 0,
					source[at + 6] ?? 0,
					source[at + 7] ?? 0,
					source[at + 8] ?? 0,
					source[at + 9] ?? 0,
					source[at + 10] ?? 0,
					source[at + 11] ?? 0,
					start,
					end,
				)
				return
			default:
				throw new InferError(
					`The kernel export for opcode ${opcode} takes ${count} arguments, which no fixed-arity call covers.`,
					{ code: 'ARGUMENT', context: { opcode, arity: count } },
				)
		}
	}

	// Closes recording, runs the recorded commands, and reopens recording when `reopen` is true. A
	// fault leaves recording closed.
	#flush(reopen: boolean): void {
		this.#recording = false
		const length = this.#count
		this.#count = 0
		if (length > 0) this.#replay(length)
		this.#recording = reopen
	}

	// Runs `length` recorded commands: inline when the calling thread holds every share, as one
	// single-command dispatch when there is one command, and as a command ring otherwise.
	#replay(length: number): void {
		const view = this.#ringView
		let workerCount = 0
		for (let k = 0; k < length; k += 1) {
			const shares = view[k * RING_STRIDE + RING_FIELDS.shares] ?? 0
			workerCount = Math.max(workerCount, shares < 0 ? -shares : shares - 1)
		}
		if (workerCount === 0) {
			try {
				for (let k = 0; k < length; k += 1) {
					const base = k * RING_STRIDE
					const opcode = view[base + RING_FIELDS.opcode] ?? 0
					const total = view[base + RING_FIELDS.total] ?? 0
					this.#call(opcode, view, base + RING_FIELDS.arguments, 0, total)
				}
			} catch (error) {
				const fault = this.#toCallerFault(error)
				this.#fault = fault
				throw fault
			}
			return
		}
		if (length === 1) {
			const opcode = view[RING_FIELDS.opcode] ?? 0
			const shares = view[RING_FIELDS.shares] ?? 0
			const count = Math.max(0, this.#arity?.[opcode] ?? 0)
			const values = Array.from(view.subarray(RING_FIELDS.arguments, RING_FIELDS.arguments + count))
			const total = view[RING_FIELDS.total] ?? 0
			const band = view[RING_FIELDS.band] ?? 1
			this.#dispatch(opcode, values, total, band, Math.abs(shares), shares > 0)
			return
		}
		this.#executeRing(length, workerCount)
	}

	// Publishes the recorded commands as one ring: pre-scans the calling thread's shares, wakes
	// workers `[0, workerCount)` once, runs each caller share after `progress` reaches its command,
	// and returns when `progress` reaches `length`.
	#executeRing(length: number, workerCount: number): void {
		if (this.#fault !== undefined) throw this.#fault
		const control = this.#control
		const size = this.#host.size
		const ready = Atomics.load(control, CONTROL_SLOTS.ready)
		if (ready !== size) {
			throw new InferError(
				`${ready} of ${size} worker threads are running; start the executor again after destroying it.`,
				{ code: 'THREAD', context: { ready, size } },
			)
		}
		const view = this.#ringView
		const plan = this.#plan
		const stride = RING_STRIDE + 1
		let planned = 0
		for (let k = 0; k < length; k += 1) {
			const base = k * RING_STRIDE
			const shares = view[base + RING_FIELDS.shares] ?? 0
			if (shares <= 0) continue
			const total = view[base + RING_FIELDS.total] ?? 0
			const band = view[base + RING_FIELDS.band] ?? 1
			const at = planned * stride
			plan[at] = k
			plan[at + 1] = view[base + RING_FIELDS.opcode] ?? 0
			plan[at + 2] = shares
			plan[at + 3] = shares === 1 ? 0 : computeShare(total, shares - 1, shares, band)
			plan[at + 4] = total
			plan.set(view.subarray(base + RING_FIELDS.arguments, base + RING_STRIDE), at + 5)
			planned += 1
		}
		const spin = workerCount < size || size <= 4 ? 1 : 0
		const progressSlot = CONTROL_SLOTS.arguments + RING_SLOTS.progress
		const sleepersSlot = CONTROL_SLOTS.arguments + RING_SLOTS.sleepers
		const arrivedSlot = CONTROL_SLOTS.arguments + RING_SLOTS.arrived
		Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.length, length)
		Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.participants, workerCount + 1)
		Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.spin, spin)
		Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.abort, 0)
		Atomics.store(control, sleepersSlot, 0)
		Atomics.store(control, progressSlot, 0)
		Atomics.store(control, arrivedSlot, 0)
		Atomics.store(control, CONTROL_SLOTS.bounds + size + 1, workerCount)
		Atomics.store(control, CONTROL_SLOTS.done, 0)
		this.#send(THREAD_OPCODES.ring, workerCount)
		for (let p = 0; p < planned; p += 1) {
			const at = p * stride
			const k = plan[at] ?? 0
			const opcode = plan[at + 1] ?? 0
			const shares = plan[at + 2] ?? 0
			const start = plan[at + 3] ?? 0
			const end = plan[at + 4] ?? 0
			this.#settleRing(k, length, spin, workerCount)
			try {
				if (end > start) this.#call(opcode, plan, at + 5, start, end)
			} catch (error) {
				this.#abortRing(error, workerCount)
			}
			if (shares === 1 || Atomics.add(control, arrivedSlot, 1) + 1 === shares) {
				Atomics.store(control, arrivedSlot, 0)
				if (
					Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.abort) === 0 &&
					Atomics.compareExchange(control, progressSlot, k, k + 1) === k &&
					Atomics.load(control, sleepersSlot) > 0
				) {
					Atomics.notify(control, progressSlot)
				}
			}
		}
		this.#settleRing(length, length, spin, workerCount)
	}

	// Waits for `progress` to reach `target`, turning a worker fault into an aborted, drained, and
	// latched ring fault; a timeout, already latched and not drained, passes through.
	#settleRing(target: number, length: number, spin: number, workerCount: number): void {
		try {
			this.#waitProgress(target, length, spin)
		} catch (error) {
			if (error === this.#fault) throw error
			this.#abortRing(error, workerCount)
		}
	}

	// Aborts the open ring after a caller or worker fault: raises `abort`, wakes every parked
	// participant, latches the fault, and drains the woken workers before throwing it.
	#abortRing(error: unknown, workerCount: number): never {
		const control = this.#control
		const progressSlot = CONTROL_SLOTS.arguments + RING_SLOTS.progress
		Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.abort, 1)
		Atomics.store(control, progressSlot, -1)
		Atomics.notify(control, progressSlot)
		const fault = this.#toCallerFault(error)
		this.#fault = fault
		this.#drainQuietly(workerCount)
		throw fault
	}

	// Blocks until `progress` equals `target`: spins first, then parks through the host's wait on the
	// control array. A negative `progress` surfaces the host's worker fault; the watchdog resets
	// whenever `progress` advances, and a stall past `THREAD_TIMEOUT` aborts the ring and latches a
	// timeout fault with no drain.
	#waitProgress(target: number, length: number, spin: number): void {
		const control = this.#control
		const progressSlot = CONTROL_SLOTS.arguments + RING_SLOTS.progress
		const sleepersSlot = CONTROL_SLOTS.arguments + RING_SLOTS.sleepers
		const initial = Atomics.load(control, progressSlot)
		if (initial === target) return
		const watchdog = { seen: initial, deadline: 0 }
		const spinStart = performance.now()
		for (let spins = 0; ; spins += 1) {
			const seen = Atomics.load(control, progressSlot)
			if (seen !== watchdog.seen) watchdog.seen = seen
			if (seen === target || seen < 0) break
			if (spin === 0 && spins >= 63) break
			if (spin === 1 && (spins & 255) === 255 && performance.now() - spinStart >= THREAD_SPIN_MS) {
				break
			}
		}
		watchdog.deadline = performance.now() + THREAD_TIMEOUT
		for (;;) {
			const seen = Atomics.load(control, progressSlot)
			if (seen === target) return
			if (seen < 0) {
				this.#host.wait(control, progressSlot, seen, 0)
				throw new InferError('A worker thread failed during the command ring.', {
					code: 'THREAD',
					context: { progress: seen, length },
				})
			}
			const now = performance.now()
			if (seen !== watchdog.seen) {
				watchdog.seen = seen
				watchdog.deadline = now + THREAD_TIMEOUT
			}
			const remaining = watchdog.deadline - now
			if (remaining <= 0) {
				Atomics.store(control, CONTROL_SLOTS.arguments + RING_SLOTS.abort, 1)
				Atomics.store(control, progressSlot, -1)
				Atomics.notify(control, progressSlot)
				const fault = new InferError(
					`The command ring timed out at command ${seen} of ${length} within ${THREAD_TIMEOUT} ms.`,
					{ code: 'THREAD', context: { progress: seen, length } },
				)
				this.#fault = fault
				throw fault
			}
			Atomics.add(control, sleepersSlot, 1)
			try {
				const current = Atomics.load(control, progressSlot)
				if (current !== target && current >= 0) {
					this.#host.wait(control, progressSlot, current, remaining)
				}
			} finally {
				Atomics.sub(control, sleepersSlot, 1)
			}
		}
	}

	// Writes a command's arguments, share bounds, and active worker count, advances per-worker wake
	// slots for `[0, workerCount)`, runs the calling thread's tail share when `caller` is true, and
	// waits until every active worker has completed before returning or latching any fault.
	#dispatch(
		opcode: number,
		values: readonly number[],
		total: number,
		band: number,
		requested: number,
		caller: boolean,
	): void {
		if (this.#fault !== undefined) throw this.#fault
		const control = this.#control
		const size = this.#host.size
		const maxShares = Math.max(1, Math.min(Math.ceil(total / band), caller ? size + 1 : size))
		const shares = Math.max(1, Math.min(maxShares, requested))
		const ready = Atomics.load(control, CONTROL_SLOTS.ready)
		if (ready !== size) {
			throw new InferError(
				`${ready} of ${size} worker threads are running; start the executor again after destroying it.`,
				{ code: 'THREAD', context: { ready, size } },
			)
		}
		if (caller && shares === 1) {
			try {
				this.#call(opcode, values, 0, 0, total)
			} catch (error) {
				const fault = this.#toCallerFault(error)
				this.#fault = fault
				throw fault
			}
			return
		}
		const workerCount = caller ? shares - 1 : shares
		for (const [index, value] of values.entries()) {
			Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
		}
		Atomics.store(control, CONTROL_SLOTS.arity, values.length)
		for (let index = 0; index <= size; index += 1) {
			const bound = index <= workerCount ? computeShare(total, index, shares, band) : total
			Atomics.store(control, CONTROL_SLOTS.bounds + index, bound)
		}
		Atomics.store(control, CONTROL_SLOTS.bounds + size + 1, workerCount)
		Atomics.store(control, CONTROL_SLOTS.done, 0)
		this.#send(opcode, workerCount)
		if (!caller) {
			try {
				this.#settle(workerCount)
			} catch (error) {
				const fault = this.#toCallerFault(error)
				this.#fault = fault
				throw fault
			}
			return
		}
		const callerStart = computeShare(total, workerCount, shares, band)
		this.#runTail(opcode, values, workerCount, callerStart, total)
	}

	// Executes the calling thread's tail share `[start, end)` while workers run `[0, workerCount)`,
	// draining all active workers in every unwind path and latching the executor fail-closed on fault.
	#runTail(
		opcode: number,
		values: readonly number[],
		workerCount: number,
		start: number,
		end: number,
	): void {
		try {
			if (end > start) this.#call(opcode, values, 0, start, end)
		} catch (error) {
			const fault = this.#toCallerFault(error)
			this.#fault = fault
			this.#drainQuietly(workerCount)
			throw fault
		}
		try {
			this.#settle(workerCount)
		} catch (error) {
			const fault = this.#toCallerFault(error)
			this.#fault = fault
			throw fault
		}
	}

	// Waits for active workers to finish before unwinding after a calling-thread trap.
	#drainQuietly(active: number): void {
		try {
			this.#settle(active)
		} catch {
			// Caller fault already latched in `#fault`; worker completion drain finished.
		}
	}

	// Normalizes a calling-thread or worker settle failure into a `THREAD`-coded `InferError`.
	#toCallerFault(error: unknown): InferError {
		if (isInferError(error) && error.code === 'THREAD') return error
		const name = error instanceof Error ? error.name : undefined
		const message = error instanceof Error ? error.message : String(error)
		return new InferError(
			`The calling thread failed during its share${name === undefined ? '' : ` with ${name}`}: ${message}`,
			{
				code: 'THREAD',
				cause: error,
				context: {
					worker: -1,
					...(name === undefined ? {} : { name }),
					message,
				},
			},
		)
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
