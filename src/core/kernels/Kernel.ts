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
	WeightFormat,
} from '../types.js'
import { ACTIVATION_FORMATS, ATTEND_TILE, MEMORY_ALIGNMENT } from '../constants.js'
import { InferError } from '../errors.js'
import {
	addRows,
	alignOffset,
	attendRows,
	biasRows,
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
	checkContext,
	checkShare,
	checkVisionCommand,
	computeActivationBytes,
	computeMemoryLayout,
	computeQ4_KDot,
	computeQ5_0Dot,
	computeQ6_KDot,
	computeQ8_0Dot,
	computeRowScale,
	computeTableGELU,
	computeVisionRuns,
	convolveRows,
	copyRows,
	decayRows,
	forwardExperts,
	gateRows,
	multiplyBF16Rows,
	multiplyBlockRows,
	multiplyRows,
	multiplyTransposeRows,
	modulateRows,
	quantizeInputRows,
	readExport,
	recurRows,
	renderMultiplyExport,
	renderMultiplyTransposeExport,
	rotateRows,
	scatterExpertRows,
	writeLayerNormRows,
	writeUnitRows,
} from '../helpers.js'

/**
 * Runs the forward's kernels over one context's memory on the calling thread, one share at a time.
 *
 * @remarks
 * The kernel instantiates the context's module over its memory when the context carries one, and
 * otherwise runs the TypeScript reference kernels: `multiplyRows` for `F32` weights,
 * `multiplyBF16Rows` for `BF16` weights, `multiplyBlockRows` over each block format's reference for
 * the block formats, `quantizeQ8_0Row` and `quantizeQ8_KRow`, `attendRows`, `gateRows`,
 * `convolveRows`, `recurRows`, `computeTableGELU` over the memory's table, `biasRows`,
 * `writeLayerNormRows`, and `copyRows`. The block
 * references, the gate's, the convolution's, and the delta rule's write the bits the module writes.
 * A multiply whose `ACTIVATION_FORMATS` format quantizes reads the rows `quantize` wrote, so
 * call `quantize` with the command before its shares. Construction refuses a context the kernels
 * cannot run with the `ARGUMENT` code, as `checkContext` states, and a module that does not link to
 * the memory with the same code. Each call refuses a command the memory cannot hold, and a share
 * outside the command's range, with the `ARGUMENT` code. Both executors bind one kernel per start.
 * A kernel over a vision encoder's `VisionContext` runs `quantize`, `multiply`, and the attention
 * pass of a `VisionAttendCommand` over the regions `computeVisionLayout` places, and refuses a
 * decoder's `attend`, `gate`, `convolve`, and `recur` with the `ARGUMENT` code, as
 * `checkVisionCommand` states; a decoder context refuses a vision attention pass with that code, and
 * its multiplies keep their bits.
 *
 * @example
 * ```ts
 * const kernel = new Kernel({ memory, module, strict: true, architecture, limit: 128 })
 * kernel.quantize(command)
 * kernel.multiply(command, 0, 768)
 * ```
 */
export class Kernel implements KernelInterface {
	readonly #context: ExecutorContext | VisionContext
	readonly #instance: WebAssembly.Instance | undefined

	/**
	 * Creates a kernel over a context.
	 *
	 * @param context - The memory, the optional compiled module, the mode, and the shape: a decoder's
	 * or a vision encoder's
	 */
	constructor(context: ExecutorContext | VisionContext) {
		checkContext(context)
		this.#context = context
		this.#instance = context.module === undefined ? undefined : this.#instantiate(context.module)
	}

	/** Holds the context the kernel runs over. */
	get context(): ExecutorContext | VisionContext {
		return this.#context
	}

	/**
	 * Quantizes a multiply's or an expert pass's input rows into the memory's quantized region, as
	 * `ACTIVATION_FORMATS` pairs the command's format, and does nothing for `F32` activations.
	 *
	 * @param command - The multiply or expert command whose input rows to quantize
	 */
	quantize(command: MultiplyCommand | ExpertCommand): void {
		if ('gate' in command) {
			const context = this.#context
			checkVisionCommand(context, 'experts')
			const gateActivation = ACTIVATION_FORMATS[command.gate.format]
			const upActivation = ACTIVATION_FORMATS[command.up.format]
			if (gateActivation === 'F32' && upActivation === 'F32') return
			const layout = computeMemoryLayout(context.architecture, context.limit, context.offset)
			const inputBytes = 4 * (layout.activations + command.input)
			if (gateActivation !== 'F32') {
				this.#quantizeSlice(
					command.gate.format,
					inputBytes,
					layout.quantized,
					command.dimension,
					command.count,
				)
			}
			if (upActivation !== 'F32' && upActivation !== gateActivation) {
				const gateSpan =
					gateActivation === 'F32'
						? 0
						: computeActivationBytes(command.gate.format, command.dimension)
				const upOffset =
					gateActivation === 'F32'
						? layout.quantized
						: layout.quantized + alignOffset(command.count * gateSpan, 4 * MEMORY_ALIGNMENT)
				this.#quantizeSlice(
					command.up.format,
					inputBytes,
					upOffset,
					command.dimension,
					command.count,
				)
			}
			return
		}
		if (ACTIVATION_FORMATS[command.format] === 'F32') return
		const [input, output, columns, count] = buildQuantizeArguments(this.#context, command)
		this.#quantizeSlice(command.format, input, output, columns, count)
	}

	/**
	 * Runs a matrix multiply over weight rows `[start, end)`.
	 *
	 * @param command - The multiply to run
	 * @param start - The share's first weight row
	 * @param end - The weight row after the share's last
	 */
	multiply(command: MultiplyCommand, start: number, end: number): void {
		const values = buildMultiplyArguments(this.#context, command)
		checkShare(start, end, command.rows)
		const { memory } = this.#context
		if (this.#instance !== undefined) {
			readExport(this.#instance, renderMultiplyExport(command.format))(...values, start, end)
			return
		}
		switch (command.format) {
			case 'BF16':
				multiplyBF16Rows(memory, ...values, start, end)
				return
			case 'Q5_0':
				multiplyBlockRows(memory, computeQ5_0Dot, 'Q5_0', ...values, start, end)
				return
			case 'Q8_0':
				multiplyBlockRows(memory, computeQ8_0Dot, 'Q8_0', ...values, start, end)
				return
			case 'Q4_K':
				multiplyBlockRows(memory, computeQ4_KDot, 'Q4_K', ...values, start, end)
				return
			case 'Q6_K':
				multiplyBlockRows(memory, computeQ6_KDot, 'Q6_K', ...values, start, end)
				return
			default:
				multiplyRows(memory, ...values, start, end)
		}
	}

	/**
	 * Runs a decoder's or a vision encoder's attention pass over items `[start, end)`, where an item
	 * is a token or a patch times its heads plus a head.
	 *
	 * @remarks
	 * A decoder's pass is causal, over its context's query heads; a vision encoder's runs each patch of
	 * the share against every patch, unmasked, over the projector's heads, in the runs
	 * `computeVisionRuns` splits the share into: through the module's `attendTile` export one run at
	 * a time, in tiles of up to `ATTEND_TILE` patches, or through `attendRows` one patch at a time
	 * where the context carries no module.
	 *
	 * @param command - The attention pass to run
	 * @param start - The share's first item
	 * @param end - The item after the share's last
	 */
	attend(command: AttendCommand | VisionAttendCommand, start: number, end: number): void {
		const context = this.#context
		if ('patches' in command) {
			const [, , , , , heads] = buildVisionAttendArguments(context, command, 0)
			checkShare(start, end, command.patches * heads)
			for (const [patch, count, first, last] of computeVisionRuns(heads, start, end)) {
				this.#run(command, patch, count, first, last)
			}
			return
		}
		checkVisionCommand(context, 'attend')
		const values = buildAttendArguments(context, command)
		checkShare(start, end, command.count * context.architecture.queries)
		this.#attend(values, start, end)
	}

	/**
	 * Runs a SwiGLU gate over items `[start, end)`, where an item is a row times the gate's width
	 * plus a lane.
	 *
	 * @param command - The gate to run
	 * @param start - The share's first item
	 * @param end - The item after the share's last
	 */
	gate(command: GateCommand, start: number, end: number): void {
		const context = this.#context
		checkVisionCommand(context, 'gate')
		const values = buildGateArguments(context, command)
		checkShare(start, end, command.count * command.width)
		if (this.#instance === undefined) {
			gateRows(context.memory, context.strict, ...values, start, end)
		} else readExport(this.#instance, 'gate')(...values, start, end)
	}

	/**
	 * Runs a delta block's causal convolution over channels `[start, end)`.
	 *
	 * @param command - The convolution to run
	 * @param start - The share's first channel
	 * @param end - The channel after the share's last
	 */
	convolve(command: ConvolveCommand, start: number, end: number): void {
		const context = this.#context
		checkVisionCommand(context, 'convolve')
		const values = buildConvolveArguments(context, command)
		checkShare(start, end, values[4])
		if (this.#instance === undefined) {
			convolveRows(context.memory, context.strict, ...values, start, end)
		} else readExport(this.#instance, 'convolve')(...values, start, end)
	}

	/**
	 * Runs the gated delta rule over value heads `[start, end)`.
	 *
	 * @param command - The pass to run
	 * @param start - The share's first value head
	 * @param end - The value head after the share's last
	 */
	recur(command: RecurCommand, start: number, end: number): void {
		const context = this.#context
		checkVisionCommand(context, 'recur')
		const values = buildRecurArguments(context, command)
		checkShare(start, end, values[5])
		if (this.#instance === undefined) recurRows(context.memory, ...values, start, end)
		else readExport(this.#instance, 'recur')(...values, start, end)
	}

	/**
	 * Runs a transposed matrix multiply `dX += dY * W` over columns `[start, end)`.
	 *
	 * @param command - The transposed multiply to run
	 * @param start - The share's first column
	 * @param end - The column after the share's last
	 */
	multiplyTranspose(command: MultiplyCommand, start: number, end: number): void {
		const values = buildMultiplyTransposeArguments(this.#context, command)
		checkShare(start, end, command.columns)
		if (this.#instance !== undefined) {
			readExport(this.#instance, renderMultiplyTransposeExport(command.format))(
				...values,
				start,
				end,
			)
			return
		}
		multiplyTransposeRows(this.#context.memory, command.format, ...values, start, end)
	}

	/**
	 * Runs RMS normalization over rows `[start, end)`.
	 *
	 * @param command - The normalization command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	normalize(command: NormalizeCommand, start: number, end: number): void {
		const values = buildNormalizeArguments(this.#context, command)
		checkShare(start, end, command.rows)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'normalize')(...values, start, end)
			return
		}
		const view = new Float32Array(this.#context.memory.buffer)
		const gainEl = command.gain / 4
		const stride = command.stride ?? command.width
		const spacing = command.spacing ?? command.width
		for (let row = start; row < end; row += 1) {
			const src = command.source + row * stride
			const dst = command.target + row * spacing
			const scale = computeRowScale(view, src, command.width, command.epsilon)
			for (let lane = 0; lane < command.width; lane += 1) {
				view[dst + lane] = (view[gainEl + lane] ?? 0) * (view[src + lane] ?? 0) * scale
			}
		}
	}

	/**
	 * Runs in-place rotary turns over work items `[start, end)` (`token * heads + head`).
	 *
	 * @param command - The rotation command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	rotate(command: RotateCommand, start: number, end: number): void {
		const values = buildRotateArguments(this.#context, command)
		checkShare(start, end, command.count * command.heads)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'rotate')(...values, start, end)
			return
		}
		rotateRows(this.#context.memory, ...values, start, end)
	}

	/**
	 * Scales contiguous heads to unit L2 norm in place over items `[start, end)` (`token * rows + head`).
	 *
	 * @param command - The unit normalization command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	unit(command: UnitCommand, start: number, end: number): void {
		const values = buildUnitArguments(this.#context, command)
		checkShare(start, end, command.count * command.rows)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'unit')(...values, start, end)
			return
		}
		const view = new Float32Array(this.#context.memory.buffer)
		for (let item = start; item < end; item += 1) {
			const token = Math.floor(item / command.rows)
			const h = item - token * command.rows
			writeUnitRows(
				view,
				command.base + token * command.stride + h * command.width,
				1,
				command.width,
				command.epsilon,
			)
		}
	}

	/**
	 * Applies sigmoid to delta-block betas and decay to alphas over items `[start, end)` (`token * values + head`).
	 *
	 * @param command - The decay command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	decay(command: DecayCommand, start: number, end: number): void {
		const values = buildDecayArguments(this.#context, command)
		checkShare(start, end, command.count * command.values)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'decay')(...values, start, end)
			return
		}
		decayRows(this.#context.memory, this.#context.strict, ...values, start, end)
	}

	/**
	 * Adds a source float slice into a target float slice in place over `[start, end)`.
	 *
	 * @param command - The addition command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	add(command: AddCommand, start: number, end: number): void {
		const values = buildAddArguments(this.#context, command)
		checkShare(start, end, command.length)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'add')(...values, start, end)
			return
		}
		addRows(this.#context.memory, ...values, start, end)
	}

	/**
	 * Replaces each `gate` element with its sigmoid and scales `target` by it over `[start, end)`.
	 *
	 * @param command - The modulation command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	modulate(command: ModulateCommand, start: number, end: number): void {
		const values = buildModulateArguments(this.#context, command)
		checkShare(start, end, command.length)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'modulate')(...values, start, end)
			return
		}
		modulateRows(this.#context.memory, this.#context.strict, ...values, start, end)
	}

	/**
	 * Applies the table GELU in place over elements `[start, end)` of a vision encoder's slice.
	 *
	 * @param command - The activation command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	activate(command: ActivateCommand, start: number, end: number): void {
		const values = buildActivateArguments(this.#context, command)
		checkShare(start, end, command.length)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'activate')(...values, start, end)
			return
		}
		const [target, table] = values
		const { buffer } = this.#context.memory
		const view = new Float32Array(buffer)
		const bits = new Uint32Array(buffer)
		const entries = new Float32Array(buffer, table, 0x1_0000)
		for (let element = target / 4 + start; element < target / 4 + end; element += 1) {
			view[element] = computeTableGELU(entries, view[element] ?? 0, bits[element] ?? 0)
		}
	}

	/**
	 * Adds a bias vector in place to rows `[start, end)`.
	 *
	 * @param command - The bias command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	bias(command: BiasCommand, start: number, end: number): void {
		const values = buildBiasArguments(this.#context, command)
		checkShare(start, end, command.count)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'bias')(...values, start, end)
			return
		}
		biasRows(this.#context.memory, ...values, start, end)
	}

	/**
	 * Runs layer normalization with gain and bias over rows `[start, end)`.
	 *
	 * @param command - The layer normalization command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	center(command: CenterCommand, start: number, end: number): void {
		const values = buildCenterArguments(this.#context, command)
		checkShare(start, end, command.rows)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'center')(...values, start, end)
			return
		}
		writeLayerNormRows(
			new Float32Array(this.#context.memory.buffer),
			command.gain / 4,
			command.bias / 4,
			command.source + start * command.width,
			command.target + start * command.width,
			end - start,
			command.width,
			command.epsilon,
		)
	}

	/**
	 * Copies rows `[start, end)` of kernel memory, keeping every bit pattern.
	 *
	 * @param command - The row copy command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	copy(command: CopyCommand, start: number, end: number): void {
		const values = buildCopyArguments(this.#context, command)
		checkShare(start, end, command.count)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'copy')(...values, start, end)
			return
		}
		copyRows(this.#context.memory, ...values, start, end)
	}

	/**
	 * Runs a single-wakeup mixture-of-experts pass over `(token, slot)` work indices `[start, end)`.
	 *
	 * @param command - The expert pass to run
	 * @param start - First work index
	 * @param end - One past the last work index
	 */
	experts(command: ExpertCommand, start: number, end: number): void {
		const context = this.#context
		checkVisionCommand(context, 'experts')
		const [descriptor] = buildExpertArguments(context, command)
		checkShare(start, end, command.count * command.active)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'experts')(descriptor, start, end)
			return
		}
		forwardExperts(context.memory, context.strict, descriptor, start, end)
	}

	/**
	 * Scatters and accumulates routed mixture-of-experts outputs into the destination tensor over
	 * tokens `[start, end)`.
	 *
	 * @param command - The expert pass carrying `weights` and `target` offsets
	 * @param start - First token index
	 * @param end - One past the last token index
	 */
	scatterExperts(command: ExpertCommand, start: number, end: number): void {
		const context = this.#context
		checkVisionCommand(context, 'experts')
		if (command.weights === undefined || command.target === undefined) {
			throw new InferError('An expert scatter command requires weights and target offsets.', {
				code: 'ARGUMENT',
				context: { weights: command.weights, target: command.target },
			})
		}
		buildExpertArguments(context, command)
		checkShare(start, end, command.count)
		const layout = computeMemoryLayout(context.architecture, context.limit, context.offset)
		const outputBytes = 4 * (layout.activations + command.output)
		const weightsBytes = 4 * (layout.activations + command.weights)
		const targetBytes = 4 * (layout.activations + command.target)
		if (this.#instance !== undefined) {
			readExport(this.#instance, 'scatterExperts')(
				outputBytes,
				weightsBytes,
				targetBytes,
				command.dimension,
				command.active,
				start,
				end,
			)
			return
		}
		scatterExpertRows(
			context.memory,
			context.strict,
			outputBytes,
			weightsBytes,
			targetBytes,
			command.dimension,
			command.active,
			start,
			end,
		)
	}

	// Quantizes `count` input rows of `columns` floats from `inputBytes` to `outputBytes`.
	#quantizeSlice(
		format: WeightFormat,
		inputBytes: number,
		outputBytes: number,
		columns: number,
		count: number,
	): void {
		const activation = ACTIVATION_FORMATS[format]
		if (activation === 'F32') return
		if (this.#instance !== undefined) {
			readExport(this.#instance, `quantize${activation}`)(inputBytes, outputBytes, columns, count)
			return
		}
		quantizeInputRows(this.#context.memory, format, inputBytes / 4, outputBytes, count, columns)
	}

	// Runs one share of the `attend` kernel, the module's export or its reference, over built
	// arguments.
	#attend(values: ReturnType<typeof buildAttendArguments>, start: number, end: number): void {
		const { memory, strict } = this.#context
		if (this.#instance === undefined) attendRows(memory, strict, ...values, start, end)
		else readExport(this.#instance, 'attend')(...values, start, end)
	}

	// Runs one vision run over a share of each patch's heads: the module's `attendTile` export over
	// the run's tiles, or the reference over each of its patches.
	#run(
		command: VisionAttendCommand,
		patch: number,
		count: number,
		start: number,
		end: number,
	): void {
		const context = this.#context
		if (this.#instance !== undefined) {
			const values = buildVisionTileArguments(context, command, patch, count)
			// A run's items are its tiles times the heads; a run of whole patches covers every head.
			const later = (Math.ceil(count / ATTEND_TILE) - 1) * values[5]
			readExport(this.#instance, 'attendTile')(...values, start, end + later)
			return
		}
		for (const member of Array.from({ length: count }, (_, offset) => patch + offset)) {
			const values = buildVisionAttendArguments(context, command, member)
			attendRows(context.memory, context.strict, ...values, start, end)
		}
	}

	#instantiate(module: WebAssembly.Module): WebAssembly.Instance {
		try {
			return new WebAssembly.Instance(module, {
				env: { memory: this.#context.memory, exp: Math.exp },
			})
		} catch (error) {
			throw new InferError(
				'The kernel module does not link to the memory: a shared module needs a shared memory, and an unshared module an unshared one.',
				{ code: 'ARGUMENT', cause: error },
			)
		}
	}
}
