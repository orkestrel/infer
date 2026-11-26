import type {
	AttendCommand,
	ConvolveCommand,
	ExecutorContext,
	GateCommand,
	MultiplyCommand,
	RecurCommand,
} from '../types.js'
import { ACTIVATION_FORMATS } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	attendRows,
	buildAttendArguments,
	buildConvolveArguments,
	buildGateArguments,
	buildMultiplyArguments,
	buildQuantizeArguments,
	buildRecurArguments,
	checkContext,
	checkShare,
	computeActivationBytes,
	computeQ4_KDot,
	computeQ5_0Dot,
	computeQ6_KDot,
	computeQ8_0Dot,
	convolveRows,
	gateRows,
	multiplyBlockRows,
	multiplyRows,
	quantizeQ8_0Row,
	quantizeQ8_KRow,
	readExport,
	recurRows,
	renderMultiplyExport,
} from '../helpers.js'

/**
 * Runs the forward's kernels over one context's memory on the calling thread, one share at a time.
 *
 * @remarks
 * The kernel instantiates the context's module over its memory when the context carries one, and
 * otherwise runs the TypeScript reference kernels: `multiplyRows` for `F32` weights,
 * `multiplyBlockRows` over each block format's reference for the others, `quantizeQ8_0Row` and
 * `quantizeQ8_KRow`, `attendRows`, and `gateRows`. The block references write the bits the module
 * writes. A delta block's convolution and delta rule run their TypeScript references,
 * `convolveRows` and `recurRows`, whether or not the context carries a module. A multiply whose `ACTIVATION_FORMATS` format quantizes reads the rows `quantize` wrote, so
 * call `quantize` with the command before its shares. Construction refuses a context the kernels
 * cannot run with the `ARGUMENT` code, as `checkContext` states, and a module that does not link to
 * the memory with the same code. Each call refuses a command the memory cannot hold, and a share
 * outside the command's range, with the `ARGUMENT` code. Both executors bind one kernel per start.
 *
 * @example
 * ```ts
 * const kernel = new Kernel({ memory, module, strict: true, architecture, limit: 128 })
 * kernel.quantize(command)
 * kernel.multiply(command, 0, 768)
 * ```
 */
export class Kernel {
	readonly #context: ExecutorContext
	readonly #instance: WebAssembly.Instance | undefined

	/**
	 * Creates a kernel over a context.
	 *
	 * @param context - The memory, the optional compiled module, the mode, and the shape
	 */
	constructor(context: ExecutorContext) {
		checkContext(context)
		this.#context = context
		this.#instance = context.module === undefined ? undefined : this.#instantiate(context.module)
	}

	/** Holds the context the kernel runs over. */
	get context(): ExecutorContext {
		return this.#context
	}

	/**
	 * Quantizes a multiply's input rows into the memory's quantized region, as
	 * `ACTIVATION_FORMATS` pairs the command's format, and does nothing for `F32` activations.
	 *
	 * @param command - The multiply whose input rows to quantize
	 */
	quantize(command: MultiplyCommand): void {
		const activation = ACTIVATION_FORMATS[command.format]
		if (activation === 'F32') return
		const [input, output, columns, count] = buildQuantizeArguments(this.#context, command)
		if (this.#instance !== undefined) {
			readExport(this.#instance, `quantize${activation}`)(input, output, columns, count)
			return
		}
		const values = new Float32Array(this.#context.memory.buffer)
		const bytes = new Uint8Array(this.#context.memory.buffer)
		const span = computeActivationBytes(command.format, columns)
		for (let token = 0; token < count; token += 1) {
			const offset = input / 4 + token * columns
			bytes.set(
				activation === 'Q8_0'
					? quantizeQ8_0Row(values, offset, columns)
					: quantizeQ8_KRow(values, offset, columns),
				output + token * span,
			)
		}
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
	 * Runs a causal attention pass over items `[start, end)`, where an item is a token times the
	 * query heads plus a query head.
	 *
	 * @param command - The attention pass to run
	 * @param start - The share's first item
	 * @param end - The item after the share's last
	 */
	attend(command: AttendCommand, start: number, end: number): void {
		const values = buildAttendArguments(this.#context, command)
		checkShare(start, end, command.count * this.#context.architecture.queries)
		if (this.#instance === undefined) {
			attendRows(this.#context.memory, this.#context.strict, ...values, start, end)
		} else readExport(this.#instance, 'attend')(...values, start, end)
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
		const values = buildGateArguments(this.#context, command)
		checkShare(start, end, command.count * command.width)
		if (this.#instance === undefined) {
			gateRows(this.#context.memory, this.#context.strict, ...values, start, end)
		} else readExport(this.#instance, 'gate')(...values, start, end)
	}

	/**
	 * Runs a delta block's causal convolution over channels `[start, end)`, through `convolveRows`.
	 *
	 * @param command - The convolution to run
	 * @param start - The share's first channel
	 * @param end - The channel after the share's last
	 */
	convolve(command: ConvolveCommand, start: number, end: number): void {
		const values = buildConvolveArguments(this.#context, command)
		checkShare(start, end, values[4])
		// TODO: [Qwen3.5 kernels] Run the module's convolve export once it carries one.
		convolveRows(this.#context.memory, this.#context.strict, ...values, start, end)
	}

	/**
	 * Runs the gated delta rule over value heads `[start, end)`, through `recurRows`.
	 *
	 * @param command - The pass to run
	 * @param start - The share's first value head
	 * @param end - The value head after the share's last
	 */
	recur(command: RecurCommand, start: number, end: number): void {
		const values = buildRecurArguments(this.#context, command)
		checkShare(start, end, values[5])
		// TODO: [Qwen3.5 kernels] Run the module's recur export once it carries one.
		recurRows(this.#context.memory, ...values, start, end)
	}

	#instantiate(module: WebAssembly.Module): WebAssembly.Instance {
		try {
			return new WebAssembly.Instance(module, {
				env: { memory: this.#context.memory, exp: Math.exp },
			})
		} catch (error) {
			throw new LearnError(
				'The kernel module does not link to the memory: a shared module needs a shared memory, and an unshared module an unshared one.',
				{ code: 'ARGUMENT', cause: error },
			)
		}
	}
}
