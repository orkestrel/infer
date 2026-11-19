import type { AttendCommand, ExecutorContext, GateCommand, MultiplyCommand } from '../types.js'
import { LearnError } from '../errors.js'
import {
	attendRows,
	buildAttendArguments,
	buildGateArguments,
	buildMultiplyArguments,
	checkContext,
	checkShare,
	gateRows,
	multiplyRows,
	readExport,
} from '../helpers.js'

/**
 * Runs the forward's kernels over one context's memory on the calling thread, one share at a time.
 *
 * @remarks
 * The kernel instantiates the context's module over its memory when the context carries one, and
 * otherwise runs the TypeScript reference kernels, `multiplyRows`, `attendRows`, and `gateRows`.
 * Construction refuses a context the kernels cannot run with the `ARGUMENT` code, as `checkContext`
 * states, and a module that does not link to the memory with the same code. Each call refuses a command the
 * memory cannot hold, and a share outside the command's range, with the `ARGUMENT` code. Both
 * executors bind one kernel per start.
 *
 * @example
 * ```ts
 * const kernel = new Kernel({ memory, module, strict: true, architecture, limit: 128 })
 * kernel.multiply({ weight: 0, rows: 1536, columns: 576, input: 0, output: 9216, count: 16 }, 0, 768)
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
	 * Runs a matrix multiply over weight rows `[start, end)`.
	 *
	 * @param command - The multiply to run
	 * @param start - The share's first weight row
	 * @param end - The weight row after the share's last
	 */
	multiply(command: MultiplyCommand, start: number, end: number): void {
		const values = buildMultiplyArguments(this.#context, command)
		checkShare(start, end, command.rows)
		if (this.#instance === undefined) multiplyRows(this.#context.memory, ...values, start, end)
		else readExport(this.#instance, 'multiply')(...values, start, end)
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
