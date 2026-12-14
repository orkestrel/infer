import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterOptions,
	BackwardInterface,
	OptimizerStep,
	ParameterReading,
	ParameterState,
	SectionOptions,
	StepReading,
	TokenSpan,
	TrainPlan,
} from '@src/core'
import type { Worker } from 'node:worker_threads'
import type {
	BackwardCall,
	BackwardCommand,
	BackwardInputMap,
	ThreadBackwardOptions,
} from '../types.js'
import {
	arrayOf,
	instanceOf,
	isFiniteNumber,
	isNumber,
	isObject,
	isUndefined,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
	unionOf,
} from '@orkestrel/contract'
import {
	checkDestroyed,
	checkSignal,
	createThreadDeadline,
	isAdapterOptions,
	isParameterReading,
	isParameterState,
	isSectionOptions,
	isStepReading,
	InferError,
	resolveThreadTimeout,
} from '@src/core'
import { once } from 'node:events'
import { isBackwardReply } from '../validators.js'

/**
 * Runs a full `BackwardInterface` training engine on a dedicated Node worker thread over shared
 * WebAssembly memory, matching `KernelBackward` bit-for-bit without blocking the calling thread.
 *
 * @remarks
 * Mirrors `ThreadForward`: `createThreadBackward` spawns the worker and resolves once it reports
 * ready. Each method validates destroy, failure, and abort states, posts one request to the worker,
 * propagates `AbortSignal` cancellations through the shared stop slot and an `abort` control
 * message, validates every worker reply through `isBackwardReply`, and rejects with `THREAD` if the
 * worker raises, exits, or breaks the protocol.
 *
 * @example
 * ```ts
 * const backward = await createThreadBackward({ context, weights, host: { size: 4 } })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * await backward.destroy()
 * ```
 */
export class ThreadBackward implements BackwardInterface {
	readonly #worker: Worker
	readonly #stop: Int32Array<SharedArrayBuffer>
	readonly #timeout: number
	readonly #calls = new Map<number, BackwardCall>()
	#count = 0
	#failure: InferError | undefined
	#destroyed = false

	/**
	 * Creates the calling thread's side of a started backward worker.
	 *
	 * @param worker - The started backward worker, which this instance owns
	 * @param options - The shared stop slot and destroy timeout bound
	 */
	constructor(worker: Worker, options: ThreadBackwardOptions) {
		const resolved = resolveOptions(
			options,
			{
				stop: requiredOption(instanceOf(SharedArrayBuffer)),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<ThreadBackwardOptions>,
			{
				door: 'ThreadBackward',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'ThreadBackward')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				compute: (candidate) => ({
					timeout: resolveThreadTimeout(candidate.timeout),
				}),
			},
		)
		this.#worker = worker
		this.#stop = new Int32Array(resolved.stop)
		this.#timeout = resolved.timeout
		worker.on('message', (message: unknown) => this.#receive(message))
		worker.on('error', (error: Error) =>
			this.#fail(
				new InferError(`The backward worker raised ${error.name}: ${error.message}`, {
					code: 'THREAD',
					context: { name: error.name, message: error.message },
					cause: error,
				}),
			),
		)
		worker.on('exit', (code: number) =>
			this.#fail(
				new InferError(`The backward worker exited with code ${code}.`, {
					code: 'THREAD',
					context: { exit: code },
				}),
			),
		)
	}

	/**
	 * Initializes trainable parameter slabs and AdamW moments on the backward worker.
	 *
	 * @param plan - The training plan to configure
	 */
	async configure(plan: TrainPlan): Promise<void> {
		await this.#send('configure', { plan }, undefined, isUndefined)
	}

	/** Clears all accumulated gradient buffers to zero on the backward worker. */
	async zero(): Promise<void> {
		await this.#send('zero', {}, undefined, isUndefined)
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes for one example on the worker.
	 *
	 * @param example - The token span and prompt boundary
	 * @param signal - Cancels the pass; it then rejects with the `ABORT` code
	 * @returns The example's cross-entropy loss and scored token count
	 */
	async accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading> {
		return this.#send('accumulate', { example: this.#cloneSpan(example) }, signal, isStepReading)
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes over a batch of examples on the
	 * worker, adding every example's gradients into the active accumulators in input order.
	 *
	 * @param examples - The ordered token spans and prompt boundaries
	 * @param signal - Cancels the batch; it then rejects with the `ABORT` code
	 * @returns Ordered cross-entropy loss and scored token count per example
	 */
	async batch(
		examples: readonly TokenSpan[],
		signal?: AbortSignal,
	): Promise<readonly StepReading[]> {
		return this.#send(
			'batch',
			{ examples: examples.map((example) => this.#cloneSpan(example)) },
			signal,
			arrayOf(isStepReading),
		)
	}

	/**
	 * Clips accumulated gradients and applies one decoupled AdamW step on the worker.
	 *
	 * @param update - The optimizer hyperparameters and gradient clipping bound
	 * @param signal - Cancels the step; it then rejects with the `ABORT` code
	 * @returns The pre-clip global L2 gradient norm
	 */
	async step(update: OptimizerStep, signal?: AbortSignal): Promise<number> {
		return this.#send('step', { update }, signal, isFiniteNumber)
	}

	/**
	 * Measures every active trainable tensor's gradient, peak, weight, and projected AdamW update
	 * norms on the backward worker without mutating parameters, gradients, or moments.
	 *
	 * @param update - The optimizer hyperparameters the following `step` call will apply
	 * @param signal - Cancels the measurement; it then rejects with the `ABORT` code
	 * @returns Ordered diagnostic readings for each active trainable tensor
	 */
	async measure(update: OptimizerStep, signal?: AbortSignal): Promise<readonly ParameterReading[]> {
		return this.#send('measure', { update }, signal, arrayOf(isParameterReading))
	}

	/**
	 * Materializes all trainable parameter and AdamW moment triples from the worker.
	 *
	 * @param signal - Cancels the snapshot; it then rejects with the `ABORT` code
	 * @returns Ordered `F32` parameter and moment triples
	 */
	async snapshot(signal?: AbortSignal): Promise<readonly ParameterState[]> {
		return this.#send('snapshot', {}, signal, arrayOf(isParameterState))
	}

	/**
	 * Restores trainable parameter values and AdamW moments on the worker.
	 *
	 * @param states - Ordered `F32` parameter and moment triples previously returned by `snapshot`
	 * @param signal - Cancels the restore; it then rejects with the `ABORT` code
	 */
	async restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void> {
		await this.#send('restore', { states }, signal, isUndefined)
	}

	/**
	 * Materializes the trained parameters from the worker as immutable `AdapterOptions` or
	 * `SectionOptions`.
	 *
	 * @param signal - Cancels the export; it then rejects with the `ABORT` code
	 * @returns Immutable adapter or section patch options
	 */
	async export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions> {
		return this.#send('export', {}, signal, unionOf(isAdapterOptions, isSectionOptions))
	}

	/**
	 * Stops any in-flight backward work, destroys the worker's executor, and terminates the worker;
	 * a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		const live = this.#failure === undefined
		this.#destroyed = true
		const deadline = createThreadDeadline(this.#timeout, undefined)
		const scope = new AbortController()
		deadline.start()
		try {
			if (live) {
				const [, call] = this.#post('destroy', {})
				await Promise.race([
					call.reply.promise,
					once(deadline.signal, 'abort', { signal: scope.signal }),
				]).catch(() => undefined)
			}
		} finally {
			deadline.clear()
			scope.abort()
			await this.#worker.terminate()
			const failure = new InferError('The thread backward has been destroyed.', {
				code: 'DESTROYED',
			})
			for (const call of this.#calls.values()) call.reply.reject(failure)
			this.#calls.clear()
		}
	}

	// Slices subarray views so structured clone never copies a larger shared backing buffer.
	#cloneSpan(example: TokenSpan): TokenSpan {
		if (!isObject(example)) return example
		const tokens =
			example.tokens instanceof Uint32Array &&
			example.tokens.byteLength !== example.tokens.buffer.byteLength
				? example.tokens.slice()
				: example.tokens
		const weights =
			example.weights instanceof Float32Array &&
			example.weights.byteLength !== example.weights.buffer.byteLength
				? example.weights.slice()
				: example.weights
		if (tokens === example.tokens && weights === example.weights) return example
		return {
			...example,
			tokens,
			...(weights === undefined ? {} : { weights }),
		}
	}

	// Posts one command to the worker, wires AbortSignal propagation, and validates the reply.
	async #send<C extends BackwardCommand, T>(
		command: C,
		input: BackwardInputMap[C],
		signal: AbortSignal | undefined,
		guard: (value: unknown) => value is T,
	): Promise<T> {
		checkDestroyed(this.#destroyed, 'The thread backward')
		if (this.#failure !== undefined) throw this.#failure
		checkSignal(signal, `The backward ${command}`)
		const [id, call] = this.#post(command, input)
		const scope = new AbortController()
		signal?.addEventListener(
			'abort',
			() => {
				Atomics.store(this.#stop, 0, id)
				try {
					const abortId = this.#count + 1
					this.#count = abortId
					this.#worker.postMessage({ id: abortId, command: 'abort', input: { target: id } })
				} catch {
					// Worker may already be terminating.
				}
			},
			{ once: true, signal: scope.signal },
		)
		try {
			const reply = await call.reply.promise
			if (signal?.aborted === true) {
				throw new InferError(`The backward ${command} was aborted by its signal.`, {
					code: 'ABORT',
					cause: signal.reason,
				})
			}
			if (reply.outcome === 'fault') {
				const { code, message, context } = reply.fault
				throw new InferError(message, { code, ...(context === undefined ? {} : { context }) })
			}
			if (guard(reply.value)) return reply.value
			const failure = new InferError(
				`The backward worker answered a ${command} with a value of another shape.`,
				{ code: 'THREAD', context: { command } },
			)
			this.#fail(failure)
			throw failure
		} finally {
			scope.abort()
		}
	}

	// Registers a request under the next id and posts it to the worker.
	#post<C extends BackwardCommand>(
		command: C,
		input: BackwardInputMap[C],
	): readonly [id: number, call: BackwardCall] {
		const id = this.#count + 1
		this.#count = id
		const call: BackwardCall = { reply: Promise.withResolvers() }
		this.#calls.set(id, call)
		try {
			this.#worker.postMessage({ id, command, input })
		} catch (cause) {
			this.#calls.delete(id)
			throw new InferError(`The ${command} command cannot cross to the backward worker.`, {
				code: 'ARGUMENT',
				context: { command },
				cause,
			})
		}
		return [id, call]
	}

	// Reads one message from the worker and settles its matching in-flight request.
	#receive(message: unknown): void {
		if (!isBackwardReply(message)) {
			this.#fail(
				new InferError('The backward worker posted a message outside its protocol.', {
					code: 'THREAD',
				}),
			)
			return
		}
		const call = this.#calls.get(message.id)
		if (call === undefined) return
		this.#calls.delete(message.id)
		call.reply.resolve(message)
	}

	// Latches a worker failure and rejects every in-flight request.
	#fail(error: InferError): void {
		if (!this.#destroyed && this.#failure === undefined) this.#failure = error
		const failure = this.#destroyed
			? new InferError('The thread backward has been destroyed.', { code: 'DESTROYED' })
			: error
		for (const [id, call] of this.#calls) {
			this.#calls.delete(id)
			call.reply.reject(failure)
		}
	}
}
