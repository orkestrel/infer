import type { ExecutorContext, ForwardFault, ThreadHostOptions } from '@src/core'
import type {
	BackwardRequest,
	BackwardValue,
	BackwardWorkerInterface,
	WorkerBackward,
} from '../types.js'
import type { MessagePort } from 'node:worker_threads'
import { isRecord } from '@orkestrel/contract'
import {
	isInferError,
	isPositiveInteger,
	KernelBackward,
	InferError,
	ThreadExecutor,
} from '@src/core'
import { collectBackwardBuffers } from '../helpers.js'
import { NodeThreadHost } from '../hosts/NodeThreadHost.js'
import { isBackwardRequest, isBackwardSetup } from '../validators.js'

/**
 * Serves a thread backward's requests inside its Node worker thread over shared WebAssembly
 * memory, running a `KernelBackward` and a `ThreadExecutor` of its own.
 *
 * @remarks
 * Mirrors the core forward worker: the first message on the parent port must be a `BackwardSetup`, after
 * which the worker posts `{ ready: true }` or `{ error }` and serves `BackwardRequest` messages,
 * transferring returned typed-array buffers without copying and propagating `AbortSignal`
 * cancellations through both the shared stop slot and `abort` control messages.
 *
 * @example
 * ```ts
 * import { parentPort } from 'node:worker_threads'
 *
 * if (parentPort !== null) new BackwardWorker(parentPort)
 * ```
 */
export class BackwardWorker implements BackwardWorkerInterface {
	readonly #port: MessagePort
	readonly #listener: (message: unknown) => void
	readonly #controllers = new Map<number, AbortController>()
	#started: Promise<WorkerBackward | undefined> | undefined
	#closing: Promise<void> | undefined
	#destroyed = false

	/**
	 * Creates the worker side of the backward seam, listening on a message port for setup and
	 * requests.
	 *
	 * @param port - The worker's parent port
	 */
	constructor(port: MessagePort) {
		this.#port = port
		this.#listener = this.#receive.bind(this)
		port.on('message', this.#listener)
	}

	/**
	 * Stops any in-flight backward work, destroys the backward engine and its executor, stops
	 * listening, and closes the port; a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#closing !== undefined) return this.#closing
		this.#destroyed = true
		this.#port.off('message', this.#listener)
		const failure = new InferError('The backward worker has been destroyed.', { code: 'DESTROYED' })
		for (const active of this.#controllers.values()) active.abort(failure)
		const closing = this.#close()
		this.#closing = closing
		return closing
	}

	// Takes the first message as setup and every later one as a request.
	#receive(message: unknown): void {
		const started = this.#started
		if (started === undefined) {
			this.#started = this.#start(message)
			return
		}
		if (isBackwardRequest(message) && message.command === 'abort') {
			const controller = this.#controllers.get(message.input.target)
			controller?.abort()
			this.#port.postMessage({ id: message.id, outcome: 'value' })
			return
		}
		started
			.then((worker) => this.#serve(message, worker))
			.catch((error: unknown) => this.#refuse(message, error))
	}

	// Starts the executor and KernelBackward over the setup's shared memory context.
	async #start(message: unknown): Promise<WorkerBackward | undefined> {
		if (!isBackwardSetup(message)) {
			this.#port.postMessage({
				error:
					'The backward worker received no setup: its first message must hold a shared-memory context, a weight layout, host options, and a shared stop slot.',
			})
			return undefined
		}
		const { context, weights, base, host, stop } = message
		const executor = await this.#startExecutor(context, host)
		if (executor === undefined) return undefined
		if (this.#destroyed) {
			await executor.destroy()
			return undefined
		}
		try {
			const backward = new KernelBackward({
				context,
				weights,
				executor,
				...(base === undefined ? {} : { base }),
			})
			this.#port.postMessage({ ready: true })
			return { backward, executor, stop: new Int32Array(stop) }
		} catch (error) {
			await executor.destroy()
			this.#port.postMessage({
				error: `The backward worker failed to bind its backward engine: ${error instanceof Error ? error.message : String(error)}`,
			})
			return undefined
		}
	}

	// Constructs and starts the worker's thread executor, posting an error reply on failure.
	async #startExecutor(
		context: ExecutorContext,
		host: ThreadHostOptions,
	): Promise<ThreadExecutor | undefined> {
		try {
			const executor = new ThreadExecutor(new NodeThreadHost(host))
			try {
				await executor.start(context)
				return executor
			} catch (error) {
				await executor.destroy()
				throw error
			}
		} catch (error) {
			this.#port.postMessage({
				error: `The backward worker's executor failed to start: ${error instanceof Error ? error.message : String(error)}`,
			})
			return undefined
		}
	}

	// Runs one request on the started KernelBackward and answers with its value or fault.
	async #serve(message: unknown, started: WorkerBackward | undefined): Promise<void> {
		if (!isBackwardRequest(message)) {
			this.#refuse(
				message,
				new InferError('The backward worker received a request outside its protocol.', {
					code: 'ARGUMENT',
				}),
			)
			return
		}
		if (started === undefined) {
			this.#refuse(
				message,
				new InferError('The backward worker never started, so it serves no request.', {
					code: 'THREAD',
				}),
			)
			return
		}
		const controller = new AbortController()
		if (this.#destroyed) {
			controller.abort(
				new InferError('The backward worker has been destroyed.', { code: 'DESTROYED' }),
			)
		} else if (Atomics.load(started.stop, 0) === message.id) {
			controller.abort(new InferError('The backward operation was aborted.', { code: 'ABORT' }))
		}
		this.#controllers.set(message.id, controller)
		try {
			const value = await this.#run(message, started, controller.signal)
			this.#port.postMessage(
				{ id: message.id, outcome: 'value', ...(value === undefined ? {} : { value }) },
				[...collectBackwardBuffers(value)],
			)
		} catch (error) {
			const reason = controller.signal.reason
			this.#refuse(
				message,
				this.#destroyed && isInferError(reason) && reason.code === 'DESTROYED' ? reason : error,
			)
		} finally {
			this.#controllers.delete(message.id)
		}
	}

	// Dispatches one validated request to the worker's KernelBackward.
	async #run(
		request: BackwardRequest,
		started: WorkerBackward,
		signal: AbortSignal,
	): Promise<BackwardValue | undefined> {
		if (request.command !== 'destroy' && this.#destroyed) {
			throw new InferError('The backward worker has been destroyed.', { code: 'DESTROYED' })
		}
		const { backward } = started
		switch (request.command) {
			case 'configure':
				await backward.configure(request.input.plan)
				return undefined
			case 'zero':
				await backward.zero()
				return undefined
			case 'accumulate':
				return backward.accumulate(request.input.example, signal)
			case 'batch':
				return backward.batch(request.input.examples, signal)
			case 'step':
				return backward.step(request.input.update, signal)
			case 'measure':
				return backward.measure(request.input.update, signal)
			case 'snapshot':
				return backward.snapshot(signal)
			case 'restore':
				await backward.restore(request.input.states, signal)
				return undefined
			case 'export':
				return backward.export(signal)
			case 'abort':
				return undefined
			case 'destroy': {
				this.#destroyed = true
				const failure = new InferError('The backward worker has been destroyed.', {
					code: 'DESTROYED',
				})
				for (const active of this.#controllers.values()) active.abort(failure)
				await this.#release(started)
				return undefined
			}
		}
	}

	// Awaits any in-flight startup, destroys the started backward and executor, and closes the port.
	async #close(): Promise<void> {
		try {
			const started = await this.#started?.catch(() => undefined)
			if (started !== undefined) await this.#release(started)
		} finally {
			this.#port.close()
		}
	}

	// Destroys the started backward engine and its executor in order.
	async #release(started: WorkerBackward): Promise<void> {
		try {
			await started.backward.destroy()
		} finally {
			await started.executor.destroy()
		}
	}

	// Answers a request whose id can be read with a fault reply.
	#refuse(message: unknown, error: unknown): void {
		const id = isRecord(message) ? message['id'] : undefined
		if (!isPositiveInteger(id)) return
		const fault: ForwardFault = isInferError(error)
			? {
					code: error.code,
					message: error.message,
					...(error.context === undefined ? {} : { context: error.context }),
				}
			: { code: 'THREAD', message: error instanceof Error ? error.message : String(error) }
		try {
			this.#port.postMessage({ id, outcome: 'fault', fault })
		} catch {
			this.#port.postMessage({
				id,
				outcome: 'fault',
				fault: { code: fault.code, message: fault.message },
			})
		}
	}
}
