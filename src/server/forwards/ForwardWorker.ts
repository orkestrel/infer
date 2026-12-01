import type { AdapterInterface } from '@src/core'
import type { ForwardFault, ForwardRequest, ForwardValue, ForwardWorkerState } from '../types.js'
import type { MessagePort } from 'node:worker_threads'
import { isRecord } from '@orkestrel/contract'
import {
	Adapter,
	isLearnError,
	isPositiveInteger,
	KernelForward,
	LearnError,
	quoteFaultText,
	Section,
	ThreadExecutor,
} from '@src/core'
import { collectForwardBuffers } from '../helpers.js'
import { NodeThreadHost } from '../hosts/NodeThreadHost.js'
import { isForwardRequest, isForwardSetup } from '../validators.js'

/**
 * Serves a thread forward's requests inside its worker: the worker's side of the forward seam,
 * which runs a `KernelForward` and a thread executor of its own over the backbone's shared memory.
 *
 * @remarks
 * The worker's module creates one over the worker's parent port, through `createForwardWorker`, as
 * `FORWARD_BOOTSTRAP` does. The first message on the port must be a `ForwardSetup`, as
 * `isForwardSetup` reads it: the worker starts a thread executor over a `NodeThreadHost` of the
 * setup's `host` options on the setup's context, and answers `{ ready: true }`, or `{ error }`
 * naming why it could not start, after destroying the executor. Every later message must be a
 * `ForwardRequest`, as `isForwardRequest` reads it. The worker runs each request's command on its
 * `KernelForward` and answers with a `ForwardValueReply`, its arrays in the transfer list, or with a
 * `ForwardFaultReply` carrying the learn error's code, message, and context, the `THREAD` code for a
 * thrown value of another kind, and the `ARGUMENT` code for a request outside the protocol whose id
 * it can read. It drops a message whose id it cannot read.
 *
 * Before each block after the first, a forward posts a `ForwardBlockReply`; its check then throws
 * with the `DESTROYED` code once a destroy request has arrived, and with the `ABORT` code once the
 * shared stop slot holds the request's id, which the calling thread stores there when its own check
 * throws. A destroy request destroys the forward and the executor and answers with no value. The
 * worker trusts the calling thread to send one command at a time, as a thread forward does.
 *
 * @example
 * ```ts
 * import { parentPort } from 'node:worker_threads'
 *
 * if (parentPort !== null) new ForwardWorker(parentPort)
 * ```
 */
export class ForwardWorker {
	readonly #port: MessagePort
	#started: Promise<ForwardWorkerState | undefined> | undefined
	#adapter: AdapterInterface | undefined
	#destroyed = false

	/**
	 * Creates the worker's side of the forward seam, listening on a port for the setup and then the
	 * requests.
	 *
	 * @param port - The worker's parent port
	 */
	constructor(port: MessagePort) {
		this.#port = port
		port.on('message', (message: unknown) => this.#receive(message))
	}

	// Takes the first message as the setup and every later one as a request.
	#receive(message: unknown): void {
		const started = this.#started
		if (started === undefined) {
			this.#started = this.#start(message)
			return
		}
		started
			.then((forward) => this.#serve(message, forward))
			.catch((error: unknown) => this.#refuse(message, error))
	}

	// Starts the executor and the forward over the setup's context, and answers ready, or the reason
	// it could not start after destroying the executor.
	async #start(message: unknown): Promise<ForwardWorkerState | undefined> {
		if (!isForwardSetup(message)) {
			this.#port.postMessage({
				error:
					'The forward worker received no setup: its first message must hold a context over a shared memory, a weight layout, the host options, and a shared stop slot.',
			})
			return undefined
		}
		const { context, weights, host, stop, adapter: raw, patch: rawPatch } = message
		const executor = new ThreadExecutor(new NodeThreadHost(host))
		try {
			await executor.start(context)
		} catch (error) {
			await executor.destroy()
			this.#port.postMessage({
				error: `The forward worker's executor failed to start: ${error instanceof Error ? error.message : String(error)}`,
			})
			return undefined
		}
		try {
			const adapter = raw === undefined ? undefined : new Adapter(raw)
			const patch = rawPatch === undefined ? undefined : new Section(rawPatch)
			const forward = new KernelForward({
				context,
				weights,
				executor,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
			})
			this.#adapter = adapter
			this.#port.postMessage({ ready: true })
			return {
				forward,
				executor,
				stop: new Int32Array(stop),
			}
		} catch (error) {
			await executor.destroy()
			this.#port.postMessage({
				error: `The forward worker failed to bind its forward: ${error instanceof Error ? error.message : String(error)}`,
			})
			return undefined
		}
	}

	// Runs one request on the started forward and answers with its value or its fault.
	async #serve(message: unknown, started: ForwardWorkerState | undefined): Promise<void> {
		if (!isForwardRequest(message)) {
			this.#refuse(
				message,
				new LearnError('The forward worker received a request outside its protocol.', {
					code: 'ARGUMENT',
				}),
			)
			return
		}
		if (started === undefined) {
			this.#refuse(
				message,
				new LearnError('The forward worker never started, so it serves no request.', {
					code: 'THREAD',
				}),
			)
			return
		}
		try {
			const value = await this.#run(message, started)
			this.#port.postMessage(
				{ id: message.id, outcome: 'value', ...(value === undefined ? {} : { value }) },
				[...collectForwardBuffers(value)],
			)
		} catch (error) {
			this.#refuse(message, error)
		}
	}

	// Runs one request's command, each forward's check posting a block reply first.
	async #run(
		request: ForwardRequest,
		started: ForwardWorkerState,
	): Promise<ForwardValue | undefined> {
		const { id } = request
		const { forward, executor, stop } = started
		switch (request.command) {
			case 'embed':
				return forward.embed({ ...request.input, check: () => this.#check(id, stop) })
			case 'predict':
				return forward.predict({ ...request.input, check: () => this.#check(id, stop) })
			case 'verify':
				return forward.verify({ ...request.input, check: () => this.#check(id, stop) })
			case 'prefill':
				return forward.prefill({ ...request.input, check: () => this.#check(id, stop) })
			case 'save':
				return forward.save(request.input)
			case 'restore':
				await forward.restore(request.input)
				return undefined
			case 'load':
				await forward.load(request.input)
				return undefined
			case 'shift':
				await forward.shift(request.input)
				return undefined
			case 'adapt': {
				const { input } = request
				if ('adapter' in input) {
					const next = new Adapter(input.adapter)
					await forward.adapt({
						adapter: next,
						...(input.scale === undefined ? {} : { scale: input.scale }),
					})
					this.#adapter =
						input.scale === undefined || input.scale === next.scale
							? next
							: next.scaled(input.scale)
					return undefined
				}
				if ('digest' in input) {
					const active = this.#adapter
					if (active === undefined || active.digest !== input.digest) {
						throw new LearnError(
							`The forward worker holds no active adapter matching digest ${quoteFaultText(input.digest)}.`,
							{ code: 'BINDING', context: { digest: input.digest, active: active?.digest } },
						)
					}
					await forward.adapt({ adapter: active, scale: input.scale })
					this.#adapter = active.scale === input.scale ? active : active.scaled(input.scale)
					return undefined
				}
				await forward.adapt({})
				this.#adapter = undefined
				return undefined
			}
			case 'section': {
				const { input } = request
				if ('patch' in input) {
					await forward.section({ patch: new Section(input.patch) })
					return undefined
				}
				await forward.section({})
				return undefined
			}
			case 'score':
				return forward.score({ ...request.input, check: () => this.#check(id, stop) })
			case 'prefixes':
				return forward.prefixes({ ...request.input, check: () => this.#check(id, stop) })
			case 'destroy':
				this.#destroyed = true
				this.#adapter = undefined
				try {
					await forward.destroy()
				} finally {
					await executor.destroy()
				}
				return undefined
		}
	}

	// Posts a block reply for the request, then stops its forward when a destroy has arrived or the
	// stop slot holds the request's id.
	#check(id: number, stop: Int32Array<SharedArrayBuffer>): void {
		this.#port.postMessage({ id, outcome: 'block' })
		if (this.#destroyed) {
			throw new LearnError('The forward worker has been destroyed.', { code: 'DESTROYED' })
		}
		if (Atomics.load(stop, 0) === id) {
			throw new LearnError("The forward was stopped at its caller's check.", { code: 'ABORT' })
		}
	}

	// Answers a request whose id can be read with a fault reply: the learn error's code, message, and
	// context, or the THREAD code for another thrown value; a context that cannot cross a thread is
	// left out.
	#refuse(message: unknown, error: unknown): void {
		const id = isRecord(message) ? message['id'] : undefined
		if (!isPositiveInteger(id)) return
		const fault: ForwardFault = isLearnError(error)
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
