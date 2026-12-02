import type {
	AdaptCommand,
	CacheState,
	Digest,
	EmbedCommand,
	ForwardInterface,
	LoadCommand,
	PredictCommand,
	PrefillResult,
	PrefixesCommand,
	RestoreCommand,
	RoundCommand,
	RoundResult,
	SaveCommand,
	ScoreCommand,
	ScoreResult,
	SectionCommand,
	ShiftCommand,
} from '@src/core'
import type { Worker } from 'node:worker_threads'
import type {
	ForwardCall,
	ForwardCommand,
	ForwardInputMap,
	ThreadForwardOptions,
} from '../types.js'
import { isFiniteNumber, isUndefined } from '@orkestrel/contract'
import {
	checkDestroyed,
	createThreadDeadline,
	isCacheState,
	isUnsharedFloat32Array,
	isPrefillResult,
	isRoundResult,
	isScoreResult,
	InferError,
	renderNumber,
	resolveThreadTimeout,
} from '@src/core'
import { once } from 'node:events'
import { adapterToOptions, sectionToOptions } from '../helpers.js'
import { isForwardReply } from '../validators.js'

/**
 * Runs a backbone's whole forward pass on a thread of its own: the calling thread's side of a
 * forward worker that runs the CPU half over the backbone's shared memory.
 *
 * @remarks
 * The worker, which `createThreadForward` starts and hands over ready, runs a `KernelForward` and a
 * thread executor of its own over the context's shared memory, so its kernels block that worker's
 * thread rather than the caller's, and its strict bits are the CPU half's. The backbone, its sampler,
 * and its drafter stay on the calling thread, which posts each seam command as one request and
 * settles it on the worker's reply. A request carries its command's input as a copy, `load`'s
 * parked copy included, and a reply's arrays are fresh arrays the caller owns, transferred from the
 * worker. Every reply is read through `isForwardReply` and the command's own guard; a reply outside
 * the protocol fails the forward with the `THREAD` code.
 *
 * A command's `check` runs before the request is posted, on each `block` reply the worker posts
 * before each block after the first, and once its value arrives, so a full forward calls it once per
 * block plus one. When `check` throws on a `block` reply, the forward stores the request's id in the
 * shared stop slot, which the worker's own check reads at its next block, and the request rejects
 * with the error `check` threw once the worker's reply arrives: a request never settles ahead of its
 * forward. A fault the worker reports rejects the request with a `InferError` of the fault's code,
 * message, and context. When the worker raises or exits, every request in flight rejects with the
 * `THREAD` code, and every later command rejects with that error until `destroy`. The forward trusts
 * its commands as the backbone admits them and sends them one at a time, as the backbone does.
 *
 * `destroy` posts the worker a destroy, which stops a forward in flight at its next block and
 * destroys the worker's executor, waits for its reply for at most the options' `timeout`, then
 * terminates the worker; every request still in flight, and every later command, rejects with the
 * `DESTROYED` code. A second call does nothing.
 *
 * @example
 * ```ts
 * const forward = await createThreadForward({ context, weights, host: { size: 8 } })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * logits.length === context.architecture.vocabulary // true
 * await forward.destroy()
 * ```
 */
export class ThreadForward implements Required<ForwardInterface> {
	readonly #worker: Worker
	readonly #stop: Int32Array<SharedArrayBuffer>
	readonly #timeout: number
	readonly #calls = new Map<number, ForwardCall>()
	#count = 0
	#digest: Digest | undefined
	#failure: InferError | undefined
	#destroyed = false

	/**
	 * Creates the calling thread's side of a forward worker that has reported ready.
	 *
	 * @param worker - The started forward worker, which the forward then owns
	 * @param options - The shared stop slot the worker's setup carried, the destroy's bound (default
	 * `THREAD_TIMEOUT`), and the initial adapter's digest when setup loaded one
	 */
	constructor(worker: Worker, options: ThreadForwardOptions) {
		this.#worker = worker
		this.#stop = new Int32Array(options.stop)
		this.#timeout = resolveThreadTimeout(options.timeout)
		this.#digest = options.adapter
		worker.on('message', (message: unknown) => this.#receive(message))
		worker.on('error', (error: Error) =>
			this.#fail(
				new InferError(`The forward worker raised ${error.name}: ${error.message}`, {
					code: 'THREAD',
					context: { name: error.name, message: error.message },
					cause: error,
				}),
			),
		)
		worker.on('exit', (code: number) =>
			this.#fail(
				new InferError(`The forward worker exited with code ${code}.`, {
					code: 'THREAD',
					context: { exit: code },
				}),
			),
		)
	}

	/**
	 * Runs a state cold through its first `depth` blocks on the worker and pools its final-normalized
	 * rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		const { tokens, depth, check } = command
		return this.#send('embed', { tokens, depth }, check, isUnsharedFloat32Array)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block on the worker and projects its last
	 * row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		const { sequence, past, check } = command
		return this.#send('predict', { sequence, past }, check, isUnsharedFloat32Array)
	}

	/**
	 * Runs a verification round over a sequence's last `count` rows on the worker.
	 *
	 * @param command - The sequence, the rows its caches hold, the rows to check, and the stop check
	 * @returns Each checked row's final state and logits, and the delta state before them
	 */
	async verify(command: RoundCommand): Promise<RoundResult> {
		const { sequence, past, count, check } = command
		return this.#send('verify', { sequence, past, count }, check, isRoundResult)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block in one forward on the worker, keeps
	 * each row's final state, and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns Each row's final state, and the last row's logits
	 */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		const { sequence, past, check } = command
		return this.#send('prefill', { sequence, past }, check, isPrefillResult)
	}

	/**
	 * Writes a round's delta state back and reruns the first `count` of its kept rows on the worker.
	 *
	 * @param command - The round's delta state and the number of kept rows to rerun
	 */
	async restore(command: RestoreCommand): Promise<void> {
		const { state, count } = command
		await this.#send('restore', { state, count }, () => undefined, isUndefined)
	}

	/**
	 * Copies the cache rows the worker's blocks hold of a sequence's first `rows` rows.
	 *
	 * @param command - The number of cache rows to copy
	 * @returns A fresh copy of those rows, and of the delta blocks' state after them
	 */
	async save(command: SaveCommand): Promise<CacheState> {
		return this.#send('save', { rows: command.rows }, () => undefined, isCacheState)
	}

	/**
	 * Writes a saved copy back through the worker, sending it as a copy, so the caller's arrays keep
	 * their bytes.
	 *
	 * @param command - The copy to write back
	 */
	async load(command: LoadCommand): Promise<void> {
		await this.#send('load', { state: command.state }, () => undefined, isUndefined)
	}

	/**
	 * Drops a run of cache rows after the kept ones on the worker and moves the later rows down,
	 * turning their keys back by the dropped count.
	 *
	 * @remarks
	 * Rejects with the `UNSUPPORTED` code on a base with delta blocks, as the CPU half refuses it.
	 *
	 * @param command - The kept rows, the dropped rows, and the rows the blocks hold
	 */
	async shift(command: ShiftCommand): Promise<void> {
		const { keep, discard, rows } = command
		await this.#send('shift', { keep, discard, rows }, () => undefined, isUndefined)
	}

	/**
	 * Applies, rescales, or clears the active LoRA adapter on the worker without mutating base
	 * weights.
	 *
	 * @remarks
	 * When `command.adapter` carries the digest the worker already holds, sends a lightweight
	 * `{ digest, scale }` update transferring zero weight bytes. Otherwise projects the adapter
	 * through `adapterToOptions` and sends it to the worker. Clearing sends `{}` and drops the active
	 * digest. Refuses a non-finite scale with the `ARGUMENT` code and a mismatched adapter with the
	 * `BINDING` code reported by the worker.
	 *
	 * @param command - The adapter command
	 *
	 * @example
	 * ```ts
	 * await forward.adapt({ adapter, scale: 0.5 })
	 * await forward.adapt({})
	 * ```
	 */
	async adapt(command: AdaptCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The thread forward')
		if (this.#failure !== undefined) throw this.#failure
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new InferError(
				`A thread forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			await this.#send('adapt', {}, () => undefined, isUndefined)
			this.#digest = undefined
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new InferError(
				`A thread forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		const resolved = scale === 0 ? 0 : scale
		if (this.#digest === command.adapter.digest) {
			await this.#send(
				'adapt',
				{ digest: command.adapter.digest, scale: resolved },
				() => undefined,
				isUndefined,
			)
			return
		}
		await this.#send(
			'adapt',
			{ adapter: adapterToOptions(command.adapter), scale: resolved },
			() => undefined,
			isUndefined,
		)
		this.#digest = command.adapter.digest
	}

	/**
	 * Binds or clears an immutable full-rank section patch on the worker without mutating base
	 * weights.
	 *
	 * @param command - The section command
	 */
	async section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The thread forward')
		if (this.#failure !== undefined) throw this.#failure
		if (command.patch === undefined) {
			await this.#send('section', {}, () => undefined, isUndefined)
			return
		}
		await this.#send(
			'section',
			{ patch: sectionToOptions(command.patch) },
			() => undefined,
			isUndefined,
		)
	}

	/**
	 * Evaluates teacher-forced cross-entropy loss and log-probabilities on the worker.
	 *
	 * @param command - The sequence, prompt boundary, and stop check
	 * @returns Mean cross-entropy loss, scored count, and per-position log-probabilities
	 */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		const { sequence, prompt, check } = command
		return this.#send('score', { sequence, prompt }, check, isScoreResult)
	}

	/**
	 * Computes mean-pooled prefix embeddings on the worker.
	 *
	 * @param command - The token ids, layer depth, and stop check
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		const { tokens, depth, check } = command
		return this.#send('prefixes', { tokens, depth }, check, isUnsharedFloat32Array)
	}

	/**
	 * Stops the worker's forward in flight, destroys its executor, and terminates it, so every later
	 * command rejects; a second call does nothing.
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
				const call = this.#post('destroy', {}, () => undefined)
				await Promise.race([
					call.reply.promise,
					once(deadline.signal, 'abort', { signal: scope.signal }),
				]).catch(() => undefined)
			}
		} finally {
			deadline.clear()
			scope.abort()
			await this.#worker.terminate()
			const failure = new InferError('The thread forward has been destroyed.', {
				code: 'DESTROYED',
			})
			for (const call of this.#calls.values()) call.reply.reject(failure)
			this.#calls.clear()
		}
	}

	// Posts one command after the destroy, failure, and stop checks, waits for its settling reply,
	// and narrows its value by the command's guard: the error `check` threw on a block reply first,
	// then the worker's fault, then `check` once more.
	async #send<C extends ForwardCommand, T>(
		command: C,
		input: ForwardInputMap[C],
		check: () => void,
		guard: (value: unknown) => value is T,
	): Promise<T> {
		checkDestroyed(this.#destroyed, 'The thread forward')
		if (this.#failure !== undefined) throw this.#failure
		check()
		const call = this.#post(command, input, check)
		const reply = await call.reply.promise
		if (call.stop.signal.aborted) throw call.stop.signal.reason
		if (reply.outcome === 'fault') {
			const { code, message, context } = reply.fault
			throw new InferError(message, { code, ...(context === undefined ? {} : { context }) })
		}
		check()
		if (guard(reply.value)) return reply.value
		const failure = new InferError(
			`The forward worker answered a ${command} with a value of another shape.`,
			{ code: 'THREAD', context: { command } },
		)
		this.#fail(failure)
		throw failure
	}

	// Registers one request under the next id and posts it to the worker as a copy; a command whose
	// input cannot cross a thread leaves the registry and throws with the ARGUMENT code.
	#post<C extends ForwardCommand>(
		command: C,
		input: ForwardInputMap[C],
		check: () => void,
	): ForwardCall {
		const id = this.#count + 1
		this.#count = id
		const call: ForwardCall = {
			check,
			stop: new AbortController(),
			reply: Promise.withResolvers(),
		}
		this.#calls.set(id, call)
		try {
			this.#worker.postMessage({ id, command, input })
		} catch (cause) {
			this.#calls.delete(id)
			throw new InferError(`The ${command} command cannot cross to the forward worker.`, {
				code: 'ARGUMENT',
				context: { command },
				cause,
			})
		}
		return call
	}

	// Reads one message from the worker: a block reply runs its request's check, a value or fault
	// reply settles its request, and a message outside the protocol fails the forward.
	#receive(message: unknown): void {
		if (!isForwardReply(message)) {
			this.#fail(
				new InferError('The forward worker posted a message outside its protocol.', {
					code: 'THREAD',
				}),
			)
			return
		}
		const call = this.#calls.get(message.id)
		if (call === undefined) return
		if (message.outcome === 'block') {
			this.#block(call, message.id)
			return
		}
		this.#calls.delete(message.id)
		call.reply.resolve(message)
	}

	// Runs a request's check on a block reply; on its first throw, records the error and stores the
	// request's id in the shared stop slot the worker reads.
	#block(call: ForwardCall, id: number): void {
		if (call.stop.signal.aborted) return
		try {
			call.check()
		} catch (error) {
			call.stop.abort(error)
			Atomics.store(this.#stop, 0, id)
		}
	}

	// Rejects every request in flight with a worker's failure, which later commands then reject with,
	// or with the DESTROYED code once the forward is destroyed.
	#fail(error: InferError): void {
		if (!this.#destroyed && this.#failure === undefined) this.#failure = error
		const failure = this.#destroyed
			? new InferError('The thread forward has been destroyed.', { code: 'DESTROYED' })
			: error
		for (const [id, call] of this.#calls) {
			this.#calls.delete(id)
			call.reply.reject(failure)
		}
	}
}
