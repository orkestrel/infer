import type {
	AdaptCommand,
	CacheState,
	Digest,
	EmbedCommand,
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
	SelectCommand,
	SelectForwardInterface,
	SelectResult,
	ShiftCommand,
} from '@src/core'
import type { GraphicsWorkerCall, GraphicsWorkerValue } from '../types.js'
import { isFiniteNumber, isRecord, isUndefined, literalOf } from '@orkestrel/contract'
import {
	checkDestroyed,
	isCacheState,
	isPrefillResult,
	isRoundResult,
	isScoreResult,
	isSelectResult,
	isUnsharedFloat32Array,
	LEARN_ERROR_CODES,
	LearnError,
	renderNumber,
	resolveThreadTimeout,
} from '@src/core'
import { projectAdapterOptions, projectSectionOptions } from '../helpers.js'

/**
 * Proxies every `ForwardInterface` and `SelectForwardInterface` command to a `GraphicsForward`
 * hosted inside a dedicated Module Worker with zero main-thread WebGPU API calls and zero-copy
 * `Transferable` replies.
 *
 * @remarks
 * Created through `createWorkerForward`, which spawns the worker and awaits its readiness before
 * returning this proxy. Main-thread callers pay zero `navigator.gpu`, `writeBuffer`, `submit`, or
 * `mapAsync` cost. Calling `destroy()` destroys the worker's `GPUDevice` and terminates the worker.
 *
 * @example
 * ```ts
 * const forward = await createWorkerForward({ context, weights })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * await forward.destroy()
 * ```
 */
export class WorkerForward implements SelectForwardInterface {
	readonly #worker: Worker
	readonly #timeout: number
	readonly #calls = new Map<number, GraphicsWorkerCall>()
	readonly #revoke: (() => void) | undefined
	#nextId = 0
	#adapterDigest: Digest | undefined
	#failure: LearnError | undefined
	#destroyed = false

	/**
	 * Creates the main-thread proxy bound to a started graphics Module Worker.
	 *
	 * @param worker - The ready Module Worker hosting `GraphicsWorker`
	 * @param options - Timeout, optional initial adapter digest, and optional Blob URL revoker
	 */
	constructor(
		worker: Worker,
		options?: {
			readonly timeout?: number
			readonly adapter?: Digest
			readonly revoke?: () => void
		},
	) {
		this.#worker = worker
		this.#timeout = resolveThreadTimeout(options?.timeout)
		this.#adapterDigest = options?.adapter
		this.#revoke = options?.revoke
		worker.addEventListener('message', (event: MessageEvent) => this.#receive(event.data))
		worker.addEventListener('error', (event: ErrorEvent) => {
			event.preventDefault()
			this.#fail(
				new LearnError(`The graphics worker raised an error: ${event.message}`, {
					code: 'THREAD',
					context: { message: event.message },
				}),
			)
		})
		worker.addEventListener('messageerror', () => {
			this.#fail(
				new LearnError('The graphics worker sent a message the page could not deserialize.', {
					code: 'THREAD',
				}),
			)
		})
	}

	/** Runs `embed` on the worker's `GraphicsForward` and returns its transferred feature vector. */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#send(
			{ command: 'embed', tokens: Array.from(command.tokens), depth: command.depth },
			command.check,
			isUnsharedFloat32Array,
		)
	}

	/** Runs `predict` on the worker's `GraphicsForward` and returns its transferred logits. */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#send(
			{ command: 'predict', sequence: Array.from(command.sequence), past: command.past },
			command.check,
			isUnsharedFloat32Array,
		)
	}

	/** Runs GPU two-pass `select` on the worker's `GraphicsForward` (`8` B or `<= 512` B readback). */
	async select(command: SelectCommand): Promise<SelectResult> {
		return this.#send(
			{
				command: 'select',
				sequence: Array.from(command.sequence),
				past: command.past,
				limit: command.limit,
			},
			command.check,
			isSelectResult,
		)
	}

	/** Runs a speculative verification round on the worker's `GraphicsForward`. */
	async verify(command: RoundCommand): Promise<RoundResult> {
		return this.#send(
			{
				command: 'verify',
				sequence: Array.from(command.sequence),
				past: command.past,
				count: command.count,
			},
			command.check,
			isRoundResult,
		)
	}

	/** Runs drafted `prefill` on the worker's `GraphicsForward`. */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		return this.#send(
			{ command: 'prefill', sequence: Array.from(command.sequence), past: command.past },
			command.check,
			isPrefillResult,
		)
	}

	/** Restores a round's delta state on the worker's `GraphicsForward`. */
	async restore(command: RestoreCommand): Promise<void> {
		await this.#send(
			{ command: 'restore', state: command.state, count: command.count },
			() => undefined,
			isUndefined,
		)
	}

	/** Saves a slot's cache state from the worker's `GraphicsForward`. */
	async save(command: SaveCommand): Promise<CacheState> {
		return this.#send({ command: 'save', rows: command.rows }, () => undefined, isCacheState)
	}

	/** Loads a saved cache state into the worker's `GraphicsForward`. */
	async load(command: LoadCommand): Promise<void> {
		await this.#send({ command: 'load', state: command.state }, () => undefined, isUndefined)
	}

	/** Shifts attention KV caches on the worker's `GraphicsForward`. */
	async shift(command: ShiftCommand): Promise<void> {
		await this.#send(
			{ command: 'shift', keep: command.keep, discard: command.discard, rows: command.rows },
			() => undefined,
			isUndefined,
		)
	}

	/** Attaches, rescales, or clears the active LoRA adapter on the worker's `GraphicsForward`. */
	async adapt(command: AdaptCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new LearnError(
				`A worker forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			await this.#send({ command: 'adapt' }, () => undefined, isUndefined)
			this.#adapterDigest = undefined
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new LearnError(
				`A worker forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		if (this.#adapterDigest === command.adapter.digest) {
			await this.#send(
				{ command: 'adapt', digest: command.adapter.digest, scale },
				() => undefined,
				isUndefined,
			)
			return
		}
		await this.#send(
			{ command: 'adapt', adapter: projectAdapterOptions(command.adapter), scale },
			() => undefined,
			isUndefined,
		)
		this.#adapterDigest = command.adapter.digest
	}

	/** Attaches or clears an immutable full-rank `Section` patch on the worker's `GraphicsForward`. */
	async section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		await this.#send(
			{
				command: 'section',
				...(command.patch === undefined ? {} : { patch: projectSectionOptions(command.patch) }),
			},
			() => undefined,
			isUndefined,
		)
	}

	/** Evaluates teacher-forced cross-entropy `score` on the worker's `GraphicsForward`. */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		return this.#send(
			{ command: 'score', sequence: Array.from(command.sequence), prompt: command.prompt },
			command.check,
			isScoreResult,
		)
	}

	/** Evaluates single-pass `prefixes` embeddings on the worker's `GraphicsForward`. */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		const copy = command.tokens.slice()
		return this.#send(
			{ command: 'prefixes', tokens: copy, depth: command.depth },
			command.check,
			isUnsharedFloat32Array,
			[copy.buffer],
		)
	}

	/** Destroys the worker's `GraphicsForward` and terminates the dedicated Module Worker. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		const stopError = new LearnError('The worker forward has been destroyed.', {
			code: 'DESTROYED',
		})
		for (const [id, pending] of this.#calls) {
			this.#calls.delete(id)
			pending.reply.reject(stopError)
		}
		try {
			if (this.#failure === undefined) {
				const id = ++this.#nextId
				const pending = Promise.withResolvers<unknown>()
				this.#calls.set(id, { check: () => undefined, reply: pending })
				this.#worker.postMessage({ id, command: 'destroy' })
				await Promise.race([
					pending.promise.catch(() => undefined),
					new Promise<void>((resolve) => {
						setTimeout(resolve, Math.min(this.#timeout, 2_000))
					}),
				])
				this.#calls.delete(id)
			}
		} finally {
			this.#worker.terminate()
			this.#revoke?.()
		}
	}

	// Posts one command to the worker, registers its reply handler, and narrows the returned value.
	async #send<T extends GraphicsWorkerValue | undefined>(
		payload: Readonly<Record<string, unknown>>,
		check: () => void,
		guard: (value: unknown) => value is T,
		transfer: readonly Transferable[] = [],
	): Promise<T> {
		checkDestroyed(this.#destroyed, 'The worker forward')
		if (this.#failure !== undefined) throw this.#failure
		check()
		const id = ++this.#nextId
		const reply = Promise.withResolvers<unknown>()
		this.#calls.set(id, { check, reply })
		this.#worker.postMessage({ id, ...payload }, [...transfer])
		const value = await reply.promise
		check()
		if (!guard(value)) {
			throw new LearnError('The graphics worker returned a reply outside its protocol.', {
				code: 'THREAD',
			})
		}
		return value
	}

	// Routes one message posted by `GraphicsWorker` to its pending call.
	#receive(message: unknown): void {
		if (!isRecord(message)) return
		const id = message['id']
		const outcome = message['outcome']
		if (typeof id !== 'number' || typeof outcome !== 'string') return
		const pending = this.#calls.get(id)
		if (pending === undefined) return
		if (outcome === 'pass') {
			try {
				pending.check()
			} catch (cause) {
				this.#worker.postMessage({ id: ++this.#nextId, command: 'abort', target: id })
				this.#calls.delete(id)
				pending.reply.reject(cause)
			}
			return
		}
		this.#calls.delete(id)
		if (outcome === 'fault') {
			const fault = message['fault']
			if (isRecord(fault) && typeof fault['message'] === 'string') {
				const rawCode = fault['code']
				const code = literalOf(...LEARN_ERROR_CODES)(rawCode) ? rawCode : 'DEVICE'
				const context = isRecord(fault['context']) ? fault['context'] : undefined
				pending.reply.reject(
					new LearnError(fault['message'], {
						code,
						...(context === undefined ? {} : { context }),
					}),
				)
				return
			}
			pending.reply.reject(
				new LearnError('The graphics worker reported an unknown fault.', { code: 'DEVICE' }),
			)
			return
		}
		if (outcome === 'value') {
			pending.reply.resolve(message['value'])
		}
	}

	// Records a terminal worker error and rejects every pending call.
	#fail(error: LearnError): void {
		if (this.#failure !== undefined) return
		this.#failure = error
		for (const [id, pending] of this.#calls) {
			this.#calls.delete(id)
			pending.reply.reject(error)
		}
	}
}
