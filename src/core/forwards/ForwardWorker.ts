import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	AdvanceCommand,
	AdvanceResult,
	Architecture,
	BatchForwardInterface,
	BatchPage,
	BatchSpan,
	DeltaState,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	ForwardBatchValue,
	ForwardCommand,
	ForwardFault,
	ForwardPort,
	ForwardRequest,
	ForwardSetup,
	ForwardValue,
	ForwardWorkerInterface,
	ForwardWorkerOptions,
	ImageEmbedding,
	PackedCacheWire,
	RotaryPosition,
	RoundCommand,
	RoundResult,
	SelectCommand,
	SelectResult,
	SequenceEntry,
} from '../types.js'
import {
	arrayOf,
	holds,
	isArray,
	isArrayBuffer,
	isBoolean,
	isFloat32Array,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	isSharedArrayBuffer,
	isString,
	isUint32Array,
	keyOf,
	optionalOption,
	optionFaultToError,
	recordOf,
	requiredOption,
	resolveOptionFields,
	unionOf,
} from '@orkestrel/contract'
import { compileKernel } from '../compilers.js'
import {
	ARCHITECTURE_FAMILIES,
	FORWARD_IMAGE_LIMIT,
	MEMORY_PAGE,
	PASS_ADVANCE_LIMIT,
	PASS_SELECT_LIMIT,
} from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	adjustSelectLogits,
	checkCacheFormat,
	checkSelectAdjustment,
	collectBuffers,
	computeDeltaStateSizes,
	computeMixers,
	computeRoundLayout,
	computeTopK,
	countSequenceRows,
	createLazyPackedCacheState,
	extractBatchPageRows,
	readPackedCache,
	renderNumber,
	resolveGraphicsDevice,
	verifyGraphicsStartup,
} from '../helpers.js'
import {
	isAdapterOptions,
	isCacheFormat,
	isCacheState,
	isDeltaState,
	isForwardRequest,
	isForwardSetup,
	isLogitBias,
	isPackedCacheWire,
	isSectionOptions,
	isSelectForward,
} from '../validators.js'
import { Adapter } from '../adapters/Adapter.js'
import { SerialExecutor } from '../executors/SerialExecutor.js'
import { ThreadExecutor } from '../executors/ThreadExecutor.js'
import { GraphicsForward } from './GraphicsForward.js'
import { KernelForward } from './KernelForward.js'
import { Section } from '../sections/Section.js'

/**
 * Serves a `PortForward`'s requests on the far side of a message port: the worker side of the
 * forward seam, which owns the forward, its executor, and its device.
 *
 * @remarks
 * The first message on the port is a `ForwardSetup`. The worker answers `{ ready: true }` when its
 * forward has started, or `{ error }` carrying a `ForwardFault` that keeps the failure's code, so a
 * `HOST`, `DEVICE`, `ARGUMENT`, or `THREAD` refusal survives the crossing.
 *
 * The setup's `runtime` picks the rung. `'graphics'` runs a `GraphicsForward` on a WebGPU device the
 * worker requests and owns, warmed before the ready reply. `'kernel'` runs a `KernelForward` over a
 * `ThreadExecutor` on a thread host from `options.host` where the host offers `SharedArrayBuffer`
 * and the memory is shared, and over a `SerialExecutor` otherwise. A setup without a rung tries the
 * graphics rung and falls back to the kernel rung. A setup without `context.memory` carries the
 * weights in `bytes`: the kernel rung allocates a memory sized by `computeRoundLayout`, shared where
 * it has a thread host, and the graphics rung one sized to the weight bytes alone, which it drops
 * after uploading them; each copies the bytes in at `offset`.
 *
 * A `select`, an `advance`, or a `verify` with a `selection` on a forward with no device top-k runs
 * on its `predict` and `verify`: the worker cuts each predicted row's logits to the top candidates
 * with `computeTopK`, so the kernel rung answers them as the graphics rung does. A descriptor of
 * an adapter or a patch that names a family outside `ARCHITECTURE_FAMILIES` is refused with the
 * `ARGUMENT` code and the family in the fault's context.
 *
 * Requests run one at a time in arrival order; an `abort` request marks its target at arrival, and
 * the target's `check` throws with the `ABORT` code, as it does when the shared stop slot holds the
 * target's id. Each `check` first posts a `block` reply on the kernel rung or a `pass` reply on the
 * graphics rung. Replies transfer every buffer of their value through `collectBuffers`. A first-in,
 * first-out cache of `FORWARD_IMAGE_LIMIT` image embeddings mirrors the port forward's, recording a
 * request's images only beside its value reply, so a request naming a cached digest carries its
 * digest and grid alone. A `batch` keeps the page rows and delta slots the port forward has
 * uploaded, evicts as the port forward does, and names every evicted delta slot in the reply's
 * `evictedDeltas`. A cold span over a kept delta slot that uploads no state starts the slot from
 * zeros, and a `batch` that rejects forgets every delta slot its spans named.
 *
 * @example
 * ```ts
 * const worker = new ForwardWorker({ port: self, host: createWebThreadHost })
 * ```
 */
export class ForwardWorker implements ForwardWorkerInterface {
	readonly #port: ForwardPort
	readonly #host: ForwardWorkerOptions['host']
	readonly #listener: (event: MessageEvent) => void
	readonly #aborted = new Set<number>()
	readonly #images = new Map<Digest, ImageEmbedding>()
	readonly #pages = new Map<number, BatchPage>()
	readonly #deltas = new Map<number, DeltaState>()
	readonly #adapters = new Map<Digest, AdapterInterface>()
	#adapterLimit = 1
	#bindingLimit = 1
	#forward: BatchForwardInterface | undefined
	#executor: ExecutorInterface | undefined
	#architecture: Architecture | undefined
	#limit: number | undefined
	#adapter: AdapterInterface | undefined
	#stop: Int32Array<SharedArrayBuffer> | undefined
	#progress: 'block' | 'pass' = 'block'
	#queue: Promise<void> = Promise.resolve()
	#started = false
	#destroyed = false
	#closed = false

	/**
	 * Creates the worker side of a forward seam and starts listening on its port.
	 *
	 * @param options - The port and the factory of the thread host the threaded kernel rung starts
	 */
	constructor(options: ForwardWorkerOptions) {
		const resolved = resolveOptionFields(
			options,
			{
				port: requiredOption(
					(value): value is ForwardPort =>
						isObject(value) && 'postMessage' in value && 'addEventListener' in value,
				),
				host: optionalOption((value): value is NonNullable<ForwardWorkerOptions['host']> =>
					isFunction(value),
				),
			} satisfies OptionFieldsFor<ForwardWorkerOptions>,
			{
				door: 'ForwardWorker',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'ForwardWorker')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		const { port } = resolved
		this.#port = port
		this.#host = resolved.host
		this.#listener = this.#receive.bind(this)
		port.addEventListener('message', this.#listener)
		port.start?.()
	}

	/**
	 * Destroys the forward, its executor, and its device, stops listening, and closes the port; a
	 * second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#closed) return
		this.#closed = true
		this.#destroyed = true
		this.#port.removeEventListener?.('message', this.#listener)
		try {
			await this.#release()
		} finally {
			this.#port.close?.()
		}
	}

	// Reads one message: the first starts the forward, an abort marks its target at arrival, and every
	// other request waits behind the ones before it.
	#receive(event: MessageEvent): void {
		const message: unknown = event.data
		if (!this.#started) {
			this.#started = true
			this.#queue = this.#start(message)
			return
		}
		if (!isForwardRequest(message)) return
		if (message.command === 'abort') {
			if (message.target !== undefined) this.#aborted.add(message.target)
			return
		}
		this.#queue = this.#queue.then(() => this.#serve(message))
	}

	// Starts the forward a setup describes and posts the ready reply, or the startup fault.
	async #start(message: unknown): Promise<void> {
		try {
			if (!isForwardSetup(message)) {
				throw new InferError('The forward worker received a setup outside its protocol.', {
					code: 'ARGUMENT',
				})
			}
			await this.#open(message)
			this.#port.postMessage({ ready: true })
		} catch (error) {
			await this.#release().catch(() => undefined)
			this.#port.postMessage({ error: this.#fault(error) })
		}
	}

	// Walks the runtime ladder: the forced rung, or the graphics rung with the kernel rung behind it.
	async #open(setup: ForwardSetup): Promise<void> {
		checkCacheFormat(
			setup.cache,
			setup.context.architecture,
			setup.context.strict,
			'The forward worker',
		)
		this.#stop = setup.stop === undefined ? undefined : new Int32Array(setup.stop)
		this.#architecture = setup.context.architecture
		this.#limit = setup.context.limit
		this.#adapterLimit = Math.max(1, setup.adapters ?? 1)
		this.#bindingLimit = Math.max(1, setup.bindings ?? 1)
		if (setup.runtime === 'graphics') return this.#graphics(setup)
		if (setup.runtime === 'kernel') return this.#kernel(setup)
		try {
			await this.#graphics(setup)
		} catch {
			await this.#release()
			await this.#kernel(setup)
		}
	}

	// Starts a graphics forward on a device the worker requests and owns, and warms its programs.
	async #graphics(setup: ForwardSetup): Promise<void> {
		const subject = 'The forward worker'
		const [device, owned, found] = await resolveGraphicsDevice(setup, subject)
		const languages = setup.languages ?? found
		const adapter = setup.adapter === undefined ? undefined : new Adapter(setup.adapter)
		const patch = setup.patch === undefined ? undefined : new Section(setup.patch)
		const forward = await verifyGraphicsStartup(
			device,
			owned,
			subject,
			() =>
				new GraphicsForward(device, {
					context: this.#allocate(setup, false, false),
					weights: setup.weights,
					owned,
					...(languages === undefined ? {} : { languages }),
					...(setup.chunk === undefined ? {} : { chunk: setup.chunk }),
					...(setup.taper === undefined ? {} : { taper: setup.taper }),
					...(setup.cap === undefined ? {} : { cap: setup.cap }),
					...(setup.cache === undefined ? {} : { cache: setup.cache }),
					...(setup.adapters === undefined ? {} : { adapters: setup.adapters }),
					...(setup.budget === undefined ? {} : { budget: setup.budget }),
					...(setup.features === undefined ? {} : { features: setup.features }),
					...(adapter === undefined ? {} : { adapter }),
					...(patch === undefined ? {} : { patch }),
				}),
		)
		this.#forward = forward
		this.#adapter = adapter
		if (adapter !== undefined) this.#keepAdapter(adapter)
		this.#progress = 'pass'
		await forward.warmup()
	}

	// Starts a kernel forward over a thread executor where a shared memory and a thread host exist,
	// and over a serial executor otherwise.
	async #kernel(setup: ForwardSetup): Promise<void> {
		const host = this.#host
		const threaded = host !== undefined && typeof SharedArrayBuffer === 'function'
		const context = this.#allocate(setup, threaded, true)
		const executor =
			threaded && isSharedArrayBuffer(context.memory.buffer)
				? new ThreadExecutor(host(setup.host))
				: new SerialExecutor()
		this.#executor = executor
		await executor.start(context)
		const adapter = setup.adapter === undefined ? undefined : new Adapter(setup.adapter)
		const patch = setup.patch === undefined ? undefined : new Section(setup.patch)
		this.#forward = new KernelForward({
			context,
			weights: setup.weights,
			executor,
			...(adapter === undefined ? {} : { adapter }),
			...(patch === undefined ? {} : { patch }),
		})
		this.#adapter = adapter
		if (adapter !== undefined) this.#keepAdapter(adapter)
		this.#progress = 'block'
	}

	// Reads the setup's memory, or allocates one and copies the setup's bytes into it: the kernel rung
	// takes the round layout's pages and a kernel compiled for its sharing, and the graphics rung
	// takes only the pages its weight bytes fill and no kernel: it uploads the weights to its device
	// and keeps no reference to the memory.
	#allocate(setup: ForwardSetup, shared: boolean, compile: boolean): ExecutorContext {
		const { memory, module, ...rest } = setup.context
		if (memory !== undefined) {
			return { ...rest, memory, ...(module === undefined ? {} : { module }) }
		}
		const bytes = setup.bytes ?? new Uint8Array(0)
		const offset = setup.offset ?? 0
		const length = compile
			? computeRoundLayout(rest.architecture, setup.weights.length).length
			: Math.max(setup.weights.length, offset + bytes.byteLength)
		const pages = Math.max(1, Math.ceil(length / MEMORY_PAGE))
		const allocated = new WebAssembly.Memory({ initial: pages, maximum: pages, shared })
		new Uint8Array(allocated.buffer).set(bytes, offset)
		const compiled = compile ? compileKernel(rest.strict, shared) : undefined
		return { ...rest, memory: allocated, ...(compiled === undefined ? {} : { module: compiled }) }
	}

	// Answers one request with its value, transferring the value's buffers, or with its fault, and
	// records the image embeddings the request carried in full only beside a value reply, as the port
	// forward does, so a fault leaves both caches without them.
	async #serve(request: ForwardRequest): Promise<void> {
		const { id } = request
		const fresh = new Map<Digest, ImageEmbedding>()
		try {
			const value = await this.#answer(request, fresh)
			for (const [digest, image] of fresh) {
				this.#images.set(digest, image)
				const [oldest] = this.#images.keys()
				if (this.#images.size > FORWARD_IMAGE_LIMIT && oldest !== undefined) {
					this.#images.delete(oldest)
				}
			}
			this.#port.postMessage(
				{ id, outcome: 'value', ...(value === undefined ? {} : { value }) },
				collectBuffers(value),
			)
		} catch (error) {
			this.#port.postMessage({ id, outcome: 'fault', error: this.#fault(error) })
		} finally {
			this.#aborted.delete(id)
		}
	}

	// Runs one command on the forward, reading its input against the command's own shape.
	async #answer(
		request: ForwardRequest,
		fresh: Map<Digest, ImageEmbedding>,
	): Promise<ForwardValue | undefined> {
		const { id, command, input } = request
		if (command === 'destroy') {
			this.#destroyed = true
			await this.#release()
			return undefined
		}
		const forward = this.#forward
		if (this.#destroyed || forward === undefined) {
			throw new InferError('The forward worker has been destroyed.', { code: 'DESTROYED' })
		}
		const check = this.#check(id)
		if (command === 'embed') {
			const { tokens, depth } = this.#read(
				input,
				recordOf({ tokens: arrayOf(isNumber), depth: isNumber }),
				command,
			)
			return forward.embed({ tokens, depth, check })
		}
		if (command === 'predict' || command === 'prefill') {
			const { sequence, past } = this.#read(
				input,
				recordOf({ sequence: isArray, past: isNumber }),
				command,
			)
			const resolved = this.#resolve(sequence, fresh, command)
			if (command === 'predict') return forward.predict({ sequence: resolved, past, check })
			if (forward.prefill === undefined) throw this.#unsupported(command)
			return forward.prefill({ sequence: resolved, past, check })
		}
		if (command === 'select') {
			const { sequence, past, limit, bias, penalty, bitset } = this.#read(
				input,
				recordOf(
					{
						sequence: isArray,
						past: isNumber,
						limit: isNumber,
						bias: isLogitBias,
						penalty: recordOf(
							{ presence: isNumber, frequency: isNumber, repeat: isNumber, window: isNumber },
							['presence', 'frequency', 'repeat', 'window'],
						),
						bitset: isUint32Array,
					},
					['bias', 'penalty', 'bitset'],
				),
				command,
			)
			const resolved = this.#resolve(sequence, fresh, command)
			return this.#select(forward, {
				sequence: resolved,
				past,
				limit,
				...(bias === undefined ? {} : { bias }),
				...(penalty === undefined ? {} : { penalty }),
				...(bitset === undefined ? {} : { bitset }),
				check,
			})
		}
		if (command === 'advance') {
			const { sequence, past, count } = this.#read(
				input,
				recordOf({ sequence: isArray, past: isNumber, count: isNumber }),
				command,
			)
			const resolved = this.#resolve(sequence, fresh, command)
			return this.#advance(forward, { sequence: resolved, past, count, check })
		}
		if (command === 'verify') {
			const { sequence, past, count, selection } = this.#read(
				input,
				recordOf({ sequence: isArray, past: isNumber, count: isNumber, selection: isNumber }, [
					'selection',
				]),
				command,
			)
			return this.#verify(forward, {
				sequence: this.#resolve(sequence, fresh, command),
				past,
				count,
				...(selection === undefined ? {} : { selection }),
				check,
			})
		}
		if (command === 'score') {
			const { sequence, prompt } = this.#read(
				input,
				recordOf({ sequence: isArray, prompt: isNumber }),
				command,
			)
			if (forward.score === undefined) throw this.#unsupported(command)
			return forward.score({ sequence: this.#resolve(sequence, fresh, command), prompt, check })
		}
		if (command === 'prefixes') {
			const { tokens, depth } = this.#read(
				input,
				recordOf({ tokens: isUint32Array, depth: isNumber }),
				command,
			)
			if (forward.prefixes === undefined) throw this.#unsupported(command)
			return forward.prefixes({ tokens, depth, check })
		}
		if (command === 'restore') {
			const { state, count } = this.#read(
				input,
				recordOf({ state: isDeltaState, count: isNumber }),
				command,
			)
			if (forward.restore === undefined) throw this.#unsupported(command)
			await forward.restore({ state, count })
			return undefined
		}
		if (command === 'save') {
			const { rows } = this.#read(input, recordOf({ rows: isNumber }), command)
			if (forward.save === undefined) throw this.#unsupported(command)
			const state = await forward.save({ rows })
			const packed = readPackedCache(state)
			if (
				packed !== undefined &&
				packed.format !== 'F32' &&
				packed.rows > 0 &&
				packed.rows === state.rows
			) {
				const wire: PackedCacheWire =
					packed.layout === 'contiguous'
						? {
								packed: true,
								layout: 'contiguous',
								format: packed.format,
								rows: packed.rows,
								layers: packed.layers,
								span: packed.span,
								stride: packed.stride,
								buffer: packed.buffer,
								...(state.delta === undefined ? {} : { delta: state.delta }),
							}
						: {
								packed: true,
								layout: 'pages',
								format: packed.format,
								rows: packed.rows,
								layers: packed.layers,
								span: packed.span,
								stride: packed.stride,
								pages: packed.pages,
								...(state.delta === undefined ? {} : { delta: state.delta }),
							}
				return wire
			}
			return state
		}
		if (command === 'load') {
			const { state } = this.#read(
				input,
				recordOf({ state: unionOf(isCacheState, isPackedCacheWire) }),
				command,
			)
			if (forward.load === undefined) throw this.#unsupported(command)
			await forward.load({
				state: isPackedCacheWire(state) ? createLazyPackedCacheState(state) : state,
			})
			return undefined
		}
		if (command === 'shift') {
			const { keep, discard, rows } = this.#read(
				input,
				recordOf({ keep: isNumber, discard: isNumber, rows: isNumber }),
				command,
			)
			if (forward.shift === undefined) throw this.#unsupported(command)
			await forward.shift({ keep, discard, rows })
			return undefined
		}
		if (command === 'adapt') {
			await this.#adapt(forward, input)
			return undefined
		}
		if (command === 'evict') {
			const { digests } = this.#read(input, recordOf({ digests: arrayOf(isString) }), command)
			// A forward that keeps no inactive adapter holds nothing to drop.
			await forward.evict?.({ digests })
			const evicted = new Set(digests)
			for (const [digest, entry] of Array.from(this.#adapters.entries())) {
				if (
					evicted.has(digest) ||
					(entry.members ?? []).some((member) => evicted.has(member.digest))
				) {
					this.#adapters.delete(digest)
				}
			}
			return undefined
		}
		if (command === 'section') {
			if (forward.section === undefined) throw this.#unsupported(command)
			if (isRecord(input) && Object.hasOwn(input, 'patch')) {
				this.#family(input.patch)
				const { patch } = this.#read(input, recordOf({ patch: isSectionOptions }), command)
				await forward.section({ patch: new Section(patch) })
				this.#pages.clear()
				this.#deltas.clear()
				return undefined
			}
			this.#read(input, recordOf({}), command)
			await forward.section({})
			this.#pages.clear()
			this.#deltas.clear()
			return undefined
		}
		if (command !== 'batch') throw this.#malformed(command)
		return this.#batch(forward, input, check, fresh)
	}

	// Selects the top candidates of the next token: the forward's own select where it has one, and a
	// top-k cut of its predicted logits, adjusted by the command's bias and penalties, otherwise.
	async #select(forward: BatchForwardInterface, command: SelectCommand): Promise<SelectResult> {
		if (isSelectForward(forward)) return forward.select(command)
		const { sequence, past, limit, check } = command
		if (!Number.isInteger(limit) || limit < 1 || limit > PASS_SELECT_LIMIT) {
			throw new InferError(
				`The forward worker selects from 1 to ${PASS_SELECT_LIMIT} candidates; it received ${renderNumber(limit)}.`,
				{ code: 'ARGUMENT', context: { limit } },
			)
		}
		checkSelectAdjustment(command)
		const rows = countSequenceRows(sequence)
		if (rows <= past) {
			throw new InferError(
				`The forward worker runs at least one row after the ${past} its caches hold; the sequence holds ${rows}.`,
				{ code: 'ARGUMENT', context: { past, rows } },
			)
		}
		const vocabulary = this.#architecture?.vocabulary
		const bitset = command.bitset
		if (bitset !== undefined && vocabulary !== undefined) {
			const needed = Math.ceil(vocabulary / 32)
			if (!(bitset instanceof Uint32Array) || bitset.length < needed) {
				throw new InferError(
					`A selection bitset needs at least ${needed} words for a ${vocabulary}-token vocabulary.`,
					{
						code: 'ARGUMENT',
						context: { words: bitset instanceof Uint32Array ? bitset.length : 0, needed },
					},
				)
			}
		}
		const raw = await forward.predict({ sequence, past, check })
		const masked =
			bitset === undefined
				? raw
				: Float32Array.from(raw, (value, id) =>
						(((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0 ? Number.NEGATIVE_INFINITY : value,
					)
		return this.#pick(adjustSelectLogits(masked, command), limit)
	}

	// Decodes greedy tokens: the forward's own advance where it has one, and one predicted row per
	// token otherwise.
	async #advance(forward: BatchForwardInterface, command: AdvanceCommand): Promise<AdvanceResult> {
		if (isSelectForward(forward) && forward.advance !== undefined) return forward.advance(command)
		const { sequence, past, count, check } = command
		if (!Number.isInteger(count) || count < 1 || count > PASS_ADVANCE_LIMIT) {
			throw new InferError(
				`The forward worker advances from 1 to ${PASS_ADVANCE_LIMIT} tokens; it received ${renderNumber(count)}.`,
				{ code: 'ARGUMENT', context: { count } },
			)
		}
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
				`The forward worker runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		const limit = this.#limit
		if (limit !== undefined && totalRows + count - 1 > limit) {
			throw new InferError(
				`The forward worker cannot advance ${count} tokens past row ${totalRows} beyond the limit of ${limit}.`,
				{ code: 'ARGUMENT', context: { count, totalRows, limit } },
			)
		}
		const running = [...sequence]
		const ids = new Uint32Array(count)
		const logits = new Float32Array(count)
		for (let step = 0; step < count; step += 1) {
			const stepLogits = await forward.predict({
				sequence: running,
				past: step === 0 ? past : totalRows + step - 1,
				check,
			})
			const winner = computeTopK(stepLogits, 1)[0] ?? 0
			ids[step] = winner
			logits[step] = stepLogits[winner] ?? 0
			running.push(winner)
		}
		return { ids, logits }
	}

	// Verifies a round: the forward's own round, with a top-k cut of each row's logits where the
	// command asks for a selection and the forward returns none.
	async #verify(forward: BatchForwardInterface, command: RoundCommand): Promise<RoundResult> {
		if (forward.verify === undefined) throw this.#unsupported('verify')
		const { selection } = command
		if (
			selection !== undefined &&
			(!Number.isInteger(selection) || selection < 1 || selection > PASS_SELECT_LIMIT)
		) {
			throw new InferError(
				`The forward worker verifies with 1 to ${PASS_SELECT_LIMIT} selected candidates; it received ${renderNumber(selection)}.`,
				{ code: 'ARGUMENT', context: { selection } },
			)
		}
		const result = await forward.verify(command)
		if (selection === undefined || result.selections !== undefined) return result
		const selections = result.logits.map((row) => this.#pick(row, selection))
		return { ...result, selections }
	}

	// Cuts a row of logits to its top `limit` candidates, highest logit first.
	#pick(row: Float32Array, limit: number): SelectResult {
		const order = computeTopK(row, Math.min(limit, row.length))
		const ids = new Uint32Array(order.length)
		ids.set(order)
		const logits = Float32Array.from(order, (id) => row[id] ?? 0)
		return { ids, logits }
	}

	// Refuses a descriptor that names an architecture family outside the registry, keeping the family.
	#family(raw: unknown): void {
		if (isRecord(raw) && 'family' in raw && !keyOf(ARCHITECTURE_FAMILIES)(raw.family)) {
			throw new InferError('The forward worker received a descriptor of an unknown family.', {
				code: 'ARGUMENT',
				context: { family: String(raw.family) },
			})
		}
	}

	// Records an adapter as most recently used, evicting oldest inactive entries past `#adapterLimit`.
	#keepAdapter(adapter: AdapterInterface): void {
		this.#adapters.delete(adapter.digest)
		this.#adapters.set(adapter.digest, adapter)
		while (this.#adapters.size > this.#adapterLimit) {
			const victim = Array.from(this.#adapters.keys()).find((key) => key !== this.#adapter?.digest)
			if (victim === undefined) break
			this.#adapters.delete(victim)
		}
	}

	// Applies, rescales, or clears the forward's adapter: a full descriptor binds an adapter, a
	// digest and a scale rebind or rescale a pooled adapter the worker holds, and an empty record clears it.
	async #adapt(forward: BatchForwardInterface, input: unknown): Promise<void> {
		if (forward.adapt === undefined) throw this.#unsupported('adapt')
		if (isRecord(input) && Object.hasOwn(input, 'adapter')) {
			this.#family(input.adapter)
			const { adapter, scale } = this.#read(
				input,
				recordOf({ adapter: isAdapterOptions, scale: isNumber }, ['scale']),
				'adapt',
			)
			const next = new Adapter(adapter)
			await forward.adapt({ adapter: next, ...(scale === undefined ? {} : { scale }) })
			if (this.#bindingLimit <= 1) {
				this.#pages.clear()
				this.#deltas.clear()
			}
			const resolved = scale === undefined || scale === next.scale ? next : next.scaled(scale)
			this.#adapter = resolved
			this.#keepAdapter(resolved)
			return
		}
		if (isRecord(input) && Object.hasOwn(input, 'digest')) {
			const { digest, scale } = this.#read(
				input,
				recordOf({ digest: isString, scale: isNumber }),
				'adapt',
			)
			const target = this.#adapters.get(digest)
			if (target === undefined) {
				throw new InferError('The forward worker holds no adapter of the digest to rescale.', {
					code: 'BINDING',
					context: {
						digest,
						...(this.#adapter === undefined ? {} : { active: this.#adapter.digest }),
					},
				})
			}
			await forward.adapt({ adapter: target, scale })
			if (this.#bindingLimit <= 1) {
				this.#pages.clear()
				this.#deltas.clear()
			}
			const resolved = target.scale === scale ? target : target.scaled(scale)
			this.#adapter = resolved
			this.#keepAdapter(resolved)
			return
		}
		this.#read(input, recordOf({}), 'adapt')
		await forward.adapt({})
		if (this.#bindingLimit <= 1) {
			this.#pages.clear()
			this.#deltas.clear()
		}
		this.#adapter = undefined
		if (this.#adapterLimit <= 1) this.#adapters.clear()
	}

	// Runs one batch iteration over the page rows and delta slots the worker keeps, packs the rows
	// and states it wrote, and evicts as the port forward does.
	async #batch(
		forward: BatchForwardInterface,
		input: unknown,
		check: () => void,
		fresh: Map<Digest, ImageEmbedding>,
	): Promise<ForwardBatchValue> {
		const architecture = this.#architecture
		const { spans } = this.#read(input, recordOf({ spans: isArray }), 'batch')
		if (architecture === undefined) throw this.#malformed('batch')
		const mixers = computeMixers(architecture)
		const layers = mixers.filter((mixer) => mixer === 'attention').length
		const blocks = mixers.filter((mixer) => mixer === 'delta').length
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const activePages = new Set<number>()
		const activeDeltas = new Set<number>()
		const spanShape = recordOf(
			{
				entries: isArray,
				past: isNumber,
				positions: isArray,
				pages: isArray,
				readout: isBoolean,
				writeback: isBoolean,
				selection: isNumber,
				bitset: isUint32Array,
				delta: isRecord,
			},
			['writeback', 'selection', 'bitset', 'delta'],
		)
		const pageShape = recordOf(
			{
				id: isNumber,
				format: isCacheFormat,
				block: isNumber,
				stride: isNumber,
				bytes: isNumber,
				buffer: isArrayBuffer,
			},
			['buffer'],
		)
		const deltaShape = recordOf({ id: isNumber, state: isDeltaState }, ['state'])
		const built = spans.map((raw): BatchSpan => {
			const span = this.#read(raw, spanShape, 'batch')
			const pages = span.pages.map((item): BatchPage => {
				const page = this.#read(item, pageShape, 'batch')
				const known = this.#pages.get(page.id)
				const { id, format, block, stride } = page
				const resolved =
					page.buffer === undefined && known !== undefined
						? known
						: { id, format, block, stride, buffer: page.buffer ?? new ArrayBuffer(page.bytes) }
				activePages.add(id)
				this.#pages.delete(id)
				this.#pages.set(id, resolved)
				return resolved
			})
			const positions = span.positions.map((item): RotaryPosition => {
				if (isArray(item) && isNumber(item[0]) && isNumber(item[1]) && isNumber(item[2])) {
					return [item[0], item[1], item[2]]
				}
				throw this.#malformed('batch')
			})
			const base = {
				entries: this.#resolve(span.entries, fresh, 'batch'),
				past: span.past,
				positions,
				pages,
				readout: span.readout,
				...(span.writeback === undefined ? {} : { writeback: span.writeback }),
				...(span.selection === undefined ? {} : { selection: span.selection }),
				...(span.bitset === undefined ? {} : { bitset: span.bitset }),
			}
			if (span.delta === undefined) return base
			const spec = this.#read(span.delta, deltaShape, 'batch')
			const known = this.#deltas.get(spec.id)
			// A recycled slot a cold span opens without an upload starts from zeros, so no state of an
			// earlier sequence leaks in; a slot an earlier span of this batch holds keeps its state.
			const recycled =
				known !== undefined &&
				!activeDeltas.has(spec.id) &&
				spec.state === undefined &&
				span.past === 0
			for (const array of recycled ? [...known.windows, ...known.matrices] : []) array.fill(0)
			const delta =
				known === undefined
					? {
							past: span.past,
							windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
							matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
						}
					: recycled
						? { past: 0, windows: known.windows, matrices: known.matrices }
						: known
			activeDeltas.add(spec.id)
			this.#deltas.delete(spec.id)
			this.#deltas.set(spec.id, delta)
			for (const [index, window] of (spec.state?.windows ?? []).entries()) {
				delta.windows[index]?.set(window)
			}
			for (const [index, matrix] of (spec.state?.matrices ?? []).entries()) {
				delta.matrices[index]?.set(matrix)
			}
			return { ...base, delta }
		})
		const rows = built.map((span) => countSequenceRows(span.entries))
		// A batch that rejects may leave any delta slot it ran half written, so the worker forgets every
		// active slot, as the port forward does, and the next span over that state uploads it again.
		const result = await forward.batch({ spans: built, check }).catch((error: unknown) => {
			for (const id of activeDeltas) this.#deltas.delete(id)
			throw error
		})
		const pages = built.map((span, index) =>
			span.writeback === false
				? new Uint8Array(0)
				: extractBatchPageRows(span.pages, layers, span.past, rows[index] ?? 0),
		)
		const deltas = built.map((span, index) =>
			span.delta === undefined || span.writeback === false
				? undefined
				: {
						past: span.past + (rows[index] ?? 0),
						windows: span.delta.windows.map((window) => window.slice()),
						matrices: span.delta.matrices.map((matrix) => matrix.slice()),
					},
		)
		const evictedDeltas: number[] = []
		if (this.#pages.size > 1024) {
			for (const id of this.#pages.keys()) {
				if (this.#pages.size <= 512) break
				if (!activePages.has(id)) this.#pages.delete(id)
			}
			for (const id of this.#deltas.keys()) {
				if (activeDeltas.has(id)) continue
				this.#deltas.delete(id)
				evictedDeltas.push(id)
			}
		} else if (this.#deltas.size > 64) {
			for (const id of this.#deltas.keys()) {
				if (this.#deltas.size <= 32) break
				if (activeDeltas.has(id)) continue
				this.#deltas.delete(id)
				evictedDeltas.push(id)
			}
		}
		const value = { logits: result.logits, pages, deltas, evictedDeltas }
		return result.selections === undefined ? value : { ...value, selections: result.selections }
	}

	// Resolves a wire sequence: a token id as it stands, an image in full as itself, recorded for the
	// cache, and an image reference from the cache or from this request's own images.
	#resolve(
		raw: readonly unknown[],
		fresh: Map<Digest, ImageEmbedding>,
		command: ForwardCommand,
	): SequenceEntry[] {
		const grid = recordOf({ width: isNumber, height: isNumber, columns: isNumber, rows: isNumber })
		const full = recordOf({ grid, values: isFloat32Array, digest: isString })
		const reference = recordOf({ grid, digest: isString })
		return raw.map((entry): SequenceEntry => {
			if (isNumber(entry)) return entry
			if (full(entry)) {
				fresh.set(entry.digest, entry)
				return entry
			}
			const image = reference(entry)
				? (this.#images.get(entry.digest) ?? fresh.get(entry.digest))
				: undefined
			if (image === undefined) throw this.#malformed(command)
			return image
		})
	}

	// Creates a request's stop check: it posts the rung's progress reply, then throws on a destroy, an
	// abort request naming the request, or the request's id in the shared stop slot.
	#check(id: number): () => void {
		return () => {
			this.#port.postMessage({ id, outcome: this.#progress })
			if (this.#destroyed) {
				throw new InferError('The forward worker has been destroyed.', { code: 'DESTROYED' })
			}
			const stopped = this.#stop !== undefined && Atomics.load(this.#stop, 0) === id
			if (stopped || this.#aborted.has(id)) {
				throw new InferError('The forward was stopped at its caller check.', { code: 'ABORT' })
			}
		}
	}

	// Narrows a request's input by its command's shape, refusing any other with the ARGUMENT code.
	#read<T>(input: unknown, guard: (value: unknown) => value is T, command: ForwardCommand): T {
		if (guard(input)) return input
		throw this.#malformed(command)
	}

	// Builds the refusal of an input outside a command's shape.
	#malformed(command: ForwardCommand): InferError {
		return new InferError(`The forward worker received a malformed ${command} request.`, {
			code: 'ARGUMENT',
			context: { command },
		})
	}

	// Builds the refusal of a command the rung's forward does not run.
	#unsupported(command: ForwardCommand): InferError {
		return new InferError(`The forward worker's forward does not run ${command}.`, {
			code: 'UNSUPPORTED',
			context: { command },
		})
	}

	// Reads a failure as a fault a structured clone carries: an infer error keeps its code, message,
	// and cloneable context, and any other value crosses with the THREAD code.
	#fault(error: unknown): ForwardFault {
		if (!isInferError(error)) {
			const message = error instanceof Error ? error.message : String(error)
			return { code: 'THREAD', message }
		}
		const { code, message, context } = error
		if (context === undefined) return { code, message }
		const cloneable = holds(() => {
			structuredClone(context)
			return true
		})
		return cloneable ? { code, message, context } : { code, message }
	}

	// Destroys the forward and its executor, and forgets every page, delta slot, and image it held.
	async #release(): Promise<void> {
		const forward = this.#forward
		const executor = this.#executor
		this.#forward = undefined
		this.#executor = undefined
		this.#limit = undefined
		this.#adapter = undefined
		this.#adapters.clear()
		this.#pages.clear()
		this.#deltas.clear()
		this.#images.clear()
		try {
			await forward?.destroy()
		} finally {
			await executor?.destroy()
		}
	}
}
