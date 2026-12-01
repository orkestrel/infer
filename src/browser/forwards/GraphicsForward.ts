import type {
	AdaptCommand,
	AdapterInterface,
	DeviceLimits,
	Digest,
	EmbedCommand,
	ExecutorContext,
	ForwardInterface,
	MemoryLayout,
	PassBinding,
	PassDispatch,
	PassPlanInput,
	PredictCommand,
	WeightLayout,
} from '@src/core'
import type { GraphicsForwardOptions } from '../types.js'
import { isFiniteNumber } from '@orkestrel/contract'
import {
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassAdapter,
	buildPassWeights,
	buildPoolPass,
	checkAdapterBinding,
	checkCount,
	checkDestroyed,
	computeMemoryLayout,
	computePassAdapterLayout,
	computePassSubmissions,
	computeRowPasses,
	LearnError,
	planPasses,
	renderNumber,
	resolvePassShader,
	yieldTurn,
} from '@src/core'
import { FORWARD_CHUNK, FORWARD_TAPER, PASS_USAGE } from '../constants.js'
import {
	buildPassUniforms,
	createPassBuffer,
	createPassPipeline,
	encodePass,
	readDeviceLimits,
} from '../helpers.js'

/**
 * Runs a backbone's whole forward pass on a WebGPU device, in submissions of a bounded size with one
 * readback per command: the graphics half of the forward seam.
 *
 * @remarks
 * The forward holds two device buffers, as `planPasses` lays them out: the state, the kernel
 * memory's bytes before its weights, which starts as zeros and keeps every block's caches between
 * commands; and the weights, `buildPassWeights`' copy of the context memory's weights, each matrix
 * in its file's format, so no matrix widens on the device. A `predict` runs its rows in passes of at
 * most the options' `chunk` rows, shorter as the cache grows by the options' `taper`, as
 * `computeRowPasses` splits them, each through every block before the next starts, and an `embed`
 * runs its rows in one pass. Each pass writes its rows' token ids and submits its planned passes in
 * the groups `computePassSubmissions` makes, at most `chunk` row-blocks a submission for a pass of at
 * most `chunk` rows, and one block a submission for a longer `embed`; the embedding rows ride in a
 * pass's first submission, and the readout and its copy into a mapped buffer in the
 * command's last, which the command reads back once. `embed` stops after `depth` blocks and pools
 * the final-normalized rows through a `pool` pass. `predict` final-normalizes the last row and
 * multiplies it by the tied embedding. The device decodes each block and multiplies by unrounded
 * activations, so a result sits within a bound of the CPU half's and no claim on it is a bit claim.
 *
 * The forward runs no rounds, so `verify`, `prefill`, and `restore` are absent, and a backbone over
 * it refuses `verify` and a generation with a drafter with the `UNSUPPORTED` code. It writes token
 * ids alone, and rejects a sequence that holds an image embedding with the `ARGUMENT` code. A pass
 * it has submitted cannot stop partway, so it calls a command's `check` before each pass, after the
 * device has finished the pass before, and after it reads back: an abort rejects at the next pass or
 * after the readback ends. A device that reports a validation or an out-of-memory error, or a
 * readback the device cannot map, rejects the command with the `DEVICE` code, whose message and
 * `context` name the device's loss when the device was lost. It reads the loss one host task after
 * the readback fails, so a loss the device reports after that task, as a loss from the graphics
 * process can be, leaves the refusal without it: a recorded limit. The forward trusts its commands
 * as the backbone admits them and runs one at a time, as the backbone sends them. It owns `device`,
 * which `destroy` destroys with both buffers; every later command rejects with the `DESTROYED` code. The
 * constructor writes the weights to the device without awaiting it; `createGraphicsForward` awaits
 * that write and refuses a device that reports an error.
 *
 * @example
 * ```ts
 * const adapter = await navigator.gpu.requestAdapter()
 * const forward = new GraphicsForward(await adapter.requestDevice(), { context, weights })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * logits.length === context.architecture.vocabulary // true
 * await forward.destroy()
 * ```
 */
export class GraphicsForward implements ForwardInterface {
	readonly #device: GPUDevice
	readonly #context: ExecutorContext
	readonly #weights: WeightLayout
	readonly #chunk: number
	readonly #taper: number
	readonly #limits: DeviceLimits
	readonly #layout: MemoryLayout
	readonly #buffers: readonly [state: GPUBuffer, weights: GPUBuffer]
	readonly #pipelines = new Map<string, Promise<GPUComputePipeline>>()
	#adapter: AdapterInterface | undefined
	#adapterBuffer: GPUBuffer | undefined
	#adapterDigest: Digest | undefined
	#destroyed = false

	/**
	 * Creates the graphics half of the forward seam over a device, and writes the base's weights
	 * (and optional initial LoRA adapter weights) to it.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code for a `chunk` or a `taper` that is no positive integer or an
	 * adapter with a non-finite scale, with the `BINDING` code when an initial adapter does not fit
	 * the architecture, and with the `DEVICE` code when the device's limits cannot hold the plan's
	 * buffers or bindings.
	 *
	 * @param device - The device the forward runs on, which the forward then owns
	 * @param options - The context whose memory holds the base's weights, where they sit in it,
	 * optional initial LoRA adapter, the most rows one pass runs, and the row at which a pass runs
	 * half of them. Default chunk: `FORWARD_CHUNK`; default taper: `FORWARD_TAPER`
	 */
	constructor(device: GPUDevice, options: GraphicsForwardOptions) {
		const { context, weights, adapter, chunk = FORWARD_CHUNK, taper = FORWARD_TAPER } = options
		checkCount(chunk, 'A graphics forward', 'chunk')
		checkCount(taper, 'A graphics forward', 'taper')
		const limits = readDeviceLimits(device.limits)
		if (adapter !== undefined) {
			if (!isFiniteNumber(adapter.scale)) {
				throw new LearnError(
					`A graphics forward adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
					{ code: 'ARGUMENT', context: { scale: adapter.scale } },
				)
			}
			checkAdapterBinding(adapter, context.architecture)
		}
		const adapterLength =
			adapter === undefined
				? undefined
				: computePassAdapterLayout(adapter, context.limit, limits.alignment).length
		if (
			adapterLength !== undefined &&
			(adapterLength > limits.buffer || adapterLength > limits.binding)
		) {
			throw new LearnError(
				`A graphics forward adapter buffer of ${adapterLength} bytes passes the device's limits of ${limits.buffer} and ${limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: adapterLength, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		this.#device = device
		this.#context = context
		this.#weights = weights
		this.#chunk = chunk
		this.#taper = taper
		this.#limits = limits
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		const input = this.#input(1, 0, 0)
		const [state = 0, stored = 0] = planPasses(input).buffers
		const bytes = buildPassWeights(new Uint8Array(context.memory.buffer), input)
		this.#buffers = [createPassBuffer(device, state), createPassBuffer(device, stored)]
		device.queue.writeBuffer(this.#buffers[1], 0, bytes)
		if (adapter !== undefined && adapterLength !== undefined) {
			const adapterBuffer = createPassBuffer(device, adapterLength)
			device.queue.writeBuffer(adapterBuffer, 0, buildPassAdapter(adapter, context.limit, limits))
			this.#adapter = adapter
			this.#adapterBuffer = adapterBuffer
			this.#adapterDigest = adapter.digest
		}
	}

	/**
	 * Runs a state cold through its first `depth` blocks and pools its final-normalized rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { tokens, depth, check } = command
		const { dimension, epsilon } = this.#context.architecture
		const { activations, residual, normed, weights: base } = this.#layout
		const { passes, spans } = planPasses(this.#input(tokens.length, 0, depth))
		const pool = buildPoolPass(this.#limits, this.#state(), this.#weights.norm - base, {
			source: activations + residual,
			count: tokens.length,
			width: dimension,
			epsilon,
			destination: activations + normed,
		})
		return this.#run([[tokens, passes, spans]], [pool], activations + normed, dimension, check)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and projects its last row.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code when the sequence holds an image embedding or no row after
	 * `past`.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, check } = command
		const tokens = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
		if (tokens.length !== sequence.length) {
			throw new LearnError(
				'The graphics forward writes token ids alone; run a sequence that holds an image embedding on the CPU half.',
				{ code: 'ARGUMENT', context: { images: sequence.length - tokens.length } },
			)
		}
		const { dimension, vocabulary, epsilon, layers } = this.#context.architecture
		const { activations, residual, normed, logits, weights: base } = this.#layout
		const { embedding, output, norm } = this.#weights
		const readoutMatrix = output ?? embedding
		if (tokens.length <= past) {
			throw new LearnError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${tokens.length}.`,
				{ code: 'ARGUMENT', context: { past, rows: tokens.length } },
			)
		}
		const rows = computeRowPasses(past, tokens.length, this.#chunk, this.#taper)
		const steps = rows.map(([start, end]) => {
			const { passes, spans } = planPasses(this.#input(end - start, start, layers))
			return [tokens.slice(start, end), passes, spans] as const
		})
		const count = tokens.length - (rows.at(-1)?.[0] ?? past)
		const state = this.#state()
		const readout: readonly PassDispatch[] = [
			buildNormalizePass(this.#limits, state, norm - base, {
				width: dimension,
				epsilon,
				count: 1,
				heads: 1,
				source: {
					offset: activations + residual + (count - 1) * dimension,
					stride: dimension,
					pitch: dimension,
				},
				destination: { offset: activations + normed, stride: dimension, pitch: dimension },
			}),
			...buildMultiplyPasses(
				this.#limits,
				state,
				{ ...readoutMatrix, offset: readoutMatrix.offset - base },
				{
					columns: dimension,
					count: 1,
					source: activations + normed,
					destination: { offset: activations + logits, stride: vocabulary },
				},
			),
		]
		return this.#run(steps, readout, activations + logits, vocabulary, check)
	}

	/**
	 * Attaches, swaps, rescales, or clears the active LoRA adapter in device buffer 2 without
	 * mutating buffer 0 (`state`) or buffer 1 (`weights`).
	 *
	 * @remarks
	 * When `command.adapter` matches the active adapter's digest, updates the scale with zero GPU
	 * buffer allocation or weight re-upload. Clearing (`command.adapter === undefined`) destroys
	 * device buffer 2. Refuses a non-finite scale with the `ARGUMENT` code, a mismatched adapter
	 * with the `BINDING` code, and an adapter buffer that exceeds device limits or fails upload with
	 * the `DEVICE` code without disturbing the previously active adapter.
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
		checkDestroyed(this.#destroyed, 'The graphics forward')
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new LearnError(
				`A graphics forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			this.#adapterBuffer?.destroy()
			this.#adapterBuffer = undefined
			this.#adapterDigest = undefined
			this.#adapter = undefined
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new LearnError(
				`A graphics forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		const resolved = scale === 0 ? 0 : scale
		checkAdapterBinding(command.adapter, this.#context.architecture)
		const nextAdapter =
			resolved === command.adapter.scale ? command.adapter : command.adapter.scaled(resolved)
		if (this.#adapterDigest === command.adapter.digest && this.#adapterBuffer !== undefined) {
			this.#adapter = nextAdapter
			return
		}
		const { length } = computePassAdapterLayout(
			nextAdapter,
			this.#context.limit,
			this.#limits.alignment,
		)
		if (length > this.#limits.buffer || length > this.#limits.binding) {
			throw new LearnError(
				`A graphics forward adapter buffer of ${length} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: length, buffer: this.#limits.buffer, binding: this.#limits.binding },
				},
			)
		}
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const buffer = createPassBuffer(device, length)
		device.queue.writeBuffer(
			buffer,
			0,
			buildPassAdapter(nextAdapter, this.#context.limit, this.#limits),
		)
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			buffer.destroy()
			throw new LearnError(`The graphics device refused the adapter weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		this.#adapterBuffer?.destroy()
		this.#adapterBuffer = buffer
		this.#adapterDigest = nextAdapter.digest
		this.#adapter = nextAdapter
	}

	/** Destroys all device buffers and the device, so every later command rejects; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#adapterBuffer?.destroy()
		this.#adapterBuffer = undefined
		this.#adapterDigest = undefined
		this.#adapter = undefined
		for (const buffer of this.#buffers) buffer.destroy()
		this.#device.destroy()
	}

	// Builds the planner's input for `count` rows into cache rows `past` onward through `depth` blocks.
	#input(count: number, past: number, depth: number): PassPlanInput {
		const { architecture, limit } = this.#context
		return {
			architecture,
			weights: this.#weights,
			limit,
			limits: this.#limits,
			count,
			past,
			depth,
			...(this.#adapter === undefined ? {} : { adapter: this.#adapter }),
		}
	}

	// Builds the state's binding, which every pass binds whole first.
	#state(): PassBinding {
		return { buffer: 0, offset: 0, size: this.#layout.weights }
	}

	// Returns the pipeline that runs a pass, creating it once per source and entry for the forward.
	#pipeline(pass: PassDispatch): Promise<GPUComputePipeline> {
		const [source, entry] = resolvePassShader(pass)
		const key = `${entry}\n${source}`
		const known = this.#pipelines.get(key)
		if (known !== undefined) return known
		const created = createPassPipeline(this.#device, source, entry)
		this.#pipelines.set(key, created)
		return created
	}

	// Runs each pass of rows, its token ids and its planned passes, in its groups of submissions, the
	// readout after the last pass's, and reads `length` state elements from `offset` back once. It
	// checks before the first submission, before each later pass, and after it reads back.
	async #run(
		steps: ReadonlyArray<
			readonly [ids: readonly number[], passes: readonly PassDispatch[], spans: readonly number[]]
		>,
		readout: readonly PassDispatch[],
		offset: number,
		length: number,
		check: () => void,
	): Promise<Float32Array<ArrayBuffer>> {
		const device = this.#device
		const last = steps.length - 1
		const runs = await Promise.all(
			steps.map(async ([ids, planned, spans], index) => {
				const passes = index === last ? [...planned, ...readout] : planned
				const counts = computePassSubmissions(spans, ids.length, this.#chunk)
				return {
					ids,
					passes: await Promise.all(
						passes.map(async (pass) => [pass, await this.#pipeline(pass)] as const),
					),
					counts: index === last ? counts.with(-1, (counts.at(-1) ?? 0) + readout.length) : counts,
				}
			}),
		)
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const alignment = device.limits.minUniformBufferOffsetAlignment
		const prepared = runs.map((run) => {
			const [values, stride] = buildPassUniforms(
				run.passes.map(([pass]) => pass),
				alignment,
			)
			const uniform = device.createBuffer({
				size: Math.max(values.byteLength, 16),
				usage: PASS_USAGE.uniform | PASS_USAGE.destination,
			})
			device.queue.writeBuffer(uniform, 0, values)
			return { ...run, uniform, stride }
		})
		const staging = device.createBuffer({
			size: 4 * length,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		const owned = [staging, ...prepared.map(({ uniform }) => uniform)]
		try {
			await this.#submit(prepared, staging, offset, length, check)
		} catch (cause) {
			await Promise.allSettled([device.popErrorScope(), device.popErrorScope()])
			for (const buffer of owned) buffer.destroy()
			throw cause
		}
		const validation = device.popErrorScope()
		const memory = device.popErrorScope()
		const mapped = staging.mapAsync(PASS_USAGE.map).then(
			() => [true, undefined] as const,
			(cause: unknown) => [false, cause] as const,
		)
		const [invalid, exhausted, [readable, refusal]] = await Promise.all([
			validation,
			memory,
			mapped,
		])
		const result = readable
			? new Float32Array(staging.getMappedRange().slice(0))
			: new Float32Array(0)
		for (const buffer of owned) buffer.destroy()
		const error = invalid ?? exhausted
		if (error !== null || !readable) {
			const lost = await this.#readLoss()
			const named =
				lost === undefined
					? ''
					: `; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}`
			throw new LearnError(
				`The graphics device refused the forward: ${error?.message ?? 'its readback could not be mapped'}${named}.`,
				{
					code: 'DEVICE',
					context: {
						passes: prepared.reduce((sum, run) => sum + run.passes.length, 0),
						...(lost === undefined ? {} : { lost: { reason: lost.reason, message: lost.message } }),
					},
					cause: error ?? refusal,
				},
			)
		}
		check()
		return result
	}

	// Writes each pass of rows' token ids and submits its passes in its groups, awaiting the device and
	// checking before each pass after the first; the command's last submission also copies `length`
	// state elements from `offset` into the staging buffer.
	async #submit(
		runs: ReadonlyArray<{
			readonly ids: readonly number[]
			readonly passes: ReadonlyArray<readonly [pass: PassDispatch, pipeline: GPUComputePipeline]>
			readonly counts: readonly number[]
			readonly uniform: GPUBuffer
			readonly stride: number
		}>,
		staging: GPUBuffer,
		offset: number,
		length: number,
		check: () => void,
	): Promise<void> {
		const device = this.#device
		const [state] = this.#buffers
		const buffers =
			this.#adapterBuffer === undefined ? this.#buffers : [...this.#buffers, this.#adapterBuffer]
		const { activations, normed } = this.#layout
		const last = runs.length - 1
		for (const [index, { ids, passes, counts, uniform, stride }] of runs.entries()) {
			if (index > 0) {
				await device.queue.onSubmittedWorkDone()
				check()
				checkDestroyed(this.#destroyed, 'The forward')
			}
			device.queue.writeBuffer(state, 4 * (activations + normed), Uint32Array.from(ids))
			const groups = counts.map(
				(size, group) =>
					[counts.slice(0, group).reduce((sum, count) => sum + count, 0), size] as const,
			)
			for (const [group, [start, size]] of groups.entries()) {
				const encoder = device.createCommandEncoder()
				const compute = encoder.beginComputePass()
				for (const [slot, [pass, pipeline]] of passes.slice(start, start + size).entries()) {
					encodePass(device, compute, buffers, pass, pipeline, {
						buffer: uniform,
						offset: (start + slot) * stride,
						size: stride,
					})
				}
				compute.end()
				if (index === last && group === groups.length - 1) {
					encoder.copyBufferToBuffer(state, 4 * offset, staging, 0, 4 * length)
				}
				device.queue.submit([encoder.finish()])
			}
		}
	}

	// Returns how the device was lost, when it is lost by the time the host's queued tasks have run.
	async #readLoss(): Promise<GPUDeviceLostInfo | undefined> {
		await yieldTurn()
		return Promise.race([this.#device.lost, undefined])
	}
}
