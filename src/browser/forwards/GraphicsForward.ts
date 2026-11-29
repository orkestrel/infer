import type {
	DeviceLimits,
	EmbedCommand,
	ExecutorContext,
	ForwardInterface,
	ForwardOptions,
	MemoryLayout,
	PassBinding,
	PassDispatch,
	PassPlanInput,
	PredictCommand,
	WeightLayout,
} from '@src/core'
import {
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassWeights,
	buildPoolPass,
	checkDestroyed,
	computeMemoryLayout,
	LearnError,
	planPasses,
	resolvePassShader,
} from '@src/core'
import { PASS_USAGE } from '../constants.js'
import {
	buildPassUniforms,
	createPassBuffer,
	createPassPipeline,
	encodePass,
	readDeviceLimits,
} from '../helpers.js'

/**
 * Runs a backbone's whole forward pass on a WebGPU device, with one submission and one readback per
 * command: the graphics half of the forward seam.
 *
 * @remarks
 * The forward holds two device buffers, as `planPasses` lays them out: the state, the kernel
 * memory's bytes before its weights, which starts as zeros and keeps every block's caches between
 * commands; and the weights, `buildPassWeights`' copy of the context memory's weights, each matrix
 * in its file's format, so no matrix widens on the device. Each command writes its rows' token ids,
 * encodes the planned passes and its readout in one compute pass, copies the readout into a mapped
 * buffer in the same submission, and reads it back once. `embed` stops after `depth` blocks and pools
 * the final-normalized rows through a `pool` pass. `predict` final-normalizes the last row and
 * multiplies it by the tied embedding. The device decodes each block and multiplies by unrounded
 * activations, so a result sits within a bound of the CPU half's and no claim on it is a bit claim.
 *
 * The forward runs no rounds, so `verify`, `prefill`, and `restore` are absent, and a backbone over
 * it refuses `verify` and a generation with a drafter with the `UNSUPPORTED` code. It writes token
 * ids alone, and rejects a sequence that holds an image embedding with the `ARGUMENT` code. It calls
 * a command's `check` before it submits and after it reads back, since one submission cannot stop
 * partway, so an abort during the submission rejects once the readback ends. A device that reports a
 * validation or an out-of-memory error, or a readback the device cannot map, rejects the command
 * with the `DEVICE` code. The forward trusts its commands as the backbone admits them and runs one at
 * a time, as the backbone sends them. It owns `device`, which `destroy` destroys with both buffers;
 * every later command rejects with the `DESTROYED` code. The constructor writes the weights to the
 * device without awaiting it; `createGraphicsForward` awaits that write and refuses a device that
 * reports an error.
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
	readonly #limits: DeviceLimits
	readonly #layout: MemoryLayout
	readonly #buffers: readonly [state: GPUBuffer, weights: GPUBuffer]
	readonly #pipelines = new Map<string, Promise<GPUComputePipeline>>()
	#destroyed = false

	/**
	 * Creates the graphics half of the forward seam over a device, and writes the base's weights to it.
	 *
	 * @remarks
	 * Thrown with the `DEVICE` code when the device's limits cannot hold the plan's buffers or its
	 * state binding.
	 *
	 * @param device - The device the forward runs on, which the forward then owns
	 * @param options - The context whose memory holds the base's weights, and where they sit in it
	 */
	constructor(device: GPUDevice, options: ForwardOptions) {
		const { context, weights } = options
		this.#device = device
		this.#context = context
		this.#weights = weights
		this.#limits = readDeviceLimits(device.limits)
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		const input = this.#input(1, 0, 0)
		const [state = 0, stored = 0] = planPasses(input).buffers
		const bytes = buildPassWeights(new Uint8Array(context.memory.buffer), input)
		this.#buffers = [createPassBuffer(device, state), createPassBuffer(device, stored)]
		device.queue.writeBuffer(this.#buffers[1], 0, bytes)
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
		const { passes } = planPasses(this.#input(tokens.length, 0, depth))
		const pool = buildPoolPass(this.#limits, this.#state(), this.#weights.norm - base, {
			source: activations + residual,
			count: tokens.length,
			width: dimension,
			epsilon,
			destination: activations + normed,
		})
		return this.#run(tokens, [...passes, pool], activations + normed, dimension, check)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and projects its last row.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code when the sequence holds an image embedding.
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
		const { embedding, norm } = this.#weights
		const count = tokens.length - past
		const state = this.#state()
		const { passes } = planPasses(this.#input(count, past, layers))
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
				{ ...embedding, offset: embedding.offset - base },
				{
					columns: dimension,
					count: 1,
					source: activations + normed,
					destination: { offset: activations + logits, stride: vocabulary },
				},
			),
		]
		return this.#run(
			tokens.slice(past),
			[...passes, ...readout],
			activations + logits,
			vocabulary,
			check,
		)
	}

	/** Destroys both device buffers and the device, so every later command rejects; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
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

	// Writes the rows' token ids, runs the passes in one compute pass, and reads `length` state
	// elements from `offset` back in the same submission, checking before it submits and after it
	// reads back.
	async #run(
		ids: readonly number[],
		passes: readonly PassDispatch[],
		offset: number,
		length: number,
		check: () => void,
	): Promise<Float32Array<ArrayBuffer>> {
		const device = this.#device
		const [state] = this.#buffers
		const encoded = await Promise.all(
			passes.map(async (pass) => [pass, await this.#pipeline(pass)] as const),
		)
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const [values, stride] = buildPassUniforms(
			passes,
			device.limits.minUniformBufferOffsetAlignment,
		)
		const uniform = device.createBuffer({
			size: Math.max(values.byteLength, 16),
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const staging = device.createBuffer({
			size: 4 * length,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		device.queue.writeBuffer(uniform, 0, values)
		device.queue.writeBuffer(
			state,
			4 * (this.#layout.activations + this.#layout.normed),
			Uint32Array.from(ids),
		)
		const encoder = device.createCommandEncoder()
		const compute = encoder.beginComputePass()
		for (const [index, [pass, pipeline]] of encoded.entries()) {
			encodePass(device, compute, this.#buffers, pass, pipeline, {
				buffer: uniform,
				offset: index * stride,
				size: stride,
			})
		}
		compute.end()
		encoder.copyBufferToBuffer(state, 4 * offset, staging, 0, 4 * length)
		device.queue.submit([encoder.finish()])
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
		staging.destroy()
		uniform.destroy()
		const error = invalid ?? exhausted
		if (error !== null || !readable) {
			throw new LearnError(
				`The graphics device refused the forward: ${error?.message ?? 'its readback could not be mapped'}.`,
				{ code: 'DEVICE', context: { passes: passes.length }, cause: error ?? refusal },
			)
		}
		check()
		return result
	}
}
