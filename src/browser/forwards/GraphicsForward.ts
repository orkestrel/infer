import type {
	AdaptCommand,
	AdapterInterface,
	AttentionCache,
	CacheState,
	DeltaCache,
	DeltaState,
	DeviceLimits,
	Digest,
	EmbedCommand,
	ExecutorContext,
	LoadCommand,
	MemoryLayout,
	PassBinding,
	PassDispatch,
	PassPlanInput,
	PassSectionLayout,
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
	SectionInterface,
	SelectCommand,
	SelectForwardInterface,
	SelectResult,
	SequenceEntry,
	ShaderFeatures,
	ShiftCommand,
	WeightLayout,
} from '@src/core'
import type { GraphicsForwardOptions } from '../types.js'
import { isFiniteNumber } from '@orkestrel/contract'
import {
	alignOffset,
	BACKWARD_PASS_SOURCES,
	buildConvolvePass,
	buildDecayPass,
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassAdapter,
	buildPassBinding,
	buildPassSection,
	buildPassWeights,
	buildPoolPass,
	buildRecurPass,
	buildRotatePass,
	buildSelectPasses,
	buildSigmoidPass,
	buildUnitPass,
	checkAdapterBinding,
	checkCount,
	checkDestroyed,
	checkSectionBinding,
	compilePassShader,
	computeChannels,
	computeDeltaProjection,
	computeMemoryLayout,
	computePassAdapterLayout,
	computePassGroups,
	computePassSectionLayout,
	computePassSubmissions,
	computePassTable,
	computeRotaryAxes,
	computeRotarySlice,
	computeRotaryTable,
	computeRowPasses,
	CONVOLUTION_TAPS,
	countSequenceRows,
	FRAME_SLICE_MS,
	LearnError,
	PASS_GEMM_MIN,
	PASS_GEMM_TILE,
	PASS_SELECT_LIMIT,
	planPasses,
	readEmbeddingRow,
	renderNumber,
	resolvePassShader,
	ROUND_ROWS,
	VOCABULARY_STRIP,
	yieldFrame,
	yieldTurn,
} from '@src/core'
import { FORWARD_CHUNK, FORWARD_TAPER, PASS_USAGE } from '../constants.js'
import {
	buildPassUniforms,
	createPassBuffer,
	createPassPipeline,
	readDeviceLimits,
	readShaderFeatures,
} from '../helpers.js'

/**
 * Runs a backbone's whole forward pass on a WebGPU device with persistent uniform slabs, cached
 * bind groups, ping-pong staging buffers, GPU top-k selection, feature-gated `subgroups` and
 * `shader-f16` acceleration, and full feature parity (`save`/`load`/`shift`, `prefill`/`verify`/
 * `restore`, `score`, `prefixes`, `section`, and image-embedding `predict`).
 *
 * @remarks
 * Buffer 0 holds the state (activation rows, attention KV caches, and delta caches); buffer 1 holds
 * immutable repacked base weights and the rotary table; buffer 2 holds optional LoRA adapter
 * weights and rank scratch; buffer 3 (or 2 when no adapter is bound) holds optional full-rank
 * `Section` replacement tensors. Steady-state decode reuses persistent uniform, staging, and bind
 * group caches with zero per-token `createBuffer` calls. `select` runs two-pass GPU argmax (`8` B
 * readback) or top-k (`<= 512` B readback) preserving exact lowest-token-id tie order.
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
export class GraphicsForward implements SelectForwardInterface {
	readonly #device: GPUDevice
	readonly #context: ExecutorContext
	readonly #weights: WeightLayout
	readonly #chunk: number
	readonly #taper: number
	readonly #limits: DeviceLimits
	readonly #features: ShaderFeatures
	readonly #layout: MemoryLayout
	readonly #rotaryTable: Float64Array
	readonly #rotaryAxes: readonly number[]
	readonly #buffers: readonly [state: GPUBuffer, weights: GPUBuffer]
	readonly #pipelines = new Map<string, Promise<GPUComputePipeline>>()
	readonly #storageBindGroups = new Map<string, GPUBindGroup>()
	readonly #uniformBindGroups = new Map<string, GPUBindGroup>()
	#uniformBuffer: GPUBuffer
	#uniformCapacity: number
	#uniformEpoch = 0
	#stagingBuffers: readonly [GPUBuffer, GPUBuffer]
	#stagingCapacity: number
	#stagingSlot = 0
	#bufferEpoch = 0
	#adapter: AdapterInterface | undefined
	#adapterBuffer: GPUBuffer | undefined
	#adapterDigest: Digest | undefined
	#patch: SectionInterface | undefined
	#sectionBuffer: GPUBuffer | undefined
	#sectionLayout: PassSectionLayout | undefined
	#roundBuffer: GPUBuffer | undefined
	#rotaryOverrideBuffer: GPUBuffer | undefined
	#rotaryOverrideCapacity = 0
	#scoreAccumBuffer: GPUBuffer | undefined
	#scoreAccumCapacity = 0
	#scoreTokenBuffer: GPUBuffer | undefined
	#scoreTokenCapacity = 0
	#destroyed = false

	/**
	 * Creates the graphics half of the forward seam over a device, allocates persistent uniform and
	 * ping-pong staging buffers, and writes immutable base weights (plus optional adapter/section).
	 *
	 * @param device - The device the forward runs on, which the forward then owns
	 * @param options - Context, base weights, optional adapter/patch, chunk/taper, and feature overrides
	 */
	constructor(device: GPUDevice, options: GraphicsForwardOptions) {
		const {
			context,
			weights,
			adapter,
			patch,
			chunk = FORWARD_CHUNK,
			taper = FORWARD_TAPER,
			features,
		} = options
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
		if (patch !== undefined) {
			checkSectionBinding(patch, context.architecture)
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
		const sectionLayout =
			patch === undefined ? undefined : computePassSectionLayout(patch, limits.alignment)
		if (
			sectionLayout !== undefined &&
			(sectionLayout.length > limits.buffer || sectionLayout.length > limits.binding)
		) {
			throw new LearnError(
				`A graphics forward section buffer of ${sectionLayout.length} bytes passes the device's limits of ${limits.buffer} and ${limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: sectionLayout.length, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		this.#device = device
		this.#context = context
		this.#weights = weights
		this.#chunk = chunk
		this.#taper = taper
		this.#limits = limits
		this.#features = readShaderFeatures(device, context.strict, features)
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#rotaryTable = computeRotaryTable(context.architecture, context.limit)
		this.#rotaryAxes = computeRotaryAxes(context.architecture)
		const input = this.#input(1, 0, 0)
		const [state = 0, stored = 0] = planPasses(input).buffers
		const bytes = buildPassWeights(new Uint8Array(context.memory.buffer), input)
		this.#buffers = [createPassBuffer(device, state), createPassBuffer(device, stored)]
		device.queue.writeBuffer(this.#buffers[1], 0, bytes)
		const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
		const initialUniformBytes = Math.max(
			256 * uniformAlignment,
			(context.architecture.layers * 36 + 32) * uniformAlignment,
		)
		this.#uniformCapacity = initialUniformBytes
		this.#uniformBuffer = device.createBuffer({
			size: initialUniformBytes,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const initialStagingBytes = alignOffset(
			Math.max(4 * context.architecture.vocabulary, 4 * context.architecture.dimension, 4096),
			16,
		)
		this.#stagingCapacity = initialStagingBytes
		this.#stagingBuffers = [
			device.createBuffer({
				size: initialStagingBytes,
				usage: PASS_USAGE.read | PASS_USAGE.destination,
			}),
			device.createBuffer({
				size: initialStagingBytes,
				usage: PASS_USAGE.read | PASS_USAGE.destination,
			}),
		]
		if (adapter !== undefined && adapterLength !== undefined) {
			const adapterBuffer = createPassBuffer(device, adapterLength)
			device.queue.writeBuffer(adapterBuffer, 0, buildPassAdapter(adapter, context.limit, limits))
			this.#adapter = adapter
			this.#adapterBuffer = adapterBuffer
			this.#adapterDigest = adapter.digest
		}
		if (patch !== undefined && sectionLayout !== undefined) {
			const sectionBuffer = createPassBuffer(device, sectionLayout.length)
			device.queue.writeBuffer(sectionBuffer, 0, buildPassSection(patch, limits))
			this.#patch = patch
			this.#sectionBuffer = sectionBuffer
			this.#sectionLayout = sectionLayout
		}
	}

	/** Holds the active optional WGSL shader feature flags (`subgroups`, `f16`). */
	get features(): ShaderFeatures {
		return this.#features
	}

	/**
	 * Compiles every compute pipeline needed for this architecture in parallel through
	 * `createComputePipelineAsync`, eliminating cold first-token shader compilation stalls.
	 */
	async warmup(): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { architecture, limit } = this.#context
		const decodePlan = planPasses(this.#input(1, 0, architecture.layers))
		const gemmCount = Math.min(limit, PASS_GEMM_MIN)
		const gemmPlan =
			gemmCount >= PASS_GEMM_MIN
				? planPasses(this.#input(gemmCount, 0, Math.min(1, architecture.layers)))
				: undefined
		const tilePlan =
			limit >= PASS_GEMM_TILE
				? planPasses(this.#input(PASS_GEMM_TILE, 0, Math.min(1, architecture.layers)))
				: undefined
		const state = this.#state()
		const base = this.#layout.weights
		const readoutMatrix = this.#weights.output ?? this.#weights.embedding
		const pool = buildPoolPass(this.#limits, state, this.#weights.norm - base, {
			source: this.#layout.activations + this.#layout.residual,
			count: 1,
			width: architecture.dimension,
			epsilon: architecture.epsilon,
			destination: this.#layout.activations + this.#layout.normed,
		})
		const readout = buildMultiplyPasses(
			this.#limits,
			state,
			{ ...readoutMatrix, offset: readoutMatrix.offset - base },
			{
				columns: architecture.dimension,
				count: 1,
				source: this.#layout.activations + this.#layout.normed,
				destination: {
					offset: this.#layout.activations + this.#layout.logits,
					stride: architecture.vocabulary,
				},
			},
		)
		const selectOne = buildSelectPasses(this.#limits, state, {
			source: this.#layout.activations + this.#layout.logits,
			scratch: this.#layout.activations,
			destination: this.#layout.activations + 512,
			length: architecture.vocabulary,
			limit: 1,
		})
		const selectMany =
			architecture.vocabulary >= 2
				? buildSelectPasses(this.#limits, state, {
						source: this.#layout.activations + this.#layout.logits,
						scratch: this.#layout.activations,
						destination: this.#layout.activations + 512,
						length: architecture.vocabulary,
						limit: Math.min(PASS_SELECT_LIMIT, architecture.vocabulary),
					})
				: []
		const allPasses = [
			...decodePlan.passes,
			...(gemmPlan?.passes ?? []),
			...(tilePlan?.passes ?? []),
			pool,
			...readout,
			...selectOne,
			...selectMany,
		]
		const unique = new Map<string, PassDispatch>()
		for (const pass of allPasses) {
			const [source, entry] = resolvePassShader(pass, this.#features)
			const key = `${entry}\n${source}`
			if (!unique.has(key)) unique.set(key, pass)
		}
		await Promise.all(Array.from(unique.values(), (pass) => this.#pipeline(pass)))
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
		const { activations, residual, normed } = this.#layout
		const { passes, spans } = planPasses(this.#input(tokens.length, 0, depth))
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const pool = buildPoolPass(this.#limits, this.#state(), normOffset, {
			source: activations + residual,
			count: tokens.length,
			width: dimension,
			epsilon,
			destination: activations + normed,
			...(normBuffer === 1 ? {} : { buffer: normBuffer }),
		})
		const bytes = await this.#run(
			[{ ids: tokens, passes, spans }],
			[pool],
			4 * (activations + normed),
			4 * dimension,
			check,
		)
		return new Float32Array(bytes)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and projects its last row.
	 *
	 * @remarks
	 * Supports both token-only and multimodal image-embedding sequences. Rejects with the `ARGUMENT`
	 * code when the sequence holds no row after `past`.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, check } = command
		const { vocabulary } = this.#context.architecture
		const { activations, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new LearnError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		const { steps, lastCount } = this.#planSequence(sequence, past, totalRows)
		const readout = this.#buildReadoutPasses(lastCount)
		const bytes = await this.#run(steps, readout, 4 * (activations + logits), 4 * vocabulary, check)
		return new Float32Array(bytes)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and selects the top `command.limit`
	 * token ids and logits on the GPU (`8` B readback for greedy, `<= 512` B for `limit <= 64`),
	 * preserving exact lowest-token-id tie order.
	 *
	 * @param command - The sequence, cached row count, candidate limit, and stop check
	 * @returns Top candidate ids and logits in descending-logit, ascending-id order
	 */
	async select(command: SelectCommand): Promise<SelectResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, limit, check } = command
		if (!Number.isInteger(limit) || limit < 1 || limit > PASS_SELECT_LIMIT) {
			throw new LearnError(
				`The graphics forward selects from 1 to ${PASS_SELECT_LIMIT} candidates; it received ${renderNumber(limit)}.`,
				{ code: 'ARGUMENT', context: { limit } },
			)
		}
		const { vocabulary } = this.#context.architecture
		const { activations, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new LearnError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		const k = Math.min(limit, vocabulary)
		const { steps, lastCount } = this.#planSequence(sequence, past, totalRows)
		const readout = this.#buildReadoutPasses(lastCount)
		const maxScratch = Math.max(0, logits - 2 * k)
		const maxBlocksAllowed = Math.max(1, Math.floor(maxScratch / (2 * k)))
		const rawSelect = buildSelectPasses(this.#limits, this.#state(), {
			source: activations + logits,
			scratch: activations,
			destination: activations + Math.min(maxBlocksAllowed, k === 1 ? 256 : 64) * 2 * k,
			length: vocabulary,
			limit: k,
		})
		const actualBlocks = Math.min(rawSelect[0]?.parameters[6] ?? 1, maxBlocksAllowed)
		const scratch = activations
		const destination = activations + actualBlocks * 2 * k
		const selectPasses: readonly PassDispatch[] =
			actualBlocks === (rawSelect[0]?.parameters[6] ?? 1)
				? rawSelect.map((pass) => ({
						...pass,
						parameters: [
							pass.parameters[0] ?? 0,
							pass.parameters[1] ?? 0,
							scratch,
							destination,
							vocabulary,
							k,
							actualBlocks,
						],
					}))
				: [
						{
							program: 'select',
							bindings: [this.#state()],
							groups: [actualBlocks, 1, 1],
							parameters: [
								k === 1 ? 0 : 2,
								activations + logits,
								scratch,
								destination,
								vocabulary,
								k,
								actualBlocks,
							],
						},
						{
							program: 'select',
							bindings: [this.#state()],
							groups: [1, 1, 1],
							parameters: [
								k === 1 ? 1 : 3,
								activations + logits,
								scratch,
								destination,
								vocabulary,
								k,
								actualBlocks,
							],
						},
					]
		const bytes = await this.#run(
			steps,
			[...readout, ...selectPasses],
			4 * destination,
			8 * k,
			check,
		)
		const view = new DataView(bytes)
		const ids = new Uint32Array(k)
		const pickedLogits = new Float32Array(k)
		for (let i = 0; i < k; i += 1) {
			ids[i] = view.getUint32(i * 8, true)
			pickedLogits[i] = view.getFloat32(i * 8 + 4, true)
		}
		return { ids, logits: pickedLogits }
	}

	/**
	 * Runs a sequence's rows from `past` onward through every block, returning each row's
	 * final-normalized state and the last row's logits for speculative drafting.
	 *
	 * @param command - The sequence, cached rows, and stop check
	 * @returns Each row's final state and the last row's logits
	 */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, check } = command
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { activations, residual, normed, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new LearnError(
				`The graphics forward prefills at least one row after ${past}; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		const { steps } = this.#planSequence(sequence, past, totalRows)
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const states: Float32Array[] = []
		const lastIdx = steps.length - 1
		let finalLogits: Float32Array<ArrayBuffer> = new Float32Array(vocabulary)
		for (let idx = 0; idx < steps.length; idx += 1) {
			const step = steps[idx]
			if (step === undefined) continue
			const count =
				step.ids !== undefined ? step.ids.length : (step.residualRows?.length ?? 0) / dimension
			const normPass = buildNormalizePass(this.#limits, this.#state(), normOffset, {
				width: dimension,
				epsilon,
				count,
				heads: 1,
				source: { offset: activations + residual, stride: dimension, pitch: dimension },
				destination: { offset: activations + normed, stride: dimension, pitch: dimension },
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			})
			if (idx === lastIdx) {
				const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
				const multPasses = buildMultiplyPasses(this.#limits, this.#state(), readoutMatrix, {
					columns: dimension,
					count: 1,
					source: activations + normed + (count - 1) * dimension,
					destination: { offset: activations + logits, stride: vocabulary },
					...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
				})
				const readbacks = await this.#runMulti(
					[step],
					[normPass, ...multPasses],
					[
						[4 * (activations + normed), 4 * count * dimension],
						[4 * (activations + logits), 4 * vocabulary],
					],
					check,
				)
				const normFloats = new Float32Array(readbacks[0] ?? new ArrayBuffer(0))
				for (let r = 0; r < count; r += 1) {
					states.push(normFloats.slice(r * dimension, (r + 1) * dimension))
				}
				finalLogits = new Float32Array(readbacks[1] ?? new ArrayBuffer(0))
			} else {
				const bytes = await this.#run(
					[step],
					[normPass],
					4 * (activations + normed),
					4 * count * dimension,
					check,
				)
				const normFloats = new Float32Array(bytes)
				for (let r = 0; r < count; r += 1) {
					states.push(normFloats.slice(r * dimension, (r + 1) * dimension))
				}
			}
		}
		return { states, logits: finalLogits }
	}

	/**
	 * Runs a speculative verification round over a sequence's last `count` rows on WebGPU, keeping
	 * delta projections for `restore` and returning each checked row's final state and logits.
	 *
	 * @param command - The sequence, cached rows, checked row count, and stop check
	 * @returns Each checked row's final state and logits, plus the delta state before them on hybrid models
	 */
	async verify(command: RoundCommand): Promise<RoundResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, count, check } = command
		const { dimension, vocabulary, epsilon, delta } = this.#context.architecture
		const { activations, residual, normed, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		const mark = totalRows - count
		if (past < mark) {
			const prefix = this.#planSequence(sequence, past, mark)
			await this.#run(prefix.steps, [], 0, 4, check)
		}
		const hasDelta = delta !== undefined && this.#deltaCaches().length > 0
		const savedDelta = hasDelta && mark > 0 ? await this.#readDeltaState(mark) : undefined
		const roundStep = this.#planSequence(sequence, mark, totalRows, true).steps[0]
		if (roundStep === undefined) {
			throw new LearnError('A verify round requires at least one checked row.', {
				code: 'ARGUMENT',
				context: { count },
			})
		}
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const normAll = buildNormalizePass(this.#limits, this.#state(), normOffset, {
			width: dimension,
			epsilon,
			count,
			heads: 1,
			source: { offset: activations + residual, stride: dimension, pitch: dimension },
			destination: { offset: activations + normed, stride: dimension, pitch: dimension },
			...(normBuffer === 1 ? {} : { buffer: normBuffer }),
		})
		const statesBytes = await this.#run(
			[roundStep],
			[normAll],
			4 * (activations + normed),
			4 * count * dimension,
			check,
		)
		const statesFlat = new Float32Array(statesBytes)
		const states = Array.from({ length: count }, (_, row) =>
			statesFlat.slice(row * dimension, (row + 1) * dimension),
		)
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const outLogits: Float32Array[] = []
		for (let r = 0; r < count; r += 1) {
			const multPasses = buildMultiplyPasses(this.#limits, this.#state(), readoutMatrix, {
				columns: dimension,
				count: 1,
				source: activations + normed + r * dimension,
				destination: { offset: activations + logits, stride: vocabulary },
				...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
			})
			const logitBytes = await this.#run(
				[{ passes: [], spans: [0] }],
				multPasses,
				4 * (activations + logits),
				4 * vocabulary,
				check,
			)
			outLogits.push(new Float32Array(logitBytes))
		}
		return {
			states,
			logits: outLogits,
			...(savedDelta === undefined ? {} : { state: savedDelta }),
		}
	}

	/**
	 * Writes a verification round's delta state back to GPU buffer 0 and replays the first `count`
	 * kept round rows through every delta block on the GPU.
	 *
	 * @param command - The saved delta state and kept row count
	 */
	async restore(command: RestoreCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { state, count } = command
		const { delta, epsilon } = this.#context.architecture
		this.#writeDeltaState(state)
		if (count <= 0 || delta === undefined || this.#roundBuffer === undefined) {
			await this.#device.queue.onSubmittedWorkDone()
			return
		}
		const { keys, values, head } = delta
		const stride = computeDeltaProjection(delta)
		const channels = computeChannels(delta)
		const inner = values * head
		const projected = this.#layout.activations + this.#layout.projected
		const gatedRows = this.#layout.activations + this.#layout.gated
		const betas = projected + channels + inner
		const base = this.#layout.weights
		const stateBind = this.#state()
		const roundBuf = this.#roundBuffer
		const deltaLayers = this.#weights.blocks.flatMap((block, layer) =>
			block.mixer === 'delta' ? [layer] : [],
		)
		const sectionBuffer = this.#sectionBufferIndex()
		for (let dIdx = 0; dIdx < deltaLayers.length; dIdx += 1) {
			const layer = deltaLayers[dIdx]
			if (layer === undefined) continue
			const block = this.#weights.blocks[layer]
			const cache = this.#layout.blocks[layer]
			if (block?.mixer !== 'delta' || cache?.mixer !== 'delta') continue
			const encoder = this.#device.createCommandEncoder()
			encoder.copyBufferToBuffer(
				roundBuf,
				4 * dIdx * ROUND_ROWS * stride,
				this.#buffers[0],
				4 * projected,
				4 * count * stride,
			)
			this.#device.queue.submit([encoder.finish()])
			const tapsPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_conv1d`)
			const biasPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_dt`)
			const decayPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_a`)
			const replayPasses: readonly PassDispatch[] = [
				buildConvolvePass(this.#limits, stateBind, tapsPatch?.offset ?? block.taps - base, {
					rows: projected,
					stride,
					window: cache.window,
					count,
					channels,
					cold: false,
					...(tapsPatch === undefined ? {} : { buffer: sectionBuffer }),
				}),
				buildUnitPass(this.#limits, stateBind, {
					base: projected,
					stride,
					rows: 2 * keys,
					width: head,
					epsilon,
					count,
				}),
				buildSigmoidPass(this.#limits, stateBind, {
					count,
					width: values,
					source: { offset: betas, stride, span: values, pitch: 0 },
					destination: { offset: betas, stride },
				}),
				buildDecayPass(
					this.#limits,
					stateBind,
					{
						bias: biasPatch?.offset ?? block.bias - base,
						factor: decayPatch?.offset ?? block.decay - base,
						...(biasPatch === undefined ? {} : { biasBuffer: sectionBuffer }),
						...(decayPatch === undefined ? {} : { factorBuffer: sectionBuffer }),
					},
					{ base: betas + values, stride, width: values, count },
				),
				buildRecurPass(this.#limits, stateBind, {
					rows: projected,
					cells: cache.matrix,
					destination: { offset: gatedRows + inner, spacing: 2 * inner },
					count,
					keys,
					values,
					width: head,
					stride,
					cold: false,
				}),
			]
			await this.#run([{ passes: [], spans: [0] }], replayPasses, 0, 4, () => undefined)
		}
	}

	/**
	 * Copies the first `rows` attention KV cache rows and delta caches out of GPU buffer 0 into a
	 * fresh `CacheState` for multi-slot parking.
	 *
	 * @param command - Number of cache rows to snapshot
	 * @returns Fresh `CacheState` copy
	 */
	async save(command: SaveCommand): Promise<CacheState> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { rows } = command
		const { groups, head, delta } = this.#context.architecture
		const kvElems = rows * groups * head
		const kvBytes = 4 * kvElems
		const attnBlocks = this.#attentionCaches()
		const deltaBlocks = this.#deltaCaches()
		const winElems = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const winBytes = 4 * winElems
		const matBytes = 4 * matElems
		const totalBytes = attnBlocks.length * 2 * kvBytes + deltaBlocks.length * (winBytes + matBytes)
		if (totalBytes === 0) {
			return {
				rows,
				keys: attnBlocks.map(() => new Float32Array(0)),
				values: attnBlocks.map(() => new Float32Array(0)),
				...(deltaBlocks.length > 0
					? {
							delta: {
								past: rows,
								windows: deltaBlocks.map(() => new Float32Array(0)),
								matrices: deltaBlocks.map(() => new Float32Array(0)),
							},
						}
					: {}),
			}
		}
		const staging = this.#acquireStaging(totalBytes)
		const encoder = this.#device.createCommandEncoder()
		const attnBaseBytes = attnBlocks.length * 2 * kvBytes
		const deltaPairBytes = winBytes + matBytes
		for (let i = 0; i < attnBlocks.length; i += 1) {
			const block = attnBlocks[i]
			if (block === undefined) continue
			const at = i * 2 * kvBytes
			encoder.copyBufferToBuffer(this.#buffers[0], 4 * block.keys, staging, at, kvBytes)
			encoder.copyBufferToBuffer(this.#buffers[0], 4 * block.values, staging, at + kvBytes, kvBytes)
		}
		for (let i = 0; i < deltaBlocks.length; i += 1) {
			const block = deltaBlocks[i]
			if (block === undefined) continue
			const at = attnBaseBytes + i * deltaPairBytes
			encoder.copyBufferToBuffer(this.#buffers[0], 4 * block.window, staging, at, winBytes)
			encoder.copyBufferToBuffer(
				this.#buffers[0],
				4 * block.matrix,
				staging,
				at + winBytes,
				matBytes,
			)
		}
		this.#device.queue.submit([encoder.finish()])
		const raw = await this.#mapStaging(staging, totalBytes)
		const flat = new Float32Array(raw)
		const attnBaseElems = attnBlocks.length * 2 * kvElems
		const deltaPairElems = winElems + matElems
		const keys: Float32Array[] = []
		const values: Float32Array[] = []
		for (let i = 0; i < attnBlocks.length; i += 1) {
			const at = i * 2 * kvElems
			keys.push(flat.slice(at, at + kvElems))
			values.push(flat.slice(at + kvElems, at + 2 * kvElems))
		}
		const windows: Float32Array[] = []
		const matrices: Float32Array[] = []
		for (let i = 0; i < deltaBlocks.length; i += 1) {
			const at = attnBaseElems + i * deltaPairElems
			windows.push(flat.slice(at, at + winElems))
			matrices.push(flat.slice(at + winElems, at + winElems + matElems))
		}
		return {
			rows,
			keys,
			values,
			...(deltaBlocks.length > 0 ? { delta: { past: rows, windows, matrices } } : {}),
		}
	}

	/**
	 * Writes a saved `CacheState` back into GPU buffer 0 so decoding resumes from `state.rows`.
	 *
	 * @param command - Saved cache state to restore
	 */
	async load(command: LoadCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { state } = command
		const attnBlocks = this.#attentionCaches()
		for (const [index, block] of attnBlocks.entries()) {
			const k = state.keys[index]
			if (k !== undefined && k.byteLength > 0) {
				this.#device.queue.writeBuffer(
					this.#buffers[0],
					4 * block.keys,
					k.buffer,
					k.byteOffset,
					k.byteLength,
				)
			}
			const v = state.values[index]
			if (v !== undefined && v.byteLength > 0) {
				this.#device.queue.writeBuffer(
					this.#buffers[0],
					4 * block.values,
					v.buffer,
					v.byteOffset,
					v.byteLength,
				)
			}
		}
		if (state.delta !== undefined) {
			this.#writeDeltaState(state.delta)
		}
		await this.#device.queue.onSubmittedWorkDone()
	}

	/**
	 * Drops cache rows `[keep, keep + discard)` on attention-only models through GPU buffer copy and
	 * rotates moved key rows back by `discard` positions on the GPU.
	 *
	 * @param command - Kept rows, discarded rows, and total cached rows
	 */
	async shift(command: ShiftCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		if (this.#deltaCaches().length > 0) {
			throw new LearnError(
				"A graphics forward over delta blocks drops no cache row, since a delta block's state cannot return to an earlier row; run the cut sequence again from row 0.",
				{ code: 'UNSUPPORTED' },
			)
		}
		const { keep, discard, rows } = command
		const moved = rows - keep - discard
		if (moved <= 0) return
		const { family, groups, head, rotary } = this.#context.architecture
		const { interleaved } = {
			llama: { interleaved: true },
			qwen35: { interleaved: false },
		}[family]
		const span = groups * head
		const moveBytes = 4 * moved * span
		const table = computePassTable(this.#input(1, 0, 0))
		const stateBind = this.#state()
		const scratch = this.#device.createBuffer({
			size: alignOffset(Math.max(16, moveBytes), 16),
			usage: PASS_USAGE.source | PASS_USAGE.destination,
		})
		try {
			const rotatePasses: PassDispatch[] = []
			const encoder = this.#device.createCommandEncoder()
			for (const block of this.#attentionCaches()) {
				encoder.copyBufferToBuffer(
					this.#buffers[0],
					4 * (block.keys + (keep + discard) * span),
					scratch,
					0,
					moveBytes,
				)
				encoder.copyBufferToBuffer(
					scratch,
					0,
					this.#buffers[0],
					4 * (block.keys + keep * span),
					moveBytes,
				)
				encoder.copyBufferToBuffer(
					this.#buffers[0],
					4 * (block.values + (keep + discard) * span),
					scratch,
					0,
					moveBytes,
				)
				encoder.copyBufferToBuffer(
					scratch,
					0,
					this.#buffers[0],
					4 * (block.values + keep * span),
					moveBytes,
				)
				rotatePasses.push(
					buildRotatePass(this.#limits, stateBind, table, {
						base: block.keys + keep * span,
						stride: span,
						heads: groups,
						pitch: head,
						pairs: rotary / 2,
						interleaved,
						past: discard,
						count: moved,
						mode: 'shift',
					}),
				)
			}
			this.#device.queue.submit([encoder.finish()])
			await this.#run([{ passes: [], spans: [0] }], rotatePasses, 0, 4, () => undefined)
		} finally {
			scratch.destroy()
		}
	}

	/**
	 * Attaches, swaps, rescales, or clears the active LoRA adapter in device buffer 2 without
	 * mutating buffer 0 (`state`) or buffer 1 (`weights`).
	 *
	 * @param command - The adapter command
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
			if (this.#adapterBuffer !== undefined) {
				this.#adapterBuffer.destroy()
				this.#adapterBuffer = undefined
				this.#invalidateStorageBindGroups()
			}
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
		this.#invalidateStorageBindGroups()
	}

	/**
	 * Attaches or clears an immutable full-rank `Section` patch on the GPU without mutating base
	 * weights in buffer 1.
	 *
	 * @param command - Section patch command
	 */
	async section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The graphics forward')
		if (command.patch === undefined) {
			if (this.#sectionBuffer !== undefined) {
				this.#sectionBuffer.destroy()
				this.#sectionBuffer = undefined
				this.#invalidateStorageBindGroups()
			}
			this.#sectionLayout = undefined
			this.#patch = undefined
			return
		}
		checkSectionBinding(command.patch, this.#context.architecture)
		if (this.#patch?.digest === command.patch.digest && this.#sectionBuffer !== undefined) {
			this.#patch = command.patch
			return
		}
		const layout = computePassSectionLayout(command.patch, this.#limits.alignment)
		if (layout.length > this.#limits.buffer || layout.length > this.#limits.binding) {
			throw new LearnError(
				`A graphics forward section buffer of ${layout.length} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: layout.length,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const buffer = createPassBuffer(device, layout.length)
		device.queue.writeBuffer(buffer, 0, buildPassSection(command.patch, this.#limits))
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			buffer.destroy()
			throw new LearnError(`The graphics device refused the section weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		this.#sectionBuffer?.destroy()
		this.#sectionBuffer = buffer
		this.#sectionLayout = layout
		this.#patch = command.patch
		this.#invalidateStorageBindGroups()
	}

	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position log-probabilities over
	 * a sequence on WebGPU using strip-mined vocabulary readout.
	 *
	 * @param command - Sequence, prompt boundary, and stop check
	 * @returns Mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, prompt, check } = command
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { activations, residual, normed, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		const count = totalRows - prompt
		const targets = new Uint32Array(count)
		let cursor = 0
		for (let idx = 0; idx < sequence.length; idx += 1) {
			const entry = sequence[idx]
			if (entry === undefined) continue
			if (typeof entry === 'number') {
				if (cursor >= prompt) targets[cursor - prompt] = entry
				cursor += 1
			} else {
				cursor += entry.grid.columns * entry.grid.rows
			}
		}
		const { steps } = this.#planSequence(sequence, 0, totalRows)
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const stripWidth =
			readoutMatrix.format === 'Q8_0' ? vocabulary : Math.min(VOCABULARY_STRIP, vocabulary)
		const batchSize = Math.max(1, Math.floor(vocabulary / stripWidth))
		const logprobs = new Float32Array(count)
		const statsPipeline = await this.#customPipeline(
			'lossStrip:stats',
			BACKWARD_PASS_SOURCES.lossStrip,
			'stats',
		)
		const finalizePipeline = await this.#customPipeline(
			'lossStrip:finalize',
			BACKWARD_PASS_SOURCES.lossStrip,
			'finalize',
		)
		const accumFloats = batchSize * 3 + batchSize + 4
		this.#ensureScoreBuffers(accumFloats * 4, Math.max(4, count) * 4)
		const accumBuf = this.#scoreAccumBuffer
		const tokenBuf = this.#scoreTokenBuffer
		if (accumBuf === undefined || tokenBuf === undefined) {
			throw new LearnError('The graphics forward failed to allocate score scratch buffers.', {
				code: 'DEVICE',
			})
		}
		this.#device.queue.writeBuffer(tokenBuf, 0, targets)
		let lossSum = 0
		let rowStart = 0
		const sliceStarted = performance.now()
		for (let sIdx = 0; sIdx < steps.length; sIdx += 1) {
			const step = steps[sIdx]
			if (step === undefined) continue
			const passCount =
				step.ids !== undefined ? step.ids.length : (step.residualRows?.length ?? 0) / dimension
			const start = rowStart
			const end = rowStart + passCount
			rowStart = end
			if (sIdx > 0 && performance.now() - sliceStarted >= FRAME_SLICE_MS) {
				await yieldFrame()
			}
			const hitStart = Math.max(start, prompt - 1)
			const hitEnd = Math.min(end, totalRows - 1)
			const normPass =
				hitEnd > hitStart
					? [
							buildNormalizePass(this.#limits, this.#state(), normOffset, {
								width: dimension,
								epsilon,
								count: hitEnd - hitStart,
								heads: 1,
								source: {
									offset: activations + residual + (hitStart - start) * dimension,
									stride: dimension,
									pitch: dimension,
								},
								destination: { offset: activations + normed, stride: dimension, pitch: dimension },
								...(normBuffer === 1 ? {} : { buffer: normBuffer }),
							}),
						]
					: []
			await this.#run([step], normPass, 0, 4, check)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			for (let batch = 0; batch < hitCount; batch += batchSize) {
				const bCount = Math.min(batchSize, hitCount - batch)
				const posStart = hitStart + batch - (prompt - 1)
				const clearEnc = this.#device.createCommandEncoder()
				clearEnc.clearBuffer(accumBuf, 0, accumFloats * 4)
				this.#device.queue.submit([clearEnc.finish()])
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const vRows = Math.min(stripWidth, vocabulary - v0)
					const stripRun = this.#sliceMatrixRun(readoutMatrix, v0, vRows, dimension)
					const multPasses = buildMultiplyPasses(this.#limits, this.#state(), stripRun, {
						columns: dimension,
						count: bCount,
						source: activations + normed + batch * dimension,
						destination: { offset: activations + logits, stride: vRows },
						...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
					})
					await this.#run([{ passes: [], spans: [0] }], multPasses, 0, 4, check)
					this.#dispatchCustom(
						statsPipeline,
						[
							{ buffer: this.#buffers[0], offset: 0, size: this.#layout.weights },
							{ buffer: tokenBuf, offset: 0, size: Math.max(16, count * 4) },
							{ buffer: accumBuf, offset: 0, size: accumFloats * 4 },
						],
						[
							activations + logits,
							posStart,
							0,
							batchSize * 3,
							batchSize * 4,
							bCount,
							vRows,
							v0,
							v0 === 0 ? 1 : 0,
							0,
						],
						computePassGroups(bCount, this.#limits),
					)
				}
				this.#dispatchCustom(
					finalizePipeline,
					[
						{ buffer: this.#buffers[0], offset: 0, size: this.#layout.weights },
						{ buffer: tokenBuf, offset: 0, size: Math.max(16, count * 4) },
						{ buffer: accumBuf, offset: 0, size: accumFloats * 4 },
					],
					[
						activations + logits,
						posStart,
						0,
						batchSize * 3,
						batchSize * 4,
						bCount,
						stripWidth,
						0,
						0,
						0,
					],
					[1, 1, 1],
				)
				const readBytes = (bCount + 1) * 4
				const staging = this.#acquireStaging(readBytes)
				const enc = this.#device.createCommandEncoder()
				enc.copyBufferToBuffer(accumBuf, batchSize * 3 * 4, staging, 0, bCount * 4)
				enc.copyBufferToBuffer(accumBuf, batchSize * 4 * 4, staging, bCount * 4, 4)
				this.#device.queue.submit([enc.finish()])
				const raw = await this.#mapStaging(staging, readBytes)
				const vals = new Float32Array(raw)
				for (let r = 0; r < bCount; r += 1) {
					logprobs[posStart + r] = vals[r] ?? 0
				}
				lossSum += vals[bCount] ?? 0
			}
		}
		return { loss: lossSum / count, count, logprobs }
	}

	/**
	 * Computes packed `[tokens.length, architecture.dimension]` mean-pooled prefix embeddings at
	 * `command.depth` in one cold causal pass on WebGPU.
	 *
	 * @param command - Tokens, depth, and stop check
	 * @returns Packed prefix embeddings
	 */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { tokens, depth, check } = command
		const { dimension, epsilon } = this.#context.architecture
		const { activations, residual, normed } = this.#layout
		const length = tokens.length
		const list = Array.from(tokens)
		const out = new Float32Array(length * dimension)
		const running = new Float64Array(dimension)
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const rows = computeRowPasses(0, length, this.#chunk, this.#taper)
		let sliceStarted = performance.now()
		for (let idx = 0; idx < rows.length; idx += 1) {
			const range = rows[idx]
			if (range === undefined) continue
			const [start, end] = range
			if (idx > 0 && performance.now() - sliceStarted >= FRAME_SLICE_MS) {
				await yieldFrame()
				sliceStarted = performance.now()
			}
			const passCount = end - start
			const { passes, spans } = planPasses(this.#input(passCount, start, depth))
			const normPass = buildNormalizePass(this.#limits, this.#state(), normOffset, {
				width: dimension,
				epsilon,
				count: passCount,
				heads: 1,
				source: { offset: activations + residual, stride: dimension, pitch: dimension },
				destination: { offset: activations + normed, stride: dimension, pitch: dimension },
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			})
			const bytes = await this.#run(
				[{ ids: list.slice(start, end), passes, spans }],
				[normPass],
				4 * (activations + normed),
				4 * passCount * dimension,
				check,
			)
			const vals = new Float32Array(bytes)
			for (let r = 0; r < passCount; r += 1) {
				const t = start + r
				const divisor = t + 1
				const srcOff = r * dimension
				const dstOff = t * dimension
				for (let lane = 0; lane < dimension; lane += 1) {
					const next = (running[lane] ?? 0) + (vals[srcOff + lane] ?? 0)
					running[lane] = next
					out[dstOff + lane] = next / divisor
				}
			}
		}
		return out
	}

	/** Destroys all device buffers and the device, so every later command rejects; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#storageBindGroups.clear()
		this.#uniformBindGroups.clear()
		this.#adapterBuffer?.destroy()
		this.#adapterBuffer = undefined
		this.#adapterDigest = undefined
		this.#adapter = undefined
		this.#sectionBuffer?.destroy()
		this.#sectionBuffer = undefined
		this.#sectionLayout = undefined
		this.#patch = undefined
		this.#roundBuffer?.destroy()
		this.#roundBuffer = undefined
		this.#rotaryOverrideBuffer?.destroy()
		this.#rotaryOverrideBuffer = undefined
		this.#scoreAccumBuffer?.destroy()
		this.#scoreAccumBuffer = undefined
		this.#scoreTokenBuffer?.destroy()
		this.#scoreTokenBuffer = undefined
		this.#uniformBuffer.destroy()
		for (const buf of this.#stagingBuffers) buf.destroy()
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
			...(this.#patch === undefined ? {} : { patch: this.#patch }),
		}
	}

	// Returns the active buffer index for the full-rank section buffer when bound.
	#sectionBufferIndex(): number {
		const hasActiveAdapter =
			this.#adapter !== undefined && this.#adapter.scale !== 0 && this.#adapterBuffer !== undefined
		return hasActiveAdapter ? 3 : 2
	}

	// Builds the live ordered device buffer array matching `planPasses`.
	#activeBuffers(rotaryOverride?: GPUBuffer): readonly GPUBuffer[] {
		const hasActiveAdapter =
			this.#adapter !== undefined && this.#adapter.scale !== 0 && this.#adapterBuffer !== undefined
		return [
			...this.#buffers,
			...(hasActiveAdapter && this.#adapterBuffer !== undefined ? [this.#adapterBuffer] : []),
			...(this.#sectionBuffer === undefined ? [] : [this.#sectionBuffer]),
			...(rotaryOverride === undefined ? [] : [rotaryOverride]),
		]
	}

	// Resolves final RMSNorm gain byte offset and buffer index, honoring active `Section` overrides.
	#resolveOutputNorm(): readonly [offset: number, buffer: number] {
		const patched = this.#sectionLayout?.entries.get('top:output_norm')
		if (patched !== undefined && this.#sectionBuffer !== undefined) {
			return [patched.offset, this.#sectionBufferIndex()]
		}
		return [this.#weights.norm - this.#layout.weights, 1]
	}

	// Resolves readout matrix layout and buffer index, honoring untied `output` and active `Section`.
	#resolveReadoutMatrix(): readonly [matrix: WeightLayout['embedding'], buffer: number] {
		const outPatch =
			this.#sectionLayout?.entries.get('top:output') ??
			(this.#weights.output === undefined
				? this.#sectionLayout?.entries.get('top:token_embd')
				: undefined)
		if (outPatch !== undefined && this.#sectionBuffer !== undefined) {
			return [
				{ offset: outPatch.offset, format: 'F32', rows: outPatch.rows },
				this.#sectionBufferIndex(),
			]
		}
		const baseMatrix = this.#weights.output ?? this.#weights.embedding
		return [{ ...baseMatrix, offset: baseMatrix.offset - this.#layout.weights }, 1]
	}

	// Computes a row slice of a matrix layout in bytes relative to its buffer.
	#sliceMatrixRun(
		run: WeightLayout['embedding'],
		firstRow: number,
		rowCount: number,
		columns: number,
	): WeightLayout['embedding'] {
		if (firstRow === 0 && rowCount === run.rows) return run
		if (run.format === 'Q8_0') {
			// For repacked Q8_0, codes and scales sit in separate regions so callers use full matrix parts;
			// strip-mining Q8_0 slices through `buildMatrixParts` or full readout when firstRow === 0.
			return { offset: run.offset + firstRow * columns, format: 'Q8_0', rows: rowCount }
		}
		const blockBytes: Readonly<
			Record<WeightLayout['embedding']['format'], readonly [number, number]>
		> = {
			F32: [1, 4],
			BF16: [1, 2],
			Q8_0: [32, 34],
			Q5_0: [32, 22],
			Q4_K: [256, 144],
			Q6_K: [256, 210],
		}
		const [elements, bytes] = blockBytes[run.format]
		const rowBytes = (columns / elements) * bytes
		return { offset: run.offset + firstRow * rowBytes, format: run.format, rows: rowCount }
	}

	// Builds final RMSNorm + readout multiply passes for the last row of a `lastCount`-row pass.
	#buildReadoutPasses(lastCount: number): readonly PassDispatch[] {
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { activations, residual, normed, logits } = this.#layout
		const state = this.#state()
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		return [
			buildNormalizePass(this.#limits, state, normOffset, {
				width: dimension,
				epsilon,
				count: 1,
				heads: 1,
				source: {
					offset: activations + residual + (lastCount - 1) * dimension,
					stride: dimension,
					pitch: dimension,
				},
				destination: { offset: activations + normed, stride: dimension, pitch: dimension },
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			}),
			...buildMultiplyPasses(this.#limits, state, readoutMatrix, {
				columns: dimension,
				count: 1,
				source: activations + normed,
				destination: { offset: activations + logits, stride: vocabulary },
				...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
			}),
		]
	}

	// Plans chunked steps over `[from, to)` for token-only or multimodal image-embedding sequences.
	#planSequence(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		keepRound = false,
	): {
		readonly steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly residualRows?: Float32Array<ArrayBuffer>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly spans: readonly number[]
			readonly keepDeltaRound?: boolean
		}>
		readonly lastCount: number
	} {
		const { layers, rotary } = this.#context.architecture
		const hasImages = sequence.some((entry) => typeof entry !== 'number')
		const rows = keepRound
			? ([[from, to]] as const)
			: computeRowPasses(from, to, this.#chunk, this.#taper)
		const rotaryBufIdx = this.#activeBuffers().length
		const steps = rows.map(([start, end]) => {
			const count = end - start
			const { passes, spans } = planPasses(this.#input(count, start, layers))
			if (!hasImages) {
				const tokenIds = sequence
					.slice(start, end)
					.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
				return { ids: tokenIds, passes, spans, keepDeltaRound: keepRound }
			}
			const embPatch = this.#patch?.entry('token_embd')?.values
			const residualRows = this.#buildMultimodalRows(sequence, start, end, embPatch)
			const rotarySlice = this.#buildMultimodalRotary(sequence, start, end)
			const [embedSpan = 0, ...blockSpans] = spans
			const nonEmbedPasses = passes.slice(embedSpan).map((pass): PassDispatch => {
				if (pass.program !== 'rotate') return pass
				const [stateBind] = pass.bindings
				if (stateBind === undefined) return pass
				const [rotBind] = buildPassBinding(rotaryBufIdx, 0, count * rotary * 4, this.#limits)
				const params = [...pass.parameters]
				params[6] = 0
				params[8] = 0
				return { ...pass, bindings: [stateBind, rotBind], parameters: params }
			})
			return {
				residualRows,
				rotarySlice,
				passes: nonEmbedPasses,
				spans: [0, ...blockSpans],
				keepDeltaRound: keepRound,
			}
		})
		const lastCount = to - (rows.at(-1)?.[0] ?? from)
		return { steps, lastCount }
	}

	// Builds initial residual rows for a multimodal `[from, to)` slice without mutating kernel memory.
	#buildMultimodalRows(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		embOverride: Float32Array | undefined,
	): Float32Array<ArrayBuffer> {
		const { dimension } = this.#context.architecture
		const count = to - from
		const out = new Float32Array(count * dimension)
		const embMatrix = this.#weights.embedding
		let cursor = 0
		for (let idx = 0; idx < sequence.length; idx += 1) {
			const entry = sequence[idx]
			if (entry === undefined) continue
			if (typeof entry === 'number') {
				if (cursor >= from && cursor < to) {
					const dst = (cursor - from) * dimension
					if (embOverride !== undefined) {
						out.set(embOverride.subarray(entry * dimension, (entry + 1) * dimension), dst)
					} else {
						const row = readEmbeddingRow(this.#context.memory, embMatrix, dimension, entry)
						out.set(row, dst)
					}
				}
				cursor += 1
			} else {
				const imgRows = entry.grid.columns * entry.grid.rows
				const overlapStart = Math.max(cursor, from)
				const overlapEnd = Math.min(cursor + imgRows, to)
				if (overlapEnd > overlapStart) {
					const srcStart = (overlapStart - cursor) * dimension
					const dstStart = (overlapStart - from) * dimension
					const copyLen = (overlapEnd - overlapStart) * dimension
					out.set(entry.values.subarray(srcStart, srcStart + copyLen), dstStart)
				}
				cursor += imgRows
			}
		}
		return out
	}

	// Builds per-row multi-axis rotary `(cos, sin)` values for a multimodal `[from, to)` slice.
	#buildMultimodalRotary(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
	): Float32Array<ArrayBuffer> {
		const { rotary } = this.#context.architecture
		const pairs = rotary / 2
		const positions = computeRotarySlice(sequence, from, to)
		const count = positions?.length ?? to - from
		const out = new Float32Array(count * rotary)
		const table = this.#rotaryTable
		const axes = this.#rotaryAxes
		for (let row = 0; row < count; row += 1) {
			const pos = positions?.[row]
			for (let pair = 0; pair < pairs; pair += 1) {
				const axis = axes[pair] ?? 3
				const coord =
					pos === undefined
						? from + row
						: axis === 0
							? pos[0]
							: axis === 1
								? pos[1]
								: axis === 2
									? pos[2]
									: 0
				const tableIdx = 2 * (coord * pairs + pair)
				const outIdx = 2 * (row * pairs + pair)
				out[outIdx] = table[tableIdx] ?? 1
				out[outIdx + 1] = table[tableIdx + 1] ?? 0
			}
		}
		return out
	}

	// Lists attention block cache layouts in layer order.
	#attentionCaches(): readonly AttentionCache[] {
		return this.#layout.blocks.flatMap((block) => (block.mixer === 'attention' ? [block] : []))
	}

	// Lists delta block cache layouts in layer order.
	#deltaCaches(): readonly DeltaCache[] {
		return this.#layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
	}

	// Reads all delta blocks' window and matrix caches from GPU buffer 0 into fresh `DeltaState`.
	async #readDeltaState(past: number): Promise<DeltaState> {
		const delta = this.#context.architecture.delta
		const blocks = this.#deltaCaches()
		if (delta === undefined || blocks.length === 0) {
			return { past, windows: [], matrices: [] }
		}
		const winElems = (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta.values * delta.head * delta.head
		const winBytes = 4 * winElems
		const matBytes = 4 * matElems
		const totalBytes = blocks.length * (winBytes + matBytes)
		const staging = this.#acquireStaging(totalBytes)
		const encoder = this.#device.createCommandEncoder()
		let cursor = 0
		for (let i = 0; i < blocks.length; i += 1) {
			const block = blocks[i]
			if (block === undefined) continue
			encoder.copyBufferToBuffer(this.#buffers[0], 4 * block.window, staging, cursor, winBytes)
			cursor += winBytes
			encoder.copyBufferToBuffer(this.#buffers[0], 4 * block.matrix, staging, cursor, matBytes)
			cursor += matBytes
		}
		this.#device.queue.submit([encoder.finish()])
		const raw = await this.#mapStaging(staging, totalBytes)
		const flat = new Float32Array(raw)
		const windows: Float32Array[] = []
		const matrices: Float32Array[] = []
		let elemCursor = 0
		for (let i = 0; i < blocks.length; i += 1) {
			windows.push(flat.slice(elemCursor, elemCursor + winElems))
			elemCursor += winElems
			matrices.push(flat.slice(elemCursor, elemCursor + matElems))
			elemCursor += matElems
		}
		return { past, windows, matrices }
	}

	// Writes a `DeltaState`'s windows and matrices back into GPU buffer 0.
	#writeDeltaState(state: DeltaState): void {
		const blocks = this.#deltaCaches()
		for (const [index, block] of blocks.entries()) {
			const win = state.windows[index]
			if (win !== undefined && win.byteLength > 0) {
				this.#device.queue.writeBuffer(
					this.#buffers[0],
					4 * block.window,
					win.buffer,
					win.byteOffset,
					win.byteLength,
				)
			}
			const mat = state.matrices[index]
			if (mat !== undefined && mat.byteLength > 0) {
				this.#device.queue.writeBuffer(
					this.#buffers[0],
					4 * block.matrix,
					mat.buffer,
					mat.byteOffset,
					mat.byteLength,
				)
			}
		}
	}

	// Builds the state's binding, which every pass binds whole first.
	#state(): PassBinding {
		return { buffer: 0, offset: 0, size: this.#layout.weights }
	}

	// Clears cached storage bind groups when dynamic buffers (`adapter`, `section`, `rotary`) change.
	#invalidateStorageBindGroups(): void {
		this.#bufferEpoch += 1
		this.#storageBindGroups.clear()
	}

	// Returns the pipeline that runs a pass, compiling once per `(entry, compiledSource)` key.
	#pipeline(pass: PassDispatch): Promise<GPUComputePipeline> {
		const [source, entry] = resolvePassShader(pass, this.#features)
		const key = `${entry}\n${source}`
		const known = this.#pipelines.get(key)
		if (known !== undefined) return known
		const created = createPassPipeline(this.#device, source, entry)
		this.#pipelines.set(key, created)
		return created
	}

	// Compiles and caches an internal custom shader pipeline (for example, GPU `lossStrip`).
	#customPipeline(tag: string, source: string, entry: string): Promise<GPUComputePipeline> {
		const compiled = compilePassShader(source, entry, this.#features)
		const key = `${tag}:${entry}\n${compiled}`
		const known = this.#pipelines.get(key)
		if (known !== undefined) return known
		const created = createPassPipeline(this.#device, compiled, entry)
		this.#pipelines.set(key, created)
		return created
	}

	// Ensures the persistent uniform buffer holds at least `byteLength` bytes, growing lazily once.
	#ensureUniformCapacity(byteLength: number): GPUBuffer {
		const needed = Math.max(byteLength, 16)
		if (needed <= this.#uniformCapacity) return this.#uniformBuffer
		const nextSize = alignOffset(Math.max(needed, this.#uniformCapacity * 2), 256)
		this.#uniformBuffer.destroy()
		this.#uniformBuffer = this.#device.createBuffer({
			size: nextSize,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		this.#uniformCapacity = nextSize
		this.#uniformEpoch += 1
		this.#uniformBindGroups.clear()
		return this.#uniformBuffer
	}

	// Acquires the next ping-pong persistent staging buffer, growing both only if capacity is exceeded.
	#acquireStaging(byteLength: number): GPUBuffer {
		const needed = alignOffset(Math.max(byteLength, 16), 16)
		if (needed > this.#stagingCapacity) {
			const nextSize = alignOffset(Math.max(needed, this.#stagingCapacity * 2), 16)
			for (const old of this.#stagingBuffers) old.destroy()
			this.#stagingBuffers = [
				this.#device.createBuffer({
					size: nextSize,
					usage: PASS_USAGE.read | PASS_USAGE.destination,
				}),
				this.#device.createBuffer({
					size: nextSize,
					usage: PASS_USAGE.read | PASS_USAGE.destination,
				}),
			]
			this.#stagingCapacity = nextSize
		}
		const buf = this.#stagingBuffers[this.#stagingSlot & 1] ?? this.#stagingBuffers[0]
		this.#stagingSlot += 1
		return buf
	}

	// Maps a persistent staging buffer, copies `byteLength` bytes out, and always unmaps it.
	async #mapStaging(staging: GPUBuffer, byteLength: number): Promise<ArrayBuffer> {
		await staging.mapAsync(PASS_USAGE.map)
		try {
			return staging.getMappedRange(0, byteLength).slice(0)
		} finally {
			staging.unmap()
		}
	}

	// Ensures optional lazy buffers for GPU `score` strip-mined loss accumulation.
	#ensureScoreBuffers(accumBytes: number, tokenBytes: number): void {
		const aNeed = alignOffset(Math.max(accumBytes, 16), 16)
		if (this.#scoreAccumBuffer === undefined || aNeed > this.#scoreAccumCapacity) {
			this.#scoreAccumBuffer?.destroy()
			this.#scoreAccumBuffer = createPassBuffer(this.#device, aNeed)
			this.#scoreAccumCapacity = aNeed
		}
		const tNeed = alignOffset(Math.max(tokenBytes, 16), 16)
		if (this.#scoreTokenBuffer === undefined || tNeed > this.#scoreTokenCapacity) {
			this.#scoreTokenBuffer?.destroy()
			this.#scoreTokenBuffer = createPassBuffer(this.#device, tNeed)
			this.#scoreTokenCapacity = tNeed
		}
	}

	// Ensures optional lazy buffer for multimodal per-pass rotary angles.
	#ensureRotaryOverrideBuffer(byteLength: number): GPUBuffer {
		const needed = alignOffset(Math.max(byteLength, 16), 16)
		if (this.#rotaryOverrideBuffer !== undefined && needed <= this.#rotaryOverrideCapacity) {
			return this.#rotaryOverrideBuffer
		}
		this.#rotaryOverrideBuffer?.destroy()
		this.#rotaryOverrideBuffer = createPassBuffer(this.#device, needed)
		this.#rotaryOverrideCapacity = needed
		this.#invalidateStorageBindGroups()
		return this.#rotaryOverrideBuffer
	}

	// Ensures optional lazy GPU buffer storing pre-conv delta projections during `verify` rounds.
	#ensureRoundBuffer(): GPUBuffer | undefined {
		const delta = this.#context.architecture.delta
		const deltaCount = this.#deltaCaches().length
		if (delta === undefined || deltaCount === 0) return undefined
		if (this.#roundBuffer !== undefined) return this.#roundBuffer
		const stride = computeDeltaProjection(delta)
		this.#roundBuffer = createPassBuffer(this.#device, 4 * deltaCount * ROUND_ROWS * stride)
		return this.#roundBuffer
	}

	// Dispatches one custom compute shader pass with a transient uniform write into the persistent slab.
	#dispatchCustom(
		pipeline: GPUComputePipeline,
		bindings: readonly GPUBufferBinding[],
		parameters: readonly number[],
		groups: readonly [number, number, number],
	): void {
		const uniform = this.#ensureUniformCapacity(Math.max(16, 4 * parameters.length))
		this.#device.queue.writeBuffer(uniform, 0, Uint32Array.from(parameters))
		const bg0 = this.#device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: bindings.map((resource, binding) => ({ binding, resource })),
		})
		const bg1 = this.#device.createBindGroup({
			layout: pipeline.getBindGroupLayout(1),
			entries: [
				{
					binding: 0,
					resource: {
						buffer: uniform,
						offset: 0,
						size: alignOffset(Math.max(16, 4 * parameters.length), 16),
					},
				},
			],
		})
		const encoder = this.#device.createCommandEncoder()
		const compute = encoder.beginComputePass()
		compute.setPipeline(pipeline)
		compute.setBindGroup(0, bg0)
		compute.setBindGroup(1, bg1)
		compute.dispatchWorkgroups(groups[0], groups[1], groups[2])
		compute.end()
		this.#device.queue.submit([encoder.finish()])
	}

	// Encodes one pass using cached storage and uniform bind groups.
	#encodeCachedPass(
		compute: GPUComputePassEncoder,
		buffers: readonly GPUBuffer[],
		pass: PassDispatch,
		pipeline: GPUComputePipeline,
		pipelineKey: string,
		uniform: GPUBuffer,
		uniformOffset: number,
		uniformSize: number,
	): void {
		compute.setPipeline(pipeline)
		const storageKey = `${pipelineKey}|${this.#bufferEpoch}|${pass.bindings
			.map((binding) => `${binding.buffer}:${binding.offset}:${binding.size}`)
			.join(',')}`
		const cachedStorage = this.#storageBindGroups.get(storageKey)
		const storageGroup =
			cachedStorage ??
			this.#device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: pass.bindings.map((binding, index) => {
					const buffer = buffers[binding.buffer]
					if (buffer === undefined) {
						throw new LearnError(
							`A ${pass.program} pass binds device buffer ${binding.buffer}; the forward holds ${buffers.length}.`,
							{ code: 'ARGUMENT', context: { program: pass.program, buffer: binding.buffer } },
						)
					}
					return {
						binding: index,
						resource: { buffer, offset: binding.offset, size: binding.size },
					}
				}),
			})
		if (cachedStorage === undefined) {
			this.#storageBindGroups.set(storageKey, storageGroup)
		}
		compute.setBindGroup(0, storageGroup)

		const uniformKey = `${pipelineKey}|${this.#uniformEpoch}|${uniformOffset}:${uniformSize}`
		const cachedUniform = this.#uniformBindGroups.get(uniformKey)
		const uniformGroup =
			cachedUniform ??
			this.#device.createBindGroup({
				layout: pipeline.getBindGroupLayout(1),
				entries: [
					{
						binding: 0,
						resource: { buffer: uniform, offset: uniformOffset, size: uniformSize },
					},
				],
			})
		if (cachedUniform === undefined) {
			this.#uniformBindGroups.set(uniformKey, uniformGroup)
		}
		compute.setBindGroup(1, uniformGroup)
		const [x, y, z] = pass.groups
		compute.dispatchWorkgroups(x, y, z)
	}

	// Runs steps + readout and reads back one contiguous byte range from buffer 0 using persistent
	// uniform slabs, cached bind groups, and ping-pong staging buffers.
	async #run(
		steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly residualRows?: Float32Array<ArrayBuffer>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly spans: readonly number[]
			readonly keepDeltaRound?: boolean
		}>,
		readout: readonly PassDispatch[],
		byteOffset: number,
		byteLength: number,
		check: () => void,
	): Promise<ArrayBuffer> {
		const results = await this.#runMulti(steps, readout, [[byteOffset, byteLength]], check)
		return results[0] ?? new ArrayBuffer(0)
	}

	// Runs steps + readout and reads back one or more byte windows from buffer 0 in one mapAsync.
	async #runMulti(
		steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly residualRows?: Float32Array<ArrayBuffer>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly spans: readonly number[]
			readonly keepDeltaRound?: boolean
		}>,
		readout: readonly PassDispatch[],
		readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		check: () => void,
	): Promise<readonly ArrayBuffer[]> {
		const device = this.#device
		const last = steps.length - 1
		const runs = await Promise.all(
			steps.map(async (step, index) => {
				const passes = index === last ? [...step.passes, ...readout] : step.passes
				const rowCount =
					step.ids !== undefined
						? Math.max(1, step.ids.length)
						: step.residualRows !== undefined
							? Math.max(1, step.residualRows.length / this.#context.architecture.dimension)
							: 1
				const counts =
					passes.length === 0 ? [] : computePassSubmissions(step.spans, rowCount, this.#chunk)
				const resolved = await Promise.all(
					passes.map(async (pass) => {
						const [source, entry] = resolvePassShader(pass, this.#features)
						return [pass, await this.#pipeline(pass), `${entry}\n${source}`] as const
					}),
				)
				return {
					...step,
					passes: resolved,
					counts:
						index === last && counts.length > 0
							? counts.with(-1, (counts.at(-1) ?? 0) + readout.length)
							: counts,
				}
			}),
		)
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const alignment = device.limits.minUniformBufferOffsetAlignment
		const prepared = runs.map((run) => {
			if (run.passes.length === 0) {
				return { ...run, values: new Uint32Array(0), stride: alignment }
			}
			const [values, stride] = buildPassUniforms(
				run.passes.map(([pass]) => pass),
				alignment,
			)
			return { ...run, values, stride }
		})
		const totalReadBytes = readbacks.reduce((sum, [, len]) => sum + len, 0)
		const staging = this.#acquireStaging(totalReadBytes)
		try {
			await this.#submit(prepared, staging, readbacks, check)
		} catch (cause) {
			await Promise.allSettled([device.popErrorScope(), device.popErrorScope()])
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
		const slices: ArrayBuffer[] = []
		if (readable) {
			try {
				const range = staging.getMappedRange(0, totalReadBytes)
				let cursor = 0
				for (let i = 0; i < readbacks.length; i += 1) {
					const len = readbacks[i]?.[1] ?? 0
					slices.push(range.slice(cursor, cursor + len))
					cursor += len
				}
			} finally {
				staging.unmap()
			}
		}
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
		return slices
	}

	// Submits each pass step using the persistent uniform slab and cached bind groups.
	async #submit(
		runs: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly residualRows?: Float32Array<ArrayBuffer>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: ReadonlyArray<
				readonly [pass: PassDispatch, pipeline: GPUComputePipeline, key: string]
			>
			readonly counts: readonly number[]
			readonly values: Uint32Array<ArrayBuffer>
			readonly stride: number
			readonly keepDeltaRound?: boolean
		}>,
		staging: GPUBuffer,
		readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		check: () => void,
	): Promise<void> {
		const device = this.#device
		const [state] = this.#buffers
		const { activations, residual, normed, projected } = this.#layout
		const last = runs.length - 1
		const delta = this.#context.architecture.delta
		const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
		for (const [index, run] of runs.entries()) {
			const { ids, residualRows, rotarySlice, passes, counts, values, stride, keepDeltaRound } = run
			if (index > 0) {
				await device.queue.onSubmittedWorkDone()
				check()
				checkDestroyed(this.#destroyed, 'The forward')
			}
			const rotaryOverride =
				rotarySlice === undefined
					? undefined
					: this.#ensureRotaryOverrideBuffer(rotarySlice.byteLength)
			if (rotaryOverride !== undefined && rotarySlice !== undefined) {
				device.queue.writeBuffer(rotaryOverride, 0, rotarySlice)
			}
			const buffers = this.#activeBuffers(rotaryOverride)
			if (ids !== undefined && ids.length > 0) {
				device.queue.writeBuffer(state, 4 * (activations + normed), Uint32Array.from(ids))
			} else if (residualRows !== undefined && residualRows.byteLength > 0) {
				device.queue.writeBuffer(state, 4 * (activations + residual), residualRows)
			}
			const uniform =
				values.byteLength > 0 ? this.#ensureUniformCapacity(values.byteLength) : this.#uniformBuffer
			if (values.byteLength > 0) {
				device.queue.writeBuffer(uniform, 0, values)
			}
			const roundBuf = keepDeltaRound === true ? this.#ensureRoundBuffer() : undefined
			const groups = counts.map(
				(size, group) =>
					[counts.slice(0, group).reduce((sum, count) => sum + count, 0), size] as const,
			)
			let deltaRoundIndex = 0
			const roundRowCount =
				ids !== undefined
					? ids.length
					: residualRows !== undefined
						? residualRows.length / this.#context.architecture.dimension
						: 0
			for (let gIdx = 0; gIdx < groups.length; gIdx += 1) {
				const range = groups[gIdx]
				if (range === undefined) continue
				const [start, size] = range
				const encoder = device.createCommandEncoder()
				const slice = passes.slice(start, start + size)
				if (roundBuf !== undefined && slice.some(([pass]) => pass.program === 'convolve')) {
					let openPass: GPUComputePassEncoder | undefined = encoder.beginComputePass()
					for (let slot = 0; slot < slice.length; slot += 1) {
						const item = slice[slot]
						if (item === undefined) continue
						const [pass, pipeline, key] = item
						if (pass.program === 'convolve' && roundRowCount > 0) {
							openPass.end()
							encoder.copyBufferToBuffer(
								state,
								4 * (activations + projected),
								roundBuf,
								4 * deltaRoundIndex * ROUND_ROWS * deltaStride,
								4 * roundRowCount * deltaStride,
							)
							deltaRoundIndex += 1
							openPass = encoder.beginComputePass()
						}
						this.#encodeCachedPass(
							openPass,
							buffers,
							pass,
							pipeline,
							key,
							uniform,
							(start + slot) * stride,
							stride,
						)
					}
					openPass.end()
				} else {
					const compute = encoder.beginComputePass()
					for (let slot = 0; slot < slice.length; slot += 1) {
						const item = slice[slot]
						if (item === undefined) continue
						const [pass, pipeline, key] = item
						this.#encodeCachedPass(
							compute,
							buffers,
							pass,
							pipeline,
							key,
							uniform,
							(start + slot) * stride,
							stride,
						)
					}
					compute.end()
				}
				if (index === last && gIdx === groups.length - 1) {
					let dstOff = 0
					for (let rIdx = 0; rIdx < readbacks.length; rIdx += 1) {
						const entry = readbacks[rIdx]
						if (entry === undefined) continue
						const [srcOff, len] = entry
						if (len > 0) {
							encoder.copyBufferToBuffer(state, srcOff, staging, dstOff, len)
							dstOff += len
						}
					}
				}
				device.queue.submit([encoder.finish()])
			}
			if (index === last && groups.length === 0) {
				const encoder = device.createCommandEncoder()
				let dstOff = 0
				for (let rIdx = 0; rIdx < readbacks.length; rIdx += 1) {
					const entry = readbacks[rIdx]
					if (entry === undefined) continue
					const [srcOff, len] = entry
					if (len > 0) {
						encoder.copyBufferToBuffer(state, srcOff, staging, dstOff, len)
						dstOff += len
					}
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
