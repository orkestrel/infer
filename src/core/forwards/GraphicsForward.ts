import type {
	AdaptCommand,
	AdapterInterface,
	AttentionCache,
	BatchCommand,
	BatchForwardInterface,
	BatchResult,
	BatchSpan,
	CacheState,
	DeltaCache,
	DeltaState,
	DeviceLimits,
	Digest,
	EmbedCommand,
	ExecutorContext,
	ExpertPagerInterface,
	GraphicsForwardOptions,
	LoadCommand,
	MemoryLayout,
	PassBindCacheInterface,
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
} from '../types.js'
import { isFiniteNumber } from '@orkestrel/contract'
import {
	ARCHITECTURE_FAMILIES,
	BACKWARD_PASS_SOURCES,
	CONVOLUTION_TAPS,
	FORWARD_CHUNK,
	FORWARD_TAPER,
	FRAME_SLICE_MS,
	PASS_GEMM_MIN,
	PASS_GEMM_TILE,
	PASS_SELECT_LIMIT,
	PASS_USAGE,
	ROUND_ROWS,
	VOCABULARY_STRIP,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
	buildAttentionPasses,
	buildAttendPass,
	buildConvolvePass,
	buildCopyPass,
	buildDecayPass,
	buildDeltaPasses,
	buildEmbedPasses,
	buildFactorPass,
	buildFeedPasses,
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassAdapter,
	buildPassBinding,
	buildPassSection,
	buildPassUniforms,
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
	computeDeltaStamp,
	computeLedgerLength,
	computeMemoryLayout,
	computePassAdapterLayout,
	computePassGroups,
	computePassSectionLayout,
	computePassSubmissions,
	computePassTable,
	computeProjection,
	computeRotaryAxes,
	computeRotarySlice,
	computeRotaryTable,
	computeRowPasses,
	countSequenceRows,
	createPassBuffer,
	createPassPipeline,
	matchesDeltaStamp,
	planPasses,
	readCacheRow,
	readDeviceLimits,
	readEmbeddingRow,
	readExpertLedger,
	readShaderFeatures,
	renderNumber,
	resolveArchitectureScales,
	resolvePassShader,
	writeCacheRow,
	yieldFrame,
	yieldTurn,
} from '../helpers.js'
import { PassBindCache } from '../passes/PassBindCache.js'
import { isExpertPager } from '../validators.js'

/**
 * Runs a backbone's whole forward pass on a WebGPU device with persistent uniform slabs, cached
 * bind groups, ping-pong staging buffers, GPU top-k selection, feature-gated `subgroups` and
 * `shader-f16` acceleration, and full feature parity (`save`/`load`/`shift`, `prefill`/`verify`/
 * `restore`, `score`, `prefixes`, `section`, `batch`, and image-embedding `predict`).
 *
 * @remarks
 * Buffer 0 holds the state (activation rows, attention KV caches, and delta caches); buffer 1 holds
 * immutable repacked base weights and the rotary table; buffer 2 holds optional LoRA adapter
 * weights and rank scratch; buffer 3 (or 2 when no adapter is bound) holds optional full-rank
 * `Section` replacement tensors. Steady-state decode reuses persistent uniform, staging, and bind
 * group caches with zero per-token `createBuffer` calls. `select` runs two-pass GPU argmax (`8` B
 * readback) or top-k (`<= 512` B readback) preserving exact lowest-token-id tie order.
 *
 * A mixture-of-experts base routes, multiplies, and mixes its resident stacked experts on the
 * device, and a base's `ArchitectureScales` multipliers run as `factor` passes. Every forward over
 * such a base reads back its expert ledger: a route that read a non-finite router logit or an
 * out-of-range expert rejects the command with the `ARGUMENT` code and falls back to no CPU path,
 * and `options.pager` receives each layer's predicted and routed experts in the order a CPU forward
 * stages and verifies them, as the last run of rows a command submits routed them.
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
export class GraphicsForward implements SelectForwardInterface, BatchForwardInterface {
	readonly #device: GPUDevice
	readonly #ownsDevice: boolean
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
	readonly #pager: ExpertPagerInterface | undefined
	readonly #pipelines = new Map<string, Promise<GPUComputePipeline>>()
	readonly #bindCache: PassBindCacheInterface = new PassBindCache()
	readonly #batchSlots: Array<{
		readonly pageIds: readonly number[]
		readonly past: number
		readonly lastUsed: number
	}> = []
	#batchDeltaSlots = new WeakMap<
		DeltaState,
		{ readonly slot: number; readonly past: number; readonly stamp: Float32Array }
	>()
	#uniformBuffer: GPUBuffer
	#uniformCapacity: number
	#uniformEpoch = 0
	#stagingBuffers: [GPUBuffer, GPUBuffer]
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
	#batchSlotBuffer: GPUBuffer | undefined
	#batchSlotCapacity = 0
	#batchReadoutBuffer: GPUBuffer | undefined
	#batchReadoutCapacity = 0
	#batchClock = 0
	#destroyed = false

	/**
	 * Creates the graphics half of the forward seam over a device, allocates persistent uniform and
	 * ping-pong staging buffers, and writes immutable base weights (plus optional adapter/section).
	 *
	 * @remarks
	 * Throws an `InferError` instance with the `ARGUMENT` code when the `options.device` property
	 * differs from the `device` parameter, or when an own `pager` property on the `options` argument
	 * fails the `isExpertPager` guard.
	 *
	 * @param device - The WebGPU device the forward runs on; destroyed on `destroy` unless also passed as `options.device`
	 * @param options - Context, base weights, optional borrowed device, adapter/patch, chunk/taper, and feature overrides
	 */
	constructor(device: GPUDevice, options: GraphicsForwardOptions) {
		if (options.device !== undefined && options.device !== device) {
			throw new InferError(
				'A graphics forward received a different options.device than its positional device.',
				{ code: 'ARGUMENT', context: { field: 'device' } },
			)
		}
		if (Object.hasOwn(options, 'pager') && !isExpertPager(options.pager)) {
			throw new InferError(
				'A graphics forward pager needs a stage function and, where present, a verify function.',
				{ code: 'ARGUMENT', context: { field: 'pager' } },
			)
		}
		const {
			context,
			weights,
			adapter,
			patch,
			chunk = FORWARD_CHUNK,
			taper = FORWARD_TAPER,
			features,
			pager,
		} = options
		checkCount(chunk, 'A graphics forward', 'chunk')
		checkCount(taper, 'A graphics forward', 'taper')
		const limits = readDeviceLimits(device.limits)
		if (adapter !== undefined) {
			if (!isFiniteNumber(adapter.scale)) {
				throw new InferError(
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
			throw new InferError(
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
			throw new InferError(
				`A graphics forward section buffer of ${sectionLayout.length} bytes passes the device's limits of ${limits.buffer} and ${limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: sectionLayout.length, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		this.#device = device
		this.#ownsDevice = options.device === undefined
		this.#context = context
		this.#weights = weights
		this.#chunk = chunk
		this.#taper = taper
		this.#limits = limits
		this.#features = readShaderFeatures(device, context.strict, features)
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#rotaryTable = computeRotaryTable(context.architecture, context.limit)
		this.#rotaryAxes = computeRotaryAxes(context.architecture)
		this.#pager = pager
		const input = this.#input(1, 0, 0)
		const [state = 0, stored = 0] = planPasses(input).buffers
		const bytes = buildPassWeights(new Uint8Array(context.memory.buffer), input)
		this.#buffers = [createPassBuffer(device, state), createPassBuffer(device, stored)]
		device.queue.writeBuffer(this.#buffers[1], 0, bytes)
		const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
		const planned = planPasses(this.#input(1, 0, context.architecture.layers)).passes.length
		const initialUniformBytes = Math.max(
			256 * uniformAlignment,
			(context.architecture.layers * 36 + 32) * uniformAlignment,
			(planned + 32) * uniformAlignment,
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
			throw new InferError(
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
			throw new InferError(
				`The graphics forward selects from 1 to ${PASS_SELECT_LIMIT} candidates; it received ${renderNumber(limit)}.`,
				{ code: 'ARGUMENT', context: { limit } },
			)
		}
		const { vocabulary } = this.#context.architecture
		const { activations, logits } = this.#layout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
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
			throw new InferError(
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
					[
						normPass,
						...multPasses,
						...this.#logitPasses(this.#state(), activations + logits, 1, vocabulary),
					],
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
			throw new InferError('A verify round requires at least one checked row.', {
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
				[...multPasses, ...this.#logitPasses(this.#state(), activations + logits, 1, vocabulary)],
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
			throw new InferError(
				"A graphics forward over delta blocks drops no cache row, since a delta block's state cannot return to an earlier row; run the cut sequence again from row 0.",
				{ code: 'UNSUPPORTED' },
			)
		}
		const { keep, discard, rows } = command
		const moved = rows - keep - discard
		if (moved <= 0) return
		const { family, groups, head, rotary } = this.#context.architecture
		const { interleaved } = ARCHITECTURE_FAMILIES[family]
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
			throw new InferError(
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
			this.#clearBatchSlots()
			this.#adapterDigest = undefined
			this.#adapter = undefined
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new InferError(
				`A graphics forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		const resolved = scale === 0 ? 0 : scale
		checkAdapterBinding(command.adapter, this.#context.architecture)
		const nextAdapter =
			resolved === command.adapter.scale ? command.adapter : command.adapter.scaled(resolved)
		if (this.#adapterDigest === command.adapter.digest && this.#adapterBuffer !== undefined) {
			if (this.#adapter?.scale !== nextAdapter.scale) {
				this.#clearBatchSlots()
			}
			this.#adapter = nextAdapter
			return
		}
		const { length } = computePassAdapterLayout(
			nextAdapter,
			this.#context.limit,
			this.#limits.alignment,
		)
		if (length > this.#limits.buffer || length > this.#limits.binding) {
			throw new InferError(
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
			throw new InferError(`The graphics device refused the adapter weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		this.#adapterBuffer?.destroy()
		this.#adapterBuffer = buffer
		this.#adapterDigest = nextAdapter.digest
		this.#adapter = nextAdapter
		this.#clearBatchSlots()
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
			this.#clearBatchSlots()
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
			throw new InferError(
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
			throw new InferError(`The graphics device refused the section weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		this.#sectionBuffer?.destroy()
		this.#sectionBuffer = buffer
		this.#sectionLayout = layout
		this.#patch = command.patch
		this.#clearBatchSlots()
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
			throw new InferError('The graphics forward failed to allocate score scratch buffers.', {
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
					await this.#run(
						[{ passes: [], spans: [0] }],
						[
							...multPasses,
							...this.#logitPasses(this.#state(), activations + logits, bCount, vRows),
						],
						0,
						4,
						check,
					)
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

	/**
	 * Runs one coalesced ragged batch iteration over packed request spans in a single WebGPU
	 * command encoder submission and single staging readback, updating paged KV blocks and hybrid
	 * delta states and returning fresh logits for every span with `readout: true`.
	 *
	 * @param command - The packed ragged spans and stop check
	 * @returns Next-token logits per requesting span, in span order
	 */
	async batch(command: BatchCommand): Promise<BatchResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { spans, check } = command
		if (spans.length === 0) return { logits: [] }
		const { architecture, limit } = this.#context
		const { dimension, vocabulary, groups, head, rotary, delta } = architecture
		const spanRows = spans.map((span) => countSequenceRows(span.entries))
		const total = spanRows.reduce((sum, count) => sum + count, 0)
		if (total === 0) return { logits: [] }
		if (total > limit) {
			throw new InferError(
				`A coalesced batch iteration holds ${total} packed rows, exceeding the context limit of ${limit}.`,
				{ code: 'ARGUMENT', context: { total, limit } },
			)
		}
		const attnBlocks = this.#attentionCaches()
		const deltaBlocks = this.#deltaCaches()
		const attnCount = attnBlocks.length
		const deltaCount = deltaBlocks.length
		const rowOffsets = new Uint32Array(spans.length)
		let rowCursor = 0
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			rowOffsets[index] = rowCursor
			rowCursor += count
			if (span === undefined || count === 0) continue
			if (span.past + count > limit) {
				throw new InferError(
					`A batch span reaches position ${span.past + count}, exceeding the context limit of ${limit}.`,
					{ code: 'ARGUMENT', context: { past: span.past, count, limit } },
				)
			}
			if (attnCount > 0) {
				const pageBlock = span.pages[0]?.block ?? 1
				for (let step = 0; step < count; step += 1) {
					const pos = span.past + step
					const pageIndex = Math.floor(pos / pageBlock)
					if (span.pages[pageIndex] === undefined) {
						throw new InferError(
							`The batch span is missing physical KV page ${pageIndex} for position ${pos}.`,
							{ code: 'ARGUMENT', context: { pageIndex, slot: pos } },
						)
					}
				}
			}
			if (deltaCount > 0) {
				for (let dRank = 0; dRank < deltaCount; dRank += 1) {
					if (
						span.delta?.windows[dRank] === undefined ||
						span.delta.matrices[dRank] === undefined
					) {
						throw new InferError(
							`The batch span is missing an exclusive DeltaState slot for delta block ${dRank}.`,
							{ code: 'ARGUMENT', context: { deltaRank: dRank } },
						)
					}
				}
			}
		}
		check()
		const activeCount = spanRows.filter((count) => count > 0).length
		const spanWidth = groups * head
		const attnLayerBytes = 4 * limit * spanWidth
		const attnSlotBytes = attnCount * 2 * attnLayerBytes
		const winElems = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaLayerBytes = 4 * (winElems + matElems)
		const slotBytes = alignOffset(Math.max(16, attnSlotBytes + deltaCount * deltaLayerBytes), 16)
		const slotBuffer = this.#ensureBatchSlotBuffer(activeCount, slotBytes)
		const spanSlots = this.#assignBatchSlots(
			spans,
			spanRows,
			slotBuffer,
			slotBytes,
			attnCount,
			attnLayerBytes,
			attnSlotBytes,
			deltaCount,
			winElems,
			deltaLayerBytes,
		)
		const readoutRows = spans.flatMap((span, index) => {
			const count = spanRows[index] ?? 0
			return span.readout && count > 0 ? [(rowOffsets[index] ?? 0) + count - 1] : []
		})
		const readoutCount = readoutRows.length
		const readoutBytes = 4 * readoutCount * vocabulary
		const kvReadbackBytes = attnCount * 2 * total * spanWidth * 4
		const deltaReadbackBytes = deltaCount * activeCount * deltaLayerBytes
		const ledgerByte = readoutBytes + kvReadbackBytes + deltaReadbackBytes
		const [ledgerWindow] = this.#ledgerReadback()
		const totalReadBytes = Math.max(4, ledgerByte + (ledgerWindow?.[1] ?? 0))
		const staging = this.#acquireStaging(totalReadBytes)
		const rotaryOverride =
			attnCount > 0 ? this.#ensureRotaryOverrideBuffer(4 * total * rotary) : undefined
		const maxReadoutChunk =
			readoutCount <= 1
				? 1
				: Math.max(
						1,
						Math.floor(
							Math.min(this.#limits.buffer, this.#limits.binding) / (4 * (dimension + vocabulary)),
						),
					)
		const readoutChunkCap = Math.min(readoutCount, maxReadoutChunk)
		const batchReadoutBuffer =
			readoutCount > 1
				? this.#ensureBatchReadoutBuffer(4 * readoutChunkCap * (dimension + vocabulary))
				: undefined
		const hasImages = spans.some((span) => span.entries.some((entry) => typeof entry !== 'number'))
		const baseBuffers = this.#activeBuffers()
		const rotaryBufIdx = attnCount > 0 ? baseBuffers.length : -1
		const readoutBufIdx =
			batchReadoutBuffer !== undefined ? baseBuffers.length + (attnCount > 0 ? 1 : 0) : -1
		const buffers = this.#activeBuffers(rotaryOverride, batchReadoutBuffer)
		const plan = this.#buildBatchOps({
			spans,
			spanRows,
			rowOffsets,
			spanSlots,
			total,
			hasImages,
			slotBuffer,
			slotBytes,
			attnCount,
			attnLayerBytes,
			attnSlotBytes,
			deltaCount,
			deltaLayerBytes,
			readoutRows,
			readoutChunkCap,
			batchReadoutBuffer,
			readoutBufIdx,
			rotaryBufIdx,
			staging,
			readoutBytes,
		})
		const ops = [
			...plan.ops,
			...(ledgerWindow === undefined
				? []
				: [
						{
							op: 'copy',
							src: this.#buffers[0],
							srcOff: ledgerWindow[0],
							dst: staging,
							dstOff: ledgerByte,
							bytes: ledgerWindow[1],
						} as const,
					]),
		]
		const passes = plan.ops.flatMap((entry) => (entry.op === 'pass' ? [entry.pass] : []))
		const resolved = await Promise.all(
			passes.map(async (pass) => {
				const [source, entry] = resolvePassShader(pass, this.#features)
				return [pass, await this.#pipeline(pass), `${entry}\n${source}`] as const
			}),
		)
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		try {
			this.#clearLedger()
			this.#uploadBatchInputs(spans, spanRows, rowOffsets, total, hasImages, rotaryOverride)
			const alignment = device.limits.minUniformBufferOffsetAlignment
			const [uniformValues, uniformStride] =
				passes.length === 0
					? ([new Uint32Array(0), alignment] as const)
					: buildPassUniforms(passes, alignment)
			const uniform =
				uniformValues.byteLength > 0
					? this.#ensureUniformCapacity(uniformValues.byteLength)
					: this.#uniformBuffer
			if (uniformValues.byteLength > 0) {
				device.queue.writeBuffer(uniform, 0, uniformValues)
			}
			const encoder = device.createCommandEncoder()
			this.#encodeBatchOps(encoder, ops, resolved, buffers, uniform, uniformStride)
			device.queue.submit([encoder.finish()])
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
		const logits: Array<Float32Array<ArrayBuffer>> = []
		const error = invalid ?? exhausted
		const ledgerWords =
			readable && error === null
				? this.#readMapped(staging, totalReadBytes, (range) => {
						for (let r = 0; r < readoutCount; r += 1) {
							logits.push(
								new Float32Array(range.slice(r * 4 * vocabulary, (r + 1) * 4 * vocabulary)),
							)
						}
						for (const kvRec of plan.kvReadbacks) {
							const span = spans[kvRec.spanIndex]
							if (span === undefined) continue
							const kView = new Float32Array(range, kvRec.keyByte, kvRec.count * spanWidth)
							const vView = new Float32Array(range, kvRec.valByte, kvRec.count * spanWidth)
							const pageBlock = span.pages[0]?.block ?? 1
							for (let t = 0; t < kvRec.count; t += 1) {
								const pos = span.past + t
								const pageIdx = Math.floor(pos / pageBlock)
								const inPage = pos - pageIdx * pageBlock
								const page = span.pages[pageIdx]
								if (page === undefined) continue
								writeCacheRow(page, kvRec.attnRank, false, inPage, kView, t * spanWidth, spanWidth)
								writeCacheRow(page, kvRec.attnRank, true, inPage, vView, t * spanWidth, spanWidth)
							}
						}
						for (const deltaRec of plan.deltaReadbacks) {
							const spanDelta = spans[deltaRec.spanIndex]?.delta
							const winDst = spanDelta?.windows[deltaRec.deltaRank]
							const matDst = spanDelta?.matrices[deltaRec.deltaRank]
							if (winDst !== undefined && winElems > 0) {
								winDst.set(new Float32Array(range, deltaRec.byteOffset, winElems))
							}
							if (matDst !== undefined && matElems > 0) {
								matDst.set(new Float32Array(range, deltaRec.byteOffset + 4 * winElems, matElems))
							}
						}
						return ledgerWindow === undefined
							? undefined
							: new Uint32Array(range.slice(ledgerByte, ledgerByte + ledgerWindow[1]))
					})
				: undefined
		if (readable && error !== null) staging.unmap()
		if (error !== null || !readable) {
			this.#clearBatchSlots()
			const lost = await this.#readLoss()
			const named =
				lost === undefined
					? ''
					: `; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}`
			throw new InferError(
				`The graphics device refused the batch forward: ${error?.message ?? 'its readback could not be mapped'}${named}.`,
				{
					code: 'DEVICE',
					context: {
						passes: passes.length,
						...(lost === undefined ? {} : { lost: { reason: lost.reason, message: lost.message } }),
					},
					cause: error ?? refusal,
				},
			)
		}
		if (ledgerWords !== undefined) {
			try {
				this.#settleLedger(ledgerWords)
			} catch (fault) {
				this.#clearBatchSlots()
				throw fault
			}
		}
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			const slot = spanSlots[index] ?? -1
			if (span === undefined || count === 0 || slot < 0) continue
			const nextPast = span.past + count
			const pageBlock = span.pages[0]?.block ?? 1
			const nextPageCount = attnCount === 0 ? 0 : Math.ceil(nextPast / pageBlock)
			const nextPageIds = span.pages.slice(0, nextPageCount).map((page) => page.id)
			this.#batchClock += 1
			this.#batchSlots[slot] = {
				pageIds: nextPageIds,
				past: nextPast,
				lastUsed: this.#batchClock,
			}
			if (deltaCount > 0 && span.delta !== undefined) {
				this.#batchDeltaSlots.set(span.delta, {
					slot,
					past: nextPast,
					stamp: computeDeltaStamp(span.delta),
				})
			}
		}
		check()
		return { logits }
	}

	/** Releases all internal device buffers and destroys an owned WebGPU device (leaving a borrowed device open); every later command rejects and a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#bindCache.clear()
		this.#clearBatchSlots()
		this.#batchSlotBuffer?.destroy()
		this.#batchSlotBuffer = undefined
		this.#batchSlotCapacity = 0
		this.#batchReadoutBuffer?.destroy()
		this.#batchReadoutBuffer = undefined
		this.#batchReadoutCapacity = 0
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
		if (this.#ownsDevice) {
			this.#device.destroy()
		}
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

	// Builds the live ordered device buffer array matching `planPasses` and optional batch readout.
	#activeBuffers(rotaryOverride?: GPUBuffer, batchReadout?: GPUBuffer): readonly GPUBuffer[] {
		const hasActiveAdapter =
			this.#adapter !== undefined && this.#adapter.scale !== 0 && this.#adapterBuffer !== undefined
		return [
			...this.#buffers,
			...(hasActiveAdapter && this.#adapterBuffer !== undefined ? [this.#adapterBuffer] : []),
			...(this.#sectionBuffer === undefined ? [] : [this.#sectionBuffer]),
			...(rotaryOverride === undefined ? [] : [rotaryOverride]),
			...(batchReadout === undefined ? [] : [batchReadout]),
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
			...this.#logitPasses(state, activations + logits, 1, vocabulary),
		]
	}

	// Builds the `factor` pass dividing `count` logit rows of `width` by the base's logit scale.
	#logitPasses(
		binding: PassBinding,
		offset: number,
		count: number,
		width: number,
	): readonly PassDispatch[] {
		const { logit } = resolveArchitectureScales(this.#context.architecture)
		if (logit === 1) return []
		const rows = { offset, stride: width }
		return [
			buildFactorPass(this.#limits, binding, {
				source: rows,
				destination: rows,
				count,
				width,
				scale: 1 / logit,
			}),
		]
	}

	// Clears the expert ledger before a forward's first pass, where the base routes experts.
	#clearLedger(): void {
		const scratch = this.#layout.experts
		const length = computeLedgerLength(this.#context.architecture)
		if (scratch === undefined || length === 0) return
		this.#device.queue.writeBuffer(
			this.#buffers[0],
			4 * (this.#layout.activations + scratch.ledger),
			new Uint32Array(length),
		)
	}

	// Refuses a forward whose route faulted, then replays the ledger's experts to the pager in the
	// order a CPU forward stages and verifies them.
	#settleLedger(words: Uint32Array): void {
		const { architecture } = this.#context
		const ledger = readExpertLedger(words, architecture)
		if (ledger.fault) {
			throw new InferError(
				'A graphics forward routed a non-finite router logit or an out-of-range expert; its expert ledger holds a fault.',
				{ code: 'ARGUMENT', context: { family: architecture.family } },
			)
		}
		const pager = this.#pager
		if (pager === undefined) return
		const routed = new Set(
			ledger.routed.flatMap((experts, layer) => (experts.length > 0 ? [layer] : [])),
		)
		for (const layer of Array.from({ length: architecture.layers }, (_, index) => index)) {
			const predicted = ledger.predicted[layer + 1]
			if (routed.has(layer + 1) && predicted !== undefined) pager.stage(layer + 1, predicted)
			const actual = ledger.routed[layer]
			if (actual === undefined || !routed.has(layer)) continue
			pager.verify?.(layer, actual)
			const staged = layer === 0 ? undefined : new Set(ledger.predicted[layer])
			const misses = staged === undefined ? actual : actual.filter((expert) => !staged.has(expert))
			if (misses.length > 0) pager.stage(layer, misses)
		}
	}

	// Runs a read over a mapped staging buffer's first `bytes` and unmaps the buffer on every path,
	// returning what the read returns.
	#readMapped<T>(staging: GPUBuffer, bytes: number, read: (range: ArrayBuffer) => T): T {
		try {
			return read(staging.getMappedRange(0, bytes))
		} finally {
			staging.unmap()
		}
	}

	// Reads back the expert ledger's words beside a forward's readbacks, where the base routes experts.
	#ledgerReadback(): ReadonlyArray<readonly [byteOffset: number, byteLength: number]> {
		const scratch = this.#layout.experts
		const length = computeLedgerLength(this.#context.architecture)
		return scratch === undefined || length === 0
			? []
			: [[4 * (this.#layout.activations + scratch.ledger), 4 * length]]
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
		const { embedding } = resolveArchitectureScales(this.#context.architecture)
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
					const row =
						embOverride === undefined
							? readEmbeddingRow(this.#context.memory, embMatrix, dimension, entry)
							: embOverride.subarray(entry * dimension, (entry + 1) * dimension)
					out.set(embedding === 1 ? row : row.map((value) => Math.fround(value * embedding)), dst)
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
		this.#bindCache.clear('storage')
	}

	// Returns the pipeline that runs a pass, compiling once per `(entry, compiledSource)` key.
	#pipeline(pass: PassDispatch): Promise<GPUComputePipeline> {
		const features =
			pass.format === 'F32' ? { subgroups: this.#features.subgroups, f16: false } : this.#features
		const [source, entry] = resolvePassShader(pass, features)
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
		this.#bindCache.clear('uniform')
		return this.#uniformBuffer
	}

	// Acquires the next ping-pong persistent staging buffer, growing only that slot if exceeded.
	#acquireStaging(byteLength: number): GPUBuffer {
		const needed = alignOffset(Math.max(byteLength, 16), 16)
		if (needed > this.#limits.buffer) {
			throw new InferError(
				`A graphics forward staging readback of ${needed} bytes passes the device's buffer limit of ${this.#limits.buffer}.`,
				{ code: 'DEVICE', context: { bytes: needed, buffer: this.#limits.buffer } },
			)
		}
		const slot = this.#stagingSlot & 1
		this.#stagingSlot += 1
		const current = this.#stagingBuffers[slot]
		if (current !== undefined && needed <= current.size) return current
		const nextSize =
			needed > 16 * 1024 * 1024
				? needed
				: Math.min(
						this.#limits.buffer,
						alignOffset(Math.max(needed, (current?.size ?? 4096) * 2), 16),
					)
		current?.destroy()
		const fresh = this.#device.createBuffer({
			size: nextSize,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		this.#stagingBuffers[slot] = fresh
		return fresh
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
		this.#bindCache.encode(this.#device, compute, {
			pipeline,
			key: pipelineKey,
			storage: {
				bindings: pass.bindings,
				resolve: (index: number) => {
					const buffer = buffers[index]
					if (buffer === undefined) {
						throw new InferError(
							`A ${pass.program} pass binds device buffer ${index}; the forward holds ${buffers.length}.`,
							{ code: 'ARGUMENT', context: { program: pass.program, buffer: index } },
						)
					}
					return buffer
				},
				epoch: this.#bufferEpoch,
			},
			uniform: {
				buffer: uniform,
				offset: uniformOffset,
				size: uniformSize,
				epoch: this.#uniformEpoch,
			},
			groups: pass.groups,
		})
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
		const ledger = this.#ledgerReadback()
		const windows = [...readbacks, ...ledger]
		const totalReadBytes = windows.reduce((sum, [, len]) => sum + len, 0)
		const staging = this.#acquireStaging(totalReadBytes)
		try {
			await this.#submit(prepared, staging, windows, check)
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
				for (let i = 0; i < windows.length; i += 1) {
					const len = windows[i]?.[1] ?? 0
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
			throw new InferError(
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
		const words = ledger.length === 0 ? undefined : slices.at(-1)
		if (words !== undefined) this.#settleLedger(new Uint32Array(words))
		check()
		return ledger.length === 0 ? slices : slices.slice(0, -1)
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
		this.#clearLedger()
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

	// Clears GPU batch slot tracking metadata after adapter/section swaps, resizing, or errors.
	#clearBatchSlots(): void {
		this.#batchSlots.length = 0
		this.#batchDeltaSlots = new WeakMap()
		this.#batchClock = 0
	}

	// Lazily allocates or grows the persistent GPU `batchSlotBuffer`, throwing `DEVICE` if limits are exceeded.
	#ensureBatchSlotBuffer(neededSlots: number, slotBytes: number): GPUBuffer {
		const targetSlots = Math.max(1, neededSlots)
		if (this.#batchSlotBuffer !== undefined && targetSlots <= this.#batchSlotCapacity) {
			return this.#batchSlotBuffer
		}
		const totalBytes = targetSlots * slotBytes
		if (totalBytes > this.#limits.buffer || totalBytes > this.#limits.binding) {
			throw new InferError(
				`A graphics forward batch slot buffer of ${totalBytes} bytes for ${targetSlots} slots passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: {
						slots: targetSlots,
						bytes: totalBytes,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		this.#batchSlotBuffer?.destroy()
		this.#batchSlotBuffer = this.#device.createBuffer({
			size: totalBytes,
			usage: PASS_USAGE.source | PASS_USAGE.destination,
		})
		this.#batchSlotCapacity = targetSlots
		this.#clearBatchSlots()
		for (let slot = 0; slot < targetSlots; slot += 1) {
			this.#batchSlots.push({ pageIds: [], past: -1, lastUsed: 0 })
		}
		return this.#batchSlotBuffer
	}

	// Lazily allocates or grows the multi-row batch readout scratch buffer.
	#ensureBatchReadoutBuffer(neededBytes: number): GPUBuffer {
		const needed = alignOffset(Math.max(neededBytes, 16), 16)
		if (this.#batchReadoutBuffer !== undefined && needed <= this.#batchReadoutCapacity) {
			return this.#batchReadoutBuffer
		}
		if (needed > this.#limits.buffer || needed > this.#limits.binding) {
			throw new InferError(
				`A graphics forward batch readout buffer of ${needed} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: needed, buffer: this.#limits.buffer, binding: this.#limits.binding },
				},
			)
		}
		this.#batchReadoutBuffer?.destroy()
		this.#batchReadoutBuffer = createPassBuffer(this.#device, needed)
		this.#batchReadoutCapacity = needed
		this.#invalidateStorageBindGroups()
		return this.#batchReadoutBuffer
	}

	// Compares two page-id prefix lists for exact identity.
	#matchesPageIds(left: readonly number[], right: readonly number[]): boolean {
		if (left.length !== right.length) return false
		for (let index = 0; index < left.length; index += 1) {
			if (left[index] !== right[index]) return false
		}
		return true
	}

	// Assigns each active span a unique GPU batch slot and uploads CPU KV/delta only on misses.
	#assignBatchSlots(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		slotBuffer: GPUBuffer,
		slotBytes: number,
		attnCount: number,
		attnLayerBytes: number,
		attnSlotBytes: number,
		deltaCount: number,
		winElems: number,
		deltaLayerBytes: number,
	): readonly number[] {
		const { groups, head } = this.#context.architecture
		const spanWidth = groups * head
		const capacity = this.#batchSlotCapacity
		const claimed = new Set<number>()
		const assigned: number[] = Array.from({ length: spans.length }, () => -1)
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0) continue
			const pageBlock = span.pages[0]?.block ?? 1
			const prefixPageCount =
				attnCount === 0 || span.past === 0 ? 0 : Math.ceil(span.past / pageBlock)
			const prefixPageIds = span.pages.slice(0, prefixPageCount).map((page) => page.id)
			const deltaRec = span.delta === undefined ? undefined : this.#batchDeltaSlots.get(span.delta)
			const deltaCandidate =
				span.past > 0 &&
				span.delta !== undefined &&
				deltaRec !== undefined &&
				deltaRec.slot >= 0 &&
				deltaRec.slot < capacity &&
				!claimed.has(deltaRec.slot) &&
				deltaRec.past === span.past &&
				matchesDeltaStamp(span.delta, deltaRec.stamp)
					? deltaRec.slot
					: -1
			const pageCandidate =
				deltaCandidate >= 0 || span.past === 0 || attnCount === 0
					? deltaCandidate
					: this.#batchSlots.findIndex(
							(meta, slotIdx) =>
								!claimed.has(slotIdx) &&
								meta.past === span.past &&
								this.#matchesPageIds(meta.pageIds, prefixPageIds),
						)
			const slot = pageCandidate >= 0 ? pageCandidate : this.#pickFreeBatchSlot(claimed)
			claimed.add(slot)
			assigned[index] = slot
			if (span.past === 0) {
				this.#batchSlots[slot] = { pageIds: [], past: -1, lastUsed: 0 }
				continue
			}
			const meta = this.#batchSlots[slot]
			const kvHit =
				attnCount === 0 ||
				(meta !== undefined &&
					meta.past === span.past &&
					this.#matchesPageIds(meta.pageIds, prefixPageIds))
			const deltaHit =
				deltaCount === 0 ||
				(span.delta !== undefined &&
					deltaRec !== undefined &&
					deltaRec.slot === slot &&
					deltaRec.past === span.past &&
					matchesDeltaStamp(span.delta, deltaRec.stamp))
			if (!kvHit || !deltaHit) {
				this.#batchSlots[slot] = { pageIds: [], past: -1, lastUsed: 0 }
			}
			if (!kvHit) {
				const kBuf = new Float32Array(span.past * spanWidth)
				const vBuf = new Float32Array(span.past * spanWidth)
				const firstFormat = span.pages[0]?.format ?? 'F32'
				for (let aRank = 0; aRank < attnCount; aRank += 1) {
					if (firstFormat === 'F32') {
						for (let pageIdx = 0; pageIdx < prefixPageCount; pageIdx += 1) {
							const page = span.pages[pageIdx]
							if (page === undefined) continue
							const startPos = pageIdx * pageBlock
							const rowsInPage = Math.min(pageBlock, span.past - startPos)
							const elems = rowsInPage * spanWidth
							const kByte = aRank * 2 * page.block * page.stride
							const vByte = (aRank * 2 + 1) * page.block * page.stride
							kBuf.set(new Float32Array(page.buffer, kByte, elems), startPos * spanWidth)
							vBuf.set(new Float32Array(page.buffer, vByte, elems), startPos * spanWidth)
						}
					} else {
						for (let pos = 0; pos < span.past; pos += 1) {
							const pageIdx = Math.floor(pos / pageBlock)
							const page = span.pages[pageIdx]
							if (page === undefined) continue
							const inPage = pos - pageIdx * pageBlock
							readCacheRow(page, aRank, false, inPage, kBuf, pos * spanWidth, spanWidth)
							readCacheRow(page, aRank, true, inPage, vBuf, pos * spanWidth, spanWidth)
						}
					}
					const baseByte = slot * slotBytes + aRank * 2 * attnLayerBytes
					this.#device.queue.writeBuffer(slotBuffer, baseByte, kBuf)
					this.#device.queue.writeBuffer(slotBuffer, baseByte + attnLayerBytes, vBuf)
				}
			}
			if (!deltaHit && span.delta !== undefined) {
				for (let dRank = 0; dRank < deltaCount; dRank += 1) {
					const win = span.delta.windows[dRank]
					const mat = span.delta.matrices[dRank]
					const deltaBase = slot * slotBytes + attnSlotBytes + dRank * deltaLayerBytes
					if (win !== undefined && win.byteLength > 0) {
						this.#device.queue.writeBuffer(
							slotBuffer,
							deltaBase,
							win.buffer,
							win.byteOffset,
							win.byteLength,
						)
					}
					if (mat !== undefined && mat.byteLength > 0) {
						this.#device.queue.writeBuffer(
							slotBuffer,
							deltaBase + 4 * winElems,
							mat.buffer,
							mat.byteOffset,
							mat.byteLength,
						)
					}
				}
			}
		}
		return assigned
	}

	// Picks the least-recently-used unclaimed GPU batch slot.
	#pickFreeBatchSlot(claimed: ReadonlySet<number>): number {
		let bestSlot = 0
		let bestUsed = Number.POSITIVE_INFINITY
		for (let slot = 0; slot < this.#batchSlotCapacity; slot += 1) {
			if (claimed.has(slot)) continue
			const used = this.#batchSlots[slot]?.lastUsed ?? 0
			if (used < bestUsed) {
				bestUsed = used
				bestSlot = slot
			}
		}
		return bestSlot
	}

	// Uploads packed token ids or multimodal embeddings and packed per-row rotary angles.
	#uploadBatchInputs(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		rowOffsets: Uint32Array,
		total: number,
		hasImages: boolean,
		rotaryOverride: GPUBuffer | undefined,
	): void {
		const { dimension, rotary } = this.#context.architecture
		const { activations, residual, normed } = this.#layout
		const [state] = this.#buffers
		if (!hasImages) {
			const ids = new Uint32Array(total)
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const baseRow = rowOffsets[index] ?? 0
				if (span === undefined) continue
				for (let step = 0; step < span.entries.length; step += 1) {
					const entry = span.entries[step]
					if (typeof entry === 'number') ids[baseRow + step] = entry
				}
			}
			this.#device.queue.writeBuffer(state, 4 * (activations + normed), ids)
		} else {
			const embPatch = this.#patch?.entry('token_embd')?.values
			const packed = new Float32Array(total * dimension)
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const count = spanRows[index] ?? 0
				const baseRow = rowOffsets[index] ?? 0
				if (span === undefined || count === 0) continue
				const rows = this.#buildMultimodalRows(span.entries, 0, count, embPatch)
				packed.set(rows, baseRow * dimension)
			}
			this.#device.queue.writeBuffer(state, 4 * (activations + residual), packed)
		}
		if (rotaryOverride !== undefined) {
			const pairs = rotary / 2
			const rotOut = new Float32Array(total * rotary)
			const table = this.#rotaryTable
			const axes = this.#rotaryAxes
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const count = spanRows[index] ?? 0
				const baseRow = rowOffsets[index] ?? 0
				if (span === undefined || count === 0) continue
				for (let step = 0; step < count; step += 1) {
					const fallback = span.past + step
					const pos = span.positions[step]
					const row = baseRow + step
					for (let pair = 0; pair < pairs; pair += 1) {
						const axis = axes[pair] ?? 3
						const coord =
							pos === undefined
								? axis < 3
									? fallback
									: 0
								: axis === 0
									? pos[0]
									: axis === 1
										? pos[1]
										: axis === 2
											? pos[2]
											: 0
						const tableIdx = 2 * (coord * pairs + pair)
						const outIdx = 2 * (row * pairs + pair)
						rotOut[outIdx] = table[tableIdx] ?? 1
						rotOut[outIdx + 1] = table[tableIdx + 1] ?? 0
					}
				}
			}
			this.#device.queue.writeBuffer(rotaryOverride, 0, rotOut)
		}
	}

	// Plans every compute dispatch and GPU-to-GPU copy for one single-encoder batch iteration.
	#buildBatchOps(options: {
		readonly spans: readonly BatchSpan[]
		readonly spanRows: readonly number[]
		readonly rowOffsets: Uint32Array
		readonly spanSlots: readonly number[]
		readonly total: number
		readonly hasImages: boolean
		readonly slotBuffer: GPUBuffer
		readonly slotBytes: number
		readonly attnCount: number
		readonly attnLayerBytes: number
		readonly attnSlotBytes: number
		readonly deltaCount: number
		readonly deltaLayerBytes: number
		readonly readoutRows: readonly number[]
		readonly readoutChunkCap: number
		readonly batchReadoutBuffer: GPUBuffer | undefined
		readonly readoutBufIdx: number
		readonly rotaryBufIdx: number
		readonly staging: GPUBuffer
		readonly readoutBytes: number
	}): {
		readonly ops: ReadonlyArray<
			| { readonly op: 'pass'; readonly pass: PassDispatch }
			| {
					readonly op: 'copy'
					readonly src: GPUBuffer
					readonly srcOff: number
					readonly dst: GPUBuffer
					readonly dstOff: number
					readonly bytes: number
			  }
		>
		readonly kvReadbacks: ReadonlyArray<{
			readonly spanIndex: number
			readonly attnRank: number
			readonly keyByte: number
			readonly valByte: number
			readonly count: number
		}>
		readonly deltaReadbacks: ReadonlyArray<{
			readonly spanIndex: number
			readonly deltaRank: number
			readonly byteOffset: number
		}>
	} {
		const {
			spans,
			spanRows,
			rowOffsets,
			spanSlots,
			total,
			hasImages,
			slotBuffer,
			slotBytes,
			attnCount,
			attnLayerBytes,
			attnSlotBytes,
			deltaLayerBytes,
			readoutRows,
			readoutChunkCap,
			batchReadoutBuffer,
			readoutBufIdx,
			rotaryBufIdx,
			staging,
			readoutBytes,
		} = options
		const { architecture } = this.#context
		const { family, layers, dimension, queries, groups, head, rotary, vocabulary, epsilon, delta } =
			architecture
		const { gated, interleaved } = ARCHITECTURE_FAMILIES[family]
		const {
			activations,
			projected,
			attended,
			residual,
			normed,
			gated: gatedOff,
			logits,
		} = this.#layout
		const [stateBuf] = this.#buffers
		const state = this.#state()
		const base = this.#layout.weights
		const sectionBuffer = this.#sectionBufferIndex()
		const projection = computeProjection(architecture)
		const width = queries * head
		const spanWidth = groups * head
		const keyed = (gated ? 2 : 1) * width
		const pitch = (gated ? 2 : 1) * head
		const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
		const channels = delta === undefined ? 0 : computeChannels(delta)
		const inner = delta === undefined ? 0 : delta.values * delta.head
		const layerInput = this.#input(total, 0, layers)
		const ops: Array<
			| { readonly op: 'pass'; readonly pass: PassDispatch }
			| {
					readonly op: 'copy'
					readonly src: GPUBuffer
					readonly srcOff: number
					readonly dst: GPUBuffer
					readonly dstOff: number
					readonly bytes: number
			  }
		> = []
		const kvReadbacks: Array<{
			readonly spanIndex: number
			readonly attnRank: number
			readonly keyByte: number
			readonly valByte: number
			readonly count: number
		}> = []
		const deltaReadbacks: Array<{
			readonly spanIndex: number
			readonly deltaRank: number
			readonly byteOffset: number
		}> = []
		if (!hasImages) {
			const embPatch = this.#sectionLayout?.entries.get('top:token_embd')
			const embedPasses = buildEmbedPasses(
				this.#limits,
				state,
				embPatch === undefined
					? { ...this.#weights.embedding, offset: this.#weights.embedding.offset - base }
					: { offset: embPatch.offset, format: 'F32', rows: embPatch.rows },
				{
					columns: dimension,
					ids: activations + normed,
					destination: activations + residual,
					count: total,
					...(embPatch === undefined ? {} : { buffer: sectionBuffer }),
				},
			)
			for (const pass of embedPasses) ops.push({ op: 'pass', pass })
			const { embedding } = resolveArchitectureScales(architecture)
			if (embedding !== 1) {
				const rows = { offset: activations + residual, stride: dimension }
				ops.push({
					op: 'pass',
					pass: buildFactorPass(this.#limits, state, {
						source: rows,
						destination: rows,
						count: total,
						width: dimension,
						scale: embedding,
					}),
				})
			}
		}
		let attnRank = 0
		let deltaRank = 0
		let kvCursor = readoutBytes
		let deltaCursor = readoutBytes + attnCount * 2 * total * spanWidth * 4
		for (let layer = 0; layer < layers; layer += 1) {
			const block = this.#weights.blocks[layer]
			const cache = this.#layout.blocks[layer]
			if (block === undefined || cache === undefined) continue
			if (block.mixer === 'attention' && cache.mixer === 'attention') {
				const attnPasses = buildAttentionPasses(layerInput, layer)
				const firstRotate = attnPasses.findIndex((pass) => pass.program === 'rotate')
				const attendIdx = attnPasses.findIndex((pass) => pass.program === 'attend')
				for (const pass of attnPasses.slice(0, firstRotate)) ops.push({ op: 'pass', pass })
				ops.push({
					op: 'pass',
					pass: buildRotatePass(this.#limits, state, 0, {
						base: activations + projected,
						stride: projection,
						heads: queries,
						pitch,
						pairs: rotary / 2,
						interleaved,
						past: 0,
						count: total,
						buffer: rotaryBufIdx,
					}),
				})
				ops.push({
					op: 'pass',
					pass: buildRotatePass(this.#limits, state, 0, {
						base: activations + projected + keyed,
						stride: projection,
						heads: groups,
						pitch: head,
						pairs: rotary / 2,
						interleaved,
						past: 0,
						count: total,
						buffer: rotaryBufIdx,
					}),
				})
				for (let sIdx = 0; sIdx < spans.length; sIdx += 1) {
					const span = spans[sIdx]
					const count = spanRows[sIdx] ?? 0
					const baseRow = rowOffsets[sIdx] ?? 0
					const slot = spanSlots[sIdx] ?? -1
					if (span === undefined || count === 0 || slot < 0) continue
					const slotKeysByte = slot * slotBytes + attnRank * 2 * attnLayerBytes
					const slotValsByte = slotKeysByte + attnLayerBytes
					if (span.past > 0) {
						const pastBytes = 4 * span.past * spanWidth
						ops.push({
							op: 'copy',
							src: slotBuffer,
							srcOff: slotKeysByte,
							dst: stateBuf,
							dstOff: 4 * cache.keys,
							bytes: pastBytes,
						})
						ops.push({
							op: 'copy',
							src: slotBuffer,
							srcOff: slotValsByte,
							dst: stateBuf,
							dstOff: 4 * cache.values,
							bytes: pastBytes,
						})
					}
					ops.push({
						op: 'pass',
						pass: buildCopyPass(this.#limits, state, {
							count,
							width: spanWidth,
							source: {
								offset: activations + projected + baseRow * projection + keyed,
								stride: projection,
							},
							destination: { offset: cache.keys + span.past * spanWidth, stride: spanWidth },
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildCopyPass(this.#limits, state, {
							count,
							width: spanWidth,
							source: {
								offset: activations + projected + baseRow * projection + keyed + spanWidth,
								stride: projection,
							},
							destination: { offset: cache.values + span.past * spanWidth, stride: spanWidth },
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildAttendPass(this.#limits, state, {
							query: {
								offset: activations + projected + baseRow * projection,
								stride: projection,
								pitch,
							},
							keys: cache.keys,
							values: cache.values,
							span: spanWidth,
							destination: { offset: activations + attended + baseRow * width, stride: width },
							past: span.past,
							count,
							heads: queries,
							ratio: queries / groups,
							width: head,
							...(architecture.scales === undefined
								? {}
								: { scale: architecture.scales.attention }),
						}),
					})
					const newKvBytes = 4 * count * spanWidth
					const appendOff = 4 * span.past * spanWidth
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * cache.keys + appendOff,
						dst: slotBuffer,
						dstOff: slotKeysByte + appendOff,
						bytes: newKvBytes,
					})
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * cache.values + appendOff,
						dst: slotBuffer,
						dstOff: slotValsByte + appendOff,
						bytes: newKvBytes,
					})
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * cache.keys + appendOff,
						dst: staging,
						dstOff: kvCursor,
						bytes: newKvBytes,
					})
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * cache.values + appendOff,
						dst: staging,
						dstOff: kvCursor + newKvBytes,
						bytes: newKvBytes,
					})
					kvReadbacks.push({
						spanIndex: sIdx,
						attnRank,
						keyByte: kvCursor,
						valByte: kvCursor + newKvBytes,
						count,
					})
					kvCursor += 2 * newKvBytes
				}
				for (const pass of attnPasses.slice(attendIdx + 1)) ops.push({ op: 'pass', pass })
				attnRank += 1
			} else if (block.mixer === 'delta' && cache.mixer === 'delta' && delta !== undefined) {
				const deltaPasses = buildDeltaPasses(layerInput, layer)
				const convIdx = deltaPasses.findIndex((pass) => pass.program === 'convolve')
				const recurIdx = deltaPasses.findIndex((pass) => pass.program === 'recur')
				for (const pass of deltaPasses.slice(0, convIdx)) ops.push({ op: 'pass', pass })
				const tapsPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_conv1d`)
				const biasPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_dt`)
				const decayPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_a`)
				for (let sIdx = 0; sIdx < spans.length; sIdx += 1) {
					const span = spans[sIdx]
					const count = spanRows[sIdx] ?? 0
					const baseRow = rowOffsets[sIdx] ?? 0
					const slot = spanSlots[sIdx] ?? -1
					if (span === undefined || count === 0 || slot < 0) continue
					const slotDeltaByte = slot * slotBytes + attnSlotBytes + deltaRank * deltaLayerBytes
					const cold = span.past === 0
					if (!cold) {
						ops.push({
							op: 'copy',
							src: slotBuffer,
							srcOff: slotDeltaByte,
							dst: stateBuf,
							dstOff: 4 * cache.window,
							bytes: deltaLayerBytes,
						})
					}
					const rowBase = activations + projected + baseRow * deltaStride
					const betasBase = rowBase + channels + inner
					ops.push({
						op: 'pass',
						pass: buildConvolvePass(this.#limits, state, tapsPatch?.offset ?? block.taps - base, {
							rows: rowBase,
							stride: deltaStride,
							window: cache.window,
							count,
							channels,
							cold,
							...(tapsPatch === undefined ? {} : { buffer: sectionBuffer }),
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildUnitPass(this.#limits, state, {
							base: rowBase,
							stride: deltaStride,
							rows: 2 * delta.keys,
							width: delta.head,
							epsilon,
							count,
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildSigmoidPass(this.#limits, state, {
							count,
							width: delta.values,
							source: { offset: betasBase, stride: deltaStride, span: delta.values, pitch: 0 },
							destination: { offset: betasBase, stride: deltaStride },
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildDecayPass(
							this.#limits,
							state,
							{
								bias: biasPatch?.offset ?? block.bias - base,
								factor: decayPatch?.offset ?? block.decay - base,
								...(biasPatch === undefined ? {} : { biasBuffer: sectionBuffer }),
								...(decayPatch === undefined ? {} : { factorBuffer: sectionBuffer }),
							},
							{ base: betasBase + delta.values, stride: deltaStride, width: delta.values, count },
						),
					})
					ops.push({
						op: 'pass',
						pass: buildRecurPass(this.#limits, state, {
							rows: rowBase,
							cells: cache.matrix,
							destination: {
								offset: activations + gatedOff + inner + baseRow * 2 * inner,
								spacing: 2 * inner,
							},
							count,
							keys: delta.keys,
							values: delta.values,
							width: delta.head,
							stride: deltaStride,
							cold,
						}),
					})
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * cache.window,
						dst: slotBuffer,
						dstOff: slotDeltaByte,
						bytes: deltaLayerBytes,
					})
					if (span.delta !== undefined) {
						ops.push({
							op: 'copy',
							src: stateBuf,
							srcOff: 4 * cache.window,
							dst: staging,
							dstOff: deltaCursor,
							bytes: deltaLayerBytes,
						})
						deltaReadbacks.push({ spanIndex: sIdx, deltaRank, byteOffset: deltaCursor })
						deltaCursor += deltaLayerBytes
					}
				}
				for (const pass of deltaPasses.slice(recurIdx + 1)) ops.push({ op: 'pass', pass })
				deltaRank += 1
			}
			for (const pass of buildFeedPasses(layerInput, layer)) ops.push({ op: 'pass', pass })
		}
		if (readoutRows.length > 0) {
			const [normOffset, normBuffer] = this.#resolveOutputNorm()
			const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
			const firstReadout = readoutRows[0] ?? 0
			const contiguous = readoutRows.every((row, index) => row === firstReadout + index)
			if (contiguous) {
				ops.push({
					op: 'pass',
					pass: buildNormalizePass(this.#limits, state, normOffset, {
						width: dimension,
						epsilon,
						count: readoutRows.length,
						heads: 1,
						source: {
							offset: activations + residual + firstReadout * dimension,
							stride: dimension,
							pitch: dimension,
						},
						destination: { offset: activations + normed, stride: dimension, pitch: dimension },
						...(normBuffer === 1 ? {} : { buffer: normBuffer }),
					}),
				})
			} else {
				for (let rIdx = 0; rIdx < readoutRows.length; rIdx += 1) {
					const srcRow = readoutRows[rIdx] ?? 0
					ops.push({
						op: 'pass',
						pass: buildNormalizePass(this.#limits, state, normOffset, {
							width: dimension,
							epsilon,
							count: 1,
							heads: 1,
							source: {
								offset: activations + residual + srcRow * dimension,
								stride: dimension,
								pitch: dimension,
							},
							destination: {
								offset: activations + normed + rIdx * dimension,
								stride: dimension,
								pitch: dimension,
							},
							...(normBuffer === 1 ? {} : { buffer: normBuffer }),
						}),
					})
				}
			}
			if (readoutRows.length === 1 || batchReadoutBuffer === undefined) {
				const multPasses = buildMultiplyPasses(this.#limits, state, readoutMatrix, {
					columns: dimension,
					count: 1,
					source: activations + normed,
					destination: { offset: activations + logits, stride: vocabulary },
					...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
				})
				for (const pass of [
					...multPasses,
					...this.#logitPasses(state, activations + logits, 1, vocabulary),
				]) {
					ops.push({ op: 'pass', pass })
				}
				ops.push({
					op: 'copy',
					src: stateBuf,
					srcOff: 4 * (activations + logits),
					dst: staging,
					dstOff: 0,
					bytes: 4 * vocabulary,
				})
			} else {
				for (let c0 = 0; c0 < readoutRows.length; c0 += readoutChunkCap) {
					const cLen = Math.min(readoutChunkCap, readoutRows.length - c0)
					const readoutState: PassBinding = {
						buffer: readoutBufIdx,
						offset: 0,
						size: alignOffset(4 * cLen * (dimension + vocabulary), 16),
					}
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * (activations + normed + c0 * dimension),
						dst: batchReadoutBuffer,
						dstOff: 0,
						bytes: 4 * cLen * dimension,
					})
					const multPasses = buildMultiplyPasses(this.#limits, readoutState, readoutMatrix, {
						columns: dimension,
						count: cLen,
						source: 0,
						destination: { offset: cLen * dimension, stride: vocabulary },
						...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
					})
					for (const pass of [
						...multPasses,
						...this.#logitPasses(readoutState, cLen * dimension, cLen, vocabulary),
					]) {
						ops.push({ op: 'pass', pass })
					}
					ops.push({
						op: 'copy',
						src: batchReadoutBuffer,
						srcOff: 4 * cLen * dimension,
						dst: staging,
						dstOff: 4 * c0 * vocabulary,
						bytes: 4 * cLen * vocabulary,
					})
				}
			}
		}
		return { ops, kvReadbacks, deltaReadbacks }
	}

	// Encodes interleaved compute passes and GPU-to-GPU copies into one single `GPUCommandEncoder`.
	#encodeBatchOps(
		encoder: GPUCommandEncoder,
		ops: ReadonlyArray<
			| { readonly op: 'pass'; readonly pass: PassDispatch }
			| {
					readonly op: 'copy'
					readonly src: GPUBuffer
					readonly srcOff: number
					readonly dst: GPUBuffer
					readonly dstOff: number
					readonly bytes: number
			  }
		>,
		resolved: ReadonlyArray<
			readonly [pass: PassDispatch, pipeline: GPUComputePipeline, key: string]
		>,
		buffers: readonly GPUBuffer[],
		uniform: GPUBuffer,
		uniformStride: number,
	): void {
		let openPass: GPUComputePassEncoder | undefined = undefined
		let passCursor = 0
		for (let index = 0; index < ops.length; index += 1) {
			const item = ops[index]
			if (item === undefined) continue
			if (item.op === 'copy') {
				if (openPass !== undefined) {
					openPass.end()
					openPass = undefined
				}
				if (item.bytes > 0) {
					encoder.copyBufferToBuffer(item.src, item.srcOff, item.dst, item.dstOff, item.bytes)
				}
				continue
			}
			const resolvedPass = resolved[passCursor]
			const offset = passCursor * uniformStride
			passCursor += 1
			if (resolvedPass === undefined) continue
			const [pass, pipeline, key] = resolvedPass
			if (openPass === undefined) openPass = encoder.beginComputePass()
			this.#encodeCachedPass(openPass, buffers, pass, pipeline, key, uniform, offset, uniformStride)
		}
		openPass?.end()
	}

	// Returns how the device was lost, when it is lost by the time the host's queued tasks have run.
	async #readLoss(): Promise<GPUDeviceLostInfo | undefined> {
		await yieldTurn()
		return Promise.race([this.#device.lost, undefined])
	}
}
