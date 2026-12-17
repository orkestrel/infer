import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	WGSLBatchInterface,
	WGSLBinding,
	WGSLFieldMap,
	WGSLOverrideMap,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSlotMap,
	WGSLStatementInterface,
	WGSLStruct,
} from '@orkestrel/wgsl'
import type {
	AdapterOptions,
	AdapterPair,
	Architecture,
	AttentionLayout,
	BackwardEntryMap,
	BackwardInterface,
	BackwardPassProgram,
	BlockLayout,
	CompactTensor,
	DeltaLayout,
	DeviceLimits,
	Digest,
	ExecutorContext,
	ExpertFeedLayout,
	GraphicsAdapterSlot,
	GraphicsBackwardOptions,
	GraphicsLinearSlice,
	GraphicsOverlaySlot,
	GraphicsTrainSlot,
	GraphicsWorkLayout,
	MatrixLayout,
	OptimizerStep,
	ParameterReading,
	ParameterState,
	PassBank,
	PassBinding,
	PassDispatch,
	PassFamily,
	PassProgram,
	SectionEntry,
	SectionFormat,
	SectionOptions,
	SectionRun,
	SectionTarget,
	ShaderFeatures,
	StackedMatrixLayout,
	StackedTarget,
	StepReading,
	TokenSpan,
	TrainPlan,
	TrainSectionPlan,
	WeightFormat,
	WeightLayout,
} from '../types.js'
import {
	attempt,
	defaultOption,
	isArray,
	isBoolean,
	isNumber,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createWGSLSession, isWGSLError, WGSL_USAGE } from '@orkestrel/wgsl'
import {
	ADAPTER_TARGETS,
	ADAPTER_TARGET_SPECS,
	ARCHITECTURE_FAMILIES,
	BACKWARD_LIMITS,
	BACKWARD_PROGRAMS,
	BACKWARD_SEGMENT,
	BLOCK_TENSORS,
	CONVOLUTION_TAPS,
	DELTA_WY_CHUNK,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	FRAME_SLICE_MS,
	GGUF_BLOCKS,
	PASS_DECODE,
	PASS_GEMM_MIN,
	PASS_GEMM_TILE,
	PASS_TILE,
	PASS_WORKGROUP,
	SECTION_NORM_TARGETS,
	SECTION_TARGETS,
	SECTION_TARGET_SUFFIXES,
	SECTION_TENSOR_PATTERN,
	VOCABULARY_STRIP,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
	buildAdamWPasses,
	buildAdamWSlices,
	buildAddPass,
	buildCopyPass,
	buildEmbedPasses,
	buildExpertPass,
	buildGatePass,
	buildMixturePass,
	buildMultiplyPasses,
	buildNormalizePass,
	buildOuterPass,
	buildPassBinding,
	buildPassWeights,
	buildRotatePass,
	buildRoutePasses,
	buildSectionRuns,
	buildSigmoidPass,
	buildTransposePasses,
	buildUnitPass,
	checkCount,
	checkDestroyed,
	checkOptimizerStep,
	checkSignal,
	checkTokenSpan,
	checkTrainPlan,
	computeChannels,
	computeDeltaProjection,
	computeMixers,
	computeParameterReading,
	computePassGroups,
	computeProjection,
	computeRotaryImage,
	computeRowPasses,
	computeSectionOrdinal,
	computeTensorDimensions,
	createPassBuffer,
	decodeCompactTensor,
	digestParameterPayload,
	encodeCompactTensor,
	fillAdapterDown,
	planPassBanks,
	planPassRotary,
	quoteFaultText,
	readBaseMatrix,
	readDeviceLimits,
	readFloatBits,
	readShaderFeatures,
	resolveAdapterTargets,
	resolveArchitectureScales,
	resolvePassBank,
	resolvePassProgram,
	resolveSectionTargets,
	resolveSkinnyPass,
	resolveSpanWeights,
	selectLisaLayers,
	widenTensor,
	wrapWGSLError,
	yieldFrame,
	yieldTurn,
} from '../helpers.js'
import { isParameterState, isStackedTarget } from '../validators.js'

/**
 * Runs analytical WebGPU backward passes (full `f32` in `strict` mode, or `shader-f16` / `f16`
 * readout-cache accelerated by default), 64-token segment activation checkpointing, quantized base
 * transpose multiplies, on-device global-L2-norm-clipped decoupled AdamW (reading back only 12
 * scalar bytes per step), checkpoint snapshotting, and adapter/section export.
 *
 * @remarks
 * Base weights remain frozen in device buffer 1 in their native quantized or floating formats; no
 * training operation mutates base bytes. Supports `mode: 'adapter'` (LoRA) and `mode: 'section'`
 * (static surgical unfreezing and LISA block rotation with compact `BF16`/`Q8_0`/`F32` inactive
 * overlays and persistent anchor norms) across both `llama` and `qwen35` architectures (including
 * Gated DeltaNet reverse-time recurrence and `z > 20` piecewise softplus derivatives), tied and
 * untied readout heads. Every single allocated `GPUBuffer` is bounded to at most `min(limits.buffer,
 * 2 GiB)`. A mixture-of-experts base routes each segment on the device, runs its experts per routed
 * item, and trains its router, stacked `[experts, rows, columns]` sections, and stacked LoRA pairs
 * through `mixtureBwd`, each expert's gradient summing only the items routed to it; a route that
 * read a non-finite router logit rejects `accumulate` with the `ARGUMENT` code. After any `ARGUMENT`
 * rejection from `accumulate`, call `zero()` before reusing the gradient buffers. A base's
 * `ArchitectureScales` multipliers scale its embedding rows, residual branches, attention scores,
 * and logits in both directions.
 *
 * @example
 * ```ts
 * const backward = await createGraphicsBackward({ context, weights })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * await backward.zero()
 * const reading = await backward.accumulate({ tokens: Uint32Array.of(1, 2, 3, 4), prompt: 2 })
 * reading.count // 2
 * await backward.destroy()
 * ```
 */
export class GraphicsBackward implements BackwardInterface {
	readonly #device: GPUDevice
	readonly #ownsDevice: boolean
	readonly #context: ExecutorContext
	readonly #weights: WeightLayout
	readonly #base: Digest | undefined
	readonly #limits: DeviceLimits
	readonly #features: ShaderFeatures
	readonly #banks: readonly PassBank[]
	readonly #rotaryBuffer: number
	readonly #rotaryOffset: number
	readonly #weightBuffers: readonly GPUBuffer[]
	readonly #session: WGSLSessionInterface
	readonly #statements = new Map<
		string,
		Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
	>()
	readonly #ready = new Map<string, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>()
	readonly #bufferIds = new WeakMap<GPUBuffer, number>()
	#nextBufferId = 0
	readonly #bindingCache = new Map<
		string,
		WGSLBinding<WGSLSlotMap, WGSLFieldMap, WGSLOverrideMap>
	>()
	readonly #uniformCache = new Map<
		string,
		{
			readonly members: WGSLStruct['members']
			readonly record: Record<string, number>
		}
	>()
	readonly #view: Float32Array
	#tail: Promise<void> = Promise.resolve()
	#slice = performance.now()
	#scalarBuf: GPUBuffer
	#scalarCapacityFloats = BACKWARD_LIMITS.scalarWords + 256
	#tokensBuf: GPUBuffer
	#tokensCapacity = 256
	#paramBuf: GPUBuffer
	#gradBuf: GPUBuffer
	#firstBuf: GPUBuffer
	#secondBuf: GPUBuffer
	#compBuf: GPUBuffer | undefined
	#overlayBuf: GPUBuffer
	#workBuf: GPUBuffer | undefined
	#workLayout: GraphicsWorkLayout | undefined
	#workRankCapacity = 0
	#layerBuf: GPUBuffer | undefined
	#layerGradBuf: GPUBuffer | undefined
	#layerCapacity = 0
	#deltaBatchCapacity = 0
	#deltaSeqSegCapacity = 0
	#deltaTrajSlotFloats = 0
	#deltaWyScratchFloats = 0
	#deltaWyScratchSlots = 0
	#blockEntryBanks: GPUBuffer[] = []
	#blockEntrySequence = 0
	#blockEntryLayerStrideBytes = 0
	#blockEntryLayersPerBank = 1
	#dResidualBuf: GPUBuffer | undefined
	#dResidualFloats = 0
	#deltaBoundsBuf: GPUBuffer | undefined
	#deltaBoundsFloats = 0
	#readoutCacheBuffer: GPUBuffer | undefined
	#readoutCacheBytes = 0
	#logprobsBuf: GPUBuffer | undefined
	#logprobsCapacityFloats = 0
	#outerSplitBuf: GPUBuffer | undefined
	#cacheBuf: GPUBuffer | undefined
	#cachePlan:
		| {
				readonly sequence: number
				readonly bytes: number
				readonly attention: ReadonlyMap<
					number,
					{
						readonly keys: number
						readonly values: number
						readonly qRot: number
						readonly attended: number
						readonly maxima: number
						readonly denominators: number
						readonly xMid: number
						readonly qPreNorm?: number
						readonly kPreNorm?: number
						readonly projected?: number
					}
				>
				readonly ffn: ReadonlyMap<number, number>
		  }
		| undefined
	#pendingZero = false
	#batchWork = 0
	#batchDispatches = 0
	#plan: TrainPlan | undefined
	#segment = BACKWARD_SEGMENT
	#totalActive = 0
	#adapters: readonly GraphicsAdapterSlot[] = []
	readonly #adapterIndex = new Map<string, GraphicsAdapterSlot>()
	readonly #sections = new Map<string, GraphicsTrainSlot>()
	readonly #overlays = new Map<string, CompactTensor>()
	readonly #overlayMeta = new Map<string, GraphicsOverlaySlot>()
	#lisaPool: readonly number[] = []
	readonly #lisaActive = new Set<number>()
	#lisaTargets: readonly SectionTarget[] = []
	#lisaBlocks = 1
	#lisaInterval: number | undefined
	#lisaFormat: SectionFormat = 'BF16'
	#lisaStochastic = false
	#lisaSeed = 0
	readonly #names = new Set<string>()
	#compensated = false
	#destroyed = false
	#ending: Promise<void> | undefined

	/**
	 * Creates a WebGPU backward engine over a started device, executor context, and base weights.
	 *
	 * @param device - The WebGPU device the engine runs on
	 * @param options - Context, base weight layout, optional base digest, ownership, and shader features
	 */
	constructor(device: GPUDevice, options: GraphicsBackwardOptions) {
		const resolved = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is ExecutorContext =>
						isObject(value) &&
						'memory' in value &&
						'strict' in value &&
						'architecture' in value &&
						'limit' in value,
				),
				weights: requiredOption(
					(value): value is WeightLayout =>
						isObject(value) &&
						'embedding' in value &&
						'blocks' in value &&
						'norm' in value &&
						'length' in value,
				),
				base: optionalOption(isString),
				cap: optionalOption(isNumber),
				features: optionalOption(isRecord),
				languages: optionalOption(
					(value): value is NonNullable<GraphicsBackwardOptions['languages']> =>
						isArray(value) || isObject(value),
				),
				owned: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<GraphicsBackwardOptions>,
			{
				door: 'GraphicsBackward',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'GraphicsBackward')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.cap !== undefined)
						checkCount(candidate.cap, 'A graphics backward engine', 'cap')
					if (candidate.context.architecture.head > BACKWARD_LIMITS.headLimit) {
						throw new InferError(
							`A graphics backward engine supports attention head widths up to ${BACKWARD_LIMITS.headLimit}; received ${candidate.context.architecture.head}.`,
							{
								code: 'UNSUPPORTED',
								context: {
									head: candidate.context.architecture.head,
									limit: BACKWARD_LIMITS.headLimit,
								},
							},
						)
					}
				},
			},
		)
		this.#device = device
		this.#ownsDevice = resolved.owned
		this.#context = resolved.context
		this.#weights = resolved.weights
		this.#base = resolved.base
		this.#limits = readDeviceLimits(device.limits)
		this.#features = readShaderFeatures(device, resolved.context.strict, resolved.features)
		this.#view = new Float32Array(resolved.context.memory.buffer)

		const { architecture, limit, memory } = resolved.context
		const planInput = {
			architecture,
			weights: resolved.weights,
			limit,
			limits: this.#limits,
			count: 1,
			past: 0,
			depth: 0,
			...(resolved.cap === undefined ? {} : { cap: resolved.cap }),
		}
		const banks = planPassBanks(resolved.weights, this.#limits, resolved.cap)
		const rotary = planPassRotary(planInput, banks)
		const rotaryBytes = rotary?.size ?? 0
		if (rotaryBytes > 0) {
			this.#checkBufferBound(rotaryBytes, 'rotary', true)
		}
		const lastBank = banks.at(-1)
		const tailAligned =
			lastBank === undefined
				? 0
				: alignOffset(lastBank.end - lastBank.start, this.#limits.alignment)
		const rotarySpill = rotary !== undefined && rotary.buffer > banks.length
		const bankSizes = banks.map((bank, index) =>
			index === banks.length - 1
				? rotarySpill
					? alignOffset(bank.end - bank.start, 4)
					: tailAligned + rotaryBytes
				: alignOffset(bank.end - bank.start, 4),
		)
		const weightSizes = [...bankSizes, ...(rotarySpill ? [rotaryBytes] : [])]
		const weightBufferCount = weightSizes.length
		this.#banks = banks
		this.#rotaryBuffer = rotary === undefined || rotary.buffer <= 1 ? 1 : 10 + rotary.buffer
		this.#rotaryOffset = rotary?.offset ?? 0
		this.#weightBuffers = (weightBufferCount > 0 ? weightSizes : [16]).map((size) => {
			this.#checkBufferBound(size, 'weights', false)
			return createPassBuffer(device, size)
		})
		const rawMemory = new Uint8Array(memory.buffer)
		const uploadChunk = 64 * 1024 * 1024
		for (const [bankIndex, bank] of this.#banks.entries()) {
			const bankBuf = this.#weightBuffers[bankIndex]
			if (bankBuf === undefined) continue
			buildPassWeights(rawMemory, planInput, {
				bank,
				chunk: uploadChunk,
				write: (offset, data, start, length) => {
					device.queue.writeBuffer(bankBuf, offset, data, start, length)
				},
			})
		}
		if (resolved.weights.blocks.some((block) => block.mixer === 'attention')) {
			const rotaryImage = computeRotaryImage(architecture, limit)
			if (rotaryImage.byteLength > 0) {
				device.queue.writeBuffer(
					this.#resolveBuffer(this.#rotaryBuffer),
					this.#rotaryOffset,
					rotaryImage,
				)
			}
		}

		const uniformStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)
		const uniformSize = alignOffset(
			Math.min(this.#limits.buffer, BACKWARD_LIMITS.uniformCapacity * uniformStride),
			4,
		)
		this.#session = createWGSLSession(device, {
			extensions: {
				f16: this.#features.f16,
				subgroups: this.#features.subgroups,
			},
			...(options.languages === undefined ? {} : { languages: options.languages }),
			uniform: { size: uniformSize },
		})
		this.#scalarBuf = this.#createStorageBuffer(this.#scalarCapacityFloats * 4, 'scalars')
		this.#tokensBuf = this.#createStorageBuffer(this.#tokensCapacity * 4, 'tokens')
		this.#paramBuf = this.#createStorageBuffer(16, 'params')
		this.#gradBuf = this.#createStorageBuffer(16, 'grads')
		this.#firstBuf = this.#createStorageBuffer(16, 'firsts')
		this.#secondBuf = this.#createStorageBuffer(16, 'seconds')
		this.#overlayBuf = this.#createStorageBuffer(16, 'overlays')
	}

	/**
	 * Initializes GPU trainable parameter slabs and AdamW moment buffers for a LoRA adapter or
	 * full-rank section training plan.
	 *
	 * @param plan - The training mode, checkpoint segment width, and target selection
	 */
	async configure(plan: TrainPlan): Promise<void> {
		return this.#serialize(() => this.#configure(plan))
	}

	// Runs `configure` once the commands before it settle.
	async #configure(plan: TrainPlan): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const planOutcome = attempt(() => {
			if (
				typeof plan === 'object' &&
				plan !== null &&
				plan.mode === 'section' &&
				typeof plan.section === 'object' &&
				plan.section !== null &&
				!Array.isArray(plan.section)
			) {
				const { layers, targets, blocks, interval, norms, format, stochastic, seed } = plan.section
				const section: TrainSectionPlan = {
					...(layers === undefined ? {} : { layers }),
					...(targets === undefined ? {} : { targets }),
					...(blocks === undefined ? {} : { blocks }),
					...(interval === undefined ? {} : { interval }),
					...(norms === undefined ? {} : { norms }),
					...(format === undefined ? {} : { format }),
					...(stochastic === undefined ? {} : { stochastic }),
					...(seed === undefined ? {} : { seed }),
				}
				return { ...plan, section }
			}
			return plan
		})
		if (!planOutcome.success) {
			throw new InferError('A section training plan property threw while being read.', {
				code: 'ARGUMENT',
			})
		}
		const snapshot = planOutcome.value
		checkTrainPlan(snapshot, this.#context.architecture)
		if (snapshot.mode === 'adapter') {
			this.#configureAdapter(snapshot)
		} else {
			this.#configureSection(snapshot)
		}
		this.#uploadOverlays()
		await this.#device.queue.onSubmittedWorkDone()
	}

	/** Clears all active accumulated GPU gradient buffers to zero ahead of a new optimizer batch. */
	async zero(): Promise<void> {
		return this.#serialize(() => this.#zero())
	}

	// Runs `zero` once the commands before it settle.
	async #zero(): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		this.#requirePlan()
		this.#pendingZero = true
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes on WebGPU for one token span,
	 * adding its analytical parameter gradients (full `f32` in `strict` mode, or `shader-f16` /
	 * `f16` readout-cache accelerated by default) into the GPU gradient accumulators and reading
	 * back only the 12-byte scalar summary.
	 *
	 * @param example - The token sequence, prompt length, and optional loss weight
	 * @param signal - Cancels the pass; it then rejects with the `ABORT` code
	 * @returns The example's cross-entropy loss and scored token count
	 */
	async accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading> {
		return this.#serialize(() => this.#accumulate(example, signal))
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes over an ordered batch of token
	 * spans, accumulating all examples' gradients into the active gradient slabs before reading back
	 * only the per-example loss summary and returning one reading per span in input order.
	 *
	 * @param examples - The ordered token sequences, prompt boundaries, and optional loss multipliers
	 * @param signal - Cancels the batch; it then rejects with the `ABORT` code
	 * @returns Ordered mean cross-entropy loss and scored token count per example
	 */
	async batch(
		examples: readonly TokenSpan[],
		signal?: AbortSignal,
	): Promise<readonly StepReading[]> {
		return this.#serialize(() => this.#batch(examples, signal))
	}

	// Runs `accumulate` once the commands before it settle: one batch embeds the tokens, one batch
	// runs each block forward, one runs the readout, one runs each block backward, and the last
	// scatters the embedding gradient and reads the scalar summary, with a cooperative pause between
	// batches.
	async #accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		this.#requirePlan()
		checkSignal(signal, 'The backward pass')
		const { architecture, limit } = this.#context
		const { dimension, layers, vocabulary, delta } = architecture
		checkTokenSpan(example, limit, vocabulary)
		const spanWeights = resolveSpanWeights(example)
		const tokens = example.tokens
		const totalLen = tokens.length
		const prompt = example.prompt
		const count = totalLen - prompt
		const scale = example.scale ?? 1
		const detailed = example.detailed === true
		const gradScale = scale / count
		const weightUpload = new Float32Array(spanWeights === undefined ? 0 : count * 2)
		if (spanWeights !== undefined) {
			weightUpload.set(spanWeights.gradScales, 0)
			weightUpload.set(spanWeights.lossWeights, count)
		}
		const segments = computeRowPasses(0, totalLen, this.#segment)
		const maxSegLen = Math.max(1, ...segments.map(([start, end]) => end - start))
		const wl = this.#ensureWorkspace(
			totalLen,
			maxSegLen,
			segments.length,
			totalLen,
			1,
			weightUpload.length,
		)
		if (detailed) this.#ensureLogprobsBuffer(count)
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		checkSignal(signal, 'The backward pass')
		this.#slice = performance.now()
		const numStrips = Math.ceil(vocabulary / wl.readout.strip)
		const scalarWeightsBase = BACKWARD_LIMITS.scalarWords + wl.readout.batch * (4 + numStrips)

		// Write tokens & zero scalar[0] (loss accumulator) on one ordered batch across all phases.
		const tokenBytes = new Uint32Array(totalLen)
		tokenBytes.set(tokens)

		const fault =
			wl.experts === undefined || architecture.moe === undefined
				? undefined
				: wl.experts.counts + architecture.moe.experts + 1
		const deltaLayerIndices = new Map<number, number>(
			Array.from({ length: layers }, (_, layer) => layer)
				.filter((layer) => this.#weights.blocks[layer]?.mixer === 'delta')
				.map((layer, ordinal) => [layer, ordinal]),
		)
		const deltaWinLen = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const deltaMatLen = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaBoundStride = deltaWinLen + deltaMatLen
		const residualBytes = totalLen * dimension * 4
		const attnProjCols = computeProjection(architecture)
		const ffnWidth =
			architecture.width * (architecture.moe === undefined ? 1 : architecture.moe.active)
		const layerFfnWork = 2 * totalLen * dimension * 3 * ffnWidth
		const attnLayerWork =
			2 *
				totalLen *
				(dimension * (attnProjCols + architecture.queries * architecture.head) +
					totalLen * architecture.queries * architecture.head) +
			layerFfnWork
		const deltaLayerWork =
			delta === undefined
				? 0
				: 2 * totalLen * dimension * (computeDeltaProjection(delta) + delta.values * delta.head) +
					layerFfnWork
		this.#batchWork = 0
		this.#batchDispatches = 0

		const { scalars, faultWord, logprobs } = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#tokensBuf }, tokenBytes)
				batch.write({ buffer: this.#scalarBuf }, Float32Array.of(0, count))
				if (weightUpload.length > 0) {
					batch.write(
						{
							buffer: this.#scalarBuf,
							offset: scalarWeightsBase * 4,
						},
						weightUpload,
					)
				}
				if (this.#pendingZero) {
					batch.clear(this.#gradBuf)
					this.#pendingZero = false
				}

				// 1. Embedding forward -> blockEntry[0]
				if (this.#dResidualBuf !== undefined && residualBytes >= 4) {
					batch.clear(this.#dResidualBuf, 0, residualBytes)
				}
				if (fault !== undefined) this.#zeroWorkRange(batch, fault, 1)
				this.#embedForward(batch, totalLen, wl, 0)
				this.#flushIfBudgeted(batch, 0)

				// 2. Checkpointed forward pass storing only block-entry residuals and DeltaNet boundaries.
				for (let layer = 0; layer < layers; layer += 1) {
					if (layer > 0) await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						for (const [t0, t1] of segments) {
							this.#attentionBlockForward(batch, layer, block, t0, t1 - t0, wl, 1, totalLen)
						}
						this.#flushIfBudgeted(batch, attnLayerWork)
					} else if (delta !== undefined) {
						const dIdx = deltaLayerIndices.get(layer) ?? 0
						// Zero segment-0 initial convWin and trajS[0]
						this.#zeroWorkRange(batch, wl.delta.convolution.window, deltaWinLen)
						this.#zeroWorkRange(batch, wl.delta.recurrence.trajectory, deltaMatLen)
						for (const [s, [t0, t1]] of segments.entries()) {
							// Snapshot boundary (convWin, trajS[0]) into #deltaBoundsBuf
							const boundFloatOff = (dIdx * segments.length + s) * deltaBoundStride
							this.#copyWorkToBounds(batch, wl.delta.convolution.window, boundFloatOff, deltaWinLen)
							this.#copyWorkToBounds(
								batch,
								wl.delta.recurrence.trajectory,
								boundFloatOff + deltaWinLen,
								deltaMatLen,
							)
							this.#deltaBlockForward(batch, layer, block, t0, t1 - t0, wl)
						}
						this.#flushIfBudgeted(batch, deltaLayerWork)
					}
				}

				await this.#pause(signal)

				// 3. Final RMSNorm + strip-mined cross-entropy forward & backward.
				this.#readoutBackward(
					batch,
					totalLen,
					prompt,
					segments,
					gradScale,
					wl,
					0,
					0,
					0,
					detailed ? 0 : undefined,
					spanWeights === undefined ? undefined : scalarWeightsBase,
					spanWeights === undefined ? undefined : scalarWeightsBase + count,
				)
				this.#flushIfBudgeted(batch, 2 * totalLen * dimension * vocabulary)

				// 4. Reverse layer sweep with single-block segment recomputation.
				for (let layer = layers - 1; layer >= 0; layer -= 1) {
					await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						this.#attentionBlockBackward(batch, layer, block, segments, totalLen, wl, 1)
						this.#flushIfBudgeted(batch, attnLayerWork * 2.5)
					} else if (delta !== undefined) {
						const dIdx = deltaLayerIndices.get(layer) ?? 0
						this.#deltaBlockBackward(batch, layer, block, segments, dIdx, deltaBoundStride, wl)
						this.#flushIfBudgeted(batch, deltaLayerWork * 2.5)
					}
				}

				// 5. Input embedding scatter-add when token_embd is active in section mode, then read back
				// ONLY 12 scalar bytes: [loss, tokens, normSquared], coalesced with the route fault word
				// where the base routes experts.
				const embSlot = this.#sections.get('top:token_embd')
				if (embSlot !== undefined && this.#dResidualBuf !== undefined) {
					this.#scatterEmbeddingGrad(batch, totalLen, embSlot.offset, 0)
				}
				const detailBytes = detailed ? count * 4 : 0
				const read = this.#readBatchResult(batch, BACKWARD_LIMITS.scalarBytes, fault, detailBytes)
				batch.submit()
				this.#batchWork = 0
				this.#batchDispatches = 0
				const settled = this.#settle(batch)
				executions.push(settled)
				await settled
				return await read
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		checkSignal(signal, 'The backward pass')
		if (fault !== undefined && faultWord !== 0) {
			throw new InferError(
				'A graphics backward pass routed a non-finite router logit or an out-of-range expert; its route fault word is set.',
				{ code: 'ARGUMENT', context: { family: architecture.family } },
			)
		}
		const lossSum = scalars[0] ?? 0
		return this.#buildStepReading(example, lossSum, logprobs, detailed ? 0 : undefined)
	}

	// Executes `batch()` using either strict input-order runs or `!strict` 1D DP length-sorted
	// right-padded buckets with unified sparse-target readout and single readback per chunk.
	async #batch(
		examples: readonly TokenSpan[],
		signal?: AbortSignal,
	): Promise<readonly StepReading[]> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		this.#requirePlan()
		checkSignal(signal, 'The backward pass')
		if (!isArray(examples)) {
			throw new InferError('The backward batch requires an array of token spans.', {
				code: 'ARGUMENT',
			})
		}
		const { limit, architecture } = this.#context
		for (const example of examples) checkTokenSpan(example, limit, architecture.vocabulary)
		if (examples.length === 0) return []
		if (examples.length === 1) {
			const single = examples[0]
			return single === undefined ? [] : [await this.#accumulate(single, signal)]
		}

		const maxChunkScalars = Math.max(1, BACKWARD_LIMITS.scalarWords - 4)
		const chunks = this.#planBatchChunks(examples, maxChunkScalars)

		const readings = new Array<StepReading>(examples.length)
		for (const chunk of chunks) {
			checkSignal(signal, 'The backward pass')
			const chunkReadings = chunk.packed
				? await this.#runPackedChunk(chunk.items, signal)
				: await this.#runPipelinedChunk(chunk.items, signal)
			for (let i = 0; i < chunk.indices.length; i += 1) {
				const originalIndex = chunk.indices[i]
				const reading = chunkReadings[i]
				if (originalIndex !== undefined && reading !== undefined) {
					readings[originalIndex] = reading
				}
			}
		}
		return readings
	}

	// Plans packed and pipelined chunks; preserves input order in strict mode, or sorts descending
	// by length and runs a calibrated 1D DP bucket partition outside strict mode.
	#planBatchChunks(
		examples: readonly TokenSpan[],
		maxChunkScalars: number,
	): ReadonlyArray<{
		readonly packed: boolean
		readonly items: readonly TokenSpan[]
		readonly indices: readonly number[]
	}> {
		const chunks: Array<{
			readonly packed: boolean
			readonly items: readonly TokenSpan[]
			readonly indices: readonly number[]
		}> = []
		if (this.#context.strict) {
			const seqQueue: Array<{
				readonly example: TokenSpan
				readonly index: number
			}> = []
			const run: Array<{
				readonly example: TokenSpan
				readonly index: number
			}> = []
			for (let index = 0; index < examples.length; index += 1) {
				const example = examples[index]
				if (example === undefined) continue
				if (run.length > 0 && run[0]?.example.tokens.length !== example.tokens.length) {
					this.#appendBatchRun(run, seqQueue, chunks, maxChunkScalars)
					run.length = 0
				}
				run.push({ example, index })
			}
			if (run.length > 0) this.#appendBatchRun(run, seqQueue, chunks, maxChunkScalars)
			this.#flushSequentialQueue(seqQueue, chunks, maxChunkScalars)
			return chunks
		}

		const sorted = examples
			.map((example, index) => ({ example, index }))
			.sort((a, b) => b.example.tokens.length - a.example.tokens.length || a.index - b.index)
		const n = sorted.length
		const layers = Math.max(1, this.#context.architecture.layers)
		const attnLayers = this.#weights.blocks.filter((b) => b.mixer === 'attention').length
		const cFixed = 13.274
		const cLinear = 0.009295
		const cAttn = 5.13e-6 * (attnLayers / layers)
		const maxBCache = new Map<number, number>()
		const dp = new Float64Array(n + 1).fill(Number.POSITIVE_INFINITY)
		const prev = new Int32Array(n + 1).fill(-1)
		dp[0] = 0
		for (let j = 1; j <= n; j += 1) {
			for (let i = j - 1; i >= 0; i -= 1) {
				const B = j - i
				const P = sorted[i]?.example.tokens.length ?? 0
				if (B >= 2 && B > this.#cachedFitPackedBatch(P, maxChunkScalars, maxBCache)) break
				const cost = (dp[i] ?? 0) + cFixed + B * P * cLinear + B * P * P * cAttn
				if (cost < (dp[j] ?? Number.POSITIVE_INFINITY)) {
					dp[j] = cost
					prev[j] = i
				}
			}
		}

		const ranges: Array<readonly [start: number, end: number]> = []
		const tail = { cursor: n }
		while (tail.cursor > 0) {
			const start = prev[tail.cursor] ?? 0
			ranges.push([start, tail.cursor])
			tail.cursor = start
		}
		ranges.reverse()

		const seqQueue: Array<{
			readonly example: TokenSpan
			readonly index: number
		}> = []
		for (const [start, end] of ranges) {
			const slice = sorted.slice(start, end)
			if (slice.length >= 2) {
				this.#flushSequentialQueue(seqQueue, chunks, maxChunkScalars)
				chunks.push({
					packed: true,
					items: slice.map((entry) => entry.example),
					indices: slice.map((entry) => entry.index),
				})
			} else {
				seqQueue.push(...slice)
			}
		}
		this.#flushSequentialQueue(seqQueue, chunks, maxChunkScalars)
		return chunks
	}

	// Appends one same-length run as packed B × L chunks when profitable, or queues it sequentially.
	#appendBatchRun(
		run: ReadonlyArray<{
			readonly example: TokenSpan
			readonly index: number
		}>,
		seqQueue: Array<{
			readonly example: TokenSpan
			readonly index: number
		}>,
		chunks: Array<{
			readonly packed: boolean
			readonly items: readonly TokenSpan[]
			readonly indices: readonly number[]
		}>,
		maxChunkScalars: number,
	): void {
		const seqLen = run[0]?.example.tokens.length ?? 0
		const maxB = run.length >= 2 ? this.#fitPackedBatch(seqLen, run.length) : 1
		if (maxB < 2) {
			seqQueue.push(...run)
			return
		}
		this.#flushSequentialQueue(seqQueue, chunks, maxChunkScalars)
		for (let offset = 0; offset < run.length; offset += maxB) {
			const slice = run.slice(offset, Math.min(run.length, offset + maxB))
			if (slice.length >= 2) {
				chunks.push({
					packed: true,
					items: slice.map((entry) => entry.example),
					indices: slice.map((entry) => entry.index),
				})
			} else {
				seqQueue.push(...slice)
			}
		}
	}

	// Memoizes `#fitPackedBatch` across candidate DP breakpoints for distinct sequence lengths.
	#cachedFitPackedBatch(
		seqLen: number,
		maxChunkScalars: number,
		cache: Map<number, number>,
	): number {
		const hit = cache.get(seqLen)
		if (hit !== undefined) return hit
		const fit = this.#fitPackedBatch(seqLen, maxChunkScalars)
		cache.set(seqLen, fit)
		return fit
	}

	// Flushes buffered sequential examples into bounded single-readback pipelined chunks.
	#flushSequentialQueue(
		seqQueue: Array<{
			readonly example: TokenSpan
			readonly index: number
		}>,
		chunks: Array<{
			readonly packed: boolean
			readonly items: readonly TokenSpan[]
			readonly indices: readonly number[]
		}>,
		maxChunkScalars: number,
	): void {
		for (let offset = 0; offset < seqQueue.length; offset += maxChunkScalars) {
			const slice = seqQueue.slice(offset, offset + maxChunkScalars)
			chunks.push({
				packed: false,
				items: slice.map((entry) => entry.example),
				indices: slice.map((entry) => entry.index),
			})
		}
		seqQueue.length = 0
	}

	// Returns the largest packed batch count in `[2, maxCount]` that fits workspace, dResidual, and
	// blockEntry device bounds for sequence length `seqLen`, or `1` when packing does not fit.
	#fitPackedBatch(seqLen: number, maxCount: number): number {
		const { architecture } = this.#context
		const { dimension, queries, groups, head, vocabulary, width, delta, moe } = architecture
		const maxB = Math.min(maxCount, BACKWARD_LIMITS.scalarWords - 4)
		if (maxB < 2) return 1
		const maxRank = Math.max(1, ...this.#adapters.map((pair) => pair.rank))
		const readoutStrip = Math.min(VOCABULARY_STRIP, vocabulary)
		const segments = computeRowPasses(0, seqLen, this.#segment)
		const maxSeg = Math.max(1, ...segments.map(([start, end]) => end - start))
		const kvSpan = groups * head
		const qWidth = queries * head
		const attnProj = computeProjection(architecture)
		const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
		const deltaChannels = delta === undefined ? 0 : computeChannels(delta)
		const deltaInner = delta === undefined ? 0 : delta.values * delta.head
		const deltaQkWidth = delta === undefined ? 0 : delta.keys * delta.head
		const deltaValues = delta === undefined ? 0 : delta.values
		const deltaMatLen = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const projStride = Math.max(attnProj, deltaStride, 2 * width)
		const gatedWidth = Math.max(2 * width, 2 * deltaInner)
		const prodWidth = Math.max(width, deltaInner)
		const maxNormHeads = Math.max(1, queries, groups, deltaValues)
		const deltaLayers = this.#weights.blocks.filter((b) => b.mixer === 'delta').length
		const deltaBoundStride =
			delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * deltaChannels + deltaMatLen
		const maxBinding = Math.min(
			this.#limits.binding,
			this.#limits.buffer,
			BACKWARD_LIMITS.bufferLimit,
		)
		const maxBuffer = Math.min(this.#limits.buffer, BACKWARD_LIMITS.bufferLimit)

		for (let candidate = maxB; candidate >= 2; candidate -= 1) {
			const totalLen = candidate * seqLen
			const segLen = candidate * maxSeg
			const layout = this.#computeWorkLayout({
				totalLen,
				segLen,
				dimension,
				kvSpan,
				qWidth,
				queries,
				projStride,
				gatedWidth,
				prodWidth,
				maxNormHeads,
				deltaChannels,
				deltaInner,
				deltaQkWidth,
				deltaValues,
				deltaMatLen,
				deltaBatches: candidate,
				readoutStrip,
				readoutBatch: this.#computeReadoutBatch(segLen, readoutStrip),
				maxRank,
				width,
				experts: moe?.experts ?? 0,
				active: moe?.active ?? 1,
			})
			const workBytes = Math.max(16, alignOffset(layout.floats * 4, 4))
			const kvStride = alignOffset(Math.max(4, totalLen * kvSpan), 4)
			const layerBytes = Math.max(16, alignOffset(2 * kvStride * 4, 4))
			const singleEntryBytes = Math.max(
				16,
				alignOffset(totalLen * dimension * 4, this.#limits.alignment),
			)
			const dResBytes = Math.max(16, alignOffset(totalLen * dimension * 4, 4))
			const boundsBytes =
				delta === undefined || deltaLayers === 0
					? 0
					: Math.max(
							16,
							alignOffset(deltaLayers * candidate * segments.length * deltaBoundStride * 4, 4),
						)
			if (
				workBytes <= maxBinding &&
				layerBytes <= maxBinding &&
				dResBytes + this.#limits.alignment <= maxBinding &&
				singleEntryBytes <= maxBuffer &&
				boundsBytes <= maxBuffer
			) {
				return candidate
			}
		}
		return 1
	}

	// Executes a packed `B × L` chunk of identical-length attention examples inside one command queue
	// lifecycle and reads back all `B` example losses together at the end.
	async #runPackedChunk(
		chunk: readonly TokenSpan[],
		signal?: AbortSignal,
	): Promise<readonly StepReading[]> {
		const first = chunk[0]
		if (first === undefined) return []
		const batchCount = chunk.length
		const seqLen = Math.max(1, ...chunk.map((ex) => ex.tokens.length))
		const packedTotal = batchCount * seqLen
		const { architecture } = this.#context
		const { dimension, layers, vocabulary, delta } = architecture
		const segments = computeRowPasses(0, seqLen, this.#segment)
		const maxSegLen = Math.max(1, ...segments.map(([start, end]) => end - start))
		const packedSegLen = batchCount * maxSegLen
		const deltaLayerIndices = new Map(
			Array.from({ length: layers }, (_, layer) => layer)
				.filter((layer) => this.#weights.blocks[layer]?.mixer === 'delta')
				.map((layer, ordinal) => [layer, ordinal]),
		)
		const deltaWinLen = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const deltaMatLen = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaBoundStride = deltaWinLen + deltaMatLen

		const { bases: detailBases, floats: detailFloats } = this.#planDetailedSpans(chunk)
		const rowExample: number[] = []
		const rowGather: number[] = []
		const rowTargets: number[] = []
		const rowGradScales: number[] = []
		const rowLossWeights: number[] = []
		const rowDetailOffsets: number[] = []
		for (let b = 0; b < batchCount; b += 1) {
			const ex = chunk[b]
			if (ex === undefined) continue
			const exLen = ex.tokens.length
			const exCount = exLen - ex.prompt
			const exScale = ex.scale ?? 1
			const spanWeights = resolveSpanWeights(ex)
			const exDetailBase = detailBases[b]
			for (let i = 0; i < exCount; i += 1) {
				const gs =
					spanWeights === undefined
						? Math.fround(exScale / exCount)
						: (spanWeights.gradScales[i] ?? 0)
				if (spanWeights !== undefined && gs === 0 && ex.detailed !== true) continue
				rowExample.push(b)
				rowGather.push(b * seqLen + (ex.prompt - 1 + i))
				rowTargets.push(ex.tokens[ex.prompt + i] ?? 0)
				rowGradScales.push(gs)
				rowLossWeights.push(spanWeights === undefined ? 1 : (spanWeights.lossWeights[i] ?? 0))
				rowDetailOffsets.push(exDetailBase === undefined ? -1 : exDetailBase + i)
			}
		}
		const activeRows = rowGather.length
		const lengthsOffset = packedTotal
		const gatherIndicesOffset = packedTotal + batchCount
		const targetsOffset = gatherIndicesOffset + activeRows
		const tokenUpload = new Uint32Array(targetsOffset + activeRows)
		for (let b = 0; b < batchCount; b += 1) {
			const ex = chunk[b]
			if (ex === undefined) continue
			tokenUpload.set(ex.tokens, b * seqLen)
			tokenUpload[lengthsOffset + b] = ex.tokens.length
		}
		tokenUpload.set(rowGather, gatherIndicesOffset)
		tokenUpload.set(rowTargets, targetsOffset)

		const weightUpload = new Float32Array(activeRows * 2)
		weightUpload.set(rowGradScales, 0)
		weightUpload.set(rowLossWeights, activeRows)

		if (detailFloats > 0) this.#ensureLogprobsBuffer(detailFloats)
		const wl = this.#ensureWorkspace(
			packedTotal,
			packedSegLen,
			segments.length,
			tokenUpload.length,
			batchCount,
			weightUpload.length,
		)
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		checkSignal(signal, 'The backward pass')
		this.#slice = performance.now()
		const numStrips = Math.ceil(vocabulary / wl.readout.strip)
		const scalarWeightsBase = BACKWARD_LIMITS.scalarWords + wl.readout.batch * (4 + numStrips)

		const fault =
			wl.experts === undefined || architecture.moe === undefined
				? undefined
				: wl.experts.counts + architecture.moe.experts + 1
		const residualBytes = packedTotal * dimension * 4
		const attnProjCols = computeProjection(architecture)
		const ffnWidth =
			architecture.width * (architecture.moe === undefined ? 1 : architecture.moe.active)
		const layerFfnWork = 2 * packedTotal * dimension * 3 * ffnWidth
		const attnLayerWork =
			2 *
				packedTotal *
				(dimension * (attnProjCols + architecture.queries * architecture.head) +
					seqLen * architecture.queries * architecture.head) +
			layerFfnWork
		const deltaLayerWork =
			delta === undefined
				? 0
				: 2 *
						packedTotal *
						dimension *
						(computeDeltaProjection(delta) + delta.values * delta.head) +
					layerFfnWork
		const scalarHeaderWords = 4 + batchCount
		const scalarClear = new Float32Array(scalarHeaderWords)
		this.#batchWork = 0
		this.#batchDispatches = 0

		const { scalars, faultWord, logprobs } = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#tokensBuf }, tokenUpload)
				batch.write({ buffer: this.#scalarBuf }, scalarClear)
				if (weightUpload.length > 0) {
					batch.write(
						{
							buffer: this.#scalarBuf,
							offset: scalarWeightsBase * 4,
						},
						weightUpload,
					)
				}
				if (this.#pendingZero) {
					batch.clear(this.#gradBuf)
					this.#pendingZero = false
				}
				if (this.#dResidualBuf !== undefined && residualBytes >= 4) {
					batch.clear(this.#dResidualBuf, 0, residualBytes)
				}
				if (fault !== undefined) this.#zeroWorkRange(batch, fault, 1)

				// 1. Embedding forward across all packed tokens -> blockEntry[0]
				this.#embedForward(batch, packedTotal, wl, 0)
				this.#flushIfBudgeted(batch, 0)

				// 2. Checkpointed forward pass over attention and DeltaNet blocks with packed batchCount.
				for (let layer = 0; layer < layers; layer += 1) {
					if (layer > 0) await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						for (const [t0, t1] of segments) {
							this.#attentionBlockForward(batch, layer, block, t0, t1 - t0, wl, batchCount, seqLen)
						}
						this.#flushIfBudgeted(batch, attnLayerWork)
					} else if (delta !== undefined) {
						const dIdx = deltaLayerIndices.get(layer) ?? 0
						this.#zeroWorkRange(batch, wl.delta.convolution.window, batchCount * deltaWinLen)
						this.#zeroWorkRange(batch, wl.delta.recurrence.state, batchCount * deltaMatLen)
						for (const [s, [t0, t1]] of segments.entries()) {
							for (let b = 0; b < batchCount; b += 1) {
								const boundFloatOff =
									((dIdx * batchCount + b) * segments.length + s) * deltaBoundStride
								this.#copyWorkToBounds(
									batch,
									wl.delta.convolution.window + b * deltaWinLen,
									boundFloatOff,
									deltaWinLen,
								)
								this.#copyWorkToBounds(
									batch,
									wl.delta.recurrence.state + b * deltaMatLen,
									boundFloatOff + deltaWinLen,
									deltaMatLen,
								)
							}
							this.#deltaBlockForward(batch, layer, block, t0, t1 - t0, wl, batchCount, seqLen)
						}
						this.#flushIfBudgeted(batch, deltaLayerWork)
					}
				}

				await this.#pause(signal)

				// 3. Final RMSNorm + strip-mined cross-entropy forward & backward over active sparse rows.
				this.#readoutBackwardSparse(
					batch,
					packedTotal,
					activeRows,
					rowExample,
					rowDetailOffsets,
					gatherIndicesOffset,
					targetsOffset,
					scalarWeightsBase,
					wl,
				)
				this.#flushIfBudgeted(batch, 2 * activeRows * dimension * vocabulary)

				// 4. Reverse layer sweep with packed segment recomputation.
				for (let layer = layers - 1; layer >= 0; layer -= 1) {
					await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						this.#attentionBlockBackward(batch, layer, block, segments, seqLen, wl, batchCount)
						this.#flushIfBudgeted(batch, attnLayerWork * 2.5)
					} else if (delta !== undefined) {
						const dIdx = deltaLayerIndices.get(layer) ?? 0
						this.#deltaBlockBackward(
							batch,
							layer,
							block,
							segments,
							dIdx,
							deltaBoundStride,
							wl,
							batchCount,
							seqLen,
						)
						this.#flushIfBudgeted(batch, deltaLayerWork * 2.5)
					}
				}

				// 5. Length-guarded input embedding scatter-add + single scalar readback for all B examples.
				const embSlot = this.#sections.get('top:token_embd')
				if (embSlot !== undefined && this.#dResidualBuf !== undefined) {
					this.#scatterEmbeddingGrad(batch, packedTotal, embSlot.offset, 0, lengthsOffset, seqLen)
				}
				const scalarBytes = scalarHeaderWords * 4
				const read = this.#readBatchResult(batch, scalarBytes, fault, detailFloats * 4)
				batch.submit()
				this.#batchWork = 0
				this.#batchDispatches = 0
				const settled = this.#settle(batch)
				executions.push(settled)
				await settled
				return await read
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		checkSignal(signal, 'The backward pass')
		if (fault !== undefined && faultWord !== 0) {
			throw new InferError(
				'A graphics backward pass routed a non-finite router logit or an out-of-range expert; its route fault word is set.',
				{ code: 'ARGUMENT', context: { family: architecture.family } },
			)
		}
		return chunk.map((ex, b) =>
			this.#buildStepReading(ex, scalars[4 + b] ?? 0, logprobs, detailBases[b]),
		)
	}

	// Executes heterogeneous or DeltaNet examples sequentially over one GPU command stream and one
	// trailing scalar readback so intermediate examples avoid host round-trips.
	async #runPipelinedChunk(
		chunk: readonly TokenSpan[],
		signal?: AbortSignal,
	): Promise<readonly StepReading[]> {
		if (chunk.length === 0) return []
		const { architecture } = this.#context
		const { dimension, layers, vocabulary, delta } = architecture
		const maxLen = Math.max(1, ...chunk.map((ex) => ex.tokens.length))
		const maxSegments = computeRowPasses(0, maxLen, this.#segment)
		const maxSegLen = Math.max(1, ...maxSegments.map(([start, end]) => end - start))
		const totalTokens = chunk.reduce((acc, ex) => acc + ex.tokens.length, 0)
		const spanWeightList = chunk.map((ex) => resolveSpanWeights(ex))
		const totalWeightFloats = spanWeightList.reduce(
			(acc, sw) => acc + (sw === undefined ? 0 : sw.count * 2),
			0,
		)
		const { bases: detailBases, floats: detailFloats } = this.#planDetailedSpans(chunk)
		if (detailFloats > 0) this.#ensureLogprobsBuffer(detailFloats)
		const wl = this.#ensureWorkspace(
			maxLen,
			maxSegLen,
			maxSegments.length,
			totalTokens,
			1,
			totalWeightFloats,
		)
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		checkSignal(signal, 'The backward pass')
		this.#slice = performance.now()

		const tokenUpload = new Uint32Array(totalTokens)
		const tokenOffsets: number[] = []
		const weightOffsets: Array<number | undefined> = []
		const weightUpload = new Float32Array(totalWeightFloats)
		const wCursor = { offset: 0 }
		const cursor = { offset: 0 }
		for (let idx = 0; idx < chunk.length; idx += 1) {
			const ex = chunk[idx]
			if (ex === undefined) continue
			tokenOffsets.push(cursor.offset)
			tokenUpload.set(ex.tokens, cursor.offset)
			cursor.offset += ex.tokens.length
			const sw = spanWeightList[idx]
			if (sw === undefined) {
				weightOffsets.push(undefined)
			} else {
				weightOffsets.push(wCursor.offset)
				weightUpload.set(sw.gradScales, wCursor.offset)
				weightUpload.set(sw.lossWeights, wCursor.offset + sw.count)
				wCursor.offset += sw.count * 2
			}
		}

		const fault =
			wl.experts === undefined || architecture.moe === undefined
				? undefined
				: wl.experts.counts + architecture.moe.experts + 1
		const deltaLayerIndices = new Map<number, number>(
			Array.from({ length: layers }, (_, layer) => layer)
				.filter((layer) => this.#weights.blocks[layer]?.mixer === 'delta')
				.map((layer, ordinal) => [layer, ordinal]),
		)
		const deltaWinLen = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const deltaMatLen = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaBoundStride = deltaWinLen + deltaMatLen
		const attnProjCols = computeProjection(architecture)
		const ffnWidth =
			architecture.width * (architecture.moe === undefined ? 1 : architecture.moe.active)
		const scalarHeaderWords = 4 + chunk.length
		const scalarClear = new Float32Array(scalarHeaderWords)
		this.#batchWork = 0
		this.#batchDispatches = 0
		const numStrips = Math.ceil(vocabulary / wl.readout.strip)
		const scalarWeightsBase = BACKWARD_LIMITS.scalarWords + wl.readout.batch * (4 + numStrips)

		const { scalars, faultWord, logprobs } = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#tokensBuf }, tokenUpload)
				batch.write({ buffer: this.#scalarBuf }, scalarClear)
				if (weightUpload.length > 0) {
					batch.write(
						{
							buffer: this.#scalarBuf,
							offset: scalarWeightsBase * 4,
						},
						weightUpload,
					)
				}
				if (this.#pendingZero) {
					batch.clear(this.#gradBuf)
					this.#pendingZero = false
				}
				if (fault !== undefined) this.#zeroWorkRange(batch, fault, 1)

				for (let idx = 0; idx < chunk.length; idx += 1) {
					if (idx > 0) await this.#pause(signal)
					const ex = chunk[idx]
					if (ex === undefined) continue
					const tokenOffset = tokenOffsets[idx] ?? 0
					const totalLen = ex.tokens.length
					const prompt = ex.prompt
					const count = totalLen - prompt
					const scale = ex.scale ?? 1
					const gradScale = scale / count
					const segments = computeRowPasses(0, totalLen, this.#segment)
					const residualBytes = totalLen * dimension * 4
					const layerFfnWork = 2 * totalLen * dimension * 3 * ffnWidth
					const attnLayerWork =
						2 *
							totalLen *
							(dimension * (attnProjCols + architecture.queries * architecture.head) +
								totalLen * architecture.queries * architecture.head) +
						layerFfnWork
					const deltaLayerWork =
						delta === undefined
							? 0
							: 2 *
									totalLen *
									dimension *
									(computeDeltaProjection(delta) + delta.values * delta.head) +
								layerFfnWork

					if (this.#dResidualBuf !== undefined && residualBytes >= 4) {
						batch.clear(this.#dResidualBuf, 0, residualBytes)
					}
					this.#embedForward(batch, totalLen, wl, tokenOffset)
					this.#flushIfBudgeted(batch, 0)

					for (let layer = 0; layer < layers; layer += 1) {
						if (layer > 0) await this.#pause(signal)
						const block = this.#weights.blocks[layer]
						if (block === undefined) continue
						if (block.mixer === 'attention') {
							for (const [t0, t1] of segments) {
								this.#attentionBlockForward(batch, layer, block, t0, t1 - t0, wl, 1, totalLen)
							}
							this.#flushIfBudgeted(batch, attnLayerWork)
						} else if (delta !== undefined) {
							const dIdx = deltaLayerIndices.get(layer) ?? 0
							this.#zeroWorkRange(batch, wl.delta.convolution.window, deltaWinLen)
							this.#zeroWorkRange(batch, wl.delta.recurrence.trajectory, deltaMatLen)
							for (const [s, [t0, t1]] of segments.entries()) {
								const boundFloatOff = (dIdx * segments.length + s) * deltaBoundStride
								this.#copyWorkToBounds(
									batch,
									wl.delta.convolution.window,
									boundFloatOff,
									deltaWinLen,
								)
								this.#copyWorkToBounds(
									batch,
									wl.delta.recurrence.trajectory,
									boundFloatOff + deltaWinLen,
									deltaMatLen,
								)
								this.#deltaBlockForward(batch, layer, block, t0, t1 - t0, wl, 1, totalLen)
							}
							this.#flushIfBudgeted(batch, deltaLayerWork)
						}
					}

					await this.#pause(signal)
					const wOff = weightOffsets[idx]
					this.#readoutBackward(
						batch,
						totalLen,
						prompt,
						segments,
						gradScale,
						wl,
						tokenOffset,
						0,
						4 + idx,
						detailBases[idx],
						wOff === undefined ? undefined : scalarWeightsBase + wOff,
						wOff === undefined ? undefined : scalarWeightsBase + wOff + count,
					)
					this.#flushIfBudgeted(batch, 2 * totalLen * dimension * vocabulary)

					for (let layer = layers - 1; layer >= 0; layer -= 1) {
						await this.#pause(signal)
						const block = this.#weights.blocks[layer]
						if (block === undefined) continue
						if (block.mixer === 'attention') {
							this.#attentionBlockBackward(batch, layer, block, segments, totalLen, wl, 1)
							this.#flushIfBudgeted(batch, attnLayerWork * 2.5)
						} else if (delta !== undefined) {
							const dIdx = deltaLayerIndices.get(layer) ?? 0
							this.#deltaBlockBackward(
								batch,
								layer,
								block,
								segments,
								dIdx,
								deltaBoundStride,
								wl,
								1,
								totalLen,
							)
							this.#flushIfBudgeted(batch, deltaLayerWork * 2.5)
						}
					}

					const embSlot = this.#sections.get('top:token_embd')
					if (embSlot !== undefined && this.#dResidualBuf !== undefined) {
						this.#scatterEmbeddingGrad(batch, totalLen, embSlot.offset, tokenOffset)
					}
					if (fault !== undefined && idx < chunk.length - 1) {
						// Fault check runs once after the chunk; only reset non-fault state if needed.
					}
				}

				const scalarBytes = scalarHeaderWords * 4
				const read = this.#readBatchResult(batch, scalarBytes, fault, detailFloats * 4)
				batch.submit()
				this.#batchWork = 0
				this.#batchDispatches = 0
				const settled = this.#settle(batch)
				executions.push(settled)
				await settled
				return await read
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		checkSignal(signal, 'The backward pass')
		if (fault !== undefined && faultWord !== 0) {
			throw new InferError(
				'A graphics backward pass routed a non-finite router logit or an out-of-range expert; its route fault word is set.',
				{ code: 'ARGUMENT', context: { family: architecture.family } },
			)
		}
		return chunk.map((ex, idx) =>
			this.#buildStepReading(ex, scalars[4 + idx] ?? 0, logprobs, detailBases[idx]),
		)
	}

	/**
	 * Clips accumulated gradients to `update.clip`, applies one on-device decoupled AdamW step in
	 * place, rotates LISA blocks when scheduled, and returns the pre-clip global L2 gradient norm
	 * by reading back only 12 scalar bytes.
	 *
	 * @param update - The optimizer step index, learning rate, decay, moments, epsilon, and clip bound
	 * @param signal - Cancels the step; it then rejects with the `ABORT` code
	 * @returns The pre-clip global L2 gradient norm
	 */
	async step(update: OptimizerStep, signal?: AbortSignal): Promise<number> {
		return this.#serialize(() => this.#step(update, signal))
	}

	// Runs `step` once the commands before it settle: one batch runs every AdamW pass and reads the
	// scalar summary.
	async #step(update: OptimizerStep, signal?: AbortSignal): Promise<number> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The optimizer step')
		checkOptimizerStep(update, this.#names)
		const gradScale = update.scale ?? 1
		const activeSlices =
			plan.mode === 'adapter'
				? this.#adapters.flatMap((pair) => [
						{
							name: pair.down.name,
							offset: pair.down.offset,
							length: pair.down.length,
							localStep: update.step,
							shape: pair.down.shape,
						},
						{
							name: pair.up.name,
							offset: pair.up.offset,
							length: pair.up.length,
							localStep: update.step,
							shape: pair.up.shape,
						},
					])
				: this.#sortedSectionSlots().map((slot) => ({
						name: slot.name,
						offset: slot.offset,
						length: slot.length,
						localStep: this.#computeSectionStep(slot, update.step),
						shape: slot.shape,
					}))
		const slices = buildAdamWSlices(activeSlices, update)
		const compensated = update.compensated === true
		if (compensated) {
			if (this.#compBuf === undefined) {
				this.#compBuf = this.#createSlicedStorageBuffer(
					Math.max(16, this.#totalActive * 4),
					'compensations',
				)
				this.#bindingCache.clear()
			}
		} else if (this.#compBuf !== undefined) {
			this.#compBuf.destroy()
			this.#compBuf = undefined
			this.#bindingCache.clear()
		}
		const bindings: readonly [PassBinding, PassBinding, PassBinding, PassBinding, PassBinding] = [
			{ buffer: 2, offset: 0, size: this.#paramBuf.size },
			{ buffer: 3, offset: 0, size: this.#gradBuf.size },
			{ buffer: 4, offset: 0, size: this.#firstBuf.size },
			{ buffer: 5, offset: 0, size: this.#secondBuf.size },
			{ buffer: 6, offset: 0, size: this.#scalarBuf.size },
		]
		const passes = buildAdamWPasses(this.#limits, bindings, {
			total: this.#totalActive,
			update,
			gradScale,
			...(compensated && this.#compBuf !== undefined
				? {
						compensation: {
							buffer: -2,
							offset: 0,
							size: this.#compBuf.size,
						},
					}
				: {}),
			slices,
		})
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		this.#compensated = compensated
		const scalars = await this.#finishBatches(async (executions) => {
			const { read } = this.#record('step', executions, (batch) => {
				if (this.#pendingZero) {
					batch.clear(this.#gradBuf)
					this.#pendingZero = false
				}
				for (const pass of passes) {
					this.#dispatchCorePass(batch, pass)
				}
				return {
					read: batch.read(this.#scalarBuf, 0, BACKWARD_LIMITS.scalarBytes),
				}
			})
			await Promise.all(executions)
			return new Float32Array(await read)
		})
		checkSignal(signal, 'The optimizer step')
		const norm = Math.sqrt(scalars[2] ?? 0)

		if (
			plan.mode === 'section' &&
			this.#lisaInterval !== undefined &&
			update.step % this.#lisaInterval === 0
		) {
			await this.#rotateLisa(Math.floor(update.step / this.#lisaInterval), update.step)
		}
		return norm
	}

	/**
	 * Measures every active trainable tensor's gradient, peak, weight, and projected AdamW update
	 * norms in `Float64` without mutating GPU parameters, gradients, or moments. Readings follow
	 * `snapshot` order and omit inactive LISA overlays.
	 *
	 * @param update - The optimizer hyperparameters the following `step` call will apply
	 * @param signal - Cancels the measurement; it then rejects with the `ABORT` code
	 * @returns Ordered diagnostic readings for each active trainable tensor
	 */
	async measure(update: OptimizerStep, signal?: AbortSignal): Promise<readonly ParameterReading[]> {
		return this.#serialize(() => this.#measure(update, signal))
	}

	// Runs `measure` once the commands before it settle, reading active slabs cleanly in one batch.
	async #measure(
		update: OptimizerStep,
		signal?: AbortSignal,
	): Promise<readonly ParameterReading[]> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The parameter measurement')
		checkOptimizerStep(update, this.#names)
		const withComp = this.#compensated && this.#compBuf !== undefined
		const buffers = this.#pendingZero
			? [
					this.#paramBuf,
					this.#firstBuf,
					this.#secondBuf,
					...(withComp && this.#compBuf !== undefined ? [this.#compBuf] : []),
				]
			: [
					this.#paramBuf,
					this.#gradBuf,
					this.#firstBuf,
					this.#secondBuf,
					...(withComp && this.#compBuf !== undefined ? [this.#compBuf] : []),
				]
		const reads = await this.#readFloatBuffers(buffers, this.#totalActive)
		checkSignal(signal, 'The parameter measurement')
		const paramsHost = reads[0] ?? new Float32Array(0)
		const gradsHost = this.#pendingZero
			? new Float32Array(this.#totalActive)
			: (reads[1] ?? new Float32Array(0))
		const firstHost = reads[this.#pendingZero ? 1 : 2] ?? new Float32Array(0)
		const secondHost = reads[this.#pendingZero ? 2 : 3] ?? new Float32Array(0)
		const compHost = withComp
			? (reads[this.#pendingZero ? 3 : 4] ?? new Float32Array(0))
			: undefined
		const gradScale = update.scale ?? 1
		let normSq = 0
		for (let index = 0; index < this.#totalActive; index += 1) {
			const val = (gradsHost[index] ?? 0) * gradScale
			normSq += val * val
		}
		const norm = Math.sqrt(normSq)
		const clipScale = update.clip > 0 && norm > update.clip ? update.clip / (norm + 1e-12) : 1
		const out: ParameterReading[] = []
		if (plan.mode === 'adapter') {
			for (const pair of this.#adapters) {
				out.push(
					computeParameterReading(
						{
							name: pair.down.name,
							shape: pair.down.shape,
							values: paramsHost.subarray(pair.down.offset, pair.down.offset + pair.down.length),
							first: firstHost.subarray(pair.down.offset, pair.down.offset + pair.down.length),
							second: secondHost.subarray(pair.down.offset, pair.down.offset + pair.down.length),
							...(compHost === undefined
								? {}
								: {
										compensation: compHost.subarray(
											pair.down.offset,
											pair.down.offset + pair.down.length,
										),
									}),
						},
						gradsHost.subarray(pair.down.offset, pair.down.offset + pair.down.length),
						update,
						clipScale,
						update.step,
					),
					computeParameterReading(
						{
							name: pair.up.name,
							shape: pair.up.shape,
							values: paramsHost.subarray(pair.up.offset, pair.up.offset + pair.up.length),
							first: firstHost.subarray(pair.up.offset, pair.up.offset + pair.up.length),
							second: secondHost.subarray(pair.up.offset, pair.up.offset + pair.up.length),
							...(compHost === undefined
								? {}
								: {
										compensation: compHost.subarray(
											pair.up.offset,
											pair.up.offset + pair.up.length,
										),
									}),
						},
						gradsHost.subarray(pair.up.offset, pair.up.offset + pair.up.length),
						update,
						clipScale,
						update.step,
					),
				)
			}
			return Object.freeze(out)
		}
		for (const slot of this.#sortedSectionSlots()) {
			const localStep = this.#computeSectionStep(slot, update.step)
			out.push(
				computeParameterReading(
					{
						name: slot.name,
						shape: slot.shape,
						values: paramsHost.subarray(slot.offset, slot.offset + slot.length),
						first: firstHost.subarray(slot.offset, slot.offset + slot.length),
						second: secondHost.subarray(slot.offset, slot.offset + slot.length),
						...(compHost === undefined
							? {}
							: {
									compensation: compHost.subarray(slot.offset, slot.offset + slot.length),
								}),
					},
					gradsHost.subarray(slot.offset, slot.offset + slot.length),
					update,
					clipScale,
					localStep,
				),
			)
		}
		return Object.freeze(out)
	}

	/**
	 * Materializes all trainable parameter values and AdamW moments as ordered `F32` triples for
	 * bit-exact checkpoint persistence.
	 *
	 * @param signal - Cancels the snapshot; it then rejects with the `ABORT` code
	 * @returns Ordered `F32` parameter and moment triples
	 */
	async snapshot(signal?: AbortSignal): Promise<readonly ParameterState[]> {
		return this.#serialize(() => this.#snapshot(signal))
	}

	// Runs `snapshot` once the commands before it settle, reading the three slabs in one batch.
	async #snapshot(signal?: AbortSignal): Promise<readonly ParameterState[]> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The checkpoint snapshot')
		const withComp = this.#compensated && this.#compBuf !== undefined
		const [
			paramsHost = new Float32Array(0),
			firstHost = new Float32Array(0),
			secondHost = new Float32Array(0),
			compHost,
		] = await this.#readFloatBuffers(
			[
				this.#paramBuf,
				this.#firstBuf,
				this.#secondBuf,
				...(withComp && this.#compBuf !== undefined ? [this.#compBuf] : []),
			],
			this.#totalActive,
		)
		checkSignal(signal, 'The checkpoint snapshot')
		if (plan.mode === 'adapter') {
			const out: ParameterState[] = []
			for (const pair of this.#adapters) {
				out.push(
					{
						name: pair.down.name,
						shape: [...pair.down.shape],
						values: paramsHost.slice(pair.down.offset, pair.down.offset + pair.down.length),
						first: firstHost.slice(pair.down.offset, pair.down.offset + pair.down.length),
						second: secondHost.slice(pair.down.offset, pair.down.offset + pair.down.length),
						...(this.#compensated
							? {
									compensation:
										compHost !== undefined
											? compHost.slice(pair.down.offset, pair.down.offset + pair.down.length)
											: new Float32Array(pair.down.length),
								}
							: {}),
					},
					{
						name: pair.up.name,
						shape: [...pair.up.shape],
						values: paramsHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
						first: firstHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
						second: secondHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
						...(this.#compensated
							? {
									compensation:
										compHost !== undefined
											? compHost.slice(pair.up.offset, pair.up.offset + pair.up.length)
											: new Float32Array(pair.up.length),
								}
							: {}),
					},
				)
			}
			return Object.freeze(out)
		}
		const keys = [...new Set([...this.#sections.keys(), ...this.#overlays.keys()])].toSorted(
			(left, right) => this.#compareSectionKey(left, right),
		)
		const out: ParameterState[] = []
		for (const key of keys) {
			const active = this.#sections.get(key)
			if (active !== undefined) {
				out.push({
					name: active.name,
					shape: [...active.shape],
					values: paramsHost.slice(active.offset, active.offset + active.length),
					first: firstHost.slice(active.offset, active.offset + active.length),
					second: secondHost.slice(active.offset, active.offset + active.length),
					...(this.#compensated
						? {
								compensation:
									compHost !== undefined
										? compHost.slice(active.offset, active.offset + active.length)
										: new Float32Array(active.length),
							}
						: {}),
				})
				continue
			}
			const compact = this.#overlays.get(key)
			const meta = this.#overlayMeta.get(key)
			if (compact !== undefined && meta !== undefined) {
				out.push({
					name: meta.name,
					shape: this.#shapeOf(meta.rows, meta.columns, meta.experts),
					values: decodeCompactTensor(compact),
					first: new Float32Array(0),
					second: new Float32Array(0),
				})
			}
		}
		return Object.freeze(out)
	}

	/**
	 * Restores trainable parameter values and AdamW moments from a prior checkpoint snapshot onto
	 * GPU memory, preserving exact bit-for-bit continuation across both adapter and section/LISA plans.
	 *
	 * @param states - Ordered `F32` parameter and moment triples previously returned by `snapshot`
	 * @param signal - Cancels the restore; it then rejects with the `ABORT` code
	 */
	async restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void> {
		return this.#serialize(() => this.#restore(states, signal))
	}

	// Runs `restore` once the commands before it settle.
	async #restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The checkpoint restore')
		for (const state of states) {
			if (!isParameterState(state)) {
				throw new InferError('A checkpoint restore state is malformed.', { code: 'ARGUMENT' })
			}
		}
		if (plan.mode === 'adapter') {
			const byName = new Map<string, GraphicsTrainSlot>()
			for (const pair of this.#adapters) {
				byName.set(pair.down.name, pair.down)
				byName.set(pair.up.name, pair.up)
			}
			if (states.length !== byName.size) {
				throw new InferError(
					`Checkpoint restore received ${states.length} adapter tensors; the configured plan holds ${byName.size}.`,
					{
						code: 'BINDING',
						context: {
							received: states.length,
							expected: byName.size,
						},
					},
				)
			}
			const seen = new Set<string>()
			for (const state of states) {
				const slot = byName.get(state.name)
				if (slot === undefined || seen.has(state.name)) {
					throw new InferError(
						`Checkpoint restore tensor ${quoteFaultText(state.name)} does not match the configured adapter plan.`,
						{ code: 'BINDING', context: { name: state.name } },
					)
				}
				if (
					state.values.length !== slot.length ||
					state.first.length !== slot.length ||
					state.second.length !== slot.length ||
					(state.compensation !== undefined && state.compensation.length !== slot.length)
				) {
					throw new InferError(
						`Checkpoint restore tensor ${quoteFaultText(state.name)} has mismatched shape or moments.`,
						{ code: 'BINDING', context: { name: state.name } },
					)
				}
				seen.add(state.name)
			}
			const hasCompensation = states.some(
				(state) => state.compensation !== undefined && state.compensation.length > 0,
			)
			this.#compensated = hasCompensation
			const paramsHost = new Float32Array(this.#totalActive)
			const firstHost = new Float32Array(this.#totalActive)
			const secondHost = new Float32Array(this.#totalActive)
			const compHost = hasCompensation ? new Float32Array(this.#totalActive) : undefined
			for (const state of states) {
				const slot = byName.get(state.name)
				if (slot === undefined) continue
				paramsHost.set(state.values, slot.offset)
				firstHost.set(state.first, slot.offset)
				secondHost.set(state.second, slot.offset)
				if (compHost !== undefined && state.compensation !== undefined) {
					compHost.set(state.compensation, slot.offset)
				}
			}
			this.#device.queue.writeBuffer(this.#paramBuf, 0, paramsHost)
			this.#device.queue.writeBuffer(this.#firstBuf, 0, firstHost)
			this.#device.queue.writeBuffer(this.#secondBuf, 0, secondHost)
			if (compHost !== undefined) {
				if (this.#compBuf === undefined) {
					this.#compBuf = this.#createSlicedStorageBuffer(
						Math.max(16, this.#totalActive * 4),
						'compensations',
					)
					this.#bindingCache.clear()
				}
				this.#device.queue.writeBuffer(this.#compBuf, 0, compHost)
			} else if (this.#compBuf !== undefined) {
				this.#compBuf.destroy()
				this.#compBuf = undefined
				this.#bindingCache.clear()
			}
			this.#pendingZero = true
			return
		}
		await this.#restoreSection(states)
	}

	/**
	 * Materializes the trained GPU parameters as immutable `AdapterOptions` or `SectionOptions` with
	 * a deterministic SHA-256 digest over the exported tensor bytes.
	 *
	 * @param signal - Cancels the export; it then rejects with the `ABORT` code
	 * @returns Immutable adapter or section patch options
	 */
	async export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions> {
		return this.#serialize(() => this.#export(signal))
	}

	// Runs `export` once the commands before it settle.
	async #export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The trained export')
		const { family } = this.#context.architecture
		const [paramsHost = new Float32Array(0)] = await this.#readFloatBuffers(
			[this.#paramBuf],
			this.#totalActive,
		)
		checkSignal(signal, 'The trained export')
		if (plan.mode === 'adapter') {
			const pairs: AdapterPair[] = this.#adapters.map((pair) => {
				const spec = ADAPTER_TARGET_SPECS[pair.target]
				return Object.freeze({
					name: pair.name,
					layer: pair.layer,
					group: spec.group,
					slot: spec.slot,
					target: pair.target,
					columns: pair.columns,
					rows: pair.rows,
					rank: pair.rank,
					alpha: pair.alpha,
					down: paramsHost.slice(pair.down.offset, pair.down.offset + pair.down.length),
					up: paramsHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
					...(pair.experts === undefined ? {} : { experts: pair.experts }),
				})
			})
			const alpha = plan.adapter?.alpha ?? 1
			const arrays = pairs.flatMap((pair) => [pair.down, pair.up])
			const header = `adapter:${family}:${alpha}:${pairs.map((pair) => `${pair.name}:${pair.rank}:${pair.rows}x${pair.columns}${pair.experts === undefined ? '' : `x${pair.experts}`}`).join(',')}`
			const digest = await digestParameterPayload(header, arrays)
			checkSignal(signal, 'The trained export')
			return {
				digest,
				family,
				alpha,
				scale: 1,
				...(this.#base === undefined ? {} : { base: this.#base }),
				pairs: Object.freeze(pairs),
			}
		}
		const keys = [...new Set([...this.#sections.keys(), ...this.#overlays.keys()])].toSorted(
			(left, right) => this.#compareSectionKey(left, right),
		)
		const entries: SectionEntry[] = []
		for (const key of keys) {
			const active = this.#sections.get(key)
			if (active !== undefined) {
				const target = SECTION_TARGETS.find((item) => item === active.target)
				if (target === undefined) continue
				entries.push(
					Object.freeze({
						name: active.name,
						...(active.layer === undefined ? {} : { layer: active.layer }),
						target,
						rows: active.rows,
						columns: active.columns,
						values: paramsHost.slice(active.offset, active.offset + active.length),
						...(active.experts === undefined ? {} : { experts: active.experts }),
					}),
				)
				continue
			}
			const compact = this.#overlays.get(key)
			const meta = this.#overlayMeta.get(key)
			if (compact !== undefined && meta !== undefined) {
				entries.push(
					Object.freeze({
						name: meta.name,
						...(meta.layer === undefined ? {} : { layer: meta.layer }),
						target: meta.target,
						rows: meta.rows,
						columns: meta.columns,
						values: decodeCompactTensor(compact),
						...(meta.experts === undefined ? {} : { experts: meta.experts }),
					}),
				)
			}
		}
		const header = `section:${family}:${entries.map((entry) => `${entry.name}:${entry.rows}x${entry.columns}${entry.experts === undefined ? '' : `x${entry.experts}`}`).join(',')}`
		const digest = await digestParameterPayload(
			header,
			entries.map((entry) => entry.values),
		)
		checkSignal(signal, 'The trained export')
		return {
			digest,
			family,
			...(this.#base === undefined ? {} : { base: this.#base }),
			entries: Object.freeze(entries),
		}
	}

	/** Releases all internal GPU buffers, destroys an owned WebGPU device (leaving a borrowed device open), and marks the engine destroyed. */
	destroy(): Promise<void> {
		if (this.#ending !== undefined) return this.#ending
		this.#destroyed = true
		this.#ending = this.#close()
		return this.#ending
	}

	async #close(): Promise<void> {
		await this.#tail
		await this.#session.destroy()
		this.#statements.clear()
		this.#ready.clear()
		this.#bindingCache.clear()
		this.#uniformCache.clear()
		this.#plan = undefined
		this.#adapters = []
		this.#adapterIndex.clear()
		this.#sections.clear()
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaActive.clear()
		for (const buf of this.#weightBuffers) buf.destroy()
		this.#scalarBuf.destroy()
		this.#tokensBuf.destroy()
		this.#paramBuf.destroy()
		this.#gradBuf.destroy()
		this.#firstBuf.destroy()
		this.#secondBuf.destroy()
		this.#compBuf?.destroy()
		this.#compBuf = undefined
		this.#overlayBuf.destroy()
		this.#workBuf?.destroy()
		this.#layerBuf?.destroy()
		this.#layerBuf = undefined
		this.#layerGradBuf?.destroy()
		this.#layerGradBuf = undefined
		this.#layerCapacity = 0
		for (const bank of this.#blockEntryBanks) bank.destroy()
		this.#blockEntryBanks = []
		this.#blockEntrySequence = 0
		this.#blockEntryLayerStrideBytes = 0
		this.#blockEntryLayersPerBank = 1
		this.#dResidualBuf?.destroy()
		this.#deltaBoundsBuf?.destroy()
		this.#readoutCacheBuffer?.destroy()
		this.#logprobsBuf?.destroy()
		this.#logprobsBuf = undefined
		this.#outerSplitBuf?.destroy()
		this.#outerSplitBuf = undefined
		this.#cacheBuf?.destroy()
		this.#cacheBuf = undefined
		this.#cachePlan = undefined
		if (this.#ownsDevice) {
			this.#device.destroy()
		}
	}

	// Runs one command after every command before it settles, keeping the queue alive past a rejection.
	#serialize<T>(work: () => Promise<T>): Promise<T> {
		const run = this.#tail.then(work)
		this.#tail = run.then(
			() => undefined,
			() => undefined,
		)
		return run
	}

	// Prepares, in parallel, the statement of every program a backward pass or an optimizer step over
	// this base can dispatch, so the synchronous dispatch helpers find each one ready; each program
	// prepares once per engine.
	async #preparePrograms(): Promise<void> {
		const { delta, moe, dimension, width, queries, head, vocabulary } = this.#context.architecture
		const { embedding, output, blocks } = this.#weights
		const matrices: readonly MatrixLayout[] = [
			embedding,
			...(output === undefined ? [] : [output]),
			...blocks.flatMap((block) => [
				...block.projection,
				block.output,
				...block.gate,
				block.down,
				...(block.experts === undefined
					? []
					: [block.experts.router, block.experts.gate, block.experts.up, block.experts.down]),
			]),
		]
		const formats = new Set<WeightFormat>([
			'F32',
			...(this.#plan?.mode === 'section' && this.#plan.section?.interval !== undefined
				? [this.#lisaFormat]
				: []),
			...matrices.map((matrix) => matrix.format),
			...Array.from(this.#overlays.values(), (compact) => compact.format),
		])
		const strict = this.#context.strict
		const hasQ8_0 = formats.has('Q8_0')
		const maxMatDim = Math.max(
			dimension,
			2 * width,
			queries * head,
			vocabulary,
			computeProjection(this.#context.architecture),
			delta === undefined ? 0 : computeDeltaProjection(delta),
			moe?.experts ?? 0,
		)
		const backward: readonly BackwardPassProgram[] = [
			'lossStrip',
			...(strict ? ([] as const) : (['lossCache', 'gateFast'] as const)),
			'normBwd',
			'swigluBwd',
			'gateBwd',
			'rotateBatch',
			'attendBwd',
			'scatterEmb',
			'rows',
			'scaleCopy',
			'unitBwd',
			'convolveBwd',
			'deltaRecurBwd',
			'deltaDecayBwd',
			'mixtureBwd',
			'skinnyMultiply',
			'skinnyTranspose',
			...(strict || maxMatDim < 256 ? ([] as const) : (['wideMultiply'] as const)),
			...(strict || !hasQ8_0 || maxMatDim < 256 ? ([] as const) : (['wideMultiplyQ8_0'] as const)),
			...(strict || maxMatDim < PASS_TILE
				? ([] as const)
				: (['tallMultiply', 'tallTranspose'] as const)),
			...(strict || !hasQ8_0 || maxMatDim < PASS_TILE
				? ([] as const)
				: (['tallTransposeQ8_0'] as const)),
			...(strict || maxMatDim < 512 ? ([] as const) : (['wideOuter'] as const)),
		]
		const deltaPrograms = ['unitBwd', 'convolveBwd', 'deltaRecurBwd', 'deltaDecayBwd']
		const core: ReadonlyArray<Exclude<PassProgram, PassFamily | 'outer'>> = [
			'normalize',
			'copy',
			'rotate',
			'sigmoid',
			'scale',
			'add',
			'gate',
			'unit',
			'adamw',
			'route',
			'mixture',
		]
		const outerPrograms: readonly WGSLProgram[] = [
			FORWARD_PROGRAMS.outer.main,
			...(strict
				? []
				: [
						FORWARD_PROGRAMS.outer.reduce,
						...(maxMatDim >= PASS_TILE ? [FORWARD_PROGRAMS.outer.tile] : []),
						...(maxMatDim >= 256 ? [FORWARD_PROGRAMS.outer.tile128] : []),
					]),
		]
		const attendFast16 = !strict && head <= 16
		const attendFast64 = this.#useAttendFast64(head)
		const programs: readonly WGSLProgram[] = [
			...backward
				.filter(
					(name) =>
						(delta !== undefined || !deltaPrograms.includes(name)) &&
						(moe !== undefined || name !== 'mixtureBwd'),
				)
				.flatMap((name) =>
					name === 'attendBwd'
						? [
								BACKWARD_PROGRAMS.attendBwd.fwdStats,
								BACKWARD_PROGRAMS.attendBwd.prepDelta,
								BACKWARD_PROGRAMS.attendBwd.bwdQ,
								BACKWARD_PROGRAMS.attendBwd.bwdKV,
								...(strict ? [] : [BACKWARD_PROGRAMS.attendBwd.prepDeltaFast]),
								...(attendFast16
									? [
											BACKWARD_PROGRAMS.attendBwd.fwdStatsFast,
											BACKWARD_PROGRAMS.attendBwd.bwdQFast,
											BACKWARD_PROGRAMS.attendBwd.bwdKVFast,
										]
									: []),
								...(attendFast64
									? [
											BACKWARD_PROGRAMS.attendBwd.fwdStatsFast64,
											BACKWARD_PROGRAMS.attendBwd.bwdQFast64,
											BACKWARD_PROGRAMS.attendBwd.bwdKVFast64,
										]
									: []),
							]
						: Object.values<WGSLProgram>(BACKWARD_PROGRAMS[name]),
				),
			...core
				.filter((name) => moe !== undefined || (name !== 'route' && name !== 'mixture'))
				.flatMap((name) => Object.values<WGSLProgram>(FORWARD_PROGRAMS[name])),
			...outerPrograms,
			...Array.from(formats).flatMap((format) => [
				FORWARD_FAMILIES.multiply[format].decode,
				FORWARD_FAMILIES.multiply[format].tile32,
				FORWARD_FAMILIES.multiply[format].tile,
				...Object.values<WGSLProgram>(FORWARD_FAMILIES.transpose[format]),
				FORWARD_FAMILIES.embed[format].main,
				...(moe === undefined
					? []
					: [
							FORWARD_FAMILIES.expert[format].main,
							FORWARD_FAMILIES.expert[format].gradient,
							FORWARD_FAMILIES.expert[format].tile32,
							...(strict ? [] : [FORWARD_FAMILIES.expert[format].fast]),
						]),
			]),
		]
		const missing = programs.filter((program) => !this.#ready.has(program.name))
		if (missing.length === 0) return
		for (let offset = 0; offset < missing.length; offset += 4) {
			await Promise.all(
				missing.slice(offset, offset + 4).map((program) => this.#prepareNamed(program)),
			)
		}
	}

	// Prepares a program's statement once per program name on the session, recording it as ready for
	// the synchronous dispatch helpers, and drops a failed preparation so a later call retries it.
	#prepareNamed(program: WGSLProgram): Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> {
		const known = this.#statements.get(program.name)
		if (known !== undefined) return known
		const prepared = this.#session.prepare(program).then(
			(statement) => {
				this.#ready.set(program.name, statement)
				return statement
			},
			(cause: unknown) => {
				this.#statements.delete(program.name)
				throw wrapWGSLError(cause)
			},
		)
		this.#statements.set(program.name, prepared)
		return prepared
	}

	// Opens one batch, records it, submits it, and queues its settlement on `executions`; a recording
	// that throws aborts the batch. `@orkestrel/wgsl` owns the synchronous error scopes around upload
	// and submit.
	#record<T>(
		_phase: string,
		executions: Array<Promise<void>>,
		record: (batch: WGSLBatchInterface) => T,
	): T {
		const batch = this.#session.batch()
		this.#batchDispatches = 0
		try {
			const value = record(batch)
			batch.submit()
			this.#batchDispatches = 0
			executions.push(this.#settle(batch))
			return value
		} catch (cause) {
			this.#batchDispatches = 0
			if (!batch.submitted) batch.abort()
			throw cause
		}
	}

	// Awaits submitted batch settlements on failure and maps any refusal cleanly.
	async #finishBatches<T>(work: (executions: Array<Promise<void>>) => Promise<T>): Promise<T> {
		const executions: Array<Promise<void>> = []
		try {
			return await work(executions)
		} catch (cause) {
			await Promise.allSettled(executions)
			throw await this.#refuse(cause)
		}
	}

	// Resolves when the device finishes a submitted batch, and refuses as `#refuse` maps the batch's
	// failure; the returned promise counts as handled, so a caller may await it after a later failure.
	#settle(batch: WGSLBatchInterface): Promise<void> {
		const settled = batch.execute().catch(async (cause: unknown) => {
			throw await this.#refuse(cause)
		})
		settled.catch(() => undefined)
		return settled
	}

	// Maps a failure of `@orkestrel/wgsl` work to an infer error as `wrapWGSLError` does, naming the
	// device's loss in a DEVICE refusal; any other failure passes through unchanged.
	async #refuse(cause: unknown): Promise<unknown> {
		if (!isWGSLError(cause)) return cause
		const error = wrapWGSLError(cause)
		if (error.code !== 'DEVICE') return error
		const lost = await this.#readLoss()
		if (lost === undefined) return error
		return new InferError(
			`The graphics device refused the work: ${error.message}; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}.`,
			{
				code: 'DEVICE',
				context: {
					...error.context,
					lost: { reason: lost.reason, message: lost.message },
				},
				cause,
			},
		)
	}

	// Flushes the active compute batch when estimated GPU work, dispatch count, or slice budget trips.
	#flushIfBudgeted(batch: WGSLBatchInterface, addedWork: number): void {
		this.#batchWork += addedWork
		if (
			this.#batchWork >= BACKWARD_LIMITS.flushWorkBudget ||
			this.#batchDispatches >= BACKWARD_LIMITS.flushDispatchCap ||
			performance.now() - this.#slice > FRAME_SLICE_MS
		) {
			batch.flush()
			this.#batchWork = 0
			this.#batchDispatches = 0
		}
	}

	// Returns how many query or KV rows one 64-thread attendBwd workgroup owns for a head width.
	#attendRowsPerGroup(head: number, splitSmall = false): number {
		if (head <= 16) return splitSmall ? 32 : PASS_WORKGROUP
		if (head > 256) return PASS_WORKGROUP
		if (head <= 32) return 32
		if (head <= 64) return 16
		if (head <= 128) return 8
		return 4
	}

	// Returns whether a head <= 16 bwdQ pass has enough workgroups at 128 rows/group.
	#useAttendBwdQFast(head: number, length: number, queries: number, batchCount: number): boolean {
		return (
			!this.#context.strict && head <= 16 && batchCount * Math.ceil(length / 128) * queries >= 192
		)
	}

	// Returns whether a head width qualifies for the 128-thread Fast64 attention backward kernels.
	#useAttendFast64(head: number): boolean {
		return !this.#context.strict && head > 16 && head <= 64 && head % 4 === 0
	}

	// Returns the rows owned by one 128-thread Fast64 workgroup for a qualifying head width.
	#attendFast64Rows(head: number): number {
		return head <= 32 ? 64 : 32
	}

	// Returns how the device was lost, when it is lost by the time the host's queued tasks have run.
	async #readLoss(): Promise<GPUDeviceLostInfo | undefined> {
		await yieldTurn()
		return Promise.race([this.#device.lost, undefined])
	}

	// Yields cooperatively when the current main-thread slice passes `FRAME_SLICE_MS`, then checks
	// `signal` for cancellation.
	async #pause(signal?: AbortSignal): Promise<void> {
		if (performance.now() - this.#slice > FRAME_SLICE_MS) {
			await yieldFrame()
			this.#slice = performance.now()
		}
		checkSignal(signal, 'The backward pass')
	}

	// Marks pending zero invalid on newly created zero-initialized buffers.

	// Reads back scalars (and optional MoE route fault / per-token logprobs) on the closing batch.
	#readBatchResult(
		batch: WGSLBatchInterface,
		scalarBytes: number,
		fault: number | undefined,
		detailBytes: number,
	): Promise<{
		readonly scalars: Float32Array
		readonly faultWord: number
		readonly logprobs: Float32Array | undefined
	}> {
		const hasFault = fault !== undefined && this.#workBuf !== undefined
		const detailBuf = detailBytes > 0 ? this.#logprobsBuf : undefined
		if (!hasFault && detailBuf === undefined) {
			return batch.read(this.#scalarBuf, 0, scalarBytes).then((scalarRaw) => ({
				scalars: new Float32Array(scalarRaw),
				faultWord: 0,
				logprobs: undefined,
			}))
		}
		const spans: Array<{
			readonly buffer: GPUBuffer
			readonly offset: number
			readonly size: number
		}> = [{ buffer: this.#scalarBuf, offset: 0, size: scalarBytes }]
		if (hasFault && this.#workBuf !== undefined) {
			spans.push({ buffer: this.#workBuf, offset: 4 * fault, size: 4 })
		}
		if (detailBuf !== undefined) {
			spans.push({ buffer: detailBuf, offset: 0, size: detailBytes })
		}
		return batch.read(spans).then((buffers) => {
			const scalarRaw = buffers[0]
			const faultRaw = hasFault ? buffers[1] : undefined
			const detailRaw = detailBuf === undefined ? undefined : buffers[hasFault ? 2 : 1]
			return {
				scalars: new Float32Array(scalarRaw ?? new ArrayBuffer(0)),
				faultWord: new Uint32Array(faultRaw ?? new ArrayBuffer(4))[0] ?? 0,
				logprobs: detailRaw === undefined ? undefined : new Float32Array(detailRaw),
			}
		})
	}

	// Builds one StepReading, slicing per-token CE losses only when `detailed` was requested.
	#buildStepReading(
		example: TokenSpan,
		lossSum: number,
		logprobs: Float32Array | undefined,
		detailBase: number | undefined,
	): StepReading {
		const count = example.tokens.length - example.prompt
		const scale = example.scale ?? 1
		const meanLoss = (example.weights === undefined ? lossSum / count : lossSum) * scale
		if (example.detailed === true && logprobs !== undefined && detailBase !== undefined) {
			const losses = new Float32Array(count)
			for (let i = 0; i < count; i += 1) {
				const lp = logprobs[detailBase + i] ?? 0
				losses[i] = Number.isNaN(lp) ? Number.NaN : Math.max(0, -lp)
			}
			return { loss: meanLoss, count, losses }
		}
		return { loss: meanLoss, count }
	}

	// Computes contiguous destination float offsets in `#logprobsBuf` for spans requesting `detailed` losses.
	#planDetailedSpans(examples: readonly TokenSpan[]): {
		readonly bases: ReadonlyArray<number | undefined>
		readonly floats: number
	} {
		const bases: Array<number | undefined> = []
		const floats = examples.reduce((total, ex) => {
			if (ex.detailed === true) {
				bases.push(total)
				return total + (ex.tokens.length - ex.prompt)
			}
			bases.push(undefined)
			return total
		}, 0)
		return { bases, floats }
	}

	// Ensures the per-token logprobs staging buffer holds at least `floats` entries when detailed loss extraction runs.
	#ensureLogprobsBuffer(floats: number): void {
		if (floats <= 0) return
		if (this.#logprobsBuf === undefined || this.#logprobsCapacityFloats < floats) {
			const next = this.#createStorageBuffer(floats * 4, 'logprobs')
			const previous = this.#logprobsBuf
			this.#logprobsBuf = next
			this.#logprobsCapacityFloats = floats
			previous?.destroy()
		}
	}

	// Reads back the first `count` f32 elements of each storage buffer in one batch, in order, for
	// snapshot, export, and LISA rotation. Coalesces into one staged `batch.read(spans)` when the
	// combined read fits within the single-buffer ceiling, falling back to per-buffer reads on the
	// same batch otherwise.
	async #readFloatBuffers(
		buffers: readonly GPUBuffer[],
		count: number,
	): Promise<ReadonlyArray<Float32Array<ArrayBuffer>>> {
		if (count <= 0 || buffers.length === 0) return buffers.map(() => new Float32Array(0))
		const eachBytes = count * 4
		const maxAllowed = Math.min(this.#limits.buffer, BACKWARD_LIMITS.bufferLimit)
		const bytes = await this.#finishBatches(async (executions) => {
			if (buffers.length * eachBytes <= maxAllowed) {
				const { read } = this.#record('read', executions, (batch) => ({
					read: batch.read(
						buffers.map((buffer) => ({
							buffer,
							offset: 0,
							size: eachBytes,
						})),
					),
				}))
				await Promise.all(executions)
				return await read
			}
			const { reads } = this.#record('read', executions, (batch) => ({
				reads: buffers.map((buffer) => batch.read(buffer, 0, eachBytes)),
			}))
			await Promise.all(executions)
			return await Promise.all(reads)
		})
		return bytes.map((raw) => new Float32Array(raw))
	}

	// Checks that a single GPUBuffer allocation respects device limits (`limits.binding` for storage-bound buffers) and the 2 GiB ceiling.
	#checkBufferBound(bytes: number, label: string, storageBound = true): void {
		const maxAllowed = Math.min(
			this.#limits.buffer,
			BACKWARD_LIMITS.bufferLimit,
			...(storageBound ? [this.#limits.binding] : []),
		)
		if (bytes > maxAllowed) {
			throw new InferError(
				`The WebGPU backward ${label} buffer needs ${bytes} bytes; the device ceiling is ${maxAllowed} bytes.`,
				{
					code: 'DEVICE',
					context: { label, bytes, limit: maxAllowed },
				},
			)
		}
	}

	// Allocates a checked storage GPUBuffer with COPY_SRC and COPY_DST usage.
	#createStorageBuffer(bytes: number, label: string): GPUBuffer {
		const size = Math.max(16, alignOffset(bytes, 4))
		this.#checkBufferBound(size, label, true)
		return this.#device.createBuffer({
			size,
			usage: WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination,
		})
	}

	// Allocates a storage GPUBuffer (`STORAGE | COPY_SRC | COPY_DST`) larger than a single binding, accessed through sub-range slices `<= limits.binding`.
	#createSlicedStorageBuffer(bytes: number, label: string): GPUBuffer {
		const size = Math.max(16, alignOffset(bytes, 4))
		this.#checkBufferBound(size, label, false)
		return this.#device.createBuffer({
			size,
			usage: WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination,
		})
	}

	// Allocates a checked copy-only GPUBuffer (`COPY_SRC | COPY_DST`), bounded by `limits.buffer` rather than `limits.binding`.
	#createCopyBuffer(bytes: number, label: string): GPUBuffer {
		const size = Math.max(16, alignOffset(bytes, 4))
		this.#checkBufferBound(size, label, false)
		return this.#device.createBuffer({
			size,
			usage: WGSL_USAGE.source | WGSL_USAGE.destination,
		})
	}

	// Verifies that each gradient dispatch slice for a trainable target fits within `limits.binding`.
	#checkTargetBinding(
		rows: number,
		columns: number,
		experts: number | undefined,
		label: string,
	): void {
		const sliceWords = experts !== undefined ? experts * rows * columns : columns
		const worstSliceBytes = alignOffset(sliceWords * 4 + this.#limits.alignment, 4)
		const maxAllowed = Math.min(
			this.#limits.binding,
			this.#limits.buffer,
			BACKWARD_LIMITS.bufferLimit,
		)
		if (worstSliceBytes > maxAllowed) {
			throw new InferError(
				`The WebGPU backward ${label} gradient slice needs ${worstSliceBytes} bytes; the device ceiling is ${maxAllowed} bytes.`,
				{
					code: 'DEVICE',
					context: {
						label,
						bytes: worstSliceBytes,
						limit: maxAllowed,
					},
				},
			)
		}
	}

	// Returns the active training plan or throws ARGUMENT if configure has not run.
	#requirePlan(): TrainPlan {
		if (this.#plan === undefined) {
			throw new InferError(
				'The backward engine has not been configured; call configure(plan) first.',
				{ code: 'ARGUMENT' },
			)
		}
		return this.#plan
	}

	// Computes deterministic per-slot local AdamW step matching KernelBackward for bit-exact resume.
	#computeSectionStep(entry: GraphicsTrainSlot, globalStep: number): number {
		const interval = this.#lisaInterval
		if (interval === undefined || entry.anchor || entry.layer === undefined) return globalStep
		const currentRound = Math.floor((globalStep - 1) / interval)
		let contiguousRounds = 0
		for (let round = currentRound - 1; round >= 0; round -= 1) {
			if (!selectLisaLayers(this.#lisaPool, this.#lisaBlocks, round).includes(entry.layer)) break
			contiguousRounds += 1
		}
		return contiguousRounds * interval + ((globalStep - 1) % interval) + 1
	}

	// Returns active section slots sorted in canonical layer and SECTION_TARGETS order.
	#sortedSectionSlots(): readonly GraphicsTrainSlot[] {
		return [...this.#sections.keys()]
			.toSorted((left, right) => this.#compareSectionKey(left, right))
			.flatMap((key) => {
				const slot = this.#sections.get(key)
				return slot === undefined ? [] : [slot]
			})
	}

	// Compares two `${layer ?? 'top'}:${target}` keys in canonical layer and SECTION_TARGETS order.
	#compareSectionKey(left: string, right: string): number {
		const [lLayer = 'top', lTarget = ''] = left.split(':')
		const [rLayer = 'top', rTarget = ''] = right.split(':')
		const lNum = lLayer === 'top' ? Number.MAX_SAFE_INTEGER : Number(lLayer)
		const rNum = rLayer === 'top' ? Number.MAX_SAFE_INTEGER : Number(rLayer)
		if (lNum !== rNum) return lNum - rNum
		return (
			SECTION_TARGETS.findIndex((item) => item === lTarget) -
			SECTION_TARGETS.findIndex((item) => item === rTarget)
		)
	}

	// Configures LoRA adapter slabs on GPU.
	#configureAdapter(plan: TrainPlan): void {
		const adapter = plan.adapter
		if (adapter === undefined) return
		const { architecture } = this.#context
		const layers =
			adapter.layers ?? Array.from({ length: architecture.layers }, (_, index) => index)
		const baseSeed = adapter.seed ?? 0
		const initChunks: Array<{
			readonly offset: number
			readonly values: Float32Array
		}> = []
		const pairs: GraphicsAdapterSlot[] = []
		let cursor = 0
		for (let li = 0; li < layers.length; li += 1) {
			const layer = layers[li]
			if (layer === undefined) continue
			const targets = resolveAdapterTargets(architecture, layer, adapter.targets)
			for (let ti = 0; ti < targets.length; ti += 1) {
				const target = targets[ti]
				if (target === undefined) continue
				const dims = computeTensorDimensions(`${target}.weight`, architecture)
				const columns = dims[0] ?? 1
				const rows = dims[1] ?? 1
				const experts = dims[2]
				const name = `blk.${layer}.${target}.weight`
				this.#checkTargetBinding(adapter.rank, columns, experts, `${name}.lora_a`)
				this.#checkTargetBinding(rows, adapter.rank, experts, `${name}.lora_b`)
				const downLen = (experts ?? 1) * adapter.rank * columns
				const upLen = (experts ?? 1) * rows * adapter.rank
				const downValues = new Float32Array(downLen)
				const pairSeed =
					(baseSeed * 1_664_525 + layer * 10_007 + ADAPTER_TARGETS.indexOf(target) * 97 + 1) >>> 0
				fillAdapterDown(downValues, columns, pairSeed)
				const downOffset = cursor
				cursor += downLen
				const upOffset = cursor
				cursor += upLen
				initChunks.push({ offset: downOffset, values: downValues })
				const stacked = experts === undefined ? {} : { experts }
				const downSlot: GraphicsTrainSlot = {
					key: `${layer}:${target}:down`,
					name: `${name}.lora_a`,
					layer,
					target,
					rows: adapter.rank,
					columns,
					shape: experts === undefined ? [adapter.rank, columns] : [experts, adapter.rank, columns],
					offset: downOffset,
					length: downLen,
					anchor: false,
					...stacked,
				}
				const upSlot: GraphicsTrainSlot = {
					key: `${layer}:${target}:up`,
					name: `${name}.lora_b`,
					layer,
					target,
					rows,
					columns: adapter.rank,
					shape: experts === undefined ? [rows, adapter.rank] : [experts, rows, adapter.rank],
					offset: upOffset,
					length: upLen,
					anchor: false,
					...stacked,
				}
				const meta: GraphicsAdapterSlot = {
					name,
					layer,
					target,
					rows,
					columns,
					rank: adapter.rank,
					alpha: adapter.alpha,
					down: downSlot,
					up: upSlot,
					...stacked,
				}
				pairs.push(meta)
			}
		}
		if (pairs.length === 0) {
			throw new InferError(
				'The adapter training plan matched no projection targets on this architecture.',
				{ code: 'ARGUMENT' },
			)
		}
		const initParams = new Float32Array(cursor)
		for (const chunk of initChunks) {
			initParams.set(chunk.values, chunk.offset)
		}
		this.#reallocateTrainBuffers(cursor, initParams)
		this.#plan = plan
		this.#segment = plan.segment ?? BACKWARD_SEGMENT
		this.#adapters = Object.freeze(pairs)
		this.#adapterIndex.clear()
		this.#sections.clear()
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaPool = []
		this.#lisaActive.clear()
		this.#lisaTargets = []
		this.#lisaBlocks = 1
		this.#lisaInterval = undefined
		this.#lisaFormat = 'BF16'
		this.#lisaStochastic = false
		this.#lisaSeed = 0
		this.#names.clear()
		this.#compensated = false
		this.#workLayout = undefined
		for (const meta of pairs) {
			this.#names.add(meta.down.name)
			this.#names.add(meta.up.name)
			this.#adapterIndex.set(`${meta.layer}:${meta.target}`, meta)
		}
	}

	// Resolves LISA vs static section target staging without mutating live engine state.
	#prepareSectionTargets(
		section: NonNullable<TrainPlan['section']>,
		architecture: Architecture,
	): {
		readonly staged: Map<
			string,
			{
				readonly layer?: number
				readonly target: SectionTarget
				readonly anchor: boolean
			}
		>
		readonly nextLisaPool: readonly number[]
		readonly nextLisaBlocks: number
		readonly nextLisaInterval: number | undefined
		readonly nextLisaFormat: SectionFormat
		readonly nextLisaStochastic: boolean
		readonly nextLisaSeed: number
		readonly nextLisaTargets: readonly SectionTarget[]
		readonly nextLisaActive: ReadonlySet<number>
	} {
		const allLayers = Array.from({ length: architecture.layers }, (_, index) => index)
		const pool = section.layers ?? allLayers
		const normSet = new Set<SectionTarget>(SECTION_NORM_TARGETS)
		const includeNorms = section.norms === true
		const requestedTargets = section.targets
		const staged = new Map<
			string,
			{
				readonly layer?: number
				readonly target: SectionTarget
				readonly anchor: boolean
			}
		>()
		if (section.interval === undefined) {
			for (const layer of pool) {
				for (const target of resolveSectionTargets(architecture, layer, requestedTargets)) {
					this.#stageSectionTarget(staged, layer, target, normSet.has(target))
				}
			}
			if (includeNorms) {
				for (const layer of allLayers) {
					for (const target of resolveSectionTargets(architecture, layer, SECTION_NORM_TARGETS)) {
						this.#stageSectionTarget(staged, layer, target, true)
					}
				}
				this.#stageSectionTarget(staged, undefined, 'output_norm', true)
			}
			if (requestedTargets !== undefined) {
				for (const top of ['token_embd', 'output_norm', 'output'] as const) {
					if (requestedTargets.includes(top)) {
						this.#stageSectionTarget(staged, undefined, top, top === 'output_norm')
					}
				}
			}
			if (staged.size === 0) {
				throw new InferError(
					'The section training plan matched no weight targets on this architecture.',
					{ code: 'ARGUMENT' },
				)
			}
			return {
				staged,
				nextLisaPool: [],
				nextLisaBlocks: 1,
				nextLisaInterval: undefined,
				nextLisaFormat: 'BF16',
				nextLisaStochastic: false,
				nextLisaSeed: 0,
				nextLisaTargets: [],
				nextLisaActive: new Set<number>(),
			}
		}
		if (pool.length === 0) {
			throw new InferError('A LISA section plan requires at least one candidate layer.', {
				code: 'ARGUMENT',
			})
		}
		const nextLisaPool = Object.freeze([...pool])
		const nextLisaBlocks = section.blocks ?? 1
		const nextLisaInterval = section.interval
		const nextLisaFormat: SectionFormat = section.format ?? 'BF16'
		const nextLisaStochastic = section.stochastic ?? false
		const nextLisaSeed = section.seed ?? 0
		const nextLisaTargets =
			requestedTargets === undefined
				? SECTION_TARGETS.filter(
						(target) =>
							target !== 'token_embd' &&
							target !== 'output_norm' &&
							target !== 'output' &&
							(!includeNorms || !normSet.has(target)),
					)
				: requestedTargets.filter(
						(target) => target !== 'token_embd' && target !== 'output_norm' && target !== 'output',
					)
		if (includeNorms) {
			for (const layer of allLayers) {
				for (const target of resolveSectionTargets(architecture, layer, SECTION_NORM_TARGETS)) {
					this.#stageSectionTarget(staged, layer, target, true)
				}
			}
			this.#stageSectionTarget(staged, undefined, 'output_norm', true)
		}
		if (requestedTargets !== undefined) {
			for (const top of ['token_embd', 'output_norm', 'output'] as const) {
				if (requestedTargets.includes(top)) {
					this.#stageSectionTarget(staged, undefined, top, true)
				}
			}
		}
		const nextLisaActive = new Set<number>()
		for (const layer of selectLisaLayers(nextLisaPool, nextLisaBlocks, 0)) {
			nextLisaActive.add(layer)
			for (const target of resolveSectionTargets(architecture, layer, nextLisaTargets)) {
				this.#stageSectionTarget(staged, layer, target, false)
			}
		}
		if (staged.size === 0) {
			throw new InferError(
				'The LISA section training plan matched no weight targets on this architecture.',
				{ code: 'ARGUMENT' },
			)
		}
		for (const layer of nextLisaPool) {
			for (const target of resolveSectionTargets(architecture, layer, nextLisaTargets)) {
				const suffix = SECTION_TARGET_SUFFIXES[target]
				const dims = computeTensorDimensions(suffix, architecture)
				this.#checkTargetBinding(dims[1] ?? 1, dims[0] ?? 1, dims[2], `blk.${layer}.${suffix}`)
			}
		}
		return {
			staged,
			nextLisaPool,
			nextLisaBlocks,
			nextLisaInterval,
			nextLisaFormat,
			nextLisaStochastic,
			nextLisaSeed,
			nextLisaTargets,
			nextLisaActive,
		}
	}

	// Configures static surgical or LISA rotating full-rank section slabs on GPU.
	#configureSection(plan: TrainPlan): void {
		const section = plan.section
		if (section === undefined) return
		const { architecture } = this.#context
		const {
			staged,
			nextLisaPool,
			nextLisaBlocks,
			nextLisaInterval,
			nextLisaFormat,
			nextLisaStochastic,
			nextLisaSeed,
			nextLisaTargets,
			nextLisaActive,
		} = this.#prepareSectionTargets(section, architecture)

		const sortedKeys = [...staged.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		const initChunks: Array<{
			readonly offset: number
			readonly values: Float32Array
		}> = []
		const stagedSections = new Map<string, GraphicsTrainSlot>()
		let cursor = 0
		for (let ki = 0; ki < sortedKeys.length; ki += 1) {
			const key = sortedKeys[ki]
			if (key === undefined) continue
			const spec = staged.get(key)
			if (spec === undefined) continue
			const suffix = SECTION_TARGET_SUFFIXES[spec.target]
			const name = spec.layer === undefined ? suffix : `blk.${spec.layer}.${suffix}`
			const dims = computeTensorDimensions(suffix, architecture)
			const columns = dims[0] ?? 1
			const rows = dims[1] ?? 1
			const experts = dims[2]
			this.#checkTargetBinding(rows, columns, experts, name)
			const length = (experts ?? 1) * rows * columns
			const values = this.#readBaseTarget(spec.layer, spec.target, rows, columns, experts)
			const offset = cursor
			cursor += length
			initChunks.push({ offset, values })
			stagedSections.set(key, {
				key,
				name,
				...(spec.layer === undefined ? {} : { layer: spec.layer }),
				target: spec.target,
				rows,
				columns,
				shape: this.#shapeOf(rows, columns, experts),
				offset,
				length,
				anchor: spec.anchor,
				...(experts === undefined ? {} : { experts }),
			})
		}
		const initParams = new Float32Array(cursor)
		for (const chunk of initChunks) {
			initParams.set(chunk.values, chunk.offset)
		}
		this.#reallocateTrainBuffers(cursor, initParams)
		this.#plan = plan
		this.#segment = plan.segment ?? BACKWARD_SEGMENT
		this.#adapters = []
		this.#adapterIndex.clear()
		this.#sections.clear()
		for (const [key, slot] of stagedSections.entries()) {
			this.#sections.set(key, slot)
		}
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaPool = nextLisaPool
		this.#lisaBlocks = nextLisaBlocks
		this.#lisaInterval = nextLisaInterval
		this.#lisaFormat = nextLisaFormat
		this.#lisaStochastic = nextLisaStochastic
		this.#lisaSeed = nextLisaSeed
		this.#lisaTargets = nextLisaTargets
		this.#lisaActive.clear()
		for (const layer of nextLisaActive) this.#lisaActive.add(layer)
		this.#names.clear()
		this.#compensated = false
		this.#workLayout = undefined
		for (const slot of this.#sections.values()) {
			this.#names.add(slot.name)
		}
		if (this.#lisaInterval !== undefined) {
			for (const layer of this.#lisaPool) {
				for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
					this.#names.add(`blk.${layer}.${SECTION_TARGET_SUFFIXES[target]}`)
				}
			}
		}
	}

	// Returns the stacked base matrices a stacked target names in an expert block.
	#stackOf(experts: ExpertFeedLayout, target: StackedTarget): StackedMatrixLayout {
		return target === 'ffn_gate_exps'
			? experts.gate
			: target === 'ffn_up_exps'
				? experts.up
				: experts.down
	}

	// Returns a section tensor's shape: `[columns]`, `[rows, columns]`, or `[experts, rows, columns]`.
	#shapeOf(rows: number, columns: number, experts: number | undefined): readonly number[] {
		return experts !== undefined
			? [experts, rows, columns]
			: rows === 1
				? [columns]
				: [rows, columns]
	}

	// Records a staged section target once under its canonical key.
	#stageSectionTarget(
		staged: Map<
			string,
			{
				readonly layer?: number
				readonly target: SectionTarget
				readonly anchor: boolean
			}
		>,
		layer: number | undefined,
		target: SectionTarget,
		anchor: boolean,
	): void {
		const key = `${layer ?? 'top'}:${target}`
		if (!staged.has(key)) {
			staged.set(key, {
				...(layer === undefined ? {} : { layer }),
				target,
				anchor,
			})
		}
	}

	// Stages replacement trainable parameter/optimizer GPU buffers before retiring the live ones.
	#stageTrainBuffers(
		bytes: number,
		withComp: boolean,
	): {
		readonly param: GPUBuffer
		readonly grad: GPUBuffer
		readonly first: GPUBuffer
		readonly second: GPUBuffer
		readonly comp: GPUBuffer | undefined
	} {
		const staged: GPUBuffer[] = []
		try {
			const param = this.#createSlicedStorageBuffer(bytes, 'params')
			staged.push(param)
			const grad = this.#createSlicedStorageBuffer(bytes, 'grads')
			staged.push(grad)
			const first = this.#createSlicedStorageBuffer(bytes, 'firsts')
			staged.push(first)
			const second = this.#createSlicedStorageBuffer(bytes, 'seconds')
			staged.push(second)
			const comp = withComp ? this.#createSlicedStorageBuffer(bytes, 'compensations') : undefined
			if (comp !== undefined) staged.push(comp)
			return { param, grad, first, second, comp }
		} catch (cause) {
			for (const buf of staged) buf.destroy()
			throw cause
		}
	}

	// Reallocates param, grad, first, second, and optional compensation GPU buffers transactionally.
	#reallocateTrainBuffers(
		totalElements: number,
		params: Float32Array,
		first?: Float32Array,
		second?: Float32Array,
		compensation?: Float32Array,
	): void {
		const bytes = Math.max(16, totalElements * 4)
		this.#checkBufferBound(alignOffset(bytes, 4), 'params', false)
		const {
			param: nextParam,
			grad: nextGrad,
			first: nextFirst,
			second: nextSecond,
			comp: nextComp,
		} = this.#stageTrainBuffers(bytes, compensation !== undefined)
		const previous = [this.#paramBuf, this.#gradBuf, this.#firstBuf, this.#secondBuf, this.#compBuf]
		this.#totalActive = totalElements
		this.#paramBuf = nextParam
		this.#gradBuf = nextGrad
		this.#firstBuf = nextFirst
		this.#secondBuf = nextSecond
		this.#compBuf = nextComp
		this.#bindingCache.clear()
		this.#pendingZero = false
		for (const old of previous) old?.destroy()
		if (params.length > 0) {
			this.#device.queue.writeBuffer(
				this.#paramBuf,
				0,
				params.buffer,
				params.byteOffset,
				params.byteLength,
			)
		}
		if (first !== undefined && first.length > 0) {
			this.#device.queue.writeBuffer(
				this.#firstBuf,
				0,
				first.buffer,
				first.byteOffset,
				first.byteLength,
			)
		}
		if (second !== undefined && second.length > 0) {
			this.#device.queue.writeBuffer(
				this.#secondBuf,
				0,
				second.buffer,
				second.byteOffset,
				second.byteLength,
			)
		}
		if (this.#compBuf !== undefined && compensation !== undefined && compensation.length > 0) {
			this.#device.queue.writeBuffer(
				this.#compBuf,
				0,
				compensation.buffer,
				compensation.byteOffset,
				compensation.byteLength,
			)
		}
	}

	// Decodes the compact overlays in sorted key order and stages a replacement overlay GPU buffer without touching live state.
	#prepareOverlayBuffer(
		overlays: ReadonlyMap<string, CompactTensor>,
		overlayMeta: ReadonlyMap<string, GraphicsOverlaySlot>,
	): {
		readonly nextOverlay: GPUBuffer
		readonly decoded: ReadonlyArray<{
			readonly key: string
			readonly values: Float32Array
			readonly offset: number
		}>
		readonly cursor: number
	} {
		const keys = [...overlays.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		const decoded: Array<{
			readonly key: string
			readonly values: Float32Array
			readonly offset: number
		}> = []
		let cursor = 0
		for (let i = 0; i < keys.length; i += 1) {
			const key = keys[i]
			if (key === undefined) continue
			const compact = overlays.get(key)
			const meta = overlayMeta.get(key)
			if (compact === undefined || meta === undefined) continue
			const values = decodeCompactTensor(compact)
			decoded.push({ key, values, offset: cursor })
			cursor += values.length
		}
		const overlayBytes = Math.max(16, alignOffset(cursor * 4, 4))
		this.#checkBufferBound(overlayBytes, 'overlays', false)
		const nextOverlay = this.#createSlicedStorageBuffer(overlayBytes, 'overlays')
		return { nextOverlay, decoded, cursor }
	}

	// Swaps in a staged overlay GPU buffer, retires the previous one, records decoded offsets on `targetOverlayMeta`, and uploads the decoded floats.
	#commitOverlayBuffer(
		prepared: {
			readonly nextOverlay: GPUBuffer
			readonly decoded: ReadonlyArray<{
				readonly key: string
				readonly values: Float32Array
				readonly offset: number
			}>
			readonly cursor: number
		},
		targetOverlayMeta: Map<string, GraphicsOverlaySlot>,
	): void {
		const { nextOverlay, decoded, cursor } = prepared
		const previous = this.#overlayBuf
		this.#overlayBuf = nextOverlay
		this.#bindingCache.clear()
		previous.destroy()
		for (const item of decoded) {
			const meta = targetOverlayMeta.get(item.key)
			if (meta !== undefined) {
				targetOverlayMeta.set(item.key, {
					...meta,
					offset: item.offset,
				})
			}
		}
		if (cursor > 0) {
			const host = new Float32Array(cursor)
			for (const item of decoded) {
				host.set(item.values, item.offset)
			}
			this.#device.queue.writeBuffer(this.#overlayBuf, 0, host)
		}
	}

	// Uploads all inactive LISA compact overlays decoded into #overlayBuf transactionally.
	#uploadOverlays(): void {
		this.#commitOverlayBuffer(
			this.#prepareOverlayBuffer(this.#overlays, this.#overlayMeta),
			this.#overlayMeta,
		)
	}

	// Rotates active LISA blocks at optimizer `step` on GPU: compacts leaving blocks, dithered by
	// `step` when the plan rounds stochastically, and activates entering blocks.
	async #rotateLisa(round: number, step: number): Promise<void> {
		const { architecture } = this.#context
		const nextLayers = new Set<number>(selectLisaLayers(this.#lisaPool, this.#lisaBlocks, round))
		const withComp = this.#compensated && this.#compBuf !== undefined
		const [
			paramsHost = new Float32Array(0),
			firstHost = new Float32Array(0),
			secondHost = new Float32Array(0),
			compHost,
		] = await this.#readFloatBuffers(
			[
				this.#paramBuf,
				this.#firstBuf,
				this.#secondBuf,
				...(withComp && this.#compBuf !== undefined ? [this.#compBuf] : []),
			],
			this.#totalActive,
		)
		const nextOverlays = new Map(this.#overlays)
		const nextOverlayMeta = new Map(this.#overlayMeta)
		const nextSections = new Map<string, GraphicsTrainSlot>()
		const nextLisaActive = new Set<number>()
		const preserved = new Map<
			string,
			{
				readonly slot: GraphicsTrainSlot
				readonly values: Float32Array
				readonly first: Float32Array
				readonly second: Float32Array
				readonly compensation?: Float32Array
			}
		>()
		for (const [key, slot] of this.#sections.entries()) {
			const values = paramsHost.slice(slot.offset, slot.offset + slot.length)
			if (!slot.anchor && slot.layer !== undefined && !nextLayers.has(slot.layer)) {
				if (compHost !== undefined) {
					for (let index = 0; index < values.length; index += 1) {
						values[index] = Math.fround((values[index] ?? 0) + (compHost[slot.offset + index] ?? 0))
					}
				}
				const target = SECTION_TARGETS.find((item) => item === slot.target)
				if (target !== undefined) {
					nextOverlays.set(
						key,
						encodeCompactTensor(
							values,
							slot.rows,
							slot.columns,
							this.#lisaFormat,
							this.#lisaStochastic
								? {
										seed: this.#lisaSeed,
										step,
										tensor: computeSectionOrdinal(slot.layer, target),
									}
								: undefined,
							slot.experts,
						),
					)
					nextOverlayMeta.set(key, {
						name: slot.name,
						layer: slot.layer,
						target,
						rows: slot.rows,
						columns: slot.columns,
						offset: 0,
						...(slot.experts === undefined ? {} : { experts: slot.experts }),
					})
				}
				continue
			}
			preserved.set(key, {
				slot,
				values,
				first: firstHost.slice(slot.offset, slot.offset + slot.length),
				second: secondHost.slice(slot.offset, slot.offset + slot.length),
				...(compHost === undefined
					? {}
					: {
							compensation: compHost.slice(slot.offset, slot.offset + slot.length),
						}),
			})
		}
		for (const layer of nextLayers) {
			nextLisaActive.add(layer)
			for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
				const key = `${layer}:${target}`
				if (preserved.has(key)) continue
				const suffix = SECTION_TARGET_SUFFIXES[target]
				const name = `blk.${layer}.${suffix}`
				const dims = computeTensorDimensions(suffix, architecture)
				const columns = dims[0] ?? 1
				const rows = dims[1] ?? 1
				const experts = dims[2]
				const length = (experts ?? 1) * rows * columns
				const compact = nextOverlays.get(key)
				const values =
					compact !== undefined
						? decodeCompactTensor(compact)
						: this.#readBaseTarget(layer, target, rows, columns, experts)
				if (compact !== undefined) {
					nextOverlays.delete(key)
					nextOverlayMeta.delete(key)
				}
				preserved.set(key, {
					slot: {
						key,
						name,
						layer,
						target,
						rows,
						columns,
						shape: this.#shapeOf(rows, columns, experts),
						offset: 0,
						length,
						anchor: false,
						...(experts === undefined ? {} : { experts }),
					},
					values,
					first: new Float32Array(length),
					second: new Float32Array(length),
				})
			}
		}
		const keys = [...preserved.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		let cursor = 0
		for (let i = 0; i < keys.length; i += 1) {
			const key = keys[i]
			if (key === undefined) continue
			const item = preserved.get(key)
			if (item === undefined) continue
			nextSections.set(key, { ...item.slot, offset: cursor })
			cursor += item.slot.length
		}
		const nextParams = new Float32Array(cursor)
		const nextFirst = new Float32Array(cursor)
		const nextSecond = new Float32Array(cursor)
		const nextComp = this.#compensated ? new Float32Array(cursor) : undefined
		for (const [key, slot] of nextSections.entries()) {
			const item = preserved.get(key)
			if (item === undefined) continue
			nextParams.set(item.values, slot.offset)
			nextFirst.set(item.first, slot.offset)
			nextSecond.set(item.second, slot.offset)
			if (nextComp !== undefined && item.compensation !== undefined) {
				nextComp.set(item.compensation, slot.offset)
			}
		}
		const overlayPrepared = this.#prepareOverlayBuffer(nextOverlays, nextOverlayMeta)
		try {
			this.#reallocateTrainBuffers(cursor, nextParams, nextFirst, nextSecond, nextComp)
		} catch (cause) {
			overlayPrepared.nextOverlay.destroy()
			throw cause
		}
		this.#sections.clear()
		for (const [key, slot] of nextSections) this.#sections.set(key, slot)
		this.#overlays.clear()
		for (const [key, compact] of nextOverlays) this.#overlays.set(key, compact)
		this.#overlayMeta.clear()
		for (const [key, meta] of nextOverlayMeta) this.#overlayMeta.set(key, meta)
		this.#lisaActive.clear()
		for (const layer of nextLisaActive) this.#lisaActive.add(layer)
		this.#commitOverlayBuffer(overlayPrepared, this.#overlayMeta)
		await this.#device.queue.onSubmittedWorkDone()
	}

	// Restores active and inactive section tensors from a checkpoint snapshot onto GPU.
	async #restoreSection(states: readonly ParameterState[]): Promise<void> {
		const { architecture } = this.#context
		const normSet = new Set<SectionTarget>(SECTION_NORM_TARGETS)
		const suffixToTarget = new Map<string, SectionTarget>(
			SECTION_TARGETS.map((target) => [SECTION_TARGET_SUFFIXES[target], target]),
		)
		const mixers = computeMixers(architecture)
		const tables = BLOCK_TENSORS[architecture.family]
		const parsed: Array<{
			readonly key: string
			readonly name: string
			readonly layer?: number
			readonly target: SectionTarget
			readonly rows: number
			readonly columns: number
			readonly experts?: number
			readonly state: ParameterState
		}> = []
		const seen = new Set<string>()
		for (const state of states) {
			const match = SECTION_TENSOR_PATTERN.exec(state.name)
			const rawLayer = match?.[1]
			const rawSuffix = match?.[2]
			const rawTop = match?.[3]
			const target =
				rawTop !== undefined
					? suffixToTarget.get(`${rawTop}.weight`)
					: rawSuffix === undefined
						? undefined
						: suffixToTarget.get(rawSuffix)
			const layer = rawLayer === undefined ? undefined : Number(rawLayer)
			if (match === null || target === undefined || seen.has(state.name)) {
				throw new InferError(
					`Checkpoint restore tensor ${quoteFaultText(state.name)} is invalid or duplicated.`,
					{ code: 'BINDING', context: { name: state.name } },
				)
			}
			if (layer !== undefined) {
				const mixer = mixers[layer]
				if (mixer === undefined || !Object.hasOwn(tables[mixer], SECTION_TARGET_SUFFIXES[target])) {
					throw new InferError(
						`Checkpoint restore tensor ${quoteFaultText(state.name)} does not fit this architecture.`,
						{ code: 'BINDING', context: { name: state.name } },
					)
				}
			}
			const dims = computeTensorDimensions(SECTION_TARGET_SUFFIXES[target], architecture)
			const columns = dims[0] ?? 1
			const rows = dims[1] ?? 1
			const experts = dims[2]
			const expected = (experts ?? 1) * rows * columns
			if (state.values.length !== expected) {
				throw new InferError(
					`Checkpoint restore tensor ${quoteFaultText(state.name)} has length ${state.values.length}; expected ${expected}.`,
					{ code: 'BINDING', context: { name: state.name } },
				)
			}
			if (state.compensation !== undefined && state.compensation.length !== expected) {
				throw new InferError(
					`Checkpoint restore tensor ${quoteFaultText(state.name)} has compensation length ${state.compensation.length}; expected ${expected}.`,
					{ code: 'BINDING', context: { name: state.name } },
				)
			}
			seen.add(state.name)
			parsed.push({
				key: `${layer ?? 'top'}:${target}`,
				name: state.name,
				...(layer === undefined ? {} : { layer }),
				target,
				rows,
				columns,
				...(experts === undefined ? {} : { experts }),
				state,
			})
		}
		const nextSections = new Map<string, GraphicsTrainSlot>()
		const nextOverlays = new Map<string, CompactTensor>()
		const nextOverlayMeta = new Map<string, GraphicsOverlaySlot>()
		const nextLisaActive = new Set<number>()
		const activeItems: Array<(typeof parsed)[number]> = []
		for (const item of parsed) {
			if (item.state.first.length === 0 && item.state.second.length === 0) {
				nextOverlays.set(
					item.key,
					encodeCompactTensor(
						item.state.values,
						item.rows,
						item.columns,
						this.#lisaFormat,
						undefined,
						item.experts,
					),
				)
				nextOverlayMeta.set(item.key, {
					name: item.name,
					...(item.layer === undefined ? {} : { layer: item.layer }),
					target: item.target,
					rows: item.rows,
					columns: item.columns,
					offset: 0,
					...(item.experts === undefined ? {} : { experts: item.experts }),
				})
			} else {
				this.#checkTargetBinding(item.rows, item.columns, item.experts, item.name)
				activeItems.push(item)
			}
		}
		activeItems.sort((left, right) => this.#compareSectionKey(left.key, right.key))
		let cursor = 0
		for (let i = 0; i < activeItems.length; i += 1) {
			const item = activeItems[i]
			if (item === undefined) continue
			const anchor =
				this.#lisaInterval === undefined
					? normSet.has(item.target)
					: item.layer === undefined || normSet.has(item.target)
			if (item.layer !== undefined && !anchor) nextLisaActive.add(item.layer)
			const length = (item.experts ?? 1) * item.rows * item.columns
			nextSections.set(item.key, {
				key: item.key,
				name: item.name,
				...(item.layer === undefined ? {} : { layer: item.layer }),
				target: item.target,
				rows: item.rows,
				columns: item.columns,
				shape: this.#shapeOf(item.rows, item.columns, item.experts),
				offset: cursor,
				length,
				anchor,
				...(item.experts === undefined ? {} : { experts: item.experts }),
			})
			cursor += length
		}
		const hasCompensation = activeItems.some(
			(item) => item.state.compensation !== undefined && item.state.compensation.length > 0,
		)
		const paramsHost = new Float32Array(cursor)
		const firstHost = new Float32Array(cursor)
		const secondHost = new Float32Array(cursor)
		const compHost = hasCompensation ? new Float32Array(cursor) : undefined
		for (const item of activeItems) {
			const slot = nextSections.get(item.key)
			if (slot === undefined) continue
			paramsHost.set(item.state.values, slot.offset)
			firstHost.set(item.state.first, slot.offset)
			secondHost.set(item.state.second, slot.offset)
			if (compHost !== undefined && item.state.compensation !== undefined) {
				compHost.set(item.state.compensation, slot.offset)
			}
		}
		const overlayPrepared = this.#prepareOverlayBuffer(nextOverlays, nextOverlayMeta)
		try {
			this.#reallocateTrainBuffers(cursor, paramsHost, firstHost, secondHost, compHost)
		} catch (cause) {
			overlayPrepared.nextOverlay.destroy()
			throw cause
		}
		this.#sections.clear()
		for (const [key, slot] of nextSections) this.#sections.set(key, slot)
		this.#overlays.clear()
		for (const [key, compact] of nextOverlays) this.#overlays.set(key, compact)
		this.#overlayMeta.clear()
		for (const [key, meta] of nextOverlayMeta) this.#overlayMeta.set(key, meta)
		this.#lisaActive.clear()
		for (const layer of nextLisaActive) this.#lisaActive.add(layer)
		this.#compensated = hasCompensation
		this.#commitOverlayBuffer(overlayPrepared, this.#overlayMeta)
		await this.#device.queue.onSubmittedWorkDone()
	}

	// Reads one base target tensor from frozen kernel memory as a fresh F32 array.
	#readBaseTarget(
		layer: number | undefined,
		target: SectionTarget,
		rows: number,
		columns: number,
		experts?: number,
	): Float32Array {
		const { memory, architecture } = this.#context
		if (layer === undefined) {
			if (target === 'output_norm') {
				const start = this.#weights.norm / 4
				return this.#view.slice(start, start + columns)
			}
			const matrix =
				target === 'output'
					? (this.#weights.output ?? this.#weights.embedding)
					: this.#weights.embedding
			return readBaseMatrix(memory, [matrix], columns, 0, rows)
		}
		const block = this.#weights.blocks[layer]
		if (block === undefined) return new Float32Array((experts ?? 1) * rows * columns)
		if (target === 'attn_norm') {
			const offset = block.mixer === 'attention' ? block.attention : block.delta
			return this.#view.slice(offset / 4, offset / 4 + columns)
		}
		if (target === 'ffn_norm' || target === 'post_attention_norm') {
			return this.#view.slice(block.feedforward / 4, block.feedforward / 4 + columns)
		}
		if (block.experts !== undefined && target === 'ffn_gate_inp') {
			return readBaseMatrix(memory, [block.experts.router], columns, 0, rows)
		}
		if (block.experts !== undefined && isStackedTarget(target)) {
			const stack = this.#stackOf(block.experts, target)
			const bytes = new Uint8Array(memory.buffer)
			const out = new Float32Array(stack.experts * rows * columns)
			for (let expert = 0; expert < stack.experts; expert += 1) {
				const start = stack.offset + expert * stack.stride
				out.set(
					widenTensor(bytes.subarray(start, start + stack.stride), stack.format),
					expert * rows * columns,
				)
			}
			return out
		}
		if (target === 'ffn_gate') return readBaseMatrix(memory, block.gate, columns, 0, rows)
		if (target === 'ffn_up') {
			return readBaseMatrix(memory, block.gate, columns, architecture.width, rows)
		}
		if (target === 'ffn_down') return readBaseMatrix(memory, [block.down], columns, 0, rows)
		if (block.mixer === 'attention') {
			const gated = ARCHITECTURE_FAMILIES[architecture.family].gated
			const keyed = (gated ? 2 : 1) * architecture.queries * architecture.head
			const span = architecture.groups * architecture.head
			if (target === 'attn_q') return readBaseMatrix(memory, block.projection, columns, 0, rows)
			if (target === 'attn_k') return readBaseMatrix(memory, block.projection, columns, keyed, rows)
			if (target === 'attn_v') {
				return readBaseMatrix(memory, block.projection, columns, keyed + span, rows)
			}
			if (target === 'attn_q_norm') {
				const off = (block.query ?? 0) / 4
				return this.#view.slice(off, off + columns)
			}
			if (target === 'attn_k_norm') {
				const off = (block.key ?? 0) / 4
				return this.#view.slice(off, off + columns)
			}
			if (target === 'attn_output') return readBaseMatrix(memory, [block.output], columns, 0, rows)
		}
		if (block.mixer === 'delta' && architecture.delta !== undefined) {
			const channels = computeChannels(architecture.delta)
			const inner = architecture.delta.values * architecture.delta.head
			const vals = architecture.delta.values
			if (target === 'attn_qkv') return readBaseMatrix(memory, block.projection, columns, 0, rows)
			if (target === 'attn_gate') {
				return readBaseMatrix(memory, block.projection, columns, channels, rows)
			}
			if (target === 'ssm_beta') {
				return readBaseMatrix(memory, block.projection, columns, channels + inner, rows)
			}
			if (target === 'ssm_alpha') {
				return readBaseMatrix(memory, block.projection, columns, channels + inner + vals, rows)
			}
			if (target === 'ssm_conv1d') {
				const off = block.taps / 4
				return this.#view.slice(off, off + rows * columns)
			}
			if (target === 'ssm_dt') {
				const off = block.bias / 4
				return this.#view.slice(off, off + columns)
			}
			if (target === 'ssm_a') {
				const off = block.decay / 4
				return this.#view.slice(off, off + columns)
			}
			if (target === 'ssm_norm') {
				const off = block.norm / 4
				return this.#view.slice(off, off + columns)
			}
			if (target === 'ssm_out') return readBaseMatrix(memory, [block.output], columns, 0, rows)
		}
		return new Float32Array(rows * columns)
	}

	// Computes the strip-mined readout row chunk size aligned to `BACKWARD_LIMITS.readoutCacheCap`.
	#computeReadoutBatch(segLen: number, readoutStrip: number): number {
		const { vocabulary } = this.#context.architecture
		const baseReadoutBatch = Math.min(
			segLen,
			Math.max(1, Math.floor((64 * 1024 * 1024) / (4 * Math.max(1, readoutStrip)))),
		)
		if (vocabulary <= readoutStrip || this.#context.strict) return baseReadoutBatch
		const readoutCacheRowBytes = vocabulary * 4
		const rawCacheBatch = Math.max(
			1,
			Math.floor(BACKWARD_LIMITS.readoutCacheCap / Math.max(1, readoutCacheRowBytes)),
		)
		const alignedCacheBatch =
			rawCacheBatch >= 64 ? Math.floor(rawCacheBatch / 64) * 64 : rawCacheBatch
		return Math.min(baseReadoutBatch, alignedCacheBatch)
	}

	// Computes and ensures GPU workspace buffers for `totalLen` tokens and `segLen` segments.
	#ensureWorkspace(
		totalLen: number,
		segLen: number,
		segmentCount: number,
		tokensCapacity = totalLen,
		deltaBatches = 1,
		extraScalars = 0,
	): GraphicsWorkLayout {
		const { architecture } = this.#context
		const { dimension, layers, width, queries, groups, head, vocabulary, delta } = architecture
		const maxRank = Math.max(1, ...this.#adapters.map((pair) => pair.rank))
		const readoutStrip = Math.min(VOCABULARY_STRIP, vocabulary)
		const readoutBatch = this.#computeReadoutBatch(segLen, readoutStrip)
		const kvSpan = groups * head
		const qWidth = queries * head
		const attnProj = computeProjection(architecture)
		const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
		const deltaChannels = delta === undefined ? 0 : computeChannels(delta)
		const deltaInner = delta === undefined ? 0 : delta.values * delta.head
		const deltaQkWidth = delta === undefined ? 0 : delta.keys * delta.head
		const deltaValues = delta === undefined ? 0 : delta.values
		const deltaMatLen = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const projStride = Math.max(attnProj, deltaStride, 2 * width)
		const gatedWidth = Math.max(2 * width, 2 * deltaInner)
		const prodWidth = Math.max(width, deltaInner)
		const maxNormHeads = Math.max(1, queries, groups, deltaValues)
		const normalizedDeltaBatches = Math.max(1, deltaBatches)
		const perSeqSeg = Math.max(1, Math.ceil(segLen / normalizedDeltaBatches))

		const prev = this.#workLayout
		const prevWork = this.#workBuf
		const prevLayer = this.#layerBuf
		const prevLayerGrad = this.#layerGradBuf
		const prevEntryFinal = this.#blockEntryBanks.at(-1)
		const prevDRes = this.#dResidualBuf
		const prevBounds = this.#deltaBoundsBuf
		const prevTokens = this.#tokensBuf
		const prevScalars = this.#scalarBuf
		const prevReadout = this.#readoutCacheBuffer
		const prevCache = this.#cacheBuf
		const needWorkRealloc =
			prev === undefined ||
			prev.segment < segLen ||
			prev.readout.strip < readoutStrip ||
			prev.readout.batch < readoutBatch ||
			this.#workRankCapacity < maxRank ||
			this.#deltaBatchCapacity < normalizedDeltaBatches ||
			this.#deltaSeqSegCapacity < perSeqSeg
		const needLayerRealloc =
			this.#layerBuf === undefined ||
			this.#layerGradBuf === undefined ||
			this.#layerCapacity < totalLen
		const nextLayerSeq = Math.max(this.#layerCapacity, totalLen)
		const kvStride = alignOffset(Math.max(4, nextLayerSeq * kvSpan), 4)
		const layerBytes = Math.max(16, alignOffset(2 * kvStride * 4, 4))

		const layout: GraphicsWorkLayout = needWorkRealloc
			? this.#computeWorkLayout({
					totalLen: nextLayerSeq,
					segLen,
					dimension,
					kvSpan,
					qWidth,
					queries,
					projStride,
					gatedWidth,
					prodWidth,
					maxNormHeads,
					deltaChannels,
					deltaInner,
					deltaQkWidth,
					deltaValues,
					deltaMatLen,
					deltaBatches: normalizedDeltaBatches,
					readoutStrip,
					readoutBatch,
					maxRank,
					width,
					experts: architecture.moe?.experts ?? 0,
					active: architecture.moe?.active ?? 1,
				})
			: needLayerRealloc
				? {
						...prev,
						sequence: nextLayerSeq,
						layer: {
							keys: 0,
							values: kvStride,
							gradients: { keys: 0, values: kvStride },
						},
					}
				: prev

		const needEntryRealloc =
			this.#blockEntryBanks.length === 0 || this.#blockEntrySequence < totalLen
		const layerStrideBytes = Math.max(
			16,
			alignOffset(totalLen * dimension * 4, this.#limits.alignment),
		)
		const needDResFloats = totalLen * dimension
		const deltaLayers = this.#weights.blocks.filter((b) => b.mixer === 'delta').length
		const needBoundsFloats =
			delta === undefined || deltaLayers === 0
				? 0
				: deltaLayers *
					normalizedDeltaBatches *
					segmentCount *
					((CONVOLUTION_TAPS - 1) * deltaChannels + deltaMatLen)
		const needTokens = Math.max(totalLen, tokensCapacity)
		const numStrips = Math.ceil(vocabulary / layout.readout.strip)
		const needScalars =
			BACKWARD_LIMITS.scalarWords + layout.readout.batch * (4 + numStrips) + extraScalars

		// Validate every storage/copy growth bound before destroying any existing buffer.
		if (needWorkRealloc) {
			this.#checkBufferBound(Math.max(16, alignOffset(layout.floats * 4, 4)), 'workspace', true)
		}
		if (needLayerRealloc) {
			this.#checkBufferBound(layerBytes, 'layer', true)
		}
		if (needEntryRealloc) {
			this.#checkBufferBound(layerStrideBytes, 'blockEntry', false)
		}
		if (this.#dResidualBuf === undefined || this.#dResidualFloats < needDResFloats) {
			this.#checkBufferBound(Math.max(16, alignOffset(needDResFloats * 4, 4)), 'dResidual', true)
		}
		if (
			needBoundsFloats > 0 &&
			(this.#deltaBoundsBuf === undefined || this.#deltaBoundsFloats < needBoundsFloats)
		) {
			this.#checkBufferBound(
				Math.max(16, alignOffset(needBoundsFloats * 4, 4)),
				'deltaBounds',
				false,
			)
		}
		if (this.#tokensCapacity < needTokens) {
			this.#checkBufferBound(Math.max(16, alignOffset(needTokens * 4, 4)), 'tokens', true)
		}
		if (this.#scalarCapacityFloats < needScalars) {
			this.#checkBufferBound(Math.max(16, alignOffset(needScalars * 4, 4)), 'scalars', true)
		}

		const wyScratch = needWorkRealloc
			? this.#computeDeltaWyScratch(normalizedDeltaBatches, perSeqSeg, deltaValues, deltaInner)
			: undefined
		const {
			nextWork,
			nextLayer,
			nextLayerGrad,
			nextBanks,
			nextBanksStrideBytes,
			nextBanksLayersPerBank,
			nextDRes,
			nextBounds,
			nextTokens,
			nextScalars,
			nextReadout,
			dropReadout,
			nextCachePlan,
			nextCache,
		} = this.#stageWorkspaceGrowth({
			needWorkRealloc,
			needLayerRealloc,
			needEntryRealloc,
			layout,
			layerBytes,
			layers,
			layerStrideBytes,
			needDResFloats,
			needBoundsFloats,
			needTokens,
			needScalars,
			vocabulary,
			totalLen,
		})
		const retired: GPUBuffer[] = []

		if (nextWork !== undefined && wyScratch !== undefined) {
			if (this.#workBuf !== undefined) retired.push(this.#workBuf)
			this.#workBuf = nextWork
			this.#workRankCapacity = maxRank
			this.#deltaBatchCapacity = normalizedDeltaBatches
			this.#deltaSeqSegCapacity = perSeqSeg
			this.#deltaTrajSlotFloats =
				(Math.max(1, Math.ceil(perSeqSeg / DELTA_WY_CHUNK)) + 1) * deltaMatLen
			this.#deltaWyScratchFloats = wyScratch.floats
			this.#deltaWyScratchSlots = wyScratch.slots
		}
		if (nextLayer !== undefined && nextLayerGrad !== undefined) {
			if (this.#layerBuf !== undefined) retired.push(this.#layerBuf)
			if (this.#layerGradBuf !== undefined) retired.push(this.#layerGradBuf)
			this.#layerBuf = nextLayer
			this.#layerGradBuf = nextLayerGrad
			this.#layerCapacity = nextLayerSeq
		}
		if (needWorkRealloc || needLayerRealloc) {
			this.#workLayout = layout
		}
		if (nextBanks !== undefined) {
			for (const bank of this.#blockEntryBanks) retired.push(bank)
			this.#blockEntryBanks = [...nextBanks]
			this.#blockEntrySequence = totalLen
			this.#blockEntryLayerStrideBytes = nextBanksStrideBytes
			this.#blockEntryLayersPerBank = nextBanksLayersPerBank
		}
		if (nextDRes !== undefined) {
			if (this.#dResidualBuf !== undefined) retired.push(this.#dResidualBuf)
			this.#dResidualBuf = nextDRes
			this.#dResidualFloats = needDResFloats
		}
		if (nextBounds !== undefined) {
			if (this.#deltaBoundsBuf !== undefined) retired.push(this.#deltaBoundsBuf)
			this.#deltaBoundsBuf = nextBounds
			this.#deltaBoundsFloats = needBoundsFloats
		}
		if (nextTokens !== undefined) {
			retired.push(this.#tokensBuf)
			this.#tokensBuf = nextTokens
			this.#tokensCapacity = needTokens
		}
		if (nextScalars !== undefined) {
			retired.push(this.#scalarBuf)
			this.#scalarBuf = nextScalars
			this.#scalarCapacityFloats = needScalars
		}
		if (nextReadout !== undefined) {
			if (this.#readoutCacheBuffer !== undefined) retired.push(this.#readoutCacheBuffer)
			this.#readoutCacheBuffer = nextReadout
			this.#readoutCacheBytes = nextReadout.size
		} else if (dropReadout && this.#readoutCacheBuffer !== undefined) {
			retired.push(this.#readoutCacheBuffer)
			this.#readoutCacheBuffer = undefined
			this.#readoutCacheBytes = 0
		}
		if (nextCachePlan !== undefined) {
			if (this.#cacheBuf !== undefined) retired.push(this.#cacheBuf)
			this.#cacheBuf = nextCache
			this.#cachePlan = nextCachePlan
		}
		for (const buf of retired) buf.destroy()
		if (
			prevWork !== this.#workBuf ||
			prevLayer !== this.#layerBuf ||
			prevLayerGrad !== this.#layerGradBuf ||
			prevEntryFinal !== this.#blockEntryBanks.at(-1) ||
			prevDRes !== this.#dResidualBuf ||
			prevBounds !== this.#deltaBoundsBuf ||
			prevTokens !== this.#tokensBuf ||
			prevScalars !== this.#scalarBuf ||
			prevReadout !== this.#readoutCacheBuffer ||
			prevCache !== this.#cacheBuf
		) {
			this.#bindingCache.clear()
		}
		return layout
	}

	// Stages replacement workspace GPU buffers atomically before retiring old buffers or updating state.
	#stageWorkspaceGrowth(options: {
		readonly needWorkRealloc: boolean
		readonly needLayerRealloc: boolean
		readonly needEntryRealloc: boolean
		readonly layout: GraphicsWorkLayout
		readonly layerBytes: number
		readonly layers: number
		readonly layerStrideBytes: number
		readonly needDResFloats: number
		readonly needBoundsFloats: number
		readonly needTokens: number
		readonly needScalars: number
		readonly vocabulary: number
		readonly totalLen: number
	}): {
		readonly nextWork: GPUBuffer | undefined
		readonly nextLayer: GPUBuffer | undefined
		readonly nextLayerGrad: GPUBuffer | undefined
		readonly nextBanks: readonly GPUBuffer[] | undefined
		readonly nextBanksStrideBytes: number
		readonly nextBanksLayersPerBank: number
		readonly nextDRes: GPUBuffer | undefined
		readonly nextBounds: GPUBuffer | undefined
		readonly nextTokens: GPUBuffer | undefined
		readonly nextScalars: GPUBuffer | undefined
		readonly nextReadout: GPUBuffer | undefined
		readonly dropReadout: boolean
		readonly nextCachePlan:
			| {
					readonly sequence: number
					readonly bytes: number
					readonly attention: ReadonlyMap<
						number,
						{
							readonly keys: number
							readonly values: number
							readonly qRot: number
							readonly attended: number
							readonly maxima: number
							readonly denominators: number
							readonly xMid: number
							readonly qPreNorm?: number
							readonly kPreNorm?: number
							readonly projected?: number
						}
					>
					readonly ffn: ReadonlyMap<number, number>
			  }
			| undefined
		readonly nextCache: GPUBuffer | undefined
	} {
		const {
			needWorkRealloc,
			needLayerRealloc,
			needEntryRealloc,
			layout,
			layerBytes,
			layers,
			layerStrideBytes,
			needDResFloats,
			needBoundsFloats,
			needTokens,
			needScalars,
			vocabulary,
			totalLen,
		} = options
		const staged: GPUBuffer[] = []
		try {
			const nextWork = needWorkRealloc
				? this.#createStorageBuffer(layout.floats * 4, 'workspace')
				: undefined
			if (nextWork !== undefined) staged.push(nextWork)
			const nextLayer = needLayerRealloc
				? this.#createStorageBuffer(layerBytes, 'layer')
				: undefined
			if (nextLayer !== undefined) staged.push(nextLayer)
			const nextLayerGrad = needLayerRealloc
				? this.#createStorageBuffer(layerBytes, 'layerGrad')
				: undefined
			if (nextLayerGrad !== undefined) staged.push(nextLayerGrad)
			const maxBuffer = Math.min(this.#limits.buffer, BACKWARD_LIMITS.bufferLimit)
			const totalEntryLayers = layers + 1
			const nextBanksLayersPerBank = needEntryRealloc
				? Math.max(1, Math.floor(maxBuffer / layerStrideBytes))
				: 0
			const nextBanks = needEntryRealloc
				? Array.from(
						{
							length: Math.ceil(totalEntryLayers / nextBanksLayersPerBank),
						},
						(_, bankIndex) => {
							const bankCount = Math.ceil(totalEntryLayers / nextBanksLayersPerBank)
							const countInBank = Math.min(
								nextBanksLayersPerBank,
								totalEntryLayers - bankIndex * nextBanksLayersPerBank,
							)
							const bankBytes = countInBank * layerStrideBytes
							const allocated =
								bankIndex === bankCount - 1
									? this.#createSlicedStorageBuffer(bankBytes, 'blockEntry')
									: this.#createCopyBuffer(bankBytes, 'blockEntry')
							staged.push(allocated)
							return allocated
						},
					)
				: undefined
			const nextDRes =
				this.#dResidualBuf === undefined || this.#dResidualFloats < needDResFloats
					? this.#createStorageBuffer(needDResFloats * 4, 'dResidual')
					: undefined
			if (nextDRes !== undefined) staged.push(nextDRes)
			const nextBounds =
				needBoundsFloats > 0 &&
				(this.#deltaBoundsBuf === undefined || this.#deltaBoundsFloats < needBoundsFloats)
					? this.#createCopyBuffer(needBoundsFloats * 4, 'deltaBounds')
					: undefined
			if (nextBounds !== undefined) staged.push(nextBounds)
			const nextTokens =
				this.#tokensCapacity < needTokens
					? this.#createStorageBuffer(needTokens * 4, 'tokens')
					: undefined
			if (nextTokens !== undefined) staged.push(nextTokens)
			const nextScalars =
				this.#scalarCapacityFloats < needScalars
					? this.#createStorageBuffer(needScalars * 4, 'scalars')
					: undefined
			if (nextScalars !== undefined) staged.push(nextScalars)
			const cacheBytes = layout.readout.batch * vocabulary * 4
			const maxReadout = Math.min(
				this.#limits.buffer,
				this.#limits.binding,
				BACKWARD_LIMITS.bufferLimit,
				BACKWARD_LIMITS.readoutCacheCap,
			)
			const wantReadout =
				vocabulary > layout.readout.strip && !this.#context.strict && cacheBytes <= maxReadout
			const nextReadout =
				wantReadout &&
				(this.#readoutCacheBuffer === undefined || this.#readoutCacheBytes < cacheBytes)
					? this.#createStorageBuffer(cacheBytes, 'readoutCache')
					: undefined
			if (nextReadout !== undefined) staged.push(nextReadout)
			const dropReadout = !wantReadout && this.#readoutCacheBuffer !== undefined
			const nextCachePlan =
				this.#cachePlan === undefined || this.#cachePlan.sequence < totalLen
					? this.#planActivationCache(
							totalLen,
							Math.min(
								this.#limits.buffer,
								BACKWARD_LIMITS.bufferLimit,
								BACKWARD_LIMITS.activationCacheCap,
							),
						)
					: undefined
			const nextCache =
				nextCachePlan !== undefined && nextCachePlan.bytes >= 16
					? this.#device.createBuffer({
							size: alignOffset(nextCachePlan.bytes, 4),
							usage: WGSL_USAGE.source | WGSL_USAGE.destination,
						})
					: undefined
			if (nextCache !== undefined) staged.push(nextCache)
			return {
				nextWork,
				nextLayer,
				nextLayerGrad,
				nextBanks,
				nextBanksStrideBytes: needEntryRealloc ? layerStrideBytes : 0,
				nextBanksLayersPerBank,
				nextDRes,
				nextBounds,
				nextTokens,
				nextScalars,
				nextReadout,
				dropReadout,
				nextCachePlan,
				nextCache,
			}
		} catch (cause) {
			for (const buf of staged) buf.destroy()
			throw cause
		}
	}

	// Plans a VRAM-budgeted per-layer forward activation cache stored in `#cacheBuf` (`COPY_SRC | COPY_DST`).
	#planActivationCache(
		sequence: number,
		capBytes: number,
	): {
		readonly sequence: number
		readonly bytes: number
		readonly attention: ReadonlyMap<
			number,
			{
				readonly keys: number
				readonly values: number
				readonly qRot: number
				readonly attended: number
				readonly maxima: number
				readonly denominators: number
				readonly xMid: number
				readonly qPreNorm?: number
				readonly kPreNorm?: number
				readonly projected?: number
			}
		>
		readonly ffn: ReadonlyMap<number, number>
	} {
		const { architecture } = this.#context
		const { family, layers, dimension, queries, groups, head, width } = architecture
		const { gated, normed } = ARCHITECTURE_FAMILIES[family]
		const qWidth = queries * head
		const span = groups * head
		const projection = computeProjection(architecture)
		const attention = new Map<
			number,
			{
				readonly keys: number
				readonly values: number
				readonly qRot: number
				readonly attended: number
				readonly maxima: number
				readonly denominators: number
				readonly xMid: number
				readonly qPreNorm?: number
				readonly kPreNorm?: number
				readonly projected?: number
			}
		>()
		const ffn = new Map<number, number>()
		const alloc = { cursor: 0 }
		const attnLayerFloats =
			sequence *
			(2 * span +
				2 * qWidth +
				2 * queries +
				dimension +
				(normed ? qWidth + span : 0) +
				(gated ? projection : 0))
		for (let layer = 0; layer < layers; layer += 1) {
			if (this.#weights.blocks[layer]?.mixer !== 'attention') continue
			if ((alloc.cursor + attnLayerFloats) * 4 > capBytes) break
			const keys = alloc.cursor
			const values = keys + sequence * span
			const qRot = values + sequence * span
			const attended = qRot + sequence * qWidth
			const maxima = attended + sequence * qWidth
			const denominators = maxima + sequence * queries
			const xMid = denominators + sequence * queries
			const qPreNorm = normed ? xMid + sequence * dimension : undefined
			const kPreNorm = normed && qPreNorm !== undefined ? qPreNorm + sequence * qWidth : undefined
			const preProjected =
				kPreNorm !== undefined ? kPreNorm + sequence * span : xMid + sequence * dimension
			const projected = gated ? preProjected : undefined
			alloc.cursor = keys + attnLayerFloats
			attention.set(layer, {
				keys,
				values,
				qRot,
				attended,
				maxima,
				denominators,
				xMid,
				...(qPreNorm === undefined ? {} : { qPreNorm }),
				...(kPreNorm === undefined ? {} : { kPreNorm }),
				...(projected === undefined ? {} : { projected }),
			})
		}
		const ffnLayerFloats = sequence * 2 * width
		for (let layer = 0; layer < layers; layer += 1) {
			const block = this.#weights.blocks[layer]
			if (block === undefined || block.experts !== undefined) continue
			if ((alloc.cursor + ffnLayerFloats) * 4 > capBytes) break
			ffn.set(layer, alloc.cursor)
			alloc.cursor += ffnLayerFloats
		}
		return { sequence, bytes: alloc.cursor * 4, attention, ffn }
	}

	// Packs all segment scratch offsets inside #workBuf in f32 element indices.
	#computeWorkLayout(sizes: {
		readonly totalLen: number
		readonly segLen: number
		readonly dimension: number
		readonly kvSpan: number
		readonly qWidth: number
		readonly queries: number
		readonly projStride: number
		readonly gatedWidth: number
		readonly prodWidth: number
		readonly maxNormHeads: number
		readonly deltaChannels: number
		readonly deltaInner: number
		readonly deltaQkWidth: number
		readonly deltaValues: number
		readonly deltaMatLen: number
		readonly deltaBatches?: number
		readonly readoutStrip: number
		readonly readoutBatch: number
		readonly maxRank: number
		readonly width: number
		readonly experts: number
		readonly active: number
	}): GraphicsWorkLayout {
		const deltaBatches = Math.max(1, sizes.deltaBatches ?? 1)
		const perSeqSeg = Math.max(1, Math.ceil(sizes.segLen / deltaBatches))
		const wyChunks = Math.max(1, Math.ceil(perSeqSeg / DELTA_WY_CHUNK))
		const wyScratch = this.#computeDeltaWyScratch(
			deltaBatches,
			perSeqSeg,
			sizes.deltaValues,
			sizes.deltaInner,
		)
		const kvStride = alignOffset(Math.max(4, sizes.totalLen * sizes.kvSpan), 4)
		const allocs: readonly number[] = [
			sizes.segLen * sizes.dimension, // 0: xSeg
			sizes.segLen * sizes.dimension, // 1: xNormed
			sizes.segLen * sizes.dimension, // 2: xMid
			sizes.segLen * sizes.dimension, // 3: dOut
			sizes.segLen * sizes.dimension, // 4: dXMid
			sizes.segLen * sizes.dimension, // 5: dNormed
			sizes.segLen * sizes.dimension, // 6: dTmp
			sizes.segLen * sizes.maxNormHeads, // 7: normScales
			sizes.segLen * sizes.projStride, // 8: projected
			sizes.segLen * sizes.projStride, // 9: dProjected
			sizes.segLen * sizes.gatedWidth, // 10: gated
			sizes.segLen * sizes.gatedWidth, // 11: dGated
			sizes.segLen * sizes.prodWidth, // 12: product
			sizes.segLen * sizes.prodWidth, // 13: dProduct
			sizes.segLen * sizes.qWidth, // 14: qPreNorm
			sizes.segLen * sizes.qWidth, // 15: qRot
			sizes.segLen * sizes.qWidth, // 16: dQ
			sizes.segLen * sizes.qWidth, // 17: dQPre
			sizes.segLen * sizes.kvSpan, // 18: kPreNorm
			sizes.segLen * sizes.kvSpan, // 19: dKSeg
			sizes.segLen * sizes.kvSpan, // 20: dKPre
			sizes.segLen * sizes.kvSpan, // 21: vSeg
			sizes.segLen * sizes.kvSpan, // 22: dVSeg
			sizes.segLen * sizes.qWidth, // 23: attended
			sizes.segLen * sizes.qWidth, // 24: dAttended
			sizes.segLen * sizes.qWidth, // 25: dGateRaw
			sizes.segLen * sizes.queries, // 26: statsM
			sizes.segLen * sizes.queries, // 27: statsL
			(CONVOLUTION_TAPS - 1) * sizes.deltaChannels * deltaBatches, // 28: convWin
			sizes.segLen * sizes.deltaChannels, // 29: convSum
			sizes.segLen * sizes.deltaChannels, // 30: preConv
			(CONVOLUTION_TAPS - 1) * sizes.deltaChannels * deltaBatches, // 31: dsFuture
			sizes.segLen * sizes.deltaChannels, // 32: postConv
			sizes.segLen * sizes.deltaChannels, // 33: dPostConv
			sizes.segLen * 2 * sizes.deltaQkWidth, // 34: qkUnit
			sizes.segLen * 2 * sizes.deltaQkWidth, // 35: dQkUnit
			sizes.segLen * sizes.deltaValues, // 36: betaSig
			sizes.segLen * sizes.deltaValues, // 37: decayVal
			sizes.segLen * sizes.deltaValues, // 38: alphaRaw
			deltaBatches * (wyChunks + 1) * sizes.deltaMatLen + wyScratch.slots * wyScratch.floats, // 39: delta chunk states + WY scratch
			sizes.deltaMatLen * deltaBatches, // 40: dState
			sizes.segLen * sizes.deltaInner, // 41: recurOut
			sizes.segLen * sizes.deltaInner, // 42: dRecurOut
			sizes.segLen * sizes.deltaInner, // 43: dqHead
			sizes.segLen * sizes.deltaInner, // 44: dkHead
			sizes.segLen * sizes.deltaInner, // 45: dvRec
			sizes.segLen * sizes.deltaValues, // 46: dBeta
			sizes.segLen * sizes.deltaValues, // 47: dDecay
			sizes.segLen * sizes.deltaValues, // 48: dBetaRaw
			sizes.segLen * sizes.deltaValues, // 49: dAlphaRaw
			sizes.segLen * sizes.deltaInner, // 50: ssmNormed
			sizes.segLen * sizes.deltaInner, // 51: dSsmNormed
			sizes.segLen * sizes.deltaInner, // 52: zGate
			sizes.segLen * sizes.deltaInner, // 53: dZGate
			sizes.readoutBatch * sizes.readoutStrip, // 54: logits
			sizes.segLen * sizes.maxRank * sizes.active, // 55: loraHidden
			sizes.segLen * sizes.maxRank * sizes.active, // 56: loraHiddenBwd
			sizes.segLen * Math.max(sizes.dimension, sizes.projStride, sizes.prodWidth), // 57: loraTmp
			sizes.segLen, // 58: tokenSlot
			sizes.segLen * sizes.queries, // 59: statsD
			...(sizes.experts === 0
				? []
				: [
						sizes.segLen * sizes.active, // 60: routes
						sizes.segLen * sizes.active, // 61: routing weights
						sizes.segLen * sizes.active, // 62: item lists
						sizes.experts + 2 + Math.ceil(sizes.experts / 32), // 63: prefix counts, fault word, mask
						sizes.segLen * sizes.experts, // 64: router logits
						sizes.segLen * sizes.active * 2 * sizes.width, // 65: item gate and up rows
						sizes.segLen * sizes.active * sizes.width, // 66: item products
						sizes.segLen * sizes.active * sizes.dimension, // 67: item outputs
						sizes.segLen * sizes.active, // 68: routing weight gradients
						sizes.segLen * sizes.active * sizes.dimension, // 69: item output gradients
						sizes.segLen * sizes.active * sizes.width, // 70: item product gradients
						sizes.segLen * sizes.active * 2 * sizes.width, // 71: item gate and up gradients
						sizes.segLen * sizes.experts, // 72: router logit gradients
					]),
		]
		const offsets: number[] = []
		for (let i = 0; i < allocs.length; i += 1) {
			const prevEnd =
				i === 0 ? 0 : (offsets[i - 1] ?? 0) + alignOffset(Math.max(4, allocs[i - 1] ?? 0), 4)
			offsets.push(prevEnd)
		}
		const totalFloats =
			allocs.length === 0
				? 0
				: (offsets[allocs.length - 1] ?? 0) +
					alignOffset(Math.max(4, allocs[allocs.length - 1] ?? 0), 4)
		return {
			floats: totalFloats,
			sequence: sizes.totalLen,
			segment: sizes.segLen,
			tokens: offsets[58] ?? 0,
			readout: {
				strip: sizes.readoutStrip,
				batch: sizes.readoutBatch,
				logits: offsets[54] ?? 0,
			},
			layer: {
				keys: 0,
				values: kvStride,
				gradients: {
					keys: 0,
					values: kvStride,
				},
			},
			residual: {
				input: offsets[0] ?? 0,
				normed: offsets[1] ?? 0,
				middle: offsets[2] ?? 0,
				scales: offsets[7] ?? 0,
				projected: offsets[8] ?? 0,
				gated: offsets[10] ?? 0,
				product: offsets[12] ?? 0,
				gradients: {
					output: offsets[3] ?? 0,
					middle: offsets[4] ?? 0,
					normed: offsets[5] ?? 0,
					scratch: offsets[6] ?? 0,
					projected: offsets[9] ?? 0,
					gated: offsets[11] ?? 0,
					product: offsets[13] ?? 0,
				},
			},
			attention: {
				queries: {
					raw: offsets[14] ?? 0,
					rotated: offsets[15] ?? 0,
					gradients: {
						raw: offsets[17] ?? 0,
						rotated: offsets[16] ?? 0,
					},
				},
				keys: {
					raw: offsets[18] ?? 0,
					gradients: {
						raw: offsets[20] ?? 0,
						segment: offsets[19] ?? 0,
					},
				},
				values: {
					segment: offsets[21] ?? 0,
					gradient: offsets[22] ?? 0,
				},
				output: offsets[23] ?? 0,
				gradients: {
					output: offsets[24] ?? 0,
					gate: offsets[25] ?? 0,
				},
				maxima: offsets[26] ?? 0,
				denominators: offsets[27] ?? 0,
				deltas: offsets[59] ?? 0,
			},
			delta: {
				convolution: {
					window: offsets[28] ?? 0,
					sum: offsets[29] ?? 0,
					input: offsets[30] ?? 0,
					carry: offsets[31] ?? 0,
					output: offsets[32] ?? 0,
					gradient: offsets[33] ?? 0,
				},
				unit: {
					values: offsets[34] ?? 0,
					gradient: offsets[35] ?? 0,
				},
				gates: {
					beta: offsets[36] ?? 0,
					decay: offsets[37] ?? 0,
					alpha: offsets[38] ?? 0,
					output: offsets[52] ?? 0,
					gradients: {
						beta: offsets[46] ?? 0,
						decay: offsets[47] ?? 0,
						raw: offsets[48] ?? 0,
						alpha: offsets[49] ?? 0,
						output: offsets[53] ?? 0,
					},
				},
				recurrence: {
					trajectory: offsets[39] ?? 0,
					state: offsets[40] ?? 0,
					output: offsets[41] ?? 0,
					gradients: {
						output: offsets[42] ?? 0,
						queries: offsets[43] ?? 0,
						keys: offsets[44] ?? 0,
						values: offsets[45] ?? 0,
					},
				},
				normed: {
					output: offsets[50] ?? 0,
					gradient: offsets[51] ?? 0,
				},
			},
			adapter: {
				forward: offsets[55] ?? 0,
				backward: offsets[56] ?? 0,
				scratch: offsets[57] ?? 0,
			},
			...(sizes.experts === 0
				? {}
				: {
						experts: {
							routes: offsets[60] ?? 0,
							weights: offsets[61] ?? 0,
							lists: offsets[62] ?? 0,
							counts: offsets[63] ?? 0,
							scores: offsets[64] ?? 0,
							gated: offsets[65] ?? 0,
							product: offsets[66] ?? 0,
							output: offsets[67] ?? 0,
							gradients: {
								weights: offsets[68] ?? 0,
								output: offsets[69] ?? 0,
								product: offsets[70] ?? 0,
								gated: offsets[71] ?? 0,
								scores: offsets[72] ?? 0,
							},
						},
					}),
		}
	}

	// Returns active or inactive section GPU buffer index + element offset for `(layer, target)`.
	#resolveSectionSource(
		layer: number | undefined,
		target: SectionTarget,
	):
		| {
				readonly buffer: number
				readonly offset: number
				readonly active: GraphicsTrainSlot | undefined
		  }
		| undefined {
		const key = `${layer ?? 'top'}:${target}`
		const active = this.#sections.get(key)
		if (active !== undefined) {
			return { buffer: 2, offset: active.offset, active }
		}
		const overlay = this.#overlayMeta.get(key)
		if (overlay !== undefined) {
			return { buffer: 7, offset: overlay.offset, active: undefined }
		}
		return undefined
	}

	// Resolves a byte offset in frozen kernel memory to `[localByteOffset, bufferIndex]` in `#weightBuffers`.
	#resolveBaseBank(offset: number): readonly [offset: number, buffer: number] {
		const [localOffset, forwardIndex] = resolvePassBank(this.#banks, offset)
		return [localOffset, forwardIndex <= 1 ? 1 : 10 + forwardIndex]
	}

	// Resolves a frozen base weight matrix to its bank-relative layout and abstract buffer index.
	#resolveBaseMatrix(run: MatrixLayout): readonly [run: MatrixLayout, buffer: number] {
		const [localOffset, buffer] = this.#resolveBaseBank(run.offset)
		return [{ ...run, offset: localOffset }, buffer]
	}

	// Builds an alignment-bounded storage binding and relative word offset for `words` at frozen `offset`.
	#bindBaseWords(
		offset: number,
		words: number,
	): readonly [binding: PassBinding, wordOffset: number] {
		const [localOffset, buffer] = this.#resolveBaseBank(offset)
		const [binding, relByteOffset] = buildPassBinding(
			buffer,
			localOffset,
			localOffset + words * 4,
			this.#limits,
		)
		return [binding, relByteOffset / 4]
	}

	// Binds a section word slice when present, or the matching frozen base bank slice otherwise.
	#resolveWordSource(
		section: { readonly buffer: number; readonly offset: number } | undefined,
		baseOffset: number,
		words: number,
	): readonly [binding: PassBinding, wordOffset: number] {
		if (section === undefined) return this.#bindBaseWords(baseOffset, words)
		const [binding, relByteOffset] = buildPassBinding(
			section.buffer,
			section.offset * 4,
			(section.offset + words) * 4,
			this.#limits,
		)
		return [binding, relByteOffset / 4]
	}

	// Returns the GPUBuffer for an abstract buffer index (`-4..-1`, `0..11`, plus extra weight banks `12+`).
	#resolveBuffer(index: number): GPUBuffer {
		if (index === -4 && this.#layerGradBuf !== undefined) return this.#layerGradBuf
		if (index === -3 && this.#layerBuf !== undefined) return this.#layerBuf
		if (index === -2 && this.#compBuf !== undefined) return this.#compBuf
		if (index === -1) {
			const finalBank = this.#blockEntryBanks.at(-1)
			if (finalBank !== undefined) return finalBank
		}
		if (index === 0 && this.#workBuf !== undefined) return this.#workBuf
		if (index === 1 && this.#weightBuffers[0] !== undefined) return this.#weightBuffers[0]
		if (index === 2) return this.#paramBuf
		if (index === 3) return this.#gradBuf
		if (index === 4) return this.#firstBuf
		if (index === 5) return this.#secondBuf
		if (index === 6) return this.#scalarBuf
		if (index === 7) return this.#overlayBuf
		if (index === 8) return this.#tokensBuf
		if (index === 9 && this.#dResidualBuf !== undefined) return this.#dResidualBuf
		if (index === 10 && this.#readoutCacheBuffer !== undefined) return this.#readoutCacheBuffer
		if (index === 11 && this.#outerSplitBuf !== undefined) return this.#outerSplitBuf
		if (index >= 12) {
			const extra = this.#weightBuffers[index - 11]
			if (extra !== undefined) return extra
		}
		throw new InferError(`Unknown GPU backward buffer index ${index}.`, {
			code: 'DEVICE',
		})
	}

	// Returns the state PassBinding covering #workBuf.
	#stateBinding(): PassBinding {
		const buf = this.#resolveBuffer(0)
		return { buffer: 0, offset: 0, size: buf.size }
	}

	// Returns the PassBinding covering the dedicated active-layer key/value buffer.
	#layerBinding(): PassBinding {
		const buf = this.#resolveBuffer(-3)
		return { buffer: -3, offset: 0, size: buf.size }
	}

	// Returns the PassBinding covering the dedicated active-layer key/value gradient buffer.
	#layerGradBinding(): PassBinding {
		const buf = this.#resolveBuffer(-4)
		return { buffer: -4, offset: 0, size: buf.size }
	}

	// Returns a valid head slice of #gradBuf for passes whose gradient binding is dead-guarded.
	#gradHeadBinding(): PassBinding {
		return { buffer: 3, offset: 0, size: Math.min(this.#gradBuf.size, 16) }
	}

	// Builds an alignment-bounded storage binding and relative float offset inside #gradBuf.
	#bindGradSlice(
		startElem: number,
		countElem: number,
	): readonly [binding: PassBinding, floatOffset: number] {
		const [binding, relByteOff] = buildPassBinding(
			3,
			startElem * 4,
			(startElem + Math.max(1, countElem)) * 4,
			this.#limits,
		)
		return [binding, relByteOff / 4]
	}

	// Picks the `@orkestrel/wgsl` program a core pass runs from `FORWARD_FAMILIES` or
	// `FORWARD_PROGRAMS`, narrowing each selection on its program. An `F32` family program never
	// enables `f16`, so trainable `F32` slabs keep full precision while quantized base weights take the
	// session's `f16` variant.
	#selectCoreProgram(dispatch: PassDispatch): WGSLProgram {
		const selection = resolvePassProgram(dispatch)
		switch (selection.program) {
			case 'multiply':
				return FORWARD_FAMILIES.multiply[selection.format][selection.entry]
			case 'transpose':
				return FORWARD_FAMILIES.transpose[selection.format][selection.entry]
			case 'embed':
				return FORWARD_FAMILIES.embed[selection.format][selection.entry]
			case 'expert':
				return FORWARD_FAMILIES.expert[selection.format][selection.entry]
			case 'expertGate':
				return FORWARD_FAMILIES.expertGate[selection.format][selection.entry]
			case 'multiplyBitset':
				return FORWARD_FAMILIES.multiplyBitset[selection.format][selection.entry]
			case 'copy':
				return FORWARD_PROGRAMS.copy[selection.entry]
			case 'attend':
				return FORWARD_PROGRAMS.attend[selection.entry]
			case 'convolve':
				return FORWARD_PROGRAMS.convolve[selection.entry]
			case 'recur':
				return FORWARD_PROGRAMS.recur[selection.entry]
			case 'rotate':
				return FORWARD_PROGRAMS.rotate[selection.entry]
			case 'ropeCache':
				return FORWARD_PROGRAMS.ropeCache[selection.entry]
			case 'lora':
				return FORWARD_PROGRAMS.lora[selection.entry]
			case 'select':
				return FORWARD_PROGRAMS.select[selection.entry]
			case 'adamw':
				return FORWARD_PROGRAMS.adamw[selection.entry]
			case 'route':
				return FORWARD_PROGRAMS.route[selection.entry]
			case 'multiplyLora':
				return FORWARD_PROGRAMS.multiplyLora[selection.entry]
			default:
				return FORWARD_PROGRAMS[selection.program].main
		}
	}

	// Maps each slot of a program, in declaration order, to the range of the device buffer its
	// binding indexes.
	#bindSlots(
		program: WGSLProgram,
		bindings: readonly PassBinding[],
	): Readonly<Record<string, GPUBufferBinding>> {
		const names = Object.keys(program.slots)
		if (names.length !== bindings.length) {
			throw new InferError(
				`A backward pass binds ${bindings.length} ranges; the program ${program.name} declares ${names.length} slots.`,
				{
					code: 'ARGUMENT',
					context: {
						program: program.name,
						bindings: bindings.length,
						slots: names.length,
					},
				},
			)
		}
		return Object.fromEntries(
			names.map((name, index): readonly [string, GPUBufferBinding] => {
				const binding = bindings[index]
				if (binding === undefined) {
					throw new InferError(
						`The program ${program.name} binds its slot ${name} to no backward buffer.`,
						{
							code: 'ARGUMENT',
							context: { program: program.name, slot: name },
						},
					)
				}
				return [
					name,
					{
						buffer: this.#resolveBuffer(binding.buffer),
						offset: binding.offset,
						size: binding.size,
					},
				]
			}),
		)
	}

	// Assigns a stable monotonic integer identifier to each live GPUBuffer instance for bind caching.
	#bufferKeyId(buffer: GPUBuffer): number {
		const existing = this.#bufferIds.get(buffer)
		if (existing !== undefined) return existing
		this.#nextBufferId += 1
		this.#bufferIds.set(buffer, this.#nextBufferId)
		return this.#nextBufferId
	}

	// Builds the cache key for one statement binding without intermediate string arrays for 1–2 slots.
	#resolveBindingKey(programName: string, bindings: readonly PassBinding[]): string {
		if (bindings.length === 1) {
			const b0 = bindings[0]
			if (b0 !== undefined) {
				const buf0 = this.#resolveBuffer(b0.buffer)
				return `${programName}|${this.#bufferKeyId(buf0)}:${b0.offset}:${b0.size}`
			}
		}
		if (bindings.length === 2) {
			const b0 = bindings[0]
			const b1 = bindings[1]
			if (b0 !== undefined && b1 !== undefined) {
				const id0 = this.#bufferKeyId(this.#resolveBuffer(b0.buffer))
				const id1 = this.#bufferKeyId(this.#resolveBuffer(b1.buffer))
				return `${programName}|${id0}:${b0.offset}:${b0.size}|${id1}:${b1.offset}:${b1.size}`
			}
		}
		const parts: string[] = [programName]
		for (let i = 0; i < bindings.length; i += 1) {
			const binding = bindings[i]
			if (binding === undefined) return ''
			const id = this.#bufferKeyId(this.#resolveBuffer(binding.buffer))
			parts.push(`${id}:${binding.offset}:${binding.size}`)
		}
		return parts.join('|')
	}

	// Returns a cached WGSLBinding for `statement` and `bindings`, creating and storing on first miss.
	#resolveCachedBinding(
		statement: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>,
		bindings: readonly PassBinding[],
	): WGSLBinding<WGSLSlotMap, WGSLFieldMap, WGSLOverrideMap> {
		const key = this.#resolveBindingKey(statement.program.name, bindings)
		const cached = key.length > 0 ? this.#bindingCache.get(key) : undefined
		if (cached !== undefined) return cached
		const created = statement.bind(this.#bindSlots(statement.program, bindings))
		if (key.length > 0) this.#bindingCache.set(key, created)
		return created
	}

	// Allocates and caches a reusable mutable uniform value record keyed by program name.
	#createUniformEntry(
		programName: string,
		struct: WGSLStruct,
	): {
		readonly members: WGSLStruct['members']
		readonly record: Record<string, number>
	} {
		const record: Record<string, number> = {}
		const members = struct.members
		for (let i = 0; i < members.length; i += 1) {
			const member = members[i]
			if (member !== undefined) record[member.name] = 0
		}
		const entry = { members, record }
		this.#uniformCache.set(programName, entry)
		return entry
	}

	// Populates the cached uniform record for `program` in place (WGSLBatch copies synchronously on encode).
	#populateUniform(
		program: WGSLProgram,
		parameters: readonly number[],
	): Readonly<Record<string, number>> {
		const entry =
			this.#uniformCache.get(program.name) ??
			this.#createUniformEntry(program.name, program.uniform.struct)
		const { members, record } = entry
		for (let i = 0; i < members.length; i += 1) {
			const member = members[i]
			if (member !== undefined) record[member.name] = parameters[member.word] ?? 0
		}
		return record
	}

	// Records one dispatch of a program's prepared statement on a batch.
	#encodeProgram(
		batch: WGSLBatchInterface,
		program: WGSLProgram,
		bindings: readonly PassBinding[],
		parameters: readonly number[],
		groups: readonly [number, number, number],
	): void {
		const statement = this.#ready.get(program.name)
		if (statement === undefined) {
			throw new InferError(
				`The graphics backward program ${program.name} holds no prepared statement.`,
				{ code: 'ARGUMENT', context: { program: program.name } },
			)
		}
		this.#batchDispatches += 1
		batch.encode(
			this.#resolveCachedBinding(statement, bindings),
			this.#populateUniform(statement.program, parameters),
			groups,
		)
	}

	// Dispatches SwiGLU SiLU(gate) * up using `gateFast` (vec4 pure f32) when outside strict mode and 4-aligned.
	#dispatchGate(
		batch: WGSLBatchInterface,
		state: PassBinding,
		source: number,
		destination: number,
		width: number,
		count: number,
	): void {
		if (!this.#context.strict && width >= 4 && width % 4 === 0) {
			this.#dispatchBackwardPass(
				batch,
				'gateFast',
				'main',
				[state],
				[source, destination, width, count],
				computePassGroups(Math.ceil((count * (width / 4)) / PASS_WORKGROUP), this.#limits),
			)
			return
		}
		this.#dispatchCorePass(
			batch,
			buildGatePass(this.#limits, state, {
				source,
				destination,
				width,
				count,
			}),
		)
	}

	// Dispatches SwiGLU backward using `swigluBwd.fast` (vec4 pure f32) when outside strict mode and 4-aligned.
	#dispatchSwigluBackward(
		batch: WGSLBatchInterface,
		state: PassBinding,
		gated: number,
		dy: number,
		dGated: number,
		width: number,
		count: number,
	): void {
		const useFast = !this.#context.strict && width >= 4 && width % 4 === 0
		this.#dispatchBackwardPass(
			batch,
			'swigluBwd',
			useFast ? 'fast' : 'main',
			[state],
			[gated, dy, dGated, width, count],
			computePassGroups(
				Math.ceil((count * (useFast ? width / 4 : width)) / PASS_WORKGROUP),
				this.#limits,
			),
		)
	}

	// Dispatches batched RoPE using `rotateBatch` when `batchCount > 1`, or `buildRotatePass` for single-item spans.
	#dispatchRotate(
		batch: WGSLBatchInterface,
		state: PassBinding,
		options: {
			readonly base: number
			readonly stride: number
			readonly heads: number
			readonly pitch: number
			readonly pairs: number
			readonly interleaved: boolean
			readonly past: number
			readonly count: number
			readonly mode?: 'forward' | 'inverse'
			readonly batchCount?: number
			readonly batchStride?: number
		},
	): void {
		const batchCount = options.batchCount ?? 1
		const batchStride = options.batchStride ?? 0
		if (batchCount > 1 && options.pairs > 0 && options.count > 0) {
			const buffer = this.#rotaryBuffer
			const bank = this.#rotaryBuffer
			const limit = this.#context.limit
			const start = this.#rotaryOffset - (this.#rotaryOffset % this.#limits.alignment)
			const full =
				limit !== undefined &&
				buffer === bank &&
				alignOffset(this.#rotaryOffset + 8 * options.pairs * limit - start, 4) <=
					this.#limits.binding
			const tableEnd = full
				? this.#rotaryOffset + 8 * options.pairs * limit
				: this.#rotaryOffset + 8 * options.pairs * (options.past + options.count)
			const [binding, offset] = buildPassBinding(buffer, this.#rotaryOffset, tableEnd, this.#limits)
			this.#dispatchBackwardPass(
				batch,
				'rotateBatch',
				options.mode === 'inverse' ? 'inverse' : 'main',
				[state, binding],
				[
					options.base,
					options.stride,
					options.heads,
					options.pitch,
					options.pairs,
					options.interleaved ? 1 : 0,
					options.past,
					options.count,
					offset / 4,
					batchCount,
					batchStride,
				],
				computePassGroups(
					Math.ceil((batchCount * options.count * options.heads * options.pairs) / PASS_WORKGROUP),
					this.#limits,
				),
			)
			return
		}
		for (let b = 0; b < batchCount; b += 1) {
			this.#dispatchCorePass(
				batch,
				buildRotatePass(this.#limits, state, this.#rotaryOffset, {
					base: options.base + b * batchStride,
					stride: options.stride,
					heads: options.heads,
					pitch: options.pitch,
					pairs: options.pairs,
					interleaved: options.interleaved,
					past: options.past,
					count: options.count,
					mode: options.mode ?? 'forward',
					buffer: this.#rotaryBuffer,
					bank: this.#rotaryBuffer,
					limit: this.#context.limit,
				}),
			)
		}
	}

	// Dispatches one core PassDispatch onto the batch.
	#dispatchCorePass(batch: WGSLBatchInterface, dispatch: PassDispatch): void {
		const skinny = resolveSkinnyPass(dispatch, this.#limits.groups, this.#context.strict)
		if (skinny !== undefined) {
			this.#dispatchBackwardPass(
				batch,
				skinny.program,
				'main',
				dispatch.bindings,
				dispatch.parameters,
				skinny.groups,
			)
			return
		}
		if (!this.#context.strict && dispatch.format === 'F32') {
			if (dispatch.program === 'multiply' && (dispatch.parameters[8] ?? 0) === 0) {
				const rows = dispatch.parameters[2] ?? 0
				const count = dispatch.parameters[7] ?? 0
				const gx = Math.ceil(rows / 128)
				const gy = Math.ceil(count / PASS_TILE)
				if (
					rows >= 256 &&
					count >= 128 &&
					gx * gy >= 44 &&
					gx <= this.#limits.groups &&
					gy <= this.#limits.groups
				) {
					this.#dispatchBackwardPass(
						batch,
						'wideMultiply',
						'main',
						dispatch.bindings,
						dispatch.parameters,
						[gx, gy, 1],
					)
					return
				}
				const tallGx = Math.ceil(rows / PASS_TILE)
				const tallGy = Math.ceil(count / 128)
				if (
					rows >= PASS_TILE &&
					rows < 256 &&
					count >= 128 &&
					tallGx * tallGy >= 48 &&
					tallGx <= this.#limits.groups &&
					tallGy <= this.#limits.groups
				) {
					this.#dispatchBackwardPass(
						batch,
						'tallMultiply',
						'main',
						dispatch.bindings,
						dispatch.parameters,
						[tallGx, tallGy, 1],
					)
					return
				}
			}
			if (dispatch.program === 'transpose') {
				const columns = dispatch.parameters[3] ?? 0
				const count = dispatch.parameters[8] ?? 0
				const gx = Math.ceil(columns / PASS_TILE)
				const gy = Math.ceil(count / 128)
				if (
					columns >= PASS_TILE &&
					count >= 128 &&
					gx * gy >= 48 &&
					gx <= this.#limits.groups &&
					gy <= this.#limits.groups
				) {
					this.#dispatchBackwardPass(
						batch,
						'tallTranspose',
						'main',
						dispatch.bindings,
						dispatch.parameters,
						[gx, gy, 1],
					)
					return
				}
			}
		}
		if (!this.#context.strict && dispatch.format === 'Q8_0') {
			if (
				dispatch.program === 'multiply' &&
				(dispatch.parameters[8] ?? 0) === 0 &&
				dispatch.bindings.length === 3
			) {
				const rows = dispatch.parameters[2] ?? 0
				const columns = dispatch.parameters[3] ?? 0
				const count = dispatch.parameters[7] ?? 0
				const gx = Math.ceil(rows / 128)
				const gy = Math.ceil(count / PASS_TILE)
				if (
					((dispatch.parameters[0] ?? 0) & 3) === 0 &&
					((dispatch.parameters[1] ?? 0) & 1) === 0 &&
					columns % 32 === 0 &&
					rows >= 256 &&
					count >= 128 &&
					gx * gy >= 44 &&
					gx <= this.#limits.groups &&
					gy <= this.#limits.groups
				) {
					this.#dispatchBackwardPass(
						batch,
						'wideMultiplyQ8_0',
						'main',
						dispatch.bindings,
						dispatch.parameters,
						[gx, gy, 1],
					)
					return
				}
			}
			if (dispatch.program === 'transpose' && dispatch.bindings.length === 3) {
				const columns = dispatch.parameters[3] ?? 0
				const count = dispatch.parameters[8] ?? 0
				const gx = Math.ceil(columns / PASS_TILE)
				const gy = Math.ceil(count / 128)
				if (
					((dispatch.parameters[0] ?? 0) & 3) === 0 &&
					((dispatch.parameters[1] ?? 0) & 1) === 0 &&
					columns % 32 === 0 &&
					columns >= PASS_TILE &&
					count >= 128 &&
					gx * gy >= 48 &&
					gx <= this.#limits.groups &&
					gy <= this.#limits.groups
				) {
					this.#dispatchBackwardPass(
						batch,
						'tallTransposeQ8_0',
						'main',
						dispatch.bindings,
						dispatch.parameters,
						[gx, gy, 1],
					)
					return
				}
			}
		}
		if (dispatch.program === 'outer' && !this.#context.strict) {
			this.#dispatchOuter(batch, dispatch)
			return
		}
		this.#encodeProgram(
			batch,
			this.#selectCoreProgram(dispatch),
			dispatch.bindings,
			dispatch.parameters,
			dispatch.groups,
		)
	}

	// Dispatches an outer gradient GEMM, upgrading >= 64x64 shapes to 64x64x16 tiling and
	// splitting across K with `outer.reduce` when XY workgroups underfill the GPU.
	#dispatchOuter(batch: WGSLBatchInterface, dispatch: PassDispatch): void {
		const [state, target] = dispatch.bindings
		if (state === undefined || target === undefined) {
			this.#encodeProgram(
				batch,
				FORWARD_PROGRAMS.outer.main,
				dispatch.bindings,
				dispatch.parameters,
				dispatch.groups,
			)
			return
		}
		const rows = dispatch.parameters[5] ?? 0
		const columns = dispatch.parameters[6] ?? 0
		const count = dispatch.parameters[7] ?? 0
		const useTile128 = rows >= 256 && columns >= PASS_TILE
		const useWideOuter = !useTile128 && rows >= PASS_TILE && columns >= 512
		const useTile64 = rows >= PASS_TILE && columns >= PASS_TILE
		const rowTile = useTile128 ? 128 : useTile64 ? PASS_TILE : PASS_GEMM_TILE
		const colTile = useWideOuter ? 128 : useTile64 ? PASS_TILE : PASS_GEMM_TILE
		const gx = Math.ceil(rows / rowTile)
		const gy = Math.ceil(columns / colTile)
		const kChunk = useTile64 ? 16 : 32
		const totalChunks = Math.ceil(count / kChunk)
		const cells = rows * columns
		const xyGroups = gx * gy
		const splitCapFloats = Math.min(
			BACKWARD_LIMITS.outerSplitFloats,
			Math.floor(Math.min(this.#limits.buffer, this.#limits.binding) / 4),
		)
		const maxSplitByMem = cells > 0 ? Math.floor(splitCapFloats / cells) : 1
		const maxSplitByChunks = Math.max(1, Math.floor(totalChunks / 4))
		const desiredSplit = xyGroups > 0 ? Math.ceil(144 / xyGroups) : 1
		const splitK = Math.max(
			1,
			Math.min(desiredSplit, maxSplitByChunks, maxSplitByMem, 16, this.#limits.groups),
		)
		const program = useTile128
			? FORWARD_PROGRAMS.outer.tile128
			: useWideOuter
				? BACKWARD_PROGRAMS.wideOuter.main
				: useTile64
					? FORWARD_PROGRAMS.outer.tile
					: FORWARD_PROGRAMS.outer.main
		if (splitK <= 1) {
			this.#encodeProgram(batch, program, dispatch.bindings, dispatch.parameters, [gx, gy, 1])
			return
		}
		if (this.#outerSplitBuf === undefined) {
			this.#outerSplitBuf = this.#createStorageBuffer(splitCapFloats * 4, 'outerSplit')
			this.#bindingCache.clear()
		}
		const splitBinding: PassBinding = {
			buffer: 11,
			offset: 0,
			size: splitK * cells * 4,
		}
		this.#encodeProgram(batch, program, [state, splitBinding], dispatch.parameters, [
			gx,
			gy,
			splitK,
		])
		const reduceParams = [...dispatch.parameters]
		reduceParams[7] = splitK
		this.#encodeProgram(
			batch,
			FORWARD_PROGRAMS.outer.reduce,
			[splitBinding, target],
			reduceParams,
			computePassGroups(Math.ceil(cells / 256), this.#limits),
		)
	}

	// Dispatches one `BACKWARD_PROGRAMS` entry onto the batch.
	#dispatchBackwardPass<P extends BackwardPassProgram>(
		batch: WGSLBatchInterface,
		name: P,
		entry: BackwardEntryMap[P],
		bindings: readonly PassBinding[],
		parameters: readonly number[],
		groups: readonly [number, number, number],
	): void {
		this.#encodeProgram(batch, BACKWARD_PROGRAMS[name][entry], bindings, parameters, groups)
	}

	// Copies a float slice from the banked entry buffer for `layer` into #workBuf.
	#copyEntryToWork(
		batch: WGSLBatchInterface,
		layer: number,
		t0: number,
		count: number,
		dstFloatOff: number,
	): void {
		const { dimension } = this.#context.architecture
		const bankIdx = Math.floor(layer / this.#blockEntryLayersPerBank)
		const localLayer = layer % this.#blockEntryLayersPerBank
		const bank = this.#blockEntryBanks[bankIdx]
		const srcByte = localLayer * this.#blockEntryLayerStrideBytes + t0 * dimension * 4
		const dstByte = dstFloatOff * 4
		const bytes = count * dimension * 4
		if (bank !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: bank, offset: srcByte },
				{ buffer: this.#workBuf, offset: dstByte },
				bytes,
			)
		}
	}

	// Copies a float slice from #workBuf into the banked entry buffer for `layer`.
	#copyWorkToEntry(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		layer: number,
		t0: number,
		count: number,
	): void {
		const { dimension } = this.#context.architecture
		const bankIdx = Math.floor(layer / this.#blockEntryLayersPerBank)
		const localLayer = layer % this.#blockEntryLayersPerBank
		const bank = this.#blockEntryBanks[bankIdx]
		const srcByte = srcFloatOff * 4
		const dstByte = localLayer * this.#blockEntryLayerStrideBytes + t0 * dimension * 4
		const bytes = count * dimension * 4
		if (bank !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: this.#workBuf, offset: srcByte },
				{ buffer: bank, offset: dstByte },
				bytes,
			)
		}
	}

	// Copies a float slice from #dResidualBuf into #workBuf.
	#copyDResToWork(batch: WGSLBatchInterface, t0: number, count: number, dstFloatOff: number): void {
		const { dimension } = this.#context.architecture
		const bytes = count * dimension * 4
		if (this.#dResidualBuf !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: this.#dResidualBuf, offset: t0 * dimension * 4 },
				{ buffer: this.#workBuf, offset: dstFloatOff * 4 },
				bytes,
			)
		}
	}

	// Copies a float slice from #workBuf into #dResidualBuf.
	#copyWorkToDRes(batch: WGSLBatchInterface, srcFloatOff: number, t0: number, count: number): void {
		const { dimension } = this.#context.architecture
		const bytes = count * dimension * 4
		if (this.#dResidualBuf !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: this.#workBuf, offset: srcFloatOff * 4 },
				{ buffer: this.#dResidualBuf, offset: t0 * dimension * 4 },
				bytes,
			)
		}
	}

	// Copies a float range from #workBuf into #deltaBoundsBuf.
	#copyWorkToBounds(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		dstFloatOff: number,
		floats: number,
	): void {
		if (this.#deltaBoundsBuf !== undefined && this.#workBuf !== undefined && floats > 0) {
			batch.copy(
				{ buffer: this.#workBuf, offset: srcFloatOff * 4 },
				{ buffer: this.#deltaBoundsBuf, offset: dstFloatOff * 4 },
				floats * 4,
			)
		}
	}

	// Copies a float range from #deltaBoundsBuf into #workBuf.
	#copyBoundsToWork(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		dstFloatOff: number,
		floats: number,
	): void {
		if (this.#deltaBoundsBuf !== undefined && this.#workBuf !== undefined && floats > 0) {
			batch.copy(
				{ buffer: this.#deltaBoundsBuf, offset: srcFloatOff * 4 },
				{ buffer: this.#workBuf, offset: dstFloatOff * 4 },
				floats * 4,
			)
		}
	}

	// Zeroes a float range in #workBuf.
	#zeroWorkRange(batch: WGSLBatchInterface, offsetFloats: number, lengthFloats: number): void {
		if (lengthFloats <= 0 || this.#workBuf === undefined) return
		batch.clear(this.#workBuf, offsetFloats * 4, lengthFloats * 4)
	}

	// Copies a float slice from #workBuf into #cacheBuf.
	#copyWorkToCache(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		dstFloatOff: number,
		floats: number,
	): void {
		if (this.#cacheBuf === undefined || this.#workBuf === undefined || floats <= 0) return
		batch.copy(
			{ buffer: this.#workBuf, offset: srcFloatOff * 4 },
			{ buffer: this.#cacheBuf, offset: dstFloatOff * 4 },
			floats * 4,
		)
	}

	// Copies a float slice from #cacheBuf into #workBuf.
	#copyCacheToWork(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		dstFloatOff: number,
		floats: number,
	): void {
		if (this.#cacheBuf === undefined || this.#workBuf === undefined || floats <= 0) return
		batch.copy(
			{ buffer: this.#cacheBuf, offset: srcFloatOff * 4 },
			{ buffer: this.#workBuf, offset: dstFloatOff * 4 },
			floats * 4,
		)
	}

	// Copies a packed batch of segment rows from #blockEntryBuf into segment-packed #workBuf.
	#copyEntryBatchToWork(
		batch: WGSLBatchInterface,
		layer: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
		dstFloatOff: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyEntryToWork(batch, layer, t0, batchCount * segLen, dstFloatOff)
			return
		}
		const { dimension } = this.#context.architecture
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyEntryToWork(
				batch,
				layer,
				b * seqLen + t0,
				segLen,
				dstFloatOff + b * segLen * dimension,
			)
		}
	}

	// Copies segment-packed rows from #workBuf into #blockEntryBuf across all batch items.
	#copyWorkToEntryBatch(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		layer: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyWorkToEntry(batch, srcFloatOff, layer, t0, batchCount * segLen)
			return
		}
		const { dimension } = this.#context.architecture
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyWorkToEntry(
				batch,
				srcFloatOff + b * segLen * dimension,
				layer,
				b * seqLen + t0,
				segLen,
			)
		}
	}

	// Copies a packed batch of residual gradients from #dResidualBuf into segment-packed #workBuf.
	#copyDResBatchToWork(
		batch: WGSLBatchInterface,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
		dstFloatOff: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyDResToWork(batch, t0, batchCount * segLen, dstFloatOff)
			return
		}
		const { dimension } = this.#context.architecture
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyDResToWork(batch, b * seqLen + t0, segLen, dstFloatOff + b * segLen * dimension)
		}
	}

	// Copies segment-packed residual gradients from #workBuf into #dResidualBuf across batch items.
	#copyWorkToDResBatch(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyWorkToDRes(batch, srcFloatOff, t0, batchCount * segLen)
			return
		}
		const { dimension } = this.#context.architecture
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyWorkToDRes(batch, srcFloatOff + b * segLen * dimension, b * seqLen + t0, segLen)
		}
	}

	// Copies segment-packed #workBuf rows into example-major #cacheBuf slots across batch items.
	#copyWorkToCacheBatch(
		batch: WGSLBatchInterface,
		srcBase: number,
		cacheBase: number,
		width: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyWorkToCache(batch, srcBase, cacheBase + t0 * width, batchCount * segLen * width)
			return
		}
		const segFloats = segLen * width
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyWorkToCache(
				batch,
				srcBase + b * segFloats,
				cacheBase + (b * seqLen + t0) * width,
				segFloats,
			)
		}
	}

	// Copies example-major #cacheBuf slices into segment-packed #workBuf rows across batch items.
	#copyCacheBatchToWork(
		batch: WGSLBatchInterface,
		cacheBase: number,
		dstBase: number,
		width: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (batchCount === 1 || segLen === seqLen) {
			this.#copyCacheToWork(batch, cacheBase + t0 * width, dstBase, batchCount * segLen * width)
			return
		}
		const segFloats = segLen * width
		for (let b = 0; b < batchCount; b += 1) {
			this.#copyCacheToWork(
				batch,
				cacheBase + (b * seqLen + t0) * width,
				dstBase + b * segFloats,
				segFloats,
			)
		}
	}

	// Copies a float slice from #cacheBuf into #layerBuf.
	#copyCacheToLayer(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		dstFloatOff: number,
		floats: number,
	): void {
		if (this.#cacheBuf === undefined || this.#layerBuf === undefined || floats <= 0) return
		batch.copy(
			{ buffer: this.#cacheBuf, offset: srcFloatOff * 4 },
			{ buffer: this.#layerBuf, offset: dstFloatOff * 4 },
			floats * 4,
		)
	}

	// Copies segment-packed #workBuf rows into example-major #layerBuf slots across batch items.
	#copyWorkBatchToLayer(
		batch: WGSLBatchInterface,
		srcBase: number,
		layerBase: number,
		width: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (this.#workBuf === undefined || this.#layerBuf === undefined) return
		if (batchCount === 1 || segLen === seqLen) {
			const floats = batchCount * segLen * width
			if (floats <= 0) return
			batch.copy(
				{ buffer: this.#workBuf, offset: srcBase * 4 },
				{
					buffer: this.#layerBuf,
					offset: (layerBase + t0 * width) * 4,
				},
				floats * 4,
			)
			return
		}
		const segFloats = segLen * width
		if (segFloats <= 0) return
		for (let b = 0; b < batchCount; b += 1) {
			batch.copy(
				{
					buffer: this.#workBuf,
					offset: (srcBase + b * segFloats) * 4,
				},
				{
					buffer: this.#layerBuf,
					offset: (layerBase + (b * seqLen + t0) * width) * 4,
				},
				segFloats * 4,
			)
		}
	}

	// Copies example-major #layerGradBuf slices into segment-packed #workBuf rows across batch items.
	#copyLayerGradBatchToWork(
		batch: WGSLBatchInterface,
		layerGradBase: number,
		dstBase: number,
		width: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (this.#layerGradBuf === undefined || this.#workBuf === undefined) return
		if (batchCount === 1 || segLen === seqLen) {
			const floats = batchCount * segLen * width
			if (floats <= 0) return
			batch.copy(
				{
					buffer: this.#layerGradBuf,
					offset: (layerGradBase + t0 * width) * 4,
				},
				{ buffer: this.#workBuf, offset: dstBase * 4 },
				floats * 4,
			)
			return
		}
		const segFloats = segLen * width
		if (segFloats <= 0) return
		for (let b = 0; b < batchCount; b += 1) {
			batch.copy(
				{
					buffer: this.#layerGradBuf,
					offset: (layerGradBase + (b * seqLen + t0) * width) * 4,
				},
				{
					buffer: this.#workBuf,
					offset: (dstBase + b * segFloats) * 4,
				},
				segFloats * 4,
			)
		}
	}

	// Copies example-major #layerBuf slices into example-major #cacheBuf slots across batch items.
	#copyLayerToCacheBatch(
		batch: WGSLBatchInterface,
		layerBase: number,
		cacheBase: number,
		width: number,
		t0: number,
		segLen: number,
		batchCount: number,
		seqLen: number,
	): void {
		if (this.#layerBuf === undefined || this.#cacheBuf === undefined) return
		if (batchCount === 1 || segLen === seqLen) {
			const floats = batchCount * segLen * width
			if (floats <= 0) return
			batch.copy(
				{
					buffer: this.#layerBuf,
					offset: (layerBase + t0 * width) * 4,
				},
				{
					buffer: this.#cacheBuf,
					offset: (cacheBase + t0 * width) * 4,
				},
				floats * 4,
			)
			return
		}
		const segFloats = segLen * width
		if (segFloats <= 0) return
		for (let b = 0; b < batchCount; b += 1) {
			const off = (b * seqLen + t0) * width
			batch.copy(
				{ buffer: this.#layerBuf, offset: (layerBase + off) * 4 },
				{ buffer: this.#cacheBuf, offset: (cacheBase + off) * 4 },
				segFloats * 4,
			)
		}
	}

	// Dispatches scaleCopy (`dst (+)= scale * src`) inside #workBuf.
	#scaleCopy(
		batch: WGSLBatchInterface,
		options: {
			readonly source: number
			readonly sourceStride: number
			readonly destination: number
			readonly destinationStride: number
			readonly count: number
			readonly width: number
			readonly scale: number
			readonly accumulate: boolean
		},
	): void {
		const total = options.count * options.width
		if (total === 0) return
		this.#dispatchBackwardPass(
			batch,
			'scaleCopy',
			'main',
			[this.#stateBinding()],
			[
				options.source,
				options.sourceStride,
				options.destination,
				options.destinationStride,
				options.count,
				options.width,
				readFloatBits(options.scale),
				options.accumulate ? 1 : 0,
			],
			computePassGroups(Math.ceil(total / PASS_WORKGROUP), this.#limits),
		)
	}

	// Multiplies `count` rows of `width` in #workBuf in place by `scale`; a scale of 1 dispatches nothing.
	#scaleRows(
		batch: WGSLBatchInterface,
		offset: number,
		count: number,
		width: number,
		scale: number,
	): void {
		if (scale === 1) return
		this.#scaleCopy(batch, {
			source: offset,
			sourceStride: width,
			destination: offset,
			destinationStride: width,
			count,
			width,
			scale,
			accumulate: false,
		})
	}

	// Returns the offset of a residual branch's output gradient: `dy` itself, or `dy` times the
	// residual multiplier written into the segment's scratch gradient rows.
	#branchGradient(
		batch: WGSLBatchInterface,
		offset: number,
		count: number,
		wl: GraphicsWorkLayout,
	): number {
		const { dimension } = this.#context.architecture
		const { residual } = resolveArchitectureScales(this.#context.architecture)
		if (residual === 1) return offset
		this.#scaleCopy(batch, {
			source: offset,
			sourceStride: dimension,
			destination: wl.residual.gradients.scratch,
			destinationStride: dimension,
			count,
			width: dimension,
			scale: residual,
			accumulate: false,
		})
		return wl.residual.gradients.scratch
	}

	// Runs RMSNorm forward on GPU honoring section overrides.
	#normalizeForward(
		batch: WGSLBatchInterface,
		options: {
			readonly layer: number | undefined
			readonly target: SectionTarget
			readonly baseByteOffset: number
			readonly source: number
			readonly sourceStride: number
			readonly sourcePitch: number
			readonly destination: number
			readonly destinationStride: number
			readonly destinationPitch: number
			readonly count: number
			readonly heads: number
			readonly width: number
		},
	): void {
		const src = this.#resolveSectionSource(options.layer, options.target)
		const baseBank = src === undefined ? this.#resolveBaseBank(options.baseByteOffset) : undefined
		const gainByteOffset = baseBank === undefined ? (src?.offset ?? 0) * 4 : baseBank[0]
		const gainBuffer = baseBank === undefined ? src?.buffer : baseBank[1]
		const pass = buildNormalizePass(this.#limits, this.#stateBinding(), gainByteOffset, {
			width: options.width,
			epsilon: this.#context.architecture.epsilon,
			count: options.count,
			heads: options.heads,
			source: {
				offset: options.source,
				stride: options.sourceStride,
				pitch: options.sourcePitch,
			},
			destination: {
				offset: options.destination,
				stride: options.destinationStride,
				pitch: options.destinationPitch,
			},
			...(gainBuffer === undefined ? {} : { buffer: gainBuffer }),
		})
		this.#dispatchCorePass(batch, pass)
	}

	// Runs RMSNorm backward (`dx`, plus `dgain` if active in section mode) on GPU.
	#normalizeBackward(
		batch: WGSLBatchInterface,
		options: {
			readonly layer: number | undefined
			readonly target: SectionTarget
			readonly baseByteOffset: number
			readonly xOffset: number
			readonly dyOffset: number
			readonly dxOffset: number
			readonly scalesOffset: number
			readonly rows: number
			readonly width: number
			readonly accumulateDx: boolean
		},
	): void {
		const src = this.#resolveSectionSource(options.layer, options.target)
		const [gainBinding, gainWordOffset] = this.#resolveWordSource(
			src,
			options.baseByteOffset,
			options.width,
		)
		const [gradBinding, dgainOffset] =
			src?.active !== undefined
				? this.#bindGradSlice(src.active.offset, options.width)
				: [this.#gradHeadBinding(), 0]
		const bindings: readonly PassBinding[] = [this.#stateBinding(), gainBinding, gradBinding]
		const params = [
			options.xOffset,
			options.dyOffset,
			options.dxOffset,
			gainWordOffset,
			dgainOffset,
			options.scalesOffset,
			options.rows,
			options.width,
			readFloatBits(this.#context.architecture.epsilon),
			options.accumulateDx ? 1 : 0,
		]
		this.#dispatchBackwardPass(
			batch,
			'normBwd',
			'dx',
			bindings,
			params,
			computePassGroups(options.rows, this.#limits),
		)
		if (src?.active !== undefined) {
			const wl = this.#workLayout
			const xGroups = Math.ceil(options.width / PASS_WORKGROUP)
			const scratchFloats = wl === undefined ? 0 : wl.segment * this.#context.architecture.dimension
			const maxChunks =
				scratchFloats >= options.width
					? Math.min(128, Math.floor(scratchFloats / Math.max(1, options.width)))
					: 0
			if (
				!this.#context.strict &&
				options.rows >= 32 &&
				xGroups <= this.#limits.groups &&
				maxChunks >= 2 &&
				wl !== undefined
			) {
				const chunks = Math.min(maxChunks, this.#limits.groups, Math.ceil(options.rows / 16))
				const partParams = [
					options.xOffset,
					options.dyOffset,
					wl.residual.gradients.scratch,
					gainWordOffset,
					dgainOffset,
					options.scalesOffset,
					options.rows,
					options.width,
					1,
					chunks,
				]
				const reduceParams = [
					options.xOffset,
					options.dyOffset,
					wl.residual.gradients.scratch,
					gainWordOffset,
					dgainOffset,
					options.scalesOffset,
					options.rows,
					options.width,
					2,
					chunks,
				]
				this.#dispatchBackwardPass(batch, 'normBwd', 'dgain', bindings, partParams, [
					xGroups,
					chunks,
					1,
				])
				this.#dispatchBackwardPass(
					batch,
					'normBwd',
					'dgain',
					bindings,
					reduceParams,
					computePassGroups(xGroups, this.#limits),
				)
			} else {
				const dgainParams = [
					options.xOffset,
					options.dyOffset,
					options.dxOffset,
					gainWordOffset,
					dgainOffset,
					options.scalesOffset,
					options.rows,
					options.width,
					0,
					1,
				]
				this.#dispatchBackwardPass(
					batch,
					'normBwd',
					'dgain',
					bindings,
					dgainParams,
					computePassGroups(xGroups, this.#limits),
				)
			}
		}
	}

	// Runs fused or single linear forward (base + section overrides + LoRA adapters) on GPU.
	#linearGroupForward(
		batch: WGSLBatchInterface,
		options: {
			readonly runs: readonly MatrixLayout[]
			readonly columns: number
			readonly count: number
			readonly inputOffset: number
			readonly outputOffset: number
			readonly outputStride: number
			readonly layer: number
			readonly slices: readonly GraphicsLinearSlice[]
			readonly wl: GraphicsWorkLayout
		},
	): void {
		const { runs, columns, count, inputOffset, outputOffset, outputStride, layer, slices, wl } =
			options
		const state = this.#stateBinding()
		const needBase = slices.some(
			(slice) => this.#resolveSectionSource(layer, slice.target) === undefined,
		)
		const direct = !needBase || runs.length === slices.length
		if (needBase) {
			let runRowCursor = 0
			for (let r = 0; r < runs.length; r += 1) {
				const run = runs[r]
				if (run === undefined) continue
				const [bankRun, bankBuffer] = this.#resolveBaseMatrix(run)
				const destination = (direct ? slices[r]?.destination : undefined) ?? {
					offset: outputOffset + runRowCursor,
					stride: outputStride,
				}
				const passes = buildMultiplyPasses(this.#limits, state, bankRun, {
					columns,
					count,
					source: inputOffset,
					destination,
					buffer: bankBuffer,
				})
				for (const pass of passes) this.#dispatchCorePass(batch, pass)
				runRowCursor += run.rows
			}
		}
		const sectionSlices: SectionRun[] = []
		for (const slice of slices) {
			const destination = (direct ? slice.destination : undefined) ?? {
				offset: outputOffset + slice.offset,
				stride: outputStride,
			}
			const sec = this.#resolveSectionSource(layer, slice.target)
			if (sec !== undefined) {
				sectionSlices.push({
					buffer: sec.buffer,
					weightOffset: sec.offset,
					rows: slice.rows,
					activationOffset: destination.offset,
					activationStride: destination.stride,
					...(sec.active === undefined ? {} : { activeOffset: sec.active.offset }),
				})
			}
		}
		for (const run of buildSectionRuns(sectionSlices, columns, !this.#context.strict, 'forward')) {
			const passes = buildMultiplyPasses(
				this.#limits,
				state,
				{ offset: run.weightOffset * 4, format: 'F32', rows: run.rows },
				{
					columns,
					count,
					source: inputOffset,
					destination: {
						offset: run.activationOffset,
						stride: run.activationStride,
					},
					buffer: run.buffer,
				},
			)
			for (const pass of passes) this.#dispatchCorePass(batch, pass)
		}
		for (const slice of slices) {
			const destination = (direct ? slice.destination : undefined) ?? {
				offset: outputOffset + slice.offset,
				stride: outputStride,
			}
			const pair = this.#adapterIndex.get(`${layer}:${slice.target}`)
			if (pair !== undefined) {
				const downPasses = buildMultiplyPasses(
					this.#limits,
					state,
					{
						offset: pair.down.offset * 4,
						format: 'F32',
						rows: pair.rank,
					},
					{
						columns,
						count,
						source: inputOffset,
						destination: {
							offset: wl.adapter.forward,
							stride: pair.rank,
						},
						buffer: 2,
					},
				)
				for (const pass of downPasses) this.#dispatchCorePass(batch, pass)
				const upPasses = buildMultiplyPasses(
					this.#limits,
					state,
					{
						offset: pair.up.offset * 4,
						format: 'F32',
						rows: slice.rows,
					},
					{
						columns: pair.rank,
						count,
						source: wl.adapter.forward,
						destination: {
							offset: wl.adapter.scratch,
							stride: slice.rows,
						},
						buffer: 2,
					},
				)
				for (const pass of upPasses) this.#dispatchCorePass(batch, pass)
				this.#scaleCopy(batch, {
					source: wl.adapter.scratch,
					sourceStride: slice.rows,
					destination: destination.offset,
					destinationStride: destination.stride,
					count,
					width: slice.rows,
					scale: pair.alpha / pair.rank,
					accumulate: true,
				})
			}
		}
	}

	// Runs fused or single linear backward (dX += dY @ W, dW += dY^T @ X, LoRA dA/dB/dX) on GPU.
	#linearGroupBackward(
		batch: WGSLBatchInterface,
		options: {
			readonly runs: readonly MatrixLayout[]
			readonly columns: number
			readonly count: number
			readonly xOffset: number
			readonly dyOffset: number
			readonly dyStride: number
			readonly dxOffset: number
			readonly layer: number
			readonly slices: readonly GraphicsLinearSlice[]
			readonly wl: GraphicsWorkLayout
		},
	): void {
		const { runs, columns, count, xOffset, dyOffset, dyStride, dxOffset, layer, slices, wl } =
			options
		const state = this.#stateBinding()
		const dxState = { written: false }

		const needBase = slices.some(
			(slice) => this.#resolveSectionSource(layer, slice.target) === undefined,
		)
		const direct = !needBase || runs.length === slices.length
		const sectionSlices: SectionRun[] = []
		const overridden: GraphicsLinearSlice[] = []
		for (let si = 0; si < slices.length; si += 1) {
			const slice = slices[si]
			if (slice === undefined) continue
			const src = (direct ? slice.source : undefined) ?? {
				offset: dyOffset + slice.offset,
				stride: dyStride,
			}
			const pair = this.#adapterIndex.get(`${layer}:${slice.target}`)
			if (pair !== undefined) {
				const loraScale = pair.alpha / pair.rank
				// H = A @ X
				const fwdDown = buildMultiplyPasses(
					this.#limits,
					state,
					{
						offset: pair.down.offset * 4,
						format: 'F32',
						rows: pair.rank,
					},
					{
						columns,
						count,
						source: xOffset,
						destination: {
							offset: wl.adapter.forward,
							stride: pair.rank,
						},
						buffer: 2,
					},
				)
				for (const pass of fwdDown) this.#dispatchCorePass(batch, pass)
				// dB += loraScale * dY^T @ H
				this.#dispatchOuterChunked(batch, state, {
					activeOffset: pair.up.offset,
					leftOffset: src.offset,
					leftStride: src.stride,
					rightOffset: wl.adapter.forward,
					rightStride: pair.rank,
					rows: slice.rows,
					columns: pair.rank,
					count,
					scale: loraScale,
					accumulate: true,
				})
				// dH = B^T @ dY
				const bwdUp = buildTransposePasses(
					this.#limits,
					state,
					{
						offset: pair.up.offset * 4,
						format: 'F32',
						rows: slice.rows,
					},
					{
						columns: pair.rank,
						count,
						source: src,
						destination: {
							offset: wl.adapter.backward,
							stride: pair.rank,
						},
						accumulate: false,
						buffer: 2,
					},
				)
				for (const pass of bwdUp) this.#dispatchCorePass(batch, pass)
				// dA += loraScale * dH^T @ X
				this.#dispatchOuterChunked(batch, state, {
					activeOffset: pair.down.offset,
					leftOffset: wl.adapter.backward,
					leftStride: pair.rank,
					rightOffset: xOffset,
					rightStride: columns,
					rows: pair.rank,
					columns,
					count,
					scale: loraScale,
					accumulate: true,
				})
				// dH_scaled = loraScale * dH
				this.#scaleCopy(batch, {
					source: wl.adapter.backward,
					sourceStride: pair.rank,
					destination: wl.adapter.backward,
					destinationStride: pair.rank,
					count,
					width: pair.rank,
					scale: loraScale,
					accumulate: false,
				})
				// dX (+)= A^T @ dH_scaled
				const bwdDown = buildTransposePasses(
					this.#limits,
					state,
					{
						offset: pair.down.offset * 4,
						format: 'F32',
						rows: pair.rank,
					},
					{
						columns,
						count,
						source: {
							offset: wl.adapter.backward,
							stride: pair.rank,
						},
						destination: { offset: dxOffset, stride: columns },
						accumulate: dxState.written,
						buffer: 2,
					},
				)
				for (const pass of bwdDown) this.#dispatchCorePass(batch, pass)
				dxState.written = true
			}

			const sec = this.#resolveSectionSource(layer, slice.target)
			if (sec !== undefined) {
				sectionSlices.push({
					buffer: sec.buffer,
					weightOffset: sec.offset,
					rows: slice.rows,
					activationOffset: src.offset,
					activationStride: src.stride,
					...(sec.active === undefined ? {} : { activeOffset: sec.active.offset }),
				})
				overridden.push(slice)
			}
		}

		const outerGradCap = Math.max(4, this.#limits.binding - this.#limits.alignment)
		for (const run of buildSectionRuns(
			sectionSlices,
			columns,
			!this.#context.strict,
			'outer',
			outerGradCap,
		)) {
			if (run.activeOffset === undefined) continue
			this.#dispatchOuterChunked(batch, state, {
				activeOffset: run.activeOffset,
				leftOffset: run.activationOffset,
				leftStride: run.activationStride,
				rightOffset: xOffset,
				rightStride: columns,
				rows: run.rows,
				columns,
				count,
				scale: 1,
				accumulate: true,
			})
		}
		for (const run of buildSectionRuns(
			sectionSlices,
			columns,
			!this.#context.strict,
			'transpose',
		)) {
			const bwdSec = buildTransposePasses(
				this.#limits,
				state,
				{ offset: run.weightOffset * 4, format: 'F32', rows: run.rows },
				{
					columns,
					count,
					source: {
						offset: run.activationOffset,
						stride: run.activationStride,
					},
					destination: { offset: dxOffset, stride: columns },
					accumulate: dxState.written,
					buffer: run.buffer,
				},
			)
			for (const pass of bwdSec) this.#dispatchCorePass(batch, pass)
			dxState.written = true
		}
		// Only zero overridden slices of dY after every outer/transpose reader finishes.
		if (needBase && !direct) {
			for (const slice of overridden) {
				this.#scaleCopy(batch, {
					source: dyOffset + slice.offset,
					sourceStride: dyStride,
					destination: dyOffset + slice.offset,
					destinationStride: dyStride,
					count,
					width: slice.rows,
					scale: 0,
					accumulate: false,
				})
			}
		}

		if (needBase) {
			let runRowCursor = 0
			for (let r = 0; r < runs.length; r += 1) {
				const run = runs[r]
				if (run === undefined) continue
				const slice = direct ? slices[r] : undefined
				if (
					direct &&
					slice !== undefined &&
					this.#resolveSectionSource(layer, slice.target) !== undefined
				) {
					runRowCursor += run.rows
					continue
				}
				const [bankRun, bankBuffer] = this.#resolveBaseMatrix(run)
				const passes = buildTransposePasses(this.#limits, state, bankRun, {
					columns,
					count,
					source: (direct ? slice?.source : undefined) ?? {
						offset: dyOffset + runRowCursor,
						stride: dyStride,
					},
					destination: { offset: dxOffset, stride: columns },
					accumulate: dxState.written,
					buffer: bankBuffer,
				})
				for (const pass of passes) this.#dispatchCorePass(batch, pass)
				dxState.written = true
				runRowCursor += run.rows
			}
		}
		if (!dxState.written) {
			this.#scaleCopy(batch, {
				source: dxOffset,
				sourceStride: columns,
				destination: dxOffset,
				destinationStride: columns,
				count,
				width: columns,
				scale: 0,
				accumulate: false,
			})
		}
	}

	// Embeds all tokens from #tokensBuf starting at `tokenOffset` into blockEntry[0] in segments.
	#embedForward(
		batch: WGSLBatchInterface,
		totalLen: number,
		wl: GraphicsWorkLayout,
		tokenOffset = 0,
	): void {
		const { dimension } = this.#context.architecture
		const embSec = this.#resolveSectionSource(undefined, 'token_embd')
		const state = this.#stateBinding()
		const segments = computeRowPasses(0, totalLen, wl.segment)
		for (const [t0, t1] of segments) {
			const count = t1 - t0
			// Copy token slice from #tokensBuf into #workBuf at wl.tokens
			if (this.#workBuf !== undefined && count > 0) {
				batch.copy(
					{ buffer: this.#tokensBuf, offset: (tokenOffset + t0) * 4 },
					{ buffer: this.#workBuf, offset: wl.tokens * 4 },
					count * 4,
				)
			}
			const baseEmb =
				embSec === undefined ? this.#resolveBaseMatrix(this.#weights.embedding) : undefined
			const run =
				baseEmb !== undefined
					? baseEmb[0]
					: {
							offset: (embSec?.offset ?? 0) * 4,
							format: 'F32' as const,
							rows: this.#context.architecture.vocabulary,
						}
			const embBuffer = baseEmb !== undefined ? baseEmb[1] : embSec?.buffer
			const passes = buildEmbedPasses(this.#limits, state, run, {
				columns: dimension,
				ids: wl.tokens,
				destination: wl.residual.input,
				count,
				...(embBuffer === undefined ? {} : { buffer: embBuffer }),
			})
			for (const pass of passes) this.#dispatchCorePass(batch, pass)
			this.#scaleRows(
				batch,
				wl.residual.input,
				count,
				dimension,
				resolveArchitectureScales(this.#context.architecture).embedding,
			)
			this.#copyWorkToEntry(batch, wl.residual.input, 0, t0, count)
		}
	}

	// Runs one attention block forward for segment `[startPos, startPos + count)` -> blockEntry[layer + 1].
	#attentionBlockForward(
		batch: WGSLBatchInterface,
		layer: number,
		block: AttentionLayout,
		startPos: number,
		count: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
		seqLen = wl.sequence,
	): void {
		const { architecture } = this.#context
		const { family, dimension, queries, groups, head, rotary } = architecture
		const { gated, normed, interleaved } = ARCHITECTURE_FAMILIES[family]
		const qWidth = queries * head
		const keyed = (gated ? 2 : 1) * qWidth
		const span = groups * head
		const projection = computeProjection(architecture)
		const state = this.#stateBinding()
		const attnCache = this.#cachePlan?.attention.get(layer)
		const packedCount = batchCount * count

		this.#copyEntryBatchToWork(batch, layer, startPos, count, batchCount, seqLen, wl.residual.input)
		this.#normalizeForward(batch, {
			layer,
			target: 'attn_norm',
			baseByteOffset: block.attention,
			source: wl.residual.input,
			sourceStride: dimension,
			sourcePitch: dimension,
			destination: wl.residual.normed,
			destinationStride: dimension,
			destinationPitch: dimension,
			count: packedCount,
			heads: 1,
			width: dimension,
		})
		const directQkv =
			!gated &&
			(block.projection.length === 3 ||
				(this.#resolveSectionSource(layer, 'attn_q') !== undefined &&
					this.#resolveSectionSource(layer, 'attn_k') !== undefined &&
					this.#resolveSectionSource(layer, 'attn_v') !== undefined))
		this.#linearGroupForward(batch, {
			runs: block.projection,
			columns: dimension,
			count: packedCount,
			inputOffset: wl.residual.normed,
			outputOffset: wl.residual.projected,
			outputStride: projection,
			layer,
			slices: directQkv
				? [
						{
							target: 'attn_q',
							start: 0,
							rows: keyed,
							offset: 0,
							destination: {
								offset: wl.attention.queries.rotated,
								stride: qWidth,
							},
						},
						{
							target: 'attn_k',
							start: keyed,
							rows: span,
							offset: keyed,
							destination: {
								offset: wl.attention.keys.raw,
								stride: span,
							},
						},
						{
							target: 'attn_v',
							start: keyed + span,
							rows: span,
							offset: keyed + span,
							destination: {
								offset: wl.attention.values.segment,
								stride: span,
							},
						},
					]
				: [
						{ target: 'attn_q', start: 0, rows: keyed, offset: 0 },
						{
							target: 'attn_k',
							start: keyed,
							rows: span,
							offset: keyed,
						},
						{
							target: 'attn_v',
							start: keyed + span,
							rows: span,
							offset: keyed + span,
						},
					],
			wl,
		})
		// Extract compact Q, K, V into segment-packed #workBuf scratch slots.
		if (gated) {
			for (let h = 0; h < queries; h += 1) {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: head,
						source: {
							offset: wl.residual.projected + 2 * h * head,
							stride: projection,
						},
						destination: {
							offset: wl.attention.queries.rotated + h * head,
							stride: qWidth,
						},
					}),
				)
			}
		} else if (!directQkv) {
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedCount,
					width: qWidth,
					source: {
						offset: wl.residual.projected,
						stride: projection,
					},
					destination: {
						offset: wl.attention.queries.rotated,
						stride: qWidth,
					},
				}),
			)
		}
		if (!directQkv) {
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedCount,
					width: span,
					source: {
						offset: wl.residual.projected + keyed,
						stride: projection,
					},
					destination: {
						offset: wl.attention.keys.raw,
						stride: span,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedCount,
					width: span,
					source: {
						offset: wl.residual.projected + keyed + span,
						stride: projection,
					},
					destination: {
						offset: wl.attention.values.segment,
						stride: span,
					},
				}),
			)
		}
		if (attnCache !== undefined && normed) {
			if (attnCache.qPreNorm !== undefined) {
				this.#copyWorkToCacheBatch(
					batch,
					wl.attention.queries.rotated,
					attnCache.qPreNorm,
					qWidth,
					startPos,
					count,
					batchCount,
					seqLen,
				)
			}
			if (attnCache.kPreNorm !== undefined) {
				this.#copyWorkToCacheBatch(
					batch,
					wl.attention.keys.raw,
					attnCache.kPreNorm,
					span,
					startPos,
					count,
					batchCount,
					seqLen,
				)
			}
		}
		if (normed) {
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_q_norm',
				baseByteOffset: block.query ?? 0,
				source: wl.attention.queries.rotated,
				sourceStride: qWidth,
				sourcePitch: head,
				destination: wl.attention.queries.rotated,
				destinationStride: qWidth,
				destinationPitch: head,
				count: packedCount,
				heads: queries,
				width: head,
			})
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_k_norm',
				baseByteOffset: block.key ?? 0,
				source: wl.attention.keys.raw,
				sourceStride: span,
				sourcePitch: head,
				destination: wl.attention.keys.raw,
				destinationStride: span,
				destinationPitch: head,
				count: packedCount,
				heads: groups,
				width: head,
			})
		}
		this.#dispatchRotate(batch, state, {
			base: wl.attention.queries.rotated,
			stride: qWidth,
			heads: queries,
			pitch: head,
			pairs: rotary / 2,
			interleaved,
			past: startPos,
			count,
			batchCount,
			batchStride: count * qWidth,
		})
		this.#dispatchRotate(batch, state, {
			base: wl.attention.keys.raw,
			stride: span,
			heads: groups,
			pitch: head,
			pairs: rotary / 2,
			interleaved,
			past: startPos,
			count,
			batchCount,
			batchStride: count * span,
		})
		this.#copyWorkBatchToLayer(
			batch,
			wl.attention.keys.raw,
			wl.layer.keys,
			span,
			startPos,
			count,
			batchCount,
			seqLen,
		)
		this.#copyWorkBatchToLayer(
			batch,
			wl.attention.values.segment,
			wl.layer.values,
			span,
			startPos,
			count,
			batchCount,
			seqLen,
		)
		const useFwdFast = !this.#context.strict && head <= 16
		const useFwdFast64 = this.#useAttendFast64(head)
		const fwdEntry = useFwdFast ? 'fwdStatsFast' : useFwdFast64 ? 'fwdStatsFast64' : 'fwdStats'
		const fwdRows = useFwdFast
			? 128
			: useFwdFast64
				? this.#attendFast64Rows(head)
				: this.#attendRowsPerGroup(head)
		this.#dispatchBackwardPass(
			batch,
			'attendBwd',
			fwdEntry,
			[state, this.#layerBinding()],
			[
				wl.attention.queries.rotated,
				wl.layer.keys,
				wl.layer.values,
				wl.attention.output,
				wl.attention.maxima,
				wl.attention.denominators,
				wl.attention.gradients.output,
				wl.attention.queries.gradients.rotated,
				wl.layer.gradients.keys,
				wl.layer.gradients.values,
				startPos,
				count,
				seqLen,
				queries,
				groups,
				head,
				readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
				wl.attention.deltas,
				batchCount,
			],
			computePassGroups(Math.ceil(count / fwdRows) * queries * batchCount, this.#limits),
		)
		if (attnCache !== undefined && gated) {
			this.#copyWorkToCacheBatch(
				batch,
				wl.attention.output,
				attnCache.attended,
				qWidth,
				startPos,
				count,
				batchCount,
				seqLen,
			)
		}
		if (gated) {
			this.#dispatchCorePass(
				batch,
				buildSigmoidPass(this.#limits, state, {
					width: qWidth,
					count: packedCount,
					source: {
						offset: wl.residual.projected + head,
						stride: projection,
						span: head,
						pitch: 2 * head,
					},
					destination: {
						offset: wl.attention.gradients.gate,
						stride: qWidth,
					},
				}),
			)
			this.#dispatchCorePass(batch, {
				program: 'scale',
				bindings: [state],
				groups: computePassGroups(Math.ceil((packedCount * qWidth) / PASS_WORKGROUP), this.#limits),
				parameters: [wl.attention.output, wl.attention.gradients.gate, packedCount * qWidth],
			})
		}
		this.#linearGroupForward(batch, {
			runs: [block.output],
			columns: qWidth,
			count: packedCount,
			inputOffset: wl.attention.output,
			outputOffset: wl.residual.normed,
			outputStride: dimension,
			layer,
			slices: [{ target: 'attn_output', start: 0, rows: dimension, offset: 0 }],
			wl,
		})
		this.#scaleRows(
			batch,
			wl.residual.normed,
			packedCount,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: packedCount * dimension,
			}),
		)
		if (attnCache !== undefined) {
			this.#copyLayerToCacheBatch(
				batch,
				wl.layer.keys,
				attnCache.keys,
				span,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			this.#copyLayerToCacheBatch(
				batch,
				wl.layer.values,
				attnCache.values,
				span,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			this.#copyWorkToCacheBatch(
				batch,
				wl.attention.queries.rotated,
				attnCache.qRot,
				qWidth,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			if (!gated) {
				this.#copyWorkToCacheBatch(
					batch,
					wl.attention.output,
					attnCache.attended,
					qWidth,
					startPos,
					count,
					batchCount,
					seqLen,
				)
			}
			this.#copyWorkToCacheBatch(
				batch,
				wl.attention.maxima,
				attnCache.maxima,
				queries,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			this.#copyWorkToCacheBatch(
				batch,
				wl.attention.denominators,
				attnCache.denominators,
				queries,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			this.#copyWorkToCacheBatch(
				batch,
				wl.residual.input,
				attnCache.xMid,
				dimension,
				startPos,
				count,
				batchCount,
				seqLen,
			)
			if (gated && attnCache.projected !== undefined) {
				this.#copyWorkToCacheBatch(
					batch,
					wl.residual.projected,
					attnCache.projected,
					projection,
					startPos,
					count,
					batchCount,
					seqLen,
				)
			}
		}
		this.#feedForward(batch, layer, block, startPos, count, wl, batchCount, seqLen)
		this.#copyWorkToEntryBatch(
			batch,
			wl.residual.input,
			layer + 1,
			startPos,
			count,
			batchCount,
			seqLen,
		)
	}

	// Runs one delta block forward for packed segment `[startPos, startPos + count)` across `batchCount` examples -> blockEntry[layer + 1].
	#deltaBlockForward(
		batch: WGSLBatchInterface,
		layer: number,
		block: DeltaLayout,
		startPos: number,
		count: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
		seqLen = count,
	): void {
		const { architecture } = this.#context
		const { dimension, epsilon, delta } = architecture
		if (delta === undefined) return
		const { keys, values, head } = delta
		const channels = computeChannels(delta)
		const inner = values * head
		const qkWidth = keys * head
		const stride = computeDeltaProjection(delta)
		const winLen = (CONVOLUTION_TAPS - 1) * channels
		const matLen = values * head * head
		const packedCount = batchCount * count
		const state = this.#stateBinding()

		this.#copyEntryBatchToWork(batch, layer, startPos, count, batchCount, seqLen, wl.residual.input)
		this.#normalizeForward(batch, {
			layer,
			target: 'attn_norm',
			baseByteOffset: block.delta,
			source: wl.residual.input,
			sourceStride: dimension,
			sourcePitch: dimension,
			destination: wl.residual.normed,
			destinationStride: dimension,
			destinationPitch: dimension,
			count: packedCount,
			heads: 1,
			width: dimension,
		})
		this.#linearGroupForward(batch, {
			runs: block.projection,
			columns: dimension,
			count: packedCount,
			inputOffset: wl.residual.normed,
			outputOffset: wl.residual.projected,
			outputStride: stride,
			layer,
			slices: [
				{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
				{
					target: 'attn_gate',
					start: channels,
					rows: inner,
					offset: channels,
				},
				{
					target: 'ssm_beta',
					start: channels + inner,
					rows: values,
					offset: channels + inner,
				},
				{
					target: 'ssm_alpha',
					start: channels + inner + values,
					rows: values,
					offset: channels + inner + values,
				},
			],
			wl,
		})
		// Extract preConv [packedCount, channels], zGate [packedCount, inner], betaSig [packedCount, values], alphaRaw [packedCount, values]
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: channels,
				source: { offset: wl.residual.projected, stride },
				destination: {
					offset: wl.delta.convolution.input,
					stride: channels,
				},
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: inner,
				source: { offset: wl.residual.projected + channels, stride },
				destination: { offset: wl.delta.gates.output, stride: inner },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: values,
				source: {
					offset: wl.residual.projected + channels + inner,
					stride,
				},
				destination: { offset: wl.delta.gates.beta, stride: values },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: values,
				source: {
					offset: wl.residual.projected + channels + inner + values,
					stride,
				},
				destination: { offset: wl.delta.gates.decay, stride: values },
			}),
		)

		// Convolve forward per sequence using convolveBwd.fwd -> writes convSum and postConv, then advance convWin[b]
		const convSec = this.#resolveSectionSource(layer, 'ssm_conv1d')
		const [tapBinding, tapWordOff] = this.#resolveWordSource(
			convSec,
			block.taps,
			CONVOLUTION_TAPS * channels,
		)
		for (let b = 0; b < batchCount; b += 1) {
			const tokBase = b * count
			const convWin = wl.delta.convolution.window + b * winLen
			this.#dispatchBackwardPass(
				batch,
				'convolveBwd',
				'fwd',
				[state, tapBinding, this.#gradHeadBinding()],
				[
					wl.delta.convolution.input + tokBase * channels,
					wl.delta.convolution.sum + tokBase * channels,
					convWin,
					wl.delta.convolution.gradient + tokBase * channels,
					wl.delta.convolution.carry + b * winLen,
					wl.delta.convolution.output + tokBase * channels,
					tapWordOff,
					0,
					count,
					channels,
					0,
				],
				computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
			)
			this.#advanceConvWindow(
				batch,
				convWin,
				wl.delta.convolution.input + tokBase * channels,
				count,
				channels,
			)
		}

		// Unit normalize Q and K rows in postConv (first 2 * keys * head) across all packed rows
		this.#dispatchCorePass(
			batch,
			buildUnitPass(this.#limits, state, {
				base: wl.delta.convolution.output,
				stride: channels,
				rows: 2 * keys,
				width: head,
				count: packedCount,
				epsilon,
			}),
		)
		// Pack q, k, v compactly for Compact WY recurrence (reuse wl.delta.convolution.gradient for V because channels >= inner)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: 2 * qkWidth,
				source: {
					offset: wl.delta.convolution.output,
					stride: channels,
				},
				destination: {
					offset: wl.delta.unit.values,
					stride: 2 * qkWidth,
				},
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: inner,
				source: {
					offset: wl.delta.convolution.output + 2 * qkWidth,
					stride: channels,
				},
				destination: {
					offset: wl.delta.convolution.gradient,
					stride: inner,
				},
			}),
		)
		// Sigmoid on betaSig, log-decay into wl.delta.gates.decay across all packed rows
		this.#dispatchCorePass(
			batch,
			buildSigmoidPass(this.#limits, state, {
				width: values,
				count: packedCount,
				source: {
					offset: wl.delta.gates.beta,
					stride: values,
					span: values,
					pitch: values,
				},
				destination: { offset: wl.delta.gates.beta, stride: values },
			}),
		)
		this.#dispatchDeltaLogDecay(
			batch,
			state,
			layer,
			block,
			wl.delta.gates.decay,
			wl.delta.gates.decay,
			packedCount,
			values,
		)
		// Split qkUnit [packedCount, 2*qkWidth] into compact q and k blocks per packed batch slice
		const qOff = wl.delta.unit.gradient
		const kOff = wl.delta.unit.gradient + packedCount * qkWidth
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: qkWidth,
				source: { offset: wl.delta.unit.values, stride: 2 * qkWidth },
				destination: { offset: qOff, stride: qkWidth },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: qkWidth,
				source: {
					offset: wl.delta.unit.values + qkWidth,
					stride: 2 * qkWidth,
				},
				destination: { offset: kOff, stride: qkWidth },
			}),
		)
		// Run Difference-Form Compact WY forward across all packed sequences -> trajCarry[b] / chunkStates + recurOut[b]
		const wyScratchOff =
			wl.delta.recurrence.trajectory + this.#deltaBatchCapacity * this.#deltaTrajSlotFloats
		const wyChunks = Math.ceil(count / DELTA_WY_CHUNK)
		const scaleBits = readFloatBits(1 / Math.sqrt(head))
		if (batchCount > 1) {
			for (let b = 0; b < batchCount; b += 1) {
				const stateBase = wl.delta.recurrence.trajectory + b * this.#deltaTrajSlotFloats
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: 1,
						width: matLen,
						source: {
							offset: wl.delta.recurrence.state + b * matLen,
							stride: matLen,
						},
						destination: { offset: stateBase, stride: matLen },
					}),
				)
			}
		}
		this.#dispatchDeltaWYForward(batch, {
			state,
			qOffset: qOff,
			kOffset: kOff,
			vOffset: wl.delta.convolution.gradient,
			betaOffset: wl.delta.gates.beta,
			logOffset: wl.delta.gates.decay,
			stateBase: wl.delta.recurrence.trajectory,
			scratchOffset: wyScratchOff,
			outOffset: wl.delta.recurrence.output,
			count,
			keys,
			values,
			head,
			scaleBits,
			writeEndState: true,
			batchCount,
			rowStride: count,
			stateStride: this.#deltaTrajSlotFloats,
			scratchStride: this.#deltaWyScratchFloats,
			reuseAllChunks: this.#deltaWyScratchSlots >= batchCount * wyChunks,
		})
		for (let b = 0; b < batchCount; b += 1) {
			const stateBase = wl.delta.recurrence.trajectory + b * this.#deltaTrajSlotFloats
			// Advance S_carry[b] = S[end] for the next segment
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: matLen,
					source: {
						offset: stateBase + wyChunks * matLen,
						stride: matLen,
					},
					destination: {
						offset: batchCount === 1 ? stateBase : wl.delta.recurrence.state + b * matLen,
						stride: matLen,
					},
				}),
			)
		}
		// ssm_norm + SiLU(zGate) * ssmNormed across all packed rows
		this.#normalizeForward(batch, {
			layer,
			target: 'ssm_norm',
			baseByteOffset: block.norm,
			source: wl.delta.recurrence.output,
			sourceStride: inner,
			sourcePitch: head,
			destination: wl.delta.normed.output,
			destinationStride: inner,
			destinationPitch: head,
			count: packedCount,
			heads: values,
			width: head,
		})
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: inner,
				source: { offset: wl.delta.gates.output, stride: inner },
				destination: { offset: wl.residual.gated, stride: 2 * inner },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: inner,
				source: { offset: wl.delta.normed.output, stride: inner },
				destination: {
					offset: wl.residual.gated + inner,
					stride: 2 * inner,
				},
			}),
		)
		this.#dispatchGate(batch, state, wl.residual.gated, wl.residual.product, inner, packedCount)
		this.#linearGroupForward(batch, {
			runs: [block.output],
			columns: inner,
			count: packedCount,
			inputOffset: wl.residual.product,
			outputOffset: wl.residual.normed,
			outputStride: dimension,
			layer,
			slices: [{ target: 'ssm_out', start: 0, rows: dimension, offset: 0 }],
			wl,
		})
		this.#scaleRows(
			batch,
			wl.residual.normed,
			packedCount,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: packedCount * dimension,
			}),
		)
		this.#feedForward(batch, layer, block, startPos, count, wl, batchCount, seqLen)
		this.#copyWorkToEntryBatch(
			batch,
			wl.residual.input,
			layer + 1,
			startPos,
			count,
			batchCount,
			seqLen,
		)
	}

	// Advances the 3-row convolution history window in #workBuf after a segment of `count` rows.
	#advanceConvWindow(
		batch: WGSLBatchInterface,
		convWin: number,
		preConv: number,
		count: number,
		channels: number,
	): void {
		const state = this.#stateBinding()
		if (count >= 3) {
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 3,
					width: channels,
					source: {
						offset: preConv + (count - 3) * channels,
						stride: channels,
					},
					destination: { offset: convWin, stride: channels },
				}),
			)
		} else if (count === 2) {
			// [w2, pre0, pre1]
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: channels,
					source: {
						offset: convWin + 2 * channels,
						stride: channels,
					},
					destination: { offset: convWin, stride: channels },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 2,
					width: channels,
					source: { offset: preConv, stride: channels },
					destination: {
						offset: convWin + channels,
						stride: channels,
					},
				}),
			)
		} else if (count === 1) {
			// [w1, w2, pre0]
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: channels,
					source: { offset: convWin + channels, stride: channels },
					destination: { offset: convWin, stride: channels },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: channels,
					source: {
						offset: convWin + 2 * channels,
						stride: channels,
					},
					destination: {
						offset: convWin + channels,
						stride: channels,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: channels,
					source: { offset: preConv, stride: channels },
					destination: {
						offset: convWin + 2 * channels,
						stride: channels,
					},
				}),
			)
		}
	}

	// Runs one block's feed-forward half forward in #workBuf (`xSeg += ffn(xSeg)`).
	#feedForward(
		batch: WGSLBatchInterface,
		layer: number,
		block: BlockLayout,
		startPos: number,
		count: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
		seqLen = count,
	): void {
		const { family, dimension, width, moe } = this.#context.architecture
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		const state = this.#stateBinding()
		const ffnCache = this.#cachePlan?.ffn.get(layer)
		const packedCount = batchCount * count
		this.#normalizeForward(batch, {
			layer,
			target: ffnNormTarget,
			baseByteOffset: block.feedforward,
			source: wl.residual.input,
			sourceStride: dimension,
			sourcePitch: dimension,
			destination: wl.residual.normed,
			destinationStride: dimension,
			destinationPitch: dimension,
			count: packedCount,
			heads: 1,
			width: dimension,
		})
		if (block.experts !== undefined && wl.experts !== undefined && moe !== undefined) {
			this.#expertRows(batch, layer, block.experts, packedCount, wl)
			this.#dispatchCorePass(
				batch,
				buildMixturePass(this.#limits, state, {
					output: { offset: wl.experts.output, stride: dimension },
					weights: wl.experts.weights,
					active: moe.active,
					destination: {
						offset: wl.residual.normed,
						stride: dimension,
					},
					count: packedCount,
					width: dimension,
					accumulate: false,
				}),
			)
		} else {
			this.#linearGroupForward(batch, {
				runs: block.gate,
				columns: dimension,
				count: packedCount,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.gated,
				outputStride: 2 * width,
				layer,
				slices: [
					{ target: 'ffn_gate', start: 0, rows: width, offset: 0 },
					{
						target: 'ffn_up',
						start: width,
						rows: width,
						offset: width,
					},
				],
				wl,
			})
			this.#dispatchGate(batch, state, wl.residual.gated, wl.residual.product, width, packedCount)
			this.#linearGroupForward(batch, {
				runs: [block.down],
				columns: width,
				count: packedCount,
				inputOffset: wl.residual.product,
				outputOffset: wl.residual.normed,
				outputStride: dimension,
				layer,
				slices: [
					{
						target: 'ffn_down',
						start: 0,
						rows: dimension,
						offset: 0,
					},
				],
				wl,
			})
		}
		this.#scaleRows(
			batch,
			wl.residual.normed,
			packedCount,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: packedCount * dimension,
			}),
		)
		if (ffnCache !== undefined && block.experts === undefined) {
			this.#copyWorkToCacheBatch(
				batch,
				wl.residual.gated,
				ffnCache,
				2 * width,
				startPos,
				count,
				batchCount,
				seqLen,
			)
		}
	}

	// Runs FFN recomputation + backward in #workBuf: input `wl.residual.middle` and `wl.residual.gradients.output`, output `wl.residual.gradients.middle = dOut + dXMidFromFfn`.
	#feedBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: BlockLayout,
		startPos: number,
		count: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
		seqLen = count,
	): void {
		const { family, dimension, width } = this.#context.architecture
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		const state = this.#stateBinding()
		const ffnCache = block.experts === undefined ? this.#cachePlan?.ffn.get(layer) : undefined
		const packedCount = batchCount * count

		if (ffnCache !== undefined) {
			this.#copyCacheBatchToWork(
				batch,
				ffnCache,
				wl.residual.gated,
				2 * width,
				startPos,
				count,
				batchCount,
				seqLen,
			)
		}
		// Compute ffn_norm(xMid) into wl.residual.normed (needed by ffn_gate/ffn_up backward).
		this.#normalizeForward(batch, {
			layer,
			target: ffnNormTarget,
			baseByteOffset: block.feedforward,
			source: wl.residual.middle,
			sourceStride: dimension,
			sourcePitch: dimension,
			destination: wl.residual.normed,
			destinationStride: dimension,
			destinationPitch: dimension,
			count: packedCount,
			heads: 1,
			width: dimension,
		})
		if (block.experts !== undefined) {
			this.#expertBackward(batch, layer, block.experts, packedCount, wl)
		} else {
			if (ffnCache === undefined) {
				this.#linearGroupForward(batch, {
					runs: block.gate,
					columns: dimension,
					count: packedCount,
					inputOffset: wl.residual.normed,
					outputOffset: wl.residual.gated,
					outputStride: 2 * width,
					layer,
					slices: [
						{
							target: 'ffn_gate',
							start: 0,
							rows: width,
							offset: 0,
						},
						{
							target: 'ffn_up',
							start: width,
							rows: width,
							offset: width,
						},
					],
					wl,
				})
			}
			this.#dispatchGate(batch, state, wl.residual.gated, wl.residual.product, width, packedCount)

			// Backward through ffn_down -> dProduct
			this.#linearGroupBackward(batch, {
				runs: [block.down],
				columns: width,
				count: packedCount,
				xOffset: wl.residual.product,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.output, packedCount, wl),
				dyStride: dimension,
				dxOffset: wl.residual.gradients.product,
				layer,
				slices: [
					{
						target: 'ffn_down',
						start: 0,
						rows: dimension,
						offset: 0,
					},
				],
				wl,
			})

			// SwiGLU backward: gated + dProduct -> dGated ([dGate, dUp] interleaved with stride 2 * width)
			this.#dispatchSwigluBackward(
				batch,
				state,
				wl.residual.gated,
				wl.residual.gradients.product,
				wl.residual.gradients.gated,
				width,
				packedCount,
			)

			// Backward through ffn_gate + ffn_up -> dNormed
			this.#linearGroupBackward(batch, {
				runs: block.gate,
				columns: dimension,
				count: packedCount,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.gated,
				dyStride: 2 * width,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: [
					{ target: 'ffn_gate', start: 0, rows: width, offset: 0 },
					{
						target: 'ffn_up',
						start: width,
						rows: width,
						offset: width,
					},
				],
				wl,
			})
		}

		// Copy dOut into dXMid, then accumulate normBwd.dx into dXMid
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: packedCount,
				width: dimension,
				source: {
					offset: wl.residual.gradients.output,
					stride: dimension,
				},
				destination: {
					offset: wl.residual.gradients.middle,
					stride: dimension,
				},
			}),
		)
		this.#normalizeBackward(batch, {
			layer,
			target: ffnNormTarget,
			baseByteOffset: block.feedforward,
			xOffset: wl.residual.middle,
			dyOffset: wl.residual.gradients.normed,
			dxOffset: wl.residual.gradients.middle,
			scalesOffset: wl.residual.scales,
			rows: packedCount,
			width: dimension,
			accumulateDx: true,
		})
	}

	// Routes the normalized rows through an expert block and writes each routed item's gate and up
	// rows, SwiGLU product, and expert output into the workspace's expert rows.
	#expertRows(
		batch: WGSLBatchInterface,
		layer: number,
		experts: ExpertFeedLayout,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension, width, moe } = this.#context.architecture
		const rows = wl.experts
		if (moe === undefined || rows === undefined) return
		const state = this.#stateBinding()
		const items = count * moe.active
		this.#linearGroupForward(batch, {
			runs: [experts.router],
			columns: dimension,
			count,
			inputOffset: wl.residual.normed,
			outputOffset: rows.scores,
			outputStride: moe.experts,
			layer,
			slices: [
				{
					target: 'ffn_gate_inp',
					start: 0,
					rows: moe.experts,
					offset: 0,
				},
			],
			wl,
		})
		for (const pass of buildRoutePasses(this.#limits, state, {
			logits: { offset: rows.scores, stride: moe.experts },
			routes: rows.routes,
			weights: rows.weights,
			count,
			experts: moe.experts,
			active: moe.active,
			fault: rows.counts + moe.experts + 1,
			mask: rows.counts + moe.experts + 2,
			lists: { counts: rows.counts, items: rows.lists },
		})) {
			this.#dispatchCorePass(batch, pass)
		}
		const source = {
			offset: wl.residual.normed,
			stride: dimension,
			spread: moe.active,
		}
		this.#expertProject(batch, layer, 'ffn_gate_exps', experts, wl, {
			columns: dimension,
			count: items,
			source,
			destination: { offset: rows.gated, stride: 2 * width },
		})
		this.#expertProject(batch, layer, 'ffn_up_exps', experts, wl, {
			columns: dimension,
			count: items,
			source,
			destination: { offset: rows.gated + width, stride: 2 * width },
		})
		this.#dispatchGate(batch, state, rows.gated, rows.product, width, items)
		this.#expertProject(batch, layer, 'ffn_down_exps', experts, wl, {
			columns: width,
			count: items,
			source: { offset: rows.product, stride: width, spread: 1 },
			destination: { offset: rows.output, stride: dimension },
		})
	}

	// Resolves a stacked target's weights: its active or overlaid section slab, or the frozen base.
	#expertStack(
		layer: number,
		target: StackedTarget,
		experts: ExpertFeedLayout,
		columns: number,
	): readonly [stack: StackedMatrixLayout, buffer: number] {
		const base = this.#stackOf(experts, target)
		const section = this.#resolveSectionSource(layer, target)
		if (section === undefined) {
			const [localOffset, bufIdx] = this.#resolveBaseBank(base.offset)
			return [{ ...base, offset: localOffset }, bufIdx]
		}
		return [
			{
				offset: section.offset * 4,
				format: 'F32',
				rows: base.rows,
				experts: base.experts,
				stride: 4 * base.rows * columns,
			},
			section.buffer,
		]
	}

	// Returns a stacked LoRA pair's down and up slabs in device buffer 2.
	#expertPair(
		pair: GraphicsAdapterSlot,
	): readonly [down: StackedMatrixLayout, up: StackedMatrixLayout] {
		const experts = pair.experts ?? 1
		return [
			{
				offset: pair.down.offset * 4,
				format: 'F32',
				rows: pair.rank,
				experts,
				stride: 4 * pair.rank * pair.columns,
			},
			{
				offset: pair.up.offset * 4,
				format: 'F32',
				rows: pair.rows,
				experts,
				stride: 4 * pair.rows * pair.rank,
			},
		]
	}

	// Multiplies routed items by a stacked target's expert slices, adding its stacked LoRA update.
	#expertProject(
		batch: WGSLBatchInterface,
		layer: number,
		target: StackedTarget,
		experts: ExpertFeedLayout,
		wl: GraphicsWorkLayout,
		options: {
			readonly columns: number
			readonly count: number
			readonly source: {
				readonly offset: number
				readonly stride: number
				readonly spread: number
			}
			readonly destination: {
				readonly offset: number
				readonly stride: number
			}
		},
	): void {
		const { columns, count, source, destination } = options
		const rows = wl.experts
		if (rows === undefined) return
		const state = this.#stateBinding()
		const [stack, buffer] = this.#expertStack(layer, target, experts, columns)
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, stack, {
				columns,
				count,
				routes: rows.routes,
				source,
				destination,
				accumulate: false,
				transpose: false,
				buffer,
			}),
		)
		const pair = this.#adapterIndex.get(`${layer}:${target}`)
		if (pair === undefined) return
		const [down, up] = this.#expertPair(pair)
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, down, {
				columns,
				count,
				routes: rows.routes,
				source,
				destination: { offset: wl.adapter.forward, stride: pair.rank },
				accumulate: false,
				transpose: false,
				buffer: 2,
			}),
		)
		this.#scaleRows(batch, wl.adapter.forward, count, pair.rank, pair.alpha / pair.rank)
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, up, {
				columns: pair.rank,
				count,
				routes: rows.routes,
				source: {
					offset: wl.adapter.forward,
					stride: pair.rank,
					spread: 1,
				},
				destination,
				accumulate: true,
				transpose: false,
				buffer: 2,
			}),
		)
	}

	// Writes a stacked target's input gradient per routed item and adds its stacked section and LoRA
	// weight gradients, each expert summing only the items routed to it.
	#expertGradient(
		batch: WGSLBatchInterface,
		layer: number,
		target: StackedTarget,
		experts: ExpertFeedLayout,
		wl: GraphicsWorkLayout,
		options: {
			readonly rows: number
			readonly columns: number
			readonly count: number
			readonly input: {
				readonly offset: number
				readonly stride: number
				readonly spread: number
			}
			readonly gradient: {
				readonly offset: number
				readonly stride: number
			}
			readonly destination: {
				readonly offset: number
				readonly stride: number
			}
			readonly accumulate: boolean
		},
	): void {
		const { rows, columns, count, input, gradient, destination, accumulate } = options
		const scratch = wl.experts
		if (scratch === undefined) return
		const state = this.#stateBinding()
		const upstream = { ...gradient, spread: 1 }
		const section = this.#resolveSectionSource(layer, target)
		if (section?.active !== undefined) {
			this.#dispatchMixture(batch, 'outer', {
				source: gradient,
				output: input,
				destination: section.active.offset,
				rows,
				columns,
				count,
				scale: 1,
			})
		}
		const [stack, buffer] = this.#expertStack(layer, target, experts, columns)
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, stack, {
				columns,
				count,
				routes: scratch.routes,
				source: upstream,
				destination,
				accumulate,
				transpose: true,
				buffer,
			}),
		)
		const pair = this.#adapterIndex.get(`${layer}:${target}`)
		if (pair === undefined) return
		const [down, up] = this.#expertPair(pair)
		const factor = pair.alpha / pair.rank
		const hidden = {
			offset: wl.adapter.forward,
			stride: pair.rank,
			spread: 1,
		}
		const lowered = {
			offset: wl.adapter.backward,
			stride: pair.rank,
			spread: 1,
		}
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, down, {
				columns,
				count,
				routes: scratch.routes,
				source: input,
				destination: hidden,
				accumulate: false,
				transpose: false,
				buffer: 2,
			}),
		)
		this.#scaleRows(batch, hidden.offset, count, pair.rank, factor)
		this.#dispatchMixture(batch, 'outer', {
			source: gradient,
			output: hidden,
			destination: pair.up.offset,
			rows,
			columns: pair.rank,
			count,
			scale: 1,
		})
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, up, {
				columns: pair.rank,
				count,
				routes: scratch.routes,
				source: upstream,
				destination: lowered,
				accumulate: false,
				transpose: true,
				buffer: 2,
			}),
		)
		this.#scaleRows(batch, lowered.offset, count, pair.rank, factor)
		this.#dispatchMixture(batch, 'outer', {
			source: lowered,
			output: input,
			destination: pair.down.offset,
			rows: pair.rank,
			columns,
			count,
			scale: 1,
		})
		this.#dispatchCorePass(
			batch,
			buildExpertPass(this.#limits, state, down, {
				columns,
				count,
				routes: scratch.routes,
				source: lowered,
				destination,
				accumulate: true,
				transpose: true,
				buffer: 2,
			}),
		)
	}

	// Runs an expert block's backward from the upstream rows into `wl.residual.gradients.normed`:
	// the mixture, the down, SwiGLU, gate, and up backward per routed item, and the router Jacobian.
	#expertBackward(
		batch: WGSLBatchInterface,
		layer: number,
		experts: ExpertFeedLayout,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension, width, moe } = this.#context.architecture
		const scratch = wl.experts
		if (moe === undefined || scratch === undefined) return
		const state = this.#stateBinding()
		const items = count * moe.active
		const upstream = this.#branchGradient(batch, wl.residual.gradients.output, count, wl)
		this.#expertRows(batch, layer, experts, count, wl)
		this.#dispatchMixture(batch, 'combine', {
			source: { offset: upstream, stride: dimension },
			output: { offset: scratch.output, stride: dimension, spread: 1 },
			destination: scratch.gradients.output,
			destinationStride: dimension,
			columns: dimension,
			count,
		})
		this.#expertGradient(batch, layer, 'ffn_down_exps', experts, wl, {
			rows: dimension,
			columns: width,
			count: items,
			input: { offset: scratch.product, stride: width, spread: 1 },
			gradient: { offset: scratch.gradients.output, stride: dimension },
			destination: { offset: scratch.gradients.product, stride: width },
			accumulate: false,
		})
		this.#dispatchSwigluBackward(
			batch,
			state,
			scratch.gated,
			scratch.gradients.product,
			scratch.gradients.gated,
			width,
			items,
		)
		const input = {
			offset: wl.residual.normed,
			stride: dimension,
			spread: moe.active,
		}
		this.#expertGradient(batch, layer, 'ffn_gate_exps', experts, wl, {
			rows: width,
			columns: dimension,
			count: items,
			input,
			gradient: { offset: scratch.gradients.gated, stride: 2 * width },
			destination: {
				offset: scratch.gradients.output,
				stride: dimension,
			},
			accumulate: false,
		})
		this.#expertGradient(batch, layer, 'ffn_up_exps', experts, wl, {
			rows: width,
			columns: dimension,
			count: items,
			input,
			gradient: {
				offset: scratch.gradients.gated + width,
				stride: 2 * width,
			},
			destination: {
				offset: scratch.gradients.output,
				stride: dimension,
			},
			accumulate: true,
		})
		this.#dispatchMixture(batch, 'router', {
			destination: scratch.gradients.scores,
			destinationStride: moe.experts,
			count,
		})
		this.#linearGroupBackward(batch, {
			runs: [experts.router],
			columns: dimension,
			count,
			xOffset: wl.residual.normed,
			dyOffset: scratch.gradients.scores,
			dyStride: moe.experts,
			dxOffset: wl.residual.gradients.normed,
			layer,
			slices: [
				{
					target: 'ffn_gate_inp',
					start: 0,
					rows: moe.experts,
					offset: 0,
				},
			],
			wl,
		})
		this.#dispatchMixture(batch, 'gather', {
			source: { offset: scratch.gradients.output, stride: dimension },
			destination: wl.residual.gradients.normed,
			destinationStride: dimension,
			columns: dimension,
			count,
			accumulate: true,
		})
	}

	// Dispatches one `mixtureBwd` entry over the workspace's routes, routing weights, and item lists;
	// `outer` binds the gradient slab beside the state and always adds into it, so gradients sum
	// across segments and examples and an expert no item routed to keeps its value.
	#dispatchMixture(
		batch: WGSLBatchInterface,
		entry: 'combine' | 'router' | 'gather' | 'outer',
		options: {
			readonly source?: {
				readonly offset: number
				readonly stride: number
			}
			readonly output?: {
				readonly offset: number
				readonly stride: number
				readonly spread: number
			}
			readonly destination: number
			readonly destinationStride?: number
			readonly rows?: number
			readonly columns?: number
			readonly count: number
			readonly scale?: number
			readonly accumulate?: boolean
		},
	): void {
		const { moe } = this.#context.architecture
		const scratch = this.#workLayout?.experts
		if (moe === undefined || scratch === undefined) return
		const { source, output, destination, destinationStride = 0, rows = 0, columns = 0 } = options
		const { count, scale = 1, accumulate = false } = options
		const items = count * moe.active
		const groups =
			entry === 'combine'
				? computePassGroups(items, this.#limits)
				: entry === 'router'
					? computePassGroups(Math.ceil(count / PASS_WORKGROUP), this.#limits)
					: entry === 'gather'
						? computePassGroups(Math.ceil((count * columns) / PASS_WORKGROUP), this.#limits)
						: computePassGroups(
								Math.ceil((moe.experts * rows * columns) / PASS_WORKGROUP),
								this.#limits,
							)
		const [gradBinding, resolvedDest] =
			entry === 'outer'
				? this.#bindGradSlice(destination, moe.experts * rows * columns)
				: [this.#gradHeadBinding(), destination]
		this.#dispatchBackwardPass(
			batch,
			'mixtureBwd',
			entry,
			[this.#stateBinding(), gradBinding],
			[
				source?.offset ?? 0,
				source?.stride ?? 0,
				output?.offset ?? 0,
				output?.stride ?? 0,
				scratch.weights,
				scratch.gradients.weights,
				scratch.routes,
				scratch.counts,
				scratch.lists,
				resolvedDest,
				destinationStride,
				count,
				moe.active,
				moe.experts,
				rows,
				columns,
				output?.spread ?? 1,
				readFloatBits(scale),
				entry === 'outer' || accumulate ? 1 : 0,
			],
			groups,
		)
	}

	// Runs final RMSNorm + strip-mined cross-entropy forward & backward on GPU for one example.
	#readoutBackward(
		batch: WGSLBatchInterface,
		totalRows: number,
		prompt: number,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		gradScale: number,
		wl: GraphicsWorkLayout,
		tokenOffset = 0,
		rowBase = 0,
		scalarIndex = 0,
		detailBase?: number,
		gradScalesOffset?: number,
		lossWeightsOffset?: number,
	): void {
		const { layers } = this.#context.architecture
		const batchSize = wl.readout.batch
		const statsOffset = BACKWARD_LIMITS.scalarWords
		const logprobsOffset = BACKWARD_LIMITS.scalarWords + batchSize * 3
		const weighted = gradScalesOffset !== undefined && lossWeightsOffset !== undefined ? 1 : 0

		for (const [t0, t1] of segments) {
			const hitStart = Math.max(t0, prompt - 1)
			const hitEnd = Math.min(t1, totalRows - 1)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			const segWeightBase = hitStart - (prompt - 1)
			const segDetailBase = detailBase === undefined ? undefined : detailBase + segWeightBase
			this.#copyEntryToWork(batch, layers, rowBase + hitStart, hitCount, wl.residual.input)
			this.#prepareReadoutNorm(batch, hitCount, wl)

			for (let batchStart = 0; batchStart < hitCount; batchStart += batchSize) {
				const chunkRows = Math.min(batchSize, hitCount - batchStart)
				const gsOff =
					weighted === 1 && gradScalesOffset !== undefined
						? gradScalesOffset + segWeightBase + batchStart
						: 0
				const lwOff =
					weighted === 1 && lossWeightsOffset !== undefined
						? lossWeightsOffset + segWeightBase + batchStart
						: 0
				this.#dispatchReadoutChunk(
					batch,
					chunkRows,
					batchStart,
					tokenOffset + hitStart + batchStart + 1,
					gradScale,
					wl,
					[
						{
							statsOffset,
							logprobsOffset,
							scalarIndex,
							rows: chunkRows,
							gradScalesOffset: gsOff,
							lossWeightsOffset: lwOff,
							weighted,
							...(segDetailBase === undefined ? {} : { detailOffset: segDetailBase + batchStart }),
						},
					],
					gsOff,
					lwOff,
					weighted,
				)
			}

			this.#finishReadoutNorm(batch, hitCount, wl)
			this.#copyWorkToDRes(batch, wl.residual.gradients.output, rowBase + hitStart, hitCount)
		}
	}

	// Runs unified final RMSNorm + strip-mined cross-entropy across arbitrary sparse target rows
	// gathered from blockEntry[layers] and scattered back to #dResidualBuf across B examples.
	#readoutBackwardSparse(
		batch: WGSLBatchInterface,
		packedTotal: number,
		activeRows: number,
		rowExample: readonly number[],
		rowDetailOffsets: readonly number[],
		gatherIndicesOffset: number,
		targetsOffset: number,
		scalarWeightsBase: number,
		wl: GraphicsWorkLayout,
	): void {
		if (activeRows <= 0) return
		const { dimension, layers } = this.#context.architecture
		const chunkLimit = Math.max(1, Math.min(wl.readout.batch, wl.segment))
		const statsBase = BACKWARD_LIMITS.scalarWords
		const logprobsBase = BACKWARD_LIMITS.scalarWords + wl.readout.batch * 3
		const state = this.#stateBinding()
		const tokensBinding: PassBinding = {
			buffer: 8,
			offset: 0,
			size: this.#tokensBuf.size,
		}
		const localLayer = layers % this.#blockEntryLayersPerBank
		const entryLayerByteStart = localLayer * this.#blockEntryLayerStrideBytes
		const entryLayerByteEnd = entryLayerByteStart + packedTotal * dimension * 4
		const [entryBinding, entryRelByteOff] = buildPassBinding(
			-1,
			entryLayerByteStart,
			entryLayerByteEnd,
			this.#limits,
		)
		this.#checkBufferBound(entryBinding.size, 'blockEntrySlice', true)
		const entryFloatOff = entryRelByteOff / 4
		const dResBinding: PassBinding | undefined =
			this.#dResidualBuf === undefined
				? undefined
				: { buffer: 9, offset: 0, size: this.#dResidualBuf.size }

		for (let rowStart = 0; rowStart < activeRows; rowStart += chunkLimit) {
			const chunkRows = Math.min(chunkLimit, activeRows - rowStart)
			this.#dispatchBackwardPass(
				batch,
				'rows',
				'gather',
				[entryBinding, tokensBinding, state],
				[entryFloatOff, wl.residual.input, gatherIndicesOffset + rowStart, chunkRows, dimension],
				computePassGroups(Math.ceil((chunkRows * dimension) / PASS_WORKGROUP), this.#limits),
			)
			this.#prepareReadoutNorm(batch, chunkRows, wl)

			const finalizeSlices: Array<{
				readonly statsOffset: number
				readonly logprobsOffset: number
				readonly scalarIndex: number
				rows: number
				readonly gradScalesOffset: number
				readonly lossWeightsOffset: number
				readonly weighted: number
				readonly detailOffset?: number
			}> = []
			for (let pos = rowStart; pos < rowStart + chunkRows; pos += 1) {
				const b = rowExample[pos] ?? 0
				const last = finalizeSlices[finalizeSlices.length - 1]
				if (last !== undefined && last.scalarIndex === 4 + b) {
					last.rows += 1
					continue
				}
				const rel = pos - rowStart
				const detailOff = rowDetailOffsets[pos] ?? -1
				finalizeSlices.push({
					statsOffset: statsBase + rel * 3,
					logprobsOffset: logprobsBase + rel,
					scalarIndex: 4 + b,
					rows: 1,
					gradScalesOffset: scalarWeightsBase + pos,
					lossWeightsOffset: scalarWeightsBase + activeRows + pos,
					weighted: 1,
					...(detailOff >= 0 ? { detailOffset: detailOff } : {}),
				})
			}

			this.#dispatchReadoutChunk(
				batch,
				chunkRows,
				0,
				targetsOffset + rowStart,
				0,
				wl,
				finalizeSlices,
				scalarWeightsBase + rowStart,
				scalarWeightsBase + activeRows + rowStart,
				1,
			)

			this.#finishReadoutNorm(batch, chunkRows, wl)
			if (dResBinding !== undefined) {
				this.#dispatchBackwardPass(
					batch,
					'rows',
					'scatter',
					[state, tokensBinding, dResBinding],
					[wl.residual.gradients.output, 0, gatherIndicesOffset + rowStart, chunkRows, dimension],
					computePassGroups(Math.ceil((chunkRows * dimension) / PASS_WORKGROUP), this.#limits),
				)
			}
		}
	}

	// Normalizes `count` readout residual rows into `wl.residual.normed` and zeroes `dNormed`.
	#prepareReadoutNorm(batch: WGSLBatchInterface, count: number, wl: GraphicsWorkLayout): void {
		const { dimension } = this.#context.architecture
		this.#normalizeForward(batch, {
			layer: undefined,
			target: 'output_norm',
			baseByteOffset: this.#weights.norm,
			source: wl.residual.input,
			sourceStride: dimension,
			sourcePitch: dimension,
			destination: wl.residual.normed,
			destinationStride: dimension,
			destinationPitch: dimension,
			count,
			heads: 1,
			width: dimension,
		})
		this.#scaleCopy(batch, {
			source: wl.residual.gradients.normed,
			sourceStride: dimension,
			destination: wl.residual.gradients.normed,
			destinationStride: dimension,
			count,
			width: dimension,
			scale: 0,
			accumulate: false,
		})
	}

	// Runs `output_norm` backward for `count` rows, writing `wl.residual.gradients.output`.
	#finishReadoutNorm(batch: WGSLBatchInterface, count: number, wl: GraphicsWorkLayout): void {
		const { dimension } = this.#context.architecture
		this.#normalizeBackward(batch, {
			layer: undefined,
			target: 'output_norm',
			baseByteOffset: this.#weights.norm,
			xOffset: wl.residual.input,
			dyOffset: wl.residual.gradients.normed,
			dxOffset: wl.residual.gradients.output,
			scalesOffset: wl.residual.scales,
			rows: count,
			width: dimension,
			accumulateDx: false,
		})
	}

	// Dispatches strip-mined readout forward + cross-entropy stats + finalize + grad/transpose/outer
	// for `chunkRows` rows beginning at `wl.residual.normed + batchStart * dimension`.
	#dispatchReadoutChunk(
		batch: WGSLBatchInterface,
		chunkRows: number,
		batchStart: number,
		targetStart: number,
		gradScale: number,
		wl: GraphicsWorkLayout,
		finalizeSlices: ReadonlyArray<{
			readonly statsOffset: number
			readonly logprobsOffset: number
			readonly scalarIndex: number
			readonly rows: number
			readonly gradScalesOffset: number
			readonly lossWeightsOffset: number
			readonly weighted: number
			readonly detailOffset?: number
		}>,
		gradScalesOffset: number,
		lossWeightsOffset: number,
		weighted: number,
	): void {
		const { dimension, vocabulary } = this.#context.architecture
		const state = this.#stateBinding()
		const outputSec = this.#resolveSectionSource(undefined, 'output')
		const tiedEmbSec =
			this.#weights.output === undefined && outputSec === undefined
				? this.#resolveSectionSource(undefined, 'token_embd')
				: undefined
		const readoutSec = outputSec ?? tiedEmbSec
		const readoutBase = this.#weights.output ?? this.#weights.embedding
		const { elements: blockElements, bytes: blockBytes } = GGUF_BLOCKS[readoutBase.format]
		const rowBytes = (dimension / blockElements) * blockBytes
		const stripWidth = wl.readout.strip
		const batchSize = wl.readout.batch
		const singleStrip = vocabulary <= stripWidth
		const { logit } = resolveArchitectureScales(this.#context.architecture)
		const inverse = logit === 1 ? 1 : 1 / logit
		const numStrips = Math.ceil(vocabulary / stripWidth)
		const statsOffset = BACKWARD_LIMITS.scalarWords
		const logprobsOffset = BACKWARD_LIMITS.scalarWords + batchSize * 3
		const peaksOffset = BACKWARD_LIMITS.scalarWords + batchSize * 4
		const useCache =
			!singleStrip &&
			!this.#context.strict &&
			this.#readoutCacheBuffer !== undefined &&
			this.#readoutCacheBytes >= batchSize * vocabulary * 4
		const lossBindings: readonly PassBinding[] = [
			state,
			{ buffer: 8, offset: 0, size: this.#tokensBuf.size },
			{ buffer: 6, offset: 0, size: this.#scalarBuf.size },
		]
		const lossCacheBindings: readonly PassBinding[] =
			useCache && this.#readoutCacheBuffer !== undefined
				? [
						...lossBindings,
						{
							buffer: 10,
							offset: 0,
							size: this.#readoutCacheBuffer.size,
						},
					]
				: lossBindings

		// Pass 1: online logsumexp across vocabulary strips (and store shifted f32 cache when active).
		for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
			const stripIndex = Math.floor(v0 / stripWidth)
			const vRows = Math.min(stripWidth, vocabulary - v0)
			this.#dispatchReadoutForward(
				batch,
				readoutSec,
				readoutBase,
				rowBytes,
				v0,
				vRows,
				wl.residual.normed + batchStart * dimension,
				wl.readout.logits,
				chunkRows,
			)
			this.#scaleRows(batch, wl.readout.logits, chunkRows, vRows, inverse)
			if (useCache) {
				this.#dispatchBackwardPass(
					batch,
					'lossCache',
					'stats',
					lossCacheBindings,
					[
						wl.readout.logits,
						targetStart,
						statsOffset,
						logprobsOffset,
						0,
						chunkRows,
						vRows,
						v0,
						v0 === 0 ? 1 : 0,
						readFloatBits(gradScale),
						vocabulary,
						peaksOffset,
						numStrips,
						stripIndex,
						gradScalesOffset,
						lossWeightsOffset,
						weighted,
					],
					computePassGroups(chunkRows, this.#limits),
				)
			} else {
				this.#dispatchBackwardPass(
					batch,
					'lossStrip',
					'stats',
					lossBindings,
					[
						wl.readout.logits,
						targetStart,
						statsOffset,
						logprobsOffset,
						0,
						chunkRows,
						vRows,
						v0,
						v0 === 0 ? 1 : 0,
						readFloatBits(gradScale),
						gradScalesOffset,
						lossWeightsOffset,
						weighted,
					],
					computePassGroups(chunkRows, this.#limits),
				)
			}
		}

		// Finalize per-example loss slices into #scalarBuf[scalarIndex].
		for (const slice of finalizeSlices) {
			this.#dispatchBackwardPass(
				batch,
				'lossStrip',
				'finalize',
				lossBindings,
				[
					wl.readout.logits,
					targetStart,
					slice.statsOffset,
					slice.logprobsOffset,
					slice.scalarIndex,
					slice.rows,
					stripWidth,
					0,
					0,
					readFloatBits(gradScale),
					slice.gradScalesOffset,
					slice.lossWeightsOffset,
					slice.weighted,
				],
				[1, 1, 1],
			)
			if (slice.detailOffset !== undefined && this.#logprobsBuf !== undefined && slice.rows > 0) {
				batch.copy(
					{
						buffer: this.#scalarBuf,
						offset: slice.logprobsOffset * 4,
					},
					{
						buffer: this.#logprobsBuf,
						offset: slice.detailOffset * 4,
					},
					slice.rows * 4,
				)
			}
		}

		// Pass 2: form dZ strip (from f32 readout cache or full f32 recompute) and accumulate dNormed += dZ @ W_out (+ dW_out if active).
		for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
			const stripIndex = Math.floor(v0 / stripWidth)
			const vRows = Math.min(stripWidth, vocabulary - v0)
			if (useCache) {
				this.#dispatchBackwardPass(
					batch,
					'lossCache',
					'grad',
					lossCacheBindings,
					[
						wl.readout.logits,
						targetStart,
						statsOffset,
						logprobsOffset,
						0,
						chunkRows,
						vRows,
						v0,
						0,
						readFloatBits(gradScale),
						vocabulary,
						peaksOffset,
						numStrips,
						stripIndex,
						gradScalesOffset,
						lossWeightsOffset,
						weighted,
					],
					computePassGroups(Math.ceil((chunkRows * vRows) / PASS_WORKGROUP), this.#limits),
				)
			} else {
				if (!singleStrip) {
					this.#dispatchReadoutForward(
						batch,
						readoutSec,
						readoutBase,
						rowBytes,
						v0,
						vRows,
						wl.residual.normed + batchStart * dimension,
						wl.readout.logits,
						chunkRows,
					)
					this.#scaleRows(batch, wl.readout.logits, chunkRows, vRows, inverse)
				}
				this.#dispatchBackwardPass(
					batch,
					'lossStrip',
					'grad',
					lossBindings,
					[
						wl.readout.logits,
						targetStart,
						statsOffset,
						logprobsOffset,
						0,
						chunkRows,
						vRows,
						v0,
						0,
						readFloatBits(gradScale),
						gradScalesOffset,
						lossWeightsOffset,
						weighted,
					],
					computePassGroups(Math.ceil((chunkRows * vRows) / PASS_WORKGROUP), this.#limits),
				)
			}
			this.#scaleRows(batch, wl.readout.logits, chunkRows, vRows, inverse)
			if (readoutSec === undefined && readoutBase.format === 'Q8_0') {
				this.#dispatchReadoutQ8Transpose(
					batch,
					readoutBase,
					v0,
					vRows,
					wl.readout.logits,
					wl.residual.gradients.normed + batchStart * dimension,
					chunkRows,
				)
			} else {
				const readoutBank =
					readoutSec === undefined ? this.#resolveBaseBank(readoutBase.offset) : undefined
				const transRun =
					readoutBank !== undefined
						? {
								offset: readoutBank[0] + v0 * rowBytes,
								format: readoutBase.format,
								rows: vRows,
							}
						: {
								offset: ((readoutSec?.offset ?? 0) + v0 * dimension) * 4,
								format: 'F32' as const,
								rows: vRows,
							}
				const transBuffer = readoutBank !== undefined ? readoutBank[1] : readoutSec?.buffer
				const transPasses = buildTransposePasses(this.#limits, state, transRun, {
					columns: dimension,
					count: chunkRows,
					source: { offset: wl.readout.logits, stride: vRows },
					destination: {
						offset: wl.residual.gradients.normed + batchStart * dimension,
						stride: dimension,
					},
					accumulate: true,
					...(transBuffer === undefined ? {} : { buffer: transBuffer }),
				})
				for (const pass of transPasses) this.#dispatchCorePass(batch, pass)
			}
			if (readoutSec?.active !== undefined) {
				this.#dispatchOuterChunked(batch, state, {
					activeOffset: readoutSec.active.offset + v0 * dimension,
					leftOffset: wl.readout.logits,
					leftStride: vRows,
					rightOffset: wl.residual.normed + batchStart * dimension,
					rightStride: dimension,
					rows: vRows,
					columns: dimension,
					count: chunkRows,
					scale: 1,
					accumulate: true,
				})
			}
		}
	}

	// Builds aligned repacked Q8_0 code and scale bindings for vocabulary rows [v0, v0 + vRows).
	#buildReadoutQ8Bindings(
		readoutBase: MatrixLayout,
		v0: number,
		vRows: number,
	): readonly [codes: PassBinding, scales: PassBinding, codesOffset: number, scalesOffset: number] {
		const { dimension } = this.#context.architecture
		const [baseOff, bufIdx] = this.#resolveBaseBank(readoutBase.offset)
		const codesStart = baseOff + v0 * dimension
		const scalesStart = baseOff + readoutBase.rows * dimension + v0 * (dimension / 16)
		const [codes, codesOffset] = buildPassBinding(
			bufIdx,
			codesStart,
			codesStart + vRows * dimension,
			this.#limits,
		)
		const [scales, scalesOffset] = buildPassBinding(
			bufIdx,
			scalesStart,
			scalesStart + vRows * (dimension / 16),
			this.#limits,
		)
		return [codes, scales, codesOffset, scalesOffset]
	}

	// Dispatches one repacked Q8_0 vocabulary strip transpose (`dNormed += dZ @ W_out`).
	#dispatchReadoutQ8Transpose(
		batch: WGSLBatchInterface,
		readoutBase: MatrixLayout,
		v0: number,
		vRows: number,
		logitsOffset: number,
		dNormedOffset: number,
		count: number,
	): void {
		const { dimension } = this.#context.architecture
		const [codes, scales, codesOffset, scalesOffset] = this.#buildReadoutQ8Bindings(
			readoutBase,
			v0,
			vRows,
		)
		const tiled = count >= PASS_GEMM_MIN
		const tileWidth = count >= PASS_GEMM_TILE ? PASS_TILE : PASS_GEMM_TILE
		this.#dispatchCorePass(batch, {
			program: 'transpose',
			format: 'Q8_0',
			bindings: [this.#stateBinding(), codes, scales],
			groups: tiled
				? [Math.ceil(dimension / tileWidth), Math.ceil(count / tileWidth), 1]
				: computePassGroups(Math.ceil((count * dimension) / PASS_WORKGROUP), this.#limits),
			parameters: [
				codesOffset,
				scalesOffset,
				vRows,
				dimension,
				logitsOffset,
				vRows,
				dNormedOffset,
				dimension,
				count,
				1,
			],
		})
	}

	// Dispatches one vocabulary strip readout forward matmul.
	#dispatchReadoutForward(
		batch: WGSLBatchInterface,
		readoutSec:
			| {
					readonly buffer: number
					readonly offset: number
					readonly active: GraphicsTrainSlot | undefined
			  }
			| undefined,
		readoutBase: MatrixLayout,
		rowBytes: number,
		v0: number,
		vRows: number,
		inputOffset: number,
		outputOffset: number,
		count: number,
	): void {
		const { dimension } = this.#context.architecture
		if (readoutSec === undefined && readoutBase.format === 'Q8_0') {
			const [codes, scales, codesOffset, scalesOffset] = this.#buildReadoutQ8Bindings(
				readoutBase,
				v0,
				vRows,
			)
			const largeTile = count >= PASS_GEMM_TILE
			const tiled = count >= PASS_GEMM_MIN
			const tileWidth = largeTile ? PASS_TILE : PASS_GEMM_TILE
			this.#dispatchCorePass(batch, {
				program: 'multiply',
				format: 'Q8_0',
				bindings: [this.#stateBinding(), codes, scales],
				groups: tiled
					? [Math.ceil(vRows / tileWidth), Math.ceil(count / tileWidth), 1]
					: computePassGroups(Math.ceil(vRows / PASS_DECODE), this.#limits),
				parameters: [
					codesOffset,
					scalesOffset,
					vRows,
					dimension,
					inputOffset,
					outputOffset,
					vRows,
					count,
				],
			})
			return
		}
		const readoutBank =
			readoutSec === undefined ? this.#resolveBaseBank(readoutBase.offset) : undefined
		const run =
			readoutBank !== undefined
				? {
						offset: readoutBank[0] + v0 * rowBytes,
						format: readoutBase.format,
						rows: vRows,
					}
				: {
						offset: ((readoutSec?.offset ?? 0) + v0 * dimension) * 4,
						format: 'F32' as const,
						rows: vRows,
					}
		const readoutBuffer = readoutBank !== undefined ? readoutBank[1] : readoutSec?.buffer
		const passes = buildMultiplyPasses(this.#limits, this.#stateBinding(), run, {
			columns: dimension,
			count,
			source: inputOffset,
			destination: { offset: outputOffset, stride: vRows },
			...(readoutBuffer === undefined ? {} : { buffer: readoutBuffer }),
		})
		for (const pass of passes) this.#dispatchCorePass(batch, pass)
	}

	// Runs one attention block backward across all segments in reverse order on GPU.
	#attentionBlockBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: AttentionLayout,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		seqLen: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
	): void {
		const { architecture } = this.#context
		const { family, dimension, queries, groups, head, rotary } = architecture
		const { gated, normed, interleaved } = ARCHITECTURE_FAMILIES[family]
		const qWidth = queries * head
		const keyed = (gated ? 2 : 1) * qWidth
		const span = groups * head
		const projection = computeProjection(architecture)
		const state = this.#stateBinding()
		const attnCache = this.#cachePlan?.attention.get(layer)
		const singleSegment = segments.length === 1
		const packedTotal = batchCount * seqLen
		const kvOnlyProj =
			!singleSegment &&
			block.projection.length === 3 &&
			block.projection[0]?.rows === keyed &&
			block.projection[1]?.rows === span &&
			block.projection[2]?.rows === span

		if (attnCache !== undefined) {
			this.#copyCacheToLayer(batch, attnCache.keys, wl.layer.keys, packedTotal * span)
			this.#copyCacheToLayer(batch, attnCache.values, wl.layer.values, packedTotal * span)
		} else {
			// Recompute full-layer K, V into #layerBuf (skipping wasted attn_q on multi-segment projections).
			for (const [t0, t1] of segments) {
				const segLen = t1 - t0
				const packedSeg = batchCount * segLen
				this.#copyEntryBatchToWork(batch, layer, t0, segLen, batchCount, seqLen, wl.residual.input)
				this.#normalizeForward(batch, {
					layer,
					target: 'attn_norm',
					baseByteOffset: block.attention,
					source: wl.residual.input,
					sourceStride: dimension,
					sourcePitch: dimension,
					destination: wl.residual.normed,
					destinationStride: dimension,
					destinationPitch: dimension,
					count: packedSeg,
					heads: 1,
					width: dimension,
				})
				if (kvOnlyProj && block.projection[1] !== undefined && block.projection[2] !== undefined) {
					this.#linearGroupForward(batch, {
						runs: [block.projection[1], block.projection[2]],
						columns: dimension,
						count: packedSeg,
						inputOffset: wl.residual.normed,
						outputOffset: wl.residual.projected + keyed,
						outputStride: projection,
						layer,
						slices: [
							{
								target: 'attn_k',
								start: 0,
								rows: span,
								offset: 0,
							},
							{
								target: 'attn_v',
								start: span,
								rows: span,
								offset: span,
							},
						],
						wl,
					})
				} else {
					this.#linearGroupForward(batch, {
						runs: block.projection,
						columns: dimension,
						count: packedSeg,
						inputOffset: wl.residual.normed,
						outputOffset: wl.residual.projected,
						outputStride: projection,
						layer,
						slices: [
							{
								target: 'attn_q',
								start: 0,
								rows: keyed,
								offset: 0,
							},
							{
								target: 'attn_k',
								start: keyed,
								rows: span,
								offset: keyed,
							},
							{
								target: 'attn_v',
								start: keyed + span,
								rows: span,
								offset: keyed + span,
							},
						],
						wl,
					})
				}
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedSeg,
						width: span,
						source: {
							offset: wl.residual.projected + keyed,
							stride: projection,
						},
						destination: {
							offset: wl.attention.keys.raw,
							stride: span,
						},
					}),
				)
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedSeg,
						width: span,
						source: {
							offset: wl.residual.projected + keyed + span,
							stride: projection,
						},
						destination: {
							offset: wl.attention.values.segment,
							stride: span,
						},
					}),
				)
				if (normed) {
					this.#normalizeForward(batch, {
						layer,
						target: 'attn_k_norm',
						baseByteOffset: block.key ?? 0,
						source: wl.attention.keys.raw,
						sourceStride: span,
						sourcePitch: head,
						destination: wl.attention.keys.raw,
						destinationStride: span,
						destinationPitch: head,
						count: packedSeg,
						heads: groups,
						width: head,
					})
				}
				this.#dispatchRotate(batch, state, {
					base: wl.attention.keys.raw,
					stride: span,
					heads: groups,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					batchCount,
					batchStride: segLen * span,
				})
				this.#copyWorkBatchToLayer(
					batch,
					wl.attention.keys.raw,
					wl.layer.keys,
					span,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				this.#copyWorkBatchToLayer(
					batch,
					wl.attention.values.segment,
					wl.layer.values,
					span,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
			}
		}
		if (this.#layerGradBuf !== undefined) {
			batch.clear(this.#layerGradBuf, 0, this.#layerGradBuf.size)
		}

		// Reverse segment sweep.
		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			const [t0, t1] = seg
			const segLen = t1 - t0
			const packedCount = batchCount * segLen
			const outInput = gated ? wl.attention.queries.gradients.rotated : wl.attention.output

			if (attnCache !== undefined) {
				this.#copyEntryBatchToWork(batch, layer, t0, segLen, batchCount, seqLen, wl.residual.input)
				this.#copyDResBatchToWork(
					batch,
					t0,
					segLen,
					batchCount,
					seqLen,
					wl.residual.gradients.output,
				)
				this.#copyCacheBatchToWork(
					batch,
					attnCache.qRot,
					wl.attention.queries.rotated,
					qWidth,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				this.#copyCacheBatchToWork(
					batch,
					attnCache.attended,
					wl.attention.output,
					qWidth,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				this.#copyCacheBatchToWork(
					batch,
					attnCache.maxima,
					wl.attention.maxima,
					queries,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				this.#copyCacheBatchToWork(
					batch,
					attnCache.denominators,
					wl.attention.denominators,
					queries,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				this.#copyCacheBatchToWork(
					batch,
					attnCache.xMid,
					wl.residual.middle,
					dimension,
					t0,
					segLen,
					batchCount,
					seqLen,
				)
				if (normed && attnCache.qPreNorm !== undefined && attnCache.kPreNorm !== undefined) {
					this.#copyCacheBatchToWork(
						batch,
						attnCache.qPreNorm,
						wl.attention.queries.raw,
						qWidth,
						t0,
						segLen,
						batchCount,
						seqLen,
					)
					this.#copyCacheBatchToWork(
						batch,
						attnCache.kPreNorm,
						wl.attention.keys.raw,
						span,
						t0,
						segLen,
						batchCount,
						seqLen,
					)
				}
				if (gated && attnCache.projected !== undefined) {
					this.#copyCacheBatchToWork(
						batch,
						attnCache.projected,
						wl.residual.projected,
						projection,
						t0,
						segLen,
						batchCount,
						seqLen,
					)
				}
				if (gated) {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: qWidth,
							source: {
								offset: wl.attention.output,
								stride: qWidth,
							},
							destination: {
								offset: wl.attention.queries.gradients.rotated,
								stride: qWidth,
							},
						}),
					)
					this.#dispatchCorePass(
						batch,
						buildSigmoidPass(this.#limits, state, {
							width: qWidth,
							count: packedCount,
							source: {
								offset: wl.residual.projected + head,
								stride: projection,
								span: head,
								pitch: 2 * head,
							},
							destination: {
								offset: wl.attention.gradients.gate,
								stride: qWidth,
							},
						}),
					)
					this.#dispatchCorePass(batch, {
						program: 'scale',
						bindings: [state],
						groups: computePassGroups(
							Math.ceil((packedCount * qWidth) / PASS_WORKGROUP),
							this.#limits,
						),
						parameters: [
							wl.attention.queries.gradients.rotated,
							wl.attention.gradients.gate,
							packedCount * qWidth,
						],
					})
				}
			} else {
				this.#copyDResBatchToWork(
					batch,
					t0,
					segLen,
					batchCount,
					seqLen,
					wl.residual.gradients.output,
				)
				if (!singleSegment) {
					this.#copyEntryBatchToWork(
						batch,
						layer,
						t0,
						segLen,
						batchCount,
						seqLen,
						wl.residual.input,
					)
					this.#normalizeForward(batch, {
						layer,
						target: 'attn_norm',
						baseByteOffset: block.attention,
						source: wl.residual.input,
						sourceStride: dimension,
						sourcePitch: dimension,
						destination: wl.residual.normed,
						destinationStride: dimension,
						destinationPitch: dimension,
						count: packedCount,
						heads: 1,
						width: dimension,
					})
					this.#linearGroupForward(batch, {
						runs: block.projection,
						columns: dimension,
						count: packedCount,
						inputOffset: wl.residual.normed,
						outputOffset: wl.residual.projected,
						outputStride: projection,
						layer,
						slices: [
							{
								target: 'attn_q',
								start: 0,
								rows: keyed,
								offset: 0,
							},
							{
								target: 'attn_k',
								start: keyed,
								rows: span,
								offset: keyed,
							},
							{
								target: 'attn_v',
								start: keyed + span,
								rows: span,
								offset: keyed + span,
							},
						],
						wl,
					})
				}
				if (gated) {
					for (let h = 0; h < queries; h += 1) {
						this.#dispatchCorePass(
							batch,
							buildCopyPass(this.#limits, state, {
								count: packedCount,
								width: head,
								source: {
									offset: wl.residual.projected + 2 * h * head,
									stride: projection,
								},
								destination: {
									offset: wl.attention.queries.raw + h * head,
									stride: qWidth,
								},
							}),
						)
					}
				} else {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: qWidth,
							source: {
								offset: wl.residual.projected,
								stride: projection,
							},
							destination: {
								offset: wl.attention.queries.raw,
								stride: qWidth,
							},
						}),
					)
				}
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: span,
						source: {
							offset: wl.residual.projected + keyed,
							stride: projection,
						},
						destination: {
							offset: wl.attention.keys.raw,
							stride: span,
						},
					}),
				)
				if (normed) {
					this.#normalizeForward(batch, {
						layer,
						target: 'attn_q_norm',
						baseByteOffset: block.query ?? 0,
						source: wl.attention.queries.raw,
						sourceStride: qWidth,
						sourcePitch: head,
						destination: wl.attention.queries.rotated,
						destinationStride: qWidth,
						destinationPitch: head,
						count: packedCount,
						heads: queries,
						width: head,
					})
				} else {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: qWidth,
							source: {
								offset: wl.attention.queries.raw,
								stride: qWidth,
							},
							destination: {
								offset: wl.attention.queries.rotated,
								stride: qWidth,
							},
						}),
					)
				}
				this.#dispatchRotate(batch, state, {
					base: wl.attention.queries.rotated,
					stride: qWidth,
					heads: queries,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					batchCount,
					batchStride: segLen * qWidth,
				})
				const useFwdFast = !this.#context.strict && head <= 16
				const useFwdFast64 = this.#useAttendFast64(head)
				const fwdEntry = useFwdFast ? 'fwdStatsFast' : useFwdFast64 ? 'fwdStatsFast64' : 'fwdStats'
				const fwdRows = useFwdFast
					? 128
					: useFwdFast64
						? this.#attendFast64Rows(head)
						: this.#attendRowsPerGroup(head)
				this.#dispatchBackwardPass(
					batch,
					'attendBwd',
					fwdEntry,
					[state, this.#layerBinding()],
					[
						wl.attention.queries.rotated,
						wl.layer.keys,
						wl.layer.values,
						wl.attention.output,
						wl.attention.maxima,
						wl.attention.denominators,
						wl.attention.gradients.output,
						wl.attention.queries.gradients.rotated,
						wl.layer.gradients.keys,
						wl.layer.gradients.values,
						t0,
						segLen,
						seqLen,
						queries,
						groups,
						head,
						readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
						wl.attention.deltas,
						batchCount,
					],
					computePassGroups(Math.ceil(segLen / fwdRows) * queries * batchCount, this.#limits),
				)
				if (gated) {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: qWidth,
							source: {
								offset: wl.attention.output,
								stride: qWidth,
							},
							destination: {
								offset: wl.attention.queries.gradients.rotated,
								stride: qWidth,
							},
						}),
					)
					this.#dispatchCorePass(
						batch,
						buildSigmoidPass(this.#limits, state, {
							width: qWidth,
							count: packedCount,
							source: {
								offset: wl.residual.projected + head,
								stride: projection,
								span: head,
								pitch: 2 * head,
							},
							destination: {
								offset: wl.attention.gradients.gate,
								stride: qWidth,
							},
						}),
					)
					this.#dispatchCorePass(batch, {
						program: 'scale',
						bindings: [state],
						groups: computePassGroups(
							Math.ceil((packedCount * qWidth) / PASS_WORKGROUP),
							this.#limits,
						),
						parameters: [
							wl.attention.queries.gradients.rotated,
							wl.attention.gradients.gate,
							packedCount * qWidth,
						],
					})
				}
				this.#linearGroupForward(batch, {
					runs: [block.output],
					columns: qWidth,
					count: packedCount,
					inputOffset: outInput,
					outputOffset: wl.residual.middle,
					outputStride: dimension,
					layer,
					slices: [
						{
							target: 'attn_output',
							start: 0,
							rows: dimension,
							offset: 0,
						},
					],
					wl,
				})
				this.#scaleRows(
					batch,
					wl.residual.middle,
					packedCount,
					dimension,
					resolveArchitectureScales(architecture).residual,
				)
				this.#dispatchCorePass(
					batch,
					buildAddPass(this.#limits, state, {
						base: wl.residual.middle,
						source: wl.residual.input,
						length: packedCount * dimension,
					}),
				)
			}

			// FFN backward: (xMid, dOut) -> dXMid (overwrites xNormed, gated, product, dNormed)
			this.#feedBackward(batch, layer, block, t0, segLen, wl, batchCount, seqLen)

			// Backward through attn_output -> dAttended (or dGatedAttended)
			this.#linearGroupBackward(batch, {
				runs: [block.output],
				columns: qWidth,
				count: packedCount,
				xOffset: outInput,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.middle, packedCount, wl),
				dyStride: dimension,
				dxOffset: wl.attention.gradients.output,
				layer,
				slices: [
					{
						target: 'attn_output',
						start: 0,
						rows: dimension,
						offset: 0,
					},
				],
				wl,
			})
			if (gated) {
				// gateBwd reads pre-gate attended (wl.attention.output), rawGate (wl.residual.projected), dy (wl.attention.gradients.output)
				// writes dAttended (wl.attention.queries.gradients.raw) and dGateRaw (wl.attention.gradients.gate)
				this.#dispatchBackwardPass(
					batch,
					'gateBwd',
					'main',
					[state],
					[
						wl.attention.output,
						wl.residual.projected,
						projection,
						head,
						queries,
						wl.attention.gradients.output,
						wl.attention.queries.gradients.raw,
						wl.attention.gradients.gate,
						packedCount,
					],
					computePassGroups(Math.ceil((packedCount * qWidth) / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: qWidth,
						source: {
							offset: wl.attention.queries.gradients.raw,
							stride: qWidth,
						},
						destination: {
							offset: wl.attention.gradients.output,
							stride: qWidth,
						},
					}),
				)
			}

			// Attention backward: prepDelta -> statsD, bwdQ -> wl.attention.queries.gradients.rotated, bwdKV -> accumulates into layerDK[0..t1], layerDV[0..t1]
			const attendParams = [
				wl.attention.queries.rotated,
				wl.layer.keys,
				wl.layer.values,
				wl.attention.output,
				wl.attention.maxima,
				wl.attention.denominators,
				wl.attention.gradients.output,
				wl.attention.queries.gradients.rotated,
				wl.layer.gradients.keys,
				wl.layer.gradients.values,
				t0,
				segLen,
				seqLen,
				queries,
				groups,
				head,
				readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
				wl.attention.deltas,
				batchCount,
			]
			const usePrepFast = !this.#context.strict && head >= 4 && head % 4 === 0 && head <= 64
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				usePrepFast ? 'prepDeltaFast' : 'prepDelta',
				[state],
				attendParams,
				computePassGroups(
					usePrepFast ? Math.ceil((packedCount * queries) / 16) : packedCount * queries,
					this.#limits,
				),
			)
			const attendRows = this.#attendRowsPerGroup(head, true)
			const useBwdQFast = this.#useAttendBwdQFast(head, segLen, queries, batchCount)
			const useFast64 = this.#useAttendFast64(head)
			const bwdQEntry = useBwdQFast ? 'bwdQFast' : useFast64 ? 'bwdQFast64' : 'bwdQ'
			const bwdQRows = useBwdQFast ? 128 : useFast64 ? this.#attendFast64Rows(head) : attendRows
			const layerBinding = this.#layerBinding()
			const layerGradBinding = this.#layerGradBinding()
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				bwdQEntry,
				[state, layerBinding],
				attendParams,
				computePassGroups(Math.ceil(segLen / bwdQRows) * queries * batchCount, this.#limits),
			)
			const useBwdKVFast = !this.#context.strict && head <= 16
			const bwdKVEntry = useBwdKVFast ? 'bwdKVFast' : useFast64 ? 'bwdKVFast64' : 'bwdKV'
			const bwdKVRows = useFast64 ? this.#attendFast64Rows(head) : attendRows
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				bwdKVEntry,
				[state, layerBinding, layerGradBinding],
				attendParams,
				computePassGroups(
					Math.ceil(Math.min(seqLen, t0 + segLen) / bwdKVRows) * groups * batchCount,
					this.#limits,
				),
			)

			// Copy accumulated layerDK[t0..t1], layerDV[t0..t1] from #layerGradBuf into segment-packed #workBuf.
			this.#copyLayerGradBatchToWork(
				batch,
				wl.layer.gradients.keys,
				wl.attention.keys.gradients.segment,
				span,
				t0,
				segLen,
				batchCount,
				seqLen,
			)
			this.#copyLayerGradBatchToWork(
				batch,
				wl.layer.gradients.values,
				wl.attention.values.gradient,
				span,
				t0,
				segLen,
				batchCount,
				seqLen,
			)

			// Inverse RoPE on dQ and dKSeg
			this.#dispatchRotate(batch, state, {
				base: wl.attention.queries.gradients.rotated,
				stride: qWidth,
				heads: queries,
				pitch: head,
				pairs: rotary / 2,
				interleaved,
				past: t0,
				count: segLen,
				mode: 'inverse',
				batchCount,
				batchStride: segLen * qWidth,
			})
			this.#dispatchRotate(batch, state, {
				base: wl.attention.keys.gradients.segment,
				stride: span,
				heads: groups,
				pitch: head,
				pairs: rotary / 2,
				interleaved,
				past: t0,
				count: segLen,
				mode: 'inverse',
				batchCount,
				batchStride: segLen * span,
			})

			const qSecBwd = this.#resolveSectionSource(layer, 'attn_q')
			const kSecBwd = this.#resolveSectionSource(layer, 'attn_k')
			const vSecBwd = this.#resolveSectionSource(layer, 'attn_v')
			const coalesceQkvBwd =
				!this.#context.strict &&
				!gated &&
				qSecBwd !== undefined &&
				kSecBwd !== undefined &&
				vSecBwd !== undefined &&
				qSecBwd.buffer === kSecBwd.buffer &&
				kSecBwd.buffer === vSecBwd.buffer &&
				qSecBwd.offset + keyed * dimension === kSecBwd.offset &&
				kSecBwd.offset + span * dimension === vSecBwd.offset
			const directQkv =
				!gated &&
				!coalesceQkvBwd &&
				(block.projection.length === 3 ||
					(qSecBwd !== undefined && kSecBwd !== undefined && vSecBwd !== undefined))
			// Backward through attn_q_norm & attn_k_norm if normed
			if (normed) {
				this.#normalizeBackward(batch, {
					layer,
					target: 'attn_q_norm',
					baseByteOffset: block.query ?? 0,
					xOffset: wl.attention.queries.raw,
					dyOffset: wl.attention.queries.gradients.rotated,
					dxOffset: wl.attention.queries.gradients.raw,
					scalesOffset: wl.residual.scales,
					rows: packedCount * queries,
					width: head,
					accumulateDx: false,
				})
				this.#normalizeBackward(batch, {
					layer,
					target: 'attn_k_norm',
					baseByteOffset: block.key ?? 0,
					xOffset: wl.attention.keys.raw,
					dyOffset: wl.attention.keys.gradients.segment,
					dxOffset: wl.attention.keys.gradients.raw,
					scalesOffset: wl.residual.scales,
					rows: packedCount * groups,
					width: head,
					accumulateDx: false,
				})
			}
			const dQSrc = normed
				? wl.attention.queries.gradients.raw
				: wl.attention.queries.gradients.rotated
			const dKSrc = normed ? wl.attention.keys.gradients.raw : wl.attention.keys.gradients.segment

			// Pack [dQ_or_interleaved(dQPre, dGateRaw), dKPre, dVSeg] into dProjected when fused/gated
			if (gated) {
				for (let h = 0; h < queries; h += 1) {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: head,
							source: {
								offset: dQSrc + h * head,
								stride: qWidth,
							},
							destination: {
								offset: wl.residual.gradients.projected + 2 * h * head,
								stride: projection,
							},
						}),
					)
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: packedCount,
							width: head,
							source: {
								offset: wl.attention.gradients.gate + h * head,
								stride: qWidth,
							},
							destination: {
								offset: wl.residual.gradients.projected + (2 * h + 1) * head,
								stride: projection,
							},
						}),
					)
				}
			} else if (!directQkv) {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: qWidth,
						source: { offset: dQSrc, stride: qWidth },
						destination: {
							offset: wl.residual.gradients.projected,
							stride: projection,
						},
					}),
				)
			}
			if (!directQkv) {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: span,
						source: { offset: dKSrc, stride: span },
						destination: {
							offset: wl.residual.gradients.projected + keyed,
							stride: projection,
						},
					}),
				)
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: packedCount,
						width: span,
						source: {
							offset: wl.attention.values.gradient,
							stride: span,
						},
						destination: {
							offset: wl.residual.gradients.projected + keyed + span,
							stride: projection,
						},
					}),
				)
			}

			// Recompute xNormed = attn_norm(xSeg) (feedBackward reused wl.residual.normed)
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_norm',
				baseByteOffset: block.attention,
				source: wl.residual.input,
				sourceStride: dimension,
				sourcePitch: dimension,
				destination: wl.residual.normed,
				destinationStride: dimension,
				destinationPitch: dimension,
				count: packedCount,
				heads: 1,
				width: dimension,
			})
			// Backward through Q/K/V projections -> dNormed
			this.#linearGroupBackward(batch, {
				runs: block.projection,
				columns: dimension,
				count: packedCount,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.projected,
				dyStride: projection,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: directQkv
					? [
							{
								target: 'attn_q',
								start: 0,
								rows: keyed,
								offset: 0,
								source: { offset: dQSrc, stride: qWidth },
							},
							{
								target: 'attn_k',
								start: keyed,
								rows: span,
								offset: keyed,
								source: { offset: dKSrc, stride: span },
							},
							{
								target: 'attn_v',
								start: keyed + span,
								rows: span,
								offset: keyed + span,
								source: {
									offset: wl.attention.values.gradient,
									stride: span,
								},
							},
						]
					: [
							{
								target: 'attn_q',
								start: 0,
								rows: keyed,
								offset: 0,
							},
							{
								target: 'attn_k',
								start: keyed,
								rows: span,
								offset: keyed,
							},
							{
								target: 'attn_v',
								start: keyed + span,
								rows: span,
								offset: keyed + span,
							},
						],
				wl,
			})
			// Accumulate attn_norm backward into dXMid and store back to #dResidualBuf
			this.#normalizeBackward(batch, {
				layer,
				target: 'attn_norm',
				baseByteOffset: block.attention,
				xOffset: wl.residual.input,
				dyOffset: wl.residual.gradients.normed,
				dxOffset: wl.residual.gradients.middle,
				scalesOffset: wl.residual.scales,
				rows: packedCount,
				width: dimension,
				accumulateDx: true,
			})
			this.#copyWorkToDResBatch(batch, wl.residual.gradients.middle, t0, segLen, batchCount, seqLen)
		}
	}

	// Runs one DeltaNet block backward in reverse segment order across `batchCount` packed sequences with exact per-sequence dS and dsFuture handoffs.
	#deltaBlockBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: DeltaLayout,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		deltaLayerOrd: number,
		deltaBoundStride: number,
		wl: GraphicsWorkLayout,
		batchCount = 1,
		seqLen = segments.at(-1)?.[1] ?? 0,
	): void {
		const { architecture } = this.#context
		const { dimension, epsilon, delta } = architecture
		if (delta === undefined) return
		const { keys, values, head } = delta
		const channels = computeChannels(delta)
		const inner = values * head
		const qkWidth = keys * head
		const stride = computeDeltaProjection(delta)
		const winLen = (CONVOLUTION_TAPS - 1) * channels
		const matLen = values * head * head
		const state = this.#stateBinding()

		// Zero reverse-time dState[0..B-1] and dsFuture[0..B-1] before the last segment.
		this.#zeroWorkRange(batch, wl.delta.recurrence.state, batchCount * matLen)
		this.#zeroWorkRange(batch, wl.delta.convolution.carry, batchCount * winLen)

		const convSec = this.#resolveSectionSource(layer, 'ssm_conv1d')
		const [tapBinding, tapWordOff] = this.#resolveWordSource(
			convSec,
			block.taps,
			CONVOLUTION_TAPS * channels,
		)
		const biasSec = this.#resolveSectionSource(layer, 'ssm_dt')
		const factorSec = this.#resolveSectionSource(layer, 'ssm_a')
		const [biasBinding, biasWordOff] = this.#resolveWordSource(biasSec, block.bias, values)
		const [factorBinding, factorWordOff] = this.#resolveWordSource(factorSec, block.decay, values)
		const wyScratchOff =
			wl.delta.recurrence.trajectory + this.#deltaBatchCapacity * this.#deltaTrajSlotFloats
		const scaleBits = readFloatBits(1 / Math.sqrt(head))

		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			const [t0, t1] = seg
			const segLen = t1 - t0
			const packedSeg = batchCount * segLen

			// Load segment inputs, boundary convWin[0..B-1], and upstream dOut across all packed examples.
			this.#copyEntryBatchToWork(batch, layer, t0, segLen, batchCount, seqLen, wl.residual.input)
			this.#copyDResBatchToWork(batch, t0, segLen, batchCount, seqLen, wl.residual.gradients.output)
			for (let b = 0; b < batchCount; b += 1) {
				const boundFloatOff =
					((deltaLayerOrd * batchCount + b) * segments.length + s) * deltaBoundStride
				this.#copyBoundsToWork(
					batch,
					boundFloatOff,
					wl.delta.convolution.window + b * winLen,
					winLen,
				)
			}

			// Recompute packed forward from segment boundary.
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_norm',
				baseByteOffset: block.delta,
				source: wl.residual.input,
				sourceStride: dimension,
				sourcePitch: dimension,
				destination: wl.residual.normed,
				destinationStride: dimension,
				destinationPitch: dimension,
				count: packedSeg,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupForward(batch, {
				runs: block.projection,
				columns: dimension,
				count: packedSeg,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.projected,
				outputStride: stride,
				layer,
				slices: [
					{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
					{
						target: 'attn_gate',
						start: channels,
						rows: inner,
						offset: channels,
					},
					{
						target: 'ssm_beta',
						start: channels + inner,
						rows: values,
						offset: channels + inner,
					},
					{
						target: 'ssm_alpha',
						start: channels + inner + values,
						rows: values,
						offset: channels + inner + values,
					},
				],
				wl,
			})
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: channels,
					source: { offset: wl.residual.projected, stride },
					destination: {
						offset: wl.delta.convolution.input,
						stride: channels,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.residual.projected + channels,
						stride,
					},
					destination: {
						offset: wl.delta.gates.output,
						stride: inner,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: values,
					source: {
						offset: wl.residual.projected + channels + inner,
						stride,
					},
					destination: {
						offset: wl.delta.gates.beta,
						stride: values,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: values,
					source: {
						offset: wl.residual.projected + channels + inner + values,
						stride,
					},
					destination: {
						offset: wl.delta.gates.alpha,
						stride: values,
					},
				}),
			)
			// Convolve forward per sequence -> convSum and postConv (post-SiLU, pre-unit)
			for (let b = 0; b < batchCount; b += 1) {
				const tokBase = b * segLen
				this.#dispatchBackwardPass(
					batch,
					'convolveBwd',
					'fwd',
					[state, tapBinding, this.#gradHeadBinding()],
					[
						wl.delta.convolution.input + tokBase * channels,
						wl.delta.convolution.sum + tokBase * channels,
						wl.delta.convolution.window + b * winLen,
						wl.delta.convolution.gradient + tokBase * channels,
						wl.delta.convolution.carry + b * winLen,
						wl.delta.convolution.output + tokBase * channels,
						tapWordOff,
						0,
						segLen,
						channels,
						0,
					],
					computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
				)
			}
			// Copy pre-unit Q/K from postConv into qkUnit, then unit-normalize qkUnit in place across packed rows
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: 2 * qkWidth,
					source: {
						offset: wl.delta.convolution.output,
						stride: channels,
					},
					destination: {
						offset: wl.delta.unit.values,
						stride: 2 * qkWidth,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildUnitPass(this.#limits, state, {
					base: wl.delta.unit.values,
					stride: 2 * qkWidth,
					rows: 2 * keys,
					width: head,
					count: packedSeg,
					epsilon,
				}),
			)
			// Pack compact q (dQkUnit), k (dQkUnit + packedSeg*qkWidth), v (dPostConv) for deltaRecurBwd
			const qOff = wl.delta.unit.gradient
			const kOff = wl.delta.unit.gradient + packedSeg * qkWidth
			const vOff = wl.delta.convolution.gradient
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: qkWidth,
					source: {
						offset: wl.delta.unit.values,
						stride: 2 * qkWidth,
					},
					destination: { offset: qOff, stride: qkWidth },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: qkWidth,
					source: {
						offset: wl.delta.unit.values + qkWidth,
						stride: 2 * qkWidth,
					},
					destination: { offset: kOff, stride: qkWidth },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.delta.convolution.output + 2 * qkWidth,
						stride: channels,
					},
					destination: { offset: vOff, stride: inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildSigmoidPass(this.#limits, state, {
					width: values,
					count: packedSeg,
					source: {
						offset: wl.delta.gates.beta,
						stride: values,
						span: values,
						pitch: values,
					},
					destination: {
						offset: wl.delta.gates.beta,
						stride: values,
					},
				}),
			)
			this.#dispatchDeltaLogDecay(
				batch,
				state,
				layer,
				block,
				wl.delta.gates.alpha,
				wl.delta.gates.decay,
				packedSeg,
				values,
			)
			for (let b = 0; b < batchCount; b += 1) {
				const trajBase = wl.delta.recurrence.trajectory + b * this.#deltaTrajSlotFloats
				const boundFloatOff =
					((deltaLayerOrd * batchCount + b) * segments.length + s) * deltaBoundStride
				this.#copyBoundsToWork(batch, boundFloatOff + winLen, trajBase, matLen)
			}
			const wyChunks = Math.ceil(segLen / DELTA_WY_CHUNK)
			const reuseAllChunks = this.#deltaWyScratchSlots >= batchCount * wyChunks
			this.#dispatchDeltaWYForward(batch, {
				state,
				qOffset: qOff,
				kOffset: kOff,
				vOffset: vOff,
				betaOffset: wl.delta.gates.beta,
				logOffset: wl.delta.gates.decay,
				stateBase: wl.delta.recurrence.trajectory,
				scratchOffset: wyScratchOff,
				outOffset: wl.delta.recurrence.output,
				count: segLen,
				keys,
				values,
				head,
				scaleBits,
				writeEndState: false,
				batchCount,
				rowStride: segLen,
				stateStride: this.#deltaTrajSlotFloats,
				scratchStride: this.#deltaWyScratchFloats,
				reuseAllChunks,
			})
			this.#normalizeForward(batch, {
				layer,
				target: 'ssm_norm',
				baseByteOffset: block.norm,
				source: wl.delta.recurrence.output,
				sourceStride: inner,
				sourcePitch: head,
				destination: wl.delta.normed.output,
				destinationStride: inner,
				destinationPitch: head,
				count: packedSeg,
				heads: values,
				width: head,
			})
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: { offset: wl.delta.gates.output, stride: inner },
					destination: {
						offset: wl.residual.gated,
						stride: 2 * inner,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: { offset: wl.delta.normed.output, stride: inner },
					destination: {
						offset: wl.residual.gated + inner,
						stride: 2 * inner,
					},
				}),
			)
			this.#dispatchGate(batch, state, wl.residual.gated, wl.residual.product, inner, packedSeg)
			this.#linearGroupForward(batch, {
				runs: [block.output],
				columns: inner,
				count: packedSeg,
				inputOffset: wl.residual.product,
				outputOffset: wl.residual.middle,
				outputStride: dimension,
				layer,
				slices: [{ target: 'ssm_out', start: 0, rows: dimension, offset: 0 }],
				wl,
			})
			this.#scaleRows(
				batch,
				wl.residual.middle,
				packedSeg,
				dimension,
				resolveArchitectureScales(architecture).residual,
			)
			this.#dispatchCorePass(
				batch,
				buildAddPass(this.#limits, state, {
					base: wl.residual.middle,
					source: wl.residual.input,
					length: packedSeg * dimension,
				}),
			)

			// FFN backward: (xMid, dOut) -> dXMid
			this.#feedBackward(batch, layer, block, t0, segLen, wl, batchCount, seqLen)

			// Rebuild gated = [zGate, ssmNormed] and product = SiLU(zGate) * ssmNormed (feedBackward reused gated/product!)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: { offset: wl.delta.gates.output, stride: inner },
					destination: {
						offset: wl.residual.gated,
						stride: 2 * inner,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: { offset: wl.delta.normed.output, stride: inner },
					destination: {
						offset: wl.residual.gated + inner,
						stride: 2 * inner,
					},
				}),
			)
			this.#dispatchGate(batch, state, wl.residual.gated, wl.residual.product, inner, packedSeg)

			// Backward through ssm_out -> dProduct
			this.#linearGroupBackward(batch, {
				runs: [block.output],
				columns: inner,
				count: packedSeg,
				xOffset: wl.residual.product,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.middle, packedSeg, wl),
				dyStride: dimension,
				dxOffset: wl.residual.gradients.product,
				layer,
				slices: [{ target: 'ssm_out', start: 0, rows: dimension, offset: 0 }],
				wl,
			})
			// Backward through SiLU(zGate) * ssmNormed -> dGated = [dZGate, dSsmNormed]
			this.#dispatchSwigluBackward(
				batch,
				state,
				wl.residual.gated,
				wl.residual.gradients.product,
				wl.residual.gradients.gated,
				inner,
				packedSeg,
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.residual.gradients.gated,
						stride: 2 * inner,
					},
					destination: {
						offset: wl.delta.gates.gradients.output,
						stride: inner,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.residual.gradients.gated + inner,
						stride: 2 * inner,
					},
					destination: {
						offset: wl.delta.normed.gradient,
						stride: inner,
					},
				}),
			)
			// Backward through ssm_norm -> dRecurOut
			this.#normalizeBackward(batch, {
				layer,
				target: 'ssm_norm',
				baseByteOffset: block.norm,
				xOffset: wl.delta.recurrence.output,
				dyOffset: wl.delta.normed.gradient,
				dxOffset: wl.delta.recurrence.gradients.output,
				scalesOffset: wl.residual.scales,
				rows: packedSeg * values,
				width: head,
				accumulateDx: false,
			})
			// Backward through Difference-Form Compact WY DeltaNet recurrence across all sequences (updates dState[0..B-1] in place!)
			this.#dispatchDeltaWYBackward(batch, {
				state,
				qOffset: qOff,
				kOffset: kOff,
				vOffset: vOff,
				betaOffset: wl.delta.gates.beta,
				logOffset: wl.delta.gates.decay,
				stateBase: wl.delta.recurrence.trajectory,
				scratchOffset: wyScratchOff,
				dOutOffset: wl.delta.recurrence.gradients.output,
				dStateOffset: wl.delta.recurrence.state,
				dqHeadOffset: wl.delta.recurrence.gradients.queries,
				dkHeadOffset: wl.delta.recurrence.gradients.keys,
				dvOffset: wl.delta.recurrence.gradients.values,
				dBetaOffset: wl.delta.gates.gradients.beta,
				dLogOffset: wl.delta.gates.gradients.decay,
				count: segLen,
				keys,
				values,
				head,
				scaleBits,
				batchCount,
				rowStride: segLen,
				stateStride: this.#deltaTrajSlotFloats,
				scratchStride: this.#deltaWyScratchFloats,
				reuseAllChunks,
			})
			// Backward through unit-normalization of Q and K across all packed rows
			// Write dPreUnit Q into wl.delta.convolution.gradient[0..qkWidth], dPreUnit K into wl.delta.convolution.gradient[qkWidth..2*qkWidth], dV into wl.delta.convolution.gradient[2*qkWidth..channels]
			this.#dispatchBackwardPass(
				batch,
				'unitBwd',
				'main',
				[state],
				[
					wl.delta.convolution.output,
					channels,
					wl.delta.unit.values,
					2 * qkWidth,
					qOff,
					qkWidth,
					wl.delta.convolution.gradient,
					channels,
					keys,
					head,
					packedSeg,
					readFloatBits(epsilon),
				],
				computePassGroups(packedSeg * keys, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'unitBwd',
				'main',
				[state],
				[
					wl.delta.convolution.output + qkWidth,
					channels,
					wl.delta.unit.values + qkWidth,
					2 * qkWidth,
					kOff,
					qkWidth,
					wl.delta.convolution.gradient + qkWidth,
					channels,
					keys,
					head,
					packedSeg,
					readFloatBits(epsilon),
				],
				computePassGroups(packedSeg * keys, this.#limits),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.delta.recurrence.gradients.values,
						stride: inner,
					},
					destination: {
						offset: wl.delta.convolution.gradient + 2 * qkWidth,
						stride: channels,
					},
				}),
			)
			// Backward through 4-tap depthwise conv1d + SiLU per sequence (updates dsFuture[b] in place, writes dPreConv into wl.delta.convolution.output)
			const [convGradBinding, convGradOffset] =
				convSec?.active !== undefined
					? this.#bindGradSlice(convSec.active.offset, CONVOLUTION_TAPS * channels)
					: [this.#gradHeadBinding(), 0]
			for (let b = 0; b < batchCount; b += 1) {
				const tokBase = b * segLen
				this.#dispatchBackwardPass(
					batch,
					'convolveBwd',
					'bwd',
					[state, tapBinding, convGradBinding],
					[
						wl.delta.convolution.input + tokBase * channels,
						wl.delta.convolution.sum + tokBase * channels,
						wl.delta.convolution.window + b * winLen,
						wl.delta.convolution.gradient + tokBase * channels,
						wl.delta.convolution.carry + b * winLen,
						wl.delta.convolution.output + tokBase * channels,
						tapWordOff,
						convGradOffset,
						segLen,
						channels,
						convSec?.active !== undefined ? 1 : 0,
					],
					computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
				)
			}
			// Backward through beta sigmoid and alpha/dt/A softplus log-decay across all packed rows
			const biasActive = biasSec?.active
			const factorActive = factorSec?.active
			const decayGroups = computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits)
			if (biasActive !== undefined && factorActive !== undefined) {
				const minOff = Math.min(biasActive.offset, factorActive.offset)
				const maxEnd = Math.max(biasActive.offset + values, factorActive.offset + values)
				const spanBytes = (maxEnd - minOff) * 4
				if (spanBytes + this.#limits.alignment <= this.#limits.binding) {
					const [decayGradBinding] = buildPassBinding(3, minOff * 4, maxEnd * 4, this.#limits)
					this.#dispatchBackwardPass(
						batch,
						'deltaDecayBwd',
						'main',
						[state, biasBinding, factorBinding, decayGradBinding],
						[
							wl.delta.gates.alpha,
							wl.delta.gates.beta,
							wl.delta.gates.gradients.beta,
							wl.delta.gates.gradients.decay,
							wl.delta.gates.gradients.raw,
							wl.delta.gates.gradients.alpha,
							biasWordOff,
							factorWordOff,
							(biasActive.offset * 4 - decayGradBinding.offset) / 4,
							(factorActive.offset * 4 - decayGradBinding.offset) / 4,
							packedSeg,
							values,
							1,
							1,
						],
						decayGroups,
					)
				} else {
					const [biasGradBinding, biasGradOff] = this.#bindGradSlice(biasActive.offset, values)
					const [factorGradBinding, factorGradOff] = this.#bindGradSlice(
						factorActive.offset,
						values,
					)
					this.#dispatchBackwardPass(
						batch,
						'deltaDecayBwd',
						'main',
						[state, biasBinding, factorBinding, biasGradBinding],
						[
							wl.delta.gates.alpha,
							wl.delta.gates.beta,
							wl.delta.gates.gradients.beta,
							wl.delta.gates.gradients.decay,
							wl.delta.gates.gradients.raw,
							wl.delta.gates.gradients.alpha,
							biasWordOff,
							factorWordOff,
							biasGradOff,
							0,
							packedSeg,
							values,
							1,
							0,
						],
						decayGroups,
					)
					this.#dispatchBackwardPass(
						batch,
						'deltaDecayBwd',
						'main',
						[state, biasBinding, factorBinding, factorGradBinding],
						[
							wl.delta.gates.alpha,
							wl.delta.gates.beta,
							wl.delta.gates.gradients.beta,
							wl.delta.gates.gradients.decay,
							wl.delta.gates.gradients.raw,
							wl.delta.gates.gradients.alpha,
							biasWordOff,
							factorWordOff,
							0,
							factorGradOff,
							packedSeg,
							values,
							0,
							1,
						],
						decayGroups,
					)
				}
			} else {
				const [decayGradBinding, singleGradOff] =
					biasActive !== undefined
						? this.#bindGradSlice(biasActive.offset, values)
						: factorActive !== undefined
							? this.#bindGradSlice(factorActive.offset, values)
							: [this.#gradHeadBinding(), 0]
				this.#dispatchBackwardPass(
					batch,
					'deltaDecayBwd',
					'main',
					[state, biasBinding, factorBinding, decayGradBinding],
					[
						wl.delta.gates.alpha,
						wl.delta.gates.beta,
						wl.delta.gates.gradients.beta,
						wl.delta.gates.gradients.decay,
						wl.delta.gates.gradients.raw,
						wl.delta.gates.gradients.alpha,
						biasWordOff,
						factorWordOff,
						biasActive !== undefined ? singleGradOff : 0,
						factorActive !== undefined ? singleGradOff : 0,
						packedSeg,
						values,
						biasActive !== undefined ? 1 : 0,
						factorActive !== undefined ? 1 : 0,
					],
					decayGroups,
				)
			}

			// Pack [dPreConv (in wl.delta.convolution.output), dZGate, dBetaRaw, dAlphaRaw] into wl.residual.gradients.projected
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: channels,
					source: {
						offset: wl.delta.convolution.output,
						stride: channels,
					},
					destination: {
						offset: wl.residual.gradients.projected,
						stride,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: inner,
					source: {
						offset: wl.delta.gates.gradients.output,
						stride: inner,
					},
					destination: {
						offset: wl.residual.gradients.projected + channels,
						stride,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: values,
					source: {
						offset: wl.delta.gates.gradients.raw,
						stride: values,
					},
					destination: {
						offset: wl.residual.gradients.projected + channels + inner,
						stride,
					},
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: packedSeg,
					width: values,
					source: {
						offset: wl.delta.gates.gradients.alpha,
						stride: values,
					},
					destination: {
						offset: wl.residual.gradients.projected + channels + inner + values,
						stride,
					},
				}),
			)

			// Recompute xNormed = attn_norm(xSeg) (feedBackward reused xNormed)
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_norm',
				baseByteOffset: block.delta,
				source: wl.residual.input,
				sourceStride: dimension,
				sourcePitch: dimension,
				destination: wl.residual.normed,
				destinationStride: dimension,
				destinationPitch: dimension,
				count: packedSeg,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupBackward(batch, {
				runs: block.projection,
				columns: dimension,
				count: packedSeg,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.projected,
				dyStride: stride,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: [
					{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
					{
						target: 'attn_gate',
						start: channels,
						rows: inner,
						offset: channels,
					},
					{
						target: 'ssm_beta',
						start: channels + inner,
						rows: values,
						offset: channels + inner,
					},
					{
						target: 'ssm_alpha',
						start: channels + inner + values,
						rows: values,
						offset: channels + inner + values,
					},
				],
				wl,
			})
			this.#normalizeBackward(batch, {
				layer,
				target: 'attn_norm',
				baseByteOffset: block.delta,
				xOffset: wl.residual.input,
				dyOffset: wl.residual.gradients.normed,
				dxOffset: wl.residual.gradients.middle,
				scalesOffset: wl.residual.scales,
				rows: packedSeg,
				width: dimension,
				accumulateDx: true,
			})
			this.#copyWorkToDResBatch(batch, wl.residual.gradients.middle, t0, segLen, batchCount, seqLen)
		}
	}

	// Dispatches row-chunked outer-product gradient passes so each slice stays within `limits.binding`.
	#dispatchOuterChunked(
		batch: WGSLBatchInterface,
		state: PassBinding,
		options: {
			readonly activeOffset: number
			readonly leftOffset: number
			readonly leftStride: number
			readonly rightOffset: number
			readonly rightStride: number
			readonly rows: number
			readonly columns: number
			readonly count: number
			readonly scale: number
			readonly accumulate: boolean
		},
	): void {
		const {
			activeOffset,
			leftOffset,
			leftStride,
			rightOffset,
			rightStride,
			rows,
			columns,
			count,
			scale,
			accumulate,
		} = options
		const outerGradCap = Math.max(4, this.#limits.binding - this.#limits.alignment)
		const maxOuterRows = Math.max(1, Math.floor(outerGradCap / Math.max(4, columns * 4)))
		const chunkCount = Math.ceil(rows / maxOuterRows)
		for (const chunkIdx of Array.from({ length: chunkCount }, (_, idx) => idx)) {
			const rowStart = chunkIdx * maxOuterRows
			const outerRows = Math.min(maxOuterRows, rows - rowStart)
			const [gradBinding, gradOffset] = this.#bindGradSlice(
				activeOffset + rowStart * columns,
				outerRows * columns,
			)
			this.#dispatchCorePass(
				batch,
				buildOuterPass(this.#limits, state, gradBinding, {
					left: { offset: leftOffset + rowStart, stride: leftStride },
					right: { offset: rightOffset, stride: rightStride },
					destination: gradOffset,
					rows: outerRows,
					columns,
					count,
					scale,
					accumulate,
				}),
			)
		}
	}

	// Scatter-adds dResidual into active token_embd gradients on GPU, striped across vocabulary chunks within `limits.binding`.
	#scatterEmbeddingGrad(
		batch: WGSLBatchInterface,
		totalLen: number,
		embGradOffset: number,
		tokenOffset = 0,
		lengthsOffset = 0,
		seqLen = 0,
	): void {
		const { dimension, vocabulary } = this.#context.architecture
		if (this.#dResidualBuf === undefined) return
		const { embedding } = resolveArchitectureScales(this.#context.architecture)
		if (embedding !== 1) {
			this.#dispatchBackwardPass(
				batch,
				'scaleCopy',
				'main',
				[{ buffer: 9, offset: 0, size: this.#dResidualBuf.size }],
				[0, dimension, 0, dimension, totalLen, dimension, readFloatBits(embedding), 0],
				computePassGroups(Math.ceil((totalLen * dimension) / PASS_WORKGROUP), this.#limits),
			)
		}
		const gx = Math.ceil(dimension / PASS_WORKGROUP)
		const rawStripes = Math.min(
			vocabulary,
			Math.max(1, Math.floor(48 / gx)),
			16,
			this.#limits.groups,
		)
		const stripes =
			totalLen >= 256 && gx <= this.#limits.groups ? 1 << (31 - Math.clz32(rawStripes)) : 1
		const embGradCap = Math.max(4, this.#limits.binding - this.#limits.alignment)
		const rowsPerChunk = Math.max(1, Math.floor(embGradCap / Math.max(4, dimension * 4)))
		const chunkCount = Math.ceil(vocabulary / rowsPerChunk)
		for (const chunkIdx of Array.from({ length: chunkCount }, (_, idx) => idx)) {
			const vocabStart = chunkIdx * rowsPerChunk
			const vocabEnd = Math.min(vocabulary, vocabStart + rowsPerChunk)
			const [embGradBinding, embGradRelOffset] = this.#bindGradSlice(
				embGradOffset + vocabStart * dimension,
				(vocabEnd - vocabStart) * dimension,
			)
			this.#dispatchBackwardPass(
				batch,
				'scatterEmb',
				'main',
				[
					{ buffer: 9, offset: 0, size: this.#dResidualBuf.size },
					{ buffer: 8, offset: 0, size: this.#tokensBuf.size },
					embGradBinding,
				],
				[
					0,
					embGradRelOffset,
					totalLen,
					dimension,
					tokenOffset,
					lengthsOffset,
					seqLen,
					vocabStart,
					vocabEnd,
				],
				gx <= this.#limits.groups ? [gx, stripes, 1] : computePassGroups(gx, this.#limits),
			)
		}
	}

	// Dispatches deltaDecayBwd.logDecayFwd to compute non-positive g_t = softplus(alpha + bias) * factor <= 0.
	#dispatchDeltaLogDecay(
		batch: WGSLBatchInterface,
		state: PassBinding,
		layer: number,
		block: DeltaLayout,
		alphaOffset: number,
		outOffset: number,
		count: number,
		values: number,
	): void {
		const biasSec = this.#resolveSectionSource(layer, 'ssm_dt')
		const factorSec = this.#resolveSectionSource(layer, 'ssm_a')
		const [biasBinding, biasWordOff] = this.#resolveWordSource(biasSec, block.bias, values)
		const [factorBinding, factorWordOff] = this.#resolveWordSource(factorSec, block.decay, values)
		this.#dispatchBackwardPass(
			batch,
			'deltaDecayBwd',
			'logDecayFwd',
			[state, biasBinding, factorBinding, this.#gradHeadBinding()],
			[alphaOffset, 0, 0, outOffset, 0, 0, biasWordOff, factorWordOff, 0, 0, count, values, 0, 0],
			computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits),
		)
	}

	// Computes per-chunk WY scratch floats and slot count (per-(b, c) when <= 96 MiB, else per-b).
	#computeDeltaWyScratch(
		deltaBatches: number,
		perSeqSeg: number,
		deltaValues: number,
		deltaInner: number,
	): { readonly floats: number; readonly slots: number } {
		if (deltaValues === 0) return { floats: 0, slots: 0 }
		const wyChunks = Math.max(1, Math.ceil(perSeqSeg / DELTA_WY_CHUNK))
		const wyWidth = Math.min(DELTA_WY_CHUNK, perSeqSeg)
		const floats =
			3 * deltaValues * wyWidth + 6 * deltaValues * wyWidth * wyWidth + 7 * wyWidth * deltaInner
		const perSeqWyBytes = deltaBatches * wyChunks * floats * 4
		const slots = perSeqWyBytes <= 96 * 1024 * 1024 ? deltaBatches * wyChunks : deltaBatches
		return { floats, slots }
	}

	// Dispatches `wyLam`, `wyGram`, and `wySolve` over `batchCount * chunks` `(b, c)` pairs.
	#dispatchDeltaWYPrep(
		batch: WGSLBatchInterface,
		state: PassBinding,
		params: readonly number[],
		batchCount: number,
		chunks: number,
		cLen: number,
		values: number,
	): void {
		const totalChunks = batchCount * chunks
		this.#dispatchBackwardPass(
			batch,
			'deltaRecurBwd',
			'wyLam',
			[state],
			params,
			computePassGroups(Math.ceil((totalChunks * values) / PASS_WORKGROUP), this.#limits),
		)
		this.#dispatchBackwardPass(
			batch,
			'deltaRecurBwd',
			'wyGram',
			[state],
			params,
			computePassGroups(
				totalChunks * values * Math.ceil(cLen / 32) * Math.ceil(cLen / 32),
				this.#limits,
			),
		)
		this.#dispatchBackwardPass(
			batch,
			'deltaRecurBwd',
			'wySolve',
			[state],
			params,
			computePassGroups(Math.ceil((totalChunks * values * cLen) / PASS_WORKGROUP), this.#limits),
		)
	}

	// Dispatches Difference-Form Compact WY C = 64 forward recurrence across chunks.
	#dispatchDeltaWYForward(
		batch: WGSLBatchInterface,
		options: {
			readonly state: PassBinding
			readonly qOffset: number
			readonly kOffset: number
			readonly vOffset: number
			readonly betaOffset: number
			readonly logOffset: number
			readonly stateBase: number
			readonly scratchOffset: number
			readonly outOffset: number
			readonly count: number
			readonly keys: number
			readonly values: number
			readonly head: number
			readonly scaleBits: number
			readonly writeEndState: boolean
			readonly batchCount: number
			readonly rowStride: number
			readonly stateStride: number
			readonly scratchStride: number
			readonly reuseAllChunks: boolean
		},
	): void {
		const {
			state,
			qOffset,
			kOffset,
			vOffset,
			betaOffset,
			logOffset,
			stateBase,
			scratchOffset,
			outOffset,
			count,
			keys,
			values,
			head,
			scaleBits,
			writeEndState,
			batchCount,
			rowStride,
			stateStride,
			scratchStride,
			reuseAllChunks,
		} = options
		const qkWidth = keys * head
		const inner = values * head
		const matLen = values * head * head
		const chunkCount = Math.ceil(count / DELTA_WY_CHUNK)
		const slotChunks = reuseAllChunks ? chunkCount : 1
		if (reuseAllChunks) {
			const fullChunks = Math.floor(count / DELTA_WY_CHUNK)
			if (fullChunks > 0) {
				this.#dispatchDeltaWYPrep(
					batch,
					state,
					[
						qOffset,
						kOffset,
						vOffset,
						betaOffset,
						logOffset,
						stateBase,
						stateBase + matLen,
						outOffset,
						0,
						0,
						0,
						0,
						0,
						0,
						0,
						scratchOffset,
						DELTA_WY_CHUNK,
						keys,
						values,
						head,
						scaleBits,
						batchCount,
						rowStride,
						stateStride,
						scratchStride,
						fullChunks,
						slotChunks,
					],
					batchCount,
					fullChunks,
					DELTA_WY_CHUNK,
					values,
				)
			}
			const tailLen = count - fullChunks * DELTA_WY_CHUNK
			if (tailLen > 0) {
				const tailStart = fullChunks * DELTA_WY_CHUNK
				this.#dispatchDeltaWYPrep(
					batch,
					state,
					[
						qOffset + tailStart * qkWidth,
						kOffset + tailStart * qkWidth,
						vOffset + tailStart * inner,
						betaOffset + tailStart * values,
						logOffset + tailStart * values,
						stateBase + fullChunks * matLen,
						stateBase + (fullChunks + 1) * matLen,
						outOffset + tailStart * inner,
						0,
						0,
						0,
						0,
						0,
						0,
						0,
						scratchOffset + fullChunks * scratchStride,
						tailLen,
						keys,
						values,
						head,
						scaleBits,
						batchCount,
						rowStride,
						stateStride,
						scratchStride,
						1,
						slotChunks,
					],
					batchCount,
					1,
					tailLen,
					values,
				)
			}
		}
		for (let c = 0; c < chunkCount; c += 1) {
			const cStart = c * DELTA_WY_CHUNK
			const cLen = Math.min(DELTA_WY_CHUNK, count - cStart)
			const params = [
				qOffset + cStart * qkWidth,
				kOffset + cStart * qkWidth,
				vOffset + cStart * inner,
				betaOffset + cStart * values,
				logOffset + cStart * values,
				stateBase + c * matLen,
				stateBase + (c + 1) * matLen,
				outOffset + cStart * inner,
				0,
				0,
				0,
				0,
				0,
				0,
				0,
				scratchOffset + (reuseAllChunks ? c * scratchStride : 0),
				cLen,
				keys,
				values,
				head,
				scaleBits,
				batchCount,
				rowStride,
				stateStride,
				scratchStride,
				1,
				slotChunks,
			]
			if (!reuseAllChunks) {
				this.#dispatchDeltaWYPrep(batch, state, params, batchCount, 1, cLen, values)
			}
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyProjB',
				[state],
				params,
				computePassGroups(
					batchCount * values * Math.ceil(cLen / 32) * Math.ceil(head / 32),
					this.#limits,
				),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wySolveR',
				[state],
				params,
				computePassGroups(
					Math.ceil((batchCount * values * cLen * head) / PASS_WORKGROUP),
					this.#limits,
				),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyFwdOut',
				[state],
				params,
				computePassGroups(
					Math.ceil((batchCount * values * cLen * head) / PASS_WORKGROUP),
					this.#limits,
				),
			)
			if (writeEndState || c + 1 < chunkCount) {
				const dTiles = Math.ceil(head / 32)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyFwdState',
					[state],
					params,
					computePassGroups(batchCount * values * dTiles * dTiles, this.#limits),
				)
			}
		}
	}

	// Dispatches Difference-Form Compact WY C = 64 backward recurrence across chunks and grouped Q/K reduction.
	#dispatchDeltaWYBackward(
		batch: WGSLBatchInterface,
		options: {
			readonly state: PassBinding
			readonly qOffset: number
			readonly kOffset: number
			readonly vOffset: number
			readonly betaOffset: number
			readonly logOffset: number
			readonly stateBase: number
			readonly scratchOffset: number
			readonly dOutOffset: number
			readonly dStateOffset: number
			readonly dqHeadOffset: number
			readonly dkHeadOffset: number
			readonly dvOffset: number
			readonly dBetaOffset: number
			readonly dLogOffset: number
			readonly count: number
			readonly keys: number
			readonly values: number
			readonly head: number
			readonly scaleBits: number
			readonly batchCount: number
			readonly rowStride: number
			readonly stateStride: number
			readonly scratchStride: number
			readonly reuseAllChunks: boolean
		},
	): void {
		const {
			state,
			qOffset,
			kOffset,
			vOffset,
			betaOffset,
			logOffset,
			stateBase,
			scratchOffset,
			dOutOffset,
			dStateOffset,
			dqHeadOffset,
			dkHeadOffset,
			dvOffset,
			dBetaOffset,
			dLogOffset,
			count,
			keys,
			values,
			head,
			scaleBits,
			batchCount,
			rowStride,
			stateStride,
			scratchStride,
			reuseAllChunks,
		} = options
		const qkWidth = keys * head
		const inner = values * head
		const matLen = values * head * head
		const chunkCount = Math.ceil(count / DELTA_WY_CHUNK)
		const slotChunks = reuseAllChunks ? chunkCount : 1
		for (let c = chunkCount - 1; c >= 0; c -= 1) {
			const cStart = c * DELTA_WY_CHUNK
			const cLen = Math.min(DELTA_WY_CHUNK, count - cStart)
			const params = [
				qOffset + cStart * qkWidth,
				kOffset + cStart * qkWidth,
				vOffset + cStart * inner,
				betaOffset + cStart * values,
				logOffset + cStart * values,
				stateBase + c * matLen,
				stateBase + (c + 1) * matLen,
				0,
				dOutOffset + cStart * inner,
				dStateOffset,
				dqHeadOffset + cStart * inner,
				dkHeadOffset + cStart * inner,
				dvOffset + cStart * inner,
				dBetaOffset + cStart * values,
				dLogOffset + cStart * values,
				scratchOffset + (reuseAllChunks ? c * scratchStride : 0),
				cLen,
				keys,
				values,
				head,
				scaleBits,
				batchCount,
				rowStride,
				stateStride,
				scratchStride,
				1,
				slotChunks,
			]
			if (!reuseAllChunks && c < chunkCount - 1) {
				this.#dispatchDeltaWYPrep(batch, state, params, batchCount, 1, cLen, values)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyProjB',
					[state],
					params,
					computePassGroups(
						batchCount * values * Math.ceil(cLen / 32) * Math.ceil(head / 32),
						this.#limits,
					),
				)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wySolveR',
					[state],
					params,
					computePassGroups(
						Math.ceil((batchCount * values * cLen * head) / PASS_WORKGROUP),
						this.#limits,
					),
				)
			}
			const mTiles = Math.ceil(cLen / 32)
			const dTiles = Math.ceil(head / 32)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdDSK',
				[state],
				params,
				computePassGroups(batchCount * values * mTiles * dTiles, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdDB',
				[state],
				params,
				computePassGroups(
					Math.ceil((batchCount * values * cLen * head) / PASS_WORKGROUP),
					this.#limits,
				),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdPairs',
				[state],
				params,
				computePassGroups(batchCount * values * mTiles * mTiles, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdQK',
				[state],
				params,
				computePassGroups(batchCount * values * mTiles * dTiles, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdBetaLam',
				[state],
				params,
				computePassGroups(Math.ceil((batchCount * values * cLen) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdLogSuffix',
				[state],
				params,
				computePassGroups(batchCount * values, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdStateUpdate',
				[state],
				params,
				computePassGroups(batchCount * values * dTiles * dTiles, this.#limits),
			)
		}
		this.#dispatchBackwardPass(
			batch,
			'deltaRecurBwd',
			'reduceGrouped',
			[state],
			[
				qOffset,
				kOffset,
				vOffset,
				betaOffset,
				logOffset,
				stateBase,
				stateBase,
				0,
				dOutOffset,
				dStateOffset,
				dqHeadOffset,
				dkHeadOffset,
				dvOffset,
				dBetaOffset,
				dLogOffset,
				scratchOffset,
				count,
				keys,
				values,
				head,
				scaleBits,
				batchCount,
				rowStride,
				stateStride,
				scratchStride,
				1,
				slotChunks,
			],
			computePassGroups(Math.ceil((batchCount * count * qkWidth) / PASS_WORKGROUP), this.#limits),
		)
	}
}
