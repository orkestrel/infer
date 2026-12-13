import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	WGSLBatchInterface,
	WGSLFieldMap,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSlotMap,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import type {
	AdapterOptions,
	AdapterPair,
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
	ParameterState,
	PassBinding,
	PassDispatch,
	PassFamily,
	PassProgram,
	SectionEntry,
	SectionFormat,
	SectionOptions,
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
	buildPassValues,
	buildPassWeights,
	buildRotatePass,
	buildRoutePasses,
	buildSigmoidPass,
	buildTransposePasses,
	buildUnitPass,
	checkDestroyed,
	checkOptimizerStep,
	checkSignal,
	checkTokenSpan,
	checkTrainPlan,
	computeChannels,
	computeDeltaProjection,
	computeMemoryLayout,
	computeMixers,
	computePassGroups,
	computePassTable,
	computeProjection,
	computeRowPasses,
	computeSectionOrdinal,
	computeTensorDimensions,
	decodeCompactTensor,
	digestParameterPayload,
	encodeCompactTensor,
	fillAdapterDown,
	quoteFaultText,
	readBaseMatrix,
	readDeviceLimits,
	readFloatBits,
	readShaderFeatures,
	resolveAdapterTargets,
	resolveArchitectureScales,
	resolvePassProgram,
	resolveSectionTargets,
	resolveSkinnyPass,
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
	readonly #baseByteOffset: number
	readonly #rotaryByteOffset: number
	readonly #weightsBytes: number
	readonly #weightsBuffer: GPUBuffer
	readonly #session: WGSLSessionInterface
	readonly #statements = new Map<
		string,
		Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
	>()
	readonly #ready = new Map<string, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>()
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
	#overlayBuf: GPUBuffer
	#workBuf: GPUBuffer | undefined
	#workLayout: GraphicsWorkLayout | undefined
	#blockEntryBuf: GPUBuffer | undefined
	#blockEntryFloats = 0
	#dResidualBuf: GPUBuffer | undefined
	#dResidualFloats = 0
	#deltaBoundsBuf: GPUBuffer | undefined
	#deltaBoundsFloats = 0
	#readoutCacheBuffer: GPUBuffer | undefined
	#readoutCacheBytes = 0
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
		const memLayout = computeMemoryLayout(architecture, limit)
		this.#baseByteOffset = memLayout.weights
		const planInput = {
			architecture,
			weights: resolved.weights,
			limit,
			limits: this.#limits,
			count: 1,
			past: 0,
			depth: architecture.layers,
		}
		const tableBytes = computePassTable(planInput)
		this.#rotaryByteOffset = tableBytes
		const weightBytes = buildPassWeights(new Uint8Array(memory.buffer), planInput)
		this.#weightsBytes = weightBytes.byteLength
		this.#checkBufferBound(this.#weightsBytes, 'weights')
		this.#weightsBuffer = device.createBuffer({
			size: Math.max(16, this.#weightsBytes),
			usage: WGSL_USAGE.storage | WGSL_USAGE.destination,
		})
		device.queue.writeBuffer(this.#weightsBuffer, 0, weightBytes)

		const uniformStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)
		const uniformSize = alignOffset(
			Math.min(this.#limits.buffer, BACKWARD_LIMITS.uniformCapacity * uniformStride),
			4,
		)
		this.#session = createWGSLSession(device, {
			extensions: { f16: this.#features.f16, subgroups: this.#features.subgroups },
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
		this.#plan = snapshot
		this.#segment = snapshot.segment ?? BACKWARD_SEGMENT
		this.#adapters = []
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
		await this.#clearGradients()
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
		const tokens = example.tokens
		const totalLen = tokens.length
		const prompt = example.prompt
		const count = totalLen - prompt
		const scale = example.scale ?? 1
		const gradScale = scale / count
		const segments = computeRowPasses(0, totalLen, this.#segment)
		const maxSegLen = Math.max(1, ...segments.map(([start, end]) => end - start))
		const wl = this.#ensureWorkspace(totalLen, maxSegLen, segments.length)
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		checkSignal(signal, 'The backward pass')
		this.#slice = performance.now()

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

		const { scalars, faultWord } = await this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: this.#tokensBuf }, tokenBytes)
				batch.write({ buffer: this.#scalarBuf }, Float32Array.of(0, count))

				// 1. Embedding forward -> blockEntry[0]
				if (this.#dResidualBuf !== undefined && residualBytes >= 4) {
					batch.clear(this.#dResidualBuf, 0, residualBytes)
				}
				if (fault !== undefined) this.#zeroWorkRange(batch, fault, 1)
				this.#embedForward(batch, tokens, totalLen, wl)
				batch.flush()

				// 2. Checkpointed forward pass storing only block-entry residuals and DeltaNet boundaries.
				for (let layer = 0; layer < layers; layer += 1) {
					if (layer > 0) await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						for (const [t0, t1] of segments) {
							this.#attentionBlockForward(batch, layer, block, t0, t1 - t0, wl)
						}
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
					}
					batch.flush()
				}

				await this.#pause(signal)

				// 3. Final RMSNorm + strip-mined cross-entropy forward & backward.
				this.#readoutBackward(batch, totalLen, prompt, segments, gradScale, wl)
				batch.flush()

				// 4. Reverse layer sweep with single-block segment recomputation.
				for (let layer = layers - 1; layer >= 0; layer -= 1) {
					await this.#pause(signal)
					const block = this.#weights.blocks[layer]
					if (block === undefined) continue
					if (block.mixer === 'attention') {
						this.#attentionBlockBackward(batch, layer, block, segments, totalLen, wl)
					} else if (delta !== undefined) {
						const dIdx = deltaLayerIndices.get(layer) ?? 0
						this.#deltaBlockBackward(batch, layer, block, segments, dIdx, deltaBoundStride, wl)
					}
					batch.flush()
				}

				// 5. Input embedding scatter-add when token_embd is active in section mode, then read back
				// ONLY 12 scalar bytes: [loss, tokens, normSquared], coalesced with the route fault word
				// where the base routes experts.
				const embSlot = this.#sections.get('top:token_embd')
				if (embSlot !== undefined && this.#dResidualBuf !== undefined) {
					this.#scatterEmbeddingGrad(batch, totalLen, embSlot.offset, wl)
				}
				const read =
					fault === undefined || this.#workBuf === undefined
						? batch.read(this.#scalarBuf, 0, BACKWARD_LIMITS.scalarBytes).then((scalarRaw) => ({
								scalars: new Float32Array(scalarRaw),
								faultWord: 0,
							}))
						: batch
								.read([
									{ buffer: this.#scalarBuf, offset: 0, size: BACKWARD_LIMITS.scalarBytes },
									{ buffer: this.#workBuf, offset: 4 * fault, size: 4 },
								])
								.then(([scalarRaw, faultRaw]) => ({
									scalars: new Float32Array(scalarRaw ?? new ArrayBuffer(0)),
									faultWord: new Uint32Array(faultRaw ?? new ArrayBuffer(4))[0] ?? 0,
								}))
				batch.submit()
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
		return { loss: (lossSum / count) * scale, count }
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
		checkOptimizerStep(update)
		const gradScale = update.scale ?? 1
		const slices =
			plan.mode === 'adapter' || this.#lisaInterval === undefined
				? [{ offset: 0, length: this.#totalActive, localStep: update.step }]
				: this.#sortedSectionSlots().map((slot) => ({
						offset: slot.offset,
						length: slot.length,
						localStep: this.#computeSectionStep(slot, update.step),
					}))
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
			slices,
		})
		await this.#preparePrograms()
		checkDestroyed(this.#destroyed, 'The backward engine')
		const scalars = await this.#finishBatches(async (executions) => {
			const { read } = this.#record('step', executions, (batch) => {
				for (const pass of passes) {
					this.#dispatchCorePass(batch, pass)
				}
				return { read: batch.read(this.#scalarBuf, 0, BACKWARD_LIMITS.scalarBytes) }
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
		const [
			paramsHost = new Float32Array(0),
			firstHost = new Float32Array(0),
			secondHost = new Float32Array(0),
		] = await this.#readFloatBuffers(
			[this.#paramBuf, this.#firstBuf, this.#secondBuf],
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
					},
					{
						name: pair.up.name,
						shape: [...pair.up.shape],
						values: paramsHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
						first: firstHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
						second: secondHost.slice(pair.up.offset, pair.up.offset + pair.up.length),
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
					{ code: 'BINDING', context: { received: states.length, expected: byName.size } },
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
					state.second.length !== slot.length
				) {
					throw new InferError(
						`Checkpoint restore tensor ${quoteFaultText(state.name)} has mismatched shape or moments.`,
						{ code: 'BINDING', context: { name: state.name } },
					)
				}
				seen.add(state.name)
			}
			const paramsHost = new Float32Array(this.#totalActive)
			const firstHost = new Float32Array(this.#totalActive)
			const secondHost = new Float32Array(this.#totalActive)
			for (const state of states) {
				const slot = byName.get(state.name)
				if (slot === undefined) continue
				paramsHost.set(state.values, slot.offset)
				firstHost.set(state.first, slot.offset)
				secondHost.set(state.second, slot.offset)
			}
			this.#device.queue.writeBuffer(this.#paramBuf, 0, paramsHost)
			this.#device.queue.writeBuffer(this.#firstBuf, 0, firstHost)
			this.#device.queue.writeBuffer(this.#secondBuf, 0, secondHost)
			await this.#clearGradients()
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
		this.#plan = undefined
		this.#adapters = []
		this.#adapterIndex.clear()
		this.#sections.clear()
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaActive.clear()
		this.#weightsBuffer.destroy()
		this.#scalarBuf.destroy()
		this.#tokensBuf.destroy()
		this.#paramBuf.destroy()
		this.#gradBuf.destroy()
		this.#firstBuf.destroy()
		this.#secondBuf.destroy()
		this.#overlayBuf.destroy()
		this.#workBuf?.destroy()
		this.#blockEntryBuf?.destroy()
		this.#dResidualBuf?.destroy()
		this.#deltaBoundsBuf?.destroy()
		this.#readoutCacheBuffer?.destroy()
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
		const { delta, moe } = this.#context.architecture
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
			'BF16',
			this.#lisaFormat,
			...matrices.map((matrix) => matrix.format),
			...Array.from(this.#overlays.values(), (compact) => compact.format),
		])
		const backward: readonly BackwardPassProgram[] = [
			'lossStrip',
			'lossCache',
			'normBwd',
			'swigluBwd',
			'gateBwd',
			'attendBwd',
			'scatterEmb',
			'scaleCopy',
			'unitBwd',
			'convolveBwd',
			'deltaRecurBwd',
			'deltaDecayBwd',
			'mixtureBwd',
			'skinnyMultiply',
			'skinnyTranspose',
		]
		const deltaPrograms = ['unitBwd', 'convolveBwd', 'deltaRecurBwd', 'deltaDecayBwd']
		const core: ReadonlyArray<Exclude<PassProgram, PassFamily>> = [
			'normalize',
			'copy',
			'rotate',
			'sigmoid',
			'scale',
			'add',
			'gate',
			'unit',
			'outer',
			'adamw',
			'route',
			'mixture',
		]
		const programs: readonly WGSLProgram[] = [
			...backward
				.filter(
					(name) =>
						(delta !== undefined || !deltaPrograms.includes(name)) &&
						(moe !== undefined || name !== 'mixtureBwd'),
				)
				.flatMap((name) => Object.values<WGSLProgram>(BACKWARD_PROGRAMS[name])),
			...core
				.filter((name) => moe !== undefined || (name !== 'route' && name !== 'mixture'))
				.flatMap((name) => Object.values<WGSLProgram>(FORWARD_PROGRAMS[name])),
			...Array.from(formats).flatMap((format) => [
				...Object.values<WGSLProgram>(FORWARD_FAMILIES.multiply[format]),
				...Object.values<WGSLProgram>(FORWARD_FAMILIES.transpose[format]),
				...Object.values<WGSLProgram>(FORWARD_FAMILIES.embed[format]),
				...(moe === undefined ? [] : Object.values<WGSLProgram>(FORWARD_FAMILIES.expert[format])),
			]),
		]
		await Promise.all(programs.map((program) => this.#prepareNamed(program)))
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
		try {
			const value = record(batch)
			batch.submit()
			executions.push(this.#settle(batch))
			return value
		} catch (cause) {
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

	// Zeroes the whole gradient slab in one batch and waits for the device to finish it.
	async #clearGradients(): Promise<void> {
		await this.#finishBatches(async (executions) => {
			this.#record('zero', executions, (batch) => {
				batch.clear(this.#gradBuf)
			})
			await Promise.all(executions)
		})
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
					read: batch.read(buffers.map((buffer) => ({ buffer, offset: 0, size: eachBytes }))),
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

	// Checks that a single GPUBuffer allocation respects both device limits and the 2 GiB ceiling.
	#checkBufferBound(bytes: number, label: string): void {
		const maxAllowed = Math.min(this.#limits.buffer, BACKWARD_LIMITS.bufferLimit)
		if (bytes > maxAllowed) {
			throw new InferError(
				`The WebGPU backward ${label} buffer needs ${bytes} bytes; the device ceiling is ${maxAllowed} bytes.`,
				{ code: 'DEVICE', context: { label, bytes, limit: maxAllowed } },
			)
		}
	}

	// Allocates a checked storage GPUBuffer with COPY_SRC and COPY_DST usage.
	#createStorageBuffer(bytes: number, label: string): GPUBuffer {
		const size = Math.max(16, alignOffset(bytes, 4))
		this.#checkBufferBound(size, label)
		return this.#device.createBuffer({
			size,
			usage: WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination,
		})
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
		const initChunks: Array<{ readonly offset: number; readonly values: Float32Array }> = []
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
				const downLen = (experts ?? 1) * adapter.rank * columns
				const upLen = (experts ?? 1) * rows * adapter.rank
				const downValues = new Float32Array(downLen)
				const pairSeed =
					(baseSeed * 1_664_525 + layer * 10_007 + ADAPTER_TARGETS.indexOf(target) * 97 + 1) >>> 0
				fillAdapterDown(downValues, columns, pairSeed)
				const name = `blk.${layer}.${target}.weight`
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
				this.#adapterIndex.set(`${layer}:${target}`, meta)
			}
		}
		if (pairs.length === 0) {
			throw new InferError(
				'The adapter training plan matched no projection targets on this architecture.',
				{ code: 'ARGUMENT' },
			)
		}
		this.#adapters = Object.freeze(pairs)
		const initParams = new Float32Array(cursor)
		for (const chunk of initChunks) {
			initParams.set(chunk.values, chunk.offset)
		}
		this.#reallocateTrainBuffers(cursor, initParams)
	}

	// Configures static surgical or LISA rotating full-rank section slabs on GPU.
	#configureSection(plan: TrainPlan): void {
		const section = plan.section
		if (section === undefined) return
		const { architecture } = this.#context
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
		} else {
			if (pool.length === 0) {
				throw new InferError('A LISA section plan requires at least one candidate layer.', {
					code: 'ARGUMENT',
				})
			}
			this.#lisaPool = Object.freeze([...pool])
			this.#lisaBlocks = section.blocks ?? 1
			this.#lisaInterval = section.interval
			this.#lisaFormat = section.format ?? 'BF16'
			this.#lisaStochastic = section.stochastic ?? false
			this.#lisaSeed = section.seed ?? 0
			this.#lisaTargets =
				requestedTargets === undefined
					? SECTION_TARGETS.filter(
							(target) =>
								target !== 'token_embd' &&
								target !== 'output_norm' &&
								target !== 'output' &&
								(!includeNorms || !normSet.has(target)),
						)
					: requestedTargets.filter(
							(target) =>
								target !== 'token_embd' && target !== 'output_norm' && target !== 'output',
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
			for (const layer of selectLisaLayers(this.#lisaPool, this.#lisaBlocks, 0)) {
				this.#lisaActive.add(layer)
				for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
					this.#stageSectionTarget(staged, layer, target, false)
				}
			}
			if (staged.size === 0) {
				throw new InferError(
					'The LISA section training plan matched no weight targets on this architecture.',
					{ code: 'ARGUMENT' },
				)
			}
		}

		const sortedKeys = [...staged.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		const initChunks: Array<{ readonly offset: number; readonly values: Float32Array }> = []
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
			const length = (experts ?? 1) * rows * columns
			const values = this.#readBaseTarget(spec.layer, spec.target, rows, columns, experts)
			const offset = cursor
			cursor += length
			initChunks.push({ offset, values })
			this.#sections.set(key, {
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
			{ readonly layer?: number; readonly target: SectionTarget; readonly anchor: boolean }
		>,
		layer: number | undefined,
		target: SectionTarget,
		anchor: boolean,
	): void {
		const key = `${layer ?? 'top'}:${target}`
		if (!staged.has(key)) {
			staged.set(key, { ...(layer === undefined ? {} : { layer }), target, anchor })
		}
	}

	// Reallocates param, grad, first, and second GPU buffers and uploads initial values/moments.
	#reallocateTrainBuffers(
		totalElements: number,
		params: Float32Array,
		first?: Float32Array,
		second?: Float32Array,
	): void {
		this.#totalActive = totalElements
		const bytes = Math.max(16, totalElements * 4)
		this.#paramBuf.destroy()
		this.#gradBuf.destroy()
		this.#firstBuf.destroy()
		this.#secondBuf.destroy()
		this.#paramBuf = this.#createStorageBuffer(bytes, 'params')
		this.#gradBuf = this.#createStorageBuffer(bytes, 'grads')
		this.#firstBuf = this.#createStorageBuffer(bytes, 'firsts')
		this.#secondBuf = this.#createStorageBuffer(bytes, 'seconds')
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
	}

	// Uploads all inactive LISA compact overlays decoded into #overlayBuf.
	#uploadOverlays(): void {
		const keys = [...this.#overlays.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		const decoded: Array<{ readonly key: string; readonly values: Float32Array }> = []
		let cursor = 0
		for (let i = 0; i < keys.length; i += 1) {
			const key = keys[i]
			if (key === undefined) continue
			const compact = this.#overlays.get(key)
			const meta = this.#overlayMeta.get(key)
			if (compact === undefined || meta === undefined) continue
			const values = decodeCompactTensor(compact)
			this.#overlayMeta.set(key, { ...meta, offset: cursor })
			decoded.push({ key, values })
			cursor += values.length
		}
		this.#overlayBuf.destroy()
		this.#overlayBuf = this.#createStorageBuffer(Math.max(16, cursor * 4), 'overlays')
		if (cursor > 0) {
			const host = new Float32Array(cursor)
			for (const item of decoded) {
				const meta = this.#overlayMeta.get(item.key)
				if (meta !== undefined) host.set(item.values, meta.offset)
			}
			this.#device.queue.writeBuffer(this.#overlayBuf, 0, host)
		}
	}

	// Rotates active LISA blocks at optimizer `step` on GPU: compacts leaving blocks, dithered by
	// `step` when the plan rounds stochastically, and activates entering blocks.
	async #rotateLisa(round: number, step: number): Promise<void> {
		const { architecture } = this.#context
		const nextLayers = new Set<number>(selectLisaLayers(this.#lisaPool, this.#lisaBlocks, round))
		const [
			paramsHost = new Float32Array(0),
			firstHost = new Float32Array(0),
			secondHost = new Float32Array(0),
		] = await this.#readFloatBuffers(
			[this.#paramBuf, this.#firstBuf, this.#secondBuf],
			this.#totalActive,
		)
		const preserved = new Map<
			string,
			{
				readonly slot: GraphicsTrainSlot
				readonly values: Float32Array
				readonly first: Float32Array
				readonly second: Float32Array
			}
		>()
		for (const [key, slot] of this.#sections.entries()) {
			const values = paramsHost.slice(slot.offset, slot.offset + slot.length)
			if (!slot.anchor && slot.layer !== undefined && !nextLayers.has(slot.layer)) {
				const target = SECTION_TARGETS.find((item) => item === slot.target)
				if (target !== undefined) {
					this.#overlays.set(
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
					this.#overlayMeta.set(key, {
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
			})
		}
		this.#lisaActive.clear()
		for (const layer of nextLayers) {
			this.#lisaActive.add(layer)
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
				const compact = this.#overlays.get(key)
				const values =
					compact !== undefined
						? decodeCompactTensor(compact)
						: this.#readBaseTarget(layer, target, rows, columns, experts)
				if (compact !== undefined) {
					this.#overlays.delete(key)
					this.#overlayMeta.delete(key)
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
		this.#sections.clear()
		const keys = [...preserved.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		let cursor = 0
		for (let i = 0; i < keys.length; i += 1) {
			const key = keys[i]
			if (key === undefined) continue
			const item = preserved.get(key)
			if (item === undefined) continue
			this.#sections.set(key, { ...item.slot, offset: cursor })
			cursor += item.slot.length
		}
		const nextParams = new Float32Array(cursor)
		const nextFirst = new Float32Array(cursor)
		const nextSecond = new Float32Array(cursor)
		for (const [key, slot] of this.#sections.entries()) {
			const item = preserved.get(key)
			if (item === undefined) continue
			nextParams.set(item.values, slot.offset)
			nextFirst.set(item.first, slot.offset)
			nextSecond.set(item.second, slot.offset)
		}
		this.#reallocateTrainBuffers(cursor, nextParams, nextFirst, nextSecond)
		this.#uploadOverlays()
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
		this.#sections.clear()
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaActive.clear()
		const activeItems: Array<(typeof parsed)[number]> = []
		for (const item of parsed) {
			if (item.state.first.length === 0 && item.state.second.length === 0) {
				this.#overlays.set(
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
				this.#overlayMeta.set(item.key, {
					name: item.name,
					...(item.layer === undefined ? {} : { layer: item.layer }),
					target: item.target,
					rows: item.rows,
					columns: item.columns,
					offset: 0,
					...(item.experts === undefined ? {} : { experts: item.experts }),
				})
			} else {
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
			if (item.layer !== undefined && !anchor) this.#lisaActive.add(item.layer)
			const length = (item.experts ?? 1) * item.rows * item.columns
			this.#sections.set(item.key, {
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
		const paramsHost = new Float32Array(cursor)
		const firstHost = new Float32Array(cursor)
		const secondHost = new Float32Array(cursor)
		for (const item of activeItems) {
			const slot = this.#sections.get(item.key)
			if (slot === undefined) continue
			paramsHost.set(item.state.values, slot.offset)
			firstHost.set(item.state.first, slot.offset)
			secondHost.set(item.state.second, slot.offset)
		}
		this.#reallocateTrainBuffers(cursor, paramsHost, firstHost, secondHost)
		this.#uploadOverlays()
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

	// Computes and ensures GPU workspace buffers for `totalLen` tokens and `segLen` segments.
	#ensureWorkspace(totalLen: number, segLen: number, segmentCount: number): GraphicsWorkLayout {
		const { architecture } = this.#context
		const { dimension, layers, width, queries, groups, head, vocabulary, delta } = architecture
		const maxRank = Math.max(1, ...this.#adapters.map((pair) => pair.rank))
		const readoutStrip = Math.min(VOCABULARY_STRIP, vocabulary)
		const readoutBatch = segLen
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

		const prev = this.#workLayout
		const needWorkRealloc =
			prev === undefined ||
			prev.sequence < totalLen ||
			prev.segment < segLen ||
			prev.readout.strip < readoutStrip ||
			prev.readout.batch < readoutBatch

		const layout = needWorkRealloc
			? this.#computeWorkLayout({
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
					readoutStrip,
					readoutBatch,
					maxRank,
					width,
					experts: architecture.moe?.experts ?? 0,
					active: architecture.moe?.active ?? 1,
				})
			: prev

		if (needWorkRealloc) {
			this.#workBuf?.destroy()
			this.#workBuf = this.#createStorageBuffer(layout.floats * 4, 'workspace')
			this.#workLayout = layout
		}
		const needEntryFloats = (layers + 1) * totalLen * dimension
		if (this.#blockEntryBuf === undefined || this.#blockEntryFloats < needEntryFloats) {
			this.#blockEntryBuf?.destroy()
			this.#blockEntryBuf = this.#createStorageBuffer(needEntryFloats * 4, 'blockEntry')
			this.#blockEntryFloats = needEntryFloats
		}
		const needDResFloats = totalLen * dimension
		if (this.#dResidualBuf === undefined || this.#dResidualFloats < needDResFloats) {
			this.#dResidualBuf?.destroy()
			this.#dResidualBuf = this.#createStorageBuffer(needDResFloats * 4, 'dResidual')
			this.#dResidualFloats = needDResFloats
		}
		const deltaLayers = this.#weights.blocks.filter((b) => b.mixer === 'delta').length
		const needBoundsFloats =
			delta === undefined || deltaLayers === 0
				? 0
				: deltaLayers * segmentCount * ((CONVOLUTION_TAPS - 1) * deltaChannels + deltaMatLen)
		if (
			needBoundsFloats > 0 &&
			(this.#deltaBoundsBuf === undefined || this.#deltaBoundsFloats < needBoundsFloats)
		) {
			this.#deltaBoundsBuf?.destroy()
			this.#deltaBoundsBuf = this.#createStorageBuffer(needBoundsFloats * 4, 'deltaBounds')
			this.#deltaBoundsFloats = needBoundsFloats
		}
		if (this.#tokensCapacity < totalLen) {
			this.#tokensBuf.destroy()
			this.#tokensCapacity = totalLen
			this.#tokensBuf = this.#createStorageBuffer(this.#tokensCapacity * 4, 'tokens')
		}
		const numStrips = Math.ceil(vocabulary / layout.readout.strip)
		const needScalars = BACKWARD_LIMITS.scalarWords + layout.readout.batch * (4 + numStrips)
		if (this.#scalarCapacityFloats < needScalars) {
			this.#scalarBuf.destroy()
			this.#scalarCapacityFloats = needScalars
			this.#scalarBuf = this.#createStorageBuffer(this.#scalarCapacityFloats * 4, 'scalars')
		}
		if (vocabulary > layout.readout.strip && !this.#context.strict) {
			const cacheBytes = layout.readout.batch * Math.ceil(vocabulary / 2) * 4
			const maxAllowed = Math.min(this.#limits.buffer, BACKWARD_LIMITS.bufferLimit)
			if (
				cacheBytes <= maxAllowed &&
				(this.#readoutCacheBuffer === undefined || this.#readoutCacheBytes < cacheBytes)
			) {
				this.#readoutCacheBuffer?.destroy()
				this.#readoutCacheBuffer = this.#createStorageBuffer(cacheBytes, 'readoutCache')
				this.#readoutCacheBytes = this.#readoutCacheBuffer.size
			}
		}
		return layout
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
		readonly readoutStrip: number
		readonly readoutBatch: number
		readonly maxRank: number
		readonly width: number
		readonly experts: number
		readonly active: number
	}): GraphicsWorkLayout {
		const wyChunks = Math.max(1, Math.ceil(sizes.segLen / DELTA_WY_CHUNK))
		const wyWidth = Math.min(DELTA_WY_CHUNK, Math.max(1, sizes.segLen))
		const wyScratchFloats =
			sizes.deltaValues === 0
				? 0
				: 3 * sizes.deltaValues * wyWidth +
					6 * sizes.deltaValues * wyWidth * wyWidth +
					7 * wyWidth * sizes.deltaInner
		const allocs: readonly number[] = [
			sizes.totalLen * sizes.kvSpan, // 0: layerK
			sizes.totalLen * sizes.kvSpan, // 1: layerV
			sizes.totalLen * sizes.kvSpan, // 2: layerDK
			sizes.totalLen * sizes.kvSpan, // 3: layerDV
			sizes.segLen * sizes.dimension, // 4: xSeg
			sizes.segLen * sizes.dimension, // 5: xNormed
			sizes.segLen * sizes.dimension, // 6: xMid
			sizes.segLen * sizes.dimension, // 7: dOut
			sizes.segLen * sizes.dimension, // 8: dXMid
			sizes.segLen * sizes.dimension, // 9: dNormed
			sizes.segLen * sizes.dimension, // 10: dTmp
			sizes.segLen * sizes.maxNormHeads, // 11: normScales
			sizes.segLen * sizes.projStride, // 12: projected
			sizes.segLen * sizes.projStride, // 13: dProjected
			sizes.segLen * sizes.gatedWidth, // 14: gated
			sizes.segLen * sizes.gatedWidth, // 15: dGated
			sizes.segLen * sizes.prodWidth, // 16: product
			sizes.segLen * sizes.prodWidth, // 17: dProduct
			sizes.segLen * sizes.qWidth, // 18: qPreNorm
			sizes.segLen * sizes.qWidth, // 19: qRot
			sizes.segLen * sizes.qWidth, // 20: dQ
			sizes.segLen * sizes.qWidth, // 21: dQPre
			sizes.segLen * sizes.kvSpan, // 22: kPreNorm
			sizes.segLen * sizes.kvSpan, // 23: dKSeg
			sizes.segLen * sizes.kvSpan, // 24: dKPre
			sizes.segLen * sizes.kvSpan, // 25: vSeg
			sizes.segLen * sizes.kvSpan, // 26: dVSeg
			sizes.segLen * sizes.qWidth, // 27: attended
			sizes.segLen * sizes.qWidth, // 28: dAttended
			sizes.segLen * sizes.qWidth, // 29: dGateRaw
			sizes.segLen * sizes.queries, // 30: statsM
			sizes.segLen * sizes.queries, // 31: statsL
			(CONVOLUTION_TAPS - 1) * sizes.deltaChannels, // 32: convWin
			sizes.segLen * sizes.deltaChannels, // 33: convSum
			sizes.segLen * sizes.deltaChannels, // 34: preConv
			(CONVOLUTION_TAPS - 1) * sizes.deltaChannels, // 35: dsFuture
			sizes.segLen * sizes.deltaChannels, // 36: postConv
			sizes.segLen * sizes.deltaChannels, // 37: dPostConv
			sizes.segLen * 2 * sizes.deltaQkWidth, // 38: qkUnit
			sizes.segLen * 2 * sizes.deltaQkWidth, // 39: dQkUnit
			sizes.segLen * sizes.deltaValues, // 40: betaSig
			sizes.segLen * sizes.deltaValues, // 41: decayVal
			sizes.segLen * sizes.deltaValues, // 42: alphaRaw
			(wyChunks + 1) * sizes.deltaMatLen + wyScratchFloats, // 43: delta chunk states + WY scratch
			sizes.deltaMatLen, // 44: dState
			sizes.segLen * sizes.deltaInner, // 45: recurOut
			sizes.segLen * sizes.deltaInner, // 46: dRecurOut
			sizes.segLen * sizes.deltaInner, // 47: dqHead
			sizes.segLen * sizes.deltaInner, // 48: dkHead
			sizes.segLen * sizes.deltaInner, // 49: dvRec
			sizes.segLen * sizes.deltaValues, // 50: dBeta
			sizes.segLen * sizes.deltaValues, // 51: dDecay
			sizes.segLen * sizes.deltaValues, // 52: dBetaRaw
			sizes.segLen * sizes.deltaValues, // 53: dAlphaRaw
			sizes.segLen * sizes.deltaInner, // 54: ssmNormed
			sizes.segLen * sizes.deltaInner, // 55: dSsmNormed
			sizes.segLen * sizes.deltaInner, // 56: zGate
			sizes.segLen * sizes.deltaInner, // 57: dZGate
			sizes.readoutBatch * sizes.readoutStrip, // 58: logits
			sizes.segLen * sizes.maxRank * sizes.active, // 59: loraHidden
			sizes.segLen * sizes.maxRank * sizes.active, // 60: loraHiddenBwd
			sizes.segLen * Math.max(sizes.dimension, sizes.projStride, sizes.prodWidth), // 61: loraTmp
			sizes.segLen, // 62: tokenSlot
			sizes.segLen * sizes.queries, // 63: statsD
			...(sizes.experts === 0
				? []
				: [
						sizes.segLen * sizes.active, // 64: routes
						sizes.segLen * sizes.active, // 65: routing weights
						sizes.segLen * sizes.active, // 66: item lists
						sizes.experts + 2 + Math.ceil(sizes.experts / 32), // 67: prefix counts, fault word, mask
						sizes.segLen * sizes.experts, // 68: router logits
						sizes.segLen * sizes.active * 2 * sizes.width, // 69: item gate and up rows
						sizes.segLen * sizes.active * sizes.width, // 70: item products
						sizes.segLen * sizes.active * sizes.dimension, // 71: item outputs
						sizes.segLen * sizes.active, // 72: routing weight gradients
						sizes.segLen * sizes.active * sizes.dimension, // 73: item output gradients
						sizes.segLen * sizes.active * sizes.width, // 74: item product gradients
						sizes.segLen * sizes.active * 2 * sizes.width, // 75: item gate and up gradients
						sizes.segLen * sizes.experts, // 76: router logit gradients
					]),
		]
		const offsets: number[] = []
		let cursor = 0
		for (let i = 0; i < allocs.length; i += 1) {
			offsets.push(cursor)
			cursor += alignOffset(Math.max(4, allocs[i] ?? 0), 4)
		}
		return {
			floats: cursor,
			sequence: sizes.totalLen,
			segment: sizes.segLen,
			tokens: offsets[62] ?? 0,
			readout: {
				strip: sizes.readoutStrip,
				batch: sizes.readoutBatch,
				logits: offsets[58] ?? 0,
			},
			layer: {
				keys: offsets[0] ?? 0,
				values: offsets[1] ?? 0,
				gradients: {
					keys: offsets[2] ?? 0,
					values: offsets[3] ?? 0,
				},
			},
			residual: {
				input: offsets[4] ?? 0,
				normed: offsets[5] ?? 0,
				middle: offsets[6] ?? 0,
				scales: offsets[11] ?? 0,
				projected: offsets[12] ?? 0,
				gated: offsets[14] ?? 0,
				product: offsets[16] ?? 0,
				gradients: {
					output: offsets[7] ?? 0,
					middle: offsets[8] ?? 0,
					normed: offsets[9] ?? 0,
					scratch: offsets[10] ?? 0,
					projected: offsets[13] ?? 0,
					gated: offsets[15] ?? 0,
					product: offsets[17] ?? 0,
				},
			},
			attention: {
				queries: {
					raw: offsets[18] ?? 0,
					rotated: offsets[19] ?? 0,
					gradients: {
						raw: offsets[21] ?? 0,
						rotated: offsets[20] ?? 0,
					},
				},
				keys: {
					raw: offsets[22] ?? 0,
					gradients: {
						raw: offsets[24] ?? 0,
						segment: offsets[23] ?? 0,
					},
				},
				values: {
					segment: offsets[25] ?? 0,
					gradient: offsets[26] ?? 0,
				},
				output: offsets[27] ?? 0,
				gradients: {
					output: offsets[28] ?? 0,
					gate: offsets[29] ?? 0,
				},
				maxima: offsets[30] ?? 0,
				denominators: offsets[31] ?? 0,
				deltas: offsets[63] ?? 0,
			},
			delta: {
				convolution: {
					window: offsets[32] ?? 0,
					sum: offsets[33] ?? 0,
					input: offsets[34] ?? 0,
					carry: offsets[35] ?? 0,
					output: offsets[36] ?? 0,
					gradient: offsets[37] ?? 0,
				},
				unit: {
					values: offsets[38] ?? 0,
					gradient: offsets[39] ?? 0,
				},
				gates: {
					beta: offsets[40] ?? 0,
					decay: offsets[41] ?? 0,
					alpha: offsets[42] ?? 0,
					output: offsets[56] ?? 0,
					gradients: {
						beta: offsets[50] ?? 0,
						decay: offsets[51] ?? 0,
						raw: offsets[52] ?? 0,
						alpha: offsets[53] ?? 0,
						output: offsets[57] ?? 0,
					},
				},
				recurrence: {
					trajectory: offsets[43] ?? 0,
					state: offsets[44] ?? 0,
					output: offsets[45] ?? 0,
					gradients: {
						output: offsets[46] ?? 0,
						queries: offsets[47] ?? 0,
						keys: offsets[48] ?? 0,
						values: offsets[49] ?? 0,
					},
				},
				normed: {
					output: offsets[54] ?? 0,
					gradient: offsets[55] ?? 0,
				},
			},
			adapter: {
				forward: offsets[59] ?? 0,
				backward: offsets[60] ?? 0,
				scratch: offsets[61] ?? 0,
			},
			...(sizes.experts === 0
				? {}
				: {
						experts: {
							routes: offsets[64] ?? 0,
							weights: offsets[65] ?? 0,
							lists: offsets[66] ?? 0,
							counts: offsets[67] ?? 0,
							scores: offsets[68] ?? 0,
							gated: offsets[69] ?? 0,
							product: offsets[70] ?? 0,
							output: offsets[71] ?? 0,
							gradients: {
								weights: offsets[72] ?? 0,
								output: offsets[73] ?? 0,
								product: offsets[74] ?? 0,
								gated: offsets[75] ?? 0,
								scores: offsets[76] ?? 0,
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

	// Returns the GPUBuffer for an abstract buffer index (`0..9`).
	#resolveBuffer(index: number): GPUBuffer {
		if (index === 0 && this.#workBuf !== undefined) return this.#workBuf
		if (index === 1) return this.#weightsBuffer
		if (index === 2) return this.#paramBuf
		if (index === 3) return this.#gradBuf
		if (index === 4) return this.#firstBuf
		if (index === 5) return this.#secondBuf
		if (index === 6) return this.#scalarBuf
		if (index === 7) return this.#overlayBuf
		if (index === 8) return this.#tokensBuf
		if (index === 9 && this.#dResidualBuf !== undefined) return this.#dResidualBuf
		if (index === 10 && this.#readoutCacheBuffer !== undefined) return this.#readoutCacheBuffer
		throw new InferError(`Unknown GPU backward buffer index ${index}.`, { code: 'DEVICE' })
	}

	// Returns the state PassBinding covering #workBuf.
	#stateBinding(): PassBinding {
		const buf = this.#resolveBuffer(0)
		return { buffer: 0, offset: 0, size: buf.size }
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
			case 'lora':
				return FORWARD_PROGRAMS.lora[selection.entry]
			case 'select':
				return FORWARD_PROGRAMS.select[selection.entry]
			case 'adamw':
				return FORWARD_PROGRAMS.adamw[selection.entry]
			case 'route':
				return FORWARD_PROGRAMS.route[selection.entry]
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
					context: { program: program.name, bindings: bindings.length, slots: names.length },
				},
			)
		}
		return Object.fromEntries(
			names.map((name, index): readonly [string, GPUBufferBinding] => {
				const binding = bindings[index]
				if (binding === undefined) {
					throw new InferError(
						`The program ${program.name} binds its slot ${name} to no backward buffer.`,
						{ code: 'ARGUMENT', context: { program: program.name, slot: name } },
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
		batch.encode(
			statement.bind(this.#bindSlots(statement.program, bindings)),
			buildPassValues(statement.program.uniform.struct, parameters),
			groups,
		)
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
		this.#encodeProgram(
			batch,
			this.#selectCoreProgram(dispatch),
			dispatch.bindings,
			dispatch.parameters,
			dispatch.groups,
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

	// Copies a float slice from #blockEntryBuf into #workBuf.
	#copyEntryToWork(
		batch: WGSLBatchInterface,
		layer: number,
		t0: number,
		count: number,
		dstFloatOff: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension } = this.#context.architecture
		const srcByte = (layer * wl.sequence + t0) * dimension * 4
		const dstByte = dstFloatOff * 4
		const bytes = count * dimension * 4
		if (this.#blockEntryBuf !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: this.#blockEntryBuf, offset: srcByte },
				{ buffer: this.#workBuf, offset: dstByte },
				bytes,
			)
		}
	}

	// Copies a float slice from #workBuf into #blockEntryBuf.
	#copyWorkToEntry(
		batch: WGSLBatchInterface,
		srcFloatOff: number,
		layer: number,
		t0: number,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension } = this.#context.architecture
		const srcByte = srcFloatOff * 4
		const dstByte = (layer * wl.sequence + t0) * dimension * 4
		const bytes = count * dimension * 4
		if (this.#blockEntryBuf !== undefined && this.#workBuf !== undefined && bytes >= 4) {
			batch.copy(
				{ buffer: this.#workBuf, offset: srcByte },
				{ buffer: this.#blockEntryBuf, offset: dstByte },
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
		const gainByteOffset =
			src === undefined ? options.baseByteOffset - this.#baseByteOffset : src.offset * 4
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
			...(src === undefined ? {} : { buffer: src.buffer }),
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
		const gainBufferIdx = src === undefined ? 1 : src.buffer
		const gainWordOffset =
			src === undefined ? (options.baseByteOffset - this.#baseByteOffset) / 4 : src.offset
		const gainBuf = this.#resolveBuffer(gainBufferIdx)
		const bindings: readonly PassBinding[] = [
			this.#stateBinding(),
			{ buffer: gainBufferIdx, offset: 0, size: gainBuf.size },
			{ buffer: 3, offset: 0, size: this.#gradBuf.size },
		]
		const params = [
			options.xOffset,
			options.dyOffset,
			options.dxOffset,
			gainWordOffset,
			src?.active?.offset ?? 0,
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
			this.#dispatchBackwardPass(
				batch,
				'normBwd',
				'dgain',
				bindings,
				params,
				computePassGroups(Math.ceil(options.width / PASS_WORKGROUP), this.#limits),
			)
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
		if (needBase) {
			let runRowCursor = 0
			for (let r = 0; r < runs.length; r += 1) {
				const run = runs[r]
				if (run === undefined) continue
				const passes = buildMultiplyPasses(
					this.#limits,
					state,
					{ ...run, offset: run.offset - this.#baseByteOffset },
					{
						columns,
						count,
						source: inputOffset,
						destination: { offset: outputOffset + runRowCursor, stride: outputStride },
					},
				)
				for (const pass of passes) this.#dispatchCorePass(batch, pass)
				runRowCursor += run.rows
			}
		}
		for (const slice of slices) {
			const sec = this.#resolveSectionSource(layer, slice.target)
			if (sec !== undefined) {
				const passes = buildMultiplyPasses(
					this.#limits,
					state,
					{ offset: sec.offset * 4, format: 'F32', rows: slice.rows },
					{
						columns,
						count,
						source: inputOffset,
						destination: { offset: outputOffset + slice.offset, stride: outputStride },
						buffer: sec.buffer,
					},
				)
				for (const pass of passes) this.#dispatchCorePass(batch, pass)
			}
			const pair = this.#adapterIndex.get(`${layer}:${slice.target}`)
			if (pair !== undefined) {
				const downPasses = buildMultiplyPasses(
					this.#limits,
					state,
					{ offset: pair.down.offset * 4, format: 'F32', rows: pair.rank },
					{
						columns,
						count,
						source: inputOffset,
						destination: { offset: wl.adapter.forward, stride: pair.rank },
						buffer: 2,
					},
				)
				for (const pass of downPasses) this.#dispatchCorePass(batch, pass)
				const upPasses = buildMultiplyPasses(
					this.#limits,
					state,
					{ offset: pair.up.offset * 4, format: 'F32', rows: slice.rows },
					{
						columns: pair.rank,
						count,
						source: wl.adapter.forward,
						destination: { offset: wl.adapter.scratch, stride: slice.rows },
						buffer: 2,
					},
				)
				for (const pass of upPasses) this.#dispatchCorePass(batch, pass)
				this.#scaleCopy(batch, {
					source: wl.adapter.scratch,
					sourceStride: slice.rows,
					destination: outputOffset + slice.offset,
					destinationStride: outputStride,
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
		const gradBinding: PassBinding = { buffer: 3, offset: 0, size: this.#gradBuf.size }
		this.#zeroWorkRange(batch, dxOffset, count * columns)

		const needBase = slices.some(
			(slice) => this.#resolveSectionSource(layer, slice.target) === undefined,
		)
		for (let si = 0; si < slices.length; si += 1) {
			const slice = slices[si]
			if (slice === undefined) continue
			const pair = this.#adapterIndex.get(`${layer}:${slice.target}`)
			if (pair !== undefined) {
				const loraScale = pair.alpha / pair.rank
				// H = A @ X
				const fwdDown = buildMultiplyPasses(
					this.#limits,
					state,
					{ offset: pair.down.offset * 4, format: 'F32', rows: pair.rank },
					{
						columns,
						count,
						source: xOffset,
						destination: { offset: wl.adapter.forward, stride: pair.rank },
						buffer: 2,
					},
				)
				for (const pass of fwdDown) this.#dispatchCorePass(batch, pass)
				// dB += loraScale * dY^T @ H
				this.#dispatchCorePass(
					batch,
					buildOuterPass(this.#limits, state, gradBinding, {
						left: { offset: dyOffset + slice.offset, stride: dyStride },
						right: { offset: wl.adapter.forward, stride: pair.rank },
						destination: pair.up.offset,
						rows: slice.rows,
						columns: pair.rank,
						count,
						scale: loraScale,
						accumulate: true,
					}),
				)
				// dH = B^T @ dY
				const bwdUp = buildTransposePasses(
					this.#limits,
					state,
					{ offset: pair.up.offset * 4, format: 'F32', rows: slice.rows },
					{
						columns: pair.rank,
						count,
						source: { offset: dyOffset + slice.offset, stride: dyStride },
						destination: { offset: wl.adapter.backward, stride: pair.rank },
						accumulate: false,
						buffer: 2,
					},
				)
				for (const pass of bwdUp) this.#dispatchCorePass(batch, pass)
				// dA += loraScale * dH^T @ X
				this.#dispatchCorePass(
					batch,
					buildOuterPass(this.#limits, state, gradBinding, {
						left: { offset: wl.adapter.backward, stride: pair.rank },
						right: { offset: xOffset, stride: columns },
						destination: pair.down.offset,
						rows: pair.rank,
						columns,
						count,
						scale: loraScale,
						accumulate: true,
					}),
				)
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
				// dX += A^T @ dH_scaled
				const bwdDown = buildTransposePasses(
					this.#limits,
					state,
					{ offset: pair.down.offset * 4, format: 'F32', rows: pair.rank },
					{
						columns,
						count,
						source: { offset: wl.adapter.backward, stride: pair.rank },
						destination: { offset: dxOffset, stride: columns },
						accumulate: true,
						buffer: 2,
					},
				)
				for (const pass of bwdDown) this.#dispatchCorePass(batch, pass)
			}

			const sec = this.#resolveSectionSource(layer, slice.target)
			if (sec !== undefined) {
				if (sec.active !== undefined) {
					this.#dispatchCorePass(
						batch,
						buildOuterPass(this.#limits, state, gradBinding, {
							left: { offset: dyOffset + slice.offset, stride: dyStride },
							right: { offset: xOffset, stride: columns },
							destination: sec.active.offset,
							rows: slice.rows,
							columns,
							count,
							scale: 1,
							accumulate: true,
						}),
					)
				}
				const bwdSec = buildTransposePasses(
					this.#limits,
					state,
					{ offset: sec.offset * 4, format: 'F32', rows: slice.rows },
					{
						columns,
						count,
						source: { offset: dyOffset + slice.offset, stride: dyStride },
						destination: { offset: dxOffset, stride: columns },
						accumulate: true,
						buffer: sec.buffer,
					},
				)
				for (const pass of bwdSec) this.#dispatchCorePass(batch, pass)
				// Only zero this overridden slice of dY when a remaining base slice still runs below.
				if (needBase) {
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
		}

		if (needBase) {
			let runRowCursor = 0
			for (let r = 0; r < runs.length; r += 1) {
				const run = runs[r]
				if (run === undefined) continue
				const passes = buildTransposePasses(
					this.#limits,
					state,
					{ ...run, offset: run.offset - this.#baseByteOffset },
					{
						columns,
						count,
						source: { offset: dyOffset + runRowCursor, stride: dyStride },
						destination: { offset: dxOffset, stride: columns },
						accumulate: true,
					},
				)
				for (const pass of passes) this.#dispatchCorePass(batch, pass)
				runRowCursor += run.rows
			}
		}
	}

	// Embeds all tokens into blockEntry[0] in segments.
	#embedForward(
		batch: WGSLBatchInterface,
		tokens: Uint32Array,
		totalLen: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension } = this.#context.architecture
		const embSec = this.#resolveSectionSource(undefined, 'token_embd')
		const state = this.#stateBinding()
		const segments = computeRowPasses(0, totalLen, this.#segment)
		for (const [t0, t1] of segments) {
			const count = t1 - t0
			const slice = new Uint32Array(count)
			slice.set(tokens.subarray(t0, t1))
			// Copy token slice from #tokensBuf into #workBuf at wl.tokens
			if (this.#workBuf !== undefined && count > 0) {
				batch.copy(
					{ buffer: this.#tokensBuf, offset: t0 * 4 },
					{ buffer: this.#workBuf, offset: wl.tokens * 4 },
					count * 4,
				)
			}
			const run =
				embSec === undefined
					? {
							...this.#weights.embedding,
							offset: this.#weights.embedding.offset - this.#baseByteOffset,
						}
					: {
							offset: embSec.offset * 4,
							format: 'F32' as const,
							rows: this.#context.architecture.vocabulary,
						}
			const passes = buildEmbedPasses(this.#limits, state, run, {
				columns: dimension,
				ids: wl.tokens,
				destination: wl.residual.input,
				count,
				...(embSec === undefined ? {} : { buffer: embSec.buffer }),
			})
			for (const pass of passes) this.#dispatchCorePass(batch, pass)
			this.#scaleRows(
				batch,
				wl.residual.input,
				count,
				dimension,
				resolveArchitectureScales(this.#context.architecture).embedding,
			)
			this.#copyWorkToEntry(batch, wl.residual.input, 0, t0, count, wl)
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
	): void {
		const { architecture } = this.#context
		const { family, dimension, queries, groups, head, rotary } = architecture
		const { gated, normed, interleaved } = ARCHITECTURE_FAMILIES[family]
		const qWidth = queries * head
		const keyed = (gated ? 2 : 1) * qWidth
		const span = groups * head
		const projection = computeProjection(architecture)
		const state = this.#stateBinding()

		this.#copyEntryToWork(batch, layer, startPos, count, wl.residual.input, wl)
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
			count,
			heads: 1,
			width: dimension,
		})
		this.#linearGroupForward(batch, {
			runs: block.projection,
			columns: dimension,
			count,
			inputOffset: wl.residual.normed,
			outputOffset: wl.residual.projected,
			outputStride: projection,
			layer,
			slices: [
				{ target: 'attn_q', start: 0, rows: keyed, offset: 0 },
				{ target: 'attn_k', start: keyed, rows: span, offset: keyed },
				{ target: 'attn_v', start: keyed + span, rows: span, offset: keyed + span },
			],
			wl,
		})
		// Extract compact Q into wl.attention.queries.rotated (and K/V into layerK/layerV at startPos)
		if (gated) {
			for (let h = 0; h < queries; h += 1) {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count,
						width: head,
						source: { offset: wl.residual.projected + 2 * h * head, stride: projection },
						destination: { offset: wl.attention.queries.rotated + h * head, stride: qWidth },
					}),
				)
			}
		} else {
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count,
					width: qWidth,
					source: { offset: wl.residual.projected, stride: projection },
					destination: { offset: wl.attention.queries.rotated, stride: qWidth },
				}),
			)
		}
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: span,
				source: { offset: wl.residual.projected + keyed, stride: projection },
				destination: { offset: wl.layer.keys + startPos * span, stride: span },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: span,
				source: { offset: wl.residual.projected + keyed + span, stride: projection },
				destination: { offset: wl.layer.values + startPos * span, stride: span },
			}),
		)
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
				count,
				heads: queries,
				width: head,
			})
			this.#normalizeForward(batch, {
				layer,
				target: 'attn_k_norm',
				baseByteOffset: block.key ?? 0,
				source: wl.layer.keys + startPos * span,
				sourceStride: span,
				sourcePitch: head,
				destination: wl.layer.keys + startPos * span,
				destinationStride: span,
				destinationPitch: head,
				count,
				heads: groups,
				width: head,
			})
		}
		this.#dispatchCorePass(
			batch,
			buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
				base: wl.attention.queries.rotated,
				stride: qWidth,
				heads: queries,
				pitch: head,
				pairs: rotary / 2,
				interleaved,
				past: startPos,
				count,
				limit: this.#context.limit,
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
				base: wl.layer.keys + startPos * span,
				stride: span,
				heads: groups,
				pitch: head,
				pairs: rotary / 2,
				interleaved,
				past: startPos,
				count,
				limit: this.#context.limit,
			}),
		)
		this.#dispatchBackwardPass(
			batch,
			'attendBwd',
			'fwdStats',
			[state],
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
				wl.sequence,
				queries,
				groups,
				head,
				readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
				wl.attention.deltas,
			],
			computePassGroups(Math.ceil(count / PASS_WORKGROUP) * queries, this.#limits),
		)
		if (gated) {
			this.#dispatchCorePass(
				batch,
				buildSigmoidPass(this.#limits, state, {
					width: qWidth,
					count,
					source: {
						offset: wl.residual.projected + head,
						stride: projection,
						span: head,
						pitch: 2 * head,
					},
					destination: { offset: wl.attention.gradients.gate, stride: qWidth },
				}),
			)
			this.#dispatchCorePass(batch, {
				program: 'scale',
				bindings: [state],
				groups: computePassGroups(Math.ceil((count * qWidth) / PASS_WORKGROUP), this.#limits),
				parameters: [wl.attention.output, wl.attention.gradients.gate, count * qWidth],
			})
		}
		this.#linearGroupForward(batch, {
			runs: [block.output],
			columns: qWidth,
			count,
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
			count,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: count * dimension,
			}),
		)
		this.#feedForward(batch, layer, block, count, wl)
		this.#copyWorkToEntry(batch, wl.residual.input, layer + 1, startPos, count, wl)
	}

	// Runs one delta block forward for segment `[startPos, startPos + count)` -> blockEntry[layer + 1].
	#deltaBlockForward(
		batch: WGSLBatchInterface,
		layer: number,
		block: DeltaLayout,
		startPos: number,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { architecture } = this.#context
		const { dimension, epsilon, delta } = architecture
		if (delta === undefined) return
		const { keys, values, head } = delta
		const channels = computeChannels(delta)
		const inner = values * head
		const qkWidth = keys * head
		const stride = computeDeltaProjection(delta)
		const state = this.#stateBinding()

		this.#copyEntryToWork(batch, layer, startPos, count, wl.residual.input, wl)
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
			count,
			heads: 1,
			width: dimension,
		})
		this.#linearGroupForward(batch, {
			runs: block.projection,
			columns: dimension,
			count,
			inputOffset: wl.residual.normed,
			outputOffset: wl.residual.projected,
			outputStride: stride,
			layer,
			slices: [
				{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
				{ target: 'attn_gate', start: channels, rows: inner, offset: channels },
				{ target: 'ssm_beta', start: channels + inner, rows: values, offset: channels + inner },
				{
					target: 'ssm_alpha',
					start: channels + inner + values,
					rows: values,
					offset: channels + inner + values,
				},
			],
			wl,
		})
		// Extract preConv [count, channels], zGate [count, inner], betaSig [count, values], alphaRaw [count, values]
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: channels,
				source: { offset: wl.residual.projected, stride },
				destination: { offset: wl.delta.convolution.input, stride: channels },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: inner,
				source: { offset: wl.residual.projected + channels, stride },
				destination: { offset: wl.delta.gates.output, stride: inner },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: values,
				source: { offset: wl.residual.projected + channels + inner, stride },
				destination: { offset: wl.delta.gates.beta, stride: values },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: values,
				source: { offset: wl.residual.projected + channels + inner + values, stride },
				destination: { offset: wl.delta.gates.decay, stride: values },
			}),
		)

		// Convolve forward using convolveBwd.fwd -> writes convSum and postConv, then advance convWin
		const convSec = this.#resolveSectionSource(layer, 'ssm_conv1d')
		const tapBufIdx = convSec === undefined ? 1 : convSec.buffer
		const tapWordOff =
			convSec === undefined ? (block.taps - this.#baseByteOffset) / 4 : convSec.offset
		const tapBuf = this.#resolveBuffer(tapBufIdx)
		this.#dispatchBackwardPass(
			batch,
			'convolveBwd',
			'fwd',
			[
				state,
				{ buffer: tapBufIdx, offset: 0, size: tapBuf.size },
				{ buffer: 3, offset: 0, size: this.#gradBuf.size },
			],
			[
				wl.delta.convolution.input,
				wl.delta.convolution.sum,
				wl.delta.convolution.window,
				wl.delta.convolution.gradient,
				wl.delta.convolution.carry,
				wl.delta.convolution.output,
				tapWordOff,
				0,
				count,
				channels,
				0,
			],
			computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
		)
		// Update convWin to last 3 preConv rows for the next segment
		this.#advanceConvWindow(
			batch,
			wl.delta.convolution.window,
			wl.delta.convolution.input,
			count,
			channels,
		)

		// Unit normalize Q and K rows in postConv (first 2 * keys * head)
		this.#dispatchCorePass(
			batch,
			buildUnitPass(this.#limits, state, {
				base: wl.delta.convolution.output,
				stride: channels,
				rows: 2 * keys,
				width: head,
				count,
				epsilon,
			}),
		)
		// Pack q, k, v compactly for Compact WY recurrence (reuse wl.delta.convolution.gradient for V because channels >= inner)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: 2 * qkWidth,
				source: { offset: wl.delta.convolution.output, stride: channels },
				destination: { offset: wl.delta.unit.values, stride: 2 * qkWidth },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: inner,
				source: { offset: wl.delta.convolution.output + 2 * qkWidth, stride: channels },
				destination: { offset: wl.delta.convolution.gradient, stride: inner },
			}),
		)
		// Sigmoid on betaSig, log-decay into wl.delta.gates.decay
		this.#dispatchCorePass(
			batch,
			buildSigmoidPass(this.#limits, state, {
				width: values,
				count,
				source: { offset: wl.delta.gates.beta, stride: values, span: values, pitch: values },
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
			count,
			values,
		)
		// Split qkUnit [count, 2*qkWidth] into compact q (wl.delta.unit.gradient) and k (wl.delta.unit.gradient + count*qkWidth)
		const qOff = wl.delta.unit.gradient
		const kOff = wl.delta.unit.gradient + count * qkWidth
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: qkWidth,
				source: { offset: wl.delta.unit.values, stride: 2 * qkWidth },
				destination: { offset: qOff, stride: qkWidth },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: qkWidth,
				source: { offset: wl.delta.unit.values + qkWidth, stride: 2 * qkWidth },
				destination: { offset: kOff, stride: qkWidth },
			}),
		)
		// Run Difference-Form Compact WY forward across chunks -> chunkStates + recurOut
		const matLen = values * head * head
		const wyScratchOff =
			wl.delta.recurrence.trajectory +
			(Math.max(1, Math.ceil(wl.segment / DELTA_WY_CHUNK)) + 1) * matLen
		const wyChunks = Math.ceil(count / DELTA_WY_CHUNK)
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
			scaleBits: readFloatBits(1 / Math.sqrt(head)),
			writeEndState: true,
		})
		// Advance S[0] = S[end] for the next segment
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count: 1,
				width: matLen,
				source: { offset: wl.delta.recurrence.trajectory + wyChunks * matLen, stride: matLen },
				destination: { offset: wl.delta.recurrence.trajectory, stride: matLen },
			}),
		)
		// ssm_norm + SiLU(zGate) * ssmNormed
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
			count,
			heads: values,
			width: head,
		})
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: inner,
				source: { offset: wl.delta.gates.output, stride: inner },
				destination: { offset: wl.residual.gated, stride: 2 * inner },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: inner,
				source: { offset: wl.delta.normed.output, stride: inner },
				destination: { offset: wl.residual.gated + inner, stride: 2 * inner },
			}),
		)
		this.#dispatchCorePass(
			batch,
			buildGatePass(this.#limits, state, {
				source: wl.residual.gated,
				destination: wl.residual.product,
				width: inner,
				count,
			}),
		)
		this.#linearGroupForward(batch, {
			runs: [block.output],
			columns: inner,
			count,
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
			count,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: count * dimension,
			}),
		)
		this.#feedForward(batch, layer, block, count, wl)
		this.#copyWorkToEntry(batch, wl.residual.input, layer + 1, startPos, count, wl)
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
					source: { offset: preConv + (count - 3) * channels, stride: channels },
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
					source: { offset: convWin + 2 * channels, stride: channels },
					destination: { offset: convWin, stride: channels },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 2,
					width: channels,
					source: { offset: preConv, stride: channels },
					destination: { offset: convWin + channels, stride: channels },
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
					source: { offset: convWin + 2 * channels, stride: channels },
					destination: { offset: convWin + channels, stride: channels },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: 1,
					width: channels,
					source: { offset: preConv, stride: channels },
					destination: { offset: convWin + 2 * channels, stride: channels },
				}),
			)
		}
	}

	// Runs one block's feed-forward half forward in #workBuf (`xSeg += ffn(xSeg)`).
	#feedForward(
		batch: WGSLBatchInterface,
		layer: number,
		block: BlockLayout,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { family, dimension, width, moe } = this.#context.architecture
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		const state = this.#stateBinding()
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
			count,
			heads: 1,
			width: dimension,
		})
		if (block.experts !== undefined && wl.experts !== undefined && moe !== undefined) {
			this.#expertRows(batch, layer, block.experts, count, wl)
			this.#dispatchCorePass(
				batch,
				buildMixturePass(this.#limits, state, {
					output: { offset: wl.experts.output, stride: dimension },
					weights: wl.experts.weights,
					active: moe.active,
					destination: { offset: wl.residual.normed, stride: dimension },
					count,
					width: dimension,
					accumulate: false,
				}),
			)
		} else {
			this.#linearGroupForward(batch, {
				runs: block.gate,
				columns: dimension,
				count,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.gated,
				outputStride: 2 * width,
				layer,
				slices: [
					{ target: 'ffn_gate', start: 0, rows: width, offset: 0 },
					{ target: 'ffn_up', start: width, rows: width, offset: width },
				],
				wl,
			})
			this.#dispatchCorePass(
				batch,
				buildGatePass(this.#limits, state, {
					source: wl.residual.gated,
					destination: wl.residual.product,
					width,
					count,
				}),
			)
			this.#linearGroupForward(batch, {
				runs: [block.down],
				columns: width,
				count,
				inputOffset: wl.residual.product,
				outputOffset: wl.residual.normed,
				outputStride: dimension,
				layer,
				slices: [{ target: 'ffn_down', start: 0, rows: dimension, offset: 0 }],
				wl,
			})
		}
		this.#scaleRows(
			batch,
			wl.residual.normed,
			count,
			dimension,
			resolveArchitectureScales(this.#context.architecture).residual,
		)
		this.#dispatchCorePass(
			batch,
			buildAddPass(this.#limits, state, {
				base: wl.residual.input,
				source: wl.residual.normed,
				length: count * dimension,
			}),
		)
	}

	// Runs FFN recomputation + backward in #workBuf: input `wl.residual.middle` and `wl.residual.gradients.output`, output `wl.residual.gradients.middle = dOut + dXMidFromFfn`.
	#feedBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: BlockLayout,
		count: number,
		wl: GraphicsWorkLayout,
	): void {
		const { family, dimension, width } = this.#context.architecture
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		const state = this.#stateBinding()

		// Recompute ffn_norm(xMid), ffn_gate, ffn_up, SwiGLU product.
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
			count,
			heads: 1,
			width: dimension,
		})
		if (block.experts !== undefined) {
			this.#expertBackward(batch, layer, block.experts, count, wl)
		} else {
			this.#linearGroupForward(batch, {
				runs: block.gate,
				columns: dimension,
				count,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.gated,
				outputStride: 2 * width,
				layer,
				slices: [
					{ target: 'ffn_gate', start: 0, rows: width, offset: 0 },
					{ target: 'ffn_up', start: width, rows: width, offset: width },
				],
				wl,
			})
			this.#dispatchCorePass(
				batch,
				buildGatePass(this.#limits, state, {
					source: wl.residual.gated,
					destination: wl.residual.product,
					width,
					count,
				}),
			)

			// Backward through ffn_down -> dProduct
			this.#linearGroupBackward(batch, {
				runs: [block.down],
				columns: width,
				count,
				xOffset: wl.residual.product,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.output, count, wl),
				dyStride: dimension,
				dxOffset: wl.residual.gradients.product,
				layer,
				slices: [{ target: 'ffn_down', start: 0, rows: dimension, offset: 0 }],
				wl,
			})

			// SwiGLU backward: gated + dProduct -> dGated ([dGate, dUp] interleaved with stride 2 * width)
			this.#dispatchBackwardPass(
				batch,
				'swigluBwd',
				'main',
				[state],
				[
					wl.residual.gated,
					wl.residual.gradients.product,
					wl.residual.gradients.gated,
					width,
					count,
				],
				computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), this.#limits),
			)

			// Backward through ffn_gate + ffn_up -> dNormed
			this.#linearGroupBackward(batch, {
				runs: block.gate,
				columns: dimension,
				count,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.gated,
				dyStride: 2 * width,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: [
					{ target: 'ffn_gate', start: 0, rows: width, offset: 0 },
					{ target: 'ffn_up', start: width, rows: width, offset: width },
				],
				wl,
			})
		}

		// Copy dOut into dXMid, then accumulate normBwd.dx into dXMid
		this.#dispatchCorePass(
			batch,
			buildCopyPass(this.#limits, state, {
				count,
				width: dimension,
				source: { offset: wl.residual.gradients.output, stride: dimension },
				destination: { offset: wl.residual.gradients.middle, stride: dimension },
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
			rows: count,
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
			slices: [{ target: 'ffn_gate_inp', start: 0, rows: moe.experts, offset: 0 }],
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
		const source = { offset: wl.residual.normed, stride: dimension, spread: moe.active }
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
		this.#dispatchCorePass(
			batch,
			buildGatePass(this.#limits, state, {
				source: rows.gated,
				destination: rows.product,
				width,
				count: items,
			}),
		)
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
		return section === undefined
			? [{ ...base, offset: base.offset - this.#baseByteOffset }, 1]
			: [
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
			readonly source: { readonly offset: number; readonly stride: number; readonly spread: number }
			readonly destination: { readonly offset: number; readonly stride: number }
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
				source: { offset: wl.adapter.forward, stride: pair.rank, spread: 1 },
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
			readonly input: { readonly offset: number; readonly stride: number; readonly spread: number }
			readonly gradient: { readonly offset: number; readonly stride: number }
			readonly destination: { readonly offset: number; readonly stride: number }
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
		const hidden = { offset: wl.adapter.forward, stride: pair.rank, spread: 1 }
		const lowered = { offset: wl.adapter.backward, stride: pair.rank, spread: 1 }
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
		this.#dispatchBackwardPass(
			batch,
			'swigluBwd',
			'main',
			[state],
			[scratch.gated, scratch.gradients.product, scratch.gradients.gated, width, items],
			computePassGroups(Math.ceil((items * width) / PASS_WORKGROUP), this.#limits),
		)
		const input = { offset: wl.residual.normed, stride: dimension, spread: moe.active }
		this.#expertGradient(batch, layer, 'ffn_gate_exps', experts, wl, {
			rows: width,
			columns: dimension,
			count: items,
			input,
			gradient: { offset: scratch.gradients.gated, stride: 2 * width },
			destination: { offset: scratch.gradients.output, stride: dimension },
			accumulate: false,
		})
		this.#expertGradient(batch, layer, 'ffn_up_exps', experts, wl, {
			rows: width,
			columns: dimension,
			count: items,
			input,
			gradient: { offset: scratch.gradients.gated + width, stride: 2 * width },
			destination: { offset: scratch.gradients.output, stride: dimension },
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
			slices: [{ target: 'ffn_gate_inp', start: 0, rows: moe.experts, offset: 0 }],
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
			readonly source?: { readonly offset: number; readonly stride: number }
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
		this.#dispatchBackwardPass(
			batch,
			'mixtureBwd',
			entry,
			[this.#stateBinding(), { buffer: 3, offset: 0, size: this.#gradBuf.size }],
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
				destination,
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

	// Runs final RMSNorm + strip-mined cross-entropy forward & backward on GPU.
	#readoutBackward(
		batch: WGSLBatchInterface,
		totalRows: number,
		prompt: number,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		gradScale: number,
		wl: GraphicsWorkLayout,
	): void {
		const { dimension, layers, vocabulary } = this.#context.architecture
		const state = this.#stateBinding()
		const gradBinding: PassBinding = { buffer: 3, offset: 0, size: this.#gradBuf.size }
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
		const vocabPairs = Math.ceil(vocabulary / 2)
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
			this.#readoutCacheBytes >= batchSize * vocabPairs * 4
		const lossBindings: readonly PassBinding[] = [
			state,
			{ buffer: 8, offset: 0, size: this.#tokensBuf.size },
			{ buffer: 6, offset: 0, size: this.#scalarBuf.size },
		]
		const lossCacheBindings: readonly PassBinding[] =
			useCache && this.#readoutCacheBuffer !== undefined
				? [...lossBindings, { buffer: 10, offset: 0, size: this.#readoutCacheBuffer.size }]
				: lossBindings

		for (const [t0, t1] of segments) {
			const hitStart = Math.max(t0, prompt - 1)
			const hitEnd = Math.min(t1, totalRows - 1)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			this.#copyEntryToWork(batch, layers, hitStart, hitCount, wl.residual.input, wl)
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
				count: hitCount,
				heads: 1,
				width: dimension,
			})
			this.#zeroWorkRange(batch, wl.residual.gradients.normed, hitCount * dimension)

			for (let batchStart = 0; batchStart < hitCount; batchStart += batchSize) {
				const batchCount = Math.min(batchSize, hitCount - batchStart)
				const targetStart = hitStart + batchStart + 1

				// Pass 1: online logsumexp across vocabulary strips (and pack shifted f16 cache when active).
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
						batchCount,
					)
					this.#scaleRows(batch, wl.readout.logits, batchCount, vRows, inverse)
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
								batchCount,
								vRows,
								v0,
								v0 === 0 ? 1 : 0,
								readFloatBits(gradScale),
								vocabPairs,
								peaksOffset,
								numStrips,
								stripIndex,
							],
							computePassGroups(batchCount, this.#limits),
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
								batchCount,
								vRows,
								v0,
								v0 === 0 ? 1 : 0,
								readFloatBits(gradScale),
							],
							computePassGroups(batchCount, this.#limits),
						)
					}
				}
				// Finalize batch loss into scalars[0]
				this.#dispatchBackwardPass(
					batch,
					'lossStrip',
					'finalize',
					lossBindings,
					[
						wl.readout.logits,
						targetStart,
						statsOffset,
						logprobsOffset,
						0,
						batchCount,
						stripWidth,
						0,
						0,
						readFloatBits(gradScale),
					],
					[1, 1, 1],
				)

				// Pass 2: form dZ strip (from f16 readout cache or full f32 recompute) and accumulate dNormed += dZ @ W_out (+ dW_out if active).
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const stripIndex = Math.floor(v0 / stripWidth)
					const vRows = Math.min(stripWidth, vocabulary - v0)
					if (useCache) {
						const stripPairs = Math.ceil(vRows / 2)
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
								batchCount,
								vRows,
								v0,
								0,
								readFloatBits(gradScale),
								vocabPairs,
								peaksOffset,
								numStrips,
								stripIndex,
							],
							computePassGroups(
								Math.ceil((batchCount * stripPairs) / PASS_WORKGROUP),
								this.#limits,
							),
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
								batchCount,
							)
							this.#scaleRows(batch, wl.readout.logits, batchCount, vRows, inverse)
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
								batchCount,
								vRows,
								v0,
								0,
								readFloatBits(gradScale),
							],
							computePassGroups(Math.ceil((batchCount * vRows) / PASS_WORKGROUP), this.#limits),
						)
					}
					this.#scaleRows(batch, wl.readout.logits, batchCount, vRows, inverse)
					if (readoutSec === undefined && readoutBase.format === 'Q8_0') {
						this.#dispatchReadoutQ8Transpose(
							batch,
							readoutBase,
							v0,
							vRows,
							wl.readout.logits,
							wl.residual.gradients.normed + batchStart * dimension,
							batchCount,
						)
					} else {
						const transRun =
							readoutSec === undefined
								? {
										offset: readoutBase.offset - this.#baseByteOffset + v0 * rowBytes,
										format: readoutBase.format,
										rows: vRows,
									}
								: {
										offset: (readoutSec.offset + v0 * dimension) * 4,
										format: 'F32' as const,
										rows: vRows,
									}
						const transPasses = buildTransposePasses(this.#limits, state, transRun, {
							columns: dimension,
							count: batchCount,
							source: { offset: wl.readout.logits, stride: vRows },
							destination: {
								offset: wl.residual.gradients.normed + batchStart * dimension,
								stride: dimension,
							},
							accumulate: true,
							...(readoutSec === undefined ? {} : { buffer: readoutSec.buffer }),
						})
						for (const pass of transPasses) this.#dispatchCorePass(batch, pass)
					}
					if (readoutSec?.active !== undefined) {
						this.#dispatchCorePass(
							batch,
							buildOuterPass(this.#limits, state, gradBinding, {
								left: { offset: wl.readout.logits, stride: vRows },
								right: { offset: wl.residual.normed + batchStart * dimension, stride: dimension },
								destination: readoutSec.active.offset + v0 * dimension,
								rows: vRows,
								columns: dimension,
								count: batchCount,
								scale: 1,
								accumulate: true,
							}),
						)
					}
				}
			}

			// Backward through final output_norm -> dOut -> copy into #dResidualBuf
			this.#normalizeBackward(batch, {
				layer: undefined,
				target: 'output_norm',
				baseByteOffset: this.#weights.norm,
				xOffset: wl.residual.input,
				dyOffset: wl.residual.gradients.normed,
				dxOffset: wl.residual.gradients.output,
				scalesOffset: wl.residual.scales,
				rows: hitCount,
				width: dimension,
				accumulateDx: false,
			})
			this.#copyWorkToDRes(batch, wl.residual.gradients.output, hitStart, hitCount)
		}
	}

	// Builds aligned repacked Q8_0 code and scale bindings for vocabulary rows [v0, v0 + vRows).
	#buildReadoutQ8Bindings(
		readoutBase: MatrixLayout,
		v0: number,
		vRows: number,
	): readonly [codes: PassBinding, scales: PassBinding, codesOffset: number, scalesOffset: number] {
		const { dimension } = this.#context.architecture
		const baseOff = readoutBase.offset - this.#baseByteOffset
		const codesStart = baseOff + v0 * dimension
		const scalesStart = baseOff + readoutBase.rows * dimension + v0 * (dimension / 16)
		const [codes, codesOffset] = buildPassBinding(
			1,
			codesStart,
			codesStart + vRows * dimension,
			this.#limits,
		)
		const [scales, scalesOffset] = buildPassBinding(
			1,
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
		this.#dispatchCorePass(batch, {
			program: 'transpose',
			format: 'Q8_0',
			bindings: [this.#stateBinding(), codes, scales],
			groups: tiled
				? [Math.ceil(dimension / PASS_GEMM_TILE), Math.ceil(count / PASS_GEMM_TILE), 1]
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
		const run =
			readoutSec === undefined
				? {
						offset: readoutBase.offset - this.#baseByteOffset + v0 * rowBytes,
						format: readoutBase.format,
						rows: vRows,
					}
				: {
						offset: (readoutSec.offset + v0 * dimension) * 4,
						format: 'F32' as const,
						rows: vRows,
					}
		const passes = buildMultiplyPasses(this.#limits, this.#stateBinding(), run, {
			columns: dimension,
			count,
			source: inputOffset,
			destination: { offset: outputOffset, stride: vRows },
			...(readoutSec === undefined ? {} : { buffer: readoutSec.buffer }),
		})
		for (const pass of passes) this.#dispatchCorePass(batch, pass)
	}

	// Runs one attention block backward across all segments in reverse order on GPU.
	#attentionBlockBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: AttentionLayout,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		totalLen: number,
		wl: GraphicsWorkLayout,
	): void {
		const { architecture } = this.#context
		const { family, dimension, queries, groups, head, rotary } = architecture
		const { gated, normed, interleaved } = ARCHITECTURE_FAMILIES[family]
		const qWidth = queries * head
		const keyed = (gated ? 2 : 1) * qWidth
		const span = groups * head
		const projection = computeProjection(architecture)
		const state = this.#stateBinding()

		// Recompute full-layer K, V into layerK, layerV and zero layerDK, layerDV.
		for (const [t0, t1] of segments) {
			const segLen = t1 - t0
			this.#copyEntryToWork(batch, layer, t0, segLen, wl.residual.input, wl)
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
				count: segLen,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupForward(batch, {
				runs: block.projection,
				columns: dimension,
				count: segLen,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.projected,
				outputStride: projection,
				layer,
				slices: [
					{ target: 'attn_q', start: 0, rows: keyed, offset: 0 },
					{ target: 'attn_k', start: keyed, rows: span, offset: keyed },
					{ target: 'attn_v', start: keyed + span, rows: span, offset: keyed + span },
				],
				wl,
			})
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.residual.projected + keyed, stride: projection },
					destination: { offset: wl.layer.keys + t0 * span, stride: span },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.residual.projected + keyed + span, stride: projection },
					destination: { offset: wl.layer.values + t0 * span, stride: span },
				}),
			)
			if (normed) {
				this.#normalizeForward(batch, {
					layer,
					target: 'attn_k_norm',
					baseByteOffset: block.key ?? 0,
					source: wl.layer.keys + t0 * span,
					sourceStride: span,
					sourcePitch: head,
					destination: wl.layer.keys + t0 * span,
					destinationStride: span,
					destinationPitch: head,
					count: segLen,
					heads: groups,
					width: head,
				})
			}
			this.#dispatchCorePass(
				batch,
				buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
					base: wl.layer.keys + t0 * span,
					stride: span,
					heads: groups,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					limit: this.#context.limit,
				}),
			)
		}
		this.#zeroWorkRange(batch, wl.layer.gradients.keys, totalLen * span)
		this.#zeroWorkRange(batch, wl.layer.gradients.values, totalLen * span)

		// Reverse segment sweep.
		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			const [t0, t1] = seg
			const segLen = t1 - t0
			this.#copyEntryToWork(batch, layer, t0, segLen, wl.residual.input, wl)
			this.#copyDResToWork(batch, t0, segLen, wl.residual.gradients.output)

			// Recompute attention forward for segment s -> xMid, attended, statsM, statsL, qPreNorm, kPreNorm, qRot, projected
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
				count: segLen,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupForward(batch, {
				runs: block.projection,
				columns: dimension,
				count: segLen,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.projected,
				outputStride: projection,
				layer,
				slices: [
					{ target: 'attn_q', start: 0, rows: keyed, offset: 0 },
					{ target: 'attn_k', start: keyed, rows: span, offset: keyed },
					{ target: 'attn_v', start: keyed + span, rows: span, offset: keyed + span },
				],
				wl,
			})
			if (gated) {
				for (let h = 0; h < queries; h += 1) {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: segLen,
							width: head,
							source: { offset: wl.residual.projected + 2 * h * head, stride: projection },
							destination: { offset: wl.attention.queries.raw + h * head, stride: qWidth },
						}),
					)
				}
			} else {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.residual.projected, stride: projection },
						destination: { offset: wl.attention.queries.raw, stride: qWidth },
					}),
				)
			}
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.residual.projected + keyed, stride: projection },
					destination: { offset: wl.attention.keys.raw, stride: span },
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
					count: segLen,
					heads: queries,
					width: head,
				})
			} else {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.attention.queries.raw, stride: qWidth },
						destination: { offset: wl.attention.queries.rotated, stride: qWidth },
					}),
				)
			}
			this.#dispatchCorePass(
				batch,
				buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
					base: wl.attention.queries.rotated,
					stride: qWidth,
					heads: queries,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					limit: this.#context.limit,
				}),
			)
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				'fwdStats',
				[state],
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
					totalLen,
					queries,
					groups,
					head,
					readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
					wl.attention.deltas,
				],
				computePassGroups(Math.ceil(segLen / PASS_WORKGROUP) * queries, this.#limits),
			)
			// Save pre-gate attended in wl.attention.queries.gradients.raw temporarily if gated, and form post-gate into wl.attention.queries.gradients.rotated
			const outInput = gated ? wl.attention.queries.gradients.rotated : wl.attention.output
			if (gated) {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.attention.output, stride: qWidth },
						destination: { offset: wl.attention.queries.gradients.rotated, stride: qWidth },
					}),
				)
				this.#dispatchCorePass(
					batch,
					buildSigmoidPass(this.#limits, state, {
						width: qWidth,
						count: segLen,
						source: {
							offset: wl.residual.projected + head,
							stride: projection,
							span: head,
							pitch: 2 * head,
						},
						destination: { offset: wl.attention.gradients.gate, stride: qWidth },
					}),
				)
				this.#dispatchCorePass(batch, {
					program: 'scale',
					bindings: [state],
					groups: computePassGroups(Math.ceil((segLen * qWidth) / PASS_WORKGROUP), this.#limits),
					parameters: [
						wl.attention.queries.gradients.rotated,
						wl.attention.gradients.gate,
						segLen * qWidth,
					],
				})
			}
			this.#linearGroupForward(batch, {
				runs: [block.output],
				columns: qWidth,
				count: segLen,
				inputOffset: outInput,
				outputOffset: wl.residual.middle,
				outputStride: dimension,
				layer,
				slices: [{ target: 'attn_output', start: 0, rows: dimension, offset: 0 }],
				wl,
			})
			this.#scaleRows(
				batch,
				wl.residual.middle,
				segLen,
				dimension,
				resolveArchitectureScales(architecture).residual,
			)
			this.#dispatchCorePass(
				batch,
				buildAddPass(this.#limits, state, {
					base: wl.residual.middle,
					source: wl.residual.input,
					length: segLen * dimension,
				}),
			)

			// FFN backward: (xMid, dOut) -> dXMid (overwrites xNormed, gated, product, dNormed)
			this.#feedBackward(batch, layer, block, segLen, wl)

			// Backward through attn_output -> dAttended (or dGatedAttended)
			this.#linearGroupBackward(batch, {
				runs: [block.output],
				columns: qWidth,
				count: segLen,
				xOffset: outInput,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.middle, segLen, wl),
				dyStride: dimension,
				dxOffset: wl.attention.gradients.output,
				layer,
				slices: [{ target: 'attn_output', start: 0, rows: dimension, offset: 0 }],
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
						segLen,
					],
					computePassGroups(Math.ceil((segLen * qWidth) / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.attention.queries.gradients.raw, stride: qWidth },
						destination: { offset: wl.attention.gradients.output, stride: qWidth },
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
				totalLen,
				queries,
				groups,
				head,
				readFloatBits(architecture.scales?.attention ?? 1 / Math.sqrt(head)),
				wl.attention.deltas,
			]
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				'prepDelta',
				[state],
				attendParams,
				computePassGroups(segLen * queries, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				'bwdQ',
				[state],
				attendParams,
				computePassGroups(Math.ceil(segLen / PASS_WORKGROUP) * queries, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'attendBwd',
				'bwdKV',
				[state],
				attendParams,
				computePassGroups(
					Math.ceil(Math.min(totalLen, t0 + segLen) / PASS_WORKGROUP) * groups,
					this.#limits,
				),
			)

			// Copy accumulated layerDK[t0..t1], layerDV[t0..t1] into dKSeg, dVSeg
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.layer.gradients.keys + t0 * span, stride: span },
					destination: { offset: wl.attention.keys.gradients.segment, stride: span },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.layer.gradients.values + t0 * span, stride: span },
					destination: { offset: wl.attention.values.gradient, stride: span },
				}),
			)

			// Inverse RoPE on dQ and dKSeg
			this.#dispatchCorePass(
				batch,
				buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
					base: wl.attention.queries.gradients.rotated,
					stride: qWidth,
					heads: queries,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					mode: 'inverse',
					limit: this.#context.limit,
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildRotatePass(this.#limits, state, this.#rotaryByteOffset, {
					base: wl.attention.keys.gradients.segment,
					stride: span,
					heads: groups,
					pitch: head,
					pairs: rotary / 2,
					interleaved,
					past: t0,
					count: segLen,
					mode: 'inverse',
					limit: this.#context.limit,
				}),
			)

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
					rows: segLen * queries,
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
					rows: segLen * groups,
					width: head,
					accumulateDx: false,
				})
			} else {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.attention.queries.gradients.rotated, stride: qWidth },
						destination: { offset: wl.attention.queries.gradients.raw, stride: qWidth },
					}),
				)
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: span,
						source: { offset: wl.attention.keys.gradients.segment, stride: span },
						destination: { offset: wl.attention.keys.gradients.raw, stride: span },
					}),
				)
			}

			// Pack [dQ_or_interleaved(dQPre, dGateRaw), dKPre, dVSeg] into dProjected
			if (gated) {
				for (let h = 0; h < queries; h += 1) {
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: segLen,
							width: head,
							source: { offset: wl.attention.queries.gradients.raw + h * head, stride: qWidth },
							destination: {
								offset: wl.residual.gradients.projected + 2 * h * head,
								stride: projection,
							},
						}),
					)
					this.#dispatchCorePass(
						batch,
						buildCopyPass(this.#limits, state, {
							count: segLen,
							width: head,
							source: { offset: wl.attention.gradients.gate + h * head, stride: qWidth },
							destination: {
								offset: wl.residual.gradients.projected + (2 * h + 1) * head,
								stride: projection,
							},
						}),
					)
				}
			} else {
				this.#dispatchCorePass(
					batch,
					buildCopyPass(this.#limits, state, {
						count: segLen,
						width: qWidth,
						source: { offset: wl.attention.queries.gradients.raw, stride: qWidth },
						destination: { offset: wl.residual.gradients.projected, stride: projection },
					}),
				)
			}
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.attention.keys.gradients.raw, stride: span },
					destination: { offset: wl.residual.gradients.projected + keyed, stride: projection },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: span,
					source: { offset: wl.attention.values.gradient, stride: span },
					destination: {
						offset: wl.residual.gradients.projected + keyed + span,
						stride: projection,
					},
				}),
			)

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
				count: segLen,
				heads: 1,
				width: dimension,
			})
			// Backward through Q/K/V projections -> dNormed
			this.#linearGroupBackward(batch, {
				runs: block.projection,
				columns: dimension,
				count: segLen,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.projected,
				dyStride: projection,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: [
					{ target: 'attn_q', start: 0, rows: keyed, offset: 0 },
					{ target: 'attn_k', start: keyed, rows: span, offset: keyed },
					{ target: 'attn_v', start: keyed + span, rows: span, offset: keyed + span },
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
				rows: segLen,
				width: dimension,
				accumulateDx: true,
			})
			this.#copyWorkToDRes(batch, wl.residual.gradients.middle, t0, segLen)
		}
	}

	// Runs one DeltaNet block backward in reverse segment order with exact dS and dsFuture handoffs.
	#deltaBlockBackward(
		batch: WGSLBatchInterface,
		layer: number,
		block: DeltaLayout,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		deltaLayerOrd: number,
		deltaBoundStride: number,
		wl: GraphicsWorkLayout,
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

		// Zero reverse-time dState and dsFuture before the last segment.
		this.#zeroWorkRange(batch, wl.delta.recurrence.state, matLen)
		this.#zeroWorkRange(batch, wl.delta.convolution.carry, winLen)

		const convSec = this.#resolveSectionSource(layer, 'ssm_conv1d')
		const tapBufIdx = convSec === undefined ? 1 : convSec.buffer
		const tapWordOff =
			convSec === undefined ? (block.taps - this.#baseByteOffset) / 4 : convSec.offset
		const tapBuf = this.#resolveBuffer(tapBufIdx)
		const biasSec = this.#resolveSectionSource(layer, 'ssm_dt')
		const factorSec = this.#resolveSectionSource(layer, 'ssm_a')
		const biasBufIdx = biasSec === undefined ? 1 : biasSec.buffer
		const factorBufIdx = factorSec === undefined ? 1 : factorSec.buffer
		const biasWordOff =
			biasSec === undefined ? (block.bias - this.#baseByteOffset) / 4 : biasSec.offset
		const factorWordOff =
			factorSec === undefined ? (block.decay - this.#baseByteOffset) / 4 : factorSec.offset

		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			const [t0, t1] = seg
			const segLen = t1 - t0
			const boundFloatOff = (deltaLayerOrd * segments.length + s) * deltaBoundStride

			// Load segment inputs, boundary (convWin, trajS[0]), and upstream dOut.
			this.#copyEntryToWork(batch, layer, t0, segLen, wl.residual.input, wl)
			this.#copyDResToWork(batch, t0, segLen, wl.residual.gradients.output)
			this.#copyBoundsToWork(batch, boundFloatOff, wl.delta.convolution.window, winLen)
			this.#copyBoundsToWork(batch, boundFloatOff + winLen, wl.delta.recurrence.trajectory, matLen)

			// Recompute segment forward from boundary.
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
				count: segLen,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupForward(batch, {
				runs: block.projection,
				columns: dimension,
				count: segLen,
				inputOffset: wl.residual.normed,
				outputOffset: wl.residual.projected,
				outputStride: stride,
				layer,
				slices: [
					{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
					{ target: 'attn_gate', start: channels, rows: inner, offset: channels },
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
					count: segLen,
					width: channels,
					source: { offset: wl.residual.projected, stride },
					destination: { offset: wl.delta.convolution.input, stride: channels },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.residual.projected + channels, stride },
					destination: { offset: wl.delta.gates.output, stride: inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: values,
					source: { offset: wl.residual.projected + channels + inner, stride },
					destination: { offset: wl.delta.gates.beta, stride: values },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: values,
					source: { offset: wl.residual.projected + channels + inner + values, stride },
					destination: { offset: wl.delta.gates.alpha, stride: values },
				}),
			)
			// Convolve forward -> convSum (pre-SiLU) and postConv (post-SiLU, pre-unit)
			this.#dispatchBackwardPass(
				batch,
				'convolveBwd',
				'fwd',
				[
					state,
					{ buffer: tapBufIdx, offset: 0, size: tapBuf.size },
					{ buffer: 3, offset: 0, size: this.#gradBuf.size },
				],
				[
					wl.delta.convolution.input,
					wl.delta.convolution.sum,
					wl.delta.convolution.window,
					wl.delta.convolution.gradient,
					wl.delta.convolution.carry,
					wl.delta.convolution.output,
					tapWordOff,
					0,
					segLen,
					channels,
					0,
				],
				computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
			)
			// Copy pre-unit Q/K from postConv into qkUnit, then unit-normalize qkUnit in place -> keep postConv intact as pre-unit!
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: 2 * qkWidth,
					source: { offset: wl.delta.convolution.output, stride: channels },
					destination: { offset: wl.delta.unit.values, stride: 2 * qkWidth },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildUnitPass(this.#limits, state, {
					base: wl.delta.unit.values,
					stride: 2 * qkWidth,
					rows: 2 * keys,
					width: head,
					count: segLen,
					epsilon,
				}),
			)
			// Pack compact q (dQkUnit), k (dQkUnit + segLen*qkWidth), v (dPostConv) for deltaRecurBwd
			const qOff = wl.delta.unit.gradient
			const kOff = wl.delta.unit.gradient + segLen * qkWidth
			const vOff = wl.delta.convolution.gradient
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: qkWidth,
					source: { offset: wl.delta.unit.values, stride: 2 * qkWidth },
					destination: { offset: qOff, stride: qkWidth },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: qkWidth,
					source: { offset: wl.delta.unit.values + qkWidth, stride: 2 * qkWidth },
					destination: { offset: kOff, stride: qkWidth },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.convolution.output + 2 * qkWidth, stride: channels },
					destination: { offset: vOff, stride: inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildSigmoidPass(this.#limits, state, {
					width: values,
					count: segLen,
					source: { offset: wl.delta.gates.beta, stride: values, span: values, pitch: values },
					destination: { offset: wl.delta.gates.beta, stride: values },
				}),
			)
			this.#dispatchDeltaLogDecay(
				batch,
				state,
				layer,
				block,
				wl.delta.gates.alpha,
				wl.delta.gates.decay,
				segLen,
				values,
			)
			const wyScratchOff =
				wl.delta.recurrence.trajectory +
				(Math.max(1, Math.ceil(wl.segment / DELTA_WY_CHUNK)) + 1) * matLen
			const scaleBits = readFloatBits(1 / Math.sqrt(head))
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
				count: segLen,
				heads: values,
				width: head,
			})
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.gates.output, stride: inner },
					destination: { offset: wl.residual.gated, stride: 2 * inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.normed.output, stride: inner },
					destination: { offset: wl.residual.gated + inner, stride: 2 * inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildGatePass(this.#limits, state, {
					source: wl.residual.gated,
					destination: wl.residual.product,
					width: inner,
					count: segLen,
				}),
			)
			this.#linearGroupForward(batch, {
				runs: [block.output],
				columns: inner,
				count: segLen,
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
				segLen,
				dimension,
				resolveArchitectureScales(architecture).residual,
			)
			this.#dispatchCorePass(
				batch,
				buildAddPass(this.#limits, state, {
					base: wl.residual.middle,
					source: wl.residual.input,
					length: segLen * dimension,
				}),
			)

			// FFN backward: (xMid, dOut) -> dXMid
			this.#feedBackward(batch, layer, block, segLen, wl)

			// Rebuild gated = [zGate, ssmNormed] and product = SiLU(zGate) * ssmNormed (feedBackward reused gated/product!)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.gates.output, stride: inner },
					destination: { offset: wl.residual.gated, stride: 2 * inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.normed.output, stride: inner },
					destination: { offset: wl.residual.gated + inner, stride: 2 * inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildGatePass(this.#limits, state, {
					source: wl.residual.gated,
					destination: wl.residual.product,
					width: inner,
					count: segLen,
				}),
			)

			// Backward through ssm_out -> dProduct
			this.#linearGroupBackward(batch, {
				runs: [block.output],
				columns: inner,
				count: segLen,
				xOffset: wl.residual.product,
				dyOffset: this.#branchGradient(batch, wl.residual.gradients.middle, segLen, wl),
				dyStride: dimension,
				dxOffset: wl.residual.gradients.product,
				layer,
				slices: [{ target: 'ssm_out', start: 0, rows: dimension, offset: 0 }],
				wl,
			})
			// Backward through SiLU(zGate) * ssmNormed -> dGated = [dZGate, dSsmNormed]
			this.#dispatchBackwardPass(
				batch,
				'swigluBwd',
				'main',
				[state],
				[
					wl.residual.gated,
					wl.residual.gradients.product,
					wl.residual.gradients.gated,
					inner,
					segLen,
				],
				computePassGroups(Math.ceil((segLen * inner) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.residual.gradients.gated, stride: 2 * inner },
					destination: { offset: wl.delta.gates.gradients.output, stride: inner },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.residual.gradients.gated + inner, stride: 2 * inner },
					destination: { offset: wl.delta.normed.gradient, stride: inner },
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
				rows: segLen * values,
				width: head,
				accumulateDx: false,
			})
			// Backward through Difference-Form Compact WY DeltaNet recurrence (updates wl.delta.recurrence.state in place!)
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
			})
			// Backward through unit-normalization of Q and K (pre-unit is in wl.delta.convolution.output, post-unit in wl.delta.unit.values, dY in qOff/kOff)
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
					segLen,
					readFloatBits(epsilon),
				],
				computePassGroups(segLen * keys, this.#limits),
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
					segLen,
					readFloatBits(epsilon),
				],
				computePassGroups(segLen * keys, this.#limits),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.recurrence.gradients.values, stride: inner },
					destination: { offset: wl.delta.convolution.gradient + 2 * qkWidth, stride: channels },
				}),
			)
			// Backward through 4-tap depthwise conv1d + SiLU (updates dsFuture in place, writes dPreConv into wl.delta.convolution.output)
			this.#dispatchBackwardPass(
				batch,
				'convolveBwd',
				'bwd',
				[
					state,
					{ buffer: tapBufIdx, offset: 0, size: tapBuf.size },
					{ buffer: 3, offset: 0, size: this.#gradBuf.size },
				],
				[
					wl.delta.convolution.input,
					wl.delta.convolution.sum,
					wl.delta.convolution.window,
					wl.delta.convolution.gradient,
					wl.delta.convolution.carry,
					wl.delta.convolution.output,
					tapWordOff,
					convSec?.active?.offset ?? 0,
					segLen,
					channels,
					convSec?.active !== undefined ? 1 : 0,
				],
				computePassGroups(Math.ceil(channels / PASS_WORKGROUP), this.#limits),
			)
			// Backward through beta sigmoid and alpha/dt/A softplus log-decay
			this.#dispatchBackwardPass(
				batch,
				'deltaDecayBwd',
				'main',
				[
					state,
					{ buffer: biasBufIdx, offset: 0, size: this.#resolveBuffer(biasBufIdx).size },
					{ buffer: factorBufIdx, offset: 0, size: this.#resolveBuffer(factorBufIdx).size },
					{ buffer: 3, offset: 0, size: this.#gradBuf.size },
				],
				[
					wl.delta.gates.alpha,
					wl.delta.gates.beta,
					wl.delta.gates.gradients.beta,
					wl.delta.gates.gradients.decay,
					wl.delta.gates.gradients.raw,
					wl.delta.gates.gradients.alpha,
					biasWordOff,
					factorWordOff,
					biasSec?.active?.offset ?? 0,
					factorSec?.active?.offset ?? 0,
					segLen,
					values,
					biasSec?.active !== undefined ? 1 : 0,
					factorSec?.active !== undefined ? 1 : 0,
				],
				computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits),
			)

			// Pack [dPreConv (in wl.delta.convolution.output), dZGate, dBetaRaw, dAlphaRaw] into wl.residual.gradients.projected
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: channels,
					source: { offset: wl.delta.convolution.output, stride: channels },
					destination: { offset: wl.residual.gradients.projected, stride },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: inner,
					source: { offset: wl.delta.gates.gradients.output, stride: inner },
					destination: { offset: wl.residual.gradients.projected + channels, stride },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: values,
					source: { offset: wl.delta.gates.gradients.raw, stride: values },
					destination: { offset: wl.residual.gradients.projected + channels + inner, stride },
				}),
			)
			this.#dispatchCorePass(
				batch,
				buildCopyPass(this.#limits, state, {
					count: segLen,
					width: values,
					source: { offset: wl.delta.gates.gradients.alpha, stride: values },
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
				count: segLen,
				heads: 1,
				width: dimension,
			})
			this.#linearGroupBackward(batch, {
				runs: block.projection,
				columns: dimension,
				count: segLen,
				xOffset: wl.residual.normed,
				dyOffset: wl.residual.gradients.projected,
				dyStride: stride,
				dxOffset: wl.residual.gradients.normed,
				layer,
				slices: [
					{ target: 'attn_qkv', start: 0, rows: channels, offset: 0 },
					{ target: 'attn_gate', start: channels, rows: inner, offset: channels },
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
				rows: segLen,
				width: dimension,
				accumulateDx: true,
			})
			this.#copyWorkToDRes(batch, wl.residual.gradients.middle, t0, segLen)
		}
	}

	// Scatter-adds dResidual into active token_embd gradients on GPU.
	#scatterEmbeddingGrad(
		batch: WGSLBatchInterface,
		totalLen: number,
		embGradOffset: number,
		_wl: GraphicsWorkLayout,
	): void {
		const { dimension } = this.#context.architecture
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
		this.#dispatchBackwardPass(
			batch,
			'scatterEmb',
			'main',
			[
				{ buffer: 9, offset: 0, size: this.#dResidualBuf.size },
				{ buffer: 8, offset: 0, size: this.#tokensBuf.size },
				{ buffer: 3, offset: 0, size: this.#gradBuf.size },
			],
			[0, embGradOffset, totalLen, dimension],
			computePassGroups(Math.ceil(dimension / PASS_WORKGROUP), this.#limits),
		)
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
		const biasBufIdx = biasSec === undefined ? 1 : biasSec.buffer
		const factorBufIdx = factorSec === undefined ? 1 : factorSec.buffer
		const biasWordOff =
			biasSec === undefined ? (block.bias - this.#baseByteOffset) / 4 : biasSec.offset
		const factorWordOff =
			factorSec === undefined ? (block.decay - this.#baseByteOffset) / 4 : factorSec.offset
		this.#dispatchBackwardPass(
			batch,
			'deltaDecayBwd',
			'logDecayFwd',
			[
				state,
				{ buffer: biasBufIdx, offset: 0, size: this.#resolveBuffer(biasBufIdx).size },
				{ buffer: factorBufIdx, offset: 0, size: this.#resolveBuffer(factorBufIdx).size },
				{ buffer: 3, offset: 0, size: this.#gradBuf.size },
			],
			[alphaOffset, 0, 0, outOffset, 0, 0, biasWordOff, factorWordOff, 0, 0, count, values, 0, 0],
			computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits),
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
		} = options
		const qkWidth = keys * head
		const inner = values * head
		const matLen = values * head * head
		const chunkCount = Math.ceil(count / DELTA_WY_CHUNK)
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
				scratchOffset,
				cLen,
				keys,
				values,
				head,
				scaleBits,
			]
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyLam',
				[state],
				params,
				computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyGram',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * cLen) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wySolve',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyProjB',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wySolveR',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyFwdOut',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			if (writeEndState || c + 1 < chunkCount) {
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyFwdState',
					[state],
					params,
					computePassGroups(Math.ceil(matLen / PASS_WORKGROUP), this.#limits),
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
		} = options
		const qkWidth = keys * head
		const inner = values * head
		const matLen = values * head * head
		const chunkCount = Math.ceil(count / DELTA_WY_CHUNK)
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
				scratchOffset,
				cLen,
				keys,
				values,
				head,
				scaleBits,
			]
			if (c < chunkCount - 1) {
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyLam',
					[state],
					params,
					computePassGroups(Math.ceil(values / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyGram',
					[state],
					params,
					computePassGroups(Math.ceil((values * cLen * cLen) / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wySolve',
					[state],
					params,
					computePassGroups(Math.ceil((values * cLen) / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wyProjB',
					[state],
					params,
					computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
				)
				this.#dispatchBackwardPass(
					batch,
					'deltaRecurBwd',
					'wySolveR',
					[state],
					params,
					computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
				)
			}
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdDSK',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdDB',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdPairs',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * cLen) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdQK',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen * head) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdBetaLam',
				[state],
				params,
				computePassGroups(Math.ceil((values * cLen) / PASS_WORKGROUP), this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdLogSuffix',
				[state],
				params,
				computePassGroups(values, this.#limits),
			)
			this.#dispatchBackwardPass(
				batch,
				'deltaRecurBwd',
				'wyBwdStateUpdate',
				[state],
				params,
				computePassGroups(Math.ceil(matLen / PASS_WORKGROUP), this.#limits),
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
			],
			computePassGroups(Math.ceil((count * qkWidth) / PASS_WORKGROUP), this.#limits),
		)
	}
}
