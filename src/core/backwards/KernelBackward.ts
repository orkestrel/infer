import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterOptions,
	AdapterPair,
	AttentionCache,
	AttentionLayout,
	BackwardInterface,
	BlockLayout,
	CompactTensor,
	DeltaCache,
	DeltaLayout,
	DeltaWYScratch,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	ExpertFeedLayout,
	KernelBackwardOptions,
	MatrixLayout,
	MemoryLayout,
	OptimizerStep,
	ParameterReading,
	ParameterState,
	SectionEntry,
	SectionFormat,
	SectionOptions,
	SectionTarget,
	StackedMatrixLayout,
	StepReading,
	TokenSpan,
	TrainAdapterSlot,
	TrainPlan,
	TrainSectionPlan,
	TrainSectionSlot,
	TrainSlot,
	WeightLayout,
} from '../types.js'
import {
	attempt,
	isArray,
	isObject,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptionFields,
} from '@orkestrel/contract'
import {
	ADAPTER_TARGETS,
	ADAPTER_TARGET_SPECS,
	ARCHITECTURE_FAMILIES,
	ATTEND_TILE,
	BACKWARD_SEGMENT,
	BLOCK_TENSORS,
	CONVOLUTION_TAPS,
	DELTA_WY_CHUNK,
	FORWARD_CHUNK,
	GGUF_BLOCKS,
	SECTION_NORM_TARGETS,
	SECTION_TARGETS,
	SECTION_TARGET_SUFFIXES,
	SECTION_TENSOR_PATTERN,
	VOCABULARY_STRIP,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	accumulateSectionGradient,
	addScaledSlice,
	applyAdapterPair,
	applySectionMatrix,
	backwardAdapterPair,
	backwardAttentionTile,
	backwardConvolveRows,
	backwardDeltaLogDecay,
	backwardDeltaWY,
	backwardExpertRouter,
	backwardNormRows,
	backwardRotaryRows,
	backwardSwiGLU,
	backwardUnitRows,
	checkDestroyed,
	checkOptimizerStep,
	checkSignal,
	checkTokenSpan,
	checkTrainPlan,
	computeChannels,
	computeDeltaLogDecay,
	computeDeltaProjection,
	computeExpertRoute,
	computeMasses,
	computeMemoryLayout,
	computeMixers,
	computeParameterReading,
	computeProjection,
	computeRotaryAxes,
	computeRotaryTable,
	computeRowPasses,
	computeRowScale,
	computeSectionOrdinal,
	computeSigmoid,
	computeTensorDimensions,
	createDeltaWYScratch,
	decodeCompactTensor,
	digestParameterPayload,
	encodeCompactTensor,
	exponentiate,
	fillAdapterDown,
	forwardDeltaWY,
	multiplyDequantRows,
	multiplyTransposeRows,
	multiplyTransposeSection,
	quoteFaultText,
	readBaseMatrix,
	resolveAdapterTargets,
	resolveArchitectureScales,
	resolveSectionTargets,
	resolveSpanWeights,
	scaleSlice,
	selectLisaLayers,
	sliceMatrixRuns,
	stepAdamW,
	widenTensor,
	writeNormedRows,
	writeSequenceRows,
	writeUnitRows,
	yieldTurn,
} from '../helpers.js'
import { isParameterState } from '../validators.js'

/**
 * Runs exact analytical backward passes, 64-token segment activation checkpointing, quantized base
 * transpose multiplies, decoupled AdamW optimization, checkpoint snapshotting, and adapter/section
 * export on the CPU over immutable base weights.
 *
 * @remarks
 * Base weights remain frozen in `context.memory` in their native quantized or floating formats; no
 * training operation mutates base bytes. Supports `mode: 'adapter'` (LoRA) and `mode: 'section'`
 * (static surgical unfreezing and LISA block rotation with compact `BF16`/`Q8_0`/`F32` inactive
 * overlays and persistent anchor norms) across both `llama` and `qwen35` architectures, tied and
 * untied readout heads.
 *
 * @example
 * ```ts
 * const backward = new KernelBackward({ context, weights, executor })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * await backward.zero()
 * const reading = await backward.accumulate({ tokens: Uint32Array.of(1, 2, 3, 4), prompt: 2 })
 * reading.count // 2
 * await backward.destroy()
 * ```
 */
export class KernelBackward implements BackwardInterface {
	readonly #context: ExecutorContext
	readonly #weights: WeightLayout
	readonly #executor: ExecutorInterface
	readonly #base: Digest | undefined
	readonly #layout: MemoryLayout
	readonly #rotary: Float64Array
	readonly #axes: readonly number[]
	readonly #view: Float32Array
	readonly #wyScratch: DeltaWYScratch | undefined
	#plan: TrainPlan | undefined
	#segment = BACKWARD_SEGMENT
	#adapters: readonly TrainAdapterSlot[] = []
	readonly #adapterIndex = new Map<string, TrainAdapterSlot>()
	readonly #sections = new Map<string, TrainSectionSlot>()
	readonly #overlays = new Map<string, CompactTensor>()
	readonly #overlayMeta = new Map<
		string,
		{
			readonly name: string
			readonly layer?: number
			readonly target: SectionTarget
			readonly rows: number
			readonly columns: number
			readonly experts?: number
		}
	>()
	#lisaPool: readonly number[] = []
	readonly #lisaActive = new Set<number>()
	#lisaTargets: readonly SectionTarget[] = []
	#lisaBlocks = 1
	#lisaInterval: number | undefined
	#lisaFormat: SectionFormat = 'BF16'
	#lisaStochastic = false
	#lisaSeed = 0
	readonly #names = new Set<string>()
	readonly #compensations = new Map<string, Float32Array>()
	#compensated = false
	#destroyed = false

	/**
	 * Creates a CPU backward engine over a started executor's context and a base model's weights.
	 *
	 * @param options - The started executor's context, base weight layout, executor, and optional base digest
	 */
	constructor(options: KernelBackwardOptions) {
		const { context, weights, executor, base } = resolveOptionFields(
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
				executor: requiredOption(
					(value): value is ExecutorInterface =>
						isObject(value) &&
						'shared' in value &&
						'start' in value &&
						'multiply' in value &&
						'destroy' in value,
				),
				base: optionalOption(isString),
			} satisfies OptionFieldsFor<KernelBackwardOptions>,
			{
				door: 'KernelBackward',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'KernelBackward')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		this.#context = context
		this.#weights = weights
		this.#executor = executor
		this.#base = base
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#rotary = computeRotaryTable(context.architecture, context.limit)
		this.#axes = computeRotaryAxes(context.architecture)
		this.#view = new Float32Array(context.memory.buffer)
		const { delta } = context.architecture
		this.#wyScratch =
			delta === undefined ? undefined : createDeltaWYScratch(delta.head, DELTA_WY_CHUNK, delta.keys)
	}

	/**
	 * Initializes trainable parameter slabs and AdamW moment buffers for a LoRA adapter or full-rank
	 * section training plan.
	 *
	 * @param plan - The training mode, checkpoint segment width, and target selection
	 */
	async configure(plan: TrainPlan): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const { architecture } = this.#context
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
		checkTrainPlan(snapshot, architecture)
		this.#plan = snapshot
		this.#segment = Math.min(
			snapshot.segment ?? BACKWARD_SEGMENT,
			Math.min(this.#context.limit, FORWARD_CHUNK),
		)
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
		this.#names.clear()
		this.#compensations.clear()
		this.#compensated = false
		if (snapshot.mode === 'adapter') {
			this.#configureAdapter(snapshot)
			return
		}
		this.#configureSection(snapshot)
	}

	/** Clears all active accumulated gradient buffers to zero ahead of a new optimizer batch. */
	async zero(): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		this.#requirePlan()
		for (const pair of this.#adapters) {
			pair.down.gradients.fill(0)
			pair.up.gradients.fill(0)
		}
		for (const entry of this.#sections.values()) {
			entry.slot.gradients.fill(0)
		}
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes for one token span, adding its
	 * exact parameter gradients into the active gradient accumulators.
	 *
	 * @param example - The token sequence, prompt length, and optional loss weight
	 * @param signal - Cancels the pass; it then rejects with the `ABORT` code
	 * @returns The example's cross-entropy loss and scored token count
	 */
	async accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading> {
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
		const gradScale = scale / count
		const segments = computeRowPasses(0, totalLen, this.#segment)

		// Checkpointed forward pass: store only block-entry residuals and DeltaNet segment boundaries.
		const blockEntry: Float32Array[] = Array.from(
			{ length: layers + 1 },
			() => new Float32Array(totalLen * dimension),
		)
		const deltaBounds = new Map<
			number,
			Array<{ readonly window: Float32Array; readonly matrix: Float64Array }>
		>()
		const entryZero = blockEntry[0]
		if (entryZero !== undefined) {
			this.#embedForward(tokens, entryZero)
		}

		for (let layer = 0; layer < layers; layer += 1) {
			if (layer > 0) {
				await yieldTurn()
				checkSignal(signal, 'The backward pass')
			}
			const block = this.#weights.blocks[layer]
			const xIn = blockEntry[layer]
			const xOut = blockEntry[layer + 1]
			if (block === undefined || xIn === undefined || xOut === undefined) continue
			if (block.mixer === 'attention') {
				for (const [t0, t1] of segments) {
					this.#attentionBlockForward(layer, block, xIn, xOut, t0, t1 - t0)
				}
			} else if (delta !== undefined) {
				const cache = this.#readDeltaCache(layer)
				this.#view.fill(0, cache.window, cache.matrix + delta.values * delta.head * delta.head)
				const list: Array<{ readonly window: Float32Array; readonly matrix: Float64Array }> = []
				deltaBounds.set(layer, list)
				const winLen = (CONVOLUTION_TAPS - 1) * computeChannels(delta)
				const matLen = delta.values * delta.head * delta.head
				const carryMatrix = new Float64Array(matLen)
				for (const [t0, t1] of segments) {
					list.push({
						window: this.#view.slice(cache.window, cache.window + winLen),
						matrix: carryMatrix.slice(),
					})
					this.#deltaBlockForward(layer, block, cache, xIn, xOut, t0, t1 - t0, carryMatrix)
				}
			}
		}

		await yieldTurn()
		checkSignal(signal, 'The backward pass')

		// Final RMSNorm + strip-mined cross-entropy forward & backward.
		const dResidual = new Float32Array(totalLen * dimension)
		const lastEntry = blockEntry[layers] ?? new Float32Array(totalLen * dimension)
		const tokenLosses = example.detailed === true ? new Float32Array(count) : undefined
		const lossSum = this.#readoutBackward(
			tokens,
			prompt,
			lastEntry,
			dResidual,
			segments,
			gradScale,
			tokenLosses,
			spanWeights?.gradScales,
			spanWeights?.lossWeightsF64,
		)

		// Reverse layer sweep with single-block segment recomputation.
		for (let layer = layers - 1; layer >= 0; layer -= 1) {
			await yieldTurn()
			checkSignal(signal, 'The backward pass')
			const block = this.#weights.blocks[layer]
			const xIn = blockEntry[layer]
			if (block === undefined || xIn === undefined) continue
			if (block.mixer === 'attention') {
				this.#attentionBlockBackward(layer, block, xIn, dResidual, segments, totalLen)
			} else if (delta !== undefined) {
				const bounds = deltaBounds.get(layer) ?? []
				this.#deltaBlockBackward(layer, block, xIn, dResidual, segments, bounds)
			}
		}

		// Input embedding scatter-add when token_embd is active in section mode.
		const embSlot = this.#sections.get('top:token_embd')
		if (embSlot !== undefined) {
			const embeddingScale = resolveArchitectureScales(architecture).embedding
			for (let t = 0; t < totalLen; t += 1) {
				const id = tokens[t] ?? 0
				const gBase = id * dimension
				const dBase = t * dimension
				for (let lane = 0; lane < dimension; lane += 1) {
					embSlot.slot.gradients[gBase + lane] = Math.fround(
						(embSlot.slot.gradients[gBase + lane] ?? 0) +
							(dResidual[dBase + lane] ?? 0) * embeddingScale,
					)
				}
			}
		}

		const meanLoss = (spanWeights === undefined ? lossSum / count : lossSum) * scale
		if (example.detailed === true && tokenLosses !== undefined) {
			return { loss: meanLoss, count, losses: tokenLosses }
		}
		return { loss: meanLoss, count }
	}

	/**
	 * Runs teacher-forced forward and segmented backward passes over a batch of token spans, adding
	 * every example's gradients sequentially into the active accumulators and returning each
	 * example's reading in input order.
	 *
	 * @param examples - The ordered token sequences, prompt boundaries, and optional loss multipliers
	 * @param signal - Cancels the batch; it then rejects with the `ABORT` code
	 * @returns Ordered mean cross-entropy loss and scored token count per example
	 */
	async batch(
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
		const readings: StepReading[] = []
		for (const example of examples) readings.push(await this.accumulate(example, signal))
		return readings
	}

	/**
	 * Clips accumulated gradients to `update.clip`, applies one decoupled AdamW step in place,
	 * rotates LISA blocks when scheduled, and returns the pre-clip global L2 gradient norm.
	 *
	 * @param update - The optimizer step index, learning rate, decay, moments, epsilon, and clip bound
	 * @param signal - Cancels the step; it then rejects with the `ABORT` code
	 * @returns The pre-clip global L2 gradient norm
	 */
	async step(update: OptimizerStep, signal?: AbortSignal): Promise<number> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The optimizer step')
		checkOptimizerStep(update, this.#names)
		const gradScale = update.scale ?? 1
		const slots = this.#activeSlots()
		let normSq = 0
		for (let s = 0; s < slots.length; s += 1) {
			const slot = slots[s]
			if (slot === undefined) continue
			const grad = slot.gradients
			for (let index = 0; index < grad.length; index += 1) {
				const val = (grad[index] ?? 0) * gradScale
				normSq += val * val
			}
		}
		const norm = Math.sqrt(normSq)
		const clipScale = update.clip > 0 && norm > update.clip ? update.clip / (norm + 1e-12) : 1
		const compensated = update.compensated === true
		if (compensated) {
			this.#compensated = true
		} else {
			this.#compensations.clear()
			this.#compensated = false
		}
		if (plan.mode === 'adapter') {
			for (const slot of slots) {
				const comp = compensated
					? this.#resolveCompensation(slot.name, slot.values.length)
					: undefined
				stepAdamW(
					slot.values,
					slot.gradients,
					slot.first,
					slot.second,
					update,
					gradScale,
					clipScale,
					update.step,
					slot.name,
					slot.shape,
					comp,
				)
			}
		} else {
			const keys = [...this.#sections.keys()].toSorted((left, right) =>
				this.#compareSectionKey(left, right),
			)
			for (const key of keys) {
				const entry = this.#sections.get(key)
				if (entry === undefined) continue
				const localStep = this.#computeSectionStep(entry, update.step)
				const comp = compensated
					? this.#resolveCompensation(entry.name, entry.slot.values.length)
					: undefined
				stepAdamW(
					entry.slot.values,
					entry.slot.gradients,
					entry.slot.first,
					entry.slot.second,
					update,
					gradScale,
					clipScale,
					localStep,
					entry.name,
					entry.slot.shape,
					comp,
				)
			}
		}
		if (
			plan.mode === 'section' &&
			this.#lisaInterval !== undefined &&
			update.step % this.#lisaInterval === 0
		) {
			this.#rotateLisa(Math.floor(update.step / this.#lisaInterval), update.step)
		}
		return norm
	}

	/**
	 * Measures every active trainable tensor's gradient, peak, weight, and projected AdamW update
	 * norms in `Float64` without mutating parameters, gradients, or moments. Readings follow
	 * `snapshot` order and omit inactive LISA overlays.
	 *
	 * @param update - The optimizer step hyperparameters the following `step` call will apply
	 * @param signal - Cancels the measurement; it then rejects with the `ABORT` code
	 * @returns Ordered diagnostic readings for each active trainable tensor
	 */
	async measure(update: OptimizerStep, signal?: AbortSignal): Promise<readonly ParameterReading[]> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The parameter measurement')
		checkOptimizerStep(update, this.#names)
		const gradScale = update.scale ?? 1
		const slots = this.#activeSlots()
		let normSq = 0
		for (let s = 0; s < slots.length; s += 1) {
			const slot = slots[s]
			if (slot === undefined) continue
			const grad = slot.gradients
			for (let index = 0; index < grad.length; index += 1) {
				const val = (grad[index] ?? 0) * gradScale
				normSq += val * val
			}
		}
		const norm = Math.sqrt(normSq)
		const clipScale = update.clip > 0 && norm > update.clip ? update.clip / (norm + 1e-12) : 1
		const out: ParameterReading[] = []
		if (plan.mode === 'adapter') {
			for (const pair of this.#adapters) {
				const downComp = this.#compensations.get(pair.down.name)
				const upComp = this.#compensations.get(pair.up.name)
				out.push(
					computeParameterReading(
						{
							name: pair.down.name,
							shape: pair.down.shape,
							values: pair.down.values,
							first: pair.down.first,
							second: pair.down.second,
							...(downComp === undefined ? {} : { compensation: downComp }),
						},
						pair.down.gradients,
						update,
						clipScale,
						update.step,
					),
					computeParameterReading(
						{
							name: pair.up.name,
							shape: pair.up.shape,
							values: pair.up.values,
							first: pair.up.first,
							second: pair.up.second,
							...(upComp === undefined ? {} : { compensation: upComp }),
						},
						pair.up.gradients,
						update,
						clipScale,
						update.step,
					),
				)
			}
			return Object.freeze(out)
		}
		const keys = [...this.#sections.keys()].toSorted((left, right) =>
			this.#compareSectionKey(left, right),
		)
		for (const key of keys) {
			const entry = this.#sections.get(key)
			if (entry === undefined) continue
			const localStep = this.#computeSectionStep(entry, update.step)
			const comp = this.#compensations.get(entry.name)
			out.push(
				computeParameterReading(
					{
						name: entry.name,
						shape: entry.slot.shape,
						values: entry.slot.values,
						first: entry.slot.first,
						second: entry.slot.second,
						...(comp === undefined ? {} : { compensation: comp }),
					},
					entry.slot.gradients,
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
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The checkpoint snapshot')
		if (plan.mode === 'adapter') {
			const out: ParameterState[] = []
			for (const pair of this.#adapters) {
				out.push(
					{
						name: pair.down.name,
						shape: [...pair.down.shape],
						values: pair.down.values.slice(),
						first: pair.down.first.slice(),
						second: pair.down.second.slice(),
						...(this.#compensated
							? {
									compensation:
										this.#compensations.get(pair.down.name)?.slice() ??
										new Float32Array(pair.down.values.length),
								}
							: {}),
					},
					{
						name: pair.up.name,
						shape: [...pair.up.shape],
						values: pair.up.values.slice(),
						first: pair.up.first.slice(),
						second: pair.up.second.slice(),
						...(this.#compensated
							? {
									compensation:
										this.#compensations.get(pair.up.name)?.slice() ??
										new Float32Array(pair.up.values.length),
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
					shape: [...active.slot.shape],
					values: active.slot.values.slice(),
					first: active.slot.first.slice(),
					second: active.slot.second.slice(),
					...(this.#compensated
						? {
								compensation:
									this.#compensations.get(active.name)?.slice() ??
									new Float32Array(active.slot.values.length),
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
					shape:
						meta.experts !== undefined
							? [meta.experts, meta.rows, meta.columns]
							: meta.rows === 1
								? [meta.columns]
								: [meta.rows, meta.columns],
					values: decodeCompactTensor(compact),
					first: new Float32Array(0),
					second: new Float32Array(0),
				})
			}
		}
		return Object.freeze(out)
	}

	/**
	 * Restores trainable parameter values and AdamW moments from a prior checkpoint snapshot,
	 * preserving exact bit-for-bit continuation across both adapter and section/LISA plans.
	 *
	 * @param states - Ordered `F32` parameter and moment triples previously returned by `snapshot`
	 * @param signal - Cancels the restore; it then rejects with the `ABORT` code
	 */
	async restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The checkpoint restore')
		for (const state of states) {
			if (!isParameterState(state)) {
				throw new InferError('A checkpoint restore state is malformed.', { code: 'ARGUMENT' })
			}
		}
		if (plan.mode === 'adapter') {
			const byName = new Map<string, TrainSlot>()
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
					state.values.length !== slot.values.length ||
					state.first.length !== slot.first.length ||
					state.second.length !== slot.second.length ||
					(state.compensation !== undefined && state.compensation.length !== slot.values.length)
				) {
					throw new InferError(
						`Checkpoint restore tensor ${quoteFaultText(state.name)} has mismatched shape or moments.`,
						{ code: 'BINDING', context: { name: state.name } },
					)
				}
				seen.add(state.name)
			}
			this.#compensations.clear()
			const hasCompensation = states.some(
				(state) => state.compensation !== undefined && state.compensation.length > 0,
			)
			this.#compensated = hasCompensation
			for (const state of states) {
				const slot = byName.get(state.name)
				if (slot === undefined) continue
				slot.values.set(state.values)
				slot.first.set(state.first)
				slot.second.set(state.second)
				slot.gradients.fill(0)
				if (hasCompensation) {
					this.#compensations.set(
						slot.name,
						state.compensation !== undefined
							? state.compensation.slice()
							: new Float32Array(slot.values.length),
					)
				}
			}
			return
		}
		this.#restoreSection(states)
	}

	/**
	 * Materializes the trained parameters as immutable `AdapterOptions` or `SectionOptions` with a
	 * deterministic SHA-256 digest over the exported tensor bytes.
	 *
	 * @param signal - Cancels the export; it then rejects with the `ABORT` code
	 * @returns Immutable adapter or section patch options
	 */
	async export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions> {
		checkDestroyed(this.#destroyed, 'The backward engine')
		const plan = this.#requirePlan()
		checkSignal(signal, 'The trained export')
		const { family } = this.#context.architecture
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
					down: pair.down.values.slice(),
					up: pair.up.values.slice(),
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
				entries.push(
					Object.freeze({
						name: active.name,
						...(active.layer === undefined ? {} : { layer: active.layer }),
						target: active.target,
						rows: active.rows,
						columns: active.columns,
						values: active.slot.values.slice(),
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

	/** Releases all training parameter slabs and marks the backward engine destroyed. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		this.#plan = undefined
		this.#adapters = []
		this.#adapterIndex.clear()
		this.#sections.clear()
		this.#overlays.clear()
		this.#overlayMeta.clear()
		this.#lisaActive.clear()
	}

	// Computes the deterministic local AdamW step for a section slot so checkpoint resume is bit-exact.
	#computeSectionStep(entry: TrainSectionSlot, globalStep: number): number {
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

	// Returns the active training plan or refuses with ARGUMENT when configure has not run.
	#requirePlan(): TrainPlan {
		if (this.#plan === undefined) {
			throw new InferError(
				'The backward engine has not been configured; call configure(plan) first.',
				{
					code: 'ARGUMENT',
				},
			)
		}
		return this.#plan
	}

	// Initializes LoRA adapter slots for all configured layers and targets.
	#configureAdapter(plan: TrainPlan): void {
		const adapter = plan.adapter
		if (adapter === undefined) return
		const { architecture } = this.#context
		const layers =
			adapter.layers ?? Array.from({ length: architecture.layers }, (_, index) => index)
		const baseSeed = adapter.seed ?? 0
		const slots: TrainAdapterSlot[] = []
		for (const layer of layers) {
			for (const target of resolveAdapterTargets(architecture, layer, adapter.targets)) {
				const dims = computeTensorDimensions(`${target}.weight`, architecture)
				const columns = dims[0] ?? 1
				const rows = dims[1] ?? 1
				const experts = dims[2]
				const expertCount = experts ?? 1
				const downValues = new Float32Array(expertCount * adapter.rank * columns)
				const pairSeed =
					(baseSeed * 1_664_525 + layer * 10_007 + ADAPTER_TARGETS.indexOf(target) * 97 + 1) >>> 0
				fillAdapterDown(downValues, columns, pairSeed)
				const upValues = new Float32Array(expertCount * rows * adapter.rank)
				const name = `blk.${layer}.${target}.weight`
				const entry: TrainAdapterSlot = {
					name,
					layer,
					target,
					rows,
					columns,
					rank: adapter.rank,
					alpha: adapter.alpha,
					...(experts === undefined ? {} : { experts }),
					down: {
						name: `${name}.lora_a`,
						shape:
							experts === undefined ? [adapter.rank, columns] : [experts, adapter.rank, columns],
						values: downValues,
						gradients: new Float32Array(downValues.length),
						first: new Float32Array(downValues.length),
						second: new Float32Array(downValues.length),
					},
					up: {
						name: `${name}.lora_b`,
						shape: experts === undefined ? [rows, adapter.rank] : [experts, rows, adapter.rank],
						values: upValues,
						gradients: new Float32Array(upValues.length),
						first: new Float32Array(upValues.length),
						second: new Float32Array(upValues.length),
					},
				}
				slots.push(entry)
				this.#names.add(entry.down.name)
				this.#names.add(entry.up.name)
				this.#adapterIndex.set(`${layer}:${target}`, entry)
			}
		}
		if (slots.length === 0) {
			throw new InferError(
				'The adapter training plan matched no projection targets on this architecture.',
				{ code: 'ARGUMENT' },
			)
		}
		this.#adapters = Object.freeze(slots)
	}

	// Initializes static surgical or LISA rotating full-rank section slots.
	#configureSection(plan: TrainPlan): void {
		const section = plan.section
		if (section === undefined) return
		const { architecture } = this.#context
		const allLayers = Array.from({ length: architecture.layers }, (_, index) => index)
		const pool = section.layers ?? allLayers
		const normSet = new Set<SectionTarget>(SECTION_NORM_TARGETS)
		const includeNorms = section.norms === true
		const requestedTargets = section.targets

		if (section.interval === undefined) {
			// Static surgical unfreezing.
			for (const layer of pool) {
				const blockTargets = resolveSectionTargets(architecture, layer, requestedTargets)
				for (const target of blockTargets) {
					this.#activateSectionSlot(layer, target, normSet.has(target))
				}
			}
			if (includeNorms) {
				for (const layer of allLayers) {
					for (const target of resolveSectionTargets(architecture, layer, SECTION_NORM_TARGETS)) {
						this.#activateSectionSlot(layer, target, true)
					}
				}
				this.#activateSectionSlot(undefined, 'output_norm', true)
			}
			if (requestedTargets !== undefined) {
				for (const top of ['token_embd', 'output_norm', 'output'] as const) {
					if (requestedTargets.includes(top)) {
						this.#activateSectionSlot(undefined, top, top === 'output_norm')
					}
				}
			}
			if (this.#sections.size === 0) {
				throw new InferError(
					'The section training plan matched no weight targets on this architecture.',
					{ code: 'ARGUMENT' },
				)
			}
			for (const entry of this.#sections.values()) {
				this.#names.add(entry.name)
			}
			return
		}

		// LISA rotating block mode.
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
						(target) => target !== 'token_embd' && target !== 'output_norm' && target !== 'output',
					)

		if (includeNorms) {
			for (const layer of allLayers) {
				for (const target of resolveSectionTargets(architecture, layer, SECTION_NORM_TARGETS)) {
					this.#activateSectionSlot(layer, target, true)
				}
			}
			this.#activateSectionSlot(undefined, 'output_norm', true)
		}
		if (requestedTargets !== undefined) {
			for (const top of ['token_embd', 'output_norm', 'output'] as const) {
				if (requestedTargets.includes(top)) {
					this.#activateSectionSlot(undefined, top, true)
				}
			}
		}
		const initial = selectLisaLayers(this.#lisaPool, this.#lisaBlocks, 0)
		for (const layer of initial) {
			this.#lisaActive.add(layer)
			for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
				this.#activateSectionSlot(layer, target, false)
			}
		}
		if (this.#sections.size === 0) {
			throw new InferError(
				'The LISA section training plan matched no weight targets on this architecture.',
				{ code: 'ARGUMENT' },
			)
		}
		for (const entry of this.#sections.values()) {
			this.#names.add(entry.name)
		}
		for (const layer of this.#lisaPool) {
			for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
				this.#names.add(`blk.${layer}.${SECTION_TARGET_SUFFIXES[target]}`)
			}
		}
	}

	// Activates one full-rank section slot from its compact overlay or frozen base bytes.
	#activateSectionSlot(layer: number | undefined, target: SectionTarget, anchor: boolean): void {
		const key = `${layer ?? 'top'}:${target}`
		if (this.#sections.has(key)) return
		const suffix = SECTION_TARGET_SUFFIXES[target]
		const name = layer === undefined ? suffix : `blk.${layer}.${suffix}`
		const dims = computeTensorDimensions(suffix, this.#context.architecture)
		const columns = dims[0] ?? 1
		const rows = dims[1] ?? 1
		const experts = dims[2]
		const expertCount = experts ?? 1
		const compact = this.#overlays.get(key)
		const values =
			compact !== undefined
				? decodeCompactTensor(compact)
				: this.#readBaseTarget(layer, target, rows, columns, experts)
		if (compact !== undefined) {
			this.#overlays.delete(key)
			this.#overlayMeta.delete(key)
		}
		const size = expertCount * rows * columns
		this.#sections.set(key, {
			name,
			...(layer === undefined ? {} : { layer }),
			target,
			rows,
			columns,
			anchor,
			...(experts === undefined ? {} : { experts }),
			slot: {
				name,
				shape:
					experts !== undefined
						? [experts, rows, columns]
						: rows === 1
							? [columns]
							: [rows, columns],
				values,
				gradients: new Float32Array(size),
				first: new Float32Array(size),
				second: new Float32Array(size),
			},
		})
	}

	// Returns or initializes the F32 Knuth TwoSum residual array for one parameter slot.
	#resolveCompensation(name: string, length: number): Float32Array {
		const existing = this.#compensations.get(name)
		if (existing !== undefined) return existing
		const created = new Float32Array(length)
		this.#compensations.set(name, created)
		return created
	}

	// Rotates active LISA blocks at optimizer `step`: compacts leaving blocks, dithered by `step`
	// when the plan rounds stochastically, and activates entering blocks.
	#rotateLisa(round: number, step: number): void {
		const { architecture } = this.#context
		const nextLayers = new Set<number>(selectLisaLayers(this.#lisaPool, this.#lisaBlocks, round))
		for (const layer of [...this.#lisaActive]) {
			if (nextLayers.has(layer)) continue
			for (const [key, entry] of [...this.#sections.entries()]) {
				if (entry.layer === layer && !entry.anchor) {
					const comp = this.#compensated ? this.#compensations.get(entry.name) : undefined
					const sourceValues =
						comp === undefined
							? entry.slot.values
							: Float32Array.from(entry.slot.values, (value, index) =>
									Math.fround(value + (comp[index] ?? 0)),
								)
					if (comp !== undefined) this.#compensations.delete(entry.name)
					this.#overlays.set(
						key,
						encodeCompactTensor(
							sourceValues,
							entry.rows,
							entry.columns,
							this.#lisaFormat,
							this.#lisaStochastic
								? {
										seed: this.#lisaSeed,
										step,
										tensor: computeSectionOrdinal(layer, entry.target),
									}
								: undefined,
							entry.experts,
						),
					)
					this.#overlayMeta.set(key, {
						name: entry.name,
						layer: entry.layer,
						target: entry.target,
						rows: entry.rows,
						columns: entry.columns,
						...(entry.experts === undefined ? {} : { experts: entry.experts }),
					})
					this.#sections.delete(key)
				}
			}
			this.#lisaActive.delete(layer)
		}
		for (const layer of nextLayers) {
			if (this.#lisaActive.has(layer)) continue
			this.#lisaActive.add(layer)
			for (const target of resolveSectionTargets(architecture, layer, this.#lisaTargets)) {
				this.#activateSectionSlot(layer, target, false)
			}
		}
	}

	// Restores active and inactive section tensors from a checkpoint snapshot.
	#restoreSection(states: readonly ParameterState[]): void {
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
			const expectedLength = (experts ?? 1) * rows * columns
			if (state.values.length !== expectedLength) {
				throw new InferError(
					`Checkpoint restore tensor ${quoteFaultText(state.name)} has length ${state.values.length}; expected ${expectedLength}.`,
					{ code: 'BINDING', context: { name: state.name } },
				)
			}
			if (
				!(state.first.length === 0 && state.second.length === 0) &&
				state.compensation !== undefined &&
				state.compensation.length !== expectedLength
			) {
				throw new InferError(
					`Checkpoint restore tensor ${quoteFaultText(state.name)} has mismatched compensation length.`,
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
		this.#compensations.clear()
		const hasCompensation = parsed.some(
			(entry) =>
				!(entry.state.first.length === 0 && entry.state.second.length === 0) &&
				entry.state.compensation !== undefined &&
				entry.state.compensation.length > 0,
		)
		this.#compensated = hasCompensation
		for (const entry of parsed) {
			if (entry.state.first.length === 0 && entry.state.second.length === 0) {
				this.#overlays.set(
					entry.key,
					encodeCompactTensor(
						entry.state.values,
						entry.rows,
						entry.columns,
						this.#lisaFormat,
						undefined,
						entry.experts,
					),
				)
				this.#overlayMeta.set(entry.key, {
					name: entry.name,
					...(entry.layer === undefined ? {} : { layer: entry.layer }),
					target: entry.target,
					rows: entry.rows,
					columns: entry.columns,
					...(entry.experts === undefined ? {} : { experts: entry.experts }),
				})
				continue
			}
			if (hasCompensation) {
				this.#compensations.set(
					entry.name,
					entry.state.compensation !== undefined
						? entry.state.compensation.slice()
						: new Float32Array(entry.state.values.length),
				)
			}
			const anchor =
				this.#lisaInterval === undefined
					? normSet.has(entry.target)
					: entry.layer === undefined || normSet.has(entry.target)
			if (entry.layer !== undefined && !anchor) this.#lisaActive.add(entry.layer)
			this.#sections.set(entry.key, {
				name: entry.name,
				...(entry.layer === undefined ? {} : { layer: entry.layer }),
				target: entry.target,
				rows: entry.rows,
				columns: entry.columns,
				anchor,
				...(entry.experts === undefined ? {} : { experts: entry.experts }),
				slot: {
					name: entry.name,
					shape:
						entry.experts !== undefined
							? [entry.experts, entry.rows, entry.columns]
							: entry.rows === 1
								? [entry.columns]
								: [entry.rows, entry.columns],
					values: entry.state.values.slice(),
					gradients: new Float32Array(entry.state.values.length),
					first: entry.state.first.slice(),
					second: entry.state.second.slice(),
				},
			})
		}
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
		if (block.experts !== undefined) {
			if (target === 'ffn_gate_inp') {
				return readBaseMatrix(memory, [block.experts.router], columns, 0, rows)
			}
			if (target === 'ffn_gate_exps' || target === 'ffn_up_exps' || target === 'ffn_down_exps') {
				const stack =
					target === 'ffn_gate_exps'
						? block.experts.gate
						: target === 'ffn_up_exps'
							? block.experts.up
							: block.experts.down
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

	// Returns the active or decoded inactive section overlay values for a key, or undefined.
	#readSectionValues(layer: number | undefined, target: SectionTarget): Float32Array | undefined {
		const key = `${layer ?? 'top'}:${target}`
		const active = this.#sections.get(key)
		if (active !== undefined) return active.slot.values
		const compact = this.#overlays.get(key)
		return compact === undefined ? undefined : decodeCompactTensor(compact)
	}

	// Returns the active section slot for a key, or undefined.
	#readActiveSection(
		layer: number | undefined,
		target: SectionTarget,
	): TrainSectionSlot | undefined {
		return this.#sections.get(`${layer ?? 'top'}:${target}`)
	}

	// Returns all active TrainSlot buffers in canonical order.
	#activeSlots(): readonly TrainSlot[] {
		if (this.#plan?.mode === 'adapter') {
			return this.#adapters.flatMap((pair) => [pair.down, pair.up])
		}
		return [...this.#sections.keys()]
			.toSorted((left, right) => this.#compareSectionKey(left, right))
			.flatMap((key) => {
				const entry = this.#sections.get(key)
				return entry === undefined ? [] : [entry.slot]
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

	// Embeds all tokens into `dst` (`[L, dimension]`) using token_embd section overlay or frozen base.
	#embedForward(tokens: Uint32Array, dst: Float32Array): void {
		const { dimension } = this.#context.architecture
		const embeddingScale = resolveArchitectureScales(this.#context.architecture).embedding
		const embOverride = this.#readSectionValues(undefined, 'token_embd')
		const { activations, residual } = this.#layout
		const list = Array.from(tokens)
		const passes = computeRowPasses(0, tokens.length, this.#segment)
		for (const [t0, t1] of passes) {
			writeSequenceRows(
				this.#context.memory,
				this.#weights.embedding,
				dimension,
				list,
				t0,
				t1,
				activations + residual,
				embOverride,
				embeddingScale,
			)
			dst.set(
				this.#view.subarray(activations + residual, activations + residual + (t1 - t0) * dimension),
				t0 * dimension,
			)
		}
	}

	// Runs RMSNorm from `source` to `target` in kernel memory, honoring section gain overrides.
	#normalizeMem(
		gainByteOffset: number,
		override: Float32Array | undefined,
		source: number,
		target: number,
		rows: number,
		width: number,
	): void {
		const { epsilon } = this.#context.architecture
		if (override !== undefined) {
			for (let r = 0; r < rows; r += 1) {
				const src = source + r * width
				const dst = target + r * width
				const scale = computeRowScale(this.#view, src, width, epsilon)
				for (let lane = 0; lane < width; lane += 1) {
					this.#view[dst + lane] = (override[lane] ?? 0) * (this.#view[src + lane] ?? 0) * scale
				}
			}
			return
		}
		if (this.#executor.normalize !== undefined) {
			this.#executor.normalize({ gain: gainByteOffset, source, target, rows, width, epsilon })
			return
		}
		writeNormedRows(this.#view, gainByteOffset / 4, source, target, rows, width, epsilon)
	}

	// Runs one linear projection slice forward (`Y = X * W^T + LoRA(X)`) into kernel memory activations.
	#linearForward(
		runs: readonly MatrixLayout[],
		sliceStart: number,
		sliceRows: number,
		columns: number,
		inputEl: number,
		outputEl: number,
		stride: number,
		count: number,
		layer: number,
		target: SectionTarget,
	): void {
		const { activations } = this.#layout
		const { strict } = this.#context
		const secValues = this.#readSectionValues(layer, target)
		if (secValues !== undefined) {
			applySectionMatrix(
				this.#view,
				secValues,
				0,
				sliceRows,
				columns,
				activations + inputEl,
				activations + outputEl,
				stride,
				count,
				strict,
			)
		} else {
			for (const [run, relRow] of sliceMatrixRuns(runs, columns, sliceStart, sliceRows)) {
				if (!strict || run.format === 'F32' || run.format === 'BF16') {
					this.#executor.multiply({
						weight: run.offset,
						format: run.format,
						rows: run.rows,
						columns,
						input: inputEl,
						output: outputEl + relRow,
						stride,
						count,
					})
				} else {
					multiplyDequantRows(
						this.#context.memory,
						run.format,
						run.offset,
						activations + inputEl,
						activations + outputEl + relRow,
						run.rows,
						columns,
						count,
						stride,
					)
				}
			}
		}
		const adapterSlot = this.#adapterIndex.get(`${layer}:${target}`)
		if (adapterSlot !== undefined) {
			const spec = ADAPTER_TARGET_SPECS[adapterSlot.target]
			applyAdapterPair(
				this.#view,
				{
					name: adapterSlot.name,
					layer: adapterSlot.layer,
					group: spec.group,
					slot: spec.slot,
					target: adapterSlot.target,
					columns: adapterSlot.columns,
					rows: adapterSlot.rows,
					rank: adapterSlot.rank,
					alpha: adapterSlot.alpha,
					down: adapterSlot.down.values,
					up: adapterSlot.up.values,
				},
				activations + inputEl,
				activations + outputEl,
				stride,
				count,
				1,
				strict,
			)
		}
	}

	// Runs one linear projection slice backward (`dX += dY * W`, plus active section or LoRA grads).
	#linearBackward(
		runs: readonly MatrixLayout[],
		sliceStart: number,
		sliceRows: number,
		columns: number,
		xEl: number,
		xStride: number,
		dyEl: number,
		dyStride: number,
		dxEl: number,
		count: number,
		layer: number,
		target: SectionTarget,
	): void {
		const { activations } = this.#layout
		const { strict, memory, module } = this.#context
		const activeSec = this.#readActiveSection(layer, target)
		const secValues = activeSec?.slot.values ?? this.#readSectionValues(layer, target)
		if (secValues !== undefined) {
			multiplyTransposeSection(
				this.#view,
				activations + dyEl,
				dyStride,
				secValues,
				0,
				sliceRows,
				columns,
				this.#view,
				activations + dxEl,
				count,
				strict,
			)
			if (activeSec !== undefined) {
				accumulateSectionGradient(
					this.#view,
					activations + dyEl,
					dyStride,
					this.#view,
					activations + xEl,
					xStride,
					activeSec.slot.gradients,
					0,
					sliceRows,
					columns,
					count,
				)
			}
		} else {
			for (const [run, relRow] of sliceMatrixRuns(runs, columns, sliceStart, sliceRows)) {
				const canSimd =
					this.#executor.multiplyTranspose !== undefined &&
					((run.format !== 'F32' && run.format !== 'BF16') ||
						module === undefined ||
						columns % 4 === 0)
				if (canSimd && this.#executor.multiplyTranspose !== undefined) {
					this.#executor.multiplyTranspose({
						weight: run.offset,
						format: run.format,
						rows: run.rows,
						columns,
						input: dyEl + relRow,
						output: dxEl,
						stride: dyStride,
						count,
					})
				} else {
					multiplyTransposeRows(
						memory,
						run.format,
						run.offset,
						4 * (activations + dyEl + relRow),
						4 * (activations + dxEl),
						run.rows,
						columns,
						count,
						dyStride,
						0,
						columns,
					)
				}
			}
		}
		const adapterSlot = this.#adapterIndex.get(`${layer}:${target}`)
		if (adapterSlot !== undefined) {
			backwardAdapterPair(
				this.#view,
				activations + xEl,
				xStride,
				this.#view,
				activations + dyEl,
				dyStride,
				this.#view,
				activations + dxEl,
				columns,
				adapterSlot.down.values,
				adapterSlot.up.values,
				adapterSlot.down.gradients,
				adapterSlot.up.gradients,
				sliceRows,
				columns,
				adapterSlot.rank,
				adapterSlot.alpha / adapterSlot.rank,
				count,
			)
		}
	}

	// Runs one attention block forward (mixer + FFN) for segment `[startPos, startPos + count)`.
	#attentionBlockForward(
		layer: number,
		block: AttentionLayout,
		xIn: Float32Array,
		xOut: Float32Array,
		startPos: number,
		count: number,
	): void {
		const { architecture, strict } = this.#context
		const { family, dimension, queries, groups, head, rotary } = architecture
		const { gated, interleaved, normed } = ARCHITECTURE_FAMILIES[family]
		const projection = computeProjection(architecture)
		const qWidth = queries * head
		const span = groups * head
		const keyed = (gated ? 2 : 1) * qWidth
		const { activations, residual, normed: normedOff, projected, attended, gates } = this.#layout
		const cache = this.#readAttentionCache(layer)
		const view = this.#view

		view.set(
			xIn.subarray(startPos * dimension, (startPos + count) * dimension),
			activations + residual,
		)
		this.#normalizeMem(
			block.attention,
			this.#readSectionValues(layer, 'attn_norm'),
			activations + residual,
			activations + normedOff,
			count,
			dimension,
		)
		this.#linearForward(
			block.projection,
			0,
			keyed,
			dimension,
			normedOff,
			projected,
			projection,
			count,
			layer,
			'attn_q',
		)
		this.#linearForward(
			block.projection,
			keyed,
			span,
			dimension,
			normedOff,
			projected + keyed,
			projection,
			count,
			layer,
			'attn_k',
		)
		this.#linearForward(
			block.projection,
			keyed + span,
			span,
			dimension,
			normedOff,
			projected + keyed + span,
			projection,
			count,
			layer,
			'attn_v',
		)

		const qNormOverride = this.#readSectionValues(layer, 'attn_q_norm')
		const kNormOverride = this.#readSectionValues(layer, 'attn_k_norm')
		for (let token = 0; token < count; token += 1) {
			const row = activations + projected + token * projection
			if (gated) {
				const gateTarget = activations + gates + token * qWidth
				for (let index = 0; index < qWidth; index += 1) {
					const lane = index % head
					const gVal = view[row + (index - lane) * 2 + head + lane] ?? 0
					view[gateTarget + index] = computeSigmoid(gVal, strict)
				}
				for (let h = 1; h < queries; h += 1) {
					view.copyWithin(row + h * head, row + 2 * h * head, row + 2 * h * head + head)
				}
			}
			if (normed) {
				this.#normalizeMem(block.query ?? 0, qNormOverride, row, row, queries, head)
				this.#normalizeMem(block.key ?? 0, kNormOverride, row + keyed, row + keyed, groups, head)
			}
			const pos = startPos + token
			this.#rotateForward(row, queries, head, rotary, interleaved, pos)
			this.#rotateForward(row + keyed, groups, head, rotary, interleaved, pos)
			view.copyWithin(cache.keys + pos * span, row + keyed, row + keyed + span)
			view.copyWithin(cache.values + pos * span, row + keyed + span, row + keyed + 2 * span)
		}
		this.#executor.attend({ layer, count, past: startPos })
		if (gated) {
			const outBase = activations + attended
			const gateBase = activations + gates
			for (let index = 0; index < count * qWidth; index += 1) {
				view[outBase + index] = (view[outBase + index] ?? 0) * (view[gateBase + index] ?? 0)
			}
		}
		this.#linearForward(
			[block.output],
			0,
			dimension,
			qWidth,
			attended,
			normedOff,
			dimension,
			count,
			layer,
			'attn_output',
		)
		this.#addResidual(count * dimension)
		this.#feedForward(layer, block, count)
		xOut.set(
			view.subarray(activations + residual, activations + residual + count * dimension),
			startPos * dimension,
		)
	}

	// Runs one delta block forward (mixer + FFN) for segment `[startPos, startPos + count)`.
	#deltaBlockForward(
		layer: number,
		block: DeltaLayout,
		cache: DeltaCache,
		xIn: Float32Array,
		xOut: Float32Array,
		startPos: number,
		count: number,
		carryMatrix: Float64Array,
	): void {
		const { architecture, strict } = this.#context
		const { dimension, epsilon, delta } = architecture
		if (delta === undefined) return
		const channels = computeChannels(delta)
		const { keys, values, head } = delta
		const inner = values * head
		const stride = computeDeltaProjection(delta)
		const { activations, residual, normed, projected, gated, product } = this.#layout
		const view = this.#view

		view.set(
			xIn.subarray(startPos * dimension, (startPos + count) * dimension),
			activations + residual,
		)
		this.#normalizeMem(
			block.delta,
			this.#readSectionValues(layer, 'attn_norm'),
			activations + residual,
			activations + normed,
			count,
			dimension,
		)
		this.#linearForward(
			block.projection,
			0,
			channels,
			dimension,
			normed,
			projected,
			stride,
			count,
			layer,
			'attn_qkv',
		)
		this.#linearForward(
			block.projection,
			channels,
			inner,
			dimension,
			normed,
			projected + channels,
			stride,
			count,
			layer,
			'attn_gate',
		)
		this.#linearForward(
			block.projection,
			channels + inner,
			values,
			dimension,
			normed,
			projected + channels + inner,
			stride,
			count,
			layer,
			'ssm_beta',
		)
		this.#linearForward(
			block.projection,
			channels + inner + values,
			values,
			dimension,
			normed,
			projected + channels + inner + values,
			stride,
			count,
			layer,
			'ssm_alpha',
		)

		const convOverride = this.#readSectionValues(layer, 'ssm_conv1d')
		const projBase = activations + projected
		if (convOverride !== undefined) {
			this.#convolveWithOverride(convOverride, cache.window, projBase, count, channels, stride)
		} else {
			this.#executor.convolve({ layer, weight: block.taps, count })
		}
		for (let token = 0; token < count; token += 1) {
			writeUnitRows(view, projBase + token * stride, 2 * keys, head, epsilon)
		}
		const biasOverride = this.#readSectionValues(layer, 'ssm_dt')
		const factorOverride = this.#readSectionValues(layer, 'ssm_a')
		const biasBase = block.bias / 4
		const factorBase = block.decay / 4
		const logDecay = new Float32Array(count * values)
		for (let token = 0; token < count; token += 1) {
			const row = projBase + token * stride
			const betas = row + channels + inner
			const alphas = betas + values
			for (let h = 0; h < values; h += 1) {
				view[betas + h] = computeSigmoid(view[betas + h] ?? 0, strict)
				const bVal = biasOverride === undefined ? (view[biasBase + h] ?? 0) : (biasOverride[h] ?? 0)
				const aVal =
					factorOverride === undefined ? (view[factorBase + h] ?? 0) : (factorOverride[h] ?? 0)
				logDecay[token * values + h] = computeDeltaLogDecay(
					view[alphas + h] ?? 0,
					bVal,
					aVal,
					strict,
				)
			}
		}
		const scratch = this.#wyScratch
		if (scratch === undefined) {
			throw new InferError('The architecture has no delta blocks for Compact WY scratch.', {
				code: 'ARGUMENT',
			})
		}
		const scale = Math.fround(1 / Math.sqrt(head))
		const outBase = activations + gated + inner
		for (let chunkStart = 0; chunkStart < count; chunkStart += DELTA_WY_CHUNK) {
			const chunkLength = Math.min(DELTA_WY_CHUNK, count - chunkStart)
			const queryOffset = projBase + chunkStart * stride
			forwardDeltaWY(
				view,
				view,
				view,
				view,
				logDecay,
				carryMatrix,
				view,
				chunkLength,
				keys,
				values,
				head,
				scale,
				scratch,
				queryOffset,
				stride,
				queryOffset + keys * head,
				stride,
				queryOffset + 2 * keys * head,
				stride,
				queryOffset + channels + inner,
				stride,
				chunkStart * values,
				values,
				0,
				outBase + 2 * chunkStart * inner,
				2 * inner,
				strict,
			)
		}
		const ssmNormOverride = this.#readSectionValues(layer, 'ssm_norm')
		for (let token = 0; token < count; token += 1) {
			const row = activations + gated + 2 * token * inner
			this.#normalizeMem(block.norm, ssmNormOverride, row + inner, row + inner, values, head)
			const gateSrc = projBase + token * stride + channels
			view.copyWithin(row, gateSrc, gateSrc + inner)
		}
		this.#executor.gate({ input: gated, output: product, width: inner, count })
		this.#linearForward(
			[block.output],
			0,
			dimension,
			inner,
			product,
			normed,
			dimension,
			count,
			layer,
			'ssm_out',
		)
		this.#addResidual(count * dimension)
		this.#feedForward(layer, block, count)
		xOut.set(
			view.subarray(activations + residual, activations + residual + count * dimension),
			startPos * dimension,
		)
	}

	// Runs one block's feed-forward half forward in kernel memory (`residual += scale * ffn(residual)`).
	#feedForward(layer: number, block: BlockLayout, count: number): void {
		if (block.experts !== undefined) {
			this.#feedMoEForward(layer, block, block.experts, count)
			return
		}
		const { family, dimension, width } = this.#context.architecture
		const { activations, residual, normed, gated, product } = this.#layout
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		this.#normalizeMem(
			block.feedforward,
			this.#readSectionValues(layer, ffnNormTarget),
			activations + residual,
			activations + normed,
			count,
			dimension,
		)
		this.#linearForward(
			block.gate,
			0,
			width,
			dimension,
			normed,
			gated,
			2 * width,
			count,
			layer,
			'ffn_gate',
		)
		this.#linearForward(
			block.gate,
			width,
			width,
			dimension,
			normed,
			gated + width,
			2 * width,
			count,
			layer,
			'ffn_up',
		)
		this.#executor.gate({ input: gated, output: product, width, count })
		this.#linearForward(
			[block.down],
			0,
			dimension,
			width,
			product,
			normed,
			dimension,
			count,
			layer,
			'ffn_down',
		)
		this.#addResidual(count * dimension)
	}

	// Runs feed-forward forward recomputation + backward for a segment, returning `dXMid = dOut + dXMidFromFfn`.
	#feedBackward(
		layer: number,
		block: BlockLayout,
		xMid: Float32Array,
		dOut: Float32Array,
		dXMidOut: Float32Array,
		count: number,
	): void {
		if (block.experts !== undefined) {
			this.#feedMoEBackward(layer, block, block.experts, xMid, dOut, dXMidOut, count)
			return
		}
		const { family, dimension, width, epsilon } = this.#context.architecture
		const residualScale = resolveArchitectureScales(this.#context.architecture).residual
		const { strict } = this.#context
		const { activations, residual, normed, gated, product } = this.#layout
		const view = this.#view
		const ffnNormTarget: SectionTarget = family === 'qwen35' ? 'post_attention_norm' : 'ffn_norm'
		const normSlot = this.#readActiveSection(layer, ffnNormTarget)
		const normOverride = normSlot?.slot.values ?? this.#readSectionValues(layer, ffnNormTarget)

		// Recompute ffn_norm(xMid), ffn_gate, ffn_up, SwiGLU product.
		view.set(xMid, activations + residual)
		this.#normalizeMem(
			block.feedforward,
			normOverride,
			activations + residual,
			activations + normed,
			count,
			dimension,
		)
		const xNormed = view.slice(activations + normed, activations + normed + count * dimension)
		this.#linearForward(
			block.gate,
			0,
			width,
			dimension,
			normed,
			gated,
			2 * width,
			count,
			layer,
			'ffn_gate',
		)
		this.#linearForward(
			block.gate,
			width,
			width,
			dimension,
			normed,
			gated + width,
			2 * width,
			count,
			layer,
			'ffn_up',
		)
		const gateVals = new Float32Array(count * width)
		const upVals = new Float32Array(count * width)
		for (let t = 0; t < count; t += 1) {
			const gOff = activations + gated + t * 2 * width
			gateVals.set(view.subarray(gOff, gOff + width), t * width)
			upVals.set(view.subarray(gOff + width, gOff + 2 * width), t * width)
		}
		this.#executor.gate({ input: gated, output: product, width, count })

		// Backward through ffn_down: xEl = product, dyEl = normed (residualScale * dOut), dxEl = gated (dProduct).
		if (residualScale === 1) {
			view.set(dOut, activations + normed)
		} else {
			for (let index = 0; index < count * dimension; index += 1) {
				view[activations + normed + index] = Math.fround((dOut[index] ?? 0) * residualScale)
			}
		}
		view.fill(0, activations + gated, activations + gated + count * width)
		this.#linearBackward(
			[block.down],
			0,
			dimension,
			width,
			product,
			width,
			normed,
			dimension,
			gated,
			count,
			layer,
			'ffn_down',
		)
		const dProd = view.slice(activations + gated, activations + gated + count * width)
		const dGate = new Float32Array(count * width)
		const dUp = new Float32Array(count * width)
		backwardSwiGLU(gateVals, upVals, dProd, dGate, dUp, count * width, strict)

		// Pack [dGate, dUp] into gated, xNormed into normed, accumulate dNormed into residual.
		view.set(xNormed, activations + normed)
		for (let t = 0; t < count; t += 1) {
			const dst = activations + gated + t * 2 * width
			view.set(dGate.subarray(t * width, (t + 1) * width), dst)
			view.set(dUp.subarray(t * width, (t + 1) * width), dst + width)
		}
		view.fill(0, activations + residual, activations + residual + count * dimension)
		this.#linearBackward(
			block.gate,
			0,
			width,
			dimension,
			normed,
			dimension,
			gated,
			2 * width,
			residual,
			count,
			layer,
			'ffn_gate',
		)
		this.#linearBackward(
			block.gate,
			width,
			width,
			dimension,
			normed,
			dimension,
			gated + width,
			2 * width,
			residual,
			count,
			layer,
			'ffn_up',
		)
		const dNormed = view.slice(activations + residual, activations + residual + count * dimension)
		const dXFromFfn = new Float32Array(count * dimension)
		backwardNormRows(
			xMid,
			0,
			dNormed,
			0,
			normOverride ?? view,
			normOverride === undefined ? block.feedforward / 4 : 0,
			dXFromFfn,
			0,
			normSlot?.slot.gradients,
			count,
			dimension,
			epsilon,
		)
		for (let index = 0; index < count * dimension; index += 1) {
			dXMidOut[index] = Math.fround((dOut[index] ?? 0) + (dXFromFfn[index] ?? 0))
		}
	}

	// Evaluates one stacked expert matrix slice forward (`Y = X * W_e^T + LoRA_e(X)`) into `outputEl`.
	#expertLinearForward(
		stack: StackedMatrixLayout,
		expert: number,
		rows: number,
		columns: number,
		inputEl: number,
		outputEl: number,
		stride: number,
		layer: number,
		target: 'ffn_gate_exps' | 'ffn_up_exps' | 'ffn_down_exps',
	): void {
		const { strict, memory } = this.#context
		const { activations } = this.#layout
		const view = this.#view
		const override = this.#readSectionValues(layer, target)
		if (override !== undefined) {
			applySectionMatrix(
				view,
				override,
				expert * rows,
				rows,
				columns,
				activations + inputEl,
				activations + outputEl,
				stride,
				1,
				strict,
			)
		} else if (!strict || stack.format === 'F32' || stack.format === 'BF16') {
			this.#executor.multiply({
				weight: stack.offset + expert * stack.stride,
				format: stack.format,
				rows,
				columns,
				input: inputEl,
				output: outputEl,
				stride,
				count: 1,
			})
		} else {
			multiplyDequantRows(
				memory,
				stack.format,
				stack.offset + expert * stack.stride,
				activations + inputEl,
				activations + outputEl,
				rows,
				columns,
				1,
				stride,
			)
		}
		const adapterSlot = this.#adapterIndex.get(`${layer}:${target}`)
		if (adapterSlot !== undefined) {
			const spec = ADAPTER_TARGET_SPECS[target]
			applyAdapterPair(
				view,
				{
					name: adapterSlot.name,
					layer: adapterSlot.layer,
					group: spec.group,
					slot: spec.slot,
					target: adapterSlot.target,
					columns: adapterSlot.columns,
					rows: adapterSlot.rows,
					rank: adapterSlot.rank,
					alpha: adapterSlot.alpha,
					down: adapterSlot.down.values,
					up: adapterSlot.up.values,
					...(adapterSlot.experts === undefined ? {} : { experts: adapterSlot.experts }),
				},
				activations + inputEl,
				activations + outputEl,
				stride,
				1,
				1,
				strict,
				expert,
			)
		}
	}

	// Runs one stacked expert matrix slice backward (`dX += dY * W_e` + section/LoRA grads for expert `e`).
	#expertLinearBackward(
		stack: StackedMatrixLayout,
		expert: number,
		rows: number,
		columns: number,
		xEl: number,
		dyEl: number,
		dxEl: number,
		layer: number,
		target: 'ffn_gate_exps' | 'ffn_up_exps' | 'ffn_down_exps',
	): void {
		const { strict, memory, module } = this.#context
		const { activations } = this.#layout
		const view = this.#view
		const activeSection = this.#readActiveSection(layer, target)
		const override = activeSection?.slot.values ?? this.#readSectionValues(layer, target)
		if (override !== undefined) {
			multiplyTransposeSection(
				view,
				activations + dyEl,
				rows,
				override,
				expert * rows,
				rows,
				columns,
				view,
				activations + dxEl,
				1,
				strict,
			)
			if (activeSection !== undefined) {
				accumulateSectionGradient(
					view,
					activations + dyEl,
					rows,
					view,
					activations + xEl,
					columns,
					activeSection.slot.gradients,
					expert * rows,
					rows,
					columns,
					1,
				)
			}
		} else {
			const weightOffset = stack.offset + expert * stack.stride
			const canSimd =
				this.#executor.multiplyTranspose !== undefined &&
				((stack.format !== 'F32' && stack.format !== 'BF16') ||
					module === undefined ||
					columns % 4 === 0)
			if (canSimd && this.#executor.multiplyTranspose !== undefined) {
				this.#executor.multiplyTranspose({
					weight: weightOffset,
					format: stack.format,
					rows,
					columns,
					input: dyEl,
					output: dxEl,
					stride: rows,
					count: 1,
				})
			} else {
				multiplyTransposeRows(
					memory,
					stack.format,
					weightOffset,
					4 * (activations + dyEl),
					4 * (activations + dxEl),
					rows,
					columns,
					1,
					rows,
					0,
					columns,
				)
			}
		}
		const adapterSlot = this.#adapterIndex.get(`${layer}:${target}`)
		if (adapterSlot !== undefined) {
			const downStride = adapterSlot.rank * columns
			const upStride = rows * adapterSlot.rank
			const downStart = expert * downStride
			const upStart = expert * upStride
			backwardAdapterPair(
				view,
				activations + xEl,
				columns,
				view,
				activations + dyEl,
				rows,
				view,
				activations + dxEl,
				columns,
				adapterSlot.down.values.subarray(downStart, downStart + downStride),
				adapterSlot.up.values.subarray(upStart, upStart + upStride),
				adapterSlot.down.gradients.subarray(downStart, downStart + downStride),
				adapterSlot.up.gradients.subarray(upStart, upStart + upStride),
				rows,
				columns,
				adapterSlot.rank,
				adapterSlot.alpha / adapterSlot.rank,
				1,
			)
		}
	}

	// Runs one MoE block's feed-forward half forward in kernel memory (`residual += scale * moe(residual)`).
	#feedMoEForward(
		layer: number,
		block: BlockLayout,
		expertsLayout: ExpertFeedLayout,
		count: number,
	): void {
		const { dimension, width, moe } = this.#context.architecture
		const { strict } = this.#context
		const expertScratch = this.#layout.experts
		if (moe === undefined || expertScratch === undefined) return
		const { activations, residual, normed, gated, product } = this.#layout
		const view = this.#view
		this.#normalizeMem(
			block.feedforward,
			this.#readSectionValues(layer, 'ffn_norm'),
			activations + residual,
			activations + normed,
			count,
			dimension,
		)
		this.#linearForward(
			[expertsLayout.router],
			0,
			moe.experts,
			dimension,
			normed,
			expertScratch.scores,
			moe.experts,
			count,
			layer,
			'ffn_gate_inp',
		)
		const logitsSlice = view.subarray(
			activations + expertScratch.scores,
			activations + expertScratch.scores + count * moe.experts,
		)
		const route = computeExpertRoute(logitsSlice, moe.experts, moe.active, count, strict)
		const normedRows = view.slice(activations + normed, activations + normed + count * dimension)
		const expertOutput = new Float32Array(count * dimension)
		for (let token = 0; token < count; token += 1) {
			view.set(
				normedRows.subarray(token * dimension, (token + 1) * dimension),
				activations + normed,
			)
			const slotOutputs: Float32Array[] = []
			for (let slot = 0; slot < moe.active; slot += 1) {
				const work = token * moe.active + slot
				const expert = route.indices[work] ?? 0
				this.#expertLinearForward(
					expertsLayout.gate,
					expert,
					width,
					dimension,
					normed,
					gated,
					2 * width,
					layer,
					'ffn_gate_exps',
				)
				this.#expertLinearForward(
					expertsLayout.up,
					expert,
					width,
					dimension,
					normed,
					gated + width,
					2 * width,
					layer,
					'ffn_up_exps',
				)
				this.#executor.gate({ input: gated, output: product, width, count: 1 })
				this.#expertLinearForward(
					expertsLayout.down,
					expert,
					dimension,
					width,
					product,
					expertScratch.output,
					dimension,
					layer,
					'ffn_down_exps',
				)
				const outputOffset = activations + expertScratch.output
				slotOutputs.push(view.slice(outputOffset, outputOffset + dimension))
			}
			const targetOffset = token * dimension
			const slotBase = token * moe.active
			for (let lane = 0; lane < dimension; lane += 1) {
				let sum = 0
				for (let slot = 0; slot < moe.active; slot += 1) {
					const weight = route.weights[slotBase + slot] ?? 0
					const value = slotOutputs[slot]?.[lane] ?? 0
					sum = strict ? sum + weight * value : Math.fround(sum + Math.fround(weight * value))
				}
				expertOutput[targetOffset + lane] = Math.fround(sum)
			}
		}
		view.set(expertOutput, activations + normed)
		this.#addResidual(count * dimension)
	}

	// Runs exact analytical MoE backward (expert branches + router Jacobian `dw -> dp -> dr -> dh`).
	#feedMoEBackward(
		layer: number,
		block: BlockLayout,
		expertsLayout: ExpertFeedLayout,
		xMid: Float32Array,
		dOut: Float32Array,
		dXMidOut: Float32Array,
		count: number,
	): void {
		const { dimension, width, epsilon, moe } = this.#context.architecture
		const { strict } = this.#context
		const expertScratch = this.#layout.experts
		if (moe === undefined || expertScratch === undefined) return
		const residualScale = resolveArchitectureScales(this.#context.architecture).residual
		const { activations, residual, normed, gated, product } = this.#layout
		const view = this.#view
		const normSlot = this.#readActiveSection(layer, 'ffn_norm')
		const normOverride = normSlot?.slot.values ?? this.#readSectionValues(layer, 'ffn_norm')

		// Scale upstream gradient by residualScale to form dMoE.
		const dMoE = new Float32Array(count * dimension)
		if (residualScale === 1) {
			dMoE.set(dOut)
		} else {
			for (let index = 0; index < count * dimension; index += 1) {
				dMoE[index] = Math.fround((dOut[index] ?? 0) * residualScale)
			}
		}

		// Recompute h = ffn_norm(xMid) and router logits/probabilities/routes.
		view.set(xMid, activations + residual)
		this.#normalizeMem(
			block.feedforward,
			normOverride,
			activations + residual,
			activations + normed,
			count,
			dimension,
		)
		const xNormed = view.slice(activations + normed, activations + normed + count * dimension)
		this.#linearForward(
			[expertsLayout.router],
			0,
			moe.experts,
			dimension,
			normed,
			expertScratch.scores,
			moe.experts,
			count,
			layer,
			'ffn_gate_inp',
		)
		const logitsSlice = view.slice(
			activations + expertScratch.scores,
			activations + expertScratch.scores + count * moe.experts,
		)
		const probabilities = new Float64Array(count * moe.experts)
		for (let token = 0; token < count; token += 1) {
			const rowScores = Float64Array.from(
				{ length: moe.experts },
				(_, expert) => logitsSlice[token * moe.experts + expert] ?? 0,
			)
			const masses = computeMasses(rowScores, strict)
			const totalMass = masses.reduce((sum, mass) => sum + mass, 0)
			for (let expert = 0; expert < moe.experts; expert += 1) {
				probabilities[token * moe.experts + expert] = (masses[expert] ?? 0) / totalMass
			}
		}
		const route = computeExpertRoute(logitsSlice, moe.experts, moe.active, count, strict)

		const dNormedByToken: Float64Array[] = []
		const dWeights = new Float64Array(count * moe.active)

		for (let token = 0; token < count; token += 1) {
			const tokenHidden = xNormed.subarray(token * dimension, (token + 1) * dimension)
			const dMoEToken = dMoE.subarray(token * dimension, (token + 1) * dimension)
			const branchGradients: Float32Array[] = []
			for (let slot = 0; slot < moe.active; slot += 1) {
				const work = token * moe.active + slot
				const expert = route.indices[work] ?? 0
				const weight = route.weights[work] ?? 0

				// Recompute gate, up, SwiGLU product, and down output for expert `expert`.
				view.set(tokenHidden, activations + normed)
				this.#expertLinearForward(
					expertsLayout.gate,
					expert,
					width,
					dimension,
					normed,
					gated,
					2 * width,
					layer,
					'ffn_gate_exps',
				)
				this.#expertLinearForward(
					expertsLayout.up,
					expert,
					width,
					dimension,
					normed,
					gated + width,
					2 * width,
					layer,
					'ffn_up_exps',
				)
				const gateValues = view.slice(activations + gated, activations + gated + width)
				const upValues = view.slice(activations + gated + width, activations + gated + 2 * width)
				this.#executor.gate({ input: gated, output: product, width, count: 1 })
				this.#expertLinearForward(
					expertsLayout.down,
					expert,
					dimension,
					width,
					product,
					expertScratch.output,
					dimension,
					layer,
					'ffn_down_exps',
				)

				// Router weight gradient: dw_j = dot(dMoE[token], y_j).
				const outputOffset = activations + expertScratch.output
				const slotGradient = new Float32Array(dimension)
				let weightGradient = 0
				for (let lane = 0; lane < dimension; lane += 1) {
					weightGradient += (dMoEToken[lane] ?? 0) * (view[outputOffset + lane] ?? 0)
					slotGradient[lane] = Math.fround(weight * (dMoEToken[lane] ?? 0))
				}
				dWeights[work] = weightGradient

				// Backward through W_down_e: x = product, dy = normed (slotGradient), dx -> gated (dProd).
				view.set(slotGradient, activations + normed)
				view.fill(0, activations + gated, activations + gated + width)
				this.#expertLinearBackward(
					expertsLayout.down,
					expert,
					dimension,
					width,
					product,
					normed,
					gated,
					layer,
					'ffn_down_exps',
				)
				const dProd = view.slice(activations + gated, activations + gated + width)
				const dGate = new Float32Array(width)
				const dUp = new Float32Array(width)
				backwardSwiGLU(gateValues, upValues, dProd, dGate, dUp, width, strict)

				// Run gate and up backward separately so multiplyTranspose does not overwrite prior dx.
				view.set(tokenHidden, activations + normed)
				view.set(dGate, activations + gated)
				view.set(dUp, activations + gated + width)
				view.fill(0, activations + residual, activations + residual + dimension)
				this.#expertLinearBackward(
					expertsLayout.gate,
					expert,
					width,
					dimension,
					normed,
					gated,
					residual,
					layer,
					'ffn_gate_exps',
				)
				branchGradients.push(view.slice(activations + residual, activations + residual + dimension))
				view.fill(0, activations + residual, activations + residual + dimension)
				this.#expertLinearBackward(
					expertsLayout.up,
					expert,
					width,
					dimension,
					normed,
					gated + width,
					residual,
					layer,
					'ffn_up_exps',
				)
				branchGradients.push(view.slice(activations + residual, activations + residual + dimension))
			}
			dNormedByToken.push(
				Float64Array.from({ length: dimension }, (_, lane) => {
					let sum = 0
					for (let branch = 0; branch < branchGradients.length; branch += 1) {
						sum += branchGradients[branch]?.[lane] ?? 0
					}
					return sum
				}),
			)
		}

		// Router Jacobian (dw -> dp -> dr) and W_router backward into dNormed + router params.
		const dRouterLogits = new Float32Array(count * moe.experts)
		backwardExpertRouter(
			dWeights,
			probabilities,
			route.indices,
			moe.active,
			moe.experts,
			count,
			dRouterLogits,
		)
		view.set(xNormed, activations + normed)
		view.set(dRouterLogits, activations + expertScratch.scores)
		view.fill(0, activations + residual, activations + residual + count * dimension)
		this.#linearBackward(
			[expertsLayout.router],
			0,
			moe.experts,
			dimension,
			normed,
			dimension,
			expertScratch.scores,
			moe.experts,
			residual,
			count,
			layer,
			'ffn_gate_inp',
		)
		const dNormed = new Float32Array(count * dimension)
		for (let token = 0; token < count; token += 1) {
			const tokenAccumulator = dNormedByToken[token]
			const base = token * dimension
			for (let lane = 0; lane < dimension; lane += 1) {
				dNormed[base + lane] = Math.fround(
					(tokenAccumulator?.[lane] ?? 0) + (view[activations + residual + base + lane] ?? 0),
				)
			}
		}
		const dXFromFfn = new Float32Array(count * dimension)
		backwardNormRows(
			xMid,
			0,
			dNormed,
			0,
			normOverride ?? view,
			normOverride === undefined ? block.feedforward / 4 : 0,
			dXFromFfn,
			0,
			normSlot?.slot.gradients,
			count,
			dimension,
			epsilon,
		)
		for (let index = 0; index < count * dimension; index += 1) {
			dXMidOut[index] = Math.fround((dOut[index] ?? 0) + (dXFromFfn[index] ?? 0))
		}
	}

	// Runs final RMSNorm + strip-mined cross-entropy forward & backward, returning unweighted loss sum.
	#readoutBackward(
		tokens: Uint32Array,
		prompt: number,
		lastEntry: Float32Array,
		dResidual: Float32Array,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		gradScale: number,
		tokenLosses?: Float32Array,
		gradScales?: Float32Array,
		lossWeights?: Float64Array,
	): number {
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { strict, memory, module } = this.#context
		const { activations, residual, normed, gated, logits } = this.#layout
		const view = this.#view
		const totalRows = tokens.length
		const normSlot = this.#readActiveSection(undefined, 'output_norm')
		const normOverride = normSlot?.slot.values ?? this.#readSectionValues(undefined, 'output_norm')
		const outputSlot = this.#readActiveSection(undefined, 'output')
		const tiedEmbSlot =
			this.#weights.output === undefined && outputSlot === undefined
				? this.#readActiveSection(undefined, 'token_embd')
				: undefined
		const readoutActiveSlot = outputSlot ?? tiedEmbSlot
		const readoutOverride =
			outputSlot?.slot.values ??
			this.#readSectionValues(undefined, 'output') ??
			(this.#weights.output === undefined
				? (tiedEmbSlot?.slot.values ?? this.#readSectionValues(undefined, 'token_embd'))
				: undefined)
		const readout = this.#weights.output ?? this.#weights.embedding
		const { elements: blockElements, bytes: blockBytes } = GGUF_BLOCKS[readout.format]
		const rowBytes = (dimension / blockElements) * blockBytes
		const active = Math.min(this.#context.limit, FORWARD_CHUNK)
		const logitSlot = gated < logits ? gated : logits
		const logitRoom = logits + vocabulary - logitSlot
		const stripWidth = Math.min(VOCABULARY_STRIP, vocabulary)
		const batchSize = Math.max(1, Math.min(active, Math.floor(logitRoom / stripWidth)))
		const singleStrip = vocabulary <= stripWidth
		const logitScale = resolveArchitectureScales(this.#context.architecture).logit
		const inverseLogitScale = logitScale === 1 ? 1 : Math.fround(1 / logitScale)
		let lossSum = 0

		for (let s = 0; s < segments.length; s += 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			const [t0, t1] = seg
			const hitStart = Math.max(t0, prompt - 1)
			const hitEnd = Math.min(t1, totalRows - 1)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			const xSlice = lastEntry.subarray(hitStart * dimension, hitEnd * dimension)
			view.set(xSlice, activations + residual)
			this.#normalizeMem(
				this.#weights.norm,
				normOverride,
				activations + residual,
				activations + normed,
				hitCount,
				dimension,
			)
			const dHAll = new Float32Array(hitCount * dimension)
			for (let batch = 0; batch < hitCount; batch += batchSize) {
				const bCount = Math.min(batchSize, hitCount - batch)
				const maxVal = new Float64Array(bCount).fill(Number.NEGATIVE_INFINITY)
				const sumExp = new Float64Array(bCount)
				const targetLogit = new Float64Array(bCount)

				// Pass 1: online Float64 logsumexp across strips.
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const vRows = Math.min(stripWidth, vocabulary - v0)
					if (readoutOverride !== undefined) {
						applySectionMatrix(
							view,
							readoutOverride,
							v0,
							vRows,
							dimension,
							activations + normed + batch * dimension,
							activations + logitSlot,
							vRows,
							bCount,
							strict,
						)
					} else if (!strict || readout.format === 'F32' || readout.format === 'BF16') {
						this.#executor.multiply({
							weight: readout.offset + v0 * rowBytes,
							format: readout.format,
							rows: vRows,
							columns: dimension,
							input: normed + batch * dimension,
							output: logitSlot,
							stride: vRows,
							count: bCount,
						})
					} else {
						multiplyDequantRows(
							memory,
							readout.format,
							readout.offset + v0 * rowBytes,
							activations + normed + batch * dimension,
							activations + logitSlot,
							vRows,
							dimension,
							bCount,
							vRows,
						)
					}
					for (let r = 0; r < bCount; r += 1) {
						const rowOff = activations + logitSlot + r * vRows
						scaleSlice(view, rowOff, vRows, inverseLogitScale)
						const targetId = tokens[hitStart + batch + r + 1] ?? 0
						if (targetId >= v0 && targetId < v0 + vRows) {
							targetLogit[r] = view[rowOff + (targetId - v0)] ?? 0
						}
						let stripMax = Number.NEGATIVE_INFINITY
						for (let c = 0; c < vRows; c += 1) {
							const val = view[rowOff + c] ?? 0
							if (val > stripMax) stripMax = val
						}
						const prevMax = maxVal[r] ?? Number.NEGATIVE_INFINITY
						const newMax = stripMax > prevMax ? stripMax : prevMax
						const prevSum = sumExp[r] ?? 0
						const rescaled =
							prevSum > 0 && newMax > prevMax
								? prevSum * (strict ? exponentiate(prevMax - newMax) : Math.exp(prevMax - newMax))
								: prevSum
						let sum = rescaled
						for (let c = 0; c < vRows; c += 1) {
							const diff = (view[rowOff + c] ?? 0) - newMax
							sum += strict ? exponentiate(diff) : Math.exp(diff)
						}
						maxVal[r] = newMax
						sumExp[r] = sum
					}
				}
				const logZ = new Float64Array(bCount)
				for (let r = 0; r < bCount; r += 1) {
					const lz = (maxVal[r] ?? 0) + Math.log(sumExp[r] ?? 1)
					logZ[r] = lz
					const tokenCe = lz - (targetLogit[r] ?? 0)
					const targetIndex = hitStart + batch + r - (prompt - 1)
					if (lossWeights === undefined) {
						lossSum += tokenCe
					} else {
						const lw = lossWeights[targetIndex] ?? 0
						if (lw > 0) lossSum += lw * tokenCe
					}
					if (tokenLosses !== undefined) {
						tokenLosses[targetIndex] = Number.isNaN(tokenCe) ? Number.NaN : Math.max(0, tokenCe)
					}
				}

				// Pass 2: form exact dZ strip and accumulate dH += dZ @ W_out (+ dW_out if active).
				view.fill(0, activations + residual, activations + residual + bCount * dimension)
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const vRows = Math.min(stripWidth, vocabulary - v0)
					if (!singleStrip) {
						if (readoutOverride !== undefined) {
							applySectionMatrix(
								view,
								readoutOverride,
								v0,
								vRows,
								dimension,
								activations + normed + batch * dimension,
								activations + logitSlot,
								vRows,
								bCount,
								strict,
							)
						} else if (!strict || readout.format === 'F32' || readout.format === 'BF16') {
							this.#executor.multiply({
								weight: readout.offset + v0 * rowBytes,
								format: readout.format,
								rows: vRows,
								columns: dimension,
								input: normed + batch * dimension,
								output: logitSlot,
								stride: vRows,
								count: bCount,
							})
						} else {
							multiplyDequantRows(
								memory,
								readout.format,
								readout.offset + v0 * rowBytes,
								activations + normed + batch * dimension,
								activations + logitSlot,
								vRows,
								dimension,
								bCount,
								vRows,
							)
						}
					}
					for (let r = 0; r < bCount; r += 1) {
						const rowOff = activations + logitSlot + r * vRows
						if (!singleStrip) scaleSlice(view, rowOff, vRows, inverseLogitScale)
						const targetId = tokens[hitStart + batch + r + 1] ?? 0
						const targetIndex = hitStart + batch + r - (prompt - 1)
						const rowScale = gradScales === undefined ? gradScale : (gradScales[targetIndex] ?? 0)
						if (rowScale === 0) {
							view.fill(0, rowOff, rowOff + vRows)
						} else {
							const lz = logZ[r] ?? 0
							for (let c = 0; c < vRows; c += 1) {
								const diff = (view[rowOff + c] ?? 0) - lz
								const prob = strict ? exponentiate(diff) : Math.exp(diff)
								const indicator = v0 + c === targetId ? 1 : 0
								view[rowOff + c] = Math.fround(rowScale * inverseLogitScale * (prob - indicator))
							}
						}
					}
					if (readoutOverride !== undefined) {
						multiplyTransposeSection(
							view,
							activations + logitSlot,
							vRows,
							readoutOverride,
							v0,
							vRows,
							dimension,
							view,
							activations + residual,
							bCount,
							strict,
						)
						if (readoutActiveSlot !== undefined) {
							accumulateSectionGradient(
								view,
								activations + logitSlot,
								vRows,
								view,
								activations + normed + batch * dimension,
								dimension,
								readoutActiveSlot.slot.gradients,
								v0,
								vRows,
								dimension,
								bCount,
							)
						}
					} else {
						const canSimd =
							this.#executor.multiplyTranspose !== undefined &&
							((readout.format !== 'F32' && readout.format !== 'BF16') ||
								module === undefined ||
								dimension % 4 === 0)
						if (canSimd && this.#executor.multiplyTranspose !== undefined) {
							this.#executor.multiplyTranspose({
								weight: readout.offset + v0 * rowBytes,
								format: readout.format,
								rows: vRows,
								columns: dimension,
								input: logitSlot,
								output: residual,
								stride: vRows,
								count: bCount,
							})
						} else {
							multiplyTransposeRows(
								memory,
								readout.format,
								readout.offset + v0 * rowBytes,
								4 * (activations + logitSlot),
								4 * (activations + residual),
								vRows,
								dimension,
								bCount,
								vRows,
								0,
								dimension,
							)
						}
					}
				}
				dHAll.set(
					view.subarray(activations + residual, activations + residual + bCount * dimension),
					batch * dimension,
				)
			}
			backwardNormRows(
				xSlice,
				0,
				dHAll,
				0,
				normOverride ?? view,
				normOverride === undefined ? this.#weights.norm / 4 : 0,
				dResidual,
				hitStart * dimension,
				normSlot?.slot.gradients,
				hitCount,
				dimension,
				epsilon,
			)
		}
		return lossSum
	}

	// Runs one attention block backward in reverse segment order (single pass over causal KV).
	#attentionBlockBackward(
		layer: number,
		block: AttentionLayout,
		xIn: Float32Array,
		dResidual: Float32Array,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		totalLen: number,
	): void {
		const { architecture, strict } = this.#context
		const { family, dimension, queries, groups, head, rotary, epsilon } = architecture
		const { gated, interleaved, normed } = ARCHITECTURE_FAMILIES[family]
		const projection = computeProjection(architecture)
		const qWidth = queries * head
		const span = groups * head
		const keyed = (gated ? 2 : 1) * qWidth
		const { activations, residual, normed: normedOff, projected, attended } = this.#layout
		const cache = this.#readAttentionCache(layer)
		const view = this.#view

		const dKTotal = new Float64Array(totalLen * span)
		const dVTotal = new Float64Array(totalLen * span)
		const attnNormSlot = this.#readActiveSection(layer, 'attn_norm')
		const attnNormOverride =
			attnNormSlot?.slot.values ?? this.#readSectionValues(layer, 'attn_norm')
		const qNormSlot = this.#readActiveSection(layer, 'attn_q_norm')
		const qNormOverride = qNormSlot?.slot.values ?? this.#readSectionValues(layer, 'attn_q_norm')
		const kNormSlot = this.#readActiveSection(layer, 'attn_k_norm')
		const kNormOverride = kNormSlot?.slot.values ?? this.#readSectionValues(layer, 'attn_k_norm')

		const useF64 = segments.length > 1
		const layerSlots = useF64 ? this.#layerSlots(layer) : []
		const slotTotals = layerSlots.map((slot) => Float64Array.from(slot.gradients))

		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			if (seg === undefined) continue
			if (useF64) {
				for (const slot of layerSlots) slot.gradients.fill(0)
			}
			const [t0, t1] = seg
			const segLen = t1 - t0
			const xSeg = xIn.subarray(t0 * dimension, t1 * dimension)

			// Recompute segment attention forward, capturing Q, K_pre_norm, gate_sig, attended, and Flash stats (m, l).
			view.set(xSeg, activations + residual)
			this.#normalizeMem(
				block.attention,
				attnNormOverride,
				activations + residual,
				activations + normedOff,
				segLen,
				dimension,
			)
			const xNormed = view.slice(
				activations + normedOff,
				activations + normedOff + segLen * dimension,
			)
			this.#linearForward(
				block.projection,
				0,
				keyed,
				dimension,
				normedOff,
				projected,
				projection,
				segLen,
				layer,
				'attn_q',
			)
			this.#linearForward(
				block.projection,
				keyed,
				span,
				dimension,
				normedOff,
				projected + keyed,
				projection,
				segLen,
				layer,
				'attn_k',
			)
			const qPreNorm = new Float32Array(segLen * qWidth)
			const kPreNorm = new Float32Array(segLen * span)
			const gateSig = gated ? new Float32Array(segLen * qWidth) : undefined
			const qRot = new Float32Array(segLen * qWidth)

			for (let token = 0; token < segLen; token += 1) {
				const row = activations + projected + token * projection
				if (gated && gateSig !== undefined) {
					for (let index = 0; index < qWidth; index += 1) {
						const lane = index % head
						const gVal = view[row + (index - lane) * 2 + head + lane] ?? 0
						gateSig[token * qWidth + index] = Math.fround(computeSigmoid(gVal, strict))
					}
					for (let h = 1; h < queries; h += 1) {
						view.copyWithin(row + h * head, row + 2 * h * head, row + 2 * h * head + head)
					}
				}
				qPreNorm.set(view.subarray(row, row + qWidth), token * qWidth)
				kPreNorm.set(view.subarray(row + keyed, row + keyed + span), token * span)
				if (normed) {
					this.#normalizeMem(block.query ?? 0, qNormOverride, row, row, queries, head)
				}
				this.#rotateForward(row, queries, head, rotary, interleaved, t0 + token)
				qRot.set(view.subarray(row, row + qWidth), token * qWidth)
			}

			// Recompute causal attended output + exact Flash softmax stats (m, l) with zero O(L^2) storage.
			const attendedRaw = new Float32Array(segLen * qWidth)
			const statsM = new Float64Array(segLen * queries)
			const statsL = new Float64Array(segLen * queries)
			this.#attendFlashForward(
				qRot,
				cache.keys,
				cache.values,
				attendedRaw,
				statsM,
				statsL,
				t0,
				segLen,
			)
			const attendedGated = new Float32Array(segLen * qWidth)
			if (gated && gateSig !== undefined) {
				for (let index = 0; index < segLen * qWidth; index += 1) {
					attendedGated[index] = Math.fround((attendedRaw[index] ?? 0) * (gateSig[index] ?? 0))
				}
			} else {
				attendedGated.set(attendedRaw)
			}
			view.set(attendedGated, activations + attended)
			this.#linearForward(
				[block.output],
				0,
				dimension,
				qWidth,
				attended,
				normedOff,
				dimension,
				segLen,
				layer,
				'attn_output',
			)
			const scales = resolveArchitectureScales(architecture)
			const xMid = new Float32Array(segLen * dimension)
			for (let index = 0; index < segLen * dimension; index += 1) {
				const attentionOutput = view[activations + normedOff + index] ?? 0
				xMid[index] = Math.fround(
					(xSeg[index] ?? 0) +
						(scales.residual === 1
							? attentionOutput
							: Math.fround(scales.residual * attentionOutput)),
				)
			}

			// Feed-forward backward on segment `[t0, t1)`.
			const dOutSeg = dResidual.slice(t0 * dimension, t1 * dimension)
			const dXMid = new Float32Array(segLen * dimension)
			this.#feedBackward(layer, block, xMid, dOutSeg, dXMid, segLen)

			// attn_output backward: x = attendedGated in attended, dy = residualScale * dXMid in normed, dx -> projected.
			view.set(attendedGated, activations + attended)
			if (scales.residual === 1) {
				view.set(dXMid, activations + normedOff)
			} else {
				for (let index = 0; index < segLen * dimension; index += 1) {
					view[activations + normedOff + index] = Math.fround((dXMid[index] ?? 0) * scales.residual)
				}
			}
			view.fill(0, activations + projected, activations + projected + segLen * qWidth)
			this.#linearBackward(
				[block.output],
				0,
				dimension,
				qWidth,
				attended,
				qWidth,
				normedOff,
				dimension,
				projected,
				segLen,
				layer,
				'attn_output',
			)
			const dAttendedGated = view.slice(
				activations + projected,
				activations + projected + segLen * qWidth,
			)
			const dAttended = new Float32Array(segLen * qWidth)
			const dGateRaw = gated ? new Float32Array(segLen * qWidth) : undefined
			if (gated && gateSig !== undefined && dGateRaw !== undefined) {
				for (let index = 0; index < segLen * qWidth; index += 1) {
					const dyVal = dAttendedGated[index] ?? 0
					const sig = gateSig[index] ?? 0
					const aVal = attendedRaw[index] ?? 0
					dAttended[index] = Math.fround(dyVal * sig)
					dGateRaw[index] = Math.fround(dyVal * aVal * sig * (1 - sig))
				}
			} else {
				dAttended.set(dAttendedGated)
			}

			// Flash-style tiled causal GQA backward into dQ, dKTotal, dVTotal.
			const dQ = new Float32Array(segLen * qWidth)
			backwardAttentionTile(
				qRot,
				view,
				cache.keys,
				view,
				cache.values,
				attendedRaw,
				statsM,
				statsL,
				dAttended,
				dQ,
				dKTotal,
				dVTotal,
				t0,
				segLen,
				queries,
				groups,
				head,
				strict,
				Math.fround(scales.attention),
			)

			// Reverse segment sweep completes dKTotal[t0..t1) and dVTotal[t0..t1).
			const dKSeg = Float32Array.from(dKTotal.subarray(t0 * span, t1 * span))
			const dVSeg = Float32Array.from(dVTotal.subarray(t0 * span, t1 * span))
			backwardRotaryRows(
				dQ,
				0,
				qWidth,
				queries,
				head,
				rotary,
				interleaved,
				this.#rotary,
				this.#axes,
				t0,
				segLen,
			)
			backwardRotaryRows(
				dKSeg,
				0,
				span,
				groups,
				head,
				rotary,
				interleaved,
				this.#rotary,
				this.#axes,
				t0,
				segLen,
			)
			const dQFinal = new Float32Array(segLen * qWidth)
			const dKFinal = new Float32Array(segLen * span)
			if (normed) {
				backwardNormRows(
					qPreNorm,
					0,
					dQ,
					0,
					qNormOverride ?? view,
					qNormOverride === undefined ? (block.query ?? 0) / 4 : 0,
					dQFinal,
					0,
					qNormSlot?.slot.gradients,
					segLen * queries,
					head,
					epsilon,
				)
				backwardNormRows(
					kPreNorm,
					0,
					dKSeg,
					0,
					kNormOverride ?? view,
					kNormOverride === undefined ? (block.key ?? 0) / 4 : 0,
					dKFinal,
					0,
					kNormSlot?.slot.gradients,
					segLen * groups,
					head,
					epsilon,
				)
			} else {
				dQFinal.set(dQ)
				dKFinal.set(dKSeg)
			}

			// Pack [dQ_interleaved_or_dQ, dKFinal, dVSeg] into activations + projected and xNormed into normedOff.
			view.set(xNormed, activations + normedOff)
			for (let token = 0; token < segLen; token += 1) {
				const dst = activations + projected + token * projection
				if (gated && dGateRaw !== undefined) {
					for (let h = 0; h < queries; h += 1) {
						const qSrc = token * qWidth + h * head
						view.set(dQFinal.subarray(qSrc, qSrc + head), dst + 2 * h * head)
						view.set(dGateRaw.subarray(qSrc, qSrc + head), dst + (2 * h + 1) * head)
					}
				} else {
					view.set(dQFinal.subarray(token * qWidth, (token + 1) * qWidth), dst)
				}
				view.set(dKFinal.subarray(token * span, (token + 1) * span), dst + keyed)
				view.set(dVSeg.subarray(token * span, (token + 1) * span), dst + keyed + span)
			}
			view.fill(0, activations + residual, activations + residual + segLen * dimension)
			this.#linearBackward(
				block.projection,
				0,
				keyed,
				dimension,
				normedOff,
				dimension,
				projected,
				projection,
				residual,
				segLen,
				layer,
				'attn_q',
			)
			this.#linearBackward(
				block.projection,
				keyed,
				span,
				dimension,
				normedOff,
				dimension,
				projected + keyed,
				projection,
				residual,
				segLen,
				layer,
				'attn_k',
			)
			this.#linearBackward(
				block.projection,
				keyed + span,
				span,
				dimension,
				normedOff,
				dimension,
				projected + keyed + span,
				projection,
				residual,
				segLen,
				layer,
				'attn_v',
			)
			const dNormed = view.slice(
				activations + residual,
				activations + residual + segLen * dimension,
			)
			const dXFromAttn = new Float32Array(segLen * dimension)
			backwardNormRows(
				xSeg,
				0,
				dNormed,
				0,
				attnNormOverride ?? view,
				attnNormOverride === undefined ? block.attention / 4 : 0,
				dXFromAttn,
				0,
				attnNormSlot?.slot.gradients,
				segLen,
				dimension,
				epsilon,
			)
			for (let index = 0; index < segLen * dimension; index += 1) {
				dResidual[t0 * dimension + index] = Math.fround(
					(dXMid[index] ?? 0) + (dXFromAttn[index] ?? 0),
				)
			}
			if (useF64) {
				this.#mergeLayerTotals(layerSlots, slotTotals)
			}
		}
		if (useF64) {
			this.#flushLayerTotals(layerSlots, slotTotals)
		}
	}

	// Runs one delta block backward in reverse segment order with exact dS and 3-row dWindow handoffs.
	#deltaBlockBackward(
		layer: number,
		block: DeltaLayout,
		xIn: Float32Array,
		dResidual: Float32Array,
		segments: ReadonlyArray<readonly [start: number, end: number]>,
		bounds: ReadonlyArray<{ readonly window: Float32Array; readonly matrix: Float64Array }>,
	): void {
		const { architecture, strict } = this.#context
		const { dimension, epsilon, delta } = architecture
		if (delta === undefined) return
		const { keys, values, head } = delta
		const channels = computeChannels(delta)
		const inner = values * head
		const stride = computeDeltaProjection(delta)
		const qkWidth = keys * head
		const { activations, residual, normed, projected, gated, product } = this.#layout
		const view = this.#view

		const attnNormSlot = this.#readActiveSection(layer, 'attn_norm')
		const attnNormOverride =
			attnNormSlot?.slot.values ?? this.#readSectionValues(layer, 'attn_norm')
		const convSlot = this.#readActiveSection(layer, 'ssm_conv1d')
		const convTaps =
			convSlot?.slot.values ??
			this.#readSectionValues(layer, 'ssm_conv1d') ??
			view.slice(block.taps / 4, block.taps / 4 + channels * CONVOLUTION_TAPS)
		const biasSlot = this.#readActiveSection(layer, 'ssm_dt')
		const biasVec =
			biasSlot?.slot.values ??
			this.#readSectionValues(layer, 'ssm_dt') ??
			view.slice(block.bias / 4, block.bias / 4 + values)
		const factorSlot = this.#readActiveSection(layer, 'ssm_a')
		const factorVec =
			factorSlot?.slot.values ??
			this.#readSectionValues(layer, 'ssm_a') ??
			view.slice(block.decay / 4, block.decay / 4 + values)
		const ssmNormSlot = this.#readActiveSection(layer, 'ssm_norm')
		const ssmNormOverride = ssmNormSlot?.slot.values ?? this.#readSectionValues(layer, 'ssm_norm')

		const dState = new Float64Array(values * head * head)
		const dsFuture = new Float64Array((CONVOLUTION_TAPS - 1) * channels)
		const wyScratch = this.#wyScratch
		if (wyScratch === undefined) {
			throw new InferError('The architecture has no delta blocks for Compact WY scratch.', {
				code: 'ARGUMENT',
			})
		}
		const accumulateFloat64 = segments.length > 1
		const layerSlots = accumulateFloat64 ? this.#layerSlots(layer) : []
		const slotTotals = layerSlots.map((slot) => Float64Array.from(slot.gradients))

		for (let s = segments.length - 1; s >= 0; s -= 1) {
			const seg = segments[s]
			const boundary = bounds[s]
			if (seg === undefined || boundary === undefined) continue
			if (accumulateFloat64) {
				for (const slot of layerSlots) slot.gradients.fill(0)
			}
			const [t0, t1] = seg
			const segmentLength = t1 - t0
			const xSeg = xIn.subarray(t0 * dimension, t1 * dimension)

			// Recompute segment forward from boundary (window, S).
			view.set(xSeg, activations + residual)
			this.#normalizeMem(
				block.delta,
				attnNormOverride,
				activations + residual,
				activations + normed,
				segmentLength,
				dimension,
			)
			const xNormed = view.slice(
				activations + normed,
				activations + normed + segmentLength * dimension,
			)
			this.#linearForward(
				block.projection,
				0,
				channels,
				dimension,
				normed,
				projected,
				stride,
				segmentLength,
				layer,
				'attn_qkv',
			)
			this.#linearForward(
				block.projection,
				channels,
				inner,
				dimension,
				normed,
				projected + channels,
				stride,
				segmentLength,
				layer,
				'attn_gate',
			)
			this.#linearForward(
				block.projection,
				channels + inner,
				values,
				dimension,
				normed,
				projected + channels + inner,
				stride,
				segmentLength,
				layer,
				'ssm_beta',
			)
			this.#linearForward(
				block.projection,
				channels + inner + values,
				values,
				dimension,
				normed,
				projected + channels + inner + values,
				stride,
				segmentLength,
				layer,
				'ssm_alpha',
			)

			const preConv = new Float32Array(segmentLength * channels)
			const gateRaw = new Float32Array(segmentLength * inner)
			const betaRaw = new Float32Array(segmentLength * values)
			const alphaRaw = new Float32Array(segmentLength * values)
			for (let t = 0; t < segmentLength; t += 1) {
				const row = activations + projected + t * stride
				preConv.set(view.subarray(row, row + channels), t * channels)
				gateRaw.set(view.subarray(row + channels, row + channels + inner), t * inner)
				betaRaw.set(
					view.subarray(row + channels + inner, row + channels + inner + values),
					t * values,
				)
				alphaRaw.set(
					view.subarray(row + channels + inner + values, row + channels + inner + 2 * values),
					t * values,
				)
			}

			// Recompute causal conv1d + inline SiLU, recording pre-SiLU convSum and post-SiLU postConv.
			const convSum = new Float32Array(segmentLength * channels)
			const postConv = new Float32Array(segmentLength * channels)
			for (let c = 0; c < channels; c += 1) {
				const wBase = c * CONVOLUTION_TAPS
				const w0 = convTaps[wBase] ?? 0
				const w1 = convTaps[wBase + 1] ?? 0
				const w2 = convTaps[wBase + 2] ?? 0
				const w3 = convTaps[wBase + 3] ?? 0
				let first = boundary.window[c] ?? 0
				let second = boundary.window[channels + c] ?? 0
				let third = boundary.window[2 * channels + c] ?? 0
				for (let t = 0; t < segmentLength; t += 1) {
					const input = preConv[t * channels + c] ?? 0
					const sum = w0 * first + w1 * second + w2 * third + w3 * input
					convSum[t * channels + c] = Math.fround(sum)
					postConv[t * channels + c] = Math.fround(
						sum / (1 + (strict ? exponentiate(-sum) : Math.exp(-sum))),
					)
					first = second
					second = third
					third = input
				}
			}

			// Split Q, K, V and apply L2 unit norm to Q and K heads only.
			const qUnit = new Float32Array(segmentLength * qkWidth)
			const kUnit = new Float32Array(segmentLength * qkWidth)
			const vVal = new Float32Array(segmentLength * inner)
			for (let t = 0; t < segmentLength; t += 1) {
				const base = t * channels
				qUnit.set(postConv.subarray(base, base + qkWidth), t * qkWidth)
				kUnit.set(postConv.subarray(base + qkWidth, base + 2 * qkWidth), t * qkWidth)
				vVal.set(postConv.subarray(base + 2 * qkWidth, base + channels), t * inner)
				writeUnitRows(qUnit, t * qkWidth, keys, head, epsilon)
				writeUnitRows(kUnit, t * qkWidth, keys, head, epsilon)
			}

			// Recompute beta sigmoid and log-decay g_t <= 0.
			const betaSig = new Float32Array(segmentLength * values)
			const logDecayVal = new Float32Array(segmentLength * values)
			for (let t = 0; t < segmentLength; t += 1) {
				for (let h = 0; h < values; h += 1) {
					const index = t * values + h
					betaSig[index] = Math.fround(computeSigmoid(betaRaw[index] ?? 0, strict))
					logDecayVal[index] = Math.fround(
						computeDeltaLogDecay(alphaRaw[index] ?? 0, biasVec[h] ?? 0, factorVec[h] ?? 0, strict),
					)
				}
			}

			// Recompute DeltaNet readout with C = 64 Difference-Form Compact WY.
			const headSquare = head * head
			const stateStep = values * headSquare
			const recurOut = new Float32Array(segmentLength * inner)
			const recurScale = Math.fround(1 / Math.sqrt(head))
			const chunkCount = Math.ceil(segmentLength / DELTA_WY_CHUNK)
			const chunkStates = chunkCount > 1 ? new Float64Array(chunkCount * stateStep) : undefined
			const wyWorkState = boundary.matrix.slice()
			for (let chunk = 0; chunk < chunkCount; chunk += 1) {
				if (chunkStates !== undefined) chunkStates.set(wyWorkState, chunk * stateStep)
				const chunkStart = chunk * DELTA_WY_CHUNK
				const chunkLength = Math.min(DELTA_WY_CHUNK, segmentLength - chunkStart)
				forwardDeltaWY(
					qUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					kUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					vVal.subarray(chunkStart * inner, (chunkStart + chunkLength) * inner),
					betaSig.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					logDecayVal.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					wyWorkState,
					recurOut.subarray(chunkStart * inner, (chunkStart + chunkLength) * inner),
					chunkLength,
					keys,
					values,
					head,
					recurScale,
					wyScratch,
					0,
					qkWidth,
					0,
					qkWidth,
					0,
					inner,
					0,
					values,
					0,
					values,
					0,
					0,
					inner,
					strict,
				)
			}

			// Recompute ssm_norm + SwiGLU gated readout + ssm_out + residual xMid.
			const normedOut = new Float32Array(segmentLength * inner)
			const ssmGain = ssmNormOverride ?? view.slice(block.norm / 4, block.norm / 4 + head)
			for (let row = 0; row < segmentLength * values; row += 1) {
				const base = row * head
				const scale = computeRowScale(recurOut, base, head, epsilon)
				for (let lane = 0; lane < head; lane += 1) {
					normedOut[base + lane] = Math.fround(
						(ssmGain[lane] ?? 0) * (recurOut[base + lane] ?? 0) * scale,
					)
				}
			}
			const gatedProd = new Float32Array(segmentLength * inner)
			for (let index = 0; index < segmentLength * inner; index += 1) {
				const g = gateRaw[index] ?? 0
				const u = normedOut[index] ?? 0
				gatedProd[index] = Math.fround((g / (1 + (strict ? exponentiate(-g) : Math.exp(-g)))) * u)
			}
			view.set(gatedProd, activations + product)
			this.#linearForward(
				[block.output],
				0,
				dimension,
				inner,
				product,
				normed,
				dimension,
				segmentLength,
				layer,
				'ssm_out',
			)
			const xMid = new Float32Array(segmentLength * dimension)
			for (let index = 0; index < segmentLength * dimension; index += 1) {
				xMid[index] = Math.fround((xSeg[index] ?? 0) + (view[activations + normed + index] ?? 0))
			}

			// Feed-forward backward on segment `[t0, t1)`.
			const dOutSeg = dResidual.slice(t0 * dimension, t1 * dimension)
			const dXMid = new Float32Array(segmentLength * dimension)
			this.#feedBackward(layer, block, xMid, dOutSeg, dXMid, segmentLength)

			// ssm_out backward: x = gatedProd in product, dy = dXMid in normed, dx -> gated.
			view.set(gatedProd, activations + product)
			view.set(dXMid, activations + normed)
			view.fill(0, activations + gated, activations + gated + segmentLength * inner)
			this.#linearBackward(
				[block.output],
				0,
				dimension,
				inner,
				product,
				inner,
				normed,
				dimension,
				gated,
				segmentLength,
				layer,
				'ssm_out',
			)
			const dGatedProd = view.slice(
				activations + gated,
				activations + gated + segmentLength * inner,
			)

			// SwiGLU gated readout backward.
			const dGateRaw = new Float32Array(segmentLength * inner)
			const dNormedOut = new Float32Array(segmentLength * inner)
			backwardSwiGLU(
				gateRaw,
				normedOut,
				dGatedProd,
				dGateRaw,
				dNormedOut,
				segmentLength * inner,
				strict,
			)

			// ssm_norm per-head RMSNorm backward.
			const dRecurOut = new Float32Array(segmentLength * inner)
			backwardNormRows(
				recurOut,
				0,
				dNormedOut,
				0,
				ssmGain,
				0,
				dRecurOut,
				0,
				ssmNormSlot?.slot.gradients,
				segmentLength * values,
				head,
				epsilon,
			)

			// Exact reverse-chunk Difference-Form Compact WY DeltaNet recurrence backward.
			const dQUnit = new Float32Array(segmentLength * qkWidth)
			const dKUnit = new Float32Array(segmentLength * qkWidth)
			const dVVal = new Float32Array(segmentLength * inner)
			const dBetaSig = new Float32Array(segmentLength * values)
			const dLogDecayVal = new Float32Array(segmentLength * values)
			for (let chunk = chunkCount - 1; chunk >= 0; chunk -= 1) {
				const chunkStart = chunk * DELTA_WY_CHUNK
				const chunkLength = Math.min(DELTA_WY_CHUNK, segmentLength - chunkStart)
				const entryState =
					chunkStates === undefined
						? boundary.matrix
						: chunkStates.subarray(chunk * stateStep, (chunk + 1) * stateStep)
				backwardDeltaWY(
					qUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					kUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					vVal.subarray(chunkStart * inner, (chunkStart + chunkLength) * inner),
					betaSig.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					logDecayVal.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					entryState,
					dRecurOut.subarray(chunkStart * inner, (chunkStart + chunkLength) * inner),
					dState,
					dQUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					dKUnit.subarray(chunkStart * qkWidth, (chunkStart + chunkLength) * qkWidth),
					dVVal.subarray(chunkStart * inner, (chunkStart + chunkLength) * inner),
					dBetaSig.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					dLogDecayVal.subarray(chunkStart * values, (chunkStart + chunkLength) * values),
					chunkLength,
					keys,
					values,
					head,
					recurScale,
					wyScratch,
					strict,
				)
			}

			// Decay and beta gate backward.
			const dBetaRaw = new Float32Array(segmentLength * values)
			const dAlphaRaw = new Float32Array(segmentLength * values)
			backwardDeltaLogDecay(
				alphaRaw,
				betaSig,
				biasVec,
				factorVec,
				dBetaSig,
				dLogDecayVal,
				dBetaRaw,
				dAlphaRaw,
				biasSlot?.slot.gradients,
				factorSlot?.slot.gradients,
				segmentLength,
				values,
				strict,
			)

			// Per-head L2 unit norm backward for Q and K; V passes through unchanged.
			const dPostConv = new Float32Array(segmentLength * channels)
			backwardUnitRows(
				postConv,
				0,
				channels,
				qUnit,
				0,
				qkWidth,
				dQUnit,
				0,
				qkWidth,
				dPostConv,
				0,
				channels,
				keys,
				head,
				epsilon,
				segmentLength,
			)
			backwardUnitRows(
				postConv,
				qkWidth,
				channels,
				kUnit,
				0,
				qkWidth,
				dKUnit,
				0,
				qkWidth,
				dPostConv,
				qkWidth,
				channels,
				keys,
				head,
				epsilon,
				segmentLength,
			)
			for (let t = 0; t < segmentLength; t += 1) {
				dPostConv.set(dVVal.subarray(t * inner, (t + 1) * inner), t * channels + 2 * qkWidth)
			}

			// Causal 4-tap depthwise conv1d + inline SiLU backward with 3-row dsFuture carry.
			const dPreConv = new Float32Array(segmentLength * channels)
			backwardConvolveRows(
				preConv,
				convSum,
				boundary.window,
				convTaps,
				dPostConv,
				dsFuture,
				dPreConv,
				convSlot?.slot.gradients,
				segmentLength,
				channels,
				strict,
			)

			// Fused delta projection backward into dNormed.
			view.set(xNormed, activations + normed)
			for (let t = 0; t < segmentLength; t += 1) {
				const dst = activations + projected + t * stride
				view.set(dPreConv.subarray(t * channels, (t + 1) * channels), dst)
				view.set(dGateRaw.subarray(t * inner, (t + 1) * inner), dst + channels)
				view.set(dBetaRaw.subarray(t * values, (t + 1) * values), dst + channels + inner)
				view.set(dAlphaRaw.subarray(t * values, (t + 1) * values), dst + channels + inner + values)
			}
			view.fill(0, activations + residual, activations + residual + segmentLength * dimension)
			this.#linearBackward(
				block.projection,
				0,
				channels,
				dimension,
				normed,
				dimension,
				projected,
				stride,
				residual,
				segmentLength,
				layer,
				'attn_qkv',
			)
			this.#linearBackward(
				block.projection,
				channels,
				inner,
				dimension,
				normed,
				dimension,
				projected + channels,
				stride,
				residual,
				segmentLength,
				layer,
				'attn_gate',
			)
			this.#linearBackward(
				block.projection,
				channels + inner,
				values,
				dimension,
				normed,
				dimension,
				projected + channels + inner,
				stride,
				residual,
				segmentLength,
				layer,
				'ssm_beta',
			)
			this.#linearBackward(
				block.projection,
				channels + inner + values,
				values,
				dimension,
				normed,
				dimension,
				projected + channels + inner + values,
				stride,
				residual,
				segmentLength,
				layer,
				'ssm_alpha',
			)
			const dNormed = view.slice(
				activations + residual,
				activations + residual + segmentLength * dimension,
			)
			const dXFromDelta = new Float32Array(segmentLength * dimension)
			backwardNormRows(
				xSeg,
				0,
				dNormed,
				0,
				attnNormOverride ?? view,
				attnNormOverride === undefined ? block.delta / 4 : 0,
				dXFromDelta,
				0,
				attnNormSlot?.slot.gradients,
				segmentLength,
				dimension,
				epsilon,
			)
			for (let index = 0; index < segmentLength * dimension; index += 1) {
				dResidual[t0 * dimension + index] = Math.fround(
					(dXMid[index] ?? 0) + (dXFromDelta[index] ?? 0),
				)
			}
			if (accumulateFloat64) {
				this.#mergeLayerTotals(layerSlots, slotTotals)
			}
		}
		if (accumulateFloat64) {
			this.#flushLayerTotals(layerSlots, slotTotals)
		}
	}

	// Lists all active TrainSlot buffers owned by one decoder layer.
	#layerSlots(layer: number): readonly TrainSlot[] {
		if (this.#plan?.mode === 'adapter') {
			return this.#adapters
				.filter((pair) => pair.layer === layer)
				.flatMap((pair) => [pair.down, pair.up])
		}
		const slots: TrainSlot[] = []
		for (const entry of this.#sections.values()) {
			if (entry.layer === layer) slots.push(entry.slot)
		}
		return slots
	}

	// Merges one segment's F32 slot gradients into per-block Float64 accumulators.
	#mergeLayerTotals(slots: readonly TrainSlot[], totals: readonly Float64Array[]): void {
		for (let s = 0; s < slots.length; s += 1) {
			const slot = slots[s]
			const acc = totals[s]
			if (slot === undefined || acc === undefined) continue
			const grad = slot.gradients
			for (let index = 0; index < grad.length; index += 1) {
				acc[index] = (acc[index] ?? 0) + (grad[index] ?? 0)
			}
		}
	}

	// Flushes per-block Float64 gradient accumulators back to each slot's F32 grad buffer.
	#flushLayerTotals(slots: readonly TrainSlot[], totals: readonly Float64Array[]): void {
		for (let s = 0; s < slots.length; s += 1) {
			const slot = slots[s]
			const acc = totals[s]
			if (slot === undefined || acc === undefined) continue
			const grad = slot.gradients
			for (let index = 0; index < grad.length; index += 1) {
				grad[index] = Math.fround(acc[index] ?? 0)
			}
		}
	}

	// Runs Flash-style online tiled causal GQA forward, writing attended output and exact (m, l) stats.
	#attendFlashForward(
		q: Float32Array,
		kBase: number,
		vBase: number,
		out: Float32Array,
		statsM: Float64Array,
		statsL: Float64Array,
		startPos: number,
		count: number,
	): void {
		const { queries, groups, head } = this.#context.architecture
		const { strict } = this.#context
		const view = this.#view
		const ratio = queries / groups
		const scale = Math.fround(resolveArchitectureScales(this.#context.architecture).attention)
		const qWidth = queries * head
		const kvSpan = groups * head
		const acc = new Float64Array(head)
		const tileScores = new Float64Array(ATTEND_TILE)

		for (let r = 0; r < count; r += 1) {
			const t = startPos + r
			for (let h = 0; h < queries; h += 1) {
				const g = Math.floor(h / ratio)
				const qOff = r * qWidth + h * head
				acc.fill(0)
				let m = Number.NEGATIVE_INFINITY
				let l = 0
				for (let tileStart = 0; tileStart <= t; tileStart += ATTEND_TILE) {
					const tileEnd = Math.min(tileStart + ATTEND_TILE, t + 1)
					const tileLen = tileEnd - tileStart
					let tileMax = Number.NEGATIVE_INFINITY
					for (let idx = 0; idx < tileLen; idx += 1) {
						const kvOff = (tileStart + idx) * kvSpan + g * head
						let dot = 0
						for (let lane = 0; lane < head; lane += 1) {
							dot += (q[qOff + lane] ?? 0) * (view[kBase + kvOff + lane] ?? 0)
						}
						const score = dot * scale
						tileScores[idx] = score
						if (score > tileMax) tileMax = score
					}
					const newMax = tileMax > m ? tileMax : m
					const rescale =
						l > 0 && newMax > m ? (strict ? exponentiate(m - newMax) : Math.exp(m - newMax)) : 1
					if (rescale !== 1) {
						l *= rescale
						for (let lane = 0; lane < head; lane += 1) {
							acc[lane] = (acc[lane] ?? 0) * rescale
						}
					}
					for (let idx = 0; idx < tileLen; idx += 1) {
						const shifted = (tileScores[idx] ?? 0) - newMax
						const w = strict ? exponentiate(shifted) : Math.exp(shifted)
						l += w
						const kvOff = (tileStart + idx) * kvSpan + g * head
						for (let lane = 0; lane < head; lane += 1) {
							acc[lane] = (acc[lane] ?? 0) + w * (view[vBase + kvOff + lane] ?? 0)
						}
					}
					m = newMax
				}
				statsM[r * queries + h] = m
				statsL[r * queries + h] = l
				for (let lane = 0; lane < head; lane += 1) {
					out[qOff + lane] = Math.fround((acc[lane] ?? 0) / l)
				}
			}
		}
	}

	// Rotates `heads` heads of one token row forward in place in kernel memory.
	#rotateForward(
		offset: number,
		heads: number,
		head: number,
		rotary: number,
		interleaved: boolean,
		pos: number,
	): void {
		const half = rotary / 2
		const view = this.#view
		const table = this.#rotary
		const axes = this.#axes
		for (let h = 0; h < heads; h += 1) {
			const headBase = offset + h * head
			for (let pair = 0; pair < half; pair += 1) {
				const value = (axes[pair] ?? 3) === 3 ? 0 : pos
				const angle = 2 * (value * half + pair)
				const cos = table[angle] ?? 1
				const sin = table[angle + 1] ?? 0
				const offA = headBase + (interleaved ? 2 * pair : pair)
				const offB = headBase + (interleaved ? 2 * pair + 1 : pair + half)
				const a = view[offA] ?? 0
				const b = view[offB] ?? 0
				view[offA] = a * cos - b * sin
				view[offB] = b * cos + a * sin
			}
		}
	}

	// Runs causal 4-tap depthwise convolution with an out-of-band Float32Array taps override.
	#convolveWithOverride(
		taps: Float32Array,
		window: number,
		source: number,
		count: number,
		channels: number,
		stride: number,
	): void {
		const view = this.#view
		const { strict } = this.#context
		for (let c = 0; c < channels; c += 1) {
			const base = c * CONVOLUTION_TAPS
			const w0 = taps[base] ?? 0
			const w1 = taps[base + 1] ?? 0
			const w2 = taps[base + 2] ?? 0
			const w3 = taps[base + 3] ?? 0
			let first = view[window + c] ?? 0
			let second = view[window + channels + c] ?? 0
			let third = view[window + 2 * channels + c] ?? 0
			for (let t = 0; t < count; t += 1) {
				const at = source + t * stride + c
				const input = view[at] ?? 0
				const sum = w0 * first + w1 * second + w2 * third + w3 * input
				view[at] = sum / (1 + (strict ? exponentiate(-sum) : Math.exp(-sum)))
				first = second
				second = third
				third = input
			}
			view[window + c] = first
			view[window + channels + c] = second
			view[window + 2 * channels + c] = third
		}
	}

	// Adds `normed` (scaled by `scales.residual`) into `residual` in kernel memory.
	#addResidual(length: number): void {
		const { activations, residual, normed } = this.#layout
		const scale = resolveArchitectureScales(this.#context.architecture).residual
		addScaledSlice(
			this.#view,
			activations + residual,
			activations + normed,
			length,
			scale,
			this.#executor,
		)
	}

	// Reads an attention block's cache from the memory layout.
	#readAttentionCache(layer: number): AttentionCache {
		const cache = this.#layout.blocks[layer]
		if (cache?.mixer !== 'attention') {
			throw new InferError(`Block ${layer} is no attention block.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return cache
	}

	// Reads a delta block's cache from the memory layout.
	#readDeltaCache(layer: number): DeltaCache {
		const cache = this.#layout.blocks[layer]
		if (cache?.mixer !== 'delta') {
			throw new InferError(`Block ${layer} is no delta block.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return cache
	}
}
