import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	WGSLBatchInterface,
	WGSLBinding,
	WGSLFieldMap,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSlotMap,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import type {
	AdaptCommand,
	AdapterInterface,
	AdapterTarget,
	AdvanceCommand,
	AdvanceResult,
	BatchCommand,
	BatchForwardInterface,
	BatchPage,
	BatchResult,
	BatchSpan,
	BatchWindow,
	CacheFormat,
	CacheState,
	DeltaState,
	DeviceLimits,
	DeviceReading,
	Digest,
	EmbedCommand,
	EvictCommand,
	ExecutorContext,
	ExpertPagerInterface,
	GraphicsForwardOptions,
	LoadCommand,
	PassAdapterLayout,
	PassAttentionCache,
	PassBank,
	PassBinding,
	PassCachePlan,
	PassDeltaCache,
	PassDispatch,
	PassFuseOptions,
	PassPlanInput,
	PassRotary,
	PassSectionLayout,
	PassStateLayout,
	PassWrite,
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
import {
	defaultOption,
	isArray,
	isBoolean,
	isFiniteNumber,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createWGSLSession, isWGSLError, WGSL_USAGE } from '@orkestrel/wgsl'
import {
	ADAPTER_BUDGET,
	ADVANCE_COUNT,
	ARCHITECTURE_FAMILIES,
	BACKWARD_PROGRAMS,
	BATCH_BLOCK,
	CONVOLUTION_TAPS,
	FORWARD_CHUNK,
	FORWARD_FAMILIES,
	FORWARD_FLIGHT,
	FORWARD_PROGRAMS,
	FORWARD_TAPER,
	FRAME_SLICE_MS,
	LITTLE_ENDIAN,
	PASS_ADVANCE_LIMIT,
	PASS_BANK_CAP,
	PASS_DECODE,
	PASS_GEMM_MIN,
	PASS_GEMM_TILE,
	PASS_SELECT_LIMIT,
	ROUND_ROWS,
	UPLOAD_CHUNK,
	VOCABULARY_STRIP,
} from '../constants.js'
import { Adapter } from '../adapters/Adapter.js'
import { InferError, isInferError } from '../errors.js'
import {
	adjustSelectLogits,
	alignOffset,
	buildAttentionPasses,
	buildAttendPass,
	buildConvolvePass,
	buildCopyPass,
	buildDecayPass,
	buildDeltaPasses,
	buildDeviceReading,
	buildEmbedPasses,
	buildFactorPass,
	buildFeedPasses,
	buildMultiplyPasses,
	buildNormalizePass,
	buildPassBinding,
	buildPassBuffers,
	buildPassSection,
	buildPassValues,
	buildPoolPass,
	buildRecurPass,
	buildRotatePass,
	buildSelectPasses,
	buildSigmoidPass,
	buildUnitPass,
	checkAdapterBinding,
	checkCacheFormat,
	checkCount,
	checkDestroyed,
	checkSectionBinding,
	checkSelectAdjustment,
	collectSelectEntries,
	computeCacheRowBytes,
	computeChannels,
	computeDeltaProjection,
	computeDeltaStamp,
	computeLedgerLength,
	computePassAdapterLayout,
	computePassGroups,
	computePassSectionLayout,
	computePassStateLayout,
	computePassSubmissions,
	computeProjection,
	computeRotaryAxes,
	computeRotarySlice,
	computeRowPasses,
	computeTopK,
	countSequenceRows,
	createLazyPackedCacheState,
	createPassBuffer,
	fusePasses,
	joinBytes,
	matchesPassAlignment,
	mergeSelectCandidates,
	planPasses,
	readCacheRow,
	readDeviceLimits,
	readExpertLedger,
	readPackedCache,
	readShaderFeatures,
	renderNumber,
	resolveArchitectureScales,
	resolvePassBank,
	resolvePassProgram,
	streamPassWeights,
	wrapWGSLError,
	writeCacheRow,
	writeSharedEmbedding,
	yieldFrame,
	yieldTurn,
} from '../helpers.js'
import { isCacheFormat, isExpertPager } from '../validators.js'

/**
 * Runs a backbone's whole forward pass on a WebGPU device as `@orkestrel/wgsl` statements on one
 * session, with GPU top-k selection, feature-gated `subgroups` and `shader-f16` acceleration, and
 * full feature parity (`save`/`load`/`shift`, `prefill`/`verify`/`restore`, `score`, `prefixes`,
 * `section`, `batch`, and image-embedding `predict`).
 *
 * @remarks
 * Buffer `0` holds only the activation and scratch rows (`computePassStateLayout`); buffers
 * `1..banks.length` hold immutable repacked base weight banks; the rotary table appends at the
 * aligned tail of the last weight bank or spills into buffer `1 + banks.length`; `...caches` hold
 * the planned attention KV and delta cache buffers after the weight banks and any spilled rotary
 * buffer; optional LoRA adapter weights and rank scratch sit after the cache buffers; and
 * optional full-rank `Section` replacement tensors sit after the adapter buffer (or at its slot
 * when no adapter is bound). The session keeps the pipelines, bind groups, uniform slab, and
 * staging buffers across commands, so steady-state decode makes zero per-token `createBuffer`
 * calls. Commands run one at a time in call order, each after the one before it settles. A device
 * that refuses a submitted batch leaves the session failed, and every later command rejects with
 * the `DEVICE` code. `select` runs two-pass GPU argmax (`8` B readback) or top-k (`<= 512` B
 * readback) preserving exact lowest-token-id tie order.
 *
 * The constructor reads `context.memory` once to upload the base weights, and the forward keeps
 * neither the memory nor `context.module` past it. A sequence with image embeddings runs its text
 * rows through the device `embed` stage, with its `token_embd` patch and embedding scale, and copies
 * each image's rows over the stage's output before block 0, unscaled.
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
	readonly #context: Omit<ExecutorContext, 'memory' | 'module'>
	readonly #weights: WeightLayout
	readonly #chunk: number
	readonly #taper: number
	readonly #cap: number | undefined
	readonly #cacheFormat: CacheFormat
	readonly #limits: DeviceLimits
	#features: ShaderFeatures
	#subgroupProbe: Promise<void> | undefined
	readonly #sessionConfig: {
		readonly languages?: readonly string[] | ReadonlySet<string>
		readonly uniform: { readonly size: number }
	}
	static readonly #subgroupCache = new WeakMap<GPUDevice, Promise<boolean>>()
	readonly #reading: DeviceReading | undefined
	readonly #stateLayout: PassStateLayout
	#rotaryTable: Float64Array = new Float64Array(0)
	#rotaryDeviceRows = 0
	readonly #rotaryAxes: readonly number[]
	readonly #stateBuffer: GPUBuffer
	readonly #weightBuffers: readonly GPUBuffer[]
	readonly #cacheBuffers: readonly GPUBuffer[]
	readonly #cachePlan: PassCachePlan
	readonly #singleTableBuffer: GPUBuffer | undefined
	readonly #singleTableWords: Uint32Array<ArrayBuffer>
	readonly #banks: readonly PassBank[]
	readonly #rotary: PassRotary | undefined
	readonly #upload: Promise<void>
	readonly #pager: ExpertPagerInterface | undefined
	#session: WGSLSessionInterface
	readonly #statements = new Map<
		string,
		Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
	>()
	readonly #resolvedStatements = new Map<
		string,
		WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>
	>()
	readonly #batchSlots: Array<{
		readonly binding: string
		readonly pageIds: readonly number[]
		readonly past: number
		readonly lastUsed: number
		readonly dirty: boolean
		readonly delta?: DeltaState
	}> = []
	#batchDeltaSlots = new WeakMap<
		DeltaState,
		{
			readonly binding: string
			readonly slot: number
			readonly past: number
			readonly stamp: Float32Array
		}
	>()
	#tail: Promise<void> = Promise.resolve()
	#scratchBuffer: GPUBuffer | undefined
	#scratchCapacity = 0
	readonly #adapterLimit: number
	readonly #adapterBudget: number
	readonly #adapterPool = new Map<
		Digest,
		{
			readonly buffer: GPUBuffer
			readonly meta:
				| {
						readonly length: number
						readonly scratchWord: number
						readonly remap: ReadonlyMap<number, number>
						readonly groups: ReadonlyMap<
							string,
							{
								readonly stackedDownWord: number
								readonly totalRank: number
								readonly offsets: ReadonlyMap<number, number>
							}
						>
				  }
				| undefined
			readonly members: readonly Digest[]
			readonly bytes: number
			readonly order: number
			readonly epoch: number
			readonly planGeneration: number
			readonly plansScale: number | undefined
			readonly plans: ReadonlyMap<
				number,
				{
					readonly bitsetFused: boolean
					readonly entries: ReadonlyArray<{
						readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly values: Record<string, number>
						readonly groups: readonly [number, number, number]
						readonly patch:
							| { readonly operation: 'none' }
							| { readonly operation: 'past' }
							| { readonly operation: 'attendSlotsPast' }
							| {
									readonly operation: 'ropeCache'
									readonly baseKeyCache: number
									readonly baseValCache: number
									readonly kvSpan: number
							  }
							| { readonly operation: 'copyDst'; readonly baseDst: number; readonly stride: number }
							| { readonly operation: 'convolve'; readonly index: number }
							| {
									readonly operation: 'bitset'
									readonly v0: number
									readonly rows: number
									readonly mainBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
									readonly compactBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
									readonly mainGroups: readonly [number, number, number]
							  }
					}>
					readonly selectByLimit: Map<
						number,
						{
							readonly entries: ReadonlyArray<{
								readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
								readonly values: Record<string, number>
								readonly groups: readonly [number, number, number]
							}>
							readonly destination: number
						}
					>
				}
			>
			readonly decodeUnroll:
				| {
						readonly destination: number
						readonly copySlot: {
							readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
							readonly values: Record<string, number>
							readonly groups: readonly [number, number, number]
						}
						readonly copyMain: {
							readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
							readonly values: Record<string, number>
							readonly groups: readonly [number, number, number]
						}
				  }
				| undefined
		}
	>()
	#adapterOrder = 0
	#planGeneration = 0
	#adapter: AdapterInterface | undefined
	#adapterBuffer: GPUBuffer | undefined
	#adapterDigest: Digest | undefined
	#patch: SectionInterface | undefined
	#sectionBuffer: GPUBuffer | undefined
	#sectionLayout: PassSectionLayout | undefined
	#roundBuffer: GPUBuffer | undefined
	#roundCapacityRows = 0
	#expertBucketBuffer: GPUBuffer | undefined
	#expertBucketCapacity = 0
	#deltaSnapshotBuffer: GPUBuffer | undefined
	#deltaSnapshotBytes = 0
	#vramDelta: DeltaState | undefined
	#maskBuffer: GPUBuffer | undefined
	#maskBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap> | undefined
	#bitsetBuffer: GPUBuffer | undefined
	#bitsetBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap> | undefined
	#unrollBuffer: GPUBuffer | undefined
	#decodeUnroll:
		| {
				readonly destination: number
				readonly copySlot: {
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly values: Record<string, number>
					readonly groups: readonly [number, number, number]
				}
				readonly copyMain: {
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly values: Record<string, number>
					readonly groups: readonly [number, number, number]
				}
		  }
		| undefined
	#rotaryOverrideBuffer: GPUBuffer | undefined
	#rotaryOverrideCapacity = 0
	#multimodalBuffer: GPUBuffer | undefined
	#multimodalCapacity = 0
	#scoreAccumBuffer: GPUBuffer | undefined
	#scoreAccumCapacity = 0
	#scoreTokenBuffer: GPUBuffer | undefined
	#scoreTokenCapacity = 0
	readonly #batchAttnWindows: BatchWindow[] = []
	readonly #batchDeltaWindows: BatchWindow[] = []
	#batchAttnWindowSlots = 0
	#batchDeltaWindowSlots = 0
	#batchAttnLayerBytes = 0
	#batchDeltaLayerBytes = 0
	#batchTableBuffer: GPUBuffer | undefined
	#batchTableCapacity = 0
	#batchSlotCapacity = 0
	#batchSlotFormat: CacheFormat = 'F32'
	#batchReadoutBuffer: GPUBuffer | undefined
	#batchReadoutCapacity = 0
	#batchClock = 0
	#epoch = 0
	readonly #plans = new Map<
		number,
		{
			readonly bitsetFused: boolean
			readonly entries: ReadonlyArray<{
				readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
				readonly values: Record<string, number>
				readonly groups: readonly [number, number, number]
				readonly patch:
					| { readonly operation: 'none' }
					| { readonly operation: 'past' }
					| { readonly operation: 'attendSlotsPast' }
					| {
							readonly operation: 'ropeCache'
							readonly baseKeyCache: number
							readonly baseValCache: number
							readonly kvSpan: number
					  }
					| { readonly operation: 'copyDst'; readonly baseDst: number; readonly stride: number }
					| { readonly operation: 'convolve'; readonly index: number }
					| {
							readonly operation: 'bitset'
							readonly v0: number
							readonly rows: number
							readonly mainBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
							readonly compactBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
							readonly mainGroups: readonly [number, number, number]
					  }
			}>
			readonly selectByLimit: Map<
				number,
				{
					readonly entries: ReadonlyArray<{
						readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly values: Record<string, number>
						readonly groups: readonly [number, number, number]
					}>
					readonly destination: number
				}
			>
		}
	>()
	readonly #tokenWords = new Uint32Array(8)
	#bitsetUpload: Uint32Array<ArrayBuffer> | undefined
	#fusedAdapter:
		| {
				readonly length: number
				readonly scratchWord: number
				readonly remap: ReadonlyMap<number, number>
				readonly groups: ReadonlyMap<
					string,
					{
						readonly stackedDownWord: number
						readonly totalRank: number
						readonly offsets: ReadonlyMap<number, number>
					}
				>
		  }
		| undefined
	#batchTokenIds = new Uint32Array(0)
	#batchRotaryAngles = new Float32Array(0)
	#batchTable = new Uint32Array(0)
	#batchPlan:
		| {
				readonly total: number
				readonly attnWindows: readonly number[]
				readonly attnWindowRows: readonly number[]
				readonly deltaWindows: readonly number[]
				readonly deltaWindowRows: readonly number[]
				readonly readouts: ReadonlyArray<{
					readonly row: number
					readonly selection: number | undefined
					readonly bitsetOffset: number | undefined
					readonly byteOffset: number
					readonly byteLength: number
				}>
				readonly ledger: readonly [byteOffset: number, byteLength: number] | undefined
				readonly buffers: readonly GPUBuffer[]
				readonly ops: ReadonlyArray<
					| {
							readonly op: 'copy'
							readonly src: GPUBuffer
							readonly srcOff: number
							readonly dst: GPUBuffer
							readonly dstOff: number
							readonly bytes: number
					  }
					| {
							readonly op: 'pass'
							readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
							readonly values: Record<string, number>
							readonly groups: readonly [number, number, number]
							readonly patchPast: boolean
					  }
				>
		  }
		| undefined
	#destroyed = false
	#ending: Promise<void> | undefined

	/**
	 * Creates the graphics half of the forward seam over a device, opens its `@orkestrel/wgsl`
	 * session with a uniform slab sized for one decode step, and writes immutable base weights (plus
	 * optional adapter/section).
	 *
	 * @remarks
	 * Default `chunk` scales inversely with `layers * width` (clamped to `[PASS_GEMM_TILE,
	 * FORWARD_CHUNK]`) to keep prefill submits within GPU TDR bounds; default `taper` is
	 * `FORWARD_TAPER`; default `cap` is `PASS_BANK_CAP`. Throws an `InferError` instance with the
	 * `ARGUMENT` code when option validation fails (`chunk`, `taper`, `cap`, `adapter.scale`, or when
	 * an own `pager` property fails `isExpertPager`).
	 *
	 * @param device - The WebGPU device the forward runs on
	 * @param options - Context, base weights, adapter/patch, chunk/taper/cap, ownership, and shader overrides
	 */
	constructor(device: GPUDevice, options: GraphicsForwardOptions) {
		if (isObject(options) && Object.hasOwn(options, 'pager') && !isExpertPager(options.pager)) {
			throw new InferError(
				'A graphics forward pager needs a stage function and, where present, a verify function.',
				{ code: 'ARGUMENT', context: { field: 'pager' } },
			)
		}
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
				adapter: optionalOption(
					(value): value is AdapterInterface =>
						isObject(value) &&
						'digest' in value &&
						'family' in value &&
						'scale' in value &&
						'pairs' in value,
				),
				patch: optionalOption(
					(value): value is SectionInterface =>
						isObject(value) &&
						'digest' in value &&
						'family' in value &&
						'entries' in value &&
						'entry' in value,
				),
				pager: optionalOption(isExpertPager),
				chunk: optionalOption(isNumber),
				taper: defaultOption(isNumber, FORWARD_TAPER),
				cap: optionalOption(isNumber),
				cache: defaultOption(isCacheFormat, 'F32'),
				adapters: defaultOption(isNumber, 1),
				budget: defaultOption(isNumber, ADAPTER_BUDGET),
				features: optionalOption(isRecord),
				languages: optionalOption(
					(value): value is NonNullable<GraphicsForwardOptions['languages']> =>
						isArray(value) || isObject(value),
				),
				progress: optionalOption(
					(value): value is NonNullable<GraphicsForwardOptions['progress']> => isFunction(value),
				),
				owned: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<GraphicsForwardOptions>,
			{
				door: 'GraphicsForward',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'GraphicsForward')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.chunk !== undefined)
						checkCount(candidate.chunk, 'A graphics forward', 'chunk')
					checkCount(candidate.taper, 'A graphics forward', 'taper')
					if (candidate.cap !== undefined) checkCount(candidate.cap, 'A graphics forward', 'cap')
					checkCacheFormat(
						candidate.cache,
						candidate.context.architecture,
						candidate.context.strict,
						'A graphics forward',
					)
					checkCount(candidate.adapters, 'A graphics forward', 'adapters')
					checkCount(candidate.budget, 'A graphics forward', 'budget')
				},
			},
		)
		const {
			context,
			weights,
			adapter,
			patch,
			chunk,
			taper,
			cap,
			cache,
			adapters,
			budget,
			features,
			pager,
			progress,
			owned,
		} = resolved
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
		const adapterLayout =
			adapter === undefined
				? undefined
				: computePassAdapterLayout(adapter, context.limit, limits.alignment)
		const adapterLength = adapterLayout?.length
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
		this.#ownsDevice = owned
		// The forward keeps the context's shape alone: it reads the memory once below to upload the
		// weights, and holds no reference to the memory or its kernel past construction.
		this.#context = {
			strict: context.strict,
			architecture: context.architecture,
			limit: context.limit,
			...(context.offset === undefined ? {} : { offset: context.offset }),
		}
		this.#weights = weights
		const defaultChunk = Math.min(
			FORWARD_CHUNK,
			Math.max(
				PASS_GEMM_TILE,
				Math.floor(
					(FORWARD_CHUNK * 24 * 3584) /
						Math.max(1, context.architecture.layers * context.architecture.width),
				),
			),
		)
		this.#chunk = Math.min(chunk ?? defaultChunk, FORWARD_CHUNK)
		this.#taper = taper
		this.#cap = cap
		this.#cacheFormat = cache
		this.#adapterLimit = adapters
		this.#adapterBudget = budget
		this.#limits = limits
		this.#features = readShaderFeatures(device, context.strict, features)
		this.#reading =
			'adapterInfo' in device
				? Object.freeze(
						buildDeviceReading(
							device.adapterInfo,
							device.limits,
							device.features,
							options.languages ?? [],
						),
					)
				: undefined
		this.#stateLayout = computePassStateLayout(context.architecture, context.limit)
		this.#rotaryAxes = computeRotaryAxes(context.architecture)
		this.#pager = pager
		const input = this.#input(1, 0, 0)
		const plan = planPasses(input)
		// `input` above carries neither adapter nor section, so every buffer past index 0 is a weight
		// bank, an overflow rotary buffer, a cache bank, or the optional single-sequence table.
		const rotarySpill = plan.rotary !== undefined && plan.rotary.buffer > plan.banks.length
		const weightBufferCount = plan.banks.length + (rotarySpill ? 1 : 0)
		this.#banks = plan.banks
		this.#rotary = plan.rotary
		this.#cachePlan = plan.caches
		this.#stateBuffer = createPassBuffer(device, plan.buffers[0] ?? 0)
		this.#weightBuffers = plan.buffers
			.slice(1, 1 + weightBufferCount)
			.map((size) => createPassBuffer(device, size))
		this.#cacheBuffers = plan.caches.buffers.map((size) => createPassBuffer(device, size))
		this.#singleTableBuffer =
			plan.table === undefined
				? undefined
				: createPassBuffer(device, plan.buffers[plan.table] ?? 16)
		this.#singleTableWords =
			plan.table === undefined
				? new Uint32Array(0)
				: new Uint32Array(4 + 2 * Math.min(context.limit, FORWARD_CHUNK))
		const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
		const planned = planPasses(this.#input(1, 0, context.architecture.layers)).passes.length
		const initialUniformBytes = Math.min(
			limits.buffer - (limits.buffer % uniformAlignment),
			alignOffset(
				Math.max(
					1536 * uniformAlignment,
					(context.architecture.layers * 36 + 32) * uniformAlignment,
					(planned * ADVANCE_COUNT + 64) * uniformAlignment,
				),
				4,
			),
		)
		this.#sessionConfig = {
			...(options.languages === undefined ? {} : { languages: options.languages }),
			uniform: { size: initialUniformBytes },
		}
		this.#session = createWGSLSession(device, {
			extensions: { f16: this.#features.f16, subgroups: this.#features.subgroups },
			...this.#sessionConfig,
		})
		const overlays: Array<
			readonly [name: string, buffer: GPUBuffer, size: number, writes: Iterable<PassWrite>]
		> = []
		if (adapter !== undefined && adapterLayout !== undefined) {
			const fused = this.#planFusedAdapter(adapter, adapterLayout)
			const uploadBytes = Math.max(16, fused.length)
			if (fused.length > Math.min(limits.buffer, limits.binding)) {
				throw new InferError(
					`A graphics forward adapter buffer of ${fused.length} bytes passes the device's limits of ${limits.buffer} and ${limits.binding}.`,
					{
						code: 'DEVICE',
						context: {
							bytes: fused.length,
							buffer: limits.buffer,
							binding: limits.binding,
						},
					},
				)
			}
			const adapterBuffer = createPassBuffer(device, uploadBytes)
			overlays.push([
				'adapter',
				adapterBuffer,
				fused.writeBytes,
				this.#streamAdapterWrites(adapter, adapterLayout, fused.downOffsets, fused.upOffsets),
			])
			this.#adapter = adapter
			this.#adapterBuffer = adapterBuffer
			this.#fusedAdapter = fused.meta
			this.#adapterDigest = adapter.digest
			if (this.#adapterLimit > 1 && uploadBytes <= this.#adapterBudget) {
				this.#adapterOrder += 1
				this.#adapterPool.set(adapter.digest, {
					buffer: adapterBuffer,
					meta: fused.meta,
					members: (adapter.members ?? []).map((member) => member.digest),
					bytes: uploadBytes,
					order: this.#adapterOrder,
					epoch: this.#epoch,
					planGeneration: this.#planGeneration,
					plansScale: adapter.scale,
					plans: new Map(),
					decodeUnroll: undefined,
				})
			}
		}
		if (device.lost !== undefined && typeof device.lost.then === 'function') {
			void device.lost.then(
				() => {
					this.#dropAdapterPool()
				},
				() => undefined,
			)
		}
		if (patch !== undefined && sectionLayout !== undefined) {
			const sectionBuffer = createPassBuffer(device, sectionLayout.length)
			const sectionBytes = buildPassSection(patch, limits)
			overlays.push([
				'section',
				sectionBuffer,
				sectionBytes.byteLength,
				[{ offset: 0, bytes: sectionBytes }],
			])
			this.#patch = patch
			this.#sectionBuffer = sectionBuffer
			this.#sectionLayout = sectionLayout
		}
		// Every command waits on this upload, so none reads a buffer the constructor has yet to fill.
		this.#upload = this.#fill(new Uint8Array(context.memory.buffer), input, overlays, progress)
		this.#tail = this.#upload.then(
			() => undefined,
			() => undefined,
		)
		if (weights.embedding.rows > 0) {
			const [embOffset, embBufferIndex] = resolvePassBank(this.#banks, weights.embedding.offset)
			const embBuffer = this.#weightBuffers[embBufferIndex - 1]
			if (embBuffer !== undefined) {
				writeSharedEmbedding(this, {
					embedding: weights.embedding,
					graphics: {
						device,
						buffer: embBuffer,
						offset: embOffset,
						ready: this.#upload,
						check: () => checkDestroyed(this.#destroyed, 'The forward'),
					},
					check: () => checkDestroyed(this.#destroyed, 'The forward'),
				})
			}
		}
	}

	/** Holds the active optional WGSL shader feature flags (`subgroups`, `f16`). */
	get features(): ShaderFeatures {
		return this.#features
	}

	/**
	 * Holds the reading of the device the forward runs on, borrowed or owned, or undefined where the
	 * device reports no `adapterInfo`.
	 */
	get device(): DeviceReading | undefined {
		return this.#reading
	}

	/**
	 * Prepares, in parallel, the `@orkestrel/wgsl` statement of every program a decode step, a tiled
	 * prompt pass, the readout, and the selection run for this architecture, so steady-state decode
	 * creates no pipeline and the first token waits on no shader compilation.
	 */
	async warmup(): Promise<void> {
		return this.#serialize(() => this.#warmup())
	}

	// Prepares every planned program's statement once the commands before it settle.
	async #warmup(): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		await this.#ensureSubgroups()
		checkDestroyed(this.#destroyed, 'The forward')
		const { architecture, limit } = this.#context
		const decodePlan = planPasses(this.#input(1, 0, architecture.layers))
		const gemmCount = Math.min(limit, PASS_GEMM_MIN)
		const gemmPlan =
			gemmCount >= PASS_GEMM_MIN
				? planPasses(this.#input(gemmCount, 0, architecture.layers))
				: undefined
		const tilePlan =
			limit >= PASS_GEMM_TILE
				? planPasses(this.#input(PASS_GEMM_TILE, 0, architecture.layers))
				: undefined
		const state = this.#state()
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const pool = buildPoolPass(this.#limits, state, normOffset, {
			source: this.#stateLayout.residual,
			count: 1,
			width: architecture.dimension,
			epsilon: architecture.epsilon,
			destination: this.#stateLayout.normed,
			buffer: normBuffer,
		})
		const readout = buildMultiplyPasses(this.#limits, state, readoutMatrix, {
			columns: architecture.dimension,
			count: 1,
			source: this.#stateLayout.normed,
			destination: {
				offset: this.#stateLayout.logits,
				stride: architecture.vocabulary,
			},
			buffer: readoutBuffer,
		})
		const selectOne = buildSelectPasses(this.#limits, state, {
			source: this.#stateLayout.logits,
			scratch: 0,
			destination: 512,
			length: architecture.vocabulary,
			limit: 1,
		})
		const selectMany =
			architecture.vocabulary >= 2
				? buildSelectPasses(this.#limits, state, {
						source: this.#stateLayout.logits,
						scratch: 0,
						destination: 512,
						length: architecture.vocabulary,
						limit: Math.min(PASS_SELECT_LIMIT, architecture.vocabulary),
					})
				: []
		const fuseOptions: PassFuseOptions = { limits: this.#limits, strict: this.#context.strict }
		const allPasses = [
			...fusePasses([...decodePlan.passes, ...readout, ...selectOne], fuseOptions),
			...fusePasses(gemmPlan?.passes ?? [], fuseOptions),
			...fusePasses(tilePlan?.passes ?? [], fuseOptions),
			pool,
			...readout,
			...selectOne,
			...selectMany,
		]
		const unique = new Map<string, WGSLProgram>()
		for (const pass of allPasses) {
			const program = this.#selectProgram(pass)
			if (!unique.has(program.name)) unique.set(program.name, program)
		}
		unique.set(FORWARD_PROGRAMS.copy.main.name, FORWARD_PROGRAMS.copy.main)
		unique.set(FORWARD_PROGRAMS.copy.slot.name, FORWARD_PROGRAMS.copy.slot)
		unique.set(FORWARD_PROGRAMS.select.mask.name, FORWARD_PROGRAMS.select.mask)
		if (!this.#context.strict && resolveArchitectureScales(architecture).logit === 1) {
			const aligned = readout.every((pass) =>
				matchesPassAlignment(
					readoutMatrix.format,
					pass.parameters[0] ?? 0,
					pass.parameters[1] ?? 0,
					pass.parameters[3] ?? 0,
				),
			)
			if (aligned) {
				const bitsetFamily = FORWARD_FAMILIES.multiplyBitset[readoutMatrix.format]
				unique.set(bitsetFamily.main.name, bitsetFamily.main)
				unique.set(bitsetFamily.compact.name, bitsetFamily.compact)
			}
		}
		if (this.#attentionCaches().length > 0) {
			unique.set(FORWARD_PROGRAMS.copy.slots.name, FORWARD_PROGRAMS.copy.slots)
			unique.set(FORWARD_PROGRAMS.attend.slots.name, FORWARD_PROGRAMS.attend.slots)
			if (!this.#context.strict) {
				unique.set(FORWARD_PROGRAMS.attend.slotsFast.name, FORWARD_PROGRAMS.attend.slotsFast)
				unique.set(FORWARD_PROGRAMS.attend.slotsDecode.name, FORWARD_PROGRAMS.attend.slotsDecode)
				if (LITTLE_ENDIAN && architecture.head % 2 === 0) {
					unique.set(FORWARD_PROGRAMS.copy.slotsF16.name, FORWARD_PROGRAMS.copy.slotsF16)
					unique.set(
						FORWARD_PROGRAMS.attend.slotsF16Fast.name,
						FORWARD_PROGRAMS.attend.slotsF16Fast,
					)
					unique.set(
						FORWARD_PROGRAMS.attend.slotsF16Decode.name,
						FORWARD_PROGRAMS.attend.slotsF16Decode,
					)
				}
				if (
					LITTLE_ENDIAN &&
					architecture.head % 32 === 0 &&
					(architecture.groups * architecture.head) % 64 === 0
				) {
					unique.set(FORWARD_PROGRAMS.copy.slotsQ8_0.name, FORWARD_PROGRAMS.copy.slotsQ8_0)
					unique.set(
						FORWARD_PROGRAMS.attend.slotsQ8_0Fast.name,
						FORWARD_PROGRAMS.attend.slotsQ8_0Fast,
					)
					unique.set(
						FORWARD_PROGRAMS.attend.slotsQ8_0Decode.name,
						FORWARD_PROGRAMS.attend.slotsQ8_0Decode,
					)
				}
			}
		}
		if (
			architecture.delta !== undefined &&
			this.#weights.blocks.some((block) => block.mixer === 'delta')
		) {
			unique.set(FORWARD_PROGRAMS.convolve.slots.name, FORWARD_PROGRAMS.convolve.slots)
			if (architecture.delta.head === 128) {
				unique.set(FORWARD_PROGRAMS.recur.slots.name, FORWARD_PROGRAMS.recur.slots)
			}
		}
		if (!this.#context.strict && architecture.moe !== undefined) {
			const stacks = this.#weights.blocks.flatMap((block) =>
				block.experts === undefined ? [] : [block.experts],
			)
			const formats = stacks.flatMap((stack) => [
				stack.gate.format,
				stack.up.format,
				stack.down.format,
			])
			const hasQ4 = formats.includes('Q4_K')
			const hasQ6 = formats.includes('Q6_K')
			if (hasQ4 || hasQ6) {
				unique.set(FORWARD_PROGRAMS.expertBucket.main.name, FORWARD_PROGRAMS.expertBucket.main)
			}
			if (stacks.some((stack) => stack.gate.format === 'Q4_K' && stack.up.format === 'Q4_K')) {
				const program = FORWARD_FAMILIES.expertGate.Q4_K.tile32
				unique.set(program.name, program)
			}
			if (hasQ4) {
				const program = FORWARD_FAMILIES.expert.Q4_K.tile32
				unique.set(program.name, program)
			}
			if (hasQ6) {
				const program = FORWARD_FAMILIES.expert.Q6_K.tile32
				unique.set(program.name, program)
			}
		}
		await Promise.all(Array.from(unique.values(), (program) => this.#prepareNamed(program)))
		if (limit >= 2 && architecture.layers > 0 && this.#canDecodeCached()) {
			const cached = await this.#ensurePlan(1, false)
			if (architecture.vocabulary >= 1) {
				const selected = await this.#ensureDecodeSelect(cached, 1)
				await this.#ensureDecodeUnroll(selected.destination)
			}
		}
	}

	/**
	 * Runs a state cold through its first `depth` blocks and pools its final-normalized rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#serialize(() => this.#embed(command))
	}

	// Runs `embed` once the commands before it settle.
	async #embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { tokens, depth, check } = command
		const { dimension, epsilon } = this.#context.architecture
		const { residual, normed } = this.#stateLayout
		if (
			depth > 0 &&
			tokens.length > 0 &&
			tokens.length <= this.#context.limit &&
			this.#weights.blocks.slice(0, depth).some((block) => block.mixer === 'attention')
		) {
			this.#ensureRotaryDevice(tokens.length)
		}
		if (
			tokens.length === 0 ||
			tokens.length > this.#context.limit ||
			tokens.length <= this.#chunk
		) {
			const { passes, spans } = planPasses(this.#input(tokens.length, 0, depth))
			const [normOffset, normBuffer] = this.#resolveOutputNorm()
			const pool = buildPoolPass(this.#limits, this.#state(), normOffset, {
				source: residual,
				count: tokens.length,
				width: dimension,
				epsilon,
				destination: normed,
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			})
			const bytes = await this.#run(
				[{ ids: tokens, past: 0, passes, spans }],
				[pool],
				4 * normed,
				4 * dimension,
				check,
			)
			return new Float32Array(bytes)
		}
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const chunks = computeRowPasses(0, tokens.length, this.#chunk, this.#taper)
		const sum = new Float64Array(dimension)
		for (const [start, end] of chunks) {
			const count = end - start
			const { passes, spans } = planPasses(this.#input(count, start, depth))
			const pool = buildPoolPass(this.#limits, this.#state(), normOffset, {
				source: residual,
				count,
				width: dimension,
				epsilon,
				destination: normed,
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			})
			const bytes = await this.#run(
				[{ ids: tokens.slice(start, end), past: start, passes, spans }],
				[pool],
				4 * normed,
				4 * dimension,
				check,
			)
			const chunkMean = new Float32Array(bytes)
			for (let lane = 0; lane < dimension; lane += 1) {
				sum[lane] = (sum[lane] ?? 0) + count * (chunkMean[lane] ?? 0)
			}
		}
		return Float32Array.from(sum, (value) => value / tokens.length)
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
		return this.#serialize(() => this.#predict(command))
	}

	// Runs `predict` once the commands before it settle.
	async #predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { sequence, past, check } = command
		const { vocabulary } = this.#context.architecture
		const { logits } = this.#stateLayout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		if (this.#canRunCached(sequence, past, totalRows)) {
			const tokens = sequence
				.slice(past, totalRows)
				.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
			const bytes = await this.#runDecodeCached(tokens, past, undefined, check)
			return new Float32Array(bytes)
		}
		const { steps, lastCount } = this.#planSequence(sequence, past, totalRows)
		const readout = this.#buildReadoutPasses(lastCount)
		const bytes = await this.#run(steps, readout, 4 * logits, 4 * vocabulary, check)
		return new Float32Array(bytes)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and selects the top `command.limit`
	 * token ids and logits on the GPU (`8` B readback for greedy, `<= 512` B for `limit <= 64`),
	 * preserving exact lowest-token-id tie order.
	 *
	 * @remarks
	 * With `bias` or `penalty`, one `select.mask` workgroup copies the raw logit of each token
	 * `collectSelectEntries` names and masks it before the cut, the readback grows by 4 B per such
	 * token, and `mergeSelectCandidates` adjusts those logits on the host and merges them into the
	 * cut, so the result equals `Sampler`'s scores bit for bit. Where the activation scratch holds
	 * too few words for the copied logits, or the cut holds too few unmasked tokens to decide, it
	 * reads the whole row and adjusts it with `adjustSelectLogits`. Rejects with the `ARGUMENT` code
	 * where `checkSelectAdjustment` refuses `bias` or `penalty`.
	 *
	 * @param command - The sequence, cached row count, candidate limit, bias, penalties, and stop
	 * check
	 * @returns Top candidate ids and logits in descending-logit, ascending-id order
	 */
	async select(command: SelectCommand): Promise<SelectResult> {
		return this.#serialize(() => this.#select(command))
	}

	// Plans GPU top-k selection passes inside `[base, ceiling)` and returns the destination element offset.
	#planSelectPasses(
		k: number,
		base = 0,
		ceiling = this.#stateLayout.logits,
	): {
		readonly passes: readonly PassDispatch[]
		readonly destination: number
	} {
		const { vocabulary } = this.#context.architecture
		const { logits } = this.#stateLayout
		if (ceiling - base < 4 * k) {
			throw new InferError(
				`Select scratch region [${base}, ${ceiling}) holds fewer than ${4 * k} elements required for limit ${k}.`,
				{ code: 'DEVICE', context: { base, ceiling, limit: k } },
			)
		}
		const scratch = base
		const maxScratch = Math.max(0, ceiling - base - 2 * k)
		const maxBlocksAllowed = Math.max(1, Math.floor(maxScratch / (2 * k)))
		const rawSelect = buildSelectPasses(this.#limits, this.#state(), {
			source: logits,
			scratch,
			destination: scratch + Math.min(maxBlocksAllowed, k === 1 ? 256 : 64) * 2 * k,
			length: vocabulary,
			limit: k,
		})
		const actualBlocks = Math.min(rawSelect[0]?.parameters[6] ?? 1, maxBlocksAllowed)
		const destination = scratch + actualBlocks * 2 * k
		const passes: readonly PassDispatch[] =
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
								logits,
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
								logits,
								scratch,
								destination,
								vocabulary,
								k,
								actualBlocks,
							],
						},
					]
		return { passes, destination }
	}

	// Runs `select` once the commands before it settle.
	async #select(command: SelectCommand): Promise<SelectResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { sequence, past, limit, check } = command
		if (!Number.isInteger(limit) || limit < 1 || limit > PASS_SELECT_LIMIT) {
			throw new InferError(
				`The graphics forward selects from 1 to ${PASS_SELECT_LIMIT} candidates; it received ${renderNumber(limit)}.`,
				{ code: 'ARGUMENT', context: { limit } },
			)
		}
		const { vocabulary } = this.#context.architecture
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		checkSelectAdjustment(command)
		const bitset = command.bitset
		if (bitset !== undefined) this.#checkBitset(bitset, vocabulary)
		const k = Math.min(limit, vocabulary)
		const cached = this.#canRunCached(sequence, past, totalRows)
		const cachedTokens = cached
			? sequence
					.slice(past, totalRows)
					.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
			: undefined
		const bitsetPlan =
			bitset === undefined ? undefined : await this.#prepareBitsetPlan(bitset, vocabulary)
		const entries = collectSelectEntries(command, vocabulary)
		if (entries.length === 0) {
			const bytes =
				cachedTokens !== undefined
					? await this.#runDecodeCached(cachedTokens, past, k, check, undefined, bitsetPlan)
					: bitsetPlan !== undefined
						? await this.#runSelectMasked(
								sequence,
								past,
								totalRows,
								k,
								undefined,
								bitsetPlan,
								check,
							)
						: await this.#runSelectFallback(sequence, past, totalRows, k, check)
			const unpacked = this.#unpackSelect(bytes, k)
			return bitset === undefined ? unpacked : this.#rewriteDisallowed(unpacked, bitset)
		}
		const { logits } = this.#stateLayout
		const { destination } = this.#planSelectPasses(k)
		// The masked tokens' raw logits land after the cut's words, inside the activation scratch.
		const gather = destination + 2 * k
		if (gather + entries.length > logits) {
			const rawRow = await this.#predict({ sequence, past, check })
			const maskedRow = bitset === undefined ? rawRow : this.#maskBitset(rawRow, bitset)
			return this.#cut(adjustSelectLogits(maskedRow, command), k)
		}
		const ids = Uint32Array.from(entries, ([id]) => id)
		const mask = await this.#ensureMask(ids.length)
		const bytes =
			cachedTokens !== undefined
				? await this.#runDecodeCached(
						cachedTokens,
						past,
						k,
						check,
						{ ...mask, ids, gather },
						bitsetPlan,
					)
				: await this.#runSelectMasked(
						sequence,
						past,
						totalRows,
						k,
						{ ...mask, ids, gather },
						bitsetPlan,
						check,
					)
		const unpacked = this.#unpackSelect(bytes, k)
		const candidates = bitset === undefined ? unpacked : this.#rewriteDisallowed(unpacked, bitset)
		const raws = new Float32Array(bytes.slice(8 * k, 8 * k + 4 * ids.length))
		if (bitset !== undefined) {
			for (let index = 0; index < ids.length; index += 1) {
				const id = ids[index] ?? 0
				if ((((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0) {
					raws[index] = Number.NEGATIVE_INFINITY
				}
			}
		}
		const merged = mergeSelectCandidates(candidates, raws, command, vocabulary)
		if (merged !== undefined) return merged
		// The cut holds too few unmasked tokens to decide: read the masked row and restore its raws.
		const row = new Float32Array(await this.#readState([[4 * logits, 4 * vocabulary]]))
		for (let index = 0; index < ids.length; index += 1) {
			row[ids[index] ?? 0] = raws[index] ?? 0
		}
		if (bitset !== undefined) {
			for (let id = 0; id < row.length; id += 1) {
				if ((((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0) {
					row[id] = Number.NEGATIVE_INFINITY
				}
			}
		}
		return this.#cut(adjustSelectLogits(row, command), k)
	}

	// Returns a reusable host upload scratch view of at least `words` 32-bit elements.
	#reserveBitsetUpload(words: number): Uint32Array<ArrayBuffer> {
		const scratch =
			this.#bitsetUpload !== undefined && this.#bitsetUpload.length >= words
				? this.#bitsetUpload
				: (this.#bitsetUpload = new Uint32Array(words))
		return scratch.length === words ? scratch : scratch.subarray(0, words)
	}

	// Computes the worst-case bitset buffer word capacity including +1 pad and compacted live groups.
	#computeBitsetBufferWords(): number {
		const { vocabulary } = this.#context.architecture
		return Math.ceil(vocabulary / 32) + 1 + Math.ceil(vocabulary / 8)
	}

	// Packs the raw bitset words (+1 zero pad) followed by per-bank compacted live group indices.
	#packCompactedBitsets(
		rawBitset: Uint32Array,
		vocabulary: number,
		slices: ReadonlyArray<{ readonly v0: number; readonly rows: number }>,
	): {
		readonly words: Uint32Array<ArrayBuffer>
		readonly plans: ReadonlyArray<{
			readonly compact: boolean
			readonly count: number
			readonly groupsOffset: number
		}>
	} {
		const words = Math.ceil(vocabulary / 32)
		const upload = this.#reserveBitsetUpload(this.#computeBitsetBufferWords())
		upload.set(rawBitset.subarray(0, words))
		upload[words] = 0
		const plans: Array<{
			readonly compact: boolean
			readonly count: number
			readonly groupsOffset: number
		}> = []
		let cursor = words + 1
		for (let index = 0; index < slices.length; index += 1) {
			const slice = slices[index]
			if (slice === undefined) continue
			const totalGroups = Math.ceil(slice.rows / 8)
			let liveCount = 0
			let dense = false
			for (let group = 0; group < totalGroups; group += 1) {
				const start = slice.v0 + group * 8
				const valid = Math.min(8, slice.rows - group * 8)
				const mask = valid === 8 ? 0xff : (1 << valid) - 1
				const word = start >>> 5
				const shift = start & 31
				const lo = (rawBitset[word] ?? 0) >>> shift
				const hi = shift > 24 ? (rawBitset[word + 1] ?? 0) << (32 - shift) : 0
				if (((lo | hi) & mask) !== 0) {
					if (liveCount + 1 >= totalGroups / 2) {
						dense = true
						break
					}
					upload[cursor + liveCount] = group
					liveCount += 1
				}
			}
			if (dense || liveCount === 0) {
				plans.push({ compact: false, count: 1, groupsOffset: 0 })
			} else {
				plans.push({ compact: true, count: liveCount, groupsOffset: cursor })
				cursor += liveCount
			}
		}
		return { words: upload.subarray(0, cursor), plans }
	}

	// Allocates and copies a `+1` zero-padded bitset upload word view so `multiplyBitset` safely reads `wordIdx + 1`.
	async #prepareBitsetPlan(
		bitset: Uint32Array,
		vocabulary: number,
	): Promise<{
		readonly buffer: GPUBuffer
		readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
		readonly words: Uint32Array
		readonly raw: Uint32Array
	}> {
		const words = Math.ceil(vocabulary / 32)
		const bitsetState = await this.#ensureBitset(this.#computeBitsetBufferWords())
		const upload = this.#reserveBitsetUpload(words + 1)
		upload.set(bitset.subarray(0, words))
		upload[words] = 0
		return { ...bitsetState, words: upload, raw: bitset }
	}

	// Validates a candidate-selection bitset covers every word of `vocabulary`.
	#checkBitset(bitset: Uint32Array, vocabulary: number): void {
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

	// Returns a copy of `row` with every disallowed token in `bitset` set to `-Infinity`.
	#maskBitset(row: Float32Array, bitset: Uint32Array): Float32Array<ArrayBuffer> {
		const out = new Float32Array(row)
		for (let id = 0; id < out.length; id += 1) {
			if ((((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0) {
				out[id] = Number.NEGATIVE_INFINITY
			}
		}
		return out
	}

	// Rewrites device `-FLT_MAX` logits of disallowed candidates in `result` to exact `-Infinity`.
	#rewriteDisallowed(result: SelectResult, bitset: Uint32Array): SelectResult {
		for (let index = 0; index < result.ids.length; index += 1) {
			const id = result.ids[index] ?? 0
			if ((((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0) {
				result.logits[index] = Number.NEGATIVE_INFINITY
			}
		}
		return result
	}

	// Ensures the persistent bitset buffer and binds `select.bitset` over state and bitset.
	async #ensureBitset(words: number): Promise<{
		readonly buffer: GPUBuffer
		readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
	}> {
		const statement = await this.#prepareNamed(FORWARD_PROGRAMS.select.bitset)
		const buffer = this.#reserved(
			(await this.#reserveStepBuffers('step', 0, { bitsetWords: words })).bitset,
			'bitset',
		)
		const binding =
			this.#bitsetBinding ??
			statement.bind(
				buildPassBuffers(
					statement.program,
					[this.#state(), { buffer: 1, offset: 0, size: buffer.size }],
					[this.#stateBuffer, buffer],
				),
			)
		this.#bitsetBinding = binding
		return { buffer, binding }
	}

	// Records the `select.bitset` dispatch overwriting disallowed logits at `source` with `-FLT_MAX`.
	#encodeBitset(
		batch: WGSLBatchInterface,
		binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>,
		source: number,
		wordOffset: number,
		vocabulary: number,
	): void {
		batch.encode(
			binding,
			buildPassValues(FORWARD_PROGRAMS.select.bitset.uniform.struct, [
				5,
				source,
				wordOffset,
				0,
				vocabulary,
				0,
				0,
			]),
			computePassGroups(Math.ceil(vocabulary / 64), this.#limits),
		)
	}

	// Cuts a row of logits to its top `k` candidates, highest logit first.
	#cut(row: Float32Array, k: number): SelectResult {
		const order = computeTopK(row, k)
		return {
			ids: Uint32Array.from(order),
			logits: Float32Array.from(order, (id) => row[id] ?? 0),
		}
	}

	// Grows the persistent mask id buffer to hold `count` token ids and binds the `select.mask`
	// program over the state and that buffer, rebinding only after the buffer grows.
	async #ensureMask(count: number): Promise<{
		readonly buffer: GPUBuffer
		readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
	}> {
		const statement = await this.#prepareNamed(FORWARD_PROGRAMS.select.mask)
		const needed = 2 ** Math.ceil(Math.log2(Math.max(256, 4 * count)))
		if (this.#maskBuffer === undefined || this.#maskBuffer.size < needed) {
			const next = await this.#allocateScoped('select', 0, (track) =>
				track(createPassBuffer(this.#device, needed)),
			)
			const previous = this.#maskBuffer
			this.#maskBuffer = next
			this.#maskBinding = undefined
			previous?.destroy()
		}
		const buffer = this.#maskBuffer
		const binding =
			this.#maskBinding ??
			statement.bind(
				buildPassBuffers(
					statement.program,
					[this.#state(), { buffer: 1, offset: 0, size: buffer.size }],
					[this.#stateBuffer, buffer],
				),
			)
		this.#maskBinding = binding
		return { buffer, binding }
	}

	// Records the `select.mask` dispatch: copies each listed token's logit to `gather` and masks it.
	#encodeMask(
		batch: WGSLBatchInterface,
		mask: {
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly ids: Uint32Array
			readonly gather: number
		},
	): void {
		const { logits } = this.#stateLayout
		batch.encode(
			mask.binding,
			buildPassValues(FORWARD_PROGRAMS.select.mask.uniform.struct, [
				4,
				logits,
				0,
				mask.gather,
				mask.ids.length,
				0,
				0,
			]),
			[1, 1, 1],
		)
	}

	// Runs a general sequence's rows and readout, then masks the listed tokens, cuts the top `k`, and
	// reads the cut with the masked tokens' raw logits in one submission.
	async #runSelectMasked(
		sequence: readonly SequenceEntry[],
		past: number,
		totalRows: number,
		k: number,
		mask:
			| {
					readonly buffer: GPUBuffer
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly ids: Uint32Array
					readonly gather: number
			  }
			| undefined,
		bitset:
			| {
					readonly buffer: GPUBuffer
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly words: Uint32Array
					readonly raw: Uint32Array
			  }
			| undefined,
		check: () => void,
	): Promise<ArrayBuffer> {
		const { steps, lastCount } = this.#planSequence(sequence, past, totalRows)
		const { passes, destination } = this.#planSelectPasses(k)
		const statements = await this.#preparePasses(passes)
		const { logits } = this.#stateLayout
		const { vocabulary } = this.#context.architecture
		const baseBuffers = this.#activeBuffers()
		const rawBitsetPasses =
			bitset === undefined
				? undefined
				: this.#buildBitsetReadoutPasses(bitset.buffer, baseBuffers.length)
		const packedBitset =
			bitset !== undefined && rawBitsetPasses !== undefined
				? this.#packCompactedBitsets(
						bitset.raw,
						vocabulary,
						rawBitsetPasses.map((pass) => ({
							v0: pass.parameters[6] ?? 0,
							rows: pass.parameters[2] ?? 0,
						})),
					)
				: undefined
		const bitsetPasses =
			rawBitsetPasses !== undefined && packedBitset !== undefined
				? rawBitsetPasses.map((pass, index): PassDispatch => {
						const plan = packedBitset.plans[index]
						if (plan === undefined || !plan.compact) return pass
						return {
							...pass,
							groups: computePassGroups(plan.count, this.#limits),
							parameters: [
								pass.parameters[0] ?? 0,
								pass.parameters[1] ?? 0,
								pass.parameters[2] ?? 0,
								pass.parameters[3] ?? 0,
								pass.parameters[4] ?? 0,
								pass.parameters[5] ?? 0,
								pass.parameters[6] ?? 0,
								plan.count,
								plan.groupsOffset,
								1,
							],
						}
					})
				: rawBitsetPasses
		const readout =
			bitsetPasses !== undefined
				? [this.#buildOutputNormPass(lastCount)]
				: this.#buildReadoutPasses(lastCount)
		const bitsetStatements =
			bitsetPasses !== undefined ? await this.#preparePasses(bitsetPasses) : undefined
		const bitsetBuffers =
			bitset !== undefined && bitsetPasses !== undefined
				? this.#activeBuffers(undefined, undefined, bitset.buffer)
				: baseBuffers
		const results = await this.#runMulti(
			steps,
			readout,
			[[4 * destination, 4 * (2 * k + (mask?.ids.length ?? 0))]],
			check,
			{
				uploads: (batch) => {
					if (bitset !== undefined) {
						batch.write({ buffer: bitset.buffer }, packedBitset?.words ?? bitset.words)
					}
					if (mask !== undefined) batch.write({ buffer: mask.buffer }, mask.ids)
				},
				encode: (batch) => {
					if (
						bitset !== undefined &&
						bitsetPasses !== undefined &&
						bitsetStatements !== undefined
					) {
						this.#encodePasses(batch, bitsetStatements, bitsetPasses, bitsetBuffers)
					}
					if (bitset !== undefined) {
						this.#encodeBitset(batch, bitset.binding, logits, 0, vocabulary)
					}
					if (mask !== undefined) this.#encodeMask(batch, mask)
					this.#encodePasses(batch, statements, passes, baseBuffers)
				},
			},
		)
		return results[0] ?? new ArrayBuffer(0)
	}

	/**
	 * Decodes `command.count` consecutive greedy tokens from `past` onward on the GPU in one
	 * submission and one `8 * count` byte readback (`1 <= count <= PASS_ADVANCE_LIMIT`), retaining
	 * pre-batch delta state and projected inputs for `restore` on hybrid models.
	 *
	 * @remarks
	 * With compact `'F16'` or `'Q8_0'` single-sequence attention caches, falls back to the sequential
	 * `select` loop instead of unrolling in one submission.
	 *
	 * @param command - The sequence, cached row count, token count, and stop check
	 * @returns Decoded greedy token ids and their winning logits, in generation order, plus pre-batch
	 * delta state on hybrid bases
	 */
	async advance(command: AdvanceCommand): Promise<AdvanceResult> {
		return this.#serialize(() => this.#advance(command))
	}

	// Unpacks a GPU two-pass `select` `[id, logit]` word pair buffer into a `SelectResult`.
	#unpackSelect(bytes: ArrayBuffer, k: number, byteOffset = 0): SelectResult {
		const view = new DataView(bytes, byteOffset)
		const ids = new Uint32Array(k)
		const pickedLogits = new Float32Array(k)
		for (let i = 0; i < k; i += 1) {
			ids[i] = view.getUint32(i * 8, true)
			pickedLogits[i] = view.getFloat32(i * 8 + 4, true)
		}
		return { ids, logits: pickedLogits }
	}

	// Records `unrollBuffer` (+ optional coalesced expert ledger) readback on one `advance` batch.
	#readUnrollResult(
		batch: WGSLBatchInterface,
		unrollBuf: GPUBuffer,
		unrollBytes: number,
		ledgerWindow: readonly [byteOffset: number, byteLength: number] | undefined,
		ledgerBytes: number,
	): Promise<readonly [unroll: ArrayBuffer, ledger: ArrayBuffer | undefined]> {
		const read = batch
			.read([
				{ buffer: unrollBuf, offset: 0, size: unrollBytes },
				...(ledgerWindow === undefined
					? []
					: [{ buffer: this.#stateBuffer, offset: ledgerWindow[0], size: ledgerBytes }]),
			])
			.then(([unroll, ledger]) => [unroll ?? new ArrayBuffer(0), ledger] as const)
		// A caller whose submission fails throws before it awaits the read.
		read.catch(() => undefined)
		return read
	}

	// Runs `advance` once the commands before it settle.
	async #advance(command: AdvanceCommand): Promise<AdvanceResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { sequence, past, count, check } = command
		if (!Number.isInteger(count) || count < 1 || count > PASS_ADVANCE_LIMIT) {
			throw new InferError(
				`The graphics forward advances from 1 to ${PASS_ADVANCE_LIMIT} tokens; it received ${renderNumber(count)}.`,
				{ code: 'ARGUMENT', context: { count } },
			)
		}
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
				`The graphics forward runs at least one row after the ${past} its caches hold; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		if (totalRows + count - 1 > this.#context.limit) {
			throw new InferError(
				`The graphics forward cannot advance ${count} tokens past row ${totalRows} beyond the limit of ${this.#context.limit}.`,
				{ code: 'ARGUMENT', context: { count, totalRows, limit: this.#context.limit } },
			)
		}
		const lastToken = sequence[past]
		if (
			count >= 2 &&
			past >= 1 &&
			totalRows === past + 1 &&
			typeof lastToken === 'number' &&
			!sequence.some((entry) => typeof entry !== 'number') &&
			this.#pager === undefined &&
			this.#canDecodeCached()
		) {
			const cache = await this.#ensurePlan(1, false)
			const selectEntry = await this.#ensureDecodeSelect(cache, 1)
			const unroll = await this.#ensureDecodeUnroll(selectEntry.destination)
			this.#ensureRotaryDevice(past + count)
			const { delta } = this.#context.architecture
			const { normed, projected } = this.#stateLayout
			const deltaBlocks = this.#deltaCaches()
			const hasDelta = delta !== undefined && deltaBlocks.length > 0
			const winBytes = delta === undefined ? 0 : 4 * (CONVOLUTION_TAPS - 1) * computeChannels(delta)
			const matBytes = delta === undefined ? 0 : 4 * delta.values * delta.head * delta.head
			const deltaSnapshotBytes = deltaBlocks.length * (winBytes + matBytes)
			const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
			const { snapshot: snapshotBuf, round: roundBuf } = await this.#reserveStepBuffers(
				'advance',
				0,
				{
					deltaSnapshotBytes: hasDelta && deltaSnapshotBytes > 0 ? deltaSnapshotBytes : undefined,
					roundRows: hasDelta ? count : undefined,
				},
			)
			const state = this.#stateBuffer
			const unrollBuf = await this.#ensureUnrollBuffer()
			check()
			checkDestroyed(this.#destroyed, 'The forward')
			const ledger = this.#ledgerReadback()
			const unrollBytes = 8 * count
			const ledgerBytes = ledger[0]?.[1] ?? 0
			const [unrollRaw, ledgerRaw] = await this.#finishBatches(async (executions) => {
				this.#tokenWords[0] = lastToken
				const batch = this.#session.batch()
				try {
					batch.write({ buffer: state, offset: 4 * normed }, this.#tokenWords.subarray(0, 1))
					if (this.#singleTableBuffer !== undefined) {
						this.#writeSingleTable(batch, past, 1)
						batch.write(
							{ buffer: unrollBuf, offset: 8 * PASS_ADVANCE_LIMIT },
							Uint32Array.from({ length: count }, (_, step) => past + step),
						)
					}
					this.#clearLedger(batch)
					if (snapshotBuf !== undefined) {
						let snapCursor = 0
						for (let bIdx = 0; bIdx < deltaBlocks.length; bIdx += 1) {
							const block = deltaBlocks[bIdx]
							if (block === undefined) continue
							if (winBytes > 0) {
								batch.copy(
									{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.window },
									{ buffer: snapshotBuf, offset: snapCursor },
									winBytes,
								)
								snapCursor += winBytes
							}
							if (matBytes > 0) {
								batch.copy(
									{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.matrix },
									{ buffer: snapshotBuf, offset: snapCursor },
									matBytes,
								)
								snapCursor += matBytes
							}
						}
					}
					for (let s = 0; s < count; s += 1) {
						const pos = past + s
						if (this.#singleTableBuffer !== undefined && s > 0) {
							batch.copy(
								{ buffer: unrollBuf, offset: 8 * PASS_ADVANCE_LIMIT + 4 * s },
								{ buffer: this.#singleTableBuffer, offset: 20 },
								4,
							)
						}
						for (const entry of cache.entries) {
							if (entry.patch.operation === 'past') {
								entry.values.past = pos
							} else if (entry.patch.operation === 'attendSlotsPast') {
								entry.values.past = pos + 1
							} else if (entry.patch.operation === 'ropeCache') {
								entry.values.past = pos
								entry.values.keyCache = entry.patch.baseKeyCache + pos * entry.patch.kvSpan
								entry.values.valCache = entry.patch.baseValCache + pos * entry.patch.kvSpan
							} else if (entry.patch.operation === 'copyDst') {
								entry.values.destination = entry.patch.baseDst + pos * entry.patch.stride
							} else if (
								entry.patch.operation === 'convolve' &&
								roundBuf !== undefined &&
								deltaStride > 0
							) {
								batch.copy(
									{ buffer: state, offset: 4 * projected },
									{
										buffer: roundBuf,
										offset: 4 * (entry.patch.index * this.#roundCapacityRows + s) * deltaStride,
									},
									4 * deltaStride,
								)
							}
							batch.encode(entry.binding, entry.values, entry.groups)
						}
						for (const sEntry of selectEntry.entries) {
							batch.encode(sEntry.binding, sEntry.values, sEntry.groups)
						}
						batch.encode(
							unroll.copySlot.binding,
							{ ...unroll.copySlot.values, destination: s * 2 },
							unroll.copySlot.groups,
						)
						if (s + 1 < count) {
							batch.encode(unroll.copyMain.binding, unroll.copyMain.values, unroll.copyMain.groups)
						}
					}
					const read = this.#readUnrollResult(batch, unrollBuf, unrollBytes, ledger[0], ledgerBytes)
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
			if (ledgerRaw !== undefined) {
				this.#settleLedger(new Uint32Array(ledgerRaw))
			}
			check()
			const savedDelta: DeltaState | undefined =
				hasDelta && snapshotBuf !== undefined
					? Object.freeze({
							past,
							windows: Object.freeze([]),
							matrices: Object.freeze([]),
						})
					: undefined
			if (savedDelta !== undefined) {
				this.#vramDelta = savedDelta
			}
			const unpacked = this.#unpackSelect(unrollRaw, count)
			return savedDelta === undefined ? unpacked : { ...unpacked, state: savedDelta }
		}
		const rolling = Array.from(sequence)
		const ids = new Uint32Array(count)
		const logits = new Float32Array(count)
		for (let s = 0; s < count; s += 1) {
			const stepPast = s === 0 ? past : totalRows + s - 1
			const picked = await this.#select({ sequence: rolling, past: stepPast, limit: 1, check })
			const id = picked.ids[0] ?? 0
			ids[s] = id
			logits[s] = picked.logits[0] ?? 0
			rolling.push(id)
		}
		return { ids, logits }
	}

	/**
	 * Runs a sequence's rows from `past` onward through every block, returning each row's
	 * final-normalized state and the last row's logits for speculative drafting.
	 *
	 * @param command - The sequence, cached rows, and stop check
	 * @returns Each row's final state and the last row's logits
	 */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		return this.#serialize(() => this.#prefill(command))
	}

	// Runs `prefill` once the commands before it settle with 2-in-flight double-buffered readback.
	async #prefill(command: PredictCommand): Promise<PrefillResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { sequence, past, check } = command
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { residual, normed, logits } = this.#stateLayout
		const totalRows = countSequenceRows(sequence)
		if (totalRows <= past) {
			throw new InferError(
				`The graphics forward prefills at least one row after ${past}; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { past, rows: totalRows } },
			)
		}
		const { steps } = this.#planSequence(sequence, past, totalRows)
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const lastIdx = steps.length - 1
		const ledger = this.#ledgerReadback()
		const prepared = await Promise.all(
			steps.map(async (step, idx) => {
				const count = step.ids?.length ?? 0
				const normPass = buildNormalizePass(this.#limits, this.#state(), normOffset, {
					width: dimension,
					epsilon,
					count,
					heads: 1,
					source: { offset: residual, stride: dimension, pitch: dimension },
					destination: { offset: normed, stride: dimension, pitch: dimension },
					...(normBuffer === 1 ? {} : { buffer: normBuffer }),
				})
				const isLast = idx === lastIdx
				const readout = isLast
					? [
							normPass,
							...buildMultiplyPasses(this.#limits, this.#state(), readoutMatrix, {
								columns: dimension,
								count: 1,
								source: normed + (count - 1) * dimension,
								destination: { offset: logits, stride: vocabulary },
								...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
							}),
							...this.#logitPasses(this.#state(), logits, 1, vocabulary),
						]
					: [normPass]
				const rawPasses = [...step.passes, ...readout]
				const rawCounts = rawPasses.length === 0 ? [] : this.#submissions(step, Math.max(1, count))
				const adjustedCounts =
					rawCounts.length > 0
						? rawCounts.with(-1, (rawCounts.at(-1) ?? 0) + readout.length)
						: rawCounts
				const fused = this.#fuseSubmissionGroups(
					rawPasses,
					adjustedCounts,
					count,
					this.#activeBuffers().length + (step.rotarySlice === undefined ? 0 : 1),
				)
				const statements = await Promise.all(fused.passes.map((pass) => this.#preparePass(pass)))
				const readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]> = isLast
					? [
							[4 * normed, 4 * count * dimension],
							[4 * logits, 4 * vocabulary],
						]
					: [[4 * normed, 4 * count * dimension]]
				const windows = [...readbacks, ...ledger]
				return {
					run: {
						...step,
						passes: fused.passes,
						statements,
						counts: fused.counts,
						bucketBytes: fused.bucketBytes,
					},
					count,
					isLast,
					windows,
				}
			}),
		)
		const maxRotary = Math.max(0, ...prepared.map((item) => item.run.rotarySlice?.byteLength ?? 0))
		const needRound = prepared.some((item) => item.run.keepDeltaRound === true)
		const maxRoundRows = Math.max(
			0,
			...prepared.map((item) => (item.run.keepDeltaRound === true ? item.count : 0)),
		)
		const maxBucketBytes = Math.max(0, ...prepared.map((item) => item.run.bucketBytes))
		const maxImageBytes = Math.max(
			0,
			...prepared.map((item) => (item.run.images === undefined ? 0 : 4 * item.count * dimension)),
		)
		if (maxRotary > 0 || needRound || maxBucketBytes > 0 || maxImageBytes > 0) {
			await this.#reserveStepBuffers('prefill', 0, {
				rotaryBytes: maxRotary > 0 ? maxRotary : undefined,
				roundRows: needRound ? maxRoundRows : undefined,
				bucketBytes: maxBucketBytes > 0 ? maxBucketBytes : undefined,
				multimodalBytes: maxImageBytes > 0 ? maxImageBytes : undefined,
			})
		}
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		const states: Float32Array[] = []
		const logitsHolder: Array<Float32Array<ArrayBuffer>> = []
		await this.#finishBatches(async (executions) => {
			const inflight: Array<{
				readonly count: number
				readonly isLast: boolean
				readonly windows: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>
				readonly settled: ReadonlyArray<Promise<void>>
				readonly read: Promise<ArrayBuffer>
			}> = []
			for (const item of prepared) {
				const { settled, read } = await this.#launchRuns(
					[item.run],
					item.windows,
					check,
					executions,
					'prefill',
				)
				const prev = inflight[0]
				inflight[0] = {
					count: item.count,
					isLast: item.isLast,
					windows: item.windows,
					settled,
					read: read ?? Promise.resolve(new ArrayBuffer(0)),
				}
				if (prev !== undefined) {
					await Promise.all(prev.settled)
					const packed = await prev.read
					const slices = this.#unpackPrefillSlices(
						packed,
						prev.windows,
						prev.count,
						dimension,
						ledger.length,
						states,
					)
					if (prev.isLast) {
						logitsHolder[0] = new Float32Array(slices[1] ?? new ArrayBuffer(0))
					}
					check()
				}
			}
			const tail = inflight[0]
			if (tail !== undefined) {
				await Promise.all(tail.settled)
				const packed = await tail.read
				const slices = this.#unpackPrefillSlices(
					packed,
					tail.windows,
					tail.count,
					dimension,
					ledger.length,
					states,
				)
				if (tail.isLast) {
					logitsHolder[0] = new Float32Array(slices[1] ?? new ArrayBuffer(0))
				}
				check()
			}
		})
		return { states, logits: logitsHolder[0] ?? new Float32Array(vocabulary) }
	}

	/**
	 * Runs a speculative verification round over a sequence's last `count` rows on WebGPU, keeping
	 * delta projections for `restore` and returning each checked row's final state and logits.
	 *
	 * @param command - The sequence, cached rows, checked row count, and stop check
	 * @returns Each checked row's final state and logits, plus the delta state before them on hybrid models
	 */
	async verify(command: RoundCommand): Promise<RoundResult> {
		return this.#serialize(() => this.#verify(command))
	}

	// Runs `verify` once the commands before it settle, with VRAM delta snapshotting.
	async #verify(command: RoundCommand): Promise<RoundResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, count, selection, check } = command
		if (
			selection !== undefined &&
			(!Number.isInteger(selection) || selection < 1 || selection > PASS_SELECT_LIMIT)
		) {
			throw new InferError(
				`The graphics forward verifies with 1 to ${PASS_SELECT_LIMIT} selected candidates; it received ${renderNumber(selection)}.`,
				{ code: 'ARGUMENT', context: { selection } },
			)
		}
		const maxRoundRows = Math.min(this.#context.limit, ROUND_ROWS)
		if (!Number.isInteger(count) || count < 1 || count > maxRoundRows) {
			throw new InferError(
				`The graphics forward verifies 1 to ${maxRoundRows} rows; it received ${renderNumber(count)}.`,
				{ code: 'ARGUMENT', context: { count, limit: maxRoundRows } },
			)
		}
		this.#vramDelta = undefined
		const { dimension, vocabulary, epsilon, delta } = this.#context.architecture
		const { residual, normed, gated, logits, projected } = this.#stateLayout
		const totalRows = countSequenceRows(sequence)
		if (count > totalRows) {
			throw new InferError(
				`The graphics forward verifies ${count} rows; the sequence holds ${totalRows}.`,
				{ code: 'ARGUMENT', context: { count, rows: totalRows } },
			)
		}
		const mark = totalRows - count
		if (past < mark) {
			const prefix = this.#planSequence(sequence, past, mark)
			await this.#run(prefix.steps, [], 0, 4, check)
		}
		const roundStep = this.#planSequence(sequence, mark, totalRows, true).steps[0]
		if (roundStep === undefined) {
			throw new InferError('A verify round requires at least one checked row.', {
				code: 'ARGUMENT',
				context: { count },
			})
		}
		const deltaBlocks = this.#deltaCaches()
		const hasDelta = delta !== undefined && deltaBlocks.length > 0
		const winElems = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const winBytes = 4 * winElems
		const matBytes = 4 * matElems
		const deltaSnapshotBytes = deltaBlocks.length * (winBytes + matBytes)
		const savedDelta: DeltaState | undefined =
			hasDelta && mark > 0
				? Object.freeze({
						past: mark,
						windows: Object.freeze([]),
						matrices: Object.freeze([]),
					})
				: undefined
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		const normAll = buildNormalizePass(this.#limits, this.#state(), normOffset, {
			width: dimension,
			epsilon,
			count,
			heads: 1,
			source: { offset: residual, stride: dimension, pitch: dimension },
			destination: { offset: normed, stride: dimension, pitch: dimension },
			...(normBuffer === 1 ? {} : { buffer: normBuffer }),
		})
		const rawRoundPasses = [...roundStep.passes, normAll]
		const rawCounts = rawRoundPasses.length === 0 ? [] : this.#submissions(roundStep, count)
		const adjustedCounts =
			rawCounts.length > 0 ? rawCounts.with(-1, (rawCounts.at(-1) ?? 0) + 1) : rawCounts
		const roundFused = this.#fuseSubmissionGroups(rawRoundPasses, adjustedCounts)
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const selLimit = selection === undefined ? undefined : Math.min(selection, vocabulary)
		const selectPlan =
			selLimit !== undefined && logits - gated >= 4 * selLimit
				? this.#planSelectPasses(selLimit, gated, logits)
				: undefined
		const fuseOptions: PassFuseOptions = { limits: this.#limits, strict: this.#context.strict }
		const readoutPassLists = Array.from({ length: count }, (_, row) => {
			const multPasses = buildMultiplyPasses(this.#limits, this.#state(), readoutMatrix, {
				columns: dimension,
				count: 1,
				source: normed + row * dimension,
				destination: { offset: logits, stride: vocabulary },
				...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
			})
			return fusePasses(
				[
					...multPasses,
					...this.#logitPasses(this.#state(), logits, 1, vocabulary),
					...(selectPlan === undefined ? [] : selectPlan.passes),
				],
				fuseOptions,
			)
		})
		const [roundStatements, ...readoutStatementLists] = await Promise.all([
			this.#preparePasses(roundFused.passes),
			...readoutPassLists.map((passes) => this.#preparePasses(passes)),
		])
		const statesBytes = 4 * count * dimension
		const perRowBytes =
			selectPlan === undefined || selLimit === undefined ? 4 * vocabulary : 8 * selLimit
		const ledger = this.#ledgerReadback()
		const ledgerBytes = ledger[0]?.[1] ?? 0
		const totalReadBytes = Math.max(4, statesBytes + count * perRowBytes + ledgerBytes)
		const reserved = await this.#reserveStepBuffers('verify', roundFused.passes.length, {
			scratchBytes: totalReadBytes,
			rotaryBytes: roundStep.rotarySlice?.byteLength,
			roundRows: count,
			multimodalBytes: roundStep.images === undefined ? undefined : 4 * count * dimension,
			deltaSnapshotBytes:
				hasDelta && mark > 0 && deltaSnapshotBytes > 0 ? deltaSnapshotBytes : undefined,
		})
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		const staging = this.#reserved(reserved.scratch, 'scratch')
		const { rotary: rotaryOverride, round: roundBuf, multimodal, snapshot: snapshotBuf } = reserved
		const packed = await this.#finishBatches(async (executions) => {
			const state = this.#stateBuffer
			const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
			const buffers = this.#activeBuffers(rotaryOverride)
			const groups = roundFused.counts.length > 0 ? roundFused.counts : [0]
			const groupPlans = groups.reduce<{
				readonly start: number
				readonly deltaRound: number
				readonly items: ReadonlyArray<{
					readonly group: number
					readonly start: number
					readonly end: number
					readonly deltaRoundBase: number
				}>
			}>(
				(acc, size, group) => {
					const end = acc.start + size
					const convolves =
						roundBuf !== undefined && count > 0
							? roundFused.passes
									.slice(acc.start, end)
									.filter((pass) => pass.program === 'convolve').length
							: 0
					return {
						start: end,
						deltaRound: acc.deltaRound + convolves,
						items: [...acc.items, { group, start: acc.start, end, deltaRoundBase: acc.deltaRound }],
					}
				},
				{ start: 0, deltaRound: 0, items: [] },
			).items
			const reads: Array<Promise<ArrayBuffer>> = []
			for (const item of groupPlans) {
				await executions.at(-FORWARD_FLIGHT)
				this.#launch(check, executions, (batch) => {
					if (item.group === 0) {
						if (rotaryOverride !== undefined && roundStep.rotarySlice !== undefined) {
							batch.write({ buffer: rotaryOverride }, roundStep.rotarySlice)
						}
						if (roundStep.ids !== undefined && roundStep.ids.length > 0) {
							batch.write({ buffer: state, offset: 4 * normed }, Uint32Array.from(roundStep.ids))
						}
						if (this.#singleTableBuffer !== undefined) {
							this.#writeSingleTable(batch, mark, count)
						}
						if (multimodal !== undefined && roundStep.images !== undefined) {
							this.#writeImages(batch, multimodal, roundStep.images)
						}
						this.#clearLedger(batch)
						if (snapshotBuf !== undefined) {
							let snapCursor = 0
							for (let bIdx = 0; bIdx < deltaBlocks.length; bIdx += 1) {
								const block = deltaBlocks[bIdx]
								if (block === undefined) continue
								if (winBytes > 0) {
									batch.copy(
										{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.window },
										{ buffer: snapshotBuf, offset: snapCursor },
										winBytes,
									)
									snapCursor += winBytes
								}
								if (matBytes > 0) {
									batch.copy(
										{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.matrix },
										{ buffer: snapshotBuf, offset: snapCursor },
										matBytes,
									)
									snapCursor += matBytes
								}
							}
						}
					}
					const convolveSlots =
						roundBuf !== undefined && count > 0
							? roundFused.passes
									.slice(item.start, item.end)
									.flatMap((pass, offset) =>
										pass.program === 'convolve' ? [item.start + offset] : [],
									)
							: []
					const segmentStarts = [item.start, ...convolveSlots]
					const segmentEnds = [...convolveSlots, item.end]
					for (const [seg, segStart] of segmentStarts.entries()) {
						const segEnd = segmentEnds[seg] ?? item.end
						this.#encodePasses(
							batch,
							roundStatements.slice(segStart, segEnd),
							roundFused.passes.slice(segStart, segEnd),
							buffers,
						)
						if (seg < convolveSlots.length && roundBuf !== undefined) {
							batch.copy(
								{ buffer: state, offset: 4 * projected },
								{
									buffer: roundBuf,
									offset: 4 * (item.deltaRoundBase + seg) * this.#roundCapacityRows * deltaStride,
								},
								4 * count * deltaStride,
							)
						}
					}
					if (item.group === 0 && multimodal !== undefined && roundStep.images !== undefined) {
						this.#copyImages(batch, multimodal, roundStep.images)
					}
					if (item.group < groupPlans.length - 1) return
					if (statesBytes >= 4) {
						batch.copy(
							{ buffer: state, offset: 4 * normed },
							{ buffer: staging, offset: 0 },
							statesBytes,
						)
					}
					const readSrcByteOff = selectPlan === undefined ? 4 * logits : 4 * selectPlan.destination
					for (let r = 0; r < count; r += 1) {
						this.#encodePasses(
							batch,
							readoutStatementLists[r] ?? [],
							readoutPassLists[r] ?? [],
							buffers,
						)
						if (perRowBytes >= 4) {
							batch.copy(
								{ buffer: state, offset: readSrcByteOff },
								{ buffer: staging, offset: statesBytes + r * perRowBytes },
								perRowBytes,
							)
						}
					}
					if (ledger[0] !== undefined && ledgerBytes >= 4) {
						batch.copy(
							{ buffer: state, offset: ledger[0][0] },
							{ buffer: staging, offset: statesBytes + count * perRowBytes },
							ledgerBytes,
						)
					}
					reads.push(batch.read(staging, 0, totalReadBytes))
				})
			}
			await Promise.all(executions)
			const [read] = await Promise.all(reads)
			return read ?? new ArrayBuffer(0)
		})
		if (ledgerBytes > 0) {
			this.#settleLedger(
				new Uint32Array(
					packed.slice(
						statesBytes + count * perRowBytes,
						statesBytes + count * perRowBytes + ledgerBytes,
					),
				),
			)
		}
		check()
		if (savedDelta !== undefined && snapshotBuf !== undefined) {
			this.#vramDelta = savedDelta
		}
		const statesFlat = new Float32Array(packed, 0, count * dimension)
		const states = Array.from({ length: count }, (_, row) =>
			statesFlat.slice(row * dimension, (row + 1) * dimension),
		)
		if (selLimit !== undefined) {
			const selections = Array.from({ length: count }, (_, row) => {
				if (selectPlan !== undefined) {
					return this.#unpackSelect(packed, selLimit, statesBytes + row * perRowBytes)
				}
				const rowLogits = new Float32Array(packed, statesBytes + row * perRowBytes, vocabulary)
				const ids = Uint32Array.from(computeTopK(rowLogits, selLimit))
				const pickedLogits = Float32Array.from(ids, (id) => rowLogits[id] ?? Number.NaN)
				return { ids, logits: pickedLogits }
			})
			const outLogits = Array.from({ length: count }, () => new Float32Array(0))
			return {
				states,
				logits: outLogits,
				selections,
				...(savedDelta === undefined ? {} : { state: savedDelta }),
			}
		}
		const outLogits = Array.from(
			{ length: count },
			(_, row) =>
				new Float32Array(
					packed.slice(statesBytes + row * perRowBytes, statesBytes + (row + 1) * perRowBytes),
				),
		)
		return {
			states,
			logits: outLogits,
			...(savedDelta === undefined ? {} : { state: savedDelta }),
		}
	}

	/**
	 * Writes a verification round's delta state back to the device delta cache buffers and replays the
	 * first `count` kept round rows through every delta block on the GPU in one batch.
	 *
	 * @param command - The saved delta state and kept row count
	 */
	async restore(command: RestoreCommand): Promise<void> {
		return this.#serialize(() => this.#restore(command))
	}

	// Runs `restore` once the commands before it settle: copies the VRAM delta snapshot back (or
	// falls back to host upload) and replays kept round rows across all delta blocks in ONE batch.
	async #restore(command: RestoreCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { state, count } = command
		const { delta, epsilon } = this.#context.architecture
		const deltaBlocks = this.#deltaCaches()
		const snapshotBuf = this.#deltaSnapshotBuffer
		const isVramMarker = state.windows.length === 0 && state.matrices.length === 0
		const useVram =
			delta !== undefined &&
			deltaBlocks.length > 0 &&
			snapshotBuf !== undefined &&
			this.#vramDelta !== undefined &&
			(state === this.#vramDelta || (state.past === this.#vramDelta.past && isVramMarker))
		if (!useVram && delta !== undefined && deltaBlocks.length > 0 && isVramMarker) {
			throw new InferError(
				'The graphics forward holds no matching VRAM delta snapshot for this restore; run a fresh verify or advance round first.',
				{
					code: 'ARGUMENT',
					context: {
						past: state.past,
						...(this.#vramDelta === undefined ? {} : { snapshotPast: this.#vramDelta.past }),
					},
				},
			)
		}
		if (!useVram) await this.#writeCaches(this.#deltaWrites(state))
		const hasReplay = count > 0 && delta !== undefined && this.#roundBuffer !== undefined
		if (!hasReplay && !useVram) return
		const deltaLayers = hasReplay
			? this.#weights.blocks.flatMap((block, layer) => (block.mixer === 'delta' ? [layer] : []))
			: []
		const stride = delta === undefined ? 0 : computeDeltaProjection(delta)
		const channels = delta === undefined ? 0 : computeChannels(delta)
		const inner = delta === undefined ? 0 : delta.values * delta.head
		const projected = this.#stateLayout.projected
		const gatedRows = this.#stateLayout.gated
		const betas = projected + channels + inner
		const stateBind = this.#state()
		const sectionBuffer = this.#sectionBufferIndex()
		const layerPassLists: Array<{
			readonly dIdx: number
			readonly passes: readonly PassDispatch[]
		}> = []
		if (hasReplay && delta !== undefined) {
			const { keys, values, head } = delta
			for (let dIdx = 0; dIdx < deltaLayers.length; dIdx += 1) {
				const layer = deltaLayers[dIdx]
				if (layer === undefined) continue
				const block = this.#weights.blocks[layer]
				const cache = this.#cachePlan.blocks[layer]
				if (block?.mixer !== 'delta' || cache?.mixer !== 'delta') continue
				const tapsPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_conv1d`)
				const biasPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_dt`)
				const decayPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_a`)
				const [tapsOff, tapsBuf] =
					tapsPatch === undefined
						? resolvePassBank(this.#banks, block.taps)
						: [tapsPatch.offset, sectionBuffer]
				const [biasOff, biasBuf] =
					biasPatch === undefined
						? resolvePassBank(this.#banks, block.bias)
						: [biasPatch.offset, sectionBuffer]
				const [decayOff, decayBuf] =
					decayPatch === undefined
						? resolvePassBank(this.#banks, block.decay)
						: [decayPatch.offset, sectionBuffer]
				layerPassLists.push({
					dIdx,
					passes: [
						buildConvolvePass(this.#limits, stateBind, tapsOff, {
							rows: projected,
							stride,
							window: cache.window,
							count,
							channels,
							cold: false,
							buffer: tapsBuf,
							cache: this.#cacheBinding(cache),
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
								bias: biasOff,
								factor: decayOff,
								biasBuffer: biasBuf,
								factorBuffer: decayBuf,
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
							cache: this.#cacheBinding(cache),
						}),
					],
				})
			}
		}
		const statementLists = await Promise.all(
			layerPassLists.map((item) => this.#preparePasses(item.passes)),
		)
		checkDestroyed(this.#destroyed, 'The forward')
		const winBytes = delta === undefined ? 0 : 4 * (CONVOLUTION_TAPS - 1) * channels
		const matBytes = delta === undefined ? 0 : 4 * delta.values * delta.head * delta.head
		const buffers = this.#activeBuffers()
		const roundBuf = this.#roundBuffer
		const batch = this.#session.batch()
		try {
			if (useVram && snapshotBuf !== undefined) {
				let snapCursor = 0
				for (let bIdx = 0; bIdx < deltaBlocks.length; bIdx += 1) {
					const block = deltaBlocks[bIdx]
					if (block === undefined) continue
					if (winBytes > 0) {
						batch.copy(
							{ buffer: snapshotBuf, offset: snapCursor },
							{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.window },
							winBytes,
						)
						snapCursor += winBytes
					}
					if (matBytes > 0) {
						batch.copy(
							{ buffer: snapshotBuf, offset: snapCursor },
							{ buffer: this.#cacheBuffer(block), offset: block.offset + 4 * block.matrix },
							matBytes,
						)
						snapCursor += matBytes
					}
				}
			}
			if (roundBuf !== undefined) {
				for (let idx = 0; idx < layerPassLists.length; idx += 1) {
					const item = layerPassLists[idx]
					if (item === undefined) continue
					batch.copy(
						{ buffer: roundBuf, offset: 4 * item.dIdx * this.#roundCapacityRows * stride },
						{ buffer: this.#stateBuffer, offset: 4 * projected },
						4 * count * stride,
					)
					this.#encodePasses(batch, statementLists[idx] ?? [], item.passes, buffers)
				}
			}
			batch.submit()
		} catch (cause) {
			if (!batch.submitted) batch.abort()
			throw cause
		}
		try {
			await this.#settle(batch)
		} catch (cause) {
			throw await this.#refuse(cause)
		}
	}

	/**
	 * Copies the first `rows` attention KV cache rows and delta caches out of the device cache
	 * buffers into a fresh `CacheState` for multi-slot parking.
	 *
	 * @param command - Number of cache rows to snapshot
	 * @returns Fresh `CacheState` copy
	 */
	async save(command: SaveCommand): Promise<CacheState> {
		return this.#serialize(() => this.#save(command))
	}

	// Runs `save` once the commands before it settle, reading every cache window in one map.
	async #save(command: SaveCommand): Promise<CacheState> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { rows } = command
		const { groups, head, delta } = this.#context.architecture
		const span = groups * head
		const kvElems = rows * span
		const rowBytes = computeCacheRowBytes(span, this.#cacheFormat)
		const kvBytes = rows * rowBytes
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
		const ranges: ReadonlyArray<readonly [byteOffset: number, byteLength: number, GPUBuffer]> = [
			...attnBlocks.flatMap((block): ReadonlyArray<readonly [number, number, GPUBuffer]> => [
				[block.offset + 4 * block.keys, kvBytes, this.#cacheBuffer(block)],
				[block.offset + 4 * block.values, kvBytes, this.#cacheBuffer(block)],
			]),
			...deltaBlocks.flatMap((block): ReadonlyArray<readonly [number, number, GPUBuffer]> => [
				[block.offset + 4 * block.window, winBytes, this.#cacheBuffer(block)],
				[block.offset + 4 * block.matrix, matBytes, this.#cacheBuffer(block)],
			]),
		]
		const raw = await this.#readState(ranges)
		const attnTotalBytes = attnBlocks.length * 2 * kvBytes
		const deltaPairBytes = winBytes + matBytes
		const windows: Float32Array[] = []
		const matrices: Float32Array[] = []
		for (let i = 0; i < deltaBlocks.length; i += 1) {
			const atByte = attnTotalBytes + i * deltaPairBytes
			windows.push(
				winElems === 0
					? new Float32Array(0)
					: new Float32Array(raw.slice(atByte, atByte + winBytes)),
			)
			matrices.push(
				matElems === 0
					? new Float32Array(0)
					: new Float32Array(raw.slice(atByte + winBytes, atByte + deltaPairBytes)),
			)
		}
		const deltaState = deltaBlocks.length > 0 ? { past: rows, windows, matrices } : undefined
		if (this.#cacheFormat !== 'F32' && rows > 0 && attnBlocks.length > 0) {
			return createLazyPackedCacheState({
				packed: true,
				layout: 'contiguous',
				format: this.#cacheFormat,
				rows,
				layers: attnBlocks.length,
				span,
				stride: rowBytes,
				buffer: deltaBlocks.length === 0 ? raw : raw.slice(0, attnTotalBytes),
				...(deltaState === undefined ? {} : { delta: deltaState }),
			})
		}
		const keys: Float32Array[] = []
		const values: Float32Array[] = []
		const flat = new Float32Array(raw, 0, attnTotalBytes / 4)
		for (let i = 0; i < attnBlocks.length; i += 1) {
			const at = i * 2 * kvElems
			keys.push(rows === 0 ? new Float32Array(0) : flat.slice(at, at + kvElems))
			values.push(rows === 0 ? new Float32Array(0) : flat.slice(at + kvElems, at + 2 * kvElems))
		}
		return {
			rows,
			keys,
			values,
			...(deltaState === undefined ? {} : { delta: deltaState }),
		}
	}

	/**
	 * Writes a saved `CacheState` back into the device cache buffers so decoding resumes from
	 * `state.rows`.
	 *
	 * @param command - Saved cache state to restore
	 */
	async load(command: LoadCommand): Promise<void> {
		return this.#serialize(() => this.#load(command))
	}

	// Runs `load` once the commands before it settle.
	async #load(command: LoadCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		await this.#writeCaches(this.#cacheWrites(command.state))
	}

	// Yields a saved state's writes to the cache buffers, keeping raw packed Q8_0/F16 bytes without
	// materializing Float32 arrays when the carrier format matches.
	*#cacheWrites(state: CacheState): Generator<readonly [buffer: GPUBuffer, write: PassWrite]> {
		const attnBlocks = this.#attentionCaches()
		const { groups, head } = this.#context.architecture
		const span = groups * head
		const rowBytes = computeCacheRowBytes(span, this.#cacheFormat)
		const packed = readPackedCache(state)
		if (
			this.#cacheFormat !== 'F32' &&
			packed !== undefined &&
			packed.format === this.#cacheFormat &&
			packed.rows === state.rows &&
			packed.layers === attnBlocks.length &&
			packed.span === span &&
			packed.stride === rowBytes
		) {
			const kvBytes = packed.rows * packed.stride
			if (packed.layout === 'contiguous') {
				for (const [index, block] of attnBlocks.entries()) {
					const buffer = this.#cacheBuffer(block)
					const kStart = index * 2 * kvBytes
					yield* this.#split(buffer, [
						{
							offset: block.offset + 4 * block.keys,
							bytes: new Uint8Array(packed.buffer, kStart, kvBytes),
						},
					])
					yield* this.#split(buffer, [
						{
							offset: block.offset + 4 * block.values,
							bytes: new Uint8Array(packed.buffer, kStart + kvBytes, kvBytes),
						},
					])
				}
			} else {
				for (const [index, block] of attnBlocks.entries()) {
					const buffer = this.#cacheBuffer(block)
					const keys = new Uint8Array(kvBytes)
					for (let page = 0; page < packed.pages.length; page += 1) {
						const source = packed.pages[page]
						const blockRows = Math.min(BATCH_BLOCK, packed.rows - page * BATCH_BLOCK)
						const sliceBytes = blockRows * packed.stride
						if (source !== undefined) {
							const srcStart = index * 2 * sliceBytes
							keys.set(
								source.subarray(srcStart, srcStart + sliceBytes),
								page * BATCH_BLOCK * packed.stride,
							)
						}
					}
					yield* this.#split(buffer, [{ offset: block.offset + 4 * block.keys, bytes: keys }])
					const values = new Uint8Array(kvBytes)
					for (let page = 0; page < packed.pages.length; page += 1) {
						const source = packed.pages[page]
						const blockRows = Math.min(BATCH_BLOCK, packed.rows - page * BATCH_BLOCK)
						const sliceBytes = blockRows * packed.stride
						if (source !== undefined) {
							const srcStart = (index * 2 + 1) * sliceBytes
							values.set(
								source.subarray(srcStart, srcStart + sliceBytes),
								page * BATCH_BLOCK * packed.stride,
							)
						}
					}
					yield* this.#split(buffer, [{ offset: block.offset + 4 * block.values, bytes: values }])
				}
			}
			if (state.delta !== undefined) yield* this.#deltaWrites(state.delta)
			return
		}
		for (const [index, block] of attnBlocks.entries()) {
			const buffer = this.#cacheBuffer(block)
			const keys = this.#encodeCache(state.keys[index])
			yield* this.#split(buffer, [{ offset: block.offset + 4 * block.keys, bytes: keys }])
			const values = this.#encodeCache(state.values[index])
			yield* this.#split(buffer, [{ offset: block.offset + 4 * block.values, bytes: values }])
		}
		if (state.delta !== undefined) yield* this.#deltaWrites(state.delta)
	}

	// Encodes one block's saved keys or values in the cache format, whole rows alone.
	#encodeCache(values: Float32Array | undefined): Uint8Array {
		if (values === undefined) return new Uint8Array(0)
		if (this.#cacheFormat === 'F32') {
			return new Uint8Array(values.buffer, values.byteOffset, values.byteLength)
		}
		const { groups, head } = this.#context.architecture
		const span = groups * head
		const rows = Math.floor(values.length / span)
		const stride = computeCacheRowBytes(span, this.#cacheFormat)
		const page: BatchPage = {
			id: 0,
			format: this.#cacheFormat,
			block: rows,
			buffer: new ArrayBuffer(rows * stride),
			stride,
		}
		for (let row = 0; row < rows; row += 1) {
			writeCacheRow(page, 0, false, row, values, row * span, span)
		}
		return new Uint8Array(page.buffer)
	}

	// Writes cache bytes through `#transfer` and refuses with DEVICE when the device refuses them.
	async #writeCaches(
		entries: Iterable<readonly [buffer: GPUBuffer, write: PassWrite]>,
	): Promise<void> {
		const refusal = await this.#transfer(entries)
		if (refusal === undefined) return
		throw new InferError(`The graphics device refused the cache state: ${refusal.error.message}`, {
			code: 'DEVICE',
			cause: refusal.error,
		})
	}

	/**
	 * Drops cache rows `[keep, keep + discard)` on attention-only `F32` cache models through GPU
	 * buffer copy and rotates moved key rows back by `discard` positions on the GPU.
	 *
	 * @remarks
	 * Rejects with `UNSUPPORTED` when the forward holds `'F16'` or `'Q8_0'` attention caches or any
	 * Gated DeltaNet block.
	 *
	 * @param command - Kept rows, discarded rows, and total cached rows
	 */
	async shift(command: ShiftCommand): Promise<void> {
		return this.#serialize(() => this.#shift(command))
	}

	// Runs `shift` once the commands before it settle: one batch moves every attention block's kept
	// rows through the scratch buffer and rotates the moved keys back.
	async #shift(command: ShiftCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		if (this.#cacheFormat !== 'F32') {
			throw new InferError(
				`A graphics forward with ${this.#cacheFormat} attention cache drops no cache rows through shift; use 'F32' cache or run the cut sequence again from row 0.`,
				{ code: 'UNSUPPORTED', context: { cache: this.#cacheFormat } },
			)
		}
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
		const placement = this.#rotary ?? { buffer: 1, offset: 0, size: 0 }
		const blocks = this.#attentionCaches()
		const rotatePasses = blocks.map((block) =>
			buildRotatePass(this.#limits, this.#cacheBinding(block), placement.offset, {
				base: block.keys + keep * span,
				stride: span,
				heads: groups,
				pitch: head,
				pairs: rotary / 2,
				interleaved,
				past: discard,
				count: moved,
				mode: 'shift',
				buffer: placement.buffer,
				bank: placement.buffer,
				limit: this.#context.limit,
			}),
		)
		const statements = await Promise.all(rotatePasses.map((pass) => this.#preparePass(pass)))
		checkDestroyed(this.#destroyed, 'The forward')
		this.#ensureRotaryDevice(discard + 1)
		const buffers = this.#activeBuffers()
		const scratch = this.#reserved(
			(await this.#reserveStepBuffers('shift', rotatePasses.length, { scratchBytes: moveBytes }))
				.scratch,
			'scratch',
		)
		const batch = this.#session.batch()
		try {
			for (const block of blocks) {
				const kept = { buffer: scratch, offset: 0 }
				const cache = this.#cacheBuffer(block)
				batch.copy(
					{ buffer: cache, offset: block.offset + 4 * (block.keys + (keep + discard) * span) },
					kept,
					moveBytes,
				)
				batch.copy(
					kept,
					{ buffer: cache, offset: block.offset + 4 * (block.keys + keep * span) },
					moveBytes,
				)
				batch.copy(
					{ buffer: cache, offset: block.offset + 4 * (block.values + (keep + discard) * span) },
					kept,
					moveBytes,
				)
				batch.copy(
					kept,
					{ buffer: cache, offset: block.offset + 4 * (block.values + keep * span) },
					moveBytes,
				)
			}
			this.#encodePasses(batch, statements, rotatePasses, buffers)
			batch.submit()
		} catch (cause) {
			if (!batch.submitted) batch.abort()
			throw cause
		}
		try {
			await this.#settle(batch)
		} catch (cause) {
			throw await this.#refuse(cause)
		}
	}

	/**
	 * Attaches, swaps, rescales, or clears the active LoRA adapter in its dedicated device buffer
	 * without mutating buffer 0 (`state`), the base weight banks, or the cache buffers.
	 *
	 * @param command - The adapter command
	 */
	async adapt(command: AdaptCommand): Promise<void> {
		return this.#serialize(() => this.#adapt(command))
	}

	// Runs `adapt` once the commands before it settle, swapping through the bounded VRAM adapter pool
	// and preserving `#batchSlots` tagged by binding key.
	async #adapt(command: AdaptCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The graphics forward')
		this.#vramDelta = undefined
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new InferError(
				`A graphics forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			this.#saveActiveAdapterPlans()
			const outgoing = this.#adapterBuffer
			if (outgoing !== undefined && !this.#isBufferPooled(outgoing)) {
				outgoing.destroy()
			}
			this.#adapterBuffer = undefined
			this.#fusedAdapter = undefined
			this.#batchPlan = undefined
			this.#invalidateDecodePlans()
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
		if (this.#adapterDigest === nextAdapter.digest && this.#adapterBuffer !== undefined) {
			const pooled = this.#adapterPool.get(nextAdapter.digest)
			if (pooled !== undefined) {
				this.#adapterOrder += 1
				this.#adapterPool.set(nextAdapter.digest, { ...pooled, order: this.#adapterOrder })
			}
			if (this.#adapter?.scale !== nextAdapter.scale) {
				this.#batchPlan = undefined
				this.#invalidateDecodePlans()
			}
			this.#adapter = nextAdapter
			return
		}
		const hit = this.#adapterPool.get(nextAdapter.digest)
		if (hit !== undefined) {
			this.#saveActiveAdapterPlans()
			const outgoing = this.#adapterBuffer
			if (outgoing !== undefined && !this.#isBufferPooled(outgoing)) {
				outgoing.destroy()
			}
			this.#adapterBuffer = hit.buffer
			this.#fusedAdapter = hit.meta
			this.#adapterDigest = nextAdapter.digest
			this.#adapter = nextAdapter
			this.#adapterOrder += 1
			this.#adapterPool.set(nextAdapter.digest, { ...hit, order: this.#adapterOrder })
			this.#batchPlan = undefined
			if (
				hit.planGeneration === this.#planGeneration &&
				hit.plansScale === nextAdapter.scale &&
				hit.plans.size > 0
			) {
				this.#epoch = hit.epoch
				this.#plans.clear()
				for (const [key, value] of hit.plans.entries()) this.#plans.set(key, value)
				this.#decodeUnroll = hit.decodeUnroll
			} else {
				this.#invalidateDecodePlans()
			}
			return
		}
		this.#saveActiveAdapterPlans()
		const baseLayout = computePassAdapterLayout(
			nextAdapter,
			this.#context.limit,
			this.#limits.alignment,
		)
		if (baseLayout.length > this.#limits.buffer || baseLayout.length > this.#limits.binding) {
			throw new InferError(
				`A graphics forward adapter buffer of ${baseLayout.length} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: baseLayout.length,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		const packed = this.#planFusedAdapter(nextAdapter, baseLayout)
		if (packed.length > Math.min(this.#limits.buffer, this.#limits.binding)) {
			throw new InferError(
				`A graphics forward adapter buffer of ${packed.length} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: packed.length,
						buffer: this.#limits.buffer,
						binding: this.#limits.binding,
					},
				},
			)
		}
		const uploadBytes = Math.max(16, packed.length)
		if (this.#adapterLimit > 1) {
			while (
				this.#adapterPool.size >= this.#adapterLimit ||
				this.#adapterPoolBytes() + uploadBytes > this.#adapterBudget
			) {
				if (!this.#evictOldestInactiveAdapter()) break
			}
		}
		const first = await this.#uploadBuffer(
			uploadBytes,
			this.#streamAdapterWrites(nextAdapter, baseLayout, packed.downOffsets, packed.upOffsets),
		)
		const uploaded =
			!first.ok && first.oom && this.#evictOldestInactiveAdapter()
				? await this.#uploadBuffer(
						uploadBytes,
						this.#streamAdapterWrites(
							nextAdapter,
							baseLayout,
							packed.downOffsets,
							packed.upOffsets,
						),
					)
				: first
		if (!uploaded.ok) {
			throw new InferError(
				`The graphics device refused the adapter weights: ${uploaded.error.message}`,
				{
					code: 'DEVICE',
					cause: uploaded.error,
				},
			)
		}
		const outgoing = this.#adapterBuffer
		if (outgoing !== undefined && !this.#isBufferPooled(outgoing)) {
			outgoing.destroy()
		}
		this.#adapterBuffer = uploaded.buffer
		this.#fusedAdapter = packed.meta
		this.#adapterDigest = nextAdapter.digest
		this.#adapter = nextAdapter
		if (this.#adapterLimit > 1 && uploadBytes <= this.#adapterBudget) {
			while (
				this.#adapterPool.size >= this.#adapterLimit ||
				this.#adapterPoolBytes() + uploadBytes > this.#adapterBudget
			) {
				if (!this.#evictOldestInactiveAdapter()) break
			}
			this.#adapterOrder += 1
			this.#adapterPool.set(nextAdapter.digest, {
				buffer: uploaded.buffer,
				meta: packed.meta,
				members: (nextAdapter.members ?? []).map((member) => member.digest),
				bytes: uploadBytes,
				order: this.#adapterOrder,
				epoch: this.#epoch,
				planGeneration: this.#planGeneration,
				plansScale: nextAdapter.scale,
				plans: new Map(),
				decodeUnroll: undefined,
			})
		}
		this.#batchPlan = undefined
		this.#invalidateDecodePlans()
	}

	/**
	 * Drops the pooled adapter buffers of the named digests, and of every composition that holds one
	 * of them, after the commands before it settle.
	 *
	 * @remarks
	 * Destroys an inactive match's buffer at once. The active adapter leaves the pool and keeps its
	 * buffer until a later `adapt` replaces or clears it, so a generation in flight keeps its weights.
	 * Every other pooled adapter stays resident with its cached plans.
	 *
	 * @param command - The digests of the adapters to drop
	 */
	async evict(command: EvictCommand): Promise<void> {
		return this.#serialize(() => this.#evict(command))
	}

	// Runs `evict` once the commands before it settle.
	async #evict(command: EvictCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The graphics forward')
		const digests = new Set(command.digests)
		for (const [digest, entry] of Array.from(this.#adapterPool)) {
			if (!digests.has(digest) && !entry.members.some((member) => digests.has(member))) continue
			this.#adapterPool.delete(digest)
			// `#adapt` and `#close` destroy an active buffer the pool no longer holds.
			if (entry.buffer !== this.#adapterBuffer) entry.buffer.destroy()
		}
	}

	// Creates a buffer of `size` bytes and fills it with `writes`, destroying it when the device
	// refuses either step and reporting whether memory ran out, so a caller can evict and retry.
	async #uploadBuffer(
		size: number,
		writes: Iterable<PassWrite>,
	): Promise<
		| { readonly ok: true; readonly buffer: GPUBuffer }
		| { readonly ok: false; readonly oom: boolean; readonly error: GPUError }
	> {
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const buffer = createPassBuffer(device, size)
		const [invalid, exhausted] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
		const error = invalid ?? exhausted
		const refusal =
			error === null
				? await this.#transfer(this.#split(buffer, writes))
				: { oom: invalid === null, error }
		if (refusal === undefined) return { ok: true, buffer }
		buffer.destroy()
		return { ok: false, ...refusal }
	}

	// Persists the active pooled adapter's cached decode plans before swapping away.
	#saveActiveAdapterPlans(): void {
		const digest = this.#adapterDigest
		if (digest === undefined) return
		const entry = this.#adapterPool.get(digest)
		if (entry === undefined) return
		this.#adapterOrder += 1
		this.#adapterPool.set(digest, {
			...entry,
			order: this.#adapterOrder,
			epoch: this.#epoch,
			planGeneration: this.#planGeneration,
			plansScale: this.#adapter?.scale,
			plans: new Map(this.#plans),
			decodeUnroll: this.#decodeUnroll,
		})
	}

	// Sums resident VRAM bytes across pooled adapter buffers.
	#adapterPoolBytes(): number {
		return Array.from(this.#adapterPool.values()).reduce((sum, entry) => sum + entry.bytes, 0)
	}

	// Returns true when `buffer` is retained inside `#adapterPool`.
	#isBufferPooled(buffer: GPUBuffer): boolean {
		for (const entry of this.#adapterPool.values()) {
			if (entry.buffer === buffer) return true
		}
		return false
	}

	// Evicts the least-recently-used inactive pooled adapter buffer without touching `#adapterDigest`.
	#evictOldestInactiveAdapter(): boolean {
		const victim = Array.from(this.#adapterPool.entries())
			.filter(([digest]) => digest !== this.#adapterDigest)
			.reduce<readonly [Digest, number] | undefined>(
				(best, [digest, entry]) =>
					best === undefined || entry.order < best[1] ? [digest, entry.order] : best,
				undefined,
			)
		if (victim === undefined) return false
		const entry = this.#adapterPool.get(victim[0])
		this.#adapterPool.delete(victim[0])
		entry?.buffer.destroy()
		return true
	}

	// Destroys and clears all pooled adapter handles after `device.lost`.
	#dropAdapterPool(): void {
		const unique = new Set<GPUBuffer>()
		for (const entry of this.#adapterPool.values()) unique.add(entry.buffer)
		if (this.#adapterBuffer !== undefined) unique.add(this.#adapterBuffer)
		for (const buffer of unique) {
			try {
				buffer.destroy()
			} catch {
				// Ignore handles on a lost device.
			}
		}
		this.#adapterPool.clear()
		this.#adapterBuffer = undefined
		this.#fusedAdapter = undefined
		this.#adapterDigest = undefined
		this.#adapter = undefined
	}

	/**
	 * Attaches or clears an immutable full-rank `Section` patch on the GPU without mutating base
	 * weights in the weight banks.
	 *
	 * @param command - Section patch command
	 */
	async section(command: SectionCommand): Promise<void> {
		return this.#serialize(() => this.#section(command))
	}

	// Runs `section` once the commands before it settle.
	async #section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The graphics forward')
		this.#vramDelta = undefined
		if (command.patch === undefined) {
			this.#sectionBuffer?.destroy()
			this.#sectionBuffer = undefined
			this.#clearBatchSlots()
			this.#planGeneration += 1
			this.#invalidateDecodePlans()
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
		const uploaded = await this.#uploadBuffer(layout.length, [
			{ offset: 0, bytes: buildPassSection(command.patch, this.#limits) },
		])
		if (!uploaded.ok) {
			throw new InferError(
				`The graphics device refused the section weights: ${uploaded.error.message}`,
				{ code: 'DEVICE', cause: uploaded.error },
			)
		}
		this.#sectionBuffer?.destroy()
		this.#sectionBuffer = uploaded.buffer
		this.#sectionLayout = layout
		this.#patch = command.patch
		this.#clearBatchSlots()
		this.#planGeneration += 1
		this.#invalidateDecodePlans()
	}

	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position log-probabilities over
	 * a sequence on WebGPU using strip-mined vocabulary readout.
	 *
	 * @param command - Sequence, prompt boundary, and stop check
	 * @returns Mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		return this.#serialize(() => this.#score(command))
	}

	// Runs `score` once the commands before it settle: each strip of a row group submits its readout
	// and its `lossStrip.stats` dispatch together, and the group's last batch finalizes and reads.
	async #score(command: ScoreCommand): Promise<ScoreResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { sequence, prompt, check } = command
		const { dimension, vocabulary, epsilon } = this.#context.architecture
		const { residual, normed, logits } = this.#stateLayout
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
		const [stats, finalize] = await Promise.all([
			this.#prepareNamed(BACKWARD_PROGRAMS.lossStrip.stats),
			this.#prepareNamed(BACKWARD_PROGRAMS.lossStrip.finalize),
		])
		checkDestroyed(this.#destroyed, 'The forward')
		const accumFloats = batchSize * 3 + batchSize + 4
		await this.#ensureScoreBuffers(accumFloats * 4, Math.max(4, count) * 4)
		const accumBuf = this.#scoreAccumBuffer
		const tokenBuf = this.#scoreTokenBuffer
		if (accumBuf === undefined || tokenBuf === undefined) {
			throw new InferError('The graphics forward failed to allocate score scratch buffers.', {
				code: 'DEVICE',
			})
		}
		this.#device.queue.writeBuffer(tokenBuf, 0, targets)
		const lossBuffers = [this.#stateBuffer, tokenBuf, accumBuf]
		const lossBindings: readonly PassBinding[] = [
			{ buffer: 0, offset: 0, size: this.#stateLayout.length },
			{ buffer: 1, offset: 0, size: Math.max(16, count * 4) },
			{ buffer: 2, offset: 0, size: accumFloats * 4 },
		]
		const lossAcc = [0]
		const rowStart = [0]
		const sliceStarted = performance.now()
		for (let sIdx = 0; sIdx < steps.length; sIdx += 1) {
			const step = steps[sIdx]
			if (step === undefined) continue
			const passCount = step.ids?.length ?? 0
			const start = rowStart[0] ?? 0
			const end = start + passCount
			rowStart[0] = end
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
									offset: residual + (hitStart - start) * dimension,
									stride: dimension,
									pitch: dimension,
								},
								destination: { offset: normed, stride: dimension, pitch: dimension },
								...(normBuffer === 1 ? {} : { buffer: normBuffer }),
							}),
						]
					: []
			await this.#run([step], normPass, 0, 4, check)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			const chunks: Array<{
				readonly bCount: number
				readonly posStart: number
				readonly strips: ReadonlyArray<{
					readonly v0: number
					readonly vRows: number
					readonly passes: readonly PassDispatch[]
				}>
				readonly statements: ReadonlyArray<
					ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
				>
			}> = []
			for (let first = 0; first < hitCount; first += batchSize) {
				const bCount = Math.min(batchSize, hitCount - first)
				const posStart = hitStart + first - (prompt - 1)
				const strips: Array<{
					readonly v0: number
					readonly vRows: number
					readonly passes: readonly PassDispatch[]
				}> = []
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const vRows = Math.min(stripWidth, vocabulary - v0)
					const stripRun = this.#sliceMatrixRun(readoutMatrix, v0, vRows, dimension)
					const multPasses = buildMultiplyPasses(this.#limits, this.#state(), stripRun, {
						columns: dimension,
						count: bCount,
						source: normed + first * dimension,
						destination: { offset: logits, stride: vRows },
						...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
					})
					strips.push({
						v0,
						vRows,
						passes: [...multPasses, ...this.#logitPasses(this.#state(), logits, bCount, vRows)],
					})
				}
				const statements = await Promise.all(
					strips.map((strip) => Promise.all(strip.passes.map((pass) => this.#preparePass(pass)))),
				)
				chunks.push({ bCount, posStart, strips, statements })
			}
			check()
			checkDestroyed(this.#destroyed, 'The forward')
			const buffers = this.#activeBuffers()
			const statsBinding = stats.bind(buildPassBuffers(stats.program, lossBindings, lossBuffers))
			const finalizeBinding = finalize.bind(
				buildPassBuffers(finalize.program, lossBindings, lossBuffers),
			)
			await this.#finishBatches(async (executions) => {
				const inflight: Array<{
					readonly bCount: number
					readonly posStart: number
					readonly settled: ReadonlyArray<Promise<void>>
					readonly reads: ReadonlyArray<Promise<ArrayBuffer>>
				}> = []
				for (const chunk of chunks) {
					const next = await this.#submitScoreChunk(
						chunk,
						accumBuf,
						accumFloats,
						batchSize,
						stripWidth,
						buffers,
						stats,
						statsBinding,
						finalize,
						finalizeBinding,
						check,
						executions,
					)
					const prev = inflight[0]
					inflight[0] = next
					if (prev !== undefined) {
						await Promise.all(prev.settled)
						for (const raw of await Promise.all(prev.reads)) {
							const vals = new Float32Array(raw)
							for (let r = 0; r < prev.bCount; r += 1) {
								logprobs[prev.posStart + r] = vals[r] ?? 0
							}
							lossAcc[0] = (lossAcc[0] ?? 0) + (vals[batchSize] ?? 0)
						}
						check()
					}
				}
				const tail = inflight[0]
				if (tail !== undefined) {
					await Promise.all(tail.settled)
					for (const raw of await Promise.all(tail.reads)) {
						const vals = new Float32Array(raw)
						for (let r = 0; r < tail.bCount; r += 1) {
							logprobs[tail.posStart + r] = vals[r] ?? 0
						}
						lossAcc[0] = (lossAcc[0] ?? 0) + (vals[batchSize] ?? 0)
					}
					check()
				}
			})
		}
		return { loss: (lossAcc[0] ?? 0) / count, count, logprobs }
	}

	/**
	 * Computes packed `[tokens.length, architecture.dimension]` mean-pooled prefix embeddings at
	 * `command.depth` in one cold causal pass on WebGPU.
	 *
	 * @param command - Tokens, depth, and stop check
	 * @returns Packed prefix embeddings
	 */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		return this.#serialize(() => this.#prefixes(command))
	}

	// Runs `prefixes` once the commands before it settle.
	async #prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { tokens, depth, check } = command
		const { dimension, epsilon } = this.#context.architecture
		const { residual, normed } = this.#stateLayout
		const length = tokens.length
		if (
			depth > 0 &&
			length > 0 &&
			length <= this.#context.limit &&
			this.#weights.blocks.slice(0, depth).some((block) => block.mixer === 'attention')
		) {
			this.#ensureRotaryDevice(length)
		}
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
				source: { offset: residual, stride: dimension, pitch: dimension },
				destination: { offset: normed, stride: dimension, pitch: dimension },
				...(normBuffer === 1 ? {} : { buffer: normBuffer }),
			})
			const bytes = await this.#run(
				[{ ids: list.slice(start, end), past: start, passes, spans }],
				[normPass],
				4 * normed,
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
	 * Runs one coalesced ragged batch iteration over packed request spans in a single
	 * `@orkestrel/wgsl` batch and a single readback, updating paged KV blocks and hybrid delta states
	 * and returning fresh logits for every span with `readout: true`.
	 *
	 * @param command - The packed ragged spans and stop check
	 * @returns Next-token logits per requesting span, in span order
	 */
	async batch(command: BatchCommand): Promise<BatchResult> {
		return this.#serialize(() => this.#batch(command))
	}

	// Runs `batch` once the commands before it settle.
	async #batch(command: BatchCommand): Promise<BatchResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		this.#vramDelta = undefined
		const { spans, check } = command
		if (spans.length === 0) return { logits: [] }
		const { architecture, limit } = this.#context
		const { dimension, vocabulary, groups, head, rotary, delta } = architecture
		for (const span of spans) {
			if (span.bitset !== undefined) this.#checkBitset(span.bitset, vocabulary)
		}
		const spanRows = spans.map((span) => countSequenceRows(span.entries))
		const total = spanRows.reduce((sum, count) => sum + count, 0)
		if (total === 0) return { logits: [] }
		const maxBatch = Math.min(limit, FORWARD_CHUNK)
		if (total > maxBatch) {
			throw new InferError(
				`A coalesced batch iteration holds ${total} packed rows, exceeding the active chunk limit of ${maxBatch}.`,
				{ code: 'ARGUMENT', context: { total, limit: maxBatch } },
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
			if (
				span.readout &&
				span.selection !== undefined &&
				(!Number.isInteger(span.selection) ||
					span.selection < 1 ||
					span.selection > PASS_SELECT_LIMIT)
			) {
				throw new InferError(
					`A batch span selects from 1 to ${PASS_SELECT_LIMIT} candidates; it received ${renderNumber(span.selection)}.`,
					{ code: 'ARGUMENT', context: { selection: span.selection } },
				)
			}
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
		const prefixPageIds = spans.map((span, index) =>
			attnCount === 0 || (spanRows[index] ?? 0) === 0
				? []
				: span.pages
						.slice(0, Math.ceil(span.past / (span.pages[0]?.block ?? 1)))
						.map((page) => page.id),
		)
		const stamps = spans.map((span, index) =>
			deltaCount === 0 || span.delta === undefined || (spanRows[index] ?? 0) === 0
				? undefined
				: computeDeltaStamp(span.delta),
		)
		const activeCount = spanRows.filter((count) => count > 0).length
		if (rotary > 0 && attnCount > 0) {
			this.#ensureRotaryDevice(
				spans.reduce((max, span, index) => Math.max(max, span.past + (spanRows[index] ?? 0)), 0),
			)
		}
		const spanWidth = groups * head
		const activeFirst = spans.find((_, index) => (spanRows[index] ?? 0) > 0)
		const firstFormat = activeFirst?.pages[0]?.format
		const q8RowBytes = computeCacheRowBytes(spanWidth, 'Q8_0')
		const useQ8KV =
			!this.#context.strict &&
			LITTLE_ENDIAN &&
			attnCount > 0 &&
			head % 32 === 0 &&
			spanWidth % 64 === 0 &&
			firstFormat === 'Q8_0' &&
			spans.every(
				(span, index) =>
					(spanRows[index] ?? 0) === 0 ||
					span.pages.every((page) => page.format === 'Q8_0' && page.stride === q8RowBytes),
			)
		const useF16KV =
			!useQ8KV &&
			!this.#context.strict &&
			LITTLE_ENDIAN &&
			attnCount > 0 &&
			head % 2 === 0 &&
			firstFormat === 'F16' &&
			spans.every(
				(span, index) =>
					(spanRows[index] ?? 0) === 0 ||
					span.pages.every((page) => page.format === 'F16' && page.stride === 2 * spanWidth),
			)
		const batchSlotFormat: CacheFormat = useQ8KV ? 'Q8_0' : useF16KV ? 'F16' : 'F32'
		const kvRowBytes = computeCacheRowBytes(spanWidth, batchSlotFormat)
		const attnHalfBytes = limit * kvRowBytes
		const attnLayerBytes = 2 * attnHalfBytes
		const winElems = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaLayerBytes = 4 * (winElems + matElems)
		if (
			attnCount > 0 &&
			(attnLayerBytes > this.#limits.binding || attnLayerBytes > this.#limits.buffer)
		) {
			throw new InferError(
				`A batch attention layer slice of ${attnLayerBytes} bytes passes the device's limits of ${this.#limits.binding} and ${this.#limits.buffer}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: attnLayerBytes,
						binding: this.#limits.binding,
						buffer: this.#limits.buffer,
					},
				},
			)
		}
		if (
			deltaCount > 0 &&
			(deltaLayerBytes > this.#limits.binding || deltaLayerBytes > this.#limits.buffer)
		) {
			throw new InferError(
				`A batch delta layer slice of ${deltaLayerBytes} bytes passes the device's limits of ${this.#limits.binding} and ${this.#limits.buffer}.`,
				{
					code: 'DEVICE',
					context: {
						bytes: deltaLayerBytes,
						binding: this.#limits.binding,
						buffer: this.#limits.buffer,
					},
				},
			)
		}
		const windowBudget = Math.min(this.#limits.binding, PASS_BANK_CAP, this.#limits.buffer)
		const attnWindowSlots =
			attnCount > 0 ? Math.max(1, Math.floor(windowBudget / attnLayerBytes)) : 0
		const deltaWindowSlots =
			deltaCount > 0 ? Math.max(1, Math.floor(windowBudget / deltaLayerBytes)) : 0
		const formatMismatch =
			(this.#batchAttnWindows.length > 0 || this.#batchDeltaWindows.length > 0) &&
			(this.#batchSlotFormat !== batchSlotFormat ||
				this.#batchAttnLayerBytes !== attnLayerBytes ||
				this.#batchDeltaLayerBytes !== deltaLayerBytes ||
				this.#batchAttnWindowSlots !== attnWindowSlots ||
				this.#batchDeltaWindowSlots !== deltaWindowSlots)
		const retiredBuffers: GPUBuffer[] = []
		try {
			const neededSlots = formatMismatch
				? activeCount
				: this.#computeBatchSlotNeed(
						spans,
						spanRows,
						prefixPageIds,
						stamps,
						attnCount,
						deltaCount,
						activeCount,
					)
			for (const growthRetired of await this.#ensureBatchWindows(
				neededSlots,
				formatMismatch,
				attnCount,
				attnLayerBytes,
				attnWindowSlots,
				deltaCount,
				deltaLayerBytes,
				deltaWindowSlots,
				batchSlotFormat,
			)) {
				retiredBuffers.push(growthRetired)
			}
			const assignment = this.#assignBatchSlots(
				spans,
				spanRows,
				prefixPageIds,
				stamps,
				attnCount,
				attnHalfBytes,
				attnLayerBytes,
				attnWindowSlots,
				deltaCount,
				winElems,
				deltaLayerBytes,
				deltaWindowSlots,
				batchSlotFormat,
			)
			const spanSlots = assignment.assigned
			const singleSpanCount = spanRows.filter((count) => count === 1).length
			const activeAttnWindowRows = new Map<number, number>()
			const activeDeltaWindowRows = new Map<number, number>()
			const usedDeltaWindows = new Set<number>()
			for (let index = 0; index < spans.length; index += 1) {
				const count = spanRows[index] ?? 0
				const slot = spanSlots[index] ?? -1
				if (count === 0 || slot < 0) continue
				if (attnCount > 0 && attnWindowSlots > 0) {
					const winIdx = Math.floor(slot / attnWindowSlots)
					activeAttnWindowRows.set(winIdx, (activeAttnWindowRows.get(winIdx) ?? 0) + count)
				}
				if (deltaCount > 0 && deltaWindowSlots > 0) {
					const winIdx = Math.floor(slot / deltaWindowSlots)
					usedDeltaWindows.add(winIdx)
					if (count === 1) {
						activeDeltaWindowRows.set(winIdx, (activeDeltaWindowRows.get(winIdx) ?? 0) + 1)
					}
				}
			}
			const activeAttnWindows = Array.from(activeAttnWindowRows.keys()).toSorted(
				(left, right) => left - right,
			)
			const attnWindowRowCounts = activeAttnWindows.map(
				(winIdx) => activeAttnWindowRows.get(winIdx) ?? 0,
			)
			const activeDeltaWindows = Array.from(activeDeltaWindowRows.keys()).toSorted(
				(left, right) => left - right,
			)
			const deltaWindowRowCounts = activeDeltaWindows.map(
				(winIdx) => activeDeltaWindowRows.get(winIdx) ?? 0,
			)
			const attnTableSliceBytes = alignOffset(Math.max(16, 4 * (4 + 2 * total)), 4)
			const attnTableSliceStride = alignOffset(attnTableSliceBytes, this.#limits.alignment)
			const deltaTableSliceBytes = alignOffset(Math.max(16, 4 * (4 + 4 * singleSpanCount)), 4)
			const deltaTableSliceStride = alignOffset(deltaTableSliceBytes, this.#limits.alignment)
			const deltaTableBaseOffset = activeAttnWindows.length * attnTableSliceStride
			const totalTableBytes =
				deltaTableBaseOffset + activeDeltaWindows.length * deltaTableSliceStride
			const tableResult =
				totalTableBytes > 0 ? await this.#ensureBatchTableBuffer(totalTableBytes) : undefined
			const batchTableBuffer = tableResult?.[0]
			if (tableResult?.[1] !== undefined) retiredBuffers.push(tableResult[1])
			const neededBitsetWords = Math.ceil(vocabulary / 32)
			const readouts: Array<{
				readonly row: number
				readonly selection: number | undefined
				readonly bitset: Uint32Array | undefined
				readonly bitsetOffset: number | undefined
				readonly byteOffset: number
				readonly byteLength: number
			}> = []
			let readoutBytes = 0
			let bitsetReadoutCount = 0
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const count = spanRows[index] ?? 0
				if (span === undefined || count === 0 || !span.readout) continue
				const sel = span.selection === undefined ? undefined : Math.min(span.selection, vocabulary)
				const bitset = sel !== undefined ? span.bitset : undefined
				const bitsetOffset =
					bitset === undefined ? undefined : bitsetReadoutCount * neededBitsetWords
				if (bitset !== undefined) bitsetReadoutCount += 1
				const byteLength = sel === undefined ? 4 * vocabulary : 8 * sel
				readouts.push({
					row: (rowOffsets[index] ?? 0) + count - 1,
					selection: sel,
					bitset,
					bitsetOffset,
					byteOffset: readoutBytes,
					byteLength,
				})
				readoutBytes += byteLength
			}
			const readoutCount = readouts.length
			const hasSelection = readouts.some((entry) => entry.selection !== undefined)
			const maxSelection = readouts.reduce((peak, entry) => Math.max(peak, entry.selection ?? 0), 0)
			const winnerElems = readouts.reduce((sum, entry) => sum + 2 * (entry.selection ?? 0), 0)
			const selectTailElems = hasSelection ? 256 * 2 * maxSelection + winnerElems : 0
			const selectTailBytes = hasSelection ? alignOffset(4 * selectTailElems, 16) : 0
			const kvReadbackBytes = spans.reduce(
				(sum, span, index) =>
					sum +
					((spanRows[index] ?? 0) > 0 && span.writeback !== false
						? attnCount * 2 * (spanRows[index] ?? 0) * kvRowBytes
						: 0),
				0,
			)
			const deltaReadbackBytes = spans.reduce(
				(sum, span, index) =>
					sum +
					((spanRows[index] ?? 0) > 0 && span.delta !== undefined && span.writeback !== false
						? deltaCount * deltaLayerBytes
						: 0),
				0,
			)
			const ledgerByte = readoutBytes + kvReadbackBytes + deltaReadbackBytes
			const [ledgerWindow] = this.#ledgerReadback()
			const rawReadBytes = ledgerByte + (ledgerWindow?.[1] ?? 0)
			const totalReadBytes = Math.max(4, rawReadBytes)
			const usableReadoutBudget = Math.max(
				4 * (dimension + vocabulary),
				Math.min(this.#limits.buffer, this.#limits.binding) - selectTailBytes,
			)
			const maxReadoutChunk =
				readoutCount <= 1
					? 1
					: Math.max(1, Math.floor(usableReadoutBudget / (4 * (dimension + vocabulary))))
			const readoutChunkCap = Math.min(readoutCount, maxReadoutChunk)
			const rotaryBytes = attnCount > 0 ? 4 * total * rotary : undefined
			const readoutBufBytes =
				readoutCount > 1
					? 4 * readoutChunkCap * (dimension + vocabulary) + selectTailBytes
					: undefined
			const bucketItems = architecture.moe === undefined ? 0 : total * architecture.moe.active
			const bucketTiles =
				architecture.moe === undefined ? 0 : Math.floor(bucketItems / 32) + architecture.moe.experts
			const bucketNeeded = alignOffset(Math.max(4 * (4 + 3 * bucketTiles + bucketItems), 16), 16)
			const bucketBytes =
				!this.#context.strict &&
				total >= 16 &&
				architecture.moe !== undefined &&
				architecture.moe.experts <= 256 &&
				bucketNeeded <= Math.min(this.#limits.buffer, this.#limits.binding)
					? bucketNeeded
					: undefined
			const hasImages = spans.some((span) =>
				span.entries.some((entry) => typeof entry !== 'number'),
			)
			const placed = hasImages
				? spans.map((span, index) => this.#placeImages(span.entries, 0, spanRows[index] ?? 0))
				: []
			const bitsetWordsTotal = bitsetReadoutCount * neededBitsetWords
			// One reservation covers every step buffer; a capacity hit on all of them skips the error scope pair.
			const reserved = await this.#reserveStepBuffers('step', 0, {
				scratchBytes: totalReadBytes,
				rotaryBytes,
				readoutBytes: readoutBufBytes,
				bucketBytes,
				multimodalBytes: hasImages ? 4 * total * dimension : undefined,
				bitsetWords: bitsetWordsTotal > 0 ? bitsetWordsTotal : undefined,
			})
			const staging = this.#reserved(reserved.scratch, 'scratch')
			const {
				rotary: rotaryOverride,
				readout: batchReadoutBuffer,
				bucket: expertBucketBuffer,
				multimodal,
				bitset: bitsetBuffer,
			} = reserved
			const packedBitsets =
				bitsetWordsTotal > 0 ? this.#reserveBitsetUpload(bitsetWordsTotal) : undefined
			if (packedBitsets !== undefined) {
				for (const entry of readouts) {
					if (entry.bitset !== undefined && entry.bitsetOffset !== undefined) {
						packedBitsets.set(entry.bitset.subarray(0, neededBitsetWords), entry.bitsetOffset)
					}
				}
			}
			const baseBuffers = this.#activeBuffers()
			const extraBuffers: GPUBuffer[] = []
			const extraIndex = new Map<GPUBuffer, number>()
			const rotaryBufIdx =
				rotaryOverride === undefined
					? -1
					: this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, rotaryOverride)
			const readoutBufIdx =
				batchReadoutBuffer === undefined
					? -1
					: this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, batchReadoutBuffer)
			const tableBufIdx =
				batchTableBuffer === undefined
					? -1
					: this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, batchTableBuffer)
			const bucketBufIdx =
				expertBucketBuffer === undefined
					? -1
					: this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, expertBucketBuffer)
			const bitsetBufIdx =
				bitsetBuffer === undefined
					? -1
					: this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, bitsetBuffer)
			for (const winIdx of activeAttnWindows) {
				const win = this.#batchAttnWindows[winIdx]
				if (win === undefined) continue
				for (const buf of win.buffers) {
					this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, buf)
				}
			}
			for (const winIdx of Array.from(usedDeltaWindows).toSorted((left, right) => left - right)) {
				const win = this.#batchDeltaWindows[winIdx]
				if (win === undefined) continue
				for (const buf of win.buffers) {
					this.#indexBuffer(baseBuffers.length, extraBuffers, extraIndex, buf)
				}
			}
			const buffers: readonly GPUBuffer[] = [...baseBuffers, ...extraBuffers]
			const attendPast = spans.reduce(
				(peak, span, index) =>
					(spanRows[index] ?? 0) > 0 ? Math.max(peak, span.past + (spanRows[index] ?? 0)) : peak,
				0,
			)
			const planBuffers = [staging, ...buffers]
			// A pure single-row decode step without writeback varies only `attend`'s `past` uniform.
			const cacheable =
				!hasImages &&
				singleSpanCount === total &&
				kvReadbackBytes === 0 &&
				deltaReadbackBytes === 0 &&
				(deltaCount === 0 || delta?.head === 128)
			const cached =
				cacheable &&
				this.#matchesPlan(
					total,
					activeAttnWindows,
					attnWindowRowCounts,
					activeDeltaWindows,
					deltaWindowRowCounts,
					readouts,
					ledgerWindow,
					planBuffers,
				)
					? this.#batchPlan
					: undefined
			const plan =
				cached === undefined
					? this.#buildBatchOps({
							spans,
							spanRows,
							rowOffsets,
							spanSlots,
							total,
							singleSpanCount,
							attendPast,
							placed,
							multimodal,
							activeAttnWindows,
							attnWindowSlots,
							attnHalfBytes,
							attnLayerBytes,
							activeDeltaWindows,
							deltaWindowSlots,
							deltaLayerBytes,
							tableBufIdx,
							attnTableSliceBytes,
							attnTableSliceStride,
							deltaTableBaseOffset,
							deltaTableSliceBytes,
							deltaTableSliceStride,
							bufferIndex: extraIndex,
							batchSlotFormat,
							kvRowBytes,
							readouts,
							bitsetBuffer,
							bitsetBufIdx,
							selectTailElems,
							maxSelection,
							readoutChunkCap,
							batchReadoutBuffer,
							readoutBufIdx,
							rotaryBufIdx,
							bucketBufIdx,
							staging,
							readoutBytes,
							kvReadbackBytes,
						})
					: undefined
			const ops =
				cached?.ops ??
				(await this.#bindBatchOps(
					[
						...(plan?.ops ?? []),
						...(ledgerWindow === undefined
							? []
							: [
									{
										op: 'copy',
										src: this.#stateBuffer,
										srcOff: ledgerWindow[0],
										dst: staging,
										dstOff: ledgerByte,
										bytes: ledgerWindow[1],
									} as const,
								]),
					],
					buffers,
				))
			if (cacheable && cached === undefined) {
				this.#batchPlan = {
					total,
					attnWindows: activeAttnWindows,
					attnWindowRows: attnWindowRowCounts,
					deltaWindows: activeDeltaWindows,
					deltaWindowRows: deltaWindowRowCounts,
					readouts: readouts.map((entry) => ({
						row: entry.row,
						selection: entry.selection,
						bitsetOffset: entry.bitsetOffset,
						byteOffset: entry.byteOffset,
						byteLength: entry.byteLength,
					})),
					ledger: ledgerWindow,
					buffers: planBuffers,
					ops,
				}
			}
			const packedTables =
				batchTableBuffer === undefined
					? undefined
					: this.#packBatchTables(
							spans,
							spanRows,
							rowOffsets,
							spanSlots,
							total,
							singleSpanCount,
							activeAttnWindows,
							attnWindowSlots,
							attnLayerBytes,
							attnTableSliceStride,
							activeDeltaWindows,
							deltaWindowSlots,
							deltaLayerBytes,
							deltaTableBaseOffset,
							deltaTableSliceStride,
							totalTableBytes,
						)
			check()
			checkDestroyed(this.#destroyed, 'The forward')
			const blocks = Math.max(1, Math.floor(this.#chunk / total))
			const parts = Math.ceil(this.#context.architecture.layers / blocks)
			const range = await this.#finishBatches(
				async (executions) => {
					const reads: Array<Promise<ArrayBuffer>> = []
					for (let part = 0; part < parts; part += 1) {
						await executions.at(-FORWARD_FLIGHT)
						this.#launch(check, executions, (batch) => {
							if (part === 0) {
								if (batchTableBuffer !== undefined && packedTables !== undefined) {
									batch.write({ buffer: batchTableBuffer, offset: 0 }, packedTables)
								}
								if (bitsetBuffer !== undefined && packedBitsets !== undefined) {
									batch.write({ buffer: bitsetBuffer }, packedBitsets)
								}
								this.#clearLedger(batch)
								this.#uploadBatchInputs(
									spans,
									spanRows,
									rowOffsets,
									total,
									placed,
									multimodal,
									rotaryOverride,
								)
							}
							const from = Math.floor((part * ops.length) / parts)
							const to = Math.floor(((part + 1) * ops.length) / parts)
							for (const item of ops.slice(from, to)) {
								if (item.op === 'copy') {
									if (item.bytes >= 4 && item.src !== item.dst) {
										batch.copy(
											{ buffer: item.src, offset: item.srcOff },
											{ buffer: item.dst, offset: item.dstOff },
											item.bytes,
										)
									}
									continue
								}
								if (item.patchPast) item.values.past = attendPast
								batch.encode(item.binding, item.values, item.groups)
							}
							if (part === parts - 1 && rawReadBytes >= 4) {
								reads.push(batch.read(staging, 0, rawReadBytes))
							}
						})
					}
					await Promise.all(executions)
					const [read] = await Promise.all(reads)
					return read ?? new ArrayBuffer(0)
				},
				(cause) => {
					if (isInferError(cause) && cause.code === 'ABORT') this.#dropBatchSlots(spanSlots)
					else this.#clearBatchSlots()
				},
			)
			const logits: Array<Float32Array<ArrayBuffer>> = readouts.map((entry) =>
				entry.selection !== undefined
					? new Float32Array(0)
					: new Float32Array(range.slice(entry.byteOffset, entry.byteOffset + entry.byteLength)),
			)
			const selections = hasSelection
				? readouts.map((entry) => {
						if (entry.selection === undefined) return undefined
						const unpacked = this.#unpackSelect(range, entry.selection, entry.byteOffset)
						return entry.bitset === undefined
							? unpacked
							: this.#rewriteDisallowed(unpacked, entry.bitset)
					})
				: undefined
			for (const kvRec of plan?.kvReadbacks ?? []) {
				const span = spans[kvRec.spanIndex]
				if (span === undefined) continue
				const pageBlock = span.pages[0]?.block ?? 1
				if (batchSlotFormat === 'Q8_0') {
					const kView = new Uint8Array(range, kvRec.keyByte, kvRec.count * q8RowBytes)
					const vView = new Uint8Array(range, kvRec.valByte, kvRec.count * q8RowBytes)
					for (let t = 0; t < kvRec.count; t += 1) {
						const pos = span.past + t
						const pageIdx = Math.floor(pos / pageBlock)
						const inPage = pos - pageIdx * pageBlock
						const page = span.pages[pageIdx]
						if (page === undefined) continue
						const kByte = (kvRec.attnRank * 2 * page.block + inPage) * page.stride
						const vByte = ((kvRec.attnRank * 2 + 1) * page.block + inPage) * page.stride
						new Uint8Array(page.buffer, kByte, q8RowBytes).set(
							kView.subarray(t * q8RowBytes, (t + 1) * q8RowBytes),
						)
						new Uint8Array(page.buffer, vByte, q8RowBytes).set(
							vView.subarray(t * q8RowBytes, (t + 1) * q8RowBytes),
						)
					}
					continue
				}
				if (batchSlotFormat === 'F16') {
					const kView = new Uint16Array(range, kvRec.keyByte, kvRec.count * spanWidth)
					const vView = new Uint16Array(range, kvRec.valByte, kvRec.count * spanWidth)
					for (let t = 0; t < kvRec.count; t += 1) {
						const pos = span.past + t
						const pageIdx = Math.floor(pos / pageBlock)
						const inPage = pos - pageIdx * pageBlock
						const page = span.pages[pageIdx]
						if (page === undefined) continue
						const kByte = (kvRec.attnRank * 2 * page.block + inPage) * page.stride
						const vByte = ((kvRec.attnRank * 2 + 1) * page.block + inPage) * page.stride
						new Uint16Array(page.buffer, kByte, spanWidth).set(
							kView.subarray(t * spanWidth, (t + 1) * spanWidth),
						)
						new Uint16Array(page.buffer, vByte, spanWidth).set(
							vView.subarray(t * spanWidth, (t + 1) * spanWidth),
						)
					}
					continue
				}
				const kView = new Float32Array(range, kvRec.keyByte, kvRec.count * spanWidth)
				const vView = new Float32Array(range, kvRec.valByte, kvRec.count * spanWidth)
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
			for (const deltaRec of plan?.deltaReadbacks ?? []) {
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
			const ledgerWords =
				ledgerWindow === undefined
					? undefined
					: new Uint32Array(range.slice(ledgerByte, ledgerByte + ledgerWindow[1]))
			if (ledgerWords !== undefined) {
				try {
					this.#settleLedger(ledgerWords)
				} catch (fault) {
					this.#clearBatchSlots()
					throw fault
				}
			}
			const commitBinding = this.#batchBindingKey()
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const count = spanRows[index] ?? 0
				const slot = spanSlots[index] ?? -1
				if (span === undefined || count === 0 || slot < 0) continue
				const nextPast = span.past + count
				const pageBlock = span.pages[0]?.block ?? 1
				const prefixPageCount = attnCount === 0 ? 0 : Math.ceil(span.past / pageBlock)
				const nextPageCount = attnCount === 0 ? 0 : Math.ceil(nextPast / pageBlock)
				const nextPageIds =
					nextPageCount === prefixPageCount
						? (prefixPageIds[index] ?? [])
						: span.pages.slice(0, nextPageCount).map((page) => page.id)
				const prevDirty = this.#batchSlots[slot]?.dirty ?? false
				const wasHit = assignment.reusedHit[index] ?? false
				const nextDirty = span.writeback === false || (wasHit && prevDirty)
				this.#batchClock += 1
				this.#batchSlots[slot] = {
					binding: commitBinding,
					pageIds: nextPageIds,
					past: nextPast,
					lastUsed: this.#batchClock,
					dirty: nextDirty,
					...(deltaCount > 0 && span.delta !== undefined ? { delta: span.delta } : {}),
				}
				if (deltaCount > 0 && span.delta !== undefined) {
					// A writeback rewrites `span.delta`; a skipped writeback keeps the step's stamp.
					this.#batchDeltaSlots.set(span.delta, {
						binding: commitBinding,
						slot,
						past: nextPast,
						stamp:
							span.writeback === false
								? (stamps[index] ?? computeDeltaStamp(span.delta))
								: computeDeltaStamp(span.delta),
					})
				}
			}
			check()
			return selections === undefined ? { logits } : { logits, selections }
		} finally {
			if (retiredBuffers.length > 0) {
				await this.#device.queue.onSubmittedWorkDone().catch(() => undefined)
				for (const retired of retiredBuffers) retired.destroy()
			}
		}
	}

	/** Releases all internal device buffers and destroys an owned WebGPU device (leaving a borrowed device open); every later command rejects and a second call does nothing. */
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
		this.#resolvedStatements.clear()
		this.#invalidateDecodePlans()
		this.#bitsetUpload = undefined
		this.#vramDelta = undefined
		this.#clearBatchSlots()
		this.#scratchBuffer?.destroy()
		this.#scratchBuffer = undefined
		this.#scratchCapacity = 0
		this.#unrollBuffer?.destroy()
		this.#unrollBuffer = undefined
		this.#maskBuffer?.destroy()
		this.#maskBuffer = undefined
		this.#maskBinding = undefined
		this.#bitsetBuffer?.destroy()
		this.#bitsetBuffer = undefined
		this.#bitsetBinding = undefined
		this.#deltaSnapshotBuffer?.destroy()
		this.#deltaSnapshotBuffer = undefined
		this.#deltaSnapshotBytes = 0
		for (const win of this.#batchAttnWindows) {
			for (const buffer of win.buffers) buffer.destroy()
		}
		this.#batchAttnWindows.length = 0
		for (const win of this.#batchDeltaWindows) {
			for (const buffer of win.buffers) buffer.destroy()
		}
		this.#batchDeltaWindows.length = 0
		this.#batchAttnWindowSlots = 0
		this.#batchDeltaWindowSlots = 0
		this.#batchAttnLayerBytes = 0
		this.#batchDeltaLayerBytes = 0
		this.#batchTableBuffer?.destroy()
		this.#batchTableBuffer = undefined
		this.#batchTableCapacity = 0
		this.#batchSlotCapacity = 0
		this.#batchSlotFormat = 'F32'
		this.#batchReadoutBuffer?.destroy()
		this.#batchReadoutBuffer = undefined
		this.#batchReadoutCapacity = 0
		this.#batchTokenIds = new Uint32Array(0)
		this.#batchRotaryAngles = new Float32Array(0)
		this.#batchTable = new Uint32Array(0)
		const adapterBuffers = new Set<GPUBuffer>()
		for (const entry of this.#adapterPool.values()) adapterBuffers.add(entry.buffer)
		if (this.#adapterBuffer !== undefined) adapterBuffers.add(this.#adapterBuffer)
		for (const buffer of adapterBuffers) buffer.destroy()
		this.#adapterPool.clear()
		this.#adapterBuffer = undefined
		this.#fusedAdapter = undefined
		this.#adapterDigest = undefined
		this.#adapter = undefined
		this.#sectionBuffer?.destroy()
		this.#sectionBuffer = undefined
		this.#sectionLayout = undefined
		this.#patch = undefined
		this.#roundBuffer?.destroy()
		this.#roundBuffer = undefined
		this.#roundCapacityRows = 0
		this.#expertBucketBuffer?.destroy()
		this.#expertBucketBuffer = undefined
		this.#expertBucketCapacity = 0
		this.#rotaryOverrideBuffer?.destroy()
		this.#rotaryOverrideBuffer = undefined
		this.#multimodalBuffer?.destroy()
		this.#multimodalBuffer = undefined
		this.#multimodalCapacity = 0
		this.#scoreAccumBuffer?.destroy()
		this.#scoreAccumBuffer = undefined
		this.#scoreTokenBuffer?.destroy()
		this.#scoreTokenBuffer = undefined
		this.#stateBuffer.destroy()
		for (const buffer of this.#weightBuffers) buffer.destroy()
		for (const buffer of this.#cacheBuffers) buffer.destroy()
		this.#singleTableBuffer?.destroy()
		if (this.#ownsDevice) {
			this.#device.destroy()
		}
	}

	// Fills the buffers the constructor made: every weight bank, then the first adapter and section,
	// reporting the running count after each segment the device takes.
	async #fill(
		memory: Uint8Array,
		input: PassPlanInput,
		overlays: ReadonlyArray<
			readonly [name: string, buffer: GPUBuffer, size: number, writes: Iterable<PassWrite>]
		>,
		progress?: (bytes: number, size: number) => void,
	): Promise<void> {
		const size =
			this.#banks.reduce((sum, { start, end }) => sum + alignOffset(end - start, 4), 0) +
			overlays.reduce((sum, [, , overlayBytes]) => sum + overlayBytes, 0)
		const fills = [
			...this.#banks.map((bank, index) => ({
				name: `weight bank ${index}`,
				buffer: this.#weightBuffers[index],
				writes: streamPassWeights(memory, input, bank),
			})),
			...overlays.map(([name, buffer, , writes]) => ({
				name: `the ${name} weights`,
				buffer,
				writes,
			})),
		]
		const sent = { bytes: 0 }
		for (const { name, buffer, writes } of fills) {
			if (this.#destroyed) return
			if (buffer === undefined) continue
			const refusal = await this.#transfer(this.#split(buffer, writes), (bytes) => {
				sent.bytes += bytes
				progress?.(sent.bytes, size)
			})
			if (refusal === undefined) continue
			throw new InferError(`The graphics device refused ${name}: ${refusal.error.message}`, {
				code: 'DEVICE',
				cause: refusal.error,
			})
		}
	}

	// Aims each write at `buffer`, cut into pieces of at most `UPLOAD_CHUNK` bytes.
	*#split(
		buffer: GPUBuffer,
		writes: Iterable<PassWrite>,
	): Generator<readonly [buffer: GPUBuffer, write: PassWrite]> {
		for (const { offset, bytes } of writes) {
			for (let at = 0; at < bytes.byteLength; at += UPLOAD_CHUNK) {
				yield [buffer, { offset: offset + at, bytes: bytes.subarray(at, at + UPLOAD_CHUNK) }]
			}
		}
	}

	// Applies the writes in order and waits for the device before each `UPLOAD_CHUNK` of bytes would
	// pass, so the device's staging memory stays bounded. Returns the first refusal, and stops where
	// the forward is destroyed. `report` receives the byte count of each segment the device took.
	async #transfer(
		entries: Iterable<readonly [buffer: GPUBuffer, write: PassWrite]>,
		report?: (bytes: number) => void,
	): Promise<{ readonly oom: boolean; readonly error: GPUError } | undefined> {
		const segment: Array<readonly [buffer: GPUBuffer, write: PassWrite]> = []
		const cursor = { bytes: 0 }
		for (const entry of entries) {
			const size = entry[1].bytes.byteLength
			if (segment.length > 0 && cursor.bytes + size > UPLOAD_CHUNK) {
				const refusal = await this.#flush(segment)
				if (refusal !== undefined || this.#destroyed) return refusal
				report?.(cursor.bytes)
				if (this.#destroyed) return undefined
				segment.length = 0
				cursor.bytes = 0
			}
			segment.push(entry)
			cursor.bytes += size
		}
		if (segment.length === 0) return undefined
		const refusal = await this.#flush(segment)
		if (refusal === undefined && !this.#destroyed) report?.(cursor.bytes)
		return refusal
	}

	// Queues one segment of writes and waits for the device to take them. The error scopes open and
	// close with no await between, because every caller of the device shares one scope stack.
	async #flush(
		segment: ReadonlyArray<readonly [buffer: GPUBuffer, write: PassWrite]>,
	): Promise<{ readonly oom: boolean; readonly error: GPUError } | undefined> {
		const device = this.#device
		const scoped =
			typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function'
		if (scoped) {
			device.pushErrorScope('out-of-memory')
			device.pushErrorScope('validation')
		}
		for (const [buffer, { offset, bytes }] of segment) {
			device.queue.writeBuffer(buffer, offset, bytes)
		}
		const scopes = scoped ? [device.popErrorScope(), device.popErrorScope()] : []
		const [[invalid = null, exhausted = null]] = await Promise.all([
			Promise.all(scopes),
			typeof device.queue.onSubmittedWorkDone === 'function'
				? device.queue.onSubmittedWorkDone()
				: undefined,
		])
		const error = invalid ?? exhausted
		return error === null ? undefined : { oom: invalid === null, error }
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
			lookahead: this.#pager !== undefined,
			...(this.#adapter === undefined ? {} : { adapter: this.#adapter }),
			...(this.#patch === undefined ? {} : { patch: this.#patch }),
			...(this.#cap === undefined ? {} : { cap: this.#cap }),
			...(this.#cacheFormat === 'F32' ? {} : { cache: this.#cacheFormat }),
		}
	}

	// Returns the active buffer index for the full-rank section buffer when bound.
	#sectionBufferIndex(): number {
		const hasActiveAdapter =
			this.#adapter !== undefined && this.#adapter.scale !== 0 && this.#adapterBuffer !== undefined
		return (
			1 +
			this.#weightBuffers.length +
			this.#cacheBuffers.length +
			(this.#singleTableBuffer === undefined ? 0 : 1) +
			(hasActiveAdapter ? 1 : 0)
		)
	}

	// Builds the live ordered device buffer array matching `planPasses` and optional override buffers.
	#activeBuffers(
		rotaryOverride?: GPUBuffer,
		expertBucket?: GPUBuffer,
		bitsetBuffer?: GPUBuffer,
	): readonly GPUBuffer[] {
		const hasActiveAdapter =
			this.#adapter !== undefined && this.#adapter.scale !== 0 && this.#adapterBuffer !== undefined
		return [
			this.#stateBuffer,
			...this.#weightBuffers,
			...this.#cacheBuffers,
			...(this.#singleTableBuffer === undefined ? [] : [this.#singleTableBuffer]),
			...(hasActiveAdapter && this.#adapterBuffer !== undefined ? [this.#adapterBuffer] : []),
			...(this.#sectionBuffer === undefined ? [] : [this.#sectionBuffer]),
			...(rotaryOverride === undefined ? [] : [rotaryOverride]),
			...(expertBucket === undefined ? [] : [expertBucket]),
			...(bitsetBuffer === undefined ? [] : [bitsetBuffer]),
		]
	}

	// Writes the single-sequence descriptor table `[0, 4, 4 + 2 * count, 0, 0, past, ...]` for
	// `copy.slots*` and `attend.slots*` when single-sequence `cache` is `'F16'` or `'Q8_0'`.
	#writeSingleTable(batch: WGSLBatchInterface, past: number, count: number): void {
		const tableBuffer = this.#singleTableBuffer
		if (tableBuffer === undefined || count <= 0) return
		const words = this.#singleTableWords
		words[0] = 0
		words[1] = 4
		words[2] = 4 + 2 * count
		words[3] = 0
		for (let row = 0; row < count; row += 1) {
			words[4 + 2 * row] = 0
			words[4 + 2 * row + 1] = past + row
		}
		batch.write({ buffer: tableBuffer, offset: 0 }, words.subarray(0, 4 + 2 * count))
	}

	// Resolves final RMSNorm gain byte offset and buffer index, honoring active `Section` overrides.
	#resolveOutputNorm(): readonly [offset: number, buffer: number] {
		const patched = this.#sectionLayout?.entries.get('top:output_norm')
		if (patched !== undefined && this.#sectionBuffer !== undefined) {
			return [patched.offset, this.#sectionBufferIndex()]
		}
		return resolvePassBank(this.#banks, this.#weights.norm)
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
		const [localOffset, buffer] = resolvePassBank(this.#banks, baseMatrix.offset)
		return [{ ...baseMatrix, offset: localOffset }, buffer]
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

	// Builds the final RMSNorm pass reading the last row of a `lastCount`-row forward pass.
	#buildOutputNormPass(lastCount: number): PassDispatch {
		const { dimension, epsilon } = this.#context.architecture
		const { residual, normed } = this.#stateLayout
		const state = this.#state()
		const [normOffset, normBuffer] = this.#resolveOutputNorm()
		return buildNormalizePass(this.#limits, state, normOffset, {
			width: dimension,
			epsilon,
			count: 1,
			heads: 1,
			source: {
				offset: residual + (lastCount - 1) * dimension,
				stride: dimension,
				pitch: dimension,
			},
			destination: { offset: normed, stride: dimension, pitch: dimension },
			...(normBuffer === 1 ? {} : { buffer: normBuffer }),
		})
	}

	// Builds bitset-sparse LM-head readout passes skipping all-disallowed 8-row workgroups and rows.
	#buildBitsetReadoutPasses(
		bitsetBuffer: GPUBuffer,
		bitsetBufferIndex: number,
	): readonly PassDispatch[] | undefined {
		const { architecture, strict } = this.#context
		if (strict || resolveArchitectureScales(architecture).logit !== 1) return undefined
		const { dimension, vocabulary } = architecture
		const { normed, logits } = this.#stateLayout
		const state = this.#state()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		const multiplyPasses = buildMultiplyPasses(this.#limits, state, readoutMatrix, {
			columns: dimension,
			count: 1,
			source: normed,
			destination: { offset: logits, stride: vocabulary },
			...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
		})
		for (const pass of multiplyPasses) {
			if (
				!matchesPassAlignment(
					readoutMatrix.format,
					pass.parameters[0] ?? 0,
					pass.parameters[1] ?? 0,
					pass.parameters[3] ?? 0,
				)
			) {
				return undefined
			}
		}
		const bitsetBinding: PassBinding = {
			buffer: bitsetBufferIndex,
			offset: 0,
			size: bitsetBuffer.size,
		}
		return multiplyPasses.map((pass): PassDispatch => ({
			program: 'multiplyBitset',
			format: readoutMatrix.format,
			bindings: [...pass.bindings, bitsetBinding],
			groups: pass.groups,
			parameters: [
				pass.parameters[0] ?? 0,
				pass.parameters[1] ?? 0,
				pass.parameters[2] ?? 0,
				pass.parameters[3] ?? 0,
				pass.parameters[4] ?? 0,
				pass.parameters[5] ?? 0,
				(pass.parameters[5] ?? 0) - logits,
				1,
				0,
			],
		}))
	}

	// Builds final RMSNorm + readout multiply passes for the last row of a `lastCount`-row pass.
	#buildReadoutPasses(lastCount: number): readonly PassDispatch[] {
		const { dimension, vocabulary } = this.#context.architecture
		const { normed, logits } = this.#stateLayout
		const state = this.#state()
		const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
		return [
			this.#buildOutputNormPass(lastCount),
			...buildMultiplyPasses(this.#limits, state, readoutMatrix, {
				columns: dimension,
				count: 1,
				source: normed,
				destination: { offset: logits, stride: vocabulary },
				...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
			}),
			...this.#logitPasses(state, logits, 1, vocabulary),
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

	// Clears the expert ledger on an open batch before a forward's first pass, where the base routes experts.
	#clearLedger(batch: WGSLBatchInterface): void {
		const scratch = this.#stateLayout.experts
		const length = computeLedgerLength(this.#context.architecture)
		if (scratch === undefined || length === 0) return
		batch.clear(this.#stateBuffer, 4 * scratch.ledger, 4 * length)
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

	// Reads back the expert ledger's words beside a forward's readbacks, where the base routes experts.
	#ledgerReadback(): ReadonlyArray<readonly [byteOffset: number, byteLength: number]> {
		const scratch = this.#stateLayout.experts
		const length = computeLedgerLength(this.#context.architecture)
		return scratch === undefined || length === 0 ? [] : [[4 * scratch.ledger, 4 * length]]
	}

	// Plans chunked steps over `[from, to)` for token-only or multimodal image-embedding sequences.
	// A multimodal step runs every planned pass, its `embed` stage over token 0 at each image row, and
	// carries the image rows the launch copies over the stage's output before block 0.
	#planSequence(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		keepRound = false,
	): {
		readonly steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly past?: number
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly spans: readonly number[]
			readonly keepDeltaRound?: boolean
		}>
		readonly lastCount: number
	} {
		const { layers, rotary } = this.#context.architecture
		const hasImages = sequence.some((entry) => typeof entry !== 'number')
		if (!hasImages) this.#ensureRotaryDevice(to)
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
				return { ids: tokenIds, past: start, passes, spans, keepDeltaRound: keepRound }
			}
			const { ids, images } = this.#placeImages(sequence, start, end)
			const rotarySlice = this.#buildMultimodalRotary(sequence, start, end)
			const rotated = passes.map((pass): PassDispatch => {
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
				ids,
				past: start,
				images,
				rotarySlice,
				passes: rotated,
				spans,
				keepDeltaRound: keepRound,
			}
		})
		const lastCount = to - (rows.at(-1)?.[0] ?? from)
		return { steps, lastCount }
	}

	// Places a multimodal `[from, to)` slice's rows: each text row's token id, token 0 at each image
	// row for the `embed` stage to read in range, and each image's rows in the slice as a view of its
	// values at its row from `from`.
	#placeImages(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
	): {
		readonly ids: readonly number[]
		readonly images: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
	} {
		const { dimension } = this.#context.architecture
		const ids = Array.from({ length: to - from }, () => 0)
		const images: Array<{ readonly row: number; readonly values: Float32Array }> = []
		let cursor = 0
		for (let index = 0; index < sequence.length; index += 1) {
			if (cursor >= to) break
			const entry = sequence[index]
			if (entry === undefined) continue
			if (typeof entry === 'number') {
				if (cursor >= from) ids[cursor - from] = entry
				cursor += 1
				continue
			}
			const rows = entry.grid.columns * entry.grid.rows
			const first = Math.max(cursor, from)
			const last = Math.min(cursor + rows, to)
			if (last > first) {
				const values = entry.values.subarray(
					(first - cursor) * dimension,
					(last - cursor) * dimension,
				)
				images.push({ row: first - from, values })
			}
			cursor += rows
		}
		return { ids, images }
	}

	// Counts each submission's passes for a step of `count` rows; a step carrying image rows runs its
	// `embed` stage as a submission of its own, so no fusion crosses the copy of the image rows.
	#submissions(
		step: {
			readonly spans: readonly number[]
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
		},
		count: number,
	): readonly number[] {
		const { spans, images } = step
		if (images === undefined) return computePassSubmissions(spans, count, this.#chunk)
		const [embedSpan = 0, ...blockSpans] = spans
		return [embedSpan, ...computePassSubmissions([0, ...blockSpans], count, this.#chunk)]
	}

	// Writes a step's image rows into the multimodal buffer at their row offsets.
	#writeImages(
		batch: WGSLBatchInterface,
		buffer: GPUBuffer,
		images: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>,
	): void {
		const { dimension } = this.#context.architecture
		for (const { row, values } of images) {
			if (values.byteLength >= 4) {
				batch.write({ buffer, offset: 4 * row * dimension }, values)
			}
		}
	}

	// Copies a step's image rows from the multimodal buffer over the residual rows the `embed` stage
	// wrote, so the image rows enter block 0 as their caller's values, unscaled.
	#copyImages(
		batch: WGSLBatchInterface,
		buffer: GPUBuffer,
		images: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>,
	): void {
		const { dimension } = this.#context.architecture
		const { residual } = this.#stateLayout
		const state = this.#stateBuffer
		for (const { row, values } of images) {
			if (values.byteLength >= 4) {
				batch.copy(
					{ buffer, offset: 4 * row * dimension },
					{ buffer: state, offset: 4 * (residual + row * dimension) },
					values.byteLength,
				)
			}
		}
	}

	// Grows the host `Float64` rotary table lazily in power-of-two chunks up to `context.limit`
	// with 0-ULP identical `Math.cos`/`Math.sin` values.
	#ensureRotaryTable(needed: number): void {
		const { architecture, limit } = this.#context
		const { theta, rotary } = architecture
		if (rotary <= 0) return
		const current = this.#rotaryTable.length / rotary
		if (needed <= current) return
		const target = Math.min(limit, Math.max(2048, 2 ** Math.ceil(Math.log2(Math.max(1, needed)))))
		if (target <= current) return
		const half = rotary / 2
		const divisors = Float64Array.from({ length: half }, (_, pair) =>
			Math.pow(theta, (2 * pair) / rotary),
		)
		const next = new Float64Array(target * rotary)
		if (current > 0) next.set(this.#rotaryTable)
		for (let position = current; position < target; position += 1) {
			const base = position * rotary
			for (let pair = 0; pair < half; pair += 1) {
				const angle = position / (divisors[pair] ?? 1)
				next[base + 2 * pair] = Math.cos(angle)
				next[base + 2 * pair + 1] = Math.sin(angle)
			}
		}
		this.#rotaryTable = next
	}

	// Lazily grows and uploads newly needed rotary rows to the device rotary table buffer in
	// power-of-two chunks up to `context.limit`, handling both inline bank tail and spill buffers.
	#ensureRotaryDevice(needed: number): void {
		const { architecture, limit } = this.#context
		const { rotary } = architecture
		if (rotary <= 0 || !this.#weights.blocks.some((block) => block.mixer === 'attention')) {
			return
		}
		if (needed <= this.#rotaryDeviceRows) return
		const target = Math.min(limit, Math.max(2048, 2 ** Math.ceil(Math.log2(Math.max(1, needed)))))
		if (target <= this.#rotaryDeviceRows) return
		this.#ensureRotaryTable(target)
		const placement = this.#rotary
		const rotaryBuf =
			placement === undefined ? undefined : this.#weightBuffers[placement.buffer - 1]
		if (placement === undefined || rotaryBuf === undefined) return
		const pairs = rotary / 2
		const table = this.#rotaryTable
		const axes = this.#rotaryAxes
		const startRow = this.#rotaryDeviceRows
		const rows = target - startRow
		const slice = new Float32Array(rows * rotary)
		for (let r = 0; r < rows; r += 1) {
			const slot = startRow + r
			for (let pair = 0; pair < pairs; pair += 1) {
				const axis = axes[pair] ?? 3
				const value = axis === 3 ? 0 : slot
				const src = 2 * (value * pairs + pair)
				const dst = 2 * (r * pairs + pair)
				slice[dst] = table[src] ?? 0
				slice[dst + 1] = table[src + 1] ?? 0
			}
		}
		this.#device.queue.writeBuffer(rotaryBuf, placement.offset + startRow * rotary * 4, slice)
		this.#rotaryDeviceRows = target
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
		const maxCoord =
			positions === undefined
				? to - 1
				: positions.reduce((best, pos) => Math.max(best, pos[0] ?? 0, pos[1] ?? 0, pos[2] ?? 0), 0)
		this.#ensureRotaryTable(maxCoord + 1)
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

	// Lists attention block cache slices in layer order.
	#attentionCaches(): readonly PassAttentionCache[] {
		return this.#cachePlan.blocks.flatMap((block) => (block.mixer === 'attention' ? [block] : []))
	}

	// Lists delta block cache slices in layer order.
	#deltaCaches(): readonly PassDeltaCache[] {
		return this.#cachePlan.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
	}

	// Builds the whole-slice binding of one block's cache slice.
	#cacheBinding(block: PassBinding): PassBinding {
		return { buffer: block.buffer, offset: block.offset, size: block.size }
	}

	// Resolves the device buffer that holds one block's cache slice.
	#cacheBuffer(block: PassBinding): GPUBuffer {
		const buffer = this.#cacheBuffers[block.buffer - 1 - this.#weightBuffers.length]
		if (buffer === undefined) {
			throw new InferError(`A graphics forward holds no cache buffer ${block.buffer}.`, {
				code: 'DEVICE',
				context: { buffer: block.buffer, buffers: this.#cacheBuffers.length },
			})
		}
		return buffer
	}

	// Yields a `DeltaState`'s windows and matrices as writes to the delta blocks' cache slices.
	*#deltaWrites(state: DeltaState): Generator<readonly [buffer: GPUBuffer, write: PassWrite]> {
		for (const [index, block] of this.#deltaCaches().entries()) {
			const window = state.windows[index] ?? new Float32Array(0)
			const matrix = state.matrices[index] ?? new Float32Array(0)
			yield* this.#split(this.#cacheBuffer(block), [
				{
					offset: block.offset + 4 * block.window,
					bytes: new Uint8Array(window.buffer, window.byteOffset, window.byteLength),
				},
				{
					offset: block.offset + 4 * block.matrix,
					bytes: new Uint8Array(matrix.buffer, matrix.byteOffset, matrix.byteLength),
				},
			])
		}
	}

	// Builds the state's binding, which every pass binds whole first.
	#state(): PassBinding {
		return { buffer: 0, offset: 0, size: this.#stateLayout.length }
	}

	// Allocates buffers inside one awaited error scope pair and destroys every buffer `allocate` tracked
	// when the callback throws or the device refuses the allocation, so a failed growth leaves nothing staged.
	async #allocateScoped<T>(
		stage: string,
		dispatches: number,
		allocate: (track: (buffer: GPUBuffer) => GPUBuffer) => T,
	): Promise<T> {
		const staged: GPUBuffer[] = []
		try {
			return await this.#scoped(stage, dispatches, () =>
				allocate((buffer) => {
					staged.push(buffer)
					return buffer
				}),
			)
		} catch (cause) {
			for (const buffer of staged) buffer.destroy()
			throw cause
		}
	}

	// Ensures optional lazy buffers for GPU `score` strip-mined loss accumulation, committing each grown
	// buffer and retiring its predecessor only after the awaited allocation scope resolves cleanly.
	async #ensureScoreBuffers(accumBytes: number, tokenBytes: number): Promise<void> {
		const aNeed = alignOffset(Math.max(accumBytes, 16), 16)
		const tNeed = alignOffset(Math.max(tokenBytes, 16), 16)
		const needAccum = this.#scoreAccumBuffer === undefined || aNeed > this.#scoreAccumCapacity
		const needToken = this.#scoreTokenBuffer === undefined || tNeed > this.#scoreTokenCapacity
		if (!needAccum && !needToken) return
		const grown = await this.#allocateScoped('score', 0, (track) => ({
			accum: needAccum ? track(createPassBuffer(this.#device, aNeed)) : undefined,
			token: needToken ? track(createPassBuffer(this.#device, tNeed)) : undefined,
		}))
		if (grown.accum !== undefined) {
			const previousAccum = this.#scoreAccumBuffer
			this.#scoreAccumBuffer = grown.accum
			this.#scoreAccumCapacity = aNeed
			previousAccum?.destroy()
		}
		if (grown.token !== undefined) {
			const previousToken = this.#scoreTokenBuffer
			this.#scoreTokenBuffer = grown.token
			this.#scoreTokenCapacity = tNeed
			previousToken?.destroy()
		}
	}

	// Refuses with DEVICE when a reservation that named a buffer returned none.
	#reserved(buffer: GPUBuffer | undefined, name: string): GPUBuffer {
		if (buffer === undefined) {
			throw new InferError(`A graphics forward step reserved no ${name} buffer.`, {
				code: 'DEVICE',
				context: { buffer: name },
			})
		}
		return buffer
	}

	// Reserves the step buffers `needs` names: validates every requested size against the device limits
	// before any allocation, returns the live buffers untouched on a capacity hit, and otherwise
	// allocates only the buffers that must grow inside one awaited error scope pair. The grown buffers
	// commit and their predecessors retire only after that scope resolves cleanly, so a refused
	// allocation leaves every live buffer in place.
	async #reserveStepBuffers(
		stage: string,
		dispatches: number,
		needs: {
			readonly scratchBytes?: number | undefined
			readonly rotaryBytes?: number | undefined
			readonly readoutBytes?: number | undefined
			readonly bucketBytes?: number | undefined
			readonly multimodalBytes?: number | undefined
			readonly roundRows?: number | undefined
			readonly deltaSnapshotBytes?: number | undefined
			readonly bitsetWords?: number | undefined
		},
	): Promise<{
		readonly scratch: GPUBuffer | undefined
		readonly rotary: GPUBuffer | undefined
		readonly readout: GPUBuffer | undefined
		readonly bucket: GPUBuffer | undefined
		readonly multimodal: GPUBuffer | undefined
		readonly round: GPUBuffer | undefined
		readonly snapshot: GPUBuffer | undefined
		readonly bitset: GPUBuffer | undefined
	}> {
		const { buffer: bufferLimit, binding: bindingLimit } = this.#limits
		const { delta } = this.#context.architecture
		const deltaCount = this.#deltaCaches().length
		const scratch =
			needs.scratchBytes === undefined
				? undefined
				: alignOffset(Math.max(needs.scratchBytes, 16), 16)
		const rotary =
			needs.rotaryBytes === undefined ? undefined : alignOffset(Math.max(needs.rotaryBytes, 16), 16)
		const readout =
			needs.readoutBytes === undefined
				? undefined
				: alignOffset(Math.max(needs.readoutBytes, 16), 16)
		const bucket =
			needs.bucketBytes === undefined ? undefined : alignOffset(Math.max(needs.bucketBytes, 16), 16)
		const multimodal =
			needs.multimodalBytes === undefined
				? undefined
				: alignOffset(Math.max(needs.multimodalBytes, 16), 16)
		const snapshot =
			needs.deltaSnapshotBytes === undefined
				? undefined
				: alignOffset(Math.max(needs.deltaSnapshotBytes, 16), 16)
		const bitset =
			needs.bitsetWords === undefined
				? undefined
				: 2 ** Math.ceil(Math.log2(Math.max(256, 4 * needs.bitsetWords)))
		const rows =
			needs.roundRows !== undefined && delta !== undefined && deltaCount > 0
				? Math.max(3, needs.roundRows)
				: undefined
		const roundBytes =
			rows === undefined || delta === undefined
				? undefined
				: 4 * deltaCount * rows * computeDeltaProjection(delta)
		if (scratch !== undefined && scratch > bufferLimit) {
			throw new InferError(
				`A graphics forward scratch buffer of ${scratch} bytes passes the device's buffer limit of ${bufferLimit}.`,
				{ code: 'DEVICE', context: { bytes: scratch, buffer: bufferLimit } },
			)
		}
		if (readout !== undefined && (readout > bufferLimit || readout > bindingLimit)) {
			throw new InferError(
				`A graphics forward batch readout buffer of ${readout} bytes passes the device's limits of ${bufferLimit} and ${bindingLimit}.`,
				{
					code: 'DEVICE',
					context: { bytes: readout, buffer: bufferLimit, binding: bindingLimit },
				},
			)
		}
		if (bucket !== undefined && (bucket > bufferLimit || bucket > bindingLimit)) {
			throw new InferError(
				`A graphics forward expert bucket buffer of ${bucket} bytes passes the device's limits of ${bufferLimit} and ${bindingLimit}.`,
				{
					code: 'DEVICE',
					context: { bytes: bucket, buffer: bufferLimit, binding: bindingLimit },
				},
			)
		}
		if (roundBytes !== undefined && roundBytes > bufferLimit) {
			throw new InferError(
				`A graphics forward verification round buffer of ${roundBytes} bytes passes the device's buffer limit of ${bufferLimit}.`,
				{ code: 'DEVICE', context: { bytes: roundBytes, buffer: bufferLimit } },
			)
		}
		if (snapshot !== undefined && snapshot > bufferLimit) {
			throw new InferError(
				`A graphics forward delta snapshot buffer of ${snapshot} bytes passes the device's buffer limit of ${bufferLimit}.`,
				{ code: 'DEVICE', context: { bytes: snapshot, buffer: bufferLimit } },
			)
		}
		if (bitset !== undefined && (bitset > bufferLimit || bitset > bindingLimit)) {
			throw new InferError(
				`A graphics forward bitset buffer of ${bitset} bytes passes the device's limits of ${bufferLimit} and ${bindingLimit}.`,
				{
					code: 'DEVICE',
					context: { bytes: bitset, buffer: bufferLimit, binding: bindingLimit },
				},
			)
		}
		const grow = {
			scratch:
				scratch !== undefined &&
				(this.#scratchBuffer === undefined || scratch > this.#scratchCapacity)
					? scratch
					: undefined,
			rotary:
				rotary !== undefined &&
				(this.#rotaryOverrideBuffer === undefined || rotary > this.#rotaryOverrideCapacity)
					? rotary
					: undefined,
			readout:
				readout !== undefined &&
				(this.#batchReadoutBuffer === undefined || readout > this.#batchReadoutCapacity)
					? readout
					: undefined,
			bucket:
				bucket !== undefined &&
				(this.#expertBucketBuffer === undefined || bucket > this.#expertBucketCapacity)
					? bucket
					: undefined,
			multimodal:
				multimodal !== undefined &&
				(this.#multimodalBuffer === undefined || multimodal > this.#multimodalCapacity)
					? multimodal
					: undefined,
			round:
				rows !== undefined && (this.#roundBuffer === undefined || rows > this.#roundCapacityRows)
					? roundBytes
					: undefined,
			snapshot:
				snapshot !== undefined &&
				(this.#deltaSnapshotBuffer === undefined || snapshot > this.#deltaSnapshotBytes)
					? snapshot
					: undefined,
			bitset:
				bitset !== undefined &&
				(this.#bitsetBuffer === undefined || this.#bitsetBuffer.size < bitset)
					? bitset
					: undefined,
		}
		if (Object.values(grow).some((bytes) => bytes !== undefined)) {
			const grown = await this.#allocateScoped(stage, dispatches, (track) => ({
				scratch:
					grow.scratch === undefined
						? undefined
						: track(
								this.#device.createBuffer({
									size: grow.scratch,
									usage: WGSL_USAGE.source | WGSL_USAGE.destination,
								}),
							),
				rotary:
					grow.rotary === undefined
						? undefined
						: track(createPassBuffer(this.#device, grow.rotary)),
				readout:
					grow.readout === undefined
						? undefined
						: track(createPassBuffer(this.#device, grow.readout)),
				bucket:
					grow.bucket === undefined
						? undefined
						: track(createPassBuffer(this.#device, grow.bucket)),
				multimodal:
					grow.multimodal === undefined
						? undefined
						: track(createPassBuffer(this.#device, grow.multimodal)),
				round:
					grow.round === undefined ? undefined : track(createPassBuffer(this.#device, grow.round)),
				snapshot:
					grow.snapshot === undefined
						? undefined
						: track(
								this.#device.createBuffer({
									size: grow.snapshot,
									usage: WGSL_USAGE.source | WGSL_USAGE.destination,
								}),
							),
				bitset:
					grow.bitset === undefined
						? undefined
						: track(createPassBuffer(this.#device, grow.bitset)),
			}))
			const retired: Array<GPUBuffer | undefined> = []
			if (grown.scratch !== undefined && grow.scratch !== undefined) {
				retired.push(this.#scratchBuffer)
				this.#scratchBuffer = grown.scratch
				this.#scratchCapacity = grow.scratch
			}
			if (grown.rotary !== undefined && grow.rotary !== undefined) {
				retired.push(this.#rotaryOverrideBuffer)
				this.#rotaryOverrideBuffer = grown.rotary
				this.#rotaryOverrideCapacity = grow.rotary
			}
			if (grown.readout !== undefined && grow.readout !== undefined) {
				retired.push(this.#batchReadoutBuffer)
				this.#batchReadoutBuffer = grown.readout
				this.#batchReadoutCapacity = grow.readout
			}
			if (grown.bucket !== undefined && grow.bucket !== undefined) {
				retired.push(this.#expertBucketBuffer)
				this.#expertBucketBuffer = grown.bucket
				this.#expertBucketCapacity = grow.bucket
			}
			if (grown.multimodal !== undefined && grow.multimodal !== undefined) {
				retired.push(this.#multimodalBuffer)
				this.#multimodalBuffer = grown.multimodal
				this.#multimodalCapacity = grow.multimodal
			}
			if (grown.round !== undefined && rows !== undefined) {
				retired.push(this.#roundBuffer)
				this.#roundBuffer = grown.round
				this.#roundCapacityRows = rows
			}
			if (grown.snapshot !== undefined && grow.snapshot !== undefined) {
				retired.push(this.#deltaSnapshotBuffer)
				this.#deltaSnapshotBuffer = grown.snapshot
				this.#deltaSnapshotBytes = grow.snapshot
			}
			if (grown.bitset !== undefined) {
				retired.push(this.#bitsetBuffer)
				this.#bitsetBuffer = grown.bitset
				this.#bitsetBinding = undefined
				this.#planGeneration += 1
				this.#invalidateDecodePlans()
			}
			if (
				grown.scratch !== undefined ||
				grown.rotary !== undefined ||
				grown.readout !== undefined ||
				grown.bucket !== undefined ||
				grown.bitset !== undefined
			) {
				this.#batchPlan = undefined
			}
			for (const buffer of retired) buffer?.destroy()
		}
		return {
			scratch: scratch === undefined ? undefined : this.#scratchBuffer,
			rotary: rotary === undefined ? undefined : this.#rotaryOverrideBuffer,
			readout: readout === undefined ? undefined : this.#batchReadoutBuffer,
			bucket: bucket === undefined ? undefined : this.#expertBucketBuffer,
			multimodal: multimodal === undefined ? undefined : this.#multimodalBuffer,
			round: rows === undefined ? undefined : this.#roundBuffer,
			snapshot: snapshot === undefined ? undefined : this.#deltaSnapshotBuffer,
			bitset: bitset === undefined ? undefined : this.#bitsetBuffer,
		}
	}

	// Ensures persistent buffer for unrolled greedy `advance` winners (`0 .. 8 * limit`) and step
	// positions (`8 * limit .. 12 * limit`), committing it only after allocation succeeds.
	async #ensureUnrollBuffer(): Promise<GPUBuffer> {
		if (this.#unrollBuffer !== undefined) return this.#unrollBuffer
		const next = await this.#allocateScoped('advance', 0, (track) =>
			track(createPassBuffer(this.#device, alignOffset(Math.max(16, 12 * PASS_ADVANCE_LIMIT), 16))),
		)
		this.#unrollBuffer = next
		return next
	}

	// Lazily prepares and caches `copy.slot` + `copy.main` bindings for multi-step greedy `advance`.
	async #ensureDecodeUnroll(destination: number): Promise<{
		readonly destination: number
		readonly copySlot: {
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly values: Record<string, number>
			readonly groups: readonly [number, number, number]
		}
		readonly copyMain: {
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly values: Record<string, number>
			readonly groups: readonly [number, number, number]
		}
	}> {
		if (this.#decodeUnroll !== undefined && this.#decodeUnroll.destination === destination) {
			return this.#decodeUnroll
		}
		const { normed } = this.#stateLayout
		const unrollBuf = await this.#ensureUnrollBuffer()
		const baseBuffers = this.#activeBuffers()
		const slotBind: PassBinding = {
			buffer: baseBuffers.length,
			offset: 0,
			size: unrollBuf.size,
		}
		const slotPass = buildCopyPass(this.#limits, this.#state(), {
			count: 1,
			width: 2,
			source: { offset: destination, stride: 2 },
			destination: { offset: 0, stride: 2 },
		})
		const mainPass = buildCopyPass(this.#limits, this.#state(), {
			count: 1,
			width: 1,
			source: { offset: destination, stride: 1 },
			destination: { offset: normed, stride: 1 },
		})
		const [slotStmt, mainStmt] = await Promise.all([
			this.#prepareNamed(FORWARD_PROGRAMS.copy.slot),
			this.#prepareNamed(FORWARD_PROGRAMS.copy.main),
		])
		const slotBuffers = [...baseBuffers, unrollBuf]
		const copySlot = {
			binding: slotStmt.bind(
				buildPassBuffers(slotStmt.program, [this.#state(), slotBind], slotBuffers),
			),
			values: Object.fromEntries(
				slotStmt.program.uniform.struct.members.map((member): readonly [string, number] => [
					member.name,
					slotPass.parameters[member.word] ?? 0,
				]),
			),
			groups: slotPass.groups,
		}
		const copyMain = {
			binding: mainStmt.bind(buildPassBuffers(mainStmt.program, mainPass.bindings, baseBuffers)),
			values: Object.fromEntries(
				mainStmt.program.uniform.struct.members.map((member): readonly [string, number] => [
					member.name,
					mainPass.parameters[member.word] ?? 0,
				]),
			),
			groups: mainPass.groups,
		}
		const built = { destination, copySlot, copyMain }
		this.#decodeUnroll = built
		return built
	}

	// Runs `#select` on general (un-cached) sequences, including `past === 0` or multimodal inputs.
	async #runSelectFallback(
		sequence: readonly SequenceEntry[],
		past: number,
		totalRows: number,
		k: number,
		check: () => void,
	): Promise<ArrayBuffer> {
		const { steps, lastCount } = this.#planSequence(sequence, past, totalRows)
		const readout = this.#buildReadoutPasses(lastCount)
		const { passes: selectPasses, destination } = this.#planSelectPasses(k)
		return this.#run(steps, [...readout, ...selectPasses], 4 * destination, 8 * k, check)
	}

	// Returns true when single-token decode can reuse cached statements, bindings, and uniform objects.
	#canDecodeCached(): boolean {
		if (this.#context.architecture.layers <= 0) return false
		if (!this.#weights.blocks.some((block) => block.mixer === 'attention')) return true
		const placement = this.#rotary
		if (placement === undefined) return true
		const { rotary } = this.#context.architecture
		const { limit } = this.#context
		const table = placement.offset
		const start = table - (table % this.#limits.alignment)
		return alignOffset(table + 4 * limit * rotary - start, 4) <= this.#limits.binding
	}

	// Invalidates cached steady-state decode/speculative plans whenever bindings change.
	#invalidateDecodePlans(): void {
		this.#epoch += 1
		this.#plans.clear()
		this.#decodeUnroll = undefined
	}

	// Returns true when `totalRows - past` lies in `1..8` token-only cached decode/speculative rows.
	#canRunCached(sequence: readonly SequenceEntry[], past: number, totalRows: number): boolean {
		const count = totalRows - past
		return (
			past >= 1 &&
			count >= 1 &&
			count <= 8 &&
			count <= this.#chunk &&
			totalRows <= this.#context.limit &&
			!sequence.some((entry) => typeof entry !== 'number') &&
			this.#canDecodeCached()
		)
	}

	// Computes a deduplicated fused adapter buffer layout placing sibling `A` matrices contiguously
	// once and remapping `lora` pass word offsets without duplicating weights.
	#planFusedAdapter(
		adapter: AdapterInterface,
		baseLayout: PassAdapterLayout,
	): {
		readonly length: number
		readonly writeBytes: number
		readonly downOffsets: ReadonlyMap<number, number>
		readonly upOffsets: ReadonlyMap<number, number>
		readonly meta:
			| {
					readonly length: number
					readonly scratchWord: number
					readonly remap: ReadonlyMap<number, number>
					readonly groups: ReadonlyMap<
						string,
						{
							readonly stackedDownWord: number
							readonly totalRank: number
							readonly offsets: ReadonlyMap<number, number>
						}
					>
			  }
			| undefined
	} {
		const baseWriteBytes = adapter.pairs.reduce(
			(sum, pair) => sum + 4 * (pair.experts ?? 1) * pair.rank * (pair.columns + pair.rows),
			0,
		)
		if (this.#context.strict || adapter.pairs.some((pair) => (pair.experts ?? 1) > 1)) {
			return {
				length: baseLayout.length,
				writeBytes: baseWriteBytes,
				downOffsets: new Map(),
				upOffsets: new Map(),
				meta: undefined,
			}
		}
		const alignment = this.#limits.alignment
		const layers = Array.from(new Set(adapter.pairs.map((pair) => pair.layer)))
		const targetGroups: ReadonlyArray<readonly AdapterTarget[]> = [
			['attn_q', 'attn_k', 'attn_v'],
			['attn_qkv', 'attn_gate'],
			['ssm_beta', 'ssm_alpha'],
			['ffn_gate', 'ffn_up'],
		]
		const plannedGroups = layers.flatMap((layer) =>
			targetGroups.flatMap((targets) => {
				const members = targets.flatMap((target) => {
					const index = adapter.pairs.findIndex((p) => p.layer === layer && p.target === target)
					const pair = index === -1 ? undefined : adapter.pairs[index]
					const offsets = index === -1 ? undefined : baseLayout.pairs[index]
					return pair !== undefined && offsets !== undefined && (pair.experts ?? 1) === 1
						? [
								{
									pairIndex: index,
									downWord: offsets.down / 4,
									rank: pair.rank,
									columns: pair.columns,
								},
							]
						: []
				})
				if (members.length < 2) return []
				const cols = members[0]?.columns ?? 0
				if (cols <= 0 || members.some((m) => m.columns !== cols)) return []
				const totalRank = members.reduce((sum, m) => sum + m.rank, 0)
				return [{ members, cols, totalRank }]
			}),
		)
		const groupedPairs = new Set(
			plannedGroups.flatMap((group) => group.members.map((m) => m.pairIndex)),
		)
		const maxRank = Math.max(
			1,
			...adapter.pairs.map((pair) => pair.rank),
			...plannedGroups.map((group) => group.totalRank),
		)
		const active = Math.min(this.#context.limit, FORWARD_CHUNK)
		const scratchBytes = alignOffset(Math.max(16, 4 * active * maxRank), alignment)
		const afterGroups = plannedGroups.reduce<{
			readonly cursor: number
			readonly down: ReadonlyArray<readonly [number, number]>
			readonly remap: ReadonlyArray<readonly [number, number]>
			readonly groups: ReadonlyArray<
				readonly [
					string,
					{
						readonly stackedDownWord: number
						readonly totalRank: number
						readonly offsets: ReadonlyMap<number, number>
					},
				]
			>
		}>(
			(state, group) => {
				const byteOffset = alignOffset(state.cursor, alignment)
				const packed = group.members.reduce<{
					readonly rank: number
					readonly write: number
					readonly offsets: ReadonlyArray<readonly [number, number]>
					readonly down: ReadonlyArray<readonly [number, number]>
					readonly remap: ReadonlyArray<readonly [number, number]>
				}>(
					(acc, member) => ({
						rank: acc.rank + member.rank,
						write: acc.write + 4 * member.rank * member.columns,
						offsets: [...acc.offsets, [member.downWord, acc.rank]],
						down: [...acc.down, [member.pairIndex, acc.write]],
						remap: [...acc.remap, [member.downWord, acc.write / 4]],
					}),
					{ rank: 0, write: byteOffset, offsets: [], down: [], remap: [] },
				)
				const nextCursor = alignOffset(byteOffset + 4 * group.totalRank * group.cols, alignment)
				return {
					cursor: nextCursor,
					down: [...state.down, ...packed.down],
					remap: [...state.remap, ...packed.remap],
					groups: [
						...state.groups,
						[
							group.members.map((m) => m.downWord).join(','),
							{
								stackedDownWord: byteOffset / 4,
								totalRank: group.totalRank,
								offsets: new Map(packed.offsets),
							},
						],
					],
				}
			},
			{ cursor: scratchBytes, down: [], remap: [], groups: [] },
		)
		const indexedPairs = Array.from(adapter.pairs.entries())
		const afterDown = indexedPairs
			.filter(([index]) => !groupedPairs.has(index))
			.reduce<{
				readonly cursor: number
				readonly down: ReadonlyArray<readonly [number, number]>
				readonly remap: ReadonlyArray<readonly [number, number]>
			}>(
				(state, [index, pair]) => {
					const baseOffsets = baseLayout.pairs[index]
					if (baseOffsets === undefined) return state
					const off = alignOffset(state.cursor, alignment)
					const spanBytes = 4 * (pair.experts ?? 1) * pair.rank * pair.columns
					return {
						cursor: alignOffset(off + spanBytes, alignment),
						down: [...state.down, [index, off]],
						remap: [...state.remap, [baseOffsets.down / 4, off / 4]],
					}
				},
				{ cursor: afterGroups.cursor, down: afterGroups.down, remap: afterGroups.remap },
			)
		const afterUp = indexedPairs.reduce<{
			readonly cursor: number
			readonly up: ReadonlyArray<readonly [number, number]>
			readonly remap: ReadonlyArray<readonly [number, number]>
		}>(
			(state, [index, pair]) => {
				const baseOffsets = baseLayout.pairs[index]
				if (baseOffsets === undefined) return state
				const off = alignOffset(state.cursor, alignment)
				const spanBytes = 4 * (pair.experts ?? 1) * pair.rows * pair.rank
				return {
					cursor: alignOffset(off + spanBytes, alignment),
					up: [...state.up, [index, off]],
					remap: [...state.remap, [baseOffsets.up / 4, off / 4]],
				}
			},
			{ cursor: afterDown.cursor, up: [], remap: afterDown.remap },
		)
		const downOffsets = new Map(afterDown.down)
		const upOffsets = new Map(afterUp.up)
		const remap = new Map(afterUp.remap)
		const groups = new Map(afterGroups.groups)
		const totalLength = alignOffset(afterUp.cursor, alignment)
		if (totalLength > this.#limits.buffer || totalLength > this.#limits.binding) {
			return {
				length: baseLayout.length,
				writeBytes: baseWriteBytes,
				downOffsets: new Map(),
				upOffsets: new Map(),
				meta: undefined,
			}
		}
		return {
			length: totalLength,
			writeBytes: baseWriteBytes,
			downOffsets,
			upOffsets,
			meta: {
				length: totalLength,
				scratchWord: 0,
				remap,
				groups,
			},
		}
	}

	// Yields each pair's down and up matrices once at their planned deduplicated offsets, widening
	// packed BF16 views through a ping-pong pair of `UPLOAD_CHUNK` scratch slabs so `#transfer`'s
	// buffered segment never aliases across flushes.
	*#streamAdapterWrites(
		adapter: AdapterInterface,
		baseLayout: PassAdapterLayout,
		downOffsets: ReadonlyMap<number, number>,
		upOffsets: ReadonlyMap<number, number>,
	): Generator<PassWrite> {
		const rawStore: unknown = Reflect.get(
			Adapter,
			Symbol.for('@orkestrel/infer:packedAdapterWords'),
		)
		const store = rawStore instanceof WeakMap ? rawStore : undefined
		const totalPacked = adapter.pairs.reduce((sum, pair) => {
			const packed: unknown = store?.get(pair)
			if (!isArray(packed)) return sum
			const downRaw: unknown = packed[0]
			const upRaw: unknown = packed[1]
			return (
				sum +
				(downRaw instanceof Uint16Array ? downRaw.length : 0) +
				(upRaw instanceof Uint16Array ? upRaw.length : 0)
			)
		}, 0)
		const chunkWords = Math.min(UPLOAD_CHUNK / 4, totalPacked)
		const scratch: [Uint32Array | undefined, Uint32Array | undefined] = [undefined, undefined]
		const cursor = { slot: 0, used: 0, seg: 0 }
		for (const [index, pair] of adapter.pairs.entries()) {
			const offsets = baseLayout.pairs[index]
			if (offsets === undefined) continue
			const packed: unknown = store?.get(pair)
			const downRaw: unknown = isArray(packed) ? packed[0] : undefined
			const upRaw: unknown = isArray(packed) ? packed[1] : undefined
			const downSource: Uint16Array | Float32Array =
				downRaw instanceof Uint16Array || downRaw instanceof Float32Array ? downRaw : pair.down
			const upSource: Uint16Array | Float32Array =
				upRaw instanceof Uint16Array || upRaw instanceof Float32Array ? upRaw : pair.up
			yield* GraphicsForward.#emitMatrixWrites(
				downSource,
				downOffsets.get(index) ?? offsets.down,
				chunkWords,
				scratch,
				cursor,
			)
			yield* GraphicsForward.#emitMatrixWrites(
				upSource,
				upOffsets.get(index) ?? offsets.up,
				chunkWords,
				scratch,
				cursor,
			)
		}
	}

	// Emits `UPLOAD_CHUNK`-bounded writes for one BF16-packed or Float32 adapter matrix while keeping
	// `cursor.seg` synchronized with `#transfer` so a scratch slot flips only after flush.
	static *#emitMatrixWrites(
		source: Uint16Array | Float32Array,
		baseOffset: number,
		chunkWords: number,
		scratch: [Uint32Array | undefined, Uint32Array | undefined],
		cursor: { slot: number; used: number; seg: number },
	): Generator<PassWrite> {
		if (source instanceof Float32Array) {
			const raw = new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
			for (let at = 0; at < raw.byteLength; at += UPLOAD_CHUNK) {
				const slice = raw.subarray(at, at + UPLOAD_CHUNK)
				if (cursor.seg + slice.byteLength > UPLOAD_CHUNK) {
					cursor.slot ^= 1
					cursor.used = 0
					cursor.seg = 0
				}
				cursor.seg += slice.byteLength
				yield { offset: baseOffset + at, bytes: slice }
			}
			return
		}
		for (let at = 0; at < source.length; at += chunkWords) {
			const count = Math.min(chunkWords, source.length - at)
			const byteLength = count * 4
			if (cursor.seg + byteLength > UPLOAD_CHUNK) {
				cursor.slot ^= 1
				cursor.used = 0
				cursor.seg = 0
			}
			const existing = scratch[cursor.slot]
			const slab = existing ?? new Uint32Array(chunkWords)
			if (existing === undefined) scratch[cursor.slot] = slab
			const startWord = cursor.used / 4
			for (let index = 0; index < count; index += 1) {
				slab[startWord + index] = (source[at + index] ?? 0) << 16
			}
			const view = new Uint8Array(slab.buffer, cursor.used, byteLength)
			cursor.used += byteLength
			cursor.seg += byteLength
			yield { offset: baseOffset + at * 4, bytes: view }
		}
	}

	// Remaps a standalone `lora` pass's weight word offset and buffer binding size to the deduplicated layout.
	#remapAdapterPass(pass: PassDispatch): PassDispatch {
		const fusedMeta = this.#fusedAdapter
		if (this.#context.strict || fusedMeta === undefined || pass.program !== 'lora') return pass
		const adapterBufIdx =
			1 +
			this.#weightBuffers.length +
			this.#cacheBuffers.length +
			(this.#singleTableBuffer === undefined ? 0 : 1)
		const oldWord = pass.parameters[1] ?? 0
		const nextWord = fusedMeta.remap.get(oldWord) ?? oldWord
		const nextBindings = pass.bindings.map((binding) =>
			binding.buffer === adapterBufIdx ? { ...binding, size: fusedMeta.length } : binding,
		)
		const nextParams = pass.parameters.slice()
		nextParams[1] = nextWord
		return { ...pass, bindings: nextBindings, parameters: nextParams }
	}

	// Merges Q8_0 or Q4_K `multiply` + trailing `lora` pairs (+ optional SwiGLU `gate`) into `multiplyLora`.
	#fuseAdapterPasses(passes: readonly PassDispatch[]): readonly PassDispatch[] {
		const fusedMeta = this.#fusedAdapter
		if (
			this.#context.strict ||
			fusedMeta === undefined ||
			this.#adapterBuffer === undefined ||
			this.#adapter === undefined ||
			this.#adapter.scale === 0
		) {
			return passes
		}
		const adapterBind: PassBinding = {
			buffer:
				1 +
				this.#weightBuffers.length +
				this.#cacheBuffers.length +
				(this.#singleTableBuffer === undefined ? 0 : 1),
			offset: 0,
			size: fusedMeta.length,
		}
		const output: PassDispatch[] = []
		const cursor = { idx: 0 }
		for (const _ of passes) {
			const i = cursor.idx
			if (i >= passes.length) break
			const p0 = passes[i]
			if (p0 === undefined) break
			if (
				p0.program !== 'multiply' ||
				(p0.format !== 'Q8_0' && p0.format !== 'Q4_K') ||
				(p0.parameters[8] ?? 0) !== 0
			) {
				output.push(this.#remapAdapterPass(p0))
				cursor.idx = i + 1
				continue
			}
			const wOff = p0.parameters[0] ?? 0
			const sOff = p0.parameters[1] ?? 0
			const rows = p0.parameters[2] ?? 0
			const cols = p0.parameters[3] ?? 0
			const src = p0.parameters[4] ?? 0
			const dst = p0.parameters[5] ?? 0
			const stride = p0.parameters[6] ?? 0
			const count = p0.parameters[7] ?? 0
			const aligned =
				cols > 0 &&
				rows > 0 &&
				(wOff & 3) === 0 &&
				(p0.format === 'Q4_K' ? (cols & 255) === 0 : (sOff & 1) === 0 && (cols & 31) === 0) &&
				count >= 1 &&
				count <= 16
			const disjoint = src + count * cols <= dst || dst + count * stride <= src
			if (!aligned || !disjoint) {
				output.push(this.#remapAdapterPass(p0))
				cursor.idx = i + 1
				continue
			}
			const matched: Array<{
				readonly downWord: number
				readonly upWord: number
				readonly dst: number
				readonly rows: number
				readonly rank: number
				readonly factorBits: number
				readonly proj: PassDispatch
			}> = []
			for (let k = 0; k < 4; k += 1) {
				const pr = passes[i + 1 + 2 * k]
				const ac = passes[i + 2 + 2 * k]
				if (
					pr?.program !== 'lora' ||
					ac?.program !== 'lora' ||
					(pr.parameters[0] ?? 0) !== 0 ||
					(ac.parameters[0] ?? 0) !== 1
				) {
					break
				}
				const acDst = ac.parameters[3] ?? 0
				const acRows = ac.parameters[5] ?? 0
				const rank = pr.parameters[7] ?? 0
				const ok =
					rank > 0 &&
					acRows > 0 &&
					(pr.parameters[3] ?? 0) === src &&
					(pr.parameters[6] ?? 0) === cols &&
					(pr.parameters[8] ?? 0) === count &&
					(ac.parameters[4] ?? 0) === stride &&
					(ac.parameters[8] ?? 0) === count &&
					(ac.parameters[7] ?? 0) === rank &&
					acDst >= dst &&
					acDst + acRows <= dst + rows &&
					!matched.some((prev) => !(acDst + acRows <= prev.dst || prev.dst + prev.rows <= acDst))
				if (!ok) break
				matched.push({
					downWord: pr.parameters[1] ?? 0,
					upWord: ac.parameters[1] ?? 0,
					dst: acDst,
					rows: acRows,
					rank,
					factorBits: ac.parameters[9] ?? 0,
					proj: pr,
				})
			}

			// Case A: Gate+Up Q8_0/Q4_K multiply + 0..2 matched LoRA slices + `gate` -> `multiplyLora.{q4kG,g}ateFast{1}`
			const pGate = passes[i + 1 + 2 * matched.length]
			if (matched.length <= 2 && pGate?.program === 'gate') {
				const gSrc = pGate.parameters[0] ?? 0
				const gDst = pGate.parameters[1] ?? 0
				const gWidth = pGate.parameters[2] ?? 0
				const gCount = pGate.parameters[3] ?? 0
				const slicesValid = matched.every(
					(m) => (m.dst === dst || m.dst === dst + gWidth) && m.rows === gWidth,
				)
				const groupKey = matched.map((m) => m.downWord).join(',')
				const stacked = matched.length === 2 ? fusedMeta.groups.get(groupKey) : undefined
				if (
					gWidth > 0 &&
					rows === 2 * gWidth &&
					dst === gSrc &&
					stride === 2 * gWidth &&
					count === gCount &&
					slicesValid &&
					(matched.length <= 1 || count === 1 || stacked !== undefined)
				) {
					const emitOffsets = new Map<number, number>()
					if (stacked !== undefined && matched[0] !== undefined) {
						for (const m of matched) {
							emitOffsets.set(m.downWord, stacked.offsets.get(m.downWord) ?? 0)
						}
						output.push({
							program: 'lora',
							bindings: [p0.bindings[0] ?? matched[0].proj.bindings[0] ?? adapterBind, adapterBind],
							groups: computePassGroups(count * stacked.totalRank, this.#limits),
							parameters: [
								0,
								stacked.stackedDownWord,
								fusedMeta.scratchWord,
								src,
								cols,
								0,
								cols,
								stacked.totalRank,
								count,
								0,
							],
						})
					} else {
						const runOff = { cur: 0 }
						for (const m of matched) {
							emitOffsets.set(m.downWord, runOff.cur)
							output.push({
								...m.proj,
								bindings: [m.proj.bindings[0] ?? adapterBind, adapterBind],
								parameters: [
									m.proj.parameters[0] ?? 0,
									fusedMeta.remap.get(m.proj.parameters[1] ?? 0) ?? m.proj.parameters[1] ?? 0,
									fusedMeta.scratchWord + runOff.cur,
									src,
									cols,
									m.proj.parameters[5] ?? 0,
									cols,
									m.rank,
									count,
									0,
								],
							})
							runOff.cur += m.rank
						}
					}
					const gateSlice = matched.find((m) => m.dst === dst)
					const upSlice = matched.find((m) => m.dst === dst + gWidth)
					const hStride = stacked?.totalRank ?? matched.reduce((sum, m) => sum + m.rank, 0)
					output.push({
						program: 'multiplyLora',
						format: p0.format,
						bindings: [...p0.bindings, adapterBind],
						groups: computePassGroups(Math.ceil(gWidth / PASS_DECODE), this.#limits),
						parameters: [
							wOff,
							sOff,
							gWidth,
							cols,
							src,
							gDst,
							gWidth,
							count,
							hStride,
							0,
							gWidth,
							gateSlice === undefined
								? 0
								: (fusedMeta.remap.get(gateSlice.upWord) ?? gateSlice.upWord),
							gateSlice === undefined
								? 0
								: fusedMeta.scratchWord + (emitOffsets.get(gateSlice.downWord) ?? 0),
							gateSlice?.rank ?? 0,
							gateSlice?.factorBits ?? 0,
							0,
							gWidth,
							upSlice === undefined ? 0 : (fusedMeta.remap.get(upSlice.upWord) ?? upSlice.upWord),
							upSlice === undefined
								? 0
								: fusedMeta.scratchWord + (emitOffsets.get(upSlice.downWord) ?? 0),
							upSlice?.rank ?? 0,
							upSlice?.factorBits ?? 0,
							0,
							0,
							0,
							0,
							0,
							0,
							count === 1 ? 2 : 3,
						],
					})
					cursor.idx = i + 2 + 2 * matched.length
					continue
				}
			}

			// Case B: General Q8_0/Q4_K multiply + 0..3 LoRA slices -> `multiplyLora.{q4kF,f}ast{1}`
			const sliceCount = { take: matched.length }
			if (sliceCount.take === 4) {
				const prefix2Key = matched
					.slice(0, 2)
					.map((m) => m.downWord)
					.join(',')
				sliceCount.take = fusedMeta.groups.has(prefix2Key) ? 2 : 1
			}
			const usedPre = matched.slice(0, sliceCount.take)
			const usedKeyPre = usedPre.map((m) => m.downWord).join(',')
			const stackedPre = usedPre.length >= 2 ? fusedMeta.groups.get(usedKeyPre) : undefined
			const used =
				usedPre.length >= 2 && stackedPre === undefined && count > 1 ? usedPre.slice(0, 1) : usedPre
			if (used.length >= 1 || count === 1) {
				const usedKey = used.map((m) => m.downWord).join(',')
				const stacked = used.length >= 2 ? fusedMeta.groups.get(usedKey) : undefined
				const emitOffsets = new Map<number, number>()
				if (stacked !== undefined && used[0] !== undefined) {
					for (const m of used) {
						emitOffsets.set(m.downWord, stacked.offsets.get(m.downWord) ?? 0)
					}
					output.push({
						program: 'lora',
						bindings: [p0.bindings[0] ?? used[0].proj.bindings[0] ?? adapterBind, adapterBind],
						groups: computePassGroups(count * stacked.totalRank, this.#limits),
						parameters: [
							0,
							stacked.stackedDownWord,
							fusedMeta.scratchWord,
							src,
							cols,
							0,
							cols,
							stacked.totalRank,
							count,
							0,
						],
					})
				} else {
					const runOff = { cur: 0 }
					for (const m of used) {
						emitOffsets.set(m.downWord, runOff.cur)
						output.push({
							...m.proj,
							bindings: [m.proj.bindings[0] ?? adapterBind, adapterBind],
							parameters: [
								m.proj.parameters[0] ?? 0,
								fusedMeta.remap.get(m.proj.parameters[1] ?? 0) ?? m.proj.parameters[1] ?? 0,
								fusedMeta.scratchWord + runOff.cur,
								src,
								cols,
								m.proj.parameters[5] ?? 0,
								cols,
								m.rank,
								count,
								0,
							],
						})
						runOff.cur += m.rank
					}
				}
				const s0 = used[0]
				const s1 = used[1]
				const s2 = used[2]
				const hStride = stacked?.totalRank ?? used.reduce((sum, m) => sum + m.rank, 0)
				output.push({
					program: 'multiplyLora',
					format: p0.format,
					bindings: [...p0.bindings, adapterBind],
					groups: computePassGroups(Math.ceil(rows / PASS_DECODE), this.#limits),
					parameters: [
						wOff,
						sOff,
						rows,
						cols,
						src,
						dst,
						stride,
						count,
						hStride,
						s0 === undefined ? 0 : s0.dst - dst,
						s0 === undefined ? 0 : s0.dst - dst + s0.rows,
						s0 === undefined ? 0 : (fusedMeta.remap.get(s0.upWord) ?? s0.upWord),
						s0 === undefined ? 0 : fusedMeta.scratchWord + (emitOffsets.get(s0.downWord) ?? 0),
						s0?.rank ?? 0,
						s0?.factorBits ?? 0,
						s1 === undefined ? 0 : s1.dst - dst,
						s1 === undefined ? 0 : s1.dst - dst + s1.rows,
						s1 === undefined ? 0 : (fusedMeta.remap.get(s1.upWord) ?? s1.upWord),
						s1 === undefined ? 0 : fusedMeta.scratchWord + (emitOffsets.get(s1.downWord) ?? 0),
						s1?.rank ?? 0,
						s1?.factorBits ?? 0,
						s2 === undefined ? 0 : s2.dst - dst,
						s2 === undefined ? 0 : s2.dst - dst + s2.rows,
						s2 === undefined ? 0 : (fusedMeta.remap.get(s2.upWord) ?? s2.upWord),
						s2 === undefined ? 0 : fusedMeta.scratchWord + (emitOffsets.get(s2.downWord) ?? 0),
						s2?.rank ?? 0,
						s2?.factorBits ?? 0,
						count === 1 ? 0 : 1,
					],
				})
				cursor.idx = i + 1 + 2 * used.length
				continue
			}

			output.push(p0)
			cursor.idx = i + 1
		}
		return output
	}

	// Builds and caches steady-state `M = 1..8` decode + readout bindings once per weights/adapter/section epoch.
	async #ensurePlan(
		count: number,
		useBitsetReadout: boolean,
	): Promise<{
		readonly bitsetFused: boolean
		readonly entries: ReadonlyArray<{
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly values: Record<string, number>
			readonly groups: readonly [number, number, number]
			readonly patch:
				| { readonly operation: 'none' }
				| { readonly operation: 'past' }
				| { readonly operation: 'attendSlotsPast' }
				| {
						readonly operation: 'ropeCache'
						readonly baseKeyCache: number
						readonly baseValCache: number
						readonly kvSpan: number
				  }
				| { readonly operation: 'copyDst'; readonly baseDst: number; readonly stride: number }
				| { readonly operation: 'convolve'; readonly index: number }
				| {
						readonly operation: 'bitset'
						readonly v0: number
						readonly rows: number
						readonly mainBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly compactBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly mainGroups: readonly [number, number, number]
				  }
		}>
		readonly selectByLimit: Map<
			number,
			{
				readonly entries: ReadonlyArray<{
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly values: Record<string, number>
					readonly groups: readonly [number, number, number]
				}>
				readonly destination: number
			}
		>
	}> {
		const { layers, groups: kvHeads, head } = this.#context.architecture
		const bitsetBuf = useBitsetReadout
			? (
					await this.#reserveStepBuffers('step', 0, {
						bitsetWords: this.#computeBitsetBufferWords(),
					})
				).bitset
			: undefined
		const key = this.#epoch * 32 + ((count << 1) | (useBitsetReadout ? 1 : 0))
		const hit = this.#plans.get(key)
		if (hit !== undefined) return hit
		const cacheSpan = kvHeads * head
		const caches = this.#attentionCaches()
		const plan = planPasses(this.#input(count, 1, layers))
		const baseBuffers = this.#activeBuffers()
		const bitsetPasses =
			bitsetBuf === undefined
				? undefined
				: this.#buildBitsetReadoutPasses(bitsetBuf, baseBuffers.length)
		const bitsetFused = bitsetPasses !== undefined
		const readout =
			bitsetPasses !== undefined
				? [this.#buildOutputNormPass(count), ...bitsetPasses]
				: this.#buildReadoutPasses(count)
		const fused = fusePasses(this.#fuseAdapterPasses([...plan.passes, ...readout]), {
			limits: this.#limits,
			strict: this.#context.strict,
		})
		const [statements, compactStatements] = await Promise.all([
			Promise.all(fused.map((pass) => this.#preparePass(pass))),
			Promise.all(
				fused.map((pass) =>
					pass.program === 'multiplyBitset' && pass.format !== undefined
						? this.#prepareNamed(FORWARD_FAMILIES.multiplyBitset[pass.format].compact)
						: Promise.resolve(undefined),
				),
			),
		])
		const buffers =
			bitsetFused && bitsetBuf !== undefined
				? this.#activeBuffers(undefined, undefined, bitsetBuf)
				: baseBuffers
		const entries = fused.map((pass, index) => {
			const statement = statements[index]
			if (statement === undefined) {
				throw new InferError(`A cached decode ${pass.program} pass holds no prepared statement.`, {
					code: 'ARGUMENT',
					context: { program: pass.program },
				})
			}
			const { program } = statement
			const binding = statement.bind(buildPassBuffers(program, pass.bindings, buffers))
			const values: Record<string, number> = Object.fromEntries(
				program.uniform.struct.members.map((member): readonly [string, number] => [
					member.name,
					pass.parameters[member.word] ?? 0,
				]),
			)
			const compactStatement = compactStatements[index]
			if (pass.program === 'multiplyBitset' && compactStatement !== undefined) {
				const compactBinding = compactStatement.bind(
					buildPassBuffers(compactStatement.program, pass.bindings, buffers),
				)
				return {
					binding,
					values,
					groups: pass.groups,
					patch: {
						operation: 'bitset' as const,
						v0: pass.parameters[6] ?? 0,
						rows: pass.parameters[2] ?? 0,
						mainBinding: binding,
						compactBinding,
						mainGroups: pass.groups,
					},
				}
			}
			if (pass.program === 'ropeCache') {
				const kvSpan = (pass.parameters[6] ?? 0) * (pass.parameters[7] ?? 0)
				return {
					binding,
					values,
					groups: pass.groups,
					patch: {
						operation: 'ropeCache' as const,
						baseKeyCache: (pass.parameters[13] ?? 0) - kvSpan,
						baseValCache: (pass.parameters[14] ?? 0) - kvSpan,
						kvSpan,
					},
				}
			}
			if (pass.program === 'rotate') {
				return { binding, values, groups: pass.groups, patch: { operation: 'past' as const } }
			}
			if (pass.program === 'attend') {
				return {
					binding,
					values,
					groups: pass.groups,
					patch:
						(pass.parameters[15] ?? 0) > 0
							? { operation: 'attendSlotsPast' as const }
							: { operation: 'past' as const },
				}
			}
			if (pass.program === 'copy') {
				if ((pass.parameters[6] ?? 0) > 0) {
					return { binding, values, groups: pass.groups, patch: { operation: 'none' as const } }
				}
				const dst = pass.parameters[2] ?? 0
				const width = pass.parameters[5] ?? 0
				const cacheBinding = pass.bindings[1]
				const isKVCacheCopy =
					width === cacheSpan &&
					cacheBinding !== undefined &&
					caches.some(
						(cache) =>
							cache.buffer === cacheBinding.buffer &&
							cache.offset === cacheBinding.offset &&
							cache.size === cacheBinding.size,
					)
				if (isKVCacheCopy) {
					return {
						binding,
						values,
						groups: pass.groups,
						patch: { operation: 'copyDst' as const, baseDst: dst - width, stride: width },
					}
				}
			}
			if (pass.program === 'convolve') {
				return {
					binding,
					values,
					groups: pass.groups,
					patch: {
						operation: 'convolve' as const,
						index: fused.slice(0, index).filter((item) => item.program === 'convolve').length,
					},
				}
			}
			return { binding, values, groups: pass.groups, patch: { operation: 'none' as const } }
		})
		const built = {
			bitsetFused,
			entries,
			selectByLimit: new Map<
				number,
				{
					readonly entries: ReadonlyArray<{
						readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly values: Record<string, number>
						readonly groups: readonly [number, number, number]
					}>
					readonly destination: number
				}
			>(),
		}
		this.#plans.set(key, built)
		return built
	}

	// Lazily prepares and caches steady-state `select` bindings for candidate count `k`.
	async #ensureDecodeSelect(
		cache: {
			readonly selectByLimit: Map<
				number,
				{
					readonly entries: ReadonlyArray<{
						readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
						readonly values: Record<string, number>
						readonly groups: readonly [number, number, number]
					}>
					readonly destination: number
				}
			>
		},
		k: number,
	): Promise<{
		readonly entries: ReadonlyArray<{
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly values: Record<string, number>
			readonly groups: readonly [number, number, number]
		}>
		readonly destination: number
	}> {
		const existing = cache.selectByLimit.get(k)
		if (existing !== undefined) return existing
		const { passes, destination } = this.#planSelectPasses(k)
		const statements = await Promise.all(passes.map((pass) => this.#preparePass(pass)))
		const buffers = this.#activeBuffers()
		const entries = passes.map((pass, index) => {
			const statement = statements[index]
			if (statement === undefined) {
				throw new InferError(`A cached select ${pass.program} pass holds no prepared statement.`, {
					code: 'ARGUMENT',
					context: { program: pass.program },
				})
			}
			const { program } = statement
			return {
				binding: statement.bind(buildPassBuffers(program, pass.bindings, buffers)),
				values: Object.fromEntries(
					program.uniform.struct.members.map((member): readonly [string, number] => [
						member.name,
						pass.parameters[member.word] ?? 0,
					]),
				),
				groups: pass.groups,
			}
		})
		const built = { entries, destination }
		cache.selectByLimit.set(k, built)
		return built
	}

	// Runs one cached 1..8 token decode (+ optional selection) with zero pass planning or binding
	// allocs; a mask copies and masks its listed tokens' logits before the selection, and the read
	// window then carries their raw logits after the cut.
	async #runDecodeCached(
		tokens: readonly number[],
		past: number,
		selectLimit: number | undefined,
		check: () => void,
		mask?: {
			readonly buffer: GPUBuffer
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly ids: Uint32Array
			readonly gather: number
		},
		bitset?: {
			readonly buffer: GPUBuffer
			readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
			readonly words: Uint32Array
			readonly raw: Uint32Array
		},
	): Promise<ArrayBuffer> {
		const count = tokens.length
		const wantBitsetReadout =
			bitset !== undefined &&
			selectLimit !== undefined &&
			!this.#context.strict &&
			resolveArchitectureScales(this.#context.architecture).logit === 1
		const cache = await this.#ensurePlan(count, wantBitsetReadout)
		const selectEntry =
			selectLimit === undefined ? undefined : await this.#ensureDecodeSelect(cache, selectLimit)
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		this.#ensureRotaryDevice(past + count)
		const { normed, logits } = this.#stateLayout
		const { vocabulary } = this.#context.architecture
		const state = this.#stateBuffer
		const ledger = this.#ledgerReadback()
		const primary: readonly [byteOffset: number, byteLength: number] =
			selectEntry === undefined || selectLimit === undefined
				? [4 * logits, 4 * vocabulary]
				: [4 * selectEntry.destination, 8 * selectLimit + 4 * (mask?.ids.length ?? 0)]
		const windows: ReadonlyArray<readonly [byteOffset: number, byteLength: number]> = [
			primary,
			...ledger,
		]
		const bitsetSlices = cache.entries.flatMap((entry) =>
			entry.patch.operation === 'bitset' ? [{ v0: entry.patch.v0, rows: entry.patch.rows }] : [],
		)
		const packedBitset =
			bitset !== undefined && cache.bitsetFused && bitsetSlices.length > 0
				? this.#packCompactedBitsets(bitset.raw, vocabulary, bitsetSlices)
				: undefined
		const packed = await this.#finishBatches(async (executions) => {
			for (let i = 0; i < count; i += 1) {
				this.#tokenWords[i] = tokens[i] ?? 0
			}
			const batch = this.#session.batch()
			try {
				batch.write({ buffer: state, offset: 4 * normed }, this.#tokenWords.subarray(0, count))
				if (this.#singleTableBuffer !== undefined) {
					this.#writeSingleTable(batch, past, count)
				}
				if (bitset !== undefined) {
					batch.write({ buffer: bitset.buffer }, packedBitset?.words ?? bitset.words)
				}
				if (mask !== undefined) batch.write({ buffer: mask.buffer }, mask.ids)
				this.#clearLedger(batch)
				let bitsetIdx = 0
				for (let index = 0; index < cache.entries.length; index += 1) {
					const entry = cache.entries[index]
					if (entry === undefined) continue
					if (entry.patch.operation === 'past') {
						entry.values.past = past
					} else if (entry.patch.operation === 'attendSlotsPast') {
						entry.values.past = past + count
					} else if (entry.patch.operation === 'ropeCache') {
						entry.values.past = past
						entry.values.keyCache = entry.patch.baseKeyCache + past * entry.patch.kvSpan
						entry.values.valCache = entry.patch.baseValCache + past * entry.patch.kvSpan
					} else if (entry.patch.operation === 'copyDst') {
						entry.values.destination = entry.patch.baseDst + past * entry.patch.stride
					} else if (entry.patch.operation === 'bitset') {
						const bitsetPlan = packedBitset?.plans[bitsetIdx]
						bitsetIdx += 1
						if (bitsetPlan !== undefined && bitsetPlan.compact) {
							entry.values.count = bitsetPlan.count
							entry.values.groupsOffset = bitsetPlan.groupsOffset
							batch.encode(
								entry.patch.compactBinding,
								entry.values,
								computePassGroups(bitsetPlan.count, this.#limits),
							)
						} else {
							entry.values.count = 1
							entry.values.groupsOffset = 0
							batch.encode(entry.patch.mainBinding, entry.values, entry.patch.mainGroups)
						}
						continue
					}
					batch.encode(entry.binding, entry.values, entry.groups)
				}
				if (selectEntry !== undefined) {
					if (bitset !== undefined) {
						this.#encodeBitset(batch, bitset.binding, logits, 0, vocabulary)
					}
					if (mask !== undefined) this.#encodeMask(batch, mask)
					for (const sEntry of selectEntry.entries) {
						batch.encode(sEntry.binding, sEntry.values, sEntry.groups)
					}
				}
				const read = this.#recordState(batch, windows)
				batch.submit()
				const settled = this.#settle(batch)
				executions.push(settled)
				await settled
				return read === undefined ? new ArrayBuffer(0) : await read
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
		const primaryLength = primary[1]
		const primaryBytes = packed.slice(0, primaryLength)
		if (ledger.length > 0) {
			this.#settleLedger(new Uint32Array(packed.slice(primaryLength)))
		}
		check()
		return primaryBytes
	}

	// Submits one score chunk's vocabulary strips, one submission each, the last with the finalization and the read.
	async #submitScoreChunk(
		chunk: {
			readonly bCount: number
			readonly posStart: number
			readonly strips: ReadonlyArray<{
				readonly v0: number
				readonly vRows: number
				readonly passes: readonly PassDispatch[]
			}>
			readonly statements: ReadonlyArray<
				ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
			>
		},
		accumBuf: GPUBuffer,
		accumFloats: number,
		batchSize: number,
		stripWidth: number,
		buffers: readonly GPUBuffer[],
		stats: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>,
		statsBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>,
		finalize: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>,
		finalizeBinding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>,
		check: () => void,
		executions: Array<Promise<void>>,
	): Promise<{
		readonly bCount: number
		readonly posStart: number
		readonly settled: ReadonlyArray<Promise<void>>
		readonly reads: ReadonlyArray<Promise<ArrayBuffer>>
	}> {
		const { logits } = this.#stateLayout
		const from = executions.length
		const reads: Array<Promise<ArrayBuffer>> = []
		for (const [index, strip] of chunk.strips.entries()) {
			await executions.at(-FORWARD_FLIGHT)
			this.#launch(check, executions, (batch) => {
				if (index === 0) batch.clear(accumBuf, 0, accumFloats * 4)
				this.#encodePasses(batch, chunk.statements[index] ?? [], strip.passes, buffers)
				batch.encode(
					statsBinding,
					buildPassValues(stats.program.uniform.struct, [
						logits,
						chunk.posStart,
						0,
						batchSize * 3,
						batchSize * 4,
						chunk.bCount,
						strip.vRows,
						strip.v0,
						strip.v0 === 0 ? 1 : 0,
						0,
					]),
					computePassGroups(chunk.bCount, this.#limits),
				)
				if (index < chunk.strips.length - 1) return
				batch.encode(
					finalizeBinding,
					buildPassValues(finalize.program.uniform.struct, [
						logits,
						chunk.posStart,
						0,
						batchSize * 3,
						batchSize * 4,
						chunk.bCount,
						stripWidth,
						0,
						0,
						0,
					]),
					[1, 1, 1],
				)
				reads.push(batch.read(accumBuf, batchSize * 3 * 4, (batchSize + 1) * 4))
			})
		}
		return {
			bCount: chunk.bCount,
			posStart: chunk.posStart,
			settled: executions.slice(from),
			reads,
		}
	}

	// Unpacks one prefill step's readbacks into `states`, settles MoE ledger if present, and returns slices.
	#unpackPrefillSlices(
		bytes: ArrayBuffer,
		windows: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		count: number,
		dimension: number,
		ledgerCount: number,
		states: Float32Array[],
	): readonly ArrayBuffer[] {
		const [slices] = windows.reduce<[ArrayBuffer[], number]>(
			([acc, cursor], [, length]) => {
				const size = length >= 4 ? length : 0
				acc.push(bytes.slice(cursor, cursor + size))
				return [acc, cursor + size]
			},
			[[], 0],
		)
		const words = ledgerCount === 0 ? undefined : slices.at(-1)
		if (words !== undefined) this.#settleLedger(new Uint32Array(words))
		const normFloats = new Float32Array(slices[0] ?? new ArrayBuffer(0))
		for (let r = 0; r < count; r += 1) {
			states.push(normFloats.slice(r * dimension, (r + 1) * dimension))
		}
		return slices
	}

	// Fuses each submission group independently, then rewrites its qualifying expert passes to the
	// `tile32` entries over the bucket buffer at `bucketBufIdx` when `rowCount` rows reach the tile
	// threshold, returning the passes, the updated group sizes, and the bucket bytes the passes need.
	#fuseSubmissionGroups(
		passes: readonly PassDispatch[],
		counts: readonly number[],
		rowCount = 0,
		bucketBufIdx = 0,
	): {
		readonly passes: readonly PassDispatch[]
		readonly counts: readonly number[]
		readonly bucketBytes: number
	} {
		if (passes.length === 0 || counts.length === 0) return { passes, counts, bucketBytes: 0 }
		const options: PassFuseOptions = { limits: this.#limits, strict: this.#context.strict }
		const groups: Array<readonly PassDispatch[]> = []
		const cursor = [0]
		const peakBytes = [0]
		for (const size of counts) {
			const start = cursor[0] ?? 0
			const end = start + size
			cursor[0] = end
			const tiled = this.#applyExpertTile32(
				fusePasses(this.#fuseAdapterPasses(passes.slice(start, end)), options),
				rowCount,
				bucketBufIdx,
			)
			peakBytes[0] = Math.max(peakBytes[0] ?? 0, tiled.bucketBytes)
			groups.push(tiled.passes)
		}
		return {
			passes: groups.flat(),
			counts: groups.map((group) => group.length),
			bucketBytes: peakBytes[0] ?? 0,
		}
	}

	// Rewrites each fused `expertGate` and `expert` pass that qualifies into its `tile32` entry over
	// the bucket buffer at `bucketBufIdx`, emitting one `expertBucket` pass ahead of each run of
	// rewritten passes that share a route, and reports the largest bucket bytes any rewrite needs.
	#applyExpertTile32(
		passes: readonly PassDispatch[],
		tokenCount: number,
		bucketBufIdx: number,
	): { readonly passes: readonly PassDispatch[]; readonly bucketBytes: number } {
		const moe = this.#context.architecture.moe
		if (this.#context.strict || tokenCount < 16 || moe === undefined) {
			return { passes, bucketBytes: 0 }
		}
		const { buffer: bufferLimit, binding: bindingLimit, groups: groupLimit } = this.#limits
		const output: PassDispatch[] = []
		const activeKey: Array<string | undefined> = [undefined]
		const peakBytes = [0]
		for (const pass of passes) {
			if (pass.program === 'route' || pass.program === 'routeFused') {
				activeKey[0] = undefined
				output.push(pass)
				continue
			}
			const gate = pass.program === 'expertGate'
			const stateBind = pass.bindings[0]
			if (stateBind === undefined || (!gate && pass.program !== 'expert')) {
				output.push(pass)
				continue
			}
			const parameters = pass.parameters
			const weightOffset = parameters[0] ?? 0
			const weightSpan = parameters[2] ?? 0
			const upOffset = parameters[4] ?? 0
			const upSpan = parameters[6] ?? 0
			const experts = (gate ? parameters[8] : parameters[4]) ?? 0
			const rows = (gate ? parameters[9] : parameters[5]) ?? 0
			const cols = (gate ? parameters[10] : parameters[6]) ?? 0
			const routes = (gate ? parameters[11] : parameters[7]) ?? 0
			const items = (gate ? parameters[17] : parameters[13]) ?? 0
			const selected = gate
				? pass.format === 'Q4_K' && pass.bindings.length === 3 && (parameters[18] ?? 0) === 1
				: (pass.format === 'Q4_K' || pass.format === 'Q6_K') &&
					pass.bindings.length === 2 &&
					(parameters[15] ?? 0) === 2
			const aligned = gate
				? ((weightOffset | upOffset | weightSpan | upSpan) & 3) === 0
				: ((weightOffset | weightSpan) & (pass.format === 'Q4_K' ? 3 : 1)) === 0
			const maxTiles = Math.floor(items / 32) + experts
			const rowGroups = Math.ceil(rows / 32)
			const bucketBytes = alignOffset(Math.max(4 * (4 + 3 * maxTiles + items), 16), 16)
			if (
				!selected ||
				!aligned ||
				experts < 1 ||
				experts > 256 ||
				rows < 1 ||
				items < 1 ||
				cols <= 0 ||
				(cols & 255) !== 0 ||
				rowGroups > groupLimit ||
				maxTiles > groupLimit ||
				bucketBytes > bufferLimit ||
				bucketBytes > bindingLimit
			) {
				output.push(pass)
				continue
			}
			const bucketBind: PassBinding = { buffer: bucketBufIdx, offset: 0, size: bucketBytes }
			const key = `${routes}:${items}:${experts}:${maxTiles}`
			if (activeKey[0] !== key) {
				output.push({
					program: 'expertBucket',
					bindings: [stateBind, bucketBind],
					groups: [1, 1, 1],
					parameters: [routes, items, experts, maxTiles, 32, moe.active],
				})
				activeKey[0] = key
			}
			peakBytes[0] = Math.max(peakBytes[0] ?? 0, bucketBytes)
			output.push({
				...pass,
				bindings: [...pass.bindings, bucketBind],
				groups: [rowGroups, maxTiles, 1],
				parameters: [...parameters.slice(0, gate ? 18 : 15), gate ? 2 : 3],
			})
		}
		return { passes: output, bucketBytes: peakBytes[0] ?? 0 }
	}

	// Runs steps + readout and reads back one contiguous byte range from buffer 0.
	async #run(
		steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly past?: number
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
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

	// Runs steps + readout and reads back one or more byte windows from buffer 0 in one read, settling
	// the expert ledger where the base routes experts.
	async #runMulti(
		steps: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly past?: number
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly spans: readonly number[]
			readonly keepDeltaRound?: boolean
		}>,
		readout: readonly PassDispatch[],
		readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		check: () => void,
		tail?: {
			readonly uploads?: (batch: WGSLBatchInterface) => void
			readonly encode: (batch: WGSLBatchInterface) => void
		},
	): Promise<readonly ArrayBuffer[]> {
		const last = steps.length - 1
		const runs = await Promise.all(
			steps.map(async (step, index) => {
				const rawPasses = index === last ? [...step.passes, ...readout] : step.passes
				const rowCount = Math.max(1, step.ids?.length ?? 1)
				const rawCounts = rawPasses.length === 0 ? [] : this.#submissions(step, rowCount)
				const adjustedCounts =
					index === last && rawCounts.length > 0
						? rawCounts.with(-1, (rawCounts.at(-1) ?? 0) + readout.length)
						: rawCounts
				const fused = this.#fuseSubmissionGroups(
					rawPasses,
					adjustedCounts,
					rowCount,
					this.#activeBuffers().length + (step.rotarySlice === undefined ? 0 : 1),
				)
				const statements = await Promise.all(fused.passes.map((pass) => this.#preparePass(pass)))
				return {
					...step,
					passes: fused.passes,
					statements,
					counts: fused.counts,
					bucketBytes: fused.bucketBytes,
				}
			}),
		)
		const ledger = this.#ledgerReadback()
		const windows = [...readbacks, ...ledger]
		const bytes = await this.#submit(runs, windows, check, tail)
		const [slices] = windows.reduce<[ArrayBuffer[], number]>(
			([acc, cursor], [, length]) => {
				const size = length >= 4 ? length : 0
				acc.push(bytes.slice(cursor, cursor + size))
				return [acc, cursor + size]
			},
			[[], 0],
		)
		const words = ledger.length === 0 ? undefined : slices.at(-1)
		if (words !== undefined) this.#settleLedger(new Uint32Array(words))
		check()
		return ledger.length === 0 ? slices : slices.slice(0, -1)
	}

	// Submits every run's pass groups in order, one `@orkestrel/wgsl` batch per group, the last one
	// carrying the tail and the reads. Each group records inside its own error scopes after the device
	// finishes the command's group `FORWARD_FLIGHT` before it, and every group but the command's first
	// calls `check` as it records, so an abort stops the submissions between two groups. Each group's
	// settlement joins `executions`, which the caller awaits whole before it trusts the reads.
	async #launchRuns(
		runs: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly past?: number
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly statements: ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
			readonly counts: readonly number[]
			readonly keepDeltaRound?: boolean
			readonly bucketBytes?: number
		}>,
		readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		check: () => void,
		executions: Array<Promise<void>>,
		phase: string,
		tail?: {
			readonly uploads?: (batch: WGSLBatchInterface) => void
			readonly encode: (batch: WGSLBatchInterface) => void
		},
	): Promise<{
		readonly settled: ReadonlyArray<Promise<void>>
		readonly read: Promise<ArrayBuffer> | undefined
	}> {
		const state = this.#stateBuffer
		const { normed, projected } = this.#stateLayout
		const { dimension, delta } = this.#context.architecture
		const last = runs.length - 1
		const deltaStride = delta === undefined ? 0 : computeDeltaProjection(delta)
		const maxBucketBytes = Math.max(0, ...runs.map((run) => run.bucketBytes ?? 0))
		const imageRows = runs.map((run) => (run.images === undefined ? 0 : (run.ids ?? []).length))
		const imageBytes = 4 * dimension * Math.max(0, ...imageRows)
		const dispatches = runs.reduce((sum, run) => sum + run.passes.length, 0)
		// #submit and #prefill reserved the largest need, keeping every run's windows on one buffer.
		const expertBucket = maxBucketBytes > 0 ? this.#expertBucketBuffer : undefined
		const multimodal = imageBytes > 0 ? this.#multimodalBuffer : undefined
		const plans = runs.flatMap((run, index) => {
			const { ids, passes, counts, keepDeltaRound } = run
			const convolved = keepDeltaRound === true && (ids?.length ?? 0) > 0
			// Only the last run submits with no pass, to carry the readback.
			const groups = counts.length > 0 ? counts : index === last ? [0] : []
			return groups.reduce<{
				readonly start: number
				readonly rounds: number
				readonly items: ReadonlyArray<{
					readonly run: (typeof runs)[number]
					readonly opens: boolean
					readonly start: number
					readonly end: number
					readonly convolves: readonly number[]
					readonly rounds: number
				}>
			}>(
				(planned, size, group) => {
					const { start, rounds } = planned
					const end = start + size
					const convolves = convolved
						? passes
								.slice(start, end)
								.flatMap((pass, offset) => (pass.program === 'convolve' ? [start + offset] : []))
						: []
					return {
						start: end,
						rounds: rounds + convolves.length,
						items: [...planned.items, { run, opens: group === 0, start, end, convolves, rounds }],
					}
				},
				{ start: 0, rounds: 0, items: [] },
			).items
		})
		const from = executions.length
		const reads: Array<Promise<ArrayBuffer>> = []
		for (const [position, { run, opens, start, end, convolves, rounds }] of plans.entries()) {
			const { ids, images, rotarySlice, passes, statements } = run
			await executions.at(-FORWARD_FLIGHT)
			await this.#scoped(phase, dispatches, () =>
				this.#launch(check, executions, (batch) => {
					if (position === 0) tail?.uploads?.(batch)
					const rotaryOverride = rotarySlice === undefined ? undefined : this.#rotaryOverrideBuffer
					const buffers = this.#activeBuffers(rotaryOverride, expertBucket)
					if (opens) {
						if (rotaryOverride !== undefined && rotarySlice !== undefined) {
							batch.write({ buffer: rotaryOverride }, rotarySlice)
						}
						if (ids !== undefined && ids.length > 0) {
							batch.write({ buffer: state, offset: 4 * normed }, Uint32Array.from(ids))
							if (this.#singleTableBuffer !== undefined) {
								this.#writeSingleTable(batch, run.past ?? 0, ids.length)
							}
						}
						if (multimodal !== undefined && images !== undefined) {
							this.#writeImages(batch, multimodal, images)
						}
					}
					if (position === 0) this.#clearLedger(batch)
					const slots = this.#roundBuffer === undefined ? [] : convolves
					const segmentEnds = [...slots, end]
					for (const [seg, segStart] of [start, ...slots].entries()) {
						const segEnd = segmentEnds[seg] ?? end
						this.#encodePasses(
							batch,
							statements.slice(segStart, segEnd),
							passes.slice(segStart, segEnd),
							buffers,
						)
						if (seg < slots.length && this.#roundBuffer !== undefined) {
							batch.copy(
								{ buffer: state, offset: 4 * projected },
								{
									buffer: this.#roundBuffer,
									offset: 4 * (rounds + seg) * this.#roundCapacityRows * deltaStride,
								},
								4 * (ids?.length ?? 0) * deltaStride,
							)
						}
					}
					if (opens && multimodal !== undefined && images !== undefined) {
						this.#copyImages(batch, multimodal, images)
					}
					if (position === plans.length - 1) {
						tail?.encode(batch)
						const read = this.#recordState(batch, readbacks)
						if (read !== undefined) reads.push(read)
					}
				}),
			)
		}
		return { settled: executions.slice(from), read: reads[0] }
	}

	// Records and submits one batch, calling `check` first when the command submitted one before it.
	#launch<T>(
		check: () => void,
		executions: Array<Promise<void>>,
		record: (batch: WGSLBatchInterface) => T,
	): T {
		if (executions.length > 0) {
			check()
			checkDestroyed(this.#destroyed, 'The forward')
		}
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

	// Submits every run's pass groups through `#launchRuns` and returns the reads once every
	// submission settles.
	async #submit(
		runs: ReadonlyArray<{
			readonly ids?: readonly number[]
			readonly past?: number
			readonly images?: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
			readonly rotarySlice?: Float32Array<ArrayBuffer>
			readonly passes: readonly PassDispatch[]
			readonly statements: ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
			readonly counts: readonly number[]
			readonly keepDeltaRound?: boolean
			readonly bucketBytes?: number
		}>,
		readbacks: ReadonlyArray<readonly [byteOffset: number, byteLength: number]>,
		check: () => void,
		tail?: {
			readonly uploads?: (batch: WGSLBatchInterface) => void
			readonly encode: (batch: WGSLBatchInterface) => void
		},
	): Promise<ArrayBuffer> {
		const dispatches = runs.reduce((sum, run) => sum + run.passes.length, 0)
		const { dimension } = this.#context.architecture
		const maxBucketBytes = Math.max(0, ...runs.map((run) => run.bucketBytes ?? 0))
		const maxImageBytes = Math.max(
			0,
			...runs.map((run) => (run.images === undefined ? 0 : 4 * dimension * (run.ids ?? []).length)),
		)
		const needRotary = runs.some((run) => run.rotarySlice !== undefined)
		const maxRotary = Math.max(0, ...runs.map((run) => run.rotarySlice?.byteLength ?? 0))
		const needRound = runs.some((run) => run.keepDeltaRound === true)
		const maxRoundRows = Math.max(
			0,
			...runs.map((run) => (run.keepDeltaRound === true ? (run.ids?.length ?? 0) : 0)),
		)
		if (needRotary || needRound || maxBucketBytes > 0 || maxImageBytes > 0) {
			await this.#reserveStepBuffers('forward', dispatches, {
				rotaryBytes: needRotary ? maxRotary : undefined,
				roundRows: needRound ? maxRoundRows : undefined,
				bucketBytes: maxBucketBytes > 0 ? maxBucketBytes : undefined,
				multimodalBytes: maxImageBytes > 0 ? maxImageBytes : undefined,
			})
		}
		check()
		checkDestroyed(this.#destroyed, 'The forward')
		return this.#finishBatches(async (executions) => {
			const { read } = await this.#launchRuns(runs, readbacks, check, executions, 'forward', tail)
			await Promise.all(executions)
			return read === undefined ? new ArrayBuffer(0) : await read
		})
	}

	// Runs one command after every command before it settles, keeping the queue alive past a rejection
	// and mapping a failure outside a submission, such as a bind on a lost device.
	#serialize<T>(work: () => Promise<T>): Promise<T> {
		const run = this.#tail.then(async () => {
			await this.#upload
			try {
				const value = await work()
				// A write alone reports no loss, so the session's status decides.
				if (this.#session.status !== 'failed') return value
				const lost = await this.#readLoss()
				throw new InferError(
					`The graphics device failed under the command${lost === undefined ? '' : `; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}`}.`,
					{
						code: 'DEVICE',
						...(lost === undefined
							? {}
							: { context: { lost: { reason: lost.reason, message: lost.message } } }),
					},
				)
			} catch (cause) {
				throw await this.#refuse(cause)
			}
		})
		this.#tail = run.then(
			() => undefined,
			() => undefined,
		)
		return run
	}

	// Picks the `@orkestrel/wgsl` program a planned pass runs from `FORWARD_FAMILIES` or
	// `FORWARD_PROGRAMS`, narrowing each selection on its program.
	#selectProgram(pass: PassDispatch): WGSLProgram {
		const selection = resolvePassProgram(pass)
		switch (selection.program) {
			case 'multiply':
				return FORWARD_FAMILIES.multiply[selection.format][selection.entry]
			case 'multiplyBitset':
				return FORWARD_FAMILIES.multiplyBitset[selection.format][selection.entry]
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
			case 'ropeCache':
				return FORWARD_PROGRAMS.ropeCache[selection.entry]
			case 'lora':
				return FORWARD_PROGRAMS.lora[selection.entry]
			case 'addNorm':
				return FORWARD_PROGRAMS.addNorm[selection.entry]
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

	// Validates a 64-lane subgroup readback: contiguous lanes `[0..span-1]` and XOR-1 partner match.
	#isValidSubgroupLayout(words: Uint32Array): boolean {
		if (words.length !== 192) return false
		const span = words[1] ?? 0
		if (span < 4 || span > 64 || (span & (span - 1)) !== 0) return false
		for (let idx = 0; idx < 64; idx += 1) {
			const lane = words[idx * 3] ?? -1
			const width = words[idx * 3 + 1] ?? -1
			const paired = words[idx * 3 + 2] ?? -1
			const expected = idx % span
			if (width !== span || lane !== expected || paired !== (expected ^ 1)) return false
		}
		return true
	}

	// Probes `subgroup_invocation_id` contiguity once per device, destroying both scratch buffers.
	async #probeSubgroupLayout(): Promise<boolean> {
		const device = this.#device
		if (
			typeof device.createShaderModule !== 'function' ||
			typeof device.createComputePipelineAsync !== 'function' ||
			typeof device.createBindGroup !== 'function' ||
			typeof device.createCommandEncoder !== 'function' ||
			typeof device.createBuffer !== 'function'
		) {
			return false
		}
		const byteLength = 64 * 3 * 4
		const storage = device.createBuffer({
			size: byteLength,
			usage: WGSL_USAGE.storage | WGSL_USAGE.source,
		})
		const staging = device.createBuffer({
			size: byteLength,
			usage: WGSL_USAGE.destination | WGSL_USAGE.read,
		})
		try {
			const module = device.createShaderModule({
				code: /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) idx: u32,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_size) span: u32,
) {
	let paired = subgroupShuffleXor(lane, 1u);
	out[idx * 3u + 0u] = lane;
	out[idx * 3u + 1u] = span;
	out[idx * 3u + 2u] = paired;
}
`,
			})
			const pipeline = await device.createComputePipelineAsync({
				layout: 'auto',
				compute: { module, entryPoint: 'main' },
			})
			const bind = device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: [{ binding: 0, resource: { buffer: storage } }],
			})
			const encoder = device.createCommandEncoder()
			const pass = encoder.beginComputePass()
			pass.setPipeline(pipeline)
			pass.setBindGroup(0, bind)
			pass.dispatchWorkgroups(1)
			pass.end()
			encoder.copyBufferToBuffer(storage, 0, staging, 0, byteLength)
			device.queue.submit([encoder.finish()])
			await staging.mapAsync(WGSL_USAGE.read)
			const copy = new Uint32Array(staging.getMappedRange().slice(0))
			staging.unmap()
			return this.#isValidSubgroupLayout(copy)
		} catch {
			return false
		} finally {
			storage.destroy()
			staging.destroy()
		}
	}

	// Runs the cached per-device subgroup probe before compiling shaders; downgrades cleanly on failure.
	#ensureSubgroups(): Promise<void> {
		if (!this.#features.subgroups) return Promise.resolve()
		if (this.#subgroupProbe !== undefined) return this.#subgroupProbe
		const cached = GraphicsForward.#subgroupCache.get(this.#device)
		const check = cached ?? this.#probeSubgroupLayout()
		if (cached === undefined) GraphicsForward.#subgroupCache.set(this.#device, check)
		this.#subgroupProbe = check.then(async (valid) => {
			if (valid || this.#destroyed) return
			this.#features = Object.freeze({ ...this.#features, subgroups: false })
			const previous = this.#session
			this.#session = createWGSLSession(this.#device, {
				extensions: { f16: this.#features.f16, subgroups: false },
				...this.#sessionConfig,
			})
			await previous.destroy()
		})
		return this.#subgroupProbe
	}

	// Prepares a program's statement once per program name on the session, dropping a failed
	// preparation so a later call retries it.
	#prepareNamed(program: WGSLProgram): Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> {
		const known = this.#statements.get(program.name)
		if (known !== undefined) return known
		const prepared = this.#ensureSubgroups()
			.then(() => this.#session.prepare(program))
			.then((statement) => {
				this.#resolvedStatements.set(program.name, statement)
				return statement
			})
			.catch((cause: unknown) => {
				this.#statements.delete(program.name)
				this.#resolvedStatements.delete(program.name)
				throw wrapWGSLError(cause)
			})
		this.#statements.set(program.name, prepared)
		return prepared
	}

	// Prepares the statement of the program a planned pass runs.
	#preparePass(pass: PassDispatch): Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> {
		return this.#prepareNamed(this.#selectProgram(pass))
	}

	// Resolves a pass list synchronously when all statements are cached; falls back to async prepare.
	#preparePasses(
		passes: readonly PassDispatch[],
	): Promise<ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>> {
		const cached: Array<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> = []
		for (const pass of passes) {
			const hit = this.#resolvedStatements.get(this.#selectProgram(pass).name)
			if (hit === undefined) {
				return Promise.all(passes.map((entry) => this.#preparePass(entry)))
			}
			cached.push(hit)
		}
		return Promise.resolve(cached)
	}

	// Records each pass as one dispatch of its prepared statement, bound to the device buffers its
	// bindings index.
	#encodePasses(
		batch: WGSLBatchInterface,
		statements: ReadonlyArray<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>,
		passes: readonly PassDispatch[],
		buffers: readonly GPUBuffer[],
	): void {
		for (const [index, pass] of passes.entries()) {
			const statement = statements[index]
			if (statement === undefined) {
				throw new InferError(
					`A graphics forward ${pass.program} pass holds no prepared statement.`,
					{
						code: 'ARGUMENT',
						context: { program: pass.program },
					},
				)
			}
			const { program } = statement
			batch.encode(
				statement.bind(buildPassBuffers(program, pass.bindings, buffers)),
				buildPassValues(program.uniform.struct, pass.parameters),
				pass.groups,
			)
		}
	}

	// Records reads of byte ranges of buffer 0 on a batch: one range reads directly, and several
	// coalesce into one staged `batch.read(spans)` call; a range under 4 bytes reads nothing.
	#recordState(
		batch: WGSLBatchInterface,
		ranges: ReadonlyArray<readonly [byteOffset: number, byteLength: number, buffer?: GPUBuffer]>,
	): Promise<ArrayBuffer> | undefined {
		const state = this.#stateBuffer
		const windows = ranges.filter(([, length]) => length >= 4)
		const [first] = windows
		if (first === undefined) return undefined
		if (windows.length === 1) return batch.read(first[2] ?? state, first[0], first[1])
		const read = batch
			.read(windows.map(([offset, size, buffer]) => ({ buffer: buffer ?? state, offset, size })))
			.then((parts) => joinBytes(parts.map((part) => new Uint8Array(part))).buffer)
		// A caller whose submission fails throws before it awaits the read.
		read.catch(() => undefined)
		return read
	}

	// Reads byte ranges of buffer 0, or of the buffer a range names, in one batch, packed in order; a
	// range under 4 bytes reads nothing.
	async #readState(
		ranges: ReadonlyArray<readonly [byteOffset: number, byteLength: number, buffer?: GPUBuffer]>,
	): Promise<ArrayBuffer> {
		if (ranges.every(([, length]) => length < 4)) return new ArrayBuffer(0)
		return this.#finishBatches(async (executions) => {
			const batch = this.#session.batch()
			try {
				const read = this.#recordState(batch, ranges)
				batch.submit()
				executions.push(this.#settle(batch))
				await Promise.all(executions)
				return read === undefined ? new ArrayBuffer(0) : await read
			} catch (cause) {
				if (!batch.submitted) batch.abort()
				throw cause
			}
		})
	}

	// Awaits submitted batch settlements on failure and maps any refusal cleanly.
	async #finishBatches<T>(
		work: (executions: Array<Promise<void>>) => Promise<T>,
		onRefuse?: (cause: unknown) => void,
	): Promise<T> {
		const executions: Array<Promise<void>> = []
		try {
			return await work(executions)
		} catch (cause) {
			await Promise.allSettled(executions)
			onRefuse?.(cause)
			throw await this.#refuse(cause)
		}
	}

	// Captures a synchronous callback result or thrown error without spanning an await.
	#runScoped<T>(
		record: () => T,
	): { readonly ok: true; readonly value: T } | { readonly ok: false; readonly cause: unknown } {
		try {
			return { ok: true, value: record() }
		} catch (cause) {
			return { ok: false, cause }
		}
	}

	// Runs a synchronous recording between a pushed `out-of-memory` and `validation` error scope pair,
	// popping both before any await, and refuses with DEVICE when either scope caught an error.
	async #scoped<T>(phase: string, dispatches: number, record: () => T): Promise<T> {
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const outcome = this.#runScoped(record)
		const validation = device.popErrorScope()
		const memory = device.popErrorScope()
		const scopes = Promise.all([validation, memory])
		if (!outcome.ok) {
			await scopes.catch(() => undefined)
			throw await this.#refuse(outcome.cause)
		}
		const [invalid, exhausted] = await scopes
		const error = invalid ?? exhausted
		if (error === null) return outcome.value
		const lost = await this.#readLoss()
		const named =
			lost === undefined
				? ''
				: `; the device was lost with the reason '${lost.reason}': ${JSON.stringify(lost.message)}`
		throw new InferError(
			`The graphics device refused the ${phase} work: ${error.message}${named}.`,
			{
				code: 'DEVICE',
				context: {
					phase,
					passes: dispatches,
					...(lost === undefined ? {} : { lost: { reason: lost.reason, message: lost.message } }),
				},
				cause: error,
			},
		)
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

	// Clears GPU batch slot tracking metadata after adapter/section swaps, resizing, or errors.
	#clearBatchSlots(): void {
		this.#batchSlots.length = 0
		this.#batchDeltaSlots = new WeakMap()
		this.#batchClock = 0
		this.#batchPlan = undefined
	}

	// Forgets only the slots a stopped batch wrote: an idle dirty slot holds rows no host page has.
	#dropBatchSlots(slots: readonly number[]): void {
		for (const slot of slots) {
			const meta = this.#batchSlots[slot]
			if (meta === undefined) continue
			if (meta.delta !== undefined) this.#batchDeltaSlots.delete(meta.delta)
			this.#batchSlots[slot] = { binding: '', pageIds: [], past: -1, lastUsed: 0, dirty: false }
		}
	}

	// Builds the canonical binding tag isolating VRAM batch KV/delta slots across adapter/patch swaps.
	#batchBindingKey(): string {
		const adapterPart =
			this.#adapter === undefined || this.#adapter.scale === 0
				? 'none'
				: `${this.#adapter.digest}:${this.#adapter.scale === 0 ? 0 : this.#adapter.scale}`
		const patchPart = this.#patch === undefined ? 'none' : this.#patch.digest
		return `${adapterPart}|${patchPart}`
	}

	// Computes the slot capacity needed so unmatched spans never evict an idle dirty GPU slot.
	#computeBatchSlotNeed(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		prefixPageIds: ReadonlyArray<readonly number[]>,
		stamps: ReadonlyArray<Float32Array | undefined>,
		attnCount: number,
		deltaCount: number,
		activeCount: number,
	): number {
		const capacity = this.#batchSlotCapacity
		if (capacity === 0) return activeCount
		const currentBinding = this.#batchBindingKey()
		const claimed = new Set<number>()
		const matched = Array.from({ length: spans.length }, () => false)
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0 || span.past === 0) continue
			const pageIds = prefixPageIds[index] ?? []
			if (deltaCount > 0 && span.delta !== undefined) {
				const deltaRec = this.#batchDeltaSlots.get(span.delta)
				if (
					deltaRec !== undefined &&
					deltaRec.binding === currentBinding &&
					deltaRec.slot >= 0 &&
					deltaRec.slot < capacity &&
					!claimed.has(deltaRec.slot) &&
					deltaRec.past === span.past &&
					this.#matchesStamp(stamps[index], deltaRec.stamp)
				) {
					const meta = this.#batchSlots[deltaRec.slot]
					const kvHit =
						attnCount === 0 ||
						(meta !== undefined &&
							meta.binding === currentBinding &&
							meta.past === span.past &&
							this.#matchesPageIds(meta.pageIds, pageIds))
					if (
						meta !== undefined &&
						meta.binding === currentBinding &&
						meta.delta === span.delta &&
						kvHit
					) {
						claimed.add(deltaRec.slot)
						matched[index] = true
					}
				}
			} else if (attnCount > 0) {
				const pageCandidate = this.#batchSlots.findIndex(
					(meta, slotIdx) =>
						!claimed.has(slotIdx) &&
						meta.binding === currentBinding &&
						meta.past === span.past &&
						this.#matchesPageIds(meta.pageIds, pageIds),
				)
				if (pageCandidate >= 0) {
					claimed.add(pageCandidate)
					matched[index] = true
				}
			}
		}
		let unmatched = 0
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0 || matched[index]) continue
			if (deltaCount > 0 && span.delta !== undefined) {
				const prev = this.#batchDeltaSlots.get(span.delta)
				if (
					prev !== undefined &&
					prev.binding === currentBinding &&
					prev.slot >= 0 &&
					prev.slot < capacity &&
					!claimed.has(prev.slot) &&
					this.#batchSlots[prev.slot]?.binding === currentBinding &&
					this.#batchSlots[prev.slot]?.delta === span.delta
				) {
					claimed.add(prev.slot)
					continue
				}
			}
			unmatched += 1
		}
		let freeClean = 0
		for (let slot = 0; slot < capacity; slot += 1) {
			if (!claimed.has(slot) && !(this.#batchSlots[slot]?.dirty ?? false)) {
				freeClean += 1
			}
		}
		return Math.max(activeCount, capacity + Math.max(0, unmatched - freeClean))
	}

	// Registers a GPU buffer once in `extras` and returns its index past `baseCount`.
	#indexBuffer(
		baseCount: number,
		extras: GPUBuffer[],
		indexMap: Map<GPUBuffer, number>,
		buffer: GPUBuffer,
	): number {
		const existing = indexMap.get(buffer)
		if (existing !== undefined) return existing
		const assigned = baseCount + extras.length
		extras.push(buffer)
		indexMap.set(buffer, assigned)
		return assigned
	}

	// Packs one layer-major batch slot window of `slots` slots across `layerCount` layers into bank
	// buffers capped at `min(PASS_BANK_CAP, limits.buffer)` with `limits.alignment`-aligned slices.
	#allocateBatchWindow(slots: number, layerCount: number, layerBytes: number): BatchWindow {
		const sliceBytes = slots * layerBytes
		const bankCap = Math.min(PASS_BANK_CAP, this.#limits.buffer)
		const alignment = this.#limits.alignment
		const { bankSizes, placements } = Array.from({ length: layerCount }).reduce<{
			readonly bankSizes: readonly number[]
			readonly placements: ReadonlyArray<{ readonly bankIndex: number; readonly offset: number }>
		}>(
			(acc) => {
				const tail = acc.bankSizes.at(-1)
				const aligned = tail === undefined ? 0 : alignOffset(tail, alignment)
				const joined = tail !== undefined && aligned + sliceBytes <= bankCap
				const offset = joined ? aligned : 0
				const bankIndex = joined ? acc.bankSizes.length - 1 : acc.bankSizes.length
				const nextSizes = joined
					? [...acc.bankSizes.slice(0, -1), offset + sliceBytes]
					: [...acc.bankSizes, offset + sliceBytes]
				return {
					bankSizes: nextSizes,
					placements: [...acc.placements, { bankIndex, offset }],
				}
			},
			{ bankSizes: [], placements: [] },
		)
		const buffers: GPUBuffer[] = []
		try {
			for (const size of bankSizes) {
				buffers.push(createPassBuffer(this.#device, Math.max(16, size)))
			}
		} catch (cause) {
			for (const buffer of buffers) buffer.destroy()
			throw cause
		}
		const layers = placements.map(({ bankIndex, offset }) => {
			const buffer = buffers[bankIndex]
			if (buffer === undefined) {
				throw new InferError(`Batch window bank ${bankIndex} was not allocated.`, {
					code: 'DEVICE',
					context: { bankIndex, banks: buffers.length },
				})
			}
			return { buffer, offset, size: sliceBytes }
		})
		return { slots, buffers, layers }
	}

	// Lazily grows layer-major banked attention and delta slot windows to hold `neededSlots` slots
	// under awaited WebGPU error scopes, keeping earlier live windows and warm slot metadata intact
	// if any allocation or copy fails asynchronously with OOM.
	async #ensureBatchWindows(
		neededSlots: number,
		formatMismatch: boolean,
		attnCount: number,
		attnLayerBytes: number,
		attnWindowSlots: number,
		deltaCount: number,
		deltaLayerBytes: number,
		deltaWindowSlots: number,
		batchSlotFormat: CacheFormat,
	): Promise<readonly GPUBuffer[]> {
		const baseAttn = formatMismatch ? [] : this.#batchAttnWindows
		const baseDelta = formatMismatch ? [] : this.#batchDeltaWindows
		const oldCap = formatMismatch ? 0 : this.#batchSlotCapacity
		const targetSlots = Math.max(1, neededSlots, oldCap)
		const attnSatisfied =
			attnCount === 0 ||
			(baseAttn.length >= Math.ceil(targetSlots / attnWindowSlots) && targetSlots <= oldCap)
		const deltaSatisfied =
			deltaCount === 0 ||
			(baseDelta.length >= Math.ceil(targetSlots / deltaWindowSlots) && targetSlots <= oldCap)
		if (!formatMismatch && attnSatisfied && deltaSatisfied) {
			return []
		}
		const retired: GPUBuffer[] = formatMismatch
			? [
					...this.#batchAttnWindows.flatMap((win) => win.buffers),
					...this.#batchDeltaWindows.flatMap((win) => win.buffers),
				]
			: []
		const stagedBuffers: GPUBuffer[] = []
		const stagedAttn: Array<{ readonly winIdx: number; readonly allocated: BatchWindow }> = []
		const stagedDelta: Array<{ readonly winIdx: number; readonly allocated: BatchWindow }> = []
		const copies: Array<{
			readonly src: GPUBuffer
			readonly srcOff: number
			readonly dst: GPUBuffer
			readonly dstOff: number
			readonly bytes: number
		}> = []
		try {
			await this.#scoped('batch', 0, () => {
				if (attnCount > 0 && attnWindowSlots > 0) {
					const neededWindows = Math.ceil(targetSlots / attnWindowSlots)
					for (let winIdx = 0; winIdx < neededWindows; winIdx += 1) {
						const desiredSlots = Math.min(attnWindowSlots, targetSlots - winIdx * attnWindowSlots)
						const existing = baseAttn[winIdx]
						if (existing !== undefined && existing.slots === desiredSlots) continue
						const allocated = this.#allocateBatchWindow(desiredSlots, attnCount, attnLayerBytes)
						for (const buffer of allocated.buffers) stagedBuffers.push(buffer)
						stagedAttn.push({ winIdx, allocated })
						if (existing !== undefined && existing.slots > 0) {
							const copyBytes = existing.slots * attnLayerBytes
							for (let layer = 0; layer < attnCount; layer += 1) {
								const srcSlice = existing.layers[layer]
								const dstSlice = allocated.layers[layer]
								if (srcSlice !== undefined && dstSlice !== undefined && copyBytes > 0) {
									copies.push({
										src: srcSlice.buffer,
										srcOff: srcSlice.offset,
										dst: dstSlice.buffer,
										dstOff: dstSlice.offset,
										bytes: copyBytes,
									})
								}
							}
							for (const oldBuf of existing.buffers) retired.push(oldBuf)
						}
					}
				}
				if (deltaCount > 0 && deltaWindowSlots > 0) {
					const neededWindows = Math.ceil(targetSlots / deltaWindowSlots)
					for (let winIdx = 0; winIdx < neededWindows; winIdx += 1) {
						const desiredSlots = Math.min(deltaWindowSlots, targetSlots - winIdx * deltaWindowSlots)
						const existing = baseDelta[winIdx]
						if (existing !== undefined && existing.slots === desiredSlots) continue
						const allocated = this.#allocateBatchWindow(desiredSlots, deltaCount, deltaLayerBytes)
						for (const buffer of allocated.buffers) stagedBuffers.push(buffer)
						stagedDelta.push({ winIdx, allocated })
						if (existing !== undefined && existing.slots > 0) {
							const copyBytes = existing.slots * deltaLayerBytes
							for (let layer = 0; layer < deltaCount; layer += 1) {
								const srcSlice = existing.layers[layer]
								const dstSlice = allocated.layers[layer]
								if (srcSlice !== undefined && dstSlice !== undefined && copyBytes > 0) {
									copies.push({
										src: srcSlice.buffer,
										srcOff: srcSlice.offset,
										dst: dstSlice.buffer,
										dstOff: dstSlice.offset,
										bytes: copyBytes,
									})
								}
							}
							for (const oldBuf of existing.buffers) retired.push(oldBuf)
						}
					}
				}
			})
			if (copies.length > 0) {
				await this.#scoped('batch', 1, () => {
					const encoder = this.#device.createCommandEncoder()
					for (const item of copies) {
						encoder.copyBufferToBuffer(item.src, item.srcOff, item.dst, item.dstOff, item.bytes)
					}
					this.#device.queue.submit([encoder.finish()])
				})
			}
		} catch (cause) {
			for (const buffer of stagedBuffers) buffer.destroy()
			throw cause
		}
		if (formatMismatch) {
			this.#batchAttnWindows.length = 0
			this.#batchDeltaWindows.length = 0
			this.#clearBatchSlots()
		}
		for (const item of stagedAttn) this.#batchAttnWindows[item.winIdx] = item.allocated
		for (const item of stagedDelta) this.#batchDeltaWindows[item.winIdx] = item.allocated
		this.#batchSlotCapacity = targetSlots
		this.#batchSlotFormat = batchSlotFormat
		this.#batchAttnLayerBytes = attnLayerBytes
		this.#batchDeltaLayerBytes = deltaLayerBytes
		this.#batchAttnWindowSlots = attnWindowSlots
		this.#batchDeltaWindowSlots = deltaWindowSlots
		this.#batchPlan = undefined
		this.#batchSlots.push(
			...Array.from({ length: targetSlots - oldCap }, () => ({
				binding: '',
				pageIds: [],
				past: -1,
				lastUsed: 0,
				dirty: false,
			})),
		)
		return retired
	}

	// Lazily allocates or grows the dedicated descriptor table buffer for active batch slot windows
	// under an awaited error scope so OOM rolls back cleanly before retiring the old buffer.
	async #ensureBatchTableBuffer(
		neededBytes: number,
	): Promise<readonly [buffer: GPUBuffer, retired: GPUBuffer | undefined]> {
		const needed = alignOffset(Math.max(neededBytes, 16), 16)
		if (this.#batchTableBuffer !== undefined && needed <= this.#batchTableCapacity) {
			return [this.#batchTableBuffer, undefined]
		}
		if (needed > this.#limits.buffer || needed > this.#limits.binding) {
			throw new InferError(
				`A graphics forward batch table buffer of ${needed} bytes passes the device's limits of ${this.#limits.buffer} and ${this.#limits.binding}.`,
				{
					code: 'DEVICE',
					context: { bytes: needed, buffer: this.#limits.buffer, binding: this.#limits.binding },
				},
			)
		}
		const next = await this.#allocateScoped('batch', 0, (track) =>
			track(createPassBuffer(this.#device, needed)),
		)
		const previous = this.#batchTableBuffer
		this.#batchTableBuffer = next
		this.#batchTableCapacity = needed
		this.#batchPlan = undefined
		return [next, previous]
	}

	// Packs one `limits.alignment`-aligned descriptor table slice per active attention window and
	// per active delta window, writing `0xffffffff` for rows or spans belonging to other windows.
	#packBatchTables(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		rowOffsets: Uint32Array,
		spanSlots: readonly number[],
		total: number,
		singleSpanCount: number,
		activeAttnWindows: readonly number[],
		attnWindowSlots: number,
		attnLayerBytes: number,
		attnTableSliceStride: number,
		activeDeltaWindows: readonly number[],
		deltaWindowSlots: number,
		deltaLayerBytes: number,
		deltaTableBaseOffset: number,
		deltaTableSliceStride: number,
		totalTableBytes: number,
	): Uint32Array<ArrayBuffer> {
		const totalWords = totalTableBytes / 4
		if (this.#batchTable.length < totalWords) this.#batchTable = new Uint32Array(totalWords)
		const table = this.#batchTable
		const attnLayerWords = attnLayerBytes / 4
		const deltaLayerWords = deltaLayerBytes / 4
		const attnStrideWords = attnTableSliceStride / 4
		const deltaBaseWords = deltaTableBaseOffset / 4
		const deltaStrideWords = deltaTableSliceStride / 4
		for (let wPos = 0; wPos < activeAttnWindows.length; wPos += 1) {
			const winIdx = activeAttnWindows[wPos] ?? 0
			const sliceBase = wPos * attnStrideWords
			table[sliceBase] = attnLayerWords
			table[sliceBase + 1] = 4
			table[sliceBase + 2] = 4 + 2 * total
			table[sliceBase + 3] = 0
			for (let index = 0; index < spans.length; index += 1) {
				const span = spans[index]
				const count = spanRows[index] ?? 0
				const slot = spanSlots[index] ?? 0
				const baseRow = rowOffsets[index] ?? 0
				if (span === undefined || count === 0) continue
				const inWindow = Math.floor(slot / attnWindowSlots) === winIdx
				const localSlot = inWindow ? slot - winIdx * attnWindowSlots : 0xffffffff
				for (let step = 0; step < count; step += 1) {
					const rowOff = sliceBase + 4 + 2 * (baseRow + step)
					table[rowOff] = localSlot
					table[rowOff + 1] = inWindow ? span.past + step : 0
				}
			}
		}
		if (singleSpanCount > 0) {
			const singleSpans = spans.flatMap((span, index) =>
				(spanRows[index] ?? 0) === 1
					? [
							{
								slot: spanSlots[index] ?? 0,
								baseRow: rowOffsets[index] ?? 0,
								cold: span.past === 0 ? 1 : 0,
							},
						]
					: [],
			)
			for (let wPos = 0; wPos < activeDeltaWindows.length; wPos += 1) {
				const winIdx = activeDeltaWindows[wPos] ?? 0
				const sliceBase = deltaBaseWords + wPos * deltaStrideWords
				table[sliceBase] = deltaLayerWords
				table[sliceBase + 1] = 4
				table[sliceBase + 2] = 4
				table[sliceBase + 3] = 0
				for (let sPos = 0; sPos < singleSpans.length; sPos += 1) {
					const item = singleSpans[sPos]
					if (item === undefined) continue
					const inWindow = Math.floor(item.slot / deltaWindowSlots) === winIdx
					const entry = sliceBase + 4 + 4 * sPos
					table[entry] = inWindow ? item.slot - winIdx * deltaWindowSlots : 0xffffffff
					table[entry + 1] = inWindow ? item.baseRow : 0
					table[entry + 2] = inWindow ? item.cold : 1
					table[entry + 3] = 0
				}
			}
		}
		return table.subarray(0, totalWords)
	}

	// Compares two page-id prefix lists for exact identity.
	#matchesPageIds(left: readonly number[], right: readonly number[]): boolean {
		if (left.length !== right.length) return false
		for (let index = 0; index < left.length; index += 1) {
			if (left[index] !== right[index]) return false
		}
		return true
	}

	// Compares a span's step stamp against a recorded `computeDeltaStamp` fingerprint under
	// `Object.is` on all 8 entries, matching `matchesDeltaStamp` without a second stamp pass.
	#matchesStamp(live: Float32Array | undefined, recorded: Float32Array): boolean {
		if (live === undefined || live.length !== 8 || recorded.length !== 8) return false
		for (let index = 0; index < 8; index += 1) {
			if (!Object.is(live[index], recorded[index])) return false
		}
		return true
	}

	// Checks whether the cached batch plan was built for this step's packed row count, active slot
	// windows, per-window row counts, readouts, ledger window, and buffer identities in binding order.
	#matchesPlan(
		total: number,
		attnWindows: readonly number[],
		attnWindowRows: readonly number[],
		deltaWindows: readonly number[],
		deltaWindowRows: readonly number[],
		readouts: ReadonlyArray<{
			readonly row: number
			readonly selection: number | undefined
			readonly bitsetOffset: number | undefined
			readonly byteOffset: number
			readonly byteLength: number
		}>,
		ledger: readonly [byteOffset: number, byteLength: number] | undefined,
		buffers: readonly GPUBuffer[],
	): boolean {
		const plan = this.#batchPlan
		if (
			plan === undefined ||
			plan.total !== total ||
			plan.attnWindows.length !== attnWindows.length ||
			plan.attnWindowRows.length !== attnWindowRows.length ||
			plan.deltaWindows.length !== deltaWindows.length ||
			plan.deltaWindowRows.length !== deltaWindowRows.length ||
			plan.readouts.length !== readouts.length ||
			plan.buffers.length !== buffers.length ||
			plan.ledger?.[0] !== ledger?.[0] ||
			plan.ledger?.[1] !== ledger?.[1]
		) {
			return false
		}
		for (let index = 0; index < attnWindows.length; index += 1) {
			if (
				plan.attnWindows[index] !== attnWindows[index] ||
				plan.attnWindowRows[index] !== attnWindowRows[index]
			) {
				return false
			}
		}
		for (let index = 0; index < deltaWindows.length; index += 1) {
			if (
				plan.deltaWindows[index] !== deltaWindows[index] ||
				plan.deltaWindowRows[index] !== deltaWindowRows[index]
			) {
				return false
			}
		}
		for (let index = 0; index < readouts.length; index += 1) {
			const left = plan.readouts[index]
			const right = readouts[index]
			if (
				left === undefined ||
				right === undefined ||
				left.row !== right.row ||
				left.selection !== right.selection ||
				left.bitsetOffset !== right.bitsetOffset ||
				left.byteOffset !== right.byteOffset ||
				left.byteLength !== right.byteLength
			) {
				return false
			}
		}
		for (let index = 0; index < buffers.length; index += 1) {
			if (plan.buffers[index] !== buffers[index]) return false
		}
		return true
	}

	// Assigns each active span a unique GPU batch slot across warm hits, own-delta reclaims, and clean misses.
	#assignBatchSlots(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		prefixPageIds: ReadonlyArray<readonly number[]>,
		stamps: ReadonlyArray<Float32Array | undefined>,
		attnCount: number,
		attnHalfBytes: number,
		attnLayerBytes: number,
		attnWindowSlots: number,
		deltaCount: number,
		winElems: number,
		deltaLayerBytes: number,
		deltaWindowSlots: number,
		batchSlotFormat: CacheFormat,
	): { readonly assigned: readonly number[]; readonly reusedHit: readonly boolean[] } {
		const { groups, head } = this.#context.architecture
		const spanWidth = groups * head
		const capacity = this.#batchSlotCapacity
		const currentBinding = this.#batchBindingKey()
		const claimed = new Set<number>()
		const assigned: number[] = Array.from({ length: spans.length }, () => -1)
		const reusedHit: boolean[] = Array.from({ length: spans.length }, () => false)
		// Stage 1: claim warm KV+delta hits first so cold spans cannot evict them.
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0 || span.past === 0) continue
			const pageIds = prefixPageIds[index] ?? []
			if (deltaCount > 0 && span.delta !== undefined) {
				const deltaRec = this.#batchDeltaSlots.get(span.delta)
				if (
					deltaRec !== undefined &&
					deltaRec.binding === currentBinding &&
					deltaRec.slot >= 0 &&
					deltaRec.slot < capacity &&
					!claimed.has(deltaRec.slot) &&
					deltaRec.past === span.past &&
					this.#matchesStamp(stamps[index], deltaRec.stamp)
				) {
					const meta = this.#batchSlots[deltaRec.slot]
					const kvHit =
						attnCount === 0 ||
						(meta !== undefined &&
							meta.binding === currentBinding &&
							meta.past === span.past &&
							this.#matchesPageIds(meta.pageIds, pageIds))
					if (
						meta !== undefined &&
						meta.binding === currentBinding &&
						meta.delta === span.delta &&
						kvHit
					) {
						claimed.add(deltaRec.slot)
						assigned[index] = deltaRec.slot
						reusedHit[index] = true
					}
				}
			} else if (attnCount > 0) {
				const pageCandidate = this.#batchSlots.findIndex(
					(meta, slotIdx) =>
						!claimed.has(slotIdx) &&
						meta.binding === currentBinding &&
						meta.past === span.past &&
						this.#matchesPageIds(meta.pageIds, pageIds),
				)
				if (pageCandidate >= 0) {
					claimed.add(pageCandidate)
					assigned[index] = pageCandidate
					reusedHit[index] = true
				}
			}
		}
		// Stage 2: reclaim each missed hybrid span's own prior delta slot when available.
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0 || assigned[index] !== -1) continue
			if (deltaCount > 0 && span.delta !== undefined) {
				const prev = this.#batchDeltaSlots.get(span.delta)
				if (
					prev !== undefined &&
					prev.binding === currentBinding &&
					prev.slot >= 0 &&
					prev.slot < capacity &&
					!claimed.has(prev.slot) &&
					this.#batchSlots[prev.slot]?.binding === currentBinding &&
					this.#batchSlots[prev.slot]?.delta === span.delta
				) {
					claimed.add(prev.slot)
					assigned[index] = prev.slot
				}
			}
		}
		const primaryWindowSlots = attnCount > 0 ? attnWindowSlots : deltaWindowSlots
		const activeWindows = new Set<number>()
		if (primaryWindowSlots > 0) {
			for (const slot of claimed) {
				activeWindows.add(Math.floor(slot / primaryWindowSlots))
			}
		}
		// Stage 3: allocate clean (or oldest LRU) slots preferring active windows and upload CPU KV/delta.
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const count = spanRows[index] ?? 0
			if (span === undefined || count === 0) continue
			if (assigned[index] === -1) {
				const picked = this.#pickFreeBatchSlot(claimed, activeWindows, primaryWindowSlots)
				claimed.add(picked)
				assigned[index] = picked
				if (primaryWindowSlots > 0) {
					activeWindows.add(Math.floor(picked / primaryWindowSlots))
				}
			}
			const slot = assigned[index] ?? 0
			if (reusedHit[index]) continue
			const prevMeta = this.#batchSlots[slot]
			const pageBlock = span.pages[0]?.block ?? 1
			const prefixPageCount =
				attnCount === 0 || span.past === 0 ? 0 : Math.ceil(span.past / pageBlock)
			const kvHit =
				span.past > 0 &&
				(attnCount === 0 ||
					(prevMeta !== undefined &&
						prevMeta.binding === currentBinding &&
						prevMeta.past === span.past &&
						this.#matchesPageIds(prevMeta.pageIds, prefixPageIds[index] ?? [])))
			const deltaRec = span.delta === undefined ? undefined : this.#batchDeltaSlots.get(span.delta)
			const deltaHit =
				span.past > 0 &&
				(deltaCount === 0 ||
					(span.delta !== undefined &&
						deltaRec !== undefined &&
						deltaRec.binding === currentBinding &&
						deltaRec.slot === slot &&
						prevMeta?.binding === currentBinding &&
						prevMeta.delta === span.delta &&
						deltaRec.past === span.past &&
						this.#matchesStamp(stamps[index], deltaRec.stamp)))
			if (
				prevMeta?.delta !== undefined &&
				prevMeta.delta !== span.delta &&
				this.#batchDeltaSlots.get(prevMeta.delta)?.slot === slot
			) {
				this.#batchDeltaSlots.delete(prevMeta.delta)
			}
			this.#batchSlots[slot] = { binding: '', pageIds: [], past: -1, lastUsed: 0, dirty: false }
			if (span.past === 0) continue
			if (!kvHit && attnCount > 0 && attnWindowSlots > 0) {
				const winIdx = Math.floor(slot / attnWindowSlots)
				const localSlot = slot - winIdx * attnWindowSlots
				const attnWin = this.#batchAttnWindows[winIdx]
				const firstFormat = span.pages[0]?.format ?? 'F32'
				if (attnWin !== undefined && batchSlotFormat === 'Q8_0') {
					const q8RowBytes = computeCacheRowBytes(spanWidth, 'Q8_0')
					const kBuf = new Uint8Array(span.past * q8RowBytes)
					const vBuf = new Uint8Array(span.past * q8RowBytes)
					for (let aRank = 0; aRank < attnCount; aRank += 1) {
						const layerSlice = attnWin.layers[aRank]
						if (layerSlice === undefined) continue
						for (let pageIdx = 0; pageIdx < prefixPageCount; pageIdx += 1) {
							const page = span.pages[pageIdx]
							if (page === undefined) continue
							const startPos = pageIdx * pageBlock
							const rowsInPage = Math.min(pageBlock, span.past - startPos)
							const bytes = rowsInPage * q8RowBytes
							const kByte = aRank * 2 * page.block * page.stride
							const vByte = (aRank * 2 + 1) * page.block * page.stride
							kBuf.set(new Uint8Array(page.buffer, kByte, bytes), startPos * q8RowBytes)
							vBuf.set(new Uint8Array(page.buffer, vByte, bytes), startPos * q8RowBytes)
						}
						const baseByte = layerSlice.offset + localSlot * attnLayerBytes
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte, kBuf)
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte + attnHalfBytes, vBuf)
					}
				} else if (attnWin !== undefined && batchSlotFormat === 'F16') {
					const kBuf = new Uint16Array(span.past * spanWidth)
					const vBuf = new Uint16Array(span.past * spanWidth)
					for (let aRank = 0; aRank < attnCount; aRank += 1) {
						const layerSlice = attnWin.layers[aRank]
						if (layerSlice === undefined) continue
						for (let pageIdx = 0; pageIdx < prefixPageCount; pageIdx += 1) {
							const page = span.pages[pageIdx]
							if (page === undefined) continue
							const startPos = pageIdx * pageBlock
							const rowsInPage = Math.min(pageBlock, span.past - startPos)
							const elems = rowsInPage * spanWidth
							const kByte = aRank * 2 * page.block * page.stride
							const vByte = (aRank * 2 + 1) * page.block * page.stride
							kBuf.set(new Uint16Array(page.buffer, kByte, elems), startPos * spanWidth)
							vBuf.set(new Uint16Array(page.buffer, vByte, elems), startPos * spanWidth)
						}
						const baseByte = layerSlice.offset + localSlot * attnLayerBytes
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte, kBuf)
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte + attnHalfBytes, vBuf)
					}
				} else if (attnWin !== undefined) {
					const kBuf = new Float32Array(span.past * spanWidth)
					const vBuf = new Float32Array(span.past * spanWidth)
					for (let aRank = 0; aRank < attnCount; aRank += 1) {
						const layerSlice = attnWin.layers[aRank]
						if (layerSlice === undefined) continue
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
						const baseByte = layerSlice.offset + localSlot * attnLayerBytes
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte, kBuf)
						this.#device.queue.writeBuffer(layerSlice.buffer, baseByte + attnHalfBytes, vBuf)
					}
				}
			}
			if (!deltaHit && deltaCount > 0 && deltaWindowSlots > 0 && span.delta !== undefined) {
				const winIdx = Math.floor(slot / deltaWindowSlots)
				const localSlot = slot - winIdx * deltaWindowSlots
				const deltaWin = this.#batchDeltaWindows[winIdx]
				if (deltaWin !== undefined) {
					for (let dRank = 0; dRank < deltaCount; dRank += 1) {
						const layerSlice = deltaWin.layers[dRank]
						if (layerSlice === undefined) continue
						const win = span.delta.windows[dRank]
						const mat = span.delta.matrices[dRank]
						const deltaBase = layerSlice.offset + localSlot * deltaLayerBytes
						if (win !== undefined && win.byteLength > 0) {
							this.#device.queue.writeBuffer(
								layerSlice.buffer,
								deltaBase,
								win.buffer,
								win.byteOffset,
								win.byteLength,
							)
						}
						if (mat !== undefined && mat.byteLength > 0) {
							this.#device.queue.writeBuffer(
								layerSlice.buffer,
								deltaBase + 4 * winElems,
								mat.buffer,
								mat.byteOffset,
								mat.byteLength,
							)
						}
					}
				}
			}
		}
		return { assigned, reusedHit }
	}

	// Picks an unclaimed clean LRU GPU batch slot preferring already-active windows, falling back
	// to any clean slot, then oldest dirty slot in active windows, then any oldest dirty slot.
	#pickFreeBatchSlot(
		claimed: ReadonlySet<number>,
		activeWindows: ReadonlySet<number>,
		windowSlots: number,
	): number {
		const initial = {
			activeCleanSlot: -1,
			activeCleanUsed: Number.POSITIVE_INFINITY,
			anyCleanSlot: -1,
			anyCleanUsed: Number.POSITIVE_INFINITY,
			activeDirtySlot: -1,
			activeDirtyUsed: Number.POSITIVE_INFINITY,
			anyDirtySlot: 0,
			anyDirtyUsed: Number.POSITIVE_INFINITY,
		}
		const best = Array.from({ length: this.#batchSlotCapacity }, (_, slot) => slot).reduce<
			typeof initial
		>((acc, slot) => {
			if (claimed.has(slot)) return acc
			const meta = this.#batchSlots[slot]
			const used = meta?.lastUsed ?? 0
			const dirty = meta?.dirty ?? false
			const inActive = windowSlots > 0 && activeWindows.has(Math.floor(slot / windowSlots))
			if (!dirty) {
				return {
					...acc,
					...(inActive && used < acc.activeCleanUsed
						? { activeCleanUsed: used, activeCleanSlot: slot }
						: {}),
					...(used < acc.anyCleanUsed ? { anyCleanUsed: used, anyCleanSlot: slot } : {}),
				}
			}
			return {
				...acc,
				...(inActive && used < acc.activeDirtyUsed
					? { activeDirtyUsed: used, activeDirtySlot: slot }
					: {}),
				...(used < acc.anyDirtyUsed ? { anyDirtyUsed: used, anyDirtySlot: slot } : {}),
			}
		}, initial)
		if (best.activeCleanSlot >= 0) return best.activeCleanSlot
		if (best.anyCleanSlot >= 0) return best.anyCleanSlot
		if (best.activeDirtySlot >= 0) return best.activeDirtySlot
		return best.anyDirtySlot
	}

	// Uploads packed token ids, token 0 at each image row, each placed image row into the multimodal
	// buffer at its packed row, and packed per-row rotary angles.
	#uploadBatchInputs(
		spans: readonly BatchSpan[],
		spanRows: readonly number[],
		rowOffsets: Uint32Array,
		total: number,
		placed: ReadonlyArray<{
			readonly ids: readonly number[]
			readonly images: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
		}>,
		multimodal: GPUBuffer | undefined,
		rotaryOverride: GPUBuffer | undefined,
	): void {
		const { dimension, rotary } = this.#context.architecture
		const { normed } = this.#stateLayout
		const state = this.#stateBuffer
		if (this.#batchTokenIds.length < total) this.#batchTokenIds = new Uint32Array(total)
		const ids = this.#batchTokenIds
		ids.fill(0, 0, total)
		for (let index = 0; index < spans.length; index += 1) {
			const span = spans[index]
			const baseRow = rowOffsets[index] ?? 0
			const place = placed[index]
			if (span === undefined) continue
			if (place === undefined) {
				for (let step = 0; step < span.entries.length; step += 1) {
					const entry = span.entries[step]
					if (typeof entry === 'number') ids[baseRow + step] = entry
				}
				continue
			}
			ids.set(place.ids, baseRow)
			if (multimodal === undefined) continue
			for (const { row, values } of place.images) {
				if (values.byteLength >= 4) {
					this.#device.queue.writeBuffer(
						multimodal,
						4 * (baseRow + row) * dimension,
						values.buffer,
						values.byteOffset,
						values.byteLength,
					)
				}
			}
		}
		this.#device.queue.writeBuffer(state, 4 * normed, ids.buffer, ids.byteOffset, 4 * total)
		if (rotaryOverride !== undefined) {
			const pairs = rotary / 2
			const maxCoord = spans.reduce((best, span, index) => {
				const count = spanRows[index] ?? 0
				if (count === 0) return best
				const spanMax = span.positions.reduce(
					(inner, pos) =>
						pos === undefined ? inner : Math.max(inner, pos[0] ?? 0, pos[1] ?? 0, pos[2] ?? 0),
					span.past + count - 1,
				)
				return Math.max(best, spanMax)
			}, 0)
			this.#ensureRotaryTable(maxCoord + 1)
			if (this.#batchRotaryAngles.length < total * rotary) {
				this.#batchRotaryAngles = new Float32Array(total * rotary)
			}
			const rotOut = this.#batchRotaryAngles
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
			this.#device.queue.writeBuffer(
				rotaryOverride,
				0,
				rotOut.buffer,
				rotOut.byteOffset,
				4 * total * rotary,
			)
		}
	}

	// Plans every compute dispatch and GPU-to-GPU copy for one single-encoder batch iteration.
	#buildBatchOps(options: {
		readonly spans: readonly BatchSpan[]
		readonly spanRows: readonly number[]
		readonly rowOffsets: Uint32Array
		readonly spanSlots: readonly number[]
		readonly total: number
		readonly singleSpanCount: number
		readonly attendPast: number
		readonly placed: ReadonlyArray<{
			readonly ids: readonly number[]
			readonly images: ReadonlyArray<{ readonly row: number; readonly values: Float32Array }>
		}>
		readonly multimodal: GPUBuffer | undefined
		readonly activeAttnWindows: readonly number[]
		readonly attnWindowSlots: number
		readonly attnHalfBytes: number
		readonly attnLayerBytes: number
		readonly activeDeltaWindows: readonly number[]
		readonly deltaWindowSlots: number
		readonly deltaLayerBytes: number
		readonly tableBufIdx: number
		readonly attnTableSliceBytes: number
		readonly attnTableSliceStride: number
		readonly deltaTableBaseOffset: number
		readonly deltaTableSliceBytes: number
		readonly deltaTableSliceStride: number
		readonly bufferIndex: ReadonlyMap<GPUBuffer, number>
		readonly batchSlotFormat: CacheFormat
		readonly kvRowBytes: number
		readonly readouts: ReadonlyArray<{
			readonly row: number
			readonly selection: number | undefined
			readonly bitset: Uint32Array | undefined
			readonly bitsetOffset: number | undefined
			readonly byteOffset: number
			readonly byteLength: number
		}>
		readonly bitsetBuffer: GPUBuffer | undefined
		readonly bitsetBufIdx: number
		readonly selectTailElems: number
		readonly maxSelection: number
		readonly readoutChunkCap: number
		readonly batchReadoutBuffer: GPUBuffer | undefined
		readonly readoutBufIdx: number
		readonly rotaryBufIdx: number
		readonly bucketBufIdx: number
		readonly staging: GPUBuffer
		readonly readoutBytes: number
		readonly kvReadbackBytes: number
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
			singleSpanCount,
			attendPast,
			placed,
			multimodal,
			activeAttnWindows,
			attnWindowSlots,
			attnHalfBytes,
			attnLayerBytes,
			activeDeltaWindows,
			deltaWindowSlots,
			deltaLayerBytes,
			tableBufIdx,
			attnTableSliceBytes,
			attnTableSliceStride,
			deltaTableBaseOffset,
			deltaTableSliceBytes,
			deltaTableSliceStride,
			bufferIndex,
			batchSlotFormat,
			kvRowBytes,
			readouts,
			bitsetBuffer,
			bitsetBufIdx,
			selectTailElems,
			maxSelection,
			readoutChunkCap,
			batchReadoutBuffer,
			readoutBufIdx,
			rotaryBufIdx,
			bucketBufIdx,
			staging,
			readoutBytes,
			kvReadbackBytes,
		} = options
		const { architecture } = this.#context
		const { family, layers, dimension, queries, groups, head, rotary, vocabulary, epsilon, delta } =
			architecture
		const { gated, interleaved } = ARCHITECTURE_FAMILIES[family]
		const { projected, attended, residual, normed, gated: gatedOff, logits } = this.#stateLayout
		const stateBuf = this.#stateBuffer
		const state = this.#state()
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
		const deferredCopies: Array<{
			readonly op: 'copy'
			readonly src: GPUBuffer
			readonly srcOff: number
			readonly dst: GPUBuffer
			readonly dstOff: number
			readonly bytes: number
		}> = []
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
		const embPatch = this.#sectionLayout?.entries.get('top:token_embd')
		const [embOff, embBuf] =
			embPatch === undefined
				? resolvePassBank(this.#banks, this.#weights.embedding.offset)
				: [embPatch.offset, sectionBuffer]
		const embedPasses = buildEmbedPasses(
			this.#limits,
			state,
			embPatch === undefined
				? { ...this.#weights.embedding, offset: embOff }
				: { offset: embOff, format: 'F32', rows: embPatch.rows },
			{
				columns: dimension,
				ids: normed,
				destination: residual,
				count: total,
				buffer: embBuf,
			},
		)
		for (const pass of embedPasses) ops.push({ op: 'pass', pass })
		const { embedding } = resolveArchitectureScales(architecture)
		if (embedding !== 1) {
			const rows = { offset: residual, stride: dimension }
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
		// Image rows overwrite the `embed` stage's token 0 rows after its scale, so they enter block 0
		// as their caller's values, unscaled.
		for (const [index, place] of placed.entries()) {
			const baseRow = rowOffsets[index] ?? 0
			for (const { row, values } of place.images) {
				if (multimodal === undefined || values.byteLength < 4) continue
				ops.push({
					op: 'copy',
					src: multimodal,
					srcOff: 4 * (baseRow + row) * dimension,
					dst: stateBuf,
					dstOff: 4 * (residual + (baseRow + row) * dimension),
					bytes: values.byteLength,
				})
			}
		}
		for (let layer = 0; layer < layers; layer += 1) {
			const block = this.#weights.blocks[layer]
			const cache = this.#cachePlan.blocks[layer]
			if (block === undefined || cache === undefined) continue
			if (block.mixer === 'attention' && cache.mixer === 'attention') {
				const attnRank = this.#weights.blocks
					.slice(0, layer)
					.filter((item) => item.mixer === 'attention').length
				const attnPasses = buildAttentionPasses(layerInput, layer)
				const firstRotate = attnPasses.findIndex((pass) => pass.program === 'rotate')
				const attendIdx = attnPasses.findIndex((pass) => pass.program === 'attend')
				for (const pass of attnPasses.slice(0, firstRotate)) ops.push({ op: 'pass', pass })
				ops.push({
					op: 'pass',
					pass: buildRotatePass(this.#limits, state, 0, {
						base: projected,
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
						base: projected + keyed,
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
				// Dispatch each active attention slot window with its own layer slice and descriptor table slice.
				const layerValues = attnHalfBytes / 4
				const copyWidth = batchSlotFormat === 'F16' ? spanWidth / 2 : spanWidth
				const copyStride = kvRowBytes / 4
				const attendFast = batchSlotFormat !== 'F32' || !this.#context.strict
				for (let wPos = 0; wPos < activeAttnWindows.length; wPos += 1) {
					const winIdx = activeAttnWindows[wPos] ?? 0
					const layerSlice = this.#batchAttnWindows[winIdx]?.layers[attnRank]
					if (layerSlice === undefined) continue
					const cacheBufIdx = bufferIndex.get(layerSlice.buffer)
					if (cacheBufIdx === undefined) continue
					const cacheBind: PassBinding = {
						buffer: cacheBufIdx,
						offset: layerSlice.offset,
						size: layerSlice.size,
					}
					const tableBind: PassBinding = {
						buffer: tableBufIdx,
						offset: wPos * attnTableSliceStride,
						size: attnTableSliceBytes,
					}
					ops.push({
						op: 'pass',
						pass: buildCopyPass(this.#limits, state, {
							count: total,
							width: copyWidth,
							source: { offset: projected + keyed, stride: projection },
							destination: { offset: 0, stride: copyStride },
							cache: cacheBind,
							table: tableBind,
							format: batchSlotFormat,
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildCopyPass(this.#limits, state, {
							count: total,
							width: copyWidth,
							source: { offset: projected + keyed + spanWidth, stride: projection },
							destination: { offset: layerValues, stride: copyStride },
							cache: cacheBind,
							table: tableBind,
							format: batchSlotFormat,
						}),
					})
					ops.push({
						op: 'pass',
						pass: buildAttendPass(this.#limits, state, {
							query: { offset: projected, stride: projection, pitch },
							keys: 0,
							values: layerValues,
							span: copyStride,
							destination: { offset: attended, stride: width },
							past: attendPast,
							count: total,
							heads: queries,
							ratio: queries / groups,
							width: head,
							cache: cacheBind,
							table: tableBind,
							format: batchSlotFormat,
							variant: attendFast ? 'fast' : 'main',
							...(architecture.scales === undefined
								? {}
								: { scale: architecture.scales.attention }),
						}),
					})
				}
				for (let sIdx = 0; sIdx < spans.length; sIdx += 1) {
					const span = spans[sIdx]
					const count = spanRows[sIdx] ?? 0
					const slot = spanSlots[sIdx] ?? -1
					if (span === undefined || count === 0 || slot < 0 || attnWindowSlots <= 0) continue
					if (span.writeback !== false) {
						const winIdx = Math.floor(slot / attnWindowSlots)
						const localSlot = slot - winIdx * attnWindowSlots
						const layerSlice = this.#batchAttnWindows[winIdx]?.layers[attnRank]
						if (layerSlice === undefined) continue
						const slotKeysByte = layerSlice.offset + localSlot * attnLayerBytes
						const slotValsByte = slotKeysByte + attnHalfBytes
						const newKvBytes = count * kvRowBytes
						const appendOff = span.past * kvRowBytes
						const kvByte =
							readoutBytes + kvReadbacks.reduce((sum, item) => sum + 2 * item.count * kvRowBytes, 0)
						deferredCopies.push({
							op: 'copy',
							src: layerSlice.buffer,
							srcOff: slotKeysByte + appendOff,
							dst: staging,
							dstOff: kvByte,
							bytes: newKvBytes,
						})
						deferredCopies.push({
							op: 'copy',
							src: layerSlice.buffer,
							srcOff: slotValsByte + appendOff,
							dst: staging,
							dstOff: kvByte + newKvBytes,
							bytes: newKvBytes,
						})
						kvReadbacks.push({
							spanIndex: sIdx,
							attnRank,
							keyByte: kvByte,
							valByte: kvByte + newKvBytes,
							count,
						})
					}
				}
				for (const pass of attnPasses.slice(attendIdx + 1)) ops.push({ op: 'pass', pass })
			} else if (block.mixer === 'delta' && cache.mixer === 'delta' && delta !== undefined) {
				const deltaRank = this.#weights.blocks
					.slice(0, layer)
					.filter((item) => item.mixer === 'delta').length
				const deltaPasses = buildDeltaPasses(layerInput, layer)
				const convIdx = deltaPasses.findIndex((pass) => pass.program === 'convolve')
				const recurIdx = deltaPasses.findIndex((pass) => pass.program === 'recur')
				for (const pass of deltaPasses.slice(0, convIdx)) ops.push({ op: 'pass', pass })
				const tapsPatch = this.#sectionLayout?.entries.get(`${layer}:ssm_conv1d`)
				const [tapsOff, tapsBuf] =
					tapsPatch === undefined
						? resolvePassBank(this.#banks, block.taps)
						: [tapsPatch.offset, sectionBuffer]
				const winElems = (CONVOLUTION_TAPS - 1) * channels
				// Single-row spans run one `slots` pass per active delta window; multi-row spans bind their window slice.
				if (singleSpanCount > 0) {
					for (let wPos = 0; wPos < activeDeltaWindows.length; wPos += 1) {
						const winIdx = activeDeltaWindows[wPos] ?? 0
						const layerSlice = this.#batchDeltaWindows[winIdx]?.layers[deltaRank]
						if (layerSlice === undefined) continue
						const cacheBufIdx = bufferIndex.get(layerSlice.buffer)
						if (cacheBufIdx === undefined) continue
						const cacheBind: PassBinding = {
							buffer: cacheBufIdx,
							offset: layerSlice.offset,
							size: layerSlice.size,
						}
						const tableBind: PassBinding = {
							buffer: tableBufIdx,
							offset: deltaTableBaseOffset + wPos * deltaTableSliceStride,
							size: deltaTableSliceBytes,
						}
						const convSlots = buildConvolvePass(this.#limits, state, tapsOff, {
							rows: projected,
							stride: deltaStride,
							window: 0,
							count: singleSpanCount,
							channels,
							cold: false,
							buffer: tapsBuf,
						})
						ops.push({
							op: 'pass',
							pass: {
								...convSlots,
								groups: computePassGroups(singleSpanCount * Math.ceil(channels / 64), this.#limits),
								bindings: [...convSlots.bindings, cacheBind, tableBind],
								parameters: [...convSlots.parameters, 1],
							},
						})
					}
				}
				for (let sIdx = 0; sIdx < spans.length; sIdx += 1) {
					const span = spans[sIdx]
					const count = spanRows[sIdx] ?? 0
					const baseRow = rowOffsets[sIdx] ?? 0
					const slot = spanSlots[sIdx] ?? -1
					if (span === undefined || count <= 1 || slot < 0 || deltaWindowSlots <= 0) continue
					const winIdx = Math.floor(slot / deltaWindowSlots)
					const localSlot = slot - winIdx * deltaWindowSlots
					const layerSlice = this.#batchDeltaWindows[winIdx]?.layers[deltaRank]
					if (layerSlice === undefined) continue
					const cacheBufIdx = bufferIndex.get(layerSlice.buffer)
					if (cacheBufIdx === undefined) continue
					const cacheBind: PassBinding = {
						buffer: cacheBufIdx,
						offset: layerSlice.offset,
						size: layerSlice.size,
					}
					const localElem = (localSlot * deltaLayerBytes) / 4
					const cold = span.past === 0
					const rowBase = projected + baseRow * deltaStride
					const convPass = buildConvolvePass(this.#limits, state, tapsOff, {
						rows: rowBase,
						stride: deltaStride,
						window: localElem,
						count,
						channels,
						cold,
						buffer: tapsBuf,
						cache: cacheBind,
					})
					ops.push({ op: 'pass', pass: convPass })
				}
				for (const pass of deltaPasses.slice(convIdx + 1, recurIdx)) ops.push({ op: 'pass', pass })
				// `recur.slots` runs 128-lane heads only; other head widths keep one `slot` pass per span.
				const recurBatched = singleSpanCount > 0 && delta.head === 128
				if (recurBatched) {
					for (let wPos = 0; wPos < activeDeltaWindows.length; wPos += 1) {
						const winIdx = activeDeltaWindows[wPos] ?? 0
						const layerSlice = this.#batchDeltaWindows[winIdx]?.layers[deltaRank]
						if (layerSlice === undefined) continue
						const cacheBufIdx = bufferIndex.get(layerSlice.buffer)
						if (cacheBufIdx === undefined) continue
						const cacheBind: PassBinding = {
							buffer: cacheBufIdx,
							offset: layerSlice.offset,
							size: layerSlice.size,
						}
						const tableBind: PassBinding = {
							buffer: tableBufIdx,
							offset: deltaTableBaseOffset + wPos * deltaTableSliceStride,
							size: deltaTableSliceBytes,
						}
						const recurSlots = buildRecurPass(this.#limits, state, {
							rows: projected,
							cells: winElems,
							destination: { offset: gatedOff + inner, spacing: 2 * inner },
							count: singleSpanCount,
							keys: delta.keys,
							values: delta.values,
							width: delta.head,
							stride: deltaStride,
							cold: false,
						})
						ops.push({
							op: 'pass',
							pass: {
								...recurSlots,
								groups: computePassGroups(singleSpanCount * delta.values * 2, this.#limits),
								bindings: [state, cacheBind, tableBind],
								parameters: [...recurSlots.parameters, 1],
							},
						})
					}
				}
				for (let sIdx = 0; sIdx < spans.length; sIdx += 1) {
					const span = spans[sIdx]
					const count = spanRows[sIdx] ?? 0
					const baseRow = rowOffsets[sIdx] ?? 0
					const slot = spanSlots[sIdx] ?? -1
					if (span === undefined || count === 0 || slot < 0 || deltaWindowSlots <= 0) continue
					const winIdx = Math.floor(slot / deltaWindowSlots)
					const localSlot = slot - winIdx * deltaWindowSlots
					const layerSlice = this.#batchDeltaWindows[winIdx]?.layers[deltaRank]
					if (layerSlice === undefined) continue
					if (count > 1 || !recurBatched) {
						const cacheBufIdx = bufferIndex.get(layerSlice.buffer)
						if (cacheBufIdx === undefined) continue
						const cacheBind: PassBinding = {
							buffer: cacheBufIdx,
							offset: layerSlice.offset,
							size: layerSlice.size,
						}
						const localElem = (localSlot * deltaLayerBytes) / 4
						const rowBase = projected + baseRow * deltaStride
						const recurSlot = buildRecurPass(this.#limits, state, {
							rows: rowBase,
							cells: localElem + winElems,
							destination: {
								offset: gatedOff + inner + baseRow * 2 * inner,
								spacing: 2 * inner,
							},
							count,
							keys: delta.keys,
							values: delta.values,
							width: delta.head,
							stride: deltaStride,
							cold: span.past === 0,
							cache: cacheBind,
						})
						ops.push({ op: 'pass', pass: recurSlot })
					}
					if (span.delta !== undefined && span.writeback !== false) {
						const deltaByte =
							readoutBytes + kvReadbackBytes + deltaReadbacks.length * deltaLayerBytes
						deferredCopies.push({
							op: 'copy',
							src: layerSlice.buffer,
							srcOff: layerSlice.offset + localSlot * deltaLayerBytes,
							dst: staging,
							dstOff: deltaByte,
							bytes: deltaLayerBytes,
						})
						deltaReadbacks.push({ spanIndex: sIdx, deltaRank, byteOffset: deltaByte })
					}
				}
				for (const pass of deltaPasses.slice(recurIdx + 1)) ops.push({ op: 'pass', pass })
			}
			for (const pass of buildFeedPasses(layerInput, layer)) ops.push({ op: 'pass', pass })
		}
		if (readouts.length > 0) {
			const [normOffset, normBuffer] = this.#resolveOutputNorm()
			const [readoutMatrix, readoutBuffer] = this.#resolveReadoutMatrix()
			const firstReadout = readouts[0]?.row ?? 0
			const contiguous = readouts.every((entry, index) => entry.row === firstReadout + index)
			if (contiguous) {
				ops.push({
					op: 'pass',
					pass: buildNormalizePass(this.#limits, state, normOffset, {
						width: dimension,
						epsilon,
						count: readouts.length,
						heads: 1,
						source: {
							offset: residual + firstReadout * dimension,
							stride: dimension,
							pitch: dimension,
						},
						destination: { offset: normed, stride: dimension, pitch: dimension },
						...(normBuffer === 1 ? {} : { buffer: normBuffer }),
					}),
				})
			} else {
				for (let rIdx = 0; rIdx < readouts.length; rIdx += 1) {
					const srcRow = readouts[rIdx]?.row ?? 0
					ops.push({
						op: 'pass',
						pass: buildNormalizePass(this.#limits, state, normOffset, {
							width: dimension,
							epsilon,
							count: 1,
							heads: 1,
							source: {
								offset: residual + srcRow * dimension,
								stride: dimension,
								pitch: dimension,
							},
							destination: {
								offset: normed + rIdx * dimension,
								stride: dimension,
								pitch: dimension,
							},
							...(normBuffer === 1 ? {} : { buffer: normBuffer }),
						}),
					})
				}
			}
			if (readouts.length === 1 || batchReadoutBuffer === undefined) {
				const entry = readouts[0]
				const multPasses = buildMultiplyPasses(this.#limits, state, readoutMatrix, {
					columns: dimension,
					count: 1,
					source: normed,
					destination: { offset: logits, stride: vocabulary },
					...(readoutBuffer === 1 ? {} : { buffer: readoutBuffer }),
				})
				for (const pass of [...multPasses, ...this.#logitPasses(state, logits, 1, vocabulary)]) {
					ops.push({ op: 'pass', pass })
				}
				if (entry?.selection !== undefined) {
					if (entry.bitsetOffset !== undefined && bitsetBuffer !== undefined && bitsetBufIdx >= 0) {
						ops.push({
							op: 'pass',
							pass: {
								program: 'select',
								bindings: [state, { buffer: bitsetBufIdx, offset: 0, size: bitsetBuffer.size }],
								groups: computePassGroups(Math.ceil(vocabulary / 64), this.#limits),
								parameters: [5, logits, entry.bitsetOffset, 0, vocabulary, 0, 0],
							},
						})
					}
					const { passes: selectPasses, destination } = this.#planSelectPasses(entry.selection)
					for (const pass of selectPasses) ops.push({ op: 'pass', pass })
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * destination,
						dst: staging,
						dstOff: entry.byteOffset,
						bytes: entry.byteLength,
					})
				} else {
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * logits,
						dst: staging,
						dstOff: entry?.byteOffset ?? 0,
						bytes: 4 * vocabulary,
					})
				}
			} else {
				for (let c0 = 0; c0 < readouts.length; c0 += readoutChunkCap) {
					const cLen = Math.min(readoutChunkCap, readouts.length - c0)
					const readoutState: PassBinding = {
						buffer: readoutBufIdx,
						offset: 0,
						size: alignOffset(4 * (cLen * (dimension + vocabulary) + selectTailElems), 16),
					}
					ops.push({
						op: 'copy',
						src: stateBuf,
						srcOff: 4 * (normed + c0 * dimension),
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
					const chunkSlice = readouts.slice(c0, c0 + cLen)
					const chunkHasSel = chunkSlice.some((item) => item.selection !== undefined)
					if (!chunkHasSel) {
						ops.push({
							op: 'copy',
							src: batchReadoutBuffer,
							srcOff: 4 * cLen * dimension,
							dst: staging,
							dstOff: chunkSlice[0]?.byteOffset ?? 0,
							bytes: 4 * cLen * vocabulary,
						})
					} else {
						// Stage-1 scratch spans `512 * maxSelection` words that every row reuses in dispatch
						// order; each row's winner slot packs after it, so copies wait for the last dispatch.
						const scratchBase = cLen * (dimension + vocabulary)
						const chunkCopies: Array<{
							readonly op: 'copy'
							readonly src: GPUBuffer
							readonly srcOff: number
							readonly dst: GPUBuffer
							readonly dstOff: number
							readonly bytes: number
						}> = []
						let winnerCursor = scratchBase + 256 * 2 * maxSelection
						for (let rLocal = 0; rLocal < cLen; rLocal += 1) {
							const item = chunkSlice[rLocal]
							if (item === undefined) continue
							const logitRow = cLen * dimension + rLocal * vocabulary
							if (item.selection === undefined) {
								chunkCopies.push({
									op: 'copy',
									src: batchReadoutBuffer,
									srcOff: 4 * logitRow,
									dst: staging,
									dstOff: item.byteOffset,
									bytes: 4 * vocabulary,
								})
								continue
							}
							const k = item.selection
							const dest = winnerCursor
							winnerCursor += 2 * k
							if (
								item.bitsetOffset !== undefined &&
								bitsetBuffer !== undefined &&
								bitsetBufIdx >= 0
							) {
								ops.push({
									op: 'pass',
									pass: {
										program: 'select',
										bindings: [
											readoutState,
											{ buffer: bitsetBufIdx, offset: 0, size: bitsetBuffer.size },
										],
										groups: computePassGroups(Math.ceil(vocabulary / 64), this.#limits),
										parameters: [5, logitRow, item.bitsetOffset, 0, vocabulary, 0, 0],
									},
								})
							}
							const rawSel = buildSelectPasses(this.#limits, readoutState, {
								source: logitRow,
								scratch: scratchBase,
								destination: dest,
								length: vocabulary,
								limit: k,
							})
							const actualBlocks = Math.min(256, rawSel[0]?.parameters[6] ?? 1)
							for (const sPass of rawSel) {
								ops.push({
									op: 'pass',
									pass: {
										...sPass,
										parameters: [
											sPass.parameters[0] ?? 0,
											sPass.parameters[1] ?? 0,
											scratchBase,
											dest,
											vocabulary,
											k,
											actualBlocks,
										],
									},
								})
							}
							chunkCopies.push({
								op: 'copy',
								src: batchReadoutBuffer,
								srcOff: 4 * dest,
								dst: staging,
								dstOff: item.byteOffset,
								bytes: item.byteLength,
							})
						}
						for (const copyOp of this.#coalesceCopies(chunkCopies)) ops.push(copyOp)
					}
				}
			}
		}
		for (const copyOp of deferredCopies) ops.push(copyOp)
		return {
			ops: this.#fuseBatchOps(ops, bucketBufIdx < 0 ? 0 : total, bucketBufIdx),
			kvReadbacks,
			deltaReadbacks,
		}
	}

	// Merges each run of consecutive copies whose source and destination ranges abut into one copy,
	// keeping copy order.
	#coalesceCopies(
		copies: ReadonlyArray<{
			readonly op: 'copy'
			readonly src: GPUBuffer
			readonly srcOff: number
			readonly dst: GPUBuffer
			readonly dstOff: number
			readonly bytes: number
		}>,
	): ReadonlyArray<{
		readonly op: 'copy'
		readonly src: GPUBuffer
		readonly srcOff: number
		readonly dst: GPUBuffer
		readonly dstOff: number
		readonly bytes: number
	}> {
		const out: Array<{
			readonly op: 'copy'
			readonly src: GPUBuffer
			readonly srcOff: number
			readonly dst: GPUBuffer
			readonly dstOff: number
			readonly bytes: number
		}> = []
		for (const next of copies) {
			const prev = out[out.length - 1]
			if (
				prev !== undefined &&
				prev.src === next.src &&
				prev.dst === next.dst &&
				prev.srcOff + prev.bytes === next.srcOff &&
				prev.dstOff + prev.bytes === next.dstOff
			) {
				out[out.length - 1] = { ...prev, bytes: prev.bytes + next.bytes }
				continue
			}
			out.push(next)
		}
		return out
	}

	// Prepares and binds each planned pass once, keeping copies in order, and flags each `attend` pass
	// whose `past` uniform a cached plan patches per step.
	async #bindBatchOps(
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
		buffers: readonly GPUBuffer[],
	): Promise<
		ReadonlyArray<
			| {
					readonly op: 'copy'
					readonly src: GPUBuffer
					readonly srcOff: number
					readonly dst: GPUBuffer
					readonly dstOff: number
					readonly bytes: number
			  }
			| {
					readonly op: 'pass'
					readonly binding: WGSLBinding<WGSLSlotMap, WGSLFieldMap>
					readonly values: Record<string, number>
					readonly groups: readonly [number, number, number]
					readonly patchPast: boolean
			  }
		>
	> {
		const passes = ops.flatMap((entry) => (entry.op === 'pass' ? [entry.pass] : []))
		const statements = await this.#preparePasses(passes)
		const nextStatement = statements.values()
		return ops.map((item) => {
			if (item.op === 'copy') return item
			const statement = nextStatement.next().value
			if (statement === undefined) {
				throw new InferError(
					`A batch forward's ${item.pass.program} pass holds no prepared statement.`,
					{ code: 'ARGUMENT', context: { program: item.pass.program } },
				)
			}
			return {
				op: 'pass' as const,
				binding: statement.bind(buildPassBuffers(statement.program, item.pass.bindings, buffers)),
				values: { ...buildPassValues(statement.program.uniform.struct, item.pass.parameters) },
				groups: item.pass.groups,
				patchPast: item.pass.program === 'attend',
			}
		})
	}

	// Fuses each contiguous run of pass operations between copy barriers inside `#buildBatchOps`,
	// rewriting each fused run's qualifying expert passes to `tile32` when `tokenCount` reaches the
	// tile threshold, over the bucket buffer at `bucketBufIdx`.
	#fuseBatchOps(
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
		tokenCount: number,
		bucketBufIdx: number,
	): ReadonlyArray<
		| { readonly op: 'pass'; readonly pass: PassDispatch }
		| {
				readonly op: 'copy'
				readonly src: GPUBuffer
				readonly srcOff: number
				readonly dst: GPUBuffer
				readonly dstOff: number
				readonly bytes: number
		  }
	> {
		const options: PassFuseOptions = { limits: this.#limits, strict: this.#context.strict }
		const out: Array<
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
		const segment: PassDispatch[] = []
		for (const entry of ops) {
			if (entry.op === 'pass') {
				segment.push(this.#remapAdapterPass(entry.pass))
				continue
			}
			if (segment.length > 0) {
				const tiled = this.#applyExpertTile32(
					fusePasses(segment, options),
					tokenCount,
					bucketBufIdx,
				)
				for (const pass of tiled.passes) {
					out.push({ op: 'pass', pass })
				}
				segment.length = 0
			}
			out.push(entry)
		}
		if (segment.length > 0) {
			const tiled = this.#applyExpertTile32(fusePasses(segment, options), tokenCount, bucketBufIdx)
			for (const pass of tiled.passes) {
				out.push({ op: 'pass', pass })
			}
		}
		return out
	}

	// Returns how the device was lost, when it is lost by the time the host's queued tasks have run.
	async #readLoss(): Promise<GPUDeviceLostInfo | undefined> {
		await yieldTurn()
		return Promise.race([this.#device.lost, undefined])
	}
}
