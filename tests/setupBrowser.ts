import type {
	WGSLFieldMap,
	WGSLProgram,
	WGSLSlotMap,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import { createWGSLSession } from '@orkestrel/wgsl'
import type {
	AdapterInterface,
	BackboneInterface,
	BackwardInterface,
	ByteSourceInterface,
	DeviceChoiceResult,
	DeviceLimits,
	DeviceReading,
	ExecutorContext,
	ForwardOptions,
	OptimizerStep,
	ParameterState,
	PassDispatch,
	ShaderFeatures,
	TokenSpan,
	TrainPlan,
	VisionContext,
	WeightFormat,
} from '@src/core'
import type { Message, ProviderResult } from '@orkestrel/agent'
import type { GenerationParityReading, PassCase } from './setup.js'
import type { Matrix, MatrixCase, MatrixValue, RecorderInterface } from '@orkestrel/test'
import { createIndexedDBDatabase } from '@orkestrel/indexeddb'
import {
	Backbone,
	buildAttendPass,
	buildExpertPass,
	buildGatePass,
	buildHeadGGUF,
	buildMultiplyPasses,
	buildPassBuffers,
	buildPassValues,
	chooseDevice,
	computeMemoryLayout,
	computePieces,
	computeProjectorLayout,
	computeTopK,
	computeWeightLayout,
	createBackbone,
	createBatchScheduler,
	createGraphicsBackward,
	createGraphicsForward,
	createHead,
	createHTTPSource,
	createKernelBackward,
	createInferJudge,
	createInferProvider,
	createPassBuffer,
	createSampler,
	createSerialExecutor,
	createThreadExecutor,
	createTokenizer,
	digestBytes,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	fusePasses,
	GraphicsBackward,
	GraphicsEncoder,
	GraphicsForward,
	isInferError,
	KernelForward,
	LLAMA_TENSORS,
	LOAD_PIECES,
	MEMORY_PAGE,
	MemorySource,
	PIECE_LIMIT,
	readArchitecture,
	readDeviceLimits,
	readGGUFHeader,
	readProjector,
	readShaderFeatures,
	repackQ8_0Run,
	resolvePassProgram,
	resolveRequiredFeatures,
	resolveRequiredLimits,
	widenTensor,
	wrapWGSLError,
	writeProjectorWeights,
	writeWeights,
} from '@src/core'
import {
	CACHE_STORES,
	createCachedSource,
	createWebThreadHost,
	readDevice,
	type WorkerForwardOptions,
} from '@src/browser'
import { pickDefined } from '@orkestrel/contract'
import { createRelayProvider } from '@orkestrel/agent'
import { createRecorder, parseMatrix, requireValue } from '@orkestrel/test'
import browserRoutingMatrixSource from './fixtures/matrices/browserRouting.md?raw'
import {
	bindPassState,
	BLOCK_MATRICES,
	buildMultiplyCase,
	buildPassMatrix,
	buildProbeHeadFixtures,
	buildSeededProbeHeads,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyImage,
	checkPassOutput,
	collectGeneration,
	computeMultiplyDepth,
	computeNormRelative,
	computePassGamma,
	computePassProducts,
	createBackboneOptions,
	createBlockContext,
	createFloatBlockContext,
	createRecordingSource,
	cutState,
	drawPassValues,
	padPassBytes,
	PASS_BLOCK_BOUND,
	PASS_FLUSH,
	PASS_LIMITS,
	PASS_SHAPES,
	PASS_UNIT,
	pickKernelBackwardOptions,
	PROBE_CATEGORIES,
	PROBE_QUESTIONS,
	readRegion,
	TINY_HYBRID_LIMIT,
	writeMoEFormatSlice,
} from './setup.js'

/** Describes the device a pass case runs on: the device, its adapter's vendor and architecture, and its limits. */
export interface PassDevice {
	readonly device: GPUDevice
	readonly vendor: string
	readonly architecture: string
	readonly limits: DeviceLimits
}

/**
 * Opens the page's default WebGPU adapter's device with the adapter's own buffer and binding limits.
 *
 * @returns The device, its adapter's vendor and architecture, and its limits
 * @throws Thrown when the page offers no adapter
 */
export async function openPassDevice(): Promise<PassDevice> {
	const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
	const { vendor, architecture } = readDevice(adapter)
	const device = await adapter.requestDevice({
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	})
	return { device, vendor, architecture, limits: readDeviceLimits(device.limits) }
}

/**
 * Describes what `recordDevice` records of a device: each queue submission, each queue buffer write,
 * each error scope pushed and popped, each buffer and bind group created, and each compute pipeline
 * created, synchronously or not, in call order.
 */
export interface DeviceRecord {
	readonly submits: RecorderInterface<readonly [buffers: Iterable<GPUCommandBuffer>]>
	readonly writes: RecorderInterface<readonly [buffer: GPUBuffer, offset: number]>
	readonly pushes: RecorderInterface<readonly [filter: GPUErrorFilter]>
	readonly pops: RecorderInterface<readonly []>
	readonly buffers: RecorderInterface<readonly [buffer: GPUBuffer]>
	readonly groups: RecorderInterface<readonly [group: GPUBindGroup]>
	readonly pipelines: RecorderInterface<readonly [descriptor: GPUComputePipelineDescriptor]>
}

/**
 * Installs pass-through recorders over a device's queue submission, queue buffer writes, its error
 * scope push and pop, and its buffer, bind group, and compute pipeline creation: each call reaches
 * the device's own method with its own arguments and returns that method's result, and the record
 * keeps the call.
 *
 * @remarks
 * The recorders sit as own properties of the device and its queue, which shadow the prototype's
 * methods for this device alone and leave every other device and every runner global as it was.
 * Install it after the code under test creates what it must not record.
 *
 * @param device - The device to record, which the case owns
 * @returns The record, its recorders empty until the next call
 */
export function recordDevice(device: GPUDevice): DeviceRecord {
	const record: DeviceRecord = {
		submits: createRecorder<readonly [buffers: Iterable<GPUCommandBuffer>]>(),
		writes: createRecorder<readonly [buffer: GPUBuffer, offset: number]>(),
		pushes: createRecorder<readonly [filter: GPUErrorFilter]>(),
		pops: createRecorder<readonly []>(),
		buffers: createRecorder<readonly [buffer: GPUBuffer]>(),
		groups: createRecorder<readonly [group: GPUBindGroup]>(),
		pipelines: createRecorder<readonly [descriptor: GPUComputePipelineDescriptor]>(),
	}
	const submit = device.queue.submit.bind(device.queue)
	const write = device.queue.writeBuffer.bind(device.queue)
	const push = device.pushErrorScope.bind(device)
	const pop = device.popErrorScope.bind(device)
	const create = device.createBuffer.bind(device)
	const group = device.createBindGroup.bind(device)
	const pipeline = device.createComputePipeline.bind(device)
	const pending = device.createComputePipelineAsync.bind(device)
	Object.defineProperty(device.queue, 'submit', {
		configurable: true,
		value: (buffers: Iterable<GPUCommandBuffer>) => {
			record.submits.handler(buffers)
			submit(buffers)
		},
	})
	Object.defineProperty(device.queue, 'writeBuffer', {
		configurable: true,
		value: (
			buffer: GPUBuffer,
			offset: number,
			data: AllowSharedBufferSource,
			dataOffset?: number,
			size?: number,
		) => {
			record.writes.handler(buffer, offset)
			write(buffer, offset, data, dataOffset, size)
		},
	})
	Object.defineProperty(device, 'pushErrorScope', {
		configurable: true,
		value: (filter: GPUErrorFilter) => {
			record.pushes.handler(filter)
			push(filter)
		},
	})
	Object.defineProperty(device, 'popErrorScope', {
		configurable: true,
		value: () => {
			record.pops.handler()
			return pop()
		},
	})
	Object.defineProperty(device, 'createBuffer', {
		configurable: true,
		value: (descriptor: GPUBufferDescriptor) => {
			const buffer = create(descriptor)
			record.buffers.handler(buffer)
			return buffer
		},
	})
	Object.defineProperty(device, 'createBindGroup', {
		configurable: true,
		value: (descriptor: GPUBindGroupDescriptor) => {
			const created = group(descriptor)
			record.groups.handler(created)
			return created
		},
	})
	Object.defineProperty(device, 'createComputePipeline', {
		configurable: true,
		value: (descriptor: GPUComputePipelineDescriptor) => {
			record.pipelines.handler(descriptor)
			return pipeline(descriptor)
		},
	})
	Object.defineProperty(device, 'createComputePipelineAsync', {
		configurable: true,
		value: (descriptor: GPUComputePipelineDescriptor) => {
			record.pipelines.handler(descriptor)
			return pending(descriptor)
		},
	})
	return record
}

/**
 * Wraps `createComputePipeline`, `createComputePipelineAsync`, and `createCommandEncoder` on a
 * single `GPUDevice` instance to record the label of every compute pipeline actually dispatched
 * through `setPipeline`, leaving prototypes and all other devices untouched.
 *
 * @param device - The device instance to instrument
 * @returns A mutable set populated with dispatched pipeline/shader labels
 */
export function recordDispatchedPipelines(device: GPUDevice): Set<string> {
	const dispatched = new Set<string>()
	const labels = new WeakMap<GPUComputePipeline, string>()
	const origCreateSync = device.createComputePipeline.bind(device)
	const origCreateAsync = device.createComputePipelineAsync.bind(device)
	const origCreateEncoder = device.createCommandEncoder.bind(device)
	Object.defineProperty(device, 'createComputePipeline', {
		configurable: true,
		value: (descriptor: GPUComputePipelineDescriptor): GPUComputePipeline => {
			const created = origCreateSync(descriptor)
			const label = descriptor.label ?? descriptor.compute.module.label ?? ''
			if (label.length > 0) labels.set(created, label)
			return created
		},
	})
	Object.defineProperty(device, 'createComputePipelineAsync', {
		configurable: true,
		value: async (descriptor: GPUComputePipelineDescriptor): Promise<GPUComputePipeline> => {
			const created = await origCreateAsync(descriptor)
			const label = descriptor.label ?? descriptor.compute.module.label ?? ''
			if (label.length > 0) labels.set(created, label)
			return created
		},
	})
	Object.defineProperty(device, 'createCommandEncoder', {
		configurable: true,
		value: (descriptor?: GPUCommandEncoderDescriptor): GPUCommandEncoder => {
			const encoder = origCreateEncoder(descriptor)
			const origBeginComputePass = encoder.beginComputePass.bind(encoder)
			Object.defineProperty(encoder, 'beginComputePass', {
				configurable: true,
				value: (passDesc?: GPUComputePassDescriptor): GPUComputePassEncoder => {
					const pass = origBeginComputePass(passDesc)
					const origSetPipeline = pass.setPipeline.bind(pass)
					Object.defineProperty(pass, 'setPipeline', {
						configurable: true,
						value: (pipeline: GPUComputePipeline): void => {
							const label = labels.get(pipeline)
							if (label !== undefined) dispatched.add(label)
							origSetPipeline(pipeline)
						},
					})
					return pass
				},
			})
			return encoder
		},
	})
	return dispatched
}

/**
 * Resolves the `@orkestrel/wgsl` program selected by one pass dispatch.
 *
 * @param dispatch - Forward or backward pass dispatch descriptor
 * @returns The selected `WGSLProgram`
 */
export function selectCaseProgram(dispatch: PassDispatch): WGSLProgram {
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

/**
 * Prepares and memoizes one pass dispatch's `WGSLStatementInterface` on a session.
 *
 * @param session - Active WGSL session
 * @param memo - Promise cache keyed by program name
 * @param dispatch - Pass dispatch selecting the base program
 * @param mutate - Optional program rewriter for negative controls
 * @returns Prepared WGSL statement
 */
export function readCaseStatement(
	session: ReturnType<typeof createWGSLSession>,
	memo: Map<string, Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>>,
	dispatch: PassDispatch,
	mutate: ((program: WGSLProgram) => WGSLProgram) | undefined,
): Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>> {
	const base = selectCaseProgram(dispatch)
	const program = mutate === undefined ? base : mutate(base)
	const known = memo.get(program.name)
	if (known !== undefined) return known
	const pending = session.prepare(program).catch((caught: unknown) => {
		throw wrapWGSLError(caught)
	})
	memo.set(program.name, pending)
	return pending
}

/**
 * Prepares and executes all steps of a `PassCase` on a session and reads back its output slice.
 *
 * @param device - WebGPU device owning the pass buffers
 * @param session - Session preparing and executing the batch
 * @param buffers - Ordered device buffers referenced by step bindings
 * @param kase - Pass case describing writes, dispatches, and readback slice
 * @param mutate - Optional program rewriter for negative controls
 * @returns ArrayBuffer read back from the case's output region
 */
export async function executePassCaseSteps(
	device: GPUDevice,
	session: ReturnType<typeof createWGSLSession>,
	buffers: readonly GPUBuffer[],
	kase: PassCase,
	mutate: ((program: WGSLProgram) => WGSLProgram) | undefined,
): Promise<ArrayBuffer> {
	const memo = new Map<string, Promise<WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>>()
	const steps = await Promise.all(
		kase.steps.map(async (step) => ({
			writes: step.writes,
			passes: await Promise.all(
				step.passes.map(
					async (pass) => [pass, await readCaseStatement(session, memo, pass, mutate)] as const,
				),
			),
		})),
	)
	for (const step of steps) {
		for (const [buffer, offset, bytes] of step.writes) {
			device.queue.writeBuffer(
				requireValue(buffers[buffer], `device buffer ${buffer}`),
				offset,
				bytes,
			)
		}
		if (step.passes.length > 0) {
			const batch = session.batch()
			for (const [pass, statement] of step.passes) {
				const values = buildPassValues(statement.program.uniform.struct, pass.parameters)
				const bound = buildPassBuffers(statement.program, pass.bindings, buffers)
				batch.encode(statement.bind(bound), values, pass.groups)
			}
			await batch.execute().catch((caught: unknown) => {
				throw wrapWGSLError(caught)
			})
		}
	}
	const [offset, length] = kase.output
	const readBatch = session.batch()
	const bytes = readBatch.read(requireValue(buffers[0], 'the state buffer'), 4 * offset, 4 * length)
	await readBatch.execute().catch((caught: unknown) => {
		throw wrapWGSLError(caught)
	})
	return bytes
}

/**
 * Runs a pass case on a device: its buffers created and written, each step's writes and then its
 * passes through `@orkestrel/wgsl`, and one readback of the case's output elements of buffer 0, all inside
 * a validation error scope.
 *
 * @param device - The device
 * @param kase - The case
 * @param mutate - The rewrite every resolved program takes before it prepares; default: none
 * @returns The output elements
 * @throws Thrown when a program fails to compile or the device reports a validation error
 */
export async function runPassCase(
	device: GPUDevice,
	kase: PassCase,
	mutate?: (program: WGSLProgram) => WGSLProgram,
): Promise<Float32Array<ArrayBuffer>> {
	device.pushErrorScope('validation')
	const buffers = kase.buffers.map((bytes) => {
		const buffer = createPassBuffer(device, bytes.length)
		device.queue.writeBuffer(buffer, 0, bytes)
		return buffer
	})
	const maxPasses = Math.max(1, ...kase.steps.map((step) => step.passes.length))
	const stride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)
	const size = Math.max(65_536, maxPasses * stride)
	const session = createWGSLSession(device, {
		extensions: { f16: false, subgroups: false },
		uniform: { size },
	})
	try {
		const [bytes, error] = await executePassCaseSteps(device, session, buffers, kase, mutate).then(
			async (resolved) => [resolved, await device.popErrorScope()] as const,
			async (caught: unknown) => {
				await device.popErrorScope().catch(() => undefined)
				throw caught
			},
		)
		if (error !== null) throw new Error(`${kase.name}: ${error.message}`)
		return new Float32Array(bytes)
	} finally {
		await session.destroy().catch(() => undefined)
		for (const buffer of buffers) buffer.destroy()
	}
}

/**
 * Holds the factor the readout bounds take over their first-order terms, fixed before any device
 * ran: a perturbation's second-order terms in the normalization's scale stay under its first-order
 * term at gaps of `PASS_BLOCK_BOUND`, so twice the first-order term covers both.
 */
export const READOUT_SLACK = 2

/**
 * Describes one graphics forward case on a tiny base: the context and weights the device forward
 * runs over, and the strict CPU forward's result as the case's reference and bounds.
 */
export interface ForwardCase {
	readonly options: ForwardOptions
	readonly kase: PassCase
}

/**
 * Lists the tiny bases the graphics forward cases run, as name, base, state limit, and the stopped
 * depth an `embed` case runs: the tiny Llama base and the tiny hybrid base with `F32` matrices.
 */
export const FORWARD_CASES: ReadonlyArray<
	readonly [name: string, base: () => Uint8Array<ArrayBuffer>, limit: number, depth: number]
> = Object.freeze([
	['the tiny Llama base', () => buildTinyBase(), 12, 2],
	['the tiny hybrid base', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 2],
])

/**
 * Lists the `predict` cases of the graphics forward: each base of `FORWARD_CASES` run first over the
 * tokens' first `split`, then over every token from cache row `past`, cold from row 0 and warm after
 * the first forward's rows, as name, base, state limit, split, and past.
 */
export const FORWARD_PREDICT_CASES: ReadonlyArray<
	readonly [
		name: string,
		base: () => Uint8Array<ArrayBuffer>,
		limit: number,
		split: number,
		past: number,
	]
> = Object.freeze(
	FORWARD_CASES.flatMap(([name, base, limit]) => [
		[`${name}, cold`, base, limit, 5, 0] as const,
		[`${name}, after 5 warm rows`, base, limit, 5, 5] as const,
	]),
)

/**
 * Computes rows RMS-normalized and multiplied by one gain in double precision, and each element's
 * spread: the most a device's normalized element may differ from the CPU's when every input element
 * differs by at most `error`.
 *
 * @remarks
 * For a row `r` of scale `s = 1 / sqrt(mean(r²) + epsilon)`, an input gap of at most `error` moves
 * element `k` of `g ⊙ r s` by at most `|g_k| s (error + |r_k| s² Σ|r_j| error / width)` to first
 * order; the spread is `READOUT_SLACK` times that, plus the device's normalization rounding and the
 * CPU's one rounding of each stored element, relative to the element, plus `PASS_FLUSH`.
 *
 * @param rows - The input rows, end to end
 * @param gains - The `width` gains
 * @param width - The row width
 * @param epsilon - The normalization's epsilon
 * @param error - The most an input element differs
 * @returns The normalized rows and each element's spread
 */
export function computeNormedSpread(
	rows: Float32Array,
	gains: Float32Array,
	width: number,
	epsilon: number,
	error: number,
): readonly [normed: Float64Array<ArrayBuffer>, spread: Float64Array<ArrayBuffer>] {
	const scales = Array.from({ length: rows.length / width }, (_, row) => {
		const slice = rows.subarray(row * width, (row + 1) * width)
		const square = slice.reduce((sum, value) => sum + value * value, 0)
		return [
			1 / Math.sqrt(square / width + epsilon),
			slice.reduce((sum, value) => sum + Math.abs(value), 0),
		] as const
	})
	const relative = computeNormRelative(width) + PASS_UNIT
	const normed = Float64Array.from(
		rows,
		(value, at) =>
			(gains[at % width] ?? 0) * value * (scales[Math.floor(at / width)]?.[0] ?? Number.NaN),
	)
	const spread = Float64Array.from(rows, (value, at) => {
		const [scale, total] = scales[Math.floor(at / width)] ?? [Number.NaN, Number.NaN]
		const first =
			Math.abs(gains[at % width] ?? 0) *
			scale *
			(error + (Math.abs(value) * scale * scale * total * error) / width)
		return READOUT_SLACK * first + relative * Math.abs(normed[at] ?? 0) + PASS_FLUSH
	})
	return [normed, spread]
}

/**
 * Computes the block bound's gap for a forward's residual rows: `PASS_BLOCK_BOUND` of the rows' root
 * mean square, plus `PASS_FLUSH`, as the block cases bound a block's residual.
 *
 * @param rows - The residual rows the forward leaves, end to end
 * @returns The most a device residual element may differ from the CPU's
 */
export function computeResidualGap(rows: Float32Array): number {
	const square = rows.reduce((sum, value) => sum + value * value, 0)
	return PASS_BLOCK_BOUND * Math.sqrt(square / rows.length) + PASS_FLUSH
}

/**
 * Builds an `embed` case: the strict CPU forward's pooled feature of `tokens` at `depth`, each
 * element bounded by the mean of the pooled rows' `computeNormedSpread` from the block bound's gap,
 * plus the pool's summation rounding, `γ(count + 2)` of the mean magnitude, and `PASS_FLUSH`.
 *
 * @param name - The case's name
 * @param base - The tiny base's bytes
 * @param limit - The state limit
 * @param tokens - The state's tokens
 * @param depth - The blocks the forward runs
 * @returns The case, its options over the CPU forward's own context and weights
 */
export async function buildEmbedForwardCase(
	name: string,
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	tokens: readonly number[],
	depth: number,
	adapter?: AdapterInterface,
): Promise<ForwardCase> {
	const { context, weights, executor } = await createBackboneOptions(base, limit)
	const { architecture, memory } = context
	const { dimension, epsilon } = architecture
	const feature = await new KernelForward({
		context,
		weights,
		executor,
		...(adapter === undefined ? {} : { adapter }),
	}).embed({
		tokens,
		depth,
		check: () => undefined,
	})
	await executor.destroy()
	const layout = computeMemoryLayout(architecture, limit)
	const rows = readRegion(memory, layout.activations + layout.residual, tokens.length * dimension)
	const gains = readRegion(memory, weights.norm / 4, dimension)
	const [normed, spread] = computeNormedSpread(
		rows,
		gains,
		dimension,
		epsilon,
		computeResidualGap(rows),
	)
	const count = tokens.length
	const gamma = computePassGamma(count + 2)
	const bounds = Float64Array.from({ length: dimension }, (_, lane) => {
		const indices = Array.from(Array(count).keys(), (row) => row * dimension + lane)
		const gap = indices.reduce((sum, at) => sum + (spread[at] ?? Number.NaN), 0) / count
		const size = indices.reduce((sum, at) => sum + Math.abs(normed[at] ?? Number.NaN), 0) / count
		return gap + gamma * size + PASS_FLUSH
	})
	return {
		options: { context, weights, ...(adapter === undefined ? {} : { adapter }) },
		kase: {
			name,
			buffers: [],
			steps: [],
			output: [0, dimension],
			reference: Float64Array.from(feature),
			bounds,
			width: dimension,
		},
	}
}

/**
 * Builds a `predict` case: the strict CPU forward's logits over `tokens` from cache row `past`, after
 * a first forward over the tokens' first `split`, each logit bounded by the embedding row's absolute
 * values against the last row's `computeNormedSpread` from the block bound's gap, plus the
 * multiply's rounding on the device and on the CPU, `γ` of the device path and the width of the
 * product's magnitude, and `PASS_FLUSH`.
 *
 * @param name - The case's name
 * @param base - The tiny base's bytes, its embedding `F32`
 * @param limit - The state limit
 * @param tokens - The sequence's tokens
 * @param split - The tokens the first forward runs from row 0
 * @param past - The cache row the second forward runs from
 * @param adapter - Optional LoRA adapter to bind on both the reference CPU forward and returned options
 * @returns The case, its options over the CPU forward's own context and weights
 * @throws Thrown when the base's embedding is not `F32`
 */
export async function buildPredictForwardCase(
	name: string,
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	tokens: readonly number[],
	split: number,
	past: number,
	adapter?: AdapterInterface,
): Promise<ForwardCase> {
	const { context, weights, executor } = await createBackboneOptions(base, limit)
	const { architecture, memory } = context
	const { dimension, vocabulary, epsilon } = architecture
	if (weights.embedding.format !== 'F32') {
		throw new Error(`${name}: the embedding is ${weights.embedding.format}, not F32`)
	}
	const forward = new KernelForward({
		context,
		weights,
		executor,
		...(adapter === undefined ? {} : { adapter }),
	})
	await forward.predict({ sequence: tokens.slice(0, split), past: 0, check: () => undefined })
	const logits = await forward.predict({ sequence: tokens, past, check: () => undefined })
	await executor.destroy()
	const layout = computeMemoryLayout(architecture, limit)
	const count = tokens.length - past
	const rows = readRegion(memory, layout.activations + layout.residual, count * dimension)
	const gains = readRegion(memory, weights.norm / 4, dimension)
	const [normed, spread] = computeNormedSpread(
		rows.subarray((count - 1) * dimension),
		gains,
		dimension,
		epsilon,
		computeResidualGap(rows),
	)
	const embedding = readRegion(memory, weights.embedding.offset / 4, vocabulary * dimension)
	const gamma = computePassGamma(computeMultiplyDepth('F32', dimension, 1) + dimension)
	const bounds = Float64Array.from({ length: vocabulary }, (_, token) => {
		const row = embedding.subarray(token * dimension, (token + 1) * dimension)
		const gap = row.reduce((sum, value, lane) => sum + Math.abs(value) * (spread[lane] ?? 0), 0)
		const size = row.reduce((sum, value, lane) => sum + Math.abs(value * (normed[lane] ?? 0)), 0)
		return gap + gamma * size + PASS_FLUSH
	})
	return {
		options: { context, weights, ...(adapter === undefined ? {} : { adapter }) },
		kase: {
			name,
			buffers: [],
			steps: [],
			output: [0, vocabulary],
			reference: Float64Array.from(logits),
			bounds,
			width: vocabulary,
		},
	}
}

// The page's view of `configs/commands.ts`: each command's arguments after its context, and its
// result as the page receives it.
declare module 'vitest/browser' {
	interface BrowserCommands {
		/** Serves the tiny chat base by byte range from Node, counted, for the rest of the run. */
		serve: () => Promise<{ readonly origin: string; readonly url: string }>
		/** Serves the relay over a seeded learn provider on the tiny chat base, counted, for the rest of the run. */
		relay: (options: {
			readonly seed: number
			readonly system: boolean
			readonly tools: boolean
		}) => Promise<{ readonly origin: string; readonly url: string }>
		/** Writes the seeded provider's direct reply in Node. */
		reply: (seed: number, messages: readonly Message[]) => Promise<ProviderResult>
		/** Reads the generation digest Node reads over the tiny chat base. */
		parity: () => Promise<GenerationParityReading>
	}
}

// The page arms of the harness `s2-read` runs. `tests/setupOllama.ts` calls each by name on a page
// it serves and launches, with an input and a result that are JSON values, so each arm loads what it
// needs, reads, destroys what it made, and returns plain data the Node side scores.

/** Describes the adapter a page reading ran on: its vendor, its architecture, and whether it is a fallback adapter. */
export interface PageAdapter {
	readonly vendor: string
	readonly architecture: string
	readonly fallback: boolean
}

/** Describes the page host's own reading: its isolation, its adapter, and the Web Workers it started. */
export interface PageHost {
	/** True if the page is cross-origin isolated; false otherwise. */
	readonly isolated: boolean
	/** Holds the page's adapter, or undefined where it offers none. */
	readonly adapter?: PageAdapter
	/** Holds the Web Workers a backbone ran a forward on. */
	readonly workers: number
	/** Holds `navigator.hardwareConcurrency`. */
	readonly concurrency: number
}

/** Carries one page agreement read: the file's URL and digest, the limit, and each scenario's request. */
export interface PageAgreementInput {
	readonly url: string
	readonly limit: number
	readonly requests: ReadonlyArray<{
		readonly id: string
		readonly tokens: readonly number[]
		readonly ids?: readonly number[]
	}>
}

/** Holds one page agreement read: the reads and harness faults, the times, the backbone's digest, and the adapter. */
export interface PageAgreement {
	readonly rows: {
		readonly readings: ReadonlyArray<
			readonly [
				id: string,
				reading: {
					readonly prompt: number
					readonly tokens: readonly number[]
					readonly picks: readonly number[]
				},
			]
		>
		readonly harness: readonly string[]
	}
	readonly load: number
	readonly read: number
	readonly custody: string
	readonly adapter?: PageAdapter
}

/** Carries one page greedy reading: the file's URL, the limit, the prompts' tokens, the tokens to generate, and the CPU's workers. */
export interface PageGreedyInput {
	readonly url: string
	readonly limit: number
	readonly prompts: ReadonlyArray<readonly number[]>
	readonly tokens: number
	readonly workers: number
}

/** Holds one prompt's greedy replies: the graphics half's tokens, and the CPU half's tokens with each position's top-two gap. */
export interface PageGreedy {
	readonly graphics: readonly number[]
	readonly cpu: readonly number[]
	readonly margins: readonly number[]
}

/** Carries one interleaved page speed reading: the file, the limit, the rounds, the prompts, the prefill, the decode length, and the workers. */
export interface PageSpeedInput {
	readonly url: string
	readonly limit: number
	readonly rounds: number
	readonly prompts: ReadonlyArray<readonly number[]>
	readonly prefill: readonly number[]
	readonly decode: number
	readonly workers: number
}

/** Holds one row of a page speed reading: the round, the side, the measure, the prompt's index, and the value. */
export interface PageSpeedRow {
	readonly round: number
	readonly side: 'graphics' | 'again' | 'workers'
	readonly measure: 'prefill' | 'decode' | 'first'
	readonly prompt: number
	readonly value: number
}

/** Carries one page judge reading: the file, the limit, the depth, the text the state is cut from, the repeats, and the timed calls. */
export interface PageJudgeInput {
	readonly url: string
	readonly limit: number
	readonly depth: number
	readonly readme: string
	readonly repeats: number
	readonly calls: number
}

/** Carries one page kernel timing: the token counts and the timed repeats of each multiply. */
export interface PageKernelsInput {
	readonly counts: readonly number[]
	readonly repeats: number
}

/** Holds one kernel timing row: the side, the format, the token count, the matrix's rows and columns, and each repeat's milliseconds. */
export interface PageKernelRow {
	readonly side: 'cpu' | 'graphics'
	readonly format: WeightFormat
	readonly count: number
	readonly rows: number
	readonly columns: number
	readonly times: readonly number[]
}

/** Carries one page generation: the file, the limit, the prompt's tokens, the tokens to generate, the workers, and the half it runs on. */
export interface PageGenerationInput {
	readonly url: string
	readonly limit: number
	readonly prompt: readonly number[]
	readonly tokens: number
	readonly workers: number
	/** If `true`, runs on the graphics half; if `false`, on the CPU half over `workers` Web Workers. */
	readonly graphics: boolean
	/** If `true`, runs in the strict mode; if `false`, in the fast mode. */
	readonly strict: boolean
}

/** Holds one page generation: its tokens, its load and first-token times, its rate after the first token, and the adapter. */
export interface PageGeneration {
	readonly tokens: readonly number[]
	readonly load: number
	readonly first: number
	readonly rate: number
	readonly adapter?: PageAdapter
}

/**
 * Reads the page's default WebGPU adapter: its vendor, architecture, and whether it is a fallback
 * adapter.
 *
 * @returns The adapter, or undefined where the page offers none
 */
export async function readPageAdapter(): Promise<PageAdapter | undefined> {
	if (!('gpu' in navigator)) return undefined
	const adapter = await navigator.gpu.requestAdapter()
	if (adapter === null) return undefined
	const { vendor, architecture, fallback } = readDevice(adapter)
	return { vendor, architecture, fallback }
}

/**
 * Loads a backbone in the page from a file served by range, on the graphics half or on the CPU half
 * over Web Workers, in the strict mode when `strict` asks for it.
 *
 * @param url - The file's URL
 * @param limit - The backbone's limit
 * @param graphics - If `true`, the graphics half; if `false`, the CPU half
 * @param workers - The Web Workers of the CPU half
 * @param strict - If `true`, the strict mode; if `false`, the fast mode
 * @returns The backbone
 */
export async function loadPageBackbone(
	url: string,
	limit: number,
	graphics: boolean,
	workers: number,
	strict: boolean,
): Promise<BackboneInterface> {
	const source = await createHTTPSource(url)
	return graphics
		? createBackbone(source, {
				executor: createSerialExecutor(),
				strict,
				limit,
				forward: (options, signal) =>
					createGraphicsForward(
						{ ...options, languages: navigator.gpu.wgslLanguageFeatures },
						signal,
					),
			})
		: createBackbone(source, {
				executor: createThreadExecutor(createWebThreadHost({ size: workers })),
				strict,
				limit,
			})
}

/**
 * Reads the page host: whether the page is cross-origin isolated, its adapter, and a forward of the
 * tiny base on `workers` Web Workers, which start only on an isolated page.
 *
 * @param input - The workers to start
 * @returns The reading
 */
export async function readPageHost(input: { readonly workers: number }): Promise<PageHost> {
	const adapter = await readPageAdapter()
	const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
		executor: createThreadExecutor(createWebThreadHost({ size: input.workers })),
		strict: true,
		limit: 16,
	})
	try {
		await backbone.predict([1, 2, 3])
	} finally {
		await backbone.destroy()
	}
	return {
		isolated: crossOriginIsolated,
		...(adapter === undefined ? {} : { adapter }),
		workers: input.workers,
		concurrency: navigator.hardwareConcurrency,
	}
}

/**
 * Reads scenarios on the graphics half as `StudyAgreementReader.read` forces them: the prompt
 * forwarded once, then one position at a time, each pick the highest logit; a scenario with no forced
 * ids is a harness fault.
 *
 * @param input - The file, the limit, and the requests
 * @returns The reads, the times, the backbone's digest, and the adapter
 */
export async function readPageAgreement(input: PageAgreementInput): Promise<PageAgreement> {
	const adapter = await readPageAdapter()
	const started = performance.now()
	const backbone = await loadPageBackbone(input.url, input.limit, true, 1, true)
	const load = performance.now() - started
	const begun = performance.now()
	try {
		const readings = []
		for (const { id, tokens, ids } of input.requests) {
			if (ids === undefined) continue
			const picks = []
			for (const position of Array.from({ length: ids.length + 1 }, (_, index) => index)) {
				const logits = await backbone.predict([...tokens, ...ids.slice(0, position)])
				picks.push(requireValue(computeTopK(logits, 1)[0], 'the top pick'))
			}
			readings.push([id, { prompt: tokens.length, tokens: [...ids], picks }] as const)
		}
		return {
			rows: {
				readings,
				harness: input.requests.flatMap(({ id, ids }) => (ids === undefined ? [id] : [])),
			},
			load,
			read: performance.now() - begun,
			custody: backbone.digest,
			...(adapter === undefined ? {} : { adapter }),
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Reads each prompt's greedy reply on the graphics half, then on the CPU half over Web Workers with
 * the gap between its top two logits at each position, one backbone at a time. Both halves read the
 * same fixed-length `predict` loop, so each writes `input.tokens` tokens with no stop on either.
 *
 * @param input - The file, the limit, the prompts, the tokens, and the workers
 * @returns One reading per prompt, in order, and the adapter
 */
export async function readPageGreedy(
	input: PageGreedyInput,
): Promise<{ readonly readings: readonly PageGreedy[]; readonly adapter?: PageAdapter }> {
	const adapter = await readPageAdapter()
	const graphics = await loadPageBackbone(input.url, input.limit, true, 1, false)
	const replies = []
	try {
		for (const prompt of input.prompts) {
			const tokens = []
			for (const _ of Array.from({ length: input.tokens })) {
				const logits = await graphics.predict([...prompt, ...tokens])
				const [first = 0] = computeTopK(logits, 1)
				tokens.push(first)
			}
			replies.push(tokens)
		}
	} finally {
		await graphics.destroy()
	}
	const cpu = await loadPageBackbone(input.url, input.limit, false, input.workers, false)
	try {
		const readings = []
		for (const [index, prompt] of input.prompts.entries()) {
			const tokens = []
			const margins = []
			for (const _ of Array.from({ length: input.tokens })) {
				const logits = await cpu.predict([...prompt, ...tokens])
				const [first = 0, second = 0] = computeTopK(logits, 2)
				tokens.push(first)
				margins.push((logits[first] ?? Number.NaN) - (logits[second] ?? Number.NaN))
			}
			readings.push({ graphics: replies[index] ?? [], cpu: tokens, margins })
		}
		return { readings, ...(adapter === undefined ? {} : { adapter }) }
	} finally {
		await cpu.destroy()
	}
}

/**
 * Reads the page's graphics half against its CPU half on Web Workers, interleaved: each round runs a
 * prefill and each prompt's greedy decode on the graphics half, again on the graphics half as the
 * identical side, and on the workers, the order turning every round. Round 0 is a warm round the
 * Node side does not read.
 *
 * @param input - The file, the limit, the rounds, the prompts, the prefill, the decode length, and the workers
 * @returns Every row, in the order it was read, and the adapter
 */
export async function readPageSpeed(
	input: PageSpeedInput,
): Promise<{ readonly rows: readonly PageSpeedRow[]; readonly adapter?: PageAdapter }> {
	const adapter = await readPageAdapter()
	const graphics = await loadPageBackbone(input.url, input.limit, true, 1, false)
	const workers = await loadPageBackbone(input.url, input.limit, false, input.workers, false)
	const rows: PageSpeedRow[] = []
	try {
		for (const round of Array.from({ length: input.rounds + 1 }, (_, index) => index)) {
			const sides: ReadonlyArray<readonly [PageSpeedRow['side'], BackboneInterface]> = [
				['graphics', graphics],
				['workers', workers],
				['again', graphics],
			]
			for (const [side, backbone] of round % 2 === 0 ? sides : sides.toReversed()) {
				// Wake discrete GPU clocks after the ~15 s CPU workers arm before timing prefill.
				if (side !== 'workers') {
					await backbone.predict(input.prefill.slice(0, Math.min(64, input.prefill.length)))
				}
				await backbone.embed([input.prefill[0] === 1 ? 2 : 1], 1)
				const begun = performance.now()
				await backbone.predict(input.prefill)
				rows.push({
					round,
					side,
					measure: 'prefill',
					prompt: -1,
					value: (1000 * input.prefill.length) / (performance.now() - begun),
				})
				for (const [prompt, tokens] of input.prompts.entries()) {
					await backbone.embed([tokens[0] === 1 ? 2 : 1], 1)
					const started = performance.now()
					const times = []
					for await (const _ of backbone.generate(tokens, { limit: input.decode })) {
						times.push(performance.now())
					}
					const first = times[0] ?? Number.NaN
					const last = times.at(-1) ?? Number.NaN
					rows.push({ round, side, measure: 'first', prompt, value: first - started })
					rows.push({
						round,
						side,
						measure: 'decode',
						prompt,
						value: (1000 * (times.length - 1)) / (last - first),
					})
				}
			}
		}
		return { rows, ...(adapter === undefined ? {} : { adapter }) }
	} finally {
		await Promise.all([graphics.destroy(), workers.destroy()])
	}
}

/**
 * Reads one judge call on the graphics half: per repeat, a fresh backbone, a seeded binary head at
 * the depth, two untimed calls, then the timed calls on a state of the limit's length.
 *
 * @param input - The file, the limit, the depth, the text, the repeats, and the calls
 * @returns Each repeat's call times in milliseconds, and the adapter
 */
export async function readPageJudge(
	input: PageJudgeInput,
): Promise<{ readonly repeats: ReadonlyArray<readonly number[]>; readonly adapter?: PageAdapter }> {
	const adapter = await readPageAdapter()
	const repeats = []
	for (const _ of Array.from({ length: input.repeats })) {
		const backbone = await loadPageBackbone(input.url, input.limit, true, 1, false)
		try {
			const state = requireValue(
				cutState(backbone.tokenizer, input.readme, input.limit),
				`a state of ${input.limit} tokens`,
			)
			const [, correction] = await buildProbeHeadFixtures(
				buildSeededProbeHeads(backbone.architecture.dimension, PROBE_CATEGORIES.length),
				backbone.digest,
				input.depth,
				'd'.repeat(64),
			)
			const judge = createInferJudge({
				backbone,
				heads: [
					await createHead(new MemorySource(buildHeadGGUF(correction.record, correction.weights)), {
						backbone,
					}),
				],
			})
			const request = { state, questions: { correction: PROBE_QUESTIONS.correction } }
			const signal = new AbortController().signal
			const elapsed = []
			for (const call of Array.from({ length: input.calls + 2 }, (_call, index) => index - 2)) {
				const begun = performance.now()
				const reply = await judge.ask(request, signal)
				if (Object.keys(reply.answers).join() !== 'correction') {
					throw new Error(
						`The judge answered ${Object.keys(reply.answers).join()}, not correction.`,
					)
				}
				elapsed.push([call, performance.now() - begun] as const)
			}
			repeats.push(elapsed.flatMap(([call, time]) => (call >= 0 ? [time] : [])))
		} finally {
			await backbone.destroy()
		}
	}
	return { repeats, ...(adapter === undefined ? {} : { adapter }) }
}

/**
 * Measures one synchronous call's duration in milliseconds, doubling batch repetitions when the
 * host clock quantizes a single call to `0` (for example Chromium's 5 µs isolated timer).
 *
 * @param run - Synchronous operation to time
 * @param now - Optional monotonic millisecond clock function
 * @returns Per-call duration in milliseconds
 */
export function measureCallMs(run: () => void, now?: () => number): number {
	for (let shift = 0; shift <= 16; shift += 1) {
		const calls = 2 ** shift
		const begun = now === undefined ? performance.now() : now()
		for (let step = 0; step < calls; step += 1) {
			run()
		}
		const elapsed = (now === undefined ? performance.now() : now()) - begun
		if (elapsed > 0) return elapsed / calls
	}
	return 0
}

/**
 * Times each block format's multiply at each token count: on the CPU, the WebAssembly kernel over
 * `createBlockContext`'s planted matrix on the serial executor; on the graphics device, the pass of
 * `buildMultiplyCase` for every format, `F32` and `BF16` included, read back once.
 *
 * @param input - The token counts and the repeats
 * @returns Every row, and the adapter
 */
export async function readPageKernels(
	input: PageKernelsInput,
): Promise<{ readonly rows: readonly PageKernelRow[]; readonly adapter?: PageAdapter }> {
	const adapter = await readPageAdapter()
	const rows: PageKernelRow[] = []
	for (const [format] of BLOCK_MATRICES) {
		for (const count of input.counts) {
			for (const { context, command } of [
				createBlockContext(format, count),
				createFloatBlockContext(format, count),
			]) {
				const executor = createSerialExecutor()
				await executor.start(context)
				try {
					const times = Array.from({ length: input.repeats }, () =>
						measureCallMs(() => {
							executor.multiply(command)
						}),
					)
					rows.push({
						side: 'cpu',
						format: command.format,
						count,
						rows: command.rows,
						columns: command.columns,
						times,
					})
				} finally {
					await executor.destroy()
				}
			}
		}
	}
	const pass = await openPassDevice()
	try {
		const formats: readonly WeightFormat[] = [
			'F32',
			'BF16',
			...BLOCK_MATRICES.map(([format]) => format),
		]
		for (const format of formats) {
			for (const count of input.counts) {
				const kase = buildMultiplyCase(format, count, pass.limits)
				await runPassCase(pass.device, kase)
				const times = []
				for (const _ of Array.from({ length: input.repeats })) {
					const begun = performance.now()
					await runPassCase(pass.device, kase)
					times.push(performance.now() - begun)
				}
				const [shapeRows, shapeColumns] = PASS_SHAPES[format]
				rows.push({
					side: 'graphics',
					format,
					count,
					rows: shapeRows,
					columns: shapeColumns,
					times,
				})
			}
		}
	} finally {
		pass.device.destroy()
	}
	return { rows, ...(adapter === undefined ? {} : { adapter }) }
}

/**
 * Generates greedily in the page from a file served by range, on the graphics half or on the CPU
 * half over Web Workers, timing the load, the first token, and the rate after it.
 *
 * @param input - The file, the limit, the prompt, the tokens, the workers, and the half
 * @returns The generation
 */
export async function readPageGeneration(input: PageGenerationInput): Promise<PageGeneration> {
	const adapter = await readPageAdapter()
	const started = performance.now()
	const backbone = await loadPageBackbone(
		input.url,
		input.limit,
		input.graphics,
		input.workers,
		input.strict,
	)
	const load = performance.now() - started
	try {
		const begun = performance.now()
		const tokens = []
		const times = []
		for await (const token of backbone.generate(input.prompt, { limit: input.tokens })) {
			tokens.push(token)
			times.push(performance.now())
		}
		const first = times[0] ?? Number.NaN
		const last = times.at(-1) ?? Number.NaN
		return {
			tokens,
			load,
			first: first - begun,
			rate: (1000 * (times.length - 1)) / (last - first),
			...(adapter === undefined ? {} : { adapter }),
		}
	} finally {
		await backbone.destroy()
	}
}

/** Carries one page conversation the device chooser routes: its verdict, the model's and the relay's URLs, the messages, and the seed. */
export interface PageAnswerInput {
	readonly choice: DeviceChoiceResult
	readonly model: string
	readonly relay: string
	readonly messages: readonly Message[]
	readonly seed: number
}

/** Holds where a page conversation ran, `page` on the graphics half or `relay` on the server, and its reply. */
export interface PageAnswer {
	readonly route: 'page' | 'relay'
	readonly reply: ProviderResult
}

/**
 * Answers one conversation as a page consumer of the device chooser does: with no refusal, on the
 * graphics half over the model served by range, a seeded learn provider writing the reply; with any
 * refusal, through `createRelayProvider` against the relay, the page loading no model byte.
 *
 * @param input - The verdict, the URLs, the messages, and the seed
 * @returns The route and the reply
 */
export async function answerOnPage(input: PageAnswerInput): Promise<PageAnswer> {
	const signal = new AbortController().signal
	if (input.choice.refusals.length > 0) {
		return {
			route: 'relay',
			reply: await createRelayProvider({ url: input.relay, model: 'infer' }).generate(
				input.messages,
				signal,
			),
		}
	}
	const backbone = await loadPageBackbone(input.model, 128, true, 1, true)
	try {
		return {
			route: 'page',
			reply: await createInferProvider({
				backbone,
				sampler: { seed: input.seed },
				limit: 12,
			}).generate(input.messages, signal),
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Reads a file served by range through a cached source, whole, so a second read of the same key
 * reads the page's IndexedDB rather than the server.
 *
 * @param url - The file's URL
 * @param key - The cache key
 * @returns The file's bytes
 */
export async function readServedBytes(url: string, key: string): Promise<Uint8Array<ArrayBuffer>> {
	const source = createCachedSource(await createHTTPSource(url), { key })
	return source.read(0, source.size)
}

/**
 * Reads a harness server's in-band `GET /count` route: the requests it answered, or the calls that
 * reached its upstream provider.
 *
 * @param origin - The server's origin
 * @param member - `requests` for the server's answers, the `/count` requests not counted; `bytes` for its range requests for a file's bytes, the one-byte size probe not counted; or `upstream` for its provider's calls. Default: `requests`
 * @returns The count
 */
export async function readServedCount(
	origin: string,
	member: 'requests' | 'bytes' | 'upstream' = 'requests',
): Promise<number> {
	const value: unknown = await (await fetch(`${origin}/count`)).json()
	const count = typeof value === 'object' && value !== null ? Reflect.get(value, member) : undefined
	if (typeof count !== 'number') throw new Error(`${origin}/count answered no count.`)
	return count
}

/** Lists the declared device conditions verified against `tests/fixtures/matrices/browserRouting.md`. */
export const BROWSER_ROUTING_MATRIX_DEVICES: readonly MatrixValue[] = Object.freeze([
	'admitted',
	'absent',
	'fallback',
	'buffer',
	'binding',
	'multiple',
])

/** Lists the declared IndexedDB cache states verified against `tests/fixtures/matrices/browserRouting.md`. */
export const BROWSER_ROUTING_MATRIX_CACHES: readonly MatrixValue[] = Object.freeze([
	'cold',
	'aborted',
	'warm',
	'corrupt',
	'cleared',
])

/** Lists the prose grounding rules checked by `scanMatrixSpoken` over `browserRouting.md`. */
export const BROWSER_ROUTING_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bfallback\b/i, ['device']],
	[/\bmutated\b/i, ['cache']],
	[/\baborted\b/i, ['cache']],
	[/\bclearing\b/i, ['cache']],
])

/**
 * Parses `tests/fixtures/matrices/browserRouting.md` from its raw Vite asset import without Node
 * filesystem APIs.
 *
 * @returns The parsed `browserRouting` decision matrix
 */
export function readBrowserRoutingMatrix(): Matrix {
	return parseMatrix('browserRouting', browserRoutingMatrixSource)
}

/** Configures planted negative-control overrides for `collectBrowserRoutingMatrixCases`. */
export interface BrowserRoutingMatrixOptions {
	/** If `true`, simulates routing a refused device locally instead of to relay. */
	readonly ignoreDeviceRefusal?: boolean
	/** If `true`, simulates ignoring a corrupted IndexedDB piece instead of refusing with `SOURCE`. */
	readonly skipCorruptCheck?: boolean
}

/**
 * Runs every `(device, cache)` cell of `tests/fixtures/matrices/browserRouting.md` against live
 * `chooseDevice` and Chromium IndexedDB `CachedSource` instances.
 *
 * @param options - Optional planted-fault overrides for negative-control proofs
 * @returns One live `MatrixCase` per `(device, cache)` pair
 */
export async function collectBrowserRoutingMatrixCases(
	options?: BrowserRoutingMatrixOptions,
): Promise<readonly MatrixCase[]> {
	const sample = Uint8Array.from({ length: 64 }, (_, index) => (index * 13 + 7) & 0xff)
	const cases = await Promise.all(
		BROWSER_ROUTING_MATRIX_DEVICES.flatMap((device) =>
			BROWSER_ROUTING_MATRIX_CACHES.map((cache) =>
				runBrowserRoutingMatrixCell(String(device), String(cache), sample, options),
			),
		),
	)
	return Object.freeze(cases)
}

/**
 * Wraps `MemorySource` bytes so reads at or past `piece` trigger `stop.abort()`.
 *
 * @param sample - Source payload bytes
 * @param piece - Byte offset threshold that aborts the signal
 * @param stop - AbortController aborted when reaching `piece`
 * @returns Bounded aborting byte source
 */
export function createAbortingSource(
	sample: Uint8Array<ArrayBuffer>,
	piece: number,
	stop: AbortController,
): ByteSourceInterface {
	const inner = new MemorySource(sample)
	return {
		size: inner.size,
		read: async (offset, length, signal) => {
			if (offset >= piece) stop.abort()
			return inner.read(offset, length, signal)
		},
	}
}

/**
 * Runs one `(device, cache)` cell of `tests/fixtures/matrices/browserRouting.md` and returns its case record.
 *
 * @param device - Simulated device condition label
 * @param cache - Simulated cache condition label
 * @param sample - Sample payload bytes for storage reads
 * @param options - Optional planted-fault overrides
 * @returns Recorded matrix case
 */
export async function runBrowserRoutingMatrixCell(
	device: string,
	cache: string,
	sample: Uint8Array<ArrayBuffer>,
	options?: BrowserRoutingMatrixOptions,
): Promise<MatrixCase> {
	const baseReading: DeviceReading = {
		vendor: 'browser',
		architecture: 'webgpu',
		tier: 'unknown',
		fallback: false,
		subgroups: false,
		f16: false,
		limits: PASS_LIMITS,
		features: [],
		language: [],
	}
	const choice = chooseDevice(
		device === 'absent'
			? { buffer: 1024, binding: 1024 }
			: device === 'fallback'
				? { reading: { ...baseReading, fallback: true }, buffer: 1024, binding: 1024 }
				: device === 'buffer'
					? { reading: baseReading, buffer: PASS_LIMITS.buffer + 1, binding: 1024 }
					: device === 'binding'
						? { reading: baseReading, buffer: 1024, binding: PASS_LIMITS.binding + 1 }
						: device === 'multiple'
							? {
									reading: { ...baseReading, fallback: true },
									buffer: PASS_LIMITS.buffer + 1,
									binding: PASS_LIMITS.binding + 1,
								}
							: { reading: baseReading, buffer: 1024, binding: 1024 },
	)
	const refusal =
		choice.refusals.length === 0
			? 'clear'
			: choice.refusals.length > 1
				? choice.refusals.join('+') === 'fallback+buffer+binding'
					? 'multiple'
					: 'mismatch'
				: (choice.refusals[0] ?? 'clear')
	if (choice.refusals.length > 0) {
		if (options?.ignoreDeviceRefusal === true) {
			return {
				label: `${device}:${cache}`,
				subject: { device, cache },
				observed: { route: 'local', refusal, upstream: 'read', result: 'ok' },
			}
		}
		return {
			label: `${device}:${cache}`,
			subject: { device, cache },
			observed: { route: 'relay', refusal, upstream: 'zero', result: 'ok' },
		}
	}
	const name = `infer-matrix-${crypto.randomUUID()}`
	const key = 'model.gguf'
	const piece = 16
	const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
	try {
		if (cache === 'aborted') {
			const stop = new AbortController()
			const partial = createCachedSource(createAbortingSource(sample, piece, stop), {
				key,
				name,
				piece,
			})
			await partial.read(0, sample.length, stop.signal).catch(() => undefined)
		} else if (cache === 'warm' || cache === 'corrupt' || cache === 'cleared') {
			const warmer = createCachedSource(new MemorySource(sample), { key, name, piece })
			await warmer.read(0, sample.length)
			if (cache === 'corrupt' || cache === 'cleared') {
				const broken = sample.slice(piece, piece * 2)
				broken[0] = (broken[0] ?? 0) ^ 0xff
				await database.store('pieces').set({ key, index: 1, bytes: broken })
			}
			if (cache === 'cleared') {
				await database.write(['entries', 'pieces'], async (transaction) => {
					await transaction.store('entries').clear()
					await transaction.store('pieces').clear()
				})
			}
		}
		const recorded = createRecordingSource(sample)
		const source = createCachedSource(recorded.source, { key, name, piece })
		try {
			const bytes = await source.read(0, sample.length)
			const matches =
				bytes.length === sample.length && bytes.every((byte, index) => byte === sample[index])
			return {
				label: `${device}:${cache}`,
				subject: { device, cache },
				observed: {
					route: 'local',
					refusal,
					upstream: recorded.recorder.count > 0 ? 'read' : 'zero',
					result: matches ? 'ok' : 'mismatch',
				},
			}
		} catch (error) {
			if (options?.skipCorruptCheck === true && cache === 'corrupt') {
				return {
					label: `${device}:${cache}`,
					subject: { device, cache },
					observed: { route: 'local', refusal, upstream: 'zero', result: 'ok' },
				}
			}
			return {
				label: `${device}:${cache}`,
				subject: { device, cache },
				observed: {
					route: 'local',
					refusal,
					upstream: recorded.recorder.count > 0 ? 'read' : 'zero',
					result: isInferError(error) ? error.code.toLowerCase() : 'error',
				},
			}
		}
	} finally {
		await database.drop()
	}
}

/**
 * Computes cosine similarity and max absolute difference between two equal-length float arrays.
 *
 * @param left - First vector
 * @param right - Second vector
 * @returns Cosine similarity and worst elementwise absolute error
 */
export function compareVectors(
	left: Float32Array | Float64Array,
	right: Float32Array | Float64Array,
): { readonly cosine: number; readonly maxDiff: number } {
	let dot = 0
	let normL = 0
	let normR = 0
	let maxDiff = 0
	for (let i = 0; i < left.length; i += 1) {
		const a = left[i] ?? 0
		const b = right[i] ?? 0
		dot += a * b
		normL += a * a
		normR += b * b
		const diff = Math.abs(a - b)
		if (diff > maxDiff) maxDiff = diff
	}
	const denom = Math.sqrt(normL) * Math.sqrt(normR)
	return { cosine: denom === 0 ? 1 : dot / denom, maxDiff }
}

/**
 * Verifies `GraphicsBackward` analytical gradients against central finite differences on a sample
 * of active parameter coordinates (`eps = 1e-3`, comparing `cos >= 0.99995` and `maxDiff <= 2e-3`).
 *
 * @param backward - Configured WebGPU backward engine
 * @param example - Token span to differentiate
 * @param samplesPerTensor - Number of sampled parameter indices per tensor
 * @param eps - Finite-difference step size
 * @returns Cosine similarity, max elementwise error, and sampled coordinate count
 */
export async function verifyGpuFiniteDiff(
	backward: BackwardInterface,
	example: TokenSpan,
	samplesPerTensor = 6,
	eps = 1e-3,
	lossOracle: BackwardInterface = backward,
): Promise<{
	readonly cosine: number
	readonly maxDiff: number
	readonly samples: number
	readonly worst: string
}> {
	const base = await backward.snapshot()
	await backward.zero()
	await backward.accumulate(example)
	// Extract exact analytical gradient by taking one tiny pure-SGD-like AdamW probe? No:
	// Compare GraphicsBackward's 1-step AdamW displacement against central finite-diff gradient
	// OR better: use beta1 = 0, beta2 = 0, decay = 0, epsilon = 1e-30? Wait: checkOptimizerStep
	// requires 0 <= first < 1, 0 <= second < 1, epsilon > 0, clip >= 0!
	// Even cleaner: perturb each coordinate in snapshot/restore on the GPU to compute central FD
	// and compare against KernelBackward's exact analytical gradient or one AdamW step with
	// first=0, second=0, decay=0 -> wait: with first=0, second=0, mHat=g, vHat=g^2, step = -lr * g / (|g| + eps),
	// which loses magnitude! Instead, take lr=1e-4, beta1=0, beta2=0.9999, second=1 -> vHat = 1!
	// No: set second[i] = 1 in snapshot, step with beta1 = 0, beta2 = 0.999999? Still cleaner:
	// restore moments with first = 0, second = 1e6 (so sqrt(vHat) ≈ 1e3 + eps dominates g^2 * (1 - beta2)!),
	// OR compute central FD on GPU loss AND compare GPU's 1-step AdamW parameter update against
	// exact AdamW applied to the central FD gradient!
	// Wait: let's extract exact analytical gradient `g` directly from `first` moment after 1 step!
	// With `beta1 = 0`: `m_1 = 0 * 0 + (1 - 0) * g = g`!! `snapshot()[t].first` IS EXACTLY `g`!!
	await backward.step({
		step: 1,
		rate: 1e-7,
		decay: 0,
		first: 0,
		second: 0.999,
		epsilon: 1e-8,
		clip: 0,
	})
	const afterProbe = await backward.snapshot()
	await backward.restore(base)

	const analytical: number[] = []
	const numerical: number[] = []
	const labels: string[] = []
	for (let ti = 0; ti < base.length; ti += 1) {
		const tensor = base[ti]
		const probed = afterProbe[ti]
		if (tensor === undefined || probed === undefined || tensor.first.length === 0) continue
		const stride = Math.max(1, Math.floor(tensor.values.length / samplesPerTensor))
		for (let s = 0; s < samplesPerTensor && s * stride < tensor.values.length; s += 1) {
			const idx = s * stride
			const grad = probed.first[idx] ?? 0
			const orig = tensor.values[idx] ?? 0

			const plusVal = Math.fround(orig + eps)
			const plusStates = base.map((item, k) => {
				if (k !== ti) return item
				const vals = item.values.slice()
				vals[idx] = plusVal
				return { ...item, values: vals }
			})
			await lossOracle.restore(plusStates)
			const lossPlus = (await lossOracle.accumulate(example)).loss

			const minusVal = Math.fround(orig - eps)
			const minusStates = base.map((item, k) => {
				if (k !== ti) return item
				const vals = item.values.slice()
				vals[idx] = minusVal
				return { ...item, values: vals }
			})
			await lossOracle.restore(minusStates)
			const lossMinus = (await lossOracle.accumulate(example)).loss

			const numGrad = (lossPlus - lossMinus) / (plusVal - minusVal)
			analytical.push(grad)
			numerical.push(numGrad)
			labels.push(`${tensor.name}[${idx}] ana=${grad.toFixed(6)} num=${numGrad.toFixed(6)}`)
		}
	}
	await backward.restore(base)
	const { cosine } = compareVectors(Float64Array.from(analytical), Float64Array.from(numerical))
	let worstIdx = 0
	let maxDiff = 0
	for (let i = 0; i < analytical.length; i += 1) {
		const ana = analytical[i] ?? 0
		const num = numerical[i] ?? 0
		const d = Math.abs(ana - num) / Math.max(1, Math.abs(ana), Math.abs(num))
		if (d > maxDiff) {
			maxDiff = d
			worstIdx = i
		}
	}
	return { cosine, maxDiff, samples: analytical.length, worst: labels[worstIdx] ?? '' }
}

/**
 * Compares analytical gradients of `GraphicsBackward` directly against `KernelBackward` at the
 * exact same parameter snapshot for one token span.
 *
 * @param base - Model GGUF bytes
 * @param limit - Context row limit
 * @param plan - Training plan
 * @param example - Token span
 * @param warmupSteps - Number of AdamW warmup steps before comparing gradients
 * @param rate - Warmup learning rate
 * @returns Gradient cosine similarity, max normalized diff, and worst coordinate description
 */
export async function compareBackwardGradients(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	plan: TrainPlan,
	example: TokenSpan,
	warmupSteps = 1,
	rate = 5e-2,
): Promise<{
	readonly cosine: number
	readonly maxDiff: number
	readonly worst: string
}> {
	const cpuOpts = await createBackboneOptions(base, limit)
	const gpuOpts = await createBackboneOptions(base, limit)
	await gpuOpts.executor.destroy()
	const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
	const gpu = await createGraphicsBackward({
		context: gpuOpts.context,
		weights: gpuOpts.weights,
		languages: navigator.gpu.wgslLanguageFeatures,
	})
	try {
		await cpu.configure(plan)
		await gpu.configure(plan)
		for (let s = 1; s <= warmupSteps; s += 1) {
			await cpu.zero()
			await cpu.accumulate(example)
			await cpu.step({
				step: s,
				rate,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
		}
		const snap = await cpu.snapshot()
		await gpu.restore(snap)
		await cpu.zero()
		await gpu.zero()
		await cpu.accumulate(example)
		await gpu.accumulate(example)
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		await cpu.step(probe)
		await gpu.step(probe)
		const cpuAfter = await cpu.snapshot()
		const gpuAfter = await gpu.snapshot()
		const cFlat: number[] = []
		const gFlat: number[] = []
		let maxDiff = 0
		let worst = ''
		for (let i = 0; i < cpuAfter.length; i += 1) {
			const c = cpuAfter[i]
			const g = gpuAfter[i]
			if (c === undefined || g === undefined || c.first.length === 0) continue
			for (let j = 0; j < c.first.length; j += 1) {
				const cv = c.first[j] ?? 0
				const gv = g.first[j] ?? 0
				cFlat.push(cv)
				gFlat.push(gv)
				const d = Math.abs(cv - gv) / Math.max(1, Math.abs(cv), Math.abs(gv))
				if (d > maxDiff) {
					maxDiff = d
					worst = `${c.name}[${j}] gpu=${gv.toFixed(6)} cpu=${cv.toFixed(6)}`
				}
			}
		}
		const { cosine } = compareVectors(Float64Array.from(cFlat), Float64Array.from(gFlat))
		return { cosine, maxDiff, worst }
	} finally {
		await gpu.destroy()
		await cpu.destroy()
		await cpuOpts.executor.destroy()
	}
}

/**
 * Runs identical multi-step AdamW training on `KernelBackward` (CPU) and `GraphicsBackward`
 * (WebGPU), returning per-step loss trajectories, max loss difference, and worst parameter cosine.
 *
 * @param base - Model GGUF bytes
 * @param limit - Context row limit
 * @param plan - Training plan
 * @param example - Token span
 * @param steps - Number of optimizer steps
 * @param rate - Learning rate
 * @returns Loss trajectories, max loss diff, and minimum parameter cosine similarity
 */
export async function runBackwardParity(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	plan: TrainPlan,
	example: TokenSpan,
	steps: number,
	rate = 1e-2,
): Promise<{
	readonly maxLossDiff: number
	readonly minCosine: number
	readonly gpuLosses: readonly number[]
	readonly cpuLosses: readonly number[]
	readonly gpuNorms: readonly number[]
	readonly cpuNorms: readonly number[]
}> {
	const cpuOpts = await createBackboneOptions(base, limit)
	const gpuOpts = await createBackboneOptions(base, limit)
	await gpuOpts.executor.destroy()
	const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
	const gpu = await createGraphicsBackward({
		context: gpuOpts.context,
		weights: gpuOpts.weights,
		languages: navigator.gpu.wgslLanguageFeatures,
	})
	try {
		await cpu.configure(plan)
		await gpu.configure(plan)
		const gpuLosses: number[] = []
		const cpuLosses: number[] = []
		const gpuNorms: number[] = []
		const cpuNorms: number[] = []
		let maxLossDiff = 0
		for (let step = 1; step <= steps; step += 1) {
			await cpu.zero()
			await gpu.zero()
			const cRead = await cpu.accumulate(example)
			const gRead = await gpu.accumulate(example)
			cpuLosses.push(cRead.loss)
			gpuLosses.push(gRead.loss)
			const diff = Math.abs(cRead.loss - gRead.loss)
			if (diff > maxLossDiff) maxLossDiff = diff
			const update: OptimizerStep = {
				step,
				rate,
				decay: 1e-2,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			}
			cpuNorms.push(await cpu.step(update))
			gpuNorms.push(await gpu.step(update))
		}
		const cpuSnap = await cpu.snapshot()
		const gpuSnap = await gpu.snapshot()
		let minCosine = 1
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = cpuSnap[i]
			const g = gpuSnap[i]
			if (c === undefined || g === undefined) continue
			const { cosine } = compareVectors(c.values, g.values)
			if (cosine < minCosine) minCosine = cosine
		}
		return { maxLossDiff, minCosine, gpuLosses, cpuLosses, gpuNorms, cpuNorms }
	} finally {
		await gpu.destroy()
		await cpu.destroy()
		await cpuOpts.executor.destroy()
	}
}

/**
 * Compares two `ParameterState` snapshot lists for exact bit-for-bit equality across values and
 * both AdamW moment arrays.
 *
 * @param left - First snapshot
 * @param right - Second snapshot
 * @returns True iff every tensor name, shape, value bit, and moment bit matches
 */
export function snapshotsMatchBits(
	left: readonly ParameterState[],
	right: readonly ParameterState[],
): boolean {
	if (left.length !== right.length) return false
	for (let i = 0; i < left.length; i += 1) {
		const a = left[i]
		const b = right[i]
		if (a === undefined || b === undefined || a.name !== b.name) return false
		if (
			a.values.length !== b.values.length ||
			a.first.length !== b.first.length ||
			a.second.length !== b.second.length
		) {
			return false
		}
		const av = new Uint32Array(a.values.buffer, a.values.byteOffset, a.values.length)
		const bv = new Uint32Array(b.values.buffer, b.values.byteOffset, b.values.length)
		const af = new Uint32Array(a.first.buffer, a.first.byteOffset, a.first.length)
		const bf = new Uint32Array(b.first.buffer, b.first.byteOffset, b.first.length)
		const as2 = new Uint32Array(a.second.buffer, a.second.byteOffset, a.second.length)
		const bs2 = new Uint32Array(b.second.buffer, b.second.byteOffset, b.second.length)
		for (let j = 0; j < av.length; j += 1) {
			if (av[j] !== bv[j]) return false
		}
		for (let j = 0; j < af.length; j += 1) {
			if (af[j] !== bf[j] || as2[j] !== bs2[j]) return false
		}
	}
	return true
}

/** Carries one Chromium WebGPU speed reading: model URL, limits, rounds, prefill tokens, and decode prompts. */
export interface PageGraphicsPerformanceInput {
	readonly url: string
	readonly limit: number
	readonly rounds: number
	readonly prefill: readonly number[]
	readonly prompts: ReadonlyArray<readonly number[]>
	readonly decode: number
}

/** Holds one Chromium WebGPU speed reading: adapter, shader features, prefill and decode speeds, identical-sides ratios, and buffer allocation counts. */
export interface PageGraphicsPerformanceReading {
	readonly adapter?: PageAdapter
	readonly features: ShaderFeatures
	readonly prefillMs: readonly number[]
	readonly prefillAgainMs: readonly number[]
	readonly decodeRates: ReadonlyArray<readonly number[]>
	readonly decodeAgainRates: readonly number[]
	readonly firstTokenMs: ReadonlyArray<readonly number[]>
	readonly decodeCreateBufferCalls: number
	readonly maxBufferBytes: number
	readonly limitsBuffer: number
}

/**
 * Measures WebGPU performance on a real model served by range in Chromium: 512-token prefill
 * latency, M=1 greedy decode rate with GPU top-k selection and ping-pong staging, identical-sides
 * calibration, steady-state `createBuffer` count, and maximum single `GPUBuffer` byte size.
 *
 * @param input - The served model URL, limit, timed rounds, prefill sequence, decode prompts, and decode count
 * @returns The measured WebGPU timings, features, adapter info, and buffer counts
 */
export async function readPageGraphicsPerformance(
	input: PageGraphicsPerformanceInput,
): Promise<PageGraphicsPerformanceReading> {
	const adapterInfo = await readPageAdapter()
	const adapter = requireValue(
		await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }),
		'a WebGPU adapter',
	)
	const requiredFeatures = resolveRequiredFeatures(adapter, undefined)
	const device = await adapter.requestDevice({
		requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
	})
	const features = readShaderFeatures(device, false)
	const limitsBuffer = device.limits.maxBufferSize
	const record = recordDevice(device)
	const source = await createHTTPSource(input.url)
	const backbone = await createBackbone(source, {
		executor: createSerialExecutor(),
		strict: false,
		limit: input.limit,
		forward: async (options) => {
			const forward = new GraphicsForward(device, {
				...options,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			await forward.warmup()
			return forward
		},
	})
	try {
		const prefillMs: number[] = []
		const prefillAgainMs: number[] = []
		const decodeRates: number[][] = input.prompts.map(() => [])
		const decodeAgainRates: number[] = []
		const firstTokenMs: number[][] = input.prompts.map(() => [])
		const steadyCount = { before: 0, after: 0 }
		for (const round of Array.from({ length: input.rounds + 1 }, (_, index) => index)) {
			if (round === 1) steadyCount.before = record.buffers.calls.length
			await backbone.embed([input.prefill[0] === 1 ? 2 : 1], 1)
			const p0 = performance.now()
			await backbone.predict(input.prefill)
			const pElapsed = performance.now() - p0
			await backbone.embed([input.prefill[0] === 1 ? 2 : 1], 1)
			const p1 = performance.now()
			await backbone.predict(input.prefill)
			const pAgainElapsed = performance.now() - p1
			if (round > 0) {
				prefillMs.push(pElapsed)
				prefillAgainMs.push(pAgainElapsed)
			}
			for (const [index, prompt] of input.prompts.entries()) {
				await backbone.embed([prompt[0] === 1 ? 2 : 1], 1)
				const started = performance.now()
				const times: number[] = []
				for await (const _ of backbone.generate(prompt, { limit: input.decode })) {
					times.push(performance.now())
				}
				const first = times[0] ?? Number.NaN
				const last = times.at(-1) ?? Number.NaN
				if (round > 0) {
					firstTokenMs[index]?.push(first - started)
					decodeRates[index]?.push((1000 * (times.length - 1)) / (last - first))
				}
				if (index === 0) {
					await backbone.embed([prompt[0] === 1 ? 2 : 1], 1)
					const againTimes: number[] = []
					for await (const _ of backbone.generate(prompt, { limit: input.decode })) {
						againTimes.push(performance.now())
					}
					const againFirst = againTimes[0] ?? Number.NaN
					const againLast = againTimes.at(-1) ?? Number.NaN
					if (round > 0) {
						decodeAgainRates.push((1000 * (againTimes.length - 1)) / (againLast - againFirst))
					}
				}
			}
		}
		steadyCount.after = record.buffers.calls.length
		const maxBufferBytes = record.buffers.calls.reduce(
			(largest, [buffer]) => Math.max(largest, buffer.size),
			0,
		)
		return {
			...(adapterInfo === undefined ? {} : { adapter: adapterInfo }),
			features,
			prefillMs,
			prefillAgainMs,
			decodeRates,
			decodeAgainRates,
			firstTokenMs,
			decodeCreateBufferCalls: steadyCount.after - steadyCount.before,
			maxBufferBytes,
			limitsBuffer,
		}
	} finally {
		await backbone.destroy()
		device.destroy()
	}
}

/** Carries one Chromium WebGPU backward benchmark: model URL, token sequence, prompt length, segment size, LoRA rank/alpha, and step count. */
export interface PageBackwardPerformanceInput {
	readonly url: string
	readonly limit: number
	readonly tokens: readonly number[]
	readonly prompt: number
	readonly segment: number
	readonly rank: number
	readonly alpha: number
	readonly steps: number
}

/** Holds one Chromium WebGPU backward reading: step times, losses, norms, and GPU buffer memory ceilings. */
export interface PageBackwardPerformanceReading {
	readonly adapter?: PageAdapter
	readonly features: ShaderFeatures
	readonly stepMs: readonly number[]
	readonly losses: readonly number[]
	readonly norms: readonly number[]
	readonly maxBufferBytes: number
	readonly peakLiveBufferBytes: number
	readonly limitsBuffer: number
}

/**
 * Measures `GraphicsBackward` rank-8 LoRA step latency (`L = 256`, `K = 64`) and GPU memory
 * ceilings (`maxBufferBytes <= 2 GiB`, peak live GPU buffer bytes `< 1.6 GiB`) on a real model
 * served by range in Chromium.
 *
 * @param input - The served model URL, sequence span, segment width, LoRA hyperparameters, and timed steps
 * @returns The measured step latencies, losses, norms, and GPU buffer byte bounds
 */
export async function readPageBackwardPerformance(
	input: PageBackwardPerformanceInput,
): Promise<PageBackwardPerformanceReading> {
	const adapterInfo = await readPageAdapter()
	const source = await createHTTPSource(input.url)
	const { size } = source
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const bytes = new Uint8Array(size)
	for (const [offset, length] of computePieces(0, size, piece)) {
		bytes.set(await source.read(offset, length), offset)
	}
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, input.limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, bytes, header, weights)
	const context: ExecutorContext = { memory, strict: false, architecture, limit: input.limit }
	const adapter = requireValue(
		await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }),
		'a WebGPU adapter',
	)
	const requiredFeatures = resolveRequiredFeatures(adapter, undefined)
	const device = await adapter.requestDevice({
		requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
	})
	const features = readShaderFeatures(device, false)
	const limitsBuffer = device.limits.maxBufferSize
	const live = new Map<GPUBuffer, number>()
	const stats = { current: 0, peak: 0, maxSingle: 0 }
	const nativeCreate = device.createBuffer.bind(device)
	Object.defineProperty(device, 'createBuffer', {
		configurable: true,
		value: (descriptor: GPUBufferDescriptor) => {
			const buffer = nativeCreate(descriptor)
			live.set(buffer, buffer.size)
			stats.current += buffer.size
			if (stats.current > stats.peak) stats.peak = stats.current
			if (buffer.size > stats.maxSingle) stats.maxSingle = buffer.size
			const nativeDestroy = buffer.destroy.bind(buffer)
			Object.defineProperty(buffer, 'destroy', {
				configurable: true,
				value: () => {
					const held = live.get(buffer)
					if (held !== undefined) {
						live.delete(buffer)
						stats.current -= held
					}
					nativeDestroy()
				},
			})
			return buffer
		},
	})
	const backward = new GraphicsBackward(device, {
		context,
		weights,
		languages: navigator.gpu.wgslLanguageFeatures,
	})
	try {
		await backward.configure({
			mode: 'adapter',
			segment: input.segment,
			adapter: { rank: input.rank, alpha: input.alpha, seed: 7 },
		})
		const span: TokenSpan = { tokens: Uint32Array.from(input.tokens), prompt: input.prompt }
		const stepMs: number[] = []
		const losses: number[] = []
		const norms: number[] = []
		for (const step of Array.from({ length: input.steps + 1 }, (_, index) => index + 1)) {
			const started = performance.now()
			await backward.zero()
			const reading = await backward.accumulate(span)
			const norm = await backward.step({
				step,
				rate: 1e-4,
				decay: 0.01,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
			const elapsed = performance.now() - started
			if (step > 1) {
				stepMs.push(elapsed)
				losses.push(reading.loss)
				norms.push(norm)
			}
		}
		return {
			...(adapterInfo === undefined ? {} : { adapter: adapterInfo }),
			features,
			stepMs,
			losses,
			norms,
			maxBufferBytes: stats.maxSingle,
			peakLiveBufferBytes: stats.peak,
			limitsBuffer,
		}
	} finally {
		await backward.destroy()
		device.destroy()
	}
}

/** Carries one Chromium WebGPU `BatchScheduler` `B=8` concurrent decode benchmark input. */
export interface PageWebGpuBatchInput {
	readonly url: string
	readonly limit: number
	readonly slots: number
	readonly tokensPerSlot: number
	readonly rounds: number
	readonly prompts: ReadonlyArray<ReadonlyArray<readonly number[]>>
}

/** Holds one Chromium WebGPU `BatchScheduler` `B=8` concurrent decode benchmark reading. */
export interface PageWebGpuBatchReading {
	readonly adapter?: PageAdapter
	readonly features: ShaderFeatures
	readonly slots: number
	readonly tokensPerSlot: number
	readonly isolatedRates: readonly number[]
	readonly batchRates: readonly number[]
	readonly prefixHits: number
	readonly tokensMatch: boolean
	readonly maxBufferBytes: number
	readonly limitsBuffer: number
}

/**
 * Measures `BatchScheduler` `B=8` concurrent WebGPU decode throughput against isolated sequential
 * `Backbone` (`M=1`) on a real model served by range in Chromium, verifying prefix hits and exact
 * greedy token parity.
 *
 * @param input - Served model URL, context limit, slot count, tokens per slot, rounds, and per-round prompt lists
 * @returns Isolated and batched token rates, prefix hit count, greedy parity, and GPU buffer ceiling
 */
export async function readPageWebGpuBatch(
	input: PageWebGpuBatchInput,
): Promise<PageWebGpuBatchReading> {
	const adapterInfo = await readPageAdapter()
	const source = await createHTTPSource(input.url)
	const { size } = source
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const bytes = new Uint8Array(size)
	for (const [offset, length] of computePieces(0, size, piece)) {
		bytes.set(await source.read(offset, length), offset)
	}
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const tokenizer = createTokenizer(header.metadata)
	const digest = await digestBytes(bytes)
	const weights = computeWeightLayout(architecture, input.limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, bytes, header, weights)
	const context: ExecutorContext = { memory, strict: false, architecture, limit: input.limit }
	const adapter = requireValue(
		await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }),
		'a WebGPU adapter',
	)
	const requiredFeatures = resolveRequiredFeatures(adapter, undefined)
	const device = await adapter.requestDevice({
		requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
	})
	const features = readShaderFeatures(device, false)
	const limitsBuffer = device.limits.maxBufferSize
	const record = recordDevice(device)
	const forward = new GraphicsForward(device, {
		context,
		weights,
		languages: navigator.gpu.wgslLanguageFeatures,
	})
	await forward.warmup()
	const executor = createSerialExecutor()
	await executor.start(context)
	const isolated = new Backbone({
		context,
		weights,
		executor,
		digest,
		tokenizer,
		tied: !header.tensors.some((tensor) => tensor.name === LLAMA_TENSORS['lm_head.weight']),
		forward,
	})
	const scheduler = createBatchScheduler({
		forward,
		tokenizer,
		architecture,
		digest,
		limit: input.limit,
		slots: input.slots,
		block: 16,
		chunk: 64,
		cache: 'F32',
		prefixes: 4,
	})
	try {
		const seedPrefix = input.prompts[0]?.[0]?.slice(0, 16)
		if (seedPrefix !== undefined && seedPrefix.length === 16) {
			await scheduler.predict(seedPrefix)
		}
		const isolatedRates: number[] = []
		const batchRates: number[] = []
		const parity = { equal: true }
		for (const round of Array.from({ length: input.rounds + 1 }, (_, index) => index)) {
			const prompts = input.prompts[round] ?? input.prompts[0] ?? []
			const isoOutputs: Array<readonly number[]> = []
			const isoStart = performance.now()
			for (const prompt of prompts) {
				await isolated.embed([prompt[0] === 1 ? 2 : 1], 1)
				const [tokens] = await collectGeneration(
					isolated.generate(prompt, {
						limit: input.tokensPerSlot,
						sampler: createSampler({ temperature: 0 }),
					}),
				)
				isoOutputs.push(tokens)
			}
			const isoElapsed = performance.now() - isoStart
			const isoTotal = isoOutputs.reduce((sum, tokens) => sum + tokens.length, 0)
			const isoRate = (1000 * isoTotal) / isoElapsed

			const batchStart = performance.now()
			const batchResults = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: input.tokensPerSlot,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			const batchElapsed = performance.now() - batchStart
			const batchOutputs = batchResults.map(([tokens]) => tokens)
			const batchTotal = batchOutputs.reduce((sum, tokens) => sum + tokens.length, 0)
			const batchRate = (1000 * batchTotal) / batchElapsed

			for (const [index, tokens] of batchOutputs.entries()) {
				const expected = isoOutputs[index] ?? []
				if (tokens.join(',') !== expected.join(',')) parity.equal = false
			}
			if (round > 0) {
				isolatedRates.push(isoRate)
				batchRates.push(batchRate)
			}
		}
		const maxBufferBytes = record.buffers.calls.reduce(
			(largest, [buffer]) => Math.max(largest, buffer.size),
			0,
		)
		return {
			...(adapterInfo === undefined ? {} : { adapter: adapterInfo }),
			features,
			slots: input.slots,
			tokensPerSlot: input.tokensPerSlot,
			isolatedRates,
			batchRates,
			prefixHits: scheduler.stats().hits,
			tokensMatch: parity.equal,
			maxBufferBytes,
			limitsBuffer,
		}
	} finally {
		await scheduler.destroy()
		await isolated.destroy()
		await executor.destroy()
		device.destroy()
	}
}

/** Carries one Chromium WebGPU vision `GraphicsEncoder` benchmark input. */
export interface PageVisionPerformanceInput {
	readonly url: string
	readonly limit: number
	readonly columns: number
	readonly rows: number
	readonly seed: number
	readonly rounds: number
}

/** Holds one Chromium WebGPU vision `GraphicsEncoder` benchmark and sample parity reading. */
export interface PageVisionPerformanceReading {
	readonly adapter?: PageAdapter
	readonly features: ShaderFeatures
	readonly encodeMs: readonly number[]
	readonly encodeAgainMs: readonly number[]
	readonly steadyCreateBufferCalls: number
	readonly maxBufferBytes: number
	readonly limitsBuffer: number
	readonly totalValues: number
	readonly sampleStride: number
	readonly sampleValues: readonly number[]
}

/**
 * Loads a GGUF projector file onto `GraphicsEncoder` in Chromium WebGPU, warms pipelines, runs
 * paired timed encodes over a deterministic `columns x rows` token image, and records latency,
 * zero steady-state buffer creation, peak GPU buffer size, and evenly spaced sample outputs.
 *
 * @param input - Served projector URL, token limit, image token grid dimensions, seed, and rounds
 * @returns WebGPU adapter diagnostics, encode latencies, steady allocation count, and samples
 */
export async function readPageVisionPerformance(
	input: PageVisionPerformanceInput,
): Promise<PageVisionPerformanceReading> {
	const adapterInfo = await readPageAdapter()
	const source = await createHTTPSource(input.url)
	const { size } = source
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const bytes = new Uint8Array(size)
	for (const [offset, length] of computePieces(0, size, piece)) {
		bytes.set(await source.read(offset, length), offset)
	}
	const header = readGGUFHeader(bytes)
	const projector = readProjector(header.metadata)
	const digest = await digestBytes(bytes)
	const weights = computeProjectorLayout(projector, input.limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeProjectorWeights(memory, bytes, header, weights)
	const context: VisionContext = { memory, strict: false, projector, limit: input.limit }
	const adapter = requireValue(
		await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }),
		'a WebGPU adapter',
	)
	const requiredFeatures = resolveRequiredFeatures(adapter, undefined)
	const device = await adapter.requestDevice({
		requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
	})
	const features = readShaderFeatures(device, false)
	const limitsBuffer = device.limits.maxBufferSize
	const record = recordDevice(device)
	const encoder = new GraphicsEncoder(device, { context, weights, digest, features, owned: true })
	try {
		await encoder.warmup()
		const image = buildTinyImage(projector, input.columns, input.rows, input.seed)
		const warm = await encoder.encode(image)
		const steadyStart = record.buffers.calls.length
		const encodeMs: number[] = []
		const encodeAgainMs: number[] = []
		for (let round = 0; round < input.rounds; round += 1) {
			const startFirst = performance.now()
			await encoder.encode(image)
			encodeMs.push(performance.now() - startFirst)
			const startAgain = performance.now()
			await encoder.encode(image)
			encodeAgainMs.push(performance.now() - startAgain)
		}
		const steadyCreateBufferCalls = record.buffers.calls.length - steadyStart
		const maxBufferBytes = record.buffers.calls.reduce(
			(largest, [buffer]) => Math.max(largest, buffer.size),
			0,
		)
		const sampleStride = Math.max(1, Math.floor(warm.values.length / 512))
		const sampleValues: number[] = []
		for (let index = 0; index < warm.values.length; index += sampleStride) {
			sampleValues.push(warm.values[index] ?? 0)
		}
		return {
			...(adapterInfo === undefined ? {} : { adapter: adapterInfo }),
			features,
			encodeMs,
			encodeAgainMs,
			steadyCreateBufferCalls,
			maxBufferBytes,
			limitsBuffer,
			totalValues: warm.values.length,
			sampleStride,
			sampleValues,
		}
	} finally {
		await encoder.destroy()
	}
}

/**
 * Runs both `multiply.<format>.fast` and fused `multiply.<format>.gateFast` on GPU for a given batch row count and optional width override.
 *
 * @param opened - Open WebGPU pass device and limits
 * @param format - Weight storage format (`F32`, `BF16`, `Q8_0`, `Q4_K`, or `Q6_K`)
 * @param count - Activation row count
 * @param columnsOverride - Optional explicit column count (for example `5` for `F32` or `6` for odd-pair `BF16`)
 * @returns Resolved program entries and accuracy checks against the double-precision reference
 */
export async function runBatchedMultiplyFast(
	opened: PassDevice,
	format: 'F32' | 'BF16' | 'Q8_0' | 'Q4_K' | 'Q6_K',
	count: number,
	columnsOverride?: number,
	rowsOverride?: number,
): Promise<{
	readonly multEntry: ReturnType<typeof resolvePassProgram>
	readonly gateEntry: ReturnType<typeof resolvePassProgram>
	readonly multMaxDiff: number
	readonly gateMaxDiff: number
	readonly multCheck: ReturnType<typeof checkPassOutput>
}> {
	const rows = rowsOverride ?? 16
	const kase =
		columnsOverride === undefined && rowsOverride === undefined
			? buildMultiplyCase(format, count, opened.limits)
			: buildCustomMultiplyCase(
					format,
					rows,
					columnsOverride ??
						(format === 'Q8_0' ? 64 : format === 'F32' || format === 'BF16' ? 8 : 256),
					count,
					opened.limits,
				)
	const baseStep = requireValue(kase.steps[0], `${format} multiply step`)
	const fastPasses = fusePasses(baseStep.passes, { limits: opened.limits, strict: false })
	const multEntry = resolvePassProgram(requireValue(fastPasses[0], 'fast multiply pass'))
	const fastOut = await runPassCase(opened.device, {
		...kase,
		steps: [{ ...baseStep, passes: fastPasses }],
	})
	const multMaxDiff = fastOut.reduce(
		(best, val, index) => Math.max(best, Math.abs(val - (kase.reference[index] ?? 0))),
		0,
	)
	const multCheck = checkPassOutput(kase, fastOut)

	const width = kase.width
	const half = width / 2
	const baseState = requireValue(kase.buffers[0], 'multiply state buffer')
	const gateDestWords = baseState.byteLength / 4
	const extendedState = new Uint8Array(baseState.byteLength + count * half * 4)
	extendedState.set(baseState)
	const stateBind = { buffer: 0, offset: 0, size: extendedState.byteLength }
	const baseMult = requireValue(baseStep.passes[0], 'base multiply pass')
	const gateInput = [
		{ ...baseMult, bindings: [stateBind, ...baseMult.bindings.slice(1)] },
		buildGatePass(opened.limits, stateBind, {
			source: kase.output[0],
			destination: gateDestWords,
			width: half,
			count,
		}),
	]
	const gateFused = fusePasses(gateInput, { limits: opened.limits, strict: false })
	const gateEntry = resolvePassProgram(requireValue(gateFused[0], 'gateFast pass'))
	const gateRef = Float64Array.from({ length: count * half }, (_, index) => {
		const token = Math.floor(index / half)
		const col = index % half
		const g = kase.reference[token * width + col] ?? 0
		const u = kase.reference[token * width + half + col] ?? 0
		return (g / (1 + Math.exp(-g))) * u
	})
	const gateOut = await runPassCase(opened.device, {
		name: `multiply ${format} gateFast ${count}`,
		buffers: [extendedState, ...kase.buffers.slice(1)],
		steps: [{ writes: [], passes: gateFused }],
		output: [gateDestWords, count * half],
		reference: gateRef,
		bounds: kase.bounds.slice(0, count * half),
		width: half,
	})
	const gateMaxDiff = gateOut.reduce(
		(best, val, index) => Math.max(best, Math.abs(val - (gateRef[index] ?? 0))),
		0,
	)
	return { multEntry, gateEntry, multMaxDiff, gateMaxDiff, multCheck }
}

function buildCustomMultiplyCase(
	format: WeightFormat,
	rows: number,
	columns: number,
	count: number,
	limits: DeviceLimits,
): PassCase {
	const matrix = buildPassMatrix(format, rows, columns, 0xbf16 + columns)
	const activations = drawPassValues(count * columns, 0xbf17 + count, -1, 1)
	const state = Float32Array.from({ length: count * (columns + rows) }, (_, index) =>
		index < activations.length ? (activations[index] ?? 0) : 0,
	)
	const [products, magnitudes] = computePassProducts(
		widenTensor(matrix, format),
		activations,
		rows,
		columns,
	)
	const depth = computeMultiplyDepth(format, columns, count)
	const gamma = computePassGamma(depth)
	return {
		name: `multiply ${format} ${rows}x${columns} ${count}`,
		buffers: [
			new Uint8Array(state.buffer),
			padPassBytes(format === 'Q8_0' ? repackQ8_0Run(matrix) : matrix),
		],
		steps: [
			{
				writes: [],
				passes: buildMultiplyPasses(
					limits,
					bindPassState(state),
					{ offset: 0, format, rows },
					{ columns, count, source: 0, destination: { offset: count * columns, stride: rows } },
				),
			},
		],
		output: [count * columns, count * rows],
		reference: products,
		bounds: magnitudes.map((magnitude) => gamma * magnitude + depth * PASS_FLUSH),
		width: rows,
	}
}

/**
 * Runs both `expert.<format>.fast` and `expertGate.<format>.fast` directly on WebGPU and measures accuracy and out-of-range zeroing against the CPU `Float64` reference.
 *
 * @param opened - Open WebGPU pass device and limits
 * @param format - Stacked MoE format (`BF16`, `Q4_K`, or `Q6_K`)
 * @returns Resolved program entries, max absolute error bounds, and out-of-range zero checks
 */
export async function runMoEFastPass(
	opened: PassDevice,
	format: 'BF16' | 'Q4_K' | 'Q6_K',
): Promise<{
	readonly expertEntry: ReturnType<typeof resolvePassProgram>
	readonly gateEntry: ReturnType<typeof resolvePassProgram>
	readonly expertMaxDiff: number
	readonly gateMaxDiff: number
	readonly expertOutZero: boolean
	readonly gateOutZero: boolean
}> {
	const [experts, rows, columns] = format === 'BF16' ? [3, 8, 32] : [3, 4, 256]
	const stride =
		format === 'BF16'
			? 2 * rows * columns
			: rows * (columns / 256) * (format === 'Q4_K' ? 144 : 210)
	const gateWeights = new Uint8Array(experts * stride)
	const upWeights = new Uint8Array(experts * stride)
	writeMoEFormatSlice(gateWeights, 0, format, experts * rows * columns, 17)
	writeMoEFormatSlice(upWeights, 0, format, experts * rows * columns, 31)
	const gateMatrices = Array.from({ length: experts }, (_, expert) =>
		widenTensor(gateWeights.subarray(expert * stride, (expert + 1) * stride), format),
	)
	const upMatrices = Array.from({ length: experts }, (_, expert) =>
		widenTensor(upWeights.subarray(expert * stride, (expert + 1) * stride), format),
	)
	const routes = [2, 0, 1, 7]
	const routeOffset = 2 * columns
	const expertOut = routeOffset + 16
	const gateScratch = expertOut + 4 * rows
	const gateOut = gateScratch + 8 * rows
	const state = new Float32Array(gateOut + 4 * rows)
	state.set(Float32Array.from({ length: 2 * columns }, (_, at) => ((at % 7) - 3) * 0.125))
	state.fill(7.5, expertOut, expertOut + 4 * rows)
	state.fill(7.5, gateOut, gateOut + 4 * rows)
	new Uint32Array(state.buffer).set(routes, routeOffset)
	const stateBind = { buffer: 0, offset: 0, size: 4 * state.length }
	const gateStack = { offset: 0, format, rows, experts, stride }
	const upStack = { offset: 0, format, rows, experts, stride }
	const rawExpertPass = buildExpertPass(opened.limits, stateBind, gateStack, {
		columns,
		count: 4,
		routes: routeOffset,
		source: { offset: 0, stride: columns, spread: 2 },
		destination: { offset: expertOut, stride: rows },
		accumulate: false,
		transpose: false,
		buffer: 1,
	})
	const fusedExpert = fusePasses([rawExpertPass], { limits: opened.limits, strict: false })
	const expertEntry = resolvePassProgram(requireValue(fusedExpert[0], 'expert fast pass'))
	const rawGatePasses = [
		buildExpertPass(opened.limits, stateBind, gateStack, {
			columns,
			count: 4,
			routes: routeOffset,
			source: { offset: 0, stride: columns, spread: 2 },
			destination: { offset: gateScratch, stride: 2 * rows },
			accumulate: false,
			transpose: false,
			buffer: 1,
		}),
		buildExpertPass(opened.limits, stateBind, upStack, {
			columns,
			count: 4,
			routes: routeOffset,
			source: { offset: 0, stride: columns, spread: 2 },
			destination: { offset: gateScratch + rows, stride: 2 * rows },
			accumulate: false,
			transpose: false,
			buffer: 2,
		}),
		buildGatePass(opened.limits, stateBind, {
			source: gateScratch,
			destination: gateOut,
			width: rows,
			count: 4,
		}),
	]
	const fusedGate = fusePasses(rawGatePasses, { limits: opened.limits, strict: false })
	const gateEntry = resolvePassProgram(requireValue(fusedGate[0], 'expertGate fast pass'))
	const output = await runPassCase(opened.device, {
		name: `moe fast ${format}`,
		buffers: [new Uint8Array(state.buffer), padPassBytes(gateWeights), padPassBytes(upWeights)],
		steps: [{ writes: [], passes: [...fusedExpert, ...fusedGate] }],
		output: [expertOut, gateOut + 4 * rows - expertOut],
		reference: new Float64Array(0),
		bounds: new Float64Array(0),
		width: rows,
	})
	const expertRef = Array.from({ length: 4 * rows }, (_, idx) =>
		dotExpertReference(
			gateMatrices,
			routes,
			experts,
			columns,
			state,
			Math.floor(idx / rows),
			idx % rows,
		),
	)
	const gateRef = Array.from({ length: 4 * rows }, (_, idx) => {
		const item = Math.floor(idx / rows)
		const row = idx % rows
		const expert = routes[item] ?? -1
		if (expert < 0 || expert >= experts) return 0
		const g = dotExpertReference(gateMatrices, routes, experts, columns, state, item, row)
		const u = dotExpertReference(upMatrices, routes, experts, columns, state, item, row)
		return (g / (1 + Math.exp(-g))) * u
	})
	const expertGot = output.subarray(0, 4 * rows)
	const gateGot = output.subarray(gateOut - expertOut, gateOut - expertOut + 4 * rows)
	const expertMaxDiff = expertRef.reduce(
		(best, ref, idx) => Math.max(best, Math.abs((expertGot[idx] ?? 0) - ref)),
		0,
	)
	const gateMaxDiff = gateRef.reduce(
		(best, ref, idx) => Math.max(best, Math.abs((gateGot[idx] ?? 0) - ref)),
		0,
	)
	const expertOutZero = Array.from(expertGot.subarray(3 * rows)).every((value) => value === 0)
	const gateOutZero = Array.from(gateGot.subarray(3 * rows)).every((value) => value === 0)
	return { expertEntry, gateEntry, expertMaxDiff, gateMaxDiff, expertOutZero, gateOutZero }
}

/**
 * Runs ragged `attend.slots` (`strict: true`) and `attend.slotsFast` (`strict: false`) over heterogeneous slot lengths (`past = 5` beside `past = 70` with poisoned tail beyond slot `0`) and verifies exact softmax parity.
 *
 * @param opened - Open WebGPU pass device and limits
 * @returns Resolved entries, GPU outputs for both variants, and exact `Float64` references
 */
export async function runRaggedAttendSlotsPass(opened: PassDevice): Promise<{
	readonly strictEntry: ReturnType<typeof resolvePassProgram>
	readonly fastEntry: ReturnType<typeof resolvePassProgram>
	readonly strictOut: Float32Array
	readonly fastOut: Float32Array
	readonly ref0: number
	readonly ref1: number
}> {
	const slotStride = 200
	const keysOffset = 0
	const valuesOffset = 100
	const cache = new Float32Array(2 * slotStride)
	const table = new Uint32Array([slotStride, 4, 8, 0, 0, 5, 1, 70])
	const slot0Keys = [0.2, -0.3, 0.5, 0.1, -0.4, 0.3]
	const slot0Values = [1.1, -2.0, 0.5, 3.0, 0.25, -1.5]
	for (let p = 0; p < 6; p += 1) {
		cache[keysOffset + p] = slot0Keys[p] ?? 0
		cache[valuesOffset + p] = slot0Values[p] ?? 0
	}
	// Poison slot 0 beyond its rowPositions (p >= 6) so any ragged-bound overrun corrupts slot 0.
	for (let p = 6; p <= 70; p += 1) {
		cache[keysOffset + p] = 20
		cache[valuesOffset + p] = 999
	}
	const slot1Keys = Array.from({ length: 71 }, (_, p) =>
		p === 68 ? 4.5 : (((p * 7) % 11) - 5) * 0.08,
	)
	const slot1Values = Array.from({ length: 71 }, (_, p) => (((p * 5) % 9) - 4) * 0.3)
	for (let p = 0; p <= 70; p += 1) {
		cache[slotStride + keysOffset + p] = slot1Keys[p] ?? 0
		cache[slotStride + valuesOffset + p] = slot1Values[p] ?? 0
	}
	const state = new Float32Array(32)
	state[0] = 1
	state[1] = 1
	const stateBind = { buffer: 0, offset: 0, size: state.byteLength }
	const cacheBind = { buffer: 1, offset: 0, size: cache.byteLength }
	const tableBind = { buffer: 2, offset: 0, size: table.byteLength }
	const slotsPass = buildAttendPass(opened.limits, stateBind, {
		query: { offset: 0, stride: 1, pitch: 1 },
		keys: keysOffset,
		values: valuesOffset,
		span: 1,
		destination: { offset: 16, stride: 1 },
		past: 71,
		count: 2,
		heads: 1,
		ratio: 1,
		width: 1,
		scale: 1,
		cache: cacheBind,
		table: tableBind,
		format: 'F32',
		variant: 'main',
	})
	const strictPasses = fusePasses([slotsPass], { limits: opened.limits, strict: true })
	const fastPasses = fusePasses([slotsPass], { limits: opened.limits, strict: false })
	const strictEntry = resolvePassProgram(requireValue(strictPasses[0], 'attend.slots pass'))
	const fastEntry = resolvePassProgram(requireValue(fastPasses[0], 'attend.slotsFast pass'))
	const strictOut = await runPassCase(opened.device, {
		name: 'attend.slots ragged',
		buffers: [
			new Uint8Array(state.buffer),
			new Uint8Array(cache.buffer),
			new Uint8Array(table.buffer),
		],
		steps: [{ writes: [], passes: strictPasses }],
		output: [16, 2],
		reference: new Float64Array(0),
		bounds: new Float64Array(0),
		width: 2,
	})
	const fastOut = await runPassCase(opened.device, {
		name: 'attend.slotsFast ragged',
		buffers: [
			new Uint8Array(state.buffer),
			new Uint8Array(cache.buffer),
			new Uint8Array(table.buffer),
		],
		steps: [{ writes: [], passes: fastPasses }],
		output: [16, 2],
		reference: new Float64Array(0),
		bounds: new Float64Array(0),
		width: 2,
	})
	return {
		strictEntry,
		fastEntry,
		strictOut,
		fastOut,
		ref0: computeSoftmaxReference(slot0Keys, slot0Values),
		ref1: computeSoftmaxReference(slot1Keys, slot1Values),
	}
}

function dotExpertReference(
	matrices: readonly Float32Array[],
	routes: readonly number[],
	experts: number,
	columns: number,
	state: Float32Array,
	item: number,
	row: number,
): number {
	const expert = routes[item] ?? -1
	const matrix = expert >= 0 && expert < experts ? matrices[expert] : undefined
	if (matrix === undefined) return 0
	const srcBase = Math.floor(item / 2) * columns
	return Array.from({ length: columns }, (_, col) => col).reduce(
		(acc, col) => acc + (matrix[row * columns + col] ?? 0) * (state[srcBase + col] ?? 0),
		0,
	)
}

/**
 * Picks only declared `WorkerForwardOptions` keys from a wider options bag such as `BackboneOptions`.
 *
 * @param options - Options bag carrying `context` and `weights` plus optional worker/graphics settings
 * @returns Strictly filtered `WorkerForwardOptions` safe for `createWorkerForward`
 */
export function pickWorkerForwardOptions(options: WorkerForwardOptions): WorkerForwardOptions {
	return {
		context: options.context,
		weights: options.weights,
		...pickDefined({
			adapter: options.adapter,
			patch: options.patch,
			chunk: options.chunk,
			taper: options.taper,
			cap: options.cap,
			cache: options.cache,
			features: options.features,
			languages: options.languages,
			request: options.request,
			limits: options.limits,
			runtime: options.runtime,
			host: options.host,
			address: options.address,
			timeout: options.timeout,
		}),
	}
}

function computeSoftmaxReference(keys: readonly number[], values: readonly number[]): number {
	const peak = Math.max(...keys)
	const exps = keys.map((k) => Math.exp(k - peak))
	const mass = exps.reduce((sum, w) => sum + w, 0)
	return exps.reduce((sum, w, idx) => sum + w * (values[idx] ?? 0), 0) / mass
}
