import type { DeviceLimits, ForwardOptions, PassDispatch } from '@src/core'
import type { PassCase } from './setup.js'
import type { RecorderInterface } from '@orkestrel/test'
import { computeMemoryLayout, KernelForward, resolvePassShader } from '@src/core'
import {
	buildPassUniforms,
	createPassBuffer,
	createPassPipeline,
	encodePass,
	PASS_USAGE,
	readDeviceLimits,
} from '@src/browser'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	buildTinyBase,
	buildTinyHybridBase,
	computeMultiplyDepth,
	computeNormRelative,
	computePassGamma,
	createBackboneOptions,
	PASS_BLOCK_BOUND,
	PASS_FLUSH,
	PASS_UNIT,
	readRegion,
	TINY_HYBRID_LIMIT,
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
	const device = await adapter.requestDevice({
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	})
	return {
		device,
		vendor: adapter.info.vendor,
		architecture: adapter.info.architecture,
		limits: readDeviceLimits(device.limits),
	}
}

/**
 * Describes what `recordDevice` records of a device: each queue submission, each error scope pushed
 * and popped, and each buffer created, in call order.
 */
export interface DeviceRecord {
	readonly submits: RecorderInterface<readonly [buffers: Iterable<GPUCommandBuffer>]>
	readonly pushes: RecorderInterface<readonly [filter: GPUErrorFilter]>
	readonly pops: RecorderInterface<readonly []>
	readonly buffers: RecorderInterface<readonly [buffer: GPUBuffer]>
}

/**
 * Installs pass-through recorders over a device's queue submission, its error scope push and pop,
 * and its buffer creation: each call reaches the device's own method with its own arguments and
 * returns that method's result, and the record keeps the call.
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
		pushes: createRecorder<readonly [filter: GPUErrorFilter]>(),
		pops: createRecorder<readonly []>(),
		buffers: createRecorder<readonly [buffer: GPUBuffer]>(),
	}
	const submit = device.queue.submit.bind(device.queue)
	const push = device.pushErrorScope.bind(device)
	const pop = device.popErrorScope.bind(device)
	const create = device.createBuffer.bind(device)
	Object.defineProperty(device.queue, 'submit', {
		configurable: true,
		value: (buffers: Iterable<GPUCommandBuffer>) => {
			record.submits.handler(buffers)
			submit(buffers)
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
	return record
}

/**
 * Returns the pipeline that runs a pass, creating it once per source and entry within one case.
 *
 * @param device - The device
 * @param memo - The case's pipelines, by entry and source
 * @param pass - The pass
 * @param mutate - The rewrite every source takes before it compiles, or undefined for none
 * @returns The pipeline
 */
export async function readPassPipeline(
	device: GPUDevice,
	memo: Map<string, Promise<GPUComputePipeline>>,
	pass: PassDispatch,
	mutate: ((source: string) => string) | undefined,
): Promise<GPUComputePipeline> {
	const [source, entry] = resolvePassShader(pass)
	const code = mutate === undefined ? source : mutate(source)
	const key = `${entry}\n${code}`
	const known = memo.get(key)
	if (known !== undefined) return known
	const created = createPassPipeline(device, code, entry)
	memo.set(key, created)
	return created
}

/**
 * Runs a pass case on a device: its buffers created and written, each step's writes and then its
 * passes in one compute pass and one submission, their parameters in one uniform buffer, and one
 * readback of the case's output elements of buffer 0, all inside a validation error scope.
 *
 * @param device - The device
 * @param kase - The case
 * @param mutate - The rewrite every source takes before it compiles; default: none
 * @returns The output elements
 * @throws Thrown when a source fails to compile or the device reports a validation error
 */
export async function runPassCase(
	device: GPUDevice,
	kase: PassCase,
	mutate?: (source: string) => string,
): Promise<Float32Array<ArrayBuffer>> {
	device.pushErrorScope('validation')
	const buffers = kase.buffers.map((bytes) => {
		const buffer = createPassBuffer(device, bytes.length)
		device.queue.writeBuffer(buffer, 0, bytes)
		return buffer
	})
	const memo = new Map<string, Promise<GPUComputePipeline>>()
	const steps = await Promise.all(
		kase.steps.map(async (step) => ({
			writes: step.writes,
			passes: await Promise.all(
				step.passes.map(
					async (pass) => [pass, await readPassPipeline(device, memo, pass, mutate)] as const,
				),
			),
		})),
	)
	const uniforms = steps.map((step) => {
		const [values, stride] = buildPassUniforms(
			step.passes.map(([pass]) => pass),
			device.limits.minUniformBufferOffsetAlignment,
		)
		const buffer = device.createBuffer({
			size: Math.max(values.byteLength, 16),
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		device.queue.writeBuffer(buffer, 0, values)
		return [buffer, stride] as const
	})
	for (const [index, step] of steps.entries()) {
		for (const [buffer, offset, bytes] of step.writes) {
			device.queue.writeBuffer(
				requireValue(buffers[buffer], `device buffer ${buffer}`),
				offset,
				bytes,
			)
		}
		const [uniform, stride] = requireValue(uniforms[index], `the uniforms of step ${index}`)
		const encoder = device.createCommandEncoder()
		const compute = encoder.beginComputePass()
		for (const [slot, [pass, pipeline]] of step.passes.entries()) {
			encodePass(device, compute, buffers, pass, pipeline, {
				buffer: uniform,
				offset: slot * stride,
				size: stride,
			})
		}
		compute.end()
		device.queue.submit([encoder.finish()])
	}
	const [offset, length] = kase.output
	const staging = device.createBuffer({
		size: 4 * length,
		usage: PASS_USAGE.read | PASS_USAGE.destination,
	})
	const encoder = device.createCommandEncoder()
	encoder.copyBufferToBuffer(
		requireValue(buffers[0], 'the state buffer'),
		4 * offset,
		staging,
		0,
		4 * length,
	)
	device.queue.submit([encoder.finish()])
	await staging.mapAsync(PASS_USAGE.map)
	const values = new Float32Array(staging.getMappedRange().slice(0))
	staging.unmap()
	const error = await device.popErrorScope()
	for (const buffer of [...buffers, ...uniforms.map(([uniform]) => uniform), staging]) {
		buffer.destroy()
	}
	if (error !== null) throw new Error(`${kase.name}: ${error.message}`)
	return values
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
): Promise<ForwardCase> {
	const { context, weights, executor } = await createBackboneOptions(base, limit)
	const { architecture, memory } = context
	const { dimension, epsilon } = architecture
	const feature = await new KernelForward({ context, weights, executor }).embed({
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
		options: { context, weights },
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
): Promise<ForwardCase> {
	const { context, weights, executor } = await createBackboneOptions(base, limit)
	const { architecture, memory } = context
	const { dimension, vocabulary, epsilon } = architecture
	if (weights.embedding.format !== 'F32') {
		throw new Error(`${name}: the embedding is ${weights.embedding.format}, not F32`)
	}
	const forward = new KernelForward({ context, weights, executor })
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
		options: { context, weights },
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
