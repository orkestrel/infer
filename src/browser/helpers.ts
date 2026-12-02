import type {
	AdapterInterface,
	AdapterOptions,
	BatchPage,
	DeltaState,
	DeviceLimits,
	DeviceReading,
	Digest,
	PassDispatch,
	SectionInterface,
	SectionOptions,
	ShaderFeatures,
} from '@src/core'
import type { GraphicsWorkerValue } from './types.js'
import { isArray, isArrayBuffer, isRecord, isString, isUint8Array } from '@orkestrel/contract'
import {
	alignOffset,
	inferDeviceTier,
	InferError,
	recordThreadFault,
	SHA256_PATTERN,
} from '@src/core'
import { PASS_USAGE } from './constants.js'

/**
 * Records the first failure among a host's Web Workers in the host's status buffer, listening to one
 * worker for its life.
 *
 * @remarks
 * An `error` event, which the worker fires when it raises, records the worker and is cancelled, so
 * the page reports no uncaught error of its own. A `messageerror` event, which the worker fires when
 * the calling thread cannot read a message it sent, records the worker too. Each records through
 * `recordThreadFault`, so the first failure wins. A host calls it on each worker it creates, before
 * the worker can fail.
 *
 * @param worker - The worker to listen to
 * @param status - The host's status buffer
 * @param index - The worker's index in its host
 *
 * @example
 * ```ts
 * watchThreadWorker(new Worker(url), status, 0)
 * ```
 */
export function watchThreadWorker(worker: Worker, status: Int32Array, index: number): void {
	worker.addEventListener('error', (event: ErrorEvent) => {
		event.preventDefault()
		recordThreadFault(status, index)
	})
	worker.addEventListener('messageerror', () => recordThreadFault(status, index))
}

/**
 * Reads the limits the pass planner takes from a WebGPU adapter's or device's limits.
 *
 * @param limits - The adapter's or the device's limits
 * @returns The planner's limits, each member mirroring the WebGPU limit `DeviceLimits` names
 *
 * @example
 * ```ts
 * readDeviceLimits(device.limits).binding === device.limits.maxStorageBufferBindingSize // true
 * ```
 */
export function readDeviceLimits(
	limits: Pick<
		GPUSupportedLimits,
		| 'maxBufferSize'
		| 'maxStorageBufferBindingSize'
		| 'maxStorageBuffersPerShaderStage'
		| 'minStorageBufferOffsetAlignment'
		| 'maxComputeWorkgroupsPerDimension'
		| 'maxComputeInvocationsPerWorkgroup'
		| 'maxComputeWorkgroupStorageSize'
	>,
): DeviceLimits {
	return {
		buffer: limits.maxBufferSize,
		binding: limits.maxStorageBufferBindingSize,
		bindings: limits.maxStorageBuffersPerShaderStage,
		alignment: limits.minStorageBufferOffsetAlignment,
		groups: limits.maxComputeWorkgroupsPerDimension,
		invocations: limits.maxComputeInvocationsPerWorkgroup,
		storage: limits.maxComputeWorkgroupStorageSize,
	}
}

/**
 * Reads what the device chooser judges from a page's WebGPU adapter: who made it, whether it is a
 * fallback adapter, its limits, its features, and the page's WGSL language features.
 *
 * @remarks
 * It reads `navigator.gpu.wgslLanguageFeatures` at the call, and each list of names it returns is a
 * sorted, frozen copy.
 *
 * @param adapter - The page's adapter
 * @returns The reading, its limits as `readDeviceLimits` reads them
 *
 * @example
 * ```ts
 * readDevice(adapter).fallback === adapter.info.isFallbackAdapter // true
 * ```
 */
export function readDevice(adapter: GPUAdapter): DeviceReading {
	const { vendor, architecture, description, isFallbackAdapter } = adapter.info
	const features = Object.freeze(Array.from(adapter.features).toSorted())
	return {
		vendor,
		architecture,
		tier: inferDeviceTier(vendor, architecture, isFallbackAdapter, description),
		fallback: isFallbackAdapter,
		subgroups: features.includes('subgroups'),
		f16: features.includes('shader-f16'),
		limits: readDeviceLimits(adapter.limits),
		features,
		language: Object.freeze(Array.from(navigator.gpu.wgslLanguageFeatures).toSorted()),
	}
}

/**
 * Resolves the optional WebGPU shader features (`'subgroups'`, `'shader-f16'`) to request from an
 * adapter, admitting each only when advertised by `adapter.features` and not explicitly disabled.
 *
 * @param adapter - The WebGPU adapter
 * @param requested - Optional feature overrides (`subgroups`, `f16`)
 * @returns The list of optional `GPUFeatureName` entries for `adapter.requestDevice`
 *
 * @example
 * ```ts
 * resolveRequiredFeatures(adapter) // ['shader-f16', 'subgroups'] when both are advertised
 * ```
 */
export function resolveRequiredFeatures(
	adapter: Pick<GPUAdapter, 'features'>,
	requested?: Partial<ShaderFeatures>,
): readonly GPUFeatureName[] {
	const wanted: GPUFeatureName[] = []
	const candidates: ReadonlyArray<readonly [name: GPUFeatureName, enabled: boolean]> = [
		['subgroups', requested?.subgroups !== false],
		['shader-f16', requested?.f16 !== false],
	]
	for (const [name, enabled] of candidates) {
		if (enabled && adapter.features.has(name)) {
			wanted.push(name)
		}
	}
	return Object.freeze(wanted)
}

/**
 * Reads active optional shader features (`subgroups`, `f16`) from a live `GPUDevice` together with
 * any caller overrides and strict-mode precision constraint.
 *
 * @param device - The live WebGPU device
 * @param strict - When true, disables `f16` tile staging unless explicitly requested so strict bounds hold
 * @param requested - Optional explicit overrides
 * @returns Effective `ShaderFeatures` flags for WGSL compilation
 *
 * @example
 * ```ts
 * readShaderFeatures(device, true).f16 // false unless explicitly requested
 * ```
 */
export function readShaderFeatures(
	device: Pick<GPUDevice, 'features'>,
	strict: boolean,
	requested?: Partial<ShaderFeatures>,
): ShaderFeatures {
	const hasSubgroups = device.features.has('subgroups')
	const hasF16 = device.features.has('shader-f16')
	return Object.freeze({
		subgroups: requested?.subgroups === false ? false : hasSubgroups,
		f16: requested?.f16 === false ? false : requested?.f16 === true ? hasF16 : !strict && hasF16,
	})
}

/**
 * Projects a live `AdapterInterface` into plain `AdapterOptions` suitable for structured cloning
 * across a WebGPU worker boundary.
 *
 * @param adapter - The adapter to project
 * @returns Plain `AdapterOptions` with cloned arrays
 *
 * @example
 * ```ts
 * projectAdapterOptions(adapter).digest === adapter.digest // true
 * ```
 */
export function projectAdapterOptions(adapter: AdapterInterface): AdapterOptions {
	return {
		digest: adapter.digest,
		family: adapter.family,
		alpha: adapter.alpha,
		scale: adapter.scale,
		...(adapter.base === undefined ? {} : { base: adapter.base }),
		pairs: adapter.pairs.map((pair) => ({
			name: pair.name,
			layer: pair.layer,
			group: pair.group,
			slot: pair.slot,
			target: pair.target,
			columns: pair.columns,
			rows: pair.rows,
			rank: pair.rank,
			alpha: pair.alpha,
			down: pair.down.slice(),
			up: pair.up.slice(),
		})),
	}
}

/**
 * Projects a live `SectionInterface` into plain `SectionOptions` suitable for structured cloning
 * across a WebGPU worker boundary.
 *
 * @param patch - The section patch to project
 * @returns Plain `SectionOptions` with cloned arrays
 *
 * @example
 * ```ts
 * projectSectionOptions(patch).digest === patch.digest // true
 * ```
 */
export function projectSectionOptions(patch: SectionInterface): SectionOptions {
	return {
		digest: patch.digest,
		family: patch.family,
		...(patch.base === undefined ? {} : { base: patch.base }),
		entries: patch.entries.map((entry) => ({
			name: entry.name,
			...(entry.layer === undefined ? {} : { layer: entry.layer }),
			target: entry.target,
			rows: entry.rows,
			columns: entry.columns,
			values: entry.values.slice(),
		})),
	}
}

/**
 * Collects unique `ArrayBuffer` instances backing a `GraphicsWorkerValue` reply so `postMessage`
 * transfers them zero-copy across the worker boundary.
 *
 * @param value - The reply value, or undefined for void commands
 * @returns Unique transferable `ArrayBuffer` instances
 *
 * @example
 * ```ts
 * collectGraphicsBuffers(Float32Array.of(1, 2)).length // 1
 * ```
 */
export function collectGraphicsBuffers(
	value: GraphicsWorkerValue | undefined,
): readonly ArrayBuffer[] {
	if (value === undefined) return []
	if (value instanceof Float32Array) {
		return isArrayBuffer(value.buffer) ? [value.buffer] : []
	}
	const views: readonly ArrayBufferView[] =
		'ids' in value
			? [value.ids, value.logits]
			: 'logprobs' in value
				? [value.logprobs]
				: 'keys' in value
					? [
							...value.keys,
							...value.values,
							...(value.delta === undefined
								? []
								: [...value.delta.windows, ...value.delta.matrices]),
						]
					: 'states' in value
						? [
								...value.states,
								...(value.logits instanceof Float32Array ? [value.logits] : value.logits),
								...('state' in value && value.state !== undefined
									? [...value.state.windows, ...value.state.matrices]
									: []),
							]
						: 'pages' in value
							? [
									...value.logits,
									...value.pages,
									...value.deltas.flatMap((delta) =>
										delta === undefined ? [] : [...delta.windows, ...delta.matrices],
									),
								]
							: []
	const unique = new Set<ArrayBuffer>()
	for (const view of views) {
		if (isArrayBuffer(view.buffer)) {
			unique.add(view.buffer)
		}
	}
	return Array.from(unique)
}

/**
 * Resolves the limits a graphics forward requests of its device, by their WebGPU names: each
 * requested member, and the adapter's value of every member the request leaves out.
 *
 * @param adapter - The adapter's limits, as `readDeviceLimits` reads them
 * @param requested - The members the caller requests, or undefined for none
 * @returns The `requiredLimits` of a WebGPU device request
 *
 * @example
 * ```ts
 * resolveRequiredLimits(readDeviceLimits(adapter.limits), { binding: 134_217_728 }).maxStorageBufferBindingSize // 134217728
 * ```
 */
export function resolveRequiredLimits(
	adapter: DeviceLimits,
	requested: Partial<DeviceLimits> | undefined,
): Readonly<Record<string, number>> {
	return {
		maxBufferSize: requested?.buffer ?? adapter.buffer,
		maxStorageBufferBindingSize: requested?.binding ?? adapter.binding,
		maxStorageBuffersPerShaderStage: requested?.bindings ?? adapter.bindings,
		minStorageBufferOffsetAlignment: requested?.alignment ?? adapter.alignment,
		maxComputeWorkgroupsPerDimension: requested?.groups ?? adapter.groups,
		maxComputeInvocationsPerWorkgroup: requested?.invocations ?? adapter.invocations,
		maxComputeWorkgroupStorageSize: requested?.storage ?? adapter.storage,
	}
}

/**
 * Builds the uniform values of a run of passes: each pass's parameters as 32-bit unsigned integers in
 * a slot of its own, every slot one stride long, so one buffer serves every pass of a submission.
 *
 * @remarks
 * The stride is the smallest multiple of `alignment` that holds the longest parameter list and 16
 * bytes. Pass `i` reads its parameters from byte `i * stride`; the rest of its slot is zeros.
 *
 * @param passes - The passes, in dispatch order
 * @param alignment - The device's `minUniformBufferOffsetAlignment`
 * @returns The values, and the stride in bytes
 *
 * @example
 * ```ts
 * buildPassUniforms([{ program: 'add', bindings, groups: [1, 1, 1], parameters: [0, 64, 64] }], 256) // [Uint32Array(64) [0, 64, 64, 0, …], 256]
 * ```
 */
export function buildPassUniforms(
	passes: readonly PassDispatch[],
	alignment: number,
): readonly [values: Uint32Array<ArrayBuffer>, stride: number] {
	const longest = Math.max(16, ...passes.map((pass) => 4 * pass.parameters.length))
	const stride = alignOffset(longest, alignment)
	const slot = stride / 4
	const values = Uint32Array.from(
		{ length: passes.length * slot },
		(_, at) => passes[Math.floor(at / slot)]?.parameters[at % slot] ?? 0,
	)
	return [values, stride]
}

/**
 * Creates one storage buffer a pass plan binds, which a copy can write and read: at least `size`
 * bytes, rounded up to a multiple of 16 and at least 16, and zeros until written.
 *
 * @param device - The device
 * @param size - The plan's byte length of the buffer
 * @returns The buffer
 *
 * @example
 * ```ts
 * createPassBuffer(device, 1_000).size // 1008
 * ```
 */
export function createPassBuffer(device: GPUDevice, size: number): GPUBuffer {
	return device.createBuffer({
		size: alignOffset(Math.max(size, 16), 16),
		usage: PASS_USAGE.storage | PASS_USAGE.source | PASS_USAGE.destination,
	})
}

/**
 * Compiles one WGSL source and creates its compute pipeline on an automatic layout.
 *
 * @remarks
 * Thrown with the `DEVICE` code, carrying each compilation error's line, column, and message, when
 * the source fails to compile, and when the device refuses the pipeline.
 *
 * @param device - The device
 * @param code - The source
 * @param entry - The entry point
 * @returns The pipeline
 *
 * @example
 * ```ts
 * const pipeline = await createPassPipeline(device, PASS_SOURCES.add, 'main')
 * ```
 */
export async function createPassPipeline(
	device: GPUDevice,
	code: string,
	entry: string,
): Promise<GPUComputePipeline> {
	const module = device.createShaderModule({ code })
	const info = await module.getCompilationInfo()
	const errors = info.messages
		.filter((message) => message.type === 'error')
		.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`)
	if (errors.length > 0) {
		throw new InferError(`The WGSL entry ${entry} fails to compile: ${errors.join('; ')}`, {
			code: 'DEVICE',
			context: { entry, errors },
		})
	}
	return device
		.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry } })
		.catch((cause: unknown) => {
			throw new InferError(`The device refused the pipeline of the WGSL entry ${entry}.`, {
				code: 'DEVICE',
				context: { entry },
				cause,
			})
		})
}

/**
 * Encodes one pass into an open compute pass: its pipeline, its storage bindings at group 0 in slot
 * order, and its uniform block at group 1, binding 0.
 *
 * @remarks
 * `uniform` locates the pass's parameters, written as `buildPassUniforms` lays them out; its `size`
 * holds at least the program's uniform block. Each binding indexes `buffers` by its `buffer`.
 * Thrown with the `ARGUMENT` code when a binding names no buffer of `buffers`.
 *
 * @param device - The device
 * @param compute - The open compute pass
 * @param buffers - The device buffers the pass's bindings index
 * @param pass - The pass
 * @param pipeline - The pass's pipeline
 * @param uniform - The window of the uniform buffer that holds the pass's parameters
 *
 * @example
 * ```ts
 * encodePass(device, compute, buffers, pass, pipeline, { buffer: uniform, offset: 0, size: 48 })
 * ```
 */
export function encodePass(
	device: GPUDevice,
	compute: GPUComputePassEncoder,
	buffers: readonly GPUBuffer[],
	pass: PassDispatch,
	pipeline: GPUComputePipeline,
	uniform: GPUBufferBinding,
): void {
	compute.setPipeline(pipeline)
	compute.setBindGroup(
		0,
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: pass.bindings.map((binding, index) => {
				const buffer = buffers[binding.buffer]
				if (buffer === undefined) {
					throw new InferError(
						`A ${pass.program} pass binds device buffer ${binding.buffer}; the forward holds ${buffers.length}.`,
						{ code: 'ARGUMENT', context: { program: pass.program, buffer: binding.buffer } },
					)
				}
				return {
					binding: index,
					resource: { buffer, offset: binding.offset, size: binding.size },
				}
			}),
		}),
	)
	compute.setBindGroup(
		1,
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(1),
			entries: [{ binding: 0, resource: uniform }],
		}),
	)
	const [x, y, z] = pass.groups
	compute.dispatchWorkgroups(x, y, z)
}

/**
 * Splits a byte range of a file stored in pieces into the part of each piece the range covers, in
 * order.
 *
 * @param offset - The range's first byte, a non-negative integer
 * @param length - The range's length in bytes, a non-negative integer
 * @param piece - The length of every piece but the last, a positive integer
 * @returns Each covered piece's index, then the first byte and the end of the covered part, counted
 * from the piece's first byte; none for an empty range
 *
 * @example
 * ```ts
 * computeCachedSpans(6, 6, 4) // [[1, 2, 4], [2, 0, 4]]
 * ```
 */
export function computeCachedSpans(
	offset: number,
	length: number,
	piece: number,
): ReadonlyArray<readonly [index: number, start: number, end: number]> {
	if (length === 0) return []
	const first = Math.floor(offset / piece)
	const last = Math.floor((offset + length - 1) / piece)
	return Array.from({ length: last - first + 1 }, (_, step) => {
		const base = (first + step) * piece
		return [
			first + step,
			Math.max(offset, base) - base,
			Math.min(offset + length, base + piece) - base,
		] as const
	})
}

/**
 * Extracts the piece digests from a cached source's entry record, when the record describes a whole
 * file of `size` bytes stored in `piece`-byte pieces.
 *
 * @remarks
 * The record is what the `entries` store of `CACHE_STORES` returned, read as untrusted data. It
 * describes the file when its `size` and `piece` equal the arguments and its `digests` holds one
 * SHA-256 digest, 64 lowercase hexadecimal characters, per piece: `Math.ceil(size / piece)` of them.
 *
 * @param record - The stored record, or `undefined` for a missing entry
 * @param size - The file's length in bytes
 * @param piece - The piece length the cached source stores the file in
 * @returns The digests, in piece order; `undefined` when the record describes no such file
 *
 * @example
 * ```ts
 * extractCachedDigests({ key: 'a.gguf', size: 4, piece: 4, digests: [digest] }, 4, 4) // [digest]
 * extractCachedDigests({ key: 'a.gguf', size: 4, piece: 2, digests: [digest] }, 4, 4) // undefined
 * ```
 */
export function extractCachedDigests(
	record: unknown,
	size: number,
	piece: number,
): readonly Digest[] | undefined {
	if (!isRecord(record) || record.size !== size || record.piece !== piece) return undefined
	const { digests } = record
	if (!isArray(digests) || digests.length !== Math.ceil(size / piece)) return undefined
	const valid = digests.filter(
		(digest): digest is Digest => isString(digest) && SHA256_PATTERN.test(digest),
	)
	return valid.length === digests.length ? valid : undefined
}

/**
 * Extracts the bytes from a cached source's piece record, when they are an array of `length` bytes.
 *
 * @remarks
 * The record is what the `pieces` store of `CACHE_STORES` returned, read as untrusted data. The
 * returned array views the record's own buffer.
 *
 * @param record - The stored record, or `undefined` for a missing piece
 * @param length - The piece's length in bytes
 * @returns The piece's bytes; `undefined` when the record holds no array of that length
 *
 * @example
 * ```ts
 * extractPieceBytes({ key: 'a.gguf', index: 0, bytes: Uint8Array.of(1, 2) }, 2) // Uint8Array [1, 2]
 * extractPieceBytes({ key: 'a.gguf', index: 0, bytes: Uint8Array.of(1, 2) }, 3) // undefined
 * ```
 */
export function extractPieceBytes(
	record: unknown,
	length: number,
): Uint8Array<ArrayBuffer> | undefined {
	const bytes = isRecord(record) ? record.bytes : undefined
	if (!isUint8Array(bytes) || bytes.length !== length) return undefined
	const { buffer } = bytes
	return buffer instanceof ArrayBuffer
		? new Uint8Array(buffer, bytes.byteOffset, bytes.length)
		: undefined
}

/**
 * Builds the key range over every piece a cached source stores of one file.
 *
 * @param key - The file's key
 * @returns The range from piece 0 of the file to its last piece, over the `pieces` store's
 * `[key, index]` keys
 *
 * @example
 * ```ts
 * buildPieceRange('a.gguf').includes(['a.gguf', 3]) // true
 * ```
 */
export function buildPieceRange(key: string): IDBKeyRange {
	return IDBKeyRange.bound([key, 0], [key, Number.POSITIVE_INFINITY])
}

/**
 * Computes a compact 8-float content fingerprint over a hybrid delta state's windows and matrices
 * so GPU and worker slot caches detect in-place CPU mutations in constant time.
 *
 * @param state - The hybrid delta state to sample
 * @returns An 8-element `Float32Array` stamp
 *
 * @example
 * ```ts
 * computeDeltaStamp({ past: 0, windows: [Float32Array.of(1, 2)], matrices: [Float32Array.of(3, 4)] }).length // 8
 * ```
 */
export function computeDeltaStamp(state: DeltaState): Float32Array<ArrayBuffer> {
	const stamp = new Float32Array(8)
	const firstWin = state.windows[0]
	const lastWin = state.windows[state.windows.length - 1]
	const firstMat = state.matrices[0]
	const lastMat = state.matrices[state.matrices.length - 1]
	stamp[0] = firstWin?.[0] ?? 0
	stamp[1] = firstWin?.[firstWin.length - 1] ?? 0
	stamp[2] = lastWin?.[Math.floor((lastWin.length - 1) / 2)] ?? 0
	stamp[3] = lastWin?.[lastWin.length - 1] ?? 0
	stamp[4] = firstMat?.[0] ?? 0
	stamp[5] = firstMat?.[Math.floor((firstMat.length - 1) / 2)] ?? 0
	stamp[6] = firstMat?.[firstMat.length - 1] ?? 0
	stamp[7] = lastMat?.[lastMat.length - 1] ?? 0
	return stamp
}

/**
 * Checks whether a hybrid delta state still matches a previously computed `computeDeltaStamp`
 * fingerprint.
 *
 * @param state - The live delta state to inspect
 * @param stamp - The 8-element stamp recorded on the prior writeback
 * @returns True if every sampled element matches; false otherwise
 *
 * @example
 * ```ts
 * matchesDeltaStamp(delta, computeDeltaStamp(delta)) // true
 * ```
 */
export function matchesDeltaStamp(state: DeltaState, stamp: Float32Array): boolean {
	if (stamp.length !== 8) return false
	const live = computeDeltaStamp(state)
	for (let index = 0; index < 8; index += 1) {
		if (!Object.is(live[index], stamp[index])) return false
	}
	return true
}

/**
 * Extracts raw key and value row bytes for positions `[past, past + count)` across all attention
 * layers of `pages` into one contiguous transferable byte buffer.
 *
 * @param pages - Physical KV pages covering `[0, past + count)`
 * @param layers - Number of attention layers stored in each page
 * @param past - Starting row index
 * @param count - Number of newly appended rows to pack
 * @returns Packed row bytes (`layers * 2 * count * stride`), or an empty buffer when `layers` or `count` is zero
 *
 * @example
 * ```ts
 * extractBatchPageRows([], 0, 0, 1).byteLength // 0
 * ```
 */
export function extractBatchPageRows(
	pages: readonly BatchPage[],
	layers: number,
	past: number,
	count: number,
): Uint8Array<ArrayBuffer> {
	const first = pages[0]
	if (first === undefined || layers <= 0 || count <= 0) return new Uint8Array(0)
	const { block, stride } = first
	const out = new Uint8Array(layers * 2 * count * stride)
	let cursor = 0
	for (let layer = 0; layer < layers; layer += 1) {
		for (let side = 0; side < 2; side += 1) {
			for (let step = 0; step < count; step += 1) {
				const slot = past + step
				const pageIndex = Math.floor(slot / block)
				const page = pages[pageIndex]
				const inPage = slot - pageIndex * block
				if (page !== undefined) {
					const baseByte = ((layer * 2 + side) * page.block + inPage) * page.stride
					out.set(new Uint8Array(page.buffer, baseByte, stride), cursor)
				}
				cursor += stride
			}
		}
	}
	return out
}

/**
 * Applies packed raw key and value row bytes produced by `extractBatchPageRows` back into physical
 * KV `pages` at positions `[past, past + count)`.
 *
 * @param pages - Destination physical KV pages covering `[0, past + count)`
 * @param layers - Number of attention layers stored in each page
 * @param past - Starting row index
 * @param count - Number of newly appended rows to write
 * @param bytes - Packed row bytes returned across the worker boundary
 *
 * @example
 * ```ts
 * applyBatchPageRows([], 0, 0, 0, new Uint8Array(0))
 * ```
 */
export function applyBatchPageRows(
	pages: readonly BatchPage[],
	layers: number,
	past: number,
	count: number,
	bytes: Uint8Array,
): void {
	const first = pages[0]
	if (first === undefined || layers <= 0 || count <= 0 || bytes.byteLength === 0) return
	const { block, stride } = first
	let cursor = 0
	for (let layer = 0; layer < layers; layer += 1) {
		for (let side = 0; side < 2; side += 1) {
			for (let step = 0; step < count; step += 1) {
				const slot = past + step
				const pageIndex = Math.floor(slot / block)
				const page = pages[pageIndex]
				const inPage = slot - pageIndex * block
				if (page !== undefined) {
					const baseByte = ((layer * 2 + side) * page.block + inPage) * page.stride
					new Uint8Array(page.buffer, baseByte, stride).set(bytes.subarray(cursor, cursor + stride))
				}
				cursor += stride
			}
		}
	}
}
