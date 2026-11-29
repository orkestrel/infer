import type { DeviceLimits, PassDispatch } from '@src/core'
import { alignOffset, LearnError, recordThreadFault } from '@src/core'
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
		throw new LearnError(`The WGSL entry ${entry} fails to compile: ${errors.join('; ')}`, {
			code: 'DEVICE',
			context: { entry, errors },
		})
	}
	return device
		.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry } })
		.catch((cause: unknown) => {
			throw new LearnError(`The device refused the pipeline of the WGSL entry ${entry}.`, {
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
