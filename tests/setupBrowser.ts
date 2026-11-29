import type { DeviceLimits, PassDispatch } from '@src/core'
import type { PassCase } from './setup.js'
import { alignOffset, resolvePassShader } from '@src/core'
import { requireValue } from '@orkestrel/test'

/**
 * Holds the WebGPU buffer usage flags and the read map mode the WebGPU specification fixes; the
 * installed `lib.dom.d.ts` types them as numbers and declares no value for them.
 */
export const PASS_USAGE = Object.freeze({
	read: 0x0001,
	source: 0x0004,
	destination: 0x0008,
	uniform: 0x0040,
	storage: 0x0080,
	map: 0x0001,
})

/** Describes the device a pass case runs on: the device, its adapter's vendor and architecture, and its limits. */
export interface PassDevice {
	readonly device: GPUDevice
	readonly vendor: string
	readonly architecture: string
	readonly limits: DeviceLimits
}

/**
 * Reads the limits the pass planner takes from a device's WebGPU limits.
 *
 * @param limits - The device's limits
 * @returns The planner's limits
 */
export function readPassLimits(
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
		limits: readPassLimits(device.limits),
	}
}

/**
 * Compiles one WGSL source and creates its compute pipeline on an automatic layout, refusing a source
 * whose compilation reports an error.
 *
 * @param device - The device
 * @param code - The source
 * @param entry - The entry point
 * @returns The pipeline
 * @throws Thrown with each compilation error's line, column, and message
 */
export async function createPassPipeline(
	device: GPUDevice,
	code: string,
	entry: string,
): Promise<GPUComputePipeline> {
	const module = device.createShaderModule({ code })
	const info = await module.getCompilationInfo()
	const errors = info.messages.filter((message) => message.type === 'error')
	if (errors.length > 0) {
		throw new Error(
			`${entry}: ${errors.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`).join('; ')}`,
		)
	}
	return device.createComputePipelineAsync({
		layout: 'auto',
		compute: { module, entryPoint: entry },
	})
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
 * Encodes one pass into an open compute pass: its pipeline, its storage bindings at group 0 in slot
 * order, and its parameters as a uniform block of 32-bit unsigned integers at group 1, binding 0.
 *
 * @param device - The device
 * @param compute - The open compute pass
 * @param buffers - The case's device buffers
 * @param pass - The pass
 * @param pipeline - The pass's pipeline
 */
export function encodePass(
	device: GPUDevice,
	compute: GPUComputePassEncoder,
	buffers: readonly GPUBuffer[],
	pass: PassDispatch,
	pipeline: GPUComputePipeline,
): void {
	const uniform = device.createBuffer({
		size: alignOffset(Math.max(4 * pass.parameters.length, 16), 16),
		usage: PASS_USAGE.uniform | PASS_USAGE.destination,
	})
	device.queue.writeBuffer(uniform, 0, Uint32Array.from(pass.parameters))
	compute.setPipeline(pipeline)
	compute.setBindGroup(
		0,
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: pass.bindings.map((binding, index) => ({
				binding: index,
				resource: {
					buffer: requireValue(buffers[binding.buffer], `device buffer ${binding.buffer}`),
					offset: binding.offset,
					size: binding.size,
				},
			})),
		}),
	)
	compute.setBindGroup(
		1,
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(1),
			entries: [{ binding: 0, resource: { buffer: uniform } }],
		}),
	)
	const [x, y, z] = pass.groups
	compute.dispatchWorkgroups(x, y, z)
}

/**
 * Runs a pass case on a device: its buffers created and written, each step's writes and then its
 * passes in one compute pass and one submission, and one readback of the case's output elements of
 * buffer 0, all inside a validation error scope.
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
		const buffer = device.createBuffer({
			size: alignOffset(Math.max(bytes.length, 16), 16),
			usage: PASS_USAGE.storage | PASS_USAGE.source | PASS_USAGE.destination,
		})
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
	for (const step of steps) {
		for (const [index, offset, bytes] of step.writes) {
			device.queue.writeBuffer(
				requireValue(buffers[index], `device buffer ${index}`),
				offset,
				bytes,
			)
		}
		const encoder = device.createCommandEncoder()
		const compute = encoder.beginComputePass()
		for (const [pass, pipeline] of step.passes) encodePass(device, compute, buffers, pass, pipeline)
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
	for (const buffer of [...buffers, staging]) buffer.destroy()
	if (error !== null) throw new Error(`${kase.name}: ${error.message}`)
	return values
}
