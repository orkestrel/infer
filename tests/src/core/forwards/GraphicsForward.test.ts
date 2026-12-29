import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import type { BatchPage } from '@src/core'
import {
	Adapter,
	ADAPTER_BUDGET,
	alignOffset,
	buildAdapterSum,
	computeCacheRowBytes,
	computeChannels,
	computeMemoryLayout,
	computeMixers,
	computePassAdapterLayout,
	computePassStateLayout,
	computeRotaryImage,
	CONVOLUTION_TAPS,
	FORWARD_CHUNK,
	GraphicsForward,
	isCacheState,
	isInferError,
	planPasses,
	readDeviceLimits,
	Section,
	UPLOAD_CHUNK,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildMoEBase,
	buildPassAdapter,
	buildQ8SlotTestBase,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	createMockGraphicsDevice,
	createRecordingAdapter,
	matchesBits,
	recordUploads,
	stageNothing,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
	verifyNothing,
} from '../../../setup.js'

describe('GraphicsForward', () => {
	it('refuses a mismatched options.device before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const mismatch = captureError(() =>
			Reflect.construct(GraphicsForward, [
				{},
				{ context: options.context, weights: options.weights, device: {} },
			]),
		)
		expect(mismatch).toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
	})

	it('admits a scaled granitemoe architecture past its option checks to the device limits', async () => {
		const moeOptions = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await moeOptions.executor.destroy()
		const admitted = captureError(() =>
			Reflect.construct(GraphicsForward, [
				undefined,
				{ context: moeOptions.context, weights: moeOptions.weights },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
		expect(
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: moeOptions.context, weights: moeOptions.weights, chunk: 0 },
				]),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses a present pager that isExpertPager refuses before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await options.executor.destroy()
		const refusals = [
			undefined,
			null,
			{},
			{ stage: 'stage' },
			{ verify: verifyNothing },
			{ stage: stageNothing, verify: 1 },
		].map((pager) =>
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: options.context, weights: options.weights, pager },
				]),
			),
		)
		expect(
			refusals.map((error) => isInferError(error) && error.code === 'ARGUMENT' && error.context),
		).toStrictEqual(refusals.map(() => ({ field: 'pager' })))
		const admitted = captureError(() =>
			Reflect.construct(GraphicsForward, [
				undefined,
				{ context: options.context, weights: options.weights, pager: { stage: stageNothing } },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
	})

	it('refuses invalid chunk counts in the constructor with ARGUMENT', async () => {
		const denseOptions = await createBackboneOptions(buildTinyBase(), 16)
		await denseOptions.executor.destroy()
		expect(
			captureError(() =>
				Reflect.construct(GraphicsForward, [
					undefined,
					{ context: denseOptions.context, weights: denseOptions.weights, chunk: 0 },
				]),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('reads the context memory during construction to upload the weights and holds no reference to it through destroy', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const reads = createRecorder()
		const writes = createRecorder<[unknown, number, Uint8Array]>()
		const bufferEnds = createRecorder()
		const deviceEnds = createRecorder()
		const context = {
			strict: options.context.strict,
			architecture: options.context.architecture,
			limit: options.context.limit,
		}
		Object.defineProperty(context, 'memory', {
			enumerable: true,
			get: () => {
				reads.handler()
				return options.context.memory
			},
		})
		const buffer = {
			size: 2 ** 32,
			usage: WGSL_USAGE.uniform | WGSL_USAGE.destination | WGSL_USAGE.storage | WGSL_USAGE.source,
			destroy: bufferEnds.handler,
		}
		const device = {
			limits: {
				maxBufferSize: 2 ** 32,
				maxStorageBufferBindingSize: 2 ** 32,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: 256,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			},
			features: new Set<string>(),
			lost: new Promise<never>(() => undefined),
			queue: { writeBuffer: writes.handler },
			destroy: deviceEnds.handler,
		}
		Object.assign(device, { createBuffer: () => buffer, createBindGroupLayout: () => ({}) })
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			device,
			{ context, weights: options.weights, owned: true },
		])
		expect(reads.count).toBe(1)
		expect(writes.count).toBeGreaterThanOrEqual(1)
		expect(writes.calls[0]?.[2]?.some((byte) => byte !== 0)).toBe(true)
		await forward.destroy()
		expect(reads.count).toBe(1)
		expect(bufferEnds.count).toBeGreaterThan(0)
		expect(deviceEnds.count).toBe(1)
	})

	it('warms all block kinds in hybrid architectures and prunes unreachable shaders per architecture', async () => {
		const bufferEnds = createRecorder()
		const writes = createRecorder()
		const submits = createRecorder()
		const pushes = createRecorder()
		const deviceEnds = createRecorder()
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}

		// 1. Hybrid model (delta layers 0..2, attention layer 3) at limit >= 32: must warm BOTH delta and attention prefill/decode shaders, and skip expert*.
		const hybridCompiled: string[] = []
		const hybridOptions = await createBackboneOptions(
			buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'Q8_0'),
			64,
		)
		onTestFinished(() => hybridOptions.executor.destroy())
		const hybridDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: { writeBuffer: writes.handler, submit: submits.handler },
				pushErrorScope: pushes.handler,
				destroy: deviceEnds.handler,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) hybridCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const hybridForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			hybridDevice,
			{
				context: { ...hybridOptions.context, strict: false },
				weights: hybridOptions.weights,
			},
		])
		await hybridForward.warmup()
		await hybridForward.destroy()
		expect(hybridCompiled).toContain('convolve.slot')
		expect(hybridCompiled).toContain('recur.slot')
		expect(hybridCompiled).toContain('deltaPrep.main')
		expect(hybridCompiled).toContain('deltaGateNorm.main')
		expect(hybridCompiled).toContain('convolve.slots')
		expect(hybridCompiled).not.toContain('recur.slots')
		expect(hybridCompiled).toContain('attend.slotDecode')
		expect(hybridCompiled).toContain('attend.slotFast')
		expect(hybridCompiled).toContain('ropeCache.slot')
		expect(hybridCompiled).toContain('attend.slots')
		expect(hybridCompiled).toContain('attend.slotsFast')
		expect(hybridCompiled).toContain('copy.slots')
		expect(hybridCompiled.some((name) => name.startsWith('expert'))).toBe(false)
		expect(hybridCompiled.some((name) => name.startsWith('route'))).toBe(false)

		// 2. Pure attention model: must prune delta*, convolve*, recur*, expert*, and route* shaders.
		const attnCompiled: string[] = []
		const attnOptions = await createBackboneOptions(buildTinyBase(), 64)
		onTestFinished(() => attnOptions.executor.destroy())
		const attnDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: { writeBuffer: writes.handler, submit: submits.handler },
				pushErrorScope: pushes.handler,
				destroy: deviceEnds.handler,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) attnCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const attnForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			attnDevice,
			{
				context: { ...attnOptions.context, strict: false },
				weights: attnOptions.weights,
			},
		])
		await attnForward.warmup()
		await attnForward.destroy()
		expect(attnCompiled).toContain('attend.slotDecode')
		expect(attnCompiled).toContain('attend.slotFast')
		expect(attnCompiled).toContain('copy.slots')
		expect(attnCompiled.some((name) => name.startsWith('convolve'))).toBe(false)
		expect(attnCompiled.some((name) => name.startsWith('recur'))).toBe(false)
		expect(attnCompiled.some((name) => name.startsWith('delta'))).toBe(false)
		expect(attnCompiled.some((name) => name.startsWith('expert'))).toBe(false)
		expect(attnCompiled.some((name) => name.startsWith('route'))).toBe(false)

		// 3. Pure delta model (no attention blocks): must prune attend*, ropeCache*, copy.slots, expert*, and route*.
		const deltaOnlyCompiled: string[] = []
		const deltaOnlyArchitecture = {
			...TINY_HYBRID_ARCHITECTURE,
			layers: 1,
		}
		const deltaOnlyWeights = {
			...hybridOptions.weights,
			blocks: hybridOptions.weights.blocks.slice(0, 1),
		}
		const deltaOnlyDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: { writeBuffer: writes.handler, submit: submits.handler },
				pushErrorScope: pushes.handler,
				destroy: deviceEnds.handler,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) deltaOnlyCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const deltaOnlyForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			deltaOnlyDevice,
			{
				context: {
					memory: hybridOptions.context.memory,
					strict: false,
					architecture: deltaOnlyArchitecture,
					limit: 64,
				},
				weights: deltaOnlyWeights,
			},
		])
		await deltaOnlyForward.warmup()
		await deltaOnlyForward.destroy()
		expect(deltaOnlyCompiled).toContain('convolve.slot')
		expect(deltaOnlyCompiled).toContain('recur.slot')
		expect(deltaOnlyCompiled).toContain('convolve.slots')
		expect(deltaOnlyCompiled.some((name) => name.startsWith('attend'))).toBe(false)
		expect(deltaOnlyCompiled.some((name) => name.startsWith('ropeCache'))).toBe(false)
		expect(deltaOnlyCompiled).not.toContain('copy.slots')
		expect(deltaOnlyCompiled.some((name) => name.startsWith('expert'))).toBe(false)

		// 4. MoE attention model: !strict warms expert* and prunes delta*, strict skips expertBucket / tile32.
		const moeLooseCompiled: string[] = []
		const moeStrictCompiled: string[] = []
		const moeOptions = await createBackboneOptions(
			buildMoEBase({
				architecture: {
					...TINY_MOE_ARCHITECTURE,
					dimension: 256,
					queries: 4,
					groups: 2,
					head: 64,
					rotary: 64,
					width: 256,
				},
				format: 'Q4_K',
				seed: 11,
			}),
			64,
		)
		onTestFinished(() => moeOptions.executor.destroy())
		const moeLooseDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: { writeBuffer: writes.handler, submit: submits.handler },
				pushErrorScope: pushes.handler,
				destroy: deviceEnds.handler,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) moeLooseCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const moeStrictDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: { writeBuffer: writes.handler, submit: submits.handler },
				pushErrorScope: pushes.handler,
				destroy: deviceEnds.handler,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) moeStrictCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const moeLoose: GraphicsForward = Reflect.construct(GraphicsForward, [
			moeLooseDevice,
			{
				context: { ...moeOptions.context, strict: false },
				weights: moeOptions.weights,
			},
		])
		const moeStrict: GraphicsForward = Reflect.construct(GraphicsForward, [
			moeStrictDevice,
			{
				context: { ...moeOptions.context, strict: true },
				weights: moeOptions.weights,
			},
		])
		await Promise.all([moeLoose.warmup(), moeStrict.warmup()])
		await Promise.all([moeLoose.destroy(), moeStrict.destroy()])
		expect(moeLooseCompiled).toContain('expertBucket.main')
		expect(moeLooseCompiled).toContain('expertGate.Q4_K.tile32')
		expect(moeLooseCompiled).toContain('expert.Q4_K.tile32')
		expect(moeLooseCompiled.some((name) => name.startsWith('convolve'))).toBe(false)
		expect(moeLooseCompiled.some((name) => name.startsWith('recur'))).toBe(false)
		expect(moeStrictCompiled).not.toContain('expertBucket.main')
		expect(moeStrictCompiled).not.toContain('expert.Q4_K.tile32')
	})

	it('initializes #fusedAdapter in the constructor when adapter is supplied so multiplyLora compiles automatically', async () => {
		const options = await createBackboneOptions(
			buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'Q8_0'),
			64,
		)
		onTestFinished(() => options.executor.destroy())
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: TINY_HYBRID_ARCHITECTURE.family,
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate'),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_up'),
			],
		})
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const baseLayout = computePassAdapterLayout(adapter, 64, 256)
		const ctorCreatedSizes: number[] = []
		const ctorCompiled: string[] = []
		const ctorDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
					ctorCreatedSizes.push(descriptor.size)
					return { size: descriptor.size, usage: descriptor.usage, destroy: () => undefined }
				},
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) ctorCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const ctorForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			ctorDevice,
			{
				context: { ...options.context, strict: false },
				weights: options.weights,
				adapter,
			},
		])
		await ctorForward.warmup()
		await ctorForward.destroy()

		const adaptCompiled: string[] = []
		const adaptDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) adaptCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const adaptForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			adaptDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		await adaptForward.adapt({ adapter })
		await adaptForward.warmup()
		await adaptForward.destroy()

		expect(ctorCreatedSizes.some((size) => size > baseLayout.length)).toBe(true)
		expect(ctorCompiled.some((name) => name.startsWith('multiplyLora.'))).toBe(true)
		expect(ctorCompiled.filter((name) => name.startsWith('multiplyLora.'))).toStrictEqual(
			adaptCompiled.filter((name) => name.startsWith('multiplyLora.')),
		)
	})

	it('refuses an empty VRAM delta sentinel on restore when no matching snapshot is live', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const device = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		await expect(
			forward.restore({ state: { past: 2, windows: [], matrices: [] }, count: 1 }),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { past: 2 },
		})
	})

	it('uploads rotary rows lazily in power-of-two chunks with 0-ULP computeRotaryImage parity for single-bank and rotary-spill layouts', async () => {
		const limit = 65_536
		const arch = {
			...TINY_ARCHITECTURE,
			layers: 1,
			rotary: TINY_ARCHITECTURE.head,
		}
		const baseOptions = await createBackboneOptions(buildTinyBase(), 64)
		onTestFinished(() => baseOptions.executor.destroy())
		const eager = computeRotaryImage(arch, 4096)
		const rowBytes = 4 * arch.rotary
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		for (const cap of [undefined, 4 * arch.rotary * 64]) {
			const writes: Array<{
				readonly buffer: unknown
				readonly offset: number
				readonly bytes: Uint8Array<ArrayBuffer>
			}> = []
			const device = Object.assign(
				{
					limits,
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: (
							buffer: unknown,
							offset: number,
							data: ArrayBufferView | ArrayBuffer,
							dataOffset = 0,
							dataSize?: number,
						) => {
							const raw =
								data instanceof ArrayBuffer
									? new Uint8Array(data, dataOffset, dataSize ?? data.byteLength - dataOffset)
									: new Uint8Array(
											data.buffer,
											data.byteOffset + dataOffset,
											dataSize ?? data.byteLength - dataOffset,
										)
							writes.push({ buffer, offset, bytes: new Uint8Array(raw) })
						},
						submit: () => undefined,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: () => undefined,
					destroy: () => undefined,
				},
				{
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
						size: descriptor.size,
						usage: descriptor.usage,
						destroy: () => undefined,
						mapAsync: async () => undefined,
						getMappedRange: () => new ArrayBuffer(descriptor.size),
						unmap: () => undefined,
					}),
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
					createComputePipelineAsync: async () => ({}),
					createCommandEncoder: () => ({
						beginComputePass: () => ({
							setPipeline: () => undefined,
							setBindGroup: () => undefined,
							dispatchWorkgroups: () => undefined,
							end: () => undefined,
						}),
						copyBufferToBuffer: () => undefined,
						finish: () => ({}),
					}),
					popErrorScope: async () => null,
				},
			)
			const context = {
				...baseOptions.context,
				architecture: arch,
				limit,
			}
			const weights = {
				...baseOptions.weights,
				blocks: baseOptions.weights.blocks.slice(0, 1),
			}
			const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
				device,
				{ context, weights, ...(cap === undefined ? {} : { cap }) },
			])
			await forward.embed({ tokens: [1, 2, 3, 4], depth: 0, check: stageNothing })
			// Construction must not upload full 65_536-row rotary table; embed(depth:0) does not grow rotary.
			const writesBeforeAttn = writes.filter((entry) => entry.bytes.byteLength === 2048 * rowBytes)
			expect(writesBeforeAttn).toHaveLength(0)

			// First attention pass (past=0, count=4) grows lazily to <= 2048 rows (2048).
			await forward.embed({ tokens: [1, 2, 3, 4], depth: 1, check: stageNothing })
			const firstGrowth = writes.filter((entry) => entry.bytes.byteLength === 2048 * rowBytes)
			expect(firstGrowth).toHaveLength(1)
			const firstSlice = firstGrowth[0]
			expect(new Float32Array((firstSlice?.bytes ?? new Uint8Array(0)).buffer)).toStrictEqual(
				eager.subarray(0, 2048 * arch.rotary),
			)

			// Crossing 2048 rows (2052 tokens) grows to 4096 rows and uploads only rows [2048, 4096).
			await forward.embed({
				tokens: Array.from({ length: 2052 }, (_, i) => i % arch.vocabulary),
				depth: 1,
				check: stageNothing,
			})
			const growths = writes.filter((entry) => entry.bytes.byteLength === 2048 * rowBytes)
			expect(growths).toHaveLength(2)
			const secondSlice = growths[1]
			expect((secondSlice?.offset ?? 0) - (firstSlice?.offset ?? 0)).toBe(2048 * rowBytes)
			expect(new Float32Array((secondSlice?.bytes ?? new Uint8Array(0)).buffer)).toStrictEqual(
				eager.subarray(2048 * arch.rotary, 4096 * arch.rotary),
			)
			await forward.destroy()
		}
	})

	it('dispatches lora.projectFast, addNorm.fast, and multiplyBitset.compact with select.bitset on sparse bitsets, falling back cleanly on zero and dense bitsets', async () => {
		const options = await createBackboneOptions(
			buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'Q8_0'),
			32,
		)
		onTestFinished(() => options.executor.destroy())
		const adapter = new Adapter({
			digest: 'd'.repeat(64),
			family: TINY_HYBRID_ARCHITECTURE.family,
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_output'),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_gate'),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_up'),
			],
		})
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const fastPipelines = new WeakMap<object, string>()
		const fastDispatches: Array<{
			readonly label: string
			readonly groups: readonly [number, number, number]
		}> = []
		const fastDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
					mapAsync: async () => undefined,
					getMappedRange: () => new ArrayBuffer(descriptor.size),
					unmap: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => ({
					label: descriptor.label ?? '',
					getCompilationInfo: async () => ({ messages: [] }),
				}),
				createComputePipelineAsync: async (descriptor: {
					readonly compute: { readonly module: { readonly label?: string } }
				}) => {
					const pipeline = {}
					fastPipelines.set(pipeline, descriptor.compute.module.label ?? '')
					return pipeline
				},
				createCommandEncoder: () => ({
					beginComputePass: () => {
						const state = { label: '' }
						return {
							setPipeline: (pipeline: object) => {
								state.label = fastPipelines.get(pipeline) ?? ''
							},
							setBindGroup: () => undefined,
							dispatchWorkgroups: (x: number, y = 1, z = 1) => {
								fastDispatches.push({ label: state.label, groups: [x, y, z] })
							},
							end: () => undefined,
						}
					},
					copyBufferToBuffer: () => undefined,
					finish: () => ({}),
				}),
				popErrorScope: async () => null,
			},
		)
		const fastForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			fastDevice,
			{
				context: { ...options.context, strict: false },
				weights: options.weights,
				adapter,
			},
		])
		onTestFinished(() => fastForward.destroy())

		const vocab = TINY_HYBRID_ARCHITECTURE.vocabulary
		const words = Math.ceil(vocab / 32)
		const sparseBitset = new Uint32Array(words)
		sparseBitset[0] = 1
		const zeroBitset = new Uint32Array(words)
		const denseBitset = new Uint32Array(words).fill(0xffff_ffff)

		// Warm cached decode path (past >= 1).
		await fastForward.predict({ sequence: [1, 2], past: 0, check: stageNothing })
		fastDispatches.length = 0
		await fastForward.select({
			sequence: [1, 2, 3],
			past: 2,
			limit: 4,
			bitset: sparseBitset,
			check: stageNothing,
		})
		const sparseCompact = fastDispatches.filter((d) => d.label === 'multiplyBitset.Q8_0.compact')
		const sparseSelectBitset = fastDispatches.filter((d) => d.label === 'select.bitset')
		expect(sparseCompact).toHaveLength(1)
		expect(sparseCompact[0]?.groups).toStrictEqual([1, 1, 1])
		expect(sparseSelectBitset).toHaveLength(1)
		expect(fastDispatches.some((d) => d.label === 'lora.projectFast')).toBe(true)
		expect(fastDispatches.some((d) => d.label === 'addNorm.fast')).toBe(true)

		// Zero bitset falls back to multiplyBitset.main + select.bitset.
		fastDispatches.length = 0
		await fastForward.select({
			sequence: [1, 2, 3],
			past: 2,
			limit: 4,
			bitset: zeroBitset,
			check: stageNothing,
		})
		expect(fastDispatches.filter((d) => d.label === 'multiplyBitset.Q8_0.compact')).toHaveLength(0)
		expect(fastDispatches.filter((d) => d.label === 'multiplyBitset.Q8_0.main')).toHaveLength(1)
		expect(fastDispatches.filter((d) => d.label === 'select.bitset')).toHaveLength(1)

		// Dense bitset (>= totalGroups / 2) falls back to multiplyBitset.main + select.bitset.
		fastDispatches.length = 0
		await fastForward.select({
			sequence: [1, 2, 3],
			past: 2,
			limit: 4,
			bitset: denseBitset,
			check: stageNothing,
		})
		expect(fastDispatches.filter((d) => d.label === 'multiplyBitset.Q8_0.compact')).toHaveLength(0)
		expect(fastDispatches.filter((d) => d.label === 'multiplyBitset.Q8_0.main')).toHaveLength(1)
		expect(fastDispatches.filter((d) => d.label === 'select.bitset')).toHaveLength(1)

		// Strict mode must never compile or dispatch projectFast, addNorm.fast, or compact.
		const strictLabels: string[] = []
		const strictDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
					mapAsync: async () => undefined,
					getMappedRange: () => new ArrayBuffer(descriptor.size),
					unmap: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) strictLabels.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				createCommandEncoder: () => ({
					beginComputePass: () => ({
						setPipeline: () => undefined,
						setBindGroup: () => undefined,
						dispatchWorkgroups: () => undefined,
						end: () => undefined,
					}),
					copyBufferToBuffer: () => undefined,
					finish: () => ({}),
				}),
				popErrorScope: async () => null,
			},
		)
		const strictForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			strictDevice,
			{
				context: { ...options.context, strict: true },
				weights: options.weights,
				adapter,
			},
		])
		onTestFinished(() => strictForward.destroy())
		await strictForward.warmup()
		expect(strictLabels).not.toContain('lora.projectFast')
		expect(strictLabels).not.toContain('addNorm.fast')
		expect(strictLabels.some((label) => label.endsWith('.compact'))).toBe(false)
	})

	it('allocates Q8_0 slotted KV buffers and dispatches Q8_0 slot kernels when gated, keeping F32 fallback when strict or unaligned', async () => {
		const limit = 32
		const q8Arch = {
			...TINY_MOE_ARCHITECTURE,
			dimension: 64,
			queries: 2,
			groups: 2,
			head: 32,
			rotary: 32,
			width: 64,
		}
		const q8Opts = await createBackboneOptions(
			buildMoEBase({ architecture: q8Arch, format: 'Q8_0', seed: 13 }),
			limit,
		)
		const tinyOpts = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(async () => {
			await q8Opts.executor.destroy()
			await tinyOpts.executor.destroy()
		})
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const arch = q8Opts.context.architecture
		const attnCount = computeMixers(arch).filter((m) => m === 'attention').length
		const spanWidth = arch.groups * arch.head
		const q8Stride = computeCacheRowBytes(spanWidth, 'Q8_0')
		const f32Stride = computeCacheRowBytes(spanWidth, 'F32')

		// Expected Q8_0 slot buffer size vs F32 slot buffer size for 1 slot.
		const expectedQ8Attn = attnCount * 2 * limit * q8Stride
		const expectedF32Attn = attnCount * 2 * limit * f32Stride
		expect(q8Stride / f32Stride).toBeLessThanOrEqual(0.27)
		expect(expectedQ8Attn).toBeLessThan(expectedF32Attn)

		for (const strict of [false, true]) {
			const compiled: string[] = []
			const createdSizes: number[] = []
			const device = Object.assign(
				{
					limits,
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: () => undefined,
						submit: () => undefined,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: () => undefined,
					destroy: () => undefined,
				},
				{
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
						createdSizes.push(descriptor.size)
						return {
							size: descriptor.size,
							usage: descriptor.usage,
							destroy: () => undefined,
							mapAsync: async () => undefined,
							getMappedRange: () => new ArrayBuffer(descriptor.size),
							unmap: () => undefined,
						}
					},
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: (descriptor: { readonly label?: string }) => {
						if (descriptor.label !== undefined) compiled.push(descriptor.label)
						return { getCompilationInfo: async () => ({ messages: [] }) }
					},
					createComputePipelineAsync: async () => ({}),
					createCommandEncoder: () => ({
						beginComputePass: () => ({
							setPipeline: () => undefined,
							setBindGroup: () => undefined,
							dispatchWorkgroups: () => undefined,
							end: () => undefined,
						}),
						clearBuffer: () => undefined,
						copyBufferToBuffer: () => undefined,
						finish: () => ({}),
					}),
					popErrorScope: async () => null,
				},
			)
			const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
				device,
				{
					context: { ...q8Opts.context, strict },
					weights: q8Opts.weights,
				},
			])
			const page: BatchPage = {
				id: 1,
				format: 'Q8_0',
				block: limit,
				stride: q8Stride,
				buffer: new ArrayBuffer(attnCount * 2 * limit * q8Stride),
			}
			await forward.batch({
				spans: [
					{
						entries: [1, 2],
						past: 0,
						positions: [
							[0, 0, 0],
							[1, 1, 1],
						],
						pages: [page],
						readout: true,
					},
				],
				check: stageNothing,
			})
			await forward.destroy()
			expect(compiled.includes('copy.slotsQ8_0')).toBe(!strict)
			expect(compiled.includes('attend.slotsQ8_0Decode')).toBe(!strict)
			expect(compiled.includes('copy.slots')).toBe(strict)
			expect(compiled.includes('attend.slots')).toBe(strict)
		}

		// Tiny architecture (head = 8, spanWidth = 16) fails head % 32 === 0 and spanWidth % 64 === 0, so falls back to F32.
		const tinyCompiled: string[] = []
		const tinyDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
					mapAsync: async () => undefined,
					getMappedRange: () => new ArrayBuffer(descriptor.size),
					unmap: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: (descriptor: { readonly label?: string }) => {
					if (descriptor.label !== undefined) tinyCompiled.push(descriptor.label)
					return { getCompilationInfo: async () => ({ messages: [] }) }
				},
				createComputePipelineAsync: async () => ({}),
				createCommandEncoder: () => ({
					beginComputePass: () => ({
						setPipeline: () => undefined,
						setBindGroup: () => undefined,
						dispatchWorkgroups: () => undefined,
						end: () => undefined,
					}),
					clearBuffer: () => undefined,
					copyBufferToBuffer: () => undefined,
					finish: () => ({}),
				}),
				popErrorScope: async () => null,
			},
		)
		const tinyForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			tinyDevice,
			{ context: { ...tinyOpts.context, strict: false }, weights: tinyOpts.weights },
		])
		const tinySpan = tinyOpts.context.architecture.groups * tinyOpts.context.architecture.head
		const tinyStride = computeCacheRowBytes(tinySpan, 'Q8_0')
		const tinyAttn = computeMixers(tinyOpts.context.architecture).filter(
			(m) => m === 'attention',
		).length
		await tinyForward.batch({
			spans: [
				{
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [
						{
							id: 1,
							format: 'Q8_0',
							block: limit,
							stride: tinyStride,
							buffer: new ArrayBuffer(tinyAttn * 2 * limit * tinyStride),
						},
					],
					readout: true,
				},
			],
			check: stageNothing,
		})
		await tinyForward.destroy()
		expect(tinyCompiled).not.toContain('copy.slotsQ8_0')
		expect(tinyCompiled).toContain('copy.slots')
	})

	it('respects custom smaller chunk in embed and bounds batchSlotBuffer row metadata to FORWARD_CHUNK', async () => {
		const largeLimit = FORWARD_CHUNK * 4
		const options = await createBackboneOptions(buildTinyBase(), largeLimit)
		await options.executor.destroy()
		const slotBytes = computeCacheRowBytes(
			options.context.architecture.groups * options.context.architecture.head,
			'F32',
		)
		const attnLayers = computeMixers(options.context.architecture).filter(
			(m) => m === 'attention',
		).length
		const minSlotAlloc =
			attnLayers *
				2 *
				largeLimit *
				options.context.architecture.groups *
				options.context.architecture.head *
				4 +
			4 * (4 + 2 * FORWARD_CHUNK + 4) +
			256
		const submits: number[] = []
		const device = Object.assign(
			{
				limits: {
					maxBufferSize: 2 ** 30,
					maxStorageBufferBindingSize: Math.max(2 ** 20, minSlotAlloc),
					maxStorageBuffersPerShaderStage: 8,
					minStorageBufferOffsetAlignment: 256,
					minUniformBufferOffsetAlignment: 256,
					maxComputeWorkgroupsPerDimension: 65_535,
					maxComputeInvocationsPerWorkgroup: 256,
					maxComputeWorkgroupStorageSize: 16_384,
				},
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: () => undefined,
					submit: (batches: readonly unknown[]) => {
						submits.push(batches.length)
					},
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
					mapAsync: async () => undefined,
					getMappedRange: () => new ArrayBuffer(descriptor.size),
					unmap: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
				createComputePipelineAsync: async () => ({}),
				createCommandEncoder: () => ({
					beginComputePass: () => ({
						setPipeline: () => undefined,
						setBindGroup: () => undefined,
						dispatchWorkgroups: () => undefined,
						end: () => undefined,
					}),
					clearBuffer: () => undefined,
					copyBufferToBuffer: () => undefined,
					finish: () => ({}),
				}),
				popErrorScope: async () => null,
			},
		)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			device,
			{ context: { ...options.context, strict: true }, weights: options.weights, chunk: 8 },
		])
		onTestFinished(() => forward.destroy())
		await forward.embed({
			tokens: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
			depth: 1,
			check: stageNothing,
		})
		expect(submits.length).toBeGreaterThanOrEqual(2)

		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: largeLimit,
			stride: slotBytes,
			buffer: new ArrayBuffer(attnLayers * 2 * largeLimit * slotBytes),
		}
		await forward.batch({
			spans: [
				{
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [page],
					readout: true,
				},
			],
			check: stageNothing,
		})
	})

	it('splits Buffer 0 from multi-bank cache buffers under tight binding limits across save, load, shift, verify, restore, and cached decode', async () => {
		// 1. Hybrid model under binding cap strictly smaller than monolithic Buffer 0 and multi-bank caches
		const hybridLimit = 4096
		const hybridOpts = await createBackboneOptions(buildTinyHybridBase(), hybridLimit)
		onTestFinished(() => hybridOpts.executor.destroy())
		const hybridArch = hybridOpts.context.architecture
		const hybridMono = computeMemoryLayout(hybridArch, hybridLimit)
		const hybridState = computePassStateLayout(hybridArch, hybridLimit)
		const hybridDelta = hybridArch.delta
		expect(hybridDelta).toBeDefined()
		const winElems =
			hybridDelta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(hybridDelta)
		const matElems =
			hybridDelta === undefined ? 0 : hybridDelta.values * hybridDelta.head * hybridDelta.head
		const deltaSliceBytes = 4 * (winElems + matElems)
		const attnSliceBytes = 8 * hybridLimit * hybridArch.groups * hybridArch.head
		// Pick a tight buffer cap that admits Buffer 0, every single weight tensor, and every single cache
		// slice, while forcing multiple cache banks AND staying below monolithic Buffer 0.
		const bindingLimit = Math.min(
			134_217_728,
			Math.max(hybridState.length, deltaSliceBytes, attnSliceBytes) + 4096,
		)
		const bufferLimit = Math.max(bindingLimit, deltaSliceBytes + 4096, attnSliceBytes + 4096)
		expect(bindingLimit).toBeLessThan(hybridMono.weights)

		const hybridMock = createMockGraphicsDevice({
			maxBufferSize: bufferLimit,
			maxStorageBufferBindingSize: bindingLimit,
		})
		const hybridPlan = planPasses({
			architecture: hybridArch,
			weights: hybridOpts.weights,
			limit: hybridLimit,
			limits: readDeviceLimits(hybridMock.limits),
			count: 1,
			past: 0,
			depth: hybridArch.layers,
		})
		expect(hybridPlan.caches.buffers.length).toBeGreaterThanOrEqual(2)
		const hybridForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			hybridMock.device,
			{ context: { ...hybridOpts.context, strict: false }, weights: hybridOpts.weights },
		])
		const stateBufRecord = hybridMock.buffers[0]
		expect(stateBufRecord?.size).toBe(hybridState.length)

		// Round-trip save/load across multiple cache banks without writing cache data into Buffer 0
		const kvRows = 4
		const kvElems = kvRows * hybridArch.groups * hybridArch.head
		const attnCount = hybridPlan.caches.blocks.filter((b) => b.mixer === 'attention').length
		const deltaCount = hybridPlan.caches.blocks.filter((b) => b.mixer === 'delta').length
		const savedKeys = Array.from({ length: attnCount }, (_block, b) =>
			Float32Array.from({ length: kvElems }, (_elem, i) => (b + 1) * 100 + i * 0.25),
		)
		const savedValues = Array.from({ length: attnCount }, (_block, b) =>
			Float32Array.from({ length: kvElems }, (_elem, i) => -(b + 1) * 50 - i * 0.5),
		)
		const savedWindows = Array.from({ length: deltaCount }, (_block, b) =>
			Float32Array.from({ length: winElems }, (_elem, i) => (b + 1) * 10 + i * 0.125),
		)
		const savedMatrices = Array.from({ length: deltaCount }, (_block, b) =>
			Float32Array.from({ length: matElems }, (_elem, i) => (b + 1) * 20 + i * 0.0625),
		)
		stateBufRecord?.bytes.fill(0)
		await hybridForward.load({
			state: {
				rows: kvRows,
				keys: savedKeys,
				values: savedValues,
				delta: { past: kvRows, windows: savedWindows, matrices: savedMatrices },
			},
		})
		expect(stateBufRecord?.bytes.every((byte) => byte === 0)).toBe(true)
		const reloaded = await hybridForward.save({ rows: kvRows })
		expect(reloaded.rows).toBe(kvRows)
		expect(reloaded.keys).toStrictEqual(savedKeys)
		expect(reloaded.values).toStrictEqual(savedValues)
		expect(reloaded.delta?.windows).toStrictEqual(savedWindows)
		expect(reloaded.delta?.matrices).toStrictEqual(savedMatrices)

		// Verify snapshots delta caches from split cache bank buffers, and restore writes them back
		const verified = await hybridForward.verify({
			sequence: [1, 2, 3, 4, 5, 6],
			past: kvRows,
			count: 2,
			check: stageNothing,
		})
		const vramMarker = verified.state
		expect(vramMarker).toBeDefined()
		// Overwrite delta slices in cache banks with zeros through load, then restore from VRAM snapshot
		await hybridForward.load({
			state: {
				rows: kvRows,
				keys: savedKeys,
				values: savedValues,
				delta: {
					past: kvRows,
					windows: savedWindows.map((w) => new Float32Array(w.length)),
					matrices: savedMatrices.map((m) => new Float32Array(m.length)),
				},
			},
		})
		// Re-run verify to establish a fresh VRAM marker after load cleared #vramDelta, then mutate cache buffers directly
		const verifiedFresh = await hybridForward.verify({
			sequence: [1, 2, 3, 4, 5, 6],
			past: kvRows,
			count: 2,
			check: stageNothing,
		})
		const freshMarker = verifiedFresh.state
		expect(freshMarker).toBeDefined()
		const cacheBufStart = hybridPlan.caches.blocks[0]?.buffer ?? 0
		const cacheBufEnd = cacheBufStart + hybridPlan.caches.buffers.length
		for (let id = cacheBufStart; id < cacheBufEnd; id += 1) {
			hybridMock.buffers[id]?.bytes.fill(0x7f)
		}
		if (freshMarker === undefined) throw new Error('expected verify VRAM marker')
		await hybridForward.restore({ state: freshMarker, count: 1 })
		const restored = await hybridForward.save({ rows: kvRows })
		// Restored delta windows/matrices must match the zeroed state snapshotted before cache corruption
		expect(restored.delta?.windows).toStrictEqual(
			savedWindows.map((w) => new Float32Array(w.length)),
		)
		expect(restored.delta?.matrices).toStrictEqual(
			savedMatrices.map((m) => new Float32Array(m.length)),
		)

		// Cached decode (past >= 1) hits #ensurePlan with ropeCache.slot + attend.slotDecode
		await hybridForward.select({
			sequence: [1, 2, 3],
			past: 2,
			limit: 1,
			check: stageNothing,
		})
		// Unrolled advance snapshots delta slices from split cache banks and patches ropeCache.slot across steps
		const advanced = await hybridForward.advance({
			sequence: [1, 2, 3],
			past: 2,
			count: 2,
			check: stageNothing,
		})
		expect(advanced.ids).toHaveLength(2)
		expect(advanced.state).toBeDefined()
		if (advanced.state === undefined) throw new Error('expected advance VRAM marker')
		await hybridForward.restore({ state: advanced.state, count: 1 })
		expect(hybridMock.compiled).toContain('ropeCache.slot')
		expect(hybridMock.compiled).toContain('attend.slotDecode')
		expect(hybridMock.compiled).toContain('convolve.slot')
		expect(hybridMock.compiled).toContain('recur.slot')
		for (const entry of hybridMock.bindEntries) {
			expect(entry.size).toBeLessThanOrEqual(bindingLimit)
			expect(entry.offset % 256).toBe(0)
		}
		await hybridForward.destroy()
		for (let id = cacheBufStart; id < cacheBufEnd; id += 1) {
			expect(hybridMock.buffers[id]?.destroyed).toBe(true)
		}

		// 2. Attention-only multi-bank shift copies inside each block's own cache bank buffer (not Buffer 0)
		const attnLimit = 1024
		const attnOpts = await createBackboneOptions(buildTinyBase(), attnLimit)
		onTestFinished(() => attnOpts.executor.destroy())
		const attnArch = attnOpts.context.architecture
		const attnState = computePassStateLayout(attnArch, attnLimit)
		const perBlockKv = 8 * attnLimit * attnArch.groups * attnArch.head
		const attnBufCap = Math.max(
			attnState.length,
			perBlockKv + 4096,
			attnOpts.weights.length - computeMemoryLayout(attnArch, attnLimit).weights + 65_536,
		)
		const attnMock = createMockGraphicsDevice({
			maxBufferSize: attnBufCap,
			maxStorageBufferBindingSize: Math.min(134_217_728, attnBufCap),
		})
		const attnPlan = planPasses({
			architecture: attnArch,
			weights: attnOpts.weights,
			limit: attnLimit,
			limits: readDeviceLimits(attnMock.limits),
			count: 1,
			past: 0,
			depth: attnArch.layers,
		})
		expect(attnPlan.caches.buffers.length).toBeGreaterThanOrEqual(2)
		const attnForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			attnMock.device,
			{ context: { ...attnOpts.context, strict: false }, weights: attnOpts.weights },
		])
		onTestFinished(() => attnForward.destroy())
		const span = attnArch.groups * attnArch.head
		const totalRows = 8
		const keysBefore = Array.from({ length: attnArch.layers }, (_block, layer) =>
			Float32Array.from({ length: totalRows * span }, (_elem, idx) => {
				const row = Math.floor(idx / span)
				const col = idx % span
				return (layer + 1) * 1000 + row * 10 + col
			}),
		)
		const valuesBefore = Array.from({ length: attnArch.layers }, (_block, layer) =>
			Float32Array.from({ length: totalRows * span }, (_elem, idx) => {
				const row = Math.floor(idx / span)
				const col = idx % span
				return -(layer + 1) * 1000 - row * 10 - col
			}),
		)
		await attnForward.load({ state: { rows: totalRows, keys: keysBefore, values: valuesBefore } })
		attnMock.copies.length = 0
		await attnForward.shift({ keep: 2, discard: 3, rows: totalRows })
		// Every shift copy must touch cache bank buffers (>= 1 + weightBuffers), never Buffer 0
		expect(attnMock.copies.length).toBe(attnArch.layers * 4)
		expect(attnMock.copies.every((op) => op.srcId !== 0 && op.dstId !== 0)).toBe(true)
		expect(attnMock.compiled).toContain('rotate.shift')
		const shifted = await attnForward.save({ rows: 5 })
		for (let layer = 0; layer < attnArch.layers; layer += 1) {
			const kBefore = keysBefore[layer]
			const vBefore = valuesBefore[layer]
			const kAfter = shifted.keys[layer]
			const vAfter = shifted.values[layer]
			expect(kAfter?.slice(0, 2 * span)).toStrictEqual(kBefore?.slice(0, 2 * span))
			expect(kAfter?.slice(2 * span, 5 * span)).toStrictEqual(kBefore?.slice(5 * span, 8 * span))
			expect(vAfter?.slice(0, 2 * span)).toStrictEqual(vBefore?.slice(0, 2 * span))
			expect(vAfter?.slice(2 * span, 5 * span)).toStrictEqual(vBefore?.slice(5 * span, 8 * span))
		}

		// Attaching both an adapter and a section patch after multi-bank caches shifts adapter/section
		// buffer indices past `1 + weightBanks + cacheBanks` across `predict` bind groups.
		const preTailBufferCount = attnMock.buffers.length
		const attnAdapter = new Adapter({
			digest: 'a'.repeat(64),
			family: attnArch.family,
			alpha: 4,
			pairs: [buildAdapterPair(attnArch, 0, 'ffn_gate')],
		})
		const attnSection = new Section({
			digest: 'b'.repeat(64),
			family: attnArch.family,
			entries: [buildSectionEntry(attnArch, 'attn_output', 1)],
		})
		await attnForward.adapt({ adapter: attnAdapter })
		await attnForward.section({ patch: attnSection })
		const adapterBufId = preTailBufferCount
		const sectionBufId = preTailBufferCount + 1
		expect(attnMock.buffers.length).toBe(preTailBufferCount + 2)
		attnMock.boundIds.clear()
		attnMock.bindEntries.length = 0
		await attnForward.predict({ sequence: [1, 2, 3, 4, 5, 6, 7], past: 5, check: stageNothing })
		expect(attnMock.boundIds.has(0)).toBe(true)
		expect(attnMock.boundIds.has(1)).toBe(true)
		expect(attnMock.boundIds.has(adapterBufId)).toBe(true)
		expect(attnMock.boundIds.has(sectionBufId)).toBe(true)
		const cacheStartId = attnPlan.caches.blocks[0]?.buffer ?? 0
		expect(attnMock.boundIds.has(cacheStartId)).toBe(true)
		expect(attnMock.boundIds.has(cacheStartId + attnPlan.caches.buffers.length - 1)).toBe(true)
		for (const entry of attnMock.bindEntries) {
			expect(entry.size).toBeLessThanOrEqual(attnMock.limits.maxStorageBufferBindingSize)
			expect(entry.offset % 256).toBe(0)
			expect(entry.offset + entry.size).toBeLessThanOrEqual(entry.bufferSize)
		}
	})

	it('packs multi-window layer-major batch banks under tight binding caps, grows only the tail window, and invalidates cached plans across window sets', async () => {
		const limit = 8192
		const options = await createBackboneOptions(buildTinyHybridBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const delta = arch.delta
		expect(delta).toBeDefined()
		const mixers = computeMixers(arch)
		const attnLayers = mixers.filter((m) => m === 'attention').length
		const deltaLayers = mixers.filter((m) => m === 'delta').length
		const kvSpan = arch.groups * arch.head
		const kvRowBytes = computeCacheRowBytes(kvSpan, 'F32')
		const attnLayerBytes = 2 * limit * kvRowBytes
		const winElems = delta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(delta)
		const matElems = delta === undefined ? 0 : delta.values * delta.head * delta.head
		const deltaLayerBytes = 4 * (winElems + matElems)
		const stateLayout = computePassStateLayout(arch, limit)
		// Force attnWindowSlots = 2 by bounding maxStorageBufferBindingSize strictly below 3 * attnLayerBytes
		// while still admitting Buffer 0, single weight tensors, and >= 2 slots of attention KV.
		const twoAttn = 2 * attnLayerBytes
		const threeAttn = 3 * attnLayerBytes
		expect(stateLayout.length).toBeLessThan(threeAttn)
		const bindingLimit = Math.max(stateLayout.length, twoAttn, deltaLayerBytes) + 256
		expect(Math.floor(bindingLimit / attnLayerBytes)).toBe(2)
		const bufferLimit = Math.max(bindingLimit * 4, 2 * 1024 * 1024)
		const mock = createMockGraphicsDevice({
			maxBufferSize: bufferLimit,
			maxStorageBufferBindingSize: bindingLimit,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: { ...options.context, strict: true }, weights: options.weights },
		])
		// 1. Two spans fill Window 0 (capacity 2, full).
		const pages = Array.from({ length: 4 }, (_, idx): BatchPage => ({
			id: idx + 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(attnLayers * attnLayerBytes),
		}))
		const page1 = pages[0]
		const page2 = pages[1]
		const page3 = pages[2]
		const page4 = pages[3]
		if (page1 === undefined || page2 === undefined || page3 === undefined || page4 === undefined) {
			throw new Error('expected four batch pages')
		}
		const deltas = Array.from({ length: 4 }, () => ({
			past: 0,
			windows: Array.from({ length: deltaLayers }, () => new Float32Array(winElems)),
			matrices: Array.from({ length: deltaLayers }, () => new Float32Array(matElems)),
		}))
		const delta1 = deltas[0]
		const delta2 = deltas[1]
		const delta3 = deltas[2]
		const delta4 = deltas[3]
		if (
			delta1 === undefined ||
			delta2 === undefined ||
			delta3 === undefined ||
			delta4 === undefined
		) {
			throw new Error('expected four delta states')
		}
		const preBatchCount = mock.buffers.length
		const out2 = await forward.batch({
			spans: [
				{
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [page1],
					delta: delta1,
					readout: true,
				},
				{
					entries: [2],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [page2],
					delta: delta2,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(out2.logits).toHaveLength(2)
		// Capture all buffers allocated for Window 0 (plus initial table/staging).
		const win0End = mock.buffers.length
		const win0Ids = new Set(
			Array.from({ length: win0End - preBatchCount }, (_, idx) => preBatchCount + idx),
		)

		// 2. Three concurrent spans open Window 1 with 1 slot; Window 0 buffers stay untouched (0 copies from win0).
		mock.copies.length = 0
		await forward.batch({
			spans: [
				{
					entries: [3],
					past: 1,
					positions: [[1, 1, 1]],
					pages: [page1],
					delta: delta1,
					readout: true,
				},
				{
					entries: [4],
					past: 1,
					positions: [[1, 1, 1]],
					pages: [page2],
					delta: delta2,
					readout: true,
				},
				{
					entries: [5],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [page3],
					delta: delta3,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const win1PartialStart = win0End
		const win1PartialEnd = mock.buffers.length
		const win1PartialIds = new Set(
			Array.from({ length: win1PartialEnd - win1PartialStart }, (_, idx) => win1PartialStart + idx),
		)
		// Window 0 bank buffers were never copied into a replacement bank and never destroyed.
		expect(
			[...win0Ids].every((id) => {
				const buf = mock.buffers[id]
				return (
					buf === undefined ||
					(buf.usage & WGSL_USAGE.storage) === 0 ||
					buf.size < twoAttn ||
					!buf.destroyed
				)
			}),
		).toBe(true)

		// 3. Four concurrent spans grow ONLY partially-filled Window 1 (1 -> 2 slots);
		//    copies read from Window 1's old buffer (1 * attnLayerBytes per attention layer) and retire it,
		//    while Window 0's full bank buffer has zero bank-growth copies and stays alive!
		mock.copies.length = 0
		await forward.batch({
			spans: [
				{
					entries: [6],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [page1],
					delta: delta1,
					readout: true,
				},
				{
					entries: [7],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [page2],
					delta: delta2,
					readout: true,
				},
				{
					entries: [8],
					past: 1,
					positions: [[1, 1, 1]],
					pages: [page3],
					delta: delta3,
					readout: true,
				},
				{
					entries: [9],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [page4],
					delta: delta4,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const win0LargeIds = new Set(
			[...win0Ids].filter((id) => {
				const buf = mock.buffers[id]
				return buf !== undefined && (buf.usage & WGSL_USAGE.storage) !== 0 && buf.size >= twoAttn
			}),
		)
		const win1OldStorageIds = new Set(
			[...win1PartialIds].filter((id) => {
				const buf = mock.buffers[id]
				return (
					buf !== undefined && (buf.usage & WGSL_USAGE.storage) !== 0 && buf.size >= attnLayerBytes
				)
			}),
		)
		const win1GrownStart = win1PartialEnd
		const win1GrownIds = new Set(
			Array.from(
				{ length: mock.buffers.length - win1GrownStart },
				(_, idx) => win1GrownStart + idx,
			).filter((id) => {
				const buf = mock.buffers[id]
				return (
					buf !== undefined && (buf.usage & WGSL_USAGE.storage) !== 0 && buf.size >= attnLayerBytes
				)
			}),
		)
		expect(win0LargeIds.size).toBeGreaterThanOrEqual(1)
		expect(win1OldStorageIds.size).toBeGreaterThanOrEqual(1)
		expect(win1GrownIds.size).toBeGreaterThanOrEqual(1)
		// Window 0 had zero growth copies into new storage buffers and remains undestroyed.
		expect(
			mock.copies.some((copy) => win0LargeIds.has(copy.srcId) && win1GrownIds.has(copy.dstId)),
		).toBe(false)
		for (const id of win0LargeIds) {
			expect(mock.buffers[id]?.destroyed).toBe(false)
		}
		// Window 1's partial buffer copied per-layer existing slots into its grown buffer and was retired!
		const growthCopies = mock.copies.filter(
			(copy) => win1OldStorageIds.has(copy.srcId) && win1GrownIds.has(copy.dstId),
		)
		expect(growthCopies.length).toBeGreaterThanOrEqual(attnLayers)
		for (const id of win1OldStorageIds) {
			expect(mock.buffers[id]?.destroyed).toBe(true)
		}

		// 4. Plan-cache window-set sensitivity: 1 row in Window 0 caches a plan for attnWindows = [0];
		//    a subsequent 1-row batch in Window 1 (equal total row count!) must invalidate that plan
		//    and bind Window 1's buffer at table offset 0 instead of reusing Window 0's cached plan.
		await forward.batch({
			spans: [
				{
					entries: [10],
					past: 3,
					positions: [[3, 3, 3]],
					pages: [page1],
					delta: delta1,
					readout: true,
				},
			],
			check: stageNothing,
		})

		mock.boundIds.clear()
		await forward.batch({
			spans: [
				{
					entries: [11],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [page3],
					delta: delta3,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect([...win1GrownIds].some((id) => mock.boundIds.has(id))).toBe(true)
		expect([...win0LargeIds].some((id) => mock.boundIds.has(id))).toBe(false)

		// Repeating the same Window 1 single-row shape reuses the cached plan with zero additional bind groups.
		mock.boundIds.clear()
		await forward.batch({
			spans: [
				{
					entries: [12],
					past: 3,
					positions: [[3, 3, 3]],
					pages: [page3],
					delta: delta3,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(mock.boundIds.size).toBe(0)

		// Every binding across all multi-window dispatches stays strictly within limits.
		for (const entry of mock.bindEntries) {
			expect(entry.size).toBeLessThanOrEqual(bindingLimit)
			expect(entry.offset % 256).toBe(0)
			expect(entry.offset + entry.size).toBeLessThanOrEqual(entry.bufferSize)
		}

		await forward.destroy()
		for (const id of [...win0LargeIds, ...win1GrownIds]) {
			expect(mock.buffers[id]?.destroyed).toBe(true)
		}
	})

	it('supports single-sequence F16 and Q8_0 cache formats across predict, select, verify, advance, embed, prefixes, save/load, and refuses invalid configs or shift', async () => {
		const limit = 16
		const q8Opts = await createBackboneOptions(buildQ8SlotTestBase('normal'), limit)
		onTestFinished(() => q8Opts.executor.destroy())
		const q8Arch = q8Opts.context.architecture
		const span = q8Arch.groups * q8Arch.head
		const bigLimits = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 134_217_728 }

		// Constructor ARGUMENT refusals
		const strictRefusal = captureError(() =>
			Reflect.construct(GraphicsForward, [
				createMockGraphicsDevice(bigLimits).device,
				{
					context: { ...q8Opts.context, strict: true },
					weights: q8Opts.weights,
					cache: 'F16',
				},
			]),
		)
		const oddHeadRefusal = captureError(() =>
			Reflect.construct(GraphicsForward, [
				createMockGraphicsDevice(bigLimits).device,
				{
					context: {
						...q8Opts.context,
						strict: false,
						architecture: { ...q8Arch, head: 31 },
					},
					weights: q8Opts.weights,
					cache: 'F16',
				},
			]),
		)
		const badQ8Refusal = captureError(() =>
			Reflect.construct(GraphicsForward, [
				createMockGraphicsDevice(bigLimits).device,
				{
					context: {
						...q8Opts.context,
						strict: false,
						architecture: { ...q8Arch, head: 16, groups: 2 },
					},
					weights: q8Opts.weights,
					cache: 'Q8_0',
				},
			]),
		)
		expect(
			[strictRefusal, oddHeadRefusal, badQ8Refusal].map((e) => (isInferError(e) ? e.code : e)),
		).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT'])

		for (const format of ['F16', 'Q8_0'] as const) {
			const mock = createMockGraphicsDevice(bigLimits)
			const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
				mock.device,
				{
					context: { ...q8Opts.context, strict: false },
					weights: q8Opts.weights,
					cache: format,
				},
			])
			const copyLabel = format === 'F16' ? 'copy.slotsF16' : 'copy.slotsQ8_0'
			const attendFastLabel = format === 'F16' ? 'attend.slotsF16Fast' : 'attend.slotsQ8_0Fast'
			const attendDecodeLabel =
				format === 'F16' ? 'attend.slotsF16Decode' : 'attend.slotsQ8_0Decode'

			// Transcode round-trip through save / load without leaking KV bytes into Buffer 0
			const kvRows = 3
			const keysIn = Array.from({ length: q8Arch.layers }, (_, layer) =>
				Float32Array.from(
					{ length: kvRows * span },
					(__, idx) => Math.sin((layer + 1) * 0.7 + idx * 0.13) * 1.5,
				),
			)
			const valuesIn = Array.from({ length: q8Arch.layers }, (_, layer) =>
				Float32Array.from(
					{ length: kvRows * span },
					(__, idx) => Math.cos((layer + 1) * 0.5 + idx * 0.17) * 1.25,
				),
			)
			mock.buffers[0]?.bytes.fill(0)
			await forward.load({ state: { rows: kvRows, keys: keysIn, values: valuesIn } })
			expect(mock.buffers[0]?.bytes.every((byte) => byte === 0)).toBe(true)
			const saved = await forward.save({ rows: kvRows })
			expect(saved.rows).toBe(kvRows)
			const maxTol = format === 'F16' ? 2e-3 : 5e-2
			for (let layer = 0; layer < q8Arch.layers; layer += 1) {
				const kExp = keysIn[layer]
				const vExp = valuesIn[layer]
				const kGot = saved.keys[layer]
				const vGot = saved.values[layer]
				expect(kGot?.length).toBe(kExp?.length)
				expect(vGot?.length).toBe(vExp?.length)
				const kErr = (kGot ?? new Float32Array(0)).reduce(
					(best, val, idx) => Math.max(best, Math.abs(val - (kExp?.[idx] ?? 0))),
					0,
				)
				const vErr = (vGot ?? new Float32Array(0)).reduce(
					(best, val, idx) => Math.max(best, Math.abs(val - (vExp?.[idx] ?? 0))),
					0,
				)
				expect(kErr).toBeLessThan(maxTol)
				expect(vErr).toBeLessThan(maxTol)
			}

			// Single-sequence operations: predict, select, verify, advance (sequential fallback), embed, prefixes
			await forward.predict({ sequence: [1, 2, 3], past: 0, check: stageNothing })
			await forward.select({ sequence: [1, 2, 3, 4], past: 3, limit: 1, check: stageNothing })
			const verified = await forward.verify({
				sequence: [1, 2, 3, 4, 5, 6],
				past: 4,
				count: 2,
				check: stageNothing,
			})
			expect(verified.logits).toHaveLength(2)
			const advanced = await forward.advance({
				sequence: [1, 2, 3, 4],
				past: 3,
				count: 2,
				check: stageNothing,
			})
			expect(advanced.ids).toHaveLength(2)
			await forward.embed({ tokens: [1, 2, 3], depth: q8Arch.layers, check: stageNothing })
			await forward.prefixes({
				tokens: new Uint32Array([1, 2, 3]),
				depth: q8Arch.layers,
				check: stageNothing,
			})

			expect(mock.compiled).toContain(copyLabel)
			expect(
				mock.compiled.includes(attendFastLabel) || mock.compiled.includes(attendDecodeLabel),
			).toBe(true)
			expect(mock.compiled).not.toContain('ropeCache.slot')

			// Adapter + Section bind past the single-sequence table buffer cleanly
			const adapter = new Adapter({
				digest: 'c'.repeat(64),
				family: q8Arch.family,
				alpha: 4,
				pairs: [buildAdapterPair(q8Arch, 0, 'ffn_gate')],
			})
			const section = new Section({
				digest: 'd'.repeat(64),
				family: q8Arch.family,
				entries: [buildSectionEntry(q8Arch, 'attn_output', 0)],
			})
			const preTail = mock.buffers.length
			await forward.adapt({ adapter })
			await forward.section({ patch: section })
			mock.boundIds.clear()
			mock.bindEntries.length = 0
			await forward.predict({ sequence: [1, 2, 3, 4, 5], past: 3, check: stageNothing })
			expect(mock.boundIds.has(preTail)).toBe(true)
			expect(mock.boundIds.has(preTail + 1)).toBe(true)
			for (const entry of mock.bindEntries) {
				expect(entry.offset % 256).toBe(0)
				expect(entry.offset + entry.size).toBeLessThanOrEqual(entry.bufferSize)
			}

			// shift throws UNSUPPORTED for compact single-sequence caches
			await expect(forward.shift({ keep: 1, discard: 1, rows: 3 })).rejects.toMatchObject({
				code: 'UNSUPPORTED',
			})
			await forward.destroy()
		}

		// Hybrid model with cache: 'F16' keeps delta snapshots lossless F32 while transcoding attention KV
		const hybridOpts = await createBackboneOptions(buildTinyHybridBase(), limit)
		onTestFinished(() => hybridOpts.executor.destroy())
		const hybridArch = hybridOpts.context.architecture
		const hybridDelta = hybridArch.delta
		expect(hybridDelta).toBeDefined()
		const hybridMixers = computeMixers(hybridArch)
		const hAttn = hybridMixers.filter((m) => m === 'attention').length
		const hDelta = hybridMixers.filter((m) => m === 'delta').length
		const hSpan = hybridArch.groups * hybridArch.head
		const hWin =
			hybridDelta === undefined ? 0 : (CONVOLUTION_TAPS - 1) * computeChannels(hybridDelta)
		const hMat =
			hybridDelta === undefined ? 0 : hybridDelta.values * hybridDelta.head * hybridDelta.head
		const hybridMock = createMockGraphicsDevice(bigLimits)
		const hybridForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			hybridMock.device,
			{
				context: { ...hybridOpts.context, strict: false },
				weights: hybridOpts.weights,
				cache: 'F16',
			},
		])
		onTestFinished(() => hybridForward.destroy())
		const hRows = 2
		const hKeys = Array.from({ length: hAttn }, () =>
			Float32Array.from({ length: hRows * hSpan }, (_, i) => (i + 1) * 0.25),
		)
		const hValues = Array.from({ length: hAttn }, () =>
			Float32Array.from({ length: hRows * hSpan }, (_, i) => -(i + 1) * 0.125),
		)
		const hWindows = Array.from({ length: hDelta }, (_, b) =>
			Float32Array.from({ length: hWin }, (__, i) => (b + 1) * 1.1234567 + i * 0.000123),
		)
		const hMatrices = Array.from({ length: hDelta }, (_, b) =>
			Float32Array.from({ length: hMat }, (__, i) => -(b + 1) * 2.3456789 - i * 0.000321),
		)
		await hybridForward.load({
			state: {
				rows: hRows,
				keys: hKeys,
				values: hValues,
				delta: { past: hRows, windows: hWindows, matrices: hMatrices },
			},
		})
		const hSaved = await hybridForward.save({ rows: hRows })
		expect(hSaved.keys).toStrictEqual(hKeys)
		expect(hSaved.values).toStrictEqual(hValues)
		expect(hSaved.delta?.windows).toStrictEqual(hWindows)
		expect(hSaved.delta?.matrices).toStrictEqual(hMatrices)
	})

	it('rolls back staged window buffers and preserves warm batch slots when growth throws mid-allocation', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const attnLayerBytes = 2 * limit * kvRowBytes
		const stateLen = computePassStateLayout(arch, limit).length
		const tightCap = Math.max(stateLen, 2 * attnLayerBytes + 256)
		const baseMock = createMockGraphicsDevice({
			maxBufferSize: tightCap,
			maxStorageBufferBindingSize: tightCap,
		})
		const guard = { throwAfter: Number.POSITIVE_INFINITY }
		const guardedDevice = Object.assign({}, baseMock.device, {
			createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
				if (baseMock.buffers.length >= guard.throwAfter) {
					throw new Error('simulated OOM during second batch window allocation')
				}
				return baseMock.device.createBuffer(descriptor)
			},
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			guardedDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * attnLayerBytes),
		}
		await forward.batch({
			spans: [
				{
					entries: [1, 2],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [page],
					readout: true,
				},
			],
			check: stageNothing,
		})
		const warmCount = baseMock.buffers.length
		guard.throwAfter = warmCount + 1
		await expect(
			forward.batch({
				spans: Array.from({ length: Math.floor(tightCap / attnLayerBytes) + 2 }, (_, idx) => ({
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]] as const,
					pages: [{ ...page, id: idx + 10 }],
					readout: false,
				})),
				check: stageNothing,
			}),
		).rejects.toThrow('simulated OOM')
		expect(baseMock.buffers.slice(warmCount).every((entry) => entry.destroyed)).toBe(true)
		guard.throwAfter = Number.POSITIVE_INFINITY
		const retry = await forward.batch({
			spans: [{ entries: [3], past: 2, positions: [[2, 2, 2]], pages: [page], readout: true }],
			check: stageNothing,
		})
		expect(retry.logits).toHaveLength(1)
	})

	it('preserves warm batch slots and rolls back staged window buffers on async out-of-memory error scopes', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const attnLayerBytes = 2 * limit * kvRowBytes
		const stateLen = computePassStateLayout(arch, limit).length
		const tightCap = Math.max(stateLen, 2 * attnLayerBytes + 256)
		const baseMock = createMockGraphicsDevice({
			maxBufferSize: tightCap,
			maxStorageBufferBindingSize: tightCap,
		})
		const scopeQueue: boolean[] = []
		const oomControl = { failNextScope: false }
		const windowUsage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		const windowWrites: number[] = []
		const scopedDevice = Object.assign({}, baseMock.device, {
			queue: Object.assign({}, baseMock.device.queue, {
				writeBuffer: (
					target: {
						readonly id: number
						readonly size: number
						readonly usage: number
						readonly bytes: Uint8Array<ArrayBuffer>
					},
					bufferOffset: number,
					data: ArrayBufferView | ArrayBuffer,
					dataOffset?: number,
					size?: number,
				) => {
					// Batch window banks hold whole layer slices, unlike the state, table, and scratch buffers.
					if (
						target.usage === windowUsage &&
						target.size >= attnLayerBytes &&
						target.size % attnLayerBytes === 0
					) {
						windowWrites.push(data.byteLength)
					}
					baseMock.device.queue.writeBuffer(target, bufferOffset, data, dataOffset, size)
				},
			}),
			pushErrorScope: (filter: GPUErrorFilter) => {
				baseMock.device.pushErrorScope()
				scopeQueue.push(filter === 'out-of-memory' && oomControl.failNextScope)
			},
			popErrorScope: async () => {
				await baseMock.device.popErrorScope()
				const trigger = scopeQueue.pop() ?? false
				return trigger
					? Object.assign(new Error('Out of memory'), { message: 'Out of memory' })
					: null
			},
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			scopedDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * attnLayerBytes),
		}
		await forward.batch({
			spans: [
				{
					entries: [1, 2],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [page],
					writeback: false,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const warmCount = baseMock.buffers.length
		oomControl.failNextScope = true
		const fault = await forward
			.batch({
				spans: Array.from({ length: Math.floor(tightCap / attnLayerBytes) + 2 }, (_, idx) => ({
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]] as const,
					pages: [{ ...page, id: idx + 10 }],
					readout: false,
				})),
				check: stageNothing,
			})
			.catch((error: unknown) => error)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({ code: 'DEVICE' })
		expect(baseMock.buffers.slice(0, warmCount).every((entry) => !entry.destroyed)).toBe(true)
		expect(baseMock.buffers.slice(warmCount).every((entry) => entry.destroyed)).toBe(true)
		oomControl.failNextScope = false
		const failedCount = baseMock.buffers.length
		windowWrites.length = 0
		const retry = await forward.batch({
			spans: [{ entries: [3], past: 2, positions: [[2, 2, 2]], pages: [page], readout: true }],
			check: stageNothing,
		})
		expect(retry.logits).toHaveLength(1)
		expect(retry.logits[0]?.length).toBe(arch.vocabulary)
		// The warm slot served the retry: no new window bank exists and the cached prefix page stayed put.
		expect(
			baseMock.buffers
				.slice(failedCount)
				.filter(
					(entry) =>
						entry.usage === windowUsage &&
						entry.size >= attnLayerBytes &&
						entry.size % attnLayerBytes === 0,
				),
		).toHaveLength(0)
		expect(windowWrites).toHaveLength(0)
		// A cold page at the same past uploads its prefix into a window bank, proving the probe observes uploads.
		await forward.batch({
			spans: [
				{
					entries: [4],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [{ ...page, id: 99 }],
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(windowWrites.length).toBeGreaterThan(0)
	})
	it('rolls back staged step buffers and retries cleanly after an async out-of-memory step growth', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const attnLayerBytes = 2 * limit * kvRowBytes
		const stateLen = computePassStateLayout(arch, limit).length
		const tightCap = Math.max(stateLen, 2 * attnLayerBytes + 256)
		const baseMock = createMockGraphicsDevice({
			maxBufferSize: tightCap,
			maxStorageBufferBindingSize: tightCap,
		})
		const scopeQueue: boolean[] = []
		const oomControl = { failNextScope: false }
		const scopedDevice = Object.assign({}, baseMock.device, {
			pushErrorScope: (filter: GPUErrorFilter) => {
				baseMock.device.pushErrorScope()
				scopeQueue.push(filter === 'out-of-memory' && oomControl.failNextScope)
			},
			popErrorScope: async () => {
				await baseMock.device.popErrorScope()
				const trigger = scopeQueue.pop() ?? false
				return trigger
					? Object.assign(new Error('Out of memory'), { message: 'Out of memory' })
					: null
			},
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			scopedDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * attnLayerBytes),
		}
		// The warm batch reads nothing back, so it sizes the step scratch buffer at its 16 byte floor.
		await forward.batch({
			spans: [
				{
					entries: [1, 2],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [page],
					writeback: false,
					readout: false,
				},
			],
			check: stageNothing,
		})
		const warmCount = baseMock.buffers.length
		const grown = {
			spans: [
				{
					entries: [3],
					past: 2,
					positions: [[2, 2, 2]] as const,
					pages: [page],
					writeback: false,
					readout: true,
				},
			],
			check: stageNothing,
		}
		// One logits row needs `4 * vocabulary` scratch bytes, so only the step buffers must grow.
		oomControl.failNextScope = true
		const fault = await forward.batch(grown).catch((error: unknown) => error)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({ code: 'DEVICE', context: { phase: 'step' } })
		const staged = baseMock.buffers.slice(warmCount)
		expect(staged.length).toBeGreaterThan(0)
		expect(staged.every((entry) => entry.destroyed)).toBe(true)
		expect(baseMock.buffers.slice(0, warmCount).every((entry) => !entry.destroyed)).toBe(true)
		oomControl.failNextScope = false
		const failedCount = baseMock.buffers.length
		const retry = await forward.batch(grown)
		expect(retry.logits).toHaveLength(1)
		expect(retry.logits[0]?.length).toBe(arch.vocabulary)
		const regrown = baseMock.buffers.slice(failedCount)
		expect(regrown.some((entry) => !entry.destroyed && entry.size >= 4 * arch.vocabulary)).toBe(
			true,
		)
		const again = await forward.batch(grown)
		expect(again.logits[0]?.length).toBe(arch.vocabulary)
	})

	it('sizes a format-switch batch window to its active spans instead of the outgoing format dirty slots', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		expect(arch.head % 2).toBe(0)
		const spanWidth = arch.groups * arch.head
		const rowBytes16 = computeCacheRowBytes(spanWidth, 'F16')
		const rowBytes32 = computeCacheRowBytes(spanWidth, 'F32')
		const layerBytes16 = 2 * limit * rowBytes16
		const layerBytes32 = 2 * limit * rowBytes32
		const baseMock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 30,
			maxStorageBufferBindingSize: 134_217_728,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			baseMock.device,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		const dirtySlots = 4
		await forward.batch({
			spans: Array.from({ length: dirtySlots }, (_, idx) => ({
				entries: [1],
				past: 0,
				positions: [[0, 0, 0]] as const,
				pages: [
					{
						id: idx + 1,
						format: 'F16' as const,
						block: limit,
						stride: rowBytes16,
						buffer: new ArrayBuffer(arch.layers * layerBytes16),
					},
				],
				writeback: false,
				readout: false,
			})),
			check: stageNothing,
		})
		const warmCount = baseMock.buffers.length
		await forward.batch({
			spans: [
				{
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [
						{
							id: 50,
							format: 'F32',
							block: limit,
							stride: rowBytes32,
							buffer: new ArrayBuffer(arch.layers * layerBytes32),
						},
					],
					readout: false,
				},
			],
			check: stageNothing,
		})
		// The outgoing format's slots clear on commit, so the new format's window holds exactly one slot.
		const windowUsage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		const windows = baseMock.buffers
			.slice(warmCount)
			.filter(
				(entry) =>
					entry.usage === windowUsage &&
					entry.size >= layerBytes32 &&
					entry.size % layerBytes32 === 0,
			)
		expect(windows.length).toBeGreaterThan(0)
		expect(windows.reduce((sum, entry) => sum + entry.size, 0)).toBe(arch.layers * layerBytes32)
	})

	it('pools resident adapter buffers across adapt A -> B -> A, reuses buffers on rescale, evicts by adapters and budget, retries once on OOM, enforces packed limits, and cleans up on device loss', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const pairA = buildAdapterPair(arch, 0, 'attn_q', 2, 4, 7)
		const pairB = buildAdapterPair(arch, 0, 'attn_q', 2, 4, 13)
		const pairC = buildAdapterPair(arch, 0, 'attn_q', 2, 4, 19)
		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [pairA],
		})
		const adapterB = new Adapter({
			digest: 'b'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [pairB],
		})
		const adapterC = new Adapter({
			digest: 'c'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [pairC],
		})

		const adapterUsage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		// 1. LRU eviction at adapters: 2, rescale reuse, warm A -> B -> A hit, device.lost cleanup.
		const baseMock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const lost = Promise.withResolvers<GPUDeviceLostInfo>()
		const device = Object.assign({}, baseMock.device, { lost: lost.promise })
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			device,
			{ context: { ...options.context, strict: false }, weights: options.weights, adapters: 2 },
		])
		const beforeA = baseMock.buffers.length
		await forward.adapt({ adapter: adapterA, scale: 1 })
		const buffersAfterA = baseMock.buffers.length
		expect(buffersAfterA).toBeGreaterThan(beforeA)
		const adapterBufA = baseMock.buffers
			.slice(beforeA, buffersAfterA)
			.find((entry) => entry.usage === adapterUsage)
		expect(adapterBufA).toBeDefined()
		const adapterSize = adapterBufA?.size ?? 0

		await forward.adapt({ adapter: adapterA, scale: 0.5 })
		expect(baseMock.buffers.length).toBe(buffersAfterA)

		await forward.adapt({ adapter: adapterB, scale: 1 })
		const buffersAfterB = baseMock.buffers.length
		expect(buffersAfterB).toBeGreaterThan(buffersAfterA)
		expect(adapterBufA?.destroyed).toBe(false)
		await forward.adapt({ adapter: adapterA, scale: 1 })
		expect(baseMock.buffers.length).toBe(buffersAfterB)

		const bufB = baseMock.buffers
			.slice(buffersAfterA, buffersAfterB)
			.find((entry) => entry.usage === adapterUsage)
		await forward.adapt({ adapter: adapterC, scale: 1 })
		expect(bufB?.destroyed).toBe(true)

		lost.resolve({ reason: 'destroyed', message: 'lost' })
		await Promise.resolve()
		await Promise.resolve()
		await forward.destroy()
		expect(baseMock.buffers.every((entry) => entry.destroyed)).toBe(true)

		// 2. OOM retry once with adapters: 3 (evicts LRU inactive A before retry; double OOM throws DEVICE).
		const oomMock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const scopeQueue: boolean[] = []
		const oomControl = { failCount: 0 }
		const oomDevice = Object.assign({}, oomMock.device, {
			pushErrorScope: (filter: GPUErrorFilter) => {
				oomMock.device.pushErrorScope()
				const fail = filter === 'out-of-memory' && oomControl.failCount > 0
				if (fail) oomControl.failCount -= 1
				scopeQueue.push(fail)
			},
			popErrorScope: async () => {
				await oomMock.device.popErrorScope()
				const fail = scopeQueue.pop() ?? false
				return fail ? Object.assign(new Error('Out of memory'), { message: 'Out of memory' }) : null
			},
		})
		const oomForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			oomDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights, adapters: 3 },
		])
		onTestFinished(() => oomForward.destroy())
		const oomBeforeA = oomMock.buffers.length
		await oomForward.adapt({ adapter: adapterA, scale: 1 })
		const oomBufA = oomMock.buffers.slice(oomBeforeA).find((entry) => entry.usage === adapterUsage)
		await oomForward.adapt({ adapter: adapterB, scale: 1 })
		oomControl.failCount = 1
		await oomForward.adapt({ adapter: adapterC, scale: 1 })
		expect(oomBufA?.destroyed).toBe(true)

		oomControl.failCount = 2
		await expect(oomForward.adapt({ adapter: adapterA, scale: 1 })).rejects.toMatchObject({
			code: 'DEVICE',
		})

		// 3. Tight budget fits 1 adapter buffer (not 2): uploading B evicts A.
		const budgetMock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const budgetForward: GraphicsForward = Reflect.construct(GraphicsForward, [
			budgetMock.device,
			{
				context: { ...options.context, strict: false },
				weights: options.weights,
				adapters: 4,
				budget: adapterSize,
			},
		])
		onTestFinished(() => budgetForward.destroy())
		const budgetBeforeA = budgetMock.buffers.length
		await budgetForward.adapt({ adapter: adapterA, scale: 1 })
		const budgetBufA = budgetMock.buffers
			.slice(budgetBeforeA)
			.find((entry) => entry.usage === adapterUsage)
		await budgetForward.adapt({ adapter: adapterB, scale: 1 })
		expect(budgetBufA?.destroyed).toBe(true)

		// 4. Defense-in-depth limits check refuses an adapter buffer exceeding device limits.
		const tinyMock = createMockGraphicsDevice({
			maxBufferSize: 16,
			maxStorageBufferBindingSize: 16,
		})
		const tinyErr = captureError(() =>
			Reflect.construct(GraphicsForward, [
				tinyMock.device,
				{
					context: { ...options.context, strict: false },
					weights: options.weights,
					adapter: adapterA,
				},
			]),
		)
		expect(isInferError(tinyErr)).toBe(true)
	})

	it('uploads the first adapter and section after the weights, and a later adapter and section, in waited writes of at most UPLOAD_CHUNK bytes', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const rank = 2 ** 16
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 1)
		// A prime period repeats at no chunk boundary, so a misplaced chunk changes the bytes.
		const [first, next] = [251, 241].map((period, index) => {
			const weights = new Float32Array(rank * pair.columns).map((_, at) => (at % period) + 1)
			return new Adapter({
				digest: `${index + 1}`.repeat(64),
				family: 'llama',
				alpha: 4,
				base: options.digest,
				pairs: [{ ...pair, rank, down: weights, up: weights }],
			})
		})
		const [patch, later] = [1, 2].map(
			(scale) =>
				new Section({
					digest: `${scale + 4}`.repeat(64),
					family: 'llama',
					entries: [buildSectionEntry(TINY_ARCHITECTURE, 'ffn_down', 0, scale)],
				}),
		)
		const adapter = requireValue(first, 'the first adapter')
		const replacement = requireValue(next, 'the later adapter')
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 26,
			maxStorageBufferBindingSize: 2 ** 26,
		})
		const uploads = recordUploads(mock)
		const limits = readDeviceLimits(mock.limits)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			uploads.device,
			{ context: options.context, weights: options.weights, adapter, patch },
		])
		onTestFinished(() => forward.destroy())
		const bytes = buildPassAdapter(adapter, 16, limits)
		expect(bytes.byteLength).toBeGreaterThan(2 * UPLOAD_CHUNK)
		const bound = requireValue(
			mock.buffers.find((entry) => entry.size === bytes.byteLength),
			'the constructor adapter buffer',
		)
		const sections = mock.buffers.at(-1)
		expect(bound.bytes.some((byte) => byte !== 0)).toBe(false)
		expect(sections?.bytes.some((byte) => byte !== 0)).toBe(false)

		// Any command waits for the whole constructor upload.
		await forward.evict({ digests: [] })
		expect(matchesBits(new Float32Array(bound.bytes.buffer), new Float32Array(bytes.buffer))).toBe(
			true,
		)
		expect(sections?.bytes.some((byte) => byte !== 0)).toBe(true)
		const order = uploads.segments.flat().map(([id]) => id)
		expect(order.indexOf(bound.id)).toBeGreaterThan(0)
		expect(order.slice(0, order.indexOf(bound.id))).not.toContain(sections?.id)
		expect(order.at(-1)).toBe(sections?.id)

		await forward.adapt({ adapter: replacement, scale: 1 })
		const packed = buildPassAdapter(replacement, 16, limits)
		const swapped = requireValue(mock.buffers.at(-1), 'the later adapter buffer')
		expect(
			matchesBits(new Float32Array(swapped.bytes.buffer), new Float32Array(packed.buffer)),
		).toBe(true)
		await forward.section({ patch: requireValue(later, 'the later section') })
		expect(mock.buffers.at(-1)?.bytes.some((byte) => byte !== 0)).toBe(true)

		const totals = uploads.segments.map((segment) =>
			segment.reduce((total, [, size]) => total + size, 0),
		)
		expect(Math.max(...totals)).toBe(UPLOAD_CHUNK)
		expect(totals.at(-1)).toBe(0)
		expect(uploads.state.overlaps).toBe(0)
	})

	it('names the refused overlay when the device refuses the first adapter, and stops an upload at destroy', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2 ** 15, 4, 7)],
		})
		const settings = { context: options.context, weights: options.weights, adapter }
		const size = { maxBufferSize: 2 ** 26, maxStorageBufferBindingSize: 2 ** 26 }
		const refusing = createMockGraphicsDevice(size)
		const scopes = { opened: 0, popped: 0 }
		const device = Object.assign({}, refusing.device, {
			pushErrorScope: () => {
				scopes.opened += 1
			},
			// The weights take the first pair of scopes, so the second pair covers the adapter.
			popErrorScope: async () => {
				scopes.popped += 1
				return scopes.popped === 4
					? Object.assign(new Error('Out of memory'), { message: 'Out of memory' })
					: null
			},
		})
		const refused: GraphicsForward = Reflect.construct(GraphicsForward, [device, settings])
		await expect(refused.evict({ digests: [] })).rejects.toMatchObject({
			code: 'DEVICE',
			message: 'The graphics device refused the adapter weights: Out of memory',
		})
		expect(scopes).toStrictEqual({ opened: 4, popped: 4 })
		await refused.destroy()
		expect(refusing.buffers.every((entry) => entry.destroyed)).toBe(true)

		const stopped = createMockGraphicsDevice(size)
		const uploads = recordUploads(stopped)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [uploads.device, settings])
		await forward.destroy()
		expect(uploads.segments.flat()).toHaveLength(uploads.segments[0]?.length ?? 0)
		expect(stopped.buffers.every((entry) => entry.destroyed)).toBe(true)
	})

	it('loads a cache state in waited writes of at most UPLOAD_CHUNK bytes and saves the same rows', async () => {
		const rows = 2 ** 15
		const options = await createBackboneOptions(buildTinyBase(), rows)
		onTestFinished(() => options.executor.destroy())
		const span = TINY_ARCHITECTURE.groups * TINY_ARCHITECTURE.head
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 27,
			maxStorageBufferBindingSize: 2 ** 27,
		})
		const uploads = recordUploads(mock)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			uploads.device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		await forward.evict({ digests: [] })
		const start = uploads.segments.length - 1
		const [keys, values] = [1, -1].map((sign) =>
			[1, 2, 3].map((layer) =>
				Float32Array.from({ length: rows * span }, (_, at) => sign * (at + layer)),
			),
		)
		const state = { rows, keys: keys ?? [], values: values ?? [] }
		await forward.load({ state })
		const totals = uploads.segments
			.slice(start)
			.map((segment) => segment.reduce((total, [, size]) => total + size, 0))
		const total = 2 * TINY_ARCHITECTURE.layers * rows * 4 * span
		expect(total).toBeGreaterThan(UPLOAD_CHUNK)
		expect(totals.reduce((sum, size) => sum + size, 0)).toBe(total)
		expect(totals.every((size) => size <= UPLOAD_CHUNK)).toBe(true)
		expect(totals.at(-1)).toBe(0)
		expect(uploads.state.overlaps).toBe(0)
		const saved = await forward.save({ rows })
		expect(saved.keys).toStrictEqual(state.keys)
		expect(saved.values).toStrictEqual(state.values)
	})

	it('keeps pooled adapter buffers within the default 160 MiB budget as adapters churn, evicting the least recently used', async () => {
		expect(ADAPTER_BUDGET).toBe(160 * 2 ** 20)
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 28,
			maxStorageBufferBindingSize: 2 ** 28,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: options.context, weights: options.weights, adapters: 8 },
		])
		onTestFinished(() => forward.destroy())
		const start = mock.buffers.length
		// One rank takes 128 bytes of weights and 64 of scratch, so each buffer is close to 64 MiB: two
		// fit the budget and three do not, though three would fit 256 MiB.
		const rank = Math.floor((64 * 2 ** 20) / 192)
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 1)
		const weights = {
			down: new Float32Array(rank * pair.columns),
			up: new Float32Array(rank * pair.rows),
		}
		const adapters = ['a', 'b', 'c'].map(
			(name) =>
				new Adapter({
					digest: name.repeat(64),
					family: 'llama',
					alpha: 4,
					base: options.digest,
					pairs: [{ ...pair, rank, ...weights }],
				}),
		)
		const resident: string[] = []
		for (const at of [0, 1, 0, 2, 0, 1, 2]) {
			const adapter = requireValue(adapters[at], 'an adapter')
			const count = mock.buffers.length
			await forward.adapt({ adapter, scale: 1 })
			resident.push(mock.buffers.length === count ? 'held' : 'uploaded')
			const live = mock.buffers
				.slice(start)
				.filter((entry) => entry.usage === usage && !entry.destroyed)
			expect(live.reduce((total, entry) => total + entry.size, 0)).toBeLessThanOrEqual(
				ADAPTER_BUDGET,
			)
			expect(live.length).toBeLessThanOrEqual(2)
		}
		// c drops b and not a, which was used after b; then b drops c, and c drops a.
		expect(resident).toStrictEqual([
			'uploaded',
			'uploaded',
			'held',
			'uploaded',
			'held',
			'uploaded',
			'uploaded',
		])
		// A replaced or removed label evicts by digest, which leaves room without dropping the other.
		await forward.evict({ digests: ['b'.repeat(64)] })
		await forward.adapt({ adapter: requireValue(adapters[0], 'adapter a'), scale: 1 })
		const settled = mock.buffers.length
		await forward.adapt({ adapter: requireValue(adapters[2], 'adapter c'), scale: 1 })
		expect(mock.buffers.length).toBe(settled)
	})

	it('destroys an evicted inactive adapter buffer and every composition holding it, and keeps each sibling warm', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		onTestFinished(() => options.executor.destroy())
		const [a, b, c] = ['a', 'b', 'c'].map(
			(name, index) =>
				new Adapter({
					digest: name.repeat(64),
					family: 'llama',
					alpha: 4,
					base: options.digest,
					pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7 + 6 * index)],
				}),
		)
		const first = requireValue(a, 'adapter a')
		const second = requireValue(b, 'adapter b')
		const third = requireValue(c, 'adapter c')
		const pair = requireValue(buildAdapterSum([first, second]), 'the composition of a and b')
		const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: { ...options.context, strict: false }, weights: options.weights, adapters: 8 },
		])
		onTestFinished(() => forward.destroy())
		const start = mock.buffers.length
		for (const adapter of [first, second, pair, third]) await forward.adapt({ adapter, scale: 1 })
		const uploads = mock.buffers.slice(start).filter((entry) => entry.usage === usage)
		expect(uploads.map((entry) => entry.destroyed)).toStrictEqual([false, false, false, false])

		await forward.evict({ digests: ['f'.repeat(64)] })
		expect(uploads.map((entry) => entry.destroyed)).toStrictEqual([false, false, false, false])
		await forward.evict({ digests: [first.digest] })
		expect(uploads.map((entry) => entry.destroyed)).toStrictEqual([true, false, true, false])

		const warm = mock.buffers.length
		await forward.adapt({ adapter: second, scale: 1 })
		await forward.adapt({ adapter: third, scale: 1 })
		expect(mock.buffers.length).toBe(warm)
		await forward.adapt({ adapter: first, scale: 1 })
		expect(mock.buffers.slice(warm).filter((entry) => entry.usage === usage)).toHaveLength(1)
	})

	it('keeps an evicted active adapter buffer until the next adapter replaces it, rescales it without an upload, and rejects after destroy', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		onTestFinished(() => options.executor.destroy())
		const active = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)],
		})
		const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: { ...options.context, strict: false }, weights: options.weights, adapters: 8 },
		])
		const start = mock.buffers.length
		await forward.adapt({ adapter: active, scale: 1 })
		const bound = requireValue(
			mock.buffers.slice(start).find((entry) => entry.usage === usage),
			'the active adapter buffer',
		)
		const count = mock.buffers.length
		await forward.evict({ digests: [active.digest] })
		await forward.adapt({ adapter: active, scale: 0.5 })
		expect(bound.destroyed).toBe(false)
		expect(mock.buffers.length).toBe(count)
		await forward.adapt({})
		expect(bound.destroyed).toBe(true)

		await forward.adapt({ adapter: active, scale: 1 })
		await forward.evict({ digests: [active.digest] })
		await forward.destroy()
		expect(mock.buffers.every((entry) => entry.destroyed)).toBe(true)
		await expect(forward.evict({ digests: [active.digest] })).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('isolates reused batch slot ids across adapt(A) -> adapt(B) and reuses slot warmly when returning to A', async () => {
		const limit = 32
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const layerBytes = 2 * limit * kvRowBytes
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: { ...options.context, strict: false }, weights: options.weights, adapters: 2 },
		])
		onTestFinished(() => forward.destroy())
		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(arch, 0, 'attn_q', 2, 4, 7)],
		})
		const adapterB = new Adapter({
			digest: 'b'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(arch, 0, 'attn_q', 2, 4, 13)],
		})
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * layerBytes),
		}
		await forward.adapt({ adapter: adapterA, scale: 1 })
		await forward.batch({
			spans: [
				{
					entries: [1, 2],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [page],
					writeback: true,
					readout: false,
				},
			],
			check: stageNothing,
		})
		const copiesAfterA = mock.copies.length
		// Switching to B with the same page.id must NOT hit A's cached VRAM slot (re-uploads KV).
		await forward.adapt({ adapter: adapterB, scale: 1 })
		await forward.batch({
			spans: [
				{
					entries: [3],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [page],
					writeback: true,
					readout: false,
				},
			],
			check: stageNothing,
		})
		const copiesAfterB = mock.copies.length
		expect(copiesAfterB).toBeGreaterThan(copiesAfterA)
		// Returning to A hits A's clean slot without throwing or leaking B's state.
		await forward.adapt({ adapter: adapterA, scale: 1 })
		const resA = await forward.batch({
			spans: [
				{
					entries: [3],
					past: 2,
					positions: [[2, 2, 2]],
					pages: [page],
					writeback: true,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(resA.logits).toHaveLength(1)
	})

	it('streams fused stacked adapter writes in <= UPLOAD_CHUNK pieces while reading each pair once', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const rank = 2 ** 14
		const recorded = createRecordingAdapter({
			digest: '7'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', rank, 4, 3),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', rank, 4, 5),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_v', rank, 4, 7),
			],
		})
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 26,
			maxStorageBufferBindingSize: 2 ** 26,
		})
		const uploads = recordUploads(mock)
		const limits = readDeviceLimits(mock.limits)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			uploads.device,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		await forward.adapt({ adapter: recorded.adapter, scale: 1 })
		expect(recorded.reads.calls.flat().toSorted()).toStrictEqual([
			'attn_k.down',
			'attn_k.up',
			'attn_q.down',
			'attn_q.up',
			'attn_v.down',
			'attn_v.up',
		])
		const totals = uploads.segments.map((segment) =>
			segment.reduce((total, [, size]) => total + size, 0),
		)
		expect(Math.max(...totals)).toBeLessThanOrEqual(UPLOAD_CHUNK)
		expect(uploads.state.overlaps).toBe(0)
		const layout = computePassAdapterLayout(recorded.adapter, 16, limits.alignment)
		const adapterBuf = requireValue(mock.buffers.at(-1), 'the streamed adapter buffer')
		// Deduplicated layout places scratch first, then stacked q/k/v down matrices once, then up matrices once.
		const qPair = requireValue(recorded.adapter.pairs[0], 'q pair')
		const kPair = requireValue(recorded.adapter.pairs[1], 'k pair')
		const vPair = requireValue(recorded.adapter.pairs[2], 'v pair')
		const totalRank = qPair.rank + kPair.rank + vPair.rank
		const stackBase =
			Math.ceil(Math.max(16, 4 * 16 * totalRank) / limits.alignment) * limits.alignment
		const qDown = qPair.down
		const kDown = kPair.down
		const vDown = vPair.down
		expect(
			matchesBits(new Float32Array(adapterBuf.bytes.buffer, stackBase, qDown.length), qDown),
		).toBe(true)
		expect(
			matchesBits(
				new Float32Array(adapterBuf.bytes.buffer, stackBase + qDown.byteLength, kDown.length),
				kDown,
			),
		).toBe(true)
		expect(
			matchesBits(
				new Float32Array(
					adapterBuf.bytes.buffer,
					stackBase + qDown.byteLength + kDown.byteLength,
					vDown.length,
				),
				vDown,
			),
		).toBe(true)
		const qUpOff =
			Math.ceil(
				(stackBase + qDown.byteLength + kDown.byteLength + vDown.byteLength) / limits.alignment,
			) * limits.alignment
		const kUpOff = Math.ceil((qUpOff + qPair.up.byteLength) / limits.alignment) * limits.alignment
		const vUpOff = Math.ceil((kUpOff + kPair.up.byteLength) / limits.alignment) * limits.alignment
		expect(
			matchesBits(new Float32Array(adapterBuf.bytes.buffer, qUpOff, qPair.up.length), qPair.up),
		).toBe(true)
		expect(
			matchesBits(new Float32Array(adapterBuf.bytes.buffer, kUpOff, kPair.up.length), kPair.up),
		).toBe(true)
		expect(
			matchesBits(new Float32Array(adapterBuf.bytes.buffer, vUpOff, vPair.up.length), vPair.up),
		).toBe(true)
		expect(adapterBuf.bytes.byteLength).toBeLessThan(
			layout.length + qDown.byteLength + kDown.byteLength + vDown.byteLength,
		)
	})

	it('saves and loads raw Q8_0 cache bytes without materializing Float32 arrays until read', async () => {
		const options = await createBackboneOptions(buildQ8SlotTestBase('normal'), 16)
		onTestFinished(() => options.executor.destroy())
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			{ context: { ...options.context, strict: false }, weights: options.weights, cache: 'Q8_0' },
		])
		onTestFinished(() => forward.destroy())
		const rows = 4
		const span = options.context.architecture.groups * options.context.architecture.head
		const source: {
			readonly rows: number
			readonly keys: readonly Float32Array[]
			readonly values: readonly Float32Array[]
		} = {
			rows,
			keys: Array.from({ length: options.context.architecture.layers }, (_unused, layer) =>
				Float32Array.from({ length: rows * span }, (_item, at) => ((layer * 7 + at) % 13) * 0.125),
			),
			values: Array.from({ length: options.context.architecture.layers }, (_unused, layer) =>
				Float32Array.from(
					{ length: rows * span },
					(_item, at) => ((layer * 11 + at) % 17) * 0.0625,
				),
			),
		}
		await forward.load({ state: source })
		const saved = await forward.save({ rows })
		expect(Object.keys(saved).toSorted()).toStrictEqual(['keys', 'rows', 'values'])
		const reads = { count: 0 }
		const observed = new Proxy(saved, {
			get(target, prop) {
				if (prop === 'keys' || prop === 'values') reads.count += 1
				return Reflect.get(target, prop, target)
			},
		})
		await forward.load({ state: observed })
		expect(reads.count).toBe(0)
		expect(isCacheState(observed)).toBe(true)
		expect(reads.count).toBeGreaterThan(0)
		const keysFirst = observed.keys
		const valuesFirst = observed.values
		expect(observed.keys).toBe(keysFirst)
		expect(observed.values).toBe(valuesFirst)

		const badCarrier = Object.defineProperty(
			{
				rows: rows - 1,
				keys: saved.keys,
				values: saved.values,
			},
			Symbol.for('@orkestrel/infer:packedCache'),
			{
				value: {
					layout: 'pages',
					format: 'Q8_0',
					rows: rows + 1,
					layers: options.context.architecture.layers,
					span,
					stride: Math.ceil(span / 32) * 34,
					pages: [new Uint8Array(1), new Uint8Array(1)],
				},
				enumerable: false,
			},
		)
		const badReads = { count: 0 }
		const badObserved = new Proxy(badCarrier, {
			get(target, prop) {
				if (prop === 'keys' || prop === 'values') badReads.count += 1
				return Reflect.get(target, prop, target)
			},
		})
		await expect(forward.load({ state: badObserved })).resolves.toBeUndefined()
		expect(badReads.count).toBeGreaterThan(0)
	})

	it('deduplicates stacked ffn_gate/ffn_up down matrices in #planFusedAdapter with contiguous stacked offsets', async () => {
		const options = await createBackboneOptions(
			buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'Q8_0'),
			64,
		)
		onTestFinished(() => options.executor.destroy())
		const gatePair = buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate')
		const upPair = buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_up')
		const adapter = new Adapter({
			digest: 'd'.repeat(64),
			family: TINY_HYBRID_ARCHITECTURE.family,
			alpha: 8,
			pairs: [gatePair, upPair],
		})
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const adapterBufs = new Set<object>()
		const writtenByBuf = new Map<object, number>()
		const writesByBuf = new Map<
			object,
			Array<{ readonly offset: number; readonly bytes: number }>
		>()
		const createdSizes: number[] = []
		const mockDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: (buf: object, offset: number, data: ArrayBufferView) => {
						writtenByBuf.set(buf, (writtenByBuf.get(buf) ?? 0) + data.byteLength)
						const list = writesByBuf.get(buf) ?? []
						list.push({ offset, bytes: data.byteLength })
						writesByBuf.set(buf, list)
					},
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
					const buf = {
						size: descriptor.size,
						usage: descriptor.usage,
						destroy: stageNothing,
					}
					createdSizes.push(descriptor.size)
					adapterBufs.add(buf)
					return buf
				},
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mockDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		const beforeSet = new Set(adapterBufs)
		await forward.adapt({ adapter })
		const freshBufs = Array.from(adapterBufs).filter((b) => !beforeSet.has(b))
		const baseWriteBytes = adapter.pairs.reduce(
			(sum, pair) => sum + 4 * pair.rank * (pair.columns + pair.rows),
			0,
		)
		const totalWritten = freshBufs.reduce((sum, b) => sum + (writtenByBuf.get(b) ?? 0), 0)
		expect(totalWritten).toBe(baseWriteBytes)
		expect(freshBufs).toHaveLength(1)
		const adapterBuf = requireValue(freshBufs[0], 'the deduplicated adapter buffer')
		const writes = requireValue(writesByBuf.get(adapterBuf), 'the adapter buffer writes')
		const active = Math.min(options.context.limit, FORWARD_CHUNK)
		const scratchBytes = alignOffset(Math.max(16, 4 * active * (gatePair.rank + upPair.rank)), 256)
		const gateDown = writes[0]
		const gateUp = writes[1]
		const upDown = writes[2]
		const upUp = writes[3]
		expect(gateDown?.offset).toBe(scratchBytes)
		expect(upDown?.offset).toBe(scratchBytes + gatePair.down.byteLength)
		expect(gateUp?.offset).toBe(
			alignOffset(scratchBytes + gatePair.down.byteLength + upPair.down.byteLength, 256),
		)
		expect(upUp?.offset).toBe(alignOffset((gateUp?.offset ?? 0) + gatePair.up.byteLength, 256))
		expect(createdSizes.length).toBeGreaterThan(0)
		await forward.destroy()
	})

	it('falls back to baseLayout without relocating pairs when an adapter carries MoE experts > 1', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		onTestFinished(() => options.executor.destroy())
		const moe = requireValue(TINY_MOE_ARCHITECTURE.moe, 'TINY_MOE_ARCHITECTURE.moe')
		const rank = 2
		const moePair = {
			name: 'blk.0.ffn_gate_exps.weight',
			layer: 0,
			group: 'moe' as const,
			slot: 'gate' as const,
			target: 'ffn_gate_exps' as const,
			columns: TINY_MOE_ARCHITECTURE.dimension,
			rows: TINY_MOE_ARCHITECTURE.width,
			rank,
			alpha: 4,
			experts: moe.experts,
			down: new Float32Array(moe.experts * rank * TINY_MOE_ARCHITECTURE.dimension),
			up: new Float32Array(moe.experts * TINY_MOE_ARCHITECTURE.width * rank),
		}
		const adapter = new Adapter({
			digest: 'e'.repeat(64),
			family: TINY_MOE_ARCHITECTURE.family,
			alpha: 4,
			pairs: [moePair],
		})
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const adapterBufs = new Set<object>()
		const writesByBuf = new Map<
			object,
			Array<{ readonly offset: number; readonly bytes: number }>
		>()
		const mockDevice = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: (buf: object, offset: number, data: ArrayBufferView) => {
						const list = writesByBuf.get(buf) ?? []
						list.push({ offset, bytes: data.byteLength })
						writesByBuf.set(buf, list)
					},
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
					const buf = { size: descriptor.size, usage: descriptor.usage, destroy: stageNothing }
					adapterBufs.add(buf)
					return buf
				},
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
				createComputePipelineAsync: async () => ({}),
				popErrorScope: async () => null,
			},
		)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			mockDevice,
			{ context: { ...options.context, strict: false }, weights: options.weights },
		])
		const beforeSet = new Set(adapterBufs)
		await forward.adapt({ adapter })
		const freshBufs = Array.from(adapterBufs).filter((b) => !beforeSet.has(b))
		expect(freshBufs).toHaveLength(1)
		const adapterBuf = requireValue(freshBufs[0], 'the MoE fallback adapter buffer')
		const baseLayout = computePassAdapterLayout(adapter, options.context.limit, 256)
		const pairOffsets = requireValue(baseLayout.pairs[0], 'base MoE pair offsets')
		const writes = requireValue(writesByBuf.get(adapterBuf), 'MoE adapter buffer writes')
		expect(Reflect.get(adapterBuf, 'size')).toBe(Math.max(16, baseLayout.length))
		expect(writes.map((entry) => entry.offset)).toStrictEqual([pairOffsets.down, pairOffsets.up])
		await forward.destroy()
	})

	it('validates subgroup_invocation_id contiguity across valid sizes and downgrades on invalid layouts', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		onTestFinished(() => options.executor.destroy())
		const limits = {
			maxBufferSize: 2 ** 32,
			maxStorageBufferBindingSize: 2 ** 32,
			maxStorageBuffersPerShaderStage: 10,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 32_768,
		}
		const spans: ReadonlyArray<readonly [name: string, span: number, expectSubgroups: boolean]> = [
			['contiguous 8', 8, true],
			['contiguous 16', 16, true],
			['contiguous 32', 32, true],
			['contiguous 64', 64, true],
			['non-power-of-two 12', 12, false],
			['zero span', 0, false],
		]
		const scrambled = Uint32Array.from({ length: 192 }, (_v, idx) => {
			const slot = idx % 3
			const lane = Math.floor(idx / 3) % 32
			return slot === 0 ? lane : slot === 1 ? 32 : lane ^ 1
		})
		scrambled[0] = 1
		scrambled[3] = 0
		const badXor = Uint32Array.from({ length: 192 }, (_v, idx) => {
			const slot = idx % 3
			const lane = Math.floor(idx / 3) % 32
			return slot === 0 ? lane : slot === 1 ? 32 : lane ^ 1
		})
		badXor[2] = 7
		const cases: ReadonlyArray<
			readonly [name: string, words: Uint32Array, expectSubgroups: boolean]
		> = [
			...spans.map(([name, span, expectSubgroups]): readonly [string, Uint32Array, boolean] => [
				name,
				Uint32Array.from({ length: 192 }, (_v, idx) => {
					const slot = idx % 3
					const lane = span > 0 ? Math.floor(idx / 3) % span : 0
					return slot === 0 ? lane : slot === 1 ? span : lane ^ 1
				}),
				expectSubgroups,
			]),
			['scrambled lane', scrambled, false],
			['bad xor partner', badXor, false],
		]
		for (const [, words, expectSubgroups] of cases) {
			const counts = { created: 0, destroyed: 0 }
			const mockDevice = Object.assign(
				{
					limits,
					features: new Set<string>(['subgroups']),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: stageNothing,
						submit: stageNothing,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: stageNothing,
					destroy: stageNothing,
				},
				{
					popErrorScope: async () => null,
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
						counts.created += 1
						return {
							size: descriptor.size,
							usage: descriptor.usage,
							mapAsync: async () => undefined,
							getMappedRange: () => words.buffer.slice(0),
							unmap: stageNothing,
							destroy: () => {
								counts.destroyed += 1
							},
						}
					},
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
					createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
					createCommandEncoder: () => ({
						beginComputePass: () => ({
							setPipeline: stageNothing,
							setBindGroup: stageNothing,
							dispatchWorkgroups: stageNothing,
							end: stageNothing,
						}),
						copyBufferToBuffer: stageNothing,
						finish: () => ({}),
					}),
				},
			)
			const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
				mockDevice,
				{ context: { ...options.context, strict: false }, weights: options.weights },
			])
			await expect(forward.warmup()).resolves.toBeUndefined()
			expect(forward.features.subgroups).toBe(expectSubgroups)
			await forward.destroy()
			expect(counts.destroyed).toBe(counts.created)
		}
	})

	it('streams BF16-packed adapter matrices through ping-pong UPLOAD_CHUNK slabs without aliasing', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const dim = options.context.architecture.dimension
		const rank = Math.ceil((UPLOAD_CHUNK * 0.75) / (4 * dim))
		const down = new Float32Array(rank * dim)
		const up = new Float32Array(dim * rank)
		for (let i = 0; i < down.length; i += 1) {
			const word = (0x3f80 + (i % 127)) << 16
			down[i] = new Float32Array(new Uint32Array([word]).buffer)[0] ?? 0
		}
		for (let i = 0; i < up.length; i += 1) {
			const word = (0x4000 + (i % 97)) << 16
			up[i] = new Float32Array(new Uint32Array([word]).buffer)[0] ?? 0
		}
		const secondDown = new Float32Array(down.length)
		for (let i = 0; i < secondDown.length; i += 1) {
			const word = (0x4080 + (i % 53)) << 16
			secondDown[i] = new Float32Array(new Uint32Array([word]).buffer)[0] ?? 0
		}
		const upK = up.subarray(0, 8 * rank)
		const adapter = new Adapter({
			digest: 'b'.repeat(64),
			family: options.context.architecture.family,
			alpha: 1,
			pairs: [
				{
					name: 'blk.0.attn_q.weight',
					layer: 0,
					group: 'attention',
					slot: 'query',
					target: 'attn_q',
					columns: dim,
					rows: dim,
					rank,
					alpha: 1,
					down,
					up,
				},
				{
					name: 'blk.0.attn_k.weight',
					layer: 0,
					group: 'attention',
					slot: 'key',
					target: 'attn_k',
					columns: dim,
					rows: 8,
					rank,
					alpha: 1,
					down: secondDown,
					up: upK,
				},
			],
		})
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 27,
			maxStorageBufferBindingSize: 2 ** 27,
		})
		const uploads = recordUploads(mock)
		const limits = readDeviceLimits(mock.limits)
		const forward: GraphicsForward = Reflect.construct(GraphicsForward, [
			uploads.device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => forward.destroy())
		await forward.adapt({ adapter, scale: 1 })
		const expected = buildPassAdapter(adapter, options.context.limit, limits)
		expect(expected.byteLength).toBeGreaterThan(2 * UPLOAD_CHUNK)
		const uploaded = requireValue(
			mock.buffers.find((entry) => entry.size === expected.byteLength),
			'the ping-pong adapter buffer',
		)
		expect(
			matchesBits(new Float32Array(uploaded.bytes.buffer), new Float32Array(expected.buffer)),
		).toBe(true)
	})
})
