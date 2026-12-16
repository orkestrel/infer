import { captureError, createRecorder } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import type { BatchPage } from '@src/core'
import {
	Adapter,
	computeCacheRowBytes,
	computeMixers,
	computePassAdapterLayout,
	computeRotaryImage,
	FORWARD_CHUNK,
	GraphicsForward,
	isInferError,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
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
		expect(hybridCompiled).toContain('convolve.main')
		expect(hybridCompiled).toContain('recur.main')
		expect(hybridCompiled).toContain('deltaPrep.main')
		expect(hybridCompiled).toContain('deltaGateNorm.main')
		expect(hybridCompiled).toContain('convolve.slots')
		expect(hybridCompiled).not.toContain('recur.slots')
		expect(hybridCompiled).toContain('attend.decode')
		expect(hybridCompiled).toContain('attend.fast')
		expect(hybridCompiled).toContain('ropeCache.main')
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
		expect(attnCompiled).toContain('attend.decode')
		expect(attnCompiled).toContain('attend.fast')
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
		expect(deltaOnlyCompiled).toContain('convolve.main')
		expect(deltaOnlyCompiled).toContain('recur.main')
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
})
