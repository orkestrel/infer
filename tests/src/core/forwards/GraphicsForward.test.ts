import { captureError, createRecorder } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import { GraphicsForward, isInferError } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	stageNothing,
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
})
