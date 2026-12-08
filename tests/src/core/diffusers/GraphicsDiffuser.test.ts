import {
	CLIPTokenizer,
	GraphicsDiffuser,
	loadDiffuserSource,
	packDiffuserWeights,
	readDiffuserComponent,
	readDiffuserSafetensors,
	yieldTurn,
} from '@src/core'
import { captureError, createRecorder, requireValue, waitForCondition } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import { describe, expect, it } from 'vitest'
import { buildDiffuserFixture } from '../../../setup.js'

describe('GraphicsDiffuser', () => {
	it('reads the context memory during construction to upload weight banks and holds no reference to it through destroy', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 17)
		const [loadedContext, weights, digest, tokOptions] = await loadDiffuserSource(
			fixture.source,
			32,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const reads = createRecorder()
		const writes = createRecorder<[unknown, number, Uint8Array]>()
		const bufferEnds = createRecorder()
		const deviceEnds = createRecorder()
		const context = {
			strict: loadedContext.strict,
			architecture: loadedContext.architecture,
			limit: loadedContext.limit,
		}
		Object.defineProperty(context, 'memory', {
			enumerable: true,
			get: () => {
				reads.handler()
				return loadedContext.memory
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
		const diffuser: GraphicsDiffuser = Reflect.construct(GraphicsDiffuser, [
			device,
			{ context, weights, tokenizer, digest, owned: true },
		])
		expect(reads.count).toBeGreaterThanOrEqual(1)
		const readsAfterConstruct = reads.count
		expect(writes.count).toBeGreaterThanOrEqual(1)
		expect(writes.calls[0]?.[2]?.some((byte) => byte !== 0)).toBe(true)
		await diffuser.destroy()
		expect(reads.count).toBe(readsAfterConstruct)
		expect(bufferEnds.count).toBeGreaterThan(0)
		expect(deviceEnds.count).toBe(1)
	})

	it('destroys partially allocated buffers and session on 4th createBuffer failure and destroys the device only when owned is true', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 19)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(
			fixture.source,
			32,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const borrowedCreates = createRecorder()
		const borrowedBufferEnds = createRecorder()
		const borrowedDeviceEnds = createRecorder()
		const borrowedWrites = createRecorder()
		const borrowedDevice = {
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
			queue: { writeBuffer: borrowedWrites.handler },
			destroy: borrowedDeviceEnds.handler,
		}
		Object.assign(borrowedDevice, {
			createBindGroupLayout: () => ({}),
			createBuffer: () => {
				borrowedCreates.handler()
				if (borrowedCreates.count === 4) {
					throw new Error('simulated fourth buffer allocation failure')
				}
				return {
					size: 2 ** 32,
					usage:
						WGSL_USAGE.uniform | WGSL_USAGE.destination | WGSL_USAGE.storage | WGSL_USAGE.source,
					destroy: borrowedBufferEnds.handler,
				}
			},
		})
		expect(
			captureError(() =>
				Reflect.construct(GraphicsDiffuser, [
					borrowedDevice,
					{ context, weights, tokenizer, digest, owned: false },
				]),
			),
		).toBeInstanceOf(Error)
		expect(borrowedCreates.count).toBe(4)
		expect(borrowedBufferEnds.count).toBe(3)
		expect(borrowedDeviceEnds.count).toBe(0)

		const ownedCreates = createRecorder()
		const ownedBufferEnds = createRecorder()
		const ownedDeviceEnds = createRecorder()
		const ownedWrites = createRecorder()
		const ownedDevice = {
			limits: borrowedDevice.limits,
			features: new Set<string>(),
			lost: new Promise<never>(() => undefined),
			queue: { writeBuffer: ownedWrites.handler },
			destroy: ownedDeviceEnds.handler,
		}
		Object.assign(ownedDevice, {
			createBindGroupLayout: () => ({}),
			createBuffer: () => {
				ownedCreates.handler()
				if (ownedCreates.count === 4) {
					throw new Error('simulated fourth buffer allocation failure')
				}
				return {
					size: 2 ** 32,
					usage:
						WGSL_USAGE.uniform | WGSL_USAGE.destination | WGSL_USAGE.storage | WGSL_USAGE.source,
					destroy: ownedBufferEnds.handler,
				}
			},
		})
		expect(
			captureError(() =>
				Reflect.construct(GraphicsDiffuser, [
					ownedDevice,
					{ context, weights, tokenizer, digest, owned: true },
				]),
			),
		).toBeInstanceOf(Error)
		expect(ownedCreates.count).toBe(4)
		expect(ownedBufferEnds.count).toBe(3)
		expect(ownedDeviceEnds.count).toBe(1)
	})

	it('waits for in-flight warmup pipeline compilation in destroy before tearing down buffers or device and rejects warmup with DESTROYED', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 21)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(
			fixture.source,
			32,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const pipelineStarts = createRecorder()
		const bufferEnds = createRecorder()
		const deviceEnds = createRecorder()
		const writes = createRecorder()
		const scopes = createRecorder()
		const gate = Promise.withResolvers<void>()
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
			pushErrorScope: scopes.handler,
			queue: { writeBuffer: writes.handler },
			destroy: deviceEnds.handler,
		}
		Object.assign(device, {
			popErrorScope: async () => null,
			createBuffer: () => ({
				size: 2 ** 32,
				usage: WGSL_USAGE.uniform | WGSL_USAGE.destination | WGSL_USAGE.storage | WGSL_USAGE.source,
				destroy: bufferEnds.handler,
			}),
			createBindGroupLayout: () => ({}),
			createBindGroup: () => ({}),
			createPipelineLayout: () => ({}),
			createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
			createComputePipelineAsync: async () => {
				pipelineStarts.handler()
				await gate.promise
				return {}
			},
		})
		const diffuser: GraphicsDiffuser = Reflect.construct(GraphicsDiffuser, [
			device,
			{ context, weights, tokenizer, digest, owned: true },
		])
		const warming = diffuser.warmup()
		await waitForCondition(
			'warmup starts compiling compute pipelines',
			() => pipelineStarts.count > 0,
		)
		const destroying = diffuser.destroy()
		await yieldTurn()
		expect(deviceEnds.count).toBe(0)
		expect(bufferEnds.count).toBe(0)
		gate.resolve()
		await expect(warming).rejects.toMatchObject({ name: 'InferError', code: 'DESTROYED' })
		await destroying
		expect(bufferEnds.count).toBeGreaterThan(0)
		expect(deviceEnds.count).toBe(1)
	})

	it('sizes scratch activation buffers from actual SpatialTransformer inner and wide GEGLU proj rows', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F32', 59)
		const stage0 = requireValue(fixture.architecture.unet.stages[0], 'sd1 stage 0')
		const inner = 4
		const ffWidth = 320
		const ffProjRows = ffWidth * 2
		const arch = {
			...fixture.architecture,
			unet: {
				...fixture.architecture.unet,
				stages: [
					{ ...stage0, heads: 1, head: inner },
					...fixture.architecture.unet.stages.slice(1),
				],
			},
		}
		const [rawClip] = await readDiffuserComponent(fixture.source.clip)
		const [rawUnet] = readDiffuserSafetensors(fixture.unetBytes)
		const [rawVae] = readDiffuserSafetensors(fixture.vaeBytes)
		const prefixes = [
			'down_blocks.0.attentions.0.',
			'up_blocks.1.attentions.0.',
			'up_blocks.1.attentions.1.',
		]
		const customUnet = rawUnet.map((tensor) => {
			const matched = prefixes.find((prefix) => tensor.name.startsWith(prefix))
			if (matched === undefined) return tensor
			const suffix = tensor.name.slice(matched.length)
			if (suffix === 'norm.weight' || suffix === 'norm.bias' || suffix === 'proj_out.bias') {
				return tensor
			}
			const dims =
				suffix === 'proj_in.weight'
					? tensor.dimensions.length === 4
						? [1, 1, stage0.channels, inner]
						: [stage0.channels, inner]
					: suffix === 'proj_out.weight'
						? tensor.dimensions.length === 4
							? [1, 1, inner, stage0.channels]
							: [inner, stage0.channels]
						: suffix === 'transformer_blocks.0.attn2.to_k.weight' ||
							  suffix === 'transformer_blocks.0.attn2.to_v.weight'
							? [arch.unet.context, inner]
							: suffix === 'transformer_blocks.0.ff.net.0.proj.weight'
								? [inner, ffProjRows]
								: suffix === 'transformer_blocks.0.ff.net.0.proj.bias'
									? [ffProjRows]
									: suffix === 'transformer_blocks.0.ff.net.2.weight'
										? [ffWidth, inner]
										: suffix.endsWith('.weight') && tensor.dimensions.length === 2
											? [inner, inner]
											: [inner]
			const count = dims.reduce((acc, dim) => acc * dim, 1)
			const values = Float32Array.from(
				{ length: count },
				(_unused, index) => ((index % 7) - 3) * 0.05,
			)
			return {
				name: tensor.name,
				dimensions: dims,
				format: 'F32' as const,
				bytes: new Uint8Array(values.buffer),
			}
		})
		const [context, weights] = packDiffuserWeights(arch, rawClip, customUnet, rawVae, 32, true)
		const [, , digest, tokOptions] = await loadDiffuserSource(fixture.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sd1 tokenizer options'))
		const createdSizes: number[] = []
		const writes = createRecorder()
		const bufferEnds = createRecorder()
		const deviceEnds = createRecorder()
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
		Object.assign(device, {
			createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
				createdSizes.push(descriptor.size)
				return {
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: bufferEnds.handler,
				}
			},
			createBindGroupLayout: () => ({}),
		})
		const diffuser: GraphicsDiffuser = Reflect.construct(GraphicsDiffuser, [
			device,
			{ context, weights, tokenizer, digest },
		])
		const plane = 16
		const requiredActBytes = (plane * stage0.channels + plane * ffProjRows) * 4
		const largeActBuffers = createdSizes.filter((size) => size >= requiredActBytes)
		expect(largeActBuffers.length).toBeGreaterThanOrEqual(4)
		await diffuser.destroy()
		expect(bufferEnds.count).toBeGreaterThan(0)
	})
})
