import { captureError, createRecorder } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import { GraphicsForward, isInferError } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	createBackboneOptions,
	stageNothing,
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
})
