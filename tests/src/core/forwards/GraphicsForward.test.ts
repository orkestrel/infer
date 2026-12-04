import {
	createGraphicsForward,
	FORWARD_CHUNK,
	FORWARD_TAPER,
	PASS_USAGE,
	readDeviceLimits,
	readShaderFeatures,
	resolveRequiredFeatures,
	resolveRequiredLimits,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildTinyBase, createBackboneOptions, PASS_LIMITS } from '../../../setup.js'

describe('GraphicsForward', () => {
	it('rejects with HOST when neither options.device nor navigator.gpu exists in Node', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		await expect(
			createGraphicsForward({ context: options.context, weights: options.weights }),
		).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	})

	it('rejects with ABORT before inspecting WebGPU availability when signal is already aborted', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const stop = new AbortController()
		stop.abort()
		await expect(
			createGraphicsForward({ context: options.context, weights: options.weights }, stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('exposes DOM-free WebGPU limit, feature, and buffer usage helpers from core', () => {
		expect(FORWARD_CHUNK).toBe(320)
		expect(FORWARD_TAPER).toBe(1280)
		expect(PASS_USAGE.storage).toBe(0x0080)
		const limits = readDeviceLimits({
			maxBufferSize: PASS_LIMITS.buffer,
			maxStorageBufferBindingSize: PASS_LIMITS.binding,
			maxStorageBuffersPerShaderStage: PASS_LIMITS.bindings,
			minStorageBufferOffsetAlignment: PASS_LIMITS.alignment,
			maxComputeWorkgroupsPerDimension: PASS_LIMITS.groups,
			maxComputeInvocationsPerWorkgroup: PASS_LIMITS.invocations,
			maxComputeWorkgroupStorageSize: PASS_LIMITS.storage,
		})
		expect(limits).toStrictEqual(PASS_LIMITS)
		expect(resolveRequiredLimits(limits, { binding: 4096 }).maxStorageBufferBindingSize).toBe(4096)
		const featureSet = new Set(['subgroups', 'shader-f16'])
		expect(resolveRequiredFeatures({ features: featureSet })).toStrictEqual([
			'subgroups',
			'shader-f16',
		])
		expect(readShaderFeatures({ features: featureSet }, true)).toStrictEqual({
			subgroups: true,
			f16: false,
		})
		expect(readShaderFeatures({ features: featureSet }, false)).toStrictEqual({
			subgroups: true,
			f16: true,
		})
	})
})
