import type { BatchPage, DeltaState, PassDispatch } from '@src/core'
import { createRecorder, requireValue, waitForCondition } from '@orkestrel/test'
import {
	buildPassUniforms,
	computeDeltaStamp,
	createPassBuffer,
	createPassPipeline,
	encodePass,
	matchesDeltaStamp,
	PASS_SOURCES,
	PASS_USAGE,
	readDeviceLimits,
	readShaderFeatures,
	resolveRequiredFeatures,
	resolveRequiredLimits,
	THREAD_STATUS_SLOTS,
	writeCacheRow,
} from '@src/core'
import {
	applyBatchPageRows,
	buildPieceRange,
	collectGraphicsBuffers,
	computeCachedSpans,
	extractBatchPageRows,
	extractCachedDigests,
	extractPieceBytes,
	readDevice,
	watchThreadWorker,
} from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import { CACHE_DIGESTS, PASS_LIMITS } from '../../setup.js'

// These cases hand the listeners a status buffer over an ordinary ArrayBuffer, which Atomics also
// writes on the calling thread, so they hold whether or not a page is cross-origin isolated.
describe('watchThreadWorker', () => {
	it('records a worker that raises and cancels its error event, keeping the first failure', async () => {
		const url = URL.createObjectURL(
			new Blob(["throw new Error('worker raised as it loaded')"], { type: 'text/javascript' }),
		)
		const worker = new Worker(url)
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const status = new Int32Array(Object.keys(THREAD_STATUS_SLOTS).length)
		watchThreadWorker(worker, status, 2)
		const events = createRecorder<readonly [cancelled: boolean]>()
		worker.addEventListener('error', (event: ErrorEvent) => events.handler(event.defaultPrevented))
		await waitForCondition('the worker raises', () => events.count === 1, { budget: 10_000 })
		expect(events.calls).toStrictEqual([[true]])
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(3)
		worker.dispatchEvent(new MessageEvent('messageerror'))
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(3)
	})

	it('records a worker whose message the page cannot read, and nothing before it', () => {
		const url = URL.createObjectURL(new Blob([''], { type: 'text/javascript' }))
		const worker = new Worker(url)
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const status = new Int32Array(Object.keys(THREAD_STATUS_SLOTS).length)
		watchThreadWorker(worker, status, 0)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(0)
		worker.dispatchEvent(new MessageEvent('messageerror'))
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(1)
	})
})

describe('readDeviceLimits', () => {
	it('maps each WebGPU limit to the planner member that mirrors it', () => {
		expect(
			readDeviceLimits({
				maxBufferSize: 1,
				maxStorageBufferBindingSize: 2,
				maxStorageBuffersPerShaderStage: 3,
				minStorageBufferOffsetAlignment: 4,
				maxComputeWorkgroupsPerDimension: 5,
				maxComputeInvocationsPerWorkgroup: 6,
				maxComputeWorkgroupStorageSize: 7,
			}),
		).toStrictEqual({
			buffer: 1,
			binding: 2,
			bindings: 3,
			alignment: 4,
			groups: 5,
			invocations: 6,
			storage: 7,
		})
	})
})

describe('readDevice', () => {
	it('reads each member of the page adapter, its lists sorted, frozen, and equal as sets', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const reading = readDevice(adapter)
		expect(reading.vendor).toBe(adapter.info.vendor)
		expect(reading.architecture).toBe(adapter.info.architecture)
		expect(reading.fallback).toBe(adapter.info.isFallbackAdapter)
		expect(reading.limits).toStrictEqual(readDeviceLimits(adapter.limits))
		expect(new Set(reading.features)).toStrictEqual(new Set(adapter.features))
		expect(reading.features.length).toBe(adapter.features.size)
		expect(reading.features).toStrictEqual(reading.features.toSorted())
		expect(new Set(reading.language)).toStrictEqual(new Set(navigator.gpu.wgslLanguageFeatures))
		expect(reading.language.length).toBe(navigator.gpu.wgslLanguageFeatures.size)
		expect(reading.language).toStrictEqual(reading.language.toSorted())
		expect([Object.isFrozen(reading.features), Object.isFrozen(reading.language)]).toStrictEqual([
			true,
			true,
		])
	})

	// The stand-in is the page's own adapter object with inert data defined over the members read.
	it('maps each member of a stand-in adapter, a fallback adapter included', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const info: GPUAdapterInfo = {
			vendor: 'maker',
			architecture: 'family',
			description: 'a stand-in adapter',
			device: 'model',
			isFallbackAdapter: true,
			subgroupMinSize: 4,
			subgroupMaxSize: 128,
		}
		const limits: Parameters<typeof readDeviceLimits>[0] = {
			maxBufferSize: 1,
			maxStorageBufferBindingSize: 2,
			maxStorageBuffersPerShaderStage: 3,
			minStorageBufferOffsetAlignment: 4,
			maxComputeWorkgroupsPerDimension: 5,
			maxComputeInvocationsPerWorkgroup: 6,
			maxComputeWorkgroupStorageSize: 7,
		}
		const features = new Set(['timestamp-query', 'shader-f16'])
		Object.defineProperties(adapter, {
			info: { value: info },
			limits: { value: limits },
			features: { value: features },
		})
		const reading = readDevice(adapter)
		expect(reading).toStrictEqual({
			vendor: 'maker',
			architecture: 'family',
			tier: 'software',
			fallback: true,
			subgroups: false,
			f16: true,
			limits: {
				buffer: 1,
				binding: 2,
				bindings: 3,
				alignment: 4,
				groups: 5,
				invocations: 6,
				storage: 7,
			},
			features: ['shader-f16', 'timestamp-query'],
			language: Array.from(navigator.gpu.wgslLanguageFeatures).toSorted(),
		})
		expect(Array.from(features)).toStrictEqual(['timestamp-query', 'shader-f16'])
	})

	it('resolves optional shader features and collects transferable worker buffers without duplicates', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const requested = resolveRequiredFeatures(adapter)
		expect(requested.every((feat) => adapter.features.has(feat))).toBe(true)
		expect(resolveRequiredFeatures(adapter, { subgroups: false, f16: false })).toStrictEqual([])

		const device = await adapter.requestDevice({
			...(requested.length === 0 ? {} : { requiredFeatures: [...requested] }),
		})
		onTestFinished(() => device.destroy())
		const strictFlags = readShaderFeatures(device, true)
		expect(strictFlags.f16).toBe(false)
		expect(strictFlags.subgroups).toBe(device.features.has('subgroups'))
		const disabledFlags = readShaderFeatures(device, false, { subgroups: false, f16: false })
		expect(disabledFlags).toStrictEqual({ subgroups: false, f16: false })

		const sharedBuf = new ArrayBuffer(16)
		const first = new Float32Array(sharedBuf, 0, 2)
		const second = new Float32Array(sharedBuf, 8, 2)
		expect(
			collectGraphicsBuffers({
				rows: 1,
				keys: [first],
				values: [second],
			}),
		).toStrictEqual([sharedBuf])
	})
})

describe('resolveRequiredLimits', () => {
	it('takes each requested member and the adapter value of every other, by its WebGPU name', () => {
		expect(resolveRequiredLimits(PASS_LIMITS, { binding: 1_024, groups: 256 })).toStrictEqual({
			maxBufferSize: 268_435_456,
			maxStorageBufferBindingSize: 1_024,
			maxStorageBuffersPerShaderStage: 8,
			minStorageBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 256,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		})
	})

	it('requests a device whose limits read back as the adapter limits when nothing is requested', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const limits = readDeviceLimits(adapter.limits)
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(limits, undefined),
		})
		onTestFinished(() => device.destroy())
		expect(readDeviceLimits(device.limits)).toStrictEqual(limits)
	})
})

describe('buildPassUniforms', () => {
	it('places each pass parameters in a slot of one aligned stride, zeros after them', () => {
		const bindings = [{ buffer: 0, offset: 0, size: 64 }]
		const [values, stride] = buildPassUniforms(
			[
				{ program: 'add', bindings, groups: [1, 1, 1], parameters: [1, 2, 3] },
				{ program: 'add', bindings, groups: [1, 1, 1], parameters: [4, 5, 6, 7, 8] },
			],
			256,
		)
		expect(stride).toBe(256)
		expect(values.length).toBe(128)
		expect(Array.from(values.subarray(0, 4))).toStrictEqual([1, 2, 3, 0])
		expect(Array.from(values.subarray(64, 70))).toStrictEqual([4, 5, 6, 7, 8, 0])
		expect(values.filter((value) => value !== 0).length).toBe(8)
	})

	it('widens the stride to the next multiple of the alignment that holds the longest list', () => {
		const parameters = Array.from({ length: 70 }, (_, index) => index + 1)
		const [values, stride] = buildPassUniforms(
			[{ program: 'add', bindings: [], groups: [1, 1, 1], parameters }],
			256,
		)
		expect([stride, values.length, values[69], values[70]]).toStrictEqual([512, 128, 70, 0])
	})
})

describe('createPassBuffer', () => {
	it('rounds the size up to a multiple of 16, at least 16, for storage and both copies', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice()
		onTestFinished(() => device.destroy())
		const buffers = [createPassBuffer(device, 1_000), createPassBuffer(device, 0)]
		expect(buffers.map((buffer) => buffer.size)).toStrictEqual([1_008, 16])
		expect(buffers[0]?.usage).toBe(PASS_USAGE.storage | PASS_USAGE.source | PASS_USAGE.destination)
	})
})

describe('createPassPipeline', () => {
	it('refuses a source that fails to compile with DEVICE, naming each error', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice()
		onTestFinished(() => device.destroy())
		const refusal = await createPassPipeline(device, 'fn main( {', 'main').catch(
			(caught: unknown) => caught,
		)
		expect(refusal).toMatchObject({
			code: 'DEVICE',
			context: { entry: 'main', errors: expect.arrayContaining([expect.any(String)]) },
		})
	})
})

describe('encodePass', () => {
	it('runs an add pass over its storage binding and its uniform slot, read back by hand', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice()
		onTestFinished(() => device.destroy())
		const state = createPassBuffer(device, 32)
		device.queue.writeBuffer(state, 0, Float32Array.of(1, 2, 3, 4, 10, 20, 30, 40))
		const pass: PassDispatch = {
			program: 'add',
			bindings: [{ buffer: 0, offset: 0, size: 32 }],
			groups: [1, 1, 1],
			parameters: [0, 4, 4],
		}
		const [values, stride] = buildPassUniforms(
			[pass],
			device.limits.minUniformBufferOffsetAlignment,
		)
		const uniform = device.createBuffer({
			size: values.byteLength,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		device.queue.writeBuffer(uniform, 0, values)
		const pipeline = await createPassPipeline(device, PASS_SOURCES.add, 'main')
		const staging = device.createBuffer({
			size: 16,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		const encoder = device.createCommandEncoder()
		const compute = encoder.beginComputePass()
		encodePass(device, compute, [state], pass, pipeline, {
			buffer: uniform,
			offset: 0,
			size: stride,
		})
		compute.end()
		encoder.copyBufferToBuffer(state, 0, staging, 0, 16)
		device.queue.submit([encoder.finish()])
		await staging.mapAsync(PASS_USAGE.map)
		expect(Array.from(new Float32Array(staging.getMappedRange().slice(0)))).toStrictEqual([
			11, 22, 33, 44,
		])
	})

	it('refuses a binding that names no buffer it holds with ARGUMENT', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice()
		onTestFinished(() => device.destroy())
		const pipeline = await createPassPipeline(device, PASS_SOURCES.add, 'main')
		const uniform = device.createBuffer({
			size: 256,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const compute = device.createCommandEncoder().beginComputePass()
		const pass: PassDispatch = {
			program: 'add',
			bindings: [{ buffer: 1, offset: 0, size: 32 }],
			groups: [1, 1, 1],
			parameters: [0, 4, 4],
		}
		expect(() =>
			encodePass(device, compute, [createPassBuffer(device, 32)], pass, pipeline, {
				buffer: uniform,
				offset: 0,
				size: 256,
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('computeCachedSpans', () => {
	it('splits a range into the covered part of each piece, in piece order', () => {
		expect(computeCachedSpans(6, 6, 4)).toStrictEqual([
			[1, 2, 4],
			[2, 0, 4],
		])
		expect(computeCachedSpans(0, 8, 4)).toStrictEqual([
			[0, 0, 4],
			[1, 0, 4],
		])
		expect(computeCachedSpans(3, 1, 4)).toStrictEqual([[0, 3, 4]])
		expect(computeCachedSpans(0, 10, 4)).toStrictEqual([
			[0, 0, 4],
			[1, 0, 4],
			[2, 0, 2],
		])
		expect(computeCachedSpans(9, 3, 1)).toStrictEqual([
			[9, 0, 1],
			[10, 0, 1],
			[11, 0, 1],
		])
	})

	it('returns no span for an empty range', () => {
		expect(computeCachedSpans(5, 0, 4)).toStrictEqual([])
		expect(computeCachedSpans(0, 0, 4)).toStrictEqual([])
	})
})

describe('extractCachedDigests', () => {
	it('extracts the digests of an entry for the file size and piece length, in order', () => {
		expect(
			extractCachedDigests({ key: 'a', size: 10, piece: 4, digests: CACHE_DIGESTS }, 10, 4),
		).toStrictEqual(CACHE_DIGESTS)
		expect(extractCachedDigests({ key: 'a', size: 0, piece: 4, digests: [] }, 0, 4)).toStrictEqual(
			[],
		)
	})

	it('returns undefined for a missing entry, another size or piece length, another digest count, and a digest that is no SHA-256', () => {
		const [first = '', second = ''] = CACHE_DIGESTS
		for (const record of [
			undefined,
			'entry',
			{ key: 'a', size: 9, piece: 4, digests: CACHE_DIGESTS },
			{ key: 'a', size: 10, piece: 8, digests: CACHE_DIGESTS },
			{ key: 'a', size: 10, piece: 4, digests: [first, second] },
			{ key: 'a', size: 10, piece: 4, digests: [...CACHE_DIGESTS, first] },
			{ key: 'a', size: 10, piece: 4, digests: [first, second, first.toUpperCase()] },
			{ key: 'a', size: 10, piece: 4, digests: [first, second, first.slice(1)] },
			{ key: 'a', size: 10, piece: 4, digests: [first, second, 7] },
			{ key: 'a', size: 10, piece: 4, digests: first },
			{ key: 'a', size: '10', piece: 4, digests: CACHE_DIGESTS },
		]) {
			expect(extractCachedDigests(record, 10, 4)).toBeUndefined()
		}
	})
})

describe('extractPieceBytes', () => {
	it('extracts the bytes of the given length, viewing the record buffer', () => {
		const bytes = Uint8Array.of(1, 2, 3)
		const extracted = requireValue(extractPieceBytes({ key: 'a', index: 0, bytes }, 3), 'the bytes')
		expect(Array.from(extracted)).toStrictEqual([1, 2, 3])
		expect(extracted.buffer).toBe(bytes.buffer)
		const view = new Uint8Array(new ArrayBuffer(8), 2, 3)
		expect(extractPieceBytes({ bytes: view }, 3)?.byteOffset).toBe(2)
	})

	it('returns undefined for a missing record, another length, and bytes that are no Uint8Array', () => {
		for (const record of [
			undefined,
			{},
			{ bytes: Uint8Array.of(1, 2) },
			{ bytes: [1, 2, 3] },
			{ bytes: Int8Array.of(1, 2, 3) },
			{ bytes: new Uint8Array(new SharedArrayBuffer(3)) },
		]) {
			expect(extractPieceBytes(record, 3)).toBeUndefined()
		}
	})
})

describe('buildPieceRange', () => {
	it('covers every piece key of its file and no key of another file', () => {
		const range = buildPieceRange('a.gguf')
		expect([
			range.includes(['a.gguf', 0]),
			range.includes(['a.gguf', 12]),
			range.includes(['a.gguf', 2 ** 40]),
		]).toStrictEqual([true, true, true])
		expect([
			range.includes(['a.ggu', 0]),
			range.includes(['a.gguff', 0]),
			range.includes(['a.gguf']),
			range.includes('a.gguf'),
		]).toStrictEqual([false, false, false, false])
	})
})

describe('computeDeltaStamp', () => {
	it('computes an 8-element fingerprint that matches unchanged state and detects in-place mutations', () => {
		const state: DeltaState = {
			past: 2,
			windows: [Float32Array.of(1, 2, 3), Float32Array.of(4, 5, 6)],
			matrices: [Float32Array.of(7, 8, 9), Float32Array.of(10, 11, 12)],
		}
		const stamp = computeDeltaStamp(state)
		expect(stamp.length).toBe(8)
		expect(matchesDeltaStamp(state, stamp)).toBe(true)
		expect(matchesDeltaStamp(state, new Float32Array(4))).toBe(false)
		requireValue(state.windows[0], 'first delta window')[0] = 99
		expect(matchesDeltaStamp(state, stamp)).toBe(false)
	})
})

describe('matchesDeltaStamp', () => {
	it('returns false when a matrix element changes after stamping', () => {
		const state: DeltaState = {
			past: 1,
			windows: [Float32Array.of(1, 2)],
			matrices: [Float32Array.of(3, 4, 5)],
		}
		const stamp = computeDeltaStamp(state)
		expect(matchesDeltaStamp(state, stamp)).toBe(true)
		requireValue(state.matrices[0], 'first delta matrix')[2] = -5
		expect(matchesDeltaStamp(state, stamp)).toBe(false)
	})
})

describe('extractBatchPageRows', () => {
	it('packs and reapplies KV rows across multiple layers and pages losslessly', () => {
		const block = 2
		const span = 4
		const stride = span * 4
		const layers = 2
		const pageBytes = layers * 2 * block * stride
		const srcPages: BatchPage[] = [
			{ id: 0, format: 'F32', block, stride, buffer: new ArrayBuffer(pageBytes) },
			{ id: 1, format: 'F32', block, stride, buffer: new ArrayBuffer(pageBytes) },
		]
		const dstPages: BatchPage[] = [
			{ id: 0, format: 'F32', block, stride, buffer: new ArrayBuffer(pageBytes) },
			{ id: 1, format: 'F32', block, stride, buffer: new ArrayBuffer(pageBytes) },
		]
		for (let layer = 0; layer < layers; layer += 1) {
			for (let pos = 0; pos < 3; pos += 1) {
				const page = requireValue(srcPages[Math.floor(pos / block)], 'src page')
				const inPage = pos % block
				writeCacheRow(
					page,
					layer,
					false,
					inPage,
					Float32Array.of(layer * 10 + pos, 1, 2, 3),
					0,
					span,
				)
				writeCacheRow(
					page,
					layer,
					true,
					inPage,
					Float32Array.of(layer * 100 + pos, 4, 5, 6),
					0,
					span,
				)
			}
		}
		const packed = extractBatchPageRows(srcPages, layers, 1, 2)
		expect(packed.byteLength).toBe(layers * 2 * 2 * stride)
		applyBatchPageRows(dstPages, layers, 1, 2, packed)
		const srcPage1 = requireValue(srcPages[1], 'src page 1')
		const dstPage1 = requireValue(dstPages[1], 'dst page 1')
		expect(Array.from(new Uint8Array(dstPage1.buffer))).toStrictEqual(
			Array.from(new Uint8Array(srcPage1.buffer)),
		)
		expect(extractBatchPageRows([], 2, 0, 1).byteLength).toBe(0)
		expect(
			collectGraphicsBuffers({
				logits: [Float32Array.of(1)],
				pages: [packed],
				deltas: [undefined],
			}).length,
		).toBe(2)
	})
})

describe('applyBatchPageRows', () => {
	it('ignores empty byte payloads without throwing', () => {
		expect(() => applyBatchPageRows([], 0, 0, 0, new Uint8Array(0))).not.toThrow()
	})
})
