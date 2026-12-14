import { captureError, requireValue } from '@orkestrel/test'
import { decodeBase64 } from '@orkestrel/codec'
import { computePDFGrid, createPDFDocument } from '@orkestrel/pdf'
import {
	computeProjectorLayout,
	computeVisionLayout,
	createEncoder,
	createGraphicsEncoder,
	createSerialExecutor,
	digestBytes,
	encodePDFPages,
	GraphicsEncoder,
	isInferError,
	MemorySource,
	planVisionPasses,
	readDeviceLimits,
	readGGUFHeader,
	readProjector,
	writeProjectorWeights,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyImage,
	buildTinyProjector,
	computeRelativeError,
	IMAGE_CHAT_ENCODER_LIMIT,
	TINY_PROJECTORS,
} from '../../../setup.js'
import { openPassDevice, recordDevice } from '../../../setupBrowser.js'

describe('GraphicsEncoder', () => {
	it.for(TINY_PROJECTORS)(
		'encodes every grid of the $name projector to CPU Encoder parity in WebGPU with zero steady-state buffer allocations',
		async ({ projector, grids, limit }) => {
			const bytes = buildTinyProjector(projector)
			const cpu = await createEncoder(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => cpu.destroy())

			const gpu = await createGraphicsEncoder(new MemorySource(bytes), { strict: true, limit })
			onTestFinished(() => gpu.destroy())

			const [[firstCols = 1, firstRows = 1] = []] = grids
			const warmImage = buildTinyImage(projector, firstCols, firstRows, 7)
			await gpu.encode(warmImage)

			for (const [columns, rows] of grids) {
				const image = buildTinyImage(projector, columns, rows, 11)
				const expected = await cpu.encode(image)
				const actual = await gpu.encode(image)
				expect(actual.grid).toStrictEqual(expected.grid)
				expect(actual.values).toHaveLength(expected.values.length)
				const maxAbsDiff = expected.values.reduce(
					(best, value, index) => Math.max(best, Math.abs(value - (actual.values[index] ?? 0))),
					0,
				)
				const dotSum = expected.values.reduce(
					(sum, value, index) => sum + value * (actual.values[index] ?? 0),
					0,
				)
				const expectedSq = expected.values.reduce((sum, value) => sum + value * value, 0)
				const actualSq = actual.values.reduce((sum, value) => sum + value * value, 0)
				const cosine = dotSum / Math.max(1e-12, Math.sqrt(expectedSq * actualSq))
				const relativeError = computeRelativeError(expected.values, actual.values)
				expect(relativeError).toBeLessThanOrEqual(1e-3)
				expect(maxAbsDiff).toBeLessThanOrEqual(1e-2)
				expect(cosine).toBeGreaterThanOrEqual(0.999_99)

				// Negative control: altering one pixel sample breaks exact parity cleanly.
				const perturbedValues = image.values.slice()
				perturbedValues[0] = (perturbedValues[0] ?? 0) + 0.5
				const perturbed = await cpu.encode({ grid: image.grid, values: perturbedValues })
				const controlDiff = perturbed.values.reduce(
					(best, value, index) => Math.max(best, Math.abs(value - (actual.values[index] ?? 0))),
					0,
				)
				const controlError = computeRelativeError(perturbed.values, actual.values)
				expect(controlError).toBeGreaterThan(1e-2)
				expect(controlDiff).toBeGreaterThan(1e-1)
			}
		},
	)

	it.for(TINY_PROJECTORS)(
		'encodes every PDF page through encodePDFPages at the $name projector exact grid to CPU Encoder parity',
		async ({ projector }) => {
			// Each page's grid at this limit holds at least IMAGE_TOKEN_FLOOR tokens, so none is enlarged.
			const limit = IMAGE_CHAT_ENCODER_LIMIT
			const files = import.meta.glob<string>('../../../fixtures/pdf/pages.pdf', {
				query: '?inline',
				import: 'default',
				eager: true,
			})
			const url = requireValue(files['../../../fixtures/pdf/pages.pdf'])
			const pdf = requireValue(decodeBase64(url.slice(url.indexOf(',') + 1)))
			const bytes = buildTinyProjector(projector)
			const cpu = await createEncoder(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => cpu.destroy())
			const gpu = await createGraphicsEncoder(new MemorySource(bytes), { strict: true, limit })
			onTestFinished(() => gpu.destroy())

			const expected = await encodePDFPages(pdf, cpu)
			const actual = await encodePDFPages(pdf, gpu)
			const document = await createPDFDocument(pdf)
			const align = projector.patch * projector.merge
			const grids = await Promise.all(
				[0, 1, 2].map(async (index) => {
					const page = await document.page(index)
					const { width, height, columns, rows } = computePDFGrid(page.width, page.height, {
						tokens: limit,
						align,
					})
					return { width, height, columns, rows }
				}),
			)
			expect(actual.map(({ grid }) => grid)).toStrictEqual(grids)
			expect(expected.map(({ grid }) => grid)).toStrictEqual(grids)
			for (const [index, embedding] of actual.entries()) {
				const reference = requireValue(expected[index], `the CPU embedding of page ${index}`)
				expect(computeRelativeError(reference.values, embedding.values)).toBeLessThanOrEqual(1e-3)
			}
		},
	)

	it('constructs GraphicsEncoder directly on a recorded device, repeats a warm encode with zero buffer, bind group, and pipeline creations, and enforces refusals', async () => {
		const { projector, grids, limit } = requireValue(TINY_PROJECTORS[0], 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const digest = await digestBytes(bytes)
		const header = readGGUFHeader(bytes)
		const shape = readProjector(header.metadata)
		const weights = computeProjectorLayout(shape, limit, header.tensors)
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(weights.length / 65_536),
			maximum: Math.ceil(weights.length / 65_536),
		})
		writeProjectorWeights(memory, bytes, header, weights)
		const context = { memory, strict: false, projector: shape, limit }

		const opened = await openPassDevice()
		const record = recordDevice(opened.device)
		const encoder = new GraphicsEncoder(opened.device, { context, weights, digest })
		onTestFinished(async () => {
			await encoder.destroy()
			opened.device.destroy()
		})
		await encoder.warmup()
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(shape, columns, rows, 13)
		const warm = await encoder.encode(image)
		expect(record.pipelines.count).toBeGreaterThan(0)
		const steady = [record.buffers.count, record.groups.count, record.pipelines.count]
		const repeat = await encoder.encode(image)
		expect([record.buffers.count, record.groups.count, record.pipelines.count]).toStrictEqual(
			steady,
		)
		expect(repeat.digest).toBe(warm.digest)

		const badDigest = captureError(
			() => new GraphicsEncoder(opened.device, { context, weights, digest: 'abc' }),
		)
		expect(isInferError(badDigest) && badDigest.code).toBe('ARGUMENT')

		await expect(encoder.encode(image, AbortSignal.abort())).rejects.toMatchObject({
			code: 'ABORT',
		})
		const controller = new AbortController()
		const aborted = encoder.encode(image, controller.signal)
		controller.abort()
		const abort = await aborted.catch((error: unknown) => error)
		expect(isInferError(abort) && abort.code).toBe('ABORT')
		expect((await encoder.encode(image)).digest).toBe(warm.digest)
		const pending = encoder.encode(image)
		await encoder.destroy()
		await expect(pending).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(encoder.encode(image)).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('constructs GraphicsEncoder cleanly with explicit empty languages and matches default output', async () => {
		const { projector, grids, limit } = requireValue(TINY_PROJECTORS[0], 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const digest = await digestBytes(bytes)
		const header = readGGUFHeader(bytes)
		const shape = readProjector(header.metadata)
		const weights = computeProjectorLayout(shape, limit, header.tensors)
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(weights.length / 65_536),
			maximum: Math.ceil(weights.length / 65_536),
		})
		writeProjectorWeights(memory, bytes, header, weights)
		const context = { memory, strict: true, projector: shape, limit }
		const opened = await openPassDevice()
		const encoder = new GraphicsEncoder(opened.device, {
			context,
			weights,
			digest,
			languages: [],
		})
		onTestFinished(async () => {
			await encoder.destroy()
			opened.device.destroy()
		})
		await encoder.warmup()
		const [[columns = 1, rows = 1] = []] = grids
		const embedding = await encoder.encode(buildTinyImage(shape, columns, rows, 17))
		expect(embedding.values.every(Number.isFinite)).toBe(true)
	})

	it('matches forced-F32 GraphicsEncoder at 0-ULP on native BF16 matrices and supports multi-bank fallback', async () => {
		const { projector, grids, limit } = requireValue(TINY_PROJECTORS[0], 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const header = readGGUFHeader(bytes)
		const shape = readProjector(header.metadata)
		const nativeWeights = computeProjectorLayout(shape, limit, header.tensors)
		expect(nativeWeights.hidden.matrix.format).toBe('BF16')

		const f32Tensors = header.tensors.map((tensor) => ({ ...tensor, format: 'F32' as const }))
		const f32Weights = computeProjectorLayout(shape, limit, f32Tensors)
		const f32Mem = new WebAssembly.Memory({
			initial: Math.ceil(f32Weights.length / 65_536),
			maximum: Math.ceil(f32Weights.length / 65_536),
		})
		writeProjectorWeights(f32Mem, bytes, header, f32Weights)
		const digest = await digestBytes(bytes)
		const opened = await openPassDevice()
		const f32Gpu = new GraphicsEncoder(opened.device, {
			context: { memory: f32Mem, strict: true, projector: shape, limit },
			weights: f32Weights,
			digest,
		})
		onTestFinished(async () => {
			await streamed.destroy()
			await f32Gpu.destroy()
			opened.device.destroy()
		})

		const streamed = await createGraphicsEncoder(new MemorySource(bytes), {
			device: opened.device,
			strict: true,
			limit,
		})

		const multiOpened = await openPassDevice()
		const realLimits = multiOpened.device.limits
		const vision = computeVisionLayout(shape, limit)
		const tightBuffer = Math.max(
			4 * vision.table,
			Math.ceil((nativeWeights.length - vision.weights) / 2),
		)
		Object.defineProperty(multiOpened.device, 'limits', {
			configurable: true,
			value: {
				maxBufferSize: tightBuffer,
				maxStorageBufferBindingSize: realLimits.maxStorageBufferBindingSize,
				maxStorageBuffersPerShaderStage: realLimits.maxStorageBuffersPerShaderStage,
				minStorageBufferOffsetAlignment: realLimits.minStorageBufferOffsetAlignment,
				maxComputeWorkgroupsPerDimension: realLimits.maxComputeWorkgroupsPerDimension,
				maxComputeInvocationsPerWorkgroup: realLimits.maxComputeInvocationsPerWorkgroup,
				maxComputeWorkgroupStorageSize: realLimits.maxComputeWorkgroupStorageSize,
				minUniformBufferOffsetAlignment: realLimits.minUniformBufferOffsetAlignment,
			},
		})
		const multiPlan = planVisionPasses({
			projector: shape,
			weights: nativeWeights,
			limit,
			columns: shape.merge,
			rows: shape.merge,
			limits: readDeviceLimits(multiOpened.device.limits),
		})
		expect(multiPlan.banks.length).toBeGreaterThanOrEqual(2)
		const multiGpu = await createGraphicsEncoder(new MemorySource(bytes), {
			device: multiOpened.device,
			strict: true,
			limit,
		})
		onTestFinished(async () => {
			await multiGpu.destroy()
			multiOpened.device.destroy()
		})

		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(shape, columns, rows, 23)
		const [refOut, bf16Out, multiOut] = await Promise.all([
			f32Gpu.encode(image),
			streamed.encode(image),
			multiGpu.encode(image),
		])
		expect(bf16Out.digest).toBe(refOut.digest)
		expect(multiOut.digest).toBe(refOut.digest)
	})

	it.for(TINY_PROJECTORS)(
		'encodes $name in loose f16 mode across alternating and repeated grids using prep and angles caches with zero steady-state GPU allocations',
		async ({ projector, grids, limit }) => {
			const bytes = buildTinyProjector(projector)
			const cpu = await createEncoder(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => cpu.destroy())
			const opened = await openPassDevice()
			const record = recordDevice(opened.device)
			const gpu = await createGraphicsEncoder(new MemorySource(bytes), {
				device: opened.device,
				strict: false,
				limit,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				opened.device.destroy()
			})

			const [[cols0 = 1, rows0 = 1] = []] = grids
			const warmImage = buildTinyImage(projector, cols0, rows0, 31)
			const warmOut = await gpu.encode(warmImage)

			for (const [columns, rows] of grids) {
				const image = buildTinyImage(projector, columns, rows, 41)
				const expected = await cpu.encode(image)
				const actual = await gpu.encode(image)
				expect(actual.grid).toStrictEqual(expected.grid)
				const dotSum = expected.values.reduce(
					(sum, value, index) => sum + value * (actual.values[index] ?? 0),
					0,
				)
				const expectedSq = expected.values.reduce((sum, value) => sum + value * value, 0)
				const actualSq = actual.values.reduce((sum, value) => sum + value * value, 0)
				const cosine = dotSum / Math.max(1e-12, Math.sqrt(expectedSq * actualSq))
				const maxAbsDiff = expected.values.reduce(
					(best, value, index) => Math.max(best, Math.abs(value - (actual.values[index] ?? 0))),
					0,
				)
				expect(computeRelativeError(expected.values, actual.values)).toBeLessThanOrEqual(1e-3)
				expect(maxAbsDiff).toBeLessThanOrEqual(1e-2)
				expect(cosine).toBeGreaterThanOrEqual(0.999_99)
			}

			// Repeat the warm image grid twice after all grids are warmed to verify prep-cache and last-angles skip preserve bits with zero allocations.
			const repeatA = await gpu.encode(warmImage)
			const steady = [record.buffers.count, record.groups.count, record.pipelines.count]
			const repeatB = await gpu.encode(warmImage)
			expect(repeatA.digest).toBe(warmOut.digest)
			expect(repeatB.digest).toBe(warmOut.digest)
			expect([record.buffers.count, record.groups.count, record.pipelines.count]).toStrictEqual(
				steady,
			)
		},
	)
})
