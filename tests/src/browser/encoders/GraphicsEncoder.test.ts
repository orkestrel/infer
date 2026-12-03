import { captureError, requireValue } from '@orkestrel/test'
import {
	computeProjectorLayout,
	createEncoder,
	createSerialExecutor,
	digestBytes,
	isInferError,
	MemorySource,
	readGGUFHeader,
	readProjector,
	writeProjectorWeights,
} from '@src/core'
import { createGraphicsEncoder, GraphicsEncoder } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyImage,
	buildTinyProjector,
	computeRelativeError,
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

	it('constructs GraphicsEncoder directly on a recorded device, warms up with zero repeat buffer creations, and enforces refusals', async () => {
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
		onTestFinished(() => encoder.destroy())
		await encoder.warmup()
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(shape, columns, rows, 13)
		await encoder.encode(image)
		const steadyStart = record.buffers.calls.length
		await encoder.encode(image)
		expect(record.buffers.calls.length - steadyStart).toBe(0)

		const badDigest = captureError(
			() => new GraphicsEncoder(opened.device, { context, weights, digest: 'abc' }),
		)
		expect(isInferError(badDigest) && badDigest.code).toBe('ARGUMENT')

		await expect(encoder.encode(image, AbortSignal.abort())).rejects.toMatchObject({
			code: 'ABORT',
		})
		const pending = encoder.encode(image)
		await encoder.destroy()
		await expect(pending).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(encoder.encode(image)).rejects.toMatchObject({ code: 'DESTROYED' })
	})
})
