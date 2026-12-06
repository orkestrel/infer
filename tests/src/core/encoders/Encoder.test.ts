import { captureError, requireValue } from '@orkestrel/test'
import { renderWGSLProgram, WGSLError } from '@orkestrel/wgsl'
import {
	buildVisionBuffers,
	buildVisionValues,
	computeProjectorLayout,
	createEncoder,
	createSerialExecutor,
	digestBytes,
	Encoder,
	InferError,
	isInferError,
	MemorySource,
	planVisionPasses,
	readGGUFHeader,
	readProjector,
	resolveVisionProgram,
	VISION_PROGRAMS,
	VISION_SHAPES,
	wrapWGSLError,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyImage,
	buildTinyProjector,
	computeEncoderReference,
	computeRelativeError,
	createEncoderOptions,
	matchesBits,
	TINY_PROJECTORS,
} from '../../../setup.js'

const [NARROW, WIDE] = TINY_PROJECTORS

describe('Encoder', () => {
	it.for(TINY_PROJECTORS)(
		"encodes every grid of the $name projector to the reference forward's bits in the strict mode",
		async ({ projector, grids, limit }) => {
			const bytes = buildTinyProjector(projector)
			const encoder = new Encoder(await createEncoderOptions(bytes, limit))
			onTestFinished(() => encoder.destroy())
			const readings = await Promise.all(
				grids.map(async ([columns, rows]) => {
					const image = buildTinyImage(projector, columns, rows)
					const embedding = await encoder.encode(image)
					return [
						matchesBits(embedding.values, computeEncoderReference(bytes, image, true)),
						embedding.values.length === columns * rows * projector.projection,
					]
				}),
			)
			expect(readings).toStrictEqual(grids.map(() => [true, true]))
		},
	)

	it('gives each image its own rows and a digest of their bytes, and an image of one pixel changed other rows', async () => {
		const { projector, grids, limit } = requireValue(NARROW, 'the narrow projector')
		const [, [columns = 1, rows = 1] = []] = grids
		const encoder = new Encoder(await createEncoderOptions(buildTinyProjector(projector), limit))
		onTestFinished(() => encoder.destroy())
		const image = buildTinyImage(projector, columns, rows)
		const changed = Float32Array.from(image.values, (value, at) =>
			at === 5 ? value + 0.25 : value,
		)
		const first = await encoder.encode(image)
		const second = await encoder.encode({ grid: image.grid, values: changed })
		expect(first.digest).toBe(await digestBytes(new Uint8Array(first.values.slice().buffer)))
		expect(first.grid).toStrictEqual(image.grid)
		expect(matchesBits(first.values, second.values)).toBe(false)
		expect(first.digest).not.toBe(second.digest)
	})

	it('loads a projector file through its factory: its shape, digest, mode, and limit, within 9e-4 of the reference through the compiled kernel', async () => {
		const { projector, grids, limit } = requireValue(WIDE, 'the wide projector')
		const bytes = buildTinyProjector(projector)
		const encoder = await createEncoder(new MemorySource(bytes), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => encoder.destroy())
		expect(encoder.projector).toStrictEqual(projector)
		expect(encoder.digest).toBe(await digestBytes(bytes))
		expect([encoder.strict, encoder.limit]).toStrictEqual([true, limit])
		const [columns = 1, rows = 1] = grids[1] ?? []
		const image = buildTinyImage(projector, columns, rows)
		const embedding = await encoder.encode(image)
		expect(
			computeRelativeError(computeEncoderReference(bytes, image, true), embedding.values),
		).toBeLessThan(9e-4)
	})

	it('runs queued encodes one at a time, each to the bits it gives alone', async () => {
		const { projector, grids, limit } = requireValue(NARROW, 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const encoder = new Encoder(await createEncoderOptions(bytes, limit))
		onTestFinished(() => encoder.destroy())
		const images = grids.map(([columns, rows]) => buildTinyImage(projector, columns, rows))
		const together = await Promise.all(images.map(async (image) => encoder.encode(image)))
		const alone = await images.reduce<Promise<readonly Float32Array[]>>(
			async (pending, image) => [...(await pending), (await encoder.encode(image)).values],
			Promise.resolve([]),
		)
		expect(
			together.map((embedding, index) =>
				matchesBits(embedding.values, requireValue(alone[index], 'a lone encode')),
			),
		).toStrictEqual(images.map(() => true))
	})

	it('refuses an image past its limit, off its grid, or of the wrong size, naming every fault, with ARGUMENT', async () => {
		const { projector, limit } = requireValue(NARROW, 'the narrow projector')
		const encoder = new Encoder(await createEncoderOptions(buildTinyProjector(projector), limit))
		onTestFinished(() => encoder.destroy())
		const large = buildTinyImage(projector, 3, 3)
		const image = buildTinyImage(projector, 2, 2)
		const faults = await Promise.all(
			[
				large,
				{ ...image, grid: { ...image.grid, width: 6 } },
				{ ...image, values: new Float32Array(3) },
			].map(async (entry) =>
				encoder.encode(entry).then(
					() => undefined,
					(error: unknown) => error,
				),
			),
		)
		expect(faults.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
		expect(String(faults[0])).toContain('more than the limit of 8')
		expect(String(faults[1])).toContain('no positive multiple of 4 a side')
		expect(String(faults[2])).toContain('not the 192 of three planes')
	})

	it('refuses options whose digest is no SHA-256 or whose memory is short of its weights, with ARGUMENT', async () => {
		const { projector, limit } = requireValue(NARROW, 'the narrow projector')
		const options = await createEncoderOptions(buildTinyProjector(projector), limit)
		onTestFinished(() => options.executor.destroy())
		const digest = captureError(() => new Encoder({ ...options, digest: 'abc' }))
		const short = captureError(
			() =>
				new Encoder({
					...options,
					weights: { ...options.weights, length: options.weights.length + 65_536 },
				}),
		)
		expect(
			[digest, short].map((fault) => (isInferError(fault) ? fault.code : fault)),
		).toStrictEqual(['ARGUMENT', 'ARGUMENT'])
		expect(String(short)).toContain('fewer than the')
	})

	it('refuses an aborted encode with ABORT, and an encode waiting its turn and every later one after destroy with DESTROYED', async () => {
		const { projector, grids, limit } = requireValue(NARROW, 'the narrow projector')
		const encoder = new Encoder(await createEncoderOptions(buildTinyProjector(projector), limit))
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(projector, columns, rows)
		await expect(encoder.encode(image, AbortSignal.abort())).rejects.toMatchObject({
			code: 'ABORT',
		})
		const pending = encoder.encode(image)
		await encoder.destroy()
		await expect(pending).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(encoder.encode(image)).rejects.toMatchObject({ code: 'DESTROYED' })
		await encoder.destroy()
	})

	it('plans WebGPU vision passes, their programs, and limit or shape refusals via planVisionPasses and resolveVisionProgram', () => {
		const { projector, limit } = requireValue(NARROW, 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const header = readGGUFHeader(bytes)
		const shape = readProjector(header.metadata)
		const weights = computeProjectorLayout(shape, limit, header.tensors)
		const limits = {
			buffer: 1 << 30,
			binding: 1 << 29,
			bindings: 8,
			alignment: 256,
			groups: 65_535,
			invocations: 256,
			storage: 16_384,
		}
		const plan = planVisionPasses({
			projector: shape,
			weights,
			limit,
			columns: shape.merge,
			rows: shape.merge,
			limits,
		})
		expect(plan.buffers[0]).toBeGreaterThan(0)
		expect(plan.buffers[1]).toBeGreaterThan(0)
		expect(plan.buffers[2]).toBeGreaterThanOrEqual(16)
		expect(plan.stem.map((pass) => pass.program)).toStrictEqual([
			'multiply',
			'multiply',
			'add',
			'bias',
			'add',
		])
		expect(plan.blocks).toHaveLength(shape.layers)
		expect(plan.blocks[0]?.map((pass) => pass.program)).toStrictEqual([
			'layernorm',
			'multiply',
			'bias',
			'rotate',
			'attend',
			'multiply',
			'bias',
			'add',
			'layernorm',
			'multiply',
			'bias',
			'gelu',
			'multiply',
			'bias',
			'add',
		])
		expect(plan.head.map((pass) => pass.program)).toStrictEqual([
			'layernorm',
			'multiply',
			'bias',
			'gelu',
			'multiply',
			'bias',
		])
		const firstNorm = requireValue(plan.blocks[0]?.[0], 'the block attention layernorm pass')
		const norm = VISION_PROGRAMS[resolveVisionProgram(firstNorm)]
		expect(norm.name).toBe('layernorm')
		expect(renderWGSLProgram(norm, { extensions: { f16: true, subgroups: false } })).not.toContain(
			'enable ',
		)
		expect(renderWGSLProgram(norm, { extensions: { f16: true, subgroups: true } })).toContain(
			'enable subgroups;',
		)
		expect(buildVisionValues(norm.uniform.struct, firstNorm.parameters)).toStrictEqual(
			Object.fromEntries(
				['source', 'destination', 'gain', 'bias', 'count', 'width', 'epsilon'].map(
					(name, index) => [name, firstNorm.parameters[index]],
				),
			),
		)
		expect(buildVisionValues(VISION_SHAPES.gelu, [128])).toStrictEqual({ offset: 128, length: 0 })
		const unbound = captureError(() => buildVisionBuffers(norm, firstNorm, []))
		expect(isInferError(unbound) && unbound.code).toBe('ARGUMENT')

		const attendPass = requireValue(plan.blocks[0]?.[4], 'the vision attend pass')
		const attend = VISION_PROGRAMS[resolveVisionProgram(attendPass)]
		expect(renderWGSLProgram(attend, { extensions: { f16: false, subgroups: true } })).toContain(
			'enable subgroups;',
		)
		const mismatched = captureError(() => buildVisionBuffers(norm, attendPass, []))
		expect(isInferError(mismatched) && mismatched.code).toBe('ARGUMENT')

		const multiply = requireValue(plan.stem[0], 'the first patch multiply pass')
		expect(
			[1, 4, 31, 32].map((count) =>
				resolveVisionProgram({
					...multiply,
					parameters: multiply.parameters.map((value, index) => (index === 7 ? count : value)),
				}),
			),
		).toStrictEqual(['decode', 'tile32', 'tile32', 'tile'])
		const quantized = captureError(() => resolveVisionProgram({ ...multiply, format: 'Q8_0' }))
		expect(isInferError(quantized) && quantized.code).toBe('ARGUMENT')
		const tile32 = renderWGSLProgram(VISION_PROGRAMS.tile32, {
			extensions: { f16: true, subgroups: true },
		})
		expect(tile32.startsWith('enable f16;')).toBe(true)
		expect(tile32).toContain('array<f16, 1024>')
		expect(tile32).not.toContain('enable subgroups;')
		expect(
			renderWGSLProgram(VISION_PROGRAMS.decode, { extensions: { f16: true, subgroups: true } }),
		).toContain('subgroupAdd(sum)')

		expect(
			(['ABORT', 'DESTROYED', 'ARGUMENT', 'COMPILE', 'VALIDATION', 'LIMIT', 'HOST'] as const).map(
				(code) => wrapWGSLError(new WGSLError('The work failed.', { code })).code,
			),
		).toStrictEqual(['ABORT', 'DESTROYED', 'ARGUMENT', 'DEVICE', 'DEVICE', 'DEVICE', 'DEVICE'])
		const own = new InferError('The encoder has been destroyed.', { code: 'DESTROYED' })
		expect(wrapWGSLError(own)).toBe(own)
		const plain = new Error('lost')
		expect(wrapWGSLError(plain).cause).toBe(plain)

		const badGrid = captureError(() =>
			planVisionPasses({ projector: shape, weights, limit, columns: 1, rows: 1, limits }),
		)
		const badLimit = captureError(() =>
			planVisionPasses({
				projector: shape,
				weights,
				limit,
				columns: shape.merge,
				rows: shape.merge,
				limits: { ...limits, binding: 128 },
			}),
		)
		expect([
			isInferError(badGrid) ? badGrid.code : badGrid,
			isInferError(badLimit) ? badLimit.code : badLimit,
		]).toStrictEqual(['ARGUMENT', 'DEVICE'])
	})
})
