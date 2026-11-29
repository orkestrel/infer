import { captureError, requireValue } from '@orkestrel/test'
import {
	createEncoder,
	createSerialExecutor,
	digestBytes,
	Encoder,
	isLearnError,
	MemorySource,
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

	it('loads a projector file through its factory: its shape, digest, mode, and limit, within 1e-5 of the reference through the compiled kernel', async () => {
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
		).toBeLessThan(1e-5)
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
		expect(faults.map((fault) => (isLearnError(fault) ? fault.code : fault))).toStrictEqual([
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
			[digest, short].map((fault) => (isLearnError(fault) ? fault.code : fault)),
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
})
