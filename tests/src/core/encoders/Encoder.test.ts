import type { ActivateCommand, AddCommand, BiasCommand, CenterCommand } from '@src/core'
import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import { renderWGSLProgram, WGSLError } from '@orkestrel/wgsl'
import {
	buildGELUTable,
	buildVisionBuffers,
	buildVisionValues,
	computeProjectorLayout,
	computeTableGELU,
	computeVisionLayout,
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
	writeLayerNormRows,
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

	it('routes each residual sum through the executor add and keeps the reference bits over sequential grids, then destroys cleanly', async () => {
		const { projector, grids, limit } = requireValue(NARROW, 'the narrow projector')
		const bytes = buildTinyProjector(projector)
		const options = await createEncoderOptions(bytes, limit)
		const { executor } = options
		const adds = createRecorder<readonly [AddCommand]>()
		const encoder = new Encoder({
			...options,
			executor: {
				shared: executor.shared,
				start: async (context, signal) => executor.start(context, signal),
				multiply: (command) => executor.multiply(command),
				attend: (command) => executor.attend(command),
				gate: (command) => executor.gate(command),
				convolve: (command) => executor.convolve(command),
				recur: (command) => executor.recur(command),
				add: (command) => {
					adds.handler(command)
					executor.add?.(command)
				},
				destroy: async () => executor.destroy(),
			},
		})
		onTestFinished(() => encoder.destroy())
		// Each block adds twice, and each patch kernel after the first adds once.
		const perEncode = options.weights.blocks.length * 2 + options.weights.patch.length - 1
		const readings: Array<readonly [boolean, number]> = []
		for (const [columns, rows] of grids) {
			const image = buildTinyImage(projector, columns, rows)
			const before = adds.count
			const embedding = await encoder.encode(image)
			readings.push([
				matchesBits(embedding.values, computeEncoderReference(bytes, image, true)),
				adds.count - before,
			])
		}
		expect(readings).toStrictEqual(grids.map(() => [true, perEncode]))
		// Every sum lands in the one residual region.
		expect(new Set(adds.calls.map(([command]) => command.base)).size).toBe(1)
		await encoder.destroy()
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(projector, columns, rows)
		await expect(encoder.encode(image)).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(encoder.destroy()).resolves.toBeUndefined()
	})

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
		expect(
			[1, 4, 31, 32].map((count) =>
				resolveVisionProgram({
					...multiply,
					format: 'BF16',
					parameters: multiply.parameters.map((value, index) => (index === 7 ? count : value)),
				}),
			),
		).toStrictEqual(['decodeBF16', 'tile32BF16', 'tile32BF16', 'tileBF16'])
		const bf16Source = renderWGSLProgram(VISION_PROGRAMS.decodeBF16, {
			extensions: { f16: false, subgroups: false },
		})
		expect(bf16Source).toContain('widenBFloat(')
		expect(bf16Source).toContain('<< 16u')
		const quantized = captureError(() => resolveVisionProgram({ ...multiply, format: 'Q8_0' }))
		expect(isInferError(quantized) && quantized.code).toBe('ARGUMENT')
		const multiBank = planVisionPasses({
			projector: shape,
			weights,
			limit,
			columns: shape.merge,
			rows: shape.merge,
			limits: {
				...limits,
				buffer: Math.max(
					plan.buffers[0] ?? 0,
					Math.ceil((weights.length - computeVisionLayout(shape, limit).weights) / 2),
				),
			},
		})
		expect(multiBank.banks.length).toBeGreaterThanOrEqual(2)
		expect(multiBank.buffers.length).toBe(2 + multiBank.banks.length)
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

	it.for(TINY_PROJECTORS)(
		'writes the GELU table bit for bit into the memory at the table offset of the $name projector layout, under the weights',
		async ({ projector, limit }) => {
			const options = await createEncoderOptions(buildTinyProjector(projector), limit)
			const layout = computeVisionLayout(options.context.projector, limit)
			const view = new Float32Array(options.context.memory.buffer)
			const before = view.slice(layout.table, layout.table + 0x1_0000)
			const encoder = new Encoder(options)
			onTestFinished(() => encoder.destroy())
			const after = view.slice(layout.table, layout.table + 0x1_0000)
			expect(before.every((value) => value === 0)).toBe(true)
			expect(matchesBits(after, buildGELUTable())).toBe(true)
			expect(4 * (layout.table + 0x1_0000)).toBeLessThanOrEqual(layout.weights)
		},
	)

	it.for(TINY_PROJECTORS)(
		'routes every bias, layer normalization, and GELU of the $name projector through the executor members, records nothing for defer or execute, and keeps the reference and fallback bits and digest',
		async ({ projector, grids, limit }) => {
			const bytes = buildTinyProjector(projector)
			const options = await createEncoderOptions(bytes, limit)
			const plain = await createEncoderOptions(bytes, limit)
			const { executor } = options
			const layout = computeVisionLayout(options.context.projector, limit)
			const view = new Float32Array(options.context.memory.buffer)
			const words = new Uint32Array(options.context.memory.buffer)
			const activates = createRecorder<readonly [ActivateCommand]>()
			const biases = createRecorder<readonly [BiasCommand]>()
			const centers = createRecorder<readonly [CenterCommand]>()
			const defers = createRecorder<readonly []>()
			const executes = createRecorder<readonly []>()
			const encoder = new Encoder({
				...options,
				executor: {
					shared: executor.shared,
					start: async (context, signal) => executor.start(context, signal),
					multiply: (command) => executor.multiply(command),
					attend: (command) => executor.attend(command),
					gate: (command) => executor.gate(command),
					convolve: (command) => executor.convolve(command),
					recur: (command) => executor.recur(command),
					add: (command) => executor.add?.(command),
					activate: (command) => {
						activates.handler(command)
						const { target, length } = command
						const table = view.subarray(layout.table, layout.table + 0x1_0000)
						for (let index = target; index < target + length; index += 1) {
							view[index] = computeTableGELU(table, view[index] ?? 0, words[index] ?? 0)
						}
					},
					bias: (command) => {
						biases.handler(command)
						const { bias, target, width, count } = command
						for (let row = 0; row < count; row += 1) {
							const start = target + row * width
							for (let lane = 0; lane < width; lane += 1) {
								view[start + lane] = (view[start + lane] ?? 0) + (view[bias / 4 + lane] ?? 0)
							}
						}
					},
					center: (command) => {
						centers.handler(command)
						const { gain, bias, source, target, rows, width, epsilon } = command
						writeLayerNormRows(view, gain / 4, bias / 4, source, target, rows, width, epsilon)
					},
					defer: defers.handler,
					execute: executes.handler,
					destroy: async () => executor.destroy(),
				},
			})
			onTestFinished(() => encoder.destroy())
			// The fallback executor lacks every optional member, so the calling thread runs each pass.
			const fallback = new Encoder({
				...plain,
				executor: {
					shared: plain.executor.shared,
					start: async (context, signal) => plain.executor.start(context, signal),
					multiply: (command) => plain.executor.multiply(command),
					attend: (command) => plain.executor.attend(command),
					gate: (command) => plain.executor.gate(command),
					convolve: (command) => plain.executor.convolve(command),
					recur: (command) => plain.executor.recur(command),
					destroy: async () => plain.executor.destroy(),
				},
			})
			onTestFinished(() => fallback.destroy())
			const blocks = options.weights.blocks.length
			// Per encode: a GELU per block and the merger's; the patch bias, four biases per block, and
			// the merger's two; two layer normalizations per block and the final one.
			const expected = [blocks + 1, 1 + blocks * 4 + 2, blocks * 2 + 1]
			const readings: Array<readonly boolean[]> = []
			const counts: Array<readonly number[]> = []
			for (const [columns, rows] of grids) {
				const image = buildTinyImage(projector, columns, rows)
				const reference = computeEncoderReference(bytes, image, true)
				const digest = await digestBytes(new Uint8Array(reference.slice().buffer))
				const activated = activates.count
				const biased = biases.count
				const centered = centers.count
				const embedding = await encoder.encode(image)
				const alone = await fallback.encode(image)
				readings.push([
					matchesBits(embedding.values, reference),
					matchesBits(embedding.values, alone.values),
					embedding.digest === digest,
					embedding.digest === alone.digest,
				])
				counts.push([activates.count - activated, biases.count - biased, centers.count - centered])
			}
			expect(readings).toStrictEqual(grids.map(() => [true, true, true, true]))
			expect(counts).toStrictEqual(grids.map(() => expected))
			expect([defers.count, executes.count]).toStrictEqual([0, 0])
			const { dimension, epsilon } = encoder.projector
			const commands = centers.calls.map(([command]) => command)
			expect(commands).toStrictEqual(
				commands.map((command) => ({
					...command,
					source: layout.residual,
					target: layout.normed,
					width: dimension,
					epsilon,
				})),
			)
		},
	)

	it.for(TINY_PROJECTORS)(
		'routes the one member each executor of the $name projector provides, runs the passes it lacks on the calling thread, and keeps the reference bits and digest',
		async ({ projector, grids, limit }) => {
			const bytes = buildTinyProjector(projector)
			const activating = await createEncoderOptions(bytes, limit)
			const biasing = await createEncoderOptions(bytes, limit)
			const centering = await createEncoderOptions(bytes, limit)
			const layout = computeVisionLayout(activating.context.projector, limit)
			const view = new Float32Array(activating.context.memory.buffer)
			const words = new Uint32Array(activating.context.memory.buffer)
			const cells = new Float32Array(biasing.context.memory.buffer)
			const normed = new Float32Array(centering.context.memory.buffer)
			const activates = createRecorder<readonly [ActivateCommand]>()
			const biases = createRecorder<readonly [BiasCommand]>()
			const centers = createRecorder<readonly [CenterCommand]>()
			const activator = new Encoder({
				...activating,
				executor: {
					shared: activating.executor.shared,
					start: async (context, signal) => activating.executor.start(context, signal),
					multiply: (command) => activating.executor.multiply(command),
					attend: (command) => activating.executor.attend(command),
					gate: (command) => activating.executor.gate(command),
					convolve: (command) => activating.executor.convolve(command),
					recur: (command) => activating.executor.recur(command),
					activate: (command) => {
						activates.handler(command)
						const { target, length } = command
						const table = view.subarray(layout.table, layout.table + 0x1_0000)
						for (let index = target; index < target + length; index += 1) {
							view[index] = computeTableGELU(table, view[index] ?? 0, words[index] ?? 0)
						}
					},
					destroy: async () => activating.executor.destroy(),
				},
			})
			onTestFinished(() => activator.destroy())
			const shifter = new Encoder({
				...biasing,
				executor: {
					shared: biasing.executor.shared,
					start: async (context, signal) => biasing.executor.start(context, signal),
					multiply: (command) => biasing.executor.multiply(command),
					attend: (command) => biasing.executor.attend(command),
					gate: (command) => biasing.executor.gate(command),
					convolve: (command) => biasing.executor.convolve(command),
					recur: (command) => biasing.executor.recur(command),
					bias: (command) => {
						biases.handler(command)
						const { bias, target, width, count } = command
						for (let row = 0; row < count; row += 1) {
							const start = target + row * width
							for (let lane = 0; lane < width; lane += 1) {
								cells[start + lane] = (cells[start + lane] ?? 0) + (cells[bias / 4 + lane] ?? 0)
							}
						}
					},
					destroy: async () => biasing.executor.destroy(),
				},
			})
			onTestFinished(() => shifter.destroy())
			const normalizer = new Encoder({
				...centering,
				executor: {
					shared: centering.executor.shared,
					start: async (context, signal) => centering.executor.start(context, signal),
					multiply: (command) => centering.executor.multiply(command),
					attend: (command) => centering.executor.attend(command),
					gate: (command) => centering.executor.gate(command),
					convolve: (command) => centering.executor.convolve(command),
					recur: (command) => centering.executor.recur(command),
					center: (command) => {
						centers.handler(command)
						const { gain, bias, source, target, rows, width, epsilon } = command
						writeLayerNormRows(normed, gain / 4, bias / 4, source, target, rows, width, epsilon)
					},
					destroy: async () => centering.executor.destroy(),
				},
			})
			onTestFinished(() => normalizer.destroy())
			const readings: Array<readonly boolean[]> = []
			for (const [columns, rows] of grids) {
				const image = buildTinyImage(projector, columns, rows)
				const reference = computeEncoderReference(bytes, image, true)
				const digest = await digestBytes(new Uint8Array(reference.slice().buffer))
				const first = await activator.encode(image)
				const second = await shifter.encode(image)
				const third = await normalizer.encode(image)
				readings.push([
					matchesBits(first.values, reference),
					first.digest === digest,
					matchesBits(second.values, reference),
					second.digest === digest,
					matchesBits(third.values, reference),
					third.digest === digest,
				])
			}
			const blocks = activating.weights.blocks.length
			expect(readings).toStrictEqual(grids.map(() => [true, true, true, true, true, true]))
			expect([activates.count, biases.count, centers.count]).toStrictEqual([
				grids.length * (blocks + 1),
				grids.length * (1 + blocks * 4 + 2),
				grids.length * (blocks * 2 + 1),
			])
		},
	)
})
