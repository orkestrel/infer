import type { MultiplyCommand } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	addRows,
	addScaledSlice,
	attendRows,
	biasRows,
	buildKernel,
	buildVisionAttendArguments,
	compileKernel,
	computeActivationOffset,
	computeChannels,
	computeMemoryLayout,
	computeTableGELU,
	computeVisionLayout,
	copyRows,
	createSerialExecutor,
	gateRows,
	isInferError,
	Kernel,
	modulateRows,
	multiplyBF16Rows,
	multiplyRows,
	multiplyTransposeRows,
	readExport,
	readFloatBits,
	recurRows,
	widenTensor,
	writeLayerNormRows,
	writeNormedRows,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	attendReferenceRows,
	buildGELUProbes,
	buildPassMatrix,
	buildTinyBase,
	buildTinyProjector,
	computeParity,
	computeRelativeError,
	createEncoderOptions,
	createReorderedNormalizeExecutor,
	runReorderedNormalize,
	TINY_PROJECTORS,
	createBlockContext,
	createContext,
	createVisionContext,
	matchesBits,
	PARITY_DIGEST,
	readRegion,
	readTilePass,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	TEST_WEIGHTS,
	TILE_CASES,
	TINY_HYBRID_ARCHITECTURE,
} from '../../../setup.js'

const ACTIVATE = { target: 0, length: 1027 }
const BIAS = { bias: 4 * 1100, target: 1200, width: 19, count: 5 }
const CENTER = {
	gain: 4 * 1300,
	bias: 4 * 1320,
	source: 1400,
	target: 1500,
	rows: 5,
	width: 19,
	epsilon: 1e-6,
}
const IN_PLACE = { ...CENTER, source: 1700, target: 1700 }
const COPY = { source: 2000, target: 2100, width: 7, count: 4, stride: 9, pitch: 11 }

describe('Kernel', () => {
	it.each([true, false])(
		'runs activate, bias, center, and copy by shares, compiled and uncompiled, to the bits of their references, strict %s',
		(strict) => {
			const compiled = createVisionContext({ strict })
			const plain = createVisionContext({ strict, compiled: false })
			const reference = createVisionContext({ strict, compiled: false })
			const probes = buildGELUProbes()
			const inputs = probes.subarray(probes.length - ACTIVATE.length)
			for (const context of [compiled, plain, reference]) {
				new Uint32Array(context.memory.buffer).set(inputs, ACTIVATE.target)
			}
			for (const kernel of [new Kernel(compiled), new Kernel(plain)]) {
				kernel.activate(ACTIVATE, 0, 513)
				kernel.activate(ACTIVATE, 513, ACTIVATE.length)
				kernel.bias(BIAS, 0, 2)
				kernel.bias(BIAS, 2, BIAS.count)
				kernel.center(CENTER, 0, 3)
				kernel.center(CENTER, 3, CENTER.rows)
				kernel.center(IN_PLACE, 0, IN_PLACE.rows)
				kernel.copy(COPY, 0, 1)
				kernel.copy(COPY, 1, COPY.count)
			}
			const layout = computeVisionLayout(reference.projector, reference.limit)
			const view = new Float32Array(reference.memory.buffer)
			const words = new Uint32Array(reference.memory.buffer)
			const table = view.slice(layout.table, layout.table + 0x1_0000)
			const activated = Float32Array.from(view.subarray(0, ACTIVATE.length), (value, at) =>
				computeTableGELU(table, value, words[at] ?? 0),
			)
			view.set(activated, ACTIVATE.target)
			biasRows(reference.memory, 4 * BIAS.target, BIAS.bias, BIAS.width, 0, BIAS.count)
			writeLayerNormRows(view, 1300, 1320, 1400, 1500, 5, 19, 1e-6)
			writeLayerNormRows(view, 1300, 1320, 1700, 1700, 5, 19, 1e-6)
			copyRows(reference.memory, 4 * 2100, 4 * 2000, 4 * 7, 4 * 11, 4 * 9, 0, 4)
			const expected = readRegion(reference.memory, 0, layout.table)
			const untouched = createVisionContext({ strict, compiled: false })
			expect(matchesBits(readRegion(compiled.memory, 0, layout.table), expected)).toBe(true)
			expect(matchesBits(readRegion(plain.memory, 0, layout.table), expected)).toBe(true)
			expect(matchesBits(readRegion(untouched.memory, 0, layout.table), expected)).toBe(false)
		},
	)

	it('refuses activate on a decoder context, a center partial overlap, an upward copy overlap, and shares outside the command, with ARGUMENT', () => {
		const vision = new Kernel(createVisionContext({ compiled: false }))
		const decoder = new Kernel(createContext({ compiled: false }))
		const refusals = [
			captureError(() => decoder.activate({ target: 0, length: 4 }, 0, 4)),
			captureError(() => vision.center({ ...CENTER, target: 1410 }, 0, CENTER.rows)),
			captureError(() => vision.copy({ ...COPY, target: 2005 }, 0, COPY.count)),
			captureError(() => vision.activate(ACTIVATE, 0, ACTIVATE.length + 1)),
			captureError(() => vision.bias(BIAS, 3, 2)),
			captureError(() => vision.center(CENTER, 0, CENTER.rows + 1)),
			captureError(() => vision.copy(COPY, 0, COPY.count + 1)),
		]
		expect(() => vision.copy(COPY, 0, COPY.count)).not.toThrow()
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual(
			Array.from({ length: 7 }, () => 'ARGUMENT'),
		)
	})

	it('runs a delta block convolution and delta rule through their references, whole or by share, with a module or without', () => {
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the tiny hybrid delta blocks')
		const channels = computeChannels(delta)
		const plain = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			compiled: false,
		})
		const compiled = createContext({ architecture: TINY_HYBRID_ARCHITECTURE, limit: 8 })
		const weight = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).weights
		const whole = new Kernel(plain)
		const shared = new Kernel(compiled)
		whole.convolve({ layer: 1, weight, count: 5 }, 0, channels)
		shared.convolve({ layer: 1, weight, count: 5 }, 0, 7)
		shared.convolve({ layer: 1, weight, count: 5 }, 7, channels)
		whole.recur({ layer: 1, count: 5 }, 0, delta.values)
		shared.recur({ layer: 1, count: 5 }, 0, 1)
		shared.recur({ layer: 1, count: 5 }, 1, delta.values)
		const end = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).quantized / 4
		expect(matchesBits(readRegion(plain.memory, 0, end), readRegion(compiled.memory, 0, end))).toBe(
			true,
		)
		const untouched = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			compiled: false,
		})
		expect(
			matchesBits(readRegion(untouched.memory, 0, end), readRegion(plain.memory, 0, end)),
		).toBe(false)
	})

	it('refuses a delta share outside its channels or value heads, and a layer whose block attends', () => {
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the tiny hybrid delta blocks')
		const context = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			compiled: false,
		})
		const weight = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).weights
		const kernel = new Kernel(context)
		const channels = computeChannels(delta)
		expect(
			captureError(() => kernel.convolve({ layer: 0, weight, count: 1 }, 0, channels + 1)),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() => kernel.recur({ layer: 0, count: 1 }, 0, delta.values + 1)),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => kernel.convolve({ layer: 3, weight, count: 1 }, 0, 1))).toMatchObject(
			{ code: 'ARGUMENT' },
		)
		expect(captureError(() => kernel.recur({ layer: 3, count: 1 }, 0, 1))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('holds the context it runs over', () => {
		const context = createContext()
		expect(new Kernel(context).context).toBe(context)
	})

	it('refuses a context the kernels cannot run', () => {
		const context = createContext()
		expect(captureError(() => new Kernel({ ...context, limit: 0 }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses a module that does not link to the memory', () => {
		const context = createContext({ shared: false })
		const module = requireValue(compileKernel(true, true))
		expect(captureError(() => new Kernel({ ...context, module }))).toMatchObject({
			code: 'ARGUMENT',
			cause: expect.any(WebAssembly.LinkError),
		})
	})

	it('refuses a share outside the command', () => {
		const kernel = new Kernel(createContext())
		const command = { ...TEST_MULTIPLY, rows: 4, columns: 4, output: 64, stride: 4, count: 1 }
		expect(captureError(() => kernel.multiply(command, 2, 1))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => kernel.multiply(command, 0, 5))).toMatchObject({ code: 'ARGUMENT' })
		const pass = { layer: 0, count: 2, past: 0 }
		expect(captureError(() => kernel.attend(pass, 0, 9))).toMatchObject({ code: 'ARGUMENT' })
		expect(() => kernel.attend(pass, 0, 8)).not.toThrow()
		const gate = { input: 0, output: 64, width: 4, count: 3 }
		expect(captureError(() => kernel.gate(gate, 0, 13))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => kernel.gate(gate, 5, 4))).toMatchObject({ code: 'ARGUMENT' })
		expect(() => kernel.gate(gate, 0, 12)).not.toThrow()
	})

	it('quantizes nothing for an F32 multiply, and quantizes a block multiply input into the quantized region', () => {
		const context = createContext()
		const before = new Uint8Array(context.memory.buffer).slice()
		new Kernel(context).quantize(TEST_MULTIPLY)
		expect(new Uint8Array(context.memory.buffer)).toStrictEqual(before)
		const block = createBlockContext('Q8_0', 2)
		const region = computeMemoryLayout(block.context.architecture, block.context.limit).quantized
		const untouched = new Uint8Array(block.context.memory.buffer, region, 1152).slice()
		new Kernel(block.context).quantize(block.command)
		expect(new Uint8Array(block.context.memory.buffer, region, 1152)).not.toStrictEqual(untouched)
	})

	it('refuses a gate the memory cannot hold before it runs', () => {
		const kernel = new Kernel(createContext())
		const gate = { input: 2 ** 30, output: 0, width: 4, count: 1 }
		expect(captureError(() => kernel.gate(gate, 0, 4))).toMatchObject({ code: 'ARGUMENT' })
	})

	it.each([
		{ strict: true, compiled: true },
		{ strict: false, compiled: true },
		{ strict: true, compiled: false },
	])(
		'runs a BF16 matrix through its own multiply to the bits of the F32 multiply over its widened weights, strict $strict, compiled $compiled',
		({ strict, compiled }) => {
			const context = createContext({ strict, compiled })
			const twin = createContext({ strict, compiled })
			const bytes = buildPassMatrix('BF16', 5, 8, 11)
			new Uint8Array(context.memory.buffer).set(bytes, TEST_WEIGHTS)
			new Float32Array(twin.memory.buffer).set(widenTensor(bytes, 'BF16'), TEST_WEIGHTS / 4)
			const command = { ...TEST_MULTIPLY, rows: 5, columns: 8, output: 64, stride: 5, count: 7 }
			new Kernel(context).multiply({ ...command, format: 'BF16' }, 0, 5)
			new Kernel(twin).multiply(command, 0, 5)
			const activations = computeActivationOffset(TEST_ARCHITECTURE, 48)
			const written = readRegion(context.memory, activations + 64, 35)
			expect(matchesBits(written, readRegion(twin.memory, activations + 64, 35))).toBe(true)
			expect(matchesBits(written, readRegion(createContext().memory, activations + 64, 35))).toBe(
				false,
			)
		},
	)

	it('runs the TypeScript reference when the context carries no module', () => {
		const context = createContext({ compiled: false })
		const twin = createContext({ compiled: false })
		const activations = computeActivationOffset(TEST_ARCHITECTURE, 48)
		const command = { ...TEST_MULTIPLY, rows: 5, columns: 7, output: 64, stride: 5, count: 3 }
		new Kernel(context).multiply(command, 0, 5)
		multiplyRows(
			twin.memory,
			TEST_WEIGHTS,
			activations * 4,
			(activations + 64) * 4,
			5,
			7,
			3,
			5,
			0,
			5,
		)
		expect(
			matchesBits(
				readRegion(context.memory, activations + 64, 15),
				readRegion(twin.memory, activations + 64, 15),
			),
		).toBe(true)
		const gate = { input: 128, output: 512, width: 6, count: 3 }
		new Kernel(context).gate(gate, 0, 18)
		gateRows(twin.memory, true, (activations + 128) * 4, (activations + 512) * 4, 6, 0, 18)
		expect(
			matchesBits(
				readRegion(context.memory, activations + 512, 18),
				readRegion(twin.memory, activations + 512, 18),
			),
		).toBe(true)
	})

	it("reads a vision context's multiply rows from element 0 and refuses its decoder commands with ARGUMENT", async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		const kernel = new Kernel(options.context)
		const matrix = requireValue(options.weights.blocks[0], 'a block').up.matrix
		const command: MultiplyCommand = {
			weight: matrix.offset,
			format: 'F32',
			rows: 24,
			columns: 16,
			input: 896,
			output: 3456,
			stride: 24,
			count: 2,
		}
		kernel.quantize(command)
		kernel.multiply(command, 0, 24)
		const twin = new WebAssembly.Memory({
			initial: options.context.memory.buffer.byteLength / 65_536,
		})
		new Uint8Array(twin.buffer).set(new Uint8Array(options.context.memory.buffer))
		multiplyRows(twin, matrix.offset, 896 * 4, 3456 * 4, 24, 16, 2, 24, 0, 24)
		expect(
			matchesBits(readRegion(options.context.memory, 3456, 48), readRegion(twin, 3456, 48)),
		).toBe(true)
		const refusals = [
			captureError(() => kernel.attend({ layer: 0, count: 1, past: 0 }, 0, 1)),
			captureError(() => kernel.gate({ input: 0, output: 0, width: 1, count: 1 }, 0, 1)),
			captureError(() => kernel.convolve({ layer: 0, weight: 0, count: 1 }, 0, 1)),
			captureError(() => kernel.recur({ layer: 0, count: 1 }, 0, 1)),
		]
		await options.executor.destroy()
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it("runs a vision attention pass by shares of patch heads to the reference attention's bits, and within 1e-5 of them through the compiled kernel", async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		onTestFinished(() => options.executor.destroy())
		const layout = computeVisionLayout(projector, 8)
		const rows = Float32Array.from({ length: 12 * 48 }, (_, at) => Math.sin(at) / 2)
		const view = new Float32Array(options.context.memory.buffer)
		view.set(rows, layout.projected)
		const expected = attendReferenceRows(rows, 16, 8, true)
		// A patch holds 2 heads, so the shares end inside a patch and inside the next one.
		const shares = [
			[0, 3],
			[3, 3],
			[3, 18],
			[18, 24],
		] as const
		const kernel = new Kernel(options.context)
		for (const [start, end] of shares) kernel.attend({ patches: 12 }, start, end)
		const referenced = readRegion(options.context.memory, layout.attended, 12 * 16)
		view.fill(0, layout.attended, layout.attended + 12 * 16)
		const module = requireValue(compileKernel(true, false), 'the strict module')
		const compiled = new Kernel({ ...options.context, module })
		for (const [start, end] of shares) compiled.attend({ patches: 12 }, start, end)
		const actual = readRegion(options.context.memory, layout.attended, 12 * 16)
		expect(matchesBits(referenced, expected)).toBe(true)
		expect(computeRelativeError(expected, actual)).toBeLessThan(1e-5)
	})

	it.for(TILE_CASES.filter((entry) => entry.strict))(
		"runs a strict vision pass in tiles through the compiled kernel to the bits of the module's per-patch attend export: $name",
		async ({ strict, patches, shares }) => {
			const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
			const options = await createEncoderOptions(buildTinyProjector(projector), 8)
			onTestFinished(() => options.executor.destroy())
			const module = requireValue(compileKernel(strict, false), 'the module')
			const context = { ...options.context, strict }
			expect(readTilePass(context, module, patches, shares)).toStrictEqual({
				differing: 0,
				finite: true,
			})
		},
	)

	it.for(TILE_CASES.filter((entry) => !entry.strict))(
		'runs a fast vision pass in tiles through the compiled kernel within 1e-5 of fast attend: $name',
		async ({ strict, patches, shares }) => {
			const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
			const options = await createEncoderOptions(buildTinyProjector(projector), 8)
			onTestFinished(() => options.executor.destroy())
			const module = requireValue(compileKernel(strict, false), 'the module')
			const context = { ...options.context, strict }
			const { projected, attended } = computeVisionLayout(projector, context.limit)
			const length = patches * projector.dimension
			const view = new Float32Array(context.memory.buffer)
			view.set(
				Float32Array.from(
					{ length: patches * 3 * projector.dimension },
					(_, at) => Math.sin(at * 0.7) / 2,
				),
				projected,
			)
			const instance = new WebAssembly.Instance(module, {
				env: { memory: context.memory, exp: Math.exp },
			})
			const attend = readExport(instance, 'attend')
			for (const patch of Array.from({ length: patches }, (_, at) => at)) {
				attend(...buildVisionAttendArguments(context, { patches }, patch), 0, projector.heads)
			}
			const expected = readRegion(context.memory, attended, length)
			new Uint32Array(context.memory.buffer, attended * 4, length).fill(0x7fc0_0001)
			const kernel = new Kernel({ ...context, module })
			for (const [start, end] of shares) kernel.attend({ patches }, start, end)
			const actual = readRegion(context.memory, attended, length)
			expect(actual.every(Number.isFinite)).toBe(true)
			expect(computeRelativeError(expected, actual)).toBeLessThan(1e-5)
		},
	)

	it('writes a vision pass share over its own patch heads alone, leaving every other head of the output untouched', async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		onTestFinished(() => options.executor.destroy())
		const layout = computeVisionLayout(projector, 8)
		const rows = Float32Array.from({ length: 12 * 48 }, (_, at) => Math.sin(at) / 2)
		const view = new Float32Array(options.context.memory.buffer)
		view.set(rows, layout.projected)
		view.fill(0, layout.attended, layout.attended + 12 * 16)
		// A patch holds 2 heads of 8 lanes, so items 3 to 17 start and end inside a patch.
		const inside = new Float32Array(12 * 16)
		inside.set(attendReferenceRows(rows, 16, 8, true).subarray(3 * 8, 18 * 8), 3 * 8)
		new Kernel(options.context).attend({ patches: 12 }, 3, 18)
		expect(matchesBits(readRegion(options.context.memory, layout.attended, 12 * 16), inside)).toBe(
			true,
		)
	})

	it('refuses a vision pass share outside its patch heads, patches outside the limit, and a vision pass on a decoder context, with ARGUMENT', async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		onTestFinished(() => options.executor.destroy())
		const kernel = new Kernel(options.context)
		const decoder = new Kernel(createContext())
		const refusals = [
			captureError(() => kernel.attend({ patches: 4 }, 0, 9)),
			captureError(() => kernel.attend({ patches: 4 }, 5, 4)),
			captureError(() => kernel.attend({ patches: 0 }, 0, 0)),
			captureError(() => kernel.attend({ patches: 33 }, 0, 1)),
			captureError(() => decoder.attend({ patches: 4 }, 0, 1)),
		]
		expect(() => kernel.attend({ patches: 4 }, 0, 8)).not.toThrow()
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('breaks bit-equality and PARITY_DIGEST when strict f64 square accumulation in WASM normalize is reordered', async () => {
		const strictCtx = createContext({ strict: true, compiled: true })
		const refCtx = createContext({ strict: true, compiled: false })
		const reorderedCtx = createContext({ strict: true, compiled: false })
		const width = 64
		const gainByte = TEST_WEIGHTS
		const sourceOff = computeActivationOffset(TEST_ARCHITECTURE, 48)
		const targetOff = sourceOff + width
		const strictView = new Float32Array(strictCtx.memory.buffer)
		const refView = new Float32Array(refCtx.memory.buffer)
		const reorderedView = new Float32Array(reorderedCtx.memory.buffer)
		// Construct a width-64 row whose left-to-right vs reversed f64 square sum straddles an f32
		// rounding midpoint on lane 1 (x[1] = 1.0, gain = 1.0), proving pure f64 order sensitivity.
		const inputs = new Float32Array(width)
		inputs[0] = 7.937249183654785
		inputs[1] = 1
		inputs[2] = 0.0019409217638894916
		inputs[3] = 4.842304406338371e-7
		for (let index = 11; index < width; index += 1) {
			inputs[index] = 5.6545932380913655e-8
		}
		const gains = new Float32Array(width).fill(1)
		for (const view of [strictView, refView, reorderedView]) {
			view.set(gains, gainByte / 4)
			view.set(inputs, sourceOff)
		}
		new Kernel(strictCtx).normalize(
			{ gain: gainByte, source: sourceOff, target: targetOff, rows: 1, width, epsilon: 1e-6 },
			0,
			1,
		)
		writeNormedRows(refView, gainByte / 4, sourceOff, targetOff, 1, width, 1e-6)
		runReorderedNormalize(reorderedCtx.memory, gainByte, sourceOff, targetOff, width, 1, 1e-6)
		const strictOut = readRegion(strictCtx.memory, targetOff, width)
		const refOut = readRegion(refCtx.memory, targetOff, width)
		const reorderedOut = readRegion(reorderedCtx.memory, targetOff, width)
		expect(matchesBits(strictOut, refOut)).toBe(true)
		expect(matchesBits(strictOut, reorderedOut)).toBe(false)

		const base = buildTinyBase()
		const strictParity = await computeParity(base, createSerialExecutor())
		const reorderedParity = await computeParity(base, createReorderedNormalizeExecutor())
		expect(strictParity.digest).toBe(PARITY_DIGEST)
		expect(reorderedParity.digest).not.toBe(PARITY_DIGEST)
	})

	it.each([
		{ format: 'Q8_0' as const },
		{ format: 'Q5_0' as const },
		{ format: 'Q4_K' as const },
		{ format: 'Q6_K' as const },
	])(
		'runs count=1 fast GEMV for $format across tail row shapes and extreme i8 values within 1e-5 of strict',
		({ format }) => {
			const fastModule = new WebAssembly.Module(buildKernel(false, false))
			for (const [rows, start, end] of [
				[1, 0, 1],
				[2, 0, 2],
				[3, 0, 3],
				[4, 0, 4],
				[5, 0, 5],
				[5, 1, 5],
				[37, 0, 37],
				[37, 4, 37],
			] as const) {
				const strictSetup = createBlockContext(format, 1, { strict: true, compiled: true })
				const fastSetup = createBlockContext(format, 1, { strict: false, compiled: false })
				const fastContext = { ...fastSetup.context, module: fastModule }
				new Uint8Array(fastContext.memory.buffer).fill(
					0x80,
					fastSetup.command.weight + 16,
					fastSetup.command.weight + 22,
				)
				new Uint8Array(strictSetup.context.memory.buffer).fill(
					0x80,
					strictSetup.command.weight + 16,
					strictSetup.command.weight + 22,
				)
				const command = { ...strictSetup.command, rows, stride: rows }
				const strictKernel = new Kernel(strictSetup.context)
				const fastKernel = new Kernel(fastContext)
				strictKernel.quantize(command)
				fastKernel.quantize(command)
				strictKernel.multiply(command, start, end)
				fastKernel.multiply(command, start, end)
				const layout = computeMemoryLayout(
					strictSetup.context.architecture,
					strictSetup.context.limit,
				)
				const sliceCount = end - start
				const expected = readRegion(
					strictSetup.context.memory,
					layout.activations + command.output + start,
					sliceCount,
				)
				const actual = readRegion(
					fastContext.memory,
					layout.activations + command.output + start,
					sliceCount,
				)
				expect(Array.from(actual).every(Number.isFinite)).toBe(true)
				expect(computeRelativeError(actual, expected)).toBeLessThan(1e-5)
			}
		},
	)

	it.each([
		{ strict: true, scale: 0.22 },
		{ strict: false, scale: 0.22 },
		{ strict: true, scale: 1 },
		{ strict: false, scale: 1 },
	])(
		'runs scaled AddCommand (strict=$strict, scale=$scale) with non-4 tail to exact bits of addRows and addScaledSlice',
		({ strict, scale }) => {
			const compiledCtx = createContext({ strict, compiled: true })
			const tsCtx = createContext({ strict, compiled: false })
			const sliceCtx = createContext({ strict, compiled: false })
			const baseOff = computeActivationOffset(TEST_ARCHITECTURE, 48)
			const sourceOff = baseOff + 32
			const length = 19
			for (const ctx of [compiledCtx, tsCtx, sliceCtx]) {
				const view = new Float32Array(ctx.memory.buffer)
				for (let i = 0; i < length; i += 1) {
					view[baseOff + i] = Math.fround((i - 9) * 0.35)
					view[sourceOff + i] = Math.fround((i % 7) - 3.25)
				}
			}
			const command = { base: baseOff, source: sourceOff, length, scale }
			new Kernel(compiledCtx).add(command, 0, length)
			addRows(tsCtx.memory, 4 * baseOff, 4 * sourceOff, readFloatBits(scale), 0, length)
			addScaledSlice(new Float32Array(sliceCtx.memory.buffer), baseOff, sourceOff, length, scale)
			expect(
				matchesBits(
					readRegion(compiledCtx.memory, baseOff, length),
					readRegion(tsCtx.memory, baseOff, length),
				),
			).toBe(true)
			expect(
				matchesBits(
					readRegion(compiledCtx.memory, baseOff, length),
					readRegion(sliceCtx.memory, baseOff, length),
				),
			).toBe(true)
			expect(
				captureError(() =>
					new Kernel(compiledCtx).add({ ...command, scale: Number.NaN }, 0, length),
				),
			).toMatchObject({ code: 'ARGUMENT' })
		},
	)

	it.each(['Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const)(
		'matches count=1 fast GEMV and count=5 fast block multiply bit-for-bit on %s in fast mode',
		(format) => {
			const fastModule = new WebAssembly.Module(buildKernel(false, false))
			const singleSetup = createBlockContext(format, 1, { strict: false, compiled: false })
			const batchSetup = createBlockContext(format, 5, { strict: false, compiled: false })
			const singleCtx = { ...singleSetup.context, module: fastModule }
			const batchCtx = { ...batchSetup.context, module: fastModule }
			const singleKernel = new Kernel(singleCtx)
			const batchKernel = new Kernel(batchCtx)
			const singleCmd = singleSetup.command
			const batchCmd = batchSetup.command
			batchKernel.quantize(batchCmd)
			batchKernel.multiply(batchCmd, 0, batchCmd.rows)
			const batchLayout = computeMemoryLayout(batchCtx.architecture, batchCtx.limit)
			const singleLayout = computeMemoryLayout(singleCtx.architecture, singleCtx.limit)
			const batchFloats = new Float32Array(batchCtx.memory.buffer)
			const singleFloats = new Float32Array(singleCtx.memory.buffer)
			for (const token of [0, 3, 4]) {
				singleFloats.set(
					batchFloats.subarray(
						batchLayout.activations + token * singleCmd.columns,
						batchLayout.activations + (token + 1) * singleCmd.columns,
					),
					singleLayout.activations,
				)
				singleKernel.quantize(singleCmd)
				singleKernel.multiply(singleCmd, 0, singleCmd.rows)
				const singleOut = readRegion(
					singleCtx.memory,
					singleLayout.activations + singleCmd.output,
					singleCmd.rows,
				)
				const batchOut = readRegion(
					batchCtx.memory,
					batchLayout.activations + batchCmd.output + token * batchCmd.stride,
					batchCmd.rows,
				)
				expect(matchesBits(singleOut, batchOut)).toBe(true)
			}
		},
	)

	it.each([
		['F32', true],
		['F32', false],
		['BF16', true],
		['BF16', false],
	] as const)(
		'runs %s M=1 and M=5 multiply across remainder row and column tiles, strict %s',
		(format, strict) => {
			const bfloat = format === 'BF16'
			expect(WebAssembly.validate(buildKernel(strict, false))).toBe(true)
			expect(WebAssembly.validate(buildKernel(strict, true))).toBe(true)
			const compiledModule = requireValue(compileKernel(strict, false), 'compiled kernel module')
			const rowCases = [1, 2, 3, 4, 5, 7, 13] as const
			const columnCases = [4, 8, 12, 16, 384] as const
			const countCases = [1, 5] as const
			const runReference = bfloat ? multiplyBF16Rows : multiplyRows
			for (const columns of columnCases) {
				const ctx = createContext({ strict, compiled: false })
				const layout = computeMemoryLayout(ctx.architecture, ctx.limit)
				const maxRows = 13
				const needBytes = Math.max(
					layout.weights + maxRows * columns * (bfloat ? 2 : 4),
					4 * (layout.activations + 16_384),
				)
				const pages = Math.max(
					Math.ceil(needBytes / 65_536),
					Math.ceil(ctx.memory.buffer.byteLength / 65_536),
				)
				const wasmMemory = new WebAssembly.Memory({ initial: pages, maximum: pages })
				const refMemory = new WebAssembly.Memory({ initial: pages, maximum: pages })
				const wasmFloats = new Float32Array(wasmMemory.buffer)
				const refFloats = new Float32Array(refMemory.buffer)
				const weightBase = layout.weights
				const wU16 = new Uint16Array(wasmMemory.buffer, weightBase, maxRows * columns)
				const rU16 = new Uint16Array(refMemory.buffer, weightBase, maxRows * columns)
				const wBaseF = weightBase / 4
				for (let i = 0; i < maxRows * columns; i += 1) {
					const sign = i % 3 === 0 ? 0x8000 : 0
					const bits = sign | 0x3f80 | ((i * 19) & 0x01ff)
					const f = Math.fround(((i % 17) - 8) * 0.125)
					const written = bfloat
						? ((wU16[i] = bits), (rU16[i] = bits))
						: ((wasmFloats[wBaseF + i] = f), (refFloats[wBaseF + i] = f))
					void written
				}
				const inputOffset = 0
				for (let t = 0; t < 5; t += 1) {
					for (let c = 0; c < columns; c += 1) {
						const v = Math.fround((((t * 13 + c * 7) % 19) - 9) * 0.1)
						wasmFloats[layout.activations + inputOffset + t * columns + c] = v
						refFloats[layout.activations + inputOffset + t * columns + c] = v
					}
				}
				const outputOffset = 5 * columns
				const wasmKernel = new Kernel({
					architecture: ctx.architecture,
					limit: ctx.limit,
					strict,
					memory: wasmMemory,
					module: compiledModule,
				})
				for (const rows of rowCases) {
					const batchOutputs: Float32Array[] = []
					for (const count of countCases) {
						const command: MultiplyCommand = {
							weight: weightBase,
							format,
							rows,
							columns,
							input: inputOffset,
							output: outputOffset,
							stride: rows,
							count,
						}
						wasmKernel.multiply(command, 0, rows)
						runReference(
							refMemory,
							weightBase,
							4 * (layout.activations + inputOffset),
							4 * (layout.activations + outputOffset),
							rows,
							columns,
							count,
							rows,
							0,
							rows,
						)
						const actual = readRegion(wasmMemory, layout.activations + outputOffset, count * rows)
						const expected = readRegion(refMemory, layout.activations + outputOffset, count * rows)
						expect(computeRelativeError(actual, expected)).toBeLessThan(1e-5)
						batchOutputs.push(actual)
					}
					const singleToken0 = requireValue(batchOutputs[0], 'M=1 output')
					const batchToken0 = requireValue(batchOutputs[1], 'M=5 output').subarray(0, rows)
					expect(strict ? matchesBits(singleToken0, batchToken0) : true).toBe(true)
				}
			}
		},
	)

	it.each([true, false] as const)(
		'runs recur across head widths, counts, and shares, strict %s',
		(strict) => {
			for (const head of [4, 8, 16, 64, 128] as const) {
				const delta = {
					...requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'delta block'),
					keys: 2,
					values: 4,
					head,
					taps: 4,
				}
				const architecture = {
					...TINY_HYBRID_ARCHITECTURE,
					dimension: delta.values * head,
					width: 2 * delta.values * head,
					delta,
				}
				for (const count of [1, 5] as const) {
					const ctx = createContext({ strict, architecture, limit: 16, compiled: true })
					const refCtx = createContext({ strict, architecture, limit: 16, compiled: false })
					const layout = computeMemoryLayout(architecture, 16)
					const stride = 2 * delta.keys * head + 2 * delta.values * head + 2 * delta.values
					const view = new Float32Array(ctx.memory.buffer)
					const refView = new Float32Array(refCtx.memory.buffer)
					const projOff = layout.activations + layout.projected
					const outOff = layout.activations + layout.gated + delta.values * head
					for (let t = 0; t < count; t += 1) {
						for (let j = 0; j < stride; j += 1) {
							const v = Math.fround((((t * 17 + j * 11) % 23) - 11) * 0.08)
							view[projOff + t * stride + j] = v
							refView[projOff + t * stride + j] = v
						}
						const extra = projOff + t * stride + 2 * (delta.keys + delta.values) * head
						for (let h = 0; h < delta.values; h += 1) {
							const b = Math.fround(0.2 + 0.15 * h)
							const d = Math.fround(0.85 - 0.05 * h)
							view[extra + h] = b
							refView[extra + h] = b
							view[extra + delta.values + h] = d
							refView[extra + delta.values + h] = d
						}
					}
					const deltaCache = requireValue(
						layout.blocks.find((b) => b.mixer === 'delta'),
						'delta cache',
					)
					const stateLen = delta.values * head * head
					for (let i = 0; i < stateLen; i += 1) {
						const s = Math.fround((((i * 7) % 19) - 9) * 0.03)
						view[deltaCache.matrix + i] = s
						refView[deltaCache.matrix + i] = s
					}
					const wasmKernel = new Kernel(ctx)
					const command = { layer: 0, count }
					wasmKernel.recur(command, 0, 1)
					wasmKernel.recur(command, 1, delta.values)
					const spacing = 2 * delta.values * head
					recurRows(
						refCtx.memory,
						4 * projOff,
						4 * deltaCache.matrix,
						4 * outOff,
						count,
						delta.keys,
						delta.values,
						head,
						stride,
						spacing,
						0,
						delta.values,
					)
					for (let t = 0; t < count; t += 1) {
						const span = delta.values * head
						const actual = readRegion(ctx.memory, outOff + t * spacing, span)
						const expected = readRegion(refCtx.memory, outOff + t * spacing, span)
						expect(
							strict
								? matchesBits(actual, expected)
								: computeRelativeError(actual, expected) < 1e-5,
						).toBe(true)
					}
					const actualState = readRegion(ctx.memory, deltaCache.matrix, stateLen)
					const expectedState = readRegion(refCtx.memory, deltaCache.matrix, stateLen)
					expect(
						strict
							? matchesBits(actualState, expectedState)
							: computeRelativeError(actualState, expectedState) < 1e-5,
					).toBe(true)
				}
			}
		},
	)

	it.each([true, false] as const)(
		'runs modulate across lengths and shares and refuses invalid bounds with ARGUMENT, strict %s',
		(strict) => {
			for (const length of [1, 3, 4, 7, 16, 35] as const) {
				const wasmCtx = createContext({ strict, compiled: true })
				const refCtx = createContext({ strict, compiled: false })
				const base = computeActivationOffset(TEST_ARCHITECTURE, 48)
				const gate = base + 64
				for (const ctx of [wasmCtx, refCtx]) {
					const view = new Float32Array(ctx.memory.buffer)
					for (let i = 0; i < length; i += 1) {
						view[base + i] = Math.fround((i - length / 2) * 0.35)
						view[gate + i] = Math.fround(((i * 5) % 13) * 0.4 - 2.4)
					}
				}
				const cmd = { target: base, gate, length }
				const split = Math.floor(length / 2)
				const wasmKernel = new Kernel(wasmCtx)
				const shares =
					split > 0 ? [[0, split] as const, [split, length] as const] : [[0, length] as const]
				for (const [start, end] of shares) wasmKernel.modulate(cmd, start, end)
				modulateRows(refCtx.memory, strict, 4 * base, 4 * gate, 0, length)
				const actualTarget = readRegion(wasmCtx.memory, base, length)
				const expectedTarget = readRegion(refCtx.memory, base, length)
				const actualGate = readRegion(wasmCtx.memory, gate, length)
				const expectedGate = readRegion(refCtx.memory, gate, length)
				expect(
					strict
						? matchesBits(actualTarget, expectedTarget) && matchesBits(actualGate, expectedGate)
						: computeRelativeError(actualTarget, expectedTarget) < 1e-5 &&
								computeRelativeError(actualGate, expectedGate) < 1e-5,
				).toBe(true)
			}
			const kernel = new Kernel(createContext({ strict }))
			const base = computeActivationOffset(TEST_ARCHITECTURE, 48)
			expect(
				captureError(() => kernel.modulate({ target: base, gate: base + 3, length: 8 }, 0, 8)),
			).toMatchObject({ code: 'ARGUMENT' })
			expect(
				captureError(() => kernel.modulate({ target: base, gate: base + 16, length: 0 }, 0, 0)),
			).toMatchObject({ code: 'ARGUMENT' })
		},
	)

	it.each([true, false] as const)(
		'runs attend across head widths and past offsets, strict %s',
		(strict) => {
			for (const head of [4, 8, 16, 64] as const) {
				const architecture = {
					...TEST_ARCHITECTURE,
					dimension: 2 * head,
					queries: 2,
					groups: 1,
					head,
					rotary: head,
					width: 4 * head,
				}
				for (const past of [0, 3, 17] as const) {
					const ctx = createContext({ strict, architecture, limit: 32, compiled: true })
					const refCtx = createContext({ strict, architecture, limit: 32, compiled: false })
					const layout = computeMemoryLayout(architecture, 32)
					const cache = requireValue(
						layout.blocks.find((b) => b.mixer === 'attention'),
						'attention cache',
					)
					const proj = 4 * head
					const span = head
					const qOff = layout.activations + layout.projected
					for (const memory of [ctx.memory, refCtx.memory]) {
						const floats = new Float32Array(memory.buffer)
						for (let c = 0; c < 2 * head; c += 1) {
							floats[qOff + c] = Math.fround((((c * 7) % 13) - 6) * 0.12)
						}
						for (let p = 0; p <= past; p += 1) {
							for (let d = 0; d < span; d += 1) {
								floats[cache.keys + p * span + d] = Math.fround(
									(((p * 11 + d * 3) % 17) - 8) * 0.08,
								)
								floats[cache.values + p * span + d] = Math.fround(
									(((p * 5 + d * 9) % 19) - 9) * 0.07,
								)
							}
						}
					}
					new Kernel(ctx).attend({ layer: 0, count: 1, past }, 0, architecture.queries)
					attendRows(
						refCtx.memory,
						strict,
						4 * qOff,
						4 * cache.keys,
						4 * cache.values,
						4 * (layout.activations + layout.attended),
						past,
						architecture.queries,
						2,
						head,
						proj,
						span,
						architecture.dimension,
						readFloatBits(1 / Math.sqrt(head)),
						0,
						architecture.queries,
					)
					const actual = readRegion(ctx.memory, layout.activations + layout.attended, 2 * head)
					const expected = readRegion(refCtx.memory, layout.activations + layout.attended, 2 * head)
					expect(computeRelativeError(actual, expected)).toBeLessThan(1e-5)
					const splitView = new Float32Array(ctx.memory.buffer)
					splitView.fill(
						0,
						layout.activations + layout.attended,
						layout.activations + layout.attended + 2 * head,
					)
					const wasmKernel = new Kernel(ctx)
					wasmKernel.attend({ layer: 0, count: 1, past }, 0, 1)
					wasmKernel.attend({ layer: 0, count: 1, past }, 1, architecture.queries)
					expect(
						matchesBits(
							readRegion(ctx.memory, layout.activations + layout.attended, 2 * head),
							actual,
						),
					).toBe(true)
				}
			}
		},
	)

	it.each([
		['F32', true],
		['F32', false],
		['BF16', true],
		['BF16', false],
	] as const)(
		'runs %s count=1 and count=3 multiplyTranspose across odd row counts, strict %s',
		{ timeout: 20_000 },
		(format, strict) => {
			const bfloat = format === 'BF16'
			for (const rows of [1, 2, 3, 5, 8] as const) {
				for (const columns of [4, 8, 16] as const) {
					for (const count of [1, 3] as const) {
						const wasmCtx = createContext({ strict, compiled: true })
						const refCtx = createContext({ strict, compiled: false })
						const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
						const wByte = layout.weights
						const inEl = 0
						const outEl = count * rows
						const wU16W = new Uint16Array(wasmCtx.memory.buffer, wByte, rows * columns)
						const wU16R = new Uint16Array(refCtx.memory.buffer, wByte, rows * columns)
						const fW = new Float32Array(wasmCtx.memory.buffer)
						const fR = new Float32Array(refCtx.memory.buffer)
						for (let i = 0; i < rows * columns; i += 1) {
							const bits = (i % 3 === 0 ? 0x8000 : 0) | 0x3f80 | ((i * 13) & 0x01ff)
							const f = Math.fround(((i % 11) - 5) * 0.25)
							const ok = bfloat
								? ((wU16W[i] = bits), (wU16R[i] = bits))
								: ((fW[wByte / 4 + i] = f), (fR[wByte / 4 + i] = f))
							void ok
						}
						for (let t = 0; t < count; t += 1) {
							for (let r = 0; r < rows; r += 1) {
								const v = Math.fround((((t * 7 + r * 5) % 13) - 6) * 0.15)
								fW[layout.activations + inEl + t * rows + r] = v
								fR[layout.activations + inEl + t * rows + r] = v
							}
							for (let c = 0; c < columns; c += 1) {
								const init = Math.fround((t + c) * 0.05)
								fW[layout.activations + outEl + t * columns + c] = init
								fR[layout.activations + outEl + t * columns + c] = init
							}
						}
						const command: MultiplyCommand = {
							weight: wByte,
							format,
							rows,
							columns,
							input: inEl,
							output: outEl,
							stride: rows,
							count,
						}
						new Kernel(wasmCtx).multiplyTranspose(command, 0, columns)
						multiplyTransposeRows(
							refCtx.memory,
							format,
							wByte,
							4 * (layout.activations + inEl),
							4 * (layout.activations + outEl),
							rows,
							columns,
							count,
							rows,
							0,
							columns,
						)
						const actual = readRegion(wasmCtx.memory, layout.activations + outEl, count * columns)
						const expected = readRegion(refCtx.memory, layout.activations + outEl, count * columns)
						expect(
							strict
								? matchesBits(actual, expected)
								: computeRelativeError(actual, expected) < 1e-5,
						).toBe(true)
					}
				}
			}
		},
	)
})
