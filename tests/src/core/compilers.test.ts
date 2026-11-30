import { captureError, requireValue } from '@orkestrel/test'
import {
	ACTIVATION_FORMATS,
	buildAttendArguments,
	buildConvolveArguments,
	buildGateArguments,
	buildKernel,
	buildMultiplyArguments,
	buildQuantizeArguments,
	buildRecurArguments,
	computeActivationBytes,
	computeChannels,
	computeDeltaProjection,
	computeMemoryLayout,
	convolveRows,
	emitBlockMultiply,
	emitConvolve,
	emitMultiply,
	emitRecur,
	recurRows,
	emitQ4_KBlock,
	emitQ5_0Block,
	emitQ6_KBlock,
	emitQ8_0Block,
	emitQ8_0Quantize,
	emitQ8_KQuantize,
	emitQuantize,
	GGUF_BLOCKS,
	multiplyBlockRows,
	quantizeQ8_0Row,
	quantizeQ8_KRow,
	computeDot,
	widenTensor,
	compileChatTemplate,
	compileJinjaArguments,
	compileJinjaBlock,
	compileJinjaChain,
	compileJinjaComparison,
	compileJinjaExpression,
	compileJinjaFor,
	compileJinjaIf,
	compileJinjaNegation,
	compileJinjaPrimary,
	compileJinjaStatements,
	compileJinjaSum,
	compileJinjaUnary,
	compileKernel,
	computeActivationOffset,
	computeProjection,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	isLearnError,
	JINJA_DEPTH_LIMIT,
	Kernel,
	readExport,
	scanJinjaTokens,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	CHAT_TEMPLATE_MALFORMED,
	CHAT_TEMPLATE_REFUSALS,
	SMOLLM2_CHAT_TEMPLATE,
	computeGateReference,
	computeRelativeError,
	createContext,
	GATE_COMMANDS,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	TEST_ARCHITECTURE,
	BLOCK_ARCHITECTURE,
	BLOCK_COUNTS,
	BLOCK_LIMIT,
	BLOCK_MATRICES,
	BLOCK_REFERENCES,
	BLOCK_TOLERANCE,
	createBlockContext,
	DELTA_CASES,
	TEST_MULTIPLY,
} from '../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ACTIVATIONS_BLOCK = computeActivationOffset(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const OUTPUT = 4096

describe('compileKernel', () => {
	it('compiles each mode and sharing with its imports, a multiply per weight format, and the quantizers', () => {
		for (const strict of [true, false]) {
			for (const shared of [true, false]) {
				const module = requireValue(compileKernel(strict, shared))
				const exports = WebAssembly.Module.exports(module).map((entry) => entry.name)
				const imports = WebAssembly.Module.imports(module).map(
					(entry) => `${entry.module}.${entry.name}:${entry.kind}`,
				)
				expect(exports.toSorted()).toStrictEqual([
					'attend',
					'attendTile',
					'convolve',
					'exponentiate',
					'gate',
					'multiply',
					'multiplyBF16',
					'multiplyQ4_K',
					'multiplyQ5_0',
					'multiplyQ6_K',
					'multiplyQ8_0',
					'quantizeQ8_0',
					'quantizeQ8_K',
					'recur',
				])
				expect(imports).toStrictEqual(
					strict ? ['env.memory:memory'] : ['env.memory:memory', 'env.exp:function'],
				)
			}
		}
	})

	it('builds bytes the host validates, and a truncated copy it refuses', () => {
		const bytes = buildKernel(true, true)
		expect(WebAssembly.validate(bytes)).toBe(true)
		expect(WebAssembly.validate(bytes.slice(0, -1))).toBe(false)
	})

	it('links a shared module only to a shared memory, and an unshared one only to an unshared', () => {
		const shared = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true })
		const unshared = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const forShared = requireValue(compileKernel(true, true))
		const forUnshared = requireValue(compileKernel(true, false))
		expect(() => new WebAssembly.Instance(forShared, { env: { memory: shared } })).not.toThrow()
		expect(() => new WebAssembly.Instance(forUnshared, { env: { memory: unshared } })).not.toThrow()
		expect(() => new WebAssembly.Instance(forShared, { env: { memory: unshared } })).toThrow(
			WebAssembly.LinkError,
		)
		expect(() => new WebAssembly.Instance(forUnshared, { env: { memory: shared } })).toThrow(
			WebAssembly.LinkError,
		)
	})
})

describe('the exported exponential', () => {
	const inputs = [
		...Array.from({ length: 2001 }, (_, index) => -745 + (index * 1454) / 2000),
		0,
		-0,
		1,
		-1e-300,
		1e-300,
		EXPONENTIAL_OVERFLOW,
		EXPONENTIAL_UNDERFLOW,
		EXPONENTIAL_OVERFLOW + 1,
		EXPONENTIAL_UNDERFLOW - 1,
		Number.POSITIVE_INFINITY,
		Number.NEGATIVE_INFINITY,
	]

	it('matches exponentiate bit for bit in the strict build', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(requireValue(compileKernel(true, false)), {
			env: { memory },
		})
		const run = readExport(instance, 'exponentiate')
		const kernel = Float64Array.from(inputs, (value) => Number(run(value)))
		const reference = Float64Array.from(inputs, (value) => exponentiate(value))
		expect(new BigUint64Array(kernel.buffer)).toStrictEqual(new BigUint64Array(reference.buffer))
		expect(Number(run(Number.NaN))).toBeNaN()
	})

	it('reports a difference of one unit in the last place', () => {
		const reference = Float64Array.from(inputs, (value) => exponentiate(value))
		const shifted = new BigUint64Array(reference.slice().buffer)
		shifted[1] = (shifted[1] ?? 0n) + 1n
		expect(shifted).not.toStrictEqual(new BigUint64Array(reference.buffer))
	})

	it('re-exports the imported Math.exp in the fast build', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(requireValue(compileKernel(false, false)), {
			env: { memory, exp: Math.exp },
		})
		expect(readExport(instance, 'exponentiate')(1.5)).toBe(Math.exp(1.5))
	})
})

describe('the WebAssembly multiply against the TypeScript reference', () => {
	const cases = [true, false].flatMap((strict) =>
		MULTIPLY_SHAPES.map(
			(shape) => [shape.rows, shape.columns, shape.count, strict, shape] as const,
		),
	)

	it.for(cases)('sits within 1e-4 on %s by %s over %s rows, strict %s', ([, , , strict, shape]) => {
		const reference = createContext({ strict, compiled: false })
		const compiled = createContext({ strict })
		const command = {
			...TEST_MULTIPLY,
			...shape,
			output: OUTPUT,
			stride: shape.rows,
		}
		new Kernel(reference).multiply(command, 0, shape.rows)
		new Kernel(compiled).multiply(command, 0, shape.rows)
		const length = shape.count * shape.rows
		const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, length)
		const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, length)
		expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
	})

	it('fails the bound when the multiply reads four columns fewer', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		const command = { ...TEST_MULTIPLY, output: OUTPUT }
		new Kernel(reference).multiply(command, 0, 37)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildMultiplyArguments(compiled, command).with(4, command.columns - 4)
		readExport(instance, 'multiply')(...values, 0, 37)
		const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		expect(computeRelativeError(expected, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the rows', () => {
		const whole = createContext()
		const split = createContext()
		const command = { ...TEST_MULTIPLY, output: OUTPUT }
		new Kernel(whole).multiply(command, 0, 37)
		const kernel = new Kernel(split)
		kernel.multiply(command, 0, 13)
		kernel.multiply(command, 13, 37)
		expect(
			matchesBits(
				readRegion(whole.memory, ACTIVATIONS + OUTPUT, 37 * 37),
				readRegion(split.memory, ACTIVATIONS + OUTPUT, 37 * 37),
			),
		).toBe(true)
	})

	it('writes the same bits on two strict runs', () => {
		const first = createContext()
		const second = createContext()
		const command = {
			...TEST_MULTIPLY,
			rows: 160,
			output: OUTPUT,
			stride: 160,
			count: 48,
		}
		new Kernel(first).multiply(command, 0, 160)
		new Kernel(second).multiply(command, 0, 160)
		expect(
			matchesBits(
				readRegion(first.memory, ACTIVATIONS + OUTPUT, 48 * 160),
				readRegion(second.memory, ACTIVATIONS + OUTPUT, 48 * 160),
			),
		).toBe(true)
	})

	it('writes each output row a stride apart, leaving the columns between untouched', () => {
		const narrow = createContext()
		const wide = createContext()
		const command = { ...TEST_MULTIPLY, output: OUTPUT }
		const before = readRegion(wide.memory, ACTIVATIONS + OUTPUT, 37 * 50)
		new Kernel(narrow).multiply(command, 0, 37)
		new Kernel(wide).multiply({ ...command, stride: 50 }, 0, 37)
		const rows = Array.from({ length: 37 }, (_, token) => token)
		for (const token of rows) {
			expect(
				matchesBits(
					readRegion(narrow.memory, ACTIVATIONS + OUTPUT + 37 * token, 37),
					readRegion(wide.memory, ACTIVATIONS + OUTPUT + 50 * token, 37),
				),
			).toBe(true)
			expect(readRegion(wide.memory, ACTIVATIONS + OUTPUT + 50 * token + 37, 13)).toStrictEqual(
				before.subarray(50 * token + 37, 50 * token + 50),
			)
		}
	})
})

describe('the block multiplies against their TypeScript references', () => {
	it('covers at least 1,000 random blocks per format', () => {
		for (const [format, rows, columns] of BLOCK_MATRICES) {
			expect((rows * columns) / GGUF_BLOCKS[format].elements).toBeGreaterThanOrEqual(1000)
		}
	})

	const counted = BLOCK_MATRICES.flatMap(([format]) =>
		BLOCK_COUNTS.map((count) => [format, count] as const),
	)

	it.for(counted)(
		"quantizes the %s multiply's activations byte for byte as the reference at %s tokens",
		([format, count]) => {
			const { context, command } = createBlockContext(format, count)
			new Kernel(context).quantize(command)
			const [input, output, columns] = buildQuantizeArguments(context, command)
			const span = computeActivationBytes(format, columns)
			const values = new Float32Array(context.memory.buffer)
			const tokens = Array.from({ length: count }, (_, token) => token)
			for (const token of tokens) {
				const written = new Uint8Array(context.memory.buffer, output + token * span, span)
				const expected =
					ACTIVATION_FORMATS[format] === 'Q8_0'
						? quantizeQ8_0Row(values, input / 4 + token * columns, columns)
						: quantizeQ8_KRow(values, input / 4 + token * columns, columns)
				expect([...written]).toStrictEqual([...expected])
			}
		},
	)

	it.for(counted)(
		"multiplies %s blocks to the reference's bits at %s tokens",
		([format, count]) => {
			const { context, command } = createBlockContext(format, count)
			const kernel = new Kernel(context)
			kernel.quantize(command)
			kernel.multiply(command, 0, command.rows)
			const length = count * command.rows
			const output = ACTIVATIONS_BLOCK + command.output
			const actual = readRegion(context.memory, output, length)
			multiplyBlockRows(
				context.memory,
				BLOCK_REFERENCES[format],
				format,
				...buildMultiplyArguments(context, command),
				0,
				command.rows,
			)
			const expected = readRegion(context.memory, output, length)
			expect(actual.every(Number.isFinite)).toBe(true)
			expect(matchesBits(actual, expected)).toBe(true)
		},
	)

	it('runs the references where the context carries no module, to the compiled bits', () => {
		for (const [format] of BLOCK_MATRICES) {
			const compiled = createBlockContext(format, 5)
			const reference = createBlockContext(format, 5, { compiled: false })
			for (const { context, command } of [compiled, reference]) {
				const kernel = new Kernel(context)
				kernel.quantize(command)
				kernel.multiply(command, 0, command.rows)
			}
			const output = ACTIVATIONS_BLOCK + compiled.command.output
			expect(
				matchesBits(
					readRegion(compiled.context.memory, output, 5 * compiled.command.rows),
					readRegion(reference.context.memory, output, 5 * compiled.command.rows),
				),
			).toBe(true)
		}
	})

	it('multiplies a fused matrix of one format to the bits of its parts split, each a stride apart', () => {
		for (const [format] of BLOCK_MATRICES) {
			const whole = createBlockContext(format, 5)
			const split = createBlockContext(format, 5)
			const { command } = whole
			const first = 13
			const { elements, bytes } = GGUF_BLOCKS[format]
			const pitch = (command.columns / elements) * bytes
			const fused = new Kernel(whole.context)
			fused.quantize(command)
			fused.multiply(command, 0, command.rows)
			const parts = new Kernel(split.context)
			parts.quantize(command)
			parts.multiply({ ...command, rows: first }, 0, first)
			const rest = {
				...command,
				weight: command.weight + first * pitch,
				rows: command.rows - first,
				output: command.output + first,
			}
			parts.multiply(rest, 0, rest.rows)
			const output = ACTIVATIONS_BLOCK + command.output
			expect(
				matchesBits(
					readRegion(whole.context.memory, output, 5 * command.rows),
					readRegion(split.context.memory, output, 5 * command.rows),
				),
			).toBe(true)
		}
	})

	it('writes the same bits whether one call or two shares run the rows', () => {
		for (const [format] of BLOCK_MATRICES) {
			const whole = createBlockContext(format, 5)
			const split = createBlockContext(format, 5)
			const { command } = whole
			const kernel = new Kernel(whole.context)
			kernel.quantize(command)
			kernel.multiply(command, 0, command.rows)
			const shares = new Kernel(split.context)
			shares.quantize(command)
			shares.multiply(command, 0, 7)
			shares.multiply(command, 7, command.rows)
			const output = ACTIVATIONS_BLOCK + command.output
			expect(
				matchesBits(
					readRegion(whole.context.memory, output, 5 * command.rows),
					readRegion(split.context.memory, output, 5 * command.rows),
				),
			).toBe(true)
		}
	})

	it("multiplies each format's blocks near the decoded weights times the unquantized activations", () => {
		for (const [format] of BLOCK_MATRICES) {
			const { context, command } = createBlockContext(format, 5)
			const kernel = new Kernel(context)
			kernel.quantize(command)
			kernel.multiply(command, 0, command.rows)
			const { rows, columns } = command
			const { elements, bytes } = GGUF_BLOCKS[format]
			const decoded = widenTensor(
				new Uint8Array(context.memory.buffer, command.weight, (rows * columns * bytes) / elements),
				format,
			)
			const values = new Float32Array(context.memory.buffer)
			const expected = Float32Array.from({ length: 5 * rows }, (_, index) =>
				computeDot(
					Float32Array.of(
						...decoded.subarray((index % rows) * columns, ((index % rows) + 1) * columns),
						...values.subarray(
							ACTIVATIONS_BLOCK + Math.floor(index / rows) * columns,
							ACTIVATIONS_BLOCK + (Math.floor(index / rows) + 1) * columns,
						),
					),
					0,
					columns,
					columns,
				),
			)
			const actual = readRegion(context.memory, ACTIVATIONS_BLOCK + command.output, 5 * rows)
			expect(computeRelativeError(expected, actual)).toBeLessThan(BLOCK_TOLERANCE)
		}
	})

	it('rounds the Q8_0 activations half away from zero and the Q8_K activations half to even', () => {
		const values = Float32Array.of(127, 2.5, -2.5, 0.5, ...Array.from({ length: 28 }, () => 0))
		expect([...new Int8Array(quantizeQ8_0Row(values, 0, 32).buffer, 0, 4)]).toStrictEqual([
			127, 3, -3, 1,
		])
		const keyed = Float32Array.of(-127, 2.5, -2.5, 0.5, ...Array.from({ length: 252 }, () => 0))
		expect([...new Int8Array(quantizeQ8_KRow(keyed, 0, 256).buffer, 0, 4)]).toStrictEqual([
			-127, 2, -2, 0,
		])
	})

	it('validates both builds and finds no relaxed instruction in a strict build, a block body, the convolution, or the delta rule, while the fast multiply carries one', () => {
		const bodies = [
			['strict shared', buildKernel(true, true)],
			['strict private', buildKernel(true, false)],
			['Q5_0', emitBlockMultiply(GGUF_BLOCKS.Q5_0, 36, emitQ5_0Block)],
			['Q8_0', emitBlockMultiply(GGUF_BLOCKS.Q8_0, 36, emitQ8_0Block)],
			['Q4_K', emitBlockMultiply(GGUF_BLOCKS.Q4_K, 276, emitQ4_KBlock)],
			['Q6_K', emitBlockMultiply(GGUF_BLOCKS.Q6_K, 276, emitQ6_KBlock)],
			['quantize Q8_0', emitQuantize(32, 36, emitQ8_0Quantize())],
			['quantize Q8_K', emitQuantize(256, 276, emitQ8_KQuantize())],
			['strict convolution', emitConvolve(true)],
			['fast convolution', emitConvolve(false)],
			['delta rule', emitRecur()],
			['fast multiply', emitMultiply(false)],
		] as const
		expect(WebAssembly.validate(buildKernel(true, true))).toBe(true)
		expect(WebAssembly.validate(buildKernel(false, true))).toBe(true)
		// A relaxed SIMD opcode, 0x100 to 0x113, follows the prefix as the LEB128 bytes 0x80-0x93, 0x02.
		const hits = new Map(
			bodies.map(([name, bytes]) => [
				name,
				Array.from(bytes.keys()).filter(
					(index) =>
						bytes[index] === 0xfd &&
						(bytes[index + 1] ?? 0) >= 0x80 &&
						(bytes[index + 1] ?? 0) <= 0x93 &&
						bytes[index + 2] === 0x02,
				).length,
			]),
		)
		expect([...hits].filter(([name]) => name !== 'fast multiply')).toStrictEqual(
			bodies.filter(([name]) => name !== 'fast multiply').map(([name]) => [name, 0]),
		)
		expect(hits.get('fast multiply')).toBeGreaterThan(0)
	})
})

describe('the WebAssembly attention against the TypeScript reference', () => {
	const command = { layer: 1, count: 5, past: 7 }
	const total = command.count * TEST_ARCHITECTURE.queries
	const length = command.count * TEST_ARCHITECTURE.dimension

	it.for([true, false])('sits within 1e-4 on 5 tokens after 7 cached, strict %s', (strict) => {
		const reference = createContext({ strict, compiled: false })
		const compiled = createContext({ strict })
		new Kernel(reference).attend(command, 0, total)
		new Kernel(compiled).attend(command, 0, total)
		const expected = readRegion(reference.memory, ATTENTION, length)
		const actual = readRegion(compiled.memory, ATTENTION, length)
		expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
	})

	it('sits within 1e-4 on a first token, which attends only itself', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		const first = { layer: 0, count: 1, past: 0 }
		new Kernel(reference).attend(first, 0, TEST_ARCHITECTURE.queries)
		new Kernel(compiled).attend(first, 0, TEST_ARCHITECTURE.queries)
		const expected = readRegion(reference.memory, ATTENTION, TEST_ARCHITECTURE.dimension)
		const actual = readRegion(compiled.memory, ATTENTION, TEST_ARCHITECTURE.dimension)
		expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
	})

	it('fails the bound when each head drops its last four lanes', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		new Kernel(reference).attend(command, 0, total)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildAttendArguments(compiled, command)
		readExport(instance, 'attend')(...values.with(7, (values[7] ?? 0) - 4), 0, total)
		const expected = readRegion(reference.memory, ATTENTION, length)
		const actual = readRegion(compiled.memory, ATTENTION, length)
		expect(computeRelativeError(expected, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the items', () => {
		const whole = createContext()
		const split = createContext()
		new Kernel(whole).attend(command, 0, total)
		const kernel = new Kernel(split)
		kernel.attend(command, 0, 7)
		kernel.attend(command, 7, total)
		expect(
			matchesBits(
				readRegion(whole.memory, ATTENTION, length),
				readRegion(split.memory, ATTENTION, length),
			),
		).toBe(true)
	})
})

describe('the WebAssembly gate against the TypeScript reference', () => {
	const rows = [true, false].flatMap((strict) =>
		GATE_COMMANDS.map((gate) => [gate.count, gate.width, strict, gate] as const),
	)

	it.for(rows)(
		'writes the reference bits, within 1e-4 of the oracle, on %s rows of %s, strict %s',
		([, , strict, gate]) => {
			const reference = createContext({ strict, compiled: false })
			const compiled = createContext({ strict })
			const total = gate.count * gate.width
			new Kernel(reference).gate(gate, 0, total)
			new Kernel(compiled).gate(gate, 0, total)
			const expected = readRegion(reference.memory, ACTIVATIONS + gate.output, total)
			const actual = readRegion(compiled.memory, ACTIVATIONS + gate.output, total)
			expect(matchesBits(expected, actual)).toBe(true)
			const oracle = computeGateReference(compiled.memory, ACTIVATIONS, gate)
			expect(computeRelativeError(oracle, actual)).toBeLessThan(1e-4)
		},
	)

	it('fails the bound and the bits when the gate reads its rows one element late', () => {
		const gate = requireValue(GATE_COMMANDS[0])
		const total = gate.count * gate.width
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		new Kernel(reference).gate(gate, 0, total)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildGateArguments(compiled, gate)
		readExport(instance, 'gate')(...values.with(0, (values[0] ?? 0) + 4), 0, total)
		const expected = readRegion(reference.memory, ACTIVATIONS + gate.output, total)
		const actual = readRegion(compiled.memory, ACTIVATIONS + gate.output, total)
		expect(matchesBits(expected, actual)).toBe(false)
		const oracle = computeGateReference(compiled.memory, ACTIVATIONS, gate)
		expect(computeRelativeError(oracle, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the items', () => {
		for (const strict of [true, false]) {
			const gate = requireValue(GATE_COMMANDS[0])
			const total = gate.count * gate.width
			const whole = createContext({ strict })
			const split = createContext({ strict })
			new Kernel(whole).gate(gate, 0, total)
			const kernel = new Kernel(split)
			kernel.gate(gate, 0, 2_501)
			kernel.gate(gate, 2_501, total)
			expect(
				matchesBits(
					readRegion(whole.memory, ACTIVATIONS + gate.output, total),
					readRegion(split.memory, ACTIVATIONS + gate.output, total),
				),
			).toBe(true)
		}
	})

	it('leaves every product outside its share as it was', () => {
		const gate = requireValue(GATE_COMMANDS[0])
		const context = createContext()
		const before = readRegion(context.memory, ACTIVATIONS + gate.output, 400)
		new Kernel(context).gate(gate, 100, 300)
		const after = readRegion(context.memory, ACTIVATIONS + gate.output, 400)
		expect(matchesBits(after.subarray(0, 100), before.subarray(0, 100))).toBe(true)
		expect(matchesBits(after.subarray(300), before.subarray(300))).toBe(true)
		expect(matchesBits(after.subarray(100, 300), before.subarray(100, 300))).toBe(false)
	})
})

// Each arm runs the module's export over its own memory, filled from one seed, and is read against
// `convolveRows` or `recurRows` over another such memory: everything below the quantized region,
// the cache and the activations, bit for bit.
describe('the WebAssembly convolution and delta rule against their TypeScript references', () => {
	const shapes = [true, false].flatMap((strict) =>
		DELTA_CASES.map((entry) => [entry.name, strict, entry] as const),
	)

	it.for(shapes)(
		"convolves to the reference's bits whole and on two share splits, at %s, strict %s",
		([, strict, { architecture, limit, layer, count, channels }]) => {
			const layout = computeMemoryLayout(architecture, limit)
			const end = layout.quantized / 4
			const delta = requireValue(architecture.delta, 'a delta shape')
			const convolution = { layer, weight: layout.weights, count }
			const reference = createContext({ architecture, limit, strict, compiled: false })
			const untouched = readRegion(reference.memory, 0, end)
			const values = buildConvolveArguments(reference, convolution)
			convolveRows(reference.memory, strict, ...values, 0, computeChannels(delta))
			const expected = readRegion(reference.memory, 0, end)
			expect(matchesBits(expected, untouched)).toBe(false)
			for (const bounds of [[0, computeChannels(delta)], ...channels]) {
				const context = createContext({ architecture, limit, strict })
				const instance = new WebAssembly.Instance(requireValue(context.module), {
					env: { memory: context.memory, exp: Math.exp },
				})
				for (const [index, stop] of bounds.slice(1).entries()) {
					readExport(instance, 'convolve')(...values, bounds[index], stop)
				}
				expect(matchesBits(readRegion(context.memory, 0, end), expected)).toBe(true)
			}
		},
	)

	it.for(shapes)(
		"runs the delta rule to the reference's bits whole and on two share splits, at %s, strict %s",
		([, strict, { architecture, limit, layer, count, heads }]) => {
			const layout = computeMemoryLayout(architecture, limit)
			const end = layout.quantized / 4
			const delta = requireValue(architecture.delta, 'a delta shape')
			const pass = { layer, count }
			const reference = createContext({ architecture, limit, strict, compiled: false })
			const untouched = readRegion(reference.memory, 0, end)
			const values = buildRecurArguments(reference, pass)
			recurRows(reference.memory, ...values, 0, delta.values)
			const expected = readRegion(reference.memory, 0, end)
			expect(matchesBits(expected, untouched)).toBe(false)
			expect(expected.every(Number.isFinite)).toBe(true)
			for (const bounds of [[0, delta.values], ...heads]) {
				const context = createContext({ architecture, limit, strict })
				const instance = new WebAssembly.Instance(requireValue(context.module), {
					env: { memory: context.memory, exp: Math.exp },
				})
				for (const [index, stop] of bounds.slice(1).entries()) {
					readExport(instance, 'recur')(...values, bounds[index], stop)
				}
				expect(matchesBits(readRegion(context.memory, 0, end), expected)).toBe(true)
			}
		},
	)

	it.for(shapes)(
		"disagrees with the reference's rows when the convolution reads its window one channel late, at %s, strict %s",
		([, strict, { architecture, limit, layer, count }]) => {
			const layout = computeMemoryLayout(architecture, limit)
			const delta = requireValue(architecture.delta, 'a delta shape')
			const convolution = { layer, weight: layout.weights, count }
			const reference = createContext({ architecture, limit, strict, compiled: false })
			const values = buildConvolveArguments(reference, convolution)
			convolveRows(reference.memory, strict, ...values, 0, computeChannels(delta))
			const context = createContext({ architecture, limit, strict })
			const instance = new WebAssembly.Instance(requireValue(context.module), {
				env: { memory: context.memory, exp: Math.exp },
			})
			const late = values.with(1, values[1] + 4)
			readExport(instance, 'convolve')(...late, 0, computeChannels(delta))
			const rows = layout.activations + layout.projected
			const length = count * computeDeltaProjection(delta)
			expect(
				matchesBits(
					readRegion(context.memory, rows, length),
					readRegion(reference.memory, rows, length),
				),
			).toBe(false)
		},
	)

	it.for(shapes)(
		"disagrees with the reference's output rows when the delta rule reads its matrices one element late, at %s, strict %s",
		([, strict, { architecture, limit, layer, count }]) => {
			const layout = computeMemoryLayout(architecture, limit)
			const delta = requireValue(architecture.delta, 'a delta shape')
			const pass = { layer, count }
			const reference = createContext({ architecture, limit, strict, compiled: false })
			const values = buildRecurArguments(reference, pass)
			recurRows(reference.memory, ...values, 0, delta.values)
			const context = createContext({ architecture, limit, strict })
			const instance = new WebAssembly.Instance(requireValue(context.module), {
				env: { memory: context.memory, exp: Math.exp },
			})
			readExport(instance, 'recur')(...values.with(1, values[1] + 4), 0, delta.values)
			const output = layout.activations + layout.gated
			const length = count * 2 * delta.values * delta.head
			expect(
				matchesBits(
					readRegion(context.memory, output, length),
					readRegion(reference.memory, output, length),
				),
			).toBe(false)
		},
	)

	it('runs the exports through a kernel whose context carries a module, to the bits of one without', () => {
		for (const strict of [true, false]) {
			for (const { architecture, limit, layer, count } of DELTA_CASES) {
				const layout = computeMemoryLayout(architecture, limit)
				const delta = requireValue(architecture.delta, 'a delta shape')
				const contexts = [
					createContext({ architecture, limit, strict }),
					createContext({ architecture, limit, strict, compiled: false }),
				]
				for (const context of contexts) {
					const kernel = new Kernel(context)
					kernel.convolve({ layer, weight: layout.weights, count }, 0, computeChannels(delta))
					kernel.recur({ layer, count }, 0, delta.values)
				}
				const [compiled, plain] = contexts.map((context) =>
					readRegion(context.memory, 0, layout.quantized / 4),
				)
				expect(matchesBits(requireValue(compiled), requireValue(plain))).toBe(true)
			}
		}
	})
})

describe('compileChatTemplate', () => {
	it('compiles the SmolLM2 template into its statements', () => {
		const [loop, prompt] = compileChatTemplate(SMOLLM2_CHAT_TEMPLATE)
		expect(loop).toMatchObject({
			statement: 'for',
			target: 'message',
			sequence: { expression: 'name', name: 'messages' },
		})
		expect(prompt).toStrictEqual({
			statement: 'if',
			condition: { expression: 'name', name: 'add_generation_prompt' },
			body: [
				{
					statement: 'output',
					value: { expression: 'literal', value: '<|im_start|>assistant\n' },
				},
			],
		})
	})

	it('refuses each feature outside the subset by name, with FORMAT (C12)', () => {
		for (const [feature, source] of CHAT_TEMPLATE_REFUSALS) {
			const error = captureError(() => compileChatTemplate(source))
			expect(isLearnError(error) && [error.code, error.context?.feature]).toStrictEqual([
				'FORMAT',
				feature,
			])
		}
	})

	it('refuses a malformed source with FORMAT at its line and column', () => {
		for (const [defect, source, line, column] of CHAT_TEMPLATE_MALFORMED) {
			const error = captureError(() => compileChatTemplate(source))
			expect(
				isLearnError(error) && [
					defect,
					error.code,
					error.context?.line,
					error.context?.column,
					error.context?.feature,
				],
			).toStrictEqual([defect, 'FORMAT', line, column, undefined])
		}
	})

	it('refuses a source that is not a string with ARGUMENT', () => {
		const error = captureError(() => Reflect.apply(compileChatTemplate, undefined, [7]))
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
	})

	it('compiles a tree JINJA_DEPTH_LIMIT high and refuses one level more', () => {
		const open = '{% if true %}'
		const close = '{% endif %}'
		expect(JINJA_DEPTH_LIMIT).toBe(64)
		expect(
			compileChatTemplate(`${open.repeat(JINJA_DEPTH_LIMIT)}x${close.repeat(JINJA_DEPTH_LIMIT)}`),
		).toHaveLength(1)
		const error = captureError(() =>
			compileChatTemplate(
				`${open.repeat(JINJA_DEPTH_LIMIT + 1)}x${close.repeat(JINJA_DEPTH_LIMIT + 1)}`,
			),
		)
		expect(isLearnError(error) && [error.code, error.message, error.context]).toStrictEqual([
			'FORMAT',
			`At line 1, column ${13 * JINJA_DEPTH_LIMIT + 7}, the chat template nests deeper than 64 levels.`,
			{ limit: 64, line: 1, column: 13 * JINJA_DEPTH_LIMIT + 7 },
		])
	})

	it('counts a left-to-right chain toward the height', () => {
		for (const operator of ['+', '~']) {
			const admitted = `{{ 1${` ${operator} 1`.repeat(JINJA_DEPTH_LIMIT - 1)} }}`
			const refused = `{{ 1${` ${operator} 1`.repeat(JINJA_DEPTH_LIMIT)} }}`
			expect(compileChatTemplate(admitted)).toHaveLength(1)
			const error = captureError(() => compileChatTemplate(refused))
			expect(isLearnError(error) && [error.code, error.message, error.context]).toStrictEqual([
				'FORMAT',
				'At line 1, column 1, the chat template nests deeper than 64 levels.',
				{ limit: 64, line: 1, column: 1 },
			])
		}
	})

	it('refuses deep nesting before the stack runs out', () => {
		const sources = [
			'{% if true %}'.repeat(100_000),
			`{{ ${'('.repeat(100_000)}1${')'.repeat(100_000)} }}`,
			`{{ ${'not '.repeat(100_000)}x }}`,
			`{{ ${"'a' if false else ".repeat(100_000)}'b' }}`,
		]
		for (const source of sources) {
			const error = captureError(() => compileChatTemplate(source))
			expect(isLearnError(error) && error.context?.limit).toBe(JINJA_DEPTH_LIMIT)
		}
	})

	it('compiles a run of statements up to the tag that ends it', () => {
		const tokens = scanJinjaTokens('Hi {{ name }}{% endif %}')
		const [statements, end, height] = compileJinjaStatements(tokens, 0, 0, ['endif'], false)
		expect(statements).toStrictEqual([
			{ statement: 'text', text: 'Hi ' },
			{ statement: 'output', value: { expression: 'name', name: 'name' } },
		])
		expect([tokens[end]?.token, tokens[end + 1]?.text, height]).toStrictEqual(['block', 'endif', 1])
		expect(compileJinjaStatements(scanJinjaTokens('Hi'), 0, 0, [], false)[2]).toBe(0)
		const missing = captureError(() =>
			compileJinjaStatements(scanJinjaTokens('Hi'), 0, 0, ['endif'], false),
		)
		expect(isLearnError(missing) && missing.code).toBe('FORMAT')
	})

	it('compiles a set, a break, and a continue block', () => {
		expect(compileJinjaBlock(scanJinjaTokens('{% set turn = 1 %}x'), 1, 0, false)).toStrictEqual([
			{ statement: 'set', target: 'turn', value: { expression: 'literal', value: 1 } },
			6,
			1,
		])
		expect(compileJinjaBlock(scanJinjaTokens('{% break %}'), 1, 0, true)).toStrictEqual([
			{ statement: 'break' },
			3,
			0,
		])
		expect(compileJinjaBlock(scanJinjaTokens('{% continue %}'), 1, 0, true)[0]).toStrictEqual({
			statement: 'continue',
		})
		const outside = captureError(() =>
			compileJinjaBlock(scanJinjaTokens('{% continue %}'), 1, 0, false),
		)
		expect(isLearnError(outside) && outside.code).toBe('FORMAT')
	})

	it('compiles an elif as an alternate holding one if', () => {
		const [statement, , height] = compileJinjaIf(
			scanJinjaTokens('{% if a %}A{% elif b %}B{% else %}C{% endif %}'),
			2,
			0,
			false,
		)
		expect(height).toBe(2)
		expect(statement).toStrictEqual({
			statement: 'if',
			condition: { expression: 'name', name: 'a' },
			body: [{ statement: 'text', text: 'A' }],
			alternate: [
				{
					statement: 'if',
					condition: { expression: 'name', name: 'b' },
					body: [{ statement: 'text', text: 'B' }],
					alternate: [{ statement: 'text', text: 'C' }],
				},
			],
		})
	})

	it('compiles a for loop with its body', () => {
		expect(
			compileJinjaFor(scanJinjaTokens('{% for m in messages %}x{% endfor %}'), 2, 0)[0],
		).toStrictEqual({
			statement: 'for',
			target: 'm',
			sequence: { expression: 'name', name: 'messages' },
			body: [{ statement: 'text', text: 'x' }],
		})
	})

	it('compiles an inline if only where it is admitted', () => {
		const tokens = scanJinjaTokens("{{ 'a' if x else 'b' }}")
		expect(compileJinjaExpression(tokens, 1, 1, true)[0]).toStrictEqual({
			expression: 'conditional',
			condition: { expression: 'name', name: 'x' },
			consequent: { expression: 'literal', value: 'a' },
			alternate: { expression: 'literal', value: 'b' },
		})
		expect(compileJinjaExpression(tokens, 1, 1, false).slice(0, 2)).toStrictEqual([
			{ expression: 'literal', value: 'a' },
			2,
		])
	})

	it('compiles a chain left to right', () => {
		expect(
			compileJinjaChain(scanJinjaTokens("{{ 'a' ~ 'b' ~ 'c' }}"), 1, 1, ['~'], compileJinjaUnary),
		).toStrictEqual([
			{
				expression: 'binary',
				operator: '~',
				left: {
					expression: 'binary',
					operator: '~',
					left: { expression: 'literal', value: 'a' },
					right: { expression: 'literal', value: 'b' },
				},
				right: { expression: 'literal', value: 'c' },
			},
			6,
			2,
		])
	})

	it('compiles not over its operand, any number of times', () => {
		expect(compileJinjaNegation(scanJinjaTokens('{{ not not x }}'), 1, 1)[0]).toStrictEqual({
			expression: 'not',
			value: { expression: 'not', value: { expression: 'name', name: 'x' } },
		})
		expect(
			compileJinjaExpression(scanJinjaTokens('{{ not a == b }}'), 1, 1, true)[0],
		).toMatchObject({
			expression: 'not',
			value: { expression: 'binary', operator: '==' },
		})
	})

	it('compiles a comparison chain as the and of each pair', () => {
		const a = { expression: 'name', name: 'a' }
		const b = { expression: 'name', name: 'b' }
		const c = { expression: 'name', name: 'c' }
		expect(compileJinjaComparison(scanJinjaTokens('{{ a < b not in c }}'), 1, 1)[0]).toStrictEqual({
			expression: 'binary',
			operator: 'and',
			left: { expression: 'binary', operator: '<', left: a, right: b },
			right: { expression: 'binary', operator: 'not in', left: b, right: c },
		})
	})

	it('reads ~ before +, as Jinja does', () => {
		expect(compileJinjaSum(scanJinjaTokens("{{ 'a' + 'b' ~ 'c' }}"), 1, 1)[0]).toStrictEqual({
			expression: 'binary',
			operator: '+',
			left: { expression: 'literal', value: 'a' },
			right: {
				expression: 'binary',
				operator: '~',
				left: { expression: 'literal', value: 'b' },
				right: { expression: 'literal', value: 'c' },
			},
		})
	})

	it('compiles member reads, a call, a filter, and a negated test on one operand', () => {
		const message = {
			expression: 'member',
			object: { expression: 'name', name: 'message' },
			key: { expression: 'literal', value: 'content' },
		}
		expect(
			compileJinjaUnary(scanJinjaTokens("{{ message['content'] | trim() }}"), 1, 1)[0],
		).toStrictEqual({ expression: 'filter', name: 'trim', value: message })
		expect(
			compileJinjaUnary(scanJinjaTokens('{{ message.content is not none }}'), 1, 1)[0],
		).toStrictEqual({
			expression: 'not',
			value: { expression: 'test', name: 'none', value: message },
		})
		expect(compileJinjaUnary(scanJinjaTokens('{{ messages.0 }}'), 1, 1)[0]).toStrictEqual({
			expression: 'member',
			object: { expression: 'name', name: 'messages' },
			key: { expression: 'literal', value: 0 },
		})
		expect(compileJinjaUnary(scanJinjaTokens("{{ shout('Hi') }}"), 1, 1)[0]).toStrictEqual({
			expression: 'call',
			callee: { expression: 'name', name: 'shout' },
			arguments: [{ expression: 'literal', value: 'Hi' }],
		})
	})

	it('compiles literals, joined strings, and parentheses', () => {
		expect(compileJinjaPrimary(scanJinjaTokens(`{{ 'a' "b" }}`), 1, 1)).toStrictEqual([
			{ expression: 'literal', value: 'ab' },
			3,
			0,
		])
		expect(compileJinjaPrimary(scanJinjaTokens('{{ None }}'), 1, 1)[0]).toStrictEqual({
			expression: 'literal',
			value: null,
		})
		expect(compileJinjaPrimary(scanJinjaTokens('{{ (x) }}'), 1, 1).slice(0, 2)).toStrictEqual([
			{ expression: 'name', name: 'x' },
			4,
		])
	})

	it('compiles call arguments, a trailing comma included', () => {
		expect(
			compileJinjaArguments(scanJinjaTokens("{{ raise_exception('No', ) }}"), 2, 1),
		).toStrictEqual([[{ expression: 'literal', value: 'No' }], 6, 0])
		expect(compileJinjaArguments(scanJinjaTokens('{{ f() }}'), 2, 1)).toStrictEqual([[], 4, 0])
	})
})
