import type { SchemaDocument } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	ACTIVATION_FORMATS,
	buildSchemaKey,
	buildAttendArguments,
	buildConvolveArguments,
	buildGateArguments,
	buildKernel,
	buildMultiplyArguments,
	buildQuantizeArguments,
	buildRecurArguments,
	compileSchemaGrammar,
	computeActivationBytes,
	computeChannels,
	computeDeltaProjection,
	computeMemoryLayout,
	convolveRows,
	emitBias,
	emitBlockMultiply,
	emitConvolve,
	emitCopy,
	emitGELU,
	emitLayerNorm,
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
	isInferError,
	multiplyBlockRows,
	quantizeQ8_0Row,
	quantizeQ8_KRow,
	computeDot,
	widenTensor,
	compileKernel,
	computeActivationOffset,
	computeProjection,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	Kernel,
	readExport,
	SCHEMA_GRAMMAR_CACHE,
	SchemaMask,
	Tokenizer,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	CHAT_BASE_TEMPLATE,
	computeGateReference,
	computeRelativeError,
	computeTransposeReference,
	countSequence,
	createContext,
	createTrackedTokenizer,
	encodeFixtureValues,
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
					'activate',
					'add',
					'attend',
					'attendTile',
					'bias',
					'center',
					'convolve',
					'copy',
					'decay',
					'experts',
					'exponentiate',
					'gate',
					'modulate',
					'multiply',
					'multiplyBF16',
					'multiplyQ4_K',
					'multiplyQ5_0',
					'multiplyQ6_K',
					'multiplyQ8_0',
					'multiplyTranspose',
					'multiplyTransposeBF16',
					'multiplyTransposeQ4_K',
					'multiplyTransposeQ5_0',
					'multiplyTransposeQ6_K',
					'multiplyTransposeQ8_0',
					'normalize',
					'quantizeQ8_0',
					'quantizeQ8_0Share',
					'quantizeQ8_K',
					'quantizeQ8_KShare',
					'recur',
					'rotate',
					'scatterExperts',
					'unit',
				])
				expect(imports).toStrictEqual(
					strict ? ['env.memory:memory'] : ['env.memory:memory', 'env.exp:function'],
				)
			}
		}
	})

	it('emits no relaxed SIMD instruction from the activate, bias, center, and copy emitters, and every build validates and exports them', () => {
		const bodies = [emitGELU(), emitBias(), emitLayerNorm(), emitCopy()]
		const sequences = [
			[0xfd, 0x85, 0x02],
			[0xfd, 0x93, 0x02],
		]
		const counts = sequences.flatMap((entry) => bodies.map((body) => countSequence(body, entry)))
		expect(counts).toStrictEqual([0, 0, 0, 0, 0, 0, 0, 0])
		expect(bodies.every((body) => body.length > 0)).toBe(true)
		for (const strict of [true, false]) {
			for (const shared of [true, false]) {
				expect(WebAssembly.validate(buildKernel(strict, shared))).toBe(true)
				const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared })
				const instance = new WebAssembly.Instance(requireValue(compileKernel(strict, shared)), {
					env: { memory, exp: Math.exp },
				})
				const names = ['activate', 'bias', 'center', 'copy']
				const kinds = names.map((name) => typeof readExport(instance, name))
				expect(kinds).toStrictEqual(['function', 'function', 'function', 'function'])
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

	it('returns the strict fixed-width module for the fast mode on a host that refuses relaxed SIMD', () => {
		const descriptor = requireValue(Object.getOwnPropertyDescriptor(WebAssembly, 'validate'))
		const validate = WebAssembly.validate
		onTestFinished(() => {
			Object.defineProperty(WebAssembly, 'validate', descriptor)
		})
		Object.defineProperty(WebAssembly, 'validate', {
			...descriptor,
			value: (bytes: BufferSource): boolean => {
				const view = ArrayBuffer.isView(bytes)
					? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
					: new Uint8Array(bytes)
				const relaxed = Array.from(view.keys()).some(
					(index) =>
						view[index] === 0xfd &&
						(view[index + 1] ?? 0) >= 0x80 &&
						(view[index + 1] ?? 0) <= 0x93 &&
						view[index + 2] === 0x02,
				)
				return !relaxed && validate.call(WebAssembly, bytes)
			},
		})
		expect(WebAssembly.validate(buildKernel(false, false))).toBe(false)
		expect(WebAssembly.validate(buildKernel(false, true))).toBe(false)
		expect(WebAssembly.validate(buildKernel(true, false))).toBe(true)
		expect(WebAssembly.validate(buildKernel(true, true))).toBe(true)
		for (const shared of [false, true]) {
			const module = requireValue(compileKernel(false, shared))
			const imports = WebAssembly.Module.imports(module).map(
				(entry) => `${entry.module}.${entry.name}:${entry.kind}`,
			)
			const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared })
			expect(imports).toStrictEqual(['env.memory:memory'])
			expect(() => new WebAssembly.Instance(module, { env: { memory } })).not.toThrow()
		}
	})

	it('validates the fast bytes first and the strict bytes second before it returns undefined', () => {
		const descriptor = requireValue(Object.getOwnPropertyDescriptor(WebAssembly, 'validate'))
		const lengths: number[] = []
		onTestFinished(() => {
			Object.defineProperty(WebAssembly, 'validate', descriptor)
		})
		Object.defineProperty(WebAssembly, 'validate', {
			...descriptor,
			value: (bytes: BufferSource): boolean => {
				lengths.push(bytes.byteLength)
				return false
			},
		})
		expect(compileKernel(false, false)).toBeUndefined()
		expect(lengths).toStrictEqual([
			buildKernel(false, false).length,
			buildKernel(true, false).length,
		])
	})

	it('validates the strict bytes once before it returns undefined', () => {
		const descriptor = requireValue(Object.getOwnPropertyDescriptor(WebAssembly, 'validate'))
		const lengths: number[] = []
		onTestFinished(() => {
			Object.defineProperty(WebAssembly, 'validate', descriptor)
		})
		Object.defineProperty(WebAssembly, 'validate', {
			...descriptor,
			value: (bytes: BufferSource): boolean => {
				lengths.push(bytes.byteLength)
				return false
			},
		})
		expect(compileKernel(true, false)).toBeUndefined()
		expect(lengths).toStrictEqual([buildKernel(true, false).length])
	})
})

describe('compilers exported exponential', () => {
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

describe('compilers WebAssembly multiply against the TypeScript reference', () => {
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

describe('compilers block multiplies against their TypeScript references', () => {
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

describe('compilers WebAssembly attention against the TypeScript reference', () => {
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

describe('compilers WebAssembly gate against the TypeScript reference', () => {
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
describe('compilers WebAssembly convolution and delta rule against their TypeScript references', () => {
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
		'runs the delta rule within the strict and fast bounds whole and on two share splits, at %s, strict %s',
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
			const snapshots = [[0, delta.values], ...heads].map((bounds) => {
				const context = createContext({ architecture, limit, strict })
				const instance = new WebAssembly.Instance(requireValue(context.module), {
					env: { memory: context.memory, exp: Math.exp },
				})
				for (const [index, stop] of bounds.slice(1).entries()) {
					readExport(instance, 'recur')(...values, bounds[index], stop)
				}
				return readRegion(context.memory, 0, end)
			})
			const whole = snapshots[0] ?? expected
			expect(
				snapshots.every((region) =>
					strict
						? matchesBits(region, expected)
						: computeRelativeError(expected, region) < 1e-5 && matchesBits(region, whole),
				),
			).toBe(true)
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

	it('runs the exports through a kernel whose context carries a module, matching one without', () => {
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
				const actual = requireValue(compiled)
				const reference = requireValue(plain)
				expect(
					strict ? matchesBits(actual, reference) : computeRelativeError(reference, actual) < 1e-5,
				).toBe(true)
			}
		}
	})
})

describe('compilers multiplyTranspose and fused WASM kernels', () => {
	it('computes multiplyTranspose accurately across F32, BF16, Q8_0, Q5_0, Q4_K, and Q6_K in both strict and fast modes', () => {
		const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
		const rows = 5
		const count = 4
		const stride = 8
		const dyOffset = 0
		const dxOffset = 64
		for (const format of ['F32', 'BF16'] as const) {
			for (const strict of [true, false]) {
				const context = createContext({
					architecture: BLOCK_ARCHITECTURE,
					limit: BLOCK_LIMIT,
					strict,
				})
				const kernel = new Kernel(context)
				const columns = 256
				const weights = Array.from(
					{ length: rows * columns },
					(_, index) => (((index * 17 + 3) % 29) - 14) * 0.05,
				)
				new Uint8Array(context.memory.buffer).set(
					encodeFixtureValues(weights, format),
					layout.weights,
				)
				const view = new Float32Array(context.memory.buffer)
				const initial = new Float32Array(count * columns)
				for (let index = 0; index < initial.length; index += 1) {
					initial[index] = Math.fround(((index % 11) - 5) * 0.03)
					view[layout.activations + dxOffset + index] = initial[index] ?? 0
				}
				const dy = new Float32Array(count * stride)
				for (let t = 0; t < count; t += 1) {
					for (let r = 0; r < rows; r += 1) {
						const val = Math.fround((((t * 7 + r * 3) % 9) - 4) * 0.1)
						dy[t * stride + r] = val
						view[layout.activations + dyOffset + t * stride + r] = val
					}
				}
				const { elements, bytes } = GGUF_BLOCKS[format]
				const rowBytes = (columns / elements) * bytes
				const widened = widenTensor(
					new Uint8Array(context.memory.buffer, layout.weights, rows * rowBytes),
					format,
				)
				const expected = computeTransposeReference(
					initial,
					dy,
					widened,
					rows,
					columns,
					count,
					stride,
				)
				kernel.multiplyTranspose(
					{
						weight: layout.weights,
						format,
						rows,
						columns,
						input: dyOffset,
						output: dxOffset,
						stride,
						count,
					},
					0,
					columns,
				)
				const actual = readRegion(context.memory, layout.activations + dxOffset, count * columns)
				expect(computeRelativeError(expected, actual)).toBeLessThan(1e-5)
			}
		}
		for (const format of ['Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const) {
			for (const strict of [true, false]) {
				const { context, command } = createBlockContext(format, count, { strict })
				const kernel = new Kernel(context)
				const columns = command.columns
				const view = new Float32Array(context.memory.buffer)
				const initial = new Float32Array(count * columns)
				for (let index = 0; index < initial.length; index += 1) {
					initial[index] = Math.fround(((index % 11) - 5) * 0.03)
					view[layout.activations + dxOffset + index] = initial[index] ?? 0
				}
				const dy = new Float32Array(count * stride)
				for (let t = 0; t < count; t += 1) {
					for (let r = 0; r < rows; r += 1) {
						const val = Math.fround((((t * 7 + r * 3) % 9) - 4) * 0.1)
						dy[t * stride + r] = val
						view[layout.activations + dyOffset + t * stride + r] = val
					}
				}
				const { elements, bytes } = GGUF_BLOCKS[format]
				const rowBytes = (columns / elements) * bytes
				const widened = widenTensor(
					new Uint8Array(context.memory.buffer, layout.weights, rows * rowBytes),
					format,
				)
				const expected = computeTransposeReference(
					initial,
					dy,
					widened,
					rows,
					columns,
					count,
					stride,
				)
				kernel.multiplyTranspose(
					{
						weight: layout.weights,
						format,
						rows,
						columns,
						input: dyOffset,
						output: dxOffset,
						stride,
						count,
					},
					0,
					columns,
				)
				const actual = readRegion(context.memory, layout.activations + dxOffset, count * columns)
				expect(computeRelativeError(expected, actual)).toBeLessThan(1e-5)
			}
		}
	})

	it('matches reference TypeScript kernels bit for bit for normalize, rotate, unit, decay, and add under strict mode (Claim S4-C13)', () => {
		const compiled = createContext({ strict: true })
		const plain = createContext({ strict: true, compiled: false })
		const wasmKernel = new Kernel(compiled)
		const tsKernel = new Kernel(plain)
		const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
		const base = layout.activations
		const normalizeCmd = {
			gain: layout.weights,
			source: base,
			target: base + 512,
			rows: 6,
			width: 32,
			epsilon: 1e-5,
		}
		wasmKernel.normalize(normalizeCmd, 0, 6)
		tsKernel.normalize(normalizeCmd, 0, 6)
		expect(
			matchesBits(
				readRegion(compiled.memory, base + 512, 6 * 32),
				readRegion(plain.memory, base + 512, 6 * 32),
			),
		).toBe(true)

		for (const ctx of [compiled, plain]) {
			const table = new Float64Array(ctx.memory.buffer, layout.quantized, 2 * 8)
			for (let index = 0; index < 8; index += 1) {
				const angle = (index + 1) * 0.25
				table[2 * index] = Math.cos(angle)
				table[2 * index + 1] = Math.sin(angle)
			}
		}
		for (const interleaved of [true, false]) {
			const rotateCmd = {
				base: base + 1024,
				stride: 64,
				heads: 4,
				head: 16,
				pairs: 4,
				interleaved,
				table: layout.quantized,
				count: 2,
			}
			wasmKernel.rotate(rotateCmd, 0, 8)
			tsKernel.rotate(rotateCmd, 0, 8)
			expect(
				matchesBits(
					readRegion(compiled.memory, base + 1024, 128),
					readRegion(plain.memory, base + 1024, 128),
				),
			).toBe(true)
		}

		const unitCmd = {
			base: base + 2048,
			stride: 64,
			rows: 4,
			width: 16,
			epsilon: 1e-6,
			count: 3,
		}
		wasmKernel.unit(unitCmd, 0, 12)
		tsKernel.unit(unitCmd, 0, 12)
		expect(
			matchesBits(
				readRegion(compiled.memory, base + 2048, 3 * 64),
				readRegion(plain.memory, base + 2048, 3 * 64),
			),
		).toBe(true)

		const decayCmd = {
			base: base + 3072,
			stride: 16,
			bias: layout.weights,
			factor: layout.weights + 64,
			values: 4,
			count: 3,
		}
		wasmKernel.decay(decayCmd, 0, 12)
		tsKernel.decay(decayCmd, 0, 12)
		expect(
			matchesBits(
				readRegion(compiled.memory, base + 3072, 3 * 16),
				readRegion(plain.memory, base + 3072, 3 * 16),
			),
		).toBe(true)

		const addCmd = { base: base + 4096, source: base + 4224, length: 37 }
		wasmKernel.add(addCmd, 0, 37)
		tsKernel.add(addCmd, 0, 37)
		expect(
			matchesBits(
				readRegion(compiled.memory, base + 4096, 37),
				readRegion(plain.memory, base + 4096, 37),
			),
		).toBe(true)
	})

	it(
		'matches strict block multiply in fast mode with 4x4 and 4x8 multi-row tiling and relaxed i8 dot across batch sizes',
		{ timeout: 15_000 },
		() => {
			const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
			for (const format of ['F32', 'BF16'] as const) {
				for (const count of [1, 5, 9]) {
					const strictCtx = createContext({
						architecture: BLOCK_ARCHITECTURE,
						limit: BLOCK_LIMIT,
						strict: true,
					})
					const fastCtx = createContext({
						architecture: BLOCK_ARCHITECTURE,
						limit: BLOCK_LIMIT,
						strict: false,
					})
					const rows = 9
					const columns = 256
					const encodedWeights = encodeFixtureValues(
						Array.from(
							{ length: rows * columns },
							(_, index) => (((index * 13 + 5) % 23) - 11) * 0.05,
						),
						format,
					)
					new Uint8Array(strictCtx.memory.buffer).set(encodedWeights, layout.weights)
					new Uint8Array(fastCtx.memory.buffer).set(encodedWeights, layout.weights)
					const cmd = {
						weight: layout.weights,
						format,
						rows,
						columns,
						input: 0,
						output: 4096,
						stride: rows,
						count,
					}
					const strictKernel = new Kernel(strictCtx)
					strictKernel.quantize(cmd)
					strictKernel.multiply(cmd, 0, rows)
					const fastKernel = new Kernel(fastCtx)
					fastKernel.quantize(cmd)
					fastKernel.multiply(cmd, 0, rows)
					expect(
						computeRelativeError(
							readRegion(strictCtx.memory, layout.activations + 4096, count * rows),
							readRegion(fastCtx.memory, layout.activations + 4096, count * rows),
						),
					).toBeLessThan(1e-5)
				}
			}
			for (const format of ['Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const) {
				for (const count of [1, 5, 9]) {
					const strictBlock = createBlockContext(format, count, { strict: true })
					const fastBlock = createBlockContext(format, count, { strict: false })
					const cmd = strictBlock.command
					const strictKernel = new Kernel(strictBlock.context)
					strictKernel.quantize(cmd)
					strictKernel.multiply(cmd, 0, cmd.rows)
					const fastKernel = new Kernel(fastBlock.context)
					fastKernel.quantize(cmd)
					fastKernel.multiply(cmd, 0, cmd.rows)
					expect(
						computeRelativeError(
							readRegion(
								strictBlock.context.memory,
								layout.activations + cmd.output,
								count * cmd.rows,
							),
							readRegion(
								fastBlock.context.memory,
								layout.activations + cmd.output,
								count * cmd.rows,
							),
						),
					).toBeLessThan(1e-5)
				}
			}
		},
	)
})

describe('compileSchemaGrammar', () => {
	it('compiles object, array, string, number, integer, boolean, null, const, enum, and anyOf schemas', () => {
		const schemas: ReadonlyArray<readonly [SchemaDocument, string]> = [
			[{ type: 'null' }, 'null'],
			[{ type: 'boolean' }, 'boolean'],
			[{ const: 'met' }, 'literal'],
			[{ enum: ['met', 'unmet'] }, 'enum'],
			[{ type: 'string', minLength: 1, maxLength: 8 }, 'string'],
			[{ type: 'integer', minimum: 1, maximum: 10 }, 'number'],
			[{ type: 'number', exclusiveMinimum: 0, maximum: 1 }, 'number'],
			[{ type: 'array', items: { type: 'boolean' }, minItems: 1, maxItems: 3 }, 'array'],
			[
				{
					type: 'object',
					properties: { ok: { type: 'boolean' } },
					required: ['ok'],
					additionalProperties: false,
				},
				'object',
			],
			[{ anyOf: [{ type: 'string' }, { type: 'null' }] }, 'union'],
			[{}, 'any'],
		]
		for (const [schema, expectedForm] of schemas) {
			const grammar = compileSchemaGrammar(schema)
			expect(grammar.nodes[grammar.root]?.form).toBe(expectedForm)
		}
	})

	it('refuses unsatisfiable and malformed schemas upfront with ARGUMENT', () => {
		const cyclic: Record<string, unknown> = { type: 'object' }
		cyclic['properties'] = { self: cyclic }
		const refused: readonly SchemaDocument[] = [
			{ type: 'string', enum: [] },
			{ type: 'string', enum: [1, 2] },
			{ type: 'string', const: 42 },
			{
				type: 'object',
				properties: { a: { type: 'boolean' } },
				required: ['a', 'missing'],
				additionalProperties: false,
			},
			{
				type: 'object',
				properties: { a: { type: 'string', enum: [] } },
				required: ['a'],
				additionalProperties: false,
			},
			{ type: 'integer', minimum: 5, maximum: 2 },
			{ type: 'integer', exclusiveMinimum: 1, exclusiveMaximum: 2 },
			{ type: 'number', minimum: 3, exclusiveMaximum: 3 },
			{ type: 'string', minLength: 5, maxLength: 2 },
			{ type: 'array', minItems: 2, maxItems: 1 },
			{ type: 'array', minItems: 1, items: { type: 'string', enum: [] } },
			{ anyOf: [] },
			{ anyOf: [{ type: 'string', enum: [] }] },
			{ not: {} },
			{ type: 'bogus' },
			{ type: 'number', minimum: Number.NaN },
			cyclic,
		]
		for (const schema of refused) {
			const error = captureError(() => compileSchemaGrammar(schema))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		}
	})

	it('compiles properties in the declared order and two orders to two grammars', () => {
		const forward: SchemaDocument = {
			type: 'object',
			properties: { vendor: { type: 'string' }, number: { type: 'string' } },
			required: ['vendor', 'number'],
			additionalProperties: false,
		}
		const reversed: SchemaDocument = {
			...forward,
			properties: { number: { type: 'string' }, vendor: { type: 'string' } },
		}
		const orders = [forward, reversed].flatMap((schema) =>
			[schema, { type: 'array', items: schema }].map((document) =>
				compileSchemaGrammar(document).nodes.flatMap((node) =>
					node.form === 'object' ? node.properties.map((property) => property.name) : [],
				),
			),
		)
		expect(orders).toStrictEqual([
			['vendor', 'number'],
			['vendor', 'number'],
			['number', 'vendor'],
			['number', 'vendor'],
		])
		expect(compileSchemaGrammar(reversed)).not.toBe(compileSchemaGrammar(forward))
	})

	it('lists the names no value satisfies on an open object alone and throws for a required one', () => {
		const schema = { type: 'object', properties: { gone: { not: {} }, kept: { type: 'null' } } }
		const lists = [
			schema,
			{ type: 'array', items: schema },
			{ ...schema, additionalProperties: false },
			{ type: 'object', properties: { kept: { type: 'null' } } },
		].map((document) =>
			compileSchemaGrammar(document).nodes.flatMap((node) =>
				node.form === 'object'
					? ['refused' in node, node.refused, Object.isFrozen(node.refused)]
					: [],
			),
		)
		expect(lists).toStrictEqual([
			[true, ['gone'], true],
			[true, ['gone'], true],
			[false, undefined, true],
			[false, undefined, true],
		])
		const error = captureError(() => compileSchemaGrammar({ ...schema, required: ['gone'] }))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})

	it('compiles an object literal in the key order its own schema writes', () => {
		const literals = [
			{ const: { unit: 'day', count: 3 } },
			{ const: { count: 3, unit: 'day' } },
			{ enum: [{ unit: 'week', count: 1 }] },
			{ enum: [{ count: 1, unit: 'week' }] },
			{ const: { a: 1, b: 2 }, enum: [{ b: 2, a: 1 }] },
		].map((schema) =>
			compileSchemaGrammar(schema).nodes.map((node) =>
				node.form === 'literal' ? new TextDecoder().decode(node.bytes) : node.form,
			),
		)
		expect(literals).toStrictEqual([
			['{"unit":"day","count":3}'],
			['{"count":3,"unit":"day"}'],
			['{"unit":"week","count":1}'],
			['{"count":1,"unit":"week"}'],
			['{"a":1,"b":2}'],
		])
	})

	it('caches canonical frozen grammars across keyword orders, avoids non-finite collisions, bounds LRU capacity, and shares SchemaMask entries', () => {
		const orderedA: SchemaDocument = {
			type: 'object',
			properties: {
				zeta: { type: 'integer', minimum: 1 },
				alpha: { type: 'boolean' },
			},
			required: ['alpha', 'zeta'],
			additionalProperties: false,
		}
		const orderedB: SchemaDocument = {
			additionalProperties: false,
			required: ['alpha', 'zeta'],
			properties: {
				zeta: { minimum: 1, type: 'integer' },
				alpha: { type: 'boolean' },
			},
			type: 'object',
		}
		const grammarA = compileSchemaGrammar(orderedA)
		const grammarB = compileSchemaGrammar(orderedB)
		expect(grammarB).toBe(grammarA)
		expect(Object.isFrozen(grammarA)).toBe(true)
		expect(Object.isFrozen(grammarA.nodes)).toBe(true)
		for (const node of grammarA.nodes) {
			expect(Object.isFrozen(node)).toBe(true)
		}
		const nestedUnion = compileSchemaGrammar({
			anyOf: [
				{
					type: 'object',
					properties: { ok: { type: 'boolean' } },
					required: ['ok'],
					additionalProperties: false,
				},
				{ type: 'array', items: { type: 'string' } },
			],
		})
		expect(Object.isFrozen(nestedUnion)).toBe(true)
		for (const node of nestedUnion.nodes) {
			expect(Object.isFrozen(node)).toBe(true)
		}

		// Non-finite numbers and undefined values never collide with null or empty records.
		expect(buildSchemaKey({ const: Number.NaN })).toBeUndefined()
		expect(buildSchemaKey({ const: undefined })).toBeUndefined()
		const nullLiteral = compileSchemaGrammar({ const: null })
		const nanLiteralError = captureError(() => compileSchemaGrammar({ const: Number.NaN }))
		expect(isInferError(nanLiteralError) && nanLiteralError.code).toBe('ARGUMENT')
		const emptyAny = compileSchemaGrammar({})
		const undefinedConstError = captureError(() => compileSchemaGrammar({ const: undefined }))
		expect(isInferError(undefinedConstError) && undefinedConstError.code).toBe('ARGUMENT')
		expect(emptyAny).not.toBe(nullLiteral)
		const enumNull = compileSchemaGrammar({ enum: [1, null] })
		const enumNan = compileSchemaGrammar({ enum: [1, Number.NaN] })
		expect(enumNan).not.toBe(enumNull)

		// LRU eviction caps the grammar cache at SCHEMA_GRAMMAR_CACHE while keeping MRU entries hot.
		const evictedKeySchema: SchemaDocument = { type: 'string', minLength: 901 }
		const firstGrammar = compileSchemaGrammar(evictedKeySchema)
		for (let i = 0; i < SCHEMA_GRAMMAR_CACHE; i += 1) {
			compileSchemaGrammar({ type: 'string', minLength: 1000 + i })
		}
		expect(compileSchemaGrammar(evictedKeySchema)).not.toBe(firstGrammar)

		// Separate calls with equivalent canonical schemas hit SchemaMask's shared WeakMap cache.
		const baseTokenizer = new Tokenizer({
			tokens: Array.from({ length: 256 }, (_, byte) => String.fromCharCode(byte)),
			types: Array.from({ length: 256 }, () => 1),
			merges: [],
			patterns: [],
			template: CHAT_BASE_TEMPLATE,
		})
		const byteCalls = { count: 0 }
		const tracked = createTrackedTokenizer(baseTokenizer, byteCalls)
		const freshA = compileSchemaGrammar({
			type: 'object',
			properties: { flag: { type: 'boolean' } },
			required: ['flag'],
			additionalProperties: false,
		})
		const freshB = compileSchemaGrammar({
			additionalProperties: false,
			required: ['flag'],
			properties: { flag: { type: 'boolean' } },
			type: 'object',
		})
		expect(freshB).toBe(freshA)
		const vocabulary = 256
		const maskA = new SchemaMask({
			grammar: freshA,
			tokenizer: tracked,
			vocabulary,
		})
		const forcedA = maskA.force(maskA.clear())
		const bitsA = Array.from(requireValue(maskA.bitset(maskA.clear(), vocabulary)))
		const bytesBeforeB = byteCalls.count
		const maskB = new SchemaMask({
			grammar: freshB,
			tokenizer: tracked,
			vocabulary,
		})
		expect(Array.from(requireValue(maskB.bitset(maskB.clear(), vocabulary)))).toStrictEqual(bitsA)
		expect(maskB.force(maskB.clear())).toStrictEqual(forcedA)
		expect(byteCalls.count).toBe(bytesBeforeB)
	})

	it('refuses unsupported schema-level constraint keywords with ARGUMENT while keeping property names named after them', () => {
		const keywords = [
			'pattern',
			'format',
			'multipleOf',
			'allOf',
			'$ref',
			'if',
			'then',
			'else',
			'dependentRequired',
			'minProperties',
			'contains',
			'unevaluatedProperties',
		] as const
		for (const keyword of keywords) {
			const error = captureError(() => compileSchemaGrammar({ type: 'string', [keyword]: true }))
			expect(error).toMatchObject({ code: 'ARGUMENT', context: { keyword } })
		}
		const withPropertyNamedThen = compileSchemaGrammar({
			type: 'object',
			properties: { then: { type: 'string' } },
			required: ['then'],
			additionalProperties: false,
		})
		expect(withPropertyNamedThen.nodes[withPropertyNamedThen.root]?.form).toBe('object')
	})

	it('compiles maxProperties and propertyNames.maxLength while refusing invalid or unsatisfiable bounds', () => {
		const bounded = compileSchemaGrammar({
			type: 'object',
			properties: { short: { type: 'string' }, tooLongOptional: { type: 'string' } },
			additionalProperties: { type: 'string' },
			maxProperties: 3,
			propertyNames: { maxLength: 6 },
		})
		const root = bounded.nodes[bounded.root]
		if (root?.form !== 'object') throw new Error('expected compiled object node')
		expect(root.max).toBe(3)
		expect(root.names).toStrictEqual({ max: 6 })
		expect(root.properties.map((prop) => prop.name)).toStrictEqual(['short'])
		expect(root.refused).toStrictEqual(['tooLongOptional'])
		expect(
			captureError(() =>
				compileSchemaGrammar({ type: 'object', propertyNames: { pattern: '^[a-z]+$' } }),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { keyword: 'propertyNames.pattern' } })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'object',
					properties: { a: { type: 'string' }, b: { type: 'string' } },
					required: ['a', 'b'],
					maxProperties: 1,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { unsatisfiable: true } })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'object',
					properties: { longKey: { type: 'string' } },
					required: ['longKey'],
					propertyNames: { maxLength: 3 },
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { unsatisfiable: true } })
	})

	it('compiles prefixItems tuples and refuses empty prefixItems or minItems past items: false', () => {
		const tuple = compileSchemaGrammar({
			type: 'array',
			items: { type: 'string' },
			prefixItems: [{ type: 'string' }, { enum: ['round', 'ceil'] }, { type: 'string' }],
			minItems: 3,
			maxItems: 3,
		})
		const root = tuple.nodes[tuple.root]
		expect(root).toMatchObject({
			form: 'array',
			min: 3,
			max: 3,
			prefix: [expect.any(Number), expect.any(Number), expect.any(Number)],
		})
		expect(
			captureError(() => compileSchemaGrammar({ type: 'array', prefixItems: [] })),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					prefixItems: [{ type: 'string' }],
					items: false,
					minItems: 2,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('compiles bounded string-array uniqueItems and refuses unbounded, non-string, or prefixItems forms', () => {
		const grammar = compileSchemaGrammar({
			type: 'array',
			items: { type: 'string', maxLength: 16 },
			maxItems: 12,
			uniqueItems: true,
		})
		expect(grammar.nodes[grammar.root]).toMatchObject({
			form: 'array',
			min: 0,
			max: 12,
			unique: true,
		})
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'string' },
					maxItems: 4,
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'string', maxLength: 4 },
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'number' },
					maxItems: 4,
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'string', maxLength: 4 },
					prefixItems: [{ type: 'string', maxLength: 4 }],
					maxItems: 4,
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'string', maxLength: 0 },
					minItems: 2,
					maxItems: 2,
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { unsatisfiable: true } })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'object',
					uniqueItems: true,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'array',
					items: { type: 'string', maxLength: 4 },
					maxItems: 2,
					uniqueItems: 'yes',
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('distributes whole-node type arrays without admitting null across enum or const', () => {
		const enumGrammar = compileSchemaGrammar({ type: ['string', 'null'], enum: ['a', 'b'] })
		expect(enumGrammar.nodes[enumGrammar.root]).toMatchObject({
			form: 'enum',
			values: [new TextEncoder().encode('"a"'), new TextEncoder().encode('"b"')],
		})
		const constGrammar = compileSchemaGrammar({ type: ['string', 'null'], const: 'a' })
		expect(constGrammar.nodes[constGrammar.root]).toMatchObject({
			form: 'literal',
			bytes: new TextEncoder().encode('"a"'),
		})
		const nullEnum = compileSchemaGrammar({ type: ['string', 'null'], enum: [null] })
		expect(nullEnum.nodes[nullEnum.root]).toMatchObject({
			form: 'literal',
			bytes: new TextEncoder().encode('null'),
		})
		const deduped = compileSchemaGrammar({ type: ['string', 'string'] })
		expect(deduped.nodes[deduped.root]?.form).toBe('string')
		const stringOrObject = compileSchemaGrammar({
			type: ['string', 'object'],
			required: ['a'],
			maxProperties: 0,
		})
		expect(stringOrObject.nodes[stringOrObject.root]?.form).toBe('string')
		const arrayOrNull = compileSchemaGrammar({
			type: ['array', 'null'],
			items: { type: 'string', maxLength: 3 },
			maxItems: 2,
			uniqueItems: true,
		})
		expect(arrayOrNull.nodes[arrayOrNull.root]?.form).toBe('union')
		const arrayOrObjectError = captureError(() =>
			compileSchemaGrammar({
				type: ['array', 'object'],
				items: { type: 'string', maxLength: 3 },
				maxItems: 2,
				uniqueItems: true,
			}),
		)
		expect(isInferError(arrayOrObjectError) && arrayOrObjectError.code).toBe('ARGUMENT')
		expect(isInferError(arrayOrObjectError) && arrayOrObjectError.context?.['unsatisfiable']).toBe(
			undefined,
		)
		const badLengthError = captureError(() =>
			compileSchemaGrammar({ type: ['string', 'null'], minLength: 5, maxLength: 2 }),
		)
		expect(isInferError(badLengthError) && badLengthError.code).toBe('ARGUMENT')
		expect(isInferError(badLengthError) && badLengthError.message).toContain(
			'minLength (5) exceeds maxLength (2)',
		)
		expect(
			captureError(() => compileSchemaGrammar({ type: ['string', 'null'], propertyNames: 'bad' })),
		).toMatchObject({ code: 'ARGUMENT' })
		const unionOverride = compileSchemaGrammar({
			type: ['string', 'null'],
			anyOf: [{ type: 'boolean' }],
		})
		expect(unionOverride.nodes[unionOverride.root]?.form).toBe('boolean')
		for (const badType of [[], [1], ['bogus']]) {
			const error = captureError(() => compileSchemaGrammar({ type: badType }))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		}
	})
})
