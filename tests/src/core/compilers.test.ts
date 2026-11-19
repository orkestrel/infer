import { requireValue } from '@orkestrel/test'
import {
	buildAttendArguments,
	buildGateArguments,
	buildKernel,
	buildMultiplyArguments,
	compileKernel,
	computeActivationOffset,
	computeProjection,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	Kernel,
	readExport,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	computeGateReference,
	computeRelativeError,
	createContext,
	GATE_COMMANDS,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	TEST_ARCHITECTURE,
} from '../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const OUTPUT = 4096

describe('compileKernel', () => {
	it('compiles each mode and sharing with its imports and four exports', () => {
		for (const strict of [true, false]) {
			for (const shared of [true, false]) {
				const module = requireValue(compileKernel(strict, shared))
				const exports = WebAssembly.Module.exports(module).map((entry) => entry.name)
				const imports = WebAssembly.Module.imports(module).map(
					(entry) => `${entry.module}.${entry.name}:${entry.kind}`,
				)
				expect(exports.toSorted()).toStrictEqual(['attend', 'exponentiate', 'gate', 'multiply'])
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
	for (const strict of [true, false]) {
		for (const shape of MULTIPLY_SHAPES) {
			it(`sits within 1e-4 on ${shape.rows} by ${shape.columns} over ${shape.count} rows, strict ${strict}`, () => {
				const reference = createContext({ strict, compiled: false })
				const compiled = createContext({ strict })
				const command = { weight: 0, ...shape, input: 0, output: OUTPUT }
				new Kernel(reference).multiply(command, 0, shape.rows)
				new Kernel(compiled).multiply(command, 0, shape.rows)
				const length = shape.count * shape.rows
				const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, length)
				const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, length)
				expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
			})
		}
	}

	it('fails the bound when the reduction skips its last four columns', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		const command = { weight: 0, rows: 37, columns: 64, input: 0, output: OUTPUT, count: 37 }
		new Kernel(reference).multiply(command, 0, 37)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildMultiplyArguments(compiled, command).with(6, command.columns - 4)
		readExport(instance, 'multiply')(...values, 0, 37)
		const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		expect(computeRelativeError(expected, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the rows', () => {
		const whole = createContext()
		const split = createContext()
		const command = { weight: 0, rows: 37, columns: 64, input: 0, output: OUTPUT, count: 37 }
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
		const command = { weight: 0, rows: 160, columns: 64, input: 0, output: OUTPUT, count: 48 }
		new Kernel(first).multiply(command, 0, 160)
		new Kernel(second).multiply(command, 0, 160)
		expect(
			matchesBits(
				readRegion(first.memory, ACTIVATIONS + OUTPUT, 48 * 160),
				readRegion(second.memory, ACTIVATIONS + OUTPUT, 48 * 160),
			),
		).toBe(true)
	})
})

describe('the WebAssembly attention against the TypeScript reference', () => {
	const command = { layer: 1, count: 5, past: 7 }
	const total = command.count * TEST_ARCHITECTURE.queries
	const length = command.count * TEST_ARCHITECTURE.dimension

	for (const strict of [true, false]) {
		it(`sits within 1e-4 on 5 tokens after 7 cached, strict ${strict}`, () => {
			const reference = createContext({ strict, compiled: false })
			const compiled = createContext({ strict })
			new Kernel(reference).attend(command, 0, total)
			new Kernel(compiled).attend(command, 0, total)
			const expected = readRegion(reference.memory, ATTENTION, length)
			const actual = readRegion(compiled.memory, ATTENTION, length)
			expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
		})
	}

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
	for (const strict of [true, false]) {
		for (const gate of GATE_COMMANDS) {
			it(`writes the reference bits, within 1e-4 of the oracle, on ${gate.count} rows of ${gate.width}, strict ${strict}`, () => {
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
			})
		}
	}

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
