import { captureError, requireValue } from '@orkestrel/test'
import {
	compileKernel,
	computeActivationOffset,
	computeMemoryLayout,
	gateRows,
	Kernel,
	multiplyRows,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	createBlockContext,
	createContext,
	matchesBits,
	readRegion,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	TEST_WEIGHTS,
} from '../../../setup.js'

describe('Kernel', () => {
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
})
