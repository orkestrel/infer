import type { AttendCommand, MultiplyCommand } from '@src/core'
import { createRecorder } from '@orkestrel/test'
import { computeActivationOffset, computeProjection, SerialExecutor } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	computeRelativeError,
	createContext,
	createInertHost,
	createMemory,
	executeForward,
	fillMemory,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	SMOLLM_ARCHITECTURE,
	TEST_ARCHITECTURE,
} from './setup.js'

describe('kernel fixtures', () => {
	it('sizes a memory for the weights, the cache, and every activation row', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const rows = computeProjection(TEST_ARCHITECTURE) + 3 * 64 + 3 * 160
		const needed = (computeActivationOffset(TEST_ARCHITECTURE, 8) + 8 * rows) * 4
		expect(memory.buffer.byteLength).toBeGreaterThanOrEqual(needed)
		expect(memory.buffer.byteLength - needed).toBeLessThan(65536)
		expect(createMemory(TEST_ARCHITECTURE, 8, true).buffer).toBeInstanceOf(SharedArrayBuffer)
	})

	it('fills the same values for the same seed and other values for another', () => {
		const first = createMemory(TEST_ARCHITECTURE, 8, false)
		const second = createMemory(TEST_ARCHITECTURE, 8, false)
		const third = createMemory(TEST_ARCHITECTURE, 8, false)
		fillMemory(first, 3)
		fillMemory(second, 3)
		fillMemory(third, 4)
		const length = first.buffer.byteLength / 4
		expect(matchesBits(readRegion(first, 0, length), readRegion(second, 0, length))).toBe(true)
		expect(matchesBits(readRegion(first, 0, length), readRegion(third, 0, length))).toBe(false)
		const values = readRegion(first, 0, length)
		expect(values.every((value) => value >= -0.5 && value < 0.5)).toBe(true)
	})

	it('creates a context with a module unless told not to', () => {
		expect(createContext().module).toBeInstanceOf(WebAssembly.Module)
		expect(createContext({ compiled: false }).module).toBeUndefined()
		expect(createContext({ limit: 4, strict: false })).toMatchObject({ limit: 4, strict: false })
	})

	it('copies a region rather than viewing it', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const copy = readRegion(memory, 2, 3)
		new Float32Array(memory.buffer).set([1, 2, 3], 2)
		expect(copy).toStrictEqual(new Float32Array([0, 0, 0]))
		expect(readRegion(memory, 2, 3)).toStrictEqual(new Float32Array([1, 2, 3]))
	})

	it('measures relative L2 distance', () => {
		const expected = new Float32Array([3, 4])
		expect(computeRelativeError(expected, new Float32Array([3, 4]))).toBe(0)
		expect(computeRelativeError(expected, new Float32Array([0, 0]))).toBe(1)
		expect(computeRelativeError(expected, new Float32Array([3, 4.5]))).toBeCloseTo(0.1, 10)
		expect(computeRelativeError(expected, new Float32Array([3]))).toBeNaN()
	})

	it('compares bits, telling apart the zeros and matching a NaN', () => {
		expect(matchesBits(new Float32Array([1, 2]), new Float32Array([1, 2]))).toBe(true)
		expect(matchesBits(new Float32Array([0]), new Float32Array([-0]))).toBe(false)
		expect(matchesBits(new Float32Array([Number.NaN]), new Float32Array([Number.NaN]))).toBe(true)
		expect(matchesBits(new Float32Array([1]), new Float32Array([1, 2]))).toBe(false)
	})

	it('records the calls of an inert host', async () => {
		const fixture = createInertHost(2)
		const context = { ...createContext({ shared: true }), control: new SharedArrayBuffer(8) }
		await fixture.host.start(context)
		fixture.host.wait(new Int32Array(2), 0, 0, 10)
		await fixture.host.destroy()
		expect(fixture.host.size).toBe(2)
		expect(fixture.starts.calls).toStrictEqual([[context]])
		expect(fixture.destroys.count).toBe(1)
	})

	it('executes four multiplies and one attention pass per layer, all within the memory', async () => {
		const multiplies = createRecorder<readonly [MultiplyCommand]>()
		const passes = createRecorder<readonly [AttendCommand]>()
		executeForward(
			{
				shared: false,
				start: async () => undefined,
				multiply: multiplies.handler,
				attend: passes.handler,
				destroy: async () => undefined,
			},
			TEST_ARCHITECTURE,
			48,
			3,
			5,
		)
		expect(multiplies.count).toBe(8)
		expect(passes.calls).toStrictEqual([
			[{ layer: 0, count: 3, past: 5 }],
			[{ layer: 1, count: 3, past: 5 }],
		])
		const executor = new SerialExecutor()
		await executor.start(createContext())
		expect(() => executeForward(executor, TEST_ARCHITECTURE, 48, 48, 0)).not.toThrow()
		await executor.destroy()
	})

	it('holds shapes the layout admits', () => {
		expect(SMOLLM_ARCHITECTURE.dimension / SMOLLM_ARCHITECTURE.queries).toBe(64)
		for (const shape of MULTIPLY_SHAPES) {
			expect(shape.columns % 4).toBe(0)
			expect(shape.count).toBeLessThanOrEqual(48)
		}
	})
})
