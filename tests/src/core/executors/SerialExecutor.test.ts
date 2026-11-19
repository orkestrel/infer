import { captureError } from '@orkestrel/test'
import { computeActivationOffset, computeProjection, Kernel, SerialExecutor } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	computeRelativeError,
	createContext,
	matchesBits,
	readRegion,
	TEST_ARCHITECTURE,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = { weight: 0, rows: 37, columns: 64, input: 0, output: 4096, count: 37 }
const ATTEND = { layer: 1, count: 5, past: 7 }

describe('SerialExecutor', () => {
	it('needs no shared memory', () => {
		expect(new SerialExecutor().shared).toBe(false)
	})

	it('runs every row and item of a command, as a kernel over the whole range does', async () => {
		const context = createContext()
		const twin = createContext()
		const executor = new SerialExecutor()
		await executor.start(context)
		executor.multiply(MULTIPLY)
		executor.attend(ATTEND)
		const kernel = new Kernel(twin)
		kernel.multiply(MULTIPLY, 0, MULTIPLY.rows)
		kernel.attend(ATTEND, 0, ATTEND.count * TEST_ARCHITECTURE.queries)
		const products = 37 * 37
		const outputs = 5 * TEST_ARCHITECTURE.dimension
		expect(
			matchesBits(
				readRegion(context.memory, ACTIVATIONS + 4096, products),
				readRegion(twin.memory, ACTIVATIONS + 4096, products),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(context.memory, ATTENTION, outputs),
				readRegion(twin.memory, ATTENTION, outputs),
			),
		).toBe(true)
		await executor.destroy()
	})

	it('writes the same bits on two strict runs, and sits within 1e-4 of the reference', async () => {
		const first = createContext()
		const second = createContext()
		const reference = createContext({ compiled: false })
		for (const context of [first, second, reference]) {
			const executor = new SerialExecutor()
			await executor.start(context)
			executor.multiply(MULTIPLY)
			executor.attend(ATTEND)
			await executor.destroy()
		}
		const length = 5 * TEST_ARCHITECTURE.dimension
		const one = readRegion(first.memory, ATTENTION, length)
		const two = readRegion(second.memory, ATTENTION, length)
		const oracle = readRegion(reference.memory, ATTENTION, length)
		expect(matchesBits(one, two)).toBe(true)
		expect(computeRelativeError(oracle, one)).toBeLessThan(1e-4)
	})

	it('refuses a call before start and a second start', async () => {
		const executor = new SerialExecutor()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => executor.attend(ATTEND))).toMatchObject({ code: 'ARGUMENT' })
		await executor.start(createContext())
		await expect(executor.start(createContext())).rejects.toMatchObject({ code: 'ARGUMENT' })
		await executor.destroy()
	})

	it('refuses an aborted start and a context the kernels cannot run', async () => {
		const reason = new Error('stop')
		const executor = new SerialExecutor()
		await expect(executor.start(createContext(), AbortSignal.abort(reason))).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		await expect(executor.start({ ...createContext(), limit: -1 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses every call after destroy, and destroys twice without error', async () => {
		const executor = new SerialExecutor()
		await executor.start(createContext())
		await executor.destroy()
		await executor.destroy()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
		expect(captureError(() => executor.attend(ATTEND))).toMatchObject({ code: 'DESTROYED' })
		await expect(executor.start(createContext())).rejects.toMatchObject({ code: 'DESTROYED' })
	})
})
