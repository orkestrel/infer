import { availableParallelism } from 'node:os'
import { captureError, requireValue, waitForCondition } from '@orkestrel/test'
import {
	compileKernel,
	computeActivationOffset,
	computeProjection,
	CONTROL_SLOTS,
	KERNEL_PROGRAM,
	SerialExecutor,
	THREAD_OPCODES,
	ThreadExecutor,
} from '@src/core'
import { NodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	BROKEN_PROGRAM,
	computeRelativeError,
	createContext,
	MALFORMED_PROGRAMS,
	matchesBits,
	readRegion,
	REFUSING_PROGRAM,
	SILENT_PROGRAM,
	SLOT_PROGRAM,
	TEST_ARCHITECTURE,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = { weight: 0, rows: 37, columns: 64, input: 0, output: 4096, count: 37 }
const ATTEND = { layer: 1, count: 5, past: 7 }
const PRODUCTS = 37 * 37
const OUTPUTS = 5 * TEST_ARCHITECTURE.dimension
// The gate reads and writes rows past every row the multiply and the attention pass write, so a
// fast run's gate reads the same inputs as the reference's.
const GATE = { input: 18_000, output: 30_000, width: 160, count: 37 }
const GATED = GATE.count * GATE.width

describe('NodeThreadHost', () => {
	it('sizes itself one below the processors, or as told', () => {
		expect(new NodeThreadHost().size).toBe(Math.max(1, availableParallelism() - 1))
		expect(new NodeThreadHost({ size: 2 }).size).toBe(2)
		expect(captureError(() => new NodeThreadHost({ size: 0 }))).toMatchObject({ code: 'ARGUMENT' })
	})

	it('runs strict shares on three workers to the bits of the serial executor', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)
		for (const executed of [executor, serial]) {
			executed.multiply(MULTIPLY)
			executed.attend(ATTEND)
			executed.multiply({ ...MULTIPLY, rows: 3, count: 2 })
			executed.gate(GATE)
			executed.gate({ ...GATE, width: 37, count: 3 })
		}
		const products = readRegion(threaded.memory, ACTIVATIONS + 4096, PRODUCTS)
		const outputs = readRegion(threaded.memory, ATTENTION, OUTPUTS)
		const gated = readRegion(threaded.memory, ACTIVATIONS + GATE.output, GATED)
		expect(matchesBits(products, readRegion(single.memory, ACTIVATIONS + 4096, PRODUCTS))).toBe(
			true,
		)
		expect(matchesBits(outputs, readRegion(single.memory, ATTENTION, OUTPUTS))).toBe(true)
		expect(matchesBits(gated, readRegion(single.memory, ACTIVATIONS + GATE.output, GATED))).toBe(
			true,
		)
		await serial.destroy()
	})

	it('runs fast gate shares on three workers to the bits of the TypeScript reference', async () => {
		const threaded = createContext({ strict: false, shared: true })
		const reference = createContext({ strict: false, compiled: false })
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(reference)
		executor.gate(GATE)
		serial.gate(GATE)
		const gated = readRegion(threaded.memory, ACTIVATIONS + GATE.output, GATED)
		expect(matchesBits(gated, readRegion(reference.memory, ACTIVATIONS + GATE.output, GATED))).toBe(
			true,
		)
		await serial.destroy()
	})

	it('runs fast shares on three workers within 1e-4 of the TypeScript reference', async () => {
		const threaded = createContext({ strict: false, shared: true })
		const reference = createContext({ strict: false, compiled: false })
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(reference)
		for (const executed of [executor, serial]) {
			executed.multiply(MULTIPLY)
			executed.attend(ATTEND)
		}
		expect(
			computeRelativeError(
				readRegion(reference.memory, ACTIVATIONS + 4096, PRODUCTS),
				readRegion(threaded.memory, ACTIVATIONS + 4096, PRODUCTS),
			),
		).toBeLessThan(1e-4)
		expect(
			computeRelativeError(
				readRegion(reference.memory, ATTENTION, OUTPUTS),
				readRegion(threaded.memory, ATTENTION, OUTPUTS),
			),
		).toBeLessThan(1e-4)
		await serial.destroy()
	})

	it('counts every worker ready on start and out again on stop', async () => {
		const host = new NodeThreadHost({ size: 2 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, {
			...createContext({ shared: true }),
			control: control.buffer,
		})
		expect(Atomics.load(control, CONTROL_SLOTS.ready)).toBe(2)
		Atomics.store(control, CONTROL_SLOTS.opcode, THREAD_OPCODES.stop)
		Atomics.add(control, CONTROL_SLOTS.generation, 1)
		Atomics.notify(control, CONTROL_SLOTS.generation)
		await waitForCondition(
			'both workers leave their command loop',
			() => Atomics.load(control, CONTROL_SLOTS.ready) === 0,
			{ budget: 10_000 },
		)
	})

	it('records a worker whose share traps in the fault slot, and still counts it done', async () => {
		const host = new NodeThreadHost({ size: 1 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 2) * 4))
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, {
			...createContext({ shared: true }),
			control: control.buffer,
		})
		const values = [0, 2 ** 31 - 64, 0, 1, 4, 1, 4]
		for (const [index, value] of values.entries()) {
			Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
		}
		Atomics.store(control, CONTROL_SLOTS.arity, values.length)
		Atomics.store(control, CONTROL_SLOTS.bounds, 0)
		Atomics.store(control, CONTROL_SLOTS.bounds + 1, 1)
		Atomics.store(control, CONTROL_SLOTS.opcode, THREAD_OPCODES.multiply)
		Atomics.add(control, CONTROL_SLOTS.generation, 1)
		Atomics.notify(control, CONTROL_SLOTS.generation)
		host.wait(control, CONTROL_SLOTS.done, 0, 10_000)
		expect(Atomics.load(control, CONTROL_SLOTS.done)).toBe(1)
		expect(Atomics.load(control, CONTROL_SLOTS.fault)).toBe(1)
	})

	it('blocks in wait until the slot changes or the timeout passes', () => {
		const host = new NodeThreadHost({ size: 1 })
		const control = new Int32Array(new SharedArrayBuffer(8))
		const started = performance.now()
		host.wait(control, 0, 0, 30)
		expect(performance.now() - started).toBeGreaterThanOrEqual(25)
		const changed = performance.now()
		host.wait(control, 0, 1, 5_000)
		expect(performance.now() - changed).toBeLessThan(1_000)
	})

	it('rejects with the THREAD code when a worker cannot link the module', async () => {
		const host = new NodeThreadHost({ size: 2 })
		onTestFinished(() => host.destroy())
		const context = {
			...createContext({ shared: true }),
			module: requireValue(compileKernel(true, false)),
			control: new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4),
		}
		await expect(host.start(KERNEL_PROGRAM, context)).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('failed to start'),
		})
	})

	it('rejects with the ABORT code when the caller aborts the start', async () => {
		const host = new NodeThreadHost({ size: 2 })
		onTestFinished(() => host.destroy())
		const context = {
			...createContext({ shared: true }),
			control: new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4),
		}
		const reason = new Error('stop')
		await expect(
			host.start(KERNEL_PROGRAM, context, AbortSignal.abort(reason)),
		).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		const controller = new AbortController()
		const pending = host.start(KERNEL_PROGRAM, context, controller.signal)
		controller.abort(reason)
		await expect(pending).rejects.toMatchObject({ code: 'ABORT', cause: reason })
	})

	it('refuses a second start and any start after destroy', async () => {
		const host = new NodeThreadHost({ size: 1 })
		const context = {
			...createContext({ shared: true }),
			control: new SharedArrayBuffer((CONTROL_SLOTS.bounds + 2) * 4),
		}
		await host.start(KERNEL_PROGRAM, context)
		await expect(host.start(KERNEL_PROGRAM, context)).rejects.toMatchObject({ code: 'ARGUMENT' })
		await host.destroy()
		await host.destroy()
		await expect(host.start(KERNEL_PROGRAM, context)).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('sizes its start bound from THREAD_TIMEOUT, or as told', () => {
		expect(captureError(() => new NodeThreadHost({ timeout: 0 }))).toMatchObject({
			code: 'ARGUMENT',
			context: { timeout: 0 },
		})
		expect(captureError(() => new NodeThreadHost({ timeout: 1.5 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(new NodeThreadHost({ size: 1, timeout: 250 }).size).toBe(1)
	})

	it('runs a caller program on every worker, which writes index * size + 1 into its slot', async () => {
		const host = new NodeThreadHost({ size: 3, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer(3 * 4))
		expect(Array.from(control)).toStrictEqual([0, 0, 0])
		await host.start(SLOT_PROGRAM, { control: control.buffer })
		expect(Array.from(control)).toStrictEqual([1, 4, 7])
		await expect(host.start(SLOT_PROGRAM, { control: control.buffer })).rejects.toMatchObject({
			code: 'ARGUMENT',
			message: expect.stringContaining('already started'),
		})
	})

	it('refuses a malformed program before it starts a worker, naming the fault', async () => {
		const host = new NodeThreadHost({ size: 2 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer(2 * 4))
		// A malformed program cannot be typed as a ThreadProgram, so each call goes through
		// Reflect.apply, as a JavaScript caller's would.
		for (const [value, fault] of MALFORMED_PROGRAMS) {
			await expect(
				Reflect.apply(host.start, host, [value, { control: control.buffer }]),
			).rejects.toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining(fault) })
		}
		// No refusal created a worker: the host still starts, and no slot was written before it.
		expect(Array.from(control)).toStrictEqual([0, 0])
		await host.start(SLOT_PROGRAM, { control: control.buffer })
		expect(Array.from(control)).toStrictEqual([1, 3])
	})

	it('rejects with the THREAD code when a program never reports ready within the start bound', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 200 })
		onTestFinished(() => host.destroy())
		const started = performance.now()
		await expect(
			host.start(SILENT_PROGRAM, { control: new SharedArrayBuffer(4) }),
		).rejects.toMatchObject({
			code: 'THREAD',
			context: { timeout: 200 },
			message: expect.stringContaining('within the start bound of 200 ms'),
		})
		expect(performance.now() - started).toBeGreaterThanOrEqual(150)
	})

	it('rejects with the ABORT code when the caller aborts a caller program mid-start', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const reason = new Error('stop')
		const controller = new AbortController()
		const pending = host.start(
			SILENT_PROGRAM,
			{ control: new SharedArrayBuffer(4) },
			controller.signal,
		)
		controller.abort(reason)
		await expect(pending).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		const fresh = new NodeThreadHost({ size: 1 })
		await expect(
			fresh.start(SLOT_PROGRAM, { control: new SharedArrayBuffer(4) }, AbortSignal.abort(reason)),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		await fresh.destroy()
	})

	it('rejects with the THREAD code when a caller program refuses or fails to load', async () => {
		const refusing = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const broken = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => refusing.destroy())
		onTestFinished(() => broken.destroy())
		await expect(
			refusing.start(REFUSING_PROGRAM, { control: new SharedArrayBuffer(4) }),
		).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('no features in worker'),
		})
		await expect(
			broken.start(BROKEN_PROGRAM, { control: new SharedArrayBuffer(4) }),
		).rejects.toMatchObject({ code: 'THREAD' })
	})

	it('stops its workers when the thread executor is destroyed', async () => {
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 2 }))
		await executor.start(createContext({ shared: true }))
		executor.multiply(MULTIPLY)
		executor.gate(GATE)
		await executor.destroy()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
		expect(captureError(() => executor.gate(GATE))).toMatchObject({ code: 'DESTROYED' })
	})
})
