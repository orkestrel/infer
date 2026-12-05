import { captureError, requireValue } from '@orkestrel/test'
import {
	computeActivationOffset,
	computeChannels,
	computeMemoryLayout,
	computeProjection,
	computeVisionLayout,
	CONTROL_SLOTS,
	Kernel,
	KERNEL_PROGRAM,
	SerialExecutor,
	THREAD_OPCODES,
	ThreadExecutor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	attendReferenceRows,
	buildTinyProjector,
	createContext,
	createEncoderOptions,
	createInertHost,
	matchesBits,
	readRegion,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	TINY_HYBRID_ARCHITECTURE,
	TINY_PROJECTORS,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = TEST_MULTIPLY
const ATTEND = { layer: 1, count: 5, past: 7 }
const GATE = { input: 0, output: 12_000, width: 160, count: 37 }

// The proofs that run real workers live beside each host face: tests/src/server/hosts and
// tests/src/browser/hosts. Here, an inert host drives the paths that never dispatch to a worker.
describe('ThreadExecutor', () => {
	it('needs a shared memory', () => {
		expect(new ThreadExecutor(createInertHost(2).host).shared).toBe(true)
	})

	it('refuses a host whose size is not a positive integer', () => {
		expect(captureError(() => new ThreadExecutor(createInertHost(0).host))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('starts the host with the context and a control buffer sized for its workers', async () => {
		const fixture = createInertHost(3)
		const executor = new ThreadExecutor(fixture.host)
		const context = createContext({ shared: true })
		await executor.start(context)
		const calls = fixture.starts.calls
		expect(calls.map(([program]) => program)).toStrictEqual([KERNEL_PROGRAM])
		expect(
			calls.map(([, started]) => Reflect.get(started, 'memory') === context.memory),
		).toStrictEqual([true])
		expect(
			calls.map(([, started]) => Reflect.get(started, 'module') === context.module),
		).toStrictEqual([true])
		expect(calls.map(([, started]) => started.control.byteLength)).toStrictEqual([
			(CONTROL_SLOTS.bounds + 2 * 3 + 3) * 4,
		])
		await executor.destroy()
		expect(fixture.destroys.count).toBe(1)
	})

	it('refuses a dispatch while not every worker is running', async () => {
		const executor = new ThreadExecutor(createInertHost(2).host)
		await executor.start(createContext({ shared: true }))
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({
			code: 'THREAD',
			context: { ready: 0, size: 2 },
		})
		expect(captureError(() => executor.attend(ATTEND))).toMatchObject({ code: 'THREAD' })
		expect(captureError(() => executor.gate(GATE))).toMatchObject({ code: 'THREAD' })
		await executor.destroy()
	})

	it("dispatches a delta block's convolution and delta rule beside a compiled module, refusing them while not every worker is running", async () => {
		const weight = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).weights
		const context = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			shared: true,
		})
		const before = readRegion(
			context.memory,
			0,
			computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).quantized / 4,
		)
		const executor = new ThreadExecutor(createInertHost(2).host)
		await executor.start(context)
		expect(captureError(() => executor.convolve({ layer: 0, weight, count: 3 }))).toMatchObject({
			code: 'THREAD',
			context: { ready: 0, size: 2 },
		})
		expect(captureError(() => executor.recur({ layer: 0, count: 3 }))).toMatchObject({
			code: 'THREAD',
			context: { ready: 0, size: 2 },
		})
		expect(matchesBits(readRegion(context.memory, 0, before.length), before)).toBe(true)
		expect(captureError(() => executor.recur({ layer: 3, count: 3 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		await executor.destroy()
		expect(captureError(() => executor.recur({ layer: 0, count: 3 }))).toMatchObject({
			code: 'DESTROYED',
		})
		expect(captureError(() => executor.convolve({ layer: 0, weight, count: 3 }))).toMatchObject({
			code: 'DESTROYED',
		})
	})

	it("runs a delta block's convolution and delta rule on the calling thread when the context carries no module", async () => {
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the tiny hybrid delta blocks')
		const weight = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).weights
		const fixture = createInertHost(2)
		const context = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			compiled: false,
		})
		const executor = new ThreadExecutor(fixture.host)
		await executor.start(context)
		executor.convolve({ layer: 0, weight, count: 3 })
		executor.recur({ layer: 0, count: 3 })
		const direct = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 8,
			compiled: false,
		})
		const kernel = new Kernel(direct)
		kernel.convolve({ layer: 0, weight, count: 3 }, 0, computeChannels(delta))
		kernel.recur({ layer: 0, count: 3 }, 0, delta.values)
		const end = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, 8).quantized / 4
		expect(fixture.starts.count).toBe(0)
		expect(matchesBits(readRegion(context.memory, 0, end), readRegion(direct.memory, 0, end))).toBe(
			true,
		)
		await executor.destroy()
	})

	it('refuses a compiled module over an unshared memory before starting the host', async () => {
		const fixture = createInertHost(2)
		const executor = new ThreadExecutor(fixture.host)
		await expect(executor.start(createContext({ shared: false }))).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		expect(fixture.starts.count).toBe(0)
	})

	it('runs the TypeScript reference on the calling thread when the context carries no module', async () => {
		const fixture = createInertHost(2)
		const executor = new ThreadExecutor(fixture.host)
		const context = createContext({ compiled: false })
		const twin = createContext({ compiled: false })
		await executor.start(context)
		executor.multiply(MULTIPLY)
		executor.attend(ATTEND)
		executor.gate(GATE)
		const serial = new SerialExecutor()
		await serial.start(twin)
		serial.multiply(MULTIPLY)
		serial.attend(ATTEND)
		serial.gate(GATE)
		expect(fixture.starts.count).toBe(0)
		const products = GATE.count * GATE.width
		expect(
			matchesBits(
				readRegion(context.memory, ACTIVATIONS + GATE.output, products),
				readRegion(twin.memory, ACTIVATIONS + GATE.output, products),
			),
		).toBe(true)
		const length = 5 * TEST_ARCHITECTURE.dimension
		expect(
			matchesBits(
				readRegion(context.memory, ATTENTION, length),
				readRegion(twin.memory, ATTENTION, length),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(context.memory, ACTIVATIONS + 4096, 37 * 37),
				readRegion(twin.memory, ACTIVATIONS + 4096, 37 * 37),
			),
		).toBe(true)
		await executor.destroy()
		await serial.destroy()
	})

	it("runs a vision attention pass over every patch's heads on the calling thread when the context carries no module, to the reference attention's bits", async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		const fixture = createInertHost(2)
		const executor = new ThreadExecutor(fixture.host)
		await executor.start(options.context)
		const layout = computeVisionLayout(projector, 8)
		const rows = Float32Array.from({ length: 12 * 48 }, (_, at) => Math.sin(at) / 2)
		new Float32Array(options.context.memory.buffer).set(rows, layout.projected)
		executor.attend({ patches: 12 })
		expect(fixture.starts.count).toBe(0)
		expect(
			matchesBits(
				readRegion(options.context.memory, layout.attended, 12 * 16),
				attendReferenceRows(rows, 16, 8, true),
			),
		).toBe(true)
		await executor.destroy()
		await options.executor.destroy()
	})

	it('refuses a call before start, a second start, and an aborted start', async () => {
		const executor = new ThreadExecutor(createInertHost(2).host)
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'ARGUMENT' })
		const reason = new Error('stop')
		await expect(
			executor.start(createContext({ shared: true }), AbortSignal.abort(reason)),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		await executor.start(createContext({ shared: true }))
		await expect(executor.start(createContext({ shared: true }))).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await executor.destroy()
	})

	it('refuses every call after destroy, and destroys the host once', async () => {
		const fixture = createInertHost(2)
		const executor = new ThreadExecutor(fixture.host)
		await executor.start(createContext({ shared: true }))
		await executor.destroy()
		await executor.destroy()
		expect(fixture.destroys.count).toBe(1)
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
		expect(captureError(() => executor.attend(ATTEND))).toMatchObject({ code: 'DESTROYED' })
		expect(captureError(() => executor.gate(GATE))).toMatchObject({ code: 'DESTROYED' })
		await expect(executor.start(createContext({ shared: true }))).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('publishes active worker count and settles on active completions before waking all workers on destroy', async () => {
		const recorded: {
			control?: Int32Array
			activeSlots: number[]
			waits: number[]
			generations: number[]
		} = {
			activeSlots: [],
			waits: [],
			generations: [],
		}
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				recorded.control = control
				Atomics.store(control, CONTROL_SLOTS.ready, 4)
			},
			wait: (control, index) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
				recorded.activeSlots.push(active)
				recorded.waits.push(index)
				recorded.generations.push(Atomics.load(control, CONTROL_SLOTS.generation))
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		await executor.start(createContext({ shared: true }))
		executor.multiply({ ...MULTIPLY, count: 1 })
		executor.multiply(MULTIPLY)
		const control = requireValue(recorded.control, 'the executor control slots')
		expect(recorded.activeSlots).toStrictEqual([2, 4])
		expect(recorded.waits).toStrictEqual([CONTROL_SLOTS.done, CONTROL_SLOTS.done])
		expect(recorded.generations).toStrictEqual([1, 2])
		await executor.destroy()
		expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.stop)
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(3)
	})
})
