import type { ExpertCommand } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	computeActivationOffset,
	computeChannels,
	computeMemoryLayout,
	computeProjection,
	computeVisionLayout,
	CONTROL_SLOTS,
	InferError,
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
	createBlockContext,
	createContext,
	createEncoderOptions,
	createInertHost,
	matchesBits,
	readRegion,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	TINY_HYBRID_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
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
		expect(recorded.activeSlots).toStrictEqual([1, 4])
		expect(recorded.waits).toStrictEqual([CONTROL_SLOTS.done, CONTROL_SLOTS.done])
		expect(recorded.generations).toStrictEqual([1, 2])
		await executor.destroy()
		expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.stop)
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(3)
	})

	it('clamps active workers to available shares and runs unit(32) inline', async () => {
		const recorded: {
			activeSlots: number[]
			opcodes: number[]
		} = {
			activeSlots: [],
			opcodes: [],
		}
		const executor = new ThreadExecutor({
			size: 15,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 15)
			},
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 15 + 1)
				recorded.activeSlots.push(active)
				recorded.opcodes.push(Atomics.load(control, CONTROL_SLOTS.opcode))
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const hybrid = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			limit: 512,
			shared: true,
		})
		await executor.start(hybrid)
		// TINY_HYBRID_ARCHITECTURE has `delta.values = 16`, so `unit(count=1, rows=32)` is `total=32` -> inline (0 dispatches).
		executor.unit({ base: 0, stride: 128, width: 4, rows: 32, epsilon: 1e-5, count: 1 })
		expect(recorded.activeSlots).toStrictEqual([])
		// `TINY_HYBRID_ARCHITECTURE` has attention on `layer: 3` with `queries: 4` -> `shares = 4` -> `workerCount = 3`.
		executor.attend({ layer: 3, count: 1, past: 256 })
		expect(recorded.activeSlots).toStrictEqual([3])
		// Single-token `multiply` on `size = 15` requests `Math.ceil(15 / 2) = 8` shares -> `workerCount = 7` (< 15).
		executor.multiply({ ...MULTIPLY, count: 1, output: 12_000 })
		expect(recorded.activeSlots).toStrictEqual([3, 7])
		await executor.destroy()
	})

	it('drains active workers and latches fail-closed when the caller tail share throws', async () => {
		const trappingModule = new WebAssembly.Module(
			Uint8Array.from([
				0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
				// Type section: 1 func (9 x i32) -> ()
				0x01, 0x0d, 0x01, 0x60, 0x09, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00,
				// Import section: env.memory (shared, min=0, max=65536)
				0x02, 0x12, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02,
				0x03, 0x00, 0x80, 0x80, 0x04,
				// Function section: func 0 -> type 0
				0x03, 0x02, 0x01, 0x00,
				// Export section: "multiply" -> func 0
				0x07, 0x0c, 0x01, 0x08, 0x6d, 0x75, 0x6c, 0x74, 0x69, 0x70, 0x6c, 0x79, 0x00, 0x00,
				// Code section: unreachable
				0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b,
			]),
		)
		const observed = { settled: 0, waitCount: 0 }
		const poisoned = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 4)
			},
			wait: (control) => {
				observed.waitCount += 1
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
				observed.settled = active
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const context = { ...createContext({ shared: true }), module: trappingModule }
		await poisoned.start(context)
		const trapError = captureError(() => poisoned.multiply(MULTIPLY))
		expect(trapError).toMatchObject({ code: 'THREAD' })
		// Every active worker (4 of 5 shares) was drained through `wait` before the trap surfaced.
		expect(observed.waitCount).toBe(1)
		expect(observed.settled).toBe(4)
		// Subsequent calls reject immediately with the latched fault without dispatching workers.
		const followUp = captureError(() => poisoned.multiply(MULTIPLY))
		expect(followUp).toBe(trapError)
		expect(observed.waitCount).toBe(1)
		await poisoned.destroy()

		// Even if worker drain throws during caller trap unwinding, the caller fault still surfaces and latches.
		const masked = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 4)
			},
			wait: (control) => {
				observed.waitCount += 1
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
				Atomics.store(control, CONTROL_SLOTS.done, active)
				throw new Error('drain timeout')
			},
			destroy: async () => undefined,
		})
		await masked.start(context)
		const maskedError = captureError(() => masked.multiply(MULTIPLY))
		expect(maskedError).toMatchObject({ code: 'THREAD' })
		expect(observed.waitCount).toBe(2)
		expect(captureError(() => masked.multiply(MULTIPLY))).toBe(maskedError)
		await masked.destroy()
	})

	it('rethrows the latched fault from every inline-sized call and leaves shared memory bit-identical', async () => {
		const fault = new InferError('worker failed', { code: 'THREAD', context: { worker: 1 } })
		const observed = { waitCount: 0 }
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
			},
			wait: () => {
				observed.waitCount += 1
				throw fault
			},
			destroy: async () => undefined,
		})
		const context = createContext({ shared: true })
		await executor.start(context)
		// A tail-share multiply settles through the failing wait, which latches the fault.
		expect(captureError(() => executor.multiply(MULTIPLY))).toBe(fault)
		expect(observed.waitCount).toBe(1)
		const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
		const base = layout.activations
		const addition = { base: base + 5120, source: base + 9000, length: 2048 }
		const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
		expect(captureError(() => executor.add(addition))).toBe(fault)
		expect(captureError(() => executor.add({ ...addition, scale: 0.5 }))).toBe(fault)
		expect(
			captureError(() =>
				executor.rotate({
					base: base + 1024,
					stride: 64,
					heads: 4,
					head: 16,
					pairs: 4,
					interleaved: true,
					table: layout.quantized,
					count: 2,
				}),
			),
		).toBe(fault)
		expect(
			captureError(() =>
				executor.normalize({
					gain: layout.weights,
					source: base + 1024,
					target: base + 9000,
					rows: 4,
					width: 64,
					epsilon: 1e-5,
				}),
			),
		).toBe(fault)
		expect(
			captureError(() => executor.gate({ input: 0, output: 12_000, width: 160, count: 8 })),
		).toBe(fault)
		expect(captureError(() => executor.attend({ layer: 1, count: 1, past: 7 }))).toBe(fault)
		expect(
			captureError(() =>
				executor.unit({
					base: base + 1024,
					stride: 64,
					rows: 4,
					width: 16,
					epsilon: 1e-5,
					count: 2,
				}),
			),
		).toBe(fault)
		expect(observed.waitCount).toBe(1)
		expect(
			matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
		).toBe(true)
		await executor.destroy()
		expect(captureError(() => executor.add(addition))).toMatchObject({ code: 'DESTROYED' })
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
	})

	it('rethrows the latched fault before a quantized multiply rewrites the quantized region', async () => {
		const fault = new InferError('worker failed', { code: 'THREAD', context: { worker: 1 } })
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
			},
			wait: () => {
				throw fault
			},
			destroy: async () => undefined,
		})
		const { context, command } = createBlockContext('Q8_0', 5, { shared: true })
		await executor.start(context)
		expect(captureError(() => executor.multiply(command))).toBe(fault)
		const layout = computeMemoryLayout(context.architecture, context.limit)
		const inputs = command.count * command.columns
		const outputs = command.count * command.rows
		const quantized = (layout.weights - layout.quantized) / 4
		// Different input rows would change the quantized bytes if the call reached its quantizer.
		new Float32Array(context.memory.buffer).fill(
			0.75,
			layout.activations + command.input,
			layout.activations + command.input + inputs,
		)
		const quantizedBefore = readRegion(context.memory, layout.quantized / 4, quantized)
		const outputsBefore = readRegion(context.memory, layout.activations + command.output, outputs)
		expect(captureError(() => executor.multiply(command))).toBe(fault)
		expect(
			matchesBits(readRegion(context.memory, layout.quantized / 4, quantized), quantizedBefore),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(context.memory, layout.activations + command.output, outputs),
				outputsBefore,
			),
		).toBe(true)
		await executor.destroy()
	})

	it('rethrows the latched fault before an expert pass quantizes, writes its descriptor, or scatters', async () => {
		const fault = new InferError('worker failed', { code: 'THREAD', context: { worker: 2 } })
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
			},
			wait: () => {
				throw fault
			},
			destroy: async () => undefined,
		})
		const context = createContext({ architecture: TINY_MOE_ARCHITECTURE, limit: 8, shared: true })
		const layout = computeMemoryLayout(TINY_MOE_ARCHITECTURE, 8)
		const scratch = requireValue(layout.experts, 'the expert scratch')
		const ints = new Int32Array(context.memory.buffer)
		const floats = new Float32Array(context.memory.buffer)
		for (let index = 0; index < 8; index += 1) {
			ints[layout.activations + scratch.routes + index] = index % 4
			floats[layout.activations + scratch.weights + index] = ((index % 3) + 1) * 0.25
		}
		// Each expert holds 16 rows of one 34-byte Q8_0 block, or 32 rows of 16 F32 columns.
		const command: ExpertCommand = {
			gate: { offset: layout.weights, format: 'Q8_0', rows: 16, experts: 4, stride: 544 },
			up: { offset: layout.weights + 4096, format: 'Q8_0', rows: 16, experts: 4, stride: 544 },
			down: { offset: layout.weights + 8192, format: 'F32', rows: 32, experts: 4, stride: 2048 },
			input: layout.normed,
			routes: scratch.routes,
			scratch: scratch.scratch,
			output: scratch.output,
			weights: scratch.weights,
			target: layout.residual,
			dimension: 32,
			width: 16,
			active: 2,
			count: 4,
		}
		await executor.start(context)
		expect(captureError(() => executor.experts(command))).toBe(fault)
		// Different input rows would change the quantized bytes if the call reached its quantizer.
		floats.fill(
			0.5,
			layout.activations + layout.normed,
			layout.activations + layout.normed + command.count * command.dimension,
		)
		const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
		expect(captureError(() => executor.experts(command))).toBe(fault)
		expect(
			matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
		).toBe(true)
		await executor.destroy()
		expect(captureError(() => executor.experts(command))).toMatchObject({ code: 'DESTROYED' })
	})

	it('latches a worker fault that surfaces while a tail share settles, and rethrows it without waiting again', async () => {
		const fault = new InferError('worker failed', { code: 'THREAD', context: { worker: 1 } })
		const observed = { waitCount: 0 }
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
			},
			wait: () => {
				observed.waitCount += 1
				throw fault
			},
			destroy: async () => undefined,
		})
		const context = createContext({ shared: true })
		await executor.start(context)
		const raised = captureError(() => executor.multiply(MULTIPLY))
		expect(raised).toBe(fault)
		expect(raised).toMatchObject({ code: 'THREAD', context: { worker: 1 } })
		expect(observed.waitCount).toBe(1)
		expect(captureError(() => executor.multiply(MULTIPLY))).toBe(fault)
		const addition = { base: ACTIVATIONS, source: ACTIVATIONS + 4096, length: 64 }
		expect(captureError(() => executor.add(addition))).toBe(fault)
		expect(observed.waitCount).toBe(1)
		await executor.destroy()
	})

	it('latches a settle timeout from a workers-only dispatch, and rethrows it without waiting again', async () => {
		const timeout = new InferError('timed out', { code: 'THREAD', context: { done: 0, size: 4 } })
		const observed = { waitCount: 0 }
		const executor = new ThreadExecutor({
			size: 4,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
			},
			wait: () => {
				observed.waitCount += 1
				throw timeout
			},
			destroy: async () => undefined,
		})
		// 64 tokens of 576 columns pass the parallel quantizer's thresholds, which run on workers alone.
		const { context, command } = createBlockContext('Q8_0', 64, { shared: true })
		await executor.start(context)
		const raised = captureError(() => executor.multiply(command))
		expect(raised).toBe(timeout)
		expect(raised).toMatchObject({ code: 'THREAD', context: { done: 0, size: 4 } })
		expect(observed.waitCount).toBe(1)
		expect(captureError(() => executor.multiply(command))).toBe(timeout)
		const { activations } = computeMemoryLayout(context.architecture, context.limit)
		const addition = { base: activations, source: activations + 4096, length: 64 }
		expect(captureError(() => executor.add(addition))).toBe(timeout)
		expect(observed.waitCount).toBe(1)
		await executor.destroy()
	})
})
