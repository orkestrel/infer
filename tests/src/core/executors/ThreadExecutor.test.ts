import type { ExpertCommand, VisionContext } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	ATTEND_TILE,
	buildVisionTileArguments,
	compileKernel,
	computeActivationOffset,
	computeChannels,
	computeMemoryLayout,
	computeProjection,
	computeShare,
	computeVisionLayout,
	CONTROL_SLOTS,
	InferError,
	Kernel,
	KERNEL_PROGRAM,
	MEMORY_ALIGNMENT,
	MEMORY_PAGE,
	readExport,
	RING_FIELDS,
	RING_LIMIT,
	RING_SLOTS,
	RING_STRIDE,
	SerialExecutor,
	THREAD_OPCODES,
	THREAD_TIMEOUT,
	ThreadExecutor,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	attendReferenceRows,
	buildTinyProjector,
	computeRelativeError,
	createBlockContext,
	createContext,
	createEncoderOptions,
	createInertHost,
	createVisionContext,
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
const PROGRESS = CONTROL_SLOTS.arguments + RING_SLOTS.progress
const ARRIVED = CONTROL_SLOTS.arguments + RING_SLOTS.arrived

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

	it("runs the calling thread's tail tile-heads through its own attendTile before the host waits, and each worker's share after, to the bits of one whole attendTile call and within 1e-5 of the reference attention", async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const layout = computeVisionLayout(projector, 8)
		const length = 20 * projector.dimension
		const rows = Float32Array.from(
			{ length: 20 * 3 * projector.dimension },
			(_, at) => Math.sin(at) / 2,
		)
		const pages = Math.ceil(layout.weights / MEMORY_PAGE)
		const module = requireValue(compileKernel(true, true))
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
		const twin = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
		for (const target of [memory, twin]) {
			const view = new Float32Array(target.buffer)
			view.set(rows, layout.projected)
			view.fill(7, layout.attended, layout.attended + length)
		}
		const context: VisionContext = { memory, module, strict: true, projector, limit: 8 }
		const values = buildVisionTileArguments(context, { patches: 20 }, 0, 20)
		const reference = new WebAssembly.Instance(module, { env: { memory: twin } })
		readExport(reference, 'attendTile')(...values, 3, 4)
		const tail = readRegion(twin, layout.attended, length)
		readExport(reference, 'attendTile')(...values, 0, 4)
		const whole = readRegion(twin, layout.attended, length)
		const worker = new WebAssembly.Instance(module, { env: { memory } })
		const dispatched: number[][] = []
		const snapshots: Float32Array[] = []
		const executor = new ThreadExecutor({
			size: 3,
			start: async (_program, setup) => {
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 3)
			},
			wait: (control) => {
				const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 3 + 1)
				const bounds = Array.from({ length: workers + 1 }, (_, index) =>
					Atomics.load(control, CONTROL_SLOTS.bounds + index),
				)
				const arity = Atomics.load(control, CONTROL_SLOTS.arity)
				const loaded = Array.from({ length: arity }, (_, index) =>
					Atomics.load(control, CONTROL_SLOTS.arguments + index),
				)
				dispatched.push([Atomics.load(control, CONTROL_SLOTS.opcode), workers, ...bounds])
				snapshots.push(readRegion(memory, layout.attended, length))
				for (const index of bounds.slice(0, -1).keys()) {
					readExport(worker, 'attendTile')(...loaded, bounds[index], bounds[index + 1])
				}
				Atomics.store(control, CONTROL_SLOTS.done, workers)
			},
			destroy: async () => undefined,
		})
		onTestFinished(() => executor.destroy())
		await executor.start(context)
		executor.attend({ patches: 20 })
		expect(Math.ceil(20 / ATTEND_TILE) * projector.heads).toBe(4)
		expect(dispatched).toStrictEqual([[THREAD_OPCODES.attendTile, 3, 0, 1, 2, 3]])
		expect(tail.includes(7)).toBe(true)
		expect(tail.some((value) => value !== 7)).toBe(true)
		expect(matchesBits(requireValue(snapshots[0], 'the snapshot at the wait'), tail)).toBe(true)
		const attended = readRegion(memory, layout.attended, length)
		expect(matchesBits(attended, whole)).toBe(true)
		expect(
			computeRelativeError(
				attendReferenceRows(rows, projector.dimension, projector.dimension / projector.heads, true),
				attended,
			),
		).toBeLessThan(1e-5)
	})

	it("drains every active worker through the host wait when the calling thread's tail share traps, throws a THREAD fault, and latches it so a later call rethrows it without a dispatch", async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const layout = computeVisionLayout(projector, 8)
		const pages = Math.ceil(layout.weights / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
		const name = new TextEncoder().encode('attendTile')
		// One function of 14 i32 parameters, the 12 values and the share, which holds `unreachable`.
		const bytes = Uint8Array.of(
			...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
			...[0x01, 0x12, 0x01, 0x60, 0x0e, ...Array.from({ length: 14 }, () => 0x7f), 0x00],
			...[0x03, 0x02, 0x01, 0x00],
			...[0x07, 0x0e, 0x01, 0x0a, ...name, 0x00, 0x00],
			...[0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b],
		)
		const context: VisionContext = {
			memory,
			module: new WebAssembly.Module(bytes),
			strict: true,
			projector,
			limit: 8,
		}
		const controls: Int32Array[] = []
		const waits: number[] = []
		const executor = new ThreadExecutor({
			size: 3,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				controls.push(control)
				Atomics.store(control, CONTROL_SLOTS.ready, 3)
			},
			wait: (control) => {
				const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 3 + 1)
				waits.push(workers)
				Atomics.store(control, CONTROL_SLOTS.done, workers)
			},
			destroy: async () => undefined,
		})
		onTestFinished(() => executor.destroy())
		await executor.start(context)
		const control = requireValue(controls[0], 'the control buffer')
		const fault = captureError(() => executor.attend({ patches: 20 }))
		expect(fault).toMatchObject({ code: 'THREAD', context: { worker: -1 } })
		expect(waits).toStrictEqual([3])
		const generation = Atomics.load(control, CONTROL_SLOTS.generation)
		expect(captureError(() => executor.attend({ patches: 20 }))).toBe(fault)
		expect(waits).toStrictEqual([3])
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(generation)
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
		// Single-token small `multiply` (`columns = 64 <= 256`) on `size = 15` caps at 4 shares -> `workerCount = 3`.
		executor.multiply({ ...MULTIPLY, count: 1, output: 12_000 })
		expect(recorded.activeSlots).toStrictEqual([3, 3])
		await executor.destroy()
	})

	it('caps single-token multiply shares to 4 total threads for small work while keeping full shares for large work without altering resolveThreadSize', async () => {
		const recorded: number[] = []
		const executor = new ThreadExecutor({
			size: 15,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 15)
			},
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 15 + 1)
				recorded.push(active)
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const widePages = 320
		const memory = new WebAssembly.Memory({ initial: widePages, maximum: widePages, shared: true })
		const context = {
			...createContext({ shared: true }),
			memory,
		}
		await executor.start(context)
		// Small columns (<= 256) even with large row count caps at 4 total shares (3 workers + 1 caller).
		executor.multiply({
			...MULTIPLY,
			rows: 5000,
			stride: 5000,
			columns: 256,
			count: 1,
			output: 12_000,
		})
		// Small matrix area (<= 1_048_576) with columns > 256 caps at 4 total shares (3 workers + 1 caller).
		executor.multiply({
			...MULTIPLY,
			rows: 1024,
			stride: 1024,
			columns: 512,
			count: 1,
			output: 12_000,
		})
		// Large decode matrix (columns > 256 and rows * columns > 1_048_576) keeps full Math.ceil(15 / 2) = 8 shares (7 workers).
		executor.multiply({
			...MULTIPLY,
			rows: 3584,
			stride: 3584,
			columns: 1024,
			count: 1,
			output: 12_000,
		})
		expect(recorded).toStrictEqual([3, 3, 7])
		await executor.destroy()

		const smallRecorded: number[] = []
		const smallExecutor = new ThreadExecutor({
			size: 15,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 15)
			},
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 15 + 1)
				smallRecorded.push(active)
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const smallArch = {
			...TEST_ARCHITECTURE,
			dimension: 192,
			queries: 12,
			groups: 6,
			head: 16,
			rotary: 16,
			width: 512,
		}
		await smallExecutor.start(createContext({ shared: true, architecture: smallArch, limit: 384 }))
		smallExecutor.attend({ layer: 0, count: 1, past: 320 })
		expect(smallRecorded).toStrictEqual([3])
		await smallExecutor.destroy()

		const mediumRecorded: number[] = []
		const mediumExecutor = new ThreadExecutor({
			size: 15,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 15)
			},
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 15 + 1)
				mediumRecorded.push(active)
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const mediumArch = {
			...TEST_ARCHITECTURE,
			dimension: 384,
			queries: 24,
			groups: 12,
			head: 16,
			rotary: 16,
			width: 1024,
		}
		await mediumExecutor.start(
			createContext({ shared: true, architecture: mediumArch, limit: 512 }),
		)
		// 24 * 320 * 16 = 122_880 < 524_288 -> caps at 4 total shares (3 workers).
		mediumExecutor.attend({ layer: 0, count: 1, past: 320 })
		expect(mediumRecorded).toStrictEqual([3])
		await mediumExecutor.destroy()

		const largeRecorded: number[] = []
		const largeExecutor = new ThreadExecutor({
			size: 15,
			start: async (_program, setup) => {
				const control = new Int32Array(setup.control)
				Atomics.store(control, CONTROL_SLOTS.ready, 15)
			},
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 15 + 1)
				largeRecorded.push(active)
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		const largeArch = {
			...TEST_ARCHITECTURE,
			dimension: 2048,
			queries: 8,
			groups: 4,
			head: 256,
			rotary: 256,
			width: 4096,
		}
		await largeExecutor.start(createContext({ shared: true, architecture: largeArch, limit: 512 }))
		// 8 * 256 * 256 = 524_288 >= 524_288 -> keeps all 8 shares (7 workers on 8 query heads).
		largeExecutor.attend({ layer: 0, count: 1, past: 256 })
		expect(largeRecorded).toStrictEqual([7])
		await largeExecutor.destroy()
	})

	it('settles a full-pool multiply on a 6-worker host through wait to the bits of a serial executor', async () => {
		const context = createContext({ shared: true })
		const twin = createContext()
		const recorded: {
			instance?: WebAssembly.Instance
			actives: number[]
			spun: number[]
		} = {
			actives: [],
			spun: [],
		}
		const executor = new ThreadExecutor({
			size: 6,
			start: async (_program, setup) => {
				recorded.instance = new WebAssembly.Instance(
					requireValue(context.module, 'the compiled kernel'),
					{ env: { memory: context.memory, exp: Math.exp } },
				)
				Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 6)
			},
			// Runs every active worker's share on the calling thread, as each worker would, then counts
			// them all done.
			wait: (control) => {
				const active = Atomics.load(control, CONTROL_SLOTS.bounds + 6 + 1)
				const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
				const arity = Atomics.load(control, CONTROL_SLOTS.arity)
				const values = Array.from({ length: arity }, (_, slot) =>
					Atomics.load(control, CONTROL_SLOTS.arguments + slot),
				)
				const [name] = requireValue(
					Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
					'the opcode name',
				)
				const share = readExport(requireValue(recorded.instance, 'the worker instance'), name)
				for (let index = 0; index < active; index += 1) {
					share(
						...values,
						Atomics.load(control, CONTROL_SLOTS.bounds + index),
						Atomics.load(control, CONTROL_SLOTS.bounds + index + 1),
					)
				}
				recorded.actives.push(active)
				recorded.spun.push(Atomics.load(control, CONTROL_SLOTS.done))
				Atomics.store(control, CONTROL_SLOTS.done, active)
			},
			destroy: async () => undefined,
		})
		await executor.start(context)
		executor.multiply(MULTIPLY)
		const serial = new SerialExecutor()
		await serial.start(twin)
		serial.multiply(MULTIPLY)
		expect(recorded.actives).toStrictEqual([6])
		expect(recorded.spun).toStrictEqual([0])
		const products = MULTIPLY.count * MULTIPLY.stride
		expect(
			matchesBits(
				readRegion(context.memory, ACTIVATIONS + MULTIPLY.output, products),
				readRegion(twin.memory, ACTIVATIONS + MULTIPLY.output, products),
			),
		).toBe(true)
		await executor.destroy()
		await serial.destroy()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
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

	describe('fixed-arity dispatch, row commands, and the command ring', () => {
		const PROJECTOR = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const VISION = computeVisionLayout(PROJECTOR, 8)
		// The element offset of the page past the vision layout's weights, which holds 16384 floats.
		const FREE = VISION.weights / 4
		const COPY = {
			source: VISION.table,
			target: FREE,
			width: 64,
			count: 256,
			stride: 64,
			pitch: 64,
		}
		const BIAS = { bias: 4 * VISION.table, target: FREE, width: 64, count: 256 }
		const ACTIVATE = { target: FREE, length: 16_384 }
		const CENTER = {
			gain: 4 * VISION.table,
			bias: 4 * (VISION.table + 64),
			source: VISION.table + 1024,
			target: FREE,
			rows: 256,
			width: 64,
			epsilon: 1e-6,
		}

		it('maps every THREAD_OPCODES export but stop and ring to an arity the fixed-arity call covers, in the strict and the fast build', () => {
			const covered = new Set([1, 2, 3, 5, 6, 7, 8, 9, 12])
			const arities = [true, false].flatMap((strict) => {
				const context = createContext({ shared: true, strict })
				const instance = new WebAssembly.Instance(
					requireValue(context.module, 'the compiled kernel'),
					{ env: { memory: context.memory, exp: Math.exp } },
				)
				return Object.entries(THREAD_OPCODES)
					.filter(([, code]) => code !== THREAD_OPCODES.stop && code !== THREAD_OPCODES.ring)
					.map(([name]) => ({ strict, name, arity: readExport(instance, name).length - 2 }))
			})
			expect(arities).toHaveLength(2 * (Object.keys(THREAD_OPCODES).length - 2))
			expect(arities.filter(({ arity }) => !covered.has(arity))).toStrictEqual([])
		})

		it('evaluates the computeShare text KERNEL_PROGRAM inlines to the value of computeShare over a grid', () => {
			const body = requireValue(
				/function computeShare\(total, index, shares, band\) \{\s*return ([^\n]+)\n/u.exec(
					KERNEL_PROGRAM.source,
				)?.[1],
				'the inlined computeShare',
			)
			const inlined = new Function('total', 'index', 'shares', 'band', `return ${body}`)
			const grid = [1, 2, 7, 16, 37, 100, 1024, 16_385].flatMap((total) =>
				[1, 2, 3, 5, 16].flatMap((shares) =>
					[1, 2, 4, 16].flatMap((band) =>
						Array.from({ length: shares + 1 }, (_, index) => ({ total, index, shares, band })),
					),
				),
			)
			const mismatches = grid.filter(({ total, index, shares, band }) => {
				const value: unknown = Reflect.apply(inlined, undefined, [total, index, shares, band])
				return value !== computeShare(total, index, shares, band)
			})
			expect(grid.length).toBeGreaterThan(500)
			expect(mismatches).toStrictEqual([])
		})

		it('runs copy, bias, activate, and center on the calling thread when the context carries no module, to the bits of a serial executor', async () => {
			const fixture = createInertHost(2)
			const executor = new ThreadExecutor(fixture.host)
			const context = createVisionContext({ compiled: false })
			const twin = createVisionContext({ compiled: false })
			await executor.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			executor.copy(COPY)
			serial.copy(COPY)
			const copied = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.bias(BIAS)
			serial.bias(BIAS)
			const biased = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.activate(ACTIVATE)
			serial.activate(ACTIVATE)
			const activated = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.center(CENTER)
			serial.center(CENTER)
			const centered = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			expect([copied, biased, activated, centered]).toStrictEqual([true, true, true, true])
			expect(fixture.starts.count).toBe(0)
			await executor.destroy()
			await serial.destroy()
		})

		it('runs copy, bias, activate, and center below 16384 elements, and an overlapping copy of any size, on the calling thread with no dispatch, to the bits of a serial executor', async () => {
			const context = createVisionContext({ shared: true })
			const twin = createVisionContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			const overlapping = { ...COPY, source: FREE, target: FREE - 16 }
			const small = {
				copy: { ...COPY, count: 255 },
				bias: { ...BIAS, count: 16 },
				activate: { ...ACTIVATE, length: 1024 },
				center: { ...CENTER, rows: 16 },
			}
			executor.copy(small.copy)
			serial.copy(small.copy)
			const copied = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.bias(small.bias)
			serial.bias(small.bias)
			const biased = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.activate(small.activate)
			serial.activate(small.activate)
			const activated = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.center(small.center)
			serial.center(small.center)
			const centered = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.copy(overlapping)
			serial.copy(overlapping)
			const overlapped = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			const matches = [copied, biased, activated, centered, overlapped]
			expect(matches).toStrictEqual([true, true, true, true, true])
			expect(overlapping.count * overlapping.width).toBe(16_384)
			expect(record.waits).toStrictEqual([])
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(0)
			await serial.destroy()
		})

		it('dispatches copy, bias, activate, and center from 16384 elements through the single-command protocol, to the bits of a serial executor', async () => {
			const context = createVisionContext({ shared: true })
			const twin = createVisionContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			executor.copy(COPY)
			serial.copy(COPY)
			const copied = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.bias(BIAS)
			serial.bias(BIAS)
			const biased = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.activate(ACTIVATE)
			serial.activate(ACTIVATE)
			const activatedBits = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			executor.center(CENTER)
			serial.center(CENTER)
			const centered = matchesBits(
				readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
				readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
			)
			expect([copied, biased, activatedBits, centered]).toStrictEqual([true, true, true, true])
			expect(record.opcodes).toStrictEqual([
				THREAD_OPCODES.copy,
				THREAD_OPCODES.bias,
				THREAD_OPCODES.activate,
				THREAD_OPCODES.center,
			])
			expect(record.actives).toStrictEqual([4, 4, 4, 4])
			expect(record.waits).toStrictEqual(Array.from({ length: 4 }, () => CONTROL_SLOTS.done))
			const activated = requireValue(record.bounds[2], 'the activate bounds')
			expect(activated.filter((bound) => bound % MEMORY_ALIGNMENT !== 0)).toStrictEqual([])
			expect(activated).toStrictEqual([0, 3264, 6544, 9824, 13104])
			expect(requireValue(record.bounds[1], 'the bias bounds')).toStrictEqual([
				0, 51, 102, 153, 204,
			])
			await serial.destroy()
		})

		it('refuses a decoder activate, an unsafe or out-of-memory copy, a partial center overlap, and every row command after destroy', async () => {
			const decoder = new ThreadExecutor(createInertHost(2).host)
			await decoder.start(createContext({ shared: true }))
			expect(captureError(() => decoder.activate({ target: 0, length: 16 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			await decoder.destroy()
			const executor = new ThreadExecutor(createInertHost(2).host)
			const vision = createVisionContext({ shared: true })
			const end = vision.memory.buffer.byteLength / 4
			await executor.start(vision)
			expect(
				captureError(() => executor.copy({ ...COPY, source: FREE - 16, target: FREE })),
			).toMatchObject({ code: 'ARGUMENT' })
			expect(captureError(() => executor.copy({ ...COPY, target: end - 64 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			expect(captureError(() => executor.bias({ ...BIAS, target: end - 64 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			expect(
				captureError(() => executor.center({ ...CENTER, source: FREE, target: FREE + 8, rows: 4 })),
			).toMatchObject({ code: 'ARGUMENT' })
			await executor.destroy()
			const refusals = [
				captureError(() => executor.copy(COPY)),
				captureError(() => executor.bias(BIAS)),
				captureError(() => executor.activate(ACTIVATE)),
				captureError(() => executor.center(CENTER)),
				captureError(() => executor.defer()),
				captureError(() => executor.execute()),
			]
			expect(refusals).toMatchObject(Array.from({ length: 6 }, () => ({ code: 'DESTROYED' })))
		})

		it('opens no recording when the context carries no module, and executes an empty ring with no wake', async () => {
			const fixture = createInertHost(2)
			const plain = new ThreadExecutor(fixture.host)
			const context = createContext({ compiled: false })
			const twin = createContext({ compiled: false })
			await plain.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			plain.defer()
			plain.multiply(MULTIPLY)
			serial.multiply(MULTIPLY)
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
			plain.execute()
			expect(fixture.starts.count).toBe(0)
			await plain.destroy()
			await serial.destroy()
			const compiled = createContext({ shared: true })
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(compiled.module, 'the compiled kernel'),
				{ env: { memory: compiled.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(compiled)
			executor.defer()
			executor.defer()
			executor.execute()
			executor.execute()
			expect(record.waits).toStrictEqual([])
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(0)
		})

		it('records caller-only commands without running them, then runs them inline on execute with no wake, to the bits of a serial executor', async () => {
			const context = createContext({ shared: true })
			const twin = createContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
			const base = layout.activations
			const addition = { base: base + 5120, source: base + 9000, length: 2048 }
			const normalization = {
				gain: layout.weights,
				source: base + 1024,
				target: base + 9000,
				rows: 4,
				width: 64,
				epsilon: 1e-5,
			}
			const scaling = { base: base + 1024, stride: 64, rows: 4, width: 16, epsilon: 1e-5, count: 2 }
			const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
			executor.defer()
			executor.add(addition)
			executor.normalize(normalization)
			executor.unit(scaling)
			expect(
				matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
			).toBe(true)
			executor.execute()
			serial.add(addition)
			serial.normalize(normalization)
			serial.unit(scaling)
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
			expect(record.waits).toStrictEqual([])
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(0)
			await serial.destroy()
		})

		it('runs one recorded command through the single-command protocol, to the bits of a serial executor', async () => {
			const context = createContext({ shared: true })
			const twin = createContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			executor.defer()
			executor.multiply(MULTIPLY)
			expect(record.waits).toStrictEqual([])
			executor.execute()
			const serial = new SerialExecutor()
			await serial.start(twin)
			serial.multiply(MULTIPLY)
			expect(record.opcodes).toStrictEqual([THREAD_OPCODES.multiply])
			expect(record.waits).toStrictEqual([CONTROL_SLOTS.done])
			expect(record.actives).toStrictEqual([4])
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
			await serial.destroy()
		})

		it('publishes worker-only, caller-tail, and caller-only descriptors as one ring and runs them in order, to the bits of a serial executor', async () => {
			const { context, command } = createBlockContext('Q8_0', 64, { shared: true })
			const twin = createBlockContext('Q8_0', 64).context
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const small = { ...command, count: 5 }
			executor.defer()
			executor.multiply(command)
			// A second defer leaves the open ring as it is.
			executor.defer()
			executor.multiply(small)
			expect(record.waits).toStrictEqual([])
			executor.execute()
			const serial = new SerialExecutor()
			await serial.start(twin)
			serial.multiply(command)
			serial.multiply(small)
			const ring = requireValue(record.ring, 'the ring')
			const control = requireValue(record.control, 'the control buffer')
			const { rows } = command
			const opcodes = Array.from(
				{ length: 4 },
				(_, k) => ring[k * RING_STRIDE + RING_FIELDS.opcode] ?? 0,
			)
			const shares = Array.from(
				{ length: 4 },
				(_, k) => ring[k * RING_STRIDE + RING_FIELDS.shares] ?? 0,
			)
			const totals = Array.from(
				{ length: 4 },
				(_, k) => ring[k * RING_STRIDE + RING_FIELDS.total] ?? 0,
			)
			const bands = Array.from(
				{ length: 4 },
				(_, k) => ring[k * RING_STRIDE + RING_FIELDS.band] ?? 0,
			)
			expect(opcodes).toStrictEqual([
				THREAD_OPCODES.quantizeQ8_0Share,
				THREAD_OPCODES.multiplyQ8_0,
				THREAD_OPCODES.quantizeQ8_0Share,
				THREAD_OPCODES.multiplyQ8_0,
			])
			expect(shares).toStrictEqual([-4, 5, 1, 5])
			expect(totals).toStrictEqual([64, rows, 5, rows])
			expect(bands).toStrictEqual([1, 2, 1, 2])
			expect(new Set(record.opcodes)).toStrictEqual(new Set([THREAD_OPCODES.ring]))
			expect(new Set(record.lengths)).toStrictEqual(new Set([4]))
			expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.ring)
			expect(
				[
					RING_SLOTS.length,
					RING_SLOTS.participants,
					RING_SLOTS.spin,
					RING_SLOTS.abort,
					RING_SLOTS.sleepers,
					RING_SLOTS.progress,
					RING_SLOTS.arrived,
				].map((slot) => Atomics.load(control, CONTROL_SLOTS.arguments + slot)),
			).toStrictEqual([4, 5, 1, 0, 0, 4, 0])
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(1)
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
			await serial.destroy()
		})

		it('executes a full ring of RING_LIMIT commands and keeps recording, to the bits of a serial executor', async () => {
			const context = createContext({ shared: true })
			const twin = createContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const serial = new SerialExecutor()
			await serial.start(twin)
			const { activations } = computeMemoryLayout(TEST_ARCHITECTURE, 48)
			const addition = { base: activations + 5120, source: activations + 9000, length: 2048 }
			executor.defer()
			for (let pair = 0; pair < 35; pair += 1) {
				executor.gate(GATE)
				executor.add(addition)
				serial.gate(GATE)
				serial.add(addition)
			}
			expect(new Set(record.lengths)).toStrictEqual(new Set([RING_LIMIT]))
			executor.execute()
			expect(new Set(record.lengths)).toStrictEqual(new Set([RING_LIMIT, 70 - RING_LIMIT]))
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(2)
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
			await serial.destroy()
		})

		it('discards the open ring on a record-time refusal, so no recorded command runs and later commands run at once', async () => {
			const context = createContext({ shared: true })
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
			executor.defer()
			executor.gate(GATE)
			executor.multiply(MULTIPLY)
			expect(captureError(() => executor.multiply({ ...MULTIPLY, rows: 0 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			executor.execute()
			expect(record.waits).toStrictEqual([])
			expect(
				matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
			).toBe(true)
			executor.gate(GATE)
			expect(record.opcodes).toStrictEqual([THREAD_OPCODES.gate])
		})

		it('latches a THREAD fault when an inline-sized command traps on the calling thread, so a later call rethrows it without a dispatch', async () => {
			const name = new TextEncoder().encode('normalize')
			// One function of 10 i32 parameters, the 8 values and the share, which holds `unreachable`.
			const bytes = Uint8Array.of(
				...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
				...[0x01, 0x0e, 0x01, 0x60, 0x0a, ...Array.from({ length: 10 }, () => 0x7f), 0x00],
				...[0x03, 0x02, 0x01, 0x00],
				...[0x07, 0x0d, 0x01, 0x09, ...name, 0x00, 0x00],
				...[0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b],
			)
			const waits: number[] = []
			const controls: Int32Array[] = []
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					controls.push(control)
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				wait: (control) => {
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					waits.push(workers)
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			const context = { ...createContext({ shared: true }), module: new WebAssembly.Module(bytes) }
			await executor.start(context)
			const control = requireValue(controls[0], 'the control buffer')
			const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
			const command = {
				gain: layout.weights,
				source: layout.activations + 1024,
				target: layout.activations + 9000,
				rows: 4,
				width: 64,
				epsilon: 1e-5,
			}
			expect(command.rows * command.width).toBeLessThan(16_384)
			const fault = captureError(() => executor.normalize(command))
			expect(fault).toBeInstanceOf(InferError)
			expect(fault).toMatchObject({
				code: 'THREAD',
				context: { worker: -1, name: 'RuntimeError' },
			})
			expect(captureError(() => executor.normalize(command))).toBe(fault)
			expect(captureError(() => executor.defer())).toBe(fault)
			expect(waits).toStrictEqual([])
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(0)
			await expect(executor.destroy()).resolves.toBeUndefined()
		})

		it('refuses a transposed multiply of an unknown runtime format with ARGUMENT before reading its block size, discarding the open ring so execute runs no command', async () => {
			const context = createContext({ shared: true })
			const waits: number[] = []
			const controls: Int32Array[] = []
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					controls.push(control)
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				wait: (control, index) => {
					waits.push(index)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			const control = requireValue(controls[0], 'the control buffer')
			const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
			// The intersection keeps the command's declared type while the runtime value names no format.
			const unknown = Object.assign({}, MULTIPLY, { format: 'Q9_9' })
			executor.defer()
			executor.gate(GATE)
			executor.multiply(MULTIPLY)
			const fault = captureError(() => executor.multiplyTranspose(unknown))
			expect(fault).toBeInstanceOf(InferError)
			expect(fault).toMatchObject({ code: 'ARGUMENT', context: { format: 'Q9_9' } })
			executor.execute()
			expect(waits).toStrictEqual([])
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(0)
			expect(
				matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
			).toBe(true)
		})

		it('executes the open ring before an expert pass, which then runs at once with recording closed', async () => {
			const context = createContext({ architecture: TINY_MOE_ARCHITECTURE, limit: 8, shared: true })
			const layout = computeMemoryLayout(TINY_MOE_ARCHITECTURE, 8)
			const scratch = requireValue(layout.experts, 'the expert scratch')
			const ints = new Int32Array(context.memory.buffer)
			const floats = new Float32Array(context.memory.buffer)
			for (let index = 0; index < 8; index += 1) {
				ints[layout.activations + scratch.routes + index] = index % 4
				floats[layout.activations + scratch.weights + index] = ((index % 3) + 1) * 0.25
			}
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
			const scaling = {
				base: layout.activations,
				stride: 64,
				rows: 4,
				width: 16,
				epsilon: 1e-5,
				count: 9,
			}
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			executor.defer()
			executor.unit(scaling)
			expect(record.opcodes).toStrictEqual([])
			executor.experts(command)
			expect(record.opcodes).toStrictEqual([
				THREAD_OPCODES.unit,
				THREAD_OPCODES.experts,
				THREAD_OPCODES.scatterExperts,
			])
			executor.unit(scaling)
			expect(record.opcodes).toStrictEqual([
				THREAD_OPCODES.unit,
				THREAD_OPCODES.experts,
				THREAD_OPCODES.scatterExperts,
				THREAD_OPCODES.unit,
			])
		})

		it('discards the open ring on destroy without running it', async () => {
			const context = createContext({ shared: true })
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
				opcodes: number[]
				actives: number[]
				bounds: number[][]
				lengths: number[]
			} = { waits: [], opcodes: [], actives: [], bounds: [], lengths: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				// Runs every worker share on the calling thread: a single command's shares from the
				// control slots, and a ring's worker shares of the command `progress` names.
				wait: (control, index) => {
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const workers = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					record.waits.push(index)
					record.opcodes.push(opcode)
					record.actives.push(workers)
					if (opcode === THREAD_OPCODES.ring) {
						const ring = requireValue(record.ring, 'the ring')
						const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
						const progress = Atomics.load(control, PROGRESS)
						record.lengths.push(length)
						if (index === PROGRESS && progress >= 0 && progress < length) {
							const base = progress * RING_STRIDE
							const raw = ring[base + RING_FIELDS.shares] ?? 0
							const shares = Math.abs(raw)
							const held = raw < 0 ? shares : shares - 1
							const named = ring[base + RING_FIELDS.opcode] ?? 0
							const [ringName] = requireValue(
								Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
								'the opcode name',
							)
							const ringShare = readExport(instance, ringName)
							const first = base + RING_FIELDS.arguments
							const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
							const total = ring[base + RING_FIELDS.total] ?? 0
							const band = ring[base + RING_FIELDS.band] ?? 1
							for (let worker = 0; worker < held; worker += 1) {
								ringShare(
									...ringValues,
									computeShare(total, worker, shares, band),
									computeShare(total, worker + 1, shares, band),
								)
							}
							if (Atomics.add(control, ARRIVED, held) + held === shares) {
								Atomics.store(control, ARRIVED, 0)
								Atomics.store(control, PROGRESS, progress + 1)
							}
						}
						Atomics.store(control, CONTROL_SLOTS.done, workers)
						return
					}
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const bounds = Array.from({ length: workers + 1 }, (_, worker) =>
						Atomics.load(control, CONTROL_SLOTS.bounds + worker),
					)
					record.bounds.push(bounds)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(instance, name)
					for (let worker = 0; worker < workers; worker += 1) {
						share(...values, bounds[worker] ?? 0, bounds[worker + 1] ?? 0)
					}
					Atomics.store(control, CONTROL_SLOTS.done, workers)
				},
				destroy: async () => undefined,
			})
			await executor.start(context)
			const before = readRegion(context.memory, 0, context.memory.buffer.byteLength / 4)
			executor.defer()
			executor.gate(GATE)
			executor.multiply(MULTIPLY)
			await executor.destroy()
			expect(record.waits).toStrictEqual([])
			expect(
				matchesBits(readRegion(context.memory, 0, context.memory.buffer.byteLength / 4), before),
			).toBe(true)
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.stop)
			expect(captureError(() => executor.execute())).toMatchObject({ code: 'DESTROYED' })
		})

		it('rethrows the latched fault from defer and execute without a dispatch', async () => {
			const fault = new InferError('worker failed', { code: 'THREAD', context: { worker: 1 } })
			const observed: { waitCount: number; control?: Int32Array } = { waitCount: 0 }
			const executor = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					observed.control = control
					Atomics.store(control, CONTROL_SLOTS.ready, 4)
				},
				wait: () => {
					observed.waitCount += 1
					throw fault
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(createContext({ shared: true }))
			expect(captureError(() => executor.multiply(MULTIPLY))).toBe(fault)
			const control = requireValue(observed.control, 'the control buffer')
			const generation = Atomics.load(control, CONTROL_SLOTS.generation)
			expect(captureError(() => executor.defer())).toBe(fault)
			expect(captureError(() => executor.execute())).toBe(fault)
			expect(captureError(() => executor.gate(GATE))).toBe(fault)
			expect(observed.waitCount).toBe(1)
			expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(generation)
		})

		it('resets the command ring timeout whenever command progress advances', async () => {
			const clock = { now: 0 }
			const realNow = performance.now
			Reflect.set(performance, 'now', () => clock.now)
			onTestFinished(() => {
				Reflect.set(performance, 'now', realNow)
			})
			const context = createVisionContext({ shared: true })
			const twin = createVisionContext()
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waits: number[]
			} = { waits: [] }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 5,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 5)
				},
				wait: (control, index) => {
					record.waits.push(index)
					if (index !== PROGRESS) {
						Atomics.store(control, CONTROL_SLOTS.done, 5)
						return
					}
					const ring = requireValue(record.ring, 'the ring')
					const length = Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.length)
					const progress = Atomics.load(control, PROGRESS)
					if (progress >= 0 && progress < length) {
						clock.now += 40_000
						const base = progress * RING_STRIDE
						const raw = ring[base + RING_FIELDS.shares] ?? 0
						const shares = Math.abs(raw)
						const held = raw < 0 ? shares : shares - 1
						const named = ring[base + RING_FIELDS.opcode] ?? 0
						const [ringName] = requireValue(
							Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
							'the opcode name',
						)
						const ringShare = readExport(instance, ringName)
						const first = base + RING_FIELDS.arguments
						const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
						const total = ring[base + RING_FIELDS.total] ?? 0
						const band = ring[base + RING_FIELDS.band] ?? 1
						for (let worker = 0; worker < held; worker += 1) {
							ringShare(
								...ringValues,
								computeShare(total, worker, shares, band),
								computeShare(total, worker + 1, shares, band),
							)
						}
						if (Atomics.add(control, ARRIVED, held) + held === shares) {
							Atomics.store(control, ARRIVED, 0)
							Atomics.store(control, PROGRESS, progress + 1)
						}
					}
				},
				destroy: async () => undefined,
			})
			const serial = new SerialExecutor()
			onTestFinished(async () => {
				await executor.destroy()
				await serial.destroy()
			})
			await executor.start(context)
			await serial.start(twin)
			executor.defer()
			executor.copy(COPY)
			executor.bias(BIAS)
			executor.activate(ACTIVATE)
			executor.execute()
			serial.copy(COPY)
			serial.bias(BIAS)
			serial.activate(ACTIVATE)
			expect(clock.now).toBe(120_000)
			expect(clock.now).toBeGreaterThan(THREAD_TIMEOUT)
			expect(record.waits).toStrictEqual([PROGRESS, PROGRESS, PROGRESS])
			expect(
				matchesBits(
					readRegion(context.memory, 0, context.memory.buffer.byteLength / 4),
					readRegion(twin.memory, 0, twin.memory.buffer.byteLength / 4),
				),
			).toBe(true)
		})

		it('throws and latches THREAD when command ring progress stalls past THREAD_TIMEOUT', async () => {
			const clock = { now: 0 }
			const realNow = performance.now
			Reflect.set(performance, 'now', () => clock.now)
			onTestFinished(() => {
				Reflect.set(performance, 'now', realNow)
			})
			const context = createVisionContext({ shared: true })
			const record: {
				control?: Int32Array
				ring?: Int32Array | undefined
				waitCount: number
			} = { waitCount: 0 }
			const instance = new WebAssembly.Instance(
				requireValue(context.module, 'the compiled kernel'),
				{ env: { memory: context.memory, exp: Math.exp } },
			)
			const executor = new ThreadExecutor({
				size: 5,
				start: async (_program, setup) => {
					const control = new Int32Array(setup.control)
					const ring: unknown = Reflect.get(setup, 'ring')
					record.control = control
					record.ring = ring instanceof SharedArrayBuffer ? new Int32Array(ring) : undefined
					Atomics.store(control, CONTROL_SLOTS.ready, 5)
				},
				wait: (control, index) => {
					record.waitCount += 1
					if (index !== PROGRESS) return
					const progress = Atomics.load(control, PROGRESS)
					if (progress === 1) {
						clock.now += THREAD_TIMEOUT
						return
					}
					const ring = requireValue(record.ring, 'the ring')
					clock.now += 40_000
					const base = progress * RING_STRIDE
					const raw = ring[base + RING_FIELDS.shares] ?? 0
					const shares = Math.abs(raw)
					const held = raw < 0 ? shares : shares - 1
					const named = ring[base + RING_FIELDS.opcode] ?? 0
					const [ringName] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === named),
						'the opcode name',
					)
					const ringShare = readExport(instance, ringName)
					const first = base + RING_FIELDS.arguments
					const ringValues = Array.from(ring.subarray(first, first + ringShare.length - 2))
					const total = ring[base + RING_FIELDS.total] ?? 0
					const band = ring[base + RING_FIELDS.band] ?? 1
					for (let worker = 0; worker < held; worker += 1) {
						ringShare(
							...ringValues,
							computeShare(total, worker, shares, band),
							computeShare(total, worker + 1, shares, band),
						)
					}
					if (Atomics.add(control, ARRIVED, held) + held === shares) {
						Atomics.store(control, ARRIVED, 0)
						Atomics.store(control, PROGRESS, progress + 1)
					}
				},
				destroy: async () => undefined,
			})
			onTestFinished(() => executor.destroy())
			await executor.start(context)
			executor.defer()
			executor.copy(COPY)
			executor.bias(BIAS)
			executor.activate(ACTIVATE)
			const raised = captureError(() => executor.execute())
			expect(raised).toBeInstanceOf(InferError)
			expect(raised).toMatchObject({
				code: 'THREAD',
				context: { progress: 1, length: 3 },
			})
			const control = requireValue(record.control, 'the control buffer')
			expect(Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.abort)).toBe(1)
			expect(Atomics.load(control, PROGRESS)).toBe(-1)
			const waitsAfterTimeout = record.waitCount
			expect(captureError(() => executor.defer())).toBe(raised)
			expect(captureError(() => executor.execute())).toBe(raised)
			expect(record.waitCount).toBe(waitsAfterTimeout)
		})
	})

	it.each([64, 16_384] as const)(
		'runs modulate to the bits of SerialExecutor at length %s',
		async (length) => {
			const limit = 1024
			const threadCtx = createContext({ shared: true, limit })
			const serialCtx = createContext({ shared: false, limit })
			const layout = computeMemoryLayout(TEST_ARCHITECTURE, limit)
			const target = 0
			const gate = length
			for (const memory of [threadCtx.memory, serialCtx.memory]) {
				const floats = new Float32Array(memory.buffer)
				for (let i = 0; i < length; i += 1) {
					floats[layout.activations + target + i] = Math.fround(((i % 19) - 9) * 0.2)
					floats[layout.activations + gate + i] = Math.fround(((i % 17) - 8) * 0.3)
				}
			}
			const recorded: { waitCount: number; instance?: WebAssembly.Instance } = { waitCount: 0 }
			const threadExec = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					recorded.instance = new WebAssembly.Instance(
						requireValue(threadCtx.module, 'the compiled kernel'),
						{ env: { memory: threadCtx.memory, exp: Math.exp } },
					)
					Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
				},
				wait: (control) => {
					recorded.waitCount += 1
					const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(requireValue(recorded.instance, 'the worker instance'), name)
					for (let worker = 0; worker < active; worker += 1) {
						share(
							...values,
							Atomics.load(control, CONTROL_SLOTS.bounds + worker),
							Atomics.load(control, CONTROL_SLOTS.bounds + worker + 1),
						)
					}
					Atomics.store(control, CONTROL_SLOTS.done, active)
				},
				destroy: async () => undefined,
			})
			const serialExec = new SerialExecutor()
			onTestFinished(async () => {
				await threadExec.destroy()
				await serialExec.destroy()
			})
			await threadExec.start(threadCtx)
			await serialExec.start(serialCtx)
			threadExec.modulate({ target, gate, length })
			serialExec.modulate({ target, gate, length })
			expect(recorded.waitCount).toBe(length < 16_384 ? 0 : 1)
			expect(
				matchesBits(
					readRegion(threadCtx.memory, layout.activations + target, length),
					readRegion(serialCtx.memory, layout.activations + target, length),
				),
			).toBe(true)
			expect(
				matchesBits(
					readRegion(threadCtx.memory, layout.activations + gate, length),
					readRegion(serialCtx.memory, layout.activations + gate, length),
				),
			).toBe(true)
		},
	)

	it.each([
		[64, 64, 0],
		[64, 68, 1],
	] as const)(
		'runs multiplyTranspose inline at %s x %s for slabs up to 4096 elements and dispatches larger slabs',
		async (rows, columns, expectedWaits) => {
			const limit = 1024
			const threadCtx = createContext({ shared: true, limit })
			const serialCtx = createContext({ shared: false, limit })
			const layout = computeMemoryLayout(TEST_ARCHITECTURE, limit)
			const input = 0
			const output = 256
			for (const memory of [threadCtx.memory, serialCtx.memory]) {
				const floats = new Float32Array(memory.buffer)
				for (let i = 0; i < rows * columns; i += 1) {
					floats[layout.weights / 4 + i] = Math.fround(((i % 13) - 6) * 0.1)
				}
				for (let r = 0; r < rows; r += 1) {
					floats[layout.activations + input + r] = Math.fround(((r % 7) - 3) * 0.25)
				}
			}
			const recorded: { waitCount: number; instance?: WebAssembly.Instance } = { waitCount: 0 }
			const threadExec = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					recorded.instance = new WebAssembly.Instance(
						requireValue(threadCtx.module, 'the compiled kernel'),
						{ env: { memory: threadCtx.memory, exp: Math.exp } },
					)
					Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
				},
				wait: (control) => {
					recorded.waitCount += 1
					const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(requireValue(recorded.instance, 'the worker instance'), name)
					for (let worker = 0; worker < active; worker += 1) {
						share(
							...values,
							Atomics.load(control, CONTROL_SLOTS.bounds + worker),
							Atomics.load(control, CONTROL_SLOTS.bounds + worker + 1),
						)
					}
					Atomics.store(control, CONTROL_SLOTS.done, active)
				},
				destroy: async () => undefined,
			})
			const serialExec = new SerialExecutor()
			onTestFinished(async () => {
				await threadExec.destroy()
				await serialExec.destroy()
			})
			await threadExec.start(threadCtx)
			await serialExec.start(serialCtx)
			const command = {
				weight: layout.weights,
				format: 'F32' as const,
				rows,
				columns,
				input,
				output,
				stride: columns,
				count: 1,
			}
			threadExec.multiplyTranspose(command)
			serialExec.multiplyTranspose(command)
			expect(recorded.waitCount).toBe(expectedWaits)
			expect(
				matchesBits(
					readRegion(threadCtx.memory, layout.activations + output, columns),
					readRegion(serialCtx.memory, layout.activations + output, columns),
				),
			).toBe(true)
		},
	)

	it.each([1, 4] as const)(
		'runs experts scatter inline at count %s for one token and dispatches scatterExperts across threads for multiple tokens',
		async (count) => {
			const limit = 8
			const threadCtx = createContext({
				architecture: TINY_MOE_ARCHITECTURE,
				limit,
				shared: true,
			})
			const serialCtx = createContext({
				architecture: TINY_MOE_ARCHITECTURE,
				limit,
				shared: false,
			})
			const layout = computeMemoryLayout(TINY_MOE_ARCHITECTURE, limit)
			const scratch = requireValue(layout.experts, 'the expert scratch')
			for (const memory of [threadCtx.memory, serialCtx.memory]) {
				const ints = new Int32Array(memory.buffer)
				const floats = new Float32Array(memory.buffer)
				for (let index = 0; index < count * 2; index += 1) {
					ints[layout.activations + scratch.routes + index] = index % 4
					floats[layout.activations + scratch.weights + index] = ((index % 3) + 1) * 0.25
				}
				for (let index = 0; index < count * 32; index += 1) {
					floats[layout.activations + layout.normed + index] = Math.fround(((index % 11) - 5) * 0.1)
				}
			}
			const recorded: { opcodes: number[]; instance?: WebAssembly.Instance } = { opcodes: [] }
			const threadExec = new ThreadExecutor({
				size: 4,
				start: async (_program, setup) => {
					recorded.instance = new WebAssembly.Instance(
						requireValue(threadCtx.module, 'the compiled kernel'),
						{ env: { memory: threadCtx.memory, exp: Math.exp } },
					)
					Atomics.store(new Int32Array(setup.control), CONTROL_SLOTS.ready, 4)
				},
				wait: (control) => {
					const active = Atomics.load(control, CONTROL_SLOTS.bounds + 4 + 1)
					const opcode = Atomics.load(control, CONTROL_SLOTS.opcode)
					recorded.opcodes.push(opcode)
					const arity = Atomics.load(control, CONTROL_SLOTS.arity)
					const values = Array.from({ length: arity }, (_, slot) =>
						Atomics.load(control, CONTROL_SLOTS.arguments + slot),
					)
					const [name] = requireValue(
						Object.entries(THREAD_OPCODES).find(([, code]) => code === opcode),
						'the opcode name',
					)
					const share = readExport(requireValue(recorded.instance, 'the worker instance'), name)
					for (let worker = 0; worker < active; worker += 1) {
						share(
							...values,
							Atomics.load(control, CONTROL_SLOTS.bounds + worker),
							Atomics.load(control, CONTROL_SLOTS.bounds + worker + 1),
						)
					}
					Atomics.store(control, CONTROL_SLOTS.done, active)
				},
				destroy: async () => undefined,
			})
			const serialExec = new SerialExecutor()
			onTestFinished(async () => {
				await threadExec.destroy()
				await serialExec.destroy()
			})
			await threadExec.start(threadCtx)
			await serialExec.start(serialCtx)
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
				count,
			}
			threadExec.experts(command)
			serialExec.experts(command)
			expect(recorded.opcodes).toStrictEqual(
				count === 1
					? [THREAD_OPCODES.experts]
					: [THREAD_OPCODES.experts, THREAD_OPCODES.scatterExperts],
			)
			expect(
				matchesBits(
					readRegion(threadCtx.memory, layout.activations + layout.residual, count * 32),
					readRegion(serialCtx.memory, layout.activations + layout.residual, count * 32),
				),
			).toBe(true)
		},
	)
})
