import { availableParallelism } from 'node:os'
import type { ExpertCommand } from '@src/core'
import { captureError, requireValue, waitForCondition, waitForDelay } from '@orkestrel/test'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import {
	buildGateArguments,
	compileKernel,
	computeActivationOffset,
	computeMemoryLayout,
	computeProjection,
	CONTROL_SLOTS,
	isInferError,
	KERNEL_PROGRAM,
	InferError,
	SerialExecutor,
	THREAD_OPCODES,
	THREAD_TIMEOUT,
	ThreadExecutor,
} from '@src/core'
import { NodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	BROKEN_PROGRAM,
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	computeRelativeError,
	createBlockContext,
	createContext,
	createProgramHost,
	EXITING_PROGRAM,
	FAULTING_PROGRAMS,
	MALFORMED_PROGRAMS,
	matchesBits,
	readRegion,
	readSlotRise,
	readTrap,
	REFUSING_PROGRAM,
	sendThreadCommand,
	sendTrapCommand,
	SERVING_PROGRAM,
	SILENT_PROGRAM,
	SILENT_TICKING_PROGRAM,
	SLOT_PROGRAM,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	THROWING_PROGRAM,
	TICK_WAIT,
	TICKING_PROGRAM,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = TEST_MULTIPLY
const ATTEND = { layer: 1, count: 5, past: 7 }
const PRODUCTS = 37 * 37
const OUTPUTS = 5 * TEST_ARCHITECTURE.dimension
// The gate reads and writes rows past every row the multiply and the attention pass write, so a
// fast run's gate reads the same inputs as the reference's.
const GATE = { input: 18_000, output: 30_000, width: 160, count: 37 }
const GATED = GATE.count * GATE.width
// The bound a wait blocked on a failed worker would otherwise sit out, in milliseconds: short
// enough that a wait the failure does not wake still ends inside the test's own timeout.
const FAULT_WAIT = 3_000

describe('NodeThreadHost', () => {
	it('sizes itself to one fewer than logical processors by default, or as told', () => {
		const logical = availableParallelism()
		const expected = Math.max(1, logical - 1)
		expect(new NodeThreadHost().size).toBe(expected)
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

	it('dispatches parallel quantizeQ8_0Share, multiplyTranspose, and fused normalize/rotate/unit/decay/add across three workers to serial bits', async () => {
		const threadedBlock = createBlockContext('Q8_0', 10, { strict: true, shared: true })
		const singleBlock = createBlockContext('Q8_0', 10, { strict: true, shared: true })
		const blockLayout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
		const blockExec = new ThreadExecutor(new NodeThreadHost({ size: 3 }))
		const blockSerial = new SerialExecutor()
		onTestFinished(() => blockExec.destroy())
		await blockExec.start(threadedBlock.context)
		await blockSerial.start(singleBlock.context)
		const qCmd = threadedBlock.command
		blockExec.multiply(qCmd)
		blockSerial.multiply(qCmd)
		expect(
			matchesBits(
				readRegion(
					threadedBlock.context.memory,
					blockLayout.activations + qCmd.output,
					qCmd.count * qCmd.rows,
				),
				readRegion(
					singleBlock.context.memory,
					blockLayout.activations + qCmd.output,
					qCmd.count * qCmd.rows,
				),
			),
		).toBe(true)
		const tCmd = {
			weight: blockLayout.weights,
			format: 'Q8_0' as const,
			rows: 5,
			columns: qCmd.columns,
			input: 0,
			output: 5000,
			stride: 8,
			count: 4,
		}
		blockExec.multiplyTranspose(tCmd)
		blockSerial.multiplyTranspose(tCmd)
		expect(
			matchesBits(
				readRegion(threadedBlock.context.memory, blockLayout.activations + 5000, 4 * qCmd.columns),
				readRegion(singleBlock.context.memory, blockLayout.activations + 5000, 4 * qCmd.columns),
			),
		).toBe(true)
		await blockSerial.destroy()

		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
		const exec = new ThreadExecutor(new NodeThreadHost({ size: 3 }))
		const ser = new SerialExecutor()
		onTestFinished(() => exec.destroy())
		await exec.start(threaded)
		await ser.start(single)
		for (const ctx of [threaded, single]) {
			const table = new Float64Array(ctx.memory.buffer, layout.quantized, 12 * 8)
			for (let index = 0; index < 48; index += 1) {
				table[2 * index] = Math.cos((index + 1) * 0.1)
				table[2 * index + 1] = Math.sin((index + 1) * 0.1)
			}
		}
		const base = layout.activations
		for (const target of [exec, ser]) {
			target.normalize({
				gain: layout.weights,
				source: base,
				target: base + 512,
				rows: 8,
				width: 32,
				epsilon: 1e-5,
			})
			target.rotate({
				base: base + 1024,
				stride: 64,
				heads: 4,
				head: 16,
				pairs: 4,
				interleaved: true,
				table: layout.quantized,
				count: 10,
			})
			target.unit({
				base: base + 2048,
				stride: 64,
				rows: 4,
				width: 16,
				epsilon: 1e-6,
				count: 10,
			})
			target.decay({
				base: base + 3072,
				stride: 16,
				bias: layout.weights,
				factor: layout.weights + 64,
				values: 4,
				count: 10,
			})
			target.add({ base: base + 4096, source: base + 9000, length: 4200 })
		}
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 512, 8 * 32),
				readRegion(single.memory, base + 512, 8 * 32),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 1024, 10 * 64),
				readRegion(single.memory, base + 1024, 10 * 64),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 2048, 10 * 64),
				readRegion(single.memory, base + 2048, 10 * 64),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 3072, 10 * 16),
				readRegion(single.memory, base + 3072, 10 * 16),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 4096, 4200),
				readRegion(single.memory, base + 4096, 4200),
			),
		).toBe(true)
		await ser.destroy()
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

	it('runs no share when a wake leaves the generation unchanged, and runs the next command', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, {
			...createContext({ shared: true }),
			control: control.buffer,
		})
		// Each notify that wakes both blocked workers leaves the generation as it was, as a call's notify
		// does when it arrives after a worker already served that call's command.
		await waitForCondition(
			'a notify wakes both workers blocked on the generation',
			() => Atomics.notify(control, CONTROL_SLOTS.generation) === 2,
			{ budget: FAULT_WAIT },
		)
		await waitForDelay(TICK_WAIT)
		expect(Atomics.load(control, CONTROL_SLOTS.done)).toBe(0)
		// A raised generation is a command, which each worker counts done though its share is empty.
		sendThreadCommand(control, THREAD_OPCODES.multiply)
		await waitForCondition(
			'both workers count the raised generation done',
			() => Atomics.load(control, CONTROL_SLOTS.done) === 2,
			{ budget: FAULT_WAIT },
		)
	})

	it('wakes a blocked wait with THREAD, carrying the trap of a worker whose share traps', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
		const context = createContext({ shared: true })
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, { ...context, control: control.buffer })
		sendTrapCommand(control, 2)
		await waitForCondition(
			'the worker with the empty share counts itself done',
			() => Atomics.load(control, CONTROL_SLOTS.done) === 1,
			{ budget: FAULT_WAIT },
		)
		// The trapping worker never counts itself done, so only its failure can end this wait early.
		const blocked = performance.now()
		const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.done, 1, FAULT_WAIT))
		expect(performance.now() - blocked).toBeLessThan(FAULT_WAIT / 2)
		const trap = readTrap(context)
		expect(trap.name).toBe('RuntimeError')
		expect(refusal).toMatchObject({ code: 'THREAD' })
		expect(isInferError(refusal) && refusal.context).toStrictEqual({ worker: 1, ...trap })
		expect(String(refusal)).toContain(`raising "RuntimeError: ${trap.message}"`)
	})

	it('terminates every worker on destroy, so no slot a live worker raises moves after it', async () => {
		const host = new NodeThreadHost({ size: 3, timeout: 10_000 })
		const control = new Int32Array(new SharedArrayBuffer(3 * 4))
		onTestFinished(() => host.destroy())
		await host.start(TICKING_PROGRAM, { control: control.buffer })
		const started = Array.from(control)
		await waitForCondition(
			'every live worker raises its slot',
			() => started.every((slot, index) => Atomics.load(control, index) > slot),
			{ budget: TICK_WAIT },
		)
		await host.destroy()
		expect(await readSlotRise(control, TICK_WAIT)).toStrictEqual([0, 0, 0])
		expect(Array.from(control).every((slot) => slot > 0)).toBe(true)
	})

	it('reads every slot rising while a start that never reports ready keeps its ticking workers alive, so the leak reading can fail', async () => {
		const host = new NodeThreadHost({ size: 3, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer(3 * 4))
		const controller = new AbortController()
		const failure = new AbortController()
		const outcome = host
			.start(SILENT_TICKING_PROGRAM, { control: control.buffer }, controller.signal)
			.catch((caught: unknown) => {
				failure.abort(caught)
				return caught
			})
		await waitForCondition(
			'every worker of the pending start raises its slot',
			() =>
				Array.from(control, (_, index) => Atomics.load(control, index)).every((slot) => slot > 0),
			{ budget: FAULT_WAIT, signal: failure.signal },
		)
		const rise = await readSlotRise(control, TICK_WAIT)
		expect(rise).toHaveLength(3)
		expect(rise.every((step) => step > 0)).toBe(true)
		controller.abort(new Error('stop'))
		expect(await outcome).toMatchObject({ code: 'ABORT' })
	})

	it('leaves no live worker after the caller aborts a start whose workers tick, so no slot moves after the ABORT rejection', async () => {
		const host = new NodeThreadHost({ size: 3, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer(3 * 4))
		const reason = new Error('stop')
		const controller = new AbortController()
		const failure = new AbortController()
		const outcome = host
			.start(SILENT_TICKING_PROGRAM, { control: control.buffer }, controller.signal)
			.catch((caught: unknown) => {
				failure.abort(caught)
				return caught
			})
		await waitForCondition(
			'every worker of the pending start raises its slot',
			() =>
				Array.from(control, (_, index) => Atomics.load(control, index)).every((slot) => slot > 0),
			{ budget: FAULT_WAIT, signal: failure.signal },
		)
		controller.abort(reason)
		expect(await outcome).toMatchObject({ code: 'ABORT', cause: reason })
		// The host is not destroyed until the test ends, so only the start's own cleanup can have ended
		// the workers, and the slots are read from the moment the start rejects.
		expect(await readSlotRise(control, TICK_WAIT)).toStrictEqual([0, 0, 0])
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

	it('rejects with the ABORT code and the reason as its cause when the caller aborts mid-start with an infer error', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const reason = new InferError('caller reason', { code: 'FORMAT' })
		const controller = new AbortController()
		const pending = host.start(
			SILENT_PROGRAM,
			{ control: new SharedArrayBuffer(4) },
			controller.signal,
		)
		controller.abort(reason)
		const error = await pending.catch((caught: unknown) => caught)
		expect(error).not.toBe(reason)
		expect(error).toMatchObject({ code: 'ABORT', cause: reason })
		const fresh = new NodeThreadHost({ size: 1 })
		onTestFinished(() => fresh.destroy())
		await expect(
			fresh.start(SLOT_PROGRAM, { control: new SharedArrayBuffer(4) }, AbortSignal.abort(reason)),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
	})

	it('rejects with the THREAD code for a worker failure under a signal that never aborts', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		await expect(
			host.start(
				REFUSING_PROGRAM,
				{ control: new SharedArrayBuffer(4) },
				new AbortController().signal,
			),
		).rejects.toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('no features in worker'),
		})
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

	it.for(FAULTING_PROGRAMS)(
		'wakes a blocked wait with THREAD, naming a worker that %s on its first command',
		async ([, program, context]) => {
			const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
			onTestFinished(() => host.destroy())
			const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
			await host.start(program, { control: control.buffer })
			sendThreadCommand(control, THREAD_OPCODES.multiply)
			// Only the failing worker can end this wait early: the other worker counts nothing done.
			const blocked = performance.now()
			const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, FAULT_WAIT))
			expect(performance.now() - blocked).toBeLessThan(FAULT_WAIT / 2)
			expect(refusal).toMatchObject({ code: 'THREAD' })
			expect(isInferError(refusal) && refusal.context).toStrictEqual(context(1))
			expect(String(refusal)).toContain('Worker thread 1 failed after it started')
			const next = performance.now()
			const value = Atomics.load(control, CONTROL_SLOTS.done)
			const later = captureError(() => host.wait(control, CONTROL_SLOTS.done, value, FAULT_WAIT))
			expect(isInferError(later) && later.context).toStrictEqual(context(1))
			expect(performance.now() - next).toBeLessThan(FAULT_WAIT / 2)
			// Every worker's exit settles destroy, and Node emits a dead worker's error event before its
			// exit, so the host's listener took that event; an unhandled one fails the run instead.
			await expect(host.destroy()).resolves.toBeUndefined()
			const after = performance.now()
			expect(() => host.wait(control, CONTROL_SLOTS.done, value, 30)).not.toThrow()
			expect(performance.now() - after).toBeGreaterThanOrEqual(25)
		},
	)

	it('throws THREAD at the next wait for a worker that failed between waits', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
		await host.start(EXITING_PROGRAM, { control: control.buffer })
		expect(() => host.wait(control, CONTROL_SLOTS.done, 1, 0)).not.toThrow()
		sendThreadCommand(control, THREAD_OPCODES.gate)
		await waitForCondition(
			'the host records the worker that exited',
			() => captureError(() => host.wait(control, CONTROL_SLOTS.ready, -1, 0)) !== undefined,
			{ budget: 10_000 },
		)
		expect(captureError(() => host.wait(control, CONTROL_SLOTS.ready, -1, 0))).toMatchObject({
			code: 'THREAD',
			context: { worker: 1 },
		})
	})

	it('runs every command of a program that never fails, and records nothing when it stops', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
		await host.start(SERVING_PROGRAM, { control: control.buffer })
		for (const opcode of [THREAD_OPCODES.multiply, THREAD_OPCODES.attend, THREAD_OPCODES.gate]) {
			Atomics.store(control, CONTROL_SLOTS.done, 0)
			sendThreadCommand(control, opcode)
			await waitForCondition(
				'both workers count the command done',
				() => Atomics.load(control, CONTROL_SLOTS.done) === 2,
				{ budget: 10_000 },
			)
			expect(() => host.wait(control, CONTROL_SLOTS.done, 2, 0)).not.toThrow()
		}
		sendThreadCommand(control, THREAD_OPCODES.stop)
		await waitForCondition(
			'both workers leave their command loop',
			() => Atomics.load(control, CONTROL_SLOTS.ready) === 0,
			{ budget: 10_000 },
		)
		// Each worker then returns and exits with code 0, a normal end that neither wakes nor fails a
		// wait on a slot it never changes.
		const started = performance.now()
		expect(() => host.wait(control, CONTROL_SLOTS.ready, 0, 200)).not.toThrow()
		expect(performance.now() - started).toBeGreaterThanOrEqual(150)
	})

	it('fails a thread executor multiply, attend, and gate with THREAD after a worker throws', async () => {
		const host = createProgramHost(
			new NodeThreadHost({ size: 2, timeout: 10_000 }),
			THROWING_PROGRAM,
		)
		const executor = new ThreadExecutor(host)
		onTestFinished(() => executor.destroy())
		await executor.start(createContext({ shared: true }))
		const started = performance.now()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({
			code: 'THREAD',
			context: { worker: 1, name: 'Error', message: 'worker 1 fails on its first command' },
		})
		expect(performance.now() - started).toBeLessThan(THREAD_TIMEOUT / 10)
		expect(captureError(() => executor.attend(ATTEND))).toMatchObject({
			code: 'THREAD',
			context: { worker: 1 },
		})
		expect(captureError(() => executor.gate(GATE))).toMatchObject({
			code: 'THREAD',
			context: { worker: 1 },
		})
	})

	it('runs a thread executor multiply, attend, and gate to completion over a program that never fails', async () => {
		const host = createProgramHost(
			new NodeThreadHost({ size: 2, timeout: 10_000 }),
			SERVING_PROGRAM,
		)
		const executor = new ThreadExecutor(host)
		onTestFinished(() => executor.destroy())
		await executor.start(createContext({ shared: true }))
		expect(() => executor.multiply(MULTIPLY)).not.toThrow()
		expect(() => executor.attend(ATTEND)).not.toThrow()
		expect(() => executor.gate(GATE)).not.toThrow()
	})

	it('refuses a look-alike signal and a start bound past MAX_TIMEOUT_MS with ARGUMENT', async () => {
		expect(captureError(() => new NodeThreadHost({ timeout: MAX_TIMEOUT_MS + 1 }))).toMatchObject({
			code: 'ARGUMENT',
			context: { timeout: MAX_TIMEOUT_MS + 1 },
		})
		expect(new NodeThreadHost({ size: 1, timeout: MAX_TIMEOUT_MS }).size).toBe(1)
		const host = new NodeThreadHost({ size: 2 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer(2 * 4))
		// A look-alike signal cannot be typed as an AbortSignal, so the call goes through
		// Reflect.apply, as a JavaScript caller's would.
		await expect(
			Reflect.apply(host.start, host, [
				SLOT_PROGRAM,
				{ control: control.buffer },
				{ aborted: true, reason: 'stop' },
			]),
		).rejects.toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('AbortSignal') })
		expect(Array.from(control)).toStrictEqual([0, 0])
		await host.start(SLOT_PROGRAM, { control: control.buffer })
		expect(Array.from(control)).toStrictEqual([1, 3])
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

	it('settles active-subset dispatches with trailing workers idle, then runs full dispatches and stops cleanly', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 4 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)

		// M=1 decode multiply on size >= 4 caps active workers to ceil(4 / 2) = 2.
		const decodeMultiply = { ...MULTIPLY, count: 1 }
		// Gate with 4096 <= total < 32768 on size >= 4 also caps active workers to 2.
		const subsetGate = { ...GATE, width: 128, count: 32 }
		for (const executed of [executor, serial]) {
			executed.multiply(decodeMultiply)
			executed.gate(subsetGate)
			// Follow immediately with full-size dispatches (active = 4) and another subset dispatch.
			executed.multiply(MULTIPLY)
			executed.gate(GATE)
			executed.multiply(decodeMultiply)
		}

		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + 4096, 37),
				readRegion(single.memory, ACTIVATIONS + 4096, 37),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + GATE.output, GATED),
				readRegion(single.memory, ACTIVATIONS + GATE.output, GATED),
			),
		).toBe(true)
		await serial.destroy()
		await executor.destroy()
	})

	it('parks cleanly past the spin window and wakes cleanly on subsequent dispatches', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 4 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)

		executor.multiply({ ...MULTIPLY, count: 1 })
		serial.multiply({ ...MULTIPLY, count: 1 })
		// Wait well past THREAD_SPIN_MS (0.25 ms) so active workers park on Atomics.wait.
		await waitForDelay(15)
		executor.multiply(MULTIPLY)
		serial.multiply(MULTIPLY)

		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + 4096, PRODUCTS),
				readRegion(single.memory, ACTIVATIONS + 4096, PRODUCTS),
			),
		).toBe(true)
		await serial.destroy()
		await executor.destroy()
	})

	it('keeps KERNEL_PROGRAM compatible with tight legacy control buffers', async () => {
		const host = new NodeThreadHost({ size: 3, timeout: 10_000 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3 + 1) * 4))
		const context = createContext({ shared: true })
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, { ...context, control: control.buffer })
		expect(Atomics.load(control, CONTROL_SLOTS.ready)).toBe(3)
		sendThreadCommand(control, THREAD_OPCODES.multiply)
		await waitForCondition(
			'every worker counts done on a tight control buffer',
			() => Atomics.load(control, CONTROL_SLOTS.done) === 3,
			{ budget: FAULT_WAIT },
		)
		sendThreadCommand(control, THREAD_OPCODES.stop)
		await waitForCondition(
			'every worker leaves the command loop on a tight control buffer',
			() => Atomics.load(control, CONTROL_SLOTS.ready) === 0,
			{ budget: FAULT_WAIT },
		)
	})

	it('rejects immediately with THREAD when a worker traps during busy-spin', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 2 * 2 + 3) * 4))
		const wakeBase = CONTROL_SLOTS.bounds + 2 + 3
		const context = createContext({ shared: true })
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, { ...context, control: control.buffer })

		// Run a small valid gate share on both workers so both enter busy-spin (busy = true).
		const args = buildGateArguments(context, GATE)
		for (const [index, value] of args.entries()) {
			Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
		}
		Atomics.store(control, CONTROL_SLOTS.arity, args.length)
		Atomics.store(control, CONTROL_SLOTS.bounds, 0)
		Atomics.store(control, CONTROL_SLOTS.bounds + 1, 16)
		Atomics.store(control, CONTROL_SLOTS.bounds + 2, 32)
		Atomics.store(control, CONTROL_SLOTS.bounds + 2 + 1, 2)
		Atomics.store(control, CONTROL_SLOTS.done, 0)
		sendThreadCommand(control, THREAD_OPCODES.gate)
		Atomics.add(control, wakeBase, 1)
		Atomics.notify(control, wakeBase, 1)
		Atomics.add(control, wakeBase + 1, 1)
		Atomics.notify(control, wakeBase + 1, 1)
		const waitDeadline = performance.now() + FAULT_WAIT
		while (Atomics.load(control, CONTROL_SLOTS.done) !== 2) {
			if (performance.now() >= waitDeadline) {
				throw new Error('Timed out waiting for initial gate share during busy-spin trap test.')
			}
		}

		// Immediately dispatch a trapping multiply while workers are still inside their busy-spin
		// window, and watch CONTROL_SLOTS.ready so host.wait enters Atomics.wait until the trap.
		Atomics.store(control, CONTROL_SLOTS.bounds + 2 + 1, 2)
		sendTrapCommand(control, 2)
		Atomics.add(control, wakeBase, 1)
		Atomics.notify(control, wakeBase, 1)
		Atomics.add(control, wakeBase + 1, 1)
		Atomics.notify(control, wakeBase + 1, 1)
		const started = performance.now()
		const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.ready, 2, FAULT_WAIT))
		expect(performance.now() - started).toBeLessThan(FAULT_WAIT / 2)
		const trap = readTrap(context)
		expect(refusal).toMatchObject({ code: 'THREAD' })
		expect(isInferError(refusal) && refusal.context).toStrictEqual({ worker: 1, ...trap })
	})

	it('keeps alternating active-subset and full-pool dispatches bit-identical against SerialExecutor', async () => {
		const host = new NodeThreadHost({ size: 4, timeout: 10_000 })
		const threaded = new ThreadExecutor(host)
		const serial = new SerialExecutor()
		const threadContext = createContext({ shared: true })
		const serialContext = createContext({ shared: false })
		onTestFinished(async () => {
			await serial.destroy()
			await threaded.destroy()
		})
		await Promise.all([threaded.start(threadContext), serial.start(serialContext)])
		const subsetMultiply = { ...MULTIPLY, count: 1 }
		const fullMultiply = { ...MULTIPLY, count: 2 }
		const subsetGate = { ...GATE, count: 20, width: 256 }
		for (let iter = 0; iter < 200; iter += 1) {
			threaded.multiply(subsetMultiply)
			serial.multiply(subsetMultiply)
			expect(
				matchesBits(
					readRegion(threadContext.memory, subsetMultiply.output, MULTIPLY.rows),
					readRegion(serialContext.memory, subsetMultiply.output, MULTIPLY.rows),
				),
			).toBe(true)
			threaded.gate(subsetGate)
			serial.gate(subsetGate)
			expect(
				matchesBits(
					readRegion(threadContext.memory, subsetGate.output, subsetGate.count * subsetGate.width),
					readRegion(serialContext.memory, subsetGate.output, subsetGate.count * subsetGate.width),
				),
			).toBe(true)
			threaded.multiply(fullMultiply)
			serial.multiply(fullMultiply)
			expect(
				matchesBits(
					readRegion(threadContext.memory, fullMultiply.output, fullMultiply.count * MULTIPLY.rows),
					readRegion(serialContext.memory, fullMultiply.output, fullMultiply.count * MULTIPLY.rows),
				),
			).toBe(true)
		}
	})

	it('keeps tail-share attend, gate, rotate, add, scaled add, scatter experts, and clamped single-token dispatches bit-identical to SerialExecutor on 15 workers', async () => {
		const size = 15
		const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
		const base = layout.activations
		// The weights region holds over 86,000 floats, room for the two 16,384-element slices of a
		// dispatched add.
		const wide = layout.weights / 4
		const threaded = createContext({ shared: true })
		const serialCtx = createContext({ shared: false })
		const executor = new ThreadExecutor(new NodeThreadHost({ size, timeout: 10_000 }))
		const serial = new SerialExecutor()
		onTestFinished(async () => {
			await serial.destroy()
			await executor.destroy()
		})
		await Promise.all([executor.start(threaded), serial.start(serialCtx)])
		for (const activeExec of [executor, serial]) {
			activeExec.multiply({ ...MULTIPLY, count: 1 })
			activeExec.gate(GATE)
			activeExec.attend(ATTEND)
			activeExec.rotate({
				base: base + 1024,
				stride: 64,
				heads: 4,
				head: 16,
				pairs: 4,
				interleaved: true,
				table: layout.quantized,
				count: 10,
			})
			activeExec.add({ base: base + 5120, source: base + 9000, length: 2048 })
			activeExec.add({ base: base + 12_000, source: base + 15_000, length: 2048, scale: 0.5 })
			activeExec.add({ base: wide, source: wide + 16_384, length: 16_384, scale: 0.5 })
		}
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + 4096, MULTIPLY.rows),
				readRegion(serialCtx.memory, ACTIVATIONS + 4096, MULTIPLY.rows),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + GATE.output, GATED),
				readRegion(serialCtx.memory, ACTIVATIONS + GATE.output, GATED),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ATTENTION, OUTPUTS),
				readRegion(serialCtx.memory, ATTENTION, OUTPUTS),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 1024, 10 * 64),
				readRegion(serialCtx.memory, base + 1024, 10 * 64),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 5120, 2048),
				readRegion(serialCtx.memory, base + 5120, 2048),
			),
		).toBe(true)
		// A length of 2,048 runs inline on the calling thread; 16,384 dispatches across the workers.
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 12_000, 2048),
				readRegion(serialCtx.memory, base + 12_000, 2048),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, wide, 16_384),
				readRegion(serialCtx.memory, wide, 16_384),
			),
		).toBe(true)
		const moeLayout = computeMemoryLayout(TINY_MOE_ARCHITECTURE, 8)
		const scratch = requireValue(moeLayout.experts, 'the expert scratch')
		const moeThreaded = createContext({
			architecture: TINY_MOE_ARCHITECTURE,
			limit: 8,
			shared: true,
		})
		const moeSerial = createContext({
			architecture: TINY_MOE_ARCHITECTURE,
			limit: 8,
			shared: false,
		})
		for (const context of [moeThreaded, moeSerial]) {
			const ints = new Int32Array(context.memory.buffer)
			const floats = new Float32Array(context.memory.buffer)
			for (let index = 0; index < 8; index += 1) {
				ints[moeLayout.activations + scratch.routes + index] = index % 4
				floats[moeLayout.activations + scratch.weights + index] = ((index % 3) + 1) * 0.25
			}
		}
		// Each expert holds 16 rows of 32 F32 columns in the gate and up stacks, and 32 rows of 16 in
		// the down stack.
		const command: ExpertCommand = {
			gate: { offset: moeLayout.weights, format: 'F32', rows: 16, experts: 4, stride: 2048 },
			up: { offset: moeLayout.weights + 8192, format: 'F32', rows: 16, experts: 4, stride: 2048 },
			down: {
				offset: moeLayout.weights + 16_384,
				format: 'F32',
				rows: 32,
				experts: 4,
				stride: 2048,
			},
			input: moeLayout.normed,
			routes: scratch.routes,
			scratch: scratch.scratch,
			output: scratch.output,
			weights: scratch.weights,
			target: moeLayout.residual,
			dimension: 32,
			width: 16,
			active: 2,
			count: 4,
		}
		const targets = moeLayout.activations + moeLayout.residual
		const outputs = moeLayout.activations + scratch.output
		const targetsBefore = readRegion(moeThreaded.memory, targets, 4 * 32)
		const moeExecutor = new ThreadExecutor(new NodeThreadHost({ size, timeout: 10_000 }))
		const moeReference = new SerialExecutor()
		onTestFinished(async () => {
			await moeReference.destroy()
			await moeExecutor.destroy()
		})
		await Promise.all([moeExecutor.start(moeThreaded), moeReference.start(moeSerial)])
		moeExecutor.experts(command)
		moeReference.experts(command)
		expect(
			matchesBits(
				readRegion(moeThreaded.memory, outputs, 4 * 2 * 32),
				readRegion(moeSerial.memory, outputs, 4 * 2 * 32),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(moeThreaded.memory, targets, 4 * 32),
				readRegion(moeSerial.memory, targets, 4 * 32),
			),
		).toBe(true)
		// The scatter wrote the target rows, so the match is not two untouched copies.
		expect(matchesBits(readRegion(moeThreaded.memory, targets, 4 * 32), targetsBefore)).toBe(false)
	})
})
