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
	RING_SLOTS,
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
	createVisionContext,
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
// A shared-memory module whose `bias` returns and whose `copy` traps on the share starting at row 0,
// which worker 0 holds, so a ring of the two faults on a worker after its first command.
const WORKER_TRAP_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
	// Type section: type 0 (5 x i32) -> () for bias, type 1 (7 x i32) -> () for copy
	0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x7f, 0x7f, 0x00,
	// Import section: env.memory (shared, min=0, max=65536)
	0x02, 0x12, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03,
	0x00, 0x80, 0x80, 0x04,
	// Function section: func 0 -> type 0, func 1 -> type 1
	0x03, 0x03, 0x02, 0x00, 0x01,
	// Export section: "bias" -> func 0, "copy" -> func 1
	0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00, 0x04, 0x63, 0x6f, 0x70, 0x79, 0x00,
	0x01,
	// Code section: bias returns; copy runs unreachable when its start (local 5) is 0
	0x0a, 0x0e, 0x02, 0x02, 0x00, 0x0b, 0x09, 0x00, 0x20, 0x05, 0x45, 0x04, 0x40, 0x00, 0x0b, 0x0b,
])
// The same module, but `copy` traps on the share ending at row 2, the calling thread's tail share of
// a two-share copy.
const CALLER_TRAP_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
	// Type section: type 0 (5 x i32) -> () for bias, type 1 (7 x i32) -> () for copy
	0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x7f, 0x7f, 0x00,
	// Import section: env.memory (shared, min=0, max=65536)
	0x02, 0x12, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03,
	0x00, 0x80, 0x80, 0x04,
	// Function section: func 0 -> type 0, func 1 -> type 1
	0x03, 0x03, 0x02, 0x00, 0x01,
	// Export section: "bias" -> func 0, "copy" -> func 1
	0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00, 0x04, 0x63, 0x6f, 0x70, 0x79, 0x00,
	0x01,
	// Code section: bias returns; copy runs unreachable when its end (local 6) is 2
	0x0a, 0x10, 0x02, 0x02, 0x00, 0x0b, 0x0b, 0x00, 0x20, 0x06, 0x41, 0x02, 0x46, 0x04, 0x40, 0x00,
	0x0b, 0x0b,
])
// The same module, but `bias` parks worker 0's share, the one starting at row 0, in
// `memory.atomic.wait32` on byte 0 for up to 2 s while that word holds 0, and `copy` returns.
const STALL_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
	// Type section: type 0 (5 x i32) -> () for bias, type 1 (7 x i32) -> () for copy
	0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x7f, 0x7f, 0x00,
	// Import section: env.memory (shared, min=0, max=65536)
	0x02, 0x12, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03,
	0x00, 0x80, 0x80, 0x04,
	// Function section: func 0 -> type 0, func 1 -> type 1
	0x03, 0x03, 0x02, 0x00, 0x01,
	// Export section: "bias" -> func 0, "copy" -> func 1
	0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00, 0x04, 0x63, 0x6f, 0x70, 0x79, 0x00,
	0x01,
	// Code section: bias waits on word 0 for 2_000_000_000 ns when its start (local 3) is 0; copy
	// returns
	0x0a, 0x1c, 0x02, 0x17, 0x00, 0x20, 0x03, 0x45, 0x04, 0x40, 0x41, 0x00, 0x41, 0x00, 0x42, 0x80,
	0xa8, 0xd6, 0xb9, 0x07, 0xfe, 0x01, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x02, 0x00, 0x0b,
])
// The ring commands the fault cases record: a 4-row bias every thread shares, and a disjoint 4-row
// copy, each 16,384 elements, so neither runs on the calling thread alone.
const RING_BIAS = { bias: 0, target: 4096, width: 4096, count: 4 }
const RING_COPY = { source: 4096, target: 20_480, width: 4096, count: 4, stride: 4096, pitch: 4096 }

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

	it('runs a ring of a parallel and a caller-only Q8_0 quantize and multiply on three workers to serial bits', async () => {
		// 64 rows of 576 columns reach 36,864 elements, so the wide multiply's quantize splits across
		// the workers, while the 4-row multiply's quantize runs on the calling thread alone.
		const threaded = createBlockContext('Q8_0', 64, { strict: true, shared: true })
		const single = createBlockContext('Q8_0', 64, { strict: true, shared: true })
		const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3, timeout: 10_000 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded.context)
		await serial.start(single.context)
		const wide = threaded.command
		const small = { ...wide, count: 4, output: wide.output + BLOCK_LIMIT * wide.rows }
		executor.defer()
		executor.multiply(wide)
		executor.multiply(small)
		executor.execute()
		serial.multiply(wide)
		serial.multiply(small)
		expect(
			matchesBits(
				readRegion(
					threaded.context.memory,
					layout.activations + wide.output,
					wide.count * wide.rows,
				),
				readRegion(single.context.memory, layout.activations + wide.output, wide.count * wide.rows),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(
					threaded.context.memory,
					layout.activations + small.output,
					small.count * small.rows,
				),
				readRegion(
					single.context.memory,
					layout.activations + small.output,
					small.count * small.rows,
				),
			),
		).toBe(true)
		await serial.destroy()
	})

	it('runs a mixed decoder ring with overlapping and disjoint copies past RING_LIMIT on three workers to serial bits', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const layout = computeMemoryLayout(TEST_ARCHITECTURE, 48)
		const base = layout.activations
		// The weights region holds over 86,000 floats, room for the wide copy's two 16,384-element slabs
		// and the repeated add's two more.
		const wide = layout.weights / 4
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3, timeout: 10_000 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)
		for (const ctx of [threaded, single]) {
			const table = new Float64Array(ctx.memory.buffer, layout.quantized, 12 * 8)
			for (let index = 0; index < 48; index += 1) {
				table[2 * index] = Math.cos((index + 1) * 0.1)
				table[2 * index + 1] = Math.sin((index + 1) * 0.1)
			}
		}
		executor.defer()
		// Nine commands, then 66 adds: the ring fills at RING_LIMIT, executes, and reopens mid-loop.
		for (const target of [executor, serial]) {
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
			target.gate(GATE)
			target.attend(ATTEND)
			// Overlapping rows copy on the calling thread alone; the disjoint wide copy splits.
			target.copy({
				source: base + 24_032,
				target: base + 24_000,
				width: 64,
				count: 8,
				stride: 64,
				pitch: 64,
			})
			target.copy({
				source: wide,
				target: wide + 16_384,
				width: 4096,
				count: 4,
				stride: 4096,
				pitch: 4096,
			})
			for (let index = 0; index < 66; index += 1) {
				target.add({ base: wide + 32_768, source: wide + 49_152, length: 16_384, scale: 0.5 })
			}
		}
		executor.execute()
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
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + GATE.output, GATED),
				readRegion(single.memory, ACTIVATIONS + GATE.output, GATED),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ATTENTION, OUTPUTS),
				readRegion(single.memory, ATTENTION, OUTPUTS),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, base + 24_000, 8 * 64),
				readRegion(single.memory, base + 24_000, 8 * 64),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, wide + 16_384, 16_384),
				readRegion(single.memory, wide + 16_384, 16_384),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, wide + 32_768, 16_384),
				readRegion(single.memory, wide + 32_768, 16_384),
			),
		).toBe(true)
		await serial.destroy()
	})

	it('runs a vision ring of activate, bias, center, and copy on three workers to serial bits', async () => {
		const threaded = createVisionContext({ strict: true, shared: true, limit: 8 })
		const single = createVisionContext({ strict: true, shared: true, limit: 8 })
		// The memory ends one page past the GELU table, so its last 16,384 elements hold the slab, and
		// the copy writes the result over the first 16,384, after every command that reads them.
		const slab = threaded.memory.buffer.byteLength / 4 - 16_384
		const untouched = readRegion(threaded.memory, slab, 16_384)
		const executor = new ThreadExecutor(new NodeThreadHost({ size: 3, timeout: 10_000 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)
		executor.defer()
		for (const target of [executor, serial]) {
			target.activate({ target: slab, length: 16_384 })
			target.bias({ bias: 0, target: slab, width: 1024, count: 16 })
			target.center({
				gain: 4096,
				bias: 0,
				source: slab,
				target: slab,
				rows: 16,
				width: 1024,
				epsilon: 1e-5,
			})
			target.copy({ source: slab, target: 0, width: 4096, count: 4, stride: 4096, pitch: 4096 })
		}
		executor.execute()
		const result = readRegion(threaded.memory, slab, 16_384)
		expect(matchesBits(result, readRegion(single.memory, slab, 16_384))).toBe(true)
		expect(
			matchesBits(readRegion(threaded.memory, 0, 16_384), readRegion(single.memory, 0, 16_384)),
		).toBe(true)
		expect(matchesBits(readRegion(threaded.memory, 0, 16_384), result)).toBe(true)
		// The ring changed the slab, so the match is not two untouched copies.
		expect(matchesBits(result, untouched)).toBe(false)
		await serial.destroy()
	})

	it('latches a worker trap mid-ring with THREAD naming the worker, and destroys cleanly', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const executor = new ThreadExecutor(host)
		onTestFinished(() => executor.destroy())
		await executor.start({
			...createContext({ shared: true }),
			module: new WebAssembly.Module(WORKER_TRAP_RING_BYTES),
		})
		executor.defer()
		executor.bias(RING_BIAS)
		executor.copy(RING_COPY)
		const started = performance.now()
		const fault = captureError(() => executor.execute())
		const elapsed = performance.now() - started
		expect(elapsed).toBeLessThan(100)
		expect(fault).toMatchObject({
			code: 'THREAD',
			context: { worker: 0, name: 'RuntimeError' },
		})
		expect(captureError(() => executor.execute())).toBe(fault)
		expect(captureError(() => executor.bias(RING_BIAS))).toBe(fault)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('latches a calling-thread trap mid-ring after a worker left the ring early, and destroys cleanly', async () => {
		const host = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const executor = new ThreadExecutor(host)
		onTestFinished(() => executor.destroy())
		await executor.start({
			...createContext({ shared: true }),
			module: new WebAssembly.Module(CALLER_TRAP_RING_BYTES),
		})
		executor.defer()
		executor.bias(RING_BIAS)
		// Two shares: worker 0 copies row 0 and the calling thread row 1, so worker 1 holds no share
		// past the bias and leaves the ring after it.
		executor.copy({
			source: 4096,
			target: 20_480,
			width: 8192,
			count: 2,
			stride: 8192,
			pitch: 8192,
		})
		const started = performance.now()
		const fault = captureError(() => executor.execute())
		const elapsed = performance.now() - started
		expect(elapsed).toBeLessThan(100)
		expect(fault).toMatchObject({
			code: 'THREAD',
			context: { worker: -1, name: 'RuntimeError' },
		})
		expect(captureError(() => executor.execute())).toBe(fault)
		expect(captureError(() => executor.bias(RING_BIAS))).toBe(fault)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('times a stalled ring out with THREAD at its progress, leaving no worker spinning in it', async () => {
		const realHost = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const context = {
			...createContext({ shared: true }),
			module: new WebAssembly.Module(STALL_RING_BYTES),
		}
		const words = new Int32Array(context.memory.buffer)
		Atomics.store(words, 0, 0)
		const shift = { ms: 0 }
		const captured: { control?: Int32Array } = {}
		const originalNow = performance.now.bind(performance)
		// Each wait the ring parks in passes at most 40 ms, then moves the clock a whole THREAD_TIMEOUT
		// on, so the ring's deadline passes at its next check.
		const executor = new ThreadExecutor({
			size: 2,
			start: async (program, setup, signal) => {
				captured.control = new Int32Array(setup.control)
				await realHost.start(program, setup, signal)
			},
			wait: (control, index, value, timeout) => {
				realHost.wait(control, index, value, Math.min(timeout, 40))
				shift.ms += THREAD_TIMEOUT
			},
			destroy: async () => realHost.destroy(),
		})
		onTestFinished(async () => {
			Object.defineProperty(performance, 'now', {
				configurable: true,
				writable: true,
				value: originalNow,
			})
			Atomics.store(words, 0, 1)
			Atomics.notify(words, 0)
			await executor.destroy()
		})
		await executor.start(context)
		const control = requireValue(captured.control, 'the executor control slots')
		Object.defineProperty(performance, 'now', {
			configurable: true,
			writable: true,
			value: () => originalNow() + shift.ms,
		})
		executor.defer()
		// Worker 0 parks in its bias share, so `progress` stays at 0; the bias never writes word 0.
		executor.bias({ bias: 0, target: 4096, width: 4096, count: 4 })
		executor.copy({
			source: 4096,
			target: 20_480,
			width: 4096,
			count: 4,
			stride: 4096,
			pitch: 4096,
		})
		const started = originalNow()
		const fault = captureError(() => executor.execute())
		const elapsed = originalNow() - started
		expect(elapsed).toBeLessThan(250)
		expect(fault).toMatchObject({ code: 'THREAD', context: { progress: 0, length: 2 } })
		// Worker 1 counts itself done only when the abort ends its wait for the copy, so a raised `done`
		// proves it left the ring rather than spinning on.
		await waitForCondition(
			'the surviving worker leaves the aborted ring',
			() => Atomics.load(control, CONTROL_SLOTS.done) >= 1,
			{ budget: 200 },
		)
		expect(captureError(() => executor.execute())).toBe(fault)
		Atomics.store(words, 0, 1)
		Atomics.notify(words, 0)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('keeps ring progress negative after a timeout abort when a late worker arrives at the command barrier', async () => {
		const realHost = new NodeThreadHost({ size: 2, timeout: 10_000 })
		const context = {
			...createContext({ shared: true }),
			module: new WebAssembly.Module(STALL_RING_BYTES),
		}
		const words = new Int32Array(context.memory.buffer)
		Atomics.store(words, 0, 0)
		const shift = { ms: 0 }
		const captured: { control?: Int32Array } = {}
		const originalNow = performance.now.bind(performance)
		const executor = new ThreadExecutor({
			size: 2,
			start: async (program, setup, signal) => {
				captured.control = new Int32Array(setup.control)
				await realHost.start(program, setup, signal)
			},
			wait: (control, index, value, timeout) => {
				realHost.wait(control, index, value, Math.min(timeout, 40))
				shift.ms += THREAD_TIMEOUT
			},
			destroy: async () => realHost.destroy(),
		})
		onTestFinished(async () => {
			Object.defineProperty(performance, 'now', {
				configurable: true,
				writable: true,
				value: originalNow,
			})
			Atomics.store(words, 0, 1)
			Atomics.notify(words, 0)
			await executor.destroy()
		})
		await executor.start(context)
		const control = requireValue(captured.control, 'the executor control slots')
		Object.defineProperty(performance, 'now', {
			configurable: true,
			writable: true,
			value: () => originalNow() + shift.ms,
		})
		executor.defer()
		// Worker 0 parks inside its bias share while main and worker 1 have already arrived (arrived = 2).
		executor.bias({ bias: 0, target: 4096, width: 4096, count: 4 })
		executor.copy({
			source: 4096,
			target: 20_480,
			width: 4096,
			count: 4,
			stride: 4096,
			pitch: 4096,
		})
		const fault = captureError(() => executor.execute())
		expect(fault).toMatchObject({ code: 'THREAD', context: { progress: 0, length: 2 } })
		const progressSlot = CONTROL_SLOTS.arguments + RING_SLOTS.progress
		await waitForCondition(
			'the surviving worker leaves the aborted ring',
			() => Atomics.load(control, CONTROL_SLOTS.done) >= 1,
			{ budget: 200 },
		)
		// Release stalled worker 0 so it arrives as the final share of command 0.
		Atomics.store(words, 0, 1)
		Atomics.notify(words, 0)
		await waitForCondition(
			'the released stalled worker leaves the aborted ring',
			() => Atomics.load(control, CONTROL_SLOTS.done) >= 2,
			{ budget: 500 },
		)
		expect(Atomics.load(control, progressSlot)).toBe(-1)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})
})
