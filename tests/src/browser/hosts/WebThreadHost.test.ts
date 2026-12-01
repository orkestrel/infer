import { captureError, waitForCondition, waitForDelay } from '@orkestrel/test'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import {
	computeActivationOffset,
	computeProjection,
	CONTROL_SLOTS,
	isLearnError,
	KERNEL_PROGRAM,
	LearnError,
	SerialExecutor,
	THREAD_OPCODES,
	ThreadExecutor,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	createContext,
	MALFORMED_PROGRAMS,
	matchesBits,
	RAISING_PROGRAMS,
	readRegion,
	readTrap,
	sendThreadCommand,
	sendTrapCommand,
	SERVING_PROGRAM,
	SILENT_PROGRAM,
	SLOT_CASES,
	SLOT_PROGRAM,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	TICK_WAIT,
	TICKING_PROGRAM,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = TEST_MULTIPLY
const ATTEND = { layer: 1, count: 5, past: 7 }
const GATE = { input: 18_000, output: 30_000, width: 160, count: 37 }
// The bound a wait spinning on a failed worker would otherwise sit out, in milliseconds: short
// enough that two waits the failure does not wake still end inside the test's own timeout.
const FAULT_WAIT = 2_000
// The bound each wait for the workers' own progress takes, in milliseconds.
const PROGRESS_WAIT = 2_000

// `tests/setupIsolation.ts` refuses a tester page that is not cross-origin isolated, so this page
// holds SharedArrayBuffer and every case that starts a host passes the isolation check and runs Web
// Workers sharing its memory. `tests/src/core/helpers.test.ts` proves the HOST refusal through
// `checkIsolation`.
describe('WebThreadHost', () => {
	it('sizes itself to physical cores by default, or as told', () => {
		const logical = navigator.hardwareConcurrency
		const expected = logical >= 4 ? Math.max(1, Math.floor(logical / 2)) : Math.max(1, logical - 1)
		expect(new WebThreadHost().size).toBe(expected)
		expect(new WebThreadHost({ size: 2 }).size).toBe(2)
		expect(captureError(() => new WebThreadHost({ size: 1.5 }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('spins in wait until the slot changes or the timeout passes', () => {
		const host = new WebThreadHost({ size: 1 })
		const control = new Int32Array(2)
		const started = performance.now()
		host.wait(control, 0, 0, 30)
		expect(performance.now() - started).toBeGreaterThanOrEqual(29)
		const changed = performance.now()
		host.wait(control, 0, 1, 5_000)
		expect(performance.now() - changed).toBeLessThan(1_000)
	})

	it('refuses a malformed program with the ARGUMENT code, on any page', async () => {
		const host = new WebThreadHost({ size: 2 })
		for (const [value, fault] of MALFORMED_PROGRAMS) {
			await expect(Reflect.apply(host.start, host, [value, {}])).rejects.toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining(fault),
			})
		}
		expect(captureError(() => new WebThreadHost({ timeout: -1 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new WebThreadHost({ timeout: MAX_TIMEOUT_MS + 1 }))).toMatchObject({
			code: 'ARGUMENT',
			context: { timeout: MAX_TIMEOUT_MS + 1 },
		})
		await host.destroy()
	})

	it('refuses a look-alike signal with ARGUMENT and an aborted one with ABORT before the page check', async () => {
		const host = new WebThreadHost({ size: 2 })
		// A look-alike signal cannot be typed as an AbortSignal, so the call goes through
		// Reflect.apply, as a JavaScript caller's would.
		await expect(
			Reflect.apply(host.start, host, [SLOT_PROGRAM, {}, { aborted: true, reason: 'stop' }]),
		).rejects.toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('AbortSignal') })
		const reason = new Error('stop')
		await expect(
			Reflect.apply(host.start, host, [SLOT_PROGRAM, {}, AbortSignal.abort(reason)]),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		const owned = new LearnError('caller reason', { code: 'FORMAT' })
		await expect(
			Reflect.apply(host.start, host, [SLOT_PROGRAM, {}, AbortSignal.abort(owned)]),
		).rejects.toMatchObject({ code: 'ABORT', cause: owned })
		await host.destroy()
	})

	it('rejects with ABORT and the reason as its cause when the caller aborts mid-start with a learn error', async () => {
		const host = new WebThreadHost({ size: 2, timeout: 10_000 })
		onTestFinished(() => host.destroy())
		const reason = new LearnError('caller reason', { code: 'FORMAT' })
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
	})

	it.for(SLOT_CASES)(
		'runs a caller program on %s Web Workers, each writing its own slot',
		async ([size, slots]) => {
			const host = new WebThreadHost({ size })
			onTestFinished(() => host.destroy())
			const control = new Int32Array(new SharedArrayBuffer(size * Int32Array.BYTES_PER_ELEMENT))
			expect(control.every((slot) => slot === 0)).toBe(true)
			await host.start(SLOT_PROGRAM, { control: control.buffer })
			expect(Array.from(control)).toStrictEqual(slots)
		},
	)

	it.for(RAISING_PROGRAMS)(
		'wakes a spinning wait with THREAD, naming a worker that %s on its first command',
		async ([, program, context]) => {
			const host = new WebThreadHost({ size: 3 })
			onTestFinished(() => host.destroy())
			const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
			await host.start(program, { control: control.buffer })
			sendThreadCommand(control, THREAD_OPCODES.multiply)
			// Only the failing worker can end this wait early: the other workers count nothing done.
			const spun = performance.now()
			const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, FAULT_WAIT))
			expect(performance.now() - spun).toBeLessThan(FAULT_WAIT / 2)
			expect(refusal).toMatchObject({ code: 'THREAD' })
			expect(isLearnError(refusal) && refusal.context).toStrictEqual(context(2))
			expect(String(refusal)).toContain('Worker thread 2 failed after it started')
			const resumed = performance.now()
			const next = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, FAULT_WAIT))
			expect(performance.now() - resumed).toBeLessThan(FAULT_WAIT / 2)
			expect(isLearnError(next) && next.context).toStrictEqual(context(2))
			await host.destroy()
			const after = performance.now()
			expect(() => host.wait(control, CONTROL_SLOTS.done, 0, 30)).not.toThrow()
			expect(performance.now() - after).toBeGreaterThanOrEqual(29)
			await expect(host.start(SLOT_PROGRAM, { control: control.buffer })).rejects.toMatchObject({
				code: 'DESTROYED',
			})
		},
	)

	it('runs no share when a wake leaves the generation unchanged, and runs the next command', async () => {
		const host = new WebThreadHost({ size: 3 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, {
			...createContext({ shared: true }),
			control: control.buffer,
		})
		// Each notify that wakes every blocked worker leaves the generation as it was, as a call's notify
		// does when it arrives after a worker already served that call's command.
		await waitForCondition(
			'a notify wakes every worker blocked on the generation',
			() => Atomics.notify(control, CONTROL_SLOTS.generation) === 3,
			{ budget: PROGRESS_WAIT },
		)
		await waitForDelay(TICK_WAIT)
		expect(Atomics.load(control, CONTROL_SLOTS.done)).toBe(0)
		// A raised generation is a command, which each worker counts done though its share is empty.
		sendThreadCommand(control, THREAD_OPCODES.multiply)
		await waitForCondition(
			'every worker counts the raised generation done',
			() => Atomics.load(control, CONTROL_SLOTS.done) === 3,
			{ budget: PROGRESS_WAIT },
		)
	})

	it('wakes a spinning wait with THREAD, carrying the trap of a worker whose share traps', async () => {
		const host = new WebThreadHost({ size: 3 })
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
		const context = createContext({ shared: true })
		onTestFinished(() => host.destroy())
		await host.start(KERNEL_PROGRAM, { ...context, control: control.buffer })
		sendTrapCommand(control, 3)
		await waitForCondition(
			'the workers with empty shares count themselves done',
			() => Atomics.load(control, CONTROL_SLOTS.done) === 2,
			{ budget: PROGRESS_WAIT },
		)
		// The trapping worker never counts itself done, so only its failure can end this spin early.
		const spun = performance.now()
		const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.done, 2, FAULT_WAIT))
		expect(performance.now() - spun).toBeLessThan(FAULT_WAIT / 2)
		const trap = readTrap(context)
		expect(trap.name).toBe('RuntimeError')
		expect(refusal).toMatchObject({ code: 'THREAD' })
		expect(isLearnError(refusal) && refusal.context).toStrictEqual({ worker: 2, ...trap })
		expect(String(refusal)).toContain(`raising "RuntimeError: ${trap.message}"`)
	})

	it('terminates every worker on destroy, so no slot a live worker raises moves after it', async () => {
		const host = new WebThreadHost({ size: 3 })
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
		await waitForDelay(TICK_WAIT)
		const ended = Array.from(control)
		await waitForDelay(TICK_WAIT)
		expect(Array.from(control)).toStrictEqual(ended)
		expect(ended.every((slot) => slot > 0)).toBe(true)
	})

	it('runs every command of a program that never fails, and records nothing when it stops', async () => {
		const host = new WebThreadHost({ size: 3 })
		onTestFinished(() => host.destroy())
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
		await host.start(SERVING_PROGRAM, { control: control.buffer })
		expect(Atomics.load(control, CONTROL_SLOTS.ready)).toBe(3)
		await expect(host.start(SERVING_PROGRAM, { control: control.buffer })).rejects.toMatchObject({
			code: 'ARGUMENT',
			message: expect.stringContaining('already started'),
		})
		expect(Atomics.load(control, CONTROL_SLOTS.ready)).toBe(3)
		for (const opcode of [THREAD_OPCODES.multiply, THREAD_OPCODES.attend, THREAD_OPCODES.gate]) {
			Atomics.store(control, CONTROL_SLOTS.done, 0)
			sendThreadCommand(control, opcode)
			await waitForCondition(
				'every worker counts the command done',
				() => Atomics.load(control, CONTROL_SLOTS.done) === 3,
				{ budget: PROGRESS_WAIT },
			)
			expect(() => host.wait(control, CONTROL_SLOTS.done, 3, 0)).not.toThrow()
		}
		sendThreadCommand(control, THREAD_OPCODES.stop)
		await waitForCondition(
			'every worker leaves its command loop',
			() => Atomics.load(control, CONTROL_SLOTS.ready) === 0,
			{ budget: PROGRESS_WAIT },
		)
		// A Web Worker whose program returned stays alive and silent, so a wait on a slot no worker
		// changes neither wakes nor fails.
		const started = performance.now()
		expect(() => host.wait(control, CONTROL_SLOTS.ready, 0, 30)).not.toThrow()
		expect(performance.now() - started).toBeGreaterThanOrEqual(29)
	})

	it('runs strict shares on two workers to the bits of the serial executor', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const executor = new ThreadExecutor(new WebThreadHost({ size: 2 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		await executor.start(threaded)
		await serial.start(single)
		for (const executed of [executor, serial]) {
			executed.multiply(MULTIPLY)
			executed.attend(ATTEND)
			executed.gate(GATE)
		}
		const products = 37 * 37
		const outputs = 5 * TEST_ARCHITECTURE.dimension
		const gated = GATE.count * GATE.width
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + GATE.output, gated),
				readRegion(single.memory, ACTIVATIONS + GATE.output, gated),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ACTIVATIONS + 4096, products),
				readRegion(single.memory, ACTIVATIONS + 4096, products),
			),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(threaded.memory, ATTENTION, outputs),
				readRegion(single.memory, ATTENTION, outputs),
			),
		).toBe(true)
		await serial.destroy()
		await executor.destroy()
		expect(captureError(() => executor.multiply(MULTIPLY))).toMatchObject({ code: 'DESTROYED' })
	})
})
