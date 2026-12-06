import {
	captureError,
	requireValue,
	waitForCondition,
	waitForDelay,
	waitForEvent,
} from '@orkestrel/test'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import {
	computeActivationOffset,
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
// Where a module worker imports the host from: the page's own dev server, as the test runs it.
const HOST_HREF = new URL('../../../../src/browser/hosts/WebThreadHost.ts', import.meta.url).href
// Where a module worker imports the executor and the control layout from, the same way.
const CORE_HREF = new URL('../../../../src/core/index.ts', import.meta.url).href
// A module worker that records each `Atomics.wait` timeout, delegating to the real call, loads the
// host, and runs one `wait` a message names, then reports the readings: whether every slice held at
// most 50 ms, whether the wait took more than one slice, whether it ran at least 110 ms or under
// 1,000 ms, and the code and name of what it threw.
const WAIT_WORKER = `const slices = []
const park = Atomics.wait
Atomics.wait = (array, index, value, timeout) => {
	slices.push(timeout)
	return park.call(Atomics, array, index, value, timeout)
}
const { WebThreadHost } = await import(${JSON.stringify(HOST_HREF)})
const report = (started, caught) => {
	const elapsed = performance.now() - started
	postMessage({
		kind: 'report',
		elapsed,
		slices: [...slices],
		bounded: slices.length >= 1 && slices.every((slice) => slice > 0 && slice <= 50),
		multiple: slices.length >= 2,
		slow: elapsed >= 110,
		fast: elapsed < 1000,
		code: caught === undefined ? undefined : caught.code,
		name: caught === undefined ? undefined : caught.name,
	})
}
self.addEventListener('message', async ({ data }) => {
	const control = new Int32Array(data.control)
	slices.length = 0
	if (data.kind === 'timeout' || data.kind === 'wake') {
		const host = new WebThreadHost({ size: 1 })
		const started = performance.now()
		host.wait(control, 0, 0, data.timeout)
		report(started, undefined)
		return
	}
	const host = new WebThreadHost({ size: 2 })
	await host.start({ source: data.source }, { control: data.control })
	slices.length = 0
	Atomics.store(control, data.slots.opcode, data.opcode)
	Atomics.add(control, data.slots.generation, 1)
	Atomics.notify(control, data.slots.generation)
	const started = performance.now()
	let caught
	try {
		host.wait(control, data.slots.done, 0, 2000)
	} catch (error) {
		caught = error
	}
	report(started, caught)
	await host.destroy()
})
postMessage({ kind: 'loaded' })
`
// Three kernel modules over a shared memory (`env.memory`, 0 to 65,536 pages) that export only
// `bias(target, bias, width, start, end)` and `copy(target, source, width, pitch, stride, start,
// end)`. In the first, `bias` does nothing and `copy` traps on the share that starts at row 0, a
// worker's; in the second, `bias` does nothing and `copy` traps on the share that ends at row 2, the
// calling thread's tail of a two-row copy; in the third, `bias` parks the share that starts at row 0
// in `memory.atomic.wait32` on memory word 0 for up to 2 s, and `copy` does nothing.
const WORKER_TRAP_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x02, 0x12, 0x01,
	0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03, 0x00, 0x80, 0x80,
	0x04, 0x03, 0x03, 0x02, 0x00, 0x01, 0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00,
	0x04, 0x63, 0x6f, 0x70, 0x79, 0x00, 0x01, 0x0a, 0x0e, 0x02, 0x02, 0x00, 0x0b, 0x09, 0x00, 0x20,
	0x05, 0x45, 0x04, 0x40, 0x00, 0x0b, 0x0b,
])
const CALLER_TRAP_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x02, 0x12, 0x01,
	0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03, 0x00, 0x80, 0x80,
	0x04, 0x03, 0x03, 0x02, 0x00, 0x01, 0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00,
	0x04, 0x63, 0x6f, 0x70, 0x79, 0x00, 0x01, 0x0a, 0x10, 0x02, 0x02, 0x00, 0x0b, 0x0b, 0x00, 0x20,
	0x06, 0x41, 0x02, 0x46, 0x04, 0x40, 0x00, 0x0b, 0x0b,
])
const STALL_RING_BYTES = Uint8Array.from([
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x13, 0x02, 0x60, 0x05, 0x7f, 0x7f, 0x7f,
	0x7f, 0x7f, 0x00, 0x60, 0x07, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x02, 0x12, 0x01,
	0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03, 0x00, 0x80, 0x80,
	0x04, 0x03, 0x03, 0x02, 0x00, 0x01, 0x07, 0x0f, 0x02, 0x04, 0x62, 0x69, 0x61, 0x73, 0x00, 0x00,
	0x04, 0x63, 0x6f, 0x70, 0x79, 0x00, 0x01, 0x0a, 0x1c, 0x02, 0x17, 0x00, 0x20, 0x03, 0x45, 0x04,
	0x40, 0x41, 0x00, 0x41, 0x00, 0x42, 0x80, 0xa8, 0xd6, 0xb9, 0x07, 0xfe, 0x01, 0x02, 0x00, 0x1a,
	0x0b, 0x0b, 0x02, 0x00, 0x0b,
])
// The ring the fault cases record: a bias of four 4096-element rows, which two workers and the
// calling thread share a row, a row, and two rows of, then a copy of those rows to disjoint rows,
// shared the same way, or of two 8192-element rows, which one worker and the calling thread share.
const RING_BIAS = { bias: 0, target: 4096, count: 4, width: 4096 }
const RING_COPY = {
	source: 4096,
	target: 20_480,
	count: 4,
	width: 4096,
	stride: 4096,
	pitch: 4096,
}
const TAIL_COPY = {
	source: 4096,
	target: 20_480,
	count: 2,
	width: 8192,
	stride: 8192,
	pitch: 8192,
}
// A module worker that loads the host and the executor, and on each message records the message's
// bias and copy as one ring over the message's module and memory, runs it over a nested two-worker
// host in its own scope, whose `wait` parks in `Atomics.wait` slices, then
// reports the fault's code and context, whether `execute` ended under the message's bound, whether
// a second `execute` threw the same fault, and that `destroy` resolved. On `timeout`, worker 0 parks
// on memory word 0 and the host's `wait` runs one slice of at most 40 ms, then moves the clock past
// `THREAD_TIMEOUT`; the worker then polls up to 200 ms for the surviving worker to leave the ring
// and wakes word 0.
const RING_WORKER = `const { WebThreadHost } = await import(${JSON.stringify(HOST_HREF)})
const { CONTROL_SLOTS, THREAD_TIMEOUT, ThreadExecutor } = await import(${JSON.stringify(CORE_HREF)})
const originalNow = performance.now.bind(performance)
const run = async (data) => {
	const stall = data.kind === 'timeout'
	const host = new WebThreadHost({ size: 2 })
	const shift = { ms: 0 }
	const captured = { control: undefined }
	const executor = stall
		? new ThreadExecutor({
				size: 2,
				start: (program, setup, signal) => {
					captured.control = new Int32Array(setup.control)
					return host.start(program, setup, signal)
				},
				wait: (control, index, value, timeout) => {
					host.wait(control, index, value, Math.min(timeout, 40))
					shift.ms = THREAD_TIMEOUT
				},
				destroy: () => host.destroy(),
			})
		: new ThreadExecutor(host)
	const words = new Int32Array(data.memory.buffer)
	await executor.start({
		memory: data.memory,
		module: new WebAssembly.Module(data.bytes),
		strict: true,
		architecture: data.architecture,
		limit: data.limit,
	})
	executor.defer()
	executor.bias(data.bias)
	executor.copy(data.copy)
	if (stall) {
		Atomics.store(words, 0, 0)
		Object.defineProperty(performance, 'now', {
			configurable: true,
			writable: true,
			value: () => originalNow() + shift.ms,
		})
	}
	const started = originalNow()
	let fault
	try {
		executor.execute()
	} catch (error) {
		fault = error
	} finally {
		Object.defineProperty(performance, 'now', {
			configurable: true,
			writable: true,
			value: originalNow,
		})
	}
	const elapsed = originalNow() - started
	let latched = false
	try {
		executor.execute()
	} catch (error) {
		latched = fault !== undefined && error === fault
	}
	let peerExited = false
	if (stall) {
		const until = originalNow() + 200
		while (!peerExited && originalNow() < until) {
			peerExited = Atomics.load(captured.control, CONTROL_SLOTS.done) >= 1
			if (!peerExited) await new Promise((resolve) => setTimeout(resolve, 5))
		}
		Atomics.store(words, 0, 1)
		Atomics.notify(words, 0)
	}
	await executor.destroy()
	const context = (fault && fault.context) || {}
	return {
		kind: 'report',
		scenario: data.kind,
		elapsed,
		quick: elapsed < data.bound,
		code: fault && fault.code,
		worker: context.worker,
		name: context.name,
		progress: context.progress,
		length: context.length,
		peerExited,
		latched,
		destroyed: true,
	}
}
self.addEventListener('message', ({ data }) => {
	run(data).then(
		(report) => postMessage(report),
		(error) => postMessage({ kind: 'report', scenario: data.kind, error: String(error) }),
	)
})
postMessage({ kind: 'loaded' })
`

// `tests/setupIsolation.ts` refuses a tester page that is not cross-origin isolated, so this page
// holds SharedArrayBuffer and every case that starts a host passes the isolation check and runs Web
// Workers sharing its memory. `tests/src/core/helpers.test.ts` proves the HOST refusal through
// `checkIsolation`.
describe('WebThreadHost', () => {
	it('sizes itself to one fewer than logical processors by default, or as told', () => {
		const logical = navigator.hardwareConcurrency
		const expected = Math.max(1, logical - 1)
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

	it('parks a wait inside a worker scope in Atomics.wait slices of at most 50 ms, wakes it on a store and a notify, and wakes it on a worker fault', async () => {
		const url = URL.createObjectURL(new Blob([WAIT_WORKER], { type: 'text/javascript' }))
		const worker = new Worker(url, { type: 'module' })
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const loaded = waitForEvent<[MessageEvent<unknown>]>(
			(listener) => {
				worker.addEventListener('message', listener, { once: true })
				return () => worker.removeEventListener('message', listener)
			},
			'the worker loads the host',
			{ budget: 10_000 },
		)
		await loaded
		const control = new Int32Array(new SharedArrayBuffer(2 * Int32Array.BYTES_PER_ELEMENT))
		const timed = waitForEvent<[MessageEvent<unknown>]>(
			(listener) => {
				worker.addEventListener('message', listener, { once: true })
				return () => worker.removeEventListener('message', listener)
			},
			'the timed wait reports',
			{ budget: 10_000 },
		)
		worker.postMessage({ kind: 'timeout', control: control.buffer, timeout: 120 })
		const [timedReply] = await timed
		expect(timedReply.data).toMatchObject({ bounded: true, multiple: true, slow: true })
		const woken = waitForEvent<[MessageEvent<unknown>]>(
			(listener) => {
				worker.addEventListener('message', listener, { once: true })
				return () => worker.removeEventListener('message', listener)
			},
			'the parked wait reports',
			{ budget: 10_000 },
		)
		worker.postMessage({ kind: 'wake', control: control.buffer, timeout: 5_000 })
		await waitForDelay(200)
		Atomics.store(control, 0, 1)
		Atomics.notify(control, 0)
		const [wokenReply] = await woken
		expect(wokenReply.data).toMatchObject({ bounded: true, multiple: true, fast: true })
		const [, program] = requireValue(RAISING_PROGRAMS[0], 'a raising program')
		const slots = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
		const faulted = waitForEvent<[MessageEvent<unknown>]>(
			(listener) => {
				worker.addEventListener('message', listener, { once: true })
				return () => worker.removeEventListener('message', listener)
			},
			'the nested host reports its fault',
			{ budget: 10_000 },
		)
		worker.postMessage({
			kind: 'fault',
			control: slots.buffer,
			source: program.source,
			opcode: THREAD_OPCODES.multiply,
			slots: {
				opcode: CONTROL_SLOTS.opcode,
				generation: CONTROL_SLOTS.generation,
				done: CONTROL_SLOTS.done,
			},
		})
		const [faultedReply] = await faulted
		expect(faultedReply.data).toMatchObject({
			bounded: true,
			fast: true,
			code: 'THREAD',
			name: 'InferError',
		})
	}, 30_000)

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
		const owned = new InferError('caller reason', { code: 'FORMAT' })
		await expect(
			Reflect.apply(host.start, host, [SLOT_PROGRAM, {}, AbortSignal.abort(owned)]),
		).rejects.toMatchObject({ code: 'ABORT', cause: owned })
		await host.destroy()
	})

	it('rejects with ABORT and the reason as its cause when the caller aborts mid-start with an infer error', async () => {
		const host = new WebThreadHost({ size: 2, timeout: 10_000 })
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
			expect(isInferError(refusal) && refusal.context).toStrictEqual(context(2))
			expect(String(refusal)).toContain('Worker thread 2 failed after it started')
			const resumed = performance.now()
			const next = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, FAULT_WAIT))
			expect(performance.now() - resumed).toBeLessThan(FAULT_WAIT / 2)
			expect(isInferError(next) && next.context).toStrictEqual(context(2))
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
		expect(isInferError(refusal) && refusal.context).toStrictEqual({ worker: 2, ...trap })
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

	it('runs a recorded ring of six commands on two workers to the bits of the serial executor', async () => {
		const threaded = createContext({ shared: true })
		const single = createContext({ shared: true })
		const executor = new ThreadExecutor(new WebThreadHost({ size: 2 }))
		const serial = new SerialExecutor()
		onTestFinished(() => executor.destroy())
		onTestFinished(() => serial.destroy())
		await executor.start(threaded)
		await serial.start(single)
		const words = threaded.memory.buffer.byteLength / 4
		const addition = { base: words - 65_536, source: words - 32_768, length: 16_384 }
		// Overlapping rows run on the calling thread alone; disjoint rows split across the workers.
		const overlapping = {
			source: words - 49_136,
			target: words - 49_152,
			width: 64,
			count: 64,
			stride: 64,
			pitch: 64,
		}
		const disjoint = {
			source: words - 40_960,
			target: words - 20_480,
			width: 4096,
			count: 4,
			stride: 4096,
			pitch: 4096,
		}
		executor.defer()
		for (const executed of [executor, serial]) {
			executed.multiply(MULTIPLY)
			executed.attend(ATTEND)
			executed.gate(GATE)
			executed.add(addition)
			executed.copy(overlapping)
			executed.copy(disjoint)
		}
		executor.execute()
		const slices = [
			{ offset: ACTIVATIONS + GATE.output, length: GATE.count * GATE.width },
			{ offset: ACTIVATIONS + 4096, length: 37 * 37 },
			{ offset: ATTENTION, length: 5 * TEST_ARCHITECTURE.dimension },
			{ offset: addition.base, length: addition.length },
			{ offset: overlapping.target, length: 64 * 64 },
			{ offset: disjoint.target, length: 4 * 4096 },
		]
		for (const { offset, length } of slices) {
			expect(
				matchesBits(
					readRegion(threaded.memory, offset, length),
					readRegion(single.memory, offset, length),
				),
			).toBe(true)
		}
	})

	it('latches a worker trap mid-ring as THREAD naming worker 0, and destroys cleanly', async () => {
		const executor = new ThreadExecutor(new WebThreadHost({ size: 2 }))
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
		expect(performance.now() - started).toBeLessThan(100)
		expect(fault).toMatchObject({
			code: 'THREAD',
			context: { worker: 0, name: 'RuntimeError' },
		})
		expect(captureError(() => executor.execute())).toBe(fault)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('latches a calling-thread trap mid-ring as THREAD naming worker -1, after a worker left early', async () => {
		const executor = new ThreadExecutor(new WebThreadHost({ size: 2 }))
		onTestFinished(() => executor.destroy())
		await executor.start({
			...createContext({ shared: true }),
			module: new WebAssembly.Module(CALLER_TRAP_RING_BYTES),
		})
		executor.defer()
		executor.bias(RING_BIAS)
		executor.copy(TAIL_COPY)
		const started = performance.now()
		const fault = captureError(() => executor.execute())
		expect(performance.now() - started).toBeLessThan(100)
		expect(fault).toMatchObject({
			code: 'THREAD',
			context: { worker: -1, name: 'RuntimeError' },
		})
		expect(captureError(() => executor.execute())).toBe(fault)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('times a stalled ring out with THREAD at its progress, and the surviving worker leaves it', async () => {
		const host = new WebThreadHost({ size: 2 })
		const shift = { ms: 0 }
		const captured = { control: new Int32Array(new SharedArrayBuffer(4)) }
		const originalNow = performance.now.bind(performance)
		const context = {
			...createContext({ shared: true }),
			module: new WebAssembly.Module(STALL_RING_BYTES),
		}
		const words = new Int32Array(context.memory.buffer)
		// The host's wait runs one slice of at most 40 ms, then moves the clock past the ring's bound.
		const executor = new ThreadExecutor({
			size: 2,
			start: (program, setup, signal) => {
				captured.control = new Int32Array(setup.control)
				return host.start(program, setup, signal)
			},
			wait: (control, index, value, timeout) => {
				host.wait(control, index, value, Math.min(timeout, 40))
				shift.ms = THREAD_TIMEOUT
			},
			destroy: () => host.destroy(),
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
		Atomics.store(words, 0, 0)
		executor.defer()
		executor.bias(RING_BIAS)
		executor.copy(RING_COPY)
		Object.defineProperty(performance, 'now', {
			configurable: true,
			writable: true,
			value: () => originalNow() + shift.ms,
		})
		const started = originalNow()
		const fault = captureError(() => executor.execute())
		const elapsed = originalNow() - started
		shift.ms = 0
		expect(elapsed).toBeLessThan(250)
		expect(fault).toMatchObject({ code: 'THREAD', context: { progress: 0, length: 2 } })
		await waitForCondition(
			'the surviving worker leaves the aborted ring',
			() => Atomics.load(captured.control, CONTROL_SLOTS.done) >= 1,
			{ budget: 200 },
		)
		expect(captureError(() => executor.execute())).toBe(fault)
		Atomics.store(words, 0, 1)
		Atomics.notify(words, 0)
		await expect(executor.destroy()).resolves.toBeUndefined()
	})

	it('latches worker, calling-thread, and timeout ring faults inside a worker scope, whose waits park in slices', async () => {
		const url = URL.createObjectURL(new Blob([RING_WORKER], { type: 'text/javascript' }))
		const worker = new Worker(url, { type: 'module' })
		onTestFinished(() => {
			worker.terminate()
			URL.revokeObjectURL(url)
		})
		const loaded = waitForEvent<[MessageEvent<unknown>]>(
			(listener) => {
				worker.addEventListener('message', listener, { once: true })
				return () => worker.removeEventListener('message', listener)
			},
			'the worker loads the host and the executor',
			{ budget: 10_000 },
		)
		await loaded
		const scenarios = [
			{
				kind: 'workerTrap',
				bytes: WORKER_TRAP_RING_BYTES,
				copy: RING_COPY,
				bound: 100,
				expected: { code: 'THREAD', worker: 0, name: 'RuntimeError' },
			},
			{
				kind: 'callerTrap',
				bytes: CALLER_TRAP_RING_BYTES,
				copy: TAIL_COPY,
				bound: 100,
				expected: { code: 'THREAD', worker: -1, name: 'RuntimeError' },
			},
			{
				kind: 'timeout',
				bytes: STALL_RING_BYTES,
				copy: RING_COPY,
				bound: 250,
				expected: { code: 'THREAD', progress: 0, length: 2, peerExited: true },
			},
		]
		for (const { kind, bytes, copy, bound, expected } of scenarios) {
			const context = createContext({ shared: true, compiled: false })
			const reported = waitForEvent<[MessageEvent<unknown>]>(
				(listener) => {
					worker.addEventListener('message', listener, { once: true })
					return () => worker.removeEventListener('message', listener)
				},
				`the worker reports its ${kind} ring`,
				{ budget: 10_000 },
			)
			worker.postMessage({
				kind,
				bytes,
				bias: RING_BIAS,
				copy,
				bound,
				memory: context.memory,
				architecture: TEST_ARCHITECTURE,
				limit: 48,
			})
			const [reply] = await reported
			expect(reply.data).toMatchObject({
				...expected,
				scenario: kind,
				quick: true,
				latched: true,
				destroyed: true,
			})
		}
	}, 30_000)
})
