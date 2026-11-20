import { captureError } from '@orkestrel/test'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import {
	computeActivationOffset,
	computeProjection,
	KERNEL_PROGRAM,
	LearnError,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	createContext,
	MALFORMED_PROGRAMS,
	matchesBits,
	readRegion,
	SILENT_PROGRAM,
	SLOT_PROGRAM,
	TEST_ARCHITECTURE,
} from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = { weight: 0, rows: 37, columns: 64, input: 0, output: 4096, count: 37 }
const ATTEND = { layer: 1, count: 5, past: 7 }
const GATE = { input: 18_000, output: 30_000, width: 160, count: 37 }

// A page shares memory with workers only when its document arrives with the
// Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers that make it
// crossOriginIsolated; without them Chromium withholds SharedArrayBuffer. The tester page's
// headers come from the vendored Vitest browser configuration, which serves neither, so this page
// proves the refusals, and `tests/src/browser/helpers.test.ts` proves the failure listeners every
// worker gets. The isolated path, a caller program writing every slot, KERNEL_PROGRAM through
// ThreadExecutor matching PARITY_DIGEST, and a worker that fails after the start waking a spinning
// wait with THREAD, is proved by the on-demand probe `node tmp/probes/thread-program/run.ts`, which
// serves an isolated page.
const ISOLATED = globalThis.crossOriginIsolated === true

describe('WebThreadHost', () => {
	it('sizes itself one below the hardware concurrency, or as told', () => {
		expect(new WebThreadHost().size).toBe(Math.max(1, navigator.hardwareConcurrency - 1))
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

	it.runIf(!ISOLATED)('refuses to start on a page that is not cross-origin isolated', async () => {
		const host = new WebThreadHost({ size: 2 })
		expect(typeof SharedArrayBuffer).toBe('undefined')
		// A page that is not isolated cannot build the SharedArrayBuffer a ThreadContext holds, so
		// the call goes through Reflect.apply; the host refuses before it reads the context.
		await expect(Reflect.apply(host.start, host, [KERNEL_PROGRAM, {}])).rejects.toMatchObject({
			code: 'HOST',
		})
		expect(captureError(() => new ThreadExecutor(host))).toMatchObject({ code: 'HOST' })
	})

	it.runIf(!ISOLATED)(
		'refuses a caller program with the HOST code before it creates a worker',
		async () => {
			const host = new WebThreadHost({ size: 2, timeout: 200 })
			// The setup carries no SharedArrayBuffer, which this page withholds, so the call goes
			// through Reflect.apply. A second start refuses with HOST again rather than reporting the
			// host already started, so the first refusal registered no worker.
			for (const attempt of [1, 2]) {
				await expect(
					Reflect.apply(host.start, host, [SLOT_PROGRAM, { attempt }]),
				).rejects.toMatchObject({ code: 'HOST', context: { isolated: false } })
			}
			await host.destroy()
			await expect(Reflect.apply(host.start, host, [SLOT_PROGRAM, {}])).rejects.toMatchObject({
				code: 'DESTROYED',
			})
		},
	)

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

	it.runIf(ISOLATED)(
		'rejects with ABORT and the reason as its cause when the caller aborts mid-start with a learn error',
		async () => {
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
		},
	)

	it.runIf(ISOLATED)(
		'runs strict shares on two workers to the bits of the serial executor',
		async () => {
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
		},
	)
})
