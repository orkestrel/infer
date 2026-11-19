import { captureError } from '@orkestrel/test'
import {
	computeActivationOffset,
	computeProjection,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { WebThreadHost } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import { createContext, matchesBits, readRegion, TEST_ARCHITECTURE } from '../../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const MULTIPLY = { weight: 0, rows: 37, columns: 64, input: 0, output: 4096, count: 37 }
const ATTEND = { layer: 1, count: 5, past: 7 }
const GATE = { input: 18_000, output: 30_000, width: 160, count: 37 }

// A page shares memory with workers only when its document arrives with the
// Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers that make it
// crossOriginIsolated; without them Chromium withholds SharedArrayBuffer. The tester page's
// headers come from the vendored Vitest browser configuration, so the probe below reads which case
// this page is, and each case runs its own proof.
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
		await expect(Reflect.apply(host.start, host, [{}])).rejects.toMatchObject({ code: 'HOST' })
		expect(captureError(() => new ThreadExecutor(host))).toMatchObject({ code: 'HOST' })
	})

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
