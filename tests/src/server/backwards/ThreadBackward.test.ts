import { requireValue } from '@orkestrel/test'
import { isAdapterOptions, isInferError, isSectionOptions } from '@src/core'
import { createThreadBackward, ThreadBackward } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	createBackboneOptions,
	matchesParameterSnapshots,
	runBackwardSteps,
} from '../../../setup.js'
import {
	BACKWARD_ENTRY,
	BACKWARD_EXITING_ENTRY,
	BACKWARD_LOOSE_ENTRY,
	buildForwardBases,
	loadThreadBackwardPair,
} from '../../../setupServer.js'

const BASES = buildForwardBases()
const [LLAMA] = BASES
const SPAN = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 } as const

describe('ThreadBackward', { timeout: 30_000 }, () => {
	it.for(BASES)(
		'matches KernelBackward bit-for-bit across adapter configure, zero, accumulate, step, snapshot, restore, and export on %s',
		async ([, base, limit]) => {
			const pair = await loadThreadBackwardPair(base, limit)
			onTestFinished(() => pair.destroy())
			expect(pair.thread).toBeInstanceOf(ThreadBackward)
			const plan = {
				mode: 'adapter' as const,
				segment: 4,
				adapter: { rank: 4, alpha: 8, seed: 17 },
			}
			await pair.thread.configure(plan)
			await pair.kernel.configure(plan)
			const threadRun = await runBackwardSteps(pair.thread, SPAN, 1, 3, 2e-2)
			const kernelRun = await runBackwardSteps(pair.kernel, SPAN, 1, 3, 2e-2)
			expect(threadRun.losses).toStrictEqual(kernelRun.losses)
			expect(threadRun.norms).toStrictEqual(kernelRun.norms)
			const threadSnap = await pair.thread.snapshot()
			const kernelSnap = await pair.kernel.snapshot()
			expect(matchesParameterSnapshots(threadSnap, kernelSnap)).toBe(true)

			await pair.thread.restore(threadSnap)
			await pair.kernel.restore(kernelSnap)
			const threadResume = await runBackwardSteps(pair.thread, SPAN, 4, 2, 2e-2)
			const kernelResume = await runBackwardSteps(pair.kernel, SPAN, 4, 2, 2e-2)
			expect(threadResume.losses).toStrictEqual(kernelResume.losses)
			expect(threadResume.norms).toStrictEqual(kernelResume.norms)
			expect(
				matchesParameterSnapshots(await pair.thread.snapshot(), await pair.kernel.snapshot()),
			).toBe(true)

			const threadExport = await pair.thread.export()
			const kernelExport = await pair.kernel.export()
			expect(isAdapterOptions(threadExport)).toBe(true)
			expect(isAdapterOptions(kernelExport)).toBe(true)
			expect(threadExport.digest).toBe(kernelExport.digest)
		},
	)

	it.for(BASES)(
		'matches KernelBackward bit-for-bit across LISA section rotation, snapshot, restore, and export on %s',
		async ([, base, limit]) => {
			const pair = await loadThreadBackwardPair(base, limit)
			onTestFinished(() => pair.destroy())
			const plan = {
				mode: 'section' as const,
				segment: 4,
				section: { blocks: 1, interval: 2, norms: true, format: 'BF16' as const },
			}
			await pair.thread.configure(plan)
			await pair.kernel.configure(plan)
			const threadRun = await runBackwardSteps(pair.thread, SPAN, 1, 4, 1e-2)
			const kernelRun = await runBackwardSteps(pair.kernel, SPAN, 1, 4, 1e-2)
			expect(threadRun.losses).toStrictEqual(kernelRun.losses)
			expect(threadRun.norms).toStrictEqual(kernelRun.norms)
			const threadSnap = await pair.thread.snapshot()
			const kernelSnap = await pair.kernel.snapshot()
			expect(matchesParameterSnapshots(threadSnap, kernelSnap)).toBe(true)

			const threadExport = await pair.thread.export()
			const kernelExport = await pair.kernel.export()
			expect(isSectionOptions(threadExport)).toBe(true)
			expect(isSectionOptions(kernelExport)).toBe(true)
			expect(threadExport.digest).toBe(kernelExport.digest)
		},
	)

	it('refuses a non-shared WebAssembly memory with the ARGUMENT code', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const serial = await createBackboneOptions(base, limit)
		onTestFinished(() => serial.executor.destroy())
		const fault = await createThreadBackward({
			context: serial.context,
			weights: serial.weights,
			base: serial.digest,
			address: BACKWARD_ENTRY,
		}).catch((error: unknown) => error)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({ code: 'ARGUMENT' })
	})

	it('rejects aborted signals with the ABORT code and rejects calls on a destroyed worker with DESTROYED', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const pair = await loadThreadBackwardPair(base, limit)
		onTestFinished(() => pair.destroy())
		await pair.thread.configure({
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, seed: 5 },
		})
		const controller = new AbortController()
		controller.abort('stop')
		const abortedAccumulate = await pair.thread
			.accumulate(SPAN, controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(abortedAccumulate)).toBe(true)
		expect(abortedAccumulate).toMatchObject({ code: 'ABORT' })

		const abortedExport = await pair.thread
			.export(controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(abortedExport)).toBe(true)
		expect(abortedExport).toMatchObject({ code: 'ABORT' })

		await pair.thread.destroy()
		await pair.thread.destroy()
		const destroyedFault = await pair.thread.zero().catch((error: unknown) => error)
		expect(isInferError(destroyedFault)).toBe(true)
		expect(destroyedFault).toMatchObject({ code: 'DESTROYED' })
	})

	it('rejects with the THREAD code on unexpected worker exit and malformed worker reply', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const exiting = await loadThreadBackwardPair(base, limit, {
			address: BACKWARD_EXITING_ENTRY,
		})
		onTestFinished(() => exiting.destroy())
		const exitFault = await exiting.thread
			.configure({ mode: 'adapter', adapter: { rank: 2, alpha: 4 } })
			.catch((error: unknown) => error)
		expect(isInferError(exitFault)).toBe(true)
		expect(exitFault).toMatchObject({ code: 'THREAD' })

		const loose = await loadThreadBackwardPair(base, limit, {
			address: BACKWARD_LOOSE_ENTRY,
		})
		onTestFinished(() => loose.destroy())
		const looseFault = await loose.thread
			.configure({ mode: 'adapter', adapter: { rank: 2, alpha: 4 } })
			.catch((error: unknown) => error)
		expect(isInferError(looseFault)).toBe(true)
		expect(looseFault).toMatchObject({ code: 'THREAD' })
	})
})
