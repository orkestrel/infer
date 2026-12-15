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
		const plan = {
			mode: 'adapter' as const,
			segment: 4,
			adapter: { rank: 2, alpha: 4, seed: 5 },
		}
		await pair.thread.configure(plan)
		await pair.kernel.configure(plan)
		const controller = new AbortController()
		controller.abort('stop')
		const abortedAccumulate = await pair.thread
			.accumulate(SPAN, controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(abortedAccumulate)).toBe(true)
		expect(abortedAccumulate).toMatchObject({ code: 'ABORT' })

		const abortedBatch = await pair.thread
			.batch([SPAN, SPAN], controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(abortedBatch)).toBe(true)
		expect(abortedBatch).toMatchObject({ code: 'ABORT' })

		await pair.thread.zero()
		await pair.kernel.zero()
		expect(await pair.thread.batch([])).toStrictEqual([])
		expect(await pair.kernel.batch([])).toStrictEqual([])
		const threadReadings = await pair.thread.batch([SPAN, { ...SPAN, scale: 0.5 }])
		const kernelReadings = await pair.kernel.batch([SPAN, { ...SPAN, scale: 0.5 }])
		expect(threadReadings).toStrictEqual(kernelReadings)
		const threadBatchNorm = await pair.thread.step({
			step: 1,
			rate: 1e-3,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		const kernelBatchNorm = await pair.kernel.step({
			step: 1,
			rate: 1e-3,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		expect(threadBatchNorm).toBe(kernelBatchNorm)

		await pair.thread.zero()
		await pair.kernel.zero()
		const threadDetailed = await pair.thread.batch([SPAN, { ...SPAN, scale: 0.5, detailed: true }])
		const kernelDetailed = await pair.kernel.batch([SPAN, { ...SPAN, scale: 0.5, detailed: true }])
		expect(threadDetailed[0]?.losses).toBeUndefined()
		expect(kernelDetailed[0]?.losses).toBeUndefined()
		expect(threadDetailed[1]?.losses).toStrictEqual(kernelDetailed[1]?.losses)
		const measureStep = {
			step: 2,
			rate: 1e-3,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0.5,
			parameters: {
				'blk.0.attn_q.weight.lora_b': { rate: 8, decay: 0 },
				'blk.0.attn_v.weight.lora_a': { rate: 0 },
			},
		}
		const threadMeasure = await pair.thread.measure(measureStep)
		const kernelMeasure = await pair.kernel.measure(measureStep)
		expect(threadMeasure).toStrictEqual(kernelMeasure)

		const cautiousStep = {
			...measureStep,
			cautious: true,
		}
		const threadCautiousMeasure = await pair.thread.measure(cautiousStep)
		const kernelCautiousMeasure = await pair.kernel.measure(cautiousStep)
		expect(threadCautiousMeasure).toStrictEqual(kernelCautiousMeasure)
		const threadCautiousNorm = await pair.thread.step(cautiousStep)
		const kernelCautiousNorm = await pair.kernel.step(cautiousStep)
		expect(threadCautiousNorm).toBe(kernelCautiousNorm)
		expect(
			matchesParameterSnapshots(await pair.kernel.snapshot(), await pair.thread.snapshot()),
		).toBe(true)

		const compensatedStep = {
			...measureStep,
			step: 3,
			rate: 1e-8,
			compensated: true,
		}
		const threadCompMeasure = await pair.thread.measure(compensatedStep)
		const kernelCompMeasure = await pair.kernel.measure(compensatedStep)
		expect(threadCompMeasure).toStrictEqual(kernelCompMeasure)
		const threadCompNorm = await pair.thread.step(compensatedStep)
		const kernelCompNorm = await pair.kernel.step(compensatedStep)
		expect(threadCompNorm).toBe(kernelCompNorm)
		const threadCompSnap = await pair.thread.snapshot()
		const kernelCompSnap = await pair.kernel.snapshot()
		expect(matchesParameterSnapshots(threadCompSnap, kernelCompSnap)).toBe(true)
		expect(
			threadCompSnap.every((state, index) => {
				const expected = kernelCompSnap[index]?.compensation
				return (
					state.compensation !== undefined &&
					expected !== undefined &&
					state.compensation.length === expected.length &&
					state.compensation.every((value, at) => Object.is(value, expected[at]))
				)
			}),
		).toBe(true)
		await pair.thread.restore(threadCompSnap)
		await pair.kernel.restore(kernelCompSnap)
		expect(
			matchesParameterSnapshots(await pair.kernel.snapshot(), await pair.thread.snapshot()),
		).toBe(true)

		const snapBeforeRefusal = await pair.thread.snapshot()
		const invalidStep = await pair.thread
			.step({
				...measureStep,
				parameters: { 'blk.99.unknown.weight': { rate: 2 } },
			})
			.catch((error: unknown) => error)
		expect(isInferError(invalidStep)).toBe(true)
		expect(invalidStep).toMatchObject({ code: 'ARGUMENT' })
		expect(matchesParameterSnapshots(snapBeforeRefusal, await pair.thread.snapshot())).toBe(true)

		const abortedExport = await pair.thread
			.export(controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(abortedExport)).toBe(true)
		expect(abortedExport).toMatchObject({ code: 'ABORT' })

		await pair.thread.zero()
		await pair.kernel.zero()
		const backingTokens = Uint32Array.of(99, 98, ...SPAN.tokens, 77)
		const backingWeights = Float32Array.of(-99, 0.25, 0, 3.5, 0.5, 0, 1.75, -99)
		const weightedViewSpan = {
			tokens: backingTokens.subarray(2, 2 + SPAN.tokens.length),
			prompt: SPAN.prompt,
			scale: 0.75,
			detailed: true,
			weights: backingWeights.subarray(1, 1 + (SPAN.tokens.length - SPAN.prompt)),
		}
		const threadWeightedAcc = await pair.thread.accumulate(weightedViewSpan)
		const kernelWeightedAcc = await pair.kernel.accumulate(weightedViewSpan)
		expect(threadWeightedAcc).toStrictEqual(kernelWeightedAcc)
		expect(backingTokens.buffer.byteLength).toBeGreaterThan(0)
		expect(backingWeights.buffer.byteLength).toBeGreaterThan(0)
		expect(backingTokens[0]).toBe(99)
		expect(backingWeights[0]).toBe(-99)

		const threadWeightedBatch = await pair.thread.batch([
			weightedViewSpan,
			{ ...SPAN, scale: -0.5, weights: Float32Array.of(0, 1, 0, 2, 0, 1) },
		])
		const kernelWeightedBatch = await pair.kernel.batch([
			weightedViewSpan,
			{ ...SPAN, scale: -0.5, weights: Float32Array.of(0, 1, 0, 2, 0, 1) },
		])
		expect(threadWeightedBatch).toStrictEqual(kernelWeightedBatch)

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
