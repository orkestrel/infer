import { createRecorder, requireValue } from '@orkestrel/test'
import { KernelForward } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyWeights,
	computeReferenceFeature,
	computeReferenceLogits,
	computeRelativeError,
	createBackboneOptions,
	createRecordingExecutor,
	createRoundOptions,
	matchesBits,
	predictCold,
	TINY_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const WEIGHTS = buildTinyWeights()
const TOKENS: readonly number[] = [263, 0, 5, 200, 33, 17, 90]

describe('KernelForward', () => {
	it('embeds the feature and predicts the logits of the independent reference forward within 1e-5, at every depth', async () => {
		const options = await createBackboneOptions(BASE, 12)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(options)
		for (const depth of [1, 2, 3]) {
			const feature = await forward.embed({ tokens: TOKENS, depth, check: () => undefined })
			expect(feature).toHaveLength(TINY_ARCHITECTURE.dimension)
			expect(
				computeRelativeError(
					computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, TOKENS, depth),
					feature,
				),
			).toBeLessThan(1e-5)
		}
		const logits = await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
		expect(logits).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		expect(
			computeRelativeError(computeReferenceLogits(WEIGHTS, TINY_ARCHITECTURE, TOKENS), logits),
		).toBeLessThan(1e-5)
		expect(
			computeRelativeError(
				computeReferenceLogits(WEIGHTS, TINY_ARCHITECTURE, TOKENS.slice(0, -1)),
				logits,
			),
		).toBeGreaterThan(1e-3)
	})

	it("calls its command's check before each block after the first, and rejects at the block whose check throws", async () => {
		const options = await createBackboneOptions(BASE, 12)
		onTestFinished(() => options.executor.destroy())
		const recording = createRecordingExecutor(options.executor)
		const forward = new KernelForward({ ...options, executor: recording.executor })
		const checks = createRecorder<readonly []>()
		await forward.embed({ tokens: TOKENS, depth: 1, check: checks.handler })
		expect(checks.count).toBe(0)
		await forward.predict({ sequence: TOKENS, past: 0, check: checks.handler })
		expect(checks.count).toBe(TINY_ARCHITECTURE.layers - 1)
		const reason = new Error('stop')
		const stops = createRecorder<readonly []>()
		const before = recording.multiplies.count
		await expect(
			forward.predict({
				sequence: TOKENS,
				past: 0,
				check: () => {
					stops.handler()
					if (stops.count === 2) throw reason
				},
			}),
		).rejects.toBe(reason)
		// Two blocks of four projections each ran before the third block's check threw.
		expect(recording.multiplies.count - before).toBe(8)
	})

	it('copies the delta state before the checked rows of a round, restores it, and continues to the bits of a cold forward, which skipping the restore misses', async () => {
		const prompt = [72, 101, 108]
		const sequence = [...prompt, 108, 111, 32]
		const kept = [...prompt, 108, 9]
		const cold = await predictCold(HYBRID, kept, TINY_HYBRID_LIMIT)
		const readings = await Promise.all(
			[true, false].map(async (restored) => {
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				onTestFinished(() => options.executor.destroy())
				const forward = new KernelForward(options)
				const round = await forward.verify({ sequence, past: 0, count: 3, check: () => undefined })
				expect([round.states.length, round.logits.length]).toStrictEqual([3, 3])
				const state = requireValue(round.state, 'the delta state')
				expect(state.past).toBe(prompt.length)
				if (restored) await forward.restore({ state, count: 1 })
				const logits = await forward.predict({ sequence: kept, past: 4, check: () => undefined })
				return matchesBits(logits, cold)
			}),
		)
		expect(readings).toStrictEqual([true, false])
	})

	it('keeps no delta state from a round on a base of attention blocks alone', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(options)
		const round = await forward.verify({
			sequence: TOKENS,
			past: 0,
			count: 2,
			check: () => undefined,
		})
		expect(round.state).toBeUndefined()
		expect(round.logits.map((row) => row.length)).toStrictEqual([
			TINY_ARCHITECTURE.vocabulary,
			TINY_ARCHITECTURE.vocabulary,
		])
		expect(
			matchesBits(
				requireValue(round.logits[1], 'the last row'),
				await predictCold(BASE, TOKENS, 16),
			),
		).toBe(true)
	})

	it('refuses every command after destroy with DESTROYED, and a second destroy does nothing', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(options)
		const round = await forward.verify({
			sequence: [72, 101, 108],
			past: 0,
			count: 1,
			check: () => undefined,
		})
		const state = requireValue(round.state, 'the delta state')
		await forward.destroy()
		await expect(forward.destroy()).resolves.toBeUndefined()
		const destroyed = { code: 'DESTROYED' }
		await expect(
			forward.embed({ tokens: [72], depth: 1, check: () => undefined }),
		).rejects.toMatchObject(destroyed)
		await expect(
			forward.predict({ sequence: [72], past: 0, check: () => undefined }),
		).rejects.toMatchObject(destroyed)
		await expect(
			forward.verify({ sequence: [72], past: 0, count: 1, check: () => undefined }),
		).rejects.toMatchObject(destroyed)
		await expect(forward.restore({ state, count: 0 })).rejects.toMatchObject(destroyed)
	})
})
