import { createRecorder, requireValue } from '@orkestrel/test'
import { Backbone, KernelForward } from '@src/core'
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
	createRecordingForward,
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
const FAMILIES: ReadonlyArray<readonly [base: Uint8Array<ArrayBuffer>, limit: number]> = [
	[BASE, 16],
	[HYBRID, TINY_HYBRID_LIMIT],
]

describe('KernelForward', () => {
	it("saves a sequence's cache and loads it back after another sequence, so a predict continues it to the bits of a cold forward, which skipping the load misses", async () => {
		const saved = [72, 101, 108, 108]
		const next = [...saved, 111]
		const readings = await Promise.all(
			FAMILIES.flatMap(([base, limit]) =>
				[true, false].map(async (loaded) => {
					const options = await createBackboneOptions(base, limit)
					onTestFinished(() => options.executor.destroy())
					const forward = new KernelForward(options)
					await forward.predict({ sequence: saved, past: 0, check: () => undefined })
					const cache = await forward.save({ rows: saved.length })
					await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
					if (loaded) await forward.load({ state: cache })
					const logits = await forward.predict({
						sequence: next,
						past: saved.length,
						check: () => undefined,
					})
					return matchesBits(logits, await predictCold(base, next, limit))
				}),
			),
		)
		expect(readings).toStrictEqual([true, false, true, false])
	})

	it("copies each attention block's first rows of keys and values, and the delta blocks' state after them on a hybrid base alone", async () => {
		const copies = await Promise.all(
			FAMILIES.map(async ([base, limit]) => {
				const options = await createBackboneOptions(base, limit)
				onTestFinished(() => options.executor.destroy())
				const forward = new KernelForward(options)
				await forward.predict({ sequence: TOKENS.slice(0, 5), past: 0, check: () => undefined })
				const cache = await forward.save({ rows: 5 })
				return [
					cache.rows,
					cache.keys.map((rows) => rows.length),
					cache.values.map((rows) => rows.length),
					cache.delta?.past,
					cache.delta?.windows.length,
				]
			}),
		)
		// The tiny decoder runs 3 attention blocks of 2 key-value heads of 4 lanes; the tiny hybrid base
		// runs 3 delta blocks and 1 attention block of 2 key-value heads of 16 lanes.
		expect(copies).toStrictEqual([
			[5, [40, 40, 40], [40, 40, 40], undefined, undefined],
			[5, [160], [160], 5, 3],
		])
	})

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

	it('copies no delta state from a round from row 0, whose forward clears every block, and still copies one past row 0', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(options)
		await forward.predict({ sequence: [1, 2, 3, 4], past: 0, check: () => undefined })
		const whole = await forward.verify({
			sequence: [5, 6, 7],
			past: 0,
			count: 3,
			check: () => undefined,
		})
		expect(whole.state).toBeUndefined()
		const later = await forward.verify({
			sequence: [5, 6, 7, 8],
			past: 3,
			count: 1,
			check: () => undefined,
		})
		expect(requireValue(later.state, 'the later round').past).toBe(3)
	})

	it('copies the delta state of a round whose checked rows start at row 1, which a backbone restores to resume from there', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(options))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => backbone.destroy())
		await backbone.verify([5, 6, 7], 2)
		const logits = await backbone.predict([5, 6, 9])
		// The restore replays the kept row 1, so the predict runs from cache row 2 alone.
		expect(recording.commands.calls).toStrictEqual([
			['verify', 0],
			['restore', undefined],
			['predict', 2],
		])
		expect(matchesBits(logits, await predictCold(HYBRID, [5, 6, 9], TINY_HYBRID_LIMIT))).toBe(true)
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
		await expect(
			forward.prefill({ sequence: [72], past: 0, check: () => undefined }),
		).rejects.toMatchObject(destroyed)
		await expect(forward.restore({ state, count: 0 })).rejects.toMatchObject(destroyed)
	})

	it('prefills each row to the state a one-row round gives at it and the last row to the logits of a cold predict, bit for bit, on a hybrid and an attention base', async () => {
		const cases = [
			{ base: HYBRID, limit: TINY_HYBRID_LIMIT, sequence: [72, 101, 108, 108, 111, 32] },
			{ base: BASE, limit: 16, sequence: TOKENS },
		]
		for (const { base, limit, sequence } of cases) {
			const options = await createRoundOptions(base, limit)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(options)
			const opening = await forward.prefill({ sequence, past: 0, check: () => undefined })
			expect(opening.states.map((row) => row.length)).toStrictEqual(
				sequence.map(() => options.context.architecture.dimension),
			)
			expect(matchesBits(opening.logits, await predictCold(base, sequence, limit))).toBe(true)
			const single = await createRoundOptions(base, limit)
			onTestFinished(() => single.executor.destroy())
			const rounds = new KernelForward(single)
			const matched: boolean[] = []
			for (const row of sequence.keys()) {
				const round = await rounds.verify({
					sequence: sequence.slice(0, row + 1),
					past: 0,
					count: 1,
					check: () => undefined,
				})
				matched.push(
					matchesBits(
						requireValue(opening.states[row], 'the prefilled row'),
						requireValue(round.states[0], 'the round row'),
					),
				)
			}
			expect(matched).toStrictEqual(sequence.map(() => true))
		}
	})

	it('prefills the rows after the ones its caches hold to the states and logits of a cold prefill', async () => {
		const sequence = [72, 101, 108, 108, 111, 32]
		const readings = await Promise.all(
			[0, 3].map(async (past) => {
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				onTestFinished(() => options.executor.destroy())
				const forward = new KernelForward(options)
				if (past > 0) {
					await forward.predict({
						sequence: sequence.slice(0, past),
						past: 0,
						check: () => undefined,
					})
				}
				return forward.prefill({ sequence, past, check: () => undefined })
			}),
		)
		const [cold, warm] = readings
		const full = requireValue(cold, 'the cold prefill')
		const part = requireValue(warm, 'the warm prefill')
		expect(part.states).toHaveLength(sequence.length - 3)
		expect(
			part.states.map((row, index) =>
				matchesBits(row, requireValue(full.states[index + 3], 'the cold row')),
			),
		).toStrictEqual([true, true, true])
		expect(matchesBits(part.logits, full.logits)).toBe(true)
		// The rows the caches held are not in the warm result: its first state is row 3's, not row 0's.
		expect(
			matchesBits(
				requireValue(part.states[0], 'the first warm row'),
				requireValue(full.states[0], 'the first cold row'),
			),
		).toBe(false)
	})
})
