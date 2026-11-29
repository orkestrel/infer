import { captureError, requireValue } from '@orkestrel/test'
import {
	computeMemoryLayout,
	copyDeltaState,
	DeltaMixer,
	restoreDeltaState,
	ROUND_ROWS,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	createRoundOptions,
	matchesBits,
	readRegion,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const HYBRID = buildTinyHybridBase()

describe('DeltaMixer', () => {
	it("mixes a delta block's tokens into the normed rows and its window and matrices, and clear zeroes both", async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new DeltaMixer(options)
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = layout.blocks[1]
		if (cache?.mixer !== 'delta') throw new Error('block 1 is a delta block')
		const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const size = cache.matrix + values * head * head - cache.window
		const normed = layout.activations + layout.normed
		new Float32Array(options.context.memory.buffer).fill(
			0.25,
			layout.activations + layout.residual,
			normed,
		)
		mixer.clear(1)
		expect(
			readRegion(options.context.memory, cache.window, size).every((value) => value === 0),
		).toBe(true)
		mixer.mix(1, 3, 0)
		const state = readRegion(options.context.memory, cache.window, size)
		expect(state.some((value) => value !== 0)).toBe(true)
		expect(readRegion(options.context.memory, normed, 3 * 32).every(Number.isFinite)).toBe(true)
		mixer.clear(1)
		expect(
			readRegion(options.context.memory, cache.window, size).every((value) => value === 0),
		).toBe(true)
	})

	it('refuses an architecture with no delta blocks, and a layer whose block attends, with ARGUMENT', async () => {
		const llama = await createBackboneOptions(buildTinyBase(), 8)
		onTestFinished(() => llama.executor.destroy())
		expect(captureError(() => new DeltaMixer(llama))).toMatchObject({ code: 'ARGUMENT' })
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new DeltaMixer(options)
		expect(captureError(() => mixer.mix(3, 1, 0))).toMatchObject({
			code: 'ARGUMENT',
			context: { layer: 3 },
		})
		expect(captureError(() => mixer.clear(3))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => mixer.replay(3, 1))).toMatchObject({ code: 'ARGUMENT' })
	})

	it('replays its state over the first kept rows to the bits a mix of those rows alone leaves', async () => {
		const kept = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => kept.executor.destroy())
		const alone = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => alone.executor.destroy())
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = layout.blocks[1]
		if (cache?.mixer !== 'delta') throw new Error('block 1 is a delta block')
		const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const size = cache.matrix + values * head * head - cache.window
		const residual = Float32Array.from({ length: 3 * 32 }, (_, index) => Math.sin(index))
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		new Float32Array(alone.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		const keeper = new DeltaMixer(kept)
		keeper.clear(1)
		keeper.mix(1, 1, 0)
		const state = copyDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, 1)
		keeper.mix(1, 3, 1, undefined, true)
		const single = new DeltaMixer(alone)
		single.clear(1)
		single.mix(1, 1, 0)
		single.mix(1, 2, 1)
		const expected = readRegion(alone.context.memory, cache.window, size)
		restoreDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		keeper.replay(1, 2)
		expect(matchesBits(readRegion(kept.context.memory, cache.window, size), expected)).toBe(true)
		restoreDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		keeper.replay(1, 1)
		expect(matchesBits(readRegion(kept.context.memory, cache.window, size), expected)).toBe(false)
		const restored = readRegion(kept.context.memory, cache.window, size)
		keeper.replay(1, 0)
		expect(matchesBits(readRegion(kept.context.memory, cache.window, size), restored)).toBe(true)
	})

	it('refuses to keep or replay more rows than a round holds, or in a memory that ends before the round, with ARGUMENT', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new DeltaMixer(options)
		expect(captureError(() => mixer.mix(1, ROUND_ROWS + 1, 0, undefined, true))).toMatchObject({
			code: 'ARGUMENT',
			context: { count: ROUND_ROWS + 1 },
		})
		for (const count of [ROUND_ROWS + 1, -1, 1.5]) {
			expect(captureError(() => mixer.replay(1, count))).toMatchObject({
				code: 'ARGUMENT',
				context: { count },
			})
		}
		const bytes = options.context.memory.buffer.byteLength
		const short = new DeltaMixer({ ...options, weights: { ...options.weights, length: bytes } })
		expect(captureError(() => short.mix(1, 1, 0, undefined, true))).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes },
		})
		expect(() => short.mix(1, 1, 0)).not.toThrow()
	})
})
