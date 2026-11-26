import { captureError, requireValue } from '@orkestrel/test'
import { computeMemoryLayout, DeltaMixer } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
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
	})
})
