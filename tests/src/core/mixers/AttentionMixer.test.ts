import { captureError } from '@orkestrel/test'
import { AttentionMixer, computeMemoryLayout, DeltaMixer } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyHybridBase,
	createBackboneOptions,
	matchesBits,
	readRegion,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const HYBRID = buildTinyHybridBase()

describe('AttentionMixer', () => {
	it("caches an attention block's keys and values at their positions, and clear leaves them, since a forward writes every row it reads", async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new AttentionMixer(options)
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = layout.blocks[3]
		if (cache?.mixer !== 'attention') throw new Error('block 3 is an attention block')
		const span = TINY_HYBRID_ARCHITECTURE.groups * TINY_HYBRID_ARCHITECTURE.head
		new Float32Array(options.context.memory.buffer).fill(
			0.5,
			layout.activations + layout.residual,
			layout.activations + layout.normed,
		)
		mixer.mix(3, 4, 0)
		const keys = readRegion(options.context.memory, cache.keys, 4 * span)
		expect(keys.every((value) => value !== 0 && Number.isFinite(value))).toBe(true)
		mixer.clear(3)
		expect(matchesBits(readRegion(options.context.memory, cache.keys, 4 * span), keys)).toBe(true)
		const gates = readRegion(
			options.context.memory,
			layout.activations + layout.gates,
			4 * TINY_HYBRID_ARCHITECTURE.queries * TINY_HYBRID_ARCHITECTURE.head,
		)
		expect(gates.every((value) => value > 0 && value < 1)).toBe(true)
	})

	it('refuses weights with no attention block, and a layer whose block is a delta block, with ARGUMENT', async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const deltas = { ...options.weights, blocks: options.weights.blocks.slice(0, 3) }
		expect(captureError(() => new AttentionMixer({ ...options, weights: deltas }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(() => new DeltaMixer({ ...options, weights: deltas })).not.toThrow()
		const mixer = new AttentionMixer(options)
		expect(captureError(() => mixer.mix(0, 1, 0))).toMatchObject({
			code: 'ARGUMENT',
			context: { layer: 0 },
		})
		expect(captureError(() => mixer.clear(0))).toMatchObject({ code: 'ARGUMENT' })
	})
})
