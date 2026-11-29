import { captureError } from '@orkestrel/test'
import { AttentionMixer, computeMemoryLayout, computeRotaryAxes, DeltaMixer } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildRotaryHybridBase,
	buildTinyHybridBase,
	computeRelativeError,
	createBackboneOptions,
	matchesBits,
	readRegion,
	rotateRotaryReference,
	ROTARY_HYBRID_SECTIONS,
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
		expect(captureError(() => mixer.replay(0, 1))).toMatchObject({ code: 'ARGUMENT' })
	})

	it("turns each key pair by the value of the axis computeRotaryAxes gives it, and a token's default position by its cache row on every axis", async () => {
		const options = await createBackboneOptions(buildRotaryHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { architecture, memory } = options.context
		const mixer = new AttentionMixer(options)
		const layout = computeMemoryLayout(architecture, TINY_HYBRID_LIMIT)
		const cache = layout.blocks[3]
		if (cache?.mixer !== 'attention') throw new Error('block 3 is an attention block')
		const span = architecture.groups * architecture.head
		new Float32Array(memory.buffer).fill(
			0.5,
			layout.activations + layout.residual,
			layout.activations + layout.normed,
		)
		mixer.mix(3, 1, 0, [[0, 0, 0]])
		const plain = readRegion(memory, cache.keys, span)
		mixer.mix(3, 1, 0, [[5, 2, 7]])
		const turned = readRegion(memory, cache.keys, span)
		// llama.cpp's interleaved sectors for sections [2, 1, 1, 0] over 4 pairs: time, row, column, time.
		const axes = [0, 1, 2, 0]
		expect(ROTARY_HYBRID_SECTIONS).toStrictEqual(architecture.sections)
		expect(computeRotaryAxes(architecture)).toStrictEqual(axes)
		expect(
			computeRelativeError(rotateRotaryReference(plain, [5, 2, 7], axes, architecture), turned),
		).toBeLessThan(1e-6)
		expect(
			computeRelativeError(rotateRotaryReference(plain, [5, 5, 5], axes, architecture), turned),
		).toBeGreaterThan(1e-3)
		mixer.mix(3, 1, 4)
		const slot = readRegion(memory, cache.keys + 4 * span, span)
		mixer.mix(3, 1, 4, [[4, 4, 4]])
		expect(matchesBits(readRegion(memory, cache.keys + 4 * span, span), slot)).toBe(true)
		mixer.replay(3, 1)
		expect(matchesBits(readRegion(memory, cache.keys + 4 * span, span), slot)).toBe(true)
	})

	it('refuses positions of another count than its tokens, and an axis value outside the rotary table, with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildRotaryHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new AttentionMixer(options)
		for (const positions of [
			[[0, 0, 0]],
			[
				[0, 0, 0],
				[1, 1, TINY_HYBRID_LIMIT],
			],
			[
				[0, 0, 0],
				[1, -1, 1],
			],
			[
				[0, 0, 0],
				[1, 1.5, 1],
			],
		] as const) {
			expect(captureError(() => mixer.mix(3, 2, 0, positions))).toMatchObject({
				code: 'ARGUMENT',
				context: { count: 2 },
			})
		}
	})
})
