import type { CopyCommand } from '@src/core'
import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import {
	Adapter,
	computeChannels,
	computeDeltaProjection,
	computeMemoryLayout,
	copyDeltaState,
	createSerialExecutor,
	DELTA_WY_CHUNK,
	DeltaMixer,
	readGGUFHeader,
	restoreDeltaState,
	ROUND_ROWS,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	computeRelativeError,
	createBackboneOptions,
	createRecordingExecutor,
	createRoundOptions,
	matchesBits,
	pickMixerOptions,
	readRegion,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const HYBRID = buildTinyHybridBase()
// Patches block 1 at each step the mixer runs on the calling thread when the patch holds it.
const DELTA_PATCH = new Section({
	digest: 'f'.repeat(64),
	family: 'qwen35',
	entries: [
		buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'attn_norm', 1),
		buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'ssm_conv1d', 1),
		buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'ssm_norm', 1),
		buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'ssm_out', 1),
	],
})
// Adapts block 1 at one projection slice and at the output, so both adapter steps run.
const DELTA_ADAPTER = new Adapter({
	digest: 'a'.repeat(64),
	family: 'qwen35',
	alpha: 4,
	pairs: [
		buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'attn_qkv', 2, 4, 11),
		buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_out', 2, 4, 23),
	],
})

describe('DeltaMixer', () => {
	it("mixes a delta block's tokens into the normed rows and its window and matrices, and clear zeroes both", async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new DeltaMixer(pickMixerOptions(options))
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
		expect(captureError(() => new DeltaMixer(pickMixerOptions(llama)))).toMatchObject({
			code: 'ARGUMENT',
		})
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new DeltaMixer(pickMixerOptions(options))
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
		const keeper = new DeltaMixer(pickMixerOptions(kept))
		keeper.clear(1)
		keeper.mix(1, 1, 0)
		const state = copyDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, 1)
		keeper.mix(1, 3, 1, undefined, true)
		const single = new DeltaMixer(pickMixerOptions(alone))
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
		const mixer = new DeltaMixer(pickMixerOptions(options))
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
		const short = new DeltaMixer({
			...pickMixerOptions(options),
			weights: { ...options.weights, length: bytes },
		})
		expect(captureError(() => short.mix(1, 1, 0, undefined, true))).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes },
		})
		expect(() => short.mix(1, 1, 0)).not.toThrow()
	})

	it('applies delta LoRA slices before keeping rows so replay retains adapted projections, leaves base weights unchanged, and is bit-equal at scale 0', async () => {
		const kept = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => kept.executor.destroy())
		const alone = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => alone.executor.destroy())
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const weightsBefore = new Uint8Array(kept.context.memory.buffer).slice(
			layout.weights,
			kept.weights.length,
		)
		const cache = layout.blocks[1]
		if (cache?.mixer !== 'delta') throw new Error('block 1 is a delta block')
		const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const size = cache.matrix + values * head * head - cache.window
		const adapter = new Adapter({
			digest: 'c'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'attn_qkv', 2, 4, 11),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'attn_gate', 2, 4, 13),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_beta', 2, 4, 17),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_alpha', 2, 4, 19),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_out', 2, 4, 23),
			],
		})
		const residual = Float32Array.from({ length: 3 * 32 }, (_, index) => Math.sin(index + 1))
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		new Float32Array(alone.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		const keeper = new DeltaMixer(pickMixerOptions(kept))
		const single = new DeltaMixer(pickMixerOptions(alone))
		keeper.clear(1)
		keeper.mix(1, 2, 0)
		const baseOut = readRegion(kept.context.memory, layout.activations + layout.normed, 2 * 32)
		keeper.clear(1)
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		keeper.mix(1, 2, 0, undefined, false, adapter.scaled(0))
		expect(
			matchesBits(
				readRegion(kept.context.memory, layout.activations + layout.normed, 2 * 32),
				baseOut,
			),
		).toBe(true)

		keeper.clear(1)
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		keeper.mix(1, 1, 0, undefined, false, adapter)
		const state = copyDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, 1)
		keeper.mix(1, 3, 1, undefined, true, adapter)

		single.clear(1)
		single.mix(1, 1, 0, undefined, false, adapter)
		single.mix(1, 2, 1, undefined, false, adapter)
		const adaptedExpected = readRegion(alone.context.memory, cache.window, size)
		expect(
			matchesBits(
				readRegion(alone.context.memory, layout.activations + layout.normed, 2 * 32),
				baseOut,
			),
		).toBe(false)

		restoreDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		keeper.replay(1, 2)
		expect(matchesBits(readRegion(kept.context.memory, cache.window, size), adaptedExpected)).toBe(
			true,
		)
		expect(
			new Uint8Array(kept.context.memory.buffer).slice(layout.weights, kept.weights.length),
		).toStrictEqual(weightsBefore)
	})

	it('matches unadapted forward and replay over merged F32 target weights for attn_qkv, attn_gate, ssm_beta, ssm_alpha, and ssm_out', async () => {
		const base = buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'F32')
		const adapter = new Adapter({
			digest: 'c'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'attn_qkv', 2, 4, 11),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'attn_gate', 2, 4, 13),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_beta', 2, 4, 17),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_alpha', 2, 4, 19),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_out', 2, 4, 23),
			],
		}).scaled(0.5)
		const merged = new Uint8Array(base)
		const header = readGGUFHeader(merged)
		for (const pair of adapter.pairs) {
			const tensor = header.tensors.find((candidate) => candidate.name === pair.name)
			if (tensor === undefined || tensor.format !== 'F32') {
				throw new Error(`Expected F32 tensor ${pair.name}`)
			}
			const factor = adapter.scale * (pair.alpha / pair.rank)
			const weights = new Float32Array(
				merged.buffer,
				header.offset + tensor.offset,
				pair.rows * pair.columns,
			)
			for (let row = 0; row < pair.rows; row += 1) {
				for (let column = 0; column < pair.columns; column += 1) {
					let delta = 0
					for (let inner = 0; inner < pair.rank; inner += 1) {
						delta +=
							(pair.up[row * pair.rank + inner] ?? 0) *
							(pair.down[inner * pair.columns + column] ?? 0)
					}
					weights[row * pair.columns + column] =
						(weights[row * pair.columns + column] ?? 0) + factor * delta
				}
			}
		}
		const kept = await createRoundOptions(base, TINY_HYBRID_LIMIT)
		onTestFinished(() => kept.executor.destroy())
		const mergedOptions = await createRoundOptions(merged, TINY_HYBRID_LIMIT)
		onTestFinished(() => mergedOptions.executor.destroy())
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = layout.blocks[1]
		if (cache?.mixer !== 'delta') throw new Error('block 1 is a delta block')
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const channels = computeChannels(delta)
		const inner = delta.values * delta.head
		const stride = computeDeltaProjection(delta)
		const stateSize = cache.matrix + delta.values * delta.head * delta.head - cache.window
		const residual = Float32Array.from(
			{ length: 3 * TINY_HYBRID_ARCHITECTURE.dimension },
			(_, index) => Math.sin(index + 1),
		)

		const keeper = new DeltaMixer(pickMixerOptions(kept))
		const mergedMixer = new DeltaMixer(pickMixerOptions(mergedOptions))

		keeper.clear(1)
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		keeper.mix(1, 1, 0)
		keeper.mix(1, 2, 1)
		const baseOut = readRegion(
			kept.context.memory,
			layout.activations + layout.normed,
			2 * TINY_HYBRID_ARCHITECTURE.dimension,
		)
		const baseProjected = readRegion(
			kept.context.memory,
			layout.activations + layout.projected,
			stride,
		)
		const baseState = readRegion(kept.context.memory, cache.window, stateSize)

		keeper.clear(1)
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		keeper.mix(1, 1, 0, undefined, false, adapter)
		const state = copyDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, 1)
		keeper.mix(1, 2, 1, undefined, false, adapter)
		const adaptedOut = readRegion(
			kept.context.memory,
			layout.activations + layout.normed,
			2 * TINY_HYBRID_ARCHITECTURE.dimension,
		)
		const adaptedProjected = readRegion(
			kept.context.memory,
			layout.activations + layout.projected,
			stride,
		)
		const adaptedState = readRegion(kept.context.memory, cache.window, stateSize)

		mergedMixer.clear(1)
		new Float32Array(mergedOptions.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		mergedMixer.mix(1, 1, 0)
		mergedMixer.mix(1, 2, 1)
		const mergedOut = readRegion(
			mergedOptions.context.memory,
			layout.activations + layout.normed,
			2 * TINY_HYBRID_ARCHITECTURE.dimension,
		)
		const mergedProjected = readRegion(
			mergedOptions.context.memory,
			layout.activations + layout.projected,
			stride,
		)
		const mergedState = readRegion(mergedOptions.context.memory, cache.window, stateSize)

		for (const [start, end] of [
			[0, channels],
			[channels, channels + inner],
			[channels + inner, channels + inner + delta.values],
			[channels + inner + delta.values, stride],
		] as const) {
			expect(
				computeRelativeError(adaptedProjected.slice(start, end), baseProjected.slice(start, end)),
			).toBeGreaterThan(1e-3)
			expect(
				computeRelativeError(adaptedProjected.slice(start, end), mergedProjected.slice(start, end)),
			).toBeLessThan(1e-5)
		}
		expect(computeRelativeError(adaptedOut, baseOut)).toBeGreaterThan(1e-3)
		expect(computeRelativeError(adaptedState, baseState)).toBeGreaterThan(1e-3)
		expect(computeRelativeError(adaptedOut, mergedOut)).toBeLessThan(1e-5)
		expect(computeRelativeError(adaptedState, mergedState)).toBeLessThan(1e-5)

		restoreDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		new Float32Array(kept.context.memory.buffer).set(residual, layout.activations + layout.residual)
		keeper.mix(1, 3, 1, undefined, true, adapter)
		restoreDeltaState(kept.context.memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		keeper.replay(1, 2)
		const replayedState = readRegion(kept.context.memory, cache.window, stateSize)
		expect(computeRelativeError(replayedState, mergedState)).toBeLessThan(1e-5)
	})

	it('matches strict sequential mixing within 1e-4 relative error when mixing single-chunk and multi-chunk spans in non-strict mode from zero and non-zero initial state', async () => {
		const limit = 160
		const strictOptions = await createBackboneOptions(HYBRID, limit)
		onTestFinished(() => strictOptions.executor.destroy())
		const fastBase = await createBackboneOptions(HYBRID, limit)
		await fastBase.executor.destroy()
		const fastContext = { ...fastBase.context, strict: false }
		const fastExecutor = createSerialExecutor()
		await fastExecutor.start(fastContext)
		onTestFinished(() => fastExecutor.destroy())

		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, limit)
		const cache = layout.blocks[1]
		if (cache?.mixer !== 'delta') throw new Error('block 1 is a delta block')
		const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const stateSize = cache.matrix + values * head * head - cache.window
		const dim = TINY_HYBRID_ARCHITECTURE.dimension

		const strictMixer = new DeltaMixer(pickMixerOptions(strictOptions))
		const fastMixer = new DeltaMixer({
			...pickMixerOptions(fastBase),
			context: fastContext,
			executor: fastExecutor,
		})

		expect(Math.ceil(75 / DELTA_WY_CHUNK)).toBe(2)
		for (const count of [6, 75]) {
			const residualZero = Float32Array.from(
				{ length: count * dim },
				(_, index) => 0.35 * Math.sin(index * 0.29 + 0.5),
			)
			strictMixer.clear(1)
			fastMixer.clear(1)
			new Float32Array(strictOptions.context.memory.buffer).set(
				residualZero,
				layout.activations + layout.residual,
			)
			new Float32Array(fastContext.memory.buffer).set(
				residualZero,
				layout.activations + layout.residual,
			)
			strictMixer.mix(1, count, 0)
			fastMixer.mix(1, count, 0)
			const strictZeroOut = readRegion(
				strictOptions.context.memory,
				layout.activations + layout.normed,
				count * dim,
			)
			const fastZeroOut = readRegion(
				fastContext.memory,
				layout.activations + layout.normed,
				count * dim,
			)
			const strictZeroState = readRegion(strictOptions.context.memory, cache.window, stateSize)
			const fastZeroState = readRegion(fastContext.memory, cache.window, stateSize)
			expect(computeRelativeError(fastZeroOut, strictZeroOut)).toBeLessThan(1e-4)
			expect(computeRelativeError(fastZeroState, strictZeroState)).toBeLessThan(1e-4)

			// Non-zero initial state: both mixers already hold populated window and state matrices.
			const residualCarry = Float32Array.from(
				{ length: count * dim },
				(_, index) => 0.35 * Math.cos(index * 0.23 - 0.4),
			)
			expect(strictZeroState.some((value) => value !== 0)).toBe(true)
			new Float32Array(strictOptions.context.memory.buffer).set(
				residualCarry,
				layout.activations + layout.residual,
			)
			new Float32Array(fastContext.memory.buffer).set(
				residualCarry,
				layout.activations + layout.residual,
			)
			strictMixer.mix(1, count, count)
			fastMixer.mix(1, count, count)
			const strictCarryOut = readRegion(
				strictOptions.context.memory,
				layout.activations + layout.normed,
				count * dim,
			)
			const fastCarryOut = readRegion(
				fastContext.memory,
				layout.activations + layout.normed,
				count * dim,
			)
			const strictCarryState = readRegion(strictOptions.context.memory, cache.window, stateSize)
			const fastCarryState = readRegion(fastContext.memory, cache.window, stateSize)
			expect(computeRelativeError(fastCarryOut, strictCarryOut)).toBeLessThan(1e-4)
			expect(computeRelativeError(fastCarryState, strictCarryState)).toBeLessThan(1e-4)
		}
	})

	it('copies every gate row in one copy command a mix, calls no defer or execute on a plain block, and matches an executor without copy to the bit', async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const reference = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => reference.executor.destroy())
		const inner = options.executor
		const copies = createRecorder<readonly [CopyCommand]>()
		const defers = createRecorder<readonly []>()
		const executes = createRecorder<readonly []>()
		// The ring starts open, as a forward's `defer` leaves it, and runs only at `execute` or a flush.
		const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 0, tasks: [] }
		const mixer = new DeltaMixer({
			...pickMixerOptions(options),
			executor: {
				shared: inner.shared,
				start: async (context) => inner.start(context),
				multiply: (command) => {
					ring.tasks.push(() => inner.multiply(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				attend: (command) => {
					ring.tasks.push(() => inner.attend(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				gate: (command) => {
					ring.tasks.push(() => inner.gate(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				convolve: (command) => {
					ring.tasks.push(() => inner.convolve(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				recur: (command) => {
					ring.tasks.push(() => inner.recur(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				normalize: (command) => {
					ring.tasks.push(() => inner.normalize?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				unit: (command) => {
					ring.tasks.push(() => inner.unit?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				decay: (command) => {
					ring.tasks.push(() => inner.decay?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				copy: (command) => {
					copies.handler(command)
					ring.tasks.push(() => inner.copy?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				defer: () => {
					defers.handler()
					ring.closed = 0
				},
				execute: () => {
					executes.handler()
					ring.closed = 1
					ring.tasks.splice(0).forEach((task) => task())
				},
				destroy: async () => inner.destroy(),
			},
		})
		const immediate = new DeltaMixer({
			...pickMixerOptions(reference),
			executor: createRecordingExecutor(reference.executor).executor,
		})
		const { dimension } = TINY_HYBRID_ARCHITECTURE
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = requireValue(
			layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))[0],
			'the first delta cache',
		)
		const width = delta.values * delta.head
		const stride = computeDeltaProjection(delta)
		const size = cache.matrix + delta.values * delta.head * delta.head - cache.window
		const residual = Float32Array.from({ length: 3 * dimension }, (_, index) => Math.sin(index + 1))
		new Float32Array(options.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		new Float32Array(reference.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		mixer.mix(0, 3, 0)
		ring.tasks.splice(0).forEach((task) => task())
		immediate.mix(0, 3, 0)
		const [got, expected] = [options, reference].map(({ context }) => [
			readRegion(context.memory, layout.activations + layout.normed, 3 * dimension),
			readRegion(context.memory, cache.window, size),
		])
		expect(
			requireValue(got, 'the deferred regions').map((region, index) =>
				matchesBits(region, requireValue(expected?.[index], 'the region')),
			),
		).toStrictEqual([true, true])
		expect(copies.calls).toStrictEqual([
			[
				{
					source: layout.activations + layout.projected + computeChannels(delta),
					target: layout.activations + layout.gated,
					width,
					count: 3,
					stride,
					pitch: 2 * width,
				},
			],
		])
		expect([defers.count, executes.count]).toStrictEqual([0, 0])
	})

	it('calls execute before keeping rows, before each patched or adapted step, and before clear and replay, and matches immediate execution to the bit', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const reference = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => reference.executor.destroy())
		const inner = options.executor
		const defers = createRecorder<readonly []>()
		const executes = createRecorder<readonly []>()
		const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 0, tasks: [] }
		const mixer = new DeltaMixer({
			...pickMixerOptions(options),
			executor: {
				shared: inner.shared,
				start: async (context) => inner.start(context),
				multiply: (command) => {
					ring.tasks.push(() => inner.multiply(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				attend: (command) => {
					ring.tasks.push(() => inner.attend(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				gate: (command) => {
					ring.tasks.push(() => inner.gate(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				convolve: (command) => {
					ring.tasks.push(() => inner.convolve(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				recur: (command) => {
					ring.tasks.push(() => inner.recur(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				normalize: (command) => {
					ring.tasks.push(() => inner.normalize?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				unit: (command) => {
					ring.tasks.push(() => inner.unit?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				decay: (command) => {
					ring.tasks.push(() => inner.decay?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				copy: (command) => {
					ring.tasks.push(() => inner.copy?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				defer: () => {
					defers.handler()
					ring.closed = 0
				},
				execute: () => {
					executes.handler()
					ring.closed = 1
					ring.tasks.splice(0).forEach((task) => task())
				},
				destroy: async () => inner.destroy(),
			},
		})
		const immediate = new DeltaMixer(pickMixerOptions(reference))
		const { dimension } = TINY_HYBRID_ARCHITECTURE
		const delta = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const cache = requireValue(
			layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))[1],
			'the delta cache of block 1',
		)
		const size = cache.matrix + delta.values * delta.head * delta.head - cache.window
		const residual = Float32Array.from({ length: 3 * dimension }, (_, index) => Math.cos(index + 1))
		new Float32Array(options.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		new Float32Array(reference.context.memory.buffer).set(
			residual,
			layout.activations + layout.residual,
		)
		// Clear 1; mix 7: attn_norm, the attn_qkv adapter, the kept rows, ssm_conv1d, ssm_norm, ssm_out,
		// and the ssm_out adapter; clear 1; replay 2: the kept rows and ssm_conv1d.
		mixer.clear(1)
		ring.closed = 0
		mixer.mix(1, 3, 0, undefined, true, DELTA_ADAPTER, DELTA_PATCH)
		ring.tasks.splice(0).forEach((task) => task())
		immediate.clear(1)
		immediate.mix(1, 3, 0, undefined, true, DELTA_ADAPTER, DELTA_PATCH)
		const [got, expected] = [options, reference].map(({ context }) => [
			readRegion(context.memory, layout.activations + layout.normed, 3 * dimension),
			readRegion(context.memory, cache.window, size),
		])
		const mixed = executes.count
		mixer.clear(1)
		ring.closed = 0
		mixer.replay(1, 2)
		ring.tasks.splice(0).forEach((task) => task())
		immediate.clear(1)
		immediate.replay(1, 2)
		expect([
			...requireValue(got, 'the deferred regions').map((region, index) =>
				matchesBits(region, requireValue(expected?.[index], 'the region')),
			),
			matchesBits(
				readRegion(options.context.memory, cache.window, size),
				readRegion(reference.context.memory, cache.window, size),
			),
		]).toStrictEqual([true, true, true])
		expect([defers.count, mixed, executes.count]).toStrictEqual([0, 8, 11])
	})
})
