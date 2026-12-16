import type { AdapterInterface, CopyCommand, SectionInterface } from '@src/core'
import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import {
	Adapter,
	alignOffset,
	AttentionMixer,
	computeActivationBytes,
	computeMemoryLayout,
	computeProjection,
	computeRotaryAxes,
	computeRotaryTable,
	DeltaMixer,
	readGGUFHeader,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildRotaryHybridBase,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	computeRelativeError,
	createBackboneOptions,
	createRecordingExecutor,
	matchesBits,
	pickMixerOptions,
	readRegion,
	rotateRotaryReference,
	ROTARY_HYBRID_SECTIONS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const HYBRID = buildTinyHybridBase()
const BASE = buildTinyBase()
// Each case names a gated block's setup and the executes a mix of it calls: copy + modulate keep a
// plain gated block in one unbroken ring (0 flushes), and patched/adapted steps call execute before
// their calling-thread passes.
const GATED_CASES: ReadonlyArray<
	readonly [
		name: string,
		adapter: AdapterInterface | undefined,
		patch: SectionInterface | undefined,
		executes: number,
	]
> = [
	['a plain block', undefined, undefined, 0],
	[
		'a block patched at attn_norm and attn_output',
		undefined,
		new Section({
			digest: 'e'.repeat(64),
			family: 'qwen35',
			entries: [
				buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'attn_norm', 3),
				buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'attn_output', 3),
			],
		}),
		2,
	],
	[
		'a block adapted at attn_q and attn_output',
		new Adapter({
			digest: 'd'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q', 2, 4, 23),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_output', 2, 4, 37),
			],
		}),
		undefined,
		2,
	],
]

describe('AttentionMixer', () => {
	it("caches an attention block's keys and values at their positions, and clear leaves them, since a forward writes every row it reads", async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const mixer = new AttentionMixer(pickMixerOptions(options))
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
		expect(
			captureError(() => new AttentionMixer({ ...pickMixerOptions(options), weights: deltas })),
		).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(() => new DeltaMixer({ ...pickMixerOptions(options), weights: deltas })).not.toThrow()
		const mixer = new AttentionMixer(pickMixerOptions(options))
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
		const mixer = new AttentionMixer(pickMixerOptions(options))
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
		const mixer = new AttentionMixer(pickMixerOptions(options))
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

	it('applies attn_q, attn_k, attn_v, and attn_output LoRA slices on Llama and gated Qwen3.5 without mutating base weights, and is bit-equal at scale 0', async () => {
		const llamaOptions = await createBackboneOptions(buildTinyBase(), 8)
		onTestFinished(() => llamaOptions.executor.destroy())
		const llamaMixer = new AttentionMixer(pickMixerOptions(llamaOptions))
		const llamaLayout = computeMemoryLayout(TINY_ARCHITECTURE, 8)
		const llamaWeightsBefore = new Uint8Array(llamaOptions.context.memory.buffer).slice(
			llamaLayout.weights,
		)
		const llamaAdapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 11),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', 2, 4, 13),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_v', 2, 4, 17),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_output', 2, 4, 19),
			],
		})
		const llamaInput = Float32Array.from({ length: 2 * TINY_ARCHITECTURE.dimension }, (_, index) =>
			Math.sin(index + 1),
		)
		new Float32Array(llamaOptions.context.memory.buffer).set(
			llamaInput,
			llamaLayout.activations + llamaLayout.residual,
		)
		llamaMixer.mix(0, 2, 0)
		const llamaBaseOut = readRegion(
			llamaOptions.context.memory,
			llamaLayout.activations + llamaLayout.normed,
			2 * TINY_ARCHITECTURE.dimension,
		)
		new Float32Array(llamaOptions.context.memory.buffer).set(
			llamaInput,
			llamaLayout.activations + llamaLayout.residual,
		)
		llamaMixer.mix(0, 2, 0, undefined, false, llamaAdapter.scaled(0))
		const llamaZeroOut = readRegion(
			llamaOptions.context.memory,
			llamaLayout.activations + llamaLayout.normed,
			2 * TINY_ARCHITECTURE.dimension,
		)
		expect(matchesBits(llamaZeroOut, llamaBaseOut)).toBe(true)
		new Float32Array(llamaOptions.context.memory.buffer).set(
			llamaInput,
			llamaLayout.activations + llamaLayout.residual,
		)
		llamaMixer.mix(0, 2, 0, undefined, false, llamaAdapter)
		const llamaAdaptedOut = readRegion(
			llamaOptions.context.memory,
			llamaLayout.activations + llamaLayout.normed,
			2 * TINY_ARCHITECTURE.dimension,
		)
		expect(matchesBits(llamaAdaptedOut, llamaBaseOut)).toBe(false)
		expect(
			new Uint8Array(llamaOptions.context.memory.buffer).slice(llamaLayout.weights),
		).toStrictEqual(llamaWeightsBefore)

		const hybridOptions = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => hybridOptions.executor.destroy())
		const hybridMixer = new AttentionMixer(pickMixerOptions(hybridOptions))
		const hybridLayout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const hybridAdapter = new Adapter({
			digest: 'b'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q', 2, 4, 23),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_k', 2, 4, 29),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_v', 2, 4, 31),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_output', 2, 4, 37),
			],
		})
		const hybridInput = Float32Array.from(
			{ length: 2 * TINY_HYBRID_ARCHITECTURE.dimension },
			(_, index) => Math.cos(index + 1),
		)
		new Float32Array(hybridOptions.context.memory.buffer).set(
			hybridInput,
			hybridLayout.activations + hybridLayout.residual,
		)
		hybridMixer.mix(3, 2, 0)
		const hybridBaseOut = readRegion(
			hybridOptions.context.memory,
			hybridLayout.activations + hybridLayout.normed,
			2 * TINY_HYBRID_ARCHITECTURE.dimension,
		)
		new Float32Array(hybridOptions.context.memory.buffer).set(
			hybridInput,
			hybridLayout.activations + hybridLayout.residual,
		)
		hybridMixer.mix(3, 2, 0, undefined, false, hybridAdapter)
		const hybridAdaptedOut = readRegion(
			hybridOptions.context.memory,
			hybridLayout.activations + hybridLayout.normed,
			2 * TINY_HYBRID_ARCHITECTURE.dimension,
		)
		expect(matchesBits(hybridAdaptedOut, hybridBaseOut)).toBe(false)
	})

	it.for([
		['llama', TINY_ARCHITECTURE, buildTinyBase(), 8, 0, [11, 13, 17, 19]],
		[
			'qwen35',
			TINY_HYBRID_ARCHITECTURE,
			buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'F32'),
			TINY_HYBRID_LIMIT,
			3,
			[23, 29, 31, 37],
		],
	] as const)(
		'matches unadapted forward over merged F32 target weights for %s LoRA slices',
		async ([family, architecture, base, limit, layer, seeds]) => {
			const adapter = new Adapter({
				digest: 'a'.repeat(64),
				family,
				alpha: 4,
				pairs: [
					buildAdapterPair(architecture, layer, 'attn_q', 2, 4, seeds[0]),
					buildAdapterPair(architecture, layer, 'attn_k', 2, 4, seeds[1]),
					buildAdapterPair(architecture, layer, 'attn_v', 2, 4, seeds[2]),
					buildAdapterPair(architecture, layer, 'attn_output', 2, 4, seeds[3]),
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
			const adaptedOptions = await createBackboneOptions(base, limit)
			onTestFinished(() => adaptedOptions.executor.destroy())
			const mergedOptions = await createBackboneOptions(merged, limit)
			onTestFinished(() => mergedOptions.executor.destroy())
			const adaptedMixer = new AttentionMixer(pickMixerOptions(adaptedOptions))
			const mergedMixer = new AttentionMixer(pickMixerOptions(mergedOptions))
			const layout = computeMemoryLayout(architecture, limit)
			const cache = layout.blocks[layer]
			if (cache?.mixer !== 'attention') throw new Error(`block ${layer} is an attention block`)
			const span = 2 * architecture.groups * architecture.head
			const input = Float32Array.from({ length: 2 * architecture.dimension }, (_, index) =>
				Math.sin(index + 1),
			)
			new Float32Array(adaptedOptions.context.memory.buffer).set(
				input,
				layout.activations + layout.residual,
			)
			adaptedMixer.mix(layer, 2, 0)
			const baseOut = readRegion(
				adaptedOptions.context.memory,
				layout.activations + layout.normed,
				2 * architecture.dimension,
			)
			const baseKeys = readRegion(adaptedOptions.context.memory, cache.keys, span)
			const baseValues = readRegion(adaptedOptions.context.memory, cache.values, span)

			new Float32Array(adaptedOptions.context.memory.buffer).set(
				input,
				layout.activations + layout.residual,
			)
			adaptedMixer.mix(layer, 2, 0, undefined, false, adapter)
			const adaptedOut = readRegion(
				adaptedOptions.context.memory,
				layout.activations + layout.normed,
				2 * architecture.dimension,
			)
			const adaptedKeys = readRegion(adaptedOptions.context.memory, cache.keys, span)
			const adaptedValues = readRegion(adaptedOptions.context.memory, cache.values, span)

			new Float32Array(mergedOptions.context.memory.buffer).set(
				input,
				layout.activations + layout.residual,
			)
			mergedMixer.mix(layer, 2, 0)
			const mergedOut = readRegion(
				mergedOptions.context.memory,
				layout.activations + layout.normed,
				2 * architecture.dimension,
			)
			const mergedKeys = readRegion(mergedOptions.context.memory, cache.keys, span)
			const mergedValues = readRegion(mergedOptions.context.memory, cache.values, span)

			expect(computeRelativeError(adaptedOut, baseOut)).toBeGreaterThan(1e-3)
			expect(computeRelativeError(adaptedKeys, baseKeys)).toBeGreaterThan(1e-3)
			expect(computeRelativeError(adaptedValues, baseValues)).toBeGreaterThan(1e-3)
			expect(computeRelativeError(adaptedOut, mergedOut)).toBeLessThan(1e-5)
			expect(computeRelativeError(adaptedKeys, mergedKeys)).toBeLessThan(1e-5)
			expect(computeRelativeError(adaptedValues, mergedValues)).toBeLessThan(1e-5)
		},
	)

	it('routes its keys and values through two copy commands a mix, pins the rotation table past the quantized rows, calls no defer or execute on a plain block, and matches immediate execution to the bit', async () => {
		const options = await createBackboneOptions(BASE, 8)
		onTestFinished(() => options.executor.destroy())
		const reference = await createBackboneOptions(BASE, 8)
		onTestFinished(() => reference.executor.destroy())
		const inner = options.executor
		const copies = createRecorder<readonly [CopyCommand]>()
		const tables = createRecorder<readonly [number]>()
		const defers = createRecorder<readonly []>()
		const executes = createRecorder<readonly []>()
		// The ring starts open, as a forward's `defer` leaves it, and runs only at `execute` or a flush.
		const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 0, tasks: [] }
		const mixer = new AttentionMixer({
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
				rotate: (command) => {
					tables.handler(command.table)
					ring.tasks.push(() => inner.rotate?.(command))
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
		const immediate = new AttentionMixer({
			...pickMixerOptions(reference),
			executor: createRecordingExecutor(reference.executor).executor,
		})
		const { dimension, queries, groups, head, rotary } = TINY_ARCHITECTURE
		const layout = computeMemoryLayout(TINY_ARCHITECTURE, 8)
		const cache = requireValue(
			layout.blocks.flatMap((block) => (block.mixer === 'attention' ? [block] : []))[0],
			'the first attention cache',
		)
		const projection = computeProjection(TINY_ARCHITECTURE)
		const span = groups * head
		const keyed = layout.activations + layout.projected + queries * head
		const input = Float32Array.from({ length: 3 * dimension }, (_, index) => Math.sin(index + 1))
		new Float32Array(options.context.memory.buffer).set(input, layout.activations + layout.residual)
		new Float32Array(reference.context.memory.buffer).set(
			input,
			layout.activations + layout.residual,
		)
		mixer.mix(0, 3, 0)
		ring.tasks.splice(0).forEach((task) => task())
		immediate.mix(0, 3, 0)
		const first = matchesBits(
			readRegion(options.context.memory, layout.activations + layout.normed, 3 * dimension),
			readRegion(reference.context.memory, layout.activations + layout.normed, 3 * dimension),
		)
		mixer.mix(0, 2, 3)
		ring.tasks.splice(0).forEach((task) => task())
		immediate.mix(0, 2, 3)
		const [got, expected] = [options, reference].map(({ context }) => [
			readRegion(context.memory, layout.activations + layout.normed, 2 * dimension),
			readRegion(context.memory, cache.keys, 5 * span),
			readRegion(context.memory, cache.values, 5 * span),
		])
		expect([
			first,
			...requireValue(got, 'the deferred regions').map((region, index) =>
				matchesBits(region, requireValue(expected?.[index], 'the region')),
			),
		]).toStrictEqual([true, true, true, true])
		expect(copies.calls).toStrictEqual([
			[
				{
					source: keyed,
					target: cache.keys,
					width: span,
					count: 3,
					stride: projection,
					pitch: span,
				},
			],
			[
				{
					source: keyed + span,
					target: cache.values,
					width: span,
					count: 3,
					stride: projection,
					pitch: span,
				},
			],
			[
				{
					source: keyed,
					target: cache.keys + 3 * span,
					width: span,
					count: 2,
					stride: projection,
					pitch: span,
				},
			],
			[
				{
					source: keyed + span,
					target: cache.values + 3 * span,
					width: span,
					count: 2,
					stride: projection,
					pitch: span,
				},
			],
		])
		expect(tables.calls).toStrictEqual(
			[3, 3, 2, 2].map((count) => [layout.weights - alignOffset(8 * count * rotary, 8)]),
		)
		expect([defers.count, executes.count]).toStrictEqual([0, 0])
	})

	it.for(GATED_CASES)(
		'calls execute before each step it runs on the calling thread over %s of a gated base, pins the rotation table past its quantized rows, and matches immediate execution to the bit',
		async ([, adapter, patch, flushes]) => {
			const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			onTestFinished(() => options.executor.destroy())
			const reference = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			onTestFinished(() => reference.executor.destroy())
			const inner = options.executor
			const tables = createRecorder<readonly [number]>()
			const defers = createRecorder<readonly []>()
			const executes = createRecorder<readonly []>()
			const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 0, tasks: [] }
			const mixer = new AttentionMixer({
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
					rotate: (command) => {
						tables.handler(command.table)
						ring.tasks.push(() => inner.rotate?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					copy: (command) => {
						ring.tasks.push(() => inner.copy?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					modulate: (command) => {
						ring.tasks.push(() => inner.modulate?.(command))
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
			const immediate = new AttentionMixer(pickMixerOptions(reference))
			const { dimension, groups, head, rotary } = TINY_HYBRID_ARCHITECTURE
			const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
			const cache = requireValue(
				layout.blocks.flatMap((block) => (block.mixer === 'attention' ? [block] : []))[0],
				'the attention cache',
			)
			const input = Float32Array.from({ length: 3 * dimension }, (_, index) => Math.cos(index + 1))
			new Float32Array(options.context.memory.buffer).set(
				input,
				layout.activations + layout.residual,
			)
			new Float32Array(reference.context.memory.buffer).set(
				input,
				layout.activations + layout.residual,
			)
			mixer.mix(3, 3, 0, undefined, false, adapter, patch)
			ring.tasks.splice(0).forEach((task) => task())
			immediate.mix(3, 3, 0, undefined, false, adapter, patch)
			const [got, expected] = [options, reference].map(({ context }) => [
				readRegion(context.memory, layout.activations + layout.normed, 3 * dimension),
				readRegion(context.memory, cache.keys, 3 * groups * head),
				readRegion(context.memory, cache.values, 3 * groups * head),
			])
			expect(
				requireValue(got, 'the deferred regions').map((region, index) =>
					matchesBits(region, requireValue(expected?.[index], 'the region')),
				),
			).toStrictEqual([true, true, true])
			expect(tables.calls).toStrictEqual([
				[layout.weights - alignOffset(8 * 3 * rotary, 8)],
				[layout.weights - alignOffset(8 * 3 * rotary, 8)],
			])
			expect([defers.count, executes.count]).toStrictEqual([0, flushes])
		},
	)

	it('calls execute before it writes the rotation table at the start of the quantized region when the quantized rows leave no room past them, and passes that table to both rotations', () => {
		// One 32-lane head rotating whole fills the 256 bytes the region holds at a limit of 2, so a
		// token's 36 bytes of Q8_0 rows leave the table no room at the region's end.
		const architecture = {
			...TINY_ARCHITECTURE,
			layers: 1,
			dimension: 32,
			queries: 1,
			groups: 1,
			head: 32,
			width: 32,
			rotary: 32,
		}
		const layout = computeMemoryLayout(architecture, 2)
		const quantized = computeActivationBytes('Q8_0', 32)
		const names = createRecorder<readonly [name: string]>()
		const tables = createRecorder<readonly [table: number]>()
		const matrix = { offset: layout.weights, format: 'Q8_0', rows: 32 } as const
		const mixer = new AttentionMixer({
			context: {
				memory: new WebAssembly.Memory({ initial: 4, maximum: 4 }),
				strict: true,
				architecture,
				limit: 2,
			},
			executor: {
				shared: false,
				start: async () => undefined,
				multiply: () => names.handler('multiply'),
				attend: () => names.handler('attend'),
				gate: () => names.handler('gate'),
				convolve: () => names.handler('convolve'),
				recur: () => names.handler('recur'),
				normalize: () => names.handler('normalize'),
				rotate: (command) => {
					names.handler('rotate')
					tables.handler(command.table)
				},
				copy: () => names.handler('copy'),
				defer: () => names.handler('defer'),
				execute: () => names.handler('execute'),
				destroy: async () => undefined,
			},
			weights: {
				embedding: { ...matrix, rows: 264 },
				blocks: [
					{
						mixer: 'attention',
						attention: layout.weights,
						projection: [{ ...matrix, rows: 96 }],
						output: matrix,
						feedforward: layout.weights,
						gate: [{ ...matrix, rows: 64 }],
						down: matrix,
					},
				],
				norm: layout.weights,
				length: 4 * 65_536,
			},
		})
		mixer.mix(0, 1, 0)
		expect([
			layout.quantized + 8 * 32 <= layout.weights,
			layout.quantized + quantized + 8 * 32 <= layout.weights,
		]).toStrictEqual([true, false])
		expect(names.calls.map(([name]) => name).filter((name) => name !== 'multiply')).toStrictEqual([
			'normalize',
			'execute',
			'rotate',
			'rotate',
			'copy',
			'copy',
			'attend',
		])
		expect(tables.calls).toStrictEqual([[layout.quantized], [layout.quantized]])
	})

	it('falls back to calling-thread gate and output scaling when executor.modulate is absent to the exact bits of WASM modulate', async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const reference = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => reference.executor.destroy())
		const inner = options.executor
		const executes = createRecorder<readonly []>()
		const ring: { readonly tasks: Array<() => void> } = { tasks: [] }
		const fallbackMixer = new AttentionMixer({
			...pickMixerOptions(options),
			executor: {
				shared: inner.shared,
				start: async (context) => inner.start(context),
				multiply: (command) => ring.tasks.push(() => inner.multiply(command)),
				attend: (command) => ring.tasks.push(() => inner.attend(command)),
				gate: (command) => ring.tasks.push(() => inner.gate(command)),
				convolve: (command) => ring.tasks.push(() => inner.convolve(command)),
				recur: (command) => ring.tasks.push(() => inner.recur(command)),
				normalize: (command) => ring.tasks.push(() => inner.normalize?.(command)),
				rotate: (command) => ring.tasks.push(() => inner.rotate?.(command)),
				copy: (command) => ring.tasks.push(() => inner.copy?.(command)),
				execute: () => {
					executes.handler()
					ring.tasks.splice(0).forEach((task) => task())
				},
				destroy: async () => inner.destroy(),
			},
		})
		const wasmMixer = new AttentionMixer(pickMixerOptions(reference))
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const input = Float32Array.from({ length: 3 * TINY_HYBRID_ARCHITECTURE.dimension }, (_, i) =>
			Math.cos(i + 3),
		)
		new Float32Array(options.context.memory.buffer).set(input, layout.activations + layout.residual)
		new Float32Array(reference.context.memory.buffer).set(
			input,
			layout.activations + layout.residual,
		)
		fallbackMixer.mix(3, 3, 0)
		ring.tasks.splice(0).forEach((task) => task())
		wasmMixer.mix(3, 3, 0)
		expect(executes.count).toBe(2)
		expect(
			matchesBits(
				readRegion(
					options.context.memory,
					layout.activations + layout.normed,
					3 * TINY_HYBRID_ARCHITECTURE.dimension,
				),
				readRegion(
					reference.context.memory,
					layout.activations + layout.normed,
					3 * TINY_HYBRID_ARCHITECTURE.dimension,
				),
			),
		).toBe(true)
	})

	it('coalesces gated and normed copy and normalize commands across multi-row passes to exact strict bits', async () => {
		const count = 16
		const limit = 32
		const batch = await createBackboneOptions(HYBRID, limit)
		onTestFinished(() => batch.executor.destroy())
		const seq = await createBackboneOptions(HYBRID, limit)
		onTestFinished(() => seq.executor.destroy())
		const names: string[] = []
		const inner = batch.executor
		const batchMixer = new AttentionMixer({
			...pickMixerOptions(batch),
			executor: {
				shared: inner.shared,
				start: async (context) => inner.start(context),
				multiply: (command) => inner.multiply(command),
				attend: (command) => inner.attend(command),
				gate: (command) => inner.gate(command),
				convolve: (command) => inner.convolve(command),
				recur: (command) => inner.recur(command),
				normalize: (command) => {
					names.push('normalize')
					inner.normalize?.(command)
				},
				rotate: (command) => {
					names.push('rotate')
					inner.rotate?.(command)
				},
				copy: (command) => {
					names.push('copy')
					inner.copy?.(command)
				},
				modulate: (command) => {
					names.push('modulate')
					inner.modulate?.(command)
				},
				execute: () => inner.execute?.(),
				destroy: async () => inner.destroy(),
			},
		})
		const seqMixer = new AttentionMixer(pickMixerOptions(seq))
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, limit)
		const dim = TINY_HYBRID_ARCHITECTURE.dimension
		const input = Float32Array.from({ length: count * dim }, (_, i) => Math.sin(i * 0.37 + 1))
		new Float32Array(batch.context.memory.buffer).set(input, layout.activations + layout.residual)
		batchMixer.mix(3, count, 0)
		const { queries, groups } = TINY_HYBRID_ARCHITECTURE
		const gateNormCommands = names.filter((name) => name === 'copy' || name === 'normalize')
		expect(gateNormCommands.length).toBeLessThanOrEqual(
			3 + queries + (queries - 1) + queries + groups,
		)
		const batchOut = readRegion(
			batch.context.memory,
			layout.activations + layout.normed,
			count * dim,
		)
		const seqOut = new Float32Array(count * dim)
		for (let t = 0; t < count; t += 1) {
			new Float32Array(seq.context.memory.buffer).set(
				input.subarray(t * dim, (t + 1) * dim),
				layout.activations + layout.residual,
			)
			seqMixer.mix(3, 1, t)
			seqOut.set(readRegion(seq.context.memory, layout.activations + layout.normed, dim), t * dim)
		}
		expect(matchesBits(batchOut, seqOut)).toBe(true)
	})

	it('grows the CPU rotary table lazily across 2048-position chunks to exact eager computeRotaryTable bits', async () => {
		const limit = 4096
		const arch = {
			...TINY_ARCHITECTURE,
			rotary: 16,
			head: 16,
			queries: 2,
			groups: 1,
		}
		const layout = computeMemoryLayout(arch, limit)
		const words = layout.activations + limit * computeProjection(arch) + 4096
		const memory = new WebAssembly.Memory({
			initial: Math.ceil((words * 4) / 65_536),
			maximum: Math.ceil((words * 4) / 65_536),
		})
		const mixer = new AttentionMixer({
			context: { memory, strict: true, architecture: arch, limit },
			executor: {
				shared: false,
				start: async () => undefined,
				multiply: () => undefined,
				attend: () => undefined,
				gate: () => undefined,
				convolve: () => undefined,
				recur: () => undefined,
				destroy: async () => undefined,
			},
			weights: {
				embedding: { offset: layout.weights, format: 'F32', rows: arch.vocabulary },
				blocks: [
					{
						mixer: 'attention',
						attention: layout.weights,
						projection: [{ offset: layout.weights, format: 'F32', rows: 64 }],
						output: { offset: layout.weights, format: 'F32', rows: arch.dimension },
						feedforward: layout.weights,
						gate: [{ offset: layout.weights, format: 'F32', rows: arch.width }],
						down: { offset: layout.weights, format: 'F32', rows: arch.dimension },
					},
				],
				norm: layout.weights,
				length: words * 4,
			},
		})
		const projectedBase = layout.activations + layout.projected
		const floats = new Float32Array(memory.buffer)
		const sample = Float32Array.from({ length: computeProjection(arch) }, (_, i) =>
			Math.fround(Math.sin(i * 0.5 + 1)),
		)
		const pos = 2050
		const eagerTable = computeRotaryTable(arch, limit)
		const expectedQ = new Float32Array(sample.subarray(0, arch.queries * arch.head))
		const half = arch.rotary / 2
		for (let headIdx = 0; headIdx < arch.queries; headIdx += 1) {
			for (let pair = 0; pair < half; pair += 1) {
				const angle = 2 * (pos * half + pair)
				const cos = eagerTable[angle] ?? 0
				const sin = eagerTable[angle + 1] ?? 0
				const s = headIdx * arch.head + 2 * pair
				const first = expectedQ[s] ?? 0
				const second = expectedQ[s + 1] ?? 0
				expectedQ[s] = first * cos - second * sin
				expectedQ[s + 1] = second * cos + first * sin
			}
		}
		floats.set(sample, projectedBase)
		mixer.mix(0, 1, 0, [[0, 0, 0]])
		floats.set(sample, projectedBase)
		mixer.mix(0, 1, 0, [[pos, pos, pos]])
		const actualQ = readRegion(memory, projectedBase, arch.queries * arch.head)
		expect(matchesBits(actualQ, expectedQ)).toBe(true)
		expect(eagerTable[2 * (pos * half) + 0]).toBe(Math.cos(pos))
		expect(eagerTable[2 * (pos * half) + 1]).toBe(Math.sin(pos))
	})
})
