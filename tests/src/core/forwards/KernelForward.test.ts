import type {
	BatchPage,
	BatchSpan,
	DeltaState,
	RotaryPosition,
	SelectResult,
	SequenceEntry,
} from '@src/core'
import { captureError, createRecorder, invokeUnchecked, requireValue } from '@orkestrel/test'
import {
	Adapter,
	Backbone,
	biasLogits,
	buildAdapterSum,
	compileKernel,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaProjection,
	computeDeltaStateSizes,
	computeLookaheadResult,
	computeMemoryLayout,
	computeMemoryLength,
	computeMixers,
	computeTopK,
	createSerialExecutor,
	FORWARD_CHUNK,
	isInferError,
	KernelForward,
	penalizeLogits,
	resolveSelectAdjustment,
	Sampler,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildMoEBase,
	buildRoundSequence,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyWeights,
	computeHybridRegions,
	computeMoEReference,
	computeReferenceFeature,
	computeReferenceLogits,
	computeRelativeError,
	createBackboneOptions,
	createBatchSchedulerFixture,
	createRecordingAdapter,
	createRecordingExecutor,
	createRecordingExpertPager,
	createRecordingForward,
	createRoundOptions,
	HYBRID_MEMORY_DIGEST,
	matchesBits,
	matchesForwardRun,
	pickKernelForwardOptions,
	predictCold,
	QUANT_MOE_ARCHITECTURE,
	readForwardRun,
	SELECT_PENALTY_CASES,
	stageNothing,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
	TINY_MOE_ARCHITECTURE,
	verifyNothing,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const WEIGHTS = buildTinyWeights()
const TOKENS: readonly number[] = [263, 0, 5, 200, 33, 17, 90]
const CHUNKED: readonly number[] = [263, 0, 5, 200, 33, 17, 90, 1, 2, 3, 4, 5]
const FAMILIES: ReadonlyArray<readonly [base: Uint8Array<ArrayBuffer>, limit: number]> = [
	[BASE, 16],
	[HYBRID, TINY_HYBRID_LIMIT],
]
const MODES: ReadonlyArray<readonly [name: string, module: WebAssembly.Module | undefined]> = [
	['scalar strict', undefined],
	['compiled strict', compileKernel(true, false)],
]
// Each step packs its spans into one batch: a cold prefill of 1 row beside one of 3, a warm decode
// beside a warm prefill of 2, a step whose spans skip the writeback, and a decode after it.
const BATCH_STEPS: ReadonlyArray<
	ReadonlyArray<{
		readonly slot: number
		readonly entries: readonly number[]
		readonly past: number
		readonly writeback?: boolean
	}>
> = [
	[
		{ slot: 0, entries: [72], past: 0 },
		{ slot: 1, entries: [101, 108, 32], past: 0 },
	],
	[
		{ slot: 0, entries: [9], past: 1 },
		{ slot: 1, entries: [10, 11], past: 3 },
	],
	[
		{ slot: 0, entries: [33], past: 2, writeback: false },
		{ slot: 1, entries: [12], past: 5, writeback: false },
	],
	[
		{ slot: 0, entries: [34], past: 3 },
		{ slot: 1, entries: [13], past: 6 },
	],
]
// Each round packs a span that selects 3 candidates beside a span that reads its full logits, over
// sequences of different lengths, so the scratch rows grow and then serve a smaller batch.
const SELECT_ROUNDS: ReadonlyArray<readonly [readonly number[], readonly number[]]> = [
	[
		[263, 0, 5],
		[200, 33],
	],
	[
		[263, 0, 5, 200, 33, 17],
		[90, 1],
	],
	[[5], [17, 90]],
]

describe('KernelForward', () => {
	describe('chunk', () => {
		// Row 2 of s2-context's outcomes: 12 rows split as 1 row a pass, 5, 5, and 2, and 7 and 5.
		// Read at 1,457 ms alone (s2-context ticket 6).
		it(
			'runs a predict, its continuation, a prefill, and the rows before a round in passes of 1, 5, or 7 rows to the one-pass cache, states, and logits, bit for bit, on both families',
			{
				timeout: 15_000,
			},
			async () => {
				const readings = await Promise.all(
					FAMILIES.map(async ([base, limit]) => {
						const whole = await createRoundOptions(base, limit)
						onTestFinished(() => whole.executor.destroy())
						const reference = await readForwardRun(
							new KernelForward(pickKernelForwardOptions(whole)),
							CHUNKED,
						)
						return Promise.all(
							[1, 5, 7].map(async (chunk) => {
								const options = await createRoundOptions(base, limit)
								onTestFinished(() => options.executor.destroy())
								const run = await readForwardRun(
									new KernelForward({ ...pickKernelForwardOptions(options), chunk }),
									CHUNKED,
								)
								return matchesForwardRun(run, reference)
							}),
						)
					}),
				)
				expect(readings).toStrictEqual([
					[true, true, true],
					[true, true, true],
				])
			},
		)

		// Row 2's gate on `HYBRID_MEMORY_DIGEST`: a pass reuses the activation rows from row 0.
		it('reads the hybrid memory digest unchanged in passes that hold each sequence whole, and the caches unchanged in passes of 1, 5, and 7 rows, whose reused activation rows move the whole region', async () => {
			const whole = await computeHybridRegions(HYBRID)
			const wide = await computeHybridRegions(HYBRID, undefined, TINY_HYBRID_LIMIT)
			const chunked = await Promise.all(
				[1, 5, 7].map((chunk) => computeHybridRegions(HYBRID, undefined, chunk)),
			)
			expect(whole.memory).toBe(HYBRID_MEMORY_DIGEST)
			expect(wide).toStrictEqual(whole)
			expect(chunked.map((regions) => regions.cache)).toStrictEqual([
				whole.cache,
				whole.cache,
				whole.cache,
			])
			expect(chunked.map((regions) => regions.memory === HYBRID_MEMORY_DIGEST)).toStrictEqual([
				false,
				false,
				false,
			])
		})

		it('checks before each pass after the first as before each block, and rejects at the pass whose check throws', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward({ ...pickKernelForwardOptions(options), chunk: 5 })
			const checks = createRecorder<readonly []>()
			await forward.predict({ sequence: CHUNKED, past: 0, check: checks.handler })
			// 3 blocks a pass over 3 passes: 2 checks inside each pass, and 1 before each later pass.
			expect(checks.count).toBe(3 * 2 + 2)
			const reason = new Error('stop')
			const stops = createRecorder<readonly []>()
			await expect(
				forward.predict({
					sequence: CHUNKED,
					past: 0,
					check: () => {
						stops.handler()
						if (stops.count === 3) throw reason
					},
				}),
			).rejects.toBe(reason)
			expect(stops.count).toBe(3)
		})

		it('refuses a chunk that is no positive integer with ARGUMENT', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const refusals = [0, -1, 2.5, Number.NaN].map((chunk) =>
				captureError(() => new KernelForward({ ...pickKernelForwardOptions(options), chunk })),
			)
			expect(refusals.map((error) => isInferError(error) && error.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
			])
		})

		it(
			'runs 400-token predict and embed at limit = 1024 (> FORWARD_CHUNK) in minimal WASM memory without weight corruption',
			{
				timeout: 30_000,
			},
			async () => {
				const largeLimit = 1024
				const wide = await createBackboneOptions(HYBRID, largeLimit)
				const ref = await createBackboneOptions(HYBRID, largeLimit)
				onTestFinished(() => wide.executor.destroy())
				onTestFinished(() => ref.executor.destroy())
				const chunkLayout = computeMemoryLayout(wide.context.architecture, FORWARD_CHUNK)
				const wideLayout = computeMemoryLayout(wide.context.architecture, largeLimit)
				expect(wideLayout.weights - 4 * wideLayout.activations).toBe(
					chunkLayout.weights - 4 * chunkLayout.activations,
				)
				expect(4 * wideLayout.activations).toBeGreaterThan(4 * chunkLayout.activations)
				expect(wide.context.memory.buffer.byteLength).toBeGreaterThanOrEqual(
					4 * computeMemoryLength(wide.context.architecture, largeLimit),
				)
				const beforeWeights = new Uint8Array(
					wide.context.memory.buffer.slice(wideLayout.weights, wide.weights.length),
				)
				const forward = new KernelForward(pickKernelForwardOptions(wide))
				const reference = new KernelForward({ ...pickKernelForwardOptions(ref), chunk: 64 })
				const sequence = Array.from(
					{ length: 400 },
					(_, index) => TOKENS[index % TOKENS.length] ?? 0,
				)
				const actualPredict = await forward.predict({ sequence, past: 0, check: stageNothing })
				const expectedPredict = await reference.predict({ sequence, past: 0, check: stageNothing })
				expect(matchesBits(actualPredict, expectedPredict)).toBe(true)
				const actualEmbed = await forward.embed({
					tokens: sequence,
					depth: TINY_HYBRID_ARCHITECTURE.layers,
					check: stageNothing,
				})
				const expectedEmbed = await reference.embed({
					tokens: sequence,
					depth: TINY_HYBRID_ARCHITECTURE.layers,
					check: stageNothing,
				})
				expect(matchesBits(actualEmbed, expectedEmbed)).toBe(true)
				const afterWeights = new Uint8Array(
					wide.context.memory.buffer.slice(wideLayout.weights, wide.weights.length),
				)
				expect(afterWeights).toStrictEqual(beforeWeights)
			},
		)

		it(
			'batches score() and prefixes() over 128 tokens (> 64) to exact chunked reference bits without corrupting weights',
			{
				timeout: 15_000,
			},
			async () => {
				const limit = 256
				const wide = await createBackboneOptions(HYBRID, limit)
				const ref = await createBackboneOptions(HYBRID, limit)
				onTestFinished(() => wide.executor.destroy())
				onTestFinished(() => ref.executor.destroy())
				const layout = computeMemoryLayout(wide.context.architecture, limit)
				const beforeWeights = new Uint8Array(
					wide.context.memory.buffer.slice(layout.weights, wide.weights.length),
				)
				const forward = new KernelForward(pickKernelForwardOptions(wide))
				const reference = new KernelForward({ ...pickKernelForwardOptions(ref), chunk: 17 })
				const sequence = Array.from(
					{ length: 128 },
					(_, index) => TOKENS[index % TOKENS.length] ?? 0,
				)
				const actualScore = await forward.score({ sequence, prompt: 1, check: stageNothing })
				const expectedScore = await reference.score({ sequence, prompt: 1, check: stageNothing })
				expect(actualScore.count).toBe(expectedScore.count)
				expect(actualScore.loss).toBe(expectedScore.loss)
				expect(matchesBits(actualScore.logprobs, expectedScore.logprobs)).toBe(true)
				const actualPrefixes = await forward.prefixes({
					tokens: Uint32Array.from(sequence),
					depth: TINY_HYBRID_ARCHITECTURE.layers,
					check: stageNothing,
				})
				const expectedPrefixes = await reference.prefixes({
					tokens: Uint32Array.from(sequence),
					depth: TINY_HYBRID_ARCHITECTURE.layers,
					check: stageNothing,
				})
				expect(matchesBits(actualPrefixes, expectedPrefixes)).toBe(true)
				const afterWeights = new Uint8Array(
					wide.context.memory.buffer.slice(layout.weights, wide.weights.length),
				)
				expect(afterWeights).toStrictEqual(beforeWeights)
			},
		)
	})

	describe('pager', () => {
		it('refuses a present pager that isExpertPager refuses with ARGUMENT and admits a stage-only pager', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const refusals = [
				undefined,
				null,
				{},
				{ stage: 'stage' },
				{ verify: verifyNothing },
				{ stage: stageNothing, verify: 1 },
			].map((pager) =>
				captureError(() =>
					Reflect.construct(KernelForward, [{ ...pickKernelForwardOptions(options), pager }]),
				),
			)
			expect(
				refusals.map((error) => isInferError(error) && error.code === 'ARGUMENT' && error.context),
			).toStrictEqual(refusals.map(() => ({ field: 'pager' })))
			expect(
				new KernelForward({ ...pickKernelForwardOptions(options), pager: { stage: stageNothing } }),
			).toBeInstanceOf(KernelForward)
		})
	})

	describe('shift()', () => {
		it("drops a run of rows after the kept ones and moves the later rows down, the first block's values bit for bit and its turned keys within 1e-5 of a cold forward over the cut sequence, which unturned keys miss", async () => {
			const sequence = [72, 101, 108, 108, 111, 33, 263, 0, 5, 200]
			const cut = [...sequence.slice(0, 2), ...sequence.slice(5)]
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			await forward.predict({ sequence, past: 0, check: () => undefined })
			const before = await forward.save({ rows: sequence.length })
			await forward.shift({ keep: 2, discard: 3, rows: sequence.length })
			const after = await forward.save({ rows: cut.length })
			const fresh = await createBackboneOptions(BASE, 16)
			onTestFinished(() => fresh.executor.destroy())
			const coldForward = new KernelForward(pickKernelForwardOptions(fresh))
			await coldForward.predict({ sequence: cut, past: 0, check: () => undefined })
			const cold = await coldForward.save({ rows: cut.length })
			// The first block's keys and values read their own token alone, so the cold forward writes
			// them at the moved rows' positions. The tiny decoder's key rows hold 2 heads of 4 lanes.
			const span = TINY_ARCHITECTURE.groups * TINY_ARCHITECTURE.head
			const keys = requireValue(after.keys[0], "the first block's keys")
			const coldKeys = requireValue(cold.keys[0], "the cold first block's keys")
			const unturned = requireValue(before.keys[0], "the first block's keys before the shift")
			expect(
				matchesBits(
					requireValue(after.values[0], "the first block's values"),
					requireValue(cold.values[0], "the cold first block's values"),
				),
			).toBe(true)
			expect(matchesBits(keys.slice(0, 2 * span), coldKeys.slice(0, 2 * span))).toBe(true)
			expect(computeRelativeError(coldKeys.slice(2 * span), keys.slice(2 * span))).toBeLessThan(
				1e-5,
			)
			expect(
				computeRelativeError(coldKeys.slice(2 * span), unturned.slice(5 * span)),
			).toBeGreaterThan(1e-2)
		})

		it('refuses a base with delta blocks with UNSUPPORTED', async () => {
			const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
			await expect(
				forward.shift({ keep: 1, discard: 2, rows: TOKENS.length }),
			).rejects.toMatchObject({ code: 'UNSUPPORTED' })
		})
	})

	it("saves a sequence's cache and loads it back after another sequence, so a predict continues it to the bits of a cold forward, which skipping the load misses", async () => {
		const saved = [72, 101, 108, 108]
		const next = [...saved, 111]
		const readings = await Promise.all(
			FAMILIES.flatMap(([base, limit]) =>
				[true, false].map(async (loaded) => {
					const options = await createBackboneOptions(base, limit)
					onTestFinished(() => options.executor.destroy())
					const forward = new KernelForward(pickKernelForwardOptions(options))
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
				const forward = new KernelForward(pickKernelForwardOptions(options))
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
		const forward = new KernelForward(pickKernelForwardOptions(options))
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
		const forward = new KernelForward({
			...pickKernelForwardOptions(options),
			executor: recording.executor,
		})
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
				const forward = new KernelForward(pickKernelForwardOptions(options))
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

	it("reuses one set of arrays for every round's delta state, and the later round still restores to the bits of a cold forward", async () => {
		const prompt = [72, 101, 108, 108]
		const kept = [...prompt, 9, 7]
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(pickKernelForwardOptions(options))
		const first = await forward.verify({
			sequence: [72, 101, 108, 111, 32],
			past: 0,
			count: 2,
			check: () => undefined,
		})
		const second = await forward.verify({
			sequence: [...prompt, 9, 10],
			past: 0,
			count: 2,
			check: () => undefined,
		})
		const one = requireValue(first.state, 'the first round')
		const two = requireValue(second.state, 'the second round')
		expect([one.past, two.past]).toStrictEqual([3, 4])
		// The tiny hybrid base runs 3 delta blocks, each with one window and one set of matrices.
		expect(two.windows.map((copy, index) => copy === one.windows[index])).toStrictEqual([
			true,
			true,
			true,
		])
		expect(two.matrices.map((copy, index) => copy === one.matrices[index])).toStrictEqual([
			true,
			true,
			true,
		])
		await forward.restore({ state: two, count: 1 })
		const logits = await forward.predict({ sequence: kept, past: 5, check: () => undefined })
		expect(matchesBits(logits, await predictCold(HYBRID, kept, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it("copies a round's delta state into fresh arrays after a transfer detached the reused ones, and restores it to the bits of a cold forward", async () => {
		const prompt = [72, 101, 108, 108]
		const kept = [...prompt, 9, 7]
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(pickKernelForwardOptions(options))
		const first = await forward.verify({
			sequence: [72, 101, 108, 111, 32],
			past: 0,
			count: 2,
			check: () => undefined,
		})
		const reused = requireValue(first.state, 'the first round')
		const all = [...reused.windows, ...reused.matrices]
		const buffers = all.map((copy) => copy.buffer).filter((buffer) => buffer instanceof ArrayBuffer)
		// The tiny hybrid base runs 3 delta blocks, each with one window and one set of matrices.
		expect(buffers).toHaveLength(6)
		// A worker's reply transfers a round's arrays this way, which detaches them where they were.
		const moved = structuredClone(all, { transfer: buffers })
		expect(all.map((copy) => copy.length)).toStrictEqual([0, 0, 0, 0, 0, 0])
		const second = await forward.verify({
			sequence: [...prompt, 9, 10],
			past: 0,
			count: 2,
			check: () => undefined,
		})
		const state = requireValue(second.state, 'the second round')
		expect([...state.windows, ...state.matrices].map((copy) => copy.length)).toStrictEqual(
			moved.map((copy) => copy.length),
		)
		await forward.restore({ state, count: 1 })
		const logits = await forward.predict({ sequence: kept, past: 5, check: () => undefined })
		expect(matchesBits(logits, await predictCold(HYBRID, kept, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('copies no delta state from a round from row 0, whose forward clears every block, and still copies one past row 0', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(pickKernelForwardOptions(options))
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
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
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
		const forward = new KernelForward(pickKernelForwardOptions(options))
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
		const forward = new KernelForward(pickKernelForwardOptions(options))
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
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const opening = await forward.prefill({ sequence, past: 0, check: () => undefined })
			expect(opening.states.map((row) => row.length)).toStrictEqual(
				sequence.map(() => options.context.architecture.dimension),
			)
			expect(matchesBits(opening.logits, await predictCold(base, sequence, limit))).toBe(true)
			const single = await createRoundOptions(base, limit)
			onTestFinished(() => single.executor.destroy())
			const rounds = new KernelForward(pickKernelForwardOptions(single))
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
				const forward = new KernelForward(pickKernelForwardOptions(options))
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

	it("reads each adapter weight a single time at the bind, none per forward or rescale, and matches the summed adapters' plain weights", async () => {
		const options = await createBackboneOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const settings = {
			digest: 'd'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 11),
				buildAdapterPair(TINY_ARCHITECTURE, 2, 'ffn_down', 2, 4, 17),
			],
		} as const
		const { adapter, reads } = createRecordingAdapter(settings)
		const once = ['attn_q.down', 'attn_q.up', 'ffn_down.down', 'ffn_down.up']
		const command = { sequence: TOKENS, past: 0, check: stageNothing }
		const forward = new KernelForward({ ...pickKernelForwardOptions(options), adapter })
		expect(reads.calls.flat().toSorted()).toStrictEqual(once)
		const bound = await forward.predict(command)
		await forward.predict(command)
		await forward.adapt({ adapter, scale: 0.5 })
		const halved = await forward.predict(command)
		await forward.adapt({ adapter, scale: 1 })
		expect(matchesBits(await forward.predict(command), bound)).toBe(true)
		expect(reads.count).toBe(once.length)
		await forward.adapt({})
		await forward.adapt({ adapter })
		expect(reads.count).toBe(2 * once.length)

		const plain = new Adapter({ ...settings, scale: 0.5 })
		await forward.adapt({ adapter: plain })
		expect(matchesBits(await forward.predict(command), halved)).toBe(true)

		// A composition binds the same bits as an adapter that holds its concatenated weights.
		const other = new Adapter({
			...settings,
			digest: 'e'.repeat(64),
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 3, 6, 29)],
		})
		const sum = requireValue(buildAdapterSum([plain, other]), 'the composition')
		await forward.adapt({ adapter: sum })
		const summed = await forward.predict(command)
		await forward.adapt({
			adapter: new Adapter({
				...settings,
				alpha: 1,
				pairs: sum.pairs.map((pair) => ({ ...pair })),
			}),
		})
		expect(matchesBits(await forward.predict(command), summed)).toBe(true)
		expect(matchesBits(summed, halved)).toBe(false)
	})

	it('applies ffn_gate, ffn_up, and ffn_down LoRA updates, preserves base weights, is bit-equal at scale 0, and keeps verify/restore parity on adapted hybrid delta blocks', async () => {
		const llamaOptions = await createBackboneOptions(BASE, 16)
		onTestFinished(() => llamaOptions.executor.destroy())
		const llamaLayout = computeMemoryLayout(TINY_ARCHITECTURE, 16)
		const weightsBefore = new Uint8Array(llamaOptions.context.memory.buffer).slice(
			llamaLayout.weights,
			llamaOptions.weights.length,
		)
		const forward = new KernelForward(pickKernelForwardOptions(llamaOptions))
		const baseLogits = await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
		const adapter = new Adapter({
			digest: 'd'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_gate', 2, 4, 11),
				buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_up', 2, 4, 13),
				buildAdapterPair(TINY_ARCHITECTURE, 2, 'ffn_down', 2, 4, 17),
			],
		})
		await forward.adapt({ adapter, scale: 0 })
		const zeroLogits = await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
		expect(matchesBits(zeroLogits, baseLogits)).toBe(true)
		await forward.adapt({ adapter, scale: 1 })
		const adaptedLogits = await forward.predict({
			sequence: TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(adaptedLogits, baseLogits)).toBe(false)
		await forward.adapt({})
		const clearedLogits = await forward.predict({
			sequence: TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(clearedLogits, baseLogits)).toBe(true)
		expect(
			new Uint8Array(llamaOptions.context.memory.buffer).slice(
				llamaLayout.weights,
				llamaOptions.weights.length,
			),
		).toStrictEqual(weightsBefore)
		await expect(forward.adapt({ adapter, scale: Number.NaN })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		const wrongFamily = new Adapter({
			digest: 'e'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv')],
		})
		await expect(forward.adapt({ adapter: wrongFamily })).rejects.toMatchObject({ code: 'BINDING' })
		await forward.destroy()
		await expect(forward.adapt({})).rejects.toMatchObject({ code: 'DESTROYED' })

		const hybridA = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => hybridA.executor.destroy())
		const hybridB = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => hybridB.executor.destroy())
		const hybridAdapter = new Adapter({
			digest: 'f'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 19),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 1, 'ssm_out', 2, 4, 23),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_gate', 2, 4, 29),
			],
		})
		const roundForward = new KernelForward({
			...pickKernelForwardOptions(hybridA),
			adapter: hybridAdapter,
		})
		const coldForward = new KernelForward({
			...pickKernelForwardOptions(hybridB),
			adapter: hybridAdapter,
		})
		const prompt = [72, 101, 108]
		const round = await roundForward.verify({
			sequence: [...prompt, 108, 111, 32],
			past: 0,
			count: 3,
			check: () => undefined,
		})
		await roundForward.restore({ state: requireValue(round.state, 'delta state'), count: 1 })
		const resumed = await roundForward.predict({
			sequence: [...prompt, 108, 99],
			past: 4,
			check: () => undefined,
		})
		const expected = await coldForward.predict({
			sequence: [...prompt, 108, 99],
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(resumed, expected)).toBe(true)
	})

	describe('batch()', () => {
		it.for(MODES)(
			'matches the single-stream forward to the bit over cold, warm, mixed, and writeback-free delta spans on %s',
			async ([, module]) => {
				const forwards = await Promise.all(
					[0, 1].map(async () => {
						const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
						onTestFinished(() => options.executor.destroy())
						const context = { ...options.context, ...(module === undefined ? {} : { module }) }
						const executor = createSerialExecutor()
						await executor.start(context)
						onTestFinished(() => executor.destroy())
						return new KernelForward({ ...pickKernelForwardOptions(options), context, executor })
					}),
				)
				const batched = requireValue(forwards[0], 'the batched forward')
				const single = requireValue(forwards[1], 'the single-stream forward')
				const [windowSize, matrixSize] = computeDeltaStateSizes(TINY_HYBRID_ARCHITECTURE)
				const deltas = computeMixers(TINY_HYBRID_ARCHITECTURE).filter(
					(mixer) => mixer === 'delta',
				).length
				const slots = Array.from(
					{ length: 2 },
					(_, id): { page: BatchPage; delta: DeltaState } => ({
						page: {
							id,
							format: 'F32',
							block: 16,
							buffer: new ArrayBuffer(computeCachePageBytes(TINY_HYBRID_ARCHITECTURE, 16, 'F32')),
							stride: computeCacheRowBytes(
								TINY_HYBRID_ARCHITECTURE.groups * TINY_HYBRID_ARCHITECTURE.head,
								'F32',
							),
						},
						delta: {
							past: 0,
							windows: Array.from({ length: deltas }, () => new Float32Array(windowSize)),
							matrices: Array.from({ length: deltas }, () => new Float32Array(matrixSize)),
						},
					}),
				)
				const fulls: number[][] = [[], []]
				const matched: boolean[] = []
				for (const step of BATCH_STEPS) {
					const spans = step.map(({ slot, entries, past, writeback }): BatchSpan => {
						const owned = requireValue(slots[slot], 'the slot')
						return {
							entries,
							past,
							positions: entries.map((_, index): RotaryPosition => [
								past + index,
								past + index,
								past + index,
							]),
							pages: [owned.page],
							delta: owned.delta,
							readout: true,
							...(writeback === undefined ? {} : { writeback }),
						}
					})
					const got = await batched.batch({ spans, check: () => undefined })
					for (const [index, { slot, entries }] of step.entries()) {
						const full = requireValue(fulls[slot], 'the sequence')
						full.push(...entries)
						const expected = await single.predict({
							sequence: [...full],
							past: 0,
							check: () => undefined,
						})
						matched.push(matchesBits(requireValue(got.logits[index], 'the span logits'), expected))
					}
				}
				expect(matched).toStrictEqual(BATCH_STEPS.flatMap((step) => step.map(() => true)))
			},
		)

		it('refuses a delta slot whose window or matrix has the wrong length with ARGUMENT', async () => {
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const [windowSize, matrixSize] = computeDeltaStateSizes(TINY_HYBRID_ARCHITECTURE)
			const deltas = computeMixers(TINY_HYBRID_ARCHITECTURE).filter(
				(mixer) => mixer === 'delta',
			).length
			const faults = await Promise.all(
				[
					[windowSize - 1, matrixSize],
					[windowSize, matrixSize + 1],
				].map(async ([window = 0, matrix = 0]) =>
					forward
						.batch({
							spans: [
								{
									entries: [72, 101],
									past: 0,
									positions: [
										[0, 0, 0],
										[1, 1, 1],
									],
									pages: [
										{
											id: 0,
											format: 'F32',
											block: 16,
											buffer: new ArrayBuffer(
												computeCachePageBytes(TINY_HYBRID_ARCHITECTURE, 16, 'F32'),
											),
											stride: computeCacheRowBytes(
												TINY_HYBRID_ARCHITECTURE.groups * TINY_HYBRID_ARCHITECTURE.head,
												'F32',
											),
										},
									],
									delta: {
										past: 0,
										windows: Array.from({ length: deltas }, () => new Float32Array(window)),
										matrices: Array.from({ length: deltas }, () => new Float32Array(matrix)),
									},
									readout: true,
								},
							],
							check: () => undefined,
						})
						.then(
							() => undefined,
							(error: unknown) => error,
						),
				),
			)
			expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
			])
		})

		it.for(MODES)(
			'cuts a selected readout span to its top 3 and leaves a plain span its full logits, over reused scratch rows, on %s',
			async ([, module]) => {
				const forwards = await Promise.all(
					[0, 1].map(async () => {
						const options = await createRoundOptions(BASE, 16)
						onTestFinished(() => options.executor.destroy())
						const context = { ...options.context, ...(module === undefined ? {} : { module }) }
						const executor = createSerialExecutor()
						await executor.start(context)
						onTestFinished(() => executor.destroy())
						return new KernelForward({ ...pickKernelForwardOptions(options), context, executor })
					}),
				)
				const batched = requireValue(forwards[0], 'the batched forward')
				const single = requireValue(forwards[1], 'the single-stream forward')
				const readings: boolean[][] = []
				for (const [selected, plain] of SELECT_ROUNDS) {
					const spans = [
						{ entries: selected, selection: 3 },
						{ entries: plain, selection: undefined },
					].map(({ entries, selection }, id): BatchSpan => ({
						entries,
						past: 0,
						positions: entries.map((_, index): RotaryPosition => [index, index, index]),
						pages: [
							{
								id,
								format: 'F32',
								block: 16,
								buffer: new ArrayBuffer(computeCachePageBytes(TINY_ARCHITECTURE, 16, 'F32')),
								stride: computeCacheRowBytes(
									TINY_ARCHITECTURE.groups * TINY_ARCHITECTURE.head,
									'F32',
								),
							},
						],
						readout: true,
						...(selection === undefined ? {} : { selection }),
					}))
					const got = await batched.batch({ spans, check: () => undefined })
					const first = await single.predict({
						sequence: selected,
						past: 0,
						check: () => undefined,
					})
					const second = await single.predict({
						sequence: plain,
						past: 0,
						check: () => undefined,
					})
					const ids = computeTopK(first, 3)
					const pick = got.selections?.[0]
					readings.push([
						got.logits.length === 2,
						got.logits[0]?.length === 0,
						matchesBits(requireValue(got.logits[1], 'the plain logits'), second),
						got.selections?.[1] === undefined,
						Array.from(pick?.ids ?? []).join() === Array.from(ids).join(),
						matchesBits(
							pick?.logits ?? new Float32Array(),
							Float32Array.from(ids, (id) => first[id] ?? 0),
						),
					])
				}
				expect(readings).toStrictEqual(
					SELECT_ROUNDS.map(() => [true, true, true, true, true, true]),
				)
				await batched.destroy()
				await expect(batched.batch({ spans: [], check: () => undefined })).rejects.toMatchObject({
					code: 'DESTROYED',
				})
			},
		)

		it('cuts a lone selected readout span to its top candidates beside an empty logits placeholder', async () => {
			const options = await createRoundOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const entries = [263, 0, 5, 200]
			const expected = await predictCold(BASE, entries, 16)
			const got = await forward.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: entries.map((_, index): RotaryPosition => [index, index, index]),
						pages: [
							{
								id: 0,
								format: 'F32',
								block: 16,
								buffer: new ArrayBuffer(computeCachePageBytes(TINY_ARCHITECTURE, 16, 'F32')),
								stride: computeCacheRowBytes(
									TINY_ARCHITECTURE.groups * TINY_ARCHITECTURE.head,
									'F32',
								),
							},
						],
						readout: true,
						selection: 3,
					},
				],
				check: () => undefined,
			})
			const ids = computeTopK(expected, 3)
			const pick = requireValue(got.selections?.[0], 'the selection')
			expect(got.logits.map((row) => row.length)).toStrictEqual([0])
			expect(Array.from(pick.ids)).toStrictEqual(Array.from(ids))
			expect(
				matchesBits(
					pick.logits,
					Float32Array.from(ids, (id) => expected[id] ?? 0),
				),
			).toBe(true)
		})

		it('refuses a readout span selection outside 1 to 64 with ARGUMENT', async () => {
			const options = await createRoundOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const faults = await Promise.all(
				[0, 65, 1.5].map(async (selection) =>
					forward
						.batch({
							spans: [
								{
									entries: [263],
									past: 0,
									positions: [[0, 0, 0]],
									pages: [],
									readout: true,
									selection,
								},
							],
							check: () => undefined,
						})
						.then(
							() => undefined,
							(error: unknown) => error,
						),
				),
			)
			expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
			])
		})

		it('checks between layers and rejects at the layer whose check throws', async () => {
			const options = await createRoundOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const span: BatchSpan = {
				entries: [263, 0],
				past: 0,
				positions: [
					[0, 0, 0],
					[1, 1, 1],
				],
				pages: [
					{
						id: 0,
						format: 'F32',
						block: 16,
						buffer: new ArrayBuffer(computeCachePageBytes(TINY_ARCHITECTURE, 16, 'F32')),
						stride: computeCacheRowBytes(TINY_ARCHITECTURE.groups * TINY_ARCHITECTURE.head, 'F32'),
					},
				],
				readout: true,
			}
			const checks = createRecorder<readonly []>()
			await forward.batch({ spans: [span], check: checks.handler })
			expect(checks.count).toBe(TINY_ARCHITECTURE.layers - 1)
			const reason = new Error('stop')
			const stops = createRecorder<readonly []>()
			await expect(
				forward.batch({
					spans: [span],
					check: () => {
						stops.handler()
						if (stops.count === 2) throw reason
					},
				}),
			).rejects.toBe(reason)
			expect(stops.count).toBe(2)
		})
	})

	describe('select()', () => {
		it('cuts the last row of a predict to its top 1 and top 5 candidates, to the bits, on both families', async () => {
			const readings = await Promise.all(
				FAMILIES.flatMap(([base, limit]) =>
					[1, 5].map(async (count) => {
						const options = await createBackboneOptions(base, limit)
						onTestFinished(() => options.executor.destroy())
						const forward = new KernelForward(pickKernelForwardOptions(options))
						const selected = await forward.select({
							sequence: TOKENS,
							past: 0,
							limit: count,
							check: () => undefined,
						})
						const row = await forward.predict({ sequence: TOKENS, past: 0, check: () => undefined })
						const ids = computeTopK(row, count)
						return {
							got: Array.from(selected.ids),
							want: Array.from(ids),
							same: matchesBits(
								selected.logits,
								Float32Array.from(ids, (id) => row[id] ?? 0),
							),
						}
					}),
				),
			)
			expect(readings.map((reading) => reading.got)).toStrictEqual(
				readings.map((reading) => reading.want),
			)
			expect(readings.map((reading) => reading.got.length)).toStrictEqual([1, 5, 1, 5])
			expect(readings.map((reading) => reading.same)).toStrictEqual([true, true, true, true])
		})

		it('refuses a limit outside 1 to 64, and a sequence with no row after its cached rows, with ARGUMENT', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const faults = await Promise.all(
				[
					forward.select({ sequence: TOKENS, past: 0, limit: 0, check: () => undefined }),
					forward.select({ sequence: TOKENS, past: 0, limit: 65, check: () => undefined }),
					forward.select({ sequence: TOKENS, past: 0, limit: 1.5, check: () => undefined }),
					forward.select({
						sequence: TOKENS,
						past: TOKENS.length,
						limit: 1,
						check: () => undefined,
					}),
				].map(async (pending) =>
					pending.then(
						() => undefined,
						(error: unknown) => error,
					),
				),
			)
			expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
			])
			expect(faults.map((fault) => isInferError(fault) && fault.context)).toStrictEqual([
				{ limit: 0 },
				{ limit: 65 },
				{ limit: 1.5 },
				{ past: TOKENS.length, rows: TOKENS.length },
			])
		})

		it('cuts the logits Sampler scores under bias and penalties, to the bits and draw for draw, over token ids and an image', async () => {
			const image = await buildRoundSequence()
			const runs: ReadonlyArray<
				readonly [base: Uint8Array<ArrayBuffer>, limit: number, sequence: readonly SequenceEntry[]]
			> = [
				[BASE, 16, TOKENS],
				[HYBRID, TINY_HYBRID_LIMIT, TOKENS],
				[HYBRID, TINY_HYBRID_LIMIT, image],
			]
			const readings = await Promise.all(
				runs.flatMap(([base, limit, sequence]) =>
					SELECT_PENALTY_CASES.map(async ([name, options]) => {
						const backbone = await createBackboneOptions(base, limit)
						onTestFinished(() => backbone.executor.destroy())
						const forward = new KernelForward(pickKernelForwardOptions(backbone))
						const check = createRecorder<readonly []>().handler
						const row = await forward.predict({ sequence, past: 0, check })
						const tokens = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
						const count = requireValue(new Sampler(options).limit)
						const selected = await forward.select({
							sequence,
							past: 0,
							limit: count,
							...resolveSelectAdjustment(options),
							check,
						})
						const scores = biasLogits(penalizeLogits(row, tokens, options), options.bias ?? {})
						const ids = computeTopK(scores, count)
						const reference = new Sampler(options)
						const device = new Sampler(options)
						return {
							name,
							ids: Array.from(selected.ids),
							want: Array.from(ids),
							bits: matchesBits(
								selected.logits,
								Float32Array.from(ids, (id) => scores[id] ?? 0),
							),
							draws: Array.from({ length: 16 }, () => device.select(selected)),
							reference: Array.from({ length: 16 }, () => reference.sample(row, tokens)),
							signs: [
								tokens.some((id) => (row[id] ?? 0) > 0),
								tokens.some((id) => (row[id] ?? 0) <= 0),
							],
						}
					}),
				),
			)
			expect(readings.map(({ name, ids }) => [name, ids])).toStrictEqual(
				readings.map(({ name, want }) => [name, want]),
			)
			expect(readings.every(({ bits }) => bits)).toBe(true)
			expect(readings.map(({ name, draws }) => [name, draws])).toStrictEqual(
				readings.map(({ name, reference }) => [name, reference]),
			)
			// The repeat cases read both branches: the window holds positive and non-positive logits.
			expect(readings.map(({ signs }) => signs)).toContainEqual([true, true])
		})

		it('honors a -Infinity bias on the highest logit, greedy and sampled, and orders an exact tie by ascending id', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const check = createRecorder<readonly []>().handler
			const row = await forward.predict({ sequence: TOKENS, past: 0, check })
			const [top = 0, next = 0] = computeTopK(row, 2)
			const ban = { [top]: Number.NEGATIVE_INFINITY }
			const greedy = await forward.select({ sequence: TOKENS, past: 0, limit: 1, bias: ban, check })
			expect(Array.from(greedy.ids)).toStrictEqual([next])
			const sampled = { temperature: 1, topK: 5, bias: ban, seed: 9 }
			const cut = await forward.select({ sequence: TOKENS, past: 0, limit: 5, bias: ban, check })
			expect(Array.from(cut.ids)).not.toContain(top)
			const device = new Sampler(sampled)
			const reference = new Sampler(sampled)
			expect(Array.from({ length: 16 }, () => device.select(cut))).toStrictEqual(
				Array.from({ length: 16 }, () => reference.sample(row, TOKENS)),
			)
			// A bias lifting the runner-up onto the top logit exactly, found by single-precision steps.
			const lift = Array.from({ length: 64 }, (_, step) =>
				Math.fround((row[top] ?? 0) - (row[next] ?? 0) + (step - 32) * 2 ** -20),
			).find((delta) => Math.fround((row[next] ?? 0) + delta) === row[top])
			const tie = await forward.select({
				sequence: TOKENS,
				past: 0,
				limit: 2,
				bias: { [next]: requireValue(lift) },
				check,
			})
			expect(Array.from(tie.ids)).toStrictEqual([Math.min(top, next), Math.max(top, next)])
			expect(tie.logits[0]).toBe(tie.logits[1])
		})

		it('refuses a malformed bias or penalty with ARGUMENT before running a row', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const check = createRecorder<readonly []>()
			const commands = [
				{ bias: { 0: Number.POSITIVE_INFINITY } },
				{ bias: { '-1': 2 } },
				{ penalty: { repeat: 0 } },
				{ penalty: { window: 1.5 } },
				{ penalty: { presence: Number.NaN } },
				{ penalty: 'none' },
			]
			const faults = await Promise.all(
				commands.map(async (command) =>
					invokeUnchecked<Promise<SelectResult>>(forward, forward.select, [
						{ sequence: TOKENS, past: 0, limit: 1, check: check.handler, ...command },
					]).then(
						() => undefined,
						(error: unknown) => error,
					),
				),
			)
			expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual(
				commands.map(() => 'ARGUMENT'),
			)
			expect(
				faults.map((fault) => isInferError(fault) && Object.keys(fault.context ?? {})),
			).toStrictEqual([['bias'], ['bias'], ['repeat'], ['window'], ['presence'], ['penalty']])
			expect(check.count).toBe(0)
		})
	})

	describe('verify() selection', () => {
		it('cuts each checked row of a round to its top 4 with empty logits rows, and keeps the plain round full, on both families', async () => {
			const check = createRecorder<readonly []>().handler
			const readings = await Promise.all(
				FAMILIES.map(async ([base, limit]) => {
					const forwards = await Promise.all(
						[0, 1].map(async () => {
							const options = await createRoundOptions(base, limit)
							onTestFinished(() => options.executor.destroy())
							return new KernelForward(pickKernelForwardOptions(options))
						}),
					)
					const selecting = requireValue(forwards[0], 'the selecting forward')
					const plain = requireValue(forwards[1], 'the plain forward')
					const command = { sequence: [72, 101, 108, 9, 4], past: 0, count: 2, check }
					const full = await plain.verify(command)
					const round = await selecting.verify({ ...command, selection: 4 })
					const picks = requireValue(round.selections, 'the selections')
					const wanted = full.logits.map((row) => computeTopK(row, 4))
					return {
						placeholders: round.logits.map((row) => row.length),
						ids: picks.map((pick) => Array.from(pick.ids)),
						wanted: wanted.map((ids) => Array.from(ids)),
						logits: picks.map((pick, index) =>
							matchesBits(
								pick.logits,
								Float32Array.from(wanted[index] ?? [], (id) => full.logits[index]?.[id] ?? 0),
							),
						),
						states: round.states.map((row, index) =>
							matchesBits(row, requireValue(full.states[index], 'the plain state')),
						),
						plain: [full.selections, full.logits.map((row) => row.length)],
						carried: [round.state === undefined, full.state === undefined],
					}
				}),
			)
			expect(readings.map((reading) => reading.placeholders)).toStrictEqual([
				[0, 0],
				[0, 0],
			])
			expect(readings.map((reading) => reading.ids)).toStrictEqual(
				readings.map((reading) => reading.wanted),
			)
			expect(readings.map((reading) => reading.logits)).toStrictEqual([
				[true, true],
				[true, true],
			])
			expect(readings.map((reading) => reading.states)).toStrictEqual([
				[true, true],
				[true, true],
			])
			expect(readings.map((reading) => reading.plain)).toStrictEqual([
				[undefined, [TINY_ARCHITECTURE.vocabulary, TINY_ARCHITECTURE.vocabulary]],
				[undefined, [TINY_HYBRID_ARCHITECTURE.vocabulary, TINY_HYBRID_ARCHITECTURE.vocabulary]],
			])
			expect(readings.map((reading) => reading.carried)).toStrictEqual([
				[true, true],
				[false, false],
			])
		})

		it('refuses a round selection outside 1 to 64 with ARGUMENT before it runs', async () => {
			const options = await createRoundOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(options))
			const faults = await Promise.all(
				[0, 65, 1.5, Number.NaN].map(async (selection) =>
					forward
						.verify({ sequence: TOKENS, past: 0, count: 2, selection, check: () => undefined })
						.then(
							() => undefined,
							(error: unknown) => error,
						),
				),
			)
			expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
			])
		})
	})

	describe('granitemoe MoE forward, lookahead, and 3D overlays', () => {
		it(
			'matches the independent FP64 reference on F32 and Q4_K/Q6_K granitemoe bases across predict, verify, score, batch, and embed',
			{ timeout: 20_000 },
			async () => {
				const f32Bytes = buildMoEBase({
					architecture: TINY_MOE_ARCHITECTURE,
					format: 'F32',
					seed: 17,
				})
				const quantBytes = buildMoEBase({
					architecture: QUANT_MOE_ARCHITECTURE,
					format: 'Q4_K',
					seed: 29,
				})
				const sequence = [1, 5, 9, 3, 12]
				for (const [label, bytes, tolerance] of [
					['F32', f32Bytes, 1e-4],
					['Q4_K', quantBytes, 2e-2],
				] as const) {
					const refAll = computeMoEReference(bytes, sequence)
					const refLast = Float32Array.from(
						requireValue(refAll.at(-1), `${label} reference logits`),
					)
					const wasmOpts = await createRoundOptions(bytes, 16)
					onTestFinished(() => wasmOpts.executor.destroy())
					const wasmForward = new KernelForward(pickKernelForwardOptions(wasmOpts))
					const wasmLogits = await wasmForward.predict({
						sequence,
						past: 0,
						check: () => undefined,
					})
					expect(computeRelativeError(refLast, wasmLogits)).toBeLessThan(tolerance)

					// Continuation from cache matches cold predict bit for bit in strict mode.
					const splitOpts = await createRoundOptions(bytes, 16)
					onTestFinished(() => splitOpts.executor.destroy())
					const splitForward = new KernelForward(pickKernelForwardOptions(splitOpts))
					await splitForward.prefill({
						sequence: sequence.slice(0, 3),
						past: 0,
						check: () => undefined,
					})
					const continued = await splitForward.predict({
						sequence,
						past: 3,
						check: () => undefined,
					})
					expect(matchesBits(continued, wasmLogits)).toBe(true)

					// Score matches exact FP64 cross-entropy loss (prompt = 1 scores tokens 1..N-1 from rows 0..N-2).
					const scored = await wasmForward.score({ sequence, prompt: 1, check: () => undefined })
					let totalLoss = 0
					for (let pos = 0; pos < sequence.length - 1; pos += 1) {
						const row = requireValue(refAll[pos], 'ref row')
						const target = sequence[pos + 1] ?? 0
						let peak = Number.NEGATIVE_INFINITY
						for (let v = 0; v < row.length; v += 1) peak = Math.max(peak, row[v] ?? 0)
						let mass = 0
						for (let v = 0; v < row.length; v += 1) mass += Math.exp((row[v] ?? 0) - peak)
						totalLoss += -((row[target] ?? 0) - peak - Math.log(mass))
					}
					const expectedLoss = totalLoss / (sequence.length - 1)
					expect(Math.abs(scored.loss - expectedLoss)).toBeLessThan(tolerance)

					// Verify and embed run cleanly.
					const round = await wasmForward.verify({
						sequence,
						past: 0,
						count: 2,
						check: () => undefined,
					})
					expect(round.logits).toHaveLength(2)
					expect(matchesBits(requireValue(round.logits.at(-1), 'verify last'), wasmLogits)).toBe(
						true,
					)
					const feature = await wasmForward.embed({
						tokens: sequence,
						depth: 2,
						check: () => undefined,
					})
					expect(feature.length).toBe(wasmOpts.context.architecture.dimension)

					// Batch forward through BatchScheduler (paged KV + custom attention.scale + MoE) matches predict.
					const batchFixture = await createBatchSchedulerFixture(bytes, {
						slots: 2,
						block: 8,
						chunk: 8,
					})
					onTestFinished(() => batchFixture.destroy())
					const batchLogits = await batchFixture.scheduler.predict(sequence)
					expect(computeRelativeError(wasmLogits, batchLogits)).toBeLessThan(1e-4)
				}
			},
		)

		it('produces 0-ULP bit-identical logits under 0.22-residual speculative lookahead, reports misses before staging, propagates pager errors, and diverges from unverified routing', async () => {
			const f32Bytes = buildMoEBase({
				architecture: TINY_MOE_ARCHITECTURE,
				format: 'F32',
				seed: 41,
			})
			const quantBytes = buildMoEBase({
				architecture: QUANT_MOE_ARCHITECTURE,
				format: 'Q4_K',
				seed: 53,
			})
			const sequence = [2, 7, 13, 4, 19, 8]
			const pagedLogits: Float32Array[] = []
			for (const bytes of [f32Bytes, quantBytes]) {
				const baseOpts = await createRoundOptions(bytes, 16)
				onTestFinished(() => baseOpts.executor.destroy())
				const pagedOpts = await createRoundOptions(bytes, 16)
				onTestFinished(() => pagedOpts.executor.destroy())
				const recording = createRecordingExpertPager()
				const unpaged = new KernelForward(pickKernelForwardOptions(baseOpts))
				const paged = new KernelForward({
					...pickKernelForwardOptions(pagedOpts),
					pager: recording.pager,
				})
				const expected = await unpaged.predict({ sequence, past: 0, check: () => undefined })
				const actual = await paged.predict({ sequence, past: 0, check: () => undefined })
				pagedLogits.push(actual)
				expect(matchesBits(actual, expected)).toBe(true)
				expect(recording.stages.length).toBeGreaterThan(0)
				expect(recording.verifications).toHaveLength(2)
				// Layer 0 runs before any prior lookahead staging, so verify must observe misses > 0.
				const layer0 = requireValue(recording.verifications[0], 'layer 0 verification')
				expect(layer0.layer).toBe(0)
				expect(layer0.result.hits).toBe(0)
				expect(layer0.result.misses).toBe(layer0.experts.length)
				expect(layer0.result.misses).toBeGreaterThan(0)
				// Layer 0 lookahead stages layer 1 before layer 0 miss-staging and before layer 1 verify.
				const preStagedLayer1 = requireValue(recording.stages[0], 'layer 1 pre-verify stage')
				expect(preStagedLayer1.layer).toBe(1)
				expect(preStagedLayer1.experts.length).toBeGreaterThan(0)
				const layer0MissStage = requireValue(recording.stages[1], 'layer 0 miss stage')
				expect(layer0MissStage.layer).toBe(0)
				const layer1 = requireValue(recording.verifications[1], 'layer 1 verification')
				expect(layer1.layer).toBe(1)
				expect(layer1.result).toStrictEqual(
					computeLookaheadResult(preStagedLayer1.experts, layer1.experts),
				)
				expect(layer1.result.hits).toBeGreaterThan(0)
			}

			// Throwing pager hooks propagate cleanly out of predict().
			for (const failing of ['stage', 'verify'] as const) {
				const failOpts = await createRoundOptions(f32Bytes, 16)
				onTestFinished(() => failOpts.executor.destroy())
				const boom = new Error(`pager ${failing} failed`)
				const failingForward = new KernelForward({
					...pickKernelForwardOptions(failOpts),
					pager: {
						stage() {
							if (failing === 'stage') throw boom
						},
						verify() {
							if (failing === 'verify') throw boom
							return { hits: 0, misses: 0 }
						},
					},
				})
				await expect(
					failingForward.predict({ sequence: [2, 7], past: 0, check: () => undefined }),
				).rejects.toThrow(`pager ${failing} failed`)
			}

			// Negative control: unverified lookahead routing diverges from both FP64 exact reference and
			// the verified KernelForward output across the sequence by > 1e-3, while verified
			// KernelForward matches exact within < 1e-4 at every position.
			const verifyOpts = await createRoundOptions(f32Bytes, 16)
			onTestFinished(() => verifyOpts.executor.destroy())
			const verifyForward = new KernelForward(pickKernelForwardOptions(verifyOpts))
			const verifiedRound = await verifyForward.verify({
				sequence,
				past: 0,
				count: sequence.length,
				check: () => undefined,
			})
			expect(
				matchesBits(
					requireValue(verifiedRound.logits.at(-1), 'verified last'),
					requireValue(pagedLogits[0], 'f32 paged logits'),
				),
			).toBe(true)
			const exact = computeMoEReference(f32Bytes, sequence)
			const unverified = computeMoEReference(f32Bytes, sequence, { unverified: true })
			let maxKernelDiff = 0
			for (let pos = 0; pos < sequence.length; pos += 1) {
				const verifiedRow = requireValue(verifiedRound.logits[pos], 'verified row')
				const exactRow = Float32Array.from(requireValue(exact[pos], 'exact row'))
				const unverifiedRow = requireValue(unverified[pos], 'unverified row')
				expect(computeRelativeError(verifiedRow, exactRow)).toBeLessThan(1e-4)
				for (let v = 0; v < verifiedRow.length; v += 1) {
					maxKernelDiff = Math.max(
						maxKernelDiff,
						Math.abs((verifiedRow[v] ?? 0) - (unverifiedRow[v] ?? 0)),
					)
				}
			}
			expect(maxKernelDiff).toBeGreaterThan(1e-3)
		})

		it('applies 3D MoE adapters and 3D MoE section patches cleanly without mutating base weights', async () => {
			const bytes = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 67 })
			const opts = await createRoundOptions(bytes, 16)
			onTestFinished(() => opts.executor.destroy())
			const forward = new KernelForward(pickKernelForwardOptions(opts))
			const sequence = [1, 4, 7, 11]
			const baseLogits = await forward.predict({ sequence, past: 0, check: () => undefined })
			const adapter = new Adapter({
				digest: 'a'.repeat(64),
				family: 'granitemoe',
				alpha: 4,
				pairs: [
					{
						name: 'blk.0.ffn_gate_inp.weight',
						layer: 0,
						group: 'moe',
						target: 'ffn_gate_inp',
						slot: 'router',
						rank: 2,
						alpha: 4,
						columns: 32,
						rows: 4,
						down: Float32Array.from({ length: 2 * 32 }, (_, i) => ((i % 5) - 2) * 0.05),
						up: Float32Array.from({ length: 4 * 2 }, (_, i) => ((i % 3) - 1) * 0.08),
					},
					{
						name: 'blk.0.ffn_gate_exps.weight',
						layer: 0,
						group: 'moe',
						target: 'ffn_gate_exps',
						slot: 'gate',
						rank: 2,
						alpha: 4,
						columns: 32,
						rows: 16,
						experts: 4,
						down: Float32Array.from({ length: 4 * 2 * 32 }, (_, i) => ((i % 7) - 3) * 0.03),
						up: Float32Array.from({ length: 4 * 16 * 2 }, (_, i) => ((i % 5) - 2) * 0.04),
					},
				],
			})
			await forward.adapt({ adapter })
			const adaptedLogits = await forward.predict({ sequence, past: 0, check: () => undefined })
			expect(matchesBits(adaptedLogits, baseLogits)).toBe(false)
			await forward.adapt({})
			const restoredLogits = await forward.predict({ sequence, past: 0, check: () => undefined })
			expect(matchesBits(restoredLogits, baseLogits)).toBe(true)

			const downValues = new Float32Array(4 * 32 * 16)
			for (let i = 0; i < downValues.length; i += 1) downValues[i] = ((i % 9) - 4) * 0.02
			const patch = new Section({
				digest: 'b'.repeat(64),
				family: 'granitemoe',
				entries: [
					{
						name: 'blk.1.ffn_down_exps.weight',
						layer: 1,
						target: 'ffn_down_exps',
						rows: 32,
						columns: 16,
						experts: 4,
						values: downValues,
					},
				],
			})
			await forward.section({ patch })
			const patchedLogits = await forward.predict({ sequence, past: 0, check: () => undefined })
			expect(matchesBits(patchedLogits, baseLogits)).toBe(false)
			await forward.section({})
			const unpatchedLogits = await forward.predict({ sequence, past: 0, check: () => undefined })
			expect(matchesBits(unpatchedLogits, baseLogits)).toBe(true)
		})
	})
})

// Each family names its base, its limit, and the stride of its delta projection rows, 0 without any.
const SCOPE_FAMILIES: ReadonlyArray<
	readonly [name: string, base: Uint8Array<ArrayBuffer>, limit: number, stride: number]
> = [
	['the attention base', BASE, 16, 0],
	[
		'the hybrid base',
		HYBRID,
		TINY_HYBRID_LIMIT,
		computeDeltaProjection(requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')),
	],
]
// Each case names a base whose forward runs steps on the calling thread, the options that make it
// do so, and whether its blocks route experts: an adapter and a section patch over the attention
// base, and a granitemoe base, whose routing reads the router logits on the calling thread.
const STEP_CASES: ReadonlyArray<
	readonly [
		name: string,
		base: Uint8Array<ArrayBuffer>,
		extra: { readonly adapter?: Adapter; readonly patch?: Section },
		routed: boolean,
	]
> = [
	[
		'an adapted and patched attention base',
		BASE,
		{
			adapter: new Adapter({
				digest: 'c'.repeat(64),
				family: 'llama',
				alpha: 4,
				pairs: [
					buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 11),
					buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_gate', 2, 4, 13),
					buildAdapterPair(TINY_ARCHITECTURE, 2, 'ffn_down', 2, 4, 17),
				],
			}),
			patch: new Section({
				digest: 'd'.repeat(64),
				family: 'llama',
				entries: [
					buildSectionEntry(TINY_ARCHITECTURE, 'attn_output', 1),
					buildSectionEntry(TINY_ARCHITECTURE, 'ffn_up', 2),
					buildSectionEntry(TINY_ARCHITECTURE, 'output_norm'),
				],
			}),
		},
		false,
	],
	[
		'a granitemoe base',
		buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 17 }),
		{},
		true,
	],
]
// Packs a 1-row span beside a 3-row span, so the second span's delta rows move down to row 0.
const COPY_SPANS: ReadonlyArray<readonly number[]> = [[72], [101, 108, 32]]

describe('KernelForward recording scopes', () => {
	it.for(SCOPE_FAMILIES)(
		'opens a recording around each block and the readout, checks with none open, and matches immediate execution to the bit on %s',
		async ([, base, limit]) => {
			const options = await createRoundOptions(base, limit)
			onTestFinished(() => options.executor.destroy())
			const reference = await createRoundOptions(base, limit)
			onTestFinished(() => reference.executor.destroy())
			const inner = options.executor
			const events = createRecorder<readonly [name: string]>()
			const checks = createRecorder<readonly [closed: number]>()
			// The ring runs each command at once while closed, and queues it from `defer` to `execute`.
			const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 1, tasks: [] }
			const forward = new KernelForward({
				...pickKernelForwardOptions(options),
				executor: {
					shared: inner.shared,
					start: async (context) => inner.start(context),
					multiply: (command) => {
						events.handler('multiply')
						ring.tasks.push(() => inner.multiply(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					attend: (command) => {
						events.handler('attend')
						ring.tasks.push(() => inner.attend(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					gate: (command) => {
						events.handler('gate')
						ring.tasks.push(() => inner.gate(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					convolve: (command) => {
						events.handler('convolve')
						ring.tasks.push(() => inner.convolve(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					recur: (command) => {
						events.handler('recur')
						ring.tasks.push(() => inner.recur(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					normalize: (command) => {
						events.handler('normalize')
						ring.tasks.push(() => inner.normalize?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					rotate: (command) => {
						events.handler('rotate')
						ring.tasks.push(() => inner.rotate?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					unit: (command) => {
						events.handler('unit')
						ring.tasks.push(() => inner.unit?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					decay: (command) => {
						events.handler('decay')
						ring.tasks.push(() => inner.decay?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					add: (command) => {
						events.handler('add')
						ring.tasks.push(() => inner.add?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					experts: (command) => {
						events.handler('experts')
						ring.tasks.push(() => inner.experts?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					copy: (command) => {
						events.handler('copy')
						ring.tasks.push(() => inner.copy?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					defer: () => {
						events.handler('defer')
						ring.closed = 0
					},
					execute: () => {
						events.handler('execute')
						ring.closed = 1
						ring.tasks.splice(0).forEach((task) => task())
					},
					destroy: async () => inner.destroy(),
				},
			})
			const immediate = new KernelForward(pickKernelForwardOptions(reference))
			const { layers } = options.context.architecture
			const logits = await forward.predict({
				sequence: TOKENS,
				past: 0,
				check: () => checks.handler(ring.closed),
			})
			const defers = events.calls.filter(([name]) => name === 'defer').length
			const round = await forward.verify({
				sequence: [...TOKENS, 7, 8],
				past: TOKENS.length,
				count: 2,
				check: () => checks.handler(ring.closed),
			})
			const expected = await immediate.predict({
				sequence: TOKENS,
				past: 0,
				check: () => undefined,
			})
			const expectedRound = await immediate.verify({
				sequence: [...TOKENS, 7, 8],
				past: TOKENS.length,
				count: 2,
				check: () => undefined,
			})
			const rows = [...expectedRound.logits, ...expectedRound.states]
			expect([
				matchesBits(logits, expected),
				...[...round.logits, ...round.states].map((row, index) =>
					matchesBits(row, requireValue(rows[index], 'the immediate round row')),
				),
			]).toStrictEqual([true, true, true, true, true])
			// Each block of a pass opens 4 times, around its mixer, its sum, its lookahead, and its feed,
			// and the readout once.
			expect(defers).toBe(4 * layers + 1)
			expect(checks.calls).toStrictEqual(Array.from({ length: 2 * (layers - 1) }, () => [1]))
			expect([ring.closed, ring.tasks.length, events.calls.at(-1)?.[0]]).toStrictEqual([
				1,
				0,
				'execute',
			])
		},
	)

	it.for(STEP_CASES)(
		'calls execute before each step it runs on the calling thread over %s, routes experts only after an execute, and matches immediate execution to the bit',
		async ([, base, extra, routed]) => {
			const options = await createRoundOptions(base, 16)
			onTestFinished(() => options.executor.destroy())
			const reference = await createRoundOptions(base, 16)
			onTestFinished(() => reference.executor.destroy())
			const inner = options.executor
			const events = createRecorder<readonly [name: string]>()
			const checks = createRecorder<readonly [closed: number]>()
			const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 1, tasks: [] }
			const forward = new KernelForward({
				...pickKernelForwardOptions(options),
				...extra,
				executor: {
					shared: inner.shared,
					start: async (context) => inner.start(context),
					multiply: (command) => {
						events.handler('multiply')
						ring.tasks.push(() => inner.multiply(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					attend: (command) => {
						events.handler('attend')
						ring.tasks.push(() => inner.attend(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					gate: (command) => {
						events.handler('gate')
						ring.tasks.push(() => inner.gate(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					convolve: (command) => {
						events.handler('convolve')
						ring.tasks.push(() => inner.convolve(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					recur: (command) => {
						events.handler('recur')
						ring.tasks.push(() => inner.recur(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					normalize: (command) => {
						events.handler('normalize')
						ring.tasks.push(() => inner.normalize?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					rotate: (command) => {
						events.handler('rotate')
						ring.tasks.push(() => inner.rotate?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					unit: (command) => {
						events.handler('unit')
						ring.tasks.push(() => inner.unit?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					decay: (command) => {
						events.handler('decay')
						ring.tasks.push(() => inner.decay?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					add: (command) => {
						events.handler('add')
						ring.tasks.push(() => inner.add?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					experts: (command) => {
						events.handler('experts')
						ring.tasks.push(() => inner.experts?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					copy: (command) => {
						events.handler('copy')
						ring.tasks.push(() => inner.copy?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					defer: () => {
						events.handler('defer')
						ring.closed = 0
					},
					execute: () => {
						events.handler('execute')
						ring.closed = 1
						ring.tasks.splice(0).forEach((task) => task())
					},
					destroy: async () => inner.destroy(),
				},
			})
			const immediate = new KernelForward({ ...pickKernelForwardOptions(reference), ...extra })
			const sequence = [1, 5, 9, 3, 12]
			const logits = await forward.predict({
				sequence,
				past: 0,
				check: () => checks.handler(ring.closed),
			})
			const round = await forward.verify({
				sequence: [...sequence, 7, 8],
				past: sequence.length,
				count: 2,
				check: () => checks.handler(ring.closed),
			})
			const expected = await immediate.predict({ sequence, past: 0, check: () => undefined })
			const expectedRound = await immediate.verify({
				sequence: [...sequence, 7, 8],
				past: sequence.length,
				count: 2,
				check: () => undefined,
			})
			const rows = [...expectedRound.logits, ...expectedRound.states]
			expect([
				matchesBits(logits, expected),
				...[...round.logits, ...round.states].map((row, index) =>
					matchesBits(row, requireValue(rows[index], 'the immediate round row')),
				),
			]).toStrictEqual([true, true, true, true, true])
			const names = events.calls.map(([name]) => name)
			const experted = names.filter((name) => name === 'experts').length
			const pairs = names.map((name, index) => `${names[index - 1] ?? ''}>${name}`)
			const flushed = pairs.filter((pair) => pair === 'execute>experts').length
			expect([experted > 0, flushed, names.includes('execute')]).toStrictEqual([
				routed,
				experted,
				true,
			])
			expect(checks.calls.every(([closed]) => closed === 1)).toBe(true)
			expect([ring.closed, ring.tasks.length]).toStrictEqual([1, 0])
		},
	)

	it('closes the recording in its finally when a command throws inside a block, and rejects with the thrown reason', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const inner = options.executor
		const events = createRecorder<readonly [name: string]>()
		const reason = new Error('gate')
		const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 1, tasks: [] }
		const forward = new KernelForward({
			...pickKernelForwardOptions(options),
			executor: {
				shared: inner.shared,
				start: async (context) => inner.start(context),
				multiply: (command) => {
					events.handler('multiply')
					ring.tasks.push(() => inner.multiply(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				attend: (command) => {
					events.handler('attend')
					ring.tasks.push(() => inner.attend(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				gate: () => {
					events.handler('gate')
					throw reason
				},
				convolve: (command) => {
					events.handler('convolve')
					ring.tasks.push(() => inner.convolve(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				recur: (command) => {
					events.handler('recur')
					ring.tasks.push(() => inner.recur(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				normalize: (command) => {
					events.handler('normalize')
					ring.tasks.push(() => inner.normalize?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				rotate: (command) => {
					events.handler('rotate')
					ring.tasks.push(() => inner.rotate?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				add: (command) => {
					events.handler('add')
					ring.tasks.push(() => inner.add?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				copy: (command) => {
					events.handler('copy')
					ring.tasks.push(() => inner.copy?.(command))
					ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
				},
				defer: () => {
					events.handler('defer')
					ring.closed = 0
				},
				execute: () => {
					events.handler('execute')
					ring.closed = 1
					ring.tasks.splice(0).forEach((task) => task())
				},
				destroy: async () => inner.destroy(),
			},
		})
		await expect(
			forward.predict({ sequence: TOKENS, past: 0, check: () => undefined }),
		).rejects.toBe(reason)
		// Block 0 opens around its mixer, its sum, its lookahead, and its feed, whose gate throws.
		const names = events.calls.map(([name]) => name)
		const scopes = names.filter((name) => ['defer', 'execute', 'gate'].includes(name))
		expect([ring.closed, ring.tasks.length, scopes]).toStrictEqual([
			1,
			0,
			['defer', 'defer', 'defer', 'defer', 'gate', 'execute'],
		])
	})

	it.for(SCOPE_FAMILIES)(
		"routes each later span's delta rows through copy, opens a recording per span and after the spans, and matches an executor without defer, execute, or copy to the bit on %s",
		async ([, base, limit, stride]) => {
			const options = await createRoundOptions(base, limit)
			onTestFinished(() => options.executor.destroy())
			const reference = await createRoundOptions(base, limit)
			onTestFinished(() => reference.executor.destroy())
			const inner = options.executor
			const copies = createRecorder<readonly [command: object]>()
			const defers = createRecorder<readonly []>()
			const checks = createRecorder<readonly [closed: number]>()
			const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 1, tasks: [] }
			const forward = new KernelForward({
				...pickKernelForwardOptions(options),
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
					add: (command) => {
						ring.tasks.push(() => inner.add?.(command))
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
						ring.closed = 1
						ring.tasks.splice(0).forEach((task) => task())
					},
					destroy: async () => inner.destroy(),
				},
			})
			const immediate = new KernelForward({
				...pickKernelForwardOptions(reference),
				executor: createRecordingExecutor(reference.executor).executor,
			})
			const { architecture } = options.context
			const { groups, head, layers } = architecture
			const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
			const deltas = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
			const results: Array<Awaited<ReturnType<KernelForward['batch']>>> = []
			for (const target of [forward, immediate]) {
				results.push(
					await target.batch({
						spans: COPY_SPANS.map((entries, id): BatchSpan => ({
							entries,
							past: 0,
							positions: entries.map((_, index): RotaryPosition => [index, index, index]),
							pages: [
								{
									id,
									format: 'F32',
									block: 16,
									buffer: new ArrayBuffer(computeCachePageBytes(architecture, 16, 'F32')),
									stride: computeCacheRowBytes(groups * head, 'F32'),
								},
							],
							delta: {
								past: 0,
								windows: Array.from({ length: deltas }, () => new Float32Array(windowSize)),
								matrices: Array.from({ length: deltas }, () => new Float32Array(matrixSize)),
							},
							readout: true,
						})),
						check: () => checks.handler(ring.closed),
					}),
				)
			}
			const [got, expected] = results
			const layout = computeMemoryLayout(architecture, limit)
			const start = layout.activations + layout.projected
			expect(
				requireValue(got, 'the deferred batch').logits.map((row, index) =>
					matchesBits(row, requireValue(expected?.logits[index], 'the immediate logits')),
				),
			).toStrictEqual([true, true])
			expect(copies.calls).toStrictEqual(
				Array.from({ length: deltas }, () => [
					{ source: start + stride, target: start, width: stride, count: 3, stride, pitch: stride },
				]),
			)
			expect(defers.count).toBeGreaterThan(0)
			expect(checks.calls).toStrictEqual(Array.from({ length: 2 * (layers - 1) }, () => [1]))
			expect([ring.closed, ring.tasks.length]).toStrictEqual([1, 0])
		},
	)

	it('honors candidate bitsets in select and batch including bias/penalties and refuses short bitsets', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(pickKernelForwardOptions(options))
		onTestFinished(() => forward.destroy())
		const { vocabulary, groups, head } = options.context.architecture
		const words = Math.ceil(vocabulary / 32)
		const bitset = new Uint32Array(words)
		const allowed = [3, 19, 45]
		for (const id of allowed) bitset[id >>> 5] = (bitset[id >>> 5] ?? 0) | (1 << (id & 31))

		const raw = await forward.predict({ sequence: [263, 0, 5], past: 0, check: stageNothing })
		const expectedMasked = Float32Array.from(raw, (value, id) =>
			allowed.includes(id) ? value : Number.NEGATIVE_INFINITY,
		)
		// Include repeat < 1 and positive bias on disallowed id 263 to prove bitset stays -Infinity.
		const command = {
			sequence: [263, 0, 5],
			past: 0,
			limit: 5,
			bias: { 263: 50, 19: -0.5 },
			penalty: { repeat: 0.5, presence: 0.25, window: 8 },
			bitset,
			check: stageNothing,
		}
		const adjusted = penalizeLogits(expectedMasked, [263, 0, 5], command.penalty)
		const biased = biasLogits(adjusted, command.bias)
		const top = computeTopK(biased, 5)
		const selected = await forward.select(command)
		expect(selected.ids).toStrictEqual(top)
		expect(Array.from(selected.logits)).toStrictEqual(Array.from(top, (id) => biased[id] ?? 0))
		expect(allowed.includes(selected.ids[0] ?? -1)).toBe(true)
		expect(selected.logits[3]).toBe(Number.NEGATIVE_INFINITY)
		expect(selected.logits[4]).toBe(Number.NEGATIVE_INFINITY)

		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(computeCachePageBytes(options.context.architecture, 16, 'F32')),
			stride: computeCacheRowBytes(groups * head, 'F32'),
		}
		const batchOut = await forward.batch({
			spans: [
				{
					entries: [263, 0, 5],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: [page],
					readout: true,
					selection: 2,
					bitset,
				},
			],
			check: stageNothing,
		})
		const batchSel = requireValue(batchOut.selections?.[0], 'batch selection')
		const plainOrder = computeTopK(expectedMasked, 2)
		expect(batchSel.ids).toStrictEqual(plainOrder)
		expect(Array.from(batchSel.logits)).toStrictEqual(
			Array.from(plainOrder, (id) => expectedMasked[id] ?? 0),
		)

		await expect(
			forward.select({
				sequence: [263],
				past: 0,
				limit: 1,
				bitset: new Uint32Array(Math.max(0, words - 1)),
				check: stageNothing,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			forward.batch({
				spans: [
					{
						entries: [263],
						past: 0,
						positions: [[0, 0, 0]],
						pages: [page],
						readout: true,
						selection: 1,
						bitset: new Uint32Array(Math.max(0, words - 1)),
					},
				],
				check: stageNothing,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})
})
