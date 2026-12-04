import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import {
	Adapter,
	Backbone,
	computeLookaheadResult,
	computeMemoryLayout,
	isInferError,
	KernelForward,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildMoEBase,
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
	createRecordingExecutor,
	createRecordingExpertPager,
	createRecordingForward,
	createRoundOptions,
	HYBRID_MEMORY_DIGEST,
	matchesBits,
	matchesForwardRun,
	predictCold,
	QUANT_MOE_ARCHITECTURE,
	readForwardRun,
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
						const reference = await readForwardRun(new KernelForward(whole), CHUNKED)
						return Promise.all(
							[1, 5, 7].map(async (chunk) => {
								const options = await createRoundOptions(base, limit)
								onTestFinished(() => options.executor.destroy())
								const run = await readForwardRun(new KernelForward({ ...options, chunk }), CHUNKED)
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
			const forward = new KernelForward({ ...options, chunk: 5 })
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
				captureError(() => new KernelForward({ ...options, chunk })),
			)
			expect(refusals.map((error) => isInferError(error) && error.code)).toStrictEqual([
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
				'ARGUMENT',
			])
		})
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
				captureError(() => Reflect.construct(KernelForward, [{ ...options, pager }])),
			)
			expect(
				refusals.map((error) => isInferError(error) && error.code === 'ARGUMENT' && error.context),
			).toStrictEqual(refusals.map(() => ({ field: 'pager' })))
			expect(new KernelForward({ ...options, pager: { stage: stageNothing } })).toBeInstanceOf(
				KernelForward,
			)
		})
	})

	describe('shift()', () => {
		it("drops a run of rows after the kept ones and moves the later rows down, the first block's values bit for bit and its turned keys within 1e-5 of a cold forward over the cut sequence, which unturned keys miss", async () => {
			const sequence = [72, 101, 108, 108, 111, 33, 263, 0, 5, 200]
			const cut = [...sequence.slice(0, 2), ...sequence.slice(5)]
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			const forward = new KernelForward(options)
			await forward.predict({ sequence, past: 0, check: () => undefined })
			const before = await forward.save({ rows: sequence.length })
			await forward.shift({ keep: 2, discard: 3, rows: sequence.length })
			const after = await forward.save({ rows: cut.length })
			const fresh = await createBackboneOptions(BASE, 16)
			onTestFinished(() => fresh.executor.destroy())
			const coldForward = new KernelForward(fresh)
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
			const forward = new KernelForward(options)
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

	it("reuses one set of arrays for every round's delta state, and the later round still restores to the bits of a cold forward", async () => {
		const prompt = [72, 101, 108, 108]
		const kept = [...prompt, 9, 7]
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(options)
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
		const forward = new KernelForward(options)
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

	it('applies ffn_gate, ffn_up, and ffn_down LoRA updates, preserves base weights, is bit-equal at scale 0, and keeps verify/restore parity on adapted hybrid delta blocks', async () => {
		const llamaOptions = await createBackboneOptions(BASE, 16)
		onTestFinished(() => llamaOptions.executor.destroy())
		const llamaLayout = computeMemoryLayout(TINY_ARCHITECTURE, 16)
		const weightsBefore = new Uint8Array(llamaOptions.context.memory.buffer).slice(
			llamaLayout.weights,
			llamaOptions.weights.length,
		)
		const forward = new KernelForward(llamaOptions)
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
		const roundForward = new KernelForward({ ...hybridA, adapter: hybridAdapter })
		const coldForward = new KernelForward({ ...hybridB, adapter: hybridAdapter })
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
					const wasmForward = new KernelForward(wasmOpts)
					const wasmLogits = await wasmForward.predict({
						sequence,
						past: 0,
						check: () => undefined,
					})
					expect(computeRelativeError(refLast, wasmLogits)).toBeLessThan(tolerance)

					// Continuation from cache matches cold predict bit for bit in strict mode.
					const splitOpts = await createRoundOptions(bytes, 16)
					onTestFinished(() => splitOpts.executor.destroy())
					const splitForward = new KernelForward(splitOpts)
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
				const unpaged = new KernelForward(baseOpts)
				const paged = new KernelForward({ ...pagedOpts, pager: recording.pager })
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
					...failOpts,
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
			const verifyForward = new KernelForward(verifyOpts)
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
			const forward = new KernelForward(opts)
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
