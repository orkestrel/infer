import type {
	AdapterTarget,
	BatchPage,
	BatchResult,
	CacheFormat,
	DeltaState,
	EvictCommand,
	GenerationOptions,
	InferMetricName,
	SamplerOptions,
} from '@src/core'
import {
	captureError,
	createHostileValues,
	createRecorder,
	filterMatrixDistinct,
	parseMatrix,
	requireValue,
	resolveMatrix,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixTransitions,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import {
	Backbone,
	BATCH_BLOCK,
	BATCH_CHUNK,
	BATCH_PREFIXES,
	BATCH_SLOTS,
	BatchScheduler,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaSnapshotBytes,
	computePrefixHash,
	computeTopK,
	createAdapter,
	createBatchScheduler,
	createKernelForward,
	createSampler,
	KernelForward,
	decodeDeltaSnapshot,
	DELTA_SNAPSHOT_MAX,
	encodeDeltaSnapshot,
	INFER_METRICS,
	isBatchPage,
	isBatchStats,
	isCacheFormat,
	isDeltaSnapshot,
	isInferError,
	MemorySource,
	readCacheRow,
	readFloatBits,
	widenHalf,
	writeCacheRow,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	BATCH_SCHEDULER_MATRIX_CACHES,
	BATCH_SCHEDULER_MATRIX_EVENTS,
	BATCH_SCHEDULER_MATRIX_GUARDS,
	BATCH_SCHEDULER_MATRIX_MIXERS,
	BATCH_SCHEDULER_MATRIX_PREFIXES,
	BATCH_SCHEDULER_MATRIX_PRESSURES,
	BATCH_SCHEDULER_MATRIX_SPOKEN,
	BATCH_SCHEDULER_MATRIX_STATES,
	buildTinyAdapterGGUF,
	buildTinyBase,
	buildTinyHybridBase,
	collectBatchSchedulerMatrixCases,
	collectGeneration,
	createBackboneOptions,
	createBatchSchedulerFixture,
	createBrokenClearMask,
	createForbiddingMask,
	createForcedTestMask,
	createRecordingForward,
	createSelectionForward,
	findArgmax,
	matchesBits,
	pickKernelForwardOptions,
	runPlantedSharedDeltaControl,
	runPlantedSkippedCowControl,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const LLAMA_BASE = buildTinyBase()
const HYBRID_BASE = buildTinyHybridBase()
const BASES: ReadonlyArray<readonly [name: string, bytes: Uint8Array<ArrayBuffer>, limit: number]> =
	[
		['llama', LLAMA_BASE, 32],
		['qwen35', HYBRID_BASE, TINY_HYBRID_LIMIT],
	]
const MIXED_PROMPTS: ReadonlyArray<readonly number[]> = [
	[1, 2],
	[3, 4, 5],
	[6, 7, 8, 9],
	[10, 11, 12, 13, 14],
	[15, 16, 17, 18, 19, 20],
	[21, 22, 23, 24, 25, 26, 27],
	[28, 29, 30, 31, 32, 33, 34, 35],
	[36, 37, 38, 39, 40, 41, 42, 43, 44],
]

const MATRIX_FILES = import.meta.glob<string>('../../../fixtures/matrices/batchScheduler.md', {
	query: '?raw',
	import: 'default',
	eager: true,
})
const BATCH_SCHEDULER_MATRIX_TEXT = requireValue(
	MATRIX_FILES['../../../fixtures/matrices/batchScheduler.md'],
	'the batchScheduler matrix fixture',
)

describe('BatchScheduler', () => {
	it.for(BASES)(
		'matches isolated Backbone bit-for-bit across B = 8 concurrent mixed-length greedy generations and predicts on %s with coalesced steps',
		{ timeout: 30_000 },
		async ([, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 8,
				block: 4,
				chunk: 8,
				cache: 'F32',
				prefixes: 4,
			})
			onTestFinished(() => fx.destroy())

			const stepEvents = createRecorder<[rows: number, active: number]>()
			const tokenEvents = createRecorder<[slot: number, token: number, forced: boolean]>()
			fx.scheduler.emitter.on('step', stepEvents.handler)
			fx.scheduler.emitter.on('token', tokenEvents.handler)

			// 8 concurrent mixed-length greedy generations (forcing chunked prefill + coalesced decode).
			const batchGenerations = await Promise.all(
				MIXED_PROMPTS.map((prompt) =>
					collectGeneration(fx.scheduler.generate(prompt, { limit: 4 })),
				),
			)
			for (let index = 0; index < MIXED_PROMPTS.length; index += 1) {
				const prompt = requireValue(MIXED_PROMPTS[index], 'prompt')
				const expected = await collectGeneration(fx.reference.generate(prompt, { limit: 4 }))
				expect(batchGenerations[index], `generation ${index}`).toStrictEqual(expected)
			}

			// Prove continuous batching actually coalesced multiple spans into one forward.batch call.
			expect(fx.calls.calls.some(([call]) => call.spans > 1 && call.rows > 1)).toBe(true)
			expect(stepEvents.count).toBeGreaterThan(0)
			expect(tokenEvents.count).toBeGreaterThan(0)
			expect(fx.scheduler.stats().active).toBe(0)
			expect(fx.scheduler.stats().queued).toBe(0)

			// 8 concurrent mixed-length predicts bit-identical to isolated Backbone.
			const batchPredicts = await Promise.all(
				MIXED_PROMPTS.map((prompt) => fx.scheduler.predict(prompt)),
			)
			for (let index = 0; index < MIXED_PROMPTS.length; index += 1) {
				const prompt = requireValue(MIXED_PROMPTS[index], 'prompt')
				const expected = await fx.reference.predict(prompt)
				const got = requireValue(batchPredicts[index], 'batch logits')
				expect(matchesBits(got, expected), `predict ${index}`).toBe(true)
			}
			expect(fx.scheduler.stats().active).toBe(0)
		},
	)

	it('reports the gap metric on decode-only steps and the stall metric on steps that mix prefill and decode, with the same tokens as without a listener', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, {
			limit: 32,
			slots: 8,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 4,
		})
		onTestFinished(() => fx.destroy())
		const plain = await createBatchSchedulerFixture(LLAMA_BASE, {
			limit: 32,
			slots: 8,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 4,
		})
		onTestFinished(() => plain.destroy())
		const heard = createRecorder<[name: InferMetricName, value: number]>()
		fx.scheduler.emitter.on('metric', heard.handler)
		const generations = await Promise.all(
			MIXED_PROMPTS.map((prompt) => collectGeneration(fx.scheduler.generate(prompt, { limit: 4 }))),
		)
		const expected = await Promise.all(
			MIXED_PROMPTS.map((prompt) =>
				collectGeneration(plain.scheduler.generate(prompt, { limit: 4 })),
			),
		)
		expect(generations).toStrictEqual(expected)
		const names = new Set(heard.calls.map(([name]) => name))
		expect(Array.from(names).toSorted()).toStrictEqual(['gap', 'stall'])
		for (const [, value] of heard.calls) {
			expect(Number.isFinite(value)).toBe(true)
			expect(value).toBeGreaterThanOrEqual(0)
		}
		// The backbone reports every other member; see the Backbone suite.
		const backboneNames: readonly InferMetricName[] = [
			'first',
			'prefill',
			'decode',
			'draft',
			'restore',
		]
		expect(new Set([...backboneNames, ...names])).toStrictEqual(new Set(INFER_METRICS))
	})

	it('reports gap alone for a lone decoding request, then stall once a second request prefills beside it', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, {
			limit: 32,
			slots: 8,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 4,
		})
		onTestFinished(() => fx.destroy())
		const heard = createRecorder<[name: InferMetricName, value: number]>()
		fx.scheduler.emitter.on('metric', heard.handler)
		const lead = requireValue(MIXED_PROMPTS[0], 'lead prompt')
		await collectGeneration(fx.scheduler.generate(lead, { limit: 4 }))
		const alone = heard.calls.map(([name]) => name)
		expect(alone.length).toBeGreaterThan(0)
		expect(alone.every((name) => name === 'gap')).toBe(true)
		const opening = fx.scheduler.generate(lead, { limit: 12 })
		await opening.next()
		const before = heard.calls.length
		const follower = collectGeneration(
			fx.scheduler.generate(requireValue(MIXED_PROMPTS[1], 'follower prompt'), { limit: 4 }),
		)
		await Promise.all([collectGeneration(opening), follower])
		const beside = heard.calls.slice(before).map(([name]) => name)
		expect(beside).toContain('stall')
		expect(beside.every((name) => name === 'gap' || name === 'stall')).toBe(true)
	})

	it('reduces attention KV bytes under F16 and Q8_0 and preserves >= 98% top-1 token agreement against isolated F32', async () => {
		// Verify exact page-byte accounting for real model span=64 and tiny architectures.
		expect(computeCacheRowBytes(64, 'F32')).toBe(256)
		expect(computeCacheRowBytes(64, 'F16')).toBe(128)
		expect(computeCacheRowBytes(64, 'Q8_0')).toBe(68)
		const probeOpt = await createBackboneOptions(LLAMA_BASE, 16)
		onTestFinished(() => probeOpt.executor.destroy())
		const llamaArch = probeOpt.context.architecture
		expect(computeCachePageBytes(llamaArch, 16, 'F16')).toBe(
			computeCachePageBytes(llamaArch, 16, 'F32') / 2,
		)
		expect(computeCachePageBytes(llamaArch, 16, 'Q8_0')).toBeLessThan(
			computeCachePageBytes(llamaArch, 16, 'F32') * 0.35,
		)

		// Verify live paged KV byte reduction on llama (pure attention, zero delta pool).
		const bytesByFormat: Record<CacheFormat, number> = { F32: 0, F16: 0, Q8_0: 0 }
		for (const cache of ['F32', 'F16', 'Q8_0'] as const) {
			const fx = await createBatchSchedulerFixture(LLAMA_BASE, {
				limit: 32,
				slots: 2,
				block: 16,
				chunk: 16,
				cache,
				prefixes: 2,
			})
			onTestFinished(() => fx.destroy())
			await fx.scheduler.predict(Array.from({ length: 16 }, (_, index) => (index % 200) + 1))
			bytesByFormat[cache] = fx.scheduler.stats().bytes
		}
		expect(bytesByFormat.F32).toBeGreaterThan(0)
		expect(bytesByFormat.F16).toBe(bytesByFormat.F32 / 2)
		expect(bytesByFormat.Q8_0).toBeLessThan(bytesByFormat.F32 * 0.35)

		// Verify >= 98% top-1 token agreement under Q8_0 and F16 across llama and qwen35.
		for (const [name, base, limit] of BASES) {
			const fxF16 = await createBatchSchedulerFixture(base, {
				limit,
				slots: 4,
				block: 4,
				chunk: 8,
				cache: 'F16',
				prefixes: 4,
			})
			const fxQ8 = await createBatchSchedulerFixture(base, {
				limit,
				slots: 4,
				block: 4,
				chunk: 8,
				cache: 'Q8_0',
				prefixes: 4,
			})
			onTestFinished(async () => {
				await fxF16.destroy()
				await fxQ8.destroy()
			})
			const prompts = Array.from({ length: 12 }, (_, index) => [
				((index * 7) % 240) + 1,
				((index * 11 + 3) % 240) + 1,
				((index * 13 + 5) % 240) + 1,
				((index * 17 + 7) % 240) + 1,
				((index * 19 + 9) % 240) + 1,
			])
			const refLogits = await Promise.all(
				prompts.map(async (prompt) => {
					const logits = await fxQ8.reference.predict(prompt)
					return findArgmax(logits)
				}),
			)
			const f16Tokens = (
				await Promise.all(prompts.map((prompt) => fxF16.scheduler.predict(prompt)))
			).map((logits) => findArgmax(logits))
			const q8Tokens = (
				await Promise.all(prompts.map((prompt) => fxQ8.scheduler.predict(prompt)))
			).map((logits) => findArgmax(logits))

			const f16Matches = refLogits.filter((token, index) => token === f16Tokens[index]).length
			const q8Matches = refLogits.filter((token, index) => token === q8Tokens[index]).length
			expect(f16Matches / refLogits.length, `${name} F16 top-1`).toBeGreaterThanOrEqual(0.98)
			expect(q8Matches / refLogits.length, `${name} Q8_0 top-1`).toBeGreaterThanOrEqual(0.98)
		}
	})

	it.for(BASES)(
		'shares full prefix pages (exactPageHit), isolates partial tail appends using COW (partialPageCow), and evicts LRU entries on %s',
		async ([name, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 4,
				block: 4,
				chunk: 16,
				cache: 'F32',
				prefixes: 4,
			})
			onTestFinished(() => fx.destroy())

			// 1. exactPageHit: 8-token prefix populates two full 4-token pages; suffix shares them.
			const sharedFull = [1, 2, 3, 4, 5, 6, 7, 8]
			await fx.scheduler.predict(sharedFull)
			expect(fx.scheduler.stats().misses).toBe(1)
			expect(fx.scheduler.stats().prefixes).toBeGreaterThan(0)

			const callsBeforeHit = fx.calls.count
			const extended = [...sharedFull, 9, 10]
			const hitLogits = await fx.scheduler.predict(extended)
			const hitCall = requireValue(fx.calls.calls[callsBeforeHit]?.[0], 'hit call')
			expect(hitCall.pasts[0], `${name} exactPageHit past`).toBe(8)
			expect(hitCall.rows, `${name} exactPageHit rows`).toBe(2)
			expect(fx.scheduler.stats().hits).toBe(1)
			expect(matchesBits(hitLogits, await fx.reference.predict(extended))).toBe(true)

			// 2. partialPageCow: 6-token prompt caches partial tail page (2 tokens); sibling appends COW-clone it.
			const sharedPartial = [50, 51, 52, 53, 54, 55]
			await fx.scheduler.predict(sharedPartial)
			const branchB = [...sharedPartial, 60, 61]
			const branchC = [...sharedPartial, 70, 71]
			const callsBeforeB = fx.calls.count
			const logitsB = await fx.scheduler.predict(branchB)
			const callB = requireValue(fx.calls.calls[callsBeforeB]?.[0], 'branch B call')
			const callsBeforeC = fx.calls.count
			const logitsC = await fx.scheduler.predict(branchC)
			const callC = requireValue(fx.calls.calls[callsBeforeC]?.[0], 'branch C call')

			expect(callB.pasts[0], `${name} partialPageCow B past`).toBe(6)
			expect(callC.pasts[0], `${name} partialPageCow C past`).toBe(6)
			// Full page 0 is shared by id; tail page 1 was COW-cloned into distinct physical page ids.
			expect(callB.pageIds[0]?.[0]).toBe(callC.pageIds[0]?.[0])
			expect(callB.pageIds[0]?.[1]).not.toBe(callC.pageIds[0]?.[1])
			expect(matchesBits(logitsB, await fx.reference.predict(branchB))).toBe(true)
			expect(matchesBits(logitsC, await fx.reference.predict(branchC))).toBe(true)

			// 3. LRU eviction when distinct cached prefixes exceed `prefixes: 2`.
			const evictFx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 2,
				block: 4,
				chunk: 8,
				cache: 'F32',
				prefixes: 2,
			})
			onTestFinished(() => evictFx.destroy())
			const evicts = createRecorder<[count: number]>()
			evictFx.scheduler.emitter.on('evict', evicts.handler)
			await evictFx.scheduler.predict([101, 102, 103, 104])
			await evictFx.scheduler.predict([111, 112, 113, 114])
			await evictFx.scheduler.predict([121, 122, 123, 124])
			await evictFx.scheduler.predict([131, 132, 133, 134])
			expect(evicts.count).toBeGreaterThan(0)
			expect(evictFx.scheduler.stats().prefixes).toBeLessThanOrEqual(2)
		},
	)

	it.for(BASES)(
		'aborts one slot out of 8 mid-batch without corrupting the 7 sibling slots on %s',
		async ([, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 8,
				block: 4,
				chunk: 8,
				cache: 'F32',
				prefixes: 4,
			})
			onTestFinished(() => fx.destroy())

			const victimController = new AbortController()
			const abortIndex = 3
			const victimPrompt = requireValue(MIXED_PROMPTS[abortIndex], 'victim prompt')
			const siblingPrompts = MIXED_PROMPTS.filter((_, index) => index !== abortIndex)
			const victimTask = Promise.resolve().then(async () => {
				const gen = fx.scheduler.generate(victimPrompt, { limit: 4 }, victimController.signal)
				await gen.next()
				victimController.abort(new Error('cancel slot 3'))
				return gen.next().catch((error: unknown) => error)
			})
			const siblingTasks = siblingPrompts.map((prompt) =>
				collectGeneration(fx.scheduler.generate(prompt, { limit: 4 })),
			)
			const [victimError, siblingResults] = await Promise.all([
				victimTask,
				Promise.all(siblingTasks),
			])
			expect(victimError).toMatchObject({ code: 'ABORT' })
			for (let index = 0; index < siblingPrompts.length; index += 1) {
				const prompt = requireValue(siblingPrompts[index], 'sibling prompt')
				const expected = await collectGeneration(fx.reference.generate(prompt, { limit: 4 }))
				expect(siblingResults[index], `sibling ${index}`).toStrictEqual(expected)
			}
			expect(fx.scheduler.stats().active).toBe(0)
		},
	)

	it.for(BASES)(
		'drains active epoch on adapt(), clears prefix cache on digest or scale change, and preserves it on identical binding on %s',
		async ([, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache: 'F32',
				prefixes: 4,
			})
			onTestFinished(() => fx.destroy())

			const target: AdapterTarget =
				fx.options.context.architecture.family === 'qwen35' ? 'attn_qkv' : 'attn_q'
			const adapterA = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(fx.options.context.architecture, [[0, target]], {
						base: fx.options.digest,
						seed: 29,
					}),
				),
			)
			const adaptedRef = new Backbone({
				...(await createBackboneOptions(base, limit)),
				adapter: adapterA,
			})
			onTestFinished(() => adaptedRef.destroy())

			const adaptEvents = createRecorder<[epoch: number, digest: string | undefined]>()
			fx.scheduler.emitter.on('adapt', adaptEvents.handler)

			// Populate prefix cache in epoch 0.
			const prompt = [1, 2, 3, 4, 5, 6]
			const baseLogits = await fx.scheduler.predict(prompt)
			expect(matchesBits(baseLogits, await fx.reference.predict(prompt))).toBe(true)
			expect(fx.scheduler.stats().prefixes).toBeGreaterThan(0)

			// Start an epoch-0 generation and call adapt(adapterA) while it is active.
			const gen = fx.scheduler.generate([7, 8, 9, 10], { limit: 3 })
			const first = await gen.next()
			expect(first.done).toBe(false)
			const adaptPromise = fx.scheduler.adapt(adapterA)
			const [rest] = await collectGeneration(gen)
			await adaptPromise
			expect([first.value, ...rest]).toStrictEqual(
				(await collectGeneration(fx.reference.generate([7, 8, 9, 10], { limit: 3 })))[0],
			)
			expect(fx.scheduler.adapter).toBe(adapterA)
			expect(fx.scheduler.stats().epoch).toBe(1)
			expect(fx.scheduler.stats().prefixes).toBe(0)
			expect(adaptEvents.calls).toStrictEqual([[1, adapterA.digest]])

			// Epoch-1 predictions match the adapted isolated Backbone bit-for-bit.
			const adaptedLogits = await fx.scheduler.predict(prompt)
			expect(matchesBits(adaptedLogits, await adaptedRef.predict(prompt))).toBe(true)
			expect(matchesBits(adaptedLogits, baseLogits)).toBe(false)
			const prefixesBeforeSame = fx.scheduler.stats().prefixes
			expect(prefixesBeforeSame).toBeGreaterThan(0)

			// Re-adapting with the exact same (digest, scale) keeps epoch & prefix cache intact.
			await fx.scheduler.adapt(adapterA)
			expect(fx.scheduler.stats().epoch).toBe(1)
			expect(fx.scheduler.stats().prefixes).toBe(prefixesBeforeSame)

			// Rescaling changes effective scale -> increments epoch and clears prefix cache.
			await fx.scheduler.adapt(adapterA, { scale: 0.5 })
			expect(fx.scheduler.stats().epoch).toBe(2)
			expect(fx.scheduler.stats().prefixes).toBe(0)

			// Clearing back to undefined restores unadapted base bits.
			await fx.scheduler.adapt(undefined)
			expect(fx.scheduler.adapter).toBeUndefined()
			expect(fx.scheduler.stats().epoch).toBe(3)
			expect(matchesBits(await fx.scheduler.predict(prompt), baseLogits)).toBe(true)
		},
	)

	it.for(BASES)(
		'matches isolated Backbone bit-for-bit on score() and prefixes() for %s',
		async ([, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 2,
				block: 4,
				chunk: 8,
			})
			onTestFinished(() => fx.destroy())

			const seq = [1, 2, 3, 4, 5, 6]
			const batchScore = await fx.scheduler.score(seq, { prompt: 2 })
			const refScore = await requireValue(fx.reference.score, 'reference score').call(
				fx.reference,
				seq,
				{ prompt: 2 },
			)
			expect(batchScore.count).toBe(refScore.count)
			expect(batchScore.loss).toBe(refScore.loss)
			expect(matchesBits(batchScore.logprobs, refScore.logprobs)).toBe(true)

			const tokens = Uint32Array.of(1, 2, 3, 4)
			const batchPrefixes = await fx.scheduler.prefixes(tokens, { depth: 1 })
			const refPrefixes = await requireValue(fx.reference.prefixes, 'reference prefixes').call(
				fx.reference,
				tokens,
				{ depth: 1 },
			)
			expect(matchesBits(batchPrefixes, refPrefixes)).toBe(true)
		},
	)

	it('validates options, guards, helpers, and destroys cleanly with idempotent teardown', async () => {
		expect([BATCH_SLOTS, BATCH_BLOCK, BATCH_CHUNK, BATCH_PREFIXES]).toStrictEqual([8, 16, 32, 4])

		const options = await createBackboneOptions(LLAMA_BASE, 16)
		const kernel = createKernelForward({
			context: options.context,
			weights: options.weights,
			executor: options.executor,
		})
		onTestFinished(() => kernel.destroy())
		const validBase = {
			forward: kernel,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
		}
		expect(captureError(() => new BatchScheduler({ ...validBase, slots: 0 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new BatchScheduler({ ...validBase, block: 0 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new BatchScheduler({ ...validBase, chunk: -1 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		for (const prefixes of [-1, 1.5, Number.NaN]) {
			expect(captureError(() => new BatchScheduler({ ...validBase, prefixes }))).toMatchObject({
				code: 'ARGUMENT',
				context: { prefixes },
			})
		}
		expect(captureError(() => new BatchScheduler({ ...validBase, digest: 'bad' }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => createBatchScheduler({ ...validBase, limit: 0 }))).toMatchObject({
			code: 'ARGUMENT',
		})

		// Guards & KV row round-trip helpers.
		expect(isCacheFormat('F32')).toBe(true)
		expect(isCacheFormat('F16')).toBe(true)
		expect(isCacheFormat('Q8_0')).toBe(true)
		expect(isCacheFormat('Q4_K')).toBe(false)
		const validPage: BatchPage = {
			id: 1,
			format: 'Q8_0',
			block: 16,
			buffer: new ArrayBuffer(2 * 16 * 10),
			stride: 10,
		}
		expect(isBatchPage(validPage)).toBe(true)
		expect(isBatchPage({ ...validPage, block: 0 })).toBe(false)
		const sampleRow = Float32Array.from({ length: 32 }, (_, index) => (index - 16) * 0.125)
		for (const format of ['F32', 'F16', 'Q8_0'] as const) {
			const stride = computeCacheRowBytes(32, format)
			const page: BatchPage = {
				id: 0,
				format,
				block: 1,
				buffer: new ArrayBuffer(2 * stride),
				stride,
			}
			const out = new Float32Array(32)
			writeCacheRow(page, 0, false, 0, sampleRow, 0, 32)
			readCacheRow(page, 0, false, 0, out, 0, 32)
			const maxDiff = Math.max(
				...Array.from(sampleRow, (value, index) => Math.abs(value - (out[index] ?? 0))),
			)
			expect(maxDiff, `row roundtrip ${format}`).toBeLessThan(format === 'Q8_0' ? 0.03 : 0.002)
		}
		expect(computePrefixHash('a', '', [1, 2, 3])).toBe(computePrefixHash('a', '', [1, 2, 3]))
		expect(computePrefixHash('a', '', [1, 2, 3])).not.toBe(computePrefixHash('b', '', [1, 2, 3]))

		// Destroy frees all resources and rejects pending and subsequent operations.
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, {
			limit: 24,
			slots: 2,
			block: 4,
			chunk: 4,
		})
		onTestFinished(() => fx.reference.destroy())
		await fx.scheduler.predict([1, 2, 3, 4])
		const liveStats = fx.scheduler.stats()
		expect(isBatchStats(liveStats)).toBe(true)
		expect(liveStats.pages).toBeGreaterThan(0)
		for (const [index, hostile] of createHostileValues().entries()) {
			expect(isCacheFormat(hostile), `hostile cache ${index}`).toBe(false)
			expect(isBatchPage(hostile), `hostile page ${index}`).toBe(false)
			expect(isBatchStats(hostile), `hostile stats ${index}`).toBe(false)
		}
		await fx.scheduler.destroy()
		await fx.scheduler.destroy()
		const afterDestroy = fx.scheduler.stats()
		expect([
			afterDestroy.active,
			afterDestroy.queued,
			afterDestroy.pages,
			afterDestroy.prefixes,
			afterDestroy.bytes,
		]).toStrictEqual([0, 0, 0, 0, 0])
		await expect(fx.scheduler.step()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(fx.scheduler.predict([1, 2])).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(fx.scheduler.adapt()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(fx.scheduler.score([1, 2])).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(fx.scheduler.prefixes(Uint32Array.of(1, 2))).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('fails planted negative controls when DeltaState is shared mutably or partial-page COW is skipped', async () => {
		expect(await runPlantedSharedDeltaControl()).toBe(false)
		expect(await runPlantedSkippedCowControl()).toBe(false)
	})

	it('encodes resting F16 DeltaSnapshot buffers at half bytes with widenHalf parity and F32 fallback on overflow', () => {
		expect(DELTA_SNAPSHOT_MAX).toBe(65_504)
		const stateWindow = Float32Array.of(-0, 0, 1.25, -3.5, 2 ** -15, DELTA_SNAPSHOT_MAX)
		const stateMatrix = Float32Array.of(0.125, -0.375, 2 ** -24, 15.75)
		const state: DeltaState = {
			past: 6,
			windows: [stateWindow],
			matrices: [stateMatrix],
		}
		const encoded = encodeDeltaSnapshot(state)
		expect(encoded.format).toBe('F16')
		expect(isDeltaSnapshot(encoded)).toBe(true)
		expect(computeDeltaSnapshotBytes(encoded)).toBe(
			(stateWindow.length + stateMatrix.length) * Uint16Array.BYTES_PER_ELEMENT,
		)
		const restoredWindow = new Float32Array(stateWindow.length)
		const restoredMatrix = new Float32Array(stateMatrix.length)
		const restored: DeltaState = {
			past: 0,
			windows: [restoredWindow],
			matrices: [restoredMatrix],
		}
		decodeDeltaSnapshot(encoded, restored)
		for (const [listIdx, dst] of restored.windows.entries()) {
			const encodedBits = encoded.format === 'F16' ? encoded.windows[listIdx] : undefined
			expect(encodedBits).toBeDefined()
			for (let idx = 0; idx < dst.length; idx += 1) {
				expect(readFloatBits(dst[idx] ?? 0)).toBe(readFloatBits(widenHalf(encodedBits?.[idx] ?? 0)))
			}
		}
		const combinedSource = [...stateWindow, ...stateMatrix]
		const combinedRestored = [...restoredWindow, ...restoredMatrix]
		const baseNorm = Math.sqrt(combinedSource.reduce((sum, v) => sum + v * v, 0))
		const errNorm = Math.sqrt(
			combinedSource.reduce((sum, v, idx) => sum + (v - (combinedRestored[idx] ?? 0)) ** 2, 0),
		)
		expect(errNorm / baseNorm).toBeLessThanOrEqual(5e-4)

		for (const extreme of [65_505, -70_000, Number.POSITIVE_INFINITY, Number.NaN]) {
			const overflowState: DeltaState = {
				past: 2,
				windows: [Float32Array.of(0.5, extreme)],
				matrices: [Float32Array.of(1.5)],
			}
			const fallback = encodeDeltaSnapshot(overflowState)
			expect(fallback.format).toBe('F32')
			expect(isDeltaSnapshot(fallback)).toBe(true)
			const fallbackOut: DeltaState = {
				past: 0,
				windows: [new Float32Array(2)],
				matrices: [new Float32Array(1)],
			}
			decodeDeltaSnapshot(fallback, fallbackOut)
			expect(readFloatBits(fallbackOut.windows[0]?.[1] ?? 0)).toBe(readFloatBits(extreme))
		}

		expect(
			captureError(() =>
				decodeDeltaSnapshot(encoded, {
					past: 0,
					windows: [new Float32Array(2)],
					matrices: [new Float32Array(4)],
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('narrows resting hybrid delta prefix snapshots under F16 and Q8_0 cache modes with exact prefix-hit parity and planted drift control', async () => {
		const fxF32 = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 2,
			block: 4,
			chunk: 16,
			cache: 'F32',
			prefixes: 4,
		})
		const fxF16 = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 2,
			block: 4,
			chunk: 16,
			cache: 'F16',
			prefixes: 4,
		})
		onTestFinished(async () => {
			await fxF32.destroy()
			await fxF16.destroy()
		})
		const prefix = [1, 2, 3, 4, 5, 6]
		await fxF32.scheduler.predict(prefix)
		await fxF16.scheduler.predict(prefix)
		const statsF32 = fxF32.scheduler.stats()
		const statsF16 = fxF16.scheduler.stats()
		expect(statsF16.bytes).toBeLessThan(statsF32.bytes)
		expect(statsF16.prefixes).toBe(statsF32.prefixes)

		const follow = [...prefix, 7, 8]
		const tokensF32 = await collectGeneration(fxF32.scheduler.generate(follow, { limit: 4 }))
		const tokensF16 = await collectGeneration(fxF16.scheduler.generate(follow, { limit: 4 }))
		expect(fxF16.scheduler.stats().hits).toBe(1)
		expect(tokensF16).toStrictEqual(tokensF32)

		// Negative control: every-step F16 narrowing drifts past resting single-narrow error.
		const target = Float32Array.from({ length: 16 }, (_, idx) => (idx - 8) * 0.17 + 0.03)
		const onceWindow = Float32Array.from(target)
		const once: DeltaState = {
			past: 1,
			windows: [onceWindow],
			matrices: [Float32Array.from(target)],
		}
		const decodedOnceWindow = new Float32Array(16)
		const decodedOnce: DeltaState = {
			past: 0,
			windows: [decodedOnceWindow],
			matrices: [new Float32Array(16)],
		}
		decodeDeltaSnapshot(encodeDeltaSnapshot(once), decodedOnce)
		const repeatedWindow = Float32Array.from(target)
		const repeated: DeltaState = {
			past: 0,
			windows: [repeatedWindow],
			matrices: [Float32Array.from(target)],
		}
		for (let step = 0; step < 16; step += 1) {
			for (const arr of repeated.windows) {
				for (let idx = 0; idx < arr.length; idx += 1) {
					arr[idx] = Math.fround((arr[idx] ?? 0) * 0.997 + 0.0011)
				}
			}
			decodeDeltaSnapshot(encodeDeltaSnapshot(repeated), repeated)
			for (let idx = 0; idx < onceWindow.length; idx += 1) {
				onceWindow[idx] = Math.fround((onceWindow[idx] ?? 0) * 0.997 + 0.0011)
				decodedOnceWindow[idx] = Math.fround((decodedOnceWindow[idx] ?? 0) * 0.997 + 0.0011)
			}
		}
		const onceErr = Math.max(
			...Array.from(onceWindow, (v, idx) => Math.abs(v - (decodedOnceWindow[idx] ?? 0))),
		)
		const repeatErr = Math.max(
			...Array.from(onceWindow, (v, idx) => Math.abs(v - (repeatedWindow[idx] ?? 0))),
		)
		expect(repeatErr).toBeGreaterThan(onceErr)
	})

	it.for(BASES)(
		'terminates at exact promptRows plus generated context and limit boundaries across chunked prefill and steady decode on %s',
		{ timeout: 30_000 },
		async ([, base, limit]) => {
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache: 'F32',
				prefixes: 4,
			})
			onTestFinished(() => fx.destroy())
			const cases: ReadonlyArray<{
				readonly prompt: readonly number[]
				readonly options: GenerationOptions
			}> = [
				{ prompt: Array.from({ length: limit - 1 }, (_, index) => 1 + (index % 40)), options: {} },
				{ prompt: Array.from({ length: limit - 6 }, (_, index) => 2 + (index % 40)), options: {} },
				{ prompt: [1, 2, 3], options: {} },
				{ prompt: [4, 5, 6, 7, 8], options: { limit: 3 } },
				{ prompt: [9, 10], options: { limit: 1 } },
			]
			const batched = await Promise.all(
				cases.map((entry) => collectGeneration(fx.scheduler.generate(entry.prompt, entry.options))),
			)
			for (let index = 0; index < cases.length; index += 1) {
				const entry = requireValue(cases[index], 'case')
				const expected = await collectGeneration(fx.reference.generate(entry.prompt, entry.options))
				const [tokens] = requireValue(batched[index], 'batched generation')
				expect(batched[index], `case ${index}`).toStrictEqual(expected)
				expect(entry.prompt.length + tokens.length, `rows ${index}`).toBeLessThanOrEqual(limit)
			}
			expect(fx.scheduler.stats().active).toBe(0)
		},
	)

	it('deduplicates concurrent identical hybrid prompts and recycles evicted snapshot buffers without aliasing corruption', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 2,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 2,
		})
		const solo = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 1,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 2,
		})
		onTestFinished(async () => {
			await fx.destroy()
			await solo.destroy()
		})
		const shared = [1, 2, 3, 4, 5, 6, 7, 8, 9]
		const pair = await Promise.all([fx.scheduler.predict(shared), fx.scheduler.predict(shared)])
		await solo.scheduler.predict(shared)
		const sharedExpected = await fx.reference.predict(shared)
		expect(matchesBits(requireValue(pair[0], 'first logits'), sharedExpected)).toBe(true)
		expect(matchesBits(requireValue(pair[1], 'second logits'), sharedExpected)).toBe(true)
		expect(fx.scheduler.stats().prefixes).toBe(solo.scheduler.stats().prefixes)

		const evictions = createRecorder<[count: number]>()
		fx.scheduler.emitter.on('evict', evictions.handler)
		const wave = Array.from({ length: 6 }, (_round, round) =>
			Array.from({ length: 9 }, (_token, index) => 1 + ((round * 7 + index * 3) % 40)),
		)
		const hitsBefore = fx.scheduler.stats().hits
		for (const prompt of wave) {
			const got = await fx.scheduler.predict(prompt)
			expect(matchesBits(got, await fx.reference.predict(prompt))).toBe(true)
		}
		expect(evictions.count).toBeGreaterThan(0)
		expect(fx.scheduler.stats().hits).toBe(hitsBefore)
		for (const prompt of wave.toReversed()) {
			const got = await fx.scheduler.predict(prompt)
			expect(matchesBits(got, await fx.reference.predict(prompt))).toBe(true)
		}
		expect(fx.scheduler.stats().hits).toBeGreaterThan(hitsBefore)
		expect(fx.scheduler.stats().active).toBe(0)
	})

	it('reuses a dirty hybrid delta slot across cold-miss rounds with prefix caching disabled', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 1,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 0,
		})
		onTestFinished(() => fx.destroy())
		const prompts = [
			[1, 2, 3, 4, 5, 6],
			[7, 8, 9, 10, 11],
			[12, 13, 14, 15, 16, 17, 18],
			[1, 2, 3, 4, 5, 6],
		]
		const opening = requireValue(prompts[0], 'opening prompt')
		const first = await collectGeneration(fx.scheduler.generate(opening, { limit: 3 }))
		for (const prompt of prompts) {
			const got = await collectGeneration(fx.scheduler.generate(prompt, { limit: 3 }))
			const expected = await collectGeneration(fx.reference.generate(prompt, { limit: 3 }))
			expect(got).toStrictEqual(expected)
		}
		const last = await collectGeneration(fx.scheduler.generate(opening, { limit: 3 }))
		expect(last).toStrictEqual(first)
		const stats = fx.scheduler.stats()
		expect(stats.hits).toBe(0)
		expect(stats.prefixes).toBe(0)
		expect(stats.active).toBe(0)
	})

	it('counts pooled F32 snapshot slabs in stats bytes until adapt and destroy clear them', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 2,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 2,
		})
		onTestFinished(() => fx.destroy())
		const baseStats = fx.scheduler.stats()
		const baseBytes = baseStats.bytes
		const slotBytes = baseBytes / 2
		const pageBytes = computeCachePageBytes(fx.options.context.architecture, 4, 'F32')
		expect(baseStats.pages).toBe(0)
		expect(baseStats.prefixes).toBe(0)

		await fx.scheduler.predict([1, 2, 3, 4])
		await fx.scheduler.predict([5, 6, 7, 8])
		expect(fx.scheduler.stats().bytes).toBe(baseBytes + 2 * pageBytes + 2 * slotBytes)

		await fx.scheduler.predict([9, 10, 11, 12])
		expect(fx.scheduler.stats().bytes).toBe(baseBytes + 2 * pageBytes + 3 * slotBytes)

		await fx.scheduler.predict([13, 14, 15, 16])
		expect(fx.scheduler.stats().bytes).toBe(baseBytes + 2 * pageBytes + 3 * slotBytes)

		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(fx.options.context.architecture, [[0, 'attn_qkv']], {
					base: fx.options.digest,
					seed: 29,
				}),
			),
		)
		await fx.scheduler.adapt(adapter)
		const adapted = fx.scheduler.stats()
		expect(adapted.prefixes).toBe(0)
		expect(adapted.pages).toBe(0)
		expect(adapted.bytes).toBe(baseBytes)

		await fx.scheduler.predict([1, 2, 3, 4])
		await fx.scheduler.predict([5, 6, 7, 8])
		await fx.scheduler.predict([9, 10, 11, 12])
		const refilled = fx.scheduler.stats()
		expect(refilled.bytes).toBeGreaterThan(baseBytes + refilled.pages * pageBytes + 2 * slotBytes)

		await fx.scheduler.destroy()
		const destroyed = fx.scheduler.stats()
		expect(destroyed.bytes).toBe(0)
		expect(destroyed.pages).toBe(0)
		expect(destroyed.prefixes).toBe(0)
	})

	it('preserves the prefix hash watermark across multi-chunk hybrid prefill with interleaved eviction', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, {
			limit: TINY_HYBRID_LIMIT,
			slots: 2,
			block: 4,
			chunk: 4,
			cache: 'F32',
			prefixes: 3,
		})
		onTestFinished(() => fx.destroy())
		const lead = Array.from({ length: 14 }, (_, index) => 1 + index)
		const others = [
			Array.from({ length: 14 }, (_, index) => 20 + index),
			Array.from({ length: 14 }, (_, index) => 30 + (index % 10)),
		]
		const expected = await fx.reference.predict(lead)
		const cold = await fx.scheduler.predict(lead)
		expect(matchesBits(cold, expected)).toBe(true)
		const before = fx.calls.calls.length
		const hitsBefore = fx.scheduler.stats().hits
		const warm = await fx.scheduler.predict(lead)
		const resumed = requireValue(fx.calls.calls[before], 'resumed call')[0]
		expect(resumed.pasts[0]).toBe(12)
		expect(resumed.rows).toBe(2)
		expect(fx.scheduler.stats().hits).toBe(hitsBefore + 1)
		expect(matchesBits(warm, expected)).toBe(true)
		for (const prompt of others) {
			const got = await fx.scheduler.predict(prompt)
			expect(matchesBits(got, await fx.reference.predict(prompt))).toBe(true)
		}
		const rival = requireValue(others[0], 'rival prompt')
		const after = await Promise.all([fx.scheduler.predict(lead), fx.scheduler.predict(rival)])
		expect(matchesBits(requireValue(after[0], 'lead logits'), expected)).toBe(true)
		expect(
			matchesBits(requireValue(after[1], 'rival logits'), await fx.reference.predict(rival)),
		).toBe(true)
		expect(fx.scheduler.stats().active).toBe(0)
	})
})

describe('BatchScheduler matrix', () => {
	it(
		'passes parseMatrix, scanMatrix, scanMatrixTransitions, scanMatrixUnlisted, scanMatrixSpoken, scanMatrixCases, scanMatrixIdle, and scanMatrixSilent with zero findings',
		{ timeout: 15_000 },
		async () => {
			const matrix = parseMatrix('batchScheduler', BATCH_SCHEDULER_MATRIX_TEXT)
			expect(matrix.findings).toStrictEqual([])
			expect(scanMatrix(matrix)).toStrictEqual([])
			expect(
				scanMatrixTransitions(matrix, {
					states: BATCH_SCHEDULER_MATRIX_STATES,
					events: BATCH_SCHEDULER_MATRIX_EVENTS,
					initial: ['idle'],
					terminal: ['destroyed'],
					guards: BATCH_SCHEDULER_MATRIX_GUARDS,
					time: 'today',
				}),
			).toStrictEqual([])
			expect(scanMatrixUnlisted(matrix, 'from', BATCH_SCHEDULER_MATRIX_STATES)).toStrictEqual([])
			expect(scanMatrixUnlisted(matrix, 'mixer', BATCH_SCHEDULER_MATRIX_MIXERS)).toStrictEqual([])
			expect(scanMatrixUnlisted(matrix, 'prefix', BATCH_SCHEDULER_MATRIX_PREFIXES)).toStrictEqual(
				[],
			)
			expect(scanMatrixUnlisted(matrix, 'cache', BATCH_SCHEDULER_MATRIX_CACHES)).toStrictEqual([])
			expect(
				scanMatrixUnlisted(matrix, 'pressure', BATCH_SCHEDULER_MATRIX_PRESSURES),
			).toStrictEqual([])
			expect(scanMatrixUnlisted(matrix, 'event', BATCH_SCHEDULER_MATRIX_EVENTS)).toStrictEqual([])
			expect(scanMatrixSpoken(matrix, BATCH_SCHEDULER_MATRIX_SPOKEN)).toStrictEqual([])

			const cases = filterMatrixDistinct(await collectBatchSchedulerMatrixCases())
			const subjects = cases.map((entry) => entry.subject)
			expect(scanMatrixCases(matrix, cases, 'today')).toStrictEqual([])
			expect(scanMatrixCases(matrix, cases, 'ruled')).toStrictEqual([])
			expect(scanMatrixIdle(matrix, subjects, 'today')).toStrictEqual([])
			expect(scanMatrixSilent(matrix, subjects, 'to', 'today')).toStrictEqual([])
			expect(scanMatrixSilent(matrix, subjects, 'pages', 'today')).toStrictEqual([])
			expect(scanMatrixSilent(matrix, subjects, 'delta', 'today')).toStrictEqual([])
			expect(scanMatrixSilent(matrix, subjects, 'result', 'today')).toStrictEqual([])

			expect(
				resolveMatrix(
					matrix,
					{
						from: 'idle',
						mixer: 'hybrid',
						prefix: 'partial',
						cache: 'quantized',
						pressure: 'available',
						event: 'step',
					},
					'today',
				),
			).toStrictEqual({
				to: 'decoding',
				pages: 'cloned',
				delta: 'loaded',
				result: 'ok',
			})
		},
	)

	it('reports findings on planted conflicting rows, dropped transitions, and unlisted condition values', () => {
		const conflictedText = `${BATCH_SCHEDULER_MATRIX_TEXT.trimEnd()}\n| batchScheduler-99 | idle | attention | miss | float | available | step | decoding | shared | absent | ok | Planted conflict. | holds | |\n`
		const conflicted = parseMatrix('batchScheduler', conflictedText)
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)

		const droppedText = BATCH_SCHEDULER_MATRIX_TEXT.replace(/^\| batchScheduler-1\s+\|.*\r?\n/m, '')
		const dropped = parseMatrix('batchScheduler', droppedText)
		expect(
			scanMatrixTransitions(dropped, {
				states: BATCH_SCHEDULER_MATRIX_STATES,
				events: BATCH_SCHEDULER_MATRIX_EVENTS,
				initial: ['idle'],
				terminal: ['destroyed'],
				guards: BATCH_SCHEDULER_MATRIX_GUARDS,
				time: 'today',
			}).length,
		).toBeGreaterThan(0)

		const matrix = parseMatrix('batchScheduler', BATCH_SCHEDULER_MATRIX_TEXT)
		expect(
			scanMatrixUnlisted(matrix, 'cache', [...BATCH_SCHEDULER_MATRIX_CACHES, 'packed']).length,
		).toBeGreaterThan(0)
	})

	it('requests device-side selection in BatchSpan when forward implements select and matches full-logit sampling bit-for-bit', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 24)
		const refOpts = await createBackboneOptions(buildTinyBase(), 24)
		const selectable = createSelectionForward(new KernelForward(pickKernelForwardOptions(options)))
		const refForward = createKernelForward(pickKernelForwardOptions(refOpts))
		const refScheduler = createBatchScheduler({
			forward: refForward,
			tokenizer: refOpts.tokenizer,
			architecture: refOpts.context.architecture,
			digest: refOpts.digest,
			slots: 4,
			limit: 24,
			block: 4,
			chunk: 16,
		})
		const selScheduler = createBatchScheduler({
			forward: selectable.forward,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 4,
			limit: 24,
			block: 4,
			chunk: 16,
		})
		onTestFinished(async () => {
			await refScheduler.destroy()
			await selScheduler.destroy()
		})

		const [[refGreedy], [refTopK], [selGreedy], [selTopK]] = await Promise.all([
			collectGeneration(refScheduler.generate([1, 2, 3], { limit: 4 })),
			collectGeneration(
				refScheduler.generate([4, 5, 6], {
					limit: 4,
					sampler: createSampler({ temperature: 0.8, topK: 4, topP: 0.9, seed: 7 }),
				}),
			),
			collectGeneration(selScheduler.generate([1, 2, 3], { limit: 4 })),
			collectGeneration(
				selScheduler.generate([4, 5, 6], {
					limit: 4,
					sampler: createSampler({ temperature: 0.8, topK: 4, topP: 0.9, seed: 7 }),
				}),
			),
		])
		expect(selGreedy).toStrictEqual(refGreedy)
		expect(selTopK).toStrictEqual(refTopK)
		expect(
			selectable.calls.calls.some(([op, , , selection]) => op === 'batch' && selection === 1),
		).toBe(true)
		expect(
			selectable.calls.calls.some(([op, , , selection]) => op === 'batch' && selection === 4),
		).toBe(true)
	})

	it('keeps a span off device selection under sampler bias or penalties and draws what the full-logit path draws', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 24)
		const ends = options.tokenizer.ends
		const ignore = Object.fromEntries(ends.map((id) => [id, Number.NEGATIVE_INFINITY]))
		const cases: ReadonlyArray<readonly [name: string, sampler: SamplerOptions]> = [
			['the Qwen3.5 defaults', { presence: 1.5, temperature: 1, topK: 20, topP: 0.95, seed: 7 }],
			['ignore_eos, greedy', { temperature: 0, bias: ignore }],
			['ignore_eos, sampled', { temperature: 1, topK: 8, presence: 1.5, bias: ignore, seed: 5 }],
			['a plain top-k control', { temperature: 0.8, topK: 4, topP: 0.9, seed: 7 }],
		]
		const selectable = createSelectionForward(new KernelForward(pickKernelForwardOptions(options)))
		const scheduler = createBatchScheduler({
			forward: selectable.forward,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 4,
			limit: 24,
			block: 4,
			chunk: 16,
		})
		const plain = await createBackboneOptions(buildTinyBase(), 24)
		const reference = new Backbone({
			...plain,
			forward: createRecordingForward(new KernelForward(pickKernelForwardOptions(plain))).forward,
		})
		onTestFinished(async () => {
			await scheduler.destroy()
			await reference.destroy()
		})
		const prompts = [
			[72, 101, 108, 108, 72],
			[1, 2, 3],
			[4, 5, 6, 4],
			[7, 8, 9],
		]
		const got = await Promise.all(
			cases.map(async ([, sampler], index) =>
				collectGeneration(
					scheduler.generate(prompts[index] ?? [], { limit: 6, sampler: createSampler(sampler) }),
				),
			),
		)
		// The reference backbone runs one generation at a time, so its log fills in case order.
		const want: Array<Awaited<ReturnType<typeof collectGeneration>>> = []
		for (const [index, [, sampler]] of cases.entries()) {
			want.push(
				await collectGeneration(
					reference.generate(prompts[index] ?? [], { limit: 6, sampler: createSampler(sampler) }),
				),
			)
		}
		expect(cases.map(([name], index) => [name, got[index]])).toStrictEqual(
			cases.map(([name], index) => [name, want[index]]),
		)
		expect(
			got.slice(1, 3).map(([tokens, reason]) => [tokens.some((id) => ends.includes(id)), reason]),
		).toStrictEqual([
			[false, 'limit'],
			[false, 'limit'],
		])
		const selections = new Set(
			selectable.calls.calls.flatMap(([operation, , , selection]) =>
				operation === 'batch' ? [selection] : [],
			),
		)
		// Only the plain control asks for a device cut; every adjusted sampler reads full logits.
		expect(selections).toStrictEqual(new Set([undefined, 4]))
	})

	it('refuses a sampler whose bias or penalties fall outside their ranges with ARGUMENT before it reaches a span', () => {
		const refusals = [
			{ bias: { 0: Number.POSITIVE_INFINITY } },
			{ presence: Number.NaN },
			{ repeat: 0 },
			{ window: -1 },
		].map((sampler) => captureError(() => createSampler(sampler)))
		expect(refusals.map((refusal) => isInferError(refusal) && refusal.code)).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('requests device-side selection in BatchSpan when forward implements select and emits unmasked vs masked siblings cleanly', async () => {
		const options = await createBackboneOptions(LLAMA_BASE, 24)
		const selectable = createSelectionForward(new KernelForward(pickKernelForwardOptions(options)))
		const scheduler = createBatchScheduler({
			forward: selectable.forward,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 2,
			limit: 24,
			block: 4,
			chunk: 16,
		})
		onTestFinished(() => scheduler.destroy())
		const probeForward = createKernelForward(pickKernelForwardOptions(options))
		const forbidden =
			computeTopK(
				await probeForward.predict({ sequence: [1, 2, 3], past: 0, check: () => undefined }),
				1,
			)[0] ?? 0
		await probeForward.destroy()
		const mask = createForbiddingMask(forbidden)
		const [[maskedTokens], [unmaskedTokens]] = await Promise.all([
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2, mask })),
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 })),
		])
		expect(maskedTokens).toHaveLength(2)
		expect(maskedTokens[0]).not.toBe(forbidden)
		expect(unmaskedTokens[0]).toBe(forbidden)
		expect(
			selectable.calls.calls.some(([op, , , selection]) => op === 'batch' && selection === 1),
		).toBe(true)
	})

	it('rejects cleanly when a queued request mask throws in clear() without starving sibling requests', async () => {
		const options = await createBackboneOptions(LLAMA_BASE, 24)
		const forward = createKernelForward(pickKernelForwardOptions(options))
		const scheduler = createBatchScheduler({
			forward,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 1,
			limit: 24,
			block: 4,
			chunk: 16,
		})
		onTestFinished(() => scheduler.destroy())
		const fault = new Error('Broken mask clear.')
		const brokenMask = createBrokenClearMask(fault)
		const [first, bad, sibling] = await Promise.all([
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 })),
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2, mask: brokenMask })).catch(
				(error: unknown) => error,
			),
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 })),
		])
		expect(bad).toBe(fault)
		expect(sibling).toStrictEqual(first)
	})
})

describe('BatchScheduler prefix boundary', () => {
	const system = Array.from({ length: 10 }, (_, index) => 1 + index)
	const one = [...system, 11, 12, 13, 14]
	const two = [...system, 21, 22, 23, 24]
	const config = {
		limit: TINY_HYBRID_LIMIT,
		slots: 1,
		block: 4,
		chunk: 8,
		cache: 'F32',
		prefixes: 4,
	} as const

	it('ends a hybrid prefill chunk on the block-aligned prefix, writes back no chunk after it, keeps its blocks alone, and resumes the next conversation there with the reference tokens', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, config)
		onTestFinished(() => fx.destroy())
		const [first] = await collectGeneration(
			fx.scheduler.generate(one, { limit: 1, prefix: system.length }),
		)
		// The 10-row prefix rounds down to the 8 rows of 2 whole blocks.
		expect(fx.calls.calls.map(([call]) => [call.pasts, call.rows, call.writebacks])).toStrictEqual([
			[[0], 8, [true]],
			[[8], 6, [false]],
		])
		expect(fx.scheduler.stats().prefixes).toBe(2)
		const before = fx.calls.calls.length
		const hits = fx.scheduler.stats().hits
		const [second] = await collectGeneration(
			fx.scheduler.generate(two, { limit: 1, prefix: system.length }),
		)
		expect(
			fx.calls.calls.slice(before).map(([call]) => [call.pasts, call.rows, call.writebacks]),
		).toStrictEqual([[[8], 6, [false]]])
		expect(fx.scheduler.stats().hits).toBe(hits + 1)
		const [expectedFirst] = await collectGeneration(fx.reference.generate(one, { limit: 1 }))
		const [expectedSecond] = await collectGeneration(fx.reference.generate(two, { limit: 1 }))
		expect([first, second]).toStrictEqual([expectedFirst, expectedSecond])
	})

	it('ends a hybrid prefill chunk on each block-aligned count of a prefix list, writes back no chunk after the last, and resumes a conversation at the deepest boundary it shares, with the reference tokens', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, config)
		onTestFinished(() => fx.destroy())
		const opened = [...one, 15, 16, 17]
		const other = [...two, 25, 26, 27]
		const stepped = [...one, 31, 32, 33, 34, 35]
		const [first] = await collectGeneration(
			fx.scheduler.generate(opened, { limit: 1, prefix: [one.length, system.length] }),
		)
		// The 10-row and 14-row counts round down to the 8 rows of 2 whole blocks and the 12 of 3.
		expect(fx.calls.calls.map(([call]) => [call.pasts, call.rows, call.writebacks])).toStrictEqual([
			[[0], 8, [true]],
			[[8], 4, [true]],
			[[12], 5, [false]],
		])
		expect(fx.scheduler.stats().prefixes).toBe(3)
		const branched = fx.calls.calls.length
		const [second] = await collectGeneration(
			fx.scheduler.generate(other, { limit: 1, prefix: [system.length, two.length] }),
		)
		// The other conversation shares the first boundary alone, and keeps its own second one.
		expect(
			fx.calls.calls.slice(branched).map(([call]) => [call.pasts, call.rows, call.writebacks]),
		).toStrictEqual([
			[[8], 4, [true]],
			[[12], 5, [false]],
		])
		const resumed = fx.calls.calls.length
		const [third] = await collectGeneration(
			fx.scheduler.generate(stepped, { limit: 1, prefix: [system.length, 18] }),
		)
		// The first conversation's next step resumes at its second boundary and keeps one at 16 rows.
		expect(
			fx.calls.calls.slice(resumed).map(([call]) => [call.pasts, call.rows, call.writebacks]),
		).toStrictEqual([
			[[12], 4, [true]],
			[[16], 3, [false]],
		])
		const [expectedFirst] = await collectGeneration(fx.reference.generate(opened, { limit: 1 }))
		const [expectedSecond] = await collectGeneration(fx.reference.generate(other, { limit: 1 }))
		const [expectedThird] = await collectGeneration(fx.reference.generate(stepped, { limit: 1 }))
		expect([first, second, third]).toStrictEqual([expectedFirst, expectedSecond, expectedThird])
	})

	it.each([
		{
			steps: 3,
			held: 4,
			start: 'the head',
			calls: [
				[[8], 4, [true]],
				[[12], 5, [false]],
			],
		},
		{
			steps: 4,
			held: 5,
			start: 'row 0',
			calls: [
				[[0], 8, [true]],
				[[8], 4, [true]],
				[[12], 5, [false]],
			],
		},
	])(
		'runs a new conversation over a shared head from $start after a loop of $steps steps, whose $held boundaries its prefixes of 4 bounds, with the reference tokens',
		async ({ steps, calls }) => {
			const fx = await createBatchSchedulerFixture(HYBRID_BASE, { ...config, limit: 32 })
			onTestFinished(() => fx.destroy())
			const loop = Array.from({ length: steps }, (_step, step) =>
				Array.from({ length: 4 * (step + 1) }, (_turn, index) => 100 + index),
			)
			// Each step names the head and its conversation, which round down to 8 rows and to 4 more a
			// step. The snapshot used least recently drops first, and that is the head's.
			for (const turns of loop) {
				await collectGeneration(
					fx.scheduler.generate([...system, ...turns, 15, 16, 17], {
						limit: 1,
						prefix: [system.length, system.length + turns.length],
					}),
				)
			}
			const looped = fx.calls.calls.length
			const fresh = [...two, 25, 26, 27]
			const [drawn] = await collectGeneration(
				fx.scheduler.generate(fresh, { limit: 1, prefix: [system.length, two.length] }),
			)
			expect(
				fx.calls.calls.slice(looped).map(([call]) => [call.pasts, call.rows, call.writebacks]),
			).toStrictEqual(calls)
			const [expected] = await collectGeneration(fx.reference.generate(fresh, { limit: 1 }))
			expect(drawn).toStrictEqual(expected)
		},
	)

	it.each([[[4, -1]], [[1.5]], [[Number.NaN]]])(
		'refuses a generation prefix list of %j with ARGUMENT and the list as its context',
		async (value) => {
			const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 1 })
			onTestFinished(() => fx.destroy())
			const refusal = await fx.scheduler
				.generate([1, 2, 3], { prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
				context: { prefix: value },
			})
			expect(fx.calls.count).toBe(0)
		},
	)

	it('still writes back every prefill chunk and snapshots each chunk end of a hybrid prompt without a prefix', async () => {
		const fx = await createBatchSchedulerFixture(HYBRID_BASE, config)
		onTestFinished(() => fx.destroy())
		const [tokens] = await collectGeneration(fx.scheduler.generate(one, { limit: 1 }))
		expect(fx.calls.calls.map(([call]) => [call.pasts, call.rows, call.writebacks])).toStrictEqual([
			[[0], 8, [true]],
			[[8], 6, [true]],
		])
		// Three whole blocks and the prompt's 2-row tail.
		expect(fx.scheduler.stats().prefixes).toBe(4)
		const [expected] = await collectGeneration(fx.reference.generate(one, { limit: 1 }))
		expect(tokens).toStrictEqual(expected)
	})

	it.each([-1, 1.5, Number.NaN])(
		'refuses a generation prefix of %s with ARGUMENT',
		async (value) => {
			const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 1 })
			onTestFinished(() => fx.destroy())
			const refusal = await fx.scheduler
				.generate([1, 2, 3], { prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
			})
			expect(fx.calls.count).toBe(0)
		},
	)

	it('keeps waiting requests fenced until every overlapping adapt finishes', async () => {
		const options = await createBackboneOptions(LLAMA_BASE, 32)
		const inner = new KernelForward({
			context: options.context,
			weights: options.weights,
			executor: options.executor,
		})
		const enteredB = Promise.withResolvers<void>()
		const adaptCalls: Array<{ readonly index: number; readonly active: number }> = []
		const holder: { scheduler?: BatchScheduler } = {}
		const scheduler = new BatchScheduler({
			forward: {
				embed: (command) => inner.embed(command),
				predict: (command) => inner.predict(command),
				verify: (command) => inner.verify(command),
				prefill: (command) => inner.prefill(command),
				restore: (command) => inner.restore(command),
				save: (command) => inner.save(command),
				load: (command) => inner.load(command),
				shift: (command) => inner.shift(command),
				score: (command) => inner.score(command),
				prefixes: (command) => inner.prefixes(command),
				batch: (command) => inner.batch(command),
				adapt: async (command) => {
					adaptCalls.push({
						index: adaptCalls.length,
						active: holder.scheduler?.stats().active ?? -1,
					})
					enteredB.resolve()
					await inner.adapt(command)
				},
				destroy: () => inner.destroy(),
			},
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 2,
		})
		holder.scheduler = scheduler
		onTestFinished(() => scheduler.destroy())
		const adapterA = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(options.context.architecture, [[0, 'attn_q']], {
					base: options.digest,
					seed: 31,
				}),
			),
		)
		const adapterB = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(options.context.architecture, [[0, 'attn_q']], {
					base: options.digest,
					seed: 37,
				}),
			),
		)
		const controllerA = new AbortController()
		const liveJob = scheduler.generate([4, 5, 6], { limit: 4 })
		const liveFirst = await liveJob.next()
		expect(liveFirst.done).toBe(false)
		const firstAdapt = scheduler.adapt(adapterA, { signal: controllerA.signal })
		const secondAdapt = scheduler.adapt(adapterB)
		const waiting = scheduler.generate([1, 2, 3], { limit: 2 })
		const pendingToken = waiting.next()
		// Aborting firstAdapt clears the boolean #fenced while secondAdapt is still draining liveJob.
		controllerA.abort()
		await expect(firstAdapt).rejects.toMatchObject({ code: 'ABORT' })
		// With #fenced cleared, step() admits `waiting` into the second slot while liveJob is active.
		const beforeStep = scheduler.stats()
		await scheduler.step()
		const afterStep = scheduler.stats()
		expect([
			beforeStep.queued,
			beforeStep.active,
			afterStep.queued,
			afterStep.active,
		]).toStrictEqual([1, 1, 1, 1])
		await liveJob.return({ reason: 'end' })
		await enteredB.promise
		await secondAdapt
		const firstYield = await pendingToken
		expect(firstYield.done).toBe(false)
		expect(adaptCalls).toStrictEqual([{ index: 0, active: 0 }])
		await waiting.return({ reason: 'end' })
	})

	it.each(BASES)(
		'retains per-binding prefixes across adapt A -> B -> A with bindings > 1, shares none for scale 0, evicts LRU, and clears on default bindings 1 (%s)',
		async (family, bytes, limit) => {
			const options = await createBackboneOptions(bytes, limit)
			const inner = createKernelForward({
				context: options.context,
				weights: options.weights,
				executor: options.executor,
			})
			const scheduler = new BatchScheduler({
				forward: inner,
				tokenizer: options.tokenizer,
				architecture: options.context.architecture,
				digest: options.digest,
				slots: 2,
				block: 2,
				prefixes: 4,
				bindings: 2,
			})
			onTestFinished(() => scheduler.destroy())
			const target = family === 'qwen35' ? 'attn_qkv' : 'attn_q'
			const adapterA = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(options.context.architecture, [[0, target]], {
						base: options.digest,
						seed: 41,
					}),
				),
			)
			const adapterB = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(options.context.architecture, [[0, target]], {
						base: options.digest,
						seed: 47,
					}),
				),
			)
			const adapterC = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(options.context.architecture, [[0, target]], {
						base: options.digest,
						seed: 53,
					}),
				),
			)
			const prompt = [1, 2, 3, 4]
			const extended = [1, 2, 3, 4, 5]
			// Base unadapted run populates 'none'; scale === 0 must share 'none' and hit warmly.
			await scheduler.predict(prompt)
			const baseLogits = await scheduler.predict(extended)
			const hitsBeforeZero = scheduler.stats().hits
			await scheduler.adapt(adapterA.scaled(0))
			await scheduler.predict(extended)
			expect(scheduler.stats().hits).toBeGreaterThan(hitsBeforeZero)

			// Clearing back to undefined after an active adapter must hit 'none' and not reuse adapterA prefixes.
			await scheduler.adapt(adapterA)
			await scheduler.predict(prompt)
			const hitsBeforeClear = scheduler.stats().hits
			await scheduler.adapt(undefined)
			const clearedLogits = await scheduler.predict(extended)
			expect(scheduler.stats().hits).toBeGreaterThan(hitsBeforeClear)
			expect(clearedLogits).toStrictEqual(baseLogits)

			// Adapt A -> B -> A retains both A and B prefix subtrees (bindings: 2).
			await scheduler.adapt(adapterA)
			await scheduler.predict(prompt)
			const logitsA1 = await scheduler.predict(extended)
			await scheduler.adapt(adapterB)
			await scheduler.predict(prompt)
			const hitsBeforeReturnA = scheduler.stats().hits
			await scheduler.adapt(adapterA)
			const logitsA2 = await scheduler.predict(extended)
			expect(scheduler.stats().hits).toBeGreaterThan(hitsBeforeReturnA)
			expect(logitsA2).toStrictEqual(logitsA1)

			// Adding C evicts LRU inactive binding B while keeping A warm if recently used.
			await scheduler.adapt(adapterC)
			await scheduler.predict(prompt)
			const hitsBeforeEvictedB = scheduler.stats().hits
			await scheduler.adapt(adapterB)
			await scheduler.predict(extended)
			expect(scheduler.stats().hits).toBe(hitsBeforeEvictedB)

			// Default bindings: 1 clears cached prefixes when switching binding.
			const defaultOptions = await createBackboneOptions(bytes, limit)
			const defaultInner = createKernelForward({
				context: defaultOptions.context,
				weights: defaultOptions.weights,
				executor: defaultOptions.executor,
			})
			const defaultScheduler = new BatchScheduler({
				forward: defaultInner,
				tokenizer: defaultOptions.tokenizer,
				architecture: defaultOptions.context.architecture,
				digest: defaultOptions.digest,
				slots: 2,
				block: 2,
				prefixes: 4,
			})
			onTestFinished(() => defaultScheduler.destroy())
			await defaultScheduler.predict(prompt)
			expect(defaultScheduler.stats().prefixes).toBeGreaterThan(0)
			await defaultScheduler.adapt(adapterA)
			expect(defaultScheduler.stats().prefixes).toBe(0)
			await defaultScheduler.predict(prompt)
			expect(defaultScheduler.stats().prefixes).toBeGreaterThan(0)
			await defaultScheduler.adapt(undefined)
			expect(defaultScheduler.stats().prefixes).toBe(0)
		},
	)

	it('passes an evict to its forward between the steps of a running generation, whose tokens and epoch stay as they were', async () => {
		const options = await createBackboneOptions(LLAMA_BASE, 32)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const evictions = createRecorder<readonly [digests: readonly string[]]>()
		const scheduler = new BatchScheduler({
			forward: Object.assign({}, createSelectionForward(inner).forward, {
				batch: inner.batch.bind(inner),
				evict: async (command: EvictCommand) => evictions.handler(command.digests),
			}),
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			slots: 2,
			block: 2,
		})
		const [expected] = await collectGeneration(scheduler.generate([1, 2, 3], { limit: 6 }))
		const running = scheduler.generate([1, 2, 3], { limit: 6 })
		const head = await running.next()
		const { epoch } = scheduler.stats()
		await scheduler.evict(['a'.repeat(64)])
		await scheduler.evict([])
		expect(scheduler.stats().epoch).toBe(epoch)
		const [rest] = await collectGeneration(running)
		expect([head.value, ...rest]).toStrictEqual(expected)
		expect(evictions.calls).toStrictEqual([[['a'.repeat(64)]]])
		await scheduler.destroy()
		await expect(scheduler.evict(['a'.repeat(64)])).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('resolves an evict without work over a forward that leaves evict out', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { limit: 16 })
		onTestFinished(() => fx.destroy())
		await expect(fx.scheduler.evict?.(['a'.repeat(64)])).resolves.toBeUndefined()
	})
})

describe('BatchScheduler forced ids', () => {
	it('marks each forced id in its token event', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { limit: 16 })
		onTestFinished(() => fx.destroy())
		const heard = createRecorder<[slot: number, token: number, forced: boolean]>()
		fx.scheduler.emitter.on('token', heard.handler)
		expect(
			await collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					mask: createForcedTestMask([10, 11], 12).mask,
					limit: 4,
				}),
			),
		).toStrictEqual([[10, 11, 12, 12], 'limit'])
		expect(heard.calls).toStrictEqual([
			[0, 10, true],
			[0, 11, true],
			[0, 12, false],
			[0, 12, false],
		])
	})

	it('delivers the opening forced ids after the last prompt row is read', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { limit: 16, chunk: 2 })
		onTestFinished(() => fx.destroy())
		const heard = createRecorder<[token: number, steps: number]>()
		fx.scheduler.emitter.on('token', (_, token) => heard.handler(token, fx.calls.count))
		const generation = fx.scheduler.generate([1, 2, 3, 4, 5], {
			mask: createForcedTestMask([10, 11], 12).mask,
			limit: 3,
		})
		expect(await generation.next()).toStrictEqual({ done: false, value: 10 })
		expect(heard.calls).toStrictEqual([
			[10, 3],
			[11, 3],
		])
		expect(await collectGeneration(generation)).toStrictEqual([[11, 12], 'limit'])
		expect(fx.scheduler.stats().active).toBe(0)
	})

	it('delivers a fully forced reply without a batch', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { limit: 16 })
		onTestFinished(() => fx.destroy())
		const heard = createRecorder<[slot: number, token: number, forced: boolean]>()
		fx.scheduler.emitter.on('token', heard.handler)
		expect(
			await collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					mask: createForcedTestMask([10, 11], 12).mask,
					limit: 2,
				}),
			),
		).toStrictEqual([[10, 11], 'limit'])
		expect(heard.calls).toStrictEqual([
			[0, 10, true],
			[0, 11, true],
		])
		expect(fx.calls.count).toBe(0)
	})
})

describe('BatchScheduler caller code inside a step', () => {
	const PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]
	const IDLE = { active: 0, queued: 0 }

	it('completes a request a token listener starts while the only slot has a consumer that pulls late', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 1 })
		onTestFinished(() => fx.destroy())
		const started: Array<ReturnType<typeof collectGeneration>> = []
		fx.scheduler.emitter.once('token', () => {
			started.push(collectGeneration(fx.scheduler.generate([4, 5, 6], { limit: 3 })))
		})
		const first: number[] = []
		for await (const token of fx.scheduler.generate([1, 2, 3], { limit: 3 })) {
			first.push(token)
			await new Promise((resolve) => setTimeout(resolve, 5))
		}
		expect([first, 'limit']).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 3 })),
		)
		expect(await Promise.all(started)).toStrictEqual([
			await collectGeneration(fx.reference.generate([4, 5, 6], { limit: 3 })),
		])
		expect(fx.scheduler.stats()).toMatchObject(IDLE)
	})

	it('completes a waiting request after a paused consumer that holds a slot aborts', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 2 })
		onTestFinished(() => fx.destroy())
		const controller = new AbortController()
		const paused = [
			fx.scheduler.generate([1, 2, 3], { limit: 4 }, controller.signal),
			fx.scheduler.generate([7, 8, 9], { limit: 4 }),
		]
		await Promise.all(paused.map((generation) => generation.next()))
		const waiting = collectGeneration(fx.scheduler.generate([4, 5, 6], { limit: 3 }))
		await new Promise((resolve) => setTimeout(resolve, 5))
		expect(fx.scheduler.stats()).toMatchObject({ active: 2, queued: 1 })
		controller.abort()
		expect(await waiting).toStrictEqual(
			await collectGeneration(fx.reference.generate([4, 5, 6], { limit: 3 })),
		)
	})

	it('serves a request that extends a prompt an evict listener aborted while it was cached', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { block: 4, prefixes: 2 })
		onTestFinished(() => fx.destroy())
		await collectGeneration(fx.scheduler.generate([11, 12, 13, 14, 15, 16, 17, 18], { limit: 1 }))
		const controller = new AbortController()
		fx.scheduler.emitter.once('evict', () => controller.abort())
		await expect(
			collectGeneration(fx.scheduler.generate(PROMPT, { limit: 2 }, controller.signal)),
		).rejects.toMatchObject({ code: 'ABORT' })
		const extended = [...PROMPT, 9, 10]
		expect(await collectGeneration(fx.scheduler.generate(extended, { limit: 3 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate(extended, { limit: 3 })),
		)
		expect(fx.scheduler.stats()).toMatchObject(IDLE)
	})

	it('rejects a request whose mask throws in bitset, completes its sibling, and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 2, prefixes: 0 })
		onTestFinished(() => fx.destroy())
		const fault = new Error('Broken mask bitset.')
		const [broken, sibling] = await Promise.allSettled([
			collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					limit: 2,
					mask: {
						...createForcedTestMask([]).mask,
						bitset: () => {
							throw fault
						},
					},
				}),
			),
			collectGeneration(fx.scheduler.generate([4, 5, 6], { limit: 2 })),
		])
		const expected = await collectGeneration(fx.reference.generate([4, 5, 6], { limit: 2 }))
		expect(broken).toStrictEqual({ status: 'rejected', reason: fault })
		expect(sibling).toStrictEqual({ status: 'fulfilled', value: expected })
		expect(await collectGeneration(fx.scheduler.generate([4, 5, 6], { limit: 2 }))).toStrictEqual(
			expected,
		)
		expect(fx.scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
	})

	it('rejects a request whose mask forces null and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { prefixes: 0 })
		onTestFinished(() => fx.destroy())
		await expect(
			collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					limit: 2,
					mask: { ...createForcedTestMask([]).mask, force: () => JSON.parse('null') },
				}),
			),
		).rejects.toBeInstanceOf(TypeError)
		expect(await collectGeneration(fx.scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
		expect(fx.scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
	})

	it('rejects a request whose forward throws before it returns a promise and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const fault = new Error('Broken batch call.')
		const faults = [fault]
		const scheduler = new BatchScheduler({
			forward: {
				...fx.forward,
				batch: (command) => {
					const error = faults.shift()
					if (error !== undefined) throw error
					return fx.forward.batch(command)
				},
				destroy: async () => undefined,
			},
			tokenizer: fx.options.tokenizer,
			architecture: fx.options.context.architecture,
			digest: fx.options.digest,
			prefixes: 0,
		})
		onTestFinished(() => scheduler.destroy())
		await expect(collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }))).rejects.toBe(fault)
		const abandoned = scheduler.generate([1, 2, 3], { limit: 2 })
		await abandoned.next()
		await abandoned.return({ reason: 'end' })
		expect(scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
		expect(await collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
	})

	it('rejects every packed request when reading select from the forward throws and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const fault = new Error('Broken select accessor.')
		const faults = [fault]
		const scheduler = new BatchScheduler({
			forward: Object.defineProperty({ ...fx.forward, destroy: async () => undefined }, 'select', {
				get: () => {
					const error = faults.shift()
					if (error !== undefined) throw error
					return undefined
				},
			}),
			tokenizer: fx.options.tokenizer,
			architecture: fx.options.context.architecture,
			digest: fx.options.digest,
			slots: 2,
			prefixes: 0,
		})
		onTestFinished(() => scheduler.destroy())
		expect(
			await Promise.allSettled([
				collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 })),
				scheduler.predict([4, 5, 6]),
			]),
		).toStrictEqual([
			{ status: 'rejected', reason: fault },
			{ status: 'rejected', reason: fault },
		])
		expect(scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
		expect(await collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
	})

	it('rejects a request when reading force from its mask throws and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { prefixes: 0 })
		onTestFinished(() => fx.destroy())
		const fault = new Error('Broken force accessor.')
		const faults: Error[] = []
		const generation = fx.scheduler.generate([1, 2, 3], {
			limit: 4,
			mask: Object.defineProperty({ ...createForcedTestMask([]).mask }, 'force', {
				get: () => {
					const error = faults.shift()
					if (error !== undefined) throw error
					return undefined
				},
			}),
		})
		expect(await generation.next()).toMatchObject({ done: false })
		faults.push(fault)
		await expect(generation.next()).rejects.toBe(fault)
		expect(fx.scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
		expect(await collectGeneration(fx.scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
	})

	it('prepares no page for a request aborted while select is read from the forward', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const controller = new AbortController()
		const scheduler = new BatchScheduler({
			forward: Object.defineProperty({ ...fx.forward, destroy: async () => undefined }, 'select', {
				get: () => {
					controller.abort()
					return undefined
				},
			}),
			tokenizer: fx.options.tokenizer,
			architecture: fx.options.context.architecture,
			digest: fx.options.digest,
			prefixes: 0,
		})
		onTestFinished(() => scheduler.destroy())
		await expect(
			collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }, controller.signal)),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(await collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
		expect(scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
	})

	it('completes the sibling of a decoding request aborted while select is read from the forward', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const controller = new AbortController()
		const armed: AbortController[] = []
		const steps = createRecorder<[rows: number, active: number]>()
		const scheduler = new BatchScheduler({
			forward: Object.defineProperty({ ...fx.forward, destroy: async () => undefined }, 'select', {
				get: () => {
					armed.shift()?.abort()
					return undefined
				},
			}),
			tokenizer: fx.options.tokenizer,
			architecture: fx.options.context.architecture,
			digest: fx.options.digest,
			slots: 2,
			prefixes: 0,
		})
		onTestFinished(() => scheduler.destroy())
		scheduler.emitter.on('step', steps.handler)
		const aborted = scheduler.generate([1, 2, 3], { limit: 3 }, controller.signal)
		const sibling = scheduler.generate([4, 5, 6], { limit: 3 })
		const first = await Promise.all([aborted.next(), sibling.next()])
		armed.push(controller)
		const [ended, kept] = await Promise.allSettled([
			collectGeneration(aborted),
			collectGeneration(sibling),
		])
		const [tokens, reason] = await collectGeneration(fx.reference.generate([4, 5, 6], { limit: 3 }))
		expect(first[1]).toStrictEqual({ done: false, value: tokens[0] })
		expect(ended).toMatchObject({ status: 'rejected', reason: { code: 'ABORT' } })
		expect(kept).toStrictEqual({ status: 'fulfilled', value: [tokens.slice(1), reason] })
		expect(steps.calls).toStrictEqual([
			[6, 2],
			[1, 1],
			[1, 0],
		])
		expect(scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
	})

	it('rejects every packed request when reading the batch result throws and serves a later request', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const fault = new Error('Broken batch result.')
		const broken: BatchResult[] = [
			{
				logits: new Proxy<Array<Float32Array<ArrayBuffer>>>([], {
					get: () => {
						throw fault
					},
				}),
			},
		]
		const scheduler = new BatchScheduler({
			forward: {
				...fx.forward,
				batch: async (command) => broken.shift() ?? fx.forward.batch(command),
				destroy: async () => undefined,
			},
			tokenizer: fx.options.tokenizer,
			architecture: fx.options.context.architecture,
			digest: fx.options.digest,
			slots: 2,
			prefixes: 0,
		})
		onTestFinished(() => scheduler.destroy())
		expect(
			await Promise.allSettled([
				collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 })),
				scheduler.predict([4, 5, 6]),
			]),
		).toStrictEqual([
			{ status: 'rejected', reason: fault },
			{ status: 'rejected', reason: fault },
		])
		expect(scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
		expect(await collectGeneration(scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
		)
	})

	it.each<readonly [method: string, forced: readonly number[]]>([
		['clear', []],
		['force', [10]],
		['bitset', []],
		['mask', []],
		['advance', []],
		['advance', [10]],
	])(
		'delivers no token of a request aborted inside mask.%s with forced ids %j and serves a later request',
		async (method, forced) => {
			const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 1, prefixes: 0 })
			onTestFinished(() => fx.destroy())
			const heard = createRecorder<[slot: number, token: number, forced: boolean]>()
			fx.scheduler.emitter.on('token', heard.handler)
			const controller = new AbortController()
			const controllers = new Map([[method, controller]])
			const { mask } = createForcedTestMask(forced)
			await expect(
				collectGeneration(
					fx.scheduler.generate(
						[1, 2, 3],
						{
							limit: 3,
							mask: {
								clear: () => {
									controllers.get('clear')?.abort()
									return mask.clear()
								},
								force: (state) => {
									controllers.get('force')?.abort()
									return mask.force?.(state)
								},
								bitset: () => {
									controllers.get('bitset')?.abort()
									return undefined
								},
								mask: (state, logits) => {
									controllers.get('mask')?.abort()
									mask.mask(state, logits)
								},
								advance: (state, token) => {
									controllers.get('advance')?.abort()
									return mask.advance(state, token)
								},
							},
						},
						controller.signal,
					),
				),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(heard.calls).toStrictEqual([])
			expect(await collectGeneration(fx.scheduler.generate([1, 2, 3], { limit: 2 }))).toStrictEqual(
				await collectGeneration(fx.reference.generate([1, 2, 3], { limit: 2 })),
			)
			expect(fx.scheduler.stats()).toMatchObject({ ...IDLE, pages: 0 })
		},
	)

	it('rejects a request whose mask destroys the scheduler in clear', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE)
		onTestFinished(() => fx.destroy())
		const { mask } = createForcedTestMask([])
		await expect(
			collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					limit: 2,
					mask: {
						...mask,
						clear: () => {
							void fx.scheduler.destroy()
							return mask.clear()
						},
					},
				}),
			),
		).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('switches the adapter a mask requests in clear with no active request and admits none behind it', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { slots: 2 })
		onTestFinished(() => fx.destroy())
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(fx.options.context.architecture, [[0, 'attn_q']], {
					base: fx.options.digest,
					seed: 29,
				}),
			),
		)
		const switches: Array<Promise<void>> = []
		const active = createRecorder<[active: number]>()
		const steps = createRecorder<[rows: number, active: number]>()
		fx.scheduler.emitter.on('adapt', () => active.handler(fx.scheduler.stats().active))
		fx.scheduler.emitter.on('step', steps.handler)
		const { mask } = createForcedTestMask([])
		const [first] = await Promise.all([
			collectGeneration(
				fx.scheduler.generate([1, 2, 3], {
					limit: 3,
					mask: {
						...mask,
						clear: () => {
							switches.push(fx.scheduler.adapt(adapter))
							return mask.clear()
						},
					},
				}),
			),
			collectGeneration(fx.scheduler.generate([4, 5, 6], { limit: 2 })),
		])
		await Promise.all(switches)
		expect(switches).toHaveLength(1)
		expect(active.calls).toStrictEqual([[0]])
		expect(steps.calls[0]).toStrictEqual([3, 1])
		expect(first).toStrictEqual(
			await collectGeneration(
				fx.reference.generate([1, 2, 3], { limit: 3, mask: createForcedTestMask([]).mask }),
			),
		)
		expect(fx.scheduler.adapter).toBe(adapter)
		expect(fx.scheduler.stats()).toMatchObject(IDLE)
	})
})

describe('BatchScheduler aborts from a token listener', () => {
	const PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]

	it('ends a request aborted on its first drawn token and serves a request that extends its prompt', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, { limit: 32, block: 4, prefixes: 4 })
		onTestFinished(() => fx.destroy())
		const controller = new AbortController()
		const steps = createRecorder<[rows: number, active: number]>()
		fx.scheduler.emitter.on('step', steps.handler)
		fx.scheduler.emitter.on('token', () => controller.abort())
		await expect(
			collectGeneration(fx.scheduler.generate(PROMPT, { limit: 4 }, controller.signal)),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(steps.calls).toStrictEqual([[8, 0]])
		const extended = [...PROMPT, 9, 10]
		expect(await collectGeneration(fx.scheduler.generate(extended, { limit: 3 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate(extended, { limit: 3 })),
		)
		expect(fx.scheduler.stats()).toMatchObject({ active: 0, queued: 0 })
	})

	it('ends a request aborted before its turn in the same step and serves a request that extends its prompt', async () => {
		const fx = await createBatchSchedulerFixture(LLAMA_BASE, {
			limit: 32,
			slots: 2,
			block: 4,
			prefixes: 4,
		})
		onTestFinished(() => fx.destroy())
		const controller = new AbortController()
		const steps = createRecorder<[rows: number, active: number]>()
		const slots = createRecorder<[slot: number]>()
		fx.scheduler.emitter.on('step', steps.handler)
		fx.scheduler.emitter.on('token', (slot) => {
			slots.handler(slot)
			controller.abort()
		})
		const first = [11, 12, 13, 14, 15, 16, 17, 18]
		const [kept, ended] = await Promise.allSettled([
			collectGeneration(fx.scheduler.generate(first, { limit: 3 })),
			collectGeneration(fx.scheduler.generate(PROMPT, { limit: 3 }, controller.signal)),
		])
		expect(steps.calls[0]).toStrictEqual([16, 1])
		expect(slots.calls).toStrictEqual([[0], [0], [0]])
		expect(ended).toMatchObject({ status: 'rejected', reason: { code: 'ABORT' } })
		expect(kept).toStrictEqual({
			status: 'fulfilled',
			value: await collectGeneration(fx.reference.generate(first, { limit: 3 })),
		})
		const extended = [...PROMPT, 9, 10]
		expect(await collectGeneration(fx.scheduler.generate(extended, { limit: 3 }))).toStrictEqual(
			await collectGeneration(fx.reference.generate(extended, { limit: 3 })),
		)
		expect(fx.scheduler.stats()).toMatchObject({ active: 0, queued: 0 })
	})
})
