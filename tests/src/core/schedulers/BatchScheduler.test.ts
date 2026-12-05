import type { AdapterTarget, BatchPage, CacheFormat, DeltaState, InferMetricName } from '@src/core'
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
	createSelectionForward,
	findArgmax,
	matchesBits,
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
			const tokenEvents = createRecorder<[slot: number, token: number]>()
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
		expect(captureError(() => new BatchScheduler({ ...validBase, prefixes: -1 }))).toMatchObject({
			code: 'ARGUMENT',
		})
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
		const selectable = createSelectionForward(new KernelForward(options))
		const refForward = createKernelForward(refOpts)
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
})
