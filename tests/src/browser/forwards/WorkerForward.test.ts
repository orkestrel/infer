import type { CacheFormat } from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	Adapter,
	Backbone,
	BatchScheduler,
	checkSignal,
	createGraphicsForward,
	createSampler,
	isInferError,
	Section,
} from '@src/core'
import { createWorkerForward, WorkerForward } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildTinyBase,
	buildTinyHybridBase,
	collectGeneration,
	createBackboneOptions,
	matchesBits,
	PASS_BLOCK_TOKENS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

describe('WorkerForward', { timeout: 120_000 }, () => {
	it('runs WebGPU predict, select, embed, and Backbone generation inside a Module Worker with zero main-thread navigator.gpu calls', async () => {
		const base = buildTinyBase()
		const mainOpts = await createBackboneOptions(base, 20)
		await mainOpts.executor.destroy()
		const refForward = await createGraphicsForward(mainOpts)
		onTestFinished(() => refForward.destroy())

		const workerOpts = await createBackboneOptions(base, 20)
		// Spy on main-thread navigator.gpu.requestAdapter AFTER creating refForward.
		const origRequest = navigator.gpu.requestAdapter.bind(navigator.gpu)
		const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
		Object.defineProperty(navigator.gpu, 'requestAdapter', {
			configurable: true,
			value: (req?: GPURequestAdapterOptions) => {
				mainGpuCalls.handler(req)
				return origRequest(req)
			},
		})
		onTestFinished(() => {
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: origRequest,
			})
		})

		const workerForward = await createWorkerForward(workerOpts)
		const backbone = new Backbone({ ...workerOpts, forward: workerForward })
		onTestFinished(() => backbone.destroy())
		expect(workerForward).toBeInstanceOf(WorkerForward)

		const refLogits = await refForward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const workerLogits = await workerForward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(refLogits, workerLogits)).toBe(true)

		const refEmbed = await refForward.embed({
			tokens: PASS_BLOCK_TOKENS,
			depth: 2,
			check: () => undefined,
		})
		const workerEmbed = await workerForward.embed({
			tokens: PASS_BLOCK_TOKENS,
			depth: 2,
			check: () => undefined,
		})
		expect(matchesBits(refEmbed, workerEmbed)).toBe(true)

		const refSelect = await refForward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 4,
			check: () => undefined,
		})
		const workerSelect = await workerForward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 4,
			check: () => undefined,
		})
		expect(Array.from(workerSelect.ids)).toStrictEqual(Array.from(refSelect.ids))
		expect(matchesBits(refSelect.logits, workerSelect.logits)).toBe(true)

		const generated: number[] = []
		for await (const token of backbone.generate(PASS_BLOCK_TOKENS, {
			limit: 3,
			sampler: createSampler({ temperature: 0 }),
		})) {
			generated.push(token)
		}
		expect(generated.length).toBe(3)
		// Zero main-thread WebGPU adapter requests during worker creation, predict, embed, select, and generate!
		expect(mainGpuCalls.count).toBe(0)
	})

	it('proxies save/load, shift, prefill/verify/restore, score/prefixes, adapt/section, abort, and destroy across the worker boundary', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const forward = await createWorkerForward(options)
		onTestFinished(() => forward.destroy())

		const pre = await requireValue(forward.prefill, 'worker prefill').call(forward, {
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(pre.logits.length).toBe(options.context.architecture.vocabulary)

		const saved = await requireValue(forward.save, 'worker save').call(forward, {
			rows: PASS_BLOCK_TOKENS.length,
		})
		await requireValue(forward.load, 'worker load').call(forward, { state: saved })

		const verified = await requireValue(forward.verify, 'worker verify').call(forward, {
			sequence: [...PASS_BLOCK_TOKENS, 1, 2],
			past: PASS_BLOCK_TOKENS.length,
			count: 2,
			check: () => undefined,
		})
		expect(verified.logits.length).toBe(2)

		await requireValue(forward.shift, 'worker shift').call(forward, {
			keep: 1,
			discard: 2,
			rows: PASS_BLOCK_TOKENS.length,
		})

		const scored = await requireValue(forward.score, 'worker score').call(forward, {
			sequence: PASS_BLOCK_TOKENS,
			prompt: 2,
			check: () => undefined,
		})
		expect(Number.isFinite(scored.loss)).toBe(true)

		const prefixes = await requireValue(forward.prefixes, 'worker prefixes').call(forward, {
			tokens: Uint32Array.from(PASS_BLOCK_TOKENS),
			depth: 1,
			check: () => undefined,
		})
		expect(prefixes.length).toBe(PASS_BLOCK_TOKENS.length * options.context.architecture.dimension)

		const adapter = new Adapter({
			digest: '7'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 701)],
		})
		await requireValue(forward.adapt, 'worker adapt').call(forward, { adapter })
		await requireValue(forward.adapt, 'worker adapt clear').call(forward, {})

		const patch = new Section({
			digest: '8'.repeat(64),
			family: 'llama',
			entries: [
				{
					name: 'blk.0.attn_norm.weight',
					layer: 0,
					target: 'attn_norm',
					rows: 1,
					columns: options.context.architecture.dimension,
					values: new Float32Array(options.context.architecture.dimension).fill(1),
				},
			],
		})
		await requireValue(forward.section, 'worker section').call(forward, { patch })
		await requireValue(forward.section, 'worker section clear').call(forward, {})

		const stop = new AbortController()
		stop.abort()
		await expect(
			forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => checkSignal(stop.signal, 'The worker forward'),
			}),
		).rejects.toMatchObject({ code: 'ABORT' })

		await forward.destroy()
		await expect(
			forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(forward.destroy()).resolves.toBeUndefined()
	})

	it('runs hybrid qwen35 forward inside WorkerForward matching main-thread GraphicsForward bit-for-bit', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const mainOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await mainOpts.executor.destroy()
		const workerOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await workerOpts.executor.destroy()
		const ref = await createGraphicsForward(mainOpts)
		const worker = await createWorkerForward(workerOpts)
		onTestFinished(async () => {
			await ref.destroy()
			await worker.destroy()
		})
		const a = await ref.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		const b = await worker.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		expect(matchesBits(a, b)).toBe(true)
	})

	it.for<readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number]>([
		['llama F32', () => buildTinyBase(), 24],
		['qwen35 F32', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT],
	])(
		'runs BatchScheduler over WorkerForward (%s) with zero main-thread navigator.gpu calls, prefix hits, abort isolation, and exact greedy match vs Backbone',
		async ([, build, limit]) => {
			const base = build()
			const refOpts = await createBackboneOptions(base, limit)
			const refBackbone = new Backbone(refOpts)
			onTestFinished(() => refBackbone.destroy())

			const origRequest = navigator.gpu.requestAdapter.bind(navigator.gpu)
			const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: (req?: GPURequestAdapterOptions) => {
					mainGpuCalls.handler(req)
					return origRequest(req)
				},
			})
			onTestFinished(() => {
				Object.defineProperty(navigator.gpu, 'requestAdapter', {
					configurable: true,
					value: origRequest,
				})
			})

			const workerOpts = await createBackboneOptions(base, limit)
			await workerOpts.executor.destroy()
			const workerForward = await createWorkerForward(workerOpts)
			const scheduler = new BatchScheduler({
				forward: workerForward,
				tokenizer: workerOpts.tokenizer,
				architecture: workerOpts.context.architecture,
				digest: workerOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache: 'F32',
			})
			onTestFinished(() => scheduler.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [
				[1, 2, 3, 4, 5, 6],
				[1, 2, 3, 4, 7],
				[8, 9, 10, 11],
			]
			const decodeSteps = 3
			const expected = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						refBackbone.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)

			const firstRun = await collectGeneration(
				scheduler.generate(requireValue(prompts[0], 'first prompt'), {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(firstRun).toStrictEqual(expected[0])

			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent).toStrictEqual(expected)

			const abortCtrl = new AbortController()
			const victimPrompt = requireValue(prompts[1], 'victim prompt')
			const siblingPrompt = requireValue(prompts[2], 'sibling prompt')
			const victimTask = Promise.resolve().then(async () => {
				const gen = scheduler.generate(
					victimPrompt,
					{ limit: decodeSteps, sampler: createSampler({ temperature: 0 }) },
					abortCtrl.signal,
				)
				await gen.next()
				abortCtrl.abort(new Error('cancel worker slot'))
				return gen.next().catch((caught: unknown) => caught)
			})
			const siblingTask = collectGeneration(
				scheduler.generate(siblingPrompt, {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			const [aborted, sibling] = await Promise.all([victimTask, siblingTask])
			expect(isInferError(aborted) && aborted.code === 'ABORT').toBe(true)
			expect(sibling).toStrictEqual(expected[2])
			expect(mainGpuCalls.count).toBe(0)
		},
	)

	it.for<
		readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number, cache: CacheFormat]
	>([
		['llama Q8_0', () => buildTinyBase(), 24, 'Q8_0'],
		['qwen35 F16', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 'F16'],
	])(
		'supports compressed KV pages (%s) over WorkerForward BatchScheduler with prefix hits',
		async ([, build, limit, cache]) => {
			const base = build()
			const workerOpts = await createBackboneOptions(base, limit)
			await workerOpts.executor.destroy()
			const workerForward = await createWorkerForward(workerOpts)
			const scheduler = new BatchScheduler({
				forward: workerForward,
				tokenizer: workerOpts.tokenizer,
				architecture: workerOpts.context.architecture,
				digest: workerOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache,
			})
			onTestFinished(() => scheduler.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [
				[1, 2, 3, 4, 5, 6],
				[1, 2, 3, 4, 7],
			]
			const seed = await collectGeneration(
				scheduler.generate(requireValue(prompts[0], 'seed prompt'), {
					limit: 3,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(seed[0].length).toBe(3)
			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: 3,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent.map(([tokens]) => tokens.length)).toStrictEqual([3, 3])
		},
	)
})
