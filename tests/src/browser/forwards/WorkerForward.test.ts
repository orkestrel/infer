import { createRecorder, requireValue } from '@orkestrel/test'
import { Adapter, Backbone, checkSignal, createSampler, Section } from '@src/core'
import { createGraphicsForward, createWorkerForward, WorkerForward } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildTinyBase,
	buildTinyHybridBase,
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
})
