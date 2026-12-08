import type { AdapterTarget, ForwardOptions } from '@src/core'
import { isRecord } from '@orkestrel/contract'
import { createRecorder, requireValue, waitForCondition } from '@orkestrel/test'
import {
	Adapter,
	adapterToOptions,
	computeMemoryLayout,
	computeTopK,
	createAdapter,
	createBackbone,
	createBackbonePool,
	createKernelForward,
	createSerialExecutor,
	createSharedBackbone,
	createSharedWeights,
	createThreadExecutor,
	isInferError,
	InferError,
	isUnsharedFloat32Array,
	MemorySource,
	PortForward,
	Section,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildMoEBase,
	buildTinyAdapterGGUF,
	collectGeneration,
	matchesBits,
	TINY_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'
import {
	bindThreadForward,
	buildBatchSlot,
	buildBatchSpan,
	buildForwardBases,
	createRecordedThreadForward,
	FORWARD_ENTRY,
	FORWARD_EXITING_ENTRY,
	FORWARD_LOOSE_ENTRY,
	loadForwardPair,
	loadRecordedBackbone,
	loadThreadBackbone,
	openForwardChannel,
	passCheck,
	readWrittenWhileBlocked,
} from '../../../setupServer.js'

const BASES = buildForwardBases()
const [LLAMA, HYBRID] = BASES
const ONE: readonly number[] = [72, 101, 108]
const TWO: readonly number[] = [263, 0, 5]
// Long enough for a tiny forward on a worker to write its logits, and short beside the case's own
// timeout, since the control blocks the calling thread for all of it.
const BLOCK_WAIT = 2_000
// The blocking cases' own bound: the block, a backbone's load, and a contended host beside it.
const BLOCK_TIMEOUT = 15_000
// Long enough for a rejection the worker's exit already latched, and short beside a forward.
const LATCH_WAIT = 2_000

const SETUPS = BASES.flatMap(([name, base, limit]) =>
	[true, false].map(
		(shared) =>
			[`${name} over ${shared ? 'a shared' : 'an unshared'} memory`, base, limit, shared] as const,
	),
)

describe('ForwardWorker', () => {
	it('answers ready to a setup, then a predict with a block reply before each block after the first and its logits', async () => {
		const [, base, limit, layers] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({
			...options,
			runtime: 'kernel',
			host: { size: 1 },
			stop: channel.stop.buffer,
		})
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		channel.port.postMessage({ id: 1, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the predict is answered', () => channel.replies.count === layers + 1)
		const [ready, ...rest] = channel.replies.calls.map(([message]) => message)
		expect(ready).toStrictEqual({ ready: true })
		expect(rest.slice(0, layers - 1)).toStrictEqual(
			Array.from({ length: layers - 1 }, () => ({ id: 1, outcome: 'block' })),
		)
		const answer = rest.at(-1)
		expect(answer).toMatchObject({ id: 1, outcome: 'value' })
		const expected = await lone.predict(TWO)
		expect(
			isRecord(answer) &&
				isUnsharedFloat32Array(answer['value']) &&
				matchesBits(answer['value'], expected),
		).toBe(true)
		channel.port.postMessage({ id: 2, command: 'destroy', input: {} })
		await waitForCondition('the destroy is answered', () => channel.replies.count === layers + 2)
		expect(channel.replies.calls.at(-1)).toStrictEqual([{ id: 2, outcome: 'value' }])
	})

	it('answers a malformed setup with ARGUMENT, and each request after it with DESTROYED', async () => {
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({
			context: {},
			weights: {},
			runtime: 'kernel',
			host: {},
			stop: channel.stop.buffer,
		})
		await waitForCondition('the worker refuses its setup', () => channel.replies.count === 1)
		channel.port.postMessage({ id: 1, command: 'save', input: { rows: 1 } })
		await waitForCondition('the request is refused', () => channel.replies.count === 2)
		const [refusal, fault] = channel.replies.calls.map(([message]) => message)
		expect(refusal).toStrictEqual({ error: { code: 'ARGUMENT', message: expect.any(String) } })
		expect(fault).toMatchObject({ id: 1, outcome: 'fault', error: { code: 'DESTROYED' } })
	})

	it('refuses a request outside the protocol with ARGUMENT, drops one with no id, and stops a forward whose id the stop slot holds with ABORT', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({
			...options,
			runtime: 'kernel',
			host: { size: 1 },
			stop: channel.stop.buffer,
		})
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		channel.port.postMessage({
			id: 1,
			command: 'predict',
			input: { sequence: TWO, past: 0, check: 1 },
		})
		channel.port.postMessage({ command: 'save', input: { rows: 1 } })
		Atomics.store(channel.stop, 0, 3)
		channel.port.postMessage({ id: 3, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the requests are answered', () => channel.replies.count === 4)
		const [, refusal, block, stopped] = channel.replies.calls.map(([message]) => message)
		expect(refusal).toMatchObject({ id: 1, outcome: 'fault', error: { code: 'ARGUMENT' } })
		expect(block).toStrictEqual({ id: 3, outcome: 'block' })
		expect(stopped).toMatchObject({ id: 3, outcome: 'fault', error: { code: 'ABORT' } })
		channel.port.postMessage({ id: 4, command: 'destroy', input: {} })
		await waitForCondition('the destroy is answered', () => channel.replies.count === 5)
		channel.port.postMessage({ id: 5, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition('the predict after it is answered', () => channel.replies.count === 6)
		expect(channel.replies.calls.slice(4)).toStrictEqual([
			[{ id: 4, outcome: 'value' }],
			[{ id: 5, outcome: 'fault', error: { code: 'DESTROYED', message: expect.any(String) } }],
		])
	})

	it('loads an initial adapter from setup, rescales by digest alone without weights, rejects unknown digests with BINDING, and clears to base bits', async () => {
		const [, base, limit, layers] = requireValue(LLAMA, 'the Llama base')
		const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
		const { backbone, options } = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (settled: ForwardOptions) => createKernelForward({ ...settled, executor }),
		})
		onTestFinished(() => backbone.destroy())
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(
					options.context.architecture,
					[
						[0, 'attn_q'],
						[1, 'ffn_gate'],
					],
					{ seed: 19 },
				),
			),
		)
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
			adapter,
		})
		onTestFinished(() => lone.destroy())
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({
			...options,
			runtime: 'kernel',
			host: { size: 1 },
			stop: channel.stop.buffer,
			adapter: adapterToOptions(adapter),
		})
		await waitForCondition('the worker reports ready', () => channel.replies.count === 1)
		expect(channel.replies.calls[0]).toStrictEqual([{ ready: true }])
		channel.port.postMessage({ id: 1, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'initial adapted predict finishes',
			() => channel.replies.count === layers + 1,
		)
		const initialAnswer = channel.replies.calls.at(-1)?.[0]
		const expectedInitial = await lone.predict(TWO)
		expect(
			isRecord(initialAnswer) &&
				isUnsharedFloat32Array(initialAnswer['value']) &&
				matchesBits(initialAnswer['value'], expectedInitial),
		).toBe(true)

		// Rescale using digest + scale only (zero weight bytes on the wire).
		const beforeRescale = channel.replies.count
		channel.port.postMessage({
			id: 2,
			command: 'adapt',
			input: { digest: adapter.digest, scale: 0.5 },
		})
		await waitForCondition(
			'rescale adapt finishes',
			() => channel.replies.count === beforeRescale + 1,
		)
		expect(channel.replies.calls.at(-1)).toStrictEqual([{ id: 2, outcome: 'value' }])
		await requireValue(lone.adapt, 'lone adapt').call(lone, adapter, { scale: 0.5 })
		const beforeHalf = channel.replies.count
		channel.port.postMessage({ id: 3, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'rescaled predict finishes',
			() => channel.replies.count === beforeHalf + layers,
		)
		const halfAnswer = channel.replies.calls.at(-1)?.[0]
		const expectedHalf = await lone.predict(TWO)
		expect(
			isRecord(halfAnswer) &&
				isUnsharedFloat32Array(halfAnswer['value']) &&
				matchesBits(halfAnswer['value'], expectedHalf),
		).toBe(true)
		expect(matchesBits(expectedInitial, expectedHalf)).toBe(false)

		// Unknown digest fails closed with BINDING.
		const beforeBad = channel.replies.count
		channel.port.postMessage({
			id: 4,
			command: 'adapt',
			input: { digest: 'f'.repeat(64), scale: 1 },
		})
		await waitForCondition('mismatched digest fails', () => channel.replies.count === beforeBad + 1)
		expect(channel.replies.calls.at(-1)?.[0]).toMatchObject({
			id: 4,
			outcome: 'fault',
			error: { code: 'BINDING' },
		})

		// Clear returns to exact base bits.
		const beforeClear = channel.replies.count
		channel.port.postMessage({ id: 5, command: 'adapt', input: {} })
		await waitForCondition('clear adapt finishes', () => channel.replies.count === beforeClear + 1)
		await requireValue(lone.adapt, 'lone adapt').call(lone, undefined)
		const beforeBase = channel.replies.count
		channel.port.postMessage({ id: 6, command: 'predict', input: { sequence: TWO, past: 0 } })
		await waitForCondition(
			'cleared predict finishes',
			() => channel.replies.count === beforeBase + layers,
		)
		const clearedAnswer = channel.replies.calls.at(-1)?.[0]
		expect(
			isRecord(clearedAnswer) &&
				isUnsharedFloat32Array(clearedAnswer['value']) &&
				matchesBits(clearedAnswer['value'], await lone.predict(TWO)),
		).toBe(true)

		const beforeDestroy = channel.replies.count
		channel.port.postMessage({ id: 7, command: 'destroy', input: {} })
		await waitForCondition('destroy finishes', () => channel.replies.count === beforeDestroy + 1)
	})
})

describe('createThreadForward', { timeout: 30_000 }, () => {
	it.for(BASES)(
		"embeds, predicts, verifies, and generates on %s to a lone serial backbone's bits and tokens",
		async ([, base, limit]) => {
			const { backbone, forward } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const lone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())
			expect(forward).toBeInstanceOf(PortForward)
			expect(matchesBits(await backbone.embed(ONE, 2), await lone.embed(ONE, 2))).toBe(true)
			expect(matchesBits(await backbone.predict(TWO), await lone.predict(TWO))).toBe(true)
			const round = await requireValue(backbone.verify, 'the verify').call(backbone, [...ONE, 9], 2)
			const alone = await requireValue(lone.verify, 'the lone verify').call(lone, [...ONE, 9], 2)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, alone.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(
				round.states.map((row, index) =>
					matchesBits(row, alone.states[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(await collectGeneration(backbone.generate(ONE, { limit: 4 }))).toStrictEqual(
				await collectGeneration(lone.generate(ONE, { limit: 4 })),
			)
		},
	)

	it.for(BASES)(
		"embeds, predicts, verifies, and generates on %s through a pool of two thread backbones to a lone serial backbone's bits and tokens",
		{ timeout: 30_000 },
		async ([, base, limit]) => {
			const pool = await createBackbonePool({
				create: async () => (await loadThreadBackbone(base, limit)).backbone,
				size: 2,
			})
			onTestFinished(() => pool.destroy())
			const lone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())
			const verify = requireValue(pool.verify, 'the pool verify').bind(pool)
			const [feature, logits, round, first, second] = await Promise.all([
				pool.embed(ONE, 2),
				pool.predict(TWO),
				verify([...ONE, 9], 2),
				collectGeneration(pool.generate(ONE, { limit: 4 })),
				collectGeneration(pool.generate(TWO, { limit: 4 })),
			])
			expect(matchesBits(feature, await lone.embed(ONE, 2))).toBe(true)
			expect(matchesBits(logits, await lone.predict(TWO))).toBe(true)
			const alone = await requireValue(lone.verify, 'the lone verify').call(lone, [...ONE, 9], 2)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, alone.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(first).toStrictEqual(await collectGeneration(lone.generate(ONE, { limit: 4 })))
			expect(second).toStrictEqual(await collectGeneration(lone.generate(TWO, { limit: 4 })))
		},
	)

	it.for(BASES)(
		"prefills, verifies a round, and predicts after it on %s to the serial CPU half's bits",
		async ([, base, limit]) => {
			const thread = await loadThreadBackbone(base, limit)
			onTestFinished(() => thread.backbone.destroy())
			const executor = createSerialExecutor()
			const kernel = await loadRecordedBackbone(base, {
				limit,
				executor,
				forward: async (options) => createKernelForward({ ...options, executor }),
			})
			onTestFinished(() => kernel.backbone.destroy())
			const [left, right] = [thread.forward, kernel.forward]
			const check = passCheck
			const opening = await requireValue(left.prefill, 'the prefill').call(left, {
				sequence: TWO,
				past: 0,
				check,
			})
			const reference = await requireValue(right.prefill, 'the kernel prefill').call(right, {
				sequence: TWO,
				past: 0,
				check,
			})
			expect(matchesBits(opening.logits, reference.logits)).toBe(true)
			expect(
				opening.states.map((row, index) =>
					matchesBits(row, reference.states[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true, true])
			const command = { sequence: [...TWO, 9, 4], past: TWO.length, count: 2, check }
			const round = await requireValue(left.verify, 'the verify').call(left, command)
			const expected = await requireValue(right.verify, 'the kernel verify').call(right, command)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, expected.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			const after = { sequence: [...TWO, 9, 4, 7], past: TWO.length + 2, check }
			expect(matchesBits(await left.predict(after), await right.predict(after))).toBe(true)
		},
	)

	it("restores a round of the tiny Qwen3.5 base on the worker to the serial CPU half's bits", async () => {
		const [, base, limit] = requireValue(HYBRID, 'the hybrid base')
		const thread = await loadThreadBackbone(base, limit)
		onTestFinished(() => thread.backbone.destroy())
		const executor = createSerialExecutor()
		const kernel = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (options) => createKernelForward({ ...options, executor }),
		})
		onTestFinished(() => kernel.backbone.destroy())
		const [left, right] = [thread.forward, kernel.forward]
		const check = passCheck
		await left.predict({ sequence: TWO, past: 0, check })
		await right.predict({ sequence: TWO, past: 0, check })
		const command = { sequence: [...TWO, 9, 4], past: TWO.length, count: 2, check }
		const round = await requireValue(left.verify, 'the verify').call(left, command)
		const state = requireValue(round.state, 'the round state')
		const reference = await requireValue(right.verify, 'the kernel verify').call(right, command)
		const kept = requireValue(reference.state, 'the kernel round state')
		await requireValue(left.restore, 'the restore').call(left, { state, count: 1 })
		await requireValue(right.restore, 'the kernel restore').call(right, { state: kept, count: 1 })
		const after = { sequence: [...TWO, 9, 7], past: TWO.length + 1, check }
		expect(matchesBits(await left.predict(after), await right.predict(after))).toBe(true)
	})

	it("shifts the cache rows of the tiny Llama base on the worker to the serial CPU half's bits", async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const thread = await loadThreadBackbone(base, limit)
		onTestFinished(() => thread.backbone.destroy())
		const executor = createSerialExecutor()
		const kernel = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (options) => createKernelForward({ ...options, executor }),
		})
		onTestFinished(() => kernel.backbone.destroy())
		const [left, right] = [thread.forward, kernel.forward]
		const check = passCheck
		const sequence = [...ONE, ...TWO]
		await left.predict({ sequence, past: 0, check })
		await right.predict({ sequence, past: 0, check })
		const command = { keep: 1, discard: 2, rows: sequence.length }
		await requireValue(left.shift, 'the shift').call(left, command)
		await requireValue(right.shift, 'the kernel shift').call(right, command)
		const after = { sequence: [72, ...TWO, 9], past: 4, check }
		expect(matchesBits(await left.predict(after), await right.predict(after))).toBe(true)
	})

	it("refuses a shift of the tiny Qwen3.5 base on the worker with the serial CPU half's UNSUPPORTED code", async () => {
		const [, base, limit] = requireValue(HYBRID, 'the hybrid base')
		const thread = await loadThreadBackbone(base, limit)
		onTestFinished(() => thread.backbone.destroy())
		const executor = createSerialExecutor()
		const kernel = await loadRecordedBackbone(base, {
			limit,
			executor,
			forward: async (options) => createKernelForward({ ...options, executor }),
		})
		onTestFinished(() => kernel.backbone.destroy())
		const check = passCheck
		const sequence = [...ONE, ...TWO]
		await thread.forward.predict({ sequence, past: 0, check })
		await kernel.forward.predict({ sequence, past: 0, check })
		const command = { keep: 1, discard: 2, rows: sequence.length }
		const expected = await requireValue(kernel.forward.shift, 'the kernel shift')
			.call(kernel.forward, command)
			.catch((error: unknown) => error)
		expect(expected).toMatchObject({ code: 'UNSUPPORTED' })
		expect(isInferError(expected)).toBe(true)
		await expect(
			requireValue(thread.forward.shift, 'the shift').call(thread.forward, command),
		).rejects.toMatchObject({ code: isInferError(expected) ? expected.code : 'none' })
	})

	it(
		"writes a predict's logits into the shared memory while the calling thread blocks",
		{ timeout: BLOCK_TIMEOUT },
		async () => {
			const [, base, limit] = requireValue(LLAMA, 'the Llama base')
			const { backbone, forward, options } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const { architecture } = options.context
			const layout = computeMemoryLayout(architecture, options.context.limit)
			const row = layout.activations + layout.logits
			const view = new Float32Array(options.context.memory.buffer)
			const pending = forward.predict({ sequence: TWO, past: 0, check: () => undefined })
			expect(readWrittenWhileBlocked(view, row, architecture.vocabulary, BLOCK_WAIT)).toBe(true)
			const logits = await pending
			expect(matchesBits(view.slice(row, row + architecture.vocabulary), logits)).toBe(true)
		},
	)

	it(
		'never writes the logits of a predict on the default CPU half while the calling thread blocks',
		{ timeout: BLOCK_TIMEOUT },
		async () => {
			const [, base, limit] = requireValue(LLAMA, 'the Llama base')
			const executor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
			const { backbone, forward, options } = await loadRecordedBackbone(base, {
				limit,
				executor,
				forward: async (settled) => createKernelForward({ ...settled, executor }),
			})
			onTestFinished(() => backbone.destroy())
			const { architecture } = options.context
			const layout = computeMemoryLayout(architecture, options.context.limit)
			const row = layout.activations + layout.logits
			const view = new Float32Array(options.context.memory.buffer)
			const pending = forward.predict({ sequence: TWO, past: 0, check: () => undefined })
			expect(readWrittenWhileBlocked(view, row, architecture.vocabulary, BLOCK_WAIT)).toBe(false)
			expect((await pending).length).toBe(architecture.vocabulary)
		},
	)

	it.for(BASES)(
		"calls a full forward's check once per block plus one on %s",
		async ([, base, limit, layers]) => {
			const { backbone, forward } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const checks = createRecorder<[]>()
			await forward.predict({ sequence: TWO, past: 0, check: checks.handler })
			expect(checks.count).toBe(layers + 1)
		},
	)

	it.for(BASES)(
		'rejects with the error a check throws at a block on %s, and predicts cold bits after it',
		async ([, base, limit]) => {
			const { backbone, forward } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const lone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())
			const checks = createRecorder<[]>()
			const stop = new InferError('The caller stopped the forward.', { code: 'ABORT' })
			const stopped = forward.predict({
				sequence: [...ONE, ...TWO],
				past: 0,
				check: () => {
					checks.handler()
					if (checks.count === 2) throw stop
				},
			})
			await expect(stopped).rejects.toBe(stop)
			const cold = await forward.predict({ sequence: TWO, past: 0, check: () => undefined })
			expect(matchesBits(cold, await lone.predict(TWO))).toBe(true)
		},
	)

	it.for(BASES)(
		"saves and loads a slot through the worker on %s, the caller's copy keeping its arrays",
		async ([, base, limit]) => {
			const { backbone, forward } = await loadThreadBackbone(base, limit)
			onTestFinished(() => backbone.destroy())
			const lone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())
			const check = passCheck
			const save = requireValue(forward.save, 'the save').bind(forward)
			const load = requireValue(forward.load, 'the load').bind(forward)
			await forward.predict({ sequence: TWO, past: 0, check })
			const cache = await save({ rows: TWO.length })
			const arrays = [
				...cache.keys,
				...cache.values,
				...(cache.delta?.windows ?? []),
				...(cache.delta?.matrices ?? []),
			]
			const lengths = arrays.map((array) => array.length)
			await forward.predict({ sequence: ONE, past: 0, check })
			await load({ state: cache })
			expect(arrays.map((array) => array.length)).toStrictEqual(lengths)
			expect(lengths.every((length) => length > 0)).toBe(true)
			const again = await save({ rows: TWO.length })
			const saved = [...cache.keys, ...cache.values]
			expect(
				[...again.keys, ...again.values].map((array, index) =>
					matchesBits(array, saved[index] ?? new Float32Array()),
				),
			).toStrictEqual(saved.map(() => true))
			const next = [...TWO, 9]
			expect(
				matchesBits(
					await forward.predict({ sequence: next, past: TWO.length, check }),
					await lone.predict(next),
				),
			).toBe(true)
		},
	)

	it('rejects with THREAD when its worker exits, and every later command with that error', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone } = await loadThreadBackbone(base, limit, { address: FORWARD_EXITING_ENTRY })
		onTestFinished(() => backbone.destroy())
		const fault = await backbone.predict(TWO).catch((error: unknown) => error)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({ code: 'THREAD', context: { exit: 3 } })
		const settled = createRecorder<[unknown]>()
		backbone.predict(ONE).then(settled.handler, settled.handler)
		await waitForCondition('the predict after the exit settles', () => settled.count === 1, {
			budget: LATCH_WAIT,
		})
		expect(settled.calls).toStrictEqual([[fault]])
	})

	it('rejects with THREAD on a reply outside the protocol, and every later command with that error', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone } = await loadThreadBackbone(base, limit, { address: FORWARD_LOOSE_ENTRY })
		onTestFinished(() => backbone.destroy())
		const fault = await backbone.predict(TWO).catch((error: unknown) => error)
		expect(fault).toMatchObject({
			code: 'THREAD',
			message: expect.stringContaining('outside its protocol'),
		})
		await expect(backbone.predict(ONE)).rejects.toBe(fault)
	})

	it('destroys a pooled backbone whose worker exits, and creates another that predicts its bits', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const addresses = [FORWARD_EXITING_ENTRY, FORWARD_ENTRY].values()
		const created = createRecorder<[address: string]>()
		const pool = await createBackbonePool({
			create: async () => {
				const address = requireValue(addresses.next().value, 'an address')
				created.handler(address)
				return (await loadThreadBackbone(base, limit, { address })).backbone
			},
			size: 1,
		})
		onTestFinished(() => pool.destroy())
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		await expect(pool.predict(TWO)).rejects.toMatchObject({ code: 'THREAD' })
		expect(matchesBits(await pool.predict(TWO), await lone.predict(TWO))).toBe(true)
		expect(created.calls).toStrictEqual([[FORWARD_EXITING_ENTRY], [FORWARD_ENTRY]])
	})

	it('rejects every command after destroy with DESTROYED, and a second destroy does nothing', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, forward } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		await forward.destroy()
		await forward.destroy()
		const check = passCheck
		await expect(forward.predict({ sequence: TWO, past: 0, check })).rejects.toMatchObject({
			code: 'DESTROYED',
		})
		await expect(
			requireValue(forward.save, 'the save').call(forward, { rows: 1 }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(backbone.predict(TWO)).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('runs its forwards on a host of the size it was given, the kernel workers of its worker', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone } = await loadRecordedBackbone(base, {
			limit,
			executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
			forward: bindThreadForward({ host: { size: 3 } }),
		})
		onTestFinished(() => backbone.destroy())
		const lone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => lone.destroy())
		expect(matchesBits(await backbone.predict(TWO), await lone.predict(TWO))).toBe(true)
	})

	it.for(BASES)(
		'matches KernelForward bit for bit on %s across predict, embed, verify, prefill, restore, save, load, and adapt lifecycle',
		async ([name, base, limit]) => {
			const unadapted = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => unadapted.destroy())
			const architecture = unadapted.architecture
			const isHybrid = architecture.family === 'qwen35'
			const specsA: ReadonlyArray<readonly [number, AdapterTarget]> = isHybrid
				? [
						[0, 'attn_qkv'],
						[0, 'attn_gate'],
						[0, 'ssm_beta'],
						[0, 'ssm_alpha'],
						[0, 'ssm_out'],
						[0, 'ffn_gate'],
						[3, 'attn_q'],
						[3, 'attn_output'],
					]
				: [
						[0, 'attn_q'],
						[0, 'attn_k'],
						[0, 'attn_v'],
						[0, 'attn_output'],
						[1, 'ffn_gate'],
						[1, 'ffn_up'],
						[2, 'ffn_down'],
					]
			const specsB: ReadonlyArray<readonly [number, AdapterTarget]> = isHybrid
				? [
						[1, 'attn_qkv'],
						[1, 'ssm_out'],
						[3, 'ffn_down'],
					]
				: [
						[0, 'attn_v'],
						[2, 'ffn_up'],
					]
			const adapterA = await createAdapter(
				new MemorySource(buildTinyAdapterGGUF(architecture, specsA, { seed: 23 })),
			)
			const adapterB = await createAdapter(
				new MemorySource(buildTinyAdapterGGUF(architecture, specsB, { seed: 41 })),
			)
			const baseLogits = await unadapted.predict(TWO)

			// 1. Initial options.adapter parity across predict, embed, verify, prefill, restore, save/load.
			const thread = await loadThreadBackbone(base, limit, { adapter: adapterA })
			onTestFinished(() => thread.backbone.destroy())
			const executor = createSerialExecutor()
			const kernel = await loadRecordedBackbone(base, {
				limit,
				executor,
				adapter: adapterA,
				forward: async (options) => createKernelForward({ ...options, executor }),
			})
			onTestFinished(() => kernel.backbone.destroy())
			const [left, right] = [thread.forward, kernel.forward]
			const check = passCheck

			const adaptedLogits = await left.predict({ sequence: TWO, past: 0, check })
			expect(
				matchesBits(adaptedLogits, await right.predict({ sequence: TWO, past: 0, check })),
			).toBe(true)
			expect(matchesBits(adaptedLogits, baseLogits), `${name} adapter shifted logits`).toBe(false)
			expect(
				matchesBits(
					await left.embed({ tokens: ONE, depth: 2, check }),
					await right.embed({ tokens: ONE, depth: 2, check }),
				),
			).toBe(true)

			const opening = await requireValue(left.prefill, 'thread prefill').call(left, {
				sequence: TWO,
				past: 0,
				check,
			})
			const reference = await requireValue(right.prefill, 'kernel prefill').call(right, {
				sequence: TWO,
				past: 0,
				check,
			})
			expect(matchesBits(opening.logits, reference.logits)).toBe(true)
			expect(
				opening.states.map((row, index) =>
					matchesBits(row, reference.states[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true, true])

			const verifyCommand = { sequence: [...TWO, 9, 4], past: TWO.length, count: 2, check }
			const round = await requireValue(left.verify, 'thread verify').call(left, verifyCommand)
			const expectedRound = await requireValue(right.verify, 'kernel verify').call(
				right,
				verifyCommand,
			)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, expectedRound.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])

			// Save/load parity under active adapter.
			await left.predict({ sequence: TWO, past: 0, check })
			await right.predict({ sequence: TWO, past: 0, check })
			const savedLeft = await requireValue(left.save, 'thread save').call(left, {
				rows: TWO.length,
			})
			const savedRight = await requireValue(right.save, 'kernel save').call(right, {
				rows: TWO.length,
			})
			await left.predict({ sequence: ONE, past: 0, check })
			await right.predict({ sequence: ONE, past: 0, check })
			await requireValue(left.load, 'thread load').call(left, { state: savedLeft })
			await requireValue(right.load, 'kernel load').call(right, { state: savedRight })
			const nextStep = { sequence: [...TWO, 9], past: TWO.length, check }
			expect(matchesBits(await left.predict(nextStep), await right.predict(nextStep))).toBe(true)

			// 2. Rescale (scale = 0.5) and zero-scale (scale = 0 matches unadapted base bit-for-bit).
			const leftAdapt = requireValue(left.adapt, 'thread adapt').bind(left)
			const rightAdapt = requireValue(right.adapt, 'kernel adapt').bind(right)
			await leftAdapt({ adapter: adapterA, scale: 0.5 })
			await rightAdapt({ adapter: adapterA, scale: 0.5 })
			expect(
				matchesBits(
					await left.predict({ sequence: TWO, past: 0, check }),
					await right.predict({ sequence: TWO, past: 0, check }),
				),
			).toBe(true)

			await leftAdapt({ adapter: adapterA, scale: 0 })
			await rightAdapt({ adapter: adapterA, scale: 0 })
			const zeroLogits = await left.predict({ sequence: TWO, past: 0, check })
			expect(matchesBits(zeroLogits, baseLogits)).toBe(true)
			expect(matchesBits(zeroLogits, await right.predict({ sequence: TWO, past: 0, check }))).toBe(
				true,
			)

			// 3. Swap to adapterB, then clear to undefined.
			await leftAdapt({ adapter: adapterB })
			await rightAdapt({ adapter: adapterB })
			const swappedLogits = await left.predict({ sequence: TWO, past: 0, check })
			expect(
				matchesBits(swappedLogits, await right.predict({ sequence: TWO, past: 0, check })),
			).toBe(true)
			expect(matchesBits(swappedLogits, adaptedLogits)).toBe(false)

			await leftAdapt({})
			await rightAdapt({})
			expect(matchesBits(await left.predict({ sequence: TWO, past: 0, check }), baseLogits)).toBe(
				true,
			)
		},
	)

	it('transfers zero weight bytes when rescaling an already-active adapter digest and refuses mismatched adapters with BINDING', async () => {
		const [, base, limit] = requireValue(LLAMA, 'the Llama base')
		const { backbone, options } = await loadThreadBackbone(base, limit)
		onTestFinished(() => backbone.destroy())
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(
					options.context.architecture,
					[
						[0, 'attn_q'],
						[1, 'ffn_up'],
					],
					{ seed: 31 },
				),
			),
		)
		const recorded = await createRecordedThreadForward({ ...options, adapter })
		onTestFinished(() => recorded.forward.destroy())
		// Setup message carried the initial adapter once; rescaling sends digest + scale only.
		const before = recorded.posted.count
		await recorded.forward.adapt({ adapter, scale: 0.25 })
		const rescaleMessage = recorded.posted.calls[before]?.[0]
		expect(isRecord(rescaleMessage)).toBe(true)
		expect(rescaleMessage).toStrictEqual({
			id: 1,
			command: 'adapt',
			input: { digest: adapter.digest, scale: 0.25 },
		})

		// A mismatched adapter fails with BINDING without disturbing the active digest.
		const validPair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 9)
		const wrongShape = new Adapter({
			digest: 'e'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				{
					...validPair,
					columns: validPair.columns + 2,
					down: new Float32Array(validPair.rank * (validPair.columns + 2)),
				},
			],
		})
		await expect(recorded.forward.adapt({ adapter: wrongShape })).rejects.toMatchObject({
			code: 'BINDING',
		})

		// Non-finite scale is refused before posting to the worker.
		const beforeBadScale = recorded.posted.count
		await expect(
			recorded.forward.adapt({ adapter, scale: Number.POSITIVE_INFINITY }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(recorded.posted.count).toBe(beforeBadScale)

		// Rescaling the original active adapter still sends zero weight bytes after the rejected swap.
		const beforeSecondRescale = recorded.posted.count
		await recorded.forward.adapt({ adapter, scale: 0.75 })
		expect(recorded.posted.calls[beforeSecondRescale]?.[0]).toStrictEqual({
			id: 3,
			command: 'adapt',
			input: { digest: adapter.digest, scale: 0.75 },
		})

		// Clearing sends an empty input; re-attaching afterwards sends the full descriptor again.
		const beforeClear = recorded.posted.count
		await recorded.forward.adapt({})
		expect(recorded.posted.calls[beforeClear]?.[0]).toStrictEqual({
			id: 4,
			command: 'adapt',
			input: {},
		})
		const beforeReattach = recorded.posted.count
		await recorded.forward.adapt({ adapter, scale: 1 })
		expect(recorded.posted.calls[beforeReattach]?.[0]).toMatchObject({
			id: 5,
			command: 'adapt',
			input: { adapter: { digest: adapter.digest }, scale: 1 },
		})
	})

	it('matches KernelForward bit for bit on restore over an adapted hybrid Qwen3.5 base', async () => {
		const [, base, limit] = requireValue(buildForwardBases()[1], 'the hybrid base')
		const unadapted = await loadThreadBackbone(base, limit)
		const architecture = unadapted.backbone.architecture
		await unadapted.backbone.destroy()
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(
					architecture,
					[
						[0, 'attn_qkv'],
						[0, 'ssm_out'],
					],
					{ seed: 31 },
				),
			),
		)
		const thread = await loadThreadBackbone(base, limit, { adapter })
		onTestFinished(() => thread.backbone.destroy())
		const executor = createSerialExecutor()
		const kernel = await loadRecordedBackbone(base, {
			limit,
			executor,
			adapter,
			forward: async (options) => createKernelForward({ ...options, executor }),
		})
		onTestFinished(() => kernel.backbone.destroy())
		const [left, right] = [thread.forward, kernel.forward]
		const check = passCheck
		await requireValue(left.prefill, 'thread prefill').call(left, {
			sequence: TWO,
			past: 0,
			check,
		})
		await requireValue(right.prefill, 'kernel prefill').call(right, {
			sequence: TWO,
			past: 0,
			check,
		})
		const verifyCommand = { sequence: [...TWO, 9, 4], past: TWO.length, count: 2, check }
		const round = await requireValue(left.verify, 'thread verify').call(left, verifyCommand)
		const expectedRound = await requireValue(right.verify, 'kernel verify').call(
			right,
			verifyCommand,
		)
		await requireValue(left.restore, 'thread restore').call(left, {
			state: requireValue(round.state, 'thread delta state'),
			count: 1,
		})
		await requireValue(right.restore, 'kernel restore').call(right, {
			state: requireValue(expectedRound.state, 'kernel delta state'),
			count: 1,
		})
		const resumed = { sequence: [...TWO, 9, 7], past: TWO.length + 1, check }
		expect(matchesBits(await left.predict(resumed), await right.predict(resumed))).toBe(true)
	})

	it('matches KernelForward bit for bit on score, prefixes, and section across worker boundaries', async () => {
		const [, base, limit] = requireValue(buildForwardBases()[0], 'the Llama base')
		const thread = await loadThreadBackbone(base, limit)
		onTestFinished(() => thread.backbone.destroy())
		const kernel = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit,
		})
		onTestFinished(() => kernel.destroy())
		const sequence = [1, 2, 3, 4, 5]
		const threadScore = await requireValue(thread.backbone.score).call(thread.backbone, sequence, {
			prompt: 2,
		})
		const kernelScore = await requireValue(kernel.score).call(kernel, sequence, { prompt: 2 })
		expect(threadScore.count).toBe(kernelScore.count)
		expect(threadScore.loss).toBe(kernelScore.loss)
		expect(matchesBits(threadScore.logprobs, kernelScore.logprobs)).toBe(true)

		const tokens = Uint32Array.of(1, 2, 3, 4)
		const threadPrefixes = await requireValue(thread.backbone.prefixes).call(
			thread.backbone,
			tokens,
			{ depth: 1 },
		)
		const kernelPrefixes = await requireValue(kernel.prefixes).call(kernel, tokens, { depth: 1 })
		expect(matchesBits(threadPrefixes, kernelPrefixes)).toBe(true)
	})

	it.for(SETUPS)(
		'selects the top 1 and top 4 candidates on %s to the serial CPU half bits',
		async ([, base, limit, shared]) => {
			const pair = await loadForwardPair(base, limit, shared)
			onTestFinished(() => pair.destroy())
			const logits = await pair.kernel.predict({ sequence: TWO, past: 0, check: passCheck })
			for (const count of [1, 4]) {
				const selected = await pair.thread.select({
					sequence: TWO,
					past: 0,
					limit: count,
					check: passCheck,
				})
				const expectedIds = computeTopK(logits, count)
				const expectedLogits = Float32Array.from(expectedIds, (id) => logits[id] ?? Number.NaN)
				expect(selected.ids.length).toBe(count)
				expect(Array.from(selected.ids)).toStrictEqual(Array.from(expectedIds))
				expect(matchesBits(selected.logits, expectedLogits)).toBe(true)
			}
		},
	)

	it.for(SETUPS)(
		'advances four greedy tokens on %s to the serial CPU half bits',
		async ([, base, limit, shared]) => {
			const pair = await loadForwardPair(base, limit, shared)
			onTestFinished(() => pair.destroy())
			const decoded = await pair.thread.advance({
				sequence: TWO,
				past: 0,
				count: 4,
				check: passCheck,
			})
			const running = [...TWO]
			const expectedIds: number[] = []
			const expectedLogits: number[] = []
			for (const past of [0, TWO.length, TWO.length + 1, TWO.length + 2]) {
				const row = await pair.kernel.predict({ sequence: running, past, check: passCheck })
				const [winner = 0] = computeTopK(row, 1)
				expectedIds.push(winner)
				running.push(winner)
				expectedLogits.push(row[winner] ?? Number.NaN)
			}
			expect(decoded.ids.length).toBe(4)
			expect(Array.from(decoded.ids)).toStrictEqual(expectedIds)
			expect(matchesBits(decoded.logits, Float32Array.from(expectedLogits))).toBe(true)
		},
	)

	it.for(SETUPS)(
		'verifies a round with selection 4 over %s to the serial CPU half bits',
		async ([, base, limit, shared]) => {
			const pair = await loadForwardPair(base, limit, shared)
			onTestFinished(() => pair.destroy())
			const check = passCheck
			const verify = requireValue(pair.thread.verify, 'the verify').bind(pair.thread)
			await pair.thread.predict({ sequence: TWO, past: 0, check })
			await pair.kernel.predict({ sequence: TWO, past: 0, check })
			const plainCommand = { sequence: [...TWO, 9, 4], past: TWO.length, count: 2, check }
			const command = { ...plainCommand, selection: 4 }
			const { vocabulary } = pair.options.context.architecture
			const saved = await pair.kernel.save({ rows: TWO.length })
			const plain = await pair.kernel.verify(plainCommand)
			await pair.kernel.load({ state: saved })
			const round = await verify(command)
			const expected = await pair.kernel.verify(command)
			const selections = requireValue(round.selections, 'the thread selections')
			const expectedSelections = requireValue(expected.selections, 'the kernel selections')
			const fullSelections = plain.logits.map((row) => {
				const ids = computeTopK(row, 4)
				return { ids, logits: Float32Array.from(ids, (id) => row[id] ?? 0) }
			})
			expect(plain.selections).toBeUndefined()
			expect(plain.logits.map((row) => row.length)).toStrictEqual([vocabulary, vocabulary])
			expect(selections.map((row) => Array.from(row.ids))).toStrictEqual(
				expectedSelections.map((row) => Array.from(row.ids)),
			)
			expect(selections.map((row) => Array.from(row.ids))).toStrictEqual(
				fullSelections.map((row) => Array.from(row.ids)),
			)
			expect(
				selections.map((row, index) =>
					matchesBits(row.logits, expectedSelections[index]?.logits ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(
				selections.map((row, index) =>
					matchesBits(row.logits, fullSelections[index]?.logits ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(round.logits.map((row) => row.length)).toStrictEqual([0, 0])
			expect(expected.logits.map((row) => row.length)).toStrictEqual([0, 0])
			expect(
				round.states.map((row, index) =>
					matchesBits(row, expected.states[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
		},
	)

	it.for(SETUPS)(
		'batches multi-span paged KV and delta state on %s to the serial CPU half bits',
		async ([, base, limit, shared]) => {
			const pair = await loadForwardPair(base, limit, shared)
			onTestFinished(() => pair.destroy())
			const { architecture } = pair.options.context
			const threadA = buildBatchSlot(architecture, 1)
			const threadB = buildBatchSlot(architecture, 2)
			const kernelA = buildBatchSlot(architecture, 1)
			const kernelB = buildBatchSlot(architecture, 2)
			const steps = [
				[
					{ thread: threadA, kernel: kernelA, entries: [1, 2, 3, 4], past: 0 },
					{ thread: threadB, kernel: kernelB, entries: [5, 6, 7, 8], past: 0 },
				],
				[{ thread: threadA, kernel: kernelA, entries: [9], past: 4 }],
				[
					{ thread: threadA, kernel: kernelA, entries: [7], past: 5 },
					{ thread: threadB, kernel: kernelB, entries: [10], past: 4 },
				],
			]
			for (const step of steps) {
				const got = await pair.thread.batch({
					spans: step.map(({ thread, entries, past }) => buildBatchSpan(thread, { entries, past })),
					check: passCheck,
				})
				const want = await pair.kernel.batch({
					spans: step.map(({ kernel, entries, past }) => buildBatchSpan(kernel, { entries, past })),
					check: passCheck,
				})
				expect(
					got.logits.map((row, index) =>
						matchesBits(row, want.logits[index] ?? new Float32Array()),
					),
				).toStrictEqual(step.map(() => true))
				expect([threadA, threadB].map((slot) => new Uint8Array(slot.page.buffer))).toStrictEqual(
					[kernelA, kernelB].map((slot) => new Uint8Array(slot.page.buffer)),
				)
				expect([threadA, threadB].map((slot) => slot.delta)).toStrictEqual(
					[kernelA, kernelB].map((slot) => slot.delta),
				)
			}
			const pick = { entries: [3], past: 6, selection: 4 }
			const gotPick = await pair.thread.batch({
				spans: [buildBatchSpan(threadA, pick)],
				check: passCheck,
			})
			const wantPick = await pair.kernel.batch({
				spans: [buildBatchSpan(kernelA, pick)],
				check: passCheck,
			})
			const gotSelection = requireValue(gotPick.selections?.[0], 'the thread selection')
			const wantSelection = requireValue(wantPick.selections?.[0], 'the kernel selection')
			expect(gotPick.logits.map((row) => row.length)).toStrictEqual([0])
			expect(wantPick.logits.map((row) => row.length)).toStrictEqual([0])
			expect(gotSelection.ids.length).toBe(4)
			expect(Array.from(gotSelection.ids)).toStrictEqual(Array.from(wantSelection.ids))
			expect(matchesBits(gotSelection.logits, wantSelection.logits)).toBe(true)
		},
	)

	it('matches KernelForward bit for bit on adapt and section over a granitemoe base', async () => {
		const base = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const pair = await loadForwardPair(base, 16)
		onTestFinished(() => pair.destroy())
		const command = { sequence: [1, 4, 7, 11], past: 0, check: passCheck }
		const baseline = await pair.kernel.predict(command)
		expect(matchesBits(await pair.thread.predict(command), baseline)).toBe(true)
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
		const adapt = requireValue(pair.thread.adapt, 'the adapt').bind(pair.thread)
		await adapt({ adapter })
		await pair.kernel.adapt({ adapter })
		const adapted = await pair.thread.predict(command)
		expect(matchesBits(adapted, await pair.kernel.predict(command))).toBe(true)
		expect(matchesBits(adapted, baseline)).toBe(false)
		await adapt({ adapter, scale: 0.5 })
		await pair.kernel.adapt({ adapter, scale: 0.5 })
		expect(
			matchesBits(await pair.thread.predict(command), await pair.kernel.predict(command)),
		).toBe(true)
		await adapt({})
		await pair.kernel.adapt({})
		expect(matchesBits(await pair.thread.predict(command), baseline)).toBe(true)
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
					values: Float32Array.from({ length: 4 * 32 * 16 }, (_, i) => ((i % 9) - 4) * 0.02),
				},
			],
		})
		const section = requireValue(pair.thread.section, 'the section').bind(pair.thread)
		await section({ patch })
		await pair.kernel.section({ patch })
		const patched = await pair.thread.predict(command)
		expect(matchesBits(patched, await pair.kernel.predict(command))).toBe(true)
		expect(matchesBits(patched, baseline)).toBe(false)
		await section({})
		await pair.kernel.section({})
		expect(matchesBits(await pair.thread.predict(command), baseline)).toBe(true)
	})

	it.for(BASES)(
		'predicts and embeds over an unshared memory on %s to the serial CPU half bits',
		async ([, base, limit]) => {
			const pair = await loadForwardPair(base, limit, false)
			onTestFinished(() => pair.destroy())
			expect(pair.options.context.memory.buffer).not.toBeInstanceOf(SharedArrayBuffer)
			const check = passCheck
			const predict = { sequence: TWO, past: 0, check }
			expect(
				matchesBits(await pair.thread.predict(predict), await pair.kernel.predict(predict)),
			).toBe(true)
			const embed = { tokens: ONE, depth: 2, check }
			expect(matchesBits(await pair.thread.embed(embed), await pair.kernel.embed(embed))).toBe(true)
		},
	)

	it.for(BASES)(
		'rejects with the error a check throws at a block over an unshared memory on %s, and predicts cold bits after it',
		async ([, base, limit]) => {
			const pair = await loadForwardPair(base, limit, false)
			onTestFinished(() => pair.destroy())
			const checks = createRecorder<[]>()
			const stop = new InferError('The caller stopped the forward.', { code: 'ABORT' })
			const stopped = pair.thread.predict({
				sequence: [...ONE, ...TWO],
				past: 0,
				check: () => {
					checks.handler()
					if (checks.count === 2) throw stop
				},
			})
			await expect(stopped).rejects.toBe(stop)
			const cold = { sequence: TWO, past: 0, check: passCheck }
			expect(matchesBits(await pair.thread.predict(cold), await pair.kernel.predict(cold))).toBe(
				true,
			)
		},
	)

	it.for(BASES)(
		"shares one SharedArrayBuffer weight allocation across two pooled thread forward server slots on %s to a lone serial backbone's bits",
		async ([, base, limit]) => {
			const shared = await createSharedWeights(new MemorySource(base), { slots: 2, limit })
			expect(shared.memory.buffer).toBeInstanceOf(SharedArrayBuffer)
			const pool = await createBackbonePool({
				size: 2,
				create: async (slot = 0) =>
					createSharedBackbone(shared, {
						slot,
						executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
						strict: true,
						forward: bindThreadForward({ host: { size: 1 } }),
					}),
			})
			onTestFinished(() => pool.destroy())
			const lone = await createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())
			const verify = requireValue(pool.verify, 'shared thread pool verify').bind(pool)
			const [feature, logits, round, first, second] = await Promise.all([
				pool.embed(ONE, 2),
				pool.predict(TWO),
				verify([...ONE, 9], 2),
				collectGeneration(pool.generate(ONE, { limit: 4 })),
				collectGeneration(pool.generate(TWO, { limit: 4 })),
			])
			expect(matchesBits(feature, await lone.embed(ONE, 2))).toBe(true)
			expect(matchesBits(logits, await lone.predict(TWO))).toBe(true)
			const alone = await requireValue(lone.verify, 'lone verify').call(lone, [...ONE, 9], 2)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, alone.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(first).toStrictEqual(await collectGeneration(lone.generate(ONE, { limit: 4 })))
			expect(second).toStrictEqual(await collectGeneration(lone.generate(TWO, { limit: 4 })))
		},
	)
})
