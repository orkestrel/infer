import type { AdapterTarget } from '@src/core'
import { isRecord } from '@orkestrel/contract'
import { createRecorder, requireValue, waitForCondition } from '@orkestrel/test'
import {
	Adapter,
	computeMemoryLayout,
	createAdapter,
	createBackbone,
	createBackbonePool,
	createKernelForward,
	createSerialExecutor,
	createSharedBackbone,
	createSharedWeights,
	createThreadExecutor,
	isLearnError,
	LearnError,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost, ThreadForward } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildTinyAdapterGGUF,
	collectGeneration,
	matchesBits,
	TINY_ARCHITECTURE,
} from '../../../setup.js'
import {
	bindThreadForward,
	buildForwardBases,
	createRecordedThreadForward,
	FORWARD_ENTRY,
	FORWARD_EXITING_ENTRY,
	FORWARD_LOOSE_ENTRY,
	loadRecordedBackbone,
	loadThreadBackbone,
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

describe('ThreadForward', () => {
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
			expect(forward).toBeInstanceOf(ThreadForward)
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
		expect(isLearnError(expected)).toBe(true)
		await expect(
			requireValue(thread.forward.shift, 'the shift').call(thread.forward, command),
		).rejects.toMatchObject({ code: isLearnError(expected) ? expected.code : 'none' })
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
			const stop = new LearnError('The caller stopped the forward.', { code: 'ABORT' })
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
		expect(isLearnError(fault)).toBe(true)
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

	it.for(BASES)(
		"shares one SharedArrayBuffer weight allocation across two pooled ThreadForward server slots on %s to a lone serial backbone's bits",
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
