import type { LeaseEvent } from '../../../setup.js'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	Backbone,
	BackbonePool,
	computeContextRound,
	computeSharedPoolLayout,
	createAdapter,
	createBackbone,
	createBackbonePool,
	createSerialExecutor,
	createSharedBackbone,
	createSharedWeights,
	isInferError,
	InferError,
	KernelForward,
	MEMORY_ALIGNMENT,
	MemorySource,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyAdapterGGUF,
	buildTinyBase,
	buildTinyHybridBase,
	collectGeneration,
	createBackboneOptions,
	createRecordingExecutor,
	createRecordingForward,
	createRoundOptions,
	createTracedBackbone,
	matchesBits,
	matchesConcurrentMembers,
	matchesSharedLease,
	pickKernelForwardOptions,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const ONE: readonly number[] = [72, 101, 108]
const TWO: readonly number[] = [263, 0, 5]
// Long enough for a lease that a released wait must reach, and short beside a tiny generation.
const LEASE_WAIT = 2000

describe('BackbonePool', () => {
	it("leases two concurrent generations to two backbones, never one backbone to both, and each draws a lone backbone's tokens", async () => {
		const events = createRecorder<LeaseEvent>()
		const pool = await createBackbonePool({
			create: async () =>
				createTracedBackbone(new Backbone(await createBackboneOptions(BASE, 16)), events),
			size: 2,
		})
		onTestFinished(() => pool.destroy())
		const lone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => lone.destroy())
		const held = pool.generate(ONE, { limit: 4 })
		const opened = await held.next()
		// The first generation holds its lease while it waits for its caller, so the second needs
		// another backbone within the wait.
		const [second] = await collectGeneration(
			pool.generate(TWO, { limit: 4 }, AbortSignal.timeout(LEASE_WAIT)),
		)
		const [rest] = await collectGeneration(held)
		const first = [opened.value, ...rest]
		expect(first).toStrictEqual((await collectGeneration(lone.generate(ONE, { limit: 4 })))[0])
		expect(second).toStrictEqual((await collectGeneration(lone.generate(TWO, { limit: 4 })))[0])
		expect(matchesSharedLease(events.calls)).toBe(false)
		expect(matchesConcurrentMembers(events.calls)).toBe(true)
		expect(new Set(events.calls.map(([, member]) => member)).size).toBe(2)
	})

	it('releases the lease of a generation its signal aborts, so the next generation leases that backbone within its wait', async () => {
		const events = createRecorder<LeaseEvent>()
		const pool = await createBackbonePool({
			create: async () =>
				createTracedBackbone(new Backbone(await createBackboneOptions(BASE, 16)), events),
			size: 1,
		})
		onTestFinished(() => pool.destroy())
		const lone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => lone.destroy())
		const controller = new AbortController()
		const aborted = pool.generate(ONE, { limit: 4 }, controller.signal)
		await aborted.next()
		controller.abort()
		await expect(aborted.next()).rejects.toMatchObject({ code: 'ABORT' })
		const [tokens] = await collectGeneration(
			pool.generate(TWO, { limit: 4 }, AbortSignal.timeout(LEASE_WAIT)),
		)
		expect(tokens).toStrictEqual((await collectGeneration(lone.generate(TWO, { limit: 4 })))[0])
		expect(new Set(events.calls.map(([, member]) => member)).size).toBe(1)
	})

	it('destroys a backbone whose call failed with THREAD rather than releasing it, and creates another for the next call', async () => {
		const events = createRecorder<LeaseEvent>()
		const created = createRecorder<readonly []>()
		const options = await createBackboneOptions(BASE, 16)
		// The first backbone's executor reports a worker fault at its second multiply.
		const executor = createRecordingExecutor(options.executor, (count) => {
			if (count === 2) {
				throw new InferError('Worker thread 0 failed.', { code: 'THREAD', context: { worker: 0 } })
			}
		})
		const faulty = createTracedBackbone(
			new Backbone({ ...options, executor: executor.executor }),
			events,
		)
		const pool = new BackbonePool(faulty, {
			create: async () => {
				created.handler()
				return createTracedBackbone(new Backbone(await createBackboneOptions(BASE, 16)), events)
			},
			size: 1,
		})
		onTestFinished(() => pool.destroy())
		const lone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => lone.destroy())
		const fault = await collectGeneration(pool.generate(ONE, { limit: 2 })).catch(
			(caught: unknown) => caught,
		)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({ code: 'THREAD' })
		const [tokens] = await collectGeneration(
			pool.generate(ONE, { limit: 2 }, AbortSignal.timeout(LEASE_WAIT)),
		)
		expect(tokens).toStrictEqual((await collectGeneration(lone.generate(ONE, { limit: 2 })))[0])
		expect(created.count).toBe(1)
		const members = Array.from(new Set(events.calls.map(([, member]) => member)))
		expect(members).toHaveLength(2)
		expect(events.calls.filter(([event]) => event === 'destroy')).toStrictEqual([
			['destroy', members[0]],
		])
	})

	it("embeds, predicts, and verifies on a leased backbone to a lone backbone's bits", async () => {
		const pool = await createBackbonePool({
			create: async () => new Backbone(await createRoundOptions(BASE, 16)),
			size: 2,
		})
		onTestFinished(() => pool.destroy())
		const lone = new Backbone(await createRoundOptions(BASE, 16))
		onTestFinished(() => lone.destroy())
		const verify = requireValue(pool.verify, 'the pool verify').bind(pool)
		const [feature, logits, round] = await Promise.all([
			pool.embed(ONE, 2),
			pool.predict(TWO),
			verify([...ONE, 9], 2),
		])
		expect(matchesBits(feature, await lone.embed(ONE, 2))).toBe(true)
		expect(matchesBits(logits, await lone.predict(TWO))).toBe(true)
		const alone = await requireValue(lone.verify, 'the lone verify').call(lone, [...ONE, 9], 2)
		expect(
			round.logits.map((row, index) => matchesBits(row, alone.logits[index] ?? new Float32Array())),
		).toStrictEqual([true, true])
		expect([pool.digest, pool.strict, pool.limit]).toStrictEqual([
			lone.digest,
			lone.strict,
			lone.limit,
		])
	})

	it('hands a prefix list to the backbone it leases, which keeps a snapshot at each count and loads the longest for the next step', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const pool = await createBackbonePool({
			create: async () => new Backbone({ ...options, forward: recording.forward, prefixes: 2 }),
			size: 1,
		})
		onTestFinished(() => pool.destroy())
		const lone = new Backbone(await createBackboneOptions(HYBRID, 32))
		onTestFinished(() => lone.destroy())
		const head = [72, 101, 108, 108, 111, 33]
		const one = [...head, 10, 11, 12, 40, 41]
		const two = [...head, 10, 11, 12, 50, 60, 70, 40, 41]
		const [first] = await collectGeneration(pool.generate(one, { limit: 1, prefix: [6, 9] }))
		const [second] = await collectGeneration(pool.generate(two, { limit: 1, prefix: [6, 12] }))
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
			['load', 9],
			['predict', 9],
			['save', 12],
			['predict', 12],
		])
		expect([first, second]).toStrictEqual([
			(await collectGeneration(lone.generate(one, { limit: 1 })))[0],
			(await collectGeneration(lone.generate(two, { limit: 1 })))[0],
		])
	})

	it.each([[-1], [1.5], [Number.NaN], [[4, -1]], [[1.5]], [[Number.NaN]]])(
		'refuses a generation prefix of %j with ARGUMENT and the value as its context, and releases the lease',
		async (value) => {
			const pool = await createBackbonePool({
				create: async () => new Backbone(await createBackboneOptions(BASE, 16)),
				size: 1,
			})
			onTestFinished(() => pool.destroy())
			const refusal = await pool
				.generate(ONE, { prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
				context: { prefix: value },
			})
			const [tokens] = await collectGeneration(
				pool.generate(ONE, { limit: 2 }, AbortSignal.timeout(LEASE_WAIT)),
			)
			expect(tokens).toHaveLength(2)
		},
	)

	it('refuses a created backbone of another base with BINDING and destroys it, refuses a size that is no positive integer with ARGUMENT before it loads, and rejects every call after destroy with DESTROYED', async () => {
		const events = createRecorder<LeaseEvent>()
		const created = createRecorder<readonly []>()
		const first = new Backbone(await createBackboneOptions(BASE, 16))
		const pool = new BackbonePool(first, {
			create: async () =>
				createTracedBackbone(
					new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)),
					events,
				),
			size: 2,
		})
		const held = pool.generate(ONE, { limit: 2 })
		await held.next()
		await expect(pool.predict(TWO)).rejects.toMatchObject({ code: 'BINDING' })
		expect(events.calls.map(([event]) => event)).toStrictEqual(['destroy'])
		await held.return({ reason: 'limit' })
		await expect(
			createBackbonePool({
				create: async () => {
					created.handler()
					return first
				},
				size: 0,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('size') })
		expect(created.count).toBe(0)
		await pool.destroy()
		await expect(pool.predict(TWO)).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(pool.generate(ONE).next()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(first.predict(TWO)).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('admits pooled members with matching adapter digest and scale, and refuses mismatched digest or scale with BINDING while destroying the mismatch', async () => {
		const probeOptions = await createBackboneOptions(BASE, 16)
		const adapterA = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(probeOptions.context.architecture, [[0, 'attn_q']], {
					base: probeOptions.digest,
					seed: 19,
				}),
			),
		)
		const adapterB = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(probeOptions.context.architecture, [[0, 'attn_k']], {
					base: probeOptions.digest,
					seed: 37,
				}),
			),
		)
		await probeOptions.executor.destroy()

		const matching = await createBackbonePool({
			create: async () =>
				new Backbone({ ...(await createBackboneOptions(BASE, 16)), adapter: adapterA }),
			size: 2,
		})
		onTestFinished(() => matching.destroy())
		expect(matching.adapter).toBe(adapterA)
		const [firstLogits, secondLogits] = await Promise.all([
			matching.predict(ONE),
			matching.predict(TWO),
		])
		expect(firstLogits.every(Number.isFinite)).toBe(true)
		expect(secondLogits.every(Number.isFinite)).toBe(true)

		await Promise.all(
			[adapterB, adapterA.scaled(0.5), undefined].map(async (mismatched) => {
				const events = createRecorder<LeaseEvent>()
				const first = new Backbone({
					...(await createBackboneOptions(BASE, 16)),
					adapter: adapterA,
				})
				const pool = new BackbonePool(first, {
					create: async () =>
						createTracedBackbone(
							new Backbone({
								...(await createBackboneOptions(BASE, 16)),
								...(mismatched === undefined ? {} : { adapter: mismatched }),
							}),
							events,
						),
					size: 2,
				})
				onTestFinished(() => pool.destroy())
				const held = pool.generate(ONE, { limit: 2 })
				await held.next()
				await expect(pool.predict(TWO)).rejects.toMatchObject({ code: 'BINDING' })
				expect(events.calls.map(([event]) => event)).toStrictEqual(['destroy'])
				await held.return({ reason: 'limit' })
			}),
		)
	})

	it('shares one read-only SharedArrayBuffer weight allocation across N pooled slots on llama and qwen35 with bit-identical concurrent output and slot reuse after THREAD faults', async () => {
		const configs: ReadonlyArray<readonly [name: string, bytes: Uint8Array, limit: number]> = [
			['llama', BASE, 16],
			['qwen35', HYBRID, TINY_HYBRID_LIMIT],
		]
		for (const [name, bytes, limit] of configs) {
			const shared = await createSharedWeights(new MemorySource(bytes), { slots: 4, limit })
			expect(shared.memory.buffer, `${name} SAB`).toBeInstanceOf(SharedArrayBuffer)
			expect(shared.offsets).toHaveLength(4)
			expect(shared.offsets[0]).toBe(0)
			for (let index = 1; index < shared.offsets.length; index += 1) {
				const prev = shared.offsets[index - 1] ?? 0
				const curr = shared.offsets[index] ?? 0
				expect(curr).toBeGreaterThan(prev)
				expect(curr % MEMORY_ALIGNMENT).toBe(0)
			}
			const singleLayout = computeSharedPoolLayout(
				shared.architecture,
				limit,
				shared.weights.length,
				1,
			)
			const quadLayout = computeSharedPoolLayout(
				shared.architecture,
				limit,
				shared.weights.length,
				4,
			)
			// Base weights are stored once rather than duplicated across all 4 slots.
			expect(quadLayout.length, `${name} shared layout avoids 4x weights`).toBeLessThan(
				singleLayout.length + 3 * shared.weights.length,
			)
			const slot1Round = computeContextRound(
				{
					memory: shared.memory,
					strict: true,
					architecture: shared.architecture,
					limit,
					offset: shared.offsets[1] ?? 0,
				},
				shared.weights.length,
			)
			expect(slot1Round.length).toBeLessThanOrEqual(shared.memory.buffer.byteLength)

			const assignedSlots = createRecorder<[slot: number]>()
			const pool = await createBackbonePool({
				size: 4,
				create: async (slot = 0) => {
					assignedSlots.handler(slot)
					return createSharedBackbone(shared, {
						slot,
						executor: createSerialExecutor(),
						strict: true,
					})
				},
			})
			onTestFinished(() => pool.destroy())
			const lone = await createBackbone(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => lone.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [ONE, TWO, [1, 2, 3, 4], [5, 6, 7, 8]]
			const [generations, predictions, feature, round] = await Promise.all([
				Promise.all(
					prompts.map((prompt) => collectGeneration(pool.generate(prompt, { limit: 3 }))),
				),
				Promise.all(prompts.map((prompt) => pool.predict(prompt))),
				pool.embed(ONE, 2),
				requireValue(pool.verify, 'shared pool verify').call(pool, [...ONE, 9], 2),
			])
			for (let index = 0; index < prompts.length; index += 1) {
				const prompt = requireValue(prompts[index], 'prompt')
				expect(generations[index], `${name} gen ${index}`).toStrictEqual(
					await collectGeneration(lone.generate(prompt, { limit: 3 })),
				)
				expect(
					matchesBits(requireValue(predictions[index], 'logits'), await lone.predict(prompt)),
					`${name} predict ${index}`,
				).toBe(true)
			}
			expect(matchesBits(feature, await lone.embed(ONE, 2))).toBe(true)
			const aloneRound = await requireValue(lone.verify, 'lone verify').call(lone, [...ONE, 9], 2)
			expect(
				round.logits.map((row, index) =>
					matchesBits(row, aloneRound.logits[index] ?? new Float32Array()),
				),
			).toStrictEqual([true, true])
			expect(new Set(assignedSlots.calls.map(([slot]) => slot)).size).toBeGreaterThanOrEqual(2)
		}

		// Reuses the freed slot index after a THREAD fault without exceeding `shared.offsets.length`.
		const singleShared = await createSharedWeights(new MemorySource(BASE), { slots: 1, limit: 16 })
		const seenSlots = createRecorder<[slot: number]>()
		const faultingExec = createRecordingExecutor(createSerialExecutor(), (count) => {
			if (count === 2) {
				throw new InferError('Worker thread 0 failed.', { code: 'THREAD', context: { worker: 0 } })
			}
		})
		const first = await createSharedBackbone(singleShared, {
			slot: 0,
			executor: faultingExec.executor,
			strict: true,
		})
		const recoveryPool = new BackbonePool(first, {
			size: 1,
			create: async (slot = 0) => {
				seenSlots.handler(slot)
				return createSharedBackbone(singleShared, {
					slot,
					executor: createSerialExecutor(),
					strict: true,
				})
			},
		})
		onTestFinished(() => recoveryPool.destroy())
		await expect(collectGeneration(recoveryPool.generate(ONE, { limit: 2 }))).rejects.toMatchObject(
			{
				code: 'THREAD',
			},
		)
		const recovered = await recoveryPool.predict(TWO)
		const refLone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => refLone.destroy())
		expect(matchesBits(recovered, await refLone.predict(TWO))).toBe(true)
		expect(seenSlots.calls).toStrictEqual([[0]])

		// Refuses invalid slot counts and out-of-range slot indices with ARGUMENT.
		await expect(
			createSharedWeights(new MemorySource(BASE), { slots: 0, limit: 16 }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			createSharedBackbone(singleShared, {
				slot: 1,
				executor: createSerialExecutor(),
				strict: true,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})
})
