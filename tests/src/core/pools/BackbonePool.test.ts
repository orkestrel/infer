import type { LeaseEvent } from '../../../setup.js'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	Backbone,
	BackbonePool,
	createAdapter,
	createBackbonePool,
	isLearnError,
	LearnError,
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
	createRoundOptions,
	createTracedBackbone,
	matchesBits,
	matchesConcurrentMembers,
	matchesSharedLease,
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
				throw new LearnError('Worker thread 0 failed.', { code: 'THREAD', context: { worker: 0 } })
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
		expect(isLearnError(fault)).toBe(true)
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
})
