import type { BackboneInterface } from '@src/core'
import { captureError } from '@orkestrel/test'
import { digestBytes, createBackbone, MemorySource, SerialExecutor, yieldTurn } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyWeights,
	computeReferenceFeature,
	computeReferenceStates,
	computeRelativeError,
	createRecordingExecutor,
	matchesBits,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const BASE = buildTinyBase()
const WEIGHTS = buildTinyWeights()
const STATES: ReadonlyArray<readonly number[]> = [
	[72],
	[72, 101, 108, 108, 111],
	[263, 0, 5, 200, 33, 17, 90],
]

describe('Backbone', () => {
	it('loads the base it was given: its digest, its shape, its tokenizer, and its mode', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		expect(backbone.digest).toBe(await digestBytes(BASE))
		expect(backbone.architecture).toStrictEqual(TINY_ARCHITECTURE)
		expect(backbone.tokenizer.decode(backbone.tokenizer.encode('hello world'))).toBe('hello world')
		expect(backbone.strict).toBe(true)
		expect(backbone.limit).toBe(16)
	})

	it('pools the final-normalized tokens of an independent half-split forward within 1e-5, at every depth and in both modes', async () => {
		for (const strict of [true, false]) {
			const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
				strict,
				limit: 16,
			})
			onTestFinished(() => backbone.destroy())
			for (const tokens of STATES) {
				for (const depth of [1, 2, 3]) {
					const feature = await backbone.embed(tokens, depth)
					const reference = computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, tokens, depth)
					expect(feature).toHaveLength(TINY_ARCHITECTURE.dimension)
					expect(computeRelativeError(reference, feature)).toBeLessThan(1e-5)
				}
			}
		}
	})

	it('stops after the depth it is asked for: each depth matches its own reference and not the next', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const tokens = STATES[2] ?? []
		for (const depth of [1, 2]) {
			const feature = await backbone.embed(tokens, depth)
			const deeper = computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, tokens, depth + 1)
			expect(
				computeRelativeError(
					computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, tokens, depth),
					feature,
				),
			).toBeLessThan(1e-5)
			expect(computeRelativeError(deeper, feature)).toBeGreaterThan(1e-3)
		}
	})

	it('runs one forward per block it reads: four projections and one gate per block', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), recording.executor, { limit: 16 })
		onTestFinished(() => backbone.destroy())
		await backbone.embed(STATES[1] ?? [], 2)
		expect(recording.multiplies.count).toBe(8)
		expect(recording.gates.count).toBe(2)
		await backbone.embed(STATES[1] ?? [], 3)
		expect(recording.multiplies.count).toBe(20)
		expect(recording.gates.count).toBe(5)
		expect(recording.multiplies.calls.every(([command]) => command.count === 5)).toBe(true)
		expect(
			recording.gates.calls.every(
				([command]) => command.count === 5 && command.width === TINY_ARCHITECTURE.width,
			),
		).toBe(true)
	})

	it('pools by the mean of every token, not the last token alone', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const tokens = STATES[1] ?? []
		const states = computeReferenceStates(WEIGHTS, TINY_ARCHITECTURE, tokens, 3)
		const feature = await backbone.embed(tokens, 3)
		const prefix = await backbone.embed(tokens.slice(0, -1), 3)
		const last = Float32Array.from(states.at(-1) ?? [])
		const recovered = Float32Array.from(
			feature,
			(value, lane) => tokens.length * value - (tokens.length - 1) * (prefix[lane] ?? Number.NaN),
		)
		expect(computeRelativeError(last, recovered)).toBeLessThan(1e-4)
		expect(computeRelativeError(last, feature)).toBeGreaterThan(1e-2)
	})

	it('gives a state the same feature alone and after other states', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const first = await backbone.embed(STATES[1] ?? [], 3)
		await backbone.embed(STATES[2] ?? [], 3)
		expect(matchesBits(first, await backbone.embed(STATES[1] ?? [], 3))).toBe(true)
	})

	it('runs concurrent calls one at a time, each to its own feature', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const alone = await Promise.all(STATES.map(async (tokens) => backbone.embed(tokens, 3)))
		const together = await Promise.all([
			...STATES.map(async (tokens) => backbone.embed(tokens, 3)),
			...STATES.map(async (tokens) => backbone.embed(tokens, 2)),
		])
		expect(
			together
				.slice(0, 3)
				.map((feature, index) => matchesBits(feature, alone[index] ?? new Float32Array())),
		).toStrictEqual([true, true, true])
		expect(
			together
				.slice(3)
				.map(
					(feature, index) =>
						computeRelativeError(
							computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, STATES[index] ?? [], 2),
							feature,
						) < 1e-5,
				),
		).toStrictEqual([true, true, true])
	})

	it('admits a state at the limit and refuses one past it, an empty one, an unknown token, and a depth outside the blocks with ARGUMENT', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			limit: 4,
		})
		onTestFinished(() => backbone.destroy())
		expect(await backbone.embed([1, 2, 3, 4], 1)).toHaveLength(16)
		for (const [tokens, depth] of [
			[[1, 2, 3, 4, 5], 1],
			[[], 1],
			[[264], 1],
			[[-1], 1],
			[[1.5], 1],
			[[1], 0],
			[[1], 4],
			[[1], 1.5],
		] as const) {
			await expect(backbone.embed(tokens, depth)).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('rejects an aborted call with ABORT and its reason, and keeps serving after a cancel', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const reason = new Error('stop')
		await expect(backbone.embed([1, 2], 1, AbortSignal.abort(reason))).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		const controller = new AbortController()
		const pending = backbone
			.embed(STATES[2] ?? [], 3, controller.signal)
			.catch((error: unknown) => error)
		controller.abort(reason)
		expect(await pending).toMatchObject({ code: 'ABORT', cause: reason })
		const feature = await backbone.embed(STATES[2] ?? [], 3)
		expect(
			computeRelativeError(
				computeReferenceFeature(WEIGHTS, TINY_ARCHITECTURE, STATES[2] ?? [], 3),
				feature,
			),
		).toBeLessThan(1e-5)
	})

	it('stops a forward at the next block when its signal aborts mid-forward', async () => {
		const controller = new AbortController()
		const recording = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === 1) controller.abort()
		})
		const backbone = await createBackbone(new MemorySource(BASE), recording.executor, { limit: 16 })
		onTestFinished(() => backbone.destroy())
		await expect(backbone.embed(STATES[1] ?? [], 3, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
		expect(recording.multiplies.count).toBe(4)
	})

	it('stops a forward in flight at its next block, then destroys its executor and refuses every later call with DESTROYED', async () => {
		const executor = new SerialExecutor()
		const recording = createRecordingExecutor(executor)
		const backbone: BackboneInterface = await createBackbone(
			new MemorySource(BASE),
			recording.executor,
			{ limit: 16 },
		)
		const stopped = backbone.embed(STATES[2] ?? [], 3).catch((error: unknown) => error)
		const queued = backbone.embed(STATES[1] ?? [], 3).catch((error: unknown) => error)
		await yieldTurn()
		expect(recording.multiplies.count).toBe(4)
		await backbone.destroy()
		await backbone.destroy()
		for (const error of [await stopped, await queued]) {
			expect(error).toMatchObject({
				code: 'DESTROYED',
				message: 'The backbone has been destroyed.',
			})
		}
		expect(recording.multiplies.count).toBe(4)
		await expect(backbone.embed([1], 1)).rejects.toMatchObject({ code: 'DESTROYED' })
		expect(
			captureError(() =>
				executor.multiply({ weight: 0, rows: 1, columns: 4, input: 0, output: 0, count: 1 }),
			),
		).toMatchObject({ code: 'DESTROYED' })
	})
})
