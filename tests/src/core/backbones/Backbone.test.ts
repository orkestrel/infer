import type { BackboneInterface } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	digestBytes,
	createBackbone,
	importBase,
	MemorySource,
	SerialExecutor,
	yieldTurn,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildConfigJSON,
	buildFixtureEntries,
	buildFixtureOutput,
	buildSafetensors,
	buildTinyBase,
	buildTinyWeights,
	buildTokenizerJSON,
	computeReferenceFeature,
	computeReferenceLogits,
	computeReferenceStates,
	computeRelativeError,
	createRecordingExecutor,
	matchesBits,
	PREDICT_STEPS,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const BASE = buildTinyBase()
const WEIGHTS = buildTinyWeights()
const STATES: ReadonlyArray<readonly number[]> = [
	[72],
	[72, 101, 108, 108, 111],
	[263, 0, 5, 200, 33, 17, 90],
]
// The importer fixture's 8-wide, 1-block decoder, with its output projection tied and untied.
const TIED = importBase(
	buildSafetensors(buildFixtureEntries('F32')),
	buildTokenizerJSON(),
	buildConfigJSON({ tie_word_embeddings: true }),
)
const UNTIED = importBase(
	buildSafetensors([...buildFixtureEntries('F32'), buildFixtureOutput('F32')]),
	buildTokenizerJSON(),
	buildConfigJSON({ tie_word_embeddings: false }),
)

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

	it('predicts the logits of the independent forward within 1e-5 in both modes, and not those of the sequence without its last token', async () => {
		for (const strict of [true, false]) {
			const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
				strict,
				limit: 16,
			})
			onTestFinished(() => backbone.destroy())
			for (const tokens of STATES) {
				const logits = await backbone.predict(tokens)
				expect(logits).toHaveLength(TINY_ARCHITECTURE.vocabulary)
				expect(
					computeRelativeError(computeReferenceLogits(WEIGHTS, TINY_ARCHITECTURE, tokens), logits),
				).toBeLessThan(1e-5)
			}
			const tokens = STATES[2] ?? []
			expect(
				computeRelativeError(
					computeReferenceLogits(WEIGHTS, TINY_ARCHITECTURE, tokens.slice(0, -1)),
					await backbone.predict(tokens),
				),
			).toBeGreaterThan(1e-3)
		}
	})

	it('predicts the bits of a fresh backbone whatever the cache holds: nothing, a prefix, a longer sequence, a divergent one, or the same one', async () => {
		const cold = await Promise.all(
			PREDICT_STEPS.map(async ([tokens]) => {
				const fresh = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
					strict: true,
					limit: 12,
				})
				onTestFinished(() => fresh.destroy())
				return fresh.predict(tokens)
			}),
		)
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		for (const [index, [tokens]] of PREDICT_STEPS.entries()) {
			const logits = await backbone.predict(tokens)
			expect(matchesBits(logits, requireValue(cold[index], `cold step ${index}`))).toBe(true)
		}
		expect(matchesBits(cold[0] ?? new Float32Array(), cold[1] ?? new Float32Array())).toBe(false)
	})

	it('runs every block over the tokens after the cached prefix alone, then projects the last one through the embedding', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), recording.executor, {
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		for (const [tokens, forwarded] of PREDICT_STEPS) {
			const before = recording.multiplies.count
			await backbone.predict(tokens)
			const commands = recording.multiplies.calls.slice(before).map(([command]) => command)
			expect(commands).toHaveLength(4 * TINY_ARCHITECTURE.layers + 1)
			expect(commands.slice(0, -1).every((command) => command.count === forwarded)).toBe(true)
			expect(commands.at(-1)).toMatchObject({
				weight: 0,
				rows: TINY_ARCHITECTURE.vocabulary,
				columns: TINY_ARCHITECTURE.dimension,
				count: 1,
			})
		}
	})

	it('rejects an aborted predict with ABORT and its reason, and claims no cache row the aborted forward left unfinished', async () => {
		const reason = new Error('stop')
		const head = [72, 101, 108, 108, 111]
		// Each pair is a sequence whose predict aborts after its first block and the one predicted next:
		// one that diverges inside the cached sequence, then the cached one; and an extension, then itself.
		for (const [aborted, next] of [
			[[72, 101, 200, 33], head],
			[
				[...head, 32, 119, 104],
				[...head, 32, 119, 104],
			],
		] as const) {
			const controller = new AbortController()
			const recording = createRecordingExecutor(new SerialExecutor(), (count) => {
				if (count === 4 * TINY_ARCHITECTURE.layers + 2) controller.abort(reason)
			})
			const backbone = await createBackbone(new MemorySource(BASE), recording.executor, {
				strict: true,
				limit: 12,
			})
			onTestFinished(() => backbone.destroy())
			const fresh = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
				strict: true,
				limit: 12,
			})
			onTestFinished(() => fresh.destroy())
			await backbone.predict(head)
			await expect(backbone.predict(aborted, controller.signal)).rejects.toMatchObject({
				code: 'ABORT',
				cause: reason,
			})
			expect(recording.multiplies.count).toBe(4 * TINY_ARCHITECTURE.layers + 5)
			expect(matchesBits(await backbone.predict(next), await fresh.predict(next))).toBe(true)
		}
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		await expect(backbone.predict([1, 2], AbortSignal.abort(reason))).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
	})

	it('keeps every predict and every embed at the bits of a fresh backbone when the two interleave', async () => {
		const head = [72, 101, 108, 108, 111]
		const fresh = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 12,
		})
		onTestFinished(() => fresh.destroy())
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		await backbone.predict(head)
		// Each step embeds a state, then predicts a sequence that reuses the cached prefix: a state that
		// diverges inside the cached sequence at depth 1, one that extends it, and one that shares nothing.
		for (const [state, depth, sequence] of [
			[[72, 101, 200, 33, 17, 90], 1, [...head, 32]],
			[[...head, 32, 119], 3, [...head, 32, 119]],
			[[263], 2, head],
		] as const) {
			const feature = await backbone.embed(state, depth)
			expect(matchesBits(feature, await fresh.embed(state, depth))).toBe(true)
			expect(matchesBits(await backbone.predict(sequence), await fresh.predict(sequence))).toBe(
				true,
			)
		}
	})

	it('runs concurrent predict and embed calls one at a time, each to its own result in a fresh array', async () => {
		const fresh = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => fresh.destroy())
		const alone = [
			await fresh.predict(STATES[1] ?? []),
			await fresh.embed(STATES[2] ?? [], 3),
			await fresh.predict(STATES[2] ?? []),
			await fresh.embed(STATES[1] ?? [], 2),
			await fresh.predict(STATES[0] ?? []),
		]
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const together = await Promise.all([
			backbone.predict(STATES[1] ?? []),
			backbone.embed(STATES[2] ?? [], 3),
			backbone.predict(STATES[2] ?? []),
			backbone.embed(STATES[1] ?? [], 2),
			backbone.predict(STATES[0] ?? []),
		])
		expect(
			together.map((result, index) => matchesBits(result, alone[index] ?? new Float32Array())),
		).toStrictEqual([true, true, true, true, true])
		expect(matchesBits(alone[0] ?? new Float32Array(), alone[4] ?? new Float32Array())).toBe(false)
	})

	it('admits a sequence at the limit and refuses one past it, an empty one, and an id outside the vocabulary with ARGUMENT', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), new SerialExecutor(), {
			limit: 4,
		})
		onTestFinished(() => backbone.destroy())
		expect(await backbone.predict([1, 2, 3, 263])).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		for (const tokens of [[1, 2, 3, 4, 5], [], [264], [-1], [1.5], [Number.NaN]]) {
			await expect(backbone.predict(tokens)).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('refuses predict on a base that stores its own output projection with FORMAT, and embeds with it', async () => {
		const untied = await createBackbone(new MemorySource(UNTIED), new SerialExecutor(), {
			limit: 4,
		})
		onTestFinished(() => untied.destroy())
		await expect(untied.predict([1, 2])).rejects.toMatchObject({
			code: 'FORMAT',
			context: { name: 'output.weight' },
		})
		expect(await untied.embed([1, 2], 1)).toHaveLength(8)
		const tied = await createBackbone(new MemorySource(TIED), new SerialExecutor(), { limit: 4 })
		onTestFinished(() => tied.destroy())
		expect(await tied.predict([1, 2])).toHaveLength(264)
	})

	it('stops a predict in flight at its next block, then refuses the queued one and every later call with DESTROYED', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), recording.executor, {
			limit: 16,
		})
		const stopped = backbone.predict(STATES[2] ?? []).catch((error: unknown) => error)
		const queued = backbone.predict(STATES[1] ?? []).catch((error: unknown) => error)
		await yieldTurn()
		expect(recording.multiplies.count).toBe(4)
		await backbone.destroy()
		for (const error of [await stopped, await queued]) {
			expect(error).toMatchObject({ code: 'DESTROYED' })
		}
		expect(recording.multiplies.count).toBe(4)
		await expect(backbone.predict([1])).rejects.toMatchObject({ code: 'DESTROYED' })
	})
})
