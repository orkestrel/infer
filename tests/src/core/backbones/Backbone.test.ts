import type {
	AdvanceCommand,
	BackboneInterface,
	EmbedCommand,
	EvictCommand,
	GenerationResult,
	ImageEmbedding,
	InferMetricName,
	PredictCommand,
	RestoreCommand,
	SamplerOptions,
	SelectForwardInterface,
	SequenceEntry,
} from '@src/core'
import { captureError, createRecorder, requireValue } from '@orkestrel/test'
import {
	Adapter,
	Backbone,
	checkContext,
	compileSchemaGrammar,
	computeBindingKey,
	computeCachePageBytes,
	computePrefixStamp,
	DRAFT_SPARSE_LIMIT,
	computeMemoryLayout,
	computeMemoryLength,
	readEmbeddingRow,
	digestBytes,
	createAdapter,
	createBackbone,
	createDrafter,
	computeTopK,
	createSampler,
	createSchemaMask,
	createSection,
	createSharedBackbone,
	createSharedWeights,
	createSpanMask,
	createThreadExecutor,
	importBase,
	isInferError,
	KernelForward,
	MEMORY_PAGE,
	MemorySource,
	resolveSelectAdjustment,
	ROUND_ROWS,
	Section,
	SerialExecutor,
	yieldTurn,
} from '@src/core'
import { beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildSectionEntry,
	buildFixtureSectionGGUF,
	buildTinyAdapterGGUF,
	computeStepScoreReference,
	buildTinyDrafterFile,
	collectDrafterGeneration,
	collectHeardGeneration,
	createForbiddingMask,
	createForcedTestMask,
	createKeepingSampler,
	createMockAdvanceForward,
	createScriptedDrafter,
	createScriptedMaskForward,
	createSelectionForward,
	createSingleForbiddenMask,
	createThinkSchemaTokenizer,
	createAdvanceTrackingForward,
	buildRotaryHybridBase,
	buildRoundSequence,
	buildSequenceImage,
	createRoundOptions,
	readRegion,
	ROTARY_HYBRID_SECTIONS,
	buildConfigJSON,
	buildFixtureEntries,
	buildFixtureOutput,
	buildGenerationOptions,
	buildFixtureSafetensors,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	buildTinyWeights,
	buildFixtureTokenizerJSON,
	collectGeneration,
	computeHybridLogits,
	HYBRID_ABORT_MULTIPLY,
	HYBRID_SEQUENCES,
	HYBRID_STATE_SEQUENCES,
	predictCold,
	ROUND_RESET_CASES,
	ROUND_RESET_PREFIX,
	SELECT_PENALTY_CASES,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
	computeReferenceFeature,
	computeReferenceLogits,
	computeReferenceStates,
	computeRelativeError,
	createBackboneOptions,
	createInertHost,
	createRecordingExecutor,
	createRecordingForward,
	createRoundlessForward,
	GENERATION_CASES,
	GENERATION_CHAT_PROMPT,
	matchesBits,
	pickKernelForwardOptions,
	PREDICT_STEPS,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const CHAT = buildTinyChatBase()
const WEIGHTS = buildTinyWeights()
const STATES: ReadonlyArray<readonly number[]> = [
	[72],
	[72, 101, 108, 108, 111],
	[263, 0, 5, 200, 33, 17, 90],
]
// The importer fixture's 8-wide, 1-block decoder, with its output projection tied and untied.
const TIED = importBase(
	buildFixtureSafetensors(buildFixtureEntries('F32')),
	buildFixtureTokenizerJSON(),
	buildConfigJSON({ tie_word_embeddings: true }),
)
const UNTIED = importBase(
	buildFixtureSafetensors([...buildFixtureEntries('F32'), buildFixtureOutput('F32')]),
	buildFixtureTokenizerJSON(),
	buildConfigJSON({ tie_word_embeddings: false }),
)
// Each family names its base and its limit, for the deferred execution proof.
const DEFERRED_FAMILIES: ReadonlyArray<
	readonly [name: string, base: Uint8Array<ArrayBuffer>, limit: number]
> = [
	['the attention base', BASE, 16],
	['the hybrid base', HYBRID, TINY_HYBRID_LIMIT],
]

describe('Backbone', () => {
	it('loads the base it was given: its digest, its shape, its tokenizer, and its mode', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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

	it('constructs over the context its started executor holds, reading its options, and predicts on untied bases', async () => {
		const options = await createBackboneOptions(BASE, 12)
		const backbone = new Backbone(options)
		onTestFinished(() => backbone.destroy())
		expect(backbone.digest).toBe(options.digest)
		expect(backbone.tokenizer).toBe(options.tokenizer)
		expect(backbone.architecture).toBe(options.context.architecture)
		expect([backbone.strict, backbone.limit]).toStrictEqual([true, 12])
		for (const tokens of STATES) {
			expect(
				computeRelativeError(
					computeReferenceLogits(WEIGHTS, TINY_ARCHITECTURE, tokens),
					await backbone.predict(tokens),
				),
			).toBeLessThan(1e-5)
		}
		const untied = new Backbone({ ...options, tied: false })
		expect(await untied.predict(STATES[1] ?? [])).toHaveLength(TINY_ARCHITECTURE.vocabulary)
	})

	it("reads where the weights sit from its options' weights, not from the shape", async () => {
		const options = await createBackboneOptions(BASE, 12)
		const exact = new Backbone(options)
		onTestFinished(() => exact.destroy())
		const tokens = STATES[1] ?? []
		const logits = await exact.predict(tokens)
		const [block] = options.weights.blocks.filter((entry) => entry.mixer === 'attention')
		// The final gain read from block 0's attention gain: a backbone that laid the weights out
		// itself would read the final gain and predict the same logits.
		const moved = new Backbone({
			...options,
			weights: { ...options.weights, norm: requireValue(block, 'block 0').attention },
		})
		expect(matchesBits(await moved.predict(tokens), logits)).toBe(false)
		const reread = new Backbone({ ...options, weights: { ...options.weights } })
		expect(matchesBits(await reread.predict(tokens), logits)).toBe(true)
	})

	it('refuses options it cannot run over with ARGUMENT, naming every fault in one refusal', async () => {
		const options = await createBackboneOptions(BASE, 12)
		onTestFinished(() => options.executor.destroy())
		// One page holds what the kernels read at a limit of 128 and not the backbone's whole layout.
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const context = { ...options.context, memory, limit: 128 }
		const needed = 4 * computeMemoryLength(context.architecture, 128)
		expect(() => checkContext(context)).not.toThrow()
		expect(needed).toBeGreaterThan(MEMORY_PAGE)
		const error = captureError(() =>
			Reflect.construct(Backbone, [
				{
					...options,
					context,
					executor: createThreadExecutor(createInertHost(2).host),
					digest: 'abc',
					tied: 'yes',
				},
			]),
		)
		expect(isInferError(error)).toBe(true)
		expect(error).toMatchObject({
			code: 'ARGUMENT',
			context: { digest: 'abc', tied: 'yes', bytes: MEMORY_PAGE, needed, shared: true },
			message: `A backbone refuses its options: digest is "abc", not 64 lowercase hexadecimal characters; tied is of type string, not a boolean; the memory holds ${MEMORY_PAGE} bytes, fewer than the ${needed} its architecture lays out at a limit of 128; the executor needs a shared memory, and the memory is not shared.`,
		})
		expect(
			captureError(() => new Backbone({ ...options, context: { ...context, limit: 0 } })),
		).toMatchObject({
			code: 'ARGUMENT',
			message: 'The executor context needs positive integers; limit is not one.',
		})
		const short = { ...options.weights, length: options.context.memory.buffer.byteLength + 1 }
		expect(captureError(() => new Backbone({ ...options, weights: short }))).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes: options.context.memory.buffer.byteLength, needed: short.length },
		})
	})

	it('pools the final-normalized tokens of an independent half-split forward within 1e-5, at every depth and in both modes', async () => {
		for (const strict of [true, false]) {
			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			limit: 16,
		})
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const first = await backbone.embed(STATES[1] ?? [], 3)
		await backbone.embed(STATES[2] ?? [], 3)
		expect(matchesBits(first, await backbone.embed(STATES[1] ?? [], 3))).toBe(true)
	})

	it('runs concurrent calls one at a time, each to its own feature', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		await expect(backbone.embed(STATES[1] ?? [], 3, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
		expect(recording.multiplies.count).toBe(4)
	})

	it('stops a forward in flight at its next block, then destroys its executor and refuses every later call with DESTROYED', async () => {
		const executor = new SerialExecutor()
		const recording = createRecordingExecutor(executor)
		const backbone: BackboneInterface = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			limit: 16,
		})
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
				executor.multiply({
					weight: 0,
					format: 'F32',
					rows: 1,
					columns: 4,
					input: 0,
					output: 0,
					stride: 1,
					count: 1,
				}),
			),
		).toMatchObject({ code: 'DESTROYED' })
	})

	it('predicts the logits of the independent forward within 1e-5 in both modes, and not those of the sequence without its last token', async () => {
		for (const strict of [true, false]) {
			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: new SerialExecutor(),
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
				const fresh = await createBackbone(new MemorySource(BASE), {
					executor: new SerialExecutor(),
					strict: true,
					limit: 12,
				})
				onTestFinished(() => fresh.destroy())
				return fresh.predict(tokens)
			}),
		)
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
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
				weight: computeMemoryLayout(TINY_ARCHITECTURE, 12).weights,
				format: 'F32',
				rows: TINY_ARCHITECTURE.vocabulary,
				columns: TINY_ARCHITECTURE.dimension,
				stride: TINY_ARCHITECTURE.vocabulary,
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
			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: recording.executor,
				strict: true,
				limit: 12,
			})
			onTestFinished(() => backbone.destroy())
			const fresh = await createBackbone(new MemorySource(BASE), {
				executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const fresh = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 12,
		})
		onTestFinished(() => fresh.destroy())
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const fresh = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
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
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 4,
		})
		onTestFinished(() => backbone.destroy())
		expect(await backbone.predict([1, 2, 3, 263])).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		for (const tokens of [[1, 2, 3, 4, 5], [], [264], [-1], [1.5], [Number.NaN]]) {
			await expect(backbone.predict(tokens)).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('predicts through output.weight on an untied base rather than token_embd.weight, and embeds with it', async () => {
		const untied = await createBackbone(new MemorySource(UNTIED), {
			executor: new SerialExecutor(),
			limit: 4,
		})
		onTestFinished(() => untied.destroy())
		const untiedLogits = await untied.predict([1, 2])
		expect(untiedLogits).toHaveLength(264)
		expect(await untied.embed([1, 2], 1)).toHaveLength(8)
		const tied = await createBackbone(new MemorySource(TIED), {
			executor: new SerialExecutor(),
			limit: 4,
		})
		onTestFinished(() => tied.destroy())
		const tiedLogits = await tied.predict([1, 2])
		expect(tiedLogits).toHaveLength(264)
		expect(matchesBits(untiedLogits, tiedLogits)).toBe(false)
	})

	it('stops a predict in flight at its next block, then refuses the queued one and every later call with DESTROYED', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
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

	it.each(GENERATION_CASES)(
		'generates the tokens a predict loop reads and ends with their reason: $name',
		async (entry) => {
			const backbone = await createBackbone(new MemorySource(CHAT), {
				executor: new SerialExecutor(),
				strict: true,
				limit: entry.context,
			})
			onTestFinished(() => backbone.destroy())
			const prompt = backbone.tokenizer.encode(entry.prompt)
			const [tokens, reason] = await collectGeneration(
				backbone.generate(prompt, buildGenerationOptions(entry)),
			)
			expect([tokens, reason]).toStrictEqual([entry.tokens, entry.reason])
			expect(tokens.some((token) => backbone.tokenizer.ends.includes(token))).toBe(false)
			expect(prompt.length + tokens.length).toBeLessThanOrEqual(entry.context)
		},
	)

	it('forwards the prompt once and each drawn token alone, and never the token that fills the limit', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: recording.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		const prompt = backbone.tokenizer.encode('hello world')
		const [tokens, reason] = await collectGeneration(backbone.generate(prompt))
		expect([tokens.length, reason]).toStrictEqual([7, 'context'])
		const blocks = 4 * TINY_ARCHITECTURE.layers
		expect(recording.multiplies.calls.map(([command]) => command.count)).toStrictEqual([
			...Array.from({ length: blocks }, () => prompt.length),
			1,
			...Array.from({ length: 6 * (blocks + 1) }, () => 1),
		])
	})

	it('refuses an empty prompt, one that fills the limit, an id outside the vocabulary, and a cap that is no positive integer with ARGUMENT on its first next()', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 6,
		})
		onTestFinished(() => backbone.destroy())
		const [admitted, reason] = await collectGeneration(backbone.generate([1, 2, 3, 4, 5]))
		expect([admitted.length, reason]).toStrictEqual([1, 'context'])
		for (const [tokens, limit, context] of [
			[[], undefined, { rows: 0 }],
			[[1, 2, 3, 4, 5, 6], undefined, { rows: 6 }],
			[[1, 266], undefined, { index: 1 }],
			[[-1], undefined, { index: 0 }],
			[[1.5], undefined, { index: 0 }],
			[[Number.NaN], undefined, { index: 0 }],
			[[1], 0, { limit: 0 }],
			[[1], -1, { limit: -1 }],
			[[1], 1.5, { limit: 1.5 }],
			[[1], Number.POSITIVE_INFINITY, { limit: Number.POSITIVE_INFINITY }],
			[[], 0, { rows: 0, limit: 0 }],
		] as const) {
			const generation = backbone.generate(tokens, limit === undefined ? {} : { limit })
			await expect(generation.next()).rejects.toMatchObject({ code: 'ARGUMENT', context })
			expect(await generation.next()).toStrictEqual({ done: true, value: undefined })
		}
	})

	it('refuses a draw outside the vocabulary with ARGUMENT, and generates on a base with its own output projection', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 6,
		})
		onTestFinished(() => backbone.destroy())
		const outside = backbone.generate([1], { sampler: { seed: 0, sample: () => 266 } })
		await expect(outside.next()).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { token: 266 },
		})
		const untied = await createBackbone(new MemorySource(UNTIED), {
			executor: new SerialExecutor(),
			limit: 4,
		})
		onTestFinished(() => untied.destroy())
		const step = await untied.generate([1, 2], { limit: 1 }).next()
		expect(step.done).toBe(false)
	})

	it('rejects the pending next() with ABORT, mid-forward and between tokens, and leaves the backbone generating what a fresh one does', async () => {
		const reason = new Error('stop')
		const entry = requireValue(
			GENERATION_CASES.find((candidate) => candidate.reason === 'context'),
			'a case that fills the limit',
		)
		const fresh = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: entry.context,
		})
		onTestFinished(() => fresh.destroy())
		const prompt = fresh.tokenizer.encode(entry.prompt)
		const alone = await collectGeneration(fresh.generate(prompt))
		const blocks = 4 * TINY_ARCHITECTURE.layers
		const controller = new AbortController()
		const recording = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === blocks + 2) controller.abort(reason)
		})
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: recording.executor,
			strict: true,
			limit: entry.context,
		})
		onTestFinished(() => backbone.destroy())
		const forward = backbone.generate(prompt, {}, controller.signal)
		expect(await forward.next()).toStrictEqual({ done: false, value: entry.tokens[0] })
		await expect(forward.next()).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		expect(recording.multiplies.count).toBe(blocks + 1 + 4)
		expect(await forward.next()).toStrictEqual({ done: true, value: undefined })
		expect(await collectGeneration(backbone.generate(prompt))).toStrictEqual(alone)
		const between = new AbortController()
		const paused = backbone.generate(prompt, {}, between.signal)
		expect(await paused.next()).toStrictEqual({ done: false, value: entry.tokens[0] })
		between.abort(reason)
		await expect(paused.next()).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
			message: 'The generation was aborted.',
		})
		expect(await collectGeneration(backbone.generate(prompt))).toStrictEqual(alone)
		await expect(
			backbone.generate(prompt, {}, AbortSignal.abort(reason)).next(),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		expect(alone).toStrictEqual([entry.tokens, entry.reason])
	})

	it('lets a forward whose abort lands after its last block check complete: predict resolves, and a generation step yields', async () => {
		const reason = new Error('late')
		const blocks = 4 * TINY_ARCHITECTURE.layers
		const fresh = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 12,
		})
		onTestFinished(() => fresh.destroy())
		const prompt = fresh.tokenizer.encode('hello world')
		const late = new AbortController()
		const predicting = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === blocks) late.abort(reason)
		})
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: predicting.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		const logits = await backbone.predict(prompt, late.signal)
		expect([late.signal.aborted, predicting.multiplies.count]).toStrictEqual([true, blocks + 1])
		expect(matchesBits(logits, await fresh.predict(prompt))).toBe(true)
		await expect(backbone.predict(prompt, late.signal)).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})

		const stepping = new AbortController()
		const generating = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === 2 * blocks + 1) stepping.abort(reason)
		})
		const generator = await createBackbone(new MemorySource(CHAT), {
			executor: generating.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => generator.destroy())
		const generation = generator.generate(prompt, {}, stepping.signal)
		expect(await generation.next()).toStrictEqual({ done: false, value: 49 })
		expect(await generation.next()).toStrictEqual({ done: false, value: 3 })
		expect([stepping.signal.aborted, generating.multiplies.count]).toStrictEqual([
			true,
			2 * (blocks + 1),
		])
		await expect(generation.next()).rejects.toMatchObject({ code: 'ABORT', cause: reason })
		expect(generating.multiplies.count).toBe(2 * (blocks + 1))
	})

	it('ends at an early return() with no further forward, and leaves the backbone generating what a fresh one does', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: recording.executor,
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		const prompt = backbone.tokenizer.encode('hello world')
		const generation = backbone.generate(prompt)
		expect(await generation.next()).toStrictEqual({ done: false, value: 49 })
		expect(await generation.next()).toStrictEqual({ done: false, value: 3 })
		const forwarded = recording.multiplies.count
		expect(await generation.return({ reason: 'limit' })).toStrictEqual({
			done: true,
			value: { reason: 'limit' },
		})
		expect(await generation.next()).toStrictEqual({ done: true, value: undefined })
		expect(recording.multiplies.count).toBe(forwarded)
		expect(await collectGeneration(backbone.generate(prompt))).toStrictEqual([
			[49, 3, 49, 3, 43, 3, 19],
			'context',
		])
	})

	it('writes, for each of two generations interleaved on one backbone, what it writes alone, greedily and under a seed', async () => {
		const fresh = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => fresh.destroy())
		const greedy = fresh.tokenizer.encode('hello world')
		const chat = fresh.tokenizer.encode(GENERATION_CHAT_PROMPT)
		const seeded = { temperature: 1.5, seed: 7 }
		const other = { temperature: 1, seed: 8 }
		const alone = [
			await collectGeneration(fresh.generate(greedy)),
			await collectGeneration(fresh.generate(chat, { sampler: createSampler(seeded) })),
			await collectGeneration(fresh.generate(chat, { sampler: createSampler(other) })),
		]
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const generations = [
			backbone.generate(greedy),
			backbone.generate(chat, { sampler: createSampler(seeded) }),
			backbone.generate(chat, { sampler: createSampler(other) }),
		]
		const steps: Array<ReadonlyArray<IteratorResult<number, GenerationResult>>> = []
		// Rounds run until one finds every generation done, and that round is kept.
		while (!steps.some((round) => round.every((step) => step.done === true))) {
			steps.push(await Promise.all(generations.map(async (generation) => generation.next())))
		}
		const together = generations.map((_, index) => {
			const column = steps.map((round) => requireValue(round[index], 'a step'))
			const last = column.find((step) => step.done === true)
			return [
				column.flatMap((step) => (step.done === true ? [] : [step.value])),
				last?.done === true ? last.value.reason : undefined,
			]
		})
		expect(together).toStrictEqual(alone)
		expect(alone.map(([tokens]) => tokens.length > 1)).toStrictEqual([true, true, true])
		expect(alone[1]).not.toStrictEqual(alone[2])
	})

	// Read at 1,830 ms alone (s2-context ticket 6) and 5,647 ms under a loaded lane (s1-fix ticket 7).
	it(
		'predicts the promoted reference forward of a hybrid base bit for bit in the strict mode, at every length',
		{
			timeout: 20_000,
		},
		async () => {
			const backbone = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => backbone.destroy())
			for (const tokens of HYBRID_SEQUENCES) {
				const logits = await predictCold(HYBRID, tokens, TINY_HYBRID_LIMIT)
				expect(matchesBits(logits, computeHybridLogits(HYBRID, tokens, true))).toBe(true)
				expect(matchesBits(await backbone.predict(tokens), logits)).toBe(true)
			}
			const [one = [], two = []] = HYBRID_SEQUENCES
			expect(
				matchesBits(
					await predictCold(HYBRID, one, TINY_HYBRID_LIMIT),
					computeHybridLogits(HYBRID, two, true),
				),
			).toBe(false)
		},
	)

	it('continues a hybrid predict only from a cached proper prefix, and gives the bits of a cold predict after an extension, a shorter and a longer divergence, an embed, an abort, and a repeat', async () => {
		const [
			head = [],
			extended = [],
			longer = [],
			divergent = [],
			embedded = [],
			after = [],
			resumed = [],
			branched = [],
		] = HYBRID_STATE_SEQUENCES
		const controller = new AbortController()
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingExecutor(options.executor, (count) => {
			if (count === HYBRID_ABORT_MULTIPLY) controller.abort()
		})
		const backbone = new Backbone({ ...options, executor: recording.executor })
		onTestFinished(() => backbone.destroy())
		// An abort that lands inside the first block of an extension leaves the next predict cold.
		await backbone.predict(head)
		expect(recording.multiplies.count).toBe(HYBRID_ABORT_MULTIPLY - 1)
		await expect(backbone.predict(extended, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
		expect(recording.multiplies.count).toBe(HYBRID_ABORT_MULTIPLY + 3)
		// Each row names the predicts and the embeds, with their depths, that leave the cache before
		// the predict it reads.
		const cases: ReadonlyArray<
			readonly [
				predicts: ReadonlyArray<readonly number[]>,
				embeds: ReadonlyArray<readonly [state: readonly number[], depth: number]>,
				tokens: readonly number[],
			]
		> = [
			[[], [], resumed],
			[[head], [], extended],
			[[longer], [], divergent],
			[[longer], [], branched],
			[[head], [[embedded, 2]], after],
			[[head], [], head],
		]
		for (const [predicts, embeds, tokens] of cases) {
			for (const prior of predicts) await backbone.predict(prior)
			for (const [state, depth] of embeds) await backbone.embed(state, depth)
			const logits = await backbone.predict(tokens)
			expect(matchesBits(logits, await predictCold(HYBRID, tokens, TINY_HYBRID_LIMIT))).toBe(true)
		}
	})

	it('forwards an extension of a hybrid predict alone, and a cold predict through every block from position 0', async () => {
		const [head = [], extended = [], longer = [], divergent = []] = HYBRID_STATE_SEQUENCES
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingExecutor(options.executor)
		const backbone = new Backbone({ ...options, executor: recording.executor })
		onTestFinished(() => backbone.destroy())
		const counts: Array<number | undefined> = []
		for (const tokens of [head, extended, longer, divergent, divergent]) {
			const before = recording.multiplies.count
			await backbone.predict(tokens)
			counts.push(recording.multiplies.calls[before]?.[0].count)
		}
		expect(counts).toStrictEqual([
			head.length,
			extended.length - head.length,
			longer.length - extended.length,
			divergent.length,
			divergent.length,
		])
	})

	it('generates on a hybrid base the greedy tokens of the reference forward, one forwarded token a step', async () => {
		const [head = []] = HYBRID_STATE_SEQUENCES
		const backbone = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => backbone.destroy())
		const [drawn] = await collectGeneration(backbone.generate(head, { limit: 4 }))
		const expected = [0, 1, 2, 3].reduce<readonly number[]>(
			(sequence) => [
				...sequence,
				computeTopK(computeHybridLogits(HYBRID, sequence, true), 1)[0] ?? -1,
			],
			head,
		)
		expect(drawn).toStrictEqual(expected.slice(head.length, head.length + drawn.length))
		expect(drawn.length).toBeGreaterThan(1)
	})

	it('embeds a hybrid state to the same feature fresh and after other calls, and a shorter depth to another', async () => {
		const [head = [], , longer = [], , embedded = []] = HYBRID_STATE_SEQUENCES
		const fresh = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => fresh.destroy())
		const feature = await fresh.embed(embedded, 4)
		const used = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => used.destroy())
		await used.predict(longer)
		await used.embed(head, 3)
		expect(matchesBits(await used.embed(embedded, 4), feature)).toBe(true)
		expect(matchesBits(await used.embed(embedded, 3), feature)).toBe(false)
		expect(feature).toHaveLength(TINY_HYBRID_ARCHITECTURE.dimension)
	})

	it('refuses the next step of a generation the backbone was destroyed under, and a later generation, with DESTROYED', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 12,
		})
		const generation = backbone.generate(backbone.tokenizer.encode('hello world'))
		expect(await generation.next()).toMatchObject({ done: false })
		await backbone.destroy()
		await expect(generation.next()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(backbone.generate([1]).next()).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	describe('predict()', () => {
		const held: { rotary?: Uint8Array<ArrayBuffer>; image?: ImageEmbedding } = {}
		beforeAll(async () => {
			held.rotary = buildRotaryHybridBase()
			held.image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		})

		it('gives a token-only sequence the bits it gives on the same base without rotary sections', async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const backbone = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
			onTestFinished(() => backbone.destroy())
			expect(backbone.architecture.sections).toStrictEqual(ROTARY_HYBRID_SECTIONS)
			for (const tokens of HYBRID_SEQUENCES) {
				expect(
					matchesBits(
						await backbone.predict(tokens),
						await predictCold(HYBRID, tokens, TINY_HYBRID_LIMIT),
					),
				).toBe(true)
			}
		})

		it('reads a one-token image as the token whose embedding row it holds, bit for bit', async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
			const backbone = new Backbone(options)
			onTestFinished(() => backbone.destroy())
			const { dimension } = TINY_HYBRID_ARCHITECTURE
			const row = readEmbeddingRow(
				options.context.memory,
				options.weights.embedding,
				dimension,
				101,
			)
			const image: ImageEmbedding = {
				grid: { width: 16, height: 16, columns: 1, rows: 1 },
				values: row,
				digest: await digestBytes(new Uint8Array(row.buffer)),
			}
			expect(
				matchesBits(
					await backbone.predict([72, image, 108]),
					await predictCold(rotary, [72, 101, 108], TINY_HYBRID_LIMIT),
				),
			).toBe(true)
		})

		it("turns an image's rows by their grid: a 2 × 2 image reads apart from its rows as four one-token images and as a 4 × 1 grid", async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const image = requireValue(held.image, 'the image')
			const { dimension } = TINY_HYBRID_ARCHITECTURE
			const singles = await Promise.all(
				[0, 1, 2, 3].map((row) =>
					buildSequenceImage(1, 1, dimension, 0).then((single): ImageEmbedding => ({
						...single,
						values: image.values.slice(row * dimension, (row + 1) * dimension),
						digest: `${image.digest.slice(0, 63)}${row}`,
					})),
				),
			)
			const wide: ImageEmbedding = { ...image, grid: { ...image.grid, columns: 4, rows: 1 } }
			const sequences: ReadonlyArray<readonly SequenceEntry[]> = [
				[72, image, 101],
				[72, ...singles, 101],
				[72, wide, 101],
			]
			const readings = await Promise.all(
				sequences.map(async (sequence) => {
					const backbone = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
					onTestFinished(() => backbone.destroy())
					return backbone.predict(sequence)
				}),
			)
			const [grid, split, flat] = readings.map((reading) => requireValue(reading, 'a reading'))
			expect(readings.every((reading) => reading.every(Number.isFinite))).toBe(true)
			expect(matchesBits(requireValue(grid, 'grid'), requireValue(split, 'split'))).toBe(false)
			expect(matchesBits(requireValue(grid, 'grid'), requireValue(flat, 'flat'))).toBe(false)
			expect(matchesBits(requireValue(split, 'split'), requireValue(flat, 'flat'))).toBe(false)
		})

		it('reuses the cache past an image of the digest and grid it holds, and runs cold past another image', async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const image = requireValue(held.image, 'the image')
			const other = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 4)
			const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
			const recording = createRecordingExecutor(options.executor)
			const backbone = new Backbone({ ...options, executor: recording.executor })
			onTestFinished(() => backbone.destroy())
			const counts: Array<number | undefined> = []
			const readings: Float32Array[] = []
			for (const sequence of [
				[72, image, 101],
				[72, image, 101, 108],
				[72, other, 101, 108],
			]) {
				const before = recording.multiplies.count
				readings.push(await backbone.predict(sequence))
				counts.push(recording.multiplies.calls[before]?.[0].count)
			}
			expect(counts).toStrictEqual([6, 1, 7])
			const fresh = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
			onTestFinished(() => fresh.destroy())
			expect(
				matchesBits(
					requireValue(readings[1], 'the extension'),
					await fresh.predict([72, image, 101, 108]),
				),
			).toBe(true)
		})

		it('refuses an image on a base without rotary sections, one of another width or an empty grid, a sequence ending with an image, and one past the limit, with ARGUMENT', async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const image = requireValue(held.image, 'the image')
			const backbone = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
			onTestFinished(() => backbone.destroy())
			const plain = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => plain.destroy())
			const narrow: ImageEmbedding = { ...image, values: image.values.slice(1) }
			const empty: ImageEmbedding = { ...image, grid: { ...image.grid, columns: 0 } }
			const large = await buildSequenceImage(5, 5, TINY_HYBRID_ARCHITECTURE.dimension, 5)
			await expect(plain.predict([72, image, 101])).rejects.toMatchObject({
				code: 'ARGUMENT',
				context: { index: 1 },
			})
			for (const sequence of [[72, narrow, 101], [72, empty, 101], [72, image], [large]]) {
				await expect(backbone.predict(sequence)).rejects.toMatchObject({ code: 'ARGUMENT' })
			}
		})
	})

	describe('verify()', () => {
		const prompt: readonly number[] = [72, 101, 108]
		const round: readonly number[] = [108, 111, 32]
		const wide: readonly number[] = [...round, 72, 101, 108, 111, 33, 10]

		it('gives each of the last rows the logits a one-token predict gives at that row, bit for bit, on a hybrid and an attention base', async () => {
			for (const base of [HYBRID, BASE]) {
				const backbone = new Backbone(await createRoundOptions(base, 16))
				onTestFinished(() => backbone.destroy())
				const result = await backbone.verify([...prompt, ...round], 3)
				const expected = await Promise.all(
					[1, 2, 3].map((count) => predictCold(base, [...prompt, ...round.slice(0, count)], 16)),
				)
				expect(
					result.logits.map((row, index) => matchesBits(row, expected[index] ?? row)),
				).toStrictEqual([true, true, true])
				expect(
					matchesBits(requireValue(result.logits[0], 'row 0'), requireValue(expected[1], 'row 1')),
				).toBe(false)
			}
		})

		it('gives each of the last rows the final state a one-row round gives at that row, bit for bit', async () => {
			const backbone = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => backbone.destroy())
			const result = await backbone.verify([...prompt, ...round], 3)
			const singles = await Promise.all(
				[1, 2, 3].map(async (count) => {
					const single = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
					onTestFinished(() => single.destroy())
					const reading = await single.verify([...prompt, ...round.slice(0, count)], 1)
					return requireValue(reading.states[0], 'the state')
				}),
			)
			expect(
				result.states.map((row, index) => matchesBits(row, singles[index] ?? row)),
			).toStrictEqual([true, true, true])
			expect(result.states.map((row) => row.length)).toStrictEqual([32, 32, 32])
			expect(
				matchesBits(requireValue(singles[0], 'row 0'), requireValue(singles[1], 'row 1')),
			).toBe(false)
		})

		it('returns the delta blocks to the kept rows after a round, forwarding the replacement alone, to the bits of a backbone that never ran the rejected rows', async () => {
			const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
			const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
			const deltas = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
			const keeps: ReadonlyArray<readonly number[]> = [
				[...prompt, 9],
				[...prompt, 108, 200],
				[...prompt, 108, 111, 7],
			]
			for (const kept of keeps) {
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const recording = createRecordingExecutor(options.executor)
				const backbone = new Backbone({ ...options, executor: recording.executor })
				onTestFinished(() => backbone.destroy())
				await backbone.verify([...prompt, ...round], 3)
				const before = recording.multiplies.count
				const logits = await backbone.predict(kept)
				const never = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const clean = new Backbone(never)
				onTestFinished(() => clean.destroy())
				await clean.predict(kept.slice(0, -1))
				const expected = await clean.predict(kept)
				const states = [options, never].map(({ context }) =>
					deltas.map((cache) =>
						readRegion(
							context.memory,
							cache.window,
							cache.matrix + values * head * head - cache.window,
						),
					),
				)
				expect(recording.multiplies.calls[before]?.[0].count).toBe(1)
				expect(matchesBits(logits, expected)).toBe(true)
				expect(
					(states[0] ?? []).map((state, index) => matchesBits(state, states[1]?.[index] ?? state)),
				).toStrictEqual([true, true, true])
			}
		})

		it('runs cold after a round when a sequence leaves the list before its rows, or after a call between', async () => {
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingExecutor(options.executor)
			const backbone = new Backbone({ ...options, executor: recording.executor })
			onTestFinished(() => backbone.destroy())
			const counts: Array<number | undefined> = []
			const readings: Float32Array[] = []
			await backbone.verify([...prompt, ...round], 3)
			const short = [72, 9]
			const before = recording.multiplies.count
			readings.push(await backbone.predict(short))
			counts.push(recording.multiplies.calls[before]?.[0].count)
			await backbone.verify([...prompt, ...round], 3)
			await backbone.predict([...prompt, ...round, 5])
			const branched = [...prompt, 108, 200]
			const after = recording.multiplies.count
			readings.push(await backbone.predict(branched))
			counts.push(recording.multiplies.calls[after]?.[0].count)
			expect(counts).toStrictEqual([2, 5])
			expect(
				matchesBits(
					requireValue(readings[0], 'the short reading'),
					await predictCold(HYBRID, short, TINY_HYBRID_LIMIT),
				),
			).toBe(true)
			expect(
				matchesBits(
					requireValue(readings[1], 'the branched reading'),
					await predictCold(HYBRID, branched, TINY_HYBRID_LIMIT),
				),
			).toBe(true)
		})

		it('rejects an aborted round with ABORT and leaves the next predict at the bits of a fresh backbone', async () => {
			const controller = new AbortController()
			const held = { at: 0 }
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingExecutor(options.executor, (count) => {
				if (count === held.at) controller.abort()
			})
			const backbone = new Backbone({ ...options, executor: recording.executor })
			onTestFinished(() => backbone.destroy())
			await backbone.predict(prompt)
			held.at = recording.multiplies.count + 2
			await expect(
				backbone.verify([...prompt, ...round], 3, controller.signal),
			).rejects.toMatchObject({
				code: 'ABORT',
			})
			await expect(
				backbone.verify([...prompt, ...round], 3, AbortSignal.abort()),
			).rejects.toMatchObject({ code: 'ABORT' })
			const sequence = [...prompt, 108, 200]
			expect(
				matchesBits(
					await backbone.predict(sequence),
					await predictCold(HYBRID, sequence, TINY_HYBRID_LIMIT),
				),
			).toBe(true)
		})

		it('refuses a count outside 1 to ROUND_ROWS, an image among the checked rows, and a memory that ends before the round, with ARGUMENT, and verifies an untied base', async () => {
			const options = await createRoundOptions(buildRotaryHybridBase(), TINY_HYBRID_LIMIT)
			const backbone = new Backbone(options)
			onTestFinished(() => backbone.destroy())
			const image = await buildSequenceImage(1, 2, TINY_HYBRID_ARCHITECTURE.dimension, 6)
			for (const count of [0, ROUND_ROWS + 1, 1.5, Number.NaN]) {
				await expect(backbone.verify([...prompt, ...round], count)).rejects.toMatchObject({
					code: 'ARGUMENT',
					context: { count },
				})
			}
			await expect(backbone.verify([72, image, 101], 2)).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
			const bytes = options.context.memory.buffer.byteLength
			const short = new Backbone({ ...options, weights: { ...options.weights, length: bytes } })
			await expect(short.verify([...prompt, ...round], 3)).rejects.toMatchObject({
				code: 'ARGUMENT',
				context: { bytes },
			})
			const untied = new Backbone({ ...options, tied: false })
			const verified = await untied.verify([...prompt, ...round], 3)
			expect(verified.logits).toHaveLength(3)
		})

		it.for([5, ROUND_ROWS])(
			'gives each of the last %s rows the logits a one-token predict gives at that row, bit for bit, and refuses one row past ROUND_ROWS, on a hybrid and an attention base',
			async (count) => {
				for (const base of [HYBRID, BASE]) {
					const backbone = new Backbone(await createRoundOptions(base, TINY_HYBRID_LIMIT))
					onTestFinished(() => backbone.destroy())
					const sequence = [...prompt, ...wide.slice(0, count)]
					const result = await backbone.verify(sequence, count)
					const expected = await Promise.all(
						Array.from({ length: count }, (_, row) =>
							predictCold(base, sequence.slice(0, prompt.length + row + 1), TINY_HYBRID_LIMIT),
						),
					)
					expect(result.logits).toHaveLength(count)
					expect(
						result.logits.map((row, index) => matchesBits(row, expected[index] ?? row)),
					).toStrictEqual(Array.from({ length: count }, () => true))
					await expect(
						backbone.verify([...prompt, ...wide, 7], ROUND_ROWS + 1),
					).rejects.toMatchObject({ code: 'ARGUMENT', context: { count: ROUND_ROWS + 1 } })
				}
			},
		)

		it('returns the delta blocks to the kept rows after a 5-row round, to the bits of a backbone that never ran the rejected rows', async () => {
			const { values, head } = requireValue(TINY_HYBRID_ARCHITECTURE.delta, 'the delta blocks')
			const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
			const deltas = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
			const rejected = wide.slice(0, 5)
			const keeps: ReadonlyArray<readonly number[]> = [
				[...prompt, 7],
				[...prompt, ...rejected.slice(0, 2), 200],
				[...prompt, ...rejected.slice(0, 4), 9],
			]
			for (const kept of keeps) {
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const recording = createRecordingExecutor(options.executor)
				const backbone = new Backbone({ ...options, executor: recording.executor })
				onTestFinished(() => backbone.destroy())
				await backbone.verify([...prompt, ...rejected], rejected.length)
				const before = recording.multiplies.count
				const logits = await backbone.predict(kept)
				const never = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const clean = new Backbone(never)
				onTestFinished(() => clean.destroy())
				await clean.predict(kept.slice(0, -1))
				const expected = await clean.predict(kept)
				const states = [options, never].map(({ context }) =>
					deltas.map((cache) =>
						readRegion(
							context.memory,
							cache.window,
							cache.matrix + values * head * head - cache.window,
						),
					),
				)
				expect(recording.multiplies.calls[before]?.[0].count).toBe(1)
				expect(matchesBits(logits, expected)).toBe(true)
				expect(
					(states[0] ?? []).map((state, index) => matchesBits(state, states[1]?.[index] ?? state)),
				).toStrictEqual((states[0] ?? []).map(() => true))
			}
		})
	})

	describe('a round from row 0', () => {
		it.for(ROUND_RESET_CASES)(
			"predicts $name to a cold backbone's bits after the round, in the strict and the fast mode",
			async ({ round, count, after }) => {
				for (const strict of [true, false]) {
					const options = { executor: new SerialExecutor(), strict, limit: TINY_HYBRID_LIMIT }
					const warm = await createBackbone(new MemorySource(HYBRID), options)
					onTestFinished(() => warm.destroy())
					const cold = await createBackbone(new MemorySource(HYBRID), {
						...options,
						executor: new SerialExecutor(),
					})
					onTestFinished(() => cold.destroy())
					await warm.predict(ROUND_RESET_PREFIX)
					const result = requireValue(await warm.verify?.(round, count), 'the round')
					expect(result.logits).toHaveLength(count)
					const logits = await warm.predict(after)
					expect(matchesBits(logits, await cold.predict(after))).toBe(true)
				}
			},
		)

		it('checks each row of a later round to the logits of a cold predict of its prefix, in the strict and the fast mode', async () => {
			const later = [5, 6, 9, 10]
			for (const strict of [true, false]) {
				const options = { executor: new SerialExecutor(), strict, limit: TINY_HYBRID_LIMIT }
				const warm = await createBackbone(new MemorySource(HYBRID), options)
				onTestFinished(() => warm.destroy())
				await warm.predict(ROUND_RESET_PREFIX)
				await warm.verify?.([5, 6, 7], 3)
				const result = requireValue(await warm.verify?.(later, 2), 'the later round')
				const expected = await Promise.all(
					[later.slice(0, 3), later].map(async (prefix) => {
						const cold = await createBackbone(new MemorySource(HYBRID), {
							...options,
							executor: new SerialExecutor(),
						})
						onTestFinished(() => cold.destroy())
						return cold.predict(prefix)
					}),
				)
				expect(
					result.logits.map((row, index) =>
						matchesBits(row, requireValue(expected[index], 'the cold row')),
					),
				).toStrictEqual([true, true])
			}
		})

		it("generates a prompt to a fresh backbone's tokens after a round from row 0 over it, in the strict and the fast mode", async () => {
			const opening = [72, 101, 108]
			for (const strict of [true, false]) {
				const options = { executor: new SerialExecutor(), strict, limit: TINY_HYBRID_LIMIT }
				const warm = await createBackbone(new MemorySource(HYBRID), options)
				onTestFinished(() => warm.destroy())
				const fresh = await createBackbone(new MemorySource(HYBRID), {
					...options,
					executor: new SerialExecutor(),
				})
				onTestFinished(() => fresh.destroy())
				await warm.predict([1, 2, 3, 4, 5, 6])
				const round = requireValue(await warm.verify?.(opening, opening.length), 'the round')
				expect(round.logits).toHaveLength(opening.length)
				const [tokens] = await collectDrafterGeneration(warm.generate(opening, { limit: 4 }))
				const [expected] = await collectDrafterGeneration(fresh.generate(opening, { limit: 4 }))
				expect(tokens).toStrictEqual(expected)
			}
		})
	})

	describe('generate()', () => {
		const prompt: readonly number[] = [72, 101, 108, 108, 111]
		const held: { draft?: Uint8Array<ArrayBuffer>; rotary?: Uint8Array<ArrayBuffer> } = {}
		beforeAll(() => {
			held.draft = buildTinyDrafterFile()
			held.rotary = buildRotaryHybridBase()
		})

		it('yields the tokens and reason of a generation without the drafter, at 1, 2, and 4 proposals a step, in the strict and the fast mode', async () => {
			const draft = requireValue(held.draft, 'the draft file')
			for (const strict of [true, false]) {
				const alone = await createBackbone(new MemorySource(HYBRID), {
					executor: new SerialExecutor(),
					strict,
					limit: TINY_HYBRID_LIMIT,
				})
				onTestFinished(() => alone.destroy())
				const [tokens, result] = await collectDrafterGeneration(alone.generate(prompt))
				const [capped] = await collectDrafterGeneration(alone.generate(prompt, { limit: 7 }))
				expect(result).toStrictEqual({ reason: 'context' })
				for (const count of [1, 2, 4]) {
					const backbone = await createBackbone(new MemorySource(HYBRID), {
						executor: new SerialExecutor(),
						strict,
						limit: TINY_HYBRID_LIMIT,
					})
					onTestFinished(() => backbone.destroy())
					const drafter = await createDrafter(new MemorySource(draft), {
						backbone,
						executor: new SerialExecutor(),
						count,
					})
					onTestFinished(() => drafter.destroy())
					const [drafted, ended] = await collectDrafterGeneration(
						backbone.generate(prompt, { drafter }),
					)
					expect([drafted, ended.reason]).toStrictEqual([tokens, 'context'])
					expect(ended.drafter?.generated).toBeGreaterThan(0)
					const [cut, stopped] = await collectDrafterGeneration(
						backbone.generate(prompt, { drafter, limit: 7 }),
					)
					expect([cut, stopped.reason]).toStrictEqual([capped, 'limit'])
				}
			}
		})

		it('keeps every proposal of a drafter that proposes the continuation, none of one that proposes another, and some of one that errs every third token, yielding the same tokens', async () => {
			for (const strict of [true, false]) {
				const alone = await createBackbone(new MemorySource(HYBRID), {
					executor: new SerialExecutor(),
					strict,
					limit: TINY_HYBRID_LIMIT,
				})
				onTestFinished(() => alone.destroy())
				const [tokens] = await collectDrafterGeneration(alone.generate(prompt))
				const backbone = await createBackbone(new MemorySource(HYBRID), {
					executor: new SerialExecutor(),
					strict,
					limit: TINY_HYBRID_LIMIT,
				})
				onTestFinished(() => backbone.destroy())
				const scripts = [
					[...prompt, ...tokens],
					[...prompt, ...tokens.map((token) => (token + 1) % 264)],
					[
						...prompt,
						...tokens.map((token, index) => (index % 3 === 2 ? (token + 1) % 264 : token)),
					],
				]
				const [right, wrong, partial] = await Promise.all(
					scripts.map(async (script) => {
						const { drafter } = createScriptedDrafter(backbone.digest, 4, script)
						const [drafted, result] = await collectDrafterGeneration(
							backbone.generate(prompt, { drafter }),
						)
						expect(drafted).toStrictEqual(tokens)
						return requireValue(result.drafter, 'the drafter counts')
					}),
				)
				expect(right?.accepted).toBe(right?.generated)
				expect(right?.generated).toBeGreaterThan(0)
				expect(wrong).toMatchObject({ accepted: 0 })
				expect(wrong?.generated).toBeGreaterThan(0)
				expect(partial?.accepted).toBeGreaterThan(0)
				expect(partial?.accepted).toBeLessThan(partial?.generated ?? 0)
			}
		})

		it('draws each position with the sampler in turn, preserving exact uncoupled parity for scripted and T=0 drafters and deterministic maximal coupling at T > 0', async () => {
			const draft = requireValue(held.draft, 'the draft file')
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const sampler = { temperature: 0.9, topK: 40, seed: 7 }
			const [tokens] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler) }),
			)
			const { drafter: scripted } = createScriptedDrafter(backbone.digest, 2, [
				...prompt,
				...tokens,
			])
			const drafter = await createDrafter(new MemorySource(draft), {
				backbone,
				executor: new SerialExecutor(),
				count: 2,
			})
			onTestFinished(() => drafter.destroy())
			const [scriptedTokens] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler), drafter: scripted }),
			)
			expect(scriptedTokens).toStrictEqual(tokens)

			const [greedyPlain] = await collectDrafterGeneration(backbone.generate(prompt, { limit: 6 }))
			const [greedyDrafted] = await collectDrafterGeneration(
				backbone.generate(prompt, { limit: 6, drafter }),
			)
			expect(greedyDrafted).toStrictEqual(greedyPlain)

			const [coupledFirst, firstResult] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler), drafter }),
			)
			const [coupledSecond] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler), drafter }),
			)
			expect(coupledFirst).toStrictEqual(coupledSecond)
			expect(firstResult.drafter?.generated ?? 0).toBeGreaterThan(0)
			expect(
				coupledFirst.every(
					(token) =>
						Number.isInteger(token) && token >= 0 && token < TINY_HYBRID_ARCHITECTURE.vocabulary,
				),
			).toBe(true)
			expect(tokens.length).toBeGreaterThan(4)
		})

		it('checks up to ROUND_ROWS rows in one verify a step, and chunks the proposals past ROUND_ROWS - 1 into the next, yielding the tokens of a generation without the drafter', async () => {
			const alone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => alone.destroy())
			const [tokens] = await collectDrafterGeneration(alone.generate(prompt))
			for (const [proposing, head] of [
				[ROUND_ROWS - 1, [ROUND_ROWS]],
				[ROUND_ROWS, [ROUND_ROWS, 1]],
			] as const) {
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const recording = createRecordingForward(
					new KernelForward(pickKernelForwardOptions(options)),
				)
				const verify = requireValue(recording.forward.verify, 'the verify of the forward')
				const rows: number[] = []
				const backbone = new Backbone({
					...options,
					forward: {
						...recording.forward,
						verify: async (command) => {
							rows.push(command.count)
							return verify(command)
						},
					},
				})
				onTestFinished(() => backbone.destroy())
				const { drafter } = createScriptedDrafter(backbone.digest, proposing, [
					...prompt,
					...tokens,
				])
				const [drafted, result] = await collectDrafterGeneration(
					backbone.generate(prompt, { drafter }),
				)
				expect(drafted).toStrictEqual(tokens)
				expect(rows.slice(0, head.length)).toStrictEqual([...head])
				expect(Math.max(...rows)).toBeLessThanOrEqual(ROUND_ROWS)
				expect(result.drafter?.accepted).toBe(result.drafter?.generated)
				expect(result.drafter?.generated).toBeGreaterThan(proposing)
			}
		})

		it('draws deterministic in-vocabulary tokens under coupled drafting at a temperature above zero with a drafter that proposes 5 tokens a step', async () => {
			const draft = requireValue(held.draft, 'the draft file')
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const drafter = await createDrafter(new MemorySource(draft), {
				backbone,
				executor: new SerialExecutor(),
				count: 5,
			})
			onTestFinished(() => drafter.destroy())
			const sampler = { temperature: 0.9, topK: 40, seed: 7 }
			const [first, firstResult] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler), drafter }),
			)
			const [second] = await collectDrafterGeneration(
				backbone.generate(prompt, { sampler: createSampler(sampler), drafter }),
			)
			expect(drafter.count).toBe(5)
			expect(first).toStrictEqual(second)
			expect(first.length).toBeGreaterThan(1)
			expect(firstResult.drafter?.generated ?? 0).toBeGreaterThan(0)
			expect(
				first.every(
					(token) =>
						Number.isInteger(token) && token >= 0 && token < TINY_HYBRID_ARCHITECTURE.vocabulary,
				),
			).toBe(true)
		})

		it('emits one token event per yielded token, before the generator yields it, without and with a drafter', async () => {
			const heard = createRecorder<[token: number, forced: boolean]>()
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
				on: { token: heard.handler },
			})
			onTestFinished(() => backbone.destroy())
			const alone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => alone.destroy())
			const [tokens] = await collectDrafterGeneration(alone.generate(prompt, { limit: 9 }))
			expect(tokens.length).toBeGreaterThan(1)
			expect(
				await collectHeardGeneration(backbone.generate(prompt, { limit: 9 }), heard),
			).toStrictEqual(tokens.map((token, index) => [token, index + 1]))
			const { drafter } = createScriptedDrafter(backbone.digest, 2, [...prompt, ...tokens])
			expect(
				await collectHeardGeneration(backbone.generate(prompt, { drafter, limit: 9 }), heard),
			).toStrictEqual(tokens.map((token, index) => [token, tokens.length + index + 1]))
			expect(heard.calls).toStrictEqual([...tokens, ...tokens].map((token) => [token, false]))
		})

		it('reports the first, prefill, decode, draft, and restore metrics over a drafted generation that rejects every proposal', async () => {
			const heard = createRecorder<[name: InferMetricName, value: number]>()
			const alone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => alone.destroy())
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
				on: { metric: heard.handler },
			})
			onTestFinished(() => backbone.destroy())
			const [tokens] = await collectDrafterGeneration(alone.generate(prompt, { limit: 9 }))
			const { drafter } = createScriptedDrafter(backbone.digest, 2, [
				...prompt,
				...tokens.map((token) => (token + 1) % 264),
			])
			const [drafted, ended] = await collectDrafterGeneration(
				backbone.generate(prompt, { drafter, limit: 9 }),
			)
			expect(drafted).toStrictEqual(tokens)
			expect(ended.drafter?.accepted).toBe(0)
			expect(Array.from(new Set(heard.calls.map(([name]) => name))).toSorted()).toStrictEqual([
				'decode',
				'draft',
				'first',
				'prefill',
				'restore',
			])
			for (const [, value] of heard.calls) {
				expect(Number.isFinite(value)).toBe(true)
				expect(value).toBeGreaterThanOrEqual(0)
			}
			expect(heard.calls.filter(([name]) => name === 'first')).toHaveLength(1)
			expect(heard.calls.filter(([name]) => name === 'first' || name === 'decode')).toHaveLength(
				tokens.length,
			)
			const order = heard.calls.map(([name]) => name)
			expect(order.indexOf('first')).toBeLessThan(order.indexOf('decode'))
		})

		it('reports the first and decode metrics of a generation without a drafter, one per yielded token', async () => {
			const heard = createRecorder<[name: InferMetricName, value: number]>()
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
				on: { metric: heard.handler },
			})
			onTestFinished(() => backbone.destroy())
			const [tokens] = await collectDrafterGeneration(backbone.generate(prompt, { limit: 5 }))
			const names = heard.calls.map(([name]) => name)
			expect(names.filter((name) => name === 'first' || name === 'decode')).toHaveLength(
				tokens.length,
			)
			expect(names.filter((name) => name === 'first')).toHaveLength(1)
			expect(names).toContain('prefill')
			expect(names.indexOf('first')).toBeLessThan(names.indexOf('decode'))
			expect(names.indexOf('prefill')).toBeLessThan(names.indexOf('first'))
			expect(names).not.toContain('draft')
		})

		it('keeps the tokens and the final logits bit for bit with a metric listener attached, without and with a drafter, in the strict mode', async () => {
			const heard = createRecorder<[name: InferMetricName, value: number]>()
			const plain = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => plain.destroy())
			const metered = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
				on: { metric: heard.handler },
			})
			onTestFinished(() => metered.destroy())
			const [tokens] = await collectDrafterGeneration(plain.generate(prompt, { limit: 9 }))
			const script = [
				...prompt,
				...tokens.map((token, index) => (index % 3 === 2 ? (token + 1) % 264 : token)),
			]
			for (const drafting of [false, true]) {
				const runs: Array<readonly [readonly number[], GenerationResult, string]> = []
				for (const backbone of [plain, metered]) {
					const { drafter } = createScriptedDrafter(backbone.digest, 2, script)
					const [yielded, result] = await collectDrafterGeneration(
						backbone.generate(prompt, drafting ? { drafter, limit: 9 } : { limit: 9 }),
					)
					const logits = await backbone.predict([...prompt, ...yielded])
					runs.push([yielded, result, await digestBytes(new Uint8Array(logits.slice().buffer))])
				}
				expect(runs[1]).toStrictEqual(runs[0])
			}
			expect(heard.count).toBeGreaterThan(0)
		})

		it('isolates a throwing token listener through the error handler: the generation yields every token', async () => {
			const failure = new Error('the listener threw')
			const errors = createRecorder<[error: unknown, event: string]>()
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
				on: {
					token: () => {
						throw failure
					},
				},
				error: errors.handler,
			})
			onTestFinished(() => backbone.destroy())
			const alone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => alone.destroy())
			const [tokens, result] = await collectDrafterGeneration(
				backbone.generate(prompt, { limit: 9 }),
			)
			expect([tokens, result]).toStrictEqual(
				await collectDrafterGeneration(alone.generate(prompt, { limit: 9 })),
			)
			expect(tokens.length).toBeGreaterThan(1)
			expect(errors.calls).toStrictEqual(tokens.map(() => [failure, 'token']))
		})

		it('reaches a listener added through the emitter after creation, and destroys the emitter with the backbone', async () => {
			const heard = createRecorder<[token: number, forced: boolean]>()
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const emitter = requireValue(backbone.emitter, 'the emitter')
			emitter.on('token', heard.handler)
			const [tokens] = await collectDrafterGeneration(backbone.generate(prompt, { limit: 9 }))
			expect(heard.calls).toStrictEqual(tokens.map((token) => [token, false]))
			expect(emitter.destroyed).toBe(false)
			await backbone.destroy()
			expect(emitter.destroyed).toBe(true)
		})

		it('hands the drafter the whole sequence and one state per position but the last, from the prompt and its first draw on', async () => {
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const [tokens] = await collectDrafterGeneration(backbone.generate(prompt, { limit: 9 }))
			const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [
				...prompt,
				...tokens,
			])
			const [drafted, result] = await collectDrafterGeneration(
				backbone.generate(prompt, { drafter, limit: 9 }),
			)
			expect(drafted).toStrictEqual(tokens)
			expect(proposals.calls.at(0)).toStrictEqual([[...prompt, tokens[0]], prompt.length])
			expect(proposals.calls.every(([sequence, states]) => states === sequence.length - 1)).toBe(
				true,
			)
			expect(proposals.calls.map(([sequence]) => sequence.length)).toStrictEqual([6, 9, 12])
			// Steps from 6, 9, and 12 tokens propose 2, 2, and 1: the last leaves one token of the cap of 9.
			expect(result.drafter).toStrictEqual({ accepted: 5, generated: 5 })
		})

		it('hands the sampler a history that stays as it was handed after the later steps, with and without a drafter', async () => {
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const [tokens] = await collectDrafterGeneration(backbone.generate(prompt, { limit: 9 }))
			const { drafter } = createScriptedDrafter(backbone.digest, 2, [...prompt, ...tokens])
			for (const options of [{}, { drafter }]) {
				const keeping = createKeepingSampler()
				const [drawn] = await collectDrafterGeneration(
					backbone.generate(prompt, { ...options, sampler: keeping.sampler, limit: 9 }),
				)
				expect(drawn).toStrictEqual(tokens)
				expect(keeping.histories.count).toBeGreaterThan(1)
				expect(keeping.histories.calls.map(([kept]) => [...kept])).toStrictEqual(
					keeping.histories.calls.map(([, copy]) => copy),
				)
			}
		})

		it('turns the drafter off while the prompt holds an image: no proposal, no drafter counts, and the tokens of a generation without one', async () => {
			const rotary = requireValue(held.rotary, 'the rotary base')
			const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
			const backbone = await createBackbone(new MemorySource(rotary), {
				executor: new SerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const sequence = [72, image, 101, 108]
			const [tokens, result] = await collectDrafterGeneration(backbone.generate(sequence))
			const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [])
			const [drafted, ended] = await collectDrafterGeneration(
				backbone.generate(sequence, { drafter }),
			)
			expect([drafted, ended]).toStrictEqual([tokens, result])
			expect([ended.reason, ended.drafter, proposals.count]).toStrictEqual([
				'context',
				undefined,
				0,
			])
			expect(tokens).toHaveLength(TINY_HYBRID_LIMIT - 7)
		})

		it('refuses a drafter that proposes for another base with BINDING on its first next()', async () => {
			const backbone = await createBackbone(new MemorySource(HYBRID), {
				executor: new SerialExecutor(),
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const { drafter, proposals } = createScriptedDrafter('0'.repeat(64), 2, [])
			const generation = backbone.generate(prompt, { drafter })
			await expect(generation.next()).rejects.toMatchObject({
				code: 'BINDING',
				context: { base: '0'.repeat(64), digest: backbone.digest },
			})
			expect(proposals.count).toBe(0)
		})

		it("predicts a cold backbone's bits after a drafted generation that follows a round, whose delta state it drops, in the strict and the fast mode", async () => {
			const after = [5, 6, 7, 8, 12]
			for (const strict of [true, false]) {
				const options = { strict, limit: TINY_HYBRID_LIMIT }
				const warm = await createBackbone(new MemorySource(HYBRID), {
					...options,
					executor: new SerialExecutor(),
				})
				onTestFinished(() => warm.destroy())
				const cold = await createBackbone(new MemorySource(HYBRID), {
					...options,
					executor: new SerialExecutor(),
				})
				onTestFinished(() => cold.destroy())
				await warm.verify?.([20, 21, 22, 23, 24], 2)
				const { drafter } = createScriptedDrafter(warm.digest, 2, [])
				const [drafted] = await collectDrafterGeneration(
					warm.generate([5, 6, 7, 8, 9, 10, 11], { drafter, limit: 1 }),
				)
				expect(drafted).toHaveLength(1)
				expect(matchesBits(await warm.predict(after), await cold.predict(after))).toBe(true)
			}
		})

		it("predicts a cold backbone's bits after an aborted drafted generation of a longer prompt, whose unfinished rows it never claims, in the strict and the fast mode", async () => {
			const after = [1, 2, 3, 9]
			for (const strict of [true, false]) {
				const controller = new AbortController()
				const recording = createRecordingExecutor(new SerialExecutor(), (count) => {
					if (count === HYBRID_ABORT_MULTIPLY) controller.abort()
				})
				const options = { strict, limit: TINY_HYBRID_LIMIT }
				const warm = await createBackbone(new MemorySource(HYBRID), {
					...options,
					executor: recording.executor,
				})
				onTestFinished(() => warm.destroy())
				const cold = await createBackbone(new MemorySource(HYBRID), {
					...options,
					executor: new SerialExecutor(),
				})
				onTestFinished(() => cold.destroy())
				await warm.predict([1, 2, 3])
				expect(recording.multiplies.count).toBe(HYBRID_ABORT_MULTIPLY - 1)
				const { drafter } = createScriptedDrafter(warm.digest, 2, [])
				const generation = warm.generate([1, 2, 3, 4, 5, 6], { drafter }, controller.signal)
				await expect(generation.next()).rejects.toMatchObject({ code: 'ABORT' })
				// The prompt's first block ran whole before the next block's check threw.
				expect(recording.multiplies.count).toBe(HYBRID_ABORT_MULTIPLY + 3)
				expect(matchesBits(await warm.predict(after), await cold.predict(after))).toBe(true)
			}
		})
	})

	describe('forward', () => {
		const sequence: readonly number[] = [72, 101, 108, 108, 111]

		it('runs every call through the forward its options hold, naming the rows the caches hold, and destroys that forward', async () => {
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const feature = await backbone.embed(sequence, 2)
			const short = await backbone.predict(sequence.slice(0, 3))
			const longer = await backbone.predict(sequence.slice(0, 4))
			const round = await backbone.verify([...sequence, 32, 9], 3)
			const branched = await backbone.predict([...sequence, 32, 5])
			expect(recording.commands.calls).toStrictEqual([
				['embed', undefined],
				['predict', 0],
				['predict', 3],
				['verify', 4],
				['restore', undefined],
				['predict', 6],
			])
			const fresh = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => fresh.destroy())
			expect(matchesBits(feature, await fresh.embed(sequence, 2))).toBe(true)
			expect(
				matchesBits(short, await predictCold(HYBRID, sequence.slice(0, 3), TINY_HYBRID_LIMIT)),
			).toBe(true)
			expect(
				matchesBits(longer, await predictCold(HYBRID, sequence.slice(0, 4), TINY_HYBRID_LIMIT)),
			).toBe(true)
			expect(
				matchesBits(
					requireValue(round.logits[2], 'the last row'),
					await predictCold(HYBRID, [...sequence, 32, 9], TINY_HYBRID_LIMIT),
				),
			).toBe(true)
			expect(Object.keys(round).toSorted()).toStrictEqual(['logits', 'states'])
			expect(
				matchesBits(branched, await predictCold(HYBRID, [...sequence, 32, 5], TINY_HYBRID_LIMIT)),
			).toBe(true)
			await backbone.destroy()
			expect(recording.commands.calls.at(-1)).toStrictEqual(['destroy', undefined])
			await expect(backbone.predict(sequence)).rejects.toMatchObject({ code: 'DESTROYED' })
		})

		it("runs a drafted generation's prompt through one prefill from position 0, then one verify a step after the rows it holds", async () => {
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const fresh = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => fresh.destroy())
			const prompt = [...sequence, 32, 9, 44]
			const [tokens] = await collectDrafterGeneration(fresh.generate(prompt, { limit: 5 }))
			const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [
				...prompt,
				...tokens,
			])
			const [drafted] = await collectDrafterGeneration(
				backbone.generate(prompt, { drafter, limit: 5 }),
			)
			expect(drafted).toStrictEqual(tokens)
			expect(proposals.calls.at(0)).toStrictEqual([[...prompt, tokens[0]], prompt.length])
			// The first draw follows the prefill; the step from 9 tokens checks 3 rows, and the one from
			// 12, with no room left to propose, checks 1.
			expect(recording.commands.calls).toStrictEqual([
				['prefill', 0],
				['verify', prompt.length],
				['verify', prompt.length + 3],
			])
		})

		it('claims no row of a sequence whose final projection faults, so the next predict of it runs cold to the bits of a fresh backbone', async () => {
			const fault = new Error('projection fault')
			const held = { at: 0 }
			const options = await createBackboneOptions(BASE, 12)
			const recording = createRecordingExecutor(options.executor, (count) => {
				if (count === held.at) throw fault
			})
			const backbone = new Backbone({ ...options, executor: recording.executor })
			onTestFinished(() => backbone.destroy())
			const tokens = STATES[2] ?? []
			// Each block runs four projections, so the multiply after the last block's is the readout.
			held.at = 4 * TINY_ARCHITECTURE.layers + 1
			await expect(backbone.predict(tokens)).rejects.toBe(fault)
			const before = recording.multiplies.count
			expect(before).toBe(held.at)
			const logits = await backbone.predict(tokens)
			expect(recording.multiplies.calls[before]?.[0].count).toBe(tokens.length)
			expect(matchesBits(logits, await predictCold(BASE, tokens, 12))).toBe(true)
			const again = recording.multiplies.count
			await backbone.predict(tokens)
			expect(recording.multiplies.calls[again]?.[0].count).toBe(1)
		})

		it('refuses verify and a generation with a drafter with UNSUPPORTED over a forward that runs no rounds, and embeds, predicts, and generates through it', async () => {
			const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({
				...options,
				forward: createRoundlessForward(recording.forward),
			})
			onTestFinished(() => backbone.destroy())
			const refusal = await backbone.verify(sequence, 1).catch((caught: unknown) => caught)
			expect(isInferError(refusal)).toBe(true)
			expect(refusal).toMatchObject({
				code: 'UNSUPPORTED',
				message: expect.stringContaining('verify'),
			})
			const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [])
			await expect(backbone.generate(sequence, { drafter }).next()).rejects.toMatchObject({
				code: 'UNSUPPORTED',
			})
			expect([proposals.count, recording.commands.count]).toStrictEqual([0, 0])
			const fresh = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => fresh.destroy())
			const [tokens, result] = await collectDrafterGeneration(
				backbone.generate(sequence, { limit: 3 }),
			)
			expect([tokens, result]).toStrictEqual(
				await collectDrafterGeneration(fresh.generate(sequence, { limit: 3 })),
			)
			expect(matchesBits(await backbone.embed(sequence, 3), await fresh.embed(sequence, 3))).toBe(
				true,
			)
			expect(tokens.length).toBeGreaterThan(0)
			expect(
				recording.commands.calls.every(
					([operation]) => operation === 'predict' || operation === 'embed',
				),
			).toBe(true)
			await expect(fresh.verify(sequence, 1)).resolves.toMatchObject({
				logits: [expect.any(Float32Array)],
			})
		})
	})

	describe('slots', () => {
		const one: readonly number[] = [72, 101, 108]
		const two: readonly number[] = [263, 0, 5]
		const three: readonly number[] = [33, 17, 90]

		it.each([
			['an attention base', BASE, 16],
			['a hybrid base', HYBRID, TINY_HYBRID_LIMIT],
		] as const)(
			"keeps each conversation's slot on %s, so its next turn forwards only the tokens past its slot and draws a cold backbone's tokens",
			async (_, base, limit) => {
				const options = await createBackboneOptions(base, limit)
				const recording = createRecordingForward(
					new KernelForward(pickKernelForwardOptions(options)),
				)
				const backbone = new Backbone({ ...options, forward: recording.forward, slots: 2 })
				onTestFinished(() => backbone.destroy())
				const cold = new Backbone(await createBackboneOptions(base, limit))
				onTestFinished(() => cold.destroy())
				const [first] = await collectGeneration(backbone.generate(one, { limit: 3, slot: 'one' }))
				const [second] = await collectGeneration(backbone.generate(two, { limit: 3, slot: 'two' }))
				const again = [...one, ...first, 32]
				const later = [...two, ...second, 9]
				const [third] = await collectGeneration(backbone.generate(again, { limit: 2, slot: 'one' }))
				const [fourth] = await collectGeneration(
					backbone.generate(later, { limit: 2, slot: 'two' }),
				)
				// Each turn of 3 tokens forwards its prompt and 2 drawn tokens, so its slot holds 5 rows; the
				// next turn's prompt repeats those 5 rows, and its 2 new rows run from row 5.
				expect(recording.commands.calls).toStrictEqual([
					['predict', 0],
					['predict', 3],
					['predict', 4],
					['save', 5],
					['predict', 0],
					['predict', 3],
					['predict', 4],
					['save', 5],
					['load', 5],
					['predict', 5],
					['predict', 7],
					['save', 8],
					['load', 5],
					['predict', 5],
					['predict', 7],
				])
				const [coldFirst] = await collectGeneration(cold.generate(one, { limit: 3 }))
				const [coldSecond] = await collectGeneration(cold.generate(two, { limit: 3 }))
				const [coldThird] = await collectGeneration(cold.generate(again, { limit: 2 }))
				const [coldFourth] = await collectGeneration(cold.generate(later, { limit: 2 }))
				expect([first, second, third, fourth]).toStrictEqual([
					coldFirst,
					coldSecond,
					coldThird,
					coldFourth,
				])
			},
		)

		it('drops the parked slot used least recently when every slot is held, so that conversation starts cold and the others continue', async () => {
			const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, slots: 2 })
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => cold.destroy())
			const [first] = await collectGeneration(backbone.generate(one, { limit: 1, slot: 'one' }))
			const [second] = await collectGeneration(backbone.generate(two, { limit: 1, slot: 'two' }))
			await collectGeneration(backbone.generate(three, { limit: 1, slot: 'three' }))
			const resumed = [...two, ...second, 5]
			const dropped = [...one, ...first, 5]
			const [kept] = await collectGeneration(backbone.generate(resumed, { limit: 1, slot: 'two' }))
			const [restarted] = await collectGeneration(
				backbone.generate(dropped, { limit: 1, slot: 'one' }),
			)
			// A turn of 1 token forwards its prompt alone, so its slot holds 3 rows. The third key drops
			// the first, parked earliest; the second resumes from its 3 rows, and the first runs from 0.
			expect(recording.commands.calls).toStrictEqual([
				['predict', 0],
				['save', 3],
				['predict', 0],
				['save', 3],
				['predict', 0],
				['save', 3],
				['load', 3],
				['predict', 3],
				['save', 5],
				['predict', 0],
			])
			const [coldKept] = await collectGeneration(cold.generate(resumed, { limit: 1 }))
			const [coldRestarted] = await collectGeneration(cold.generate(dropped, { limit: 1 }))
			expect([kept, restarted]).toStrictEqual([coldKept, coldRestarted])
		})

		it('hands a new key the one slot with its rows when the backbone keeps one slot, so the shared prefix decides what it reuses', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const [first] = await collectGeneration(backbone.generate(one, { limit: 2, slot: 'one' }))
			const shared = [...one, ...first, 9]
			const [tokens] = await collectGeneration(backbone.generate(shared, { limit: 1, slot: 'two' }))
			expect(recording.commands.calls).toStrictEqual([
				['predict', 0],
				['predict', 3],
				['predict', 4],
			])
			const cold = new Backbone(await createBackboneOptions(BASE, 16))
			onTestFinished(() => cold.destroy())
			const [coldTokens] = await collectGeneration(cold.generate(shared, { limit: 1 }))
			expect(tokens).toStrictEqual(coldTokens)
		})

		it('refuses a slots option that is no positive integer with ARGUMENT, more than one slot over a forward that saves no cache with UNSUPPORTED, and a slot key that is no string with ARGUMENT', async () => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			expect(captureError(() => new Backbone({ ...options, slots: 0 }))).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('slots'),
			})
			expect(captureError(() => new Backbone({ ...options, slots: 1.5 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			expect(
				captureError(
					() =>
						new Backbone({
							...options,
							forward: createRoundlessForward(new KernelForward(pickKernelForwardOptions(options))),
							slots: 2,
						}),
				),
			).toMatchObject({ code: 'UNSUPPORTED', message: expect.stringContaining('save or load') })
			const backbone = new Backbone({ ...options, slots: 2 })
			// A JavaScript caller's options reach the generation untyped.
			const generation: AsyncGenerator<number, GenerationResult> = Reflect.apply(
				backbone.generate,
				backbone,
				[one, { slot: 7 }],
			)
			const refusal = await generation.next().catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('slot') })
		})
	})

	describe('shift', () => {
		const prompt: readonly number[] = [72, 101, 108, 108, 111]

		// Row 1 of s2-context's outcomes: the shift is off by default.
		it('ends with context at the limit without a shift, and sends the forward no shift', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const [tokens, reason] = await collectGeneration(backbone.generate(prompt))
			expect([tokens.length, reason]).toStrictEqual([11, 'context'])
			expect(recording.commands.calls.map(([operation]) => operation)).not.toContain('shift')
		})

		// Row 3's structure on the tiny Llama decoder, as llama.cpp's `pre_decode` shifts: at a limit of
		// 16 the cache holds 15 rows when the sequence fills it; keeping 2 leaves 13, so the shift drops
		// 6, and the next step forwards the drawn token alone from row 9.
		it('drops the rows after the kept ones through the forward each time the sequence fills the limit, forwards the drawn token alone after each shift, and draws to its cap', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const [tokens, reason] = await collectGeneration(
				backbone.generate(prompt, { limit: 20, shift: { keep: 2 } }),
			)
			expect([tokens.length, reason]).toStrictEqual([20, 'limit'])
			expect(recording.commands.calls).toStrictEqual([
				['predict', 0],
				...[5, 6, 7, 8, 9, 10, 11, 12, 13, 14].map((past) => ['predict', past]),
				['shift', 6],
				...[9, 10, 11, 12, 13, 14].map((past) => ['predict', past]),
				['shift', 6],
				...[9, 10, 11].map((past) => ['predict', past]),
			])
		})

		it('drops the given count of rows, and lets the cap win over the shift when the token that fills the limit is the last it admits', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const [capped, ended] = await collectGeneration(
				backbone.generate(prompt, { limit: 11, shift: { keep: 2 } }),
			)
			const [, shifted] = await collectGeneration(
				backbone.generate(prompt, { limit: 13, shift: { keep: 2, discard: 3 } }),
			)
			expect([capped.length, ended, shifted]).toStrictEqual([11, 'limit', 'limit'])
			expect(recording.commands.calls.filter(([operation]) => operation === 'shift')).toStrictEqual(
				[['shift', 3]],
			)
		})

		// Row 4 on the tiny hybrid base: at a limit of 24 the cache holds 23 rows when the sequence fills
		// it; keeping 3 leaves 20, so the cut drops 10 and keeps 14 tokens, which run cold from row 0.
		it("cuts a hybrid generation to its kept tokens once it fills the limit, then draws a cold backbone's tokens over them, the first step's logits bit for bit", async () => {
			const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => backbone.destroy())
			const keeping = createKeepingSampler()
			const [tokens, reason] = await collectGeneration(
				backbone.generate(prompt, { limit: 25, shift: { keep: 3 }, sampler: keeping.sampler }),
			)
			const full = [...prompt, ...tokens.slice(0, 19)]
			const kept = [...full.slice(0, 3), ...full.slice(13)]
			const cold = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
			onTestFinished(() => cold.destroy())
			const [after] = await collectGeneration(cold.generate(kept, { limit: 6 }))
			const logits = await cold.predict(kept)
			expect([tokens.length, reason, kept.length]).toStrictEqual([25, 'limit', 14])
			expect(tokens.slice(19)).toStrictEqual(after)
			expect(
				matchesBits(
					requireValue(keeping.logits.calls[19], 'the first step after the cut')[0],
					logits,
				),
			).toBe(true)
			expect(recording.commands.calls.slice(19)).toStrictEqual([
				['predict', 0],
				...[14, 15, 16, 17, 18].map((past) => ['predict', past]),
			])
		})

		it('refuses a keep or a discard that is no count with ARGUMENT, and a shift beside a drafter or over an image with UNSUPPORTED', async () => {
			const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
			const backbone = new Backbone(options)
			onTestFinished(() => backbone.destroy())
			const { drafter } = createScriptedDrafter(backbone.digest, 2, [])
			const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
			const refusals = await Promise.all(
				[
					backbone.generate(prompt, { shift: { keep: -1 } }),
					backbone.generate(prompt, { shift: { keep: 1.5 } }),
					backbone.generate(prompt, { shift: { discard: 0 } }),
					backbone.generate(prompt, { shift: {}, drafter }),
					backbone.generate([72, image, 101], { shift: {} }),
				].map((generation) => generation.next().catch((caught: unknown) => caught)),
			)
			expect(refusals).toMatchObject([
				{ code: 'ARGUMENT' },
				{ code: 'ARGUMENT' },
				{ code: 'ARGUMENT' },
				{ code: 'UNSUPPORTED', message: expect.stringContaining('drafter') },
				{ code: 'UNSUPPORTED', message: expect.stringContaining('image') },
			])
		})
	})

	describe('adapt()', () => {
		it('serializes behind in-flight forwards, clears active and parked caches on digest or scale change, preserves caches when unchanged, and matches unadapted base bit-for-bit at scale 0', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, slots: 2 })
			onTestFinished(() => backbone.destroy())
			const adapterA = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(
						backbone.architecture,
						[
							[0, 'attn_q'],
							[1, 'ffn_gate'],
						],
						{
							base: backbone.digest,
							seed: 19,
						},
					),
				),
			)
			const adapterB = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(
						backbone.architecture,
						[
							[0, 'attn_k'],
							[2, 'ffn_down'],
						],
						{
							base: backbone.digest,
							seed: 41,
						},
					),
				),
			)
			const unadapted = await backbone.predict([72, 101, 108])
			// Queue an adapt behind an in-flight predict so the predict finishes unadapted first.
			const inFlight = backbone.predict([72, 101, 108, 111])
			const switched = backbone.adapt(adapterA)
			const [beforeSwitch] = await Promise.all([inFlight, switched])
			expect(backbone.adapter).toBe(adapterA)
			const coldUnadapted = await predictCold(BASE, [72, 101, 108, 111], 16)
			expect(matchesBits(beforeSwitch, coldUnadapted)).toBe(true)

			const beforeAdaptPredict = recording.commands.calls.length
			const adapted = await backbone.predict([72, 101, 108])
			expect(recording.commands.calls[beforeAdaptPredict]).toStrictEqual(['predict', 0])
			expect(matchesBits(adapted, unadapted)).toBe(false)

			// Same (digest, scale) preserves active and parked caches.
			await collectGeneration(backbone.generate([72, 101], { limit: 1, slot: 'one' }))
			await collectGeneration(backbone.generate([263, 0], { limit: 1, slot: 'two' }))
			const beforeSame = recording.commands.calls.length
			await backbone.adapt(adapterA, { scale: 1 })
			await collectGeneration(backbone.generate([72, 101], { limit: 1, slot: 'one' }))
			expect(
				recording.commands.calls.slice(beforeSame).some(([operation]) => operation === 'load'),
			).toBe(true)

			// Rescaling clears active and parked caches.
			const beforeRescale = recording.commands.calls.length
			await backbone.adapt(adapterA, { scale: 0 })
			expect(backbone.adapter?.scale).toBe(0)
			const zeroScale = await backbone.predict([72, 101, 108])
			expect(matchesBits(zeroScale, unadapted)).toBe(true)
			expect(
				recording.commands.calls
					.slice(beforeRescale)
					.find(([operation]) => operation === 'predict'),
			).toStrictEqual(['predict', 0])
			const beforeSlotAfterClear = recording.commands.calls.length
			await collectGeneration(backbone.generate([72, 101], { limit: 1, slot: 'one' }))
			expect(
				recording.commands.calls
					.slice(beforeSlotAfterClear)
					.some(([operation]) => operation === 'load'),
			).toBe(false)

			// Switching digest clears cache and produces distinct logits from adapterA.
			await backbone.adapt(adapterB)
			const adaptedB = await backbone.predict([72, 101, 108])
			expect(matchesBits(adaptedB, adapted)).toBe(false)
			expect(matchesBits(adaptedB, unadapted)).toBe(false)

			// Clearing adapter returns to base logits bit-for-bit.
			await backbone.adapt(undefined)
			expect(backbone.adapter).toBeUndefined()
			expect(matchesBits(await backbone.predict([72, 101, 108]), unadapted)).toBe(true)
		})

		it('refuses mismatched binding with BINDING, non-finite scale with ARGUMENT, unsupported forward with UNSUPPORTED, aborted signal with ABORT, and calls after destroy with DESTROYED', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const backbone = new Backbone(options)
			onTestFinished(() => backbone.destroy())
			const valid = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(backbone.architecture, [[0, 'attn_q']], { base: backbone.digest }),
				),
			)
			const wrongDigest = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(backbone.architecture, [[0, 'attn_q']], { base: 'f'.repeat(64) }),
				),
			)
			const badPair = buildAdapterPair(backbone.architecture, 0, 'attn_q')
			const wrongShape = new Adapter({
				digest: 'e'.repeat(64),
				family: backbone.architecture.family,
				alpha: 4,
				base: backbone.digest,
				pairs: [
					{
						...badPair,
						columns: badPair.columns + 2,
						down: new Float32Array(badPair.rank * (badPair.columns + 2)),
					},
				],
			})
			await expect(backbone.adapt(wrongDigest)).rejects.toMatchObject({ code: 'BINDING' })
			await expect(backbone.adapt(wrongShape)).rejects.toMatchObject({ code: 'BINDING' })
			await expect(backbone.adapt(valid, { scale: Number.NaN })).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
			await expect(backbone.adapt(valid, { signal: AbortSignal.abort() })).rejects.toMatchObject({
				code: 'ABORT',
			})

			const roundlessOptions = await createBackboneOptions(BASE, 16)
			const roundless = new Backbone({
				...roundlessOptions,
				forward: createRoundlessForward(
					new KernelForward(pickKernelForwardOptions(roundlessOptions)),
				),
			})
			onTestFinished(() => roundless.destroy())
			await expect(roundless.adapt(valid)).rejects.toMatchObject({ code: 'UNSUPPORTED' })
			await expect(roundless.adapt(valid, { scale: 0 })).resolves.toBeUndefined()

			await backbone.destroy()
			await expect(backbone.adapt(valid)).rejects.toMatchObject({ code: 'DESTROYED' })
		})
	})

	describe('score(), prefixes(), and section()', () => {
		it('matches step-by-step predict cross-entropy loss and logprobs within 1e-5 on tied llama, untied llama, and hybrid qwen35 (Claim S4-C1) with prompt-exclusion negative control', async () => {
			const cases = [
				['tied llama', BASE, [1, 2, 3, 4, 5, 6], 2],
				['untied llama', UNTIED, [1, 2, 3, 4, 5], 2],
				['hybrid qwen35', HYBRID, [72, 101, 108, 111, 33, 10], 3],
			] as const
			for (const [, bytes, sequence, prompt] of cases) {
				const backbone = await createBackbone(new MemorySource(bytes), {
					executor: new SerialExecutor(),
					strict: true,
					limit: 16,
				})
				onTestFinished(() => backbone.destroy())
				const actual = await requireValue(backbone.score).call(backbone, sequence, { prompt })
				const reference = await computeStepScoreReference(backbone, sequence, prompt)
				expect(actual.count).toBe(sequence.length - prompt)
				expect(actual.logprobs.length).toBe(actual.count)
				expect(Math.abs(actual.loss - reference.loss)).toBeLessThanOrEqual(1e-5)
				for (let index = 0; index < actual.count; index += 1) {
					expect(
						Math.abs((actual.logprobs[index] ?? 0) - (reference.logprobs[index] ?? 0)),
					).toBeLessThanOrEqual(1e-5)
				}
				// Negative control: scoring with prompt = 1 includes leading prompt tokens, producing
				// a different count and loss than excluding them with prompt > 1.
				const unmasked = await requireValue(backbone.score).call(backbone, sequence, { prompt: 1 })
				expect(unmasked.count).toBe(sequence.length - 1)
				expect(unmasked.count).toBeGreaterThan(actual.count)
				expect(Math.abs(unmasked.loss - actual.loss)).toBeGreaterThan(1e-4)
			}
		})

		it('computes single-pass prefix embeddings matching separate embed calls within 1e-6 on llama and qwen35 (Claim S4-C8) with 1/(t+1) divisor negative control', async () => {
			const cases = [
				['llama', BASE, Uint32Array.of(1, 2, 3, 4, 5), 1],
				['llama full', BASE, Uint32Array.of(1, 2, 3, 4, 5), TINY_ARCHITECTURE.layers],
				['qwen35', HYBRID, Uint32Array.of(72, 101, 108, 111, 33), 2],
				[
					'qwen35 full',
					HYBRID,
					Uint32Array.of(72, 101, 108, 111, 33),
					TINY_HYBRID_ARCHITECTURE.layers,
				],
			] as const
			for (const [, bytes, tokens, depth] of cases) {
				const backbone = await createBackbone(new MemorySource(bytes), {
					executor: new SerialExecutor(),
					strict: true,
					limit: 16,
				})
				onTestFinished(() => backbone.destroy())
				const dimension = backbone.architecture.dimension
				const packed = await requireValue(backbone.prefixes).call(backbone, tokens, { depth })
				expect(packed.length).toBe(tokens.length * dimension)
				for (let t = 0; t < tokens.length; t += 1) {
					const single = await backbone.embed(Array.from(tokens.subarray(0, t + 1)), depth)
					const slice = packed.subarray(t * dimension, (t + 1) * dimension)
					let maxDiff = 0
					for (let lane = 0; lane < dimension; lane += 1) {
						maxDiff = Math.max(maxDiff, Math.abs((slice[lane] ?? 0) - (single[lane] ?? 0)))
					}
					expect(maxDiff).toBeLessThanOrEqual(1e-6)
				}
				// Negative control: using the total sequence length L instead of t + 1 as divisor
				// scales prefix t = 0 wrong by factor L and fails the 1e-6 tolerance.
				const firstSingle = await backbone.embed(Array.from(tokens.subarray(0, 1)), depth)
				const firstSlice = packed.subarray(0, dimension)
				let wrongDiff = 0
				for (let lane = 0; lane < dimension; lane += 1) {
					const wrongValue = (firstSlice[lane] ?? 0) / tokens.length
					wrongDiff = Math.max(wrongDiff, Math.abs(wrongValue - (firstSingle[lane] ?? 0)))
				}
				expect(wrongDiff).toBeGreaterThan(1e-3)
			}
		})

		it('attaches and clears full-rank section patches without mutating base weights and invalidates cached state on digest change', async () => {
			const options = await createBackboneOptions(BASE, 16)
			const layout = computeMemoryLayout(options.context.architecture, 16)
			const baseSnapshot = new Uint8Array(options.context.memory.buffer).slice(
				layout.weights,
				options.weights.length,
			)
			const backbone = new Backbone(options)
			onTestFinished(() => backbone.destroy())
			const tokens = [1, 2, 3, 4]
			const unpatched = await backbone.predict(tokens)
			const patchBytes = buildFixtureSectionGGUF({
				family: backbone.architecture.family,
				base: backbone.digest,
				entries: [
					buildSectionEntry(backbone.architecture, 'ffn_down', 0, 0.25),
					buildSectionEntry(backbone.architecture, 'output_norm', undefined, 0.5),
				],
			})
			const patch = await createSection(new MemorySource(patchBytes), { backbone })
			await requireValue(backbone.section).call(backbone, patch)
			expect(backbone.patch?.digest).toBe(patch.digest)
			const patched = await backbone.predict(tokens)
			expect(matchesBits(patched, unpatched)).toBe(false)
			// Base weight bytes in WASM memory remain 100% immutable.
			const afterSnapshot = new Uint8Array(options.context.memory.buffer).slice(
				layout.weights,
				options.weights.length,
			)
			expect(afterSnapshot).toStrictEqual(baseSnapshot)
			// Clearing restores exact unpatched predictions and invalidates cache cleanly.
			await requireValue(backbone.section).call(backbone, undefined)
			expect(backbone.patch).toBeUndefined()
			const restored = await backbone.predict(tokens)
			expect(matchesBits(restored, unpatched)).toBe(true)

			// Refuses mismatched section binding and unsupported forward.
			const badPatch = new Section({
				digest: 'a'.repeat(64),
				family: 'llama',
				base: 'b'.repeat(64),
				entries: [buildSectionEntry(backbone.architecture, 'output_norm')],
			})
			await expect(requireValue(backbone.section).call(backbone, badPatch)).rejects.toMatchObject({
				code: 'BINDING',
			})
		})
	})

	describe('unrolled advance and verify selection', () => {
		it('uses advance() on greedy warm generation without emitting decode prefill metrics and passes selection: 1 to verify()', async () => {
			const options = await createRoundOptions(BASE, 24)
			const selectable = createSelectionForward(
				new KernelForward(pickKernelForwardOptions(options)),
			)
			const baselineOpts = await createRoundOptions(BASE, 24)
			const baseline = new Backbone(baselineOpts)
			const metricNames: InferMetricName[] = []
			const backbone = new Backbone({
				...options,
				forward: selectable.forward,
				on: { metric: (name) => metricNames.push(name) },
			})
			onTestFinished(async () => {
				await baseline.destroy()
				await backbone.destroy()
			})

			const prompt = [72, 101, 108]
			const [expectedTokens, expectedReason] = await collectGeneration(
				baseline.generate(prompt, { limit: 7, sampler: createSampler({ temperature: 0 }) }),
			)
			const [actualTokens, actualReason] = await collectGeneration(
				backbone.generate(prompt, { limit: 7, sampler: createSampler({ temperature: 0 }) }),
			)
			expect(actualReason).toBe(expectedReason)
			expect(actualTokens).toStrictEqual(expectedTokens)
			expect(selectable.calls.calls[0]).toStrictEqual(['select', 0, 1, 1])
			expect(selectable.calls.calls.some(([op, , count]) => op === 'advance' && count === 4)).toBe(
				true,
			)
			expect(metricNames).toContain('first')
			expect(metricNames.filter((name) => name === 'prefill')).toHaveLength(1)
			expect(metricNames.filter((name) => name === 'decode')).toHaveLength(6)

			// Verify speculative decoding passes selection: 1 into verify() and matches greedy generation.
			const beforeVerify = selectable.calls.calls.length
			const { drafter } = createScriptedDrafter(backbone.digest, 2, actualTokens)
			const drafted: number[] = []
			for await (const token of backbone.generate(prompt, { limit: 6, drafter })) {
				drafted.push(token)
			}
			expect(drafted).toStrictEqual(actualTokens.slice(0, 6))
			expect(
				selectable.calls.calls
					.slice(beforeVerify)
					.some(([op, , , selection]) => op === 'verify' && selection === 1),
			).toBe(true)
		})

		it('stops cleanly on early EOS inside an advance() batch and breaks stale tokens on mid-generation adapt()', async () => {
			const options = await createRoundOptions(BASE, 24)
			const inner = createSelectionForward(new KernelForward(pickKernelForwardOptions(options)))
			const eosToken = options.tokenizer.ends[0] ?? 2
			const eosForward = createMockAdvanceForward(
				inner.forward,
				Uint32Array.of(10, eosToken, 11, 12),
				Float32Array.of(1, 2, 3, 4),
			)
			const eosBackbone = new Backbone({ ...options, forward: eosForward })
			onTestFinished(() => eosBackbone.destroy())
			const [eosTokens, eosReason] = await collectGeneration(
				eosBackbone.generate([72, 101, 108], {
					limit: 6,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			// Token 0 comes from warm select(1); then advance() yields 10 followed by eosToken and stops immediately.
			expect(eosReason).toBe('end')
			expect(eosTokens.length).toBe(2)
			expect(eosTokens[1]).toBe(10)

			// Verify mid-generation adapt() mutates epoch inside an advance() batch and re-predicts with the adapter.
			const adaptOpts = await createRoundOptions(BASE, 24)
			const adaptSelectable = createSelectionForward(
				new KernelForward(pickKernelForwardOptions(adaptOpts)),
			)
			const backbone = new Backbone({ ...adaptOpts, forward: adaptSelectable.forward })
			const refOpts = await createRoundOptions(BASE, 24)
			const refBackbone = new Backbone(refOpts)
			onTestFinished(async () => {
				await backbone.destroy()
				await refBackbone.destroy()
			})
			const adapter = await createAdapter(
				new MemorySource(
					buildTinyAdapterGGUF(
						backbone.architecture,
						[
							[0, 'attn_q'],
							[1, 'ffn_gate'],
						],
						{ base: backbone.digest, seed: 37 },
					),
				),
			)
			await refBackbone.adapt(adapter)
			const prompt = [72, 101, 108]
			const gen = backbone.generate(prompt, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
			})
			const step0 = await gen.next()
			const step1 = await gen.next()
			expect(step0.done).toBe(false)
			expect(step1.done).toBe(false)
			const firstTwo = [Number(step0.value), Number(step1.value)]
			await backbone.adapt(adapter)
			const tailActual: number[] = []
			for await (const token of gen) {
				tailActual.push(token)
			}
			const [tailExpected] = await collectGeneration(
				refBackbone.generate([...prompt, ...firstTwo], {
					limit: 4,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(tailActual).toStrictEqual(tailExpected)
		})

		it('advances Sampler RNG state identically to select(1) for temperature > 0 topK === 1 and refuses NaN advance logits', async () => {
			const optsA = await createRoundOptions(BASE, 24)
			const selA = createSelectionForward(new KernelForward(pickKernelForwardOptions(optsA)))
			const bbAdv = new Backbone({ ...optsA, forward: selA.forward })

			const optsB = await createRoundOptions(BASE, 24)
			const selB = createSelectionForward(new KernelForward(pickKernelForwardOptions(optsB)))
			const { advance: _drop, ...rest } = selB.forward
			const stepOnly: SelectForwardInterface = rest
			const bbStep = new Backbone({
				...optsB,
				forward: stepOnly,
			})
			onTestFinished(async () => {
				await bbAdv.destroy()
				await bbStep.destroy()
			})

			const samplerAdv = createSampler({ temperature: 0.8, topK: 1, seed: 42 })
			const samplerStep = createSampler({ temperature: 0.8, topK: 1, seed: 42 })
			const [toksAdv] = await collectGeneration(
				bbAdv.generate([72, 101, 108], { limit: 6, sampler: samplerAdv }),
			)
			const [toksStep] = await collectGeneration(
				bbStep.generate([72, 101, 108], { limit: 6, sampler: samplerStep }),
			)
			expect(toksAdv).toStrictEqual(toksStep)
			// Verify downstream RNG streams stay in exact lockstep on a multi-candidate draw.
			expect(
				requireValue(samplerAdv.select).call(samplerAdv, {
					ids: Uint32Array.of(1, 2),
					logits: Float32Array.of(1.5, 1.5),
				}),
			).toBe(
				requireValue(samplerStep.select).call(samplerStep, {
					ids: Uint32Array.of(1, 2),
					logits: Float32Array.of(1.5, 1.5),
				}),
			)

			// Refuses NaN logit returned from advance() with ARGUMENT rather than yielding an unchecked token.
			const nanOpts = await createRoundOptions(BASE, 24)
			const nanInner = createSelectionForward(new KernelForward(pickKernelForwardOptions(nanOpts)))
			const nanBackbone = new Backbone({
				...nanOpts,
				forward: createMockAdvanceForward(
					nanInner.forward,
					Uint32Array.of(10, 11, 12, 13),
					Float32Array.of(1, Number.NaN, 3, 4),
				),
			})
			onTestFinished(() => nanBackbone.destroy())
			await expect(
				collectGeneration(
					nanBackbone.generate([72, 101, 108], {
						limit: 4,
						sampler: createSampler({ temperature: 0 }),
					}),
				),
			).rejects.toMatchObject({ code: 'ARGUMENT' })
		})

		it('selects on the device with the sampler bias and penalties, token for token with the full-logit path, and keeps advance off', async () => {
			const ends = (await createBackboneOptions(BASE, 24)).tokenizer.ends
			const ignore = Object.fromEntries(ends.map((id) => [id, Number.NEGATIVE_INFINITY]))
			const image = await buildRoundSequence()
			const runs: ReadonlyArray<
				readonly [
					name: string,
					base: Uint8Array<ArrayBuffer>,
					limit: number,
					prompt: readonly SequenceEntry[],
					options: SamplerOptions,
				]
			> = [
				...SELECT_PENALTY_CASES.map(
					([name, options]) => [name, BASE, 24, [72, 101, 108, 108, 72], options] as const,
				),
				['ignore_eos, greedy', BASE, 24, [72, 101, 108], { temperature: 0, bias: ignore }],
				[
					'ignore_eos, sampled',
					BASE,
					24,
					[72, 101, 108],
					{ temperature: 1, topK: 8, presence: 1.5, bias: ignore, seed: 5 },
				],
				[
					'an image prompt',
					buildRotaryHybridBase(),
					TINY_HYBRID_LIMIT,
					image,
					{ temperature: 0, presence: 1.5 },
				],
			]
			const readings = await Promise.all(
				runs.map(async ([name, base, limit, prompt, options]) => {
					const plain = await createBackboneOptions(base, limit)
					const device = await createBackboneOptions(base, limit)
					const selectable = createSelectionForward(
						new KernelForward(pickKernelForwardOptions(device)),
					)
					const { commands } = selectable
					const reference = new Backbone({
						...plain,
						forward: createRecordingForward(new KernelForward(pickKernelForwardOptions(plain)))
							.forward,
					})
					const backbone = new Backbone({ ...device, forward: selectable.forward })
					onTestFinished(async () => {
						await reference.destroy()
						await backbone.destroy()
					})
					const want = await collectGeneration(
						reference.generate(prompt, { limit: 8, sampler: createSampler(options) }),
					)
					const got = await collectGeneration(
						backbone.generate(prompt, { limit: 8, sampler: createSampler(options) }),
					)
					const { bias, penalty } = resolveSelectAdjustment(options)
					return {
						name,
						got,
						want,
						carried: commands.calls.map(([command]) => ({
							bias: command.bias,
							penalty: command.penalty,
						})),
						expected: commands.calls.map(() => ({ bias, penalty })),
						selected: commands.calls.length,
						advanced: selectable.calls.calls.some(([operation]) => operation === 'advance'),
						ended: got[0].some((token) => ends.includes(token)),
					}
				}),
			)
			expect(readings.map(({ name, got }) => [name, got])).toStrictEqual(
				readings.map(({ name, want }) => [name, want]),
			)
			expect(readings.map(({ name, carried }) => [name, carried])).toStrictEqual(
				readings.map(({ name, expected }) => [name, expected]),
			)
			expect(readings.every(({ selected }) => selected > 0)).toBe(true)
			expect(readings.map(({ advanced }) => advanced)).toStrictEqual(readings.map(() => false))
			expect(
				readings
					.filter(({ name }) => name.startsWith('ignore_eos'))
					.map(({ got, ended }) => [got[1], ended]),
			).toStrictEqual([
				['limit', false],
				['limit', false],
			])
		})

		it('selects with a penalty window across a context shift only while the shifted sequence holds the history window', async () => {
			const readings = await Promise.all(
				[2, 64].map(async (window) => {
					const plain = await createBackboneOptions(BASE, 16)
					const device = await createBackboneOptions(BASE, 16)
					const inner = new KernelForward(pickKernelForwardOptions(device))
					const selectable = createSelectionForward(inner)
					const reference = new Backbone({
						...plain,
						forward: createRecordingForward(new KernelForward(pickKernelForwardOptions(plain)))
							.forward,
					})
					const backbone = new Backbone({
						...device,
						forward: { ...selectable.forward, shift: async (command) => inner.shift(command) },
					})
					onTestFinished(async () => {
						await reference.destroy()
						await backbone.destroy()
					})
					const options = { temperature: 0, presence: 1.5, window }
					const shift = { keep: 2 }
					const want = await collectGeneration(
						reference.generate([72, 101, 108], {
							limit: 20,
							shift,
							sampler: createSampler(options),
						}),
					)
					const got = await collectGeneration(
						backbone.generate([72, 101, 108], {
							limit: 20,
							shift,
							sampler: createSampler(options),
						}),
					)
					return {
						got,
						want,
						selected: selectable.calls.calls.filter(([operation]) => operation === 'select').length,
					}
				}),
			)
			expect(readings.map(({ got }) => got)).toStrictEqual(readings.map(({ want }) => want))
			expect(readings.map(({ got }) => got[0].length)).toStrictEqual([20, 20])
			// A window of 2 survives every shift; a window of 64 reaches past the shifted sequence.
			const [narrow, wide] = readings.map(({ selected }) => selected)
			expect(narrow).toBe(20)
			expect(wide).toBeGreaterThan(0)
			expect(wide).toBeLessThan(20)
		})

		it('keeps a verify round off device selection when the greedy sampler carries a penalty or bias', async () => {
			const prompt = [72, 101, 108, 108, 72]
			const readings = await Promise.all(
				[
					{ temperature: 0, presence: 1.5 },
					{ temperature: 0, bias: { 108: Number.NEGATIVE_INFINITY } },
				].map(async (options) => {
					const plain = await createRoundOptions(BASE, 24)
					const device = await createRoundOptions(BASE, 24)
					const selectable = createSelectionForward(
						new KernelForward(pickKernelForwardOptions(device)),
					)
					const reference = new Backbone(plain)
					const backbone = new Backbone({ ...device, forward: selectable.forward })
					onTestFinished(async () => {
						await reference.destroy()
						await backbone.destroy()
					})
					const [want] = await collectGeneration(
						reference.generate(prompt, { limit: 6, sampler: createSampler(options) }),
					)
					const { drafter } = createScriptedDrafter(backbone.digest, 2, want)
					const [got] = await collectGeneration(
						backbone.generate(prompt, { limit: 6, drafter, sampler: createSampler(options) }),
					)
					return {
						got,
						want,
						selections: selectable.calls.calls
							.filter(([operation]) => operation === 'verify')
							.map(([, , , selection]) => selection),
					}
				}),
			)
			expect(readings.map(({ got }) => got)).toStrictEqual(readings.map(({ want }) => want))
			expect(readings.every(({ selections }) => selections.length > 0)).toBe(true)
			expect(readings.flatMap(({ selections }) => selections)).toStrictEqual(
				readings.flatMap(({ selections }) => selections.map(() => undefined)),
			)
		})

		it.for([
			['the attention base', 0, BASE, 32],
			['the attention base', 1, BASE, 32],
			['the attention base', 2, BASE, 32],
			['the attention base', 3, BASE, 32],
			['the hybrid base', 0, HYBRID, 32],
			['the hybrid base', 1, HYBRID, 32],
			['the hybrid base', 2, HYBRID, 32],
			['the hybrid base', 3, HYBRID, 32],
		] as const)(
			'matches single-step generation token for token on %s when SpanMask transitions out of free phase at batch index %s',
			async ([, transitionIndex, base, limit]) => {
				const { tokenizer, thinkCloseId } = createThinkSchemaTokenizer()
				const schema = {
					type: 'object',
					properties: { ok: { type: 'boolean' } },
					required: ['ok'],
					additionalProperties: false,
				} as const
				const probeOpts = await createRoundOptions(base, limit)
				const probeBackbone = new Backbone({ ...probeOpts, tokenizer })
				onTestFinished(() => probeBackbone.destroy())
				const prompt = [72, 101, 108]
				const [freeTrace] = await collectGeneration(
					probeBackbone.generate(prompt, {
						limit: 8,
						sampler: createSampler({ temperature: 0 }),
					}),
				)
				expect(freeTrace.length).toBeGreaterThanOrEqual(5)
				const advOpts = await createRoundOptions(base, limit)
				const advSelectable = createSelectionForward(
					new KernelForward(pickKernelForwardOptions(advOpts)),
				)
				const advBackbone = new Backbone({
					...advOpts,
					tokenizer,
					forward: advSelectable.forward,
				})
				const stepOpts = await createRoundOptions(base, limit)
				const stepSelectable = createSelectionForward(
					new KernelForward(pickKernelForwardOptions(stepOpts)),
				)
				const { advance: _drop, ...stepOnly } = stepSelectable.forward
				const stepBackbone = new Backbone({
					...stepOpts,
					tokenizer,
					forward: stepOnly,
				})
				onTestFinished(async () => {
					await advBackbone.destroy()
					await stepBackbone.destroy()
				})
				const open = freeTrace.slice(0, 2 + transitionIndex)
				const vocabulary = advOpts.context.architecture.vocabulary
				const advMask = createSpanMask({
					inner: createSchemaMask({
						grammar: compileSchemaGrammar(schema),
						tokenizer,
						vocabulary,
					}),
					open,
				})
				const stepMask = createSpanMask({
					inner: createSchemaMask({
						grammar: compileSchemaGrammar(schema),
						tokenizer,
						vocabulary,
					}),
					open,
				})
				const advRes = await collectGeneration(
					advBackbone.generate(prompt, {
						limit: 16,
						sampler: createSampler({ temperature: 0 }),
						mask: advMask,
					}),
				)
				const stepRes = await collectGeneration(
					stepBackbone.generate(prompt, {
						limit: 16,
						sampler: createSampler({ temperature: 0 }),
						mask: stepMask,
					}),
				)
				expect(advRes).toStrictEqual(stepRes)
				expect(advRes[0].slice(0, 2 + transitionIndex)).toStrictEqual(open)
				expect(
					advSelectable.calls.calls.some(([op, , count]) => op === 'advance' && count === 4),
				).toBe(true)

				// Also verify SpanMask limit-triggered </think>{ transition at the same batch index.
				const limAdvOpts = await createRoundOptions(base, limit)
				const limAdvSel = createSelectionForward(
					new KernelForward(pickKernelForwardOptions(limAdvOpts)),
				)
				const limAdvBb = new Backbone({ ...limAdvOpts, tokenizer, forward: limAdvSel.forward })
				const limStepOpts = await createRoundOptions(base, limit)
				const limStepSel = createSelectionForward(
					new KernelForward(pickKernelForwardOptions(limStepOpts)),
				)
				const { advance: _dropLim, ...limStepOnly } = limStepSel.forward
				const limStepBb = new Backbone({ ...limStepOpts, tokenizer, forward: limStepOnly })
				onTestFinished(async () => {
					await limAdvBb.destroy()
					await limStepBb.destroy()
				})
				const spanLimit = 2 + transitionIndex
				const limAdvRes = await collectGeneration(
					limAdvBb.generate(prompt, {
						limit: 16,
						sampler: createSampler({ temperature: 0 }),
						mask: createSpanMask({
							inner: createSchemaMask({
								grammar: compileSchemaGrammar(schema),
								tokenizer,
								vocabulary,
							}),
							open: [thinkCloseId],
							limit: spanLimit,
						}),
					}),
				)
				const limStepRes = await collectGeneration(
					limStepBb.generate(prompt, {
						limit: 16,
						sampler: createSampler({ temperature: 0 }),
						mask: createSpanMask({
							inner: createSchemaMask({
								grammar: compileSchemaGrammar(schema),
								tokenizer,
								vocabulary,
							}),
							open: [thinkCloseId],
							limit: spanLimit,
						}),
					}),
				)
				expect(limAdvRes).toStrictEqual(limStepRes)
				expect(limAdvRes[0][spanLimit]).toBe(thinkCloseId)
				expect(limAdvRes[0][spanLimit + 1]).toBe('{'.charCodeAt(0))
				expect(limAdvSel.calls.calls.some(([op, , count]) => op === 'advance' && count === 4)).toBe(
					true,
				)
			},
		)
	})

	it.for(DEFERRED_FAMILIES)(
		'matches immediate execution to the bit over an executor that queues its commands from defer to execute, across a predict, its continuation, and a round on %s',
		async ([, base, limit]) => {
			const options = await createRoundOptions(base, limit)
			const inner = options.executor
			const defers = createRecorder<readonly []>()
			// The ring runs each command at once while closed, and queues it from `defer` to `execute`.
			const ring: { closed: number; readonly tasks: Array<() => void> } = { closed: 1, tasks: [] }
			const backbone = new Backbone({
				...options,
				executor: {
					shared: inner.shared,
					start: async (context) => inner.start(context),
					multiply: (command) => {
						ring.tasks.push(() => inner.multiply(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					attend: (command) => {
						ring.tasks.push(() => inner.attend(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					gate: (command) => {
						ring.tasks.push(() => inner.gate(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					convolve: (command) => {
						ring.tasks.push(() => inner.convolve(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					recur: (command) => {
						ring.tasks.push(() => inner.recur(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					normalize: (command) => {
						ring.tasks.push(() => inner.normalize?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					rotate: (command) => {
						ring.tasks.push(() => inner.rotate?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					unit: (command) => {
						ring.tasks.push(() => inner.unit?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					decay: (command) => {
						ring.tasks.push(() => inner.decay?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					add: (command) => {
						ring.tasks.push(() => inner.add?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					copy: (command) => {
						ring.tasks.push(() => inner.copy?.(command))
						ring.tasks.splice(0, ring.closed * ring.tasks.length).forEach((task) => task())
					},
					defer: () => {
						defers.handler()
						ring.closed = 0
					},
					execute: () => {
						ring.closed = 1
						ring.tasks.splice(0).forEach((task) => task())
					},
					destroy: async () => inner.destroy(),
				},
			})
			onTestFinished(() => backbone.destroy())
			const immediate = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => immediate.destroy())
			const head = [72, 101, 108]
			const extended = [72, 101, 108, 108, 111]
			const got = [await backbone.predict(head), await backbone.predict(extended)]
			const round = await backbone.verify([...extended, 32, 33], 2)
			const expected = [await immediate.predict(head), await immediate.predict(extended)]
			const expectedRound = await immediate.verify([...extended, 32, 33], 2)
			const rows = [...expected, ...expectedRound.logits, ...expectedRound.states]
			expect(
				[...got, ...round.logits, ...round.states].map((row, index) =>
					matchesBits(row, requireValue(rows[index], 'the immediate row')),
				),
			).toStrictEqual([true, true, true, true, true, true])
			expect(defers.count).toBeGreaterThan(0)
			expect([ring.closed, ring.tasks.length]).toStrictEqual([1, 0])
		},
	)
})

// Both tiny bases at one limit that holds two cache pages of 16 rows.
const WAVE_CASES = [
	{ name: 'a base of attention blocks', base: BASE, limit: TINY_HYBRID_LIMIT, delta: undefined },
	{ name: 'a base with delta blocks', base: HYBRID, limit: TINY_HYBRID_LIMIT, delta: 'F32' },
] as const
const WAVE_PROMPT = [72, 101, 108, 108, 111]
const WAVE_LONG = Array.from({ length: 20 }, (_, index) => (index * 13 + 5) % 250)

describe('Backbone draft and couple', () => {
	it.each(WAVE_CASES)(
		'drafts a greedy round of the tokens a generation draws, and couples every proposal over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			const direct = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			onTestFinished(() => direct.destroy())
			const [expected] = await collectGeneration(direct.generate(WAVE_PROMPT, { limit: 5 }))
			const round = await drafter.draft({ tokens: WAVE_PROMPT, count: 4 })
			const verdict = await verifier.couple(round)
			expect(round.greedy).toBe(true)
			expect(round.past).toBe(WAVE_PROMPT.length)
			expect(Array.from(round.tokens)).toStrictEqual(WAVE_PROMPT)
			expect(round.binding).toStrictEqual(await computeBindingKey(drafter))
			expect(round.proposals.map((item) => item.token)).toStrictEqual(expected.slice(0, 4))
			expect(round.proposals.every((item) => item.distribution.ids.length === 1)).toBe(true)
			expect([verdict.status, verdict.accepted, verdict.token]).toStrictEqual([
				'settled',
				4,
				expected[4],
			])
			expect(verdict.elapsed).toBeGreaterThanOrEqual(0)
		},
	)

	it.each(WAVE_CASES)(
		'couples a round whose later proposal is wrong, keeping the proposals before it, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const round = await drafter.draft({ tokens: WAVE_PROMPT, count: 4 })
			const first = requireValue(round.proposals[0], 'proposal 0')
			const second = requireValue(round.proposals[1], 'proposal 1')
			const wrong = (second.token + 1) % drafter.architecture.vocabulary
			const verdict = await verifier.couple({
				...round,
				proposals: [
					first,
					{
						token: wrong,
						distribution: { ids: Uint32Array.of(wrong), probabilities: Float64Array.of(1) },
					},
				],
			})
			expect([verdict.status, verdict.accepted, verdict.token]).toStrictEqual([
				'settled',
				1,
				second.token,
			])
		},
	)

	it.each(WAVE_CASES)(
		'settles consecutive rounds that omit their prefix tokens once the verifier holds it, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			const direct = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			onTestFinished(() => direct.destroy())
			const [expected] = await collectGeneration(direct.generate(WAVE_PROMPT, { limit: 8 }))
			const one = await drafter.draft({ tokens: WAVE_PROMPT, count: 3 })
			const first = await verifier.couple(one)
			const next = [...WAVE_PROMPT, ...expected.slice(0, first.accepted + 1)]
			const two = await drafter.draft({ tokens: next, count: 3 })
			const second = await verifier.couple({ ...two, tokens: new Uint32Array(0) })
			expect(first.status).toBe('settled')
			expect(first.token).toBe(expected[first.accepted])
			expect(second.status).toBe('settled')
			expect(second.past).toBe(next.length)
			expect(second.token).toBe(expected[first.accepted + 1 + second.accepted])
		},
	)

	it.each(WAVE_CASES)(
		'answers a round without prefix tokens with a missing verdict where it holds no prefix, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const round = await drafter.draft({ tokens: WAVE_PROMPT, count: 2 })
			const verdict = await verifier.couple({ ...round, tokens: new Uint32Array(0) })
			expect(verdict).toStrictEqual({
				past: WAVE_PROMPT.length,
				accepted: 0,
				token: 0,
				status: 'missing',
				elapsed: 0,
			})
		},
	)

	it.each(WAVE_CASES)(
		'drafts a sampled round whose proposals each carry a capped distribution it drew from, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const again = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => again.destroy())
			onTestFinished(() => verifier.destroy())
			const input = { tokens: WAVE_PROMPT, count: 3, sampler: { temperature: 0.8, seed: 5 } }
			const round = await drafter.draft(input)
			const repeated = await again.draft(input)
			const verdict = await verifier.couple(round)
			const cap = Math.min(DRAFT_SPARSE_LIMIT, drafter.architecture.vocabulary)
			expect(round.greedy).toBe(false)
			expect(round.sampler.seed).toBe(5)
			expect(round.proposals.map((item) => item.distribution.ids.length)).toStrictEqual([
				cap,
				cap,
				cap,
			])
			expect(
				round.proposals.every(
					(item) =>
						item.distribution.ids.includes(item.token) &&
						Math.abs(item.distribution.probabilities.reduce((sum, value) => sum + value, 0) - 1) <
							1e-9,
				),
			).toBe(true)
			expect(repeated.proposals.map((item) => item.token)).toStrictEqual(
				round.proposals.map((item) => item.token),
			)
			expect(verdict.status).toBe('settled')
			expect(verdict.accepted).toBeLessThanOrEqual(3)
		},
	)

	it.each(WAVE_CASES)(
		'ends a round early where the top-two gap falls under the margin, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			const wide = await drafter.draft({ tokens: WAVE_PROMPT, count: 4, margin: 1e9 })
			const none = await drafter.draft({ tokens: WAVE_PROMPT, count: 4, margin: 0 })
			expect(wide.proposals).toHaveLength(1)
			expect(none.proposals).toHaveLength(4)
		},
	)

	it('refuses a prefix that holds an image embedding with UNSUPPORTED', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const image = await buildSequenceImage(2, 2, TINY_ARCHITECTURE.dimension, 5)
		const attempt: unknown = Reflect.apply(backbone.draft, backbone, [{ tokens: [72, image] }])
		await expect(attempt).rejects.toMatchObject({ code: 'UNSUPPORTED' })
	})

	it('refuses a faulty draft input with ARGUMENT, and an aborted signal with ABORT', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const faults = [
			{ tokens: [] },
			{ tokens: [TINY_ARCHITECTURE.vocabulary] },
			{ tokens: Array.from({ length: 16 }, () => 1) },
			{ tokens: WAVE_PROMPT, count: 0 },
			{ tokens: WAVE_PROMPT, margin: -1 },
			{ tokens: WAVE_PROMPT, margin: Number.NaN },
			{ tokens: WAVE_PROMPT, sampler: { temperature: -1 } },
		]
		for (const input of faults) {
			await expect(backbone.draft(input)).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
		await expect(
			backbone.draft({ tokens: WAVE_PROMPT }, AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('refuses a round with another binding key with BINDING, and a faulty round with ARGUMENT', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const round = await drafter.draft({ tokens: WAVE_PROMPT, count: 2 })
		const first = requireValue(round.proposals[0], 'proposal 0')
		await expect(verifier.couple({ ...round, binding: new Uint8Array(8) })).rejects.toMatchObject({
			code: 'BINDING',
		})
		await expect(verifier.couple({ ...round, past: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(verifier.couple({ ...round, tokens: Uint32Array.of(1, 2) })).rejects.toMatchObject(
			{ code: 'ARGUMENT' },
		)
		await expect(
			verifier.couple({ ...round, proposals: Array.from({ length: 9 }, () => first) }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses a round over a forward that runs no rounds with UNSUPPORTED', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const backbone = new Backbone({
			...options,
			forward: createRoundlessForward(new KernelForward(pickKernelForwardOptions(options))),
		})
		onTestFinished(() => backbone.destroy())
		const round = await backbone.draft({ tokens: WAVE_PROMPT, count: 2 })
		await expect(backbone.couple(round)).rejects.toMatchObject({ code: 'UNSUPPORTED' })
	})
})

describe('Backbone save and load', () => {
	it.each(WAVE_CASES)(
		'saves a strict cache as F32 pages and loads it into another backbone bit for bit, over $name',
		async ({ base, limit, delta }) => {
			const source = new Backbone(await createRoundOptions(base, limit))
			const options = await createRoundOptions(base, limit)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const target = new Backbone({ ...options, forward: recording.forward })
			onTestFinished(() => source.destroy())
			onTestFinished(() => target.destroy())
			await source.predict(WAVE_LONG)
			const snapshot = await source.save()
			await target.load(snapshot)
			const next = [...WAVE_LONG, 9]
			const logits = await target.predict(next)
			expect(snapshot.format).toBe('F32')
			expect(snapshot.delta?.format).toBe(delta)
			expect(Array.from(snapshot.tokens)).toStrictEqual(WAVE_LONG)
			expect(snapshot.pages).toHaveLength(2)
			expect(snapshot.binding).toStrictEqual(await computeBindingKey(source))
			expect(recording.commands.calls).toStrictEqual([
				['load', WAVE_LONG.length],
				['predict', WAVE_LONG.length],
			])
			expect(matchesBits(logits, await predictCold(base, next, limit))).toBe(true)
		},
	)

	it.each(WAVE_CASES)(
		'refuses a non-F32 save on a strict backbone with BINDING, and loads no non-F32 snapshot, over $name',
		async ({ base, limit }) => {
			const strict = new Backbone(await createRoundOptions(base, limit))
			const loose = await createBackbone(new MemorySource(base), {
				executor: new SerialExecutor(),
				limit,
			})
			onTestFinished(() => strict.destroy())
			onTestFinished(() => loose.destroy())
			await strict.predict(WAVE_PROMPT)
			await loose.predict(WAVE_PROMPT)
			const snapshot = requireValue(await loose.save?.({ format: 'F16' }), 'a snapshot')
			await expect(strict.save({ format: 'F16' })).rejects.toMatchObject({ code: 'BINDING' })
			await expect(strict.save({ delta: 'F16' })).rejects.toMatchObject({ code: 'BINDING' })
			await expect(strict.save({ format: 'Q8_0', delta: 'Q8_0' })).rejects.toMatchObject({
				code: 'BINDING',
			})
			await expect(strict.load(snapshot)).rejects.toMatchObject({ code: 'BINDING' })
		},
	)

	it.each(WAVE_CASES)(
		'saves and loads each cache page format on a backbone that is not strict, over $name',
		async ({ base, limit }) => {
			const source = await createBackbone(new MemorySource(base), {
				executor: new SerialExecutor(),
				limit,
			})
			const target = await createBackbone(new MemorySource(base), {
				executor: new SerialExecutor(),
				limit,
			})
			onTestFinished(() => source.destroy())
			onTestFinished(() => target.destroy())
			await source.predict(WAVE_LONG)
			const next = [...WAVE_LONG, 9]
			const formats: string[] = []
			for (const format of ['F32', 'F16', 'Q8_0'] as const) {
				const snapshot = requireValue(await source.save?.({ format }), 'a snapshot')
				await target.load?.(snapshot)
				const logits = await target.predict(next)
				formats.push(snapshot.format)
				expect(snapshot.pages.map((page) => page.byteLength)).toStrictEqual([
					computeCachePageBytes(source.architecture, 16, format),
					computeCachePageBytes(source.architecture, 4, format),
				])
				expect(logits.every(Number.isFinite)).toBe(true)
			}
			const exact = requireValue(await source.save?.({ format: 'F32', delta: 'F32' }), 'a snapshot')
			await target.load?.(exact)
			expect(matchesBits(await target.predict(next), await source.predict(next))).toBe(true)
			expect(formats).toStrictEqual(['F32', 'F16', 'Q8_0'])
		},
	)

	it('defaults a backbone that is not strict to Q8_0 pages and an F16 delta, and takes each delta format', async () => {
		const source = await createBackbone(new MemorySource(HYBRID), {
			executor: new SerialExecutor(),
			limit: TINY_HYBRID_LIMIT,
		})
		const target = await createBackbone(new MemorySource(HYBRID), {
			executor: new SerialExecutor(),
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => source.destroy())
		onTestFinished(() => target.destroy())
		await source.predict(WAVE_PROMPT)
		const fallback = requireValue(await source.save?.(), 'a snapshot')
		const deltas: Array<string | undefined> = []
		for (const delta of ['F32', 'F16', 'Q8_0'] as const) {
			const snapshot = requireValue(await source.save?.({ delta }), 'a snapshot')
			await target.load?.(snapshot)
			deltas.push(snapshot.delta?.format)
			expect((await target.predict([...WAVE_PROMPT, 9])).every(Number.isFinite)).toBe(true)
		}
		expect([fallback.format, fallback.delta?.format]).toStrictEqual(['Q8_0', 'F16'])
		expect(deltas).toStrictEqual(['F32', 'F16', 'Q8_0'])
	})

	it.each(WAVE_CASES)(
		'refuses a snapshot of another binding key with BINDING and a faulty snapshot with ARGUMENT or FORMAT, over $name',
		async ({ base, limit }) => {
			const source = new Backbone(await createRoundOptions(base, limit))
			const target = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => source.destroy())
			onTestFinished(() => target.destroy())
			await source.predict(WAVE_PROMPT)
			const snapshot = await source.save()
			await expect(target.load({ ...snapshot, binding: new Uint8Array(8) })).rejects.toMatchObject({
				code: 'BINDING',
			})
			await expect(
				target.load({ ...snapshot, tokens: new Uint32Array(limit + 1) }),
			).rejects.toMatchObject({ code: 'ARGUMENT' })
			await expect(target.load({ ...snapshot, pages: [new Uint8Array(3)] })).rejects.toMatchObject({
				code: 'FORMAT',
			})
			await expect(target.load(snapshot, AbortSignal.abort())).rejects.toMatchObject({
				code: 'ABORT',
			})
		},
	)

	it('refuses a snapshot without its delta state on a base with delta blocks with FORMAT', async () => {
		const source = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		const target = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		onTestFinished(() => target.destroy())
		await source.predict(WAVE_PROMPT)
		const { delta: _delta, ...bare } = await source.save()
		await expect(target.load(bare)).rejects.toMatchObject({ code: 'FORMAT' })
	})

	it('saves an empty snapshot from a backbone with no cache, and loads one as an empty cache', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const empty = await backbone.save()
		await backbone.predict(WAVE_PROMPT)
		await backbone.load(empty)
		const logits = await backbone.predict(WAVE_PROMPT)
		expect(empty.tokens).toHaveLength(0)
		expect(empty.pages).toHaveLength(0)
		expect(matchesBits(logits, await predictCold(BASE, WAVE_PROMPT, 16))).toBe(true)
	})

	it('refuses a save or a load over a forward that leaves them out with UNSUPPORTED', async () => {
		const source = new Backbone(await createBackboneOptions(BASE, 16))
		const options = await createBackboneOptions(BASE, 16)
		const backbone = new Backbone({
			...options,
			forward: createRoundlessForward(new KernelForward(pickKernelForwardOptions(options))),
		})
		onTestFinished(() => source.destroy())
		onTestFinished(() => backbone.destroy())
		await source.predict(WAVE_PROMPT)
		const snapshot = await source.save()
		await expect(backbone.save()).rejects.toMatchObject({ code: 'UNSUPPORTED' })
		await expect(backbone.load(snapshot)).rejects.toMatchObject({ code: 'UNSUPPORTED' })
	})

	it('refuses a format outside the declared formats with ARGUMENT and an aborted save with ABORT', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const format: unknown = Reflect.apply(backbone.save, backbone, [{ format: 'F64' }])
		const delta: unknown = Reflect.apply(backbone.save, backbone, [{ delta: 'F64' }])
		await expect(format).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(delta).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(backbone.save(undefined, AbortSignal.abort())).rejects.toMatchObject({
			code: 'ABORT',
		})
	})
})

describe('Backbone hybrid rollback', () => {
	const prefix = [5, 6, 7, 8, 9]

	it('restores its one checkpoint after a rejection and runs only the correction row, matching a cold predict', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => backbone.destroy())
		const round = await backbone.draft({ tokens: prefix, count: 4 })
		const drafted = recording.commands.calls.length
		const first = requireValue(round.proposals[0], 'proposal 0')
		const wrong = (first.token + 1) % TINY_HYBRID_ARCHITECTURE.vocabulary
		const logits = await backbone.predict([...prefix, wrong])
		expect(recording.commands.calls.slice(0, drafted)).toStrictEqual([
			['predict', 0],
			['save', prefix.length],
			['predict', 5],
			['predict', 6],
			['predict', 7],
		])
		expect(recording.commands.calls.slice(drafted)).toStrictEqual([
			['load', prefix.length],
			['predict', prefix.length],
		])
		expect(
			matchesBits(logits, await predictCold(HYBRID, [...prefix, wrong], TINY_HYBRID_LIMIT)),
		).toBe(true)
	})

	it('replays only the accepted proposals and the correction after a later rejection', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => backbone.destroy())
		const round = await backbone.draft({ tokens: prefix, count: 4 })
		const drafted = recording.commands.calls.length
		const kept = round.proposals.slice(0, 2).map((item) => item.token)
		const third = requireValue(round.proposals[2], 'proposal 2')
		const wrong = (third.token + 1) % TINY_HYBRID_ARCHITECTURE.vocabulary
		const next = [...prefix, ...kept, wrong]
		const logits = await backbone.predict(next)
		expect(recording.commands.calls.slice(drafted)).toStrictEqual([
			['load', prefix.length],
			['predict', prefix.length],
		])
		expect(matchesBits(logits, await predictCold(HYBRID, next, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('restores its checkpoint on the next draft after a rejection and takes a new one', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		const direct = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => direct.destroy())
		const round = await backbone.draft({ tokens: prefix, count: 4 })
		const drafted = recording.commands.calls.length
		const first = requireValue(round.proposals[0], 'proposal 0')
		const wrong = (first.token + 1) % TINY_HYBRID_ARCHITECTURE.vocabulary
		const next = [...prefix, wrong]
		const again = await backbone.draft({ tokens: next, count: 2 })
		const cold = await direct.draft({ tokens: next, count: 2 })
		expect(recording.commands.calls.slice(drafted)).toStrictEqual([
			['load', prefix.length],
			['predict', prefix.length],
			['save', next.length],
			['predict', next.length],
		])
		expect(again.proposals.map((item) => item.token)).toStrictEqual(
			cold.proposals.map((item) => item.token),
		)
	})

	it('continues without a restore where every proposal is accepted', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => backbone.destroy())
		const round = await backbone.draft({ tokens: prefix, count: 3 })
		const drafted = recording.commands.calls.length
		const next = [...prefix, ...round.proposals.map((item) => item.token), 11]
		const logits = await backbone.predict(next)
		expect(recording.commands.calls.slice(drafted)).toStrictEqual([['predict', prefix.length + 2]])
		expect(matchesBits(logits, await predictCold(HYBRID, next, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('takes no checkpoint on a base of attention blocks or for a round of one proposal', async () => {
		const flat = await createRoundOptions(BASE, 16)
		const flatRecording = createRecordingForward(new KernelForward(pickKernelForwardOptions(flat)))
		const attention = new Backbone({ ...flat, forward: flatRecording.forward })
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const hybrid = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => attention.destroy())
		onTestFinished(() => hybrid.destroy())
		await attention.draft({ tokens: prefix, count: 4 })
		await hybrid.draft({ tokens: prefix, count: 1 })
		expect(flatRecording.commands.calls.map(([operation]) => operation)).toStrictEqual([
			'predict',
			'predict',
			'predict',
			'predict',
		])
		expect(recording.commands.calls).toStrictEqual([['predict', 0]])
	})
})

const SETTLE_CASES = WAVE_CASES.flatMap((wave) =>
	[0, 1, 2].map((accepted) => ({ ...wave, accepted })),
)

describe('Backbone settled prefix', () => {
	it.each(SETTLE_CASES)(
		'saves only the prefix and the $accepted kept proposals after a round of 2, and loads them bit for bit, over $name',
		async ({ base, limit, accepted }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			const target = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			onTestFinished(() => target.destroy())
			const { vocabulary } = verifier.architecture
			const drafted = await drafter.draft({ tokens: WAVE_PROMPT, count: 2 })
			const proposals = [
				...drafted.proposals.slice(0, accepted),
				...drafted.proposals.slice(accepted).map((item) => ({
					token: (item.token + 1) % vocabulary,
					distribution: {
						ids: Uint32Array.of((item.token + 1) % vocabulary),
						probabilities: Float64Array.of(1),
					},
				})),
			]
			const verdict = await verifier.couple({ ...drafted, proposals })
			const kept = proposals.slice(0, verdict.accepted).map((item) => item.token)
			const snapshot = await verifier.save()
			await target.load(snapshot)
			const next = [...WAVE_PROMPT, ...kept, verdict.token]
			const logits = await target.predict(next)
			const follow = await drafter.draft({ tokens: next, count: 2 })
			const resumed = await verifier.couple({ ...follow, tokens: new Uint32Array(0) })
			expect(drafted.proposals).toHaveLength(2)
			expect(verdict.accepted).toBe(accepted)
			expect(Array.from(snapshot.tokens)).toStrictEqual([...WAVE_PROMPT, ...kept])
			expect(matchesBits(logits, await predictCold(base, next, limit))).toBe(true)
			expect(resumed.status).toBe('settled')
			expect(resumed.past).toBe(next.length)
		},
	)

	it.each(WAVE_CASES)(
		'answers missing for a round without prefix tokens whose stamp differs, or after another forward replaced the settled prefix, over $name',
		async ({ base, limit }) => {
			const drafter = new Backbone(await createRoundOptions(base, limit))
			const verifier = new Backbone(await createRoundOptions(base, limit))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const { vocabulary } = verifier.architecture
			const empty = new Uint32Array(0)
			const one = await drafter.draft({ tokens: WAVE_PROMPT, count: 2 })
			const first = await verifier.couple(one)
			const settled = [
				...WAVE_PROMPT,
				...one.proposals.slice(0, first.accepted).map((item) => item.token),
				first.token,
			]
			const two = await drafter.draft({ tokens: settled, count: 2 })
			const forged = [...settled.slice(0, -1), ((settled.at(-1) ?? 0) + 1) % vocabulary]
			const wrong = await verifier.couple({
				...two,
				tokens: empty,
				stamp: computePrefixStamp(forged),
			})
			const right = await verifier.couple({
				...two,
				tokens: empty,
				stamp: computePrefixStamp(settled),
			})
			const later = [
				...settled,
				...two.proposals.slice(0, right.accepted).map((item) => item.token),
				right.token,
			]
			const three = await drafter.draft({ tokens: later, count: 2 })
			const swapped = [((later[0] ?? 0) + 1) % vocabulary, ...later.slice(1)]
			await verifier.predict(swapped)
			const stale = await verifier.couple({
				...three,
				tokens: empty,
				stamp: computePrefixStamp(later),
			})
			expect(first.status).toBe('settled')
			expect(wrong).toStrictEqual({
				past: settled.length,
				accepted: 0,
				token: 0,
				status: 'missing',
				elapsed: 0,
			})
			expect(right.status).toBe('settled')
			expect(stale).toStrictEqual({
				past: later.length,
				accepted: 0,
				token: 0,
				status: 'missing',
				elapsed: 0,
			})
		},
	)

	it('clears the slot key on load, draft, and couple, so a switch to another slot parks no replaced cache under it', async () => {
		const one = [72, 101, 108]
		const two = [263, 0, 5]
		const three = [33, 17, 90]
		const source = new Backbone(await createRoundOptions(BASE, TINY_HYBRID_LIMIT))
		const drafter = new Backbone(await createRoundOptions(BASE, TINY_HYBRID_LIMIT))
		const cold = new Backbone(await createRoundOptions(BASE, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => cold.destroy())
		await source.predict(three)
		const snapshot = await source.save()
		const round = await drafter.draft({ tokens: three, count: 2 })
		const [expected] = await collectGeneration(cold.generate(one, { limit: 1 }))
		const switched: Array<readonly [operation: string, past: number | undefined]> = [
			['predict', 0],
			['save', one.length],
			['predict', 0],
		]

		const loadOptions = await createRoundOptions(BASE, TINY_HYBRID_LIMIT)
		const loadRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(loadOptions)),
		)
		const loaded = new Backbone({ ...loadOptions, forward: loadRecording.forward, slots: 2 })
		onTestFinished(() => loaded.destroy())
		await collectGeneration(loaded.generate(one, { limit: 1, slot: 'a' }))
		await loaded.load(snapshot)
		const loadMark = loadRecording.commands.calls.length
		await collectGeneration(loaded.generate(two, { limit: 1, slot: 'b' }))
		const [afterLoad] = await collectGeneration(loaded.generate(one, { limit: 1, slot: 'a' }))

		const draftOptions = await createRoundOptions(BASE, TINY_HYBRID_LIMIT)
		const draftRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(draftOptions)),
		)
		const drafting = new Backbone({ ...draftOptions, forward: draftRecording.forward, slots: 2 })
		onTestFinished(() => drafting.destroy())
		await collectGeneration(drafting.generate(one, { limit: 1, slot: 'a' }))
		await drafting.draft({ tokens: three, count: 2 })
		const draftMark = draftRecording.commands.calls.length
		await collectGeneration(drafting.generate(two, { limit: 1, slot: 'b' }))
		const [afterDraft] = await collectGeneration(drafting.generate(one, { limit: 1, slot: 'a' }))

		const coupleOptions = await createRoundOptions(BASE, TINY_HYBRID_LIMIT)
		const coupleRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(coupleOptions)),
		)
		const coupling = new Backbone({ ...coupleOptions, forward: coupleRecording.forward, slots: 2 })
		onTestFinished(() => coupling.destroy())
		await collectGeneration(coupling.generate(one, { limit: 1, slot: 'a' }))
		const verdict = await coupling.couple(round)
		const coupleMark = coupleRecording.commands.calls.length
		await collectGeneration(coupling.generate(two, { limit: 1, slot: 'b' }))
		const [afterCouple] = await collectGeneration(coupling.generate(one, { limit: 1, slot: 'a' }))

		expect(verdict.status).toBe('settled')
		expect(loadRecording.commands.calls.slice(loadMark)).toStrictEqual(switched)
		expect(draftRecording.commands.calls.slice(draftMark)).toStrictEqual(switched)
		expect(coupleRecording.commands.calls.slice(coupleMark)).toStrictEqual(switched)
		expect([afterLoad, afterDraft, afterCouple]).toStrictEqual([expected, expected, expected])
	})

	it('applies GenerationOptions.mask independently of Sampler, preserves GPU select when free, and unrolls advance only during free spans', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const baseSelectable = createSelectionForward(inner)
		const calls: Array<{ readonly op: string; readonly count?: number }> = []
		const selectable = createAdvanceTrackingForward(baseSelectable.forward, calls)
		const backbone = new Backbone({ ...options, forward: selectable })
		onTestFinished(() => backbone.destroy())
		const reusableSampler = createSampler({ seed: 7 })
		const rawFirst = await inner.predict({ sequence: [1, 2, 3], past: 0, check: () => undefined })
		const greedyToken = computeTopK(rawFirst, 1)[0] ?? 0
		const advancedTokens: number[] = []
		const customMask = createSingleForbiddenMask(greedyToken, advancedTokens)
		const [firstRun] = await collectGeneration(
			backbone.generate([1, 2, 3], { limit: 3, sampler: reusableSampler, mask: customMask }),
		)
		const firstCount = advancedTokens.length
		const [secondRun] = await collectGeneration(
			backbone.generate([1, 2, 3], { limit: 3, sampler: reusableSampler, mask: customMask }),
		)
		expect(firstRun[0]).not.toBe(greedyToken)
		expect(secondRun[0]).not.toBe(greedyToken)
		expect(firstCount).toBeGreaterThan(0)
		expect(advancedTokens.length).toBe(firstCount * 2)
		expect(calls.some((entry) => entry.op === 'advance')).toBe(true)
		await collectGeneration(
			backbone.generate([1, 2, 3], { limit: 2, sampler: reusableSampler, mask: customMask }),
		)
		expect(baseSelectable.calls.calls.some(([op]) => op === 'select')).toBe(true)

		const drafterBase = buildTinyDrafterFile()
		const drafter = await createDrafter(new MemorySource(drafterBase), {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => drafter.destroy())
		const unsupported = await collectGeneration(
			backbone.generate([1, 2, 3], { limit: 2, drafter, mask: customMask }),
		).catch((caught: unknown) => caught)
		expect(isInferError(unsupported) && unsupported.code).toBe('UNSUPPORTED')
	})
})

describe('Backbone selection dispatch', () => {
	it.each([
		{ name: 'unmasked steps with limit 1', limit: 1, mode: 'none', route: 'select' },
		{ name: 'free SpanMask steps with limit 1', limit: 1, mode: 'free', route: 'select' },
		{ name: 'masked non-free steps with limit 1', limit: 1, mode: 'masked', route: 'sample' },
		{
			name: 'unmasked steps with limit undefined',
			limit: undefined,
			mode: 'none',
			route: 'sample',
		},
	])(
		'routes a custom SamplerInterface wrapper through $route for $name',
		async ({ limit, mode, route }) => {
			const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
			const selectable = createSelectionForward(
				new KernelForward(pickKernelForwardOptions(options)),
			)
			const backbone = new Backbone({ ...options, forward: selectable.forward })
			onTestFinished(() => backbone.destroy())
			const inner = createSampler({ temperature: 0 })
			const routes: string[] = []
			const mask =
				mode === 'free'
					? createSpanMask({ inner: createForbiddingMask(0), open: [999], limit: 5 })
					: mode === 'masked'
						? createForbiddingMask(0)
						: undefined
			await collectGeneration(
				backbone.generate([1, 2, 3], {
					limit: 3,
					sampler: {
						seed: 0,
						limit,
						sample: (logits, tokens) => {
							routes.push('sample')
							return inner.sample(logits, tokens)
						},
						select: (candidates) => {
							routes.push('select')
							return inner.select !== undefined
								? inner.select(candidates)
								: (candidates.ids[0] ?? 0)
						},
					},
					...(mask === undefined ? {} : { mask }),
				}),
			)
			expect(routes.length).toBeGreaterThan(0)
			expect(routes.every((entry) => entry === route)).toBe(true)
			expect(selectable.calls.calls.some(([operation]) => operation === 'select')).toBe(
				route === 'select',
			)
		},
	)
})

describe('Backbone prefix snapshots', () => {
	const system: readonly number[] = [72, 101, 108, 108, 111, 33]
	const first: readonly number[] = [263, 0, 5]
	const second: readonly number[] = [33, 17, 90]
	const heads: ReadonlyArray<readonly number[]> = [
		[72, 101, 108, 108],
		[263, 0, 5, 200],
		[33, 17, 90, 11],
	]
	const tail: readonly number[] = [44, 55]
	const question: readonly number[] = [10, 11, 12]
	const opener: readonly number[] = [40, 41]
	// The prompts of a loop's six steps: the 6 system rows, the 3 question rows, one finished turn of
	// 3 rows for each step before, and the 2 opener rows, so step k's conversation closes at row
	// 9 + 3k. A finished turn holds other rows than the opener the step before it ran.
	const steps: ReadonlyArray<readonly number[]> = Array.from({ length: 6 }, (_entry, step) => [
		...system,
		...question,
		...Array.from({ length: step }, (_row, turn) => [50 + turn, 60 + turn, 70 + turn]).flat(),
		...opener,
	])

	it('restores a hybrid system prefix for the next conversation, so it forwards only the rows after it and draws the tokens and logits of a cold backbone', async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		const one = [...system, ...first]
		const two = [...system, ...second]
		const [opening] = await collectGeneration(
			backbone.generate(one, { limit: 2, prefix: system.length }),
		)
		const [reply] = await collectGeneration(
			backbone.generate(two, { limit: 2, prefix: system.length }),
		)
		// The first turn runs the 6 system rows, keeps their copy, then runs its 3 rows and a drawn
		// token; the second, which a delta block cannot rewind into, loads that copy and runs its own.
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['predict', 9],
			['load', 6],
			['predict', 6],
			['predict', 9],
		])
		const [coldOpening] = await collectGeneration(cold.generate(one, { limit: 2 }))
		const [coldReply] = await collectGeneration(cold.generate(two, { limit: 2 }))
		expect([opening, reply]).toStrictEqual([coldOpening, coldReply])
		const third = [...system, ...tail]
		const before = recording.commands.calls.length
		const warm = await backbone.predict(third)
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['load', 6],
			['predict', 6],
		])
		expect(matchesBits(warm, await predictCold(HYBRID, third, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('drops the snapshot used least recently past its prefixes, so a hit keeps its prefix and the other runs from row 0', async () => {
		const options = await createBackboneOptions(HYBRID, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const a = requireValue(heads[0], 'the first head')
		const b = requireValue(heads[1], 'the second head')
		const c = requireValue(heads[2], 'the third head')
		await collectGeneration(backbone.generate([...a, ...tail], { limit: 1, prefix: 4 }))
		await collectGeneration(backbone.generate([...b, ...tail], { limit: 1, prefix: 4 }))
		await collectGeneration(backbone.generate([...a, 9, 9], { limit: 1 }))
		await collectGeneration(backbone.generate([...c, ...tail], { limit: 1, prefix: 4 }))
		await collectGeneration(backbone.generate([...b, 7, 7], { limit: 1 }))
		await collectGeneration(backbone.generate([...a, 7, 7], { limit: 1 }))
		// The hit on the first head makes the second the least recently used when the third arrives.
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['save', 4],
			['predict', 4],
			['predict', 0],
			['save', 4],
			['predict', 4],
			['load', 4],
			['predict', 4],
			['predict', 0],
			['save', 4],
			['predict', 4],
			['predict', 0],
			['load', 4],
			['predict', 4],
		])
	})

	it('drops every snapshot when the adapter or the section patch changes, so the next forward over a kept prefix runs from row 0', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const a = requireValue(heads[0], 'the first head')
		const b = requireValue(heads[1], 'the second head')
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(backbone.architecture, [[0, 'attn_q']], {
					base: backbone.digest,
					seed: 19,
				}),
			),
		)
		await collectGeneration(backbone.generate([...a, ...tail], { limit: 1, prefix: 4 }))
		await collectGeneration(backbone.generate([...b, ...tail], { limit: 1 }))
		await collectGeneration(backbone.generate([...a, 9, 9], { limit: 1 }))
		await collectGeneration(backbone.generate([...b, ...tail], { limit: 1 }))
		const adapted = recording.commands.calls.length
		await backbone.adapt(adapter)
		await collectGeneration(backbone.generate([...a, 9, 9], { limit: 1 }))
		// The first turns load the kept head once; after the switch, the head runs from row 0.
		expect(recording.commands.calls.slice(0, adapted)).toStrictEqual([
			['predict', 0],
			['save', 4],
			['predict', 4],
			['predict', 0],
			['load', 4],
			['predict', 4],
			['predict', 0],
		])
		expect(recording.commands.calls.slice(adapted)).toStrictEqual([
			['adapt', adapter.scale],
			['predict', 0],
		])
		// The recording forward has no section switch, so the patch's proof reads the logits: a kept
		// head's unpatched rows would give other bits than a backbone patched from the start.
		const sectioned = new Backbone({ ...(await createBackboneOptions(BASE, 16)), prefixes: 2 })
		onTestFinished(() => sectioned.destroy())
		const patch = await createSection(
			new MemorySource(
				buildFixtureSectionGGUF({
					family: sectioned.architecture.family,
					base: sectioned.digest,
					entries: [buildSectionEntry(sectioned.architecture, 'ffn_down', 0, 0.25)],
				}),
			),
			{ backbone: sectioned },
		)
		const reference = new Backbone({ ...(await createBackboneOptions(BASE, 16)), patch })
		onTestFinished(() => reference.destroy())
		await collectGeneration(sectioned.generate([...a, ...tail], { limit: 1, prefix: 4 }))
		await collectGeneration(sectioned.generate([...b, ...tail], { limit: 1 }))
		await sectioned.section(patch)
		const patched = await sectioned.predict([...a, 9, 9])
		expect(matchesBits(patched, await reference.predict([...a, 9, 9]))).toBe(true)
	})

	it('refreshes a held prefix snapshot a generation captures again over its live cache, so the snapshot used least recently drops first', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, slots: 4, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const a = requireValue(heads[0], 'the first head')
		const b = requireValue(heads[1], 'the second head')
		const c = requireValue(heads[2], 'the third head')
		await collectGeneration(
			backbone.generate([...a, ...tail], { limit: 1, prefix: 4, slot: 'one' }),
		)
		await collectGeneration(
			backbone.generate([...b, ...tail], { limit: 1, prefix: 4, slot: 'two' }),
		)
		// The first slot's live cache covers the first head, so this generation loads no snapshot.
		await collectGeneration(backbone.generate([...a, 9, 9], { limit: 1, prefix: 4, slot: 'one' }))
		await collectGeneration(
			backbone.generate([...c, ...tail], { limit: 1, prefix: 4, slot: 'three' }),
		)
		const before = recording.commands.calls.length
		await collectGeneration(backbone.generate([...a, 7, 7], { limit: 1, slot: 'four' }))
		// The new slot parks the third slot's 6 rows, then loads the refreshed first head.
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['save', 6],
			['load', 4],
			['predict', 4],
		])
	})

	it('keeps no prefix snapshot of a load, so a text prompt of zero ids on another slot never recalls the image rows the snapshot holds', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const source = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		await source.predict([image, 72, 101, 108])
		const snapshot = await source.save()
		// The image's 4 rows encode as 4 zero ids in the snapshot's tokens.
		expect(Array.from(snapshot.tokens)).toStrictEqual([0, 0, 0, 0, 72, 101, 108])
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, slots: 2, prefixes: 1 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		await backbone.load(snapshot)
		const text = [0, 0, 0, 0, 72, 101, 108, 5]
		const [drawn] = await collectGeneration(backbone.generate(text, { limit: 1, slot: 'x' }))
		const [coldDrawn] = await collectGeneration(cold.generate(text, { limit: 1 }))
		expect(drawn).toStrictEqual(coldDrawn)
		// The load writes the image rows into the forward; the new slot runs the text from row 0.
		expect(recording.commands.calls).toStrictEqual([
			['load', 7],
			['predict', 0],
		])
	})

	it('runs an unkeyed prefix after a load from row 0, so no prefix snapshot keeps the image rows another slot recalls', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const source = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		await source.predict([image, 72, 101, 108])
		const snapshot = await source.save()
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, slots: 2, prefixes: 1 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		await backbone.load(snapshot)
		const opening = [0, 0, 0, 0, 72, 101, 108, 5, 6]
		const reply = [0, 0, 0, 0, 72, 101, 108, 5, 9]
		await collectGeneration(backbone.generate(opening, { limit: 1, prefix: 8 }))
		const [drawn] = await collectGeneration(backbone.generate(reply, { limit: 1, slot: 'x' }))
		const [coldDrawn] = await collectGeneration(cold.generate(reply, { limit: 1 }))
		// The prefix runs its 8 text rows from row 0 over the loaded image rows, keeps their copy, and
		// the new slot loads that clean copy and runs its last row.
		expect(recording.commands.calls).toStrictEqual([
			['load', 7],
			['predict', 0],
			['save', 8],
			['predict', 8],
			['load', 8],
			['predict', 8],
		])
		expect(drawn).toStrictEqual(coldDrawn)
		const warm = await backbone.predict(reply)
		expect(matchesBits(warm, await predictCold(rotary, reply, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('runs a single-slot keyed prefix after a load from row 0, so its prefix snapshot holds the text rows of a cold backbone', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const source = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		await source.predict([image, 72, 101, 108])
		const snapshot = await source.save()
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, slots: 1, prefixes: 1 })
		onTestFinished(() => backbone.destroy())
		await backbone.load(snapshot)
		const opening = [0, 0, 0, 0, 72, 101, 108, 5, 6]
		const reply = [0, 0, 0, 0, 72, 101, 108, 5, 9]
		await collectGeneration(backbone.generate(opening, { limit: 1, slot: 'a', prefix: 8 }))
		// The single slot takes the loaded rows, yet the prefix runs from row 0 and keeps text rows.
		expect(recording.commands.calls).toStrictEqual([
			['load', 7],
			['predict', 0],
			['save', 8],
			['predict', 8],
		])
		const before = recording.commands.calls.length
		const warm = await backbone.predict(reply)
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['load', 8],
			['predict', 8],
		])
		expect(matchesBits(warm, await predictCold(rotary, reply, TINY_HYBRID_LIMIT))).toBe(true)
	})

	it('keeps no snapshot of a head that holds an image, and never loads a snapshot of zero token ids for an image prompt', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		const pictured: readonly SequenceEntry[] = [image, 72, 101, 108]
		const [drawn] = await collectGeneration(backbone.generate(pictured, { limit: 1, prefix: 3 }))
		// The image fills 4 rows, as the 4 zero ids after it in the snapshot's key would.
		await collectGeneration(backbone.generate([0, 0, 0, 0, 72, 101], { limit: 1, prefix: 4 }))
		const before = recording.commands.calls.length
		const [again] = await collectGeneration(backbone.generate(pictured, { limit: 1 }))
		expect(recording.commands.calls.slice(0, before)).toStrictEqual([
			['predict', 0],
			['predict', 0],
			['save', 4],
			['predict', 4],
		])
		expect(recording.commands.calls.slice(before)).toStrictEqual([['predict', 0]])
		const [coldDrawn] = await collectGeneration(cold.generate(pictured, { limit: 1 }))
		expect([drawn, again]).toStrictEqual([coldDrawn, coldDrawn])
	})

	it('keeps a head and a conversation boundary in one generation, so the next step loads the conversation and forwards its new rows alone, and another conversation loads the head', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(HYBRID, 32))
		onTestFinished(() => cold.destroy())
		const [one, two, three] = steps
		const other = [...system, ...second, ...opener]
		const [opened] = await collectGeneration(
			backbone.generate(requireValue(one), { limit: 1, prefix: [6, 9] }),
		)
		const stepped = recording.commands.calls.length
		const [next] = await collectGeneration(
			backbone.generate(requireValue(two), { limit: 1, prefix: [6, 12] }),
		)
		const read = recording.commands.calls.length
		const warm = await backbone.predict(requireValue(three))
		const branched = recording.commands.calls.length
		const [fresh] = await collectGeneration(backbone.generate(other, { limit: 1, prefix: [6, 9] }))
		// The first step runs the 6 head rows, keeps them, runs the 3 question rows, keeps the 9, and
		// runs the opening.
		expect(recording.commands.calls.slice(0, stepped)).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
		// The second step's prompt leaves the live rows inside the first opening, which a delta block
		// cannot rewind into: it loads the 9 rows the first step kept and runs the 3 of the turn.
		expect(recording.commands.calls.slice(stepped, read)).toStrictEqual([
			['load', 9],
			['predict', 9],
			['save', 12],
			['predict', 12],
		])
		expect(recording.commands.calls.slice(read, branched)).toStrictEqual([
			['load', 12],
			['predict', 12],
		])
		expect(recording.commands.calls.slice(branched)).toStrictEqual([
			['load', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
		const [coldOpened] = await collectGeneration(cold.generate(requireValue(one), { limit: 1 }))
		const [coldNext] = await collectGeneration(cold.generate(requireValue(two), { limit: 1 }))
		const [coldFresh] = await collectGeneration(cold.generate(other, { limit: 1 }))
		expect([opened, next, fresh]).toStrictEqual([coldOpened, coldNext, coldFresh])
		expect(matchesBits(warm, await predictCold(HYBRID, requireValue(three), 32))).toBe(true)
	})

	it.each([
		[
			[6, 9],
			[
				['predict', 0],
				['save', 6],
				['predict', 6],
				['save', 9],
				['predict', 9],
			],
		],
		[
			[9, 6, 6, 0],
			[
				['predict', 0],
				['save', 6],
				['predict', 6],
				['save', 9],
				['predict', 9],
			],
		],
		[
			[16],
			[
				['predict', 0],
				['save', 10],
				['predict', 10],
			],
		],
		[
			[10, 16],
			[
				['predict', 0],
				['save', 10],
				['predict', 10],
			],
		],
		[
			[6],
			[
				['predict', 0],
				['save', 6],
				['predict', 6],
			],
		],
		[
			6,
			[
				['predict', 0],
				['save', 6],
				['predict', 6],
			],
		],
		[[], [['predict', 0]]],
		[[0], [['predict', 0]]],
	] as const)(
		'reads a prefix of %j as a set of counts in ascending order, each at most the rows before the last',
		async (prefix, commands) => {
			const options = await createBackboneOptions(HYBRID, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(HYBRID, 32))
			onTestFinished(() => cold.destroy())
			const prompt = requireValue(steps[0])
			const [drawn] = await collectGeneration(backbone.generate(prompt, { limit: 1, prefix }))
			const [coldDrawn] = await collectGeneration(cold.generate(prompt, { limit: 1 }))
			expect(prompt).toHaveLength(11)
			expect(recording.commands.calls).toStrictEqual(commands)
			expect(drawn).toStrictEqual(coldDrawn)
		},
	)

	it('holds the head and the latest conversation boundary through six steps with prefixes 2, so each step loads the boundary before it and another conversation loads the head', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(HYBRID, 32))
		onTestFinished(() => cold.destroy())
		const drawn: Array<readonly number[]> = []
		const reference: Array<readonly number[]> = []
		for (const [step, prompt] of steps.entries()) {
			const [tokens] = await collectGeneration(
				backbone.generate(prompt, { limit: 1, prefix: [6, 9 + 3 * step] }),
			)
			const [coldTokens] = await collectGeneration(cold.generate(prompt, { limit: 1 }))
			drawn.push(tokens)
			reference.push(coldTokens)
		}
		const looped = recording.commands.calls.length
		await collectGeneration(
			backbone.generate([...system, ...second, ...opener], { limit: 1, prefix: [6, 9] }),
		)
		expect(steps).toHaveLength(6)
		expect(recording.commands.calls.slice(0, looped)).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
			...[9, 12, 15, 18, 21].flatMap((held) => [
				['load', held],
				['predict', held],
				['save', held + 3],
				['predict', held + 3],
			]),
		])
		expect(recording.commands.calls.slice(looped)).toStrictEqual([
			['load', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
		expect(drawn).toStrictEqual(reference)
	})

	it('keeps the longest boundary alone with prefixes 1, so a list runs the commands of its longest count step after step and the head is not held', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 1 })
		onTestFinished(() => backbone.destroy())
		const loneOptions = await createBackboneOptions(HYBRID, 32)
		const loneRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(loneOptions)),
		)
		const lone = new Backbone({ ...loneOptions, forward: loneRecording.forward, prefixes: 1 })
		onTestFinished(() => lone.destroy())
		for (const [step, prompt] of steps.entries()) {
			await collectGeneration(backbone.generate(prompt, { limit: 1, prefix: [6, 9 + 3 * step] }))
			await collectGeneration(lone.generate(prompt, { limit: 1, prefix: 9 + 3 * step }))
		}
		const looped = recording.commands.calls.length
		await collectGeneration(
			backbone.generate([...system, ...second, ...opener], { limit: 1, prefix: [6, 9] }),
		)
		expect(recording.commands.calls.slice(0, looped)).toStrictEqual([
			['predict', 0],
			['save', 9],
			['predict', 9],
			...[9, 12, 15, 18, 21].flatMap((held) => [
				['load', held],
				['predict', held],
				['save', held + 3],
				['predict', held + 3],
			]),
		])
		expect(loneRecording.commands.calls).toStrictEqual(recording.commands.calls.slice(0, looped))
		// No snapshot holds the head, so another conversation over it runs from row 0.
		expect(recording.commands.calls.slice(looped)).toStrictEqual([
			['predict', 0],
			['save', 9],
			['predict', 9],
		])
	})

	it('marks a snapshot used when a generation names its boundary or its prompt loads it, never when a capture continues from it', async () => {
		const [a, b, c] = [
			[...system, 10, 11, 12],
			[...system, 20, 21, 22],
			[...system, 30, 31, 32],
		]
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		await collectGeneration(backbone.generate([...system, ...tail], { limit: 1, prefix: 6 }))
		const headed = recording.commands.calls.length
		await collectGeneration(
			backbone.generate([...requireValue(a), ...tail], { limit: 1, prefix: 9 }),
		)
		await collectGeneration(
			backbone.generate([...requireValue(b), ...tail], { limit: 1, prefix: 9 }),
		)
		const dropped = recording.commands.calls.length
		await collectGeneration(
			backbone.generate([...requireValue(c), ...tail], { limit: 1, prefix: 9 }),
		)
		// The second and third captures continue from the head without marking it used, so the third's
		// snapshot drops the head, and the fourth generation runs from row 0.
		expect(recording.commands.calls.slice(headed, dropped)).toStrictEqual([
			['load', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
			['load', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
		expect(recording.commands.calls.slice(dropped)).toStrictEqual([
			['predict', 0],
			['save', 9],
			['predict', 9],
		])
		const namedOptions = await createBackboneOptions(HYBRID, 32)
		const namedRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(namedOptions)),
		)
		const named = new Backbone({ ...namedOptions, forward: namedRecording.forward, prefixes: 2 })
		onTestFinished(() => named.destroy())
		await collectGeneration(named.generate([...system, ...tail], { limit: 1, prefix: 6 }))
		const kept = namedRecording.commands.calls.length
		for (const conversation of [a, b, c]) {
			await collectGeneration(
				named.generate([...requireValue(conversation), ...tail], { limit: 1, prefix: [6, 9] }),
			)
		}
		// Naming the head in each generation keeps it: every one of them loads it.
		expect(namedRecording.commands.calls.slice(kept)).toStrictEqual(
			[a, b, c].flatMap(() => [
				['load', 6],
				['predict', 6],
				['save', 9],
				['predict', 9],
			]),
		)
	})

	it('keeps no snapshot of a head no snapshot holds while a longer held snapshot starts the prompt, so the step forwards no row before that snapshot', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 3 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(HYBRID, 32))
		onTestFinished(() => cold.destroy())
		const [one, two, three] = steps
		const rival = [...requireValue(heads[1]), 1, 2, ...question, ...opener]
		await collectGeneration(backbone.generate(requireValue(one), { limit: 1, prefix: [6, 9] }))
		await collectGeneration(backbone.generate(requireValue(two), { limit: 1, prefix: [6, 12] }))
		// Another conversation under another head: its two snapshots drop the first head.
		await collectGeneration(backbone.generate(rival, { limit: 1, prefix: [6, 9] }))
		const before = recording.commands.calls.length
		const [drawn] = await collectGeneration(
			backbone.generate(requireValue(three), { limit: 1, prefix: [6, 15] }),
		)
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['load', 12],
			['predict', 12],
			['save', 15],
			['predict', 15],
		])
		const [coldDrawn] = await collectGeneration(cold.generate(requireValue(three), { limit: 1 }))
		expect(drawn).toStrictEqual(coldDrawn)
		// The head ran in no generation since it dropped, so the next conversation over it runs it.
		const after = recording.commands.calls.length
		await collectGeneration(
			backbone.generate([...system, ...second, ...opener], { limit: 1, prefix: [6, 9] }),
		)
		expect(recording.commands.calls.slice(after)).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
	})

	it.each([
		{ name: 'attention blocks alone', base: BASE },
		{ name: 'delta blocks', base: HYBRID },
	])(
		"keeps no snapshot of a head no snapshot holds while the slot's parked rows start the prompt and run past it on a base of $name, so the step runs the commands of naming its conversation alone",
		async ({ base }) => {
			const options = await createBackboneOptions(base, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({
				...options,
				forward: recording.forward,
				prefixes: 2,
				slots: 2,
			})
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(base, 32))
			onTestFinished(() => cold.destroy())
			const one = [...requireValue(heads[0]), ...question, ...opener]
			const rival = [...requireValue(heads[2]), ...question, ...opener]
			const two = [...one, 50, 51, 52, ...opener]
			await collectGeneration(backbone.generate(one, { limit: 1, slot: 'a', prefix: [4, 7] }))
			// Another conversation on another slot: its two snapshots drop both of the first one's, whose
			// 9 rows stay parked.
			await collectGeneration(backbone.generate(rival, { limit: 1, slot: 'b', prefix: [4, 7] }))
			const before = recording.commands.calls.length
			const [drawn] = await collectGeneration(
				backbone.generate(two, { limit: 1, slot: 'a', prefix: [4, 12] }),
			)
			// The step parks the rival's 9 rows, loads its own 9, and continues them: the 4 head rows run
			// in no forward again, and no snapshot of them is kept.
			expect(recording.commands.calls.slice(before)).toStrictEqual([
				['save', 9],
				['load', 9],
				['predict', 9],
				['save', 12],
				['predict', 12],
			])
			const [coldDrawn] = await collectGeneration(cold.generate(two, { limit: 1 }))
			expect(drawn).toStrictEqual(coldDrawn)
			// The head ran in no generation since it dropped, so another conversation over it runs it.
			const after = recording.commands.calls.length
			await collectGeneration(
				backbone.generate([...requireValue(heads[0]), ...second, ...opener], {
					limit: 1,
					slot: 'c',
					prefix: [4, 7],
				}),
			)
			expect(
				recording.commands.calls.slice(after).filter(([operation]) => operation === 'save'),
			).toContainEqual(['save', 4])
		},
	)

	it.each([
		{ name: 'attention blocks alone', base: BASE },
		{ name: 'delta blocks', base: HYBRID },
	])(
		'continues the live rows of a base of $name under a head and a conversation no snapshot holds, where a budget keeps none',
		async ({ base }) => {
			const options = await createBackboneOptions(base, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({
				...options,
				forward: recording.forward,
				prefixes: 2,
				budget: 1,
			})
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(base, 32))
			onTestFinished(() => cold.destroy())
			const one = [...requireValue(heads[0]), ...question, ...opener]
			const two = [...one, 50, 51, 52, ...opener]
			await collectGeneration(backbone.generate(one, { limit: 1, prefix: [4, 7] }))
			const before = recording.commands.calls.length
			const [drawn] = await collectGeneration(backbone.generate(two, { limit: 1, prefix: [4, 12] }))
			// No snapshot fits the budget, so save is skipped before readback; the second step still
			// continues the 9 rows the first left live, as a step that names no boundary does.
			expect(recording.commands.calls.slice(before)).toStrictEqual([
				['predict', 9],
				['predict', 12],
			])
			const [coldDrawn] = await collectGeneration(cold.generate(two, { limit: 1 }))
			expect(drawn).toStrictEqual(coldDrawn)
		},
	)

	it('continues the rows a prompt shares with the live rows of a base of attention blocks alone past a head no snapshot holds, where the prompt parts from them and a budget keeps none', async () => {
		const options = await createBackboneOptions(BASE, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({
			...options,
			forward: recording.forward,
			prefixes: 2,
			budget: 1,
		})
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(BASE, 32))
		onTestFinished(() => cold.destroy())
		const head = requireValue(heads[0])
		const one = [...head, ...question, ...opener]
		const two = [...head, ...question, 50, 51, 52, ...opener]
		await collectGeneration(backbone.generate(one, { limit: 1, prefix: [4, 7] }))
		const before = recording.commands.calls.length
		const [drawn] = await collectGeneration(backbone.generate(two, { limit: 1, prefix: [4, 10] }))
		// The second prompt holds 7 of the 9 live rows, the head and the question, then parts from them:
		// the step continues those 7, and the 4 head rows run in no forward again.
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['predict', 7],
			['predict', 10],
		])
		const [coldDrawn] = await collectGeneration(cold.generate(two, { limit: 1 }))
		expect(drawn).toStrictEqual(coldDrawn)
	})

	it.each([
		{ name: 'attention blocks alone', base: BASE },
		{ name: 'delta blocks', base: HYBRID },
	])(
		"keeps the copy of a count the slot's live rows end at with no forward on a base of $name, so a later forward that loads it returns the logits of a cold backbone",
		async ({ base }) => {
			const options = await createBackboneOptions(base, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(base, 32))
			onTestFinished(() => cold.destroy())
			const one = [...requireValue(heads[0]), ...question, ...opener]
			const two = [...one, 50, 51, 52, ...opener]
			await backbone.predict(one)
			const before = recording.commands.calls.length
			const [drawn] = await collectGeneration(backbone.generate(two, { limit: 1, prefix: 9 }))
			// The forward holds exactly the 9 rows the count names, so their copy is taken as they stand.
			expect(recording.commands.calls.slice(before)).toStrictEqual([
				['save', 9],
				['predict', 9],
			])
			const [coldDrawn] = await collectGeneration(cold.generate(two, { limit: 1 }))
			expect(drawn).toStrictEqual(coldDrawn)
			// Another sequence takes the live rows; a sequence over the 9 rows then loads their copy.
			await backbone.predict([...requireValue(heads[2]), ...question])
			const sequence = [...one, 80, 81]
			const after = recording.commands.calls.length
			const warm = await backbone.predict(sequence)
			const fresh = await cold.predict(sequence)
			expect(recording.commands.calls.slice(after)).toStrictEqual([
				['load', 9],
				['predict', 9],
			])
			expect(matchesBits(warm, fresh)).toBe(true)
		},
	)

	it.each([
		{
			name: 'attention blocks alone, with no forward',
			base: BASE,
			commands: [
				['save', 4],
				['predict', 4],
				['save', 7],
				['predict', 7],
			],
		},
		{
			name: 'delta blocks, by a forward from row 0',
			base: HYBRID,
			commands: [
				['predict', 0],
				['save', 4],
				['predict', 4],
				['save', 7],
				['predict', 7],
			],
		},
	])(
		'keeps the copy of a head where the prompt parts from the live rows of a base of $name, so a later forward that loads it returns the logits of a cold backbone',
		async ({ base, commands }) => {
			const options = await createBackboneOptions(base, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
			onTestFinished(() => backbone.destroy())
			const cold = new Backbone(await createBackboneOptions(base, 32))
			onTestFinished(() => cold.destroy())
			const head = requireValue(heads[0])
			const next = [...head, ...second, ...opener]
			await backbone.predict([...head, ...question, ...opener])
			const before = recording.commands.calls.length
			const [drawn] = await collectGeneration(backbone.generate(next, { limit: 1, prefix: [4, 7] }))
			// The live rows hold the 4 head rows and 5 rows the prompt does not: an attention block's
			// first rows stand as a forward over the head leaves them, and a delta block's state does not.
			expect(recording.commands.calls.slice(before)).toStrictEqual(commands)
			const [coldDrawn] = await collectGeneration(cold.generate(next, { limit: 1 }))
			expect(drawn).toStrictEqual(coldDrawn)
			// Another sequence takes the live rows; a sequence over the head then loads its copy.
			await backbone.predict([...requireValue(heads[2]), ...question])
			const sequence = [...head, 80, 81]
			const after = recording.commands.calls.length
			const warm = await backbone.predict(sequence)
			const fresh = await cold.predict(sequence)
			expect(recording.commands.calls.slice(after)).toStrictEqual([
				['load', 4],
				['predict', 4],
			])
			expect(matchesBits(warm, fresh)).toBe(true)
		},
	)

	it("keeps the copy of a count that ends one row before the prompt's last with no forward where the live rows of a base of attention blocks alone hold the whole prompt, so a retry forwards its last row alone", async () => {
		const options = await createBackboneOptions(BASE, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(BASE, 32))
		onTestFinished(() => cold.destroy())
		const prompt = [...requireValue(heads[0]), ...question, ...opener]
		await collectGeneration(backbone.generate(prompt, { limit: 1 }))
		const before = recording.commands.calls.length
		const [drawn] = await collectGeneration(backbone.generate(prompt, { limit: 1, prefix: 8 }))
		// The retry's first forward runs the prompt's last row over the 8 live rows before it, which
		// are the count's rows.
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['save', 8],
			['predict', 8],
		])
		const [coldDrawn] = await collectGeneration(cold.generate(prompt, { limit: 1 }))
		expect(drawn).toStrictEqual(coldDrawn)
		// Another sequence takes the live rows; a sequence over the 8 rows then loads their copy.
		await backbone.predict([...requireValue(heads[2]), ...question])
		const sequence = [...prompt.slice(0, 8), 80, 81]
		const after = recording.commands.calls.length
		const warm = await backbone.predict(sequence)
		const fresh = await cold.predict(sequence)
		expect(recording.commands.calls.slice(after)).toStrictEqual([
			['load', 8],
			['predict', 8],
		])
		expect(matchesBits(warm, fresh)).toBe(true)
	})

	it.each([
		{ name: 'the head and a boundary the second step supersedes', named: [4, 7] },
		{ name: 'the head alone', named: [4] },
	])(
		"drops the snapshot a step's boundary supersedes before it makes room in the budget, so another conversation's parked rows stay where the first step named $name",
		async ({ named }) => {
			const options = await createBackboneOptions(HYBRID, 32)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			// A snapshot or a parked slot of n rows rests in 256 n + 16,896 bytes here. The budget holds
			// the 4-row head, the 10-row boundary, and 9 parked rows (56,576 bytes), and not the 7-row
			// boundary beside them (75,264 bytes).
			const backbone = new Backbone({
				...options,
				forward: recording.forward,
				prefixes: 2,
				slots: 2,
				budget: 65_920,
			})
			onTestFinished(() => backbone.destroy())
			const head = requireValue(heads[0])
			const one = [...head, ...question, ...opener]
			const other = [...requireValue(heads[2]), ...question, ...opener]
			const two = [...head, ...question, 60, 61, 62, ...opener]
			await collectGeneration(backbone.generate(one, { limit: 1, slot: 'a', prefix: named }))
			await collectGeneration(backbone.generate(other, { limit: 1, slot: 'b' }))
			await collectGeneration(backbone.generate(two, { limit: 1, slot: 'a', prefix: [4, 10] }))
			const before = recording.commands.calls.length
			await collectGeneration(backbone.generate([...other, 70, 71], { limit: 1, slot: 'b' }))
			// The other conversation parks the first one's 12 rows, loads its own 9, and continues them.
			expect(recording.commands.calls.slice(before)).toStrictEqual([
				['save', 12],
				['load', 9],
				['predict', 9],
			])
			const after = recording.commands.calls.length
			await backbone.predict([...two.slice(0, 10), 80, 81])
			expect(recording.commands.calls.slice(after)).toStrictEqual([
				['load', 10],
				['predict', 10],
			])
		},
	)

	it('restores a prefix snapshot to the bit in the fast mode, so a forward that loads it returns the logits of a backbone without snapshots', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const context = { ...options.context, strict: false }
		const recording = createRecordingForward(
			new KernelForward({ ...pickKernelForwardOptions(options), context }),
		)
		const backbone = new Backbone({ ...options, context, forward: recording.forward, prefixes: 1 })
		onTestFinished(() => backbone.destroy())
		const coldOptions = await createBackboneOptions(HYBRID, 32)
		const coldContext = { ...coldOptions.context, strict: false }
		const cold = new Backbone({
			...coldOptions,
			context: coldContext,
			forward: new KernelForward({
				...pickKernelForwardOptions(coldOptions),
				context: coldContext,
			}),
		})
		onTestFinished(() => cold.destroy())
		const boundary = [...system, ...question]
		const sequence = [...boundary, 50, 60, 70, 40, 41]
		await collectGeneration(backbone.generate([...boundary, ...opener], { limit: 1, prefix: 9 }))
		const before = recording.commands.calls.length
		const warm = await backbone.predict(sequence)
		const fresh = await cold.predict(sequence)
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['load', 9],
			['predict', 9],
		])
		expect(warm.every((value) => Number.isFinite(value))).toBe(true)
		expect(
			warm.reduce((most, value, index) => Math.max(most, Math.abs(value - (fresh[index] ?? 0))), 0),
		).toBe(0)
		expect(matchesBits(warm, fresh)).toBe(true)
	})

	it('runs the steps of a loop in the fast mode over two boundaries a step, so each step loads the boundary before it and draws the tokens and logits of a backbone without snapshots', async () => {
		const options = await createBackboneOptions(HYBRID, 32)
		const context = { ...options.context, strict: false }
		const recording = createRecordingForward(
			new KernelForward({ ...pickKernelForwardOptions(options), context }),
		)
		const backbone = new Backbone({ ...options, context, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const coldOptions = await createBackboneOptions(HYBRID, 32)
		const coldContext = { ...coldOptions.context, strict: false }
		const cold = new Backbone({
			...coldOptions,
			context: coldContext,
			forward: new KernelForward({
				...pickKernelForwardOptions(coldOptions),
				context: coldContext,
			}),
		})
		onTestFinished(() => cold.destroy())
		const drawn: Array<readonly number[]> = []
		const reference: Array<readonly number[]> = []
		for (const [step, prompt] of steps.slice(0, 4).entries()) {
			const [tokens] = await collectGeneration(
				backbone.generate(prompt, { limit: 2, prefix: [6, 9 + 3 * step] }),
			)
			const [coldTokens] = await collectGeneration(cold.generate(prompt, { limit: 2 }))
			drawn.push(tokens)
			reference.push(coldTokens)
		}
		const before = recording.commands.calls.length
		const warm = await backbone.predict(requireValue(steps[4]))
		const fresh = await cold.predict(requireValue(steps[4]))
		expect(recording.commands.calls.filter(([operation]) => operation === 'load')).toStrictEqual([
			['load', 9],
			['load', 12],
			['load', 15],
			['load', 18],
		])
		expect(recording.commands.calls.slice(before)).toStrictEqual([
			['load', 18],
			['predict', 18],
		])
		expect(drawn).toStrictEqual(reference)
		expect(warm.every((value) => Number.isFinite(value))).toBe(true)
		expect(matchesBits(warm, fresh)).toBe(true)
	})

	it('keeps two boundaries a step on a base of attention blocks alone, so a step continues its live rows, another conversation loads the head, and each draws the tokens of a cold backbone', async () => {
		const options = await createBackboneOptions(BASE, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(BASE, 32))
		onTestFinished(() => cold.destroy())
		const drawn: Array<readonly number[]> = []
		const reference: Array<readonly number[]> = []
		for (const [step, prompt] of steps.entries()) {
			const [tokens] = await collectGeneration(
				backbone.generate(prompt, { limit: 1, prefix: [6, 9 + 3 * step] }),
			)
			const [coldTokens] = await collectGeneration(cold.generate(prompt, { limit: 1 }))
			drawn.push(tokens)
			reference.push(coldTokens)
		}
		const looped = recording.commands.calls.length
		await backbone.predict([1, 2, 3])
		const warm = await backbone.predict(requireValue(steps[5]))
		const loaded = recording.commands.calls.length
		const other = [...system, ...second, ...opener]
		const [fresh] = await collectGeneration(backbone.generate(other, { limit: 1, prefix: [6, 9] }))
		const [coldFresh] = await collectGeneration(cold.generate(other, { limit: 1 }))
		// Attention rows rewind, so each step continues the 9 + 3k rows its prompt shares with the live
		// rows and loads nothing.
		expect(recording.commands.calls.slice(0, looped)).toStrictEqual([
			['predict', 0],
			['save', 6],
			['predict', 6],
			['save', 9],
			['predict', 9],
			...[9, 12, 15, 18, 21].flatMap((held) => [
				['predict', held],
				['save', held + 3],
				['predict', held + 3],
			]),
		])
		// Another sequence takes the live rows; the loop's last prompt then loads its 24 kept rows.
		expect(recording.commands.calls.slice(looped, loaded)).toStrictEqual([
			['predict', 0],
			['load', 24],
			['predict', 24],
		])
		expect(matchesBits(warm, await predictCold(BASE, requireValue(steps[5]), 32))).toBe(true)
		// The other conversation shares the 6 head rows with the live rows, which the held head covers.
		expect(recording.commands.calls.slice(loaded)).toStrictEqual([
			['predict', 6],
			['save', 9],
			['predict', 9],
		])
		expect([...drawn, fresh]).toStrictEqual([...reference, coldFresh])
	})

	it('keeps the shorter count of token ids alone where a longer count holds an image embedding', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		const pictured: readonly SequenceEntry[] = [72, 101, image, 108, 5]
		const [drawn] = await collectGeneration(
			backbone.generate(pictured, { limit: 1, prefix: [2, 4] }),
		)
		const [coldDrawn] = await collectGeneration(cold.generate(pictured, { limit: 1 }))
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['save', 2],
			['predict', 2],
		])
		expect(drawn).toStrictEqual(coldDrawn)
	})

	it('keeps no snapshot of a list under a drafter or with prefixes 0, and yields the tokens of a generation without the list', async () => {
		const prompt = requireValue(steps[0])
		const alone = new Backbone(await createBackboneOptions(HYBRID, 32))
		onTestFinished(() => alone.destroy())
		const [tokens] = await collectDrafterGeneration(alone.generate(prompt, { limit: 4 }))
		const options = await createBackboneOptions(HYBRID, 32)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const { drafter } = createScriptedDrafter(backbone.digest, 4, [...prompt, ...tokens])
		const [drafted] = await collectDrafterGeneration(
			backbone.generate(prompt, { limit: 4, drafter, prefix: [6, 9] }),
		)
		expect(drafted).toStrictEqual(tokens)
		expect(recording.commands.calls.map(([operation]) => operation)).not.toContain('save')
		expect(recording.commands.calls.at(0)).toStrictEqual(['prefill', 0])
		const plainOptions = await createBackboneOptions(HYBRID, 32)
		const plainRecording = createRecordingForward(
			new KernelForward(pickKernelForwardOptions(plainOptions)),
		)
		const plain = new Backbone({ ...plainOptions, forward: plainRecording.forward })
		onTestFinished(() => plain.destroy())
		const [undrafted] = await collectGeneration(
			plain.generate(prompt, { limit: 1, prefix: [6, 9] }),
		)
		expect(undrafted).toStrictEqual(tokens.slice(0, 1))
		expect(plainRecording.commands.calls).toStrictEqual([['predict', 0]])
	})

	it('keeps no snapshot of a list under a drafter the image in the prompt turns off, and yields the tokens of a generation without the drafter and the list', async () => {
		const rotary = buildRotaryHybridBase()
		const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const options = await createBackboneOptions(rotary, TINY_HYBRID_LIMIT)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
		onTestFinished(() => backbone.destroy())
		const cold = new Backbone(await createBackboneOptions(rotary, TINY_HYBRID_LIMIT))
		onTestFinished(() => cold.destroy())
		const pictured: readonly SequenceEntry[] = [72, 101, image, 108, 5]
		const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [])
		// The image sends the generation down the path without rounds, where the two rows before the
		// image would hold a snapshot; the drafter in its options still keeps none.
		const [drafted] = await collectDrafterGeneration(
			backbone.generate(pictured, { limit: 1, drafter, prefix: [2, 4] }),
		)
		const [coldDrawn] = await collectGeneration(cold.generate(pictured, { limit: 1 }))
		expect(recording.commands.calls).toStrictEqual([['predict', 0]])
		expect(proposals.count).toBe(0)
		expect(drafted).toStrictEqual(coldDrawn)
	})

	it('keeps no snapshot of a head no snapshot holds while a longer held snapshot starts the prompt on a base of attention blocks alone, and restores to the bit in the fast mode there', async () => {
		const options = await createBackboneOptions(BASE, 32)
		const context = { ...options.context, strict: false }
		const recording = createRecordingForward(
			new KernelForward({ ...pickKernelForwardOptions(options), context }),
		)
		const backbone = new Backbone({ ...options, context, forward: recording.forward, prefixes: 3 })
		onTestFinished(() => backbone.destroy())
		const coldOptions = await createBackboneOptions(BASE, 32)
		const coldContext = { ...coldOptions.context, strict: false }
		const cold = new Backbone({
			...coldOptions,
			context: coldContext,
			forward: new KernelForward({
				...pickKernelForwardOptions(coldOptions),
				context: coldContext,
			}),
		})
		onTestFinished(() => cold.destroy())
		const [one, two, three] = steps
		const rival = [...requireValue(heads[1]), 1, 2, ...question, ...opener]
		await collectGeneration(backbone.generate(requireValue(one), { limit: 1, prefix: [6, 9] }))
		await collectGeneration(backbone.generate(requireValue(two), { limit: 1, prefix: [6, 12] }))
		// Another conversation under another head: its two snapshots drop the first head, and its rows
		// take the live ones.
		await collectGeneration(backbone.generate(rival, { limit: 1, prefix: [6, 9] }))
		const before = recording.commands.calls.length
		const warm = await backbone.predict(requireValue(two))
		const loaded = recording.commands.calls.length
		await backbone.predict(rival)
		const again = recording.commands.calls.length
		const [drawn] = await collectGeneration(
			backbone.generate(requireValue(three), { limit: 1, prefix: [6, 15] }),
		)
		expect(backbone.strict).toBe(false)
		expect(recording.commands.calls.slice(before, loaded)).toStrictEqual([
			['load', 12],
			['predict', 12],
		])
		expect(matchesBits(warm, await cold.predict(requireValue(two)))).toBe(true)
		// The step loads the 12 rows a snapshot holds and runs no row of the head it names.
		expect(recording.commands.calls.slice(again)).toStrictEqual([
			['load', 12],
			['predict', 12],
			['save', 15],
			['predict', 15],
		])
		const [coldDrawn] = await collectGeneration(cold.generate(requireValue(three), { limit: 1 }))
		expect(drawn).toStrictEqual(coldDrawn)
	})

	it.each([[[4, -1]], [[1.5]], [[Number.NaN]], [[2, 4, Number.POSITIVE_INFINITY]]])(
		'refuses a generation prefix list of %j with ARGUMENT and the list as its context',
		async (value) => {
			const options = await createBackboneOptions(BASE, 16)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
			onTestFinished(() => backbone.destroy())
			const refusal = await backbone
				.generate([72, 101, 108], { prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
				context: { prefix: value },
			})
			expect(recording.commands.calls).toStrictEqual([])
		},
	)

	it.each([-1, 1.5, Number.NaN])(
		'refuses a prefixes or a generation prefix of %s with ARGUMENT',
		async (value) => {
			const options = await createBackboneOptions(BASE, 16)
			onTestFinished(() => options.executor.destroy())
			expect(captureError(() => new Backbone({ ...options, prefixes: value }))).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefixes'),
			})
			const backbone = new Backbone(options)
			const refusal = await backbone
				.generate([72, 101], { prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
			})
			const executor = new SerialExecutor()
			const load = await createBackbone(new MemorySource(BASE), {
				executor,
				prefixes: value,
			}).catch((caught: unknown) => caught)
			expect(load).toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('prefixes') })
			const shared = await createSharedWeights(new MemorySource(BASE), { slots: 1, limit: 16 })
			const bind = await createSharedBackbone(shared, {
				slot: 0,
				executor: new SerialExecutor(),
				prefixes: value,
			}).catch((caught: unknown) => caught)
			expect(bind).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefixes'),
				context: { prefixes: value },
			})
		},
	)

	it('refuses prefixes over a forward that saves no cache with UNSUPPORTED, and keeps no snapshot with the default of 0', async () => {
		const options = await createBackboneOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const roundless = createRoundlessForward(new KernelForward(pickKernelForwardOptions(options)))
		expect(
			captureError(() => new Backbone({ ...options, forward: roundless, prefixes: 1 })),
		).toMatchObject({ code: 'UNSUPPORTED', message: expect.stringContaining('save or load') })
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		await collectGeneration(backbone.generate([...system, ...first], { limit: 1, prefix: 6 }))
		expect(recording.commands.calls).toStrictEqual([['predict', 0]])
	})
})

describe('Backbone evict', () => {
	it('passes the digests to its forward behind the forwards before it, and leaves its binding and logits as they were', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const order = createRecorder<readonly [step: string, digests?: readonly string[]]>()
		const backbone = new Backbone({
			...options,
			forward: Object.assign({}, createSelectionForward(inner).forward, {
				predict: async (command: PredictCommand) => {
					const logits = await inner.predict(command)
					order.handler('predict')
					return logits
				},
				evict: async (command: EvictCommand) => order.handler('evict', command.digests),
			}),
		})
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(backbone.architecture, [[0, 'attn_q']], {
					base: backbone.digest,
					seed: 19,
				}),
			),
		)
		await backbone.adapt(adapter)
		const [logits] = await Promise.all([
			backbone.predict([1, 2, 3]),
			backbone.evict([adapter.digest]),
		])
		await backbone.evict([])
		expect(order.calls).toStrictEqual([['predict'], ['evict', [adapter.digest]]])
		expect(backbone.adapter?.digest).toBe(adapter.digest)
		expect(await backbone.predict([1, 2, 3])).toStrictEqual(logits)
		await backbone.destroy()
		await expect(backbone.evict([adapter.digest])).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('resolves without work over a forward that leaves evict out', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		await expect(backbone.evict(['a'.repeat(64)])).resolves.toBeUndefined()
	})
})

describe('Backbone hybrid advance rewind', () => {
	it.for([0, 1, 2, 3])(
		'delegates hybrid mask transitions at batch index %i to restore with exact kept counts',
		async (transitionIndex) => {
			const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
			const inner = new KernelForward(pickKernelForwardOptions(options))
			const restoreCalls: RestoreCommand[] = []
			const deltaState = { past: 3, windows: [], matrices: [] }
			const closeId = 15
			const braceId = 16
			const fillerIds = [10, 11, 12, 13]
			const scriptedIds = Uint32Array.from(
				fillerIds.map((id, idx) => (idx === transitionIndex ? closeId : id)),
			)
			const scriptedLogits = Float32Array.of(4, 3.5, 3, 2.5)
			const backbone = new Backbone({
				...options,
				forward: Object.assign(createSelectionForward(inner).forward, {
					restore: async (cmd: RestoreCommand) => {
						restoreCalls.push(cmd)
						const saved = await inner.save({ rows: cmd.state.past })
						await inner.restore({ state: saved.delta ?? cmd.state, count: cmd.count })
					},
					advance: async (cmd: AdvanceCommand) => {
						const count = cmd.count
						return {
							ids: scriptedIds.subarray(0, count),
							logits: scriptedLogits.subarray(0, count),
							state: deltaState,
						}
					},
				}),
			})
			onTestFinished(() => backbone.destroy())
			const [tokens] = await collectGeneration(
				backbone.generate([1, 2, 3], {
					limit: transitionIndex + 3,
					mask: {
						clear: () => ({ key: 'think', accepted: false, free: true }),
						mask: () => undefined,
						advance: (state, token) =>
							token === closeId
								? { key: 'forceBrace', accepted: false, free: false }
								: state.key === 'forceBrace'
									? { key: 'json', accepted: true, free: false }
									: state,
						force: (state) => (state.key === 'forceBrace' ? [braceId] : undefined),
					},
				}),
			)
			expect(tokens.slice(0, transitionIndex + 3)).toStrictEqual([
				81,
				...scriptedIds.subarray(0, transitionIndex + 1),
				braceId,
			])
			const expectedRestores =
				transitionIndex < 3 ? [{ state: deltaState, count: transitionIndex + 1 }] : []
			expect(restoreCalls).toStrictEqual(expectedRestores)
		},
	)

	it('preserves next-turn hybrid cache on early EOS during advance and skips stale restore after intervening predict or embed', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const calls: string[] = []
		const restoreCounts: number[] = []
		const deltaState = { past: 3, windows: [], matrices: [] }
		const eos = options.tokenizer.ends[0] ?? 2
		const backbone = new Backbone({
			...options,
			forward: Object.assign(createSelectionForward(inner).forward, {
				embed: (cmd: EmbedCommand) => {
					calls.push(`embed:${cmd.tokens.length}`)
					return inner.embed(cmd)
				},
				predict: (cmd: PredictCommand) => {
					calls.push(`predict:${cmd.past}`)
					return inner.predict(cmd)
				},
				restore: async (cmd: RestoreCommand) => {
					restoreCounts.push(cmd.count)
					const saved = await inner.save({ rows: cmd.state.past })
					await inner.restore({ state: saved.delta ?? cmd.state, count: cmd.count })
				},
				advance: async (cmd: AdvanceCommand) => {
					calls.push(`advance:${cmd.past}`)
					return {
						ids: Uint32Array.of(5, eos, 7, 8).subarray(0, cmd.count),
						logits: Float32Array.of(4, 3, 2, 1).subarray(0, cmd.count),
						state: deltaState,
					}
				},
			}),
		})
		onTestFinished(() => backbone.destroy())

		// 1. Early EOS at index 1 restores 1 row (sequence.length - 1 = 4, deltaState.past = 3 -> count = 1)
		//    and keeps cached prefix [1, 2, 3, 81] for the next turn.
		const [firstTurn] = await collectGeneration(backbone.generate([1, 2, 3], { limit: 5 }))
		expect(firstTurn).toStrictEqual([81, 5])
		expect(restoreCounts).toStrictEqual([1])
		await backbone.predict([1, 2, 3, 81, 9])
		expect(calls.at(-1)).toBe('predict:4')

		// 2. Intervening embed/predict while advance generator is paused clears #state before EOS rewind.
		const gen = backbone.generate([1, 2, 3], { limit: 5 })
		expect(await gen.next()).toStrictEqual({ value: 81, done: false })
		expect(await gen.next()).toStrictEqual({ value: 5, done: false })
		await backbone.embed([10, 11], 1)
		const restoresBeforeResume = restoreCounts.length
		const secondStep = await gen.next()
		expect(secondStep.done).toBe(true)
		expect(restoreCounts).toHaveLength(restoresBeforeResume)
	})

	it.each([
		['llama-q8', BASE, TINY_ARCHITECTURE, 16, 'attn_q'],
		['hybrid-q8', HYBRID, TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT, 'attn_qkv'],
	] as const)(
		'parks and restores per-binding KV and delta caches across adapt A -> B -> A in Q8_0/F16 (%s)',
		async (_label, bytes, arch, limit, target) => {
			const options = await createBackboneOptions(bytes, limit)
			const context = { ...options.context, strict: false }
			const inner = new KernelForward({ ...pickKernelForwardOptions(options), context })
			const stats: { loads: number; saves: number; pasts: number[] } = {
				loads: 0,
				saves: 0,
				pasts: [],
			}
			const backbone = new Backbone({
				...options,
				context,
				bindings: 2,
				forward: Object.assign(createSelectionForward(inner).forward, {
					save: async (command: Parameters<NonNullable<typeof inner.save>>[0]) => {
						stats.saves += 1
						return inner.save(command)
					},
					load: async (command: Parameters<NonNullable<typeof inner.load>>[0]) => {
						stats.loads += 1
						return inner.load(command)
					},
					predict: (command: PredictCommand) => {
						stats.pasts.push(command.past)
						return inner.predict(command)
					},
					adapt: (command: Parameters<NonNullable<typeof inner.adapt>>[0]) => inner.adapt(command),
				}),
			})
			onTestFinished(() => backbone.destroy())
			const adapterA = new Adapter({
				digest: 'a'.repeat(64),
				family: arch.family,
				alpha: 4,
				base: options.digest,
				pairs: [buildAdapterPair(arch, 0, target, 2, 4, 7)],
			})
			const adapterB = new Adapter({
				digest: 'b'.repeat(64),
				family: arch.family,
				alpha: 4,
				base: options.digest,
				pairs: [buildAdapterPair(arch, 0, target, 2, 4, 13)],
			})
			const prefix = [1, 2, 3]
			const nextSeq = [1, 2, 3, 4]
			await backbone.adapt?.(adapterA)
			await backbone.predict(prefix)
			await backbone.adapt?.(adapterB)
			await backbone.predict(prefix)
			expect(stats.saves).toBeGreaterThanOrEqual(1)
			const loadsBeforeReturn = stats.loads
			await backbone.adapt?.(adapterA)
			expect(stats.loads).toBe(loadsBeforeReturn + 1)
			const warmA = await backbone.predict(nextSeq)
			expect(stats.pasts.at(-1)).toBe(prefix.length)

			const coldOptions = await createBackboneOptions(bytes, limit)
			const coldContext = { ...coldOptions.context, strict: false }
			const cold = new Backbone({
				...coldOptions,
				context: coldContext,
				forward: new KernelForward({
					...pickKernelForwardOptions(coldOptions),
					context: coldContext,
				}),
			})
			onTestFinished(() => cold.destroy())
			await cold.adapt?.(adapterA)
			const coldA = await cold.predict(nextSeq)
			const maxDiff = warmA.reduce(
				(best, value, idx) => Math.max(best, Math.abs(value - (coldA[idx] ?? 0))),
				0,
			)
			expect(maxDiff).toBeLessThan(0.5)
		},
	)

	it.each([
		['llama-f32', BASE, TINY_ARCHITECTURE, 16, 'attn_q'],
		['hybrid-f32', HYBRID, TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT, 'attn_qkv'],
	] as const)(
		'parks and restores per-binding KV and delta caches across adapt A -> B -> A in strict F32 (%s)',
		async (_label, bytes, arch, limit, target) => {
			const options = await createBackboneOptions(bytes, limit)
			const context = { ...options.context, strict: true }
			const inner = new KernelForward({ ...pickKernelForwardOptions(options), context })
			const stats: { loads: number; saves: number; pasts: number[] } = {
				loads: 0,
				saves: 0,
				pasts: [],
			}
			const backbone = new Backbone({
				...options,
				context,
				bindings: 2,
				forward: Object.assign(createSelectionForward(inner).forward, {
					save: async (command: Parameters<NonNullable<typeof inner.save>>[0]) => {
						stats.saves += 1
						return inner.save(command)
					},
					load: async (command: Parameters<NonNullable<typeof inner.load>>[0]) => {
						stats.loads += 1
						return inner.load(command)
					},
					predict: (command: PredictCommand) => {
						stats.pasts.push(command.past)
						return inner.predict(command)
					},
					adapt: (command: Parameters<NonNullable<typeof inner.adapt>>[0]) => inner.adapt(command),
				}),
			})
			onTestFinished(() => backbone.destroy())
			const adapterA = new Adapter({
				digest: 'a'.repeat(64),
				family: arch.family,
				alpha: 4,
				base: options.digest,
				pairs: [buildAdapterPair(arch, 0, target, 2, 4, 7)],
			})
			const adapterB = new Adapter({
				digest: 'b'.repeat(64),
				family: arch.family,
				alpha: 4,
				base: options.digest,
				pairs: [buildAdapterPair(arch, 0, target, 2, 4, 13)],
			})
			const prefix = [1, 2, 3]
			const nextSeq = [1, 2, 3, 4]
			await backbone.adapt?.(adapterA)
			await backbone.predict(prefix)
			await backbone.adapt?.(adapterB)
			await backbone.predict(prefix)
			expect(stats.saves).toBeGreaterThanOrEqual(1)
			const loadsBeforeReturn = stats.loads
			await backbone.adapt?.(adapterA)
			expect(stats.loads).toBe(loadsBeforeReturn + 1)
			const warmA = await backbone.predict(nextSeq)
			expect(stats.pasts.at(-1)).toBe(prefix.length)

			const coldOptions = await createBackboneOptions(bytes, limit)
			const coldContext = { ...coldOptions.context, strict: true }
			const cold = new Backbone({
				...coldOptions,
				context: coldContext,
				forward: new KernelForward({
					...pickKernelForwardOptions(coldOptions),
					context: coldContext,
				}),
			})
			onTestFinished(() => cold.destroy())
			await cold.adapt?.(adapterA)
			const coldA = await cold.predict(nextSeq)
			expect(warmA).toStrictEqual(coldA)
		},
	)

	it('auto-parks the live keyed slot before cold embed, score, and prefixes calls overwrite row 0', async () => {
		const options = await createBackboneOptions(BASE, 24)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const baseForward = createSelectionForward(inner).forward
		const pasts: number[] = []
		const stats = { saves: 0, loads: 0 }
		const backbone = new Backbone({
			...options,
			slots: 2,
			bindings: 2,
			forward: Object.assign({}, baseForward, {
				save: async (command: Parameters<NonNullable<typeof inner.save>>[0]) => {
					stats.saves += 1
					return inner.save(command)
				},
				load: async (command: Parameters<NonNullable<typeof inner.load>>[0]) => {
					stats.loads += 1
					return inner.load(command)
				},
				select: (command: Parameters<typeof baseForward.select>[0]) => {
					pasts.push(command.past)
					return baseForward.select(command)
				},
				predict: (command: PredictCommand) => {
					pasts.push(command.past)
					return inner.predict(command)
				},
				score: (command: Parameters<NonNullable<typeof inner.score>>[0]) => inner.score(command),
				prefixes: (command: Parameters<NonNullable<typeof inner.prefixes>>[0]) =>
					inner.prefixes(command),
			}),
		})
		onTestFinished(() => backbone.destroy())
		const prefix = [1, 2, 3]
		const [first] = await collectGeneration(backbone.generate(prefix, { limit: 1, slot: 'chat-1' }))
		expect(first.length).toBe(1)
		const savesAfterTurn = stats.saves
		await backbone.embed([7, 8], 1)
		expect(stats.saves).toBeGreaterThan(savesAfterTurn)
		await collectGeneration(backbone.generate([...prefix, ...first], { limit: 1, slot: 'chat-1' }))
		expect(stats.loads).toBeGreaterThanOrEqual(1)
		expect(pasts.at(-1)).toBeGreaterThan(0)

		const savesBeforeScore = stats.saves
		await backbone.score?.([4, 5, 6])
		expect(stats.saves).toBeGreaterThan(savesBeforeScore)

		// Re-activate chat-1 so prefixes also sees a live keyed slot to auto-park.
		await collectGeneration(backbone.generate([...prefix, ...first], { limit: 1, slot: 'chat-1' }))
		const savesBeforePrefixes = stats.saves
		await backbone.prefixes?.([4, 5, 6])
		expect(stats.saves).toBeGreaterThan(savesBeforePrefixes)
	})

	it('evicts LRU inactive bindings by bindings count and budget, fails soft for oversize, and clears on destroy', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const stats = { loads: 0 }
		const backbone = new Backbone({
			...options,
			bindings: 2,
			forward: Object.assign(createSelectionForward(inner).forward, {
				load: async (command: Parameters<NonNullable<typeof inner.load>>[0]) => {
					stats.loads += 1
					return inner.load(command)
				},
				adapt: (command: Parameters<NonNullable<typeof inner.adapt>>[0]) => inner.adapt(command),
			}),
		})
		const a = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 3)],
		})
		const b = new Adapter({
			digest: 'b'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 5)],
		})
		const c = new Adapter({
			digest: 'c'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)],
		})
		await backbone.adapt?.(a)
		await backbone.predict([1, 2, 3])
		await backbone.adapt?.(b)
		await backbone.predict([1, 2, 3])
		await backbone.adapt?.(c)
		await backbone.predict([1, 2, 3])
		const loadsBeforeA = stats.loads
		await backbone.adapt?.(a)
		expect(stats.loads).toBe(loadsBeforeA)
		await backbone.destroy()

		// Oversize budget fails soft (never throws, skips parking and misses on return).
		const tinyBudgetOptions = await createBackboneOptions(BASE, 16)
		const tinyInner = new KernelForward(pickKernelForwardOptions(tinyBudgetOptions))
		const tinyStats = { loads: 0 }
		const tinyBudget = new Backbone({
			...tinyBudgetOptions,
			bindings: 2,
			budget: 1,
			forward: Object.assign(createSelectionForward(tinyInner).forward, {
				load: async (command: Parameters<NonNullable<typeof tinyInner.load>>[0]) => {
					tinyStats.loads += 1
					return tinyInner.load(command)
				},
				adapt: (command: Parameters<NonNullable<typeof tinyInner.adapt>>[0]) =>
					tinyInner.adapt(command),
			}),
		})
		onTestFinished(() => tinyBudget.destroy())
		await tinyBudget.adapt?.(a)
		await tinyBudget.predict([1, 2, 3])
		await tinyBudget.adapt?.(b)
		await tinyBudget.adapt?.(a)
		expect(tinyStats.loads).toBe(0)
	})

	it('preserves active binding on abort during save, clears live slot on abort after switch, and refuses bindings > 1 without save/load', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const unsupported = captureError(
			() =>
				new Backbone({
					...options,
					bindings: 2,
					forward: {
						embed: (command) => inner.embed(command),
						predict: (command) => inner.predict(command),
						adapt: (command) => inner.adapt(command),
						destroy: () => inner.destroy(),
					},
				}),
		)
		expect(unsupported).toMatchObject({ code: 'UNSUPPORTED' })

		const controller = new AbortController()
		const backbone = new Backbone({
			...options,
			bindings: 2,
			forward: Object.assign(createSelectionForward(inner).forward, {
				save: async (command: Parameters<NonNullable<typeof inner.save>>[0]) => {
					controller.abort()
					return inner.save(command)
				},
				adapt: (command: Parameters<NonNullable<typeof inner.adapt>>[0]) => inner.adapt(command),
			}),
		})
		onTestFinished(() => backbone.destroy())
		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 3)],
		})
		const adapterB = new Adapter({
			digest: 'b'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 5)],
		})
		await backbone.adapt?.(adapterA)
		await backbone.predict([1, 2, 3])
		await expect(backbone.adapt?.(adapterB, { signal: controller.signal })).rejects.toMatchObject({
			code: 'ABORT',
		})
		expect(backbone.adapter?.digest).toBe(adapterA.digest)

		// Single-slot Cache Bag (slots: 1, bindings: 2) still auto-parks conversation KV on embed.
		const singleSlotOptions = await createBackboneOptions(BASE, 24)
		const singleInner = new KernelForward(pickKernelForwardOptions(singleSlotOptions))
		const singleBaseForward = createSelectionForward(singleInner).forward
		const singleStats: { saves: number; loads: number; pasts: number[] } = {
			saves: 0,
			loads: 0,
			pasts: [],
		}
		const singleBackbone = new Backbone({
			...singleSlotOptions,
			slots: 1,
			bindings: 2,
			forward: Object.assign({}, singleBaseForward, {
				save: async (command: Parameters<NonNullable<typeof singleInner.save>>[0]) => {
					singleStats.saves += 1
					return singleInner.save(command)
				},
				load: async (command: Parameters<NonNullable<typeof singleInner.load>>[0]) => {
					singleStats.loads += 1
					return singleInner.load(command)
				},
				select: (command: Parameters<typeof singleBaseForward.select>[0]) => {
					singleStats.pasts.push(command.past)
					return singleBaseForward.select(command)
				},
				predict: (command: PredictCommand) => {
					singleStats.pasts.push(command.past)
					return singleInner.predict(command)
				},
				adapt: (command: Parameters<NonNullable<typeof singleInner.adapt>>[0]) =>
					singleInner.adapt(command),
			}),
		})
		onTestFinished(() => singleBackbone.destroy())
		const [singleFirst] = await collectGeneration(
			singleBackbone.generate([1, 2, 3], { limit: 1, slot: 'solo' }),
		)
		const singleSavesBeforeEmbed = singleStats.saves
		await singleBackbone.embed([7, 8], 1)
		expect(singleStats.saves).toBeGreaterThan(singleSavesBeforeEmbed)
		await collectGeneration(
			singleBackbone.generate([1, 2, 3, ...singleFirst], { limit: 1, slot: 'solo' }),
		)
		expect(singleStats.loads).toBeGreaterThanOrEqual(1)
		expect(singleStats.pasts.at(-1)).toBeGreaterThan(0)

		// undefined <-> adapter.scaled(0) share 'none|none' key and preserve warm KV.
		await singleBackbone.predict([1, 2, 3])
		await singleBackbone.adapt?.(adapterA.scaled(0))
		await singleBackbone.predict([1, 2, 3, 4])
		expect(singleStats.pasts.at(-1)).toBe(3)

		// Abort after forward switch (during load on return) leaves live slot empty (past === 0).
		const abortLoadCtrl = new AbortController()
		const abortLoadOptions = await createBackboneOptions(BASE, 16)
		const abortLoadInner = new KernelForward(pickKernelForwardOptions(abortLoadOptions))
		const abortLoadControl = { armed: false }
		const abortLoadPasts: number[] = []
		const abortLoadBackbone = new Backbone({
			...abortLoadOptions,
			bindings: 2,
			forward: Object.assign(createSelectionForward(abortLoadInner).forward, {
				predict: (command: PredictCommand) => {
					abortLoadPasts.push(command.past)
					return abortLoadInner.predict(command)
				},
				adapt: async (command: Parameters<NonNullable<typeof abortLoadInner.adapt>>[0]) => {
					await abortLoadInner.adapt(command)
					if (abortLoadControl.armed) abortLoadCtrl.abort()
				},
			}),
		})
		onTestFinished(() => abortLoadBackbone.destroy())
		await abortLoadBackbone.adapt?.(adapterA)
		await abortLoadBackbone.predict([1, 2, 3])
		await abortLoadBackbone.adapt?.(adapterB)
		await abortLoadBackbone.predict([1, 2, 3])
		abortLoadControl.armed = true
		await expect(
			abortLoadBackbone.adapt?.(adapterA, { signal: abortLoadCtrl.signal }),
		).rejects.toMatchObject({ code: 'ABORT' })
		await abortLoadBackbone.predict([1, 2, 3, 4])
		expect(abortLoadPasts.at(-1)).toBe(0)
	})

	it('switches Cache Bag entries when clearing adapt(undefined) or section(undefined) with bindings > 1', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const stats: { loads: number; saves: number; pasts: number[] } = {
			loads: 0,
			saves: 0,
			pasts: [],
		}
		const backbone = new Backbone({
			...options,
			bindings: 2,
			forward: Object.assign({}, createSelectionForward(inner).forward, {
				save: async (command: Parameters<NonNullable<typeof inner.save>>[0]) => {
					stats.saves += 1
					return inner.save(command)
				},
				load: async (command: Parameters<NonNullable<typeof inner.load>>[0]) => {
					stats.loads += 1
					return inner.load(command)
				},
				predict: (command: PredictCommand) => {
					stats.pasts.push(command.past)
					return inner.predict(command)
				},
				adapt: (command: Parameters<NonNullable<typeof inner.adapt>>[0]) => inner.adapt(command),
				section: (command: Parameters<NonNullable<typeof inner.section>>[0]) =>
					inner.section(command),
			}),
		})
		onTestFinished(() => backbone.destroy())

		const coldOptions = await createBackboneOptions(BASE, 16)
		const cold = new Backbone({
			...coldOptions,
			forward: new KernelForward(pickKernelForwardOptions(coldOptions)),
		})
		onTestFinished(() => cold.destroy())

		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: TINY_ARCHITECTURE.family,
			alpha: 4,
			base: options.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)],
		})
		const prefix = [1, 2, 3]
		const nextSeq = [1, 2, 3, 4]
		const coldBase = await cold.predict(nextSeq)
		await cold.adapt?.(adapterA)
		const coldAdapterA = await cold.predict(nextSeq)

		// base -> adapt(adapterA) -> adapt(undefined) -> adapt(adapterA)
		await backbone.predict(prefix)
		await backbone.adapt?.(adapterA)
		await backbone.predict(prefix)
		const savesBeforeClearAdapt = stats.saves
		const loadsBeforeClearAdapt = stats.loads
		await backbone.adapt?.(undefined)
		expect(stats.saves).toBe(savesBeforeClearAdapt + 1)
		expect(stats.loads).toBe(loadsBeforeClearAdapt + 1)
		const warmBaseAfterAdapt = await backbone.predict(nextSeq)
		expect(stats.pasts.at(-1)).toBe(prefix.length)
		expect(warmBaseAfterAdapt).toStrictEqual(coldBase)

		const loadsBeforeReturnAdapt = stats.loads
		await backbone.adapt?.(adapterA)
		expect(stats.loads).toBe(loadsBeforeReturnAdapt + 1)
		const warmAdapterA = await backbone.predict(nextSeq)
		expect(stats.pasts.at(-1)).toBe(prefix.length)
		expect(warmAdapterA).toStrictEqual(coldAdapterA)

		// base -> section(patchA) -> section(undefined)
		const sectionOptions = await createBackboneOptions(BASE, 16)
		const sectionInner = new KernelForward(pickKernelForwardOptions(sectionOptions))
		const sectionStats: { loads: number; saves: number; pasts: number[] } = {
			loads: 0,
			saves: 0,
			pasts: [],
		}
		const sectionBackbone = new Backbone({
			...sectionOptions,
			bindings: 2,
			forward: Object.assign({}, createSelectionForward(sectionInner).forward, {
				save: async (command: Parameters<NonNullable<typeof sectionInner.save>>[0]) => {
					sectionStats.saves += 1
					return sectionInner.save(command)
				},
				load: async (command: Parameters<NonNullable<typeof sectionInner.load>>[0]) => {
					sectionStats.loads += 1
					return sectionInner.load(command)
				},
				predict: (command: PredictCommand) => {
					sectionStats.pasts.push(command.past)
					return sectionInner.predict(command)
				},
				adapt: (command: Parameters<NonNullable<typeof sectionInner.adapt>>[0]) =>
					sectionInner.adapt(command),
				section: (command: Parameters<NonNullable<typeof sectionInner.section>>[0]) =>
					sectionInner.section(command),
			}),
		})
		onTestFinished(() => sectionBackbone.destroy())
		const sectionPatch = new Section({
			digest: 'c'.repeat(64),
			family: 'llama',
			base: sectionOptions.digest,
			entries: [buildSectionEntry(sectionOptions.context.architecture, 'output_norm')],
		})
		await sectionBackbone.predict(prefix)
		await sectionBackbone.section?.(sectionPatch)
		await sectionBackbone.predict(prefix)
		const savesBeforeClearSection = sectionStats.saves
		const loadsBeforeClearSection = sectionStats.loads
		await sectionBackbone.section?.(undefined)
		expect(sectionStats.saves).toBe(savesBeforeClearSection + 1)
		expect(sectionStats.loads).toBe(loadsBeforeClearSection + 1)
		const warmBaseAfterSection = await sectionBackbone.predict(nextSeq)
		expect(sectionStats.pasts.at(-1)).toBe(prefix.length)
		expect(warmBaseAfterSection).toStrictEqual(coldBase)
	})
})

describe('Backbone forced ids', () => {
	it('marks each forced id in its token event and raises first and decode for drawn ids alone', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const heard = createRecorder<[token: number, forced: boolean]>()
		const metrics = createRecorder<[name: InferMetricName, value: number]>()
		const backbone = new Backbone({
			...options,
			on: { token: heard.handler, metric: metrics.handler },
		})
		onTestFinished(() => backbone.destroy())
		const [tokens, reason] = await collectGeneration(
			backbone.generate([1, 2, 3], { mask: createForcedTestMask([10, 11], 12).mask, limit: 5 }),
		)
		expect([tokens, reason]).toStrictEqual([[10, 11, 12, 12, 12], 'limit'])
		expect(heard.calls).toStrictEqual([
			[10, true],
			[11, true],
			[12, false],
			[12, false],
			[12, false],
		])
		expect(
			metrics.calls.map(([name]) => name).filter((name) => name === 'first' || name === 'decode'),
		).toStrictEqual(['first', 'decode', 'decode'])
	})

	it('yields the opening forced ids after the forward that reads the prompt', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const order: string[] = []
		const backbone = new Backbone({
			...options,
			forward: Object.assign({}, createSelectionForward(inner).forward, {
				predict: (command: PredictCommand) => {
					order.push(`predict:${command.sequence.length}`)
					return inner.predict(command)
				},
			}),
			on: { token: (token) => order.push(`token:${token}`) },
		})
		onTestFinished(() => backbone.destroy())
		const [tokens] = await collectGeneration(
			backbone.generate([1, 2, 3], { mask: createForcedTestMask([10, 11], 12).mask, limit: 4 }),
		)
		expect(tokens).toStrictEqual([10, 11, 12, 12])
		expect(order).toStrictEqual([
			'predict:5',
			'token:10',
			'token:11',
			'token:12',
			'predict:6',
			'token:12',
		])
	})

	it('yields a fully forced reply without a forward', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const forward = createSelectionForward(inner)
		const heard = createRecorder<[token: number, forced: boolean]>()
		const end = requireValue(options.tokenizer.ends[0], 'an end id')
		const backbone = new Backbone({
			...options,
			forward: forward.forward,
			on: { token: heard.handler },
		})
		onTestFinished(() => backbone.destroy())
		expect(
			await collectGeneration(
				backbone.generate([1, 2, 3], { mask: createForcedTestMask([10, 11], 12).mask, limit: 2 }),
			),
		).toStrictEqual([[10, 11], 'limit'])
		expect(
			await collectGeneration(
				backbone.generate([1, 2, 3], { mask: createForcedTestMask([10, end], 12).mask }),
			),
		).toStrictEqual([[10], 'end'])
		expect(heard.calls).toStrictEqual([
			[10, true],
			[11, true],
			[10, true],
		])
		expect(forward.calls.count).toBe(0)
	})

	it.each([
		['full logits', false],
		['a selection', true],
	])('yields each held id one time before a draw from %s throws', async (_, free) => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const forward = createSelectionForward(inner)
		const heard = createRecorder<[token: number, forced: boolean]>()
		const backbone = new Backbone({
			...options,
			forward: forward.forward,
			on: { token: heard.handler },
		})
		onTestFinished(() => backbone.destroy())
		const { mask } = createForcedTestMask([10, 11], 12)
		const thrown = new Error('The sampler refuses.')
		await expect(
			collectGeneration(
				backbone.generate([1, 2, 3], {
					mask: {
						...mask,
						advance: (state, token) => ({ ...mask.advance(state, token), free }),
					},
					sampler: {
						seed: 0,
						limit: 4,
						sample: () => {
							throw thrown
						},
						select: () => {
							throw thrown
						},
					},
				}),
			),
		).rejects.toBe(thrown)
		expect(forward.calls.count).toBe(free ? 1 : 0)
		expect(heard.calls).toStrictEqual([
			[10, true],
			[11, true],
		])
	})

	it('yields no held id when the prompt pass is aborted', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const controller = new AbortController()
		const heard = createRecorder<[token: number, forced: boolean]>()
		const backbone = new Backbone({
			...options,
			forward: Object.assign({}, createSelectionForward(inner).forward, {
				predict: (command: PredictCommand) => {
					controller.abort()
					return inner.predict(command)
				},
			}),
			on: { token: heard.handler },
		})
		onTestFinished(() => backbone.destroy())
		await expect(
			collectGeneration(
				backbone.generate(
					[1, 2, 3],
					{ mask: createForcedTestMask([10, 11], 12).mask, limit: 4 },
					controller.signal,
				),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(heard.calls).toStrictEqual([])
	})

	it('raises the first token event after the prompt pass on a cold and on a cached prompt under a schema mask', async () => {
		const { tokenizer, vocabulary } = createThinkSchemaTokenizer()
		const options = await createBackboneOptions(BASE, 32)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const colon = requireValue(tokenizer.encode(':')[0], 'the colon id')
		const start = requireValue(tokenizer.encode('t')[0], 'the id of t')
		const scripted = createScriptedMaskForward(
			createSelectionForward(inner).forward,
			vocabulary,
			[[[colon], start]],
			start,
		)
		const heard = createRecorder<[token: number, forced: boolean, forwards: number]>()
		const backbone = new Backbone({
			...options,
			context: {
				...options.context,
				architecture: { ...options.context.architecture, vocabulary },
			},
			tokenizer,
			forward: scripted.forward,
			on: { token: (token, forced) => heard.handler(token, forced, scripted.calls.count) },
		})
		onTestFinished(() => backbone.destroy())
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { met: { type: 'boolean' } },
				required: ['met'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary,
		})
		const [cold] = await collectGeneration(backbone.generate([1, 2], { mask }))
		expect(tokenizer.decode(cold)).toBe('{"met":true}')
		expect(heard.calls.flatMap(([, forced], index) => (forced ? [] : [index]))).toStrictEqual([
			'{"met":'.length,
		])
		expect(heard.calls[0]?.[2]).toBe(1)
		const before = heard.count
		const forwards = scripted.calls.count
		const [cached] = await collectGeneration(backbone.generate([1, 2], { mask }))
		expect(cached).toStrictEqual(cold)
		expect(scripted.calls.calls[forwards]?.[1]).toBeGreaterThan(0)
		expect(heard.calls[before]?.[2]).toBe(forwards + 1)
	})

	it('reuses live KV across distinct slot ids when slots is 1 and bindings exceeds 1', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const rec = createRecordingForward(inner)
		const backbone = new Backbone({
			...options,
			forward: rec.forward,
			slots: 1,
			bindings: 2,
		})
		onTestFinished(() => backbone.destroy())
		await collectGeneration(backbone.generate([1, 2, 3, 4], { slot: 'uuid-1', limit: 1 }))
		const before = rec.commands.count
		await collectGeneration(backbone.generate([1, 2, 3, 4, 5], { slot: 'uuid-2', limit: 1 }))
		const firstPredict = rec.commands.calls.slice(before).find(([op]) => op === 'predict')
		expect(firstPredict?.[1]).toBe(4)
	})

	it('skips forward.save when attention rows exceed budget', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const rec = createRecordingForward(inner)
		const backbone = new Backbone({
			...options,
			forward: rec.forward,
			slots: 2,
			bindings: 2,
			prefixes: 1,
			budget: 1,
		})
		onTestFinished(() => backbone.destroy())
		await collectGeneration(
			backbone.generate([1, 2, 3, 4, 5], { slot: 's1', limit: 1, prefix: [2] }),
		)
		await collectGeneration(backbone.generate([5, 6, 7], { slot: 's2', limit: 1 }))
		expect(rec.commands.calls.filter(([op]) => op === 'save')).toHaveLength(0)
	})
})
