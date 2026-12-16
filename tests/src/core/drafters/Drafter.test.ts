import { requireValue } from '@orkestrel/test'
import {
	computeDrafterLayout,
	createBackbone,
	createDrafter,
	createSampler,
	Drafter,
	FORWARD_CHUNK,
	MEMORY_PAGE,
	MemorySource,
	readDrafterArchitecture,
	readGGUFHeader,
	SerialExecutor,
} from '@src/core'
import { beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDrafterStates,
	buildTinyDrafterFile,
	buildTinyHybridBase,
	buildTinyInlineDrafterBundle,
	collectDrafterGeneration,
	computeDrafterReference,
	createRecordingExecutor,
	createTrackingSource,
	DRAFTER_PROMPT,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const TOKENS: readonly number[] = [72, 101, 108, 108, 111, 33, 7]

describe('Drafter', () => {
	const held: { draft?: Uint8Array<ArrayBuffer>; base?: Uint8Array<ArrayBuffer> } = {}
	beforeAll(() => {
		held.draft = buildTinyDrafterFile()
		held.base = buildTinyHybridBase()
	})

	// The `src:core` gate read this case at 1,651 to 5,283 ms under its lane's load (2026-11-29), past
	// the 5,000 ms default once, so its timeout is about three times the slowest reading.
	it(
		'proposes the greedy tokens of the reference forward in the strict and the fast mode, at 1, 2, and 4 tokens',
		{ timeout: 15_000 },
		async () => {
			const draft = requireValue(held.draft, 'the draft file')
			const { dimension } = TINY_HYBRID_ARCHITECTURE
			for (const strict of [true, false]) {
				const backbone = await createBackbone(
					new MemorySource(requireValue(held.base, 'the base')),
					{
						executor: new SerialExecutor(),
						strict,
						limit: TINY_HYBRID_LIMIT,
					},
				)
				onTestFinished(() => backbone.destroy())
				for (const count of [1, 2, 4]) {
					const drafter = await createDrafter(new MemorySource(draft), {
						backbone,
						executor: new SerialExecutor(),
						count,
					})
					onTestFinished(() => drafter.destroy())
					for (const seed of [5, 6]) {
						const states = buildDrafterStates(TOKENS.length - 1, dimension, seed)
						const proposals = await drafter.propose(TOKENS, states)
						expect(proposals).toStrictEqual(
							computeDrafterReference(draft, TOKENS, states, count, strict),
						)
						expect(proposals).toHaveLength(count)
					}
				}
			}
		},
	)

	it('reads the target states: zero states and drawn states each give their own reference proposals', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: new SerialExecutor(),
			count: 4,
		})
		onTestFinished(() => drafter.destroy())
		const { dimension } = TINY_HYBRID_ARCHITECTURE
		const zeros = Array.from({ length: TOKENS.length - 1 }, () => new Float32Array(dimension))
		const drawn = buildDrafterStates(TOKENS.length - 1, dimension, 11)
		const plain = await drafter.propose(TOKENS, zeros)
		const read = await drafter.propose(TOKENS, drawn)
		expect(plain).toStrictEqual(computeDrafterReference(draft, TOKENS, zeros, 4, true))
		expect(read).toStrictEqual(computeDrafterReference(draft, TOKENS, drawn, 4, true))
		expect(read).not.toStrictEqual(plain)
	})

	it('proposes what a fresh drafter proposes after a shorter, a longer, a divergent, and the same sequence', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const states = buildDrafterStates(TOKENS.length + 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const fresh = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: new SerialExecutor(),
		})
		onTestFinished(() => fresh.destroy())
		const expected = await fresh.propose(TOKENS, states.slice(0, TOKENS.length - 1))
		const used = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: new SerialExecutor(),
		})
		onTestFinished(() => used.destroy())
		for (const tokens of [TOKENS.slice(0, 3), [...TOKENS, 9, 9], [1, 2, 3, 4], TOKENS, TOKENS]) {
			expect(await used.propose(tokens, states.slice(0, tokens.length - 1))).toHaveLength(2)
		}
		expect(await used.propose(TOKENS, states.slice(0, TOKENS.length - 1))).toStrictEqual(expected)
	})

	it('forwards only the rows its cache lacks, then one row per further proposal', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const recording = createRecordingExecutor(new SerialExecutor())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: recording.executor,
			count: 3,
		})
		onTestFinished(() => drafter.destroy())
		const states = buildDrafterStates(TOKENS.length, TINY_HYBRID_ARCHITECTURE.dimension, 4)
		await drafter.propose(TOKENS, states.slice(0, -1))
		const before = recording.multiplies.count
		const gated = recording.gates.count
		await drafter.propose([...TOKENS, 9], states)
		expect(recording.multiplies.calls.slice(0, 1).map(([command]) => command.count)).toStrictEqual([
			TOKENS.length,
		])
		expect(
			recording.multiplies.calls.slice(before).filter(([command]) => command.count !== 1),
		).toStrictEqual([])
		expect(recording.gates.calls.slice(gated).map(([command]) => command.count)).toStrictEqual([
			1, 1, 1,
		])
	})

	it('trusts a state array it was fed and forwards only the new row after that array changed in place, and forwards from the row whose new array holds other bytes', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const recording = createRecordingExecutor(new SerialExecutor())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: recording.executor,
			count: 1,
		})
		onTestFinished(() => drafter.destroy())
		const states = buildDrafterStates(TOKENS.length, TINY_HYBRID_ARCHITECTURE.dimension, 4)
		const longer = [...TOKENS, 9]
		await drafter.propose(TOKENS, states.slice(0, -1))
		// Row 3 pairs its token with the third state, which changes in place.
		requireValue(states[2], 'the third state').fill(0.25)
		const trusted = recording.multiplies.count
		await drafter.propose(longer, states)
		// Row 5 pairs its token with the fifth state, which comes in a new array of other bytes.
		const fifth = requireValue(states[4], 'the fifth state')
		const changed = [...states.slice(0, 4), fifth.map((value) => value + 1), ...states.slice(5)]
		const read = recording.multiplies.count
		await drafter.propose(longer, changed)
		// The first multiply of a forward is the joining matrix over every row it runs.
		expect(
			[trusted, read].map((index) => recording.multiplies.calls[index]?.[0].count),
		).toStrictEqual([1, longer.length - 5])
	})

	it('refuses tokens and states it cannot read with ARGUMENT, naming each count', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => drafter.destroy())
		const { dimension } = TINY_HYBRID_ARCHITECTURE
		const wide = buildDrafterStates(TINY_HYBRID_LIMIT, dimension, 1)
		const full = Array.from({ length: TINY_HYBRID_LIMIT }, () => 1)
		for (const [tokens, states, context] of [
			[[], [], { tokens: 0 }],
			[[1, 2], [], { states: 0 }],
			[[1, 2], wide.slice(0, 2), { states: 2 }],
			[[1, 264], wide.slice(0, 1), { index: 1 }],
			[[1, 2], [new Float32Array(dimension - 1)], { narrow: 0 }],
			[full, wide.slice(0, TINY_HYBRID_LIMIT - 1), { tokens: TINY_HYBRID_LIMIT }],
		] as const) {
			await expect(drafter.propose(tokens, states)).rejects.toMatchObject({
				code: 'ARGUMENT',
				context,
			})
		}
		const longest = full.slice(1)
		expect(await drafter.propose(longest, wide.slice(0, longest.length - 1))).toHaveLength(2)
	})

	it('rejects an aborted proposal with ABORT and every call after destroy with DESTROYED, and holds its digests and count', async () => {
		const draft = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		expect(drafter).toBeInstanceOf(Drafter)
		expect([drafter.base, drafter.count]).toStrictEqual([backbone.digest, 2])
		expect(drafter.digest).toMatch(/^[0-9a-f]{64}$/u)
		expect(drafter.digest).not.toBe(backbone.digest)
		await expect(
			drafter.propose([1], [], AbortSignal.abort(new Error('stop'))),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(await drafter.propose([1], [])).toHaveLength(2)
		await drafter.destroy()
		await drafter.destroy()
		await expect(drafter.propose([1], [])).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('drafts coupled DraftProposals deterministically per seed with cache reuse and lifecycle refusals', async () => {
		const draftFile = requireValue(held.draft, 'the draft file')
		const backbone = await createBackbone(new MemorySource(requireValue(held.base, 'the base')), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const drafter = await createDrafter(new MemorySource(draftFile), {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		const { dimension } = TINY_HYBRID_ARCHITECTURE
		const states = buildDrafterStates(TOKENS.length - 1, dimension, 5)
		const draft = requireValue(drafter.draft?.bind(drafter), 'the drafter.draft method')
		const runOne = await draft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		const runTwo = await draft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		expect(runOne).toHaveLength(2)
		for (const proposal of runOne) {
			expect(proposal.distribution.ids.length).toBeGreaterThan(0)
			expect(proposal.distribution.ids).toContain(proposal.token)
			expect(proposal.distribution.probabilities.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 10)
		}
		expect(runOne.map((item) => item.token)).toStrictEqual(runTwo.map((item) => item.token))

		await expect(draft(TOKENS, states, { seed: 1, sample: () => 0 })).rejects.toMatchObject({
			code: 'UNSUPPORTED',
		})
		await expect(
			draft(
				[1],
				[],
				createSampler({ temperature: 0.8, seed: 7 }),
				AbortSignal.abort(new Error('stop')),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
		await drafter.destroy()
		await expect(
			draft([1], [], createSampler({ temperature: 0.8, seed: 7 })),
		).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('matches standalone Drafter at 0-ULP over inline combined MTP with zero-grow shared embedding, concurrent backbone calls, and lifecycle isolation', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const backbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		expect(backbone.architecture.layers).toBe(4)
		expect(backbone.architecture.predictors).toBe(1)

		const standalone = await createDrafter(new MemorySource(bundle.standalone), {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => standalone.destroy())

		const tracked = createTrackingSource(bundle.combined)
		const inline = await createDrafter(tracked.source, {
			backbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => inline.destroy())
		expect(tracked.reads.length).toBeLessThanOrEqual(20)

		const states = buildDrafterStates(TOKENS.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 17)
		expect(await inline.propose(TOKENS, states)).toStrictEqual(
			await standalone.propose(TOKENS, states),
		)

		const standaloneDraft = requireValue(standalone.draft?.bind(standalone), 'standalone draft')
		const inlineDraft = requireValue(inline.draft?.bind(inline), 'inline draft')
		const coupledStandalone = await standaloneDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.7, topK: 8, seed: 31 }),
		)
		const coupledInline = await inlineDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.7, topK: 8, seed: 31 }),
		)
		expect(coupledInline.map((item) => item.token)).toStrictEqual(
			coupledStandalone.map((item) => item.token),
		)

		const [plainTokens] = await collectDrafterGeneration(
			backbone.generate(DRAFTER_PROMPT, { limit: 6, sampler: createSampler({ temperature: 0 }) }),
		)
		const [inlineTokens, inlineMeta] = await collectDrafterGeneration(
			backbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
				drafter: inline,
			}),
		)
		expect(inlineTokens).toStrictEqual(plainTokens)
		expect(inlineMeta.drafter?.generated ?? 0).toBeGreaterThan(0)

		const [logits, concurrentProposals] = await Promise.all([
			backbone.predict(TOKENS),
			inline.propose(TOKENS, states),
		])
		expect(logits).toHaveLength(TINY_HYBRID_ARCHITECTURE.vocabulary)
		expect(concurrentProposals).toStrictEqual(await standalone.propose(TOKENS, states))

		const mockBackbone = {
			architecture: backbone.architecture,
			digest: backbone.digest,
			tokenizer: backbone.tokenizer,
			strict: backbone.strict,
			limit: backbone.limit,
			...(backbone.emitter === undefined ? {} : { emitter: backbone.emitter }),
			embed: backbone.embed.bind(backbone),
			predict: backbone.predict.bind(backbone),
			generate: backbone.generate.bind(backbone),
			destroy: backbone.destroy.bind(backbone),
		}
		const fallbackDrafter = await createDrafter(new MemorySource(bundle.combined), {
			backbone: mockBackbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => fallbackDrafter.destroy())
		expect(await fallbackDrafter.propose(TOKENS, states)).toStrictEqual(
			await standalone.propose(TOKENS, states),
		)

		const ephemeralBackbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		const boundDrafter = await createDrafter(new MemorySource(bundle.combined), {
			backbone: ephemeralBackbone,
			executor: new SerialExecutor(),
			count: 2,
		})
		onTestFinished(() => boundDrafter.destroy())
		await ephemeralBackbone.destroy()
		await expect(boundDrafter.propose(TOKENS, states)).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('refuses invalid shared embedding handles at Drafter construction with ARGUMENT', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const header = readGGUFHeader(bundle.combined)
		const architecture = readDrafterArchitecture(header.metadata)
		const weights = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors, {
			layers: TINY_HYBRID_ARCHITECTURE.layers,
			shared: true,
		})
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const context = { memory, strict: true, architecture, limit: TINY_HYBRID_LIMIT }
		const executor = new SerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const sharedMemory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const sharedContext = {
			memory: sharedMemory,
			strict: true,
			architecture,
			limit: TINY_HYBRID_LIMIT,
		}
		const digest = '0'.repeat(64)

		expect(
			() =>
				new Drafter({
					context,
					weights,
					executor,
					digest,
					base: digest,
					count: 1,
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		expect(
			() =>
				new Drafter({
					context,
					weights,
					executor,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: { offset: 0, format: 'F32', rows: architecture.vocabulary },
						check: () => undefined,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		expect(
			() =>
				new Drafter({
					context,
					weights,
					executor,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: { offset: 0, format: 'F32', rows: architecture.vocabulary - 1 },
						context: sharedContext,
						check: () => undefined,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		expect(
			() =>
				new Drafter({
					context,
					weights,
					executor,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: {
							offset: sharedMemory.buffer.byteLength - 4,
							format: 'F32',
							rows: architecture.vocabulary,
						},
						context: sharedContext,
						check: () => undefined,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		expect(
			() =>
				new Drafter({
					context,
					weights,
					executor,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: { offset: -4, format: 'F32', rows: architecture.vocabulary },
						context: sharedContext,
						check: () => undefined,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it(
		'chunks missing prefixes longer than FORWARD_CHUNK cleanly across propose and draft with exact parity',
		{ timeout: 60_000 },
		async () => {
			const draft = requireValue(held.draft, 'the draft file')
			const baseBytes = requireValue(held.base, 'the base')
			const limit = FORWARD_CHUNK + 64
			const promptLength = FORWARD_CHUNK + 24
			const backbone = await createBackbone(new MemorySource(baseBytes), {
				executor: new SerialExecutor(),
				strict: true,
				limit,
			})
			onTestFinished(() => backbone.destroy())

			const tokens = Array.from(
				{ length: promptLength },
				(_, i) => (i * 17 + 5) % TINY_HYBRID_ARCHITECTURE.vocabulary,
			)
			const states = buildDrafterStates(tokens.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 23)

			const oneShot = await createDrafter(new MemorySource(draft), {
				backbone,
				executor: new SerialExecutor(),
				count: 2,
			})
			onTestFinished(() => oneShot.destroy())
			const twoStage = await createDrafter(new MemorySource(draft), {
				backbone,
				executor: new SerialExecutor(),
				count: 2,
			})
			onTestFinished(() => twoStage.destroy())

			await twoStage.propose(tokens.slice(0, 200), states.slice(0, 199))
			const expected = await twoStage.propose(tokens, states)
			const actual = await oneShot.propose(tokens, states)
			expect(actual).toStrictEqual(expected)
			expect(actual).toHaveLength(2)

			const oneShotCoupled = requireValue(oneShot.draft?.bind(oneShot), 'oneShot draft')
			const twoStageCoupled = requireValue(twoStage.draft?.bind(twoStage), 'twoStage draft')
			const coupledActual = await oneShotCoupled(tokens, states, createSampler({ temperature: 0 }))
			await twoStage.propose(tokens.slice(0, 200), states.slice(0, 199))
			const coupledExpected = await twoStageCoupled(
				tokens,
				states,
				createSampler({ temperature: 0 }),
			)
			expect(coupledActual.map((item) => item.token)).toStrictEqual(
				coupledExpected.map((item) => item.token),
			)
		},
	)
})
