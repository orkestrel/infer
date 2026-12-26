import type { DraftVerdict, SamplerOptions } from '@src/core'
import {
	Backbone,
	compileSchemaGrammar,
	computeBindingKey,
	createPeer,
	createPeerHandler,
	createSampler,
	createSchemaMask,
	createSpeculator,
	isInferError,
	KernelForward,
	Sampler,
	Speculator,
} from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildSequenceImage,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	collectDrafterGeneration,
	collectGeneration,
	createBackboneOptions,
	createRecordingForward,
	createRoundOptions,
	pickKernelForwardOptions,
	TINY_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const CHAT = buildTinyChatBase()
const PROMPT = [72, 101, 108, 108, 111]

describe('Speculator', () => {
	it('generates the exact greedy tokens its target generates, over a base of attention blocks', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 3 })
		onTestFinished(() => speculator.destroy())
		const [tokens, reason] = await collectGeneration(speculator.generate(PROMPT, { limit: 6 }))
		const [expected, expectedReason] = await collectGeneration(
			direct.generate(PROMPT, { limit: 6 }),
		)
		expect(speculator).toBeInstanceOf(Speculator)
		expect(tokens).toHaveLength(6)
		expect([tokens, reason]).toStrictEqual([expected, expectedReason])
	})

	it('generates the exact greedy tokens its target generates, over a base with delta blocks', async () => {
		const drafter = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		const verifier = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		const direct = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 4 })
		onTestFinished(() => speculator.destroy())
		const [tokens, reason] = await collectGeneration(speculator.generate(PROMPT, { limit: 8 }))
		const [expected, expectedReason] = await collectGeneration(
			direct.generate(PROMPT, { limit: 8 }),
		)
		expect(tokens).toHaveLength(8)
		expect([tokens, reason]).toStrictEqual([expected, expectedReason])
	})

	it('generates the same tokens over a loopback peer as over the local verifier', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const remote = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => remote.destroy())
		onTestFinished(() => direct.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: remote }),
			binding: await computeBindingKey(remote),
		})
		onTestFinished(() => peer.destroy())
		const speculator = createSpeculator({ drafter, verifier: peer, count: 3 })
		onTestFinished(() => speculator.destroy())
		const [tokens] = await collectGeneration(speculator.generate(PROMPT, { limit: 6 }))
		const [expected] = await collectGeneration(direct.generate(PROMPT, { limit: 6 }))
		expect(tokens).toStrictEqual(expected)
	})

	it('generates reproducible tokens at positive temperature under a fixed seed', async () => {
		const runs: Array<readonly number[]> = []
		for (let run = 0; run < 2; run += 1) {
			const drafter = new Backbone(await createBackboneOptions(BASE, 16))
			const verifier = new Backbone(await createBackboneOptions(BASE, 16))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const speculator = createSpeculator({ drafter, verifier, count: 3 })
			onTestFinished(() => speculator.destroy())
			const [tokens] = await collectGeneration(
				speculator.generate(PROMPT, {
					limit: 8,
					sampler: createSampler({ temperature: 0.9, topK: 4, seed: 11 }),
				}),
			)
			runs.push(tokens)
		}
		expect(runs[0]).toHaveLength(8)
		expect(runs[0]).toStrictEqual(runs[1])
		expect(
			(runs[0] ?? []).every((token) => token >= 0 && token < TINY_ARCHITECTURE.vocabulary),
		).toBe(true)
	})

	it(
		'draws its first token from the target marginal at positive temperature',
		{ timeout: 20_000 },
		async () => {
			const drafter = new Backbone(await createBackboneOptions(BASE, 16))
			const verifier = new Backbone(await createBackboneOptions(BASE, 16))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const speculator = createSpeculator({ drafter, verifier, count: 2 })
			onTestFinished(() => speculator.destroy())
			const trials = 300
			const counts = new Map<number, number>()
			for (let seed = 1; seed <= trials; seed += 1) {
				const [tokens] = await collectGeneration(
					speculator.generate(PROMPT, {
						limit: 1,
						sampler: createSampler({ temperature: 1, topK: 4, seed }),
					}),
				)
				const token = requireValue(tokens[0], 'the generated token')
				counts.set(token, (counts.get(token) ?? 0) + 1)
			}
			const target = new Sampler({ temperature: 1, topK: 4 }).distribute(
				await verifier.predict(PROMPT),
				PROMPT,
			)
			expect(Array.from(counts.keys()).every((id) => target.ids.includes(id))).toBe(true)
			for (const [index, id] of target.ids.entries()) {
				const observed = (counts.get(id) ?? 0) / trials
				expect(Math.abs(observed - (target.probabilities[index] ?? 0))).toBeLessThan(0.1)
			}
		},
	)

	it.each<{ readonly name: string; readonly options: SamplerOptions }>([
		{
			name: 'a greedy presence, frequency, and repeat chain',
			options: { seed: 2, temperature: 0, presence: 1.5, frequency: 0.5, repeat: 1.3 },
		},
		{
			name: 'a greedy bias with a presence penalty',
			options: { seed: 2, temperature: 0, presence: 2, bias: { 7: 3, 9: -1 } },
		},
		{
			name: 'a sampled top-p cut',
			options: { seed: 3, temperature: 0.8, topP: 1e-6 },
		},
		{
			name: 'a sampled min-p floor with penalties',
			options: {
				seed: 5,
				temperature: 5,
				minP: 0.5,
				presence: 35,
				repeat: 1.2,
				bias: { 7: 30, 8: 25, 9: 20, 10: 15, 11: 10, 12: 5 },
			},
		},
		{
			name: 'a sampled top-k above the selection limit',
			options: { seed: 8, temperature: 0.7, topK: 100, topP: 1e-6, frequency: 0.75 },
		},
	])('matches the tokens Backbone.generate draws under $name', async ({ options }) => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 3 })
		onTestFinished(() => speculator.destroy())
		const [tokens, reason] = await collectGeneration(
			speculator.generate(PROMPT, { limit: 6, sampler: new Sampler(options) }),
		)
		const [expected, expectedReason] = await collectGeneration(
			direct.generate(PROMPT, { limit: 6, sampler: new Sampler(options) }),
		)
		expect([tokens, reason]).toStrictEqual([expected, expectedReason])
	})

	it('changes its greedy tokens under a bias, as Backbone.generate does, instead of dropping it', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 3 })
		onTestFinished(() => speculator.destroy())
		const options = { seed: 1, temperature: 0, bias: { 7: 1000 } }
		const [plain] = await collectGeneration(direct.generate(PROMPT, { limit: 4 }))
		const [expected] = await collectGeneration(
			direct.generate(PROMPT, { limit: 4, sampler: new Sampler(options) }),
		)
		const [biased] = await collectGeneration(
			speculator.generate(PROMPT, { limit: 4, sampler: new Sampler(options) }),
		)
		expect(biased).toStrictEqual(expected)
		expect(biased).toStrictEqual([7, 7, 7, 7])
		expect(plain).not.toStrictEqual(biased)
	})

	it('refuses a masked generation, and a sampler that exposes no options, with UNSUPPORTED', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 2 })
		onTestFinished(() => speculator.destroy())
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer: drafter.tokenizer,
			vocabulary: TINY_ARCHITECTURE.vocabulary,
		})
		const masked = await collectGeneration(
			speculator.generate(PROMPT, { limit: 2, sampler: new Sampler({ seed: 1 }), mask }),
		).catch((caught: unknown) => caught)
		const opaque = await collectGeneration(
			speculator.generate(PROMPT, { limit: 2, sampler: { seed: 1, sample: () => 0 } }),
		).catch((caught: unknown) => caught)
		expect(isInferError(masked)).toBe(true)
		expect(masked).toMatchObject({ code: 'UNSUPPORTED', message: expect.stringContaining('mask') })
		expect(isInferError(opaque)).toBe(true)
		expect(opaque).toMatchObject({
			code: 'UNSUPPORTED',
			message: expect.stringContaining('options'),
		})
	})

	it('rejects with SOURCE where a verdict answers another past or keeps more proposals than the round holds', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const shifted = createSpeculator({
			drafter,
			count: 2,
			verifier: {
				couple: async (round) => ({
					past: round.past + 1,
					accepted: 0,
					token: 1,
					status: 'settled',
					elapsed: 0,
				}),
			},
		})
		const inflated = createSpeculator({
			drafter,
			count: 2,
			verifier: {
				couple: async (round) => ({
					past: round.past,
					accepted: round.proposals.length + 1,
					token: 1,
					status: 'settled',
					elapsed: 0,
				}),
			},
		})
		onTestFinished(() => shifted.destroy())
		onTestFinished(() => inflated.destroy())
		const past = await collectGeneration(shifted.generate(PROMPT, { limit: 4 })).catch(
			(caught: unknown) => caught,
		)
		const accepted = await collectGeneration(inflated.generate(PROMPT, { limit: 4 })).catch(
			(caught: unknown) => caught,
		)
		expect(isInferError(past)).toBe(true)
		expect(past).toMatchObject({
			code: 'SOURCE',
			context: { past: PROMPT.length + 1, expected: PROMPT.length },
		})
		expect(isInferError(accepted)).toBe(true)
		expect(accepted).toMatchObject({ code: 'SOURCE', context: { expected: PROMPT.length } })
	})

	it('rejects with ARGUMENT for a settled token outside the vocabulary, before it emits the round or yields', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const rounds = createRecorder<readonly [verdict: DraftVerdict]>()
		const speculator = createSpeculator({
			drafter,
			count: 2,
			on: { round: rounds.handler },
			verifier: {
				couple: async (round) => ({
					past: round.past,
					accepted: 0,
					token: TINY_ARCHITECTURE.vocabulary,
					status: 'settled',
					elapsed: 0,
				}),
			},
		})
		onTestFinished(() => speculator.destroy())
		const refusal = await speculator
			.generate(PROMPT, { limit: 4 })
			.next()
			.catch((caught: unknown) => caught)
		expect(isInferError(refusal)).toBe(true)
		expect(refusal).toMatchObject({
			code: 'ARGUMENT',
			context: { token: TINY_ARCHITECTURE.vocabulary },
		})
		expect(rounds.calls).toHaveLength(0)
	})

	it('emits each settled round on its emitter before the generator yields that round', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const rounds = createRecorder<readonly [verdict: DraftVerdict]>()
		const speculator = createSpeculator({
			drafter,
			verifier,
			count: 3,
			on: { round: rounds.handler },
		})
		onTestFinished(() => speculator.destroy())
		const generation = speculator.generate(PROMPT, { limit: 5 })
		const first = await generation.next()
		const [verdict] = requireValue(rounds.calls[0], 'the first round event')
		expect(first.done).toBe(false)
		expect(rounds.calls).toHaveLength(1)
		expect(verdict.status).toBe('settled')
		expect(verdict.past).toBe(PROMPT.length)
		await collectGeneration(generation)
		expect(rounds.calls.length).toBeGreaterThanOrEqual(1)
	})

	it('reports the proposed and kept counts of its rounds', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 3 })
		onTestFinished(() => speculator.destroy())
		const [tokens, result] = await collectDrafterGeneration(
			speculator.generate(PROMPT, { limit: 6 }),
		)
		const drafted = requireValue(result.drafter, 'the drafter result')
		expect(tokens).toHaveLength(6)
		expect(drafted.generated).toBeGreaterThan(0)
		expect(drafted.accepted).toBeLessThanOrEqual(drafted.generated)
	})

	it('refuses a prompt that holds an image embedding, and a context shift, with UNSUPPORTED', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier })
		onTestFinished(() => speculator.destroy())
		const image = await buildSequenceImage(2, 2, TINY_ARCHITECTURE.dimension, 5)
		await expect(
			collectGeneration(speculator.generate([72, image, 101], { limit: 2 })),
		).rejects.toMatchObject({ code: 'UNSUPPORTED' })
		await expect(
			collectGeneration(speculator.generate(PROMPT, { limit: 2, shift: { keep: 1 } })),
		).rejects.toMatchObject({ code: 'UNSUPPORTED' })
	})

	it('refuses a prompt the backbone refuses with ARGUMENT', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier })
		onTestFinished(() => speculator.destroy())
		await expect(collectGeneration(speculator.generate([], { limit: 2 }))).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			collectGeneration(speculator.generate(PROMPT, { limit: 0 })),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('accepts a prefix list and reads none of it, so its verifier runs the commands and it yields the tokens of a generation without the list', async () => {
		const runs = await Promise.all(
			[{ limit: 8 }, { limit: 8, prefix: [2, 4] }].map(async (generation) => {
				const drafter = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
				const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
				const recording = createRecordingForward(
					new KernelForward(pickKernelForwardOptions(options)),
				)
				const verifier = new Backbone({ ...options, forward: recording.forward, prefixes: 2 })
				onTestFinished(() => drafter.destroy())
				onTestFinished(() => verifier.destroy())
				const speculator = createSpeculator({ drafter, verifier, count: 4 })
				onTestFinished(() => speculator.destroy())
				const [tokens] = await collectGeneration(speculator.generate(PROMPT, generation))
				return { tokens, commands: recording.commands.calls }
			}),
		)
		const [plain, listed] = runs
		expect(listed?.tokens).toHaveLength(8)
		expect(listed).toStrictEqual(plain)
	})

	it.each([[-1], [1.5], [Number.NaN], [[4, -1]], [[1.5]], [[Number.NaN]]])(
		'refuses a generation prefix of %j with ARGUMENT and the value as its context',
		async (value) => {
			const drafter = new Backbone(await createBackboneOptions(BASE, 16))
			const verifier = new Backbone(await createBackboneOptions(BASE, 16))
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => verifier.destroy())
			const speculator = createSpeculator({ drafter, verifier })
			onTestFinished(() => speculator.destroy())
			const refusal = await speculator
				.generate(PROMPT, { limit: 2, prefix: value })
				.next()
				.catch((caught: unknown) => caught)
			expect(refusal).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('prefix'),
				context: { prefix: value },
			})
		},
	)

	it('stops at the limit, and at the context, as its target does', async () => {
		const prompt = Array.from({ length: 12 }, (_, index) => (index * 7 + 3) % 200)
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 3 })
		onTestFinished(() => speculator.destroy())
		const limited = await collectGeneration(speculator.generate(prompt, { limit: 2 }))
		const filled = await collectGeneration(speculator.generate(prompt))
		const expected = await collectGeneration(direct.generate(prompt))
		expect(limited[0]).toHaveLength(2)
		expect(limited[1]).toBe('limit')
		expect(filled[1]).toBe('context')
		expect(filled).toStrictEqual(expected)
	})

	it('stops at an end token the verifier draws, without yielding it', async () => {
		const drafter = new Backbone(await createBackboneOptions(CHAT, 16))
		onTestFinished(() => drafter.destroy())
		const end = requireValue(drafter.tokenizer.ends[0], 'an end token of the chat base')
		const speculator = createSpeculator({
			drafter,
			verifier: {
				couple: async (round) => ({
					past: round.past,
					accepted: 0,
					token: end,
					status: 'settled',
					elapsed: 0,
				}),
			},
		})
		onTestFinished(() => speculator.destroy())
		const [tokens, reason] = await collectGeneration(speculator.generate(PROMPT, { limit: 4 }))
		expect(tokens).toStrictEqual([])
		expect(reason).toBe('end')
	})

	it('rejects with SOURCE where the verifier answers a missing verdict', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const speculator = createSpeculator({
			drafter,
			verifier: {
				couple: async (round) => ({
					past: round.past,
					accepted: 0,
					token: 0,
					status: 'missing',
					elapsed: 0,
				}),
			},
		})
		onTestFinished(() => speculator.destroy())
		await expect(
			collectGeneration(speculator.generate(PROMPT, { limit: 2 })),
		).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('rejects the pending next with ABORT once its signal aborts', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 2 })
		onTestFinished(() => speculator.destroy())
		const controller = new AbortController()
		const generation = speculator.generate(PROMPT, { limit: 8 }, controller.signal)
		await generation.next()
		controller.abort()
		await expect(generation.next()).rejects.toMatchObject({ code: 'ABORT' })
		await expect(
			collectGeneration(speculator.generate(PROMPT, { limit: 2 }, AbortSignal.abort())),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('rejects with DESTROYED once destroyed, mid-generation or before it', async () => {
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => verifier.destroy())
		const speculator = createSpeculator({ drafter, verifier, count: 2 })
		const generation = speculator.generate(PROMPT, { limit: 8 })
		await generation.next()
		await speculator.destroy()
		await expect(generation.next()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(
			collectGeneration(speculator.generate(PROMPT, { limit: 2 })),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(speculator.destroy()).resolves.toBeUndefined()
	})
})
