import type { JudgeInterface } from '@orkestrel/agent'
import type { BackboneInterface } from '@src/core'
import type { ModelFiles } from '../../setupServer.js'
import { requireValue } from '@orkestrel/test'
import { join } from 'node:path'
import {
	BACKBONE_LIMIT,
	buildHeadGGUF,
	createBackbone,
	createHead,
	createInferJudge,
	createThreadExecutor,
	importBase,
	MemorySource,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	buildProbeHeadFixtures,
	buildSeededProbeHeads,
	cutState,
	PROBE_CATEGORIES,
	PROBE_QUESTIONS,
} from '../../setup.js'
import { QWEN35_DIGEST, QWEN35_ROOT, readModelFiles } from '../../setupServer.js'

// The heads have the P2 heads' shape, a 7-way head and a binary head over 576 features at depth 18,
// with seeded synthetic weights, so a call does the work a call with the P2 heads does and the
// project needs the pinned model alone. The weights' values change no forward or readout cost.
describe('the learn judge on SmolLM2-135M with seeded P2-shaped heads over 15 Node workers', () => {
	const held: { files?: ModelFiles; backbone?: BackboneInterface; judge?: JudgeInterface } = {}
	const signal = new AbortController().signal

	beforeAll(async () => {
		const files = await readModelFiles()
		held.files = files
		const backbone = await createBackbone(
			new MemorySource(importBase(files.weights, files.tokenizer, files.config)),
			{ executor: createThreadExecutor(createNodeThreadHost({ size: 15 })) },
		)
		held.backbone = backbone
		const fixtures = await buildProbeHeadFixtures(
			buildSeededProbeHeads(backbone.architecture.dimension, PROBE_CATEGORIES.length),
			backbone.digest,
			18,
			'd'.repeat(64),
		)
		held.judge = createInferJudge({
			backbone,
			heads: await Promise.all(
				fixtures.map(async (fixture) =>
					createHead(new MemorySource(buildHeadGGUF(fixture.record, fixture.weights)), {
						backbone,
					}),
				),
			),
		})
	})

	afterAll(() => held.backbone?.destroy())

	it('answers one call at the 75-token state at depth 18 within the 450 ms bar', async () => {
		const files = requireValue(held.files, 'the model files')
		const backbone = requireValue(held.backbone, 'the backbone')
		const judge = requireValue(held.judge, 'the judge')
		const state = requireValue(
			cutState(backbone.tokenizer, files.readme, 75),
			'a state of 75 tokens from the model card',
		)
		expect(backbone.tokenizer.encode(state)).toHaveLength(75)
		const request = { state, questions: PROBE_QUESTIONS }
		await judge.ask(request, signal)
		await judge.ask(request, signal)
		const elapsed: number[] = []
		for (const _ of Array.from({ length: 21 })) {
			const begun = performance.now()
			await judge.ask(request, signal)
			elapsed.push(performance.now() - begun)
		}
		const sorted = elapsed.toSorted((one, two) => one - two)
		const median = requireValue(sorted[10], 'a median reading')
		console.info(
			`judge call at 75 tokens, depth 18, 15 Node workers: median ${median.toFixed(1)} ms, fastest ${sorted[0]?.toFixed(1)} ms, slowest ${sorted.at(-1)?.toFixed(1)} ms of 21; bar 450 ms`,
		)
		expect(median).toBeLessThanOrEqual(450)
	})

	it('answers calls at the admitted limit of BACKBONE_LIMIT tokens at depth 18 with a p50 within the 450 ms bar', async () => {
		const files = requireValue(held.files, 'the model files')
		const backbone = requireValue(held.backbone, 'the backbone')
		const judge = requireValue(held.judge, 'the judge')
		expect(backbone.limit).toBe(BACKBONE_LIMIT)
		const state = requireValue(
			cutState(backbone.tokenizer, files.readme, BACKBONE_LIMIT),
			`a state of ${BACKBONE_LIMIT} tokens from the model card`,
		)
		expect(backbone.tokenizer.encode(state)).toHaveLength(BACKBONE_LIMIT)
		const request = { state, questions: PROBE_QUESTIONS }
		await judge.ask(request, signal)
		await judge.ask(request, signal)
		const elapsed: number[] = []
		for (const _ of Array.from({ length: 101 })) {
			const begun = performance.now()
			await judge.ask(request, signal)
			elapsed.push(performance.now() - begun)
		}
		// Each percentile is the nearest-rank reading of the 101: the 51st, the 91st, and the 100th.
		const sorted = elapsed.toSorted((one, two) => one - two)
		const p50 = requireValue(sorted[50], 'a p50 reading')
		const p90 = requireValue(sorted[90], 'a p90 reading')
		const p99 = requireValue(sorted[99], 'a p99 reading')
		console.info(
			`judge call at the admitted limit of ${BACKBONE_LIMIT} tokens, depth 18, 15 Node workers: p50 ${p50.toFixed(1)} ms, p90 ${p90.toFixed(1)} ms, p99 ${p99.toFixed(1)} ms, fastest ${sorted[0]?.toFixed(1)} ms, slowest ${sorted.at(-1)?.toFixed(1)} ms of 101; bar p50 450 ms`,
		)
		expect(p50).toBeLessThanOrEqual(450)
	})
})

// The same reading on the Qwen3.5 file, whose hybrid base embeds every call cold. The seeded head has
// the shape of a head trained on this base, a 2-way head over its dimension, so a call does the work a
// call with a trained head does and the project needs the pinned file and the SmolLM2 model card
// alone. The depth of 12 ends on an attention block. Both depths are observations with no bar: the
// 450 ms bar on this file comes with item 5's speed bar, at the same limit, by the user's ruling of
// 2026-11-26.
describe('the learn judge on Qwen3.5-0.8B q8_0 with a seeded binary head over 15 Node workers', () => {
	const held: { readme?: string; backbone?: BackboneInterface; loaded?: number } = {}
	const signal = new AbortController().signal

	beforeAll(async () => {
		held.readme = (await readModelFiles()).readme
		const begun = performance.now()
		held.backbone = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
		})
		held.loaded = performance.now() - begun
	})

	afterAll(() => held.backbone?.destroy())

	it(
		'answers calls at the admitted limit of BACKBONE_LIMIT tokens at depth 12 and through the whole stack, and reports the percentiles at each depth',
		{ timeout: 240_000 },
		async () => {
			const readme = requireValue(held.readme, 'the SmolLM2 model card')
			const backbone = requireValue(held.backbone, 'the backbone')
			const loaded = requireValue(held.loaded, 'the load duration')
			expect([backbone.digest, backbone.strict, backbone.limit]).toStrictEqual([
				QWEN35_DIGEST,
				false,
				BACKBONE_LIMIT,
			])
			expect(backbone.architecture.layers).toBe(24)
			console.info(
				`loading Qwen3.5-0.8B q8_0 onto 15 Node workers through createFileSource: ${loaded.toFixed(1)} ms`,
			)
			const state = requireValue(
				cutState(backbone.tokenizer, readme, BACKBONE_LIMIT),
				`a state of ${BACKBONE_LIMIT} tokens from the SmolLM2 model card`,
			)
			expect(backbone.tokenizer.encode(state)).toHaveLength(BACKBONE_LIMIT)
			const request = { state, questions: { correction: PROBE_QUESTIONS.correction } }
			for (const depth of [12, backbone.architecture.layers]) {
				const [, correction] = await buildProbeHeadFixtures(
					buildSeededProbeHeads(backbone.architecture.dimension, PROBE_CATEGORIES.length),
					backbone.digest,
					depth,
					'd'.repeat(64),
				)
				const judge = createInferJudge({
					backbone,
					heads: [
						await createHead(
							new MemorySource(buildHeadGGUF(correction.record, correction.weights)),
							{
								backbone,
							},
						),
					],
				})
				// A refused question skips the forward, so each warm call must answer it.
				for (const _ of Array.from({ length: 2 })) {
					const warm = await judge.ask(request, signal)
					expect(Object.keys(warm.answers)).toStrictEqual(['correction'])
				}
				const elapsed: number[] = []
				for (const _ of Array.from({ length: 101 })) {
					const started = performance.now()
					const reply = await judge.ask(request, signal)
					elapsed.push(performance.now() - started)
					expect(Object.keys(reply.answers)).toStrictEqual(['correction'])
				}
				// Each percentile is the nearest-rank reading of the 101: the 51st, the 91st, and the 100th.
				const sorted = elapsed.toSorted((one, two) => one - two)
				const p50 = requireValue(sorted[50], 'a p50 reading')
				const p90 = requireValue(sorted[90], 'a p90 reading')
				const p99 = requireValue(sorted[99], 'a p99 reading')
				console.info(
					`judge call on Qwen3.5-0.8B at the admitted limit of ${BACKBONE_LIMIT} tokens, depth ${depth}, 15 Node workers: p50 ${p50.toFixed(1)} ms, p90 ${p90.toFixed(1)} ms, p99 ${p99.toFixed(1)} ms, fastest ${sorted[0]?.toFixed(1)} ms, slowest ${sorted.at(-1)?.toFixed(1)} ms of 101; an observation, its bar carried to item 5`,
				)
			}
		},
	)
})
