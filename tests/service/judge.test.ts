import { requireValue } from '@orkestrel/test'
import {
	BACKBONE_LIMIT,
	buildHeadGGUF,
	createBackbone,
	createHead,
	createLearnJudge,
	createThreadExecutor,
	importBase,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { afterAll, describe, expect, it } from 'vitest'
import {
	buildProbeHeadFixtures,
	buildSeededProbeHeads,
	cutState,
	PROBE_CATEGORIES,
	PROBE_QUESTIONS,
} from '../setup.js'
import { readModelFiles } from '../setupServer.js'

// The heads have the P2 heads' shape, a 7-way head and a binary head over 576 features at depth 18,
// with seeded synthetic weights, so a call does the work a call with the P2 heads does and the
// project needs the pinned model alone. The weights' values change no forward or readout cost. The
// proof that the judge matches P2's decisions on its 500 reference rows runs on demand from the
// `tmp/probes/learn-parity/` probe, because it reads machine-local probe outputs and E1 rows.
describe('the learn judge on SmolLM2-135M with seeded P2-shaped heads over 15 Node workers', async () => {
	const files = await readModelFiles()
	const backbone = await createBackbone(
		new MemorySource(importBase(files.weights, files.tokenizer, files.config)),
		{ executor: createThreadExecutor(createNodeThreadHost({ size: 15 })) },
	)
	const fixtures = await buildProbeHeadFixtures(
		buildSeededProbeHeads(backbone.architecture.dimension, PROBE_CATEGORIES.length),
		backbone.digest,
		18,
		'd'.repeat(64),
	)
	const judge = createLearnJudge({
		backbone,
		heads: await Promise.all(
			fixtures.map(async (fixture) =>
				createHead(new MemorySource(buildHeadGGUF(fixture.record, fixture.weights)), { backbone }),
			),
		),
	})
	const signal = new AbortController().signal

	afterAll(() => backbone.destroy())

	it('answers one call at the 75-token state at depth 18 within the 450 ms bar', async () => {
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
