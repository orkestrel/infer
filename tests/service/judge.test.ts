import { readFile } from 'node:fs/promises'
import { measureAnswer } from '@orkestrel/agent'
import { requireValue } from '@orkestrel/test'
import {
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
import { buildProbeHeadFixtures, cutState, decodeProbeHeads, PROBE_QUESTIONS } from '../setup.js'
import {
	PROBE_HEADS_DIGEST,
	PROBE_HEADS_PATH,
	readLabelledRows,
	readModelFiles,
	readProbeReference,
} from '../setupServer.js'

describe('the learn judge on SmolLM2-135M with the P2 heads over 15 Node workers', async () => {
	const files = await readModelFiles()
	const backbone = await createBackbone(
		new MemorySource(importBase(files.weights, files.tokenizer, files.config)),
		createThreadExecutor(createNodeThreadHost({ size: 15 })),
	)
	const fixtures = await buildProbeHeadFixtures(
		decodeProbeHeads(await readFile(PROBE_HEADS_PATH)),
		backbone.digest,
		18,
		PROBE_HEADS_DIGEST,
	)
	const judge = createLearnJudge({
		backbone,
		heads: await Promise.all(
			fixtures.map(async (fixture) =>
				createHead(new MemorySource(buildHeadGGUF(fixture.record, fixture.weights)), backbone),
			),
		),
	})
	const rows = await readLabelledRows()
	const signal = new AbortController().signal

	afterAll(() => backbone.destroy())

	// P2 read the Node one-thread fast arm at 82.6 ms per call at 16 tokens and depth 18, and its
	// reference rows average 16.3 tokens, so 500 calls cost about 41 s even on one thread; 15 workers
	// run well under that. The 90 s budget is about twice the one-thread cost, for a contended host.
	it("matches the P2 fast arm's decisions on its 500 reference rows", async () => {
		const reference = await readProbeReference()
		const byId = new Map(rows.map((row) => [row.id, row]))
		const decisions: Array<{
			readonly label: string
			readonly category: string
			readonly raised: boolean
		}> = []
		for (const id of reference.ids) {
			const row = requireValue(byId.get(id), `the E1 row ${id}`)
			const result = await judge.ask({ state: row.state, questions: PROBE_QUESTIONS }, signal)
			const correction = requireValue(result.answers['correction'], 'a correction answer')
			decisions.push({
				label: row.label,
				category: measureAnswer(requireValue(result.answers['category'], 'a category answer'))
					.winner,
				raised: correction.form === 'noul' && correction.noul >= 0.5,
			})
		}
		const scored = {
			multinomial: decisions.filter((decision) => decision.category === decision.label).length,
			binary: decisions.filter((decision) => decision.raised === (decision.label === 'correction'))
				.length,
			caught: decisions.filter((decision) => decision.raised && decision.label === 'correction')
				.length,
			raised: decisions.filter((decision) => decision.raised).length,
		}
		console.info(
			`P2 reference rows: ${decisions.length}; learn judge ${JSON.stringify(scored)}; P2 fast arm ${JSON.stringify({ multinomial: reference.multinomial, binary: reference.binary, caught: reference.caught, raised: reference.raised })}`,
		)
		expect(decisions).toHaveLength(500)
		expect(scored).toStrictEqual({
			multinomial: reference.multinomial,
			binary: reference.binary,
			caught: reference.caught,
			raised: reference.raised,
		})
	}, 90_000)

	it('answers one call at the 75-token state at depth 18 within the 450 ms bar', async () => {
		const state = requireValue(
			cutState(backbone.tokenizer, rows.map((row) => row.state).join('\n'), 75),
			'a state of 75 tokens',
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
})
