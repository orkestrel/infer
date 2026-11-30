import {
	STUDY_QWEN35_PRESENCE_REPLAY,
	STUDY_QWEN35_PRESENCE_ROWS,
	STUDY_QWEN35_PRESENCE_SEALS,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_ROWS,
	STUDY_QWEN35_SEALS,
	collectStudyQwen35PenaltyReadings,
	collectStudyQwen35PresenceMisses,
	countStudyQwen35PresenceMatches,
	findStudyQwen35Body,
	findStudyQwen35Row,
	findStudyQwen35Rule,
	loadStudyQwen35Backbone,
	parseStudyQwen35Greedy,
	parseStudyQwen35PenaltyRow,
	parseStudyQwen35Replay,
	parseStudyQwen35Rows,
	readStudyQwen35Fixture,
	readStudyQwen35Pairs,
	readStudyQwen35Presence,
	readStudyQwen35PresenceRows,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Vocabulary,
	runStudyQwen35PenaltyRow,
	runStudyQwen35PresenceRow,
} from '../../setupStudy.js'
import { QWEN35_DIGEST } from '../../setupServer.js'
import { PRESENCE_WINDOW } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

// Claim 7 of step 1's design, read on the sealed `presence` set: learn is forced, in the strict mode
// on Ollama's 0.8B file, on each main row's prompt and on Ollama 0.40.19's emitted tokens, and at each
// position a sampler picks from learn's next-token logits at the sealed presence penalty and at none.
// Learn's picks are the committed rows tests/services/ollama/fixtures/presenceRows.json, recorded
// on 2026-11-29 before any comparison with Ollama's tokens, and Ollama's output is the committed
// replay tests/services/ollama/fixtures/presence.json, one sealed result a scenario. A row is read
// up to its first entry whose bytes map to no single id, which cuts `presence-012` at position 65
// and no other main row. The rubric's `agree` and `plain` rules read the picks over the decisive
// positions of the main rows, pooled, and its control from Ollama, the `floor` and `unpenalized`
// rules, reads the replay alone. The reserve and open rows are not scored. One row is run again
// here from this source.
//
// The `penalty` set's cases keep its sealed reading, which cannot fail by construction, so it decides
// no part of claim 7. That set reads learn's greedy runs in the fast mode at a presence penalty of 1.5,
// the committed rows tests/services/ollama/fixtures/penaltyRows.json, against the committed replay
// tests/services/ollama/fixtures/penalty.json up to the first position its rubric reads as not
// decisive; one row is run again here from this source, and its reserve and open rows are not
// scored.

describe('Sampler', () => {
	// The `penalty` set: the sealed reading that cannot fail.
	it('reads the committed replay and learn’s rows under their pinned digests and the set’s seals (penalty set)', async () => {
		const recorded = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.penalty)
		const held = await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.penalty)
		const replay = requireValue(
			parseStudyQwen35Replay(recorded.text, parseStudyQwen35Greedy),
			'the replay',
		)
		const rows = requireValue(
			parseStudyQwen35Rows(held.text, parseStudyQwen35PenaltyRow),
			'the rows',
		)
		const set = await readStudyQwen35Set('penalty')
		const pairs = readStudyQwen35Pairs(set.declaration.rubric.criteria, ['main', 'control'])
		expect(recorded.digest).toBe(STUDY_QWEN35_REPLAYS.penalty.digest)
		expect(held.digest).toBe(STUDY_QWEN35_ROWS.penalty.digest)
		expect(set.digests).toEqual(STUDY_QWEN35_SEALS.penalty)
		expect(replay.rows.map((row) => row.id)).toEqual(
			set.declaration.definition.scenarios.toSorted(),
		)
		expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
		expect(rows.model).toBe(QWEN35_DIGEST)
		expect(rows.rows.map((row) => row.id)).toEqual(
			[...pairs.values()].map((strata) => strata.get('penalized')),
		)
		expect(
			rows.rows.map((row) => findStudyQwen35Row(replay.rows, row.id).prompt - row.prompt),
		).toEqual(rows.rows.map(() => 0))
	})

	it('draws Ollama’s token at every position before the first one that is not decisive (penalty set)', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.penalty)).text,
				parseStudyQwen35PenaltyRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.penalty)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const { criteria } = (await readStudyQwen35Set('penalty')).declaration.rubric
		const rule = findStudyQwen35Rule(criteria, 'decisive')
		const readings = collectStudyQwen35PenaltyReadings(
			rows.rows,
			replay.rows,
			readStudyQwen35Pairs(criteria, ['main', 'control']),
			await readStudyQwen35Vocabulary(),
			await readStudyQwen35Requests(),
			{ penalty: Number(rule.penalty), window: Number(rule.window), margin: Number(rule.margin) },
		)
		console.info(
			`Penalty ${JSON.stringify([rule.penalty, rule.window, rule.margin])}: ${readings.length} main rows, ${readings.reduce((sum, reading) => sum + reading.prefix, 0)} positions before the first not decisive; ${JSON.stringify(readings)}`,
		)
		expect([rule.penalty, rule.window, rule.margin]).toEqual([1.5, 64, 1])
		expect(readings).toHaveLength(8)
		expect(readings.map((reading) => reading.prompt)).toEqual(
			readings.map((reading) => reading.ollamaPrompt),
		)
		expect(readings.reduce((sum, reading) => sum + reading.prefix, 0)).toBeGreaterThan(0)
		expect(readings.map((reading) => [reading.id, reading.learned])).toEqual(
			readings.map((reading) => [reading.id, undefined]),
		)
	})

	// Recorded, not passed: brief 1 read this control as a failure of its sealed sentence, 0 of 8 main
	// pairs on either run, and Fable's ruling E (2026-11-29) took it as the reason that reading cannot
	// fail. The case pins that recorded reading, restated after the result.
	it('leaves the penalized recording inside the decisive prefix on no main pair without the penalty, on Ollama’s run and on learn’s (penalty set)', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.penalty)).text,
				parseStudyQwen35PenaltyRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.penalty)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const { criteria } = (await readStudyQwen35Set('penalty')).declaration.rubric
		const rule = findStudyQwen35Rule(criteria, 'decisive')
		const readings = collectStudyQwen35PenaltyReadings(
			rows.rows,
			replay.rows,
			readStudyQwen35Pairs(criteria, ['main', 'control']),
			await readStudyQwen35Vocabulary(),
			await readStudyQwen35Requests(),
			{ penalty: Number(rule.penalty), window: Number(rule.window), margin: Number(rule.margin) },
		)
		const recorded = readings.filter((reading) => reading.unpenalized !== undefined)
		const learned = readings.filter((reading) => reading.plain !== undefined)
		console.info(
			`No-penalty control: inside the decisive prefix, Ollama’s unpenalized recording leaves the penalized one on ${recorded.length} of ${readings.length} main pairs, and learn’s run without the penalty on ${learned.length}; first divergence over every position, and Ollama’s lead where learn’s penalized run leaves it, ${JSON.stringify(readings.map((reading) => [reading.id, reading.prefix, reading.whole, reading.lead]))}`,
		)
		expect(readings).toHaveLength(8)
		expect([recorded.length, learned.length]).toEqual([0, 0])
	})

	it(
		'runs the first main row again from this source to the committed rows (penalty set)',
		{ timeout: 280_000 },
		async () => {
			const rows = requireValue(
				parseStudyQwen35Rows(
					(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.penalty)).text,
					parseStudyQwen35PenaltyRow,
				),
				'the rows',
			)
			const held = requireValue(rows.rows[0], 'the first row')
			const body = findStudyQwen35Body(await readStudyQwen35Requests(), held.id)
			const backbone = await loadStudyQwen35Backbone()
			try {
				const live = await runStudyQwen35PenaltyRow(backbone, held.id, body)
				expect(backbone.strict).toBe(false)
				expect(live).toEqual(held)
			} finally {
				await backbone.destroy()
			}
		},
	)

	// The `presence` set: claim 7's forced reading.
	it('reads the presence replay and learn’s forced picks under their pinned digests and the set’s seals', async () => {
		const presence = await readStudyQwen35Presence()
		const held = await readStudyQwen35PresenceRows()
		const ids = presence.replay.rows.map((row) => row.id)
		expect(presence.digest).toBe(STUDY_QWEN35_PRESENCE_REPLAY.digest)
		expect(held.digest).toBe(STUDY_QWEN35_PRESENCE_ROWS.digest)
		expect(presence.set.digests).toEqual(STUDY_QWEN35_PRESENCE_SEALS)
		expect(ids).toEqual(presence.set.declaration.definition.scenarios.toSorted())
		expect(presence.replay.sources.map((source) => source.scenario)).toEqual(ids)
		expect(new Set(presence.replay.sources.map((source) => source.result)).size).toBe(ids.length)
		expect(presence.replay.rows.filter((row) => row.status !== 200)).toEqual([])
		expect(held.model).toBe(QWEN35_DIGEST)
		expect(presence.main).toHaveLength(24)
		expect(held.rows.map((row) => row.id)).toEqual(presence.main)
	})

	it('reads each presence row up to its cut, which shortens `presence-012` alone, at position 65', async () => {
		const { replay, readings } = await readStudyQwen35Presence()
		const held = await readStudyQwen35PresenceRows()
		expect(
			readings
				.filter(
					(reading) =>
						reading.tokens.length !== findStudyQwen35Row(replay.rows, reading.id).entries.length,
				)
				.map((reading) => [reading.id, reading.tokens.length]),
		).toEqual([['presence-012', 65]])
		expect(held.rows.map((row) => [row.id, row.penalized.length, row.plain.length])).toEqual(
			readings.map((reading) => [reading.id, reading.tokens.length, reading.tokens.length]),
		)
	})

	it('counts each presence prompt as Ollama’s prompt_eval_count', async () => {
		const { main, replay } = await readStudyQwen35Presence()
		const held = await readStudyQwen35PresenceRows()
		expect(main).toHaveLength(24)
		expect(held.rows.map((row) => [row.id, row.prompt])).toEqual(
			main.map((id) => [id, findStudyQwen35Row(replay.rows, id).prompt]),
		)
	})

	it('faces a presence control from Ollama whose unpenalized top token equals its emitted one at a share under the bar', async () => {
		const { set, main, readings } = await readStudyQwen35Presence()
		const { criteria } = set.declaration.rubric
		const floor = findStudyQwen35Rule(criteria, 'floor')
		const unpenalized = findStudyQwen35Rule(criteria, 'unpenalized')
		const decisive = readings.reduce((sum, reading) => sum + reading.decisive.length, 0)
		const unmoved = readings.reduce((sum, reading) => sum + reading.unmoved.length, 0)
		console.info(
			`Presence control from Ollama: over ${readings.length} main rows, ${decisive} decisive positions, and its unpenalized top token equals the emitted one at ${unmoved}`,
		)
		expect(readings.map((reading) => reading.id)).toEqual(main)
		expect([floor.floor, floor.bar, unpenalized.bar]).toEqual([384, 0.995, 0.995])
		expect([decisive, unmoved]).toEqual([1470, 1445])
		expect(decisive).toBeGreaterThanOrEqual(Number(floor.floor))
		expect(unmoved / decisive).toBeLessThan(Number(unpenalized.bar))
	})

	it('picks Ollama’s token at a share of at least the bar on the decisive presence positions at the sealed penalty', async () => {
		const { set, rule, readings } = await readStudyQwen35Presence()
		const held = await readStudyQwen35PresenceRows()
		const agree = findStudyQwen35Rule(set.declaration.rubric.criteria, 'agree')
		const matches = countStudyQwen35PresenceMatches(readings, held.rows)
		console.info(
			`Presence agreement at penalty ${rule.penalty}: learn picks Ollama’s token at ${matches.penalized} of ${matches.decisive} decisive positions over ${readings.length} main rows; the others ${JSON.stringify(collectStudyQwen35PresenceMisses(readings, held.rows))}`,
		)
		expect(held.digest).toBe(STUDY_QWEN35_PRESENCE_ROWS.digest)
		expect([rule.penalty, rule.window, rule.margin]).toEqual([1.5, 64, 1])
		expect(PRESENCE_WINDOW).toBe(rule.window)
		expect([agree.floor, agree.bar]).toEqual([384, 0.995])
		expect(readings).toHaveLength(24)
		expect(matches.decisive).toBe(1470)
		expect(matches.decisive).toBeGreaterThanOrEqual(Number(agree.floor))
		expect(matches.penalized / matches.decisive).toBeGreaterThanOrEqual(Number(agree.bar))
	})

	it('picks Ollama’s token at a share under the bar on the same decisive presence positions at no penalty', async () => {
		const { set, readings } = await readStudyQwen35Presence()
		const held = await readStudyQwen35PresenceRows()
		const plain = findStudyQwen35Rule(set.declaration.rubric.criteria, 'plain')
		const matches = countStudyQwen35PresenceMatches(readings, held.rows)
		console.info(
			`Presence control under learn: without the penalty it picks Ollama’s token at ${matches.plain} of ${matches.decisive} decisive positions over ${readings.length} main rows`,
		)
		expect(held.digest).toBe(STUDY_QWEN35_PRESENCE_ROWS.digest)
		expect(plain.bar).toBe(0.995)
		expect(readings).toHaveLength(24)
		expect(matches.decisive).toBe(1470)
		expect(matches.plain / matches.decisive).toBeLessThan(Number(plain.bar))
	})

	it(
		'runs the first presence row again from this source in the strict mode to the committed picks',
		{ timeout: 280_000 },
		async () => {
			const presence = await readStudyQwen35Presence()
			const first = requireValue((await readStudyQwen35PresenceRows()).rows[0], 'the first row')
			const backbone = await loadStudyQwen35Backbone(true)
			try {
				const live = await runStudyQwen35PresenceRow(
					backbone,
					findStudyQwen35Row(presence.replay.rows, first.id),
					findStudyQwen35Body(presence.requests, first.id),
					presence.held.vocabulary,
					presence.rule.penalty,
				)
				expect([backbone.digest, backbone.strict]).toEqual([QWEN35_DIGEST, true])
				expect(live).toEqual(first)
			} finally {
				await backbone.destroy()
			}
		},
	)
})
