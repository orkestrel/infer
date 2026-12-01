import {
	STUDY_QWEN35_DRAFT_DIGEST,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_ROWS,
	STUDY_QWEN35_SEALS,
	collectStudyQwen35DraftDifferences,
	collectStudyQwen35DraftTokens,
	collectStudyQwen35Lines,
	collectStudyQwen35Prompts,
	computeStudyQwen35Share,
	findStudyQwen35Body,
	findStudyQwen35Row,
	loadStudyQwen35Backbone,
	loadStudyQwen35Drafters,
	parseStudyQwen35DraftRow,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	parseStudyQwen35Rows,
	readStudyQwen35Fixture,
	readStudyQwen35Pairs,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Tolerance,
	readStudyQwen35Vocabulary,
	runStudyQwen35DraftPair,
	sumStudyQwen35Counts,
} from '../../setupStudy.js'
import { FIRST_BAND, QWEN35_DIGEST } from '../../setupServer.js'
import {
	HARNESS_DRAFT_ARMS,
	HARNESS_PROMPTS,
	HARNESS_ROUNDS,
	readDraftArm,
	readHarnessSmoke,
} from '../../setupOllama.js'
import { matchesStudyAgreementDecisive } from '../../../studies/generation/index.js'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

// Claim 6 of step 1's design, its timing in the last suite: learn's greedy tokens on Ollama's 0.8B
// files in the fast mode with the draft at 2 and without it, against each other and Ollama's, and
// learn's accepted and generated draft counts against the daemon log's, within the share the sealed
// rubric states. Learn's runs are the committed rows tests/services/ollama/fixtures/draftRows.json,
// recorded on 2026-11-29 before any comparison, read against the committed replay
// tests/services/ollama/fixtures/draft.json, one sealed result a scenario; one pair is run again
// here from this source. The reserve and open rows are not scored. The sealed `tokens` rule
// (studies/draft/rubric.json) is unmet on its Ollama half: main-4 leaves both of Ollama's rows at
// position 10. `.orkestrel/learn/plan.md` § Stops, Numerics, reports a non-decisive margin and
// never stops on it, so no first difference may sit at a decisive position.

describe('Drafter', () => {
	it('reads the committed replay and learn’s rows under their pinned digests and the set’s seals', async () => {
		const recorded = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)
		const held = await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)
		const replay = requireValue(
			parseStudyQwen35Replay(recorded.text, parseStudyQwen35Greedy),
			'the replay',
		)
		const rows = requireValue(parseStudyQwen35Rows(held.text, parseStudyQwen35DraftRow), 'the rows')
		const set = await readStudyQwen35Set('draft')
		const pairs = readStudyQwen35Pairs(set.declaration.rubric.criteria, ['main'])
		expect(recorded.digest).toBe(STUDY_QWEN35_REPLAYS.draft.digest)
		expect(held.digest).toBe(STUDY_QWEN35_ROWS.draft.digest)
		expect(set.digests).toEqual(STUDY_QWEN35_SEALS.draft)
		expect(replay.rows.map((row) => row.id)).toEqual(
			set.declaration.definition.scenarios.toSorted(),
		)
		expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
		expect(rows.model).toBe(QWEN35_DIGEST)
		expect(rows.draft).toBe(STUDY_QWEN35_DRAFT_DIGEST)
		expect(rows.faulted).not.toBe(STUDY_QWEN35_DRAFT_DIGEST)
		expect(rows.rows.map((row) => row.pair)).toEqual([...pairs.keys()])
		const prompts = collectStudyQwen35Prompts(rows.rows, replay.rows, pairs)
		expect(prompts).toHaveLength(2 * rows.rows.length)
		expect(prompts.filter((entry) => entry.excess !== 0)).toEqual([])
	})

	it('keeps every token of the run without it, at every position', async () => {
		const held = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		console.info(
			`Draft against plain: ${held.rows.length} main pairs, ${held.rows.reduce((sum, row) => sum + row.plain.tokens.length, 0)} positions`,
		)
		expect(held.rows).toHaveLength(10)
		expect(held.rows.map((row) => [row.pair, row.plain.tokens.length])).toEqual(
			held.rows.map((row) => [row.pair, 64]),
		)
		expect(held.rows.map((row) => [row.pair, row.drafted.tokens, row.drafted.reason])).toEqual(
			held.rows.map((row) => [row.pair, row.plain.tokens, row.plain.reason]),
		)
	})

	it('draws Ollama’s tokens on 9 of the 10 main pairs and first differs on main-4 at position 10', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const set = await readStudyQwen35Set('draft')
		const readings = collectStudyQwen35DraftTokens(
			rows.rows,
			replay.rows,
			readStudyQwen35Pairs(set.declaration.rubric.criteria, ['main']),
			(await readStudyQwen35Vocabulary()).vocabulary,
		)
		const apart = readings.filter((reading) =>
			[
				reading.draftedDrafting,
				reading.draftedPlain,
				reading.plainDrafting,
				reading.plainPlain,
			].some((divergence) => divergence !== undefined),
		)
		console.info(
			`Draft tokens against Ollama: ${readings.length} main pairs, ${readings.reduce((sum, reading) => sum + reading.positions, 0)} positions, ${readings.length - apart.length} equal at every position on both rows, so the sealed tokens rule is unmet; ${JSON.stringify(readings)}`,
		)
		expect(readings).toHaveLength(10)
		expect(readings.map((reading) => [reading.pair, ...reading.ollama])).toEqual(
			readings.map((reading) => [reading.pair, 64, 64]),
		)
		expect(
			apart.map((reading) => [
				reading.pair,
				reading.draftedDrafting?.position,
				reading.draftedPlain?.position,
				reading.plainDrafting?.position,
				reading.plainPlain?.position,
			]),
		).toEqual([['main-4', 10, 10, 10, 10]])
	})

	// `.orkestrel/learn/plan.md` § Stops, Numerics: "A non-decisive margin is reported, never a stop".
	it('differs from Ollama first at no decisive position, on either run of a main pair', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const set = await readStudyQwen35Set('draft')
		const differences = collectStudyQwen35DraftDifferences(
			rows.rows,
			replay.rows,
			readStudyQwen35Pairs(set.declaration.rubric.criteria, ['main']),
			(await readStudyQwen35Vocabulary()).vocabulary,
		)
		console.info(
			`Draft first differences from Ollama over ${rows.rows.length} main pairs: ${differences.length}, ${differences.filter((entry) => entry.decisive).length} at a decisive position; ${JSON.stringify(differences)}`,
		)
		expect(rows.rows).toHaveLength(10)
		expect(differences.length).toBeGreaterThan(0)
		expect(differences.filter((entry) => !Number.isFinite(entry.margin))).toEqual([])
		expect(differences.filter((entry) => entry.decisive)).toEqual([])
	})

	it('reads a token changed at a decisive position as a decisive difference', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const pairs = readStudyQwen35Pairs(
			(await readStudyQwen35Set('draft')).declaration.rubric.criteria,
			['main'],
		)
		const held = requireValue(rows.rows[0], 'the first row')
		const scenario = requireValue(pairs.get(held.pair)?.get('draft-2'), 'the drafting scenario')
		const position = findStudyQwen35Row(replay.rows, scenario).entries.findIndex((entry) =>
			matchesStudyAgreementDecisive(entry),
		)
		const token = requireValue(held.plain.tokens[position], 'the token at a decisive position')
		const differences = collectStudyQwen35DraftDifferences(
			[
				{
					...held,
					plain: { ...held.plain, tokens: held.plain.tokens.with(position, token + 1) },
				},
			],
			replay.rows,
			pairs,
			(await readStudyQwen35Vocabulary()).vocabulary,
		)
		console.info(
			`Changed token at ${held.pair} position ${position}: ${JSON.stringify(differences)}`,
		)
		expect(
			differences
				.filter((entry) => entry.scenario === scenario)
				.map((entry) => [entry.arm, entry.position, entry.decisive]),
		).toEqual([['plain', position, true]])
	})

	it('counts accepted and generated draft tokens within the sealed share of the daemon log’s totals', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const { criteria } = (await readStudyQwen35Set('draft')).declaration.rubric
		const share = readStudyQwen35Tolerance(criteria)
		const lines = collectStudyQwen35Lines(
			rows.rows,
			replay.rows,
			readStudyQwen35Pairs(criteria, ['main']),
		)
		const logged = sumStudyQwen35Counts(lines.flatMap((entry) => entry.lines))
		const learned = sumStudyQwen35Counts(rows.rows.map((row) => row.drafted.drafter))
		console.info(
			`Draft counts over ${rows.rows.length} main drafting rows: learn ${JSON.stringify(learned)}, the log ${JSON.stringify(logged)}, shares accepted ${computeStudyQwen35Share(learned.accepted, logged.accepted)}, generated ${computeStudyQwen35Share(learned.generated, logged.generated)} against ${share}; per row ${JSON.stringify(rows.rows.map((row) => [row.pair, row.drafted.drafter]))} against ${JSON.stringify(lines.map((entry) => [entry.pair, entry.lines.map((line) => [line.accepted, line.generated])]))}`,
		)
		expect(share).toBe(0.02)
		expect(lines.map((entry) => entry.lines.length)).toEqual(rows.rows.map(() => 1))
		expect(computeStudyQwen35Share(learned.accepted, logged.accepted)).toBeLessThanOrEqual(share)
		expect(computeStudyQwen35Share(learned.generated, logged.generated)).toBeLessThanOrEqual(share)
	})

	it('keeps the tokens with a wrong eh_proj row and leaves the accepted share outside the tolerance', async () => {
		const rows = requireValue(
			parseStudyQwen35Rows(
				(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
				parseStudyQwen35DraftRow,
			),
			'the rows',
		)
		const replay = requireValue(
			parseStudyQwen35Replay(
				(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.draft)).text,
				parseStudyQwen35Greedy,
			),
			'the replay',
		)
		const { criteria } = (await readStudyQwen35Set('draft')).declaration.rubric
		const share = readStudyQwen35Tolerance(criteria)
		const logged = sumStudyQwen35Counts(
			collectStudyQwen35Lines(
				rows.rows,
				replay.rows,
				readStudyQwen35Pairs(criteria, ['main']),
			).flatMap((entry) => entry.lines),
		)
		const faulted = sumStudyQwen35Counts(rows.rows.map((row) => row.faulted.drafter))
		console.info(
			`Wrong eh_proj row: learn ${JSON.stringify(faulted)} against the log’s ${JSON.stringify(logged)}, accepted share ${computeStudyQwen35Share(faulted.accepted, logged.accepted)} against ${share}`,
		)
		expect(rows.rows.map((row) => [row.pair, row.faulted.tokens])).toEqual(
			rows.rows.map((row) => [row.pair, row.plain.tokens]),
		)
		expect(computeStudyQwen35Share(faulted.accepted, logged.accepted)).toBeGreaterThan(share)
	})

	it(
		'runs the first main pair again from this source to the committed rows',
		{ timeout: 280_000 },
		async () => {
			const rows = requireValue(
				parseStudyQwen35Rows(
					(await readStudyQwen35Fixture(STUDY_QWEN35_ROWS.draft)).text,
					parseStudyQwen35DraftRow,
				),
				'the rows',
			)
			const held = requireValue(rows.rows[0], 'the first row')
			const pairs = readStudyQwen35Pairs(
				(await readStudyQwen35Set('draft')).declaration.rubric.criteria,
				['main'],
			)
			const body = findStudyQwen35Body(
				await readStudyQwen35Requests(),
				requireValue(pairs.get(held.pair)?.get('draft-2'), 'the drafting scenario'),
			)
			const backbone = await loadStudyQwen35Backbone()
			try {
				const drafters = await loadStudyQwen35Drafters(backbone, 2)
				try {
					const live = await runStudyQwen35DraftPair(backbone, drafters, held.pair, body)
					expect(backbone.strict).toBe(false)
					expect(drafters.exact).toBe(true)
					expect(drafters.faulted.digest).toBe(rows.faulted)
					expect(live).toEqual(held)
				} finally {
					await drafters.drafter.destroy()
					await drafters.faulted.destroy()
				}
			} finally {
				await backbone.destroy()
			}
		},
	)
})

// Claim 6's timing, promoted from `s2-draft-trim`'s solo reading (journal `s2-draft-trim-17`), run
// `--solo`: the drafted run against the plain run on the three sealed draft prompts, unsalted, in the
// fast mode on 15 Node workers, with the plain run's identical side, interleaved with the order
// turning each round, read rounds after one unread round (`readDraftArm`). The verdict is read from
// the printed lines; the case asserts equal tokens and an identical-sides band that holds 1.
describe('the draft against plain generation on the three sealed draft prompts, fast and unsalted, over 15 Node workers', () => {
	// The timing's smoke: the whole reading over `readHarnessSmoke` rounds after the unread one, timed
	// with both loads, with no band asserted.
	it(
		'runs the draft timing whole over LEARN_HARNESS_SMOKE rounds after the unread one, its tokens equal, and times it',
		{ timeout: 290_000 },
		async () => {
			const rounds = readHarnessSmoke()
			const started = performance.now()
			const arm = await readDraftArm(rounds)
			console.info(
				`smoke, claim 6: ${rounds} rounds after the unread one in ${((performance.now() - started) / 1000).toFixed(1)} s with both loads; ${JSON.stringify(arm)}`,
			)
			expect([arm.digest, arm.draft]).toStrictEqual([QWEN35_DIGEST, STUDY_QWEN35_DRAFT_DIGEST])
			expect(arm.rows).toBe((rounds + 1) * HARNESS_PROMPTS.length * HARNESS_DRAFT_ARMS.length)
			expect(
				arm.prompts.map((entry) => [entry.prompt, entry.ratio.count, entry.equal]),
			).toStrictEqual(HARNESS_PROMPTS.map((entry) => [entry.name, rounds, true]))
		},
	)

	it(
		'reads each prompt’s drafted total over plain with equal tokens, its identical sides holding 1',
		{ timeout: 600_000 },
		async () => {
			const arm = await readDraftArm(HARNESS_ROUNDS)
			for (const entry of arm.prompts) {
				console.info(
					`claim 6, ${entry.prompt}: drafted over plain median ${entry.ratio.median.toFixed(3)}, lowest ${entry.ratio.low.toFixed(3)}, highest ${entry.ratio.high.toFixed(3)}; identical sides ${entry.identical.low.toFixed(3)} to ${entry.identical.high.toFixed(3)}; tokens equal ${String(entry.equal)}; drafted ${entry.drafted.median.toFixed(1)} ms, plain ${entry.plain.median.toFixed(1)} ms`,
				)
			}
			console.info(`claim 6, the host busy ${arm.busy.toFixed(3)}; ${JSON.stringify(arm)}`)
			expect([arm.digest, arm.draft]).toStrictEqual([QWEN35_DIGEST, STUDY_QWEN35_DRAFT_DIGEST])
			expect(
				arm.prompts.map((entry) => [entry.prompt, entry.ratio.count, entry.equal]),
			).toStrictEqual(HARNESS_PROMPTS.map((entry) => [entry.name, HARNESS_ROUNDS, true]))
			expect(
				arm.prompts.map(
					(entry) =>
						entry.identical.median >= FIRST_BAND.low && entry.identical.median <= FIRST_BAND.high,
				),
			).toStrictEqual(HARNESS_PROMPTS.map(() => true))
		},
	)
})
