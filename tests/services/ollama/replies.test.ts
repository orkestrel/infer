import {
	STUDY_QWEN35_ADDENDA,
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_CLASSES,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_SEALS,
	STUDY_QWEN35_THINKING_JOURNAL,
	STUDY_QWEN35_THINKING_REPLAY,
	classifyStudyQwen35Reply,
	collectStudyQwen35ParseMisses,
	collectStudyQwen35TagControls,
	findStudyQwen35Body,
	findStudyQwen35Row,
	parseStudyQwen35Replay,
	parseStudyQwen35Reply,
	readStudyQwen35Fixture,
	readStudyQwen35Replies,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Strata,
	readStudyQwen35Thinking,
} from '../../setupStudy.js'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

// Claim 4 of step 1's design: learn's streaming parser against Ollama 0.40.19's over each reply's
// retained text, under committed replays that hold one sealed result a scenario. The recorded rows
// parse alike split at their tokens or joined, so the reading witnesses no split. The sealed
// rubrics class each reply from Ollama's output alone and floor the `thinking` class. That class is
// short of its floor in the `replies` set and with the supplement `addenda`, and both verdicts stand.
// The cases over the `replies` set's read rows, replayed in
// tests/services/ollama/fixtures/replies.json, leave its `thinking` rows unscored. Their control
// removes a closing tag's token, `</think>` or `</tool_call>`; the `</tool_call>` removals meet it,
// and the `</think>` removals are an observation, because the `<tool_call>` that follows closes the
// reasoning by itself, as Ollama's parser reads it.
// The successor reading, decided on 2026-11-29 after the count, applies the supplement rubric's
// `classify`, `parse`, and control sentences word for word to the supplement's `parse` rows,
// replayed in tests/services/ollama/fixtures/thinking.json, and to the `replies` set's `thinking`
// rows. It sets no floor and prints the class's count beside the sealed floor. Its control is read
// on the supplement's closed rows, those of the `thinking` class; the removal on the `replies`
// set's closed rows is an observation. Claim 4 closes only when the replay's digest and every class
// hold, every parse case passes, and the removal changes the parse of each closed supplement row.

describe('Qwen35Parser', () => {
	it('reads the committed replies replay under its pinned digest and the set’s seals', async () => {
		const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Reply), 'the replay')
		const set = await readStudyQwen35Set('replies')
		expect(digest).toBe(STUDY_QWEN35_REPLAYS.replies.digest)
		expect(set.digests).toEqual(STUDY_QWEN35_SEALS.replies)
		expect(replay.rows.map((row) => row.id)).toEqual(
			set.declaration.definition.scenarios.toSorted(),
		)
		expect(replay.sources.map((source) => source.scenario)).toEqual(
			replay.rows.map((row) => row.id),
		)
		expect(new Set(replay.sources.map((source) => source.result)).size).toBe(replay.rows.length)
		expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
	})

	it('classes the main rows as the sealed rule reads them and leaves the short thinking class unread', async () => {
		const reading = await readStudyQwen35Replies()
		console.info(
			`Replies: ${reading.read.length} rows read, classes ${JSON.stringify(reading.counts)}, waiting ${JSON.stringify(reading.waiting)}`,
		)
		expect(reading.order).toEqual(STUDY_QWEN35_CLASSES)
		expect(reading.counts).toEqual({
			'cut-tag': 10,
			'cut-call': 7,
			call: 9,
			'cut-thinking': 11,
			cut: 2,
			thinking: 2,
			content: 5,
		})
		expect(reading.waiting).toEqual([{ name: 'thinking', rows: ['replies-033', 'replies-037'] }])
		expect(reading.read).toHaveLength(44)
		expect(reading.read.filter((id) => !reading.main.includes(id))).toEqual([])
	})

	it('gives Ollama’s thinking, content, and tool calls on every read row', async () => {
		const reading = await readStudyQwen35Replies()
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Reply), 'the replay')
		const requests = await readStudyQwen35Requests()
		const misses = collectStudyQwen35ParseMisses(requests, replay.rows, reading.read)
		const classes = reading.read.map((id) =>
			classifyStudyQwen35Reply(
				findStudyQwen35Row(replay.rows, id),
				findStudyQwen35Body(requests, id).think,
			),
		)
		console.info(
			`Parses: ${reading.read.length} read rows, ${reading.read.length - misses.length} equal to Ollama’s message; read classes ${JSON.stringify(classes.toSorted())}; misses ${JSON.stringify(misses)}`,
		)
		expect(classes).not.toContain('thinking')
		expect(misses).toEqual([])
	})

	it('parses differently with the </tool_call> token removed on every read row that holds it', async () => {
		const reading = await readStudyQwen35Replies()
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Reply), 'the replay')
		const controls = collectStudyQwen35TagControls(
			await readStudyQwen35Requests(),
			replay.rows,
			reading.read,
			['</tool_call>'],
		)
		console.info(
			`Removed-tag control, </tool_call>: ${controls.length} read rows hold it, ${controls.filter((entry) => entry.differs).length} parse differently: ${JSON.stringify(controls)}`,
		)
		expect(controls).toHaveLength(11)
		expect(controls.filter((entry) => !entry.differs)).toEqual([])
	})

	it('shows, as an observation, an unchanged parse with </think> removed before a tool call', async () => {
		const reading = await readStudyQwen35Replies()
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Reply), 'the replay')
		const observed = collectStudyQwen35TagControls(
			await readStudyQwen35Requests(),
			replay.rows,
			reading.read,
			['</think>'],
		)
		console.info(
			`Observation, not a control, </think> unread: ${observed.length} read rows hold it, ${observed.filter((entry) => entry.differs).length} parse differently: ${JSON.stringify(observed)}`,
		)
		expect(observed).toHaveLength(7)
		expect(observed.map((entry) => [entry.differs, entry.next])).toEqual(
			observed.map(() => [false, '<tool_call>']),
		)
	})

	it('reads the committed thinking replay under its pinned digest and the supplement’s seals', async () => {
		const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_THINKING_REPLAY)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Reply), 'the replay')
		const set = await readStudyQwen35Set(STUDY_QWEN35_ADDENDA)
		const stratum = requireValue(
			readStudyQwen35Strata(set.declaration.rubric.criteria).find(
				(entry) => entry.stratum === 'thinking',
			),
			'the thinking stratum',
		)
		expect(digest).toBe(STUDY_QWEN35_THINKING_REPLAY.digest)
		expect(set.digests).toEqual(STUDY_QWEN35_ADDENDA_SEALS)
		expect(stratum.reserve[0]).toBe('addenda-013')
		expect(replay.rows.map((row) => row.id)).toEqual([...stratum.main, 'addenda-013'])
		expect(replay.sources.map((source) => source.scenario)).toEqual(
			replay.rows.map((row) => row.id),
		)
		expect(new Set(replay.sources.map((source) => source.result)).size).toBe(replay.rows.length)
		expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
	})

	it('classes every row of the successor reading as the count journal does, beside the sealed floor', async () => {
		const reading = await readStudyQwen35Thinking()
		const counted = reading.rows
			.map((row) => row.id)
			.filter((id) => reading.classes[id] === 'thinking')
		console.info(
			`Thinking: ${counted.length} rows take the class, beside the sealed floor of ${reading.floor}, which this reading does not apply: ${JSON.stringify(counted)}; classes ${JSON.stringify(reading.classes)}`,
		)
		expect(reading.order).toEqual(STUDY_QWEN35_CLASSES)
		expect(reading.classes).toEqual(STUDY_QWEN35_THINKING_JOURNAL)
		expect(counted).toEqual([
			'addenda-003',
			'addenda-012',
			'addenda-013',
			'replies-033',
			'replies-037',
		])
		expect(reading.floor).toBe(6)
	})

	it('gives Ollama’s thinking, content, and tool calls on every closed row', async () => {
		const reading = await readStudyQwen35Thinking()
		const closed = reading.rows
			.map((row) => row.id)
			.filter((id) => STUDY_QWEN35_THINKING_JOURNAL[id] === 'thinking')
		const misses = collectStudyQwen35ParseMisses(reading.requests, reading.rows, closed)
		console.info(
			`Closed rows: ${closed.length} read, ${closed.length - misses.length} equal to Ollama’s message; misses ${JSON.stringify(misses.map((miss) => miss.scenario))}`,
		)
		expect(closed).toEqual([
			'addenda-003',
			'addenda-012',
			'addenda-013',
			'replies-033',
			'replies-037',
		])
		expect(misses).toEqual([])
	})

	it('gives Ollama’s thinking, content, and tool calls on every unclosed row', async () => {
		const reading = await readStudyQwen35Thinking()
		const unclosed = reading.rows
			.map((row) => row.id)
			.filter((id) => STUDY_QWEN35_THINKING_JOURNAL[id] === 'cut-thinking')
		const misses = collectStudyQwen35ParseMisses(reading.requests, reading.rows, unclosed)
		console.info(
			`Unclosed rows: ${unclosed.length} read, ${unclosed.length - misses.length} equal to Ollama’s message; misses ${JSON.stringify(misses.map((miss) => miss.scenario))}`,
		)
		expect(unclosed).toEqual([
			'addenda-001',
			'addenda-002',
			'addenda-004',
			'addenda-005',
			'addenda-006',
			'addenda-007',
			'addenda-008',
			'addenda-009',
			'addenda-010',
			'addenda-011',
		])
		expect(misses).toEqual([])
	})

	it('parses differently with the </think> token removed on every closed supplement row', async () => {
		const reading = await readStudyQwen35Thinking()
		const controls = collectStudyQwen35TagControls(
			reading.requests,
			reading.rows,
			reading.supplement,
			['</think>'],
		)
		console.info(
			`Removed-tag control, </think>, supplement: ${controls.length} rows hold it, ${controls.filter((entry) => entry.differs).length} parse differently: ${JSON.stringify(controls)}`,
		)
		expect(controls.map((entry) => [entry.scenario, entry.differs])).toEqual([
			['addenda-003', true],
			['addenda-012', true],
			['addenda-013', true],
		])
	})

	it('shows, as an observation, the parse with </think> removed on the replies set’s closed rows', async () => {
		const reading = await readStudyQwen35Thinking()
		const observed = collectStudyQwen35TagControls(
			reading.requests,
			reading.rows,
			reading.replies,
			['</think>'],
		)
		console.info(
			`Observation, not a control, </think> on the replies set’s closed rows: ${observed.length} rows hold it, ${observed.filter((entry) => entry.differs).length} parse differently: ${JSON.stringify(observed)}`,
		)
		expect(observed.map((entry) => entry.scenario)).toEqual(['replies-033', 'replies-037'])
	})
})
