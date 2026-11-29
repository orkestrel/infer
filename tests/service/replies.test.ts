import {
	STUDY_QWEN35_CLASSES,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_SEALS,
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
} from '../setupStudy.js'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

// Claim 4 of step 1's design: learn's streaming parser against Ollama 0.40.19's on the sealed
// `replies` set, fed the retained token texts one at a time, under the committed replay
// tests/service/fixtures/replies.json, one sealed result a scenario. The sealed rubric classes each
// reply from Ollama's output alone and floors each class; the `thinking` class is short of its floor
// on the main and reserve rows, so its rows wait for the sealed supplement and are not scored here.
// The rubric's control removes a closing tag's token, `</think>` or `</tool_call>`, and the
// `</tool_call>` removals meet it. The `</think>` half is unread, and its case is an observation: on
// every read row that holds `</think>`, a `<tool_call>` follows it and closes the reasoning by itself,
// as Ollama's parser reads it, so that removal leaves the parse unchanged there. Claim 4 stays open
// until the `thinking` class is read.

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

	it('gives Ollama’s thinking, content, and tool calls on every read row from its token texts', async () => {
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
})
