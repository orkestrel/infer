import {
	STUDY_QWEN35_EXCLUSION,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_SEALS,
	buildStudyQwen35Messages,
	buildStudyQwen35Options,
	collectStudyQwen35Items,
	collectStudyQwen35RenderControls,
	collectStudyQwen35RenderExclusions,
	collectStudyQwen35RenderMisses,
	findStudyQwen35Body,
	findStudyQwen35Row,
	parseStudyQwen35Render,
	parseStudyQwen35Replay,
	readStudyQwen35Fixture,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Strata,
	selectStudyQwen35Renders,
} from '../../setupStudy.js'
import { RENDERS_SEGMENT_START, moveSegment } from '../../setup.js'
import { createQwen35Format } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

// Claim 3 of step 1's design, narrowed: learn's renders against Ollama 0.40.19's on the sealed
// `renders` set, under the committed replay tests/services/ollama/fixtures/renders.json, one sealed
// result a scenario. The sealed `bytes` rule (studies/renders/rubric.json) is unmet on the main
// rows whose request has a tool with its own `items`, which `ToolDefinition` has no member for. The
// narrowed claim excludes a row by that request property: every other main row is equal byte for
// byte, each excluded row differs by that one segment alone, and the reserve rows of an excluded
// row's stratum hold no such member and are equal byte for byte. The open rows are never read.

describe('Qwen35Format', () => {
	it('reads the committed renders replay under its pinned digest and the set’s seals', async () => {
		const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const set = await readStudyQwen35Set('renders')
		expect(digest).toBe(STUDY_QWEN35_REPLAYS.renders.digest)
		expect(set.digests).toEqual(STUDY_QWEN35_SEALS.renders)
		expect(replay.rows.map((row) => row.id)).toEqual(
			set.declaration.definition.scenarios.toSorted(),
		)
		expect(replay.sources.map((source) => source.scenario)).toEqual(
			replay.rows.map((row) => row.id),
		)
		expect(new Set(replay.sources.map((source) => source.result)).size).toBe(replay.rows.length)
		expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
	})

	it('renders every main row without a tool’s own items as Ollama does, byte for byte', async () => {
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const strata = readStudyQwen35Strata(
			(await readStudyQwen35Set('renders')).declaration.rubric.criteria,
		)
		const requests = await readStudyQwen35Requests()
		const selected = selectStudyQwen35Renders(requests, strata)
		const misses = collectStudyQwen35RenderMisses(requests, replay.rows, selected.kept)
		console.info(
			`Renders: ${selected.main.length} main rows over ${strata.length} strata; ${selected.excluded.length} excluded for a tool’s own items ${JSON.stringify(selected.excluded)}; ${selected.kept.length} read, ${selected.kept.length - misses.length} equal byte for byte; misses ${JSON.stringify(misses)}`,
		)
		expect(strata.filter((stratum) => stratum.main.length === 0)).toEqual([])
		expect(selected.main).toHaveLength(48)
		expect(selected.kept).toHaveLength(45)
		expect(selected.excluded).toEqual(['renders-038', 'renders-041', 'renders-044'])
		expect(misses).toEqual([])
	})

	it('differs from Ollama on a main row with a tool’s own items by that one segment alone', async () => {
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const strata = readStudyQwen35Strata(
			(await readStudyQwen35Set('renders')).declaration.rubric.criteria,
		)
		const requests = await readStudyQwen35Requests()
		const readings = collectStudyQwen35RenderExclusions(
			requests,
			replay.rows,
			selectStudyQwen35Renders(requests, strata).excluded,
		)
		console.info(
			`Excluded renders, the sealed bytes rule unmet on each: segment ${JSON.stringify(STUDY_QWEN35_EXCLUSION.segment)}; ${JSON.stringify(readings)}`,
		)
		expect(readings.map((reading) => reading.scenario)).toEqual([
			'renders-038',
			'renders-041',
			'renders-044',
		])
		expect(
			readings.map((reading) => [
				reading.items,
				reading.occurrences,
				reading.offset,
				reading.remainder,
			]),
		).toEqual(
			readings.map(() => [[{ type: 'string' }], 1, STUDY_QWEN35_EXCLUSION.offset, undefined]),
		)
		for (const { scenario } of readings) {
			const body = findStudyQwen35Body(requests, scenario)
			const learned = createQwen35Format().render(
				buildStudyQwen35Messages(body),
				buildStudyQwen35Options(body),
			)
			expect(findStudyQwen35Row(replay.rows, scenario).prompt).toBe(
				learned.slice(0, RENDERS_SEGMENT_START) +
					STUDY_QWEN35_EXCLUSION.segment +
					learned.slice(RENDERS_SEGMENT_START),
			)
		}
	})

	it('differs from the splice at the segment’s start with Ollama’s segment one byte later', async () => {
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const strata = readStudyQwen35Strata(
			(await readStudyQwen35Set('renders')).declaration.rubric.criteria,
		)
		const requests = await readStudyQwen35Requests()
		const { excluded } = selectStudyQwen35Renders(requests, strata)
		const { segment } = STUDY_QWEN35_EXCLUSION
		const planted = replay.rows.map((row) =>
			excluded.includes(row.id)
				? {
						...row,
						prompt: moveSegment(row.prompt, segment, RENDERS_SEGMENT_START),
					}
				: row,
		)
		// The offset and remainder readings pass on the planted rows, so they cannot see the move.
		expect(
			collectStudyQwen35RenderExclusions(requests, planted, excluded).map((reading) => [
				reading.occurrences,
				reading.offset,
				reading.remainder,
			]),
		).toEqual(excluded.map(() => [1, STUDY_QWEN35_EXCLUSION.offset, undefined]))
		for (const scenario of excluded) {
			const body = findStudyQwen35Body(requests, scenario)
			const learned = createQwen35Format().render(
				buildStudyQwen35Messages(body),
				buildStudyQwen35Options(body),
			)
			expect(findStudyQwen35Row(planted, scenario).prompt).not.toBe(
				learned.slice(0, RENDERS_SEGMENT_START) + segment + learned.slice(RENDERS_SEGMENT_START),
			)
		}
	})

	it('renders each reserve row of an excluded row’s stratum as Ollama does, byte for byte', async () => {
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const strata = readStudyQwen35Strata(
			(await readStudyQwen35Set('renders')).declaration.rubric.criteria,
		)
		const requests = await readStudyQwen35Requests()
		const { reserve } = selectStudyQwen35Renders(requests, strata)
		const misses = collectStudyQwen35RenderMisses(requests, replay.rows, reserve)
		console.info(
			`Reserve renders: ${reserve.length} rows ${JSON.stringify(reserve)}, ${reserve.length - misses.length} equal byte for byte; misses ${JSON.stringify(misses)}`,
		)
		expect(reserve).toEqual(['renders-039', 'renders-042', 'renders-045'])
		expect(
			reserve.filter(
				(scenario) => collectStudyQwen35Items(findStudyQwen35Body(requests, scenario)).length > 0,
			),
		).toEqual([])
		expect(misses).toEqual([])
	})

	it('differs from Ollama’s prompt with one tool key out of Go’s order', async () => {
		const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)
		const replay = requireValue(parseStudyQwen35Replay(text, parseStudyQwen35Render), 'the replay')
		const main = readStudyQwen35Strata(
			(await readStudyQwen35Set('renders')).declaration.rubric.criteria,
		).flatMap((stratum) => stratum.main)
		const controls = collectStudyQwen35RenderControls(
			await readStudyQwen35Requests(),
			replay.rows,
			main,
		)
		console.info(
			`Key-order control: ${controls.length} main rows with tools that learn renders equal, ${controls.filter((entry) => entry.planted !== undefined).length} planted renders that differ: ${JSON.stringify(controls.map((entry) => [entry.scenario, entry.planted?.offset]))}`,
		)
		expect(controls.length).toBeGreaterThan(0)
		expect(controls.filter((entry) => !entry.unmoved)).toEqual([])
		expect(controls.filter((entry) => entry.planted === undefined)).toEqual([])
	})
})
