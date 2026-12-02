// Merges the qwen4b set's 40 per-trial sealed results into one replay through the tracked
// `collectStudyAgreementRecording` and renders it with the tracked renderer, as the 0.8B set's
// render probe did. Reads tmp/studies/qwen4b and writes nothing there. Learn answers nothing.
//   QAB_MODE=render  writes tests/service/fixtures/qwen4b.json, to be formatted afterwards
//   QAB_MODE=verify  reads the formatted fixture and proves it equal to every sealed result
// Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-agree4b/render.test.ts
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { parseJSON } from '@orkestrel/contract'
import { buildStudySchedule, parseStudyRubric } from '@orkestrel/study'
import { collectStudyEvidence, readStudyDeclaration, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	collectStudyAgreementRecording,
	collectStudyAgreementRows,
	parseStudyAgreementReplay,
	readStudyAgreementClean,
	renderStudyAgreementReplay,
	selectStudyAgreementScenarios,
} from '../../../studies/generation/index.ts'
import { STUDY_QWEN4B_SEALS } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const MODE = process.env.QAB_MODE ?? ''
const RESULTS = join(ROOT, 'tmp', 'studies', 'qwen4b')
const FIXTURE = join(ROOT, 'tests', 'service', 'fixtures', 'qwen4b.json')

async function readSources() {
	const declaration = await readStudyDeclaration(ROOT, 'qwen4b')
	const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
	const sources = []
	for (const trial of schedule) {
		const result = await readStudyResult(join(RESULTS, trial.id))
		if (result.status !== 'sealed') throw new Error(`${trial.id} holds no sealed result`)
		sources.push({
			trial,
			manifest: result.manifest,
			evidence: await collectStudyEvidence(result),
			source: { result: result.manifest.id, seal: result.seal.id, date: result.manifest.created },
		})
	}
	const rubric = parseStudyRubric(
		parseJSON(await readFile(join(ROOT, 'studies', 'qwen4b', 'rubric.json'), 'utf8')),
	)
	return { schedule, sources, rubric }
}

it('renders the merged recording', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	const { schedule, sources, rubric } = await readSources()
	const recording = collectStudyAgreementRecording(sources, rubric, [])
	expect(
		sources.every((entry) => entry.manifest.identity.fixtures === STUDY_QWEN4B_SEALS.fixtures),
	).toBe(true)
	expect(recording.continuations.size).toBe(40)
	const text = renderStudyAgreementReplay({
		sources: sources.map((entry) => entry.source),
		recording,
	})
	await writeFile(FIXTURE, text)
	console.log(
		JSON.stringify({
			trials: schedule.length,
			sources: sources.length,
			distinct: new Set(sources.map((entry) => entry.source.result)).size,
			fixtures: [...new Set(sources.map((entry) => entry.manifest.identity.fixtures))],
			continuations: recording.continuations.size,
			prompts: recording.prompts.size,
			criteria: recording.criteria.map((criterion) => criterion.id),
			bytes: Buffer.byteLength(text),
		}),
	)
})

it(
	'reads the committed replay equal to every sealed result',
	{ timeout: 280_000, skip: MODE !== 'verify' },
	async () => {
		const { sources, rubric } = await readSources()
		const text = await readFile(FIXTURE, 'utf8')
		const replay = parseStudyAgreementReplay(text)
		if (replay === undefined) throw new Error('The fixture holds no replay')
		const recording = collectStudyAgreementRecording(sources, rubric, [])
		// Each sealed result alone, against the replay's row of the one scenario it recorded.
		const matched: string[] = []
		for (const entry of sources) {
			const rows = collectStudyAgreementRows(entry, 'learn')
			expect([...rows.continuations.keys()]).toEqual([entry.trial.scenario])
			expect(rows.readings.size).toBe(0)
			expect(rows.harness.size).toBe(0)
			expect(replay.recording.continuations.get(entry.trial.scenario)).toStrictEqual(
				rows.continuations.get(entry.trial.scenario),
			)
			matched.push(entry.trial.scenario)
		}
		expect(replay.sources).toStrictEqual(sources.map((entry) => entry.source))
		expect(replay.recording.continuations).toStrictEqual(recording.continuations)
		expect(replay.recording.prompts).toStrictEqual(recording.prompts)
		expect(replay.recording.criteria).toStrictEqual(recording.criteria)
		// The control: one changed log-probability must compare unequal.
		const [first] = replay.recording.continuations
		if (first === undefined) throw new Error('The replay is empty')
		const [id, continuation] = first
		const [entry, ...rest] = continuation.entries
		if (entry === undefined) throw new Error('The first continuation is empty')
		const changed = { ...continuation, entries: [{ ...entry, logprob: entry.logprob - 1 }, ...rest] }
		expect(changed).not.toStrictEqual(recording.continuations.get(id))
		// The reading's selections, from Ollama's replies alone, and each arm's token forwards.
		const selections = replay.recording.criteria.map((criterion) => {
			const selection = selectStudyAgreementScenarios(
				criterion.assertion,
				replay.recording.continuations,
			)
			return {
				id: criterion.id,
				scenarios: selection.scenarios.length,
				first: selection.scenarios[0],
				last: selection.scenarios.at(-1),
				missing: selection.missing.length,
				decisive: selection.decisive,
				positions: selection.positions,
				forwards: selection.scenarios.reduce((sum, scenario) => {
					const held = replay.recording.continuations.get(scenario)
					return sum + (held?.prompt ?? 0) + readStudyAgreementClean(held).length
				}, 0),
				prompt: selection.scenarios.reduce(
					(sum, scenario) => sum + (replay.recording.continuations.get(scenario)?.prompt ?? 0),
					0,
				),
			}
		})
		console.log(
			JSON.stringify({
				matched: matched.length,
				continuations: replay.recording.continuations.size,
				selections,
				bytes: Buffer.byteLength(text),
				digest: createHash('sha256').update(await readFile(FIXTURE)).digest('hex'),
			}),
		)
	},
)
