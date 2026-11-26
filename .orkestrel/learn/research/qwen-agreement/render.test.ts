// Merges the Qwen3.5 set's 310 per-trial sealed results into one replay through the tracked
// `collectStudyAgreementRecording` and renders it with the tracked renderer. Reads tmp/studies/qwen
// and writes nothing there.
//   QWN_MODE=render  writes tmp/probes/qwn-agree/qwen.json
//   QWN_MODE=verify  reads the committed fixture and proves it equal to every sealed result
// Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-agree/render.test.ts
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
	renderStudyAgreementReplay,
} from '../../../studies/generation/index.ts'
import { STUDY_QWEN_SEALS } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const MODE = process.env.QWN_MODE ?? ''
const RESULTS = join(ROOT, 'tmp', 'studies', 'qwen')
const DRAFT = join(ROOT, 'tmp', 'probes', 'qwn-agree', 'qwen.json')
const FIXTURE = join(ROOT, 'tests', 'service', 'fixtures', 'qwen.json')

async function readSources() {
	const declaration = await readStudyDeclaration(ROOT, 'qwen')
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
	const rubric = parseStudyRubric(parseJSON(await readFile(join(ROOT, 'studies', 'qwen', 'rubric.json'), 'utf8')))
	return { schedule, sources, rubric }
}

it('renders the merged recording', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	const { schedule, sources, rubric } = await readSources()
	const recording = collectStudyAgreementRecording(sources, rubric, [])
	console.log(
		JSON.stringify({
			trials: schedule.length,
			sources: sources.length,
			distinct: new Set(sources.map((entry) => entry.source.result)).size,
			fixtures: [...new Set(sources.map((entry) => entry.manifest.identity.fixtures))],
			continuations: recording.continuations.size,
			prompts: recording.prompts.size,
			criteria: recording.criteria.length,
		}),
	)
	expect(sources.every((entry) => entry.manifest.identity.fixtures === STUDY_QWEN_SEALS.fixtures)).toBe(true)
	expect(recording.continuations.size).toBe(310)
	await writeFile(DRAFT, renderStudyAgreementReplay({ sources: sources.map((entry) => entry.source), recording }))
})

it('reads the committed replay equal to every sealed result', { timeout: 280_000, skip: MODE !== 'verify' }, async () => {
	const { sources, rubric } = await readSources()
	const text = await readFile(FIXTURE, 'utf8')
	const replay = parseStudyAgreementReplay(text)
	if (replay === undefined) throw new Error('The fixture holds no replay')
	const recording = collectStudyAgreementRecording(sources, rubric, [])
	// Each sealed result alone, against the replay's row of the one scenario it recorded.
	let matched = 0
	for (const entry of sources) {
		const rows = collectStudyAgreementRows(entry, 'learn')
		expect([...rows.continuations.keys()]).toEqual([entry.trial.scenario])
		expect(rows.readings.size).toBe(0)
		expect(rows.harness.size).toBe(0)
		expect(replay.recording.continuations.get(entry.trial.scenario)).toStrictEqual(
			rows.continuations.get(entry.trial.scenario),
		)
		matched += 1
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
	console.log(
		JSON.stringify({
			matched,
			continuations: replay.recording.continuations.size,
			bytes: Buffer.byteLength(text),
			digest: createHash('sha256').update(await readFile(FIXTURE)).digest('hex'),
		}),
	)
})
