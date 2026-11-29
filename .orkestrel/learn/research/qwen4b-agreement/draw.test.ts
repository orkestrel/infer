// Draws the `qwen4b` set and writes its files through the tracked renderer: one mixed stratum over
// the 0.8B set's input classes. The tracked builders draw it: `collectStudyAgreementPools` collects
// each class's pool and `buildStudyAgreementSet` takes each class's prompts and numbers the
// scenarios in one seeded shuffle; this script then replaces the builder's per-class rubric with the
// single stratum's rubric, whose main and reserve are the classes' main and reserve ids together,
// with the builder's own criteria in its order. Every check runs before the first write: the header
// from the real file, disjointness from every preceding set's prompts and from the forward probe's,
// and the longest prompt's room. Learn answers no prompt and Ollama receives none. Run from learn's
// root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-seal/draw.test.ts
// It writes studies/generation/scenarios/qwen4b-*.json and studies/qwen4b/{rubric,study}.json, and
// prints each class's members and token counts.
import type { GGUFHeader } from '@src/core'
import type { StudyAgreementStratumName, StudySetFile } from '../../../studies/generation/index.ts'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { open, stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { isArray, isRecord, isString } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { readGGUFHeader } from '@src/core'
import {
	STUDY_AGREEMENT_STRATA,
	buildStudyAgreementCriteria,
	buildStudyAgreementDeclaration,
	buildStudyAgreementSet,
	collectStudyAgreementPools,
	isStudyAgreementAssertion,
	renderStudySetFile,
} from '../../../studies/generation/index.ts'
import {
	STUDY_QWEN4B_NAMING,
	STUDY_QWEN4B_SIZES,
	STUDY_SEALED_SUBSET,
	buildStudyQwen4bDraw,
	readStudyGuides,
	readStudyPrompts,
} from '../../../tests/setupStudy.ts'
import {
	REAL_PROMPTS,
	TINY_PROMPTS,
} from '../../../.orkestrel/learn/research/qwen-agreement/oracle/prompts.ts'

const ROOT = process.cwd()
const PATH = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
// The header ends near 10.5 MiB; the prefix holds it whole.
const PREFIX = 16 * 1024 * 1024
const STRATUM = 'mixed'
const QUESTION =
	'On qwen3.5:4b-q4_K_M, what does Ollama emit, with what margins, for the fresh sealed set that learn reads against the agreement bar of its plan’s first step?'

async function readHeader(): Promise<GGUFHeader> {
	const bytes = new Uint8Array(PREFIX)
	const handle = await open(PATH)
	try {
		expect((await handle.read(bytes, 0, PREFIX, 0)).bytesRead).toBe(PREFIX)
	} finally {
		await handle.close()
	}
	return readGGUFHeader(bytes, (await stat(PATH)).size)
}

// Reads one class's main and reserve ids from the builder's rubric.
function readClass(criteria: readonly unknown[], stratum: StudyAgreementStratumName) {
	const assertion = criteria
		.filter(isRecord)
		.find((criterion) => criterion.id === `${stratum}-bar`)?.assertion
	if (!isStudyAgreementAssertion(assertion)) throw new Error(`The builder wrote no ${stratum} bar`)
	return { stratum, main: assertion.main, reserve: assertion.reserve }
}

function readPrompt(file: StudySetFile): readonly [string, string] {
	const value = file.value
	const goals = isRecord(value) && isArray(value.goals) ? value.goals : []
	const input = isRecord(goals[0]) ? goals[0].input : undefined
	const prompt = isRecord(input) ? input.prompt : undefined
	if (!isRecord(value) || !isString(value.id) || !isString(prompt))
		throw new Error(`${file.path} holds no prompt`)
	return [value.id, prompt]
}

it('draws the qwen4b set', { timeout: 280_000 }, async () => {
	// A redraw overwrites this unit's own uncommitted files; no trial of this set has recorded any.
	expect(existsSync(join(ROOT, 'tmp', 'studies', 'qwen4b'))).toBe(false)
	const preceding = (
		await Promise.all(['agreement', 'sealed', 'qwen'].map((prefix) => readStudyPrompts(prefix)))
	)
		.flat()
		.map((row) => row.prompt)
	expect(preceding).toHaveLength(800)
	const probed = [...REAL_PROMPTS, ...TINY_PROMPTS]
	const header = await readHeader()
	const draw = buildStudyQwen4bDraw(header.metadata, await readStudyGuides(), [
		...preceding,
		...probed,
	])
	const pools = collectStudyAgreementPools(draw)
	console.log(
		JSON.stringify({
			pools: Object.fromEntries(Object.entries(pools).map(([name, pool]) => [name, pool.length])),
		}),
	)
	const built = buildStudyAgreementSet(pools, draw)
	const scenarios = built.filter((file) => file.path.startsWith('studies/generation/scenarios/'))
	const rubric = built.find(
		(file) => file.path === `studies/${STUDY_QWEN4B_NAMING.directory}/rubric.json`,
	)?.value
	if (!isRecord(rubric) || !isArray(rubric.criteria)) throw new Error('The builder wrote no rubric')
	const criteria = rubric.criteria
	const classes = STUDY_AGREEMENT_STRATA.map((stratum) => readClass(criteria, stratum))
	for (const row of classes)
		expect([row.main.length, row.reserve.length]).toEqual([
			STUDY_QWEN4B_SIZES[row.stratum].main,
			STUDY_QWEN4B_SIZES[row.stratum].reserve,
		])
	const main = classes.flatMap((row) => row.main).toSorted()
	const reserve = classes.flatMap((row) => row.reserve).toSorted()
	const ids = scenarios.map((file) => readPrompt(file)[0]).toSorted()
	expect([...main, ...reserve].toSorted()).toEqual(ids)
	const files: readonly StudySetFile[] = [
		...scenarios,
		{
			path: `studies/${STUDY_QWEN4B_NAMING.directory}/rubric.json`,
			value: {
				version: '1',
				criteria: [
					...[
						{ id: `${STRATUM}-floor`, goal: 'ollama', shift: 0 },
						{ id: `${STRATUM}-bar`, goal: 'learn', shift: 0 },
						{ id: `${STRATUM}-shifted`, goal: 'learn', shift: 1 },
					].map((criterion) => ({
						id: criterion.id,
						scenario: main[0] ?? '',
						goal: criterion.goal,
						method: 'state',
						critical: criterion.id.endsWith('-bar'),
						assertion: { stratum: STRATUM, main, reserve, shift: criterion.shift },
					})),
					...[
						{ id: `${STRATUM}-subset`, shift: 0 },
						{ id: `${STRATUM}-subset-shifted`, shift: 1 },
					].map((criterion) => ({
						id: criterion.id,
						scenario: main[0] ?? '',
						goal: 'learn',
						method: 'state',
						critical: false,
						assertion: {
							stratum: STRATUM,
							main: main.slice(0, STUDY_SEALED_SUBSET),
							reserve: [],
							shift: criterion.shift,
						},
					})),
					...buildStudyAgreementCriteria([...main, ...reserve], STRATUM),
				],
			},
		},
		buildStudyAgreementDeclaration({
			name: STUDY_QWEN4B_NAMING.directory,
			question: QUESTION,
			scenarios: ids,
		}),
	]
	const prompts = new Map(scenarios.map(readPrompt))
	expect(prompts.size).toBe(main.length + reserve.length)
	expect(new Set(prompts.values()).size).toBe(prompts.size)
	// No prompt equals a preceding set's or a probe's, and none holds a real probe prompt inside it;
	// the tiny files' probe texts are single words and characters, so only equality bars them.
	expect(
		[...prompts.values()].filter(
			(prompt) =>
				preceding.includes(prompt) ||
				probed.includes(prompt) ||
				REAL_PROMPTS.some((real) => prompt.includes(real)),
		),
	).toEqual([])
	const lengths = new Map(
		[...prompts].map(([id, prompt]) => [id, draw.tokenizer.encode(prompt).length]),
	)
	for (const row of classes)
		console.log(
			JSON.stringify({
				stratum: row.stratum,
				main: row.main.map((id) => `${id}:${lengths.get(id)}`),
				reserve: row.reserve.map((id) => `${id}:${lengths.get(id)}`),
			}),
		)
	// Study's ceiling: the context less the forced positions and the safety margin.
	expect(Math.max(...lengths.values())).toBeLessThanOrEqual(2048 - 32 - 16)
	console.log(
		JSON.stringify({
			scenarios: prompts.size,
			main: main.length,
			reserve: reserve.length,
			subset: main.slice(0, STUDY_SEALED_SUBSET),
			tokens: [...lengths.values()].reduce((sum, length) => sum + length, 0),
		}),
	)

	for (const file of files) {
		const path = join(ROOT, ...file.path.split('/'))
		mkdirSync(dirname(path), { recursive: true })
		writeFileSync(path, renderStudySetFile(file))
	}
	console.log(JSON.stringify({ wrote: files.length, first: ids[0], last: ids.at(-1) }))
})
