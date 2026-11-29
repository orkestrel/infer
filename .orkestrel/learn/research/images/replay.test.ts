// Renders claim 5's replays from the sealed results under tmp/studies/: the read rows of the `images`
// set, and the read rows of the supplement `addenda`'s `jpeg-` strata, each part's main and control
// rows and no other. It filters each schedule to those rows before it reads a result, so it opens no
// reserve or open row's result. It writes nothing under tmp/studies. A copy of
// .orkestrel/learn/research/step1-read/replay.test.ts, narrowed to those rows.
//   S1_MODE=render  writes tests/service/fixtures/images.json and jpeg.json; format them with oxfmt
//                   afterwards
//   S1_MODE=verify  reads the committed replays and compares each row with its result's raw members,
//                   learn's prompt counts of tmp/probes/s1-image-read/price.json with
//                   prompt_eval_count, and reads each part's decisive positions from Ollama alone
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/replay.test.ts
import type { StudyAgreementEntry } from '../../../studies/generation/index.js'
import { createHash } from 'node:crypto'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { isArray, isNumber, isRecord, parseJSON } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import { collectStudyEvidence, readStudyDeclaration, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	matchesStudyAgreementDecisive,
	readStudyAgreementClean,
	readStudyAgreementContinuation,
	renderStudyAgreementEntry,
} from '../../../studies/generation/index.js'
import {
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_IDENTITY,
	STUDY_QWEN35_SEALS,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyQwen35Set,
	readStudyQwen35Strata,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const FOLDER = join(ROOT, 'tmp', 'probes', 's1-image-read')
const PARTS = [
	{
		part: 'images',
		set: 'images',
		fixtures: STUDY_QWEN35_SEALS.images?.fixtures,
		path: join(ROOT, 'tests', 'service', 'fixtures', 'images.json'),
	},
	{
		part: 'jpeg',
		set: 'addenda',
		fixtures: STUDY_QWEN35_ADDENDA_SEALS.fixtures,
		path: join(ROOT, 'tests', 'service', 'fixtures', 'jpeg.json'),
	},
] as const

type Part = (typeof PARTS)[number]

async function listReads(part: Part) {
	const { declaration } = await readStudyQwen35Set(part.set)
	return readStudyQwen35Strata(declaration.rubric.criteria)
		.filter((stratum) => part.part === 'images' || stratum.stratum.startsWith('jpeg-'))
		.flatMap((stratum) => [...stratum.main, ...stratum.control])
		.toSorted()
}

async function readSealed(part: Part) {
	const scenarios = await listReads(part)
	const declaration = await readStudyDeclaration(ROOT, part.set)
	const schedule = buildStudySchedule(declaration.definition, declaration.scenarios).filter((trial) =>
		scenarios.includes(trial.scenario),
	)
	if (schedule.length !== scenarios.length)
		throw new Error(`The schedule holds ${schedule.length} of ${scenarios.length} scenarios`)
	const results = join(ROOT, 'tmp', 'studies', part.set)
	const names = await readdir(results)
	const sources = []
	for (const trial of schedule) {
		const attempts = names.filter((name) => name === trial.id || name.startsWith(`${trial.id}-try`))
		const sealed = []
		for (const name of attempts) {
			const result = await readStudyResult(join(results, name))
			if (result.status === 'sealed' && result.attempts.every((entry) => entry.failure === undefined))
				sealed.push(result)
		}
		const [result, ...others] = sealed
		if (result === undefined || others.length > 0)
			throw new Error(`${trial.scenario} holds ${sealed.length} sealed results`)
		const evidence = Object.values(await collectStudyEvidence(result)).flat()
		const identity = evidence.find((row) => row.event === 'identity')?.value
		const reply = evidence.find((row) => row.event === 'reply')?.value
		const draft = evidence.find((row) => row.event === 'draft')?.value
		if (!isRecord(identity) || !isRecord(reply) || !isRecord(reply.body))
			throw new Error(`${trial.scenario} holds no identity or reply`)
		if (
			identity.version !== STUDY_QWEN35_IDENTITY.version ||
			identity.digest !== STUDY_QWEN35_IDENTITY.digest ||
			result.manifest.identity.fixtures !== part.fixtures
		)
			throw new Error(`${trial.scenario} was recorded under another identity or seal`)
		if (isRecord(draft) && isArray(draft.lines) && draft.lines.length > 0)
			throw new Error(`${trial.scenario} holds draft lines`)
		sources.push({
			scenario: trial.scenario,
			source: {
				scenario: trial.scenario,
				result: result.manifest.id,
				seal: result.seal.id,
				date: result.manifest.created,
			},
			status: Number(reply.status),
			body: reply.body,
		})
	}
	return sources.toSorted((a, b) => a.scenario.localeCompare(b.scenario))
}

type Sealed = Awaited<ReturnType<typeof readSealed>>[number]

function readTokens(body: Readonly<Record<string, unknown>>) {
	return (isArray(body.logprobs) ? body.logprobs : []).filter(isRecord)
}

function projectRow(entry: Sealed) {
	const { scenario: id, status, body } = entry
	const continuation = readStudyAgreementContinuation(body)
	return {
		id,
		status,
		prompt: Number(body.prompt_eval_count),
		completion: Number(body.eval_count),
		reason: String(body.done_reason),
		entries: continuation.entries.map((position) => renderStudyAgreementEntry(position)),
		drafts: [],
	}
}

// Reads, directly from the raw reply, the members a replay row must hold.
function readRaw(entry: Sealed): unknown {
	const { body, status } = entry
	return [
		status,
		body.prompt_eval_count,
		body.eval_count,
		body.done_reason,
		readTokens(body).map((token) => [
			token.bytes ?? [],
			token.logprob,
			(isArray(token.top_logprobs) ? token.top_logprobs : [])
				.filter(isRecord)
				.map((choice) => [choice.bytes ?? [], choice.logprob]),
		]),
		[],
	]
}

function readHeld(row: unknown): unknown {
	const parsed = parseStudyQwen35Greedy(row)
	return [
		parsed?.status,
		parsed?.prompt,
		parsed?.completion,
		parsed?.reason,
		parsed?.entries.map((position: StudyAgreementEntry) => [
			position.bytes,
			position.logprob,
			position.top.map((choice) => [choice.bytes, choice.logprob]),
		]),
		parsed?.drafts,
	]
}

it('renders each replay', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	for (const part of PARTS) {
		const sealed = await readSealed(part)
		const rows = sealed.map((entry) => projectRow(entry))
		const text = `${JSON.stringify({ version: '1', sources: sealed.map((entry) => entry.source), rows }, null, '\t')}\n`
		await writeFile(part.path, text)
		console.log(
			JSON.stringify({
				part: part.part,
				rows: rows.length,
				bytes: Buffer.byteLength(text),
				scenarios: sealed.map((entry) => entry.scenario),
				tokens: sealed.reduce((sum, entry) => sum + readTokens(entry.body).length, 0),
				bodyKeys: [...new Set(sealed.flatMap((entry) => Object.keys(entry.body)))],
				entryKeys: [
					...new Set(sealed.flatMap((entry) => readTokens(entry.body).flatMap((token) => Object.keys(token)))),
				],
				emptyBytes: sealed.flatMap((entry) =>
					readTokens(entry.body)
						.map((token, position) => [entry.scenario, position, token.token, token.bytes] as const)
						.filter(([, , , bytes]) => !isArray(bytes) || bytes.length === 0),
				),
				replacements: text.split(String.fromCodePoint(0xfffd)).length - 1,
				counts: sealed.map((entry) => [
					entry.scenario,
					entry.body.prompt_eval_count,
					entry.body.eval_count,
					entry.body.done_reason,
					readTokens(entry.body).length,
				]),
			}),
		)
		expect(rows.length).toBe(30)
	}
})

it('reads each committed replay equal to every sealed result', { timeout: 280_000, skip: MODE !== 'verify' }, async () => {
	const priced = parseJSON(await readFile(join(FOLDER, 'price.json'), 'utf8'))
	const counts = new Map(
		(isRecord(priced) && isArray(priced.rows) ? priced.rows : [])
			.filter(isRecord)
			.map((row) => [row.id, row.prompt]),
	)
	for (const part of PARTS) {
		const sealed = await readSealed(part)
		const bytes = await readFile(part.path)
		const text = bytes.toString('utf8')
		const replay = parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
		if (replay === undefined) throw new Error(`${part.path} holds no replay`)
		const raw: unknown = parseJSON(text)
		const rows = isRecord(raw) && isArray(raw.rows) ? raw.rows : []
		expect(replay.sources).toStrictEqual(sealed.map((entry) => entry.source))
		expect(rows.map((row) => (isRecord(row) ? row.id : undefined))).toStrictEqual(
			sealed.map((entry) => entry.scenario),
		)
		const unequal = sealed.filter((entry, index) => !isDeepStrictEqual(readHeld(rows[index]), readRaw(entry)))
		expect(unequal.map((entry) => entry.scenario)).toStrictEqual([])
		// The controls: one changed count, one changed log-probability, and one dropped entry of a row
		// must each compare unequal.
		const [first] = sealed
		const [row] = rows
		if (first === undefined || !isRecord(row) || !isArray(row.entries)) throw new Error(`${part.part} is empty`)
		const [head, ...tail] = row.entries
		const counted = { ...row, completion: Number(row.completion) + 1 }
		const moved = { ...row, entries: [String(head).replace(/=(\S+)/, (_, value) => `=${Number(value) - 1}`), ...tail] }
		const shortened = { ...row, entries: row.entries.slice(0, -1) }
		for (const planted of [counted, moved, shortened]) {
			expect(readHeld(planted)).not.toStrictEqual([undefined, undefined, undefined, undefined, undefined, undefined])
			expect(isDeepStrictEqual(readHeld(planted), readRaw(first))).toBe(false)
		}
		expect(isDeepStrictEqual(readHeld(row), readRaw(first))).toBe(true)
		const miscounts = replay.rows.flatMap((entry) =>
			counts.get(entry.id) === entry.prompt ? [] : [[entry.id, counts.get(entry.id), entry.prompt]],
		)
		console.log(
			JSON.stringify({
				part: part.part,
				matched: sealed.length - unequal.length,
				results: sealed.length,
				distinct: new Set(replay.sources.map((source) => source.result)).size,
				bytes: bytes.length,
				digest: createHash('sha256').update(bytes).digest('hex'),
				prompts: replay.rows.length - miscounts.length,
				miscounts,
				// From Ollama alone: each row's entries, its entries before the first merged one, and its
				// decisive entries among those.
				positions: replay.rows
					.filter((entry) => entry.entries.some((position) => position.top.length > 0))
					.map((entry) => {
						const clean = readStudyAgreementClean(entry)
						return [entry.id, entry.entries.length, clean.length, clean.filter(matchesStudyAgreementDecisive).length]
					}),
			}),
		)
		expect(miscounts).toStrictEqual([])
		expect(replay.rows.every((entry) => entry.status === 200 && isNumber(entry.prompt))).toBe(true)
	}
})
