// Renders the `presence` replay from its sealed results under tmp/studies/presence/, in the shape of
// tests/service/fixtures/penalty.json, and proves the replay equal to every sealed result. It writes
// nothing under tmp/studies. The projection is `s1-read`'s greedy projection
// (.orkestrel/learn/research/step1-read/replay.test.ts).
//   S1_MODE=render  writes tests/service/fixtures/presence.json; format it with oxfmt afterwards
//   S1_MODE=verify  reads the replay and compares each row with its result's raw members
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/replay.test.ts
import type { StudyAgreementEntry } from '../../../studies/generation/index.js'
import { createHash } from 'node:crypto'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { isArray, isRecord } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import {
	collectStudyEvidence,
	readStudyDeclaration,
	readStudyResult,
} from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	readStudyAgreementContinuation,
	renderStudyAgreementEntry,
} from '../../../studies/generation/index.js'
import {
	STUDY_QWEN35_IDENTITY,
	STUDY_QWEN35_PRESENCE,
	STUDY_QWEN35_PRESENCE_SEALS,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const REPLAY = join(ROOT, 'tests', 'service', 'fixtures', 'presence.json')
const ROWS = 38

async function readSealed() {
	const set = STUDY_QWEN35_PRESENCE
	const declaration = await readStudyDeclaration(ROOT, set)
	const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
	const results = join(ROOT, 'tmp', 'studies', set)
	const names = await readdir(results)
	const sources = []
	for (const trial of schedule) {
		const attempts = names.filter((name) => name === trial.id || name.startsWith(`${trial.id}-try`))
		const sealed = []
		// An attempt an ended ticket interrupted holds no readable sealed result; each is reported.
		for (const name of attempts) {
			try {
				const result = await readStudyResult(join(results, name))
				if (
					result.status === 'sealed' &&
					result.attempts.every((entry) => entry.failure === undefined)
				)
					sealed.push(result)
				else console.log(JSON.stringify({ incomplete: name, status: result.status }))
			} catch (error) {
				console.log(JSON.stringify({ incomplete: name, unread: String(error) }))
			}
		}
		const [result, ...others] = sealed
		if (result === undefined || others.length > 0)
			throw new Error(`${trial.scenario} holds ${sealed.length} sealed results`)
		const evidence = Object.values(await collectStudyEvidence(result)).flat()
		const identity = evidence.find((row) => row.event === 'identity')?.value
		const reply = evidence.find((row) => row.event === 'reply')?.value
		if (!isRecord(identity) || !isRecord(reply) || !isRecord(reply.body))
			throw new Error(`${trial.scenario} holds no identity or reply`)
		if (
			identity.version !== STUDY_QWEN35_IDENTITY.version ||
			identity.digest !== STUDY_QWEN35_IDENTITY.digest ||
			result.manifest.identity.fixtures !== STUDY_QWEN35_PRESENCE_SEALS.fixtures
		)
			throw new Error(`${trial.scenario} was recorded under another identity or seal`)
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

it('renders the replay', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	const sealed = await readSealed()
	const rows = sealed.map((entry) => projectRow(entry))
	const text = `${JSON.stringify({ version: '1', sources: sealed.map((entry) => entry.source), rows }, null, '\t')}\n`
	await writeFile(REPLAY, text, { flag: 'wx' })
	console.log(
		JSON.stringify({
			rows: rows.length,
			bytes: Buffer.byteLength(text),
			tokens: sealed.flatMap((entry) => readTokens(entry.body)).length,
			statuses: [...new Set(sealed.map((entry) => entry.status))],
			reasons: [...new Set(rows.map((row) => row.reason))],
			evaluatedOffEntries: sealed
				.filter((entry) => Number(entry.body.eval_count ?? 0) - readTokens(entry.body).length !== 0)
				.map((entry) => [entry.scenario, entry.body.eval_count, readTokens(entry.body).length]),
		}),
	)
	expect(rows).toHaveLength(ROWS)
})

it(
	'reads the replay equal to every sealed result',
	{ timeout: 280_000, skip: MODE !== 'verify' },
	async () => {
		const sealed = await readSealed()
		const text = await readFile(REPLAY, 'utf8')
		const replay = parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
		if (replay === undefined) throw new Error('The file holds no replay')
		const raw: unknown = JSON.parse(text)
		const rows = isRecord(raw) && isArray(raw.rows) ? raw.rows : []
		expect(sealed).toHaveLength(ROWS)
		expect(rows).toHaveLength(ROWS)
		expect(replay.sources).toStrictEqual(sealed.map((entry) => entry.source))
		expect(rows.map((row) => (isRecord(row) ? row.id : undefined))).toStrictEqual(
			sealed.map((entry) => entry.scenario),
		)
		const unequal = sealed.filter(
			(entry, index) => !isDeepStrictEqual(readHeld(rows[index]), readRaw(entry)),
		)
		expect(unequal.map((entry) => entry.scenario)).toStrictEqual([])
		// The controls: one changed count, and one changed log-probability, must compare unequal.
		const [first] = sealed
		const [row] = rows
		const parsed = replay.rows[0]
		const entry = parsed?.entries[0]
		if (first === undefined || !isRecord(row) || parsed === undefined || entry === undefined)
			throw new Error('The replay is empty')
		const counted = { ...row, completion: Number(row.completion) + 1 }
		expect(isDeepStrictEqual(readHeld(counted), readRaw(first))).toBe(false)
		const scored = {
			...parsed,
			entries: [{ ...entry, logprob: entry.logprob - 0.001 }, ...parsed.entries.slice(1)],
		}
		expect(isDeepStrictEqual(readHeld(scored), readRaw(first))).toBe(false)
		expect(isDeepStrictEqual(readHeld(row), readRaw(first))).toBe(true)
		console.log(
			JSON.stringify({
				matched: sealed.length - unequal.length,
				results: sealed.length,
				distinct: new Set(replay.sources.map((source) => source.result)).size,
				bytes: Buffer.byteLength(text),
				digest: createHash('sha256')
					.update(await readFile(REPLAY))
					.digest('hex'),
			}),
		)
	},
)
