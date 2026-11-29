// Renders claim 4's replay of the `addenda` supplement's `parse` rows, its main `thinking` rows and
// the joined reserve row addenda-013, from their sealed results under tmp/studies/addenda, and proves
// the committed replay equal to each. A copy of .orkestrel/learn/research/step1-read/replay.test.ts,
// narrowed to those rows: it filters the schedule before it reads a result, so it opens no other
// row's result. It writes nothing under tmp/studies.
//   S1_MODE=render  writes tests/service/fixtures/thinking.json; format it with oxfmt afterwards
//   S1_MODE=verify  reads the committed replay and compares each row with its result's raw members,
//                   its digest with the pin, and the pinned classes with the count journal's lines
//   S1_MODE=trial   renders the open row addenda-open-001 alone and reads learn's parse of it
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-think-read/replay.test.ts
import { createHash } from 'node:crypto'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import { collectStudyEvidence, readStudyDeclaration, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN35_ADDENDA,
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_IDENTITY,
	STUDY_QWEN35_THINKING_JOURNAL,
	STUDY_QWEN35_THINKING_REPLAY,
	classifyStudyQwen35Reply,
	collectStudyQwen35ParseMisses,
	findStudyQwen35Body,
	parseStudyQwen35Replay,
	parseStudyQwen35Reply,
	parseStudyQwen35Tokens,
	readStudyQwen35SetRequests,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const PATH = join(ROOT, 'tests', 'service', 'fixtures', 'thinking.json')
const JOURNAL = join(ROOT, 'tmp', 'units', 's1-addenda-13.jsonl')
const ROWS = [
	...Array.from({ length: 12 }, (_, index) => `addenda-${String(index + 1).padStart(3, '0')}`),
	'addenda-013',
]
const TRIAL = ['addenda-open-001']

async function readSealed(scenarios: readonly string[]) {
	const declaration = await readStudyDeclaration(ROOT, STUDY_QWEN35_ADDENDA)
	const schedule = buildStudySchedule(declaration.definition, declaration.scenarios).filter(
		(trial) => scenarios.includes(trial.scenario),
	)
	if (schedule.length !== scenarios.length)
		throw new Error(`The schedule holds ${schedule.length} of ${scenarios.length} scenarios`)
	const results = join(ROOT, 'tmp', 'studies', STUDY_QWEN35_ADDENDA)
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
		if (!isRecord(identity) || !isRecord(reply) || !isRecord(reply.body))
			throw new Error(`${trial.scenario} holds no identity or reply`)
		if (
			identity.version !== STUDY_QWEN35_IDENTITY.version ||
			identity.digest !== STUDY_QWEN35_IDENTITY.digest ||
			result.manifest.identity.fixtures !== STUDY_QWEN35_ADDENDA_SEALS.fixtures
		)
			throw new Error(`${trial.scenario} was recorded under another identity or seal`)
		console.log(JSON.stringify({ read: trial.scenario, trial: trial.id, result: result.manifest.id }))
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
	const message = isRecord(body.message) ? body.message : undefined
	if (message === undefined) throw new Error(`${id} holds no message`)
	const calls = (isArray(message.tool_calls) ? message.tool_calls : []).map((call) => {
		const target = isRecord(call) ? call.function : undefined
		if (!isRecord(target)) throw new Error(`${id} holds a malformed call`)
		return { name: String(target.name), arguments: target.arguments }
	})
	return {
		id,
		status,
		prompt: Number(body.prompt_eval_count),
		completion: Number(body.eval_count),
		reason: String(body.done_reason),
		message: {
			thinking: isString(message.thinking) ? message.thinking : '',
			content: String(message.content),
			calls,
		},
		tokens: readTokens(body).map((token) => String(token.token)),
	}
}

// Reads, directly from the raw reply, the members a replay row must hold.
function readRaw(entry: Sealed): unknown {
	const { body, status } = entry
	const message = isRecord(body.message) ? body.message : {}
	return [
		status,
		body.prompt_eval_count,
		body.eval_count,
		body.done_reason,
		message.thinking ?? '',
		message.content,
		(isArray(message.tool_calls) ? message.tool_calls : []).map((call) => {
			const target = isRecord(call) && isRecord(call.function) ? call.function : {}
			return [target.name, target.arguments]
		}),
		readTokens(body).map((token) => token.token),
	]
}

function readHeld(row: unknown): unknown {
	const parsed = parseStudyQwen35Reply(row)
	return [
		parsed?.status,
		parsed?.prompt,
		parsed?.completion,
		parsed?.reason,
		parsed?.message.thinking,
		parsed?.message.content,
		parsed?.message.calls.map((call) => [call.name, call.arguments]),
		parsed?.tokens,
	]
}

it('renders the replay', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	const sealed = await readSealed(ROWS)
	const rows = sealed.map((entry) => projectRow(entry))
	const text = `${JSON.stringify({ version: '1', sources: sealed.map((entry) => entry.source), rows }, null, '\t')}\n`
	await writeFile(PATH, text)
	const tokens = sealed.flatMap((entry) => readTokens(entry.body))
	console.log(
		JSON.stringify({
			rows: rows.length,
			bytes: Buffer.byteLength(text),
			tokens: tokens.length,
			replacements: text.split(String.fromCodePoint(0xfffd)).length - 1,
			callIndexOffPosition: sealed.flatMap((entry) => {
				const message = isRecord(entry.body.message) ? entry.body.message : {}
				return (isArray(message.tool_calls) ? message.tool_calls : []).filter(
					(call, position) =>
						!isRecord(call) || !isRecord(call.function) || call.function.index !== position,
				)
			}).length,
			messageKeys: [
				...new Set(
					sealed.flatMap((entry) =>
						isRecord(entry.body.message) ? Object.keys(entry.body.message) : [],
					),
				),
			],
			evaluatedOffEntries: sealed
				.filter(
					(entry) => Number(entry.body.eval_count ?? 0) - readTokens(entry.body).length !== 0,
				)
				.map((entry) => [entry.scenario, entry.body.eval_count, readTokens(entry.body).length]),
		}),
	)
	expect(rows.length).toBe(ROWS.length)
})

it('reads the committed replay equal to every sealed result', { timeout: 280_000, skip: MODE !== 'verify' }, async () => {
	const sealed = await readSealed(ROWS)
	const bytes = await readFile(PATH)
	const text = bytes.toString('utf8')
	const replay = parseStudyQwen35Replay(text, parseStudyQwen35Reply)
	if (replay === undefined) throw new Error('The file holds no replay')
	const raw: unknown = JSON.parse(text)
	const rows = isRecord(raw) && isArray(raw.rows) ? raw.rows : []
	expect(replay.sources).toStrictEqual(sealed.map((entry) => entry.source))
	expect(rows.map((row) => (isRecord(row) ? row.id : undefined))).toStrictEqual(
		sealed.map((entry) => entry.scenario),
	)
	const unequal = sealed.filter(
		(entry, index) => !isDeepStrictEqual(readHeld(rows[index]), readRaw(entry)),
	)
	expect(unequal.map((entry) => entry.scenario)).toStrictEqual([])
	// The controls: one changed value of one row must compare unequal, for a count and for a token.
	const [first] = sealed
	const [row] = rows
	if (first === undefined || !isRecord(row) || !isArray(row.tokens))
		throw new Error('The replay is empty')
	const counted = { ...row, completion: Number(row.completion) + 1 }
	const shortened = { ...row, tokens: row.tokens.slice(0, -1) }
	expect(isDeepStrictEqual(readHeld(counted), readRaw(first))).toBe(false)
	expect(isDeepStrictEqual(readHeld(shortened), readRaw(first))).toBe(false)
	expect(isDeepStrictEqual(readHeld(row), readRaw(first))).toBe(true)
	const digest = createHash('sha256').update(bytes).digest('hex')
	console.log(
		JSON.stringify({
			matched: sealed.length - unequal.length,
			results: sealed.length,
			distinct: new Set(replay.sources.map((source) => source.result)).size,
			bytes: bytes.length,
			digest,
		}),
	)
	expect(STUDY_QWEN35_THINKING_REPLAY.path).toBe(PATH)
	expect(digest).toBe(STUDY_QWEN35_THINKING_REPLAY.digest)
	// The pinned classes against the count journal's own lines, read as text and not computed again.
	const lines = (await readFile(JOURNAL, 'utf8')).split(/\r\n|\n/).filter((line) => line !== '')
	const values = lines.map((line) => parseJSON(line))
	const counts = values.filter(isArray).filter((value) => value[2] !== 'chat')
	const floor = values.filter(isRecord).map((value) => value.thinkingFloor).find(isRecord)
	if (floor === undefined || !isArray(floor.replies) || !isArray(floor.joined))
		throw new Error('The journal holds no thinking floor')
	const classes = new Map(counts.map((value) => [String(value[0]), String(value[2])]))
	const parsed = [
		...counts.filter((value) => value[1] === 'main').map((value) => String(value[0])),
		...floor.joined.filter(isString),
	]
	const expected = Object.fromEntries([
		...parsed.map((id) => [id, classes.get(id)]),
		...floor.replies.filter(isString).map((id) => [id, 'thinking']),
	])
	expect(parsed).toStrictEqual(sealed.map((entry) => entry.scenario))
	expect(floor.floor).toSatisfy(isNumber)
	expect(STUDY_QWEN35_THINKING_JOURNAL).toStrictEqual(expected)
	console.log(JSON.stringify({ journal: expected, floor: floor.floor, held: floor.held }))
})

it('reads the open row through the parse cases', { timeout: 280_000, skip: MODE !== 'trial' }, async () => {
	const [sealed] = await readSealed(TRIAL)
	if (sealed === undefined) throw new Error('The open row holds no result')
	const row = parseStudyQwen35Reply(projectRow(sealed))
	if (row === undefined) throw new Error('The open row does not parse as a replay row')
	expect(isDeepStrictEqual(readHeld(row), readRaw(sealed))).toBe(true)
	const requests = (await readStudyQwen35SetRequests(STUDY_QWEN35_ADDENDA)).filter((request) =>
		TRIAL.includes(request.scenario),
	)
	const body = findStudyQwen35Body(requests, row.id)
	const learned = parseStudyQwen35Tokens(body, row.tokens)
	const misses = collectStudyQwen35ParseMisses(requests, [row], TRIAL)
	// The controls: Ollama's message with one character added must read as a miss, in either member.
	const planted = [
		{ ...row, message: { ...row.message, thinking: `${row.message.thinking} ` } },
		{ ...row, message: { ...row.message, content: `${row.message.content} ` } },
	].map((entry) => collectStudyQwen35ParseMisses(requests, [entry], TRIAL).length)
	console.log(
		JSON.stringify({
			scenario: row.id,
			status: row.status,
			reason: row.reason,
			class: classifyStudyQwen35Reply(row, body.think),
			tokens: row.tokens.length,
			ollama: {
				thinking: row.message.thinking.length,
				content: row.message.content.length,
				calls: row.message.calls.length,
			},
			learned:
				'refused' in learned
					? learned
					: {
							thinking: learned.thinking.length,
							content: learned.content.length,
							calls: learned.calls.length,
						},
			misses: misses.length,
			planted,
		}),
	)
	expect(planted).toEqual([1, 1])
	expect(misses).toEqual([])
})
