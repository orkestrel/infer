// Renders the renders, replies, draft, and penalty replays from their sealed results under
// tmp/studies/, and proves each committed replay equal to every sealed result. It writes nothing
// under tmp/studies.
//   S1_MODE=render  writes tests/service/fixtures/<set>.json; format them with oxfmt afterwards
//   S1_MODE=verify  reads the committed replays and compares each row with its result's raw members
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-read/replay.test.ts
import type { StudyAgreementEntry } from '../../../studies/generation/index.js'
import { createHash } from 'node:crypto'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { isArray, isNumber, isRecord, isString } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import { collectStudyEvidence, readStudyDeclaration, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	readStudyAgreementContinuation,
	renderStudyAgreementEntry,
} from '../../../studies/generation/index.js'
import {
	STUDY_QWEN35_IDENTITY,
	STUDY_QWEN35_REPLAYS,
	STUDY_QWEN35_SEALS,
	parseStudyQwen35Greedy,
	parseStudyQwen35Render,
	parseStudyQwen35Reply,
	parseStudyQwen35Replay,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const SETS = ['renders', 'replies', 'draft', 'penalty'] as const

async function readSealed(set: string) {
	const declaration = await readStudyDeclaration(ROOT, set)
	const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
	const results = join(ROOT, 'tmp', 'studies', set)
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
			throw new Error(`${set} ${trial.scenario} holds ${sealed.length} sealed results`)
		const evidence = Object.values(await collectStudyEvidence(result)).flat()
		const identity = evidence.find((row) => row.event === 'identity')?.value
		const reply = evidence.find((row) => row.event === 'reply')?.value
		const draft = evidence.find((row) => row.event === 'draft')?.value
		if (!isRecord(identity) || !isRecord(reply) || !isRecord(reply.body))
			throw new Error(`${trial.scenario} holds no identity or reply`)
		if (
			identity.version !== STUDY_QWEN35_IDENTITY.version ||
			identity.digest !== STUDY_QWEN35_IDENTITY.digest ||
			result.manifest.identity.fixtures !== STUDY_QWEN35_SEALS[set]?.fixtures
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
			lines: isRecord(draft) && isArray(draft.lines) ? draft.lines.filter(isRecord) : [],
		})
	}
	return sources.toSorted((a, b) => a.scenario.localeCompare(b.scenario))
}

type Sealed = Awaited<ReturnType<typeof readSealed>>[number]

function readTokens(body: Readonly<Record<string, unknown>>) {
	return (isArray(body.logprobs) ? body.logprobs : []).filter(isRecord)
}

function projectRow(set: string, entry: Sealed) {
	const { scenario: id, status, body } = entry
	if (set === 'renders') {
		const debug = body._debug_info
		if (!isRecord(debug) || !isString(debug.rendered_template))
			throw new Error(`${id} holds no rendered template`)
		return { id, status, prompt: debug.rendered_template }
	}
	const counts = {
		prompt: Number(body.prompt_eval_count),
		completion: Number(body.eval_count),
		reason: String(body.done_reason),
	}
	if (set === 'replies') {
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
			...counts,
			message: {
				thinking: isString(message.thinking) ? message.thinking : '',
				content: String(message.content),
				calls,
			},
			tokens: readTokens(body).map((token) => String(token.token)),
		}
	}
	const continuation = readStudyAgreementContinuation(body)
	return {
		id,
		status,
		...counts,
		entries: continuation.entries.map((position) => renderStudyAgreementEntry(position)),
		drafts: entry.lines.map((line) => ({
			accepted: Number(line.accepted),
			generated: Number(line.generated),
			line: String(line.line),
		})),
	}
}

// Reads, directly from the raw reply, the members a replay row must hold.
function readRaw(set: string, entry: Sealed): unknown {
	const { body, status } = entry
	if (set === 'renders')
		return [status, isRecord(body._debug_info) ? body._debug_info.rendered_template : undefined]
	const counts = [status, body.prompt_eval_count, body.eval_count, body.done_reason]
	if (set === 'replies') {
		const message = isRecord(body.message) ? body.message : {}
		return [
			...counts,
			message.thinking ?? '',
			message.content,
			(isArray(message.tool_calls) ? message.tool_calls : []).map((call) => {
				const target = isRecord(call) && isRecord(call.function) ? call.function : {}
				return [target.name, target.arguments]
			}),
			readTokens(body).map((token) => token.token),
		]
	}
	return [
		...counts,
		readTokens(body).map((token) => [
			token.bytes ?? [],
			token.logprob,
			(isArray(token.top_logprobs) ? token.top_logprobs : [])
				.filter(isRecord)
				.map((choice) => [choice.bytes ?? [], choice.logprob]),
		]),
		entry.lines.map((line) => [line.accepted, line.generated, line.line]),
	]
}

function readHeld(set: string, row: unknown): unknown {
	if (set === 'renders') {
		const parsed = parseStudyQwen35Render(row)
		return [parsed?.status, parsed?.prompt]
	}
	if (set === 'replies') {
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
		parsed?.drafts.map((line) => [line.accepted, line.generated, line.line]),
	]
}

function parseSet(set: string, text: string) {
	if (set === 'renders') return parseStudyQwen35Replay(text, parseStudyQwen35Render)
	if (set === 'replies') return parseStudyQwen35Replay(text, parseStudyQwen35Reply)
	return parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
}

it('renders each replay', { timeout: 280_000, skip: MODE !== 'render' }, async () => {
	for (const set of SETS) {
		const sealed = await readSealed(set)
		const rows = sealed.map((entry) => projectRow(set, entry))
		const text = `${JSON.stringify({ version: '1', sources: sealed.map((entry) => entry.source), rows }, null, '\t')}\n`
		await writeFile(STUDY_QWEN35_REPLAYS[set].path, text)
		const tokens = sealed.flatMap((entry) => readTokens(entry.body))
		console.log(
			JSON.stringify({
				set,
				rows: rows.length,
				bytes: Buffer.byteLength(text),
				tokens: tokens.length,
				tokensWhoseBytesDiffer: tokens.filter(
					(token) =>
						isArray(token.bytes) &&
						Buffer.from(token.bytes.filter(isNumber)).toString('utf8') !== token.token,
				).length,
				mergedEntries: tokens.filter(
					(token) =>
						isArray(token.top_logprobs) &&
						isRecord(token.top_logprobs[0]) &&
						JSON.stringify(token.top_logprobs[0].bytes) !== JSON.stringify(token.bytes),
				).length,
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
				evaluatedOffEntries: sealed.filter(
					(entry) => Number(entry.body.eval_count ?? 0) - readTokens(entry.body).length !== 0,
				).map((entry) => [entry.scenario, entry.body.eval_count, readTokens(entry.body).length]),
			}),
		)
		expect(rows.length).toBeGreaterThan(0)
	}
})

it('reads each committed replay equal to every sealed result', { timeout: 280_000, skip: MODE !== 'verify' }, async () => {
	for (const set of SETS) {
		const sealed = await readSealed(set)
		const text = await readFile(STUDY_QWEN35_REPLAYS[set].path, 'utf8')
		const replay = parseSet(set, text)
		if (replay === undefined) throw new Error(`${set} holds no replay`)
		const raw: unknown = JSON.parse(text)
		const rows = isRecord(raw) && isArray(raw.rows) ? raw.rows : []
		expect(replay.sources).toStrictEqual(sealed.map((entry) => entry.source))
		expect(rows.map((row) => (isRecord(row) ? row.id : undefined))).toStrictEqual(
			sealed.map((entry) => entry.scenario),
		)
		const unequal = sealed.filter(
			(entry, index) => !isDeepStrictEqual(readHeld(set, rows[index]), readRaw(set, entry)),
		)
		expect(unequal.map((entry) => entry.scenario)).toStrictEqual([])
		// The control: one changed value of one row must compare unequal.
		const [first] = sealed
		const [row] = rows
		if (first === undefined || !isRecord(row)) throw new Error(`${set} is empty`)
		const changed =
			set === 'renders'
				? { ...row, prompt: `${String(row.prompt)} ` }
				: { ...row, completion: Number(row.completion) + 1 }
		expect(isDeepStrictEqual(readHeld(set, changed), readRaw(set, first))).toBe(false)
		expect(isDeepStrictEqual(readHeld(set, row), readRaw(set, first))).toBe(true)
		console.log(
			JSON.stringify({
				set,
				matched: sealed.length - unequal.length,
				results: sealed.length,
				distinct: new Set(replay.sources.map((source) => source.result)).size,
				bytes: Buffer.byteLength(text),
				digest: createHash('sha256').update(await readFile(STUDY_QWEN35_REPLAYS[set].path)).digest('hex'),
			}),
		)
	}
})
