// Records Ollama's reply to each request of claim 5's alternatives recording, which generate.test.ts
// writes under tmp/studies/s1-gen-read/requests/, and renders the replies as
// tests/service/fixtures/alternatives.json. It scores nothing: it opens no sealed replay, compares no
// reply with one, and classes no position.
//   S1_MODE=rehearse  runs the recording loop and the rendering against a loopback fixture server in
//                     the daemon's place, with its refusal controls
//   S1_MODE=record    one resumable ticket: serves the s1-sets store with one dedicated CPU-only daemon
//                     on port 11453, reads its identity, and sends each request that holds no recorded
//                     reply to /api/chat, one reply each, the body's bytes as its file holds them, the
//                     model's placement read after each reply. A reply that lists no alternatives stops
//                     the run at once. It starts no request its budget cannot hold. S1_TICKET names the
//                     ticket's record.
//   S1_MODE=render    writes the fixture from the recorded replies; format it with oxfmt afterwards
//   S1_MODE=verify    reads the fixture and compares each row with its recorded reply's raw members,
//                     with planted controls, and prints the fixture's SHA-256 and size
// A recorded reply is kept under tmp/studies/s1-gen-read/replies/<row>.json with the reply's raw text.
// A request that gets no 200 reply of the expected shape is kept under failures/, and a row that holds
// two stops the run.
// Run from learn's root through the execution lane, STUDY_OLLAMA naming the binary:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-gen-read/record.test.ts
// It imports ../s1-sets/serve.ts, tracked at .orkestrel/learn/research/step1-sets/serve.ts.
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { text as readText } from 'node:stream/consumers'
import { isDeepStrictEqual } from 'node:util'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { createLoopback } from '@orkestrel/test/server'
import { expect, it } from 'vitest'
import {
	extractStudyGenerationPlacement,
	matchesStudyGenerationPlacement,
	readStudyAgreementContinuation,
	renderStudyAgreementEntry,
} from '../../../studies/generation/index.ts'
import {
	STUDY_QWEN35_IDENTITY,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyPort,
	readStudyQwen35Profile,
} from '../../../tests/setupStudy.ts'
import { MODEL, ORIGIN, PORT, serveStore, stopStore } from '../s1-sets/serve.ts'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const TICKET = process.env.S1_TICKET ?? ''
const OUTPUT = join(ROOT, 'tmp', 'studies', 's1-gen-read')
const REHEARSAL = join(OUTPUT, 'rehearsal')
const FIXTURE = join(ROOT, 'tests', 'service', 'fixtures', 'alternatives.json')
const MANIFEST_DIGEST = '6eeb21c5e06f48b09698ac8354115c59ef1c215dadb95d77ed009a4a15afc462'
const COUNT = 16
// The request that opens the recording, a small one, so its reply answers early whether the chat route
// lists alternatives; then the row whose image prepares at 4,080 tokens; then the rest.
const OPENING = ['images-033', 'images-036']
// The room, in milliseconds, a request needs before it starts: the recording of 2026-11-29 read 69 s
// of model time for one raw row of the large image, and under 10 s for every other image row.
const LARGE = 'images-036'
const LARGE_ROOM = 150_000
const ROOM = 40_000
const BUDGET = 250_000

interface Request {
	readonly row: string
	readonly digest: string
	readonly body: string
}

interface Identity {
	readonly version: string
	readonly digest: string
}

// What the rehearsal's fixture server answers: the reported video memory, the chat route's status,
// and whether its reply lists alternatives.
interface Behaviour {
	readonly vram: number
	readonly status: number
	readonly alternatives: boolean
}

function computeDigest(bytes: Uint8Array | string): string {
	return createHash('sha256').update(bytes).digest('hex')
}

// Reads the manifest and every request file, and refuses a digest that differs.
async function readRequests(): Promise<readonly Request[]> {
	const manifestBytes = await readFile(join(OUTPUT, 'manifest.json'))
	if (computeDigest(manifestBytes) !== MANIFEST_DIGEST)
		throw new Error('The manifest has another digest')
	const manifest = parseJSON(manifestBytes.toString('utf8'))
	if (!isRecord(manifest) || !isArray(manifest.requests))
		throw new Error('The manifest holds no requests')
	const requests: Request[] = []
	for (const entry of manifest.requests) {
		if (
			!isRecord(entry) ||
			!isString(entry.row) ||
			!isString(entry.route) ||
			!isString(entry.request)
		)
			throw new Error('The manifest holds a malformed request')
		const bytes = await readFile(join(OUTPUT, 'requests', `${entry.row}.json`))
		if (computeDigest(bytes) !== entry.request) throw new Error(`${entry.row} has another digest`)
		const body = bytes.toString('utf8')
		const parsed = parseJSON(body)
		if (
			entry.route !== '/api/chat' ||
			!isRecord(parsed) ||
			parsed.model !== MODEL ||
			parsed.stream !== false ||
			parsed.top_logprobs !== 5
		)
			throw new Error(`${entry.row} names another route or model, streams, or asks otherwise`)
		requests.push({ row: entry.row, digest: entry.request, body })
	}
	const listed = (await readdir(join(OUTPUT, 'requests'))).toSorted()
	expect(listed).toStrictEqual(requests.map((request) => `${request.row}.json`).toSorted())
	expect(requests.length).toBe(COUNT)
	const opening = OPENING.flatMap((row) => requests.filter((request) => request.row === row))
	expect(opening.length).toBe(OPENING.length)
	return [...opening, ...requests.filter((request) => !OPENING.includes(request.row))]
}

async function readJSON(origin: string, path: string): Promise<unknown> {
	const response = await fetch(new URL(path, origin), { signal: AbortSignal.timeout(30_000) })
	if (!response.ok) throw new Error(`${path} answered ${response.status}`)
	return parseJSON(await response.text())
}

// Reads the daemon's version and the model's inventory digest, and refuses either when it differs.
async function readIdentity(origin: string, expected: Identity): Promise<Identity> {
	const version = await readJSON(origin, '/api/version')
	const tags = await readJSON(origin, '/api/tags')
	const listed = (isRecord(tags) && isArray(tags.models) ? tags.models : [])
		.filter(isRecord)
		.find((model) => model.name === MODEL)
	const read = {
		version: isRecord(version) && isString(version.version) ? version.version : '',
		digest: isString(listed?.digest) ? listed.digest : '',
	}
	if (read.version !== expected.version || read.digest !== expected.digest)
		throw new Error(`The daemon reads another identity: ${JSON.stringify(read)}`)
	return read
}

async function countFailures(folder: string, row: string): Promise<number> {
	const names = await readdir(join(folder, 'failures'))
	return names.filter((name) => name.startsWith(`${row}.`) && name.endsWith('.json')).length
}

// Writes a file whole: a ticket cut during the write leaves no recorded reply.
async function writeWhole(path: string, content: string): Promise<void> {
	await writeFile(`${path}.partial`, content)
	await rename(`${path}.partial`, path)
}

// Posts one request's body and reads the reply: its status, its text, why it is no recorded reply,
// empty when it is one, and whether any of its positions lists alternatives.
async function postRequest(origin: string, body: string, signal: AbortSignal) {
	try {
		const response = await fetch(new URL('/api/chat', origin), {
			method: 'POST',
			headers: { 'content-type': 'application/json' },
			body,
			signal,
		})
		const status = response.status
		const reply = await response.text()
		if (status !== 200)
			return { status, reply, fault: `The daemon answered ${status}`, listed: false }
		const continuation = readStudyAgreementContinuation(parseJSON(reply))
		const listed = continuation.entries.some((entry) => entry.top.length > 0)
		return { status, reply, fault: '', listed }
	} catch (error) {
		const fault = error instanceof Error ? `${error.name}: ${error.message}` : String(error)
		return { status: 0, reply: '', fault, listed: false }
	}
}

// Sends one request and keeps its reply, or its failure. Returns whether a reply was recorded.
async function sendRequest(origin: string, folder: string, request: Request, signal: AbortSignal) {
	const date = new Date().toISOString()
	const began = performance.now()
	const { status, reply, fault, listed } = await postRequest(origin, request.body, signal)
	const seconds = Math.round(performance.now() - began) / 1000
	const held = { row: request.row, request: request.digest, date, status, seconds, reply }
	if (fault !== '') {
		const attempt = (await countFailures(folder, request.row)) + 1
		await writeWhole(
			join(folder, 'failures', `${request.row}.${attempt}.json`),
			`${JSON.stringify({ ...held, fault })}\n`,
		)
		console.log(JSON.stringify({ row: request.row, status, seconds, fault }))
		return { recorded: false, seconds }
	}
	if (!listed) {
		await writeWhole(join(folder, 'unlisted', `${request.row}.json`), `${JSON.stringify(held)}\n`)
		throw new Error(`${request.row} holds a reply with no alternatives: the No reading row`)
	}
	await writeWhole(join(folder, 'replies', `${request.row}.json`), `${JSON.stringify(held)}\n`)
	return { recorded: true, seconds }
}

// Sends a request until its reply is recorded, or until the budget cannot hold it, which returns
// undefined. A row that holds two failures stops the run.
async function recordRequest(
	origin: string,
	folder: string,
	request: Request,
	began: number,
): Promise<number | undefined> {
	if ((await countFailures(folder, request.row)) >= 2)
		throw new Error(`${request.row} failed twice`)
	const left = BUDGET - (performance.now() - began)
	if (left < (request.row === LARGE ? LARGE_ROOM : ROOM)) return undefined
	const result = await sendRequest(origin, folder, request, AbortSignal.timeout(Math.floor(left)))
	return result.recorded ? result.seconds : recordRequest(origin, folder, request, began)
}

// Sends each pending request within the budget, reading the model's placement after each reply.
async function recordPending(
	origin: string,
	folder: string,
	requests: readonly Request[],
	began: number,
) {
	await mkdir(join(folder, 'replies'), { recursive: true })
	await mkdir(join(folder, 'failures'), { recursive: true })
	await mkdir(join(folder, 'unlisted'), { recursive: true })
	const pending = requests.filter(
		(request) => !existsSync(join(folder, 'replies', `${request.row}.json`)),
	)
	const sent: Array<Readonly<{ row: string; seconds: number; vram: readonly unknown[] }>> = []
	for (const request of pending) {
		const seconds = await recordRequest(origin, folder, request, began)
		if (seconds === undefined) break
		const placements = extractStudyGenerationPlacement(await readJSON(origin, '/api/ps'))
		if (!matchesStudyGenerationPlacement(placements, MODEL)) {
			// The reply came from a daemon that is not on the CPU alone, so it is not kept.
			await rm(join(folder, 'replies', `${request.row}.json`))
			throw new Error(`The model is not on the CPU alone: ${JSON.stringify(placements)}`)
		}
		const vram = placements.map((placement) => placement.vram)
		sent.push({ row: request.row, seconds, vram })
		console.log(JSON.stringify({ row: request.row, seconds, vram, alternatives: 'listed' }))
	}
	return {
		pending: pending.length,
		recorded: sent.length,
		left: pending.length - sent.length,
		sent,
	}
}

async function readReplies(folder: string, requests: readonly Request[]) {
	const rows = []
	for (const request of requests.toSorted((a, b) => (a.row < b.row ? -1 : 1))) {
		const held = parseJSON(await readFile(join(folder, 'replies', `${request.row}.json`), 'utf8'))
		if (
			!isRecord(held) ||
			held.row !== request.row ||
			held.request !== request.digest ||
			held.status !== 200 ||
			!isString(held.date) ||
			!isString(held.reply) ||
			!isNumber(held.seconds)
		)
			throw new Error(`${request.row} holds no recorded reply of its request`)
		const body = parseJSON(held.reply)
		if (!isRecord(body)) throw new Error(`${request.row} holds a reply that is no object`)
		rows.push({
			id: request.row,
			status: held.status,
			body,
			// A row has no sealed Study result: `result` names the reply's text and `seal` the request's
			// bytes, each by its SHA-256.
			source: {
				scenario: request.row,
				result: computeDigest(held.reply),
				seal: request.digest,
				date: held.date,
			},
		})
	}
	return rows
}

async function renderFixture(folder: string, requests: readonly Request[], path: string) {
	const replies = await readReplies(folder, requests)
	const rows = replies.map(({ id, status, body }) => {
		const continuation = readStudyAgreementContinuation(body)
		return {
			id,
			status,
			prompt: Number(body.prompt_eval_count),
			completion: Number(body.eval_count),
			reason: String(body.done_reason),
			entries: continuation.entries.map((entry) => renderStudyAgreementEntry(entry)),
			drafts: [],
		}
	})
	const sources = replies.map((reply) => reply.source)
	await writeFile(path, `${JSON.stringify({ version: '1', sources, rows }, null, '\t')}\n`)
	return rows.length
}

// The members a fixture row must hold, read directly from the raw reply.
function readRaw(status: number, body: Readonly<Record<string, unknown>>): unknown {
	return [
		status,
		body.prompt_eval_count,
		body.eval_count,
		body.done_reason,
		(isArray(body.logprobs) ? body.logprobs : [])
			.filter(isRecord)
			.map((token) => [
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
	if (parsed === undefined) return undefined
	return [
		parsed.status,
		parsed.prompt,
		parsed.completion,
		parsed.reason,
		parsed.entries.map((entry) => [
			entry.bytes,
			entry.logprob,
			entry.top.map((choice) => [choice.bytes, choice.logprob]),
		]),
		parsed.drafts,
	]
}

async function verifyFixture(folder: string, requests: readonly Request[], path: string) {
	const replies = await readReplies(folder, requests)
	const bytes = await readFile(path)
	const content = bytes.toString('utf8')
	const replay = parseStudyQwen35Replay(content, parseStudyQwen35Greedy)
	if (replay === undefined) throw new Error(`${path} holds no replay`)
	const value = parseJSON(content)
	const rows = isRecord(value) && isArray(value.rows) ? value.rows : []
	expect(replay.sources).toStrictEqual(replies.map((reply) => reply.source))
	expect(replay.rows.map((row) => row.id)).toStrictEqual(replies.map((reply) => reply.id))
	const unequal = replies.filter(
		(reply, index) => !isDeepStrictEqual(readHeld(rows[index]), readRaw(reply.status, reply.body)),
	)
	expect(unequal.map((reply) => reply.id)).toStrictEqual([])
	// The controls: a changed completion count, a changed log-probability of an emitted token and of
	// its last alternative, and a dropped entry of a row must each compare unequal.
	const [first] = replies
	const [row] = rows
	if (first === undefined || !isRecord(row) || !isArray(row.entries))
		throw new Error('The fixture is empty')
	const [head, ...tail] = row.entries
	const planted = [
		{ ...row, completion: Number(row.completion) + 1 },
		{
			...row,
			entries: [
				String(head).replace(/=(\S+)/, (_, held: string) => `=${Number(held) - 1}`),
				...tail,
			],
		},
		{
			...row,
			entries: [
				String(head).replace(/=([^= ]+)$/, (_, held: string) => `=${Number(held) - 1}`),
				...tail,
			],
		},
		{ ...row, entries: row.entries.slice(0, -1) },
	]
	for (const changed of planted) {
		expect(readHeld(changed)).toBeDefined()
		expect(isDeepStrictEqual(readHeld(changed), readRaw(first.status, first.body))).toBe(false)
	}
	return {
		rows: replay.rows.length,
		equal: replies.length - unequal.length,
		controls: planted.length,
		bytes: bytes.length,
		digest: computeDigest(bytes),
	}
}

// Serves the routes the recording reads, in the daemon's place, and appends each chat request's digest.
async function serveFixture(behaviour: Behaviour, received: string[]) {
	const entry = {
		bytes: [97],
		logprob: -0.25,
		...(behaviour.alternatives
			? {
					top_logprobs: [
						{ bytes: [97], logprob: -0.25 },
						{ bytes: [98], logprob: -1.5 },
					],
				}
			: {}),
	}
	const server = createServer((incoming, outgoing) => {
		void readText(incoming).then((body) => {
			const path = incoming.url
			if (path === '/api/chat') received.push(computeDigest(body))
			const answer =
				path === '/api/version'
					? { version: STUDY_QWEN35_IDENTITY.version }
					: path === '/api/tags'
						? { models: [{ name: MODEL, digest: STUDY_QWEN35_IDENTITY.digest }] }
						: path === '/api/ps'
							? { models: [{ name: MODEL, size_vram: behaviour.vram }] }
							: { prompt_eval_count: 7, eval_count: 1, done_reason: 'length', logprobs: [entry] }
			outgoing.writeHead(path === '/api/chat' ? behaviour.status : 200)
			outgoing.end(JSON.stringify(answer))
		})
	})
	return createLoopback(server)
}

it(
	'rehearses the recording against a fixture server',
	{ timeout: 120_000, skip: MODE !== 'rehearse' },
	async () => {
		const requests = await readRequests()
		await rm(REHEARSAL, { recursive: true, force: true })
		const served = { vram: 0, status: 200, alternatives: true }
		const received: string[] = []
		const loopback = await serveFixture(served, received)
		try {
			const origin = `http://127.0.0.1:${loopback.port}`
			await readIdentity(origin, STUDY_QWEN35_IDENTITY)
			await expect(
				readIdentity(origin, { ...STUDY_QWEN35_IDENTITY, version: '0.0.0' }),
			).rejects.toThrow('another identity')
			await expect(readIdentity(origin, { ...STUDY_QWEN35_IDENTITY, digest: '0' })).rejects.toThrow(
				'another identity',
			)
			const first = await recordPending(origin, REHEARSAL, requests, performance.now())
			expect([first.recorded, first.left]).toStrictEqual([COUNT, 0])
			expect(received).toStrictEqual(requests.map((request) => computeDigest(request.body)))
			const again = await recordPending(origin, REHEARSAL, requests, performance.now())
			expect([again.pending, received.length]).toStrictEqual([0, COUNT])
			const path = join(REHEARSAL, 'alternatives.json')
			expect(await renderFixture(REHEARSAL, requests, path)).toBe(COUNT)
			console.log(JSON.stringify(await verifyFixture(REHEARSAL, requests, path)))
			// A spent budget starts nothing.
			const spent = await recordPending(
				origin,
				join(REHEARSAL, 'spent'),
				requests,
				performance.now() - BUDGET,
			)
			expect([spent.recorded, spent.left, received.length]).toStrictEqual([0, COUNT, COUNT])
		} finally {
			await loopback.destroy()
		}
		const controls = [
			{
				folder: 'failing',
				behaviour: { ...served, status: 500 },
				refusal: 'failed twice',
				sent: 2,
			},
			{
				folder: 'placed',
				behaviour: { ...served, vram: 1 },
				refusal: 'not on the CPU alone',
				sent: 1,
			},
			{
				folder: 'bare',
				behaviour: { ...served, alternatives: false },
				refusal: 'no alternatives',
				sent: 1,
			},
		]
		for (const control of controls) {
			const asked: string[] = []
			const fixture = await serveFixture(control.behaviour, asked)
			try {
				const folder = join(REHEARSAL, control.folder)
				await expect(
					recordPending(`http://127.0.0.1:${fixture.port}`, folder, requests, performance.now()),
				).rejects.toThrow(control.refusal)
				expect(asked.length).toBe(control.sent)
				expect(await readdir(join(folder, 'replies'))).toStrictEqual([])
				console.log(JSON.stringify({ control: control.folder, refused: control.refusal }))
			} finally {
				await fixture.destroy()
			}
		}
	},
)

it(
	'records pending requests within the ticket’s budget',
	{ timeout: 285_000, skip: MODE !== 'record' },
	async () => {
		const began = performance.now()
		expect(TICKET).not.toBe('')
		const requests = await readRequests()
		const profile = await readStudyQwen35Profile()
		const expected = {
			version: STUDY_QWEN35_IDENTITY.version,
			digest: String(profile.provider?.digest.model),
		}
		expect(expected.digest).toBe(STUDY_QWEN35_IDENTITY.digest)
		expect([profile.provider?.url, profile.provider?.model]).toStrictEqual([ORIGIN, MODEL])
		await mkdir(join(OUTPUT, 'tickets'), { recursive: true })
		expect(await readStudyPort(PORT)).toBe(true)
		const daemon = await serveStore(join(OUTPUT, 'daemon.log'))
		// Each holds one reading once it is taken, so a ticket that throws still writes its record.
		const identities: Identity[] = []
		const outcomes: Array<Awaited<ReturnType<typeof recordPending>>> = []
		try {
			identities.push(await readIdentity(ORIGIN, expected))
			console.log(
				JSON.stringify({
					ticket: TICKET,
					origin: ORIGIN,
					identity: identities[0],
					flash: process.env.OLLAMA_FLASH_ATTENTION ?? null,
					requests: requests.length,
				}),
			)
			outcomes.push(await recordPending(ORIGIN, OUTPUT, requests, began))
		} finally {
			await stopStore(daemon)
			const free = await readStudyPort(PORT)
			const [outcome] = outcomes
			const summary = {
				ticket: TICKET,
				identity: identities[0],
				flash: process.env.OLLAMA_FLASH_ATTENTION ?? null,
				pid: daemon.pid,
				pending: outcome?.pending,
				recorded: outcome?.recorded,
				left: outcome?.left,
				seconds: Math.round(performance.now() - began) / 1000,
				free,
			}
			await writeFile(
				join(OUTPUT, 'tickets', `${TICKET}.json`),
				`${JSON.stringify({ ...summary, sent: outcome?.sent })}\n`,
			)
			console.log(JSON.stringify(summary))
		}
	},
)

it('writes the fixture from the recorded replies', { skip: MODE !== 'render' }, async () => {
	const requests = await readRequests()
	const rows = await renderFixture(OUTPUT, requests, FIXTURE)
	console.log(JSON.stringify({ rows }))
	expect(rows).toBe(COUNT)
})

it('reads the fixture equal to every recorded reply', { skip: MODE !== 'verify' }, async () => {
	const requests = await readRequests()
	const reading = await verifyFixture(OUTPUT, requests, FIXTURE)
	console.log(JSON.stringify(reading))
	expect([reading.rows, reading.equal]).toStrictEqual([COUNT, COUNT])
})
