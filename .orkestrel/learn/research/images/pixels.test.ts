// Records Ollama's reply to each request of the pixel oracle, tmp/studies/s1-image-read/oracle/requests/,
// and writes the replies as tests/service/fixtures/pixels.json. It scores nothing: it opens no replay of
// the original images and compares no reply with one.
//   S1_MODE=check     reads each request's and PNG's SHA-256 against the tracked oracle-manifest.json
//   S1_MODE=rehearse  runs the check, the recording loop, and the rendering against a loopback fixture
//                     server in the daemon's place, with its two refusal controls
//   S1_MODE=record    one resumable ticket: serves the s1-sets store with one dedicated CPU-only daemon on
//                     port 11453, reads its identity, and sends each request that holds no recorded reply,
//                     the unedited rows first and then the control rows, each in the manifest's order,
//                     one reply each, the body's bytes as the file holds them. It starts no request its
//                     budget cannot hold. S1_TICKET names the ticket's record.
//   S1_MODE=render    writes the fixture from the recorded replies; format it with oxfmt afterwards
//   S1_MODE=verify    reads the committed-shape fixture and compares each row with its recorded reply's
//                     raw members, with planted controls, and prints the fixture's SHA-256 and size
// A recorded reply is kept under tmp/studies/s1-pixel-run/replies/<row>.json with the reply's raw text.
// A request that gets no 200 reply is kept under failures/, and a row that holds two stops the run.
// Run from learn's root through the execution lane, STUDY_OLLAMA naming the binary:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pixel-run/record.test.ts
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
	STUDY_QWEN35_PIXELS_REPLAY,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyPort,
	readStudyQwen35Profile,
} from '../../../tests/setupStudy.ts'
import { MODEL, ORIGIN, PORT, serveStore, stopStore } from '../s1-sets/serve.ts'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const TICKET = process.env.S1_TICKET ?? ''
const ORACLE = join(ROOT, 'tmp', 'studies', 's1-image-read', 'oracle')
const MANIFEST = join(ROOT, '.orkestrel', 'learn', 'research', 'images', 'oracle-manifest.json')
const MANIFEST_DIGEST = '37e422afad557f43c1800908da6ae60c23f9fdfe523ce6a356199f7bbed46f8b'
const OUTPUT = join(ROOT, 'tmp', 'studies', 's1-pixel-run')
const REHEARSAL = join(OUTPUT, 'rehearsal')
const COUNT = 91
// The rows whose image prepares at 4,080 tokens, and the room, in milliseconds, a request needs before
// it starts: their recording of 2026-11-29 read 69 s of model time for one such raw row, and under 10 s
// for every other row.
const LARGE = /^images-01[45](-|$)/
const LARGE_ROOM = 150_000
const ROOM = 30_000
const BUDGET = 250_000

interface Request {
	readonly row: string
	readonly control: boolean
	readonly digest: string
	readonly body: string
}

interface Identity {
	readonly version: string
	readonly digest: string
}

function computeDigest(bytes: Uint8Array | string): string {
	return createHash('sha256').update(bytes).digest('hex')
}

// Reads the manifest, every request file, and every PNG, and refuses a digest that differs.
async function readRequests() {
	const manifestBytes = await readFile(MANIFEST)
	if (computeDigest(manifestBytes) !== MANIFEST_DIGEST)
		throw new Error('The tracked manifest has another digest')
	const manifest = parseJSON(manifestBytes.toString('utf8'))
	if (!isRecord(manifest) || !isArray(manifest.requests) || !isArray(manifest.images))
		throw new Error('The manifest holds no requests or images')
	const images: string[] = []
	const faults: string[] = []
	for (const image of manifest.images) {
		for (const held of isRecord(image) ? [image.png, image.control] : [undefined]) {
			if (!isRecord(held) || !isString(held.file) || !isString(held.sha256))
				throw new Error('The manifest holds a malformed image')
			const bytes = await readFile(join(ORACLE, held.file))
			if (computeDigest(bytes) !== held.sha256) faults.push(held.file)
			images.push(held.file)
		}
	}
	const requests: Request[] = []
	for (const entry of manifest.requests) {
		if (
			!isRecord(entry) ||
			!isString(entry.row) ||
			!isString(entry.scenario) ||
			!isString(entry.file) ||
			!isString(entry.route) ||
			!isString(entry.sha256)
		)
			throw new Error('The manifest holds a malformed request')
		const bytes = await readFile(join(ORACLE, entry.file))
		if (computeDigest(bytes) !== entry.sha256) faults.push(entry.file)
		const file = bytes.toString('utf8')
		const prefix = `{"route":"/api/generate","body":`
		const suffix = '}\n'
		if (entry.route !== '/api/generate' || !file.startsWith(prefix) || !file.endsWith(suffix))
			throw new Error(`${entry.row} holds another shape or route`)
		const body = file.slice(prefix.length, -suffix.length)
		const parsed = parseJSON(body)
		if (!isRecord(parsed) || parsed.model !== MODEL || parsed.stream !== false)
			throw new Error(`${entry.row} names another model, or streams`)
		requests.push({
			row: entry.row,
			control: entry.row !== entry.scenario,
			digest: entry.sha256,
			body,
		})
	}
	if (faults.length > 0) throw new Error(`Digests differ: ${faults.join(', ')}`)
	const listed = (await readdir(join(ORACLE, 'requests'))).toSorted()
	expect(listed).toStrictEqual(requests.map((request) => `${request.row}.json`).toSorted())
	const pictured = (await readdir(join(ORACLE, 'images'))).map((name) => `images/${name}`)
	expect(pictured.toSorted()).toStrictEqual(images.toSorted())
	expect(requests.length).toBe(COUNT)
	return {
		requests: [
			...requests.filter((request) => !request.control),
			...requests.filter((request) => request.control),
		],
		images: images.length,
	}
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

// Posts one request's body and reads the reply: its status, its text, and why it is no recorded reply,
// empty when it is one.
async function postRequest(origin: string, body: string, signal: AbortSignal) {
	try {
		const response = await fetch(new URL('/api/generate', origin), {
			method: 'POST',
			headers: { 'content-type': 'application/json' },
			body,
			signal,
		})
		const status = response.status
		const reply = await response.text()
		if (status !== 200) return { status, reply, fault: `The daemon answered ${status}` }
		const continuation = readStudyAgreementContinuation(parseJSON(reply))
		const fault = continuation.entries.length === 0 ? 'The reply holds no log-probability' : ''
		return { status, reply, fault }
	} catch (error) {
		const fault = error instanceof Error ? `${error.name}: ${error.message}` : String(error)
		return { status: 0, reply: '', fault }
	}
}

// Sends one request and keeps its reply, or its failure. Returns whether a reply was recorded.
async function sendRequest(origin: string, folder: string, request: Request, signal: AbortSignal) {
	const date = new Date().toISOString()
	const began = performance.now()
	const { status, reply, fault } = await postRequest(origin, request.body, signal)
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
	await writeWhole(join(folder, 'replies', `${request.row}.json`), `${JSON.stringify(held)}\n`)
	return { recorded: true, seconds }
}

// Sends a request until its reply is recorded, or until the budget cannot hold it, which returns
// undefined. A row that holds two failures stops the run.
async function recordRequest(origin: string, folder: string, request: Request, began: number) {
	const room = LARGE.test(request.row) ? LARGE_ROOM : ROOM
	for (;;) {
		if ((await countFailures(folder, request.row)) >= 2)
			throw new Error(`${request.row} failed twice`)
		const left = BUDGET - (performance.now() - began)
		if (left < room) return undefined
		const result = await sendRequest(origin, folder, request, AbortSignal.timeout(Math.floor(left)))
		if (result.recorded) return result.seconds
	}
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
		console.log(JSON.stringify({ row: request.row, seconds, vram }))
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
			// A pixel row has no sealed Study result: `result` names the reply's text and `seal` the
			// request file, each by its SHA-256.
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
	// The controls: a changed completion count, a changed log-probability, and a dropped entry of a row
	// must each compare unequal.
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

it('reads each file under its manifest digest', { skip: MODE !== 'check' }, async () => {
	const { requests, images } = await readRequests()
	// The control: a request's bytes with one byte added compare unequal to its digest.
	const [first] = requests
	if (first === undefined) throw new Error('No request')
	const file = await readFile(join(ORACLE, 'requests', `${first.row}.json`))
	expect(computeDigest(file)).toBe(first.digest)
	expect(computeDigest(Buffer.concat([file, Buffer.from(' ')]))).not.toBe(first.digest)
	console.log(
		JSON.stringify({
			manifest: MANIFEST_DIGEST,
			requests: requests.length,
			controls: requests.filter((request) => request.control).length,
			images,
		}),
	)
})

it(
	'rehearses the recording against a fixture server',
	{ timeout: 120_000, skip: MODE !== 'rehearse' },
	async () => {
		const { requests } = await readRequests()
		await rm(REHEARSAL, { recursive: true, force: true })
		const received: string[] = []
		// What the fixture serves, changed by each control.
		const served = { vram: 0, fail: false }
		const server = createServer((incoming, outgoing) => {
			void readText(incoming).then((body) => {
				const path = incoming.url
				if (path === '/api/generate') received.push(computeDigest(body))
				const answer =
					path === '/api/version'
						? { version: STUDY_QWEN35_IDENTITY.version }
						: path === '/api/tags'
							? { models: [{ name: MODEL, digest: STUDY_QWEN35_IDENTITY.digest }] }
							: path === '/api/ps'
								? { models: [{ name: MODEL, size_vram: served.vram }] }
								: {
										prompt_eval_count: 7,
										eval_count: 1,
										done_reason: 'length',
										logprobs: [
											{
												bytes: [97],
												logprob: -0.25,
												top_logprobs: [{ bytes: [97], logprob: -0.25 }],
											},
										],
									}
				outgoing.writeHead(served.fail && path === '/api/generate' ? 500 : 200)
				outgoing.end(JSON.stringify(answer))
			})
		})
		const loopback = await createLoopback(server)
		const origin = `http://127.0.0.1:${loopback.port}`
		try {
			await readIdentity(origin, STUDY_QWEN35_IDENTITY)
			await expect(
				readIdentity(origin, { ...STUDY_QWEN35_IDENTITY, version: '0.0.0' }),
			).rejects.toThrow('another identity')
			const first = await recordPending(origin, REHEARSAL, requests, performance.now())
			expect([first.recorded, first.left]).toStrictEqual([COUNT, 0])
			expect(received).toStrictEqual(requests.map((request) => computeDigest(request.body)))
			const again = await recordPending(origin, REHEARSAL, requests, performance.now())
			expect([again.pending, received.length]).toStrictEqual([0, COUNT])
			const path = join(REHEARSAL, 'pixels.json')
			expect(await renderFixture(REHEARSAL, requests, path)).toBe(COUNT)
			console.log(JSON.stringify(await verifyFixture(REHEARSAL, requests, path)))
			// A spent budget starts nothing.
			const spent = join(REHEARSAL, 'spent')
			const none = await recordPending(origin, spent, requests, performance.now() - BUDGET)
			expect([none.recorded, none.left]).toStrictEqual([0, COUNT])
			served.fail = true
			await expect(
				recordPending(origin, join(REHEARSAL, 'failing'), requests, performance.now()),
			).rejects.toThrow('failed twice')
			served.fail = false
			served.vram = 1
			await expect(
				recordPending(origin, join(REHEARSAL, 'placed'), requests, performance.now()),
			).rejects.toThrow('not on the CPU alone')
			expect(await readdir(join(REHEARSAL, 'placed', 'replies'))).toStrictEqual([])
		} finally {
			await loopback.destroy()
		}
	},
)

it(
	'records pending requests within the ticket’s budget',
	{ timeout: 285_000, skip: MODE !== 'record' },
	async () => {
		const began = performance.now()
		expect(TICKET).not.toBe('')
		const { requests, images } = await readRequests()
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
					identity: identities[0],
					flash: process.env.OLLAMA_FLASH_ATTENTION ?? null,
					checked: { requests: requests.length, images },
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
	const { requests } = await readRequests()
	const rows = await renderFixture(OUTPUT, requests, STUDY_QWEN35_PIXELS_REPLAY)
	console.log(JSON.stringify({ rows }))
	expect(rows).toBe(COUNT)
})

it('reads the fixture equal to every recorded reply', { skip: MODE !== 'verify' }, async () => {
	const { requests } = await readRequests()
	const reading = await verifyFixture(OUTPUT, requests, STUDY_QWEN35_PIXELS_REPLAY)
	console.log(JSON.stringify(reading))
	expect([reading.rows, reading.equal]).toStrictEqual([COUNT, COUNT])
})
