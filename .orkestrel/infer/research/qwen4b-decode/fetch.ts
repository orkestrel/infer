// Fetches the model layer of Ollama's `qwen3.5:4b-bf16` tag into `tmp/ref/qwen35-4b-bf16/model.gguf`,
// in resumable tickets. It reads the tag's manifest from Ollama's registry and refuses unless the
// model layer is the one the unit's brief names (digest and size). The layer arrives as byte ranges
// in `segment-NN` files, several at a time; a segment a stopped ticket left is continued by a range
// from its size. After every segment is whole, the segments are joined into `model.gguf.part` while
// SHA-256 is computed, and the file is renamed to `model.gguf` only when its size and digest equal
// the manifest's; the segments are then removed. Each ticket appends one line to `fetch.jsonl`. A
// file that already holds `model.gguf` is hashed again and reported. The requests carry no header
// beyond `Accept` and `Range`. Run from learn's root:
//   node tmp/probes/s1-decode-ref/fetch.ts
// Exit 0 for a held or fetched file and for a ticket that stopped at its time budget with progress
// (state `partial`); exit 1 on any other failure.
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync, mkdirSync } from 'node:fs'
import { appendFile, open, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

const REGISTRY = 'https://registry.ollama.ai/v2/library/qwen3.5'
const TAG = '4b-bf16'
const DIGEST = 'bb5b8b1308515427ca45544a46ec828f7a5472a505f2e8c9e60f26ce665a4a4d'
const SIZE = 8_666_611_968
const TARGET = resolve('tmp', 'ref', 'qwen35-4b-bf16')
const FILE = join(TARGET, 'model.gguf')
const PART = join(TARGET, 'model.gguf.part')
const LOG = join(TARGET, 'fetch.jsonl')
const SEGMENTS = 32
const WIDTH = Math.ceil(SIZE / SEGMENTS)
const PARALLEL = 8
// The time a ticket downloads for, and the elapsed time past which it leaves the join to the next.
const BUDGET = 262_000
const JOIN_LIMIT = 150_000

interface Segment {
	readonly path: string
	readonly first: number
	readonly length: number
}

const SPANS: readonly Segment[] = Array.from({ length: SEGMENTS }, (_, index) => ({
	path: join(TARGET, `segment-${String(index).padStart(2, '0')}`),
	first: index * WIDTH,
	length: Math.min(WIDTH, SIZE - index * WIDTH),
}))

// True for the rejection the ticket's own time budget causes.
function isBudgetStop(reason: unknown): boolean {
	return reason instanceof Error && (reason.name === 'AbortError' || reason.name === 'TimeoutError')
}

// A failed request carries its network error as the cause.
function describeFailure(reason: unknown): string {
	return reason instanceof Error && reason.cause !== undefined
		? `${String(reason)}: ${String(reason.cause)}`
		: String(reason)
}

async function readSize(path: string): Promise<number> {
	return existsSync(path) ? (await stat(path)).size : 0
}

async function computeDigest(path: string): Promise<string> {
	const hash = createHash('sha256')
	await pipeline(createReadStream(path, { highWaterMark: 8 * 1024 * 1024 }), hash)
	return hash.digest('hex')
}

async function recordLine(entry: Readonly<Record<string, unknown>>): Promise<void> {
	const line = JSON.stringify({ at: new Date().toISOString(), ...entry })
	console.log(line)
	await appendFile(LOG, `${line}\n`)
}

function isModelLayer(layer: unknown): boolean {
	return (
		typeof layer === 'object' &&
		layer !== null &&
		'mediaType' in layer &&
		layer.mediaType === 'application/vnd.ollama.image.model' &&
		'digest' in layer &&
		layer.digest === `sha256:${DIGEST}` &&
		'size' in layer &&
		layer.size === SIZE
	)
}

async function checkManifest(signal: AbortSignal): Promise<void> {
	const response = await fetch(`${REGISTRY}/manifests/${TAG}`, {
		headers: { accept: 'application/vnd.docker.distribution.manifest.v2+json' },
		signal,
	})
	if (!response.ok) throw new Error(`The manifest answered ${response.status}`)
	const text = await response.text()
	const manifest: unknown = JSON.parse(text)
	if (typeof manifest !== 'object' || manifest === null || !('layers' in manifest))
		throw new Error('The manifest holds no layers')
	const layers: unknown = manifest.layers
	if (!Array.isArray(layers) || layers.filter(isModelLayer).length !== 1)
		throw new Error(`The manifest's model layer is not sha256:${DIGEST} of ${SIZE} bytes: ${text}`)
	await writeFile(join(TARGET, 'manifest.json'), text)
	console.log(JSON.stringify({ manifest }))
}

async function fetchSegment(segment: Segment, signal: AbortSignal): Promise<void> {
	const held = await readSize(segment.path)
	if (held > segment.length) throw new Error(`${segment.path} holds ${held} bytes, past its length`)
	if (held === segment.length) return
	const start = segment.first + held
	const end = segment.first + segment.length - 1
	const response = await fetch(`${REGISTRY}/blobs/sha256:${DIGEST}`, {
		headers: { range: `bytes=${start}-${end}` },
		signal,
	})
	const range = response.headers.get('content-range')
	if (
		response.status !== 206 ||
		response.body === null ||
		range !== `bytes ${start}-${end}/${SIZE}`
	) {
		await response.body?.cancel()
		throw new Error(`${segment.path} answered ${response.status} with range ${range}`)
	}
	await pipeline(
		Readable.fromWeb(response.body),
		createWriteStream(segment.path, { flags: 'a' }),
		{ signal },
	)
}

// Takes the next unfetched segment until none is left or the signal aborts, one request at a time.
async function drainSegments(queue: Iterator<Segment>, signal: AbortSignal): Promise<void> {
	for (let next = queue.next(); next.done !== true; next = queue.next()) {
		if (signal.aborted) return
		await fetchSegment(next.value, signal)
	}
}

async function countBytes(): Promise<number> {
	const sizes = await Promise.all(SPANS.map((segment) => readSize(segment.path)))
	return sizes.reduce((total, size) => total + size, 0)
}

async function joinSegments(): Promise<string> {
	const hash = createHash('sha256')
	const handle = await open(PART, 'w')
	try {
		for (const segment of SPANS) {
			for await (const chunk of createReadStream(segment.path, {
				highWaterMark: 8 * 1024 * 1024,
			})) {
				if (!Buffer.isBuffer(chunk)) throw new Error('A segment read gave no buffer')
				hash.update(chunk)
				await handle.appendFile(chunk)
			}
		}
	} finally {
		await handle.close()
	}
	return hash.digest('hex')
}

async function runTicket(): Promise<void> {
	const began = performance.now()
	mkdirSync(TARGET, { recursive: true })
	if (existsSync(FILE)) {
		const digest = await computeDigest(FILE)
		const size = await readSize(FILE)
		if (digest !== DIGEST || size !== SIZE)
			throw new Error(`${FILE} reads ${size} bytes and ${digest}, not the manifest's`)
		await recordLine({
			state: 'held',
			bytes: size,
			sha256: digest,
			seconds: Math.round(performance.now() - began) / 1000,
		})
		return
	}
	const signal = AbortSignal.timeout(BUDGET)
	const before = await countBytes()
	if (before < SIZE) {
		await checkManifest(signal)
		const queue = SPANS.values()
		const outcomes = await Promise.allSettled(
			Array.from({ length: PARALLEL }, () => drainSegments(queue, signal)),
		)
		const failures = outcomes.flatMap((outcome) =>
			outcome.status === 'rejected' && !isBudgetStop(outcome.reason)
				? [describeFailure(outcome.reason)]
				: [],
		)
		const after = await countBytes()
		const seconds = Math.round(performance.now() - began) / 1000
		await recordLine({
			state: after === SIZE ? 'downloaded' : 'partial',
			before,
			after,
			of: SIZE,
			seconds,
			failures,
		})
		if (failures.length > 0) {
			process.exitCode = 1
			return
		}
		if (after < SIZE || performance.now() - began > JOIN_LIMIT) return
	}
	const joining = performance.now()
	const digest = await joinSegments()
	const size = await readSize(PART)
	if (size !== SIZE || digest !== DIGEST) {
		await recordLine({ state: 'differs', bytes: size, sha256: digest })
		process.exitCode = 1
		return
	}
	await rename(PART, FILE)
	for (const segment of SPANS) await rm(segment.path)
	await recordLine({
		state: 'fetched',
		bytes: size,
		sha256: digest,
		joinSeconds: Math.round(performance.now() - joining) / 1000,
		seconds: Math.round(performance.now() - began) / 1000,
	})
}

await runTicket()
