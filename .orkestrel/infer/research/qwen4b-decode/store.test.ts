// Builds the reference's dedicated store under `tmp/studies/s1-decode-store/` as
// `StudyGenerationDaemon.prepare` does, with one difference: the 8,666,611,968-byte layer is
// streamed from its file as the request body under its `Content-Length`, through `node:http`,
// because Node 22's file-backed Blob (`openAsBlob`) reports a file past 4 GiB at its size modulo
// 2^32 (`blob.ts`). One short-lived CPU-only `ollama serve` on port 11455 takes the layer as the
// blob its SHA-256 names (the daemon refuses a mismatch), creates the model with the raw-prompt
// template, and is stopped by its process tree. It then reads the digest back two ways: the model
// layer the store's manifest names, and the SHA-256 of the stored blob's own bytes. Both must equal
// the registry's layer digest. It sends no prompt. It writes `tmp/studies/s1-decode-ref/store.json`
// and the daemon's standard error to `store.log` beside it. STUDY_OLLAMA names the Ollama binary.
// Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-ref/store.test.ts
import { spawn } from 'node:child_process'
import {
	createReadStream,
	existsSync,
	mkdirSync,
	readFileSync,
	realpathSync,
	writeFileSync,
} from 'node:fs'
import { stat } from 'node:fs/promises'
import { request } from 'node:http'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { pipeline } from 'node:stream/promises'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { buildOllamaEnvironment, matchesOllamaAnnouncement } from '@orkestrel/ollama/server'
import { killTree } from '@orkestrel/process/server'
import { expect, it } from 'vitest'
import {
	STUDY_GENERATION_DEVICES,
	STUDY_GENERATION_TEMPLATE,
	STUDY_GENERATION_TERMINATION,
	awaitStudyExit,
	computeStudyFileDigest,
} from '../../../studies/generation/index.ts'
import { checkPort } from './ports.ts'

const ROOT = process.cwd()
const PORT = 11455
const ORIGIN = `http://127.0.0.1:${PORT}`
const STORE = join(ROOT, 'tmp', 'studies', 's1-decode-store')
const OUTPUT = join(ROOT, 'tmp', 'studies', 's1-decode-ref')
const FILE = join(ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf')
const MODEL = 'sealed-qwen3.5:4b-bf16'
const DIGEST = 'bb5b8b1308515427ca45544a46ec828f7a5472a505f2e8c9e60f26ce665a4a4d'
const BOUND = 230_000

interface Reply {
	readonly status: number
	readonly text: string
}

async function sendRequest(path: string, body?: unknown): Promise<unknown> {
	const response = await fetch(new URL(path, ORIGIN), {
		method: body === undefined ? 'GET' : 'POST',
		...(body === undefined ? {} : { body: JSON.stringify(body) }),
		signal: AbortSignal.timeout(BOUND),
	})
	const text = await response.text()
	if (!response.ok) throw new Error(`${path} answered ${response.status}: ${text.slice(0, 400)}`)
	return parseJSON(text)
}

async function uploadBlob(file: string, size: number): Promise<Reply> {
	const signal = AbortSignal.timeout(BOUND)
	const upload = request(new URL(`/api/blobs/sha256:${DIGEST}`, ORIGIN), {
		method: 'POST',
		headers: { 'content-length': size },
		signal,
	})
	const answered = new Promise<Reply>((done, fail) => {
		upload.once('error', fail)
		upload.once('response', (response) => {
			const chunks: Buffer[] = []
			response.on('data', (chunk: Buffer) => chunks.push(chunk))
			response.once('error', fail)
			response.once('end', () =>
				done({ status: response.statusCode ?? 0, text: Buffer.concat(chunks).toString('utf8') }),
			)
		})
	})
	const [reply] = await Promise.all([
		answered,
		pipeline(createReadStream(file, { highWaterMark: 8 * 1024 * 1024 }), upload, { signal }),
	])
	return reply
}

it('builds the reference’s store and reads its digest back', { timeout: 285_000 }, async () => {
	const executable = process.env.STUDY_OLLAMA ?? ''
	expect(existsSync(executable)).toBe(true)
	expect(await checkPort(PORT)).toBe(true)
	const began = performance.now()
	const { size } = await stat(FILE)
	mkdirSync(STORE, { recursive: true })
	mkdirSync(OUTPUT, { recursive: true })
	const child = spawn(realpathSync(executable), ['serve'], {
		cwd: ROOT,
		env: buildOllamaEnvironment(process.env, STUDY_GENERATION_DEVICES, ORIGIN, STORE),
		stdio: ['ignore', 'ignore', 'pipe'],
		windowsHide: true,
	})
	const lines: string[] = []
	const timings: Record<string, number> = {}
	try {
		await new Promise<void>((done, fail) => {
			if (child.stderr === null) return fail(new Error('The daemon has no standard error'))
			createInterface({ input: child.stderr }).on('line', (line) => {
				lines.push(line)
				if (matchesOllamaAnnouncement(line, ORIGIN)) done()
			})
			child.once('error', fail)
			child.once('exit', (code) => fail(new Error(`ollama serve exited ${code}`)))
		})
		const version = await sendRequest('/api/version')
		const uploading = performance.now()
		const reply = await uploadBlob(FILE, size)
		timings.upload = (performance.now() - uploading) / 1000
		console.log(JSON.stringify({ version, upload: reply, seconds: timings.upload }))
		expect([200, 201]).toContain(reply.status)
		const creating = performance.now()
		const created = await sendRequest('/api/create', {
			model: MODEL,
			files: { 'model.gguf': `sha256:${DIGEST}` },
			template: STUDY_GENERATION_TEMPLATE,
			stream: false,
		})
		timings.create = (performance.now() - creating) / 1000
		console.log(JSON.stringify({ created, seconds: timings.create }))
		const tags = await sendRequest('/api/tags')
		const entry = (isRecord(tags) && isArray(tags.models) ? tags.models : [])
			.filter(isRecord)
			.find((model) => model.name === MODEL)
		if (entry === undefined || !isString(entry.digest))
			throw new Error(`The store lists no digest for ${MODEL}`)
		const [family = '', tag = ''] = MODEL.split(':')
		const manifest = parseJSON(
			readFileSync(join(STORE, 'manifests-v2', 'ollama.com', 'library', family, tag), 'utf8'),
		)
		const layers = (isRecord(manifest) && isArray(manifest.layers) ? manifest.layers : [])
			.filter(isRecord)
			.filter((layer) => layer.mediaType === 'application/vnd.ollama.image.model')
		const reading = performance.now()
		const stored = await computeStudyFileDigest(join(STORE, 'blobs', `sha256-${DIGEST}`))
		timings.readback = (performance.now() - reading) / 1000
		const report = {
			name: MODEL,
			digest: entry.digest,
			version,
			size,
			layers: layers.map((layer) => ({ digest: layer.digest, size: layer.size })),
			stored,
			manifest,
			timings,
			seconds: (performance.now() - began) / 1000,
			freeGiB: Math.round(freemem() / 2 ** 30),
		}
		writeFileSync(join(OUTPUT, 'store.json'), `${JSON.stringify(report, undefined, '\t')}\n`)
		console.log(JSON.stringify(report))
		expect(stored).toBe(DIGEST)
		expect(layers.map((layer) => [layer.digest, layer.size])).toEqual([[`sha256:${DIGEST}`, size]])
	} finally {
		writeFileSync(join(OUTPUT, 'store.log'), `${lines.join('\n')}\n`)
		if (child.pid !== undefined)
			await Promise.all([
				killTree(child.pid, STUDY_GENERATION_TERMINATION),
				awaitStudyExit(child, STUDY_GENERATION_TERMINATION),
			])
	}
	expect(await checkPort(PORT)).toBe(true)
})
