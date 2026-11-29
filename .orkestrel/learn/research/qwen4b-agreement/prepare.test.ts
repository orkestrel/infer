// Prepares the dedicated store the `qwen4b` profile pins, as `StudyGenerationDaemon.prepare` does,
// with one difference: the file is uploaded through a file-backed Blob (`openAsBlob`), because the
// tracked helper reads it whole with `readFile`, which Node 22 refuses past 2 GiB. It starts one
// short-lived CPU-only `ollama serve` over the store on the profile's port, uploads the 4B file as
// the blob its SHA-256 names (the daemon refuses a mismatch), creates the model with the raw-prompt
// template, reads the model's inventory digest and its model layer, and stops the daemon by its
// process tree. It sends no prompt. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/s1-seal/prepare.test.ts
// STUDY_OLLAMA names the Ollama binary.
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, openAsBlob, readFileSync, realpathSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import {
	OLLAMA_READINESS,
	buildOllamaEnvironment,
	matchesOllamaAnnouncement,
} from '@orkestrel/ollama/server'
import { killTree } from '@orkestrel/process/server'
import { expect, it } from 'vitest'
import {
	STUDY_GENERATION_DEVICES,
	STUDY_GENERATION_TEMPLATE,
	STUDY_GENERATION_TERMINATION,
	awaitStudyExit,
} from '../../../studies/generation/index.ts'
import { readStudyPort } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const PORT = 11451
const ORIGIN = `http://127.0.0.1:${PORT}`
const STORE = join(ROOT, 'tmp', 'studies', 'qwen4b-store')
const MODEL = 'sealed-qwen3.5:4b-q4_K_M'
const FILE = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
const BLOB = 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50'

function waitForAnnouncement(child: ChildProcess, lines: string[]): Promise<void> {
	const signal = AbortSignal.timeout(OLLAMA_READINESS)
	return new Promise((done, fail) => {
		if (child.stderr !== null)
			createInterface({ input: child.stderr }).on('line', (line) => {
				lines.push(line)
				if (matchesOllamaAnnouncement(line, ORIGIN)) done()
			})
		child.once('error', (error) => fail(error))
		child.once('exit', (code) =>
			fail(new Error(`ollama serve exited ${code}: ${lines.slice(-8).join(' | ')}`)),
		)
		signal.addEventListener('abort', () => fail(new Error(lines.slice(-8).join(' | '))), {
			once: true,
		})
	})
}

async function sendRequest(path: string, body?: string | Blob): Promise<string> {
	const response = await fetch(new URL(path, ORIGIN), {
		method: body === undefined ? 'GET' : 'POST',
		...(body === undefined ? {} : { body }),
		signal: AbortSignal.timeout(250_000),
	})
	const text = await response.text()
	if (!response.ok) throw new Error(`${path} answered ${response.status}: ${text.slice(0, 400)}`)
	return text
}

it('prepares the store the profile pins', { timeout: 280_000 }, async () => {
	const executable = process.env.STUDY_OLLAMA ?? ''
	expect(existsSync(executable)).toBe(true)
	expect(await readStudyPort(PORT)).toBe(true)
	// A store with no manifest is this script's own incomplete one, a partial upload included, so it
	// starts over.
	if (!existsSync(join(STORE, 'manifests-v2'))) rmSync(STORE, { recursive: true, force: true })
	mkdirSync(STORE, { recursive: true })
	const began = performance.now()
	const child = spawn(realpathSync(executable), ['serve'], {
		cwd: ROOT,
		env: buildOllamaEnvironment(process.env, STUDY_GENERATION_DEVICES, ORIGIN, STORE),
		stdio: ['ignore', 'ignore', 'pipe'],
		windowsHide: true,
	})
	const lines: string[] = []
	try {
		await waitForAnnouncement(child, lines)
		const version = await sendRequest('/api/version')
		await sendRequest(`/api/blobs/sha256:${BLOB}`, await openAsBlob(FILE))
		const uploaded = performance.now()
		await sendRequest(
			'/api/create',
			JSON.stringify({
				model: MODEL,
				files: { 'model.gguf': `sha256:${BLOB}` },
				template: STUDY_GENERATION_TEMPLATE,
				stream: false,
			}),
		)
		const tags = parseJSON(await sendRequest('/api/tags'))
		const entry = (isRecord(tags) && isArray(tags.models) ? tags.models : [])
			.filter(isRecord)
			.find((model) => model.name === MODEL)
		const [family = '', tag = ''] = MODEL.split(':')
		const manifest = parseJSON(
			readFileSync(
				join(STORE, 'manifests-v2', 'ollama.com', 'library', family, tag),
				'utf8',
			),
		)
		const layer = (isRecord(manifest) && isArray(manifest.layers) ? manifest.layers : [])
			.filter(isRecord)
			.find((item) => item.mediaType === 'application/vnd.ollama.image.model')
		console.log(
			JSON.stringify({
				version: parseJSON(version),
				inventory: isString(entry?.digest) ? entry.digest : undefined,
				layer: layer?.digest,
				uploadSeconds: Math.round((uploaded - began) / 100) / 10,
				seconds: Math.round((performance.now() - began) / 100) / 10,
			}),
		)
		expect(layer?.digest).toBe(`sha256:${BLOB}`)
		expect(existsSync(join(STORE, 'blobs', `sha256-${BLOB}`))).toBe(true)
	} finally {
		if (child.pid !== undefined)
			await Promise.all([
				killTree(child.pid, STUDY_GENERATION_TERMINATION),
				awaitStudyExit(child, STUDY_GENERATION_TERMINATION),
			])
	}
	expect(await readStudyPort(PORT)).toBe(true)
})
