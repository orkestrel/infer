// Fetches the projector and draft blobs of Ollama's default `qwen3.5:0.8b` tag into
// `tmp/ref/qwen35/` as `projector.gguf` and `draft.gguf`. It reads the tag's manifest from Ollama's
// registry, takes each layer by its media type, streams the blob to `<name>.part`, and renames it
// to its name only after its size and SHA-256 equal the manifest's. A part a stopped run left is
// continued by a byte range, and a file that already verifies is not fetched again. The requests
// carry no header beyond `Accept` and `Range`. Run from learn's root:
//   node tmp/probes/s1-daemon/fetch.ts
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync, mkdirSync } from 'node:fs'
import { rename, stat } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

const REGISTRY = 'https://registry.ollama.ai/v2/library/qwen3.5'
const TAG = '0.8b'
const TARGET = resolve('tmp', 'ref', 'qwen35')
const BUDGET = 280_000
const WANTED: ReadonlyArray<readonly [string, string]> = [
	['projector.gguf', 'application/vnd.ollama.image.projector'],
	['draft.gguf', 'application/vnd.ollama.image.draft'],
]

interface Layer {
	readonly name: string
	readonly digest: string
	readonly size: number
}

function parseLayer(manifest: unknown, name: string, media: string): Layer {
	if (typeof manifest !== 'object' || manifest === null || !('layers' in manifest))
		throw new Error('The manifest holds no layers')
	const layers: unknown = manifest.layers
	if (!Array.isArray(layers)) throw new Error('The manifest layers are no list')
	const matches = layers.flatMap((layer: unknown) =>
		typeof layer === 'object' &&
		layer !== null &&
		'mediaType' in layer &&
		layer.mediaType === media &&
		'digest' in layer &&
		typeof layer.digest === 'string' &&
		/^sha256:[0-9a-f]{64}$/.test(layer.digest) &&
		'size' in layer &&
		typeof layer.size === 'number'
			? [{ name, digest: layer.digest.slice('sha256:'.length), size: layer.size }]
			: [],
	)
	const [match, ...others] = matches
	if (match === undefined || others.length > 0)
		throw new Error(`The manifest holds ${matches.length} layers of ${media}, not one`)
	return match
}

async function computeDigest(path: string): Promise<string> {
	const hash = createHash('sha256')
	await pipeline(createReadStream(path), hash)
	return hash.digest('hex')
}

async function readSize(path: string): Promise<number> {
	return existsSync(path) ? (await stat(path)).size : 0
}

async function fetchLayer(layer: Layer, signal: AbortSignal): Promise<void> {
	const file = join(TARGET, layer.name)
	const part = `${file}.part`
	if (existsSync(file)) {
		const held = await computeDigest(file)
		if (held !== layer.digest) throw new Error(`${file} holds another digest: ${held}`)
		console.log(
			JSON.stringify({ file: layer.name, state: 'held', bytes: layer.size, sha256: held }),
		)
		return
	}
	const began = performance.now()
	const start = await readSize(part)
	if (start < layer.size) {
		const response = await fetch(`${REGISTRY}/blobs/sha256:${layer.digest}`, {
			...(start === 0 ? {} : { headers: { range: `bytes=${start}-` } }),
			signal,
		})
		const expected = start === 0 ? 200 : 206
		if (response.status !== expected || response.body === null)
			throw new Error(`${layer.name} answered ${response.status}, not ${expected}`)
		await pipeline(Readable.fromWeb(response.body), createWriteStream(part, { flags: 'a' }), {
			signal,
		})
	}
	const size = await readSize(part)
	const digest = await computeDigest(part)
	if (size !== layer.size || digest !== layer.digest)
		throw new Error(`${layer.name} reads ${size} bytes and ${digest}, not the manifest's`)
	await rename(part, file)
	console.log(
		JSON.stringify({
			file: layer.name,
			state: 'fetched',
			bytes: size,
			resumed: start,
			sha256: digest,
			seconds: Math.round((performance.now() - began) / 100) / 10,
		}),
	)
}

const signal = AbortSignal.timeout(BUDGET)
const response = await fetch(`${REGISTRY}/manifests/${TAG}`, {
	headers: { accept: 'application/vnd.docker.distribution.manifest.v2+json' },
	signal,
})
if (!response.ok) throw new Error(`The manifest answered ${response.status}`)
const manifest: unknown = await response.json()
console.log(JSON.stringify({ manifest }))
const layers = WANTED.map(([name, media]) => parseLayer(manifest, name, media))
mkdirSync(TARGET, { recursive: true })
const settled = await Promise.allSettled(layers.map((layer) => fetchLayer(layer, signal)))
for (const outcome of settled)
	if (outcome.status === 'rejected') {
		console.error(String(outcome.reason))
		process.exitCode = 1
	}
