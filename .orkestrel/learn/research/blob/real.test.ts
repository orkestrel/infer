// Prepares the 8,666,611,968-byte `4b-bf16` reference with `StudyGenerationDaemon.prepare` on a
// real Ollama, twice over one scratch store: the first call uploads the file whole, and the second
// uploads a blob the store holds, which Ollama answers before it reads the body. Then starts the
// serving daemon over the store, which refuses unless the loaded model reads `size_vram` 0, and
// removes the store. STUDY_OLLAMA names the Ollama binary.
// Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-blob/real.test.ts
import { rmSync, statSync } from 'node:fs'
import { stat } from 'node:fs/promises'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'
import { readStudyFreePort, readStudyOllamaExecutable, readStudyPort } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const STORE = join(ROOT, 'tmp', 'studies', 's1-blob', 'store')
const FILE = join(ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf')
const DIGEST = 'bb5b8b1308515427ca45544a46ec828f7a5472a505f2e8c9e60f26ce665a4a4d'
const MODEL = 'sealed-qwen3.5:4b-bf16'

it('prepares a file past 4 GiB twice over one store', { timeout: 285_000 }, async () => {
	const port = await readStudyFreePort()
	expect([11434, 11451, 11453, 11454, 11455]).not.toContain(port)
	const daemon = new StudyGenerationDaemon({
		executable: readStudyOllamaExecutable(),
		url: `http://127.0.0.1:${port}`,
		store: STORE,
		workspace: ROOT,
	})
	const { size } = await stat(FILE)
	// A run the lane ended leaves this probe's store, and the first upload needs an empty one.
	rmSync(STORE, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
	try {
		const began = performance.now()
		const first = await daemon.prepare([{ name: MODEL, file: FILE }])
		const uploaded = performance.now()
		console.log(
			JSON.stringify({
				port,
				size,
				first,
				firstSeconds: (uploaded - began) / 1000,
				freeGiB: Math.round(freemem() / 2 ** 30),
			}),
		)
		expect(first.map((model) => model.blob)).toEqual([DIGEST])
		expect(statSync(join(STORE, 'blobs', `sha256-${DIGEST}`)).size).toBe(size)
		const second = await daemon.prepare([{ name: MODEL, file: FILE }])
		const again = performance.now()
		console.log(JSON.stringify({ second, secondSeconds: (again - uploaded) / 1000 }))
		expect(second).toEqual(first)
		const identity = await daemon.start(second.map(({ name, digest }) => ({ name, digest })))
		const loaded = await (await fetch(new URL('/api/ps', `http://127.0.0.1:${port}`))).text()
		console.log(JSON.stringify({ identity, loaded, startSeconds: (performance.now() - again) / 1000 }))
		expect(loaded).toContain('"size_vram":0')
	} finally {
		await daemon.stop()
		rmSync(STORE, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
	}
	expect(await readStudyPort(port)).toBe(true)
})
