import { parseJSON } from '@orkestrel/contract'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { mkdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.js'
import {
	STUDY_QWEN4B_FILE,
	STUDY_QWEN_FILE,
	readStudyFreePort,
	readStudyOllamaExecutable,
} from '../../setupStudy.js'

// Each case runs the Ollama binary `STUDY_OLLAMA` names over the files under tmp/ref/qwen35/ and
// tmp/ref/qwen35-4b/, each into its own store under tmp/studies/ that it removes; an unset variable
// or a missing file fails the case.
describe('StudyGenerationDaemon', () => {
	const stores = resolve('tmp', 'studies')

	it('creates a model from its projector, draft, renderer, and parser, served on the CPU alone', async () => {
		mkdirSync(stores, { recursive: true })
		const owned = createScratch({ parent: stores, prefix: 'learn-study-daemon-' })
		const url = `http://127.0.0.1:${await readStudyFreePort()}`
		const name = 'learn-qwen3.5:0.8b'
		const daemon = new StudyGenerationDaemon({
			executable: readStudyOllamaExecutable(),
			url,
			store: owned.path,
			workspace: owned.path,
		})
		try {
			const models = await daemon.prepare([
				{
					name,
					file: resolve('tmp/ref/qwen35/model.gguf'),
					projector: resolve('tmp/ref/qwen35/projector.gguf'),
					draft: resolve('tmp/ref/qwen35/draft.gguf'),
					renderer: 'qwen3.5',
					parser: 'qwen3.5',
				},
			])
			// The projector and draft digests are the layers of the registry's `qwen3.5:0.8b` tag.
			expect(
				parseJSON(
					readFileSync(
						join(owned.path, 'manifests-v2', 'ollama.com', 'library', 'learn-qwen3.5', '0.8b'),
						'utf8',
					),
				),
			).toMatchObject({
				layers: [
					{
						mediaType: 'application/vnd.ollama.image.model',
						digest: `sha256:${STUDY_QWEN_FILE.blob}`,
					},
					{
						mediaType: 'application/vnd.ollama.image.projector',
						digest: 'sha256:5ba2eb9bf28c5b5ff7a705f07bd9269f0f2dbd6cb2b4c46d5f98ed8d15d18883',
					},
					{
						mediaType: 'application/vnd.ollama.image.draft',
						digest: 'sha256:b0108ebdcf5adea94899909c0cd6c12565f079f819991e68e464cb2e69a5d93d',
					},
					{ mediaType: 'application/vnd.ollama.image.template' },
				],
			})
			await daemon.start(models.map((entry) => ({ name: entry.name, digest: entry.digest })))
			const shown = await fetch(new URL('/api/show', url), {
				method: 'POST',
				body: JSON.stringify({ model: name }),
			})
			expect(parseJSON(await shown.text())).toMatchObject({
				renderer: 'qwen3.5',
				parser: 'qwen3.5',
			})
			const loaded = await fetch(new URL('/api/ps', url))
			expect(parseJSON(await loaded.text())).toMatchObject({ models: [{ name, size_vram: 0 }] })
		} finally {
			await daemon.stop()
			await destroyScratch(owned)
		}
	}, 240_000)

	it('creates a plain source at the qwen profile’s inventory digest', async () => {
		mkdirSync(stores, { recursive: true })
		const owned = createScratch({ parent: stores, prefix: 'learn-study-daemon-' })
		const daemon = new StudyGenerationDaemon({
			executable: readStudyOllamaExecutable(),
			url: `http://127.0.0.1:${await readStudyFreePort()}`,
			store: owned.path,
			workspace: owned.path,
		})
		try {
			await expect(
				daemon.prepare([
					{ name: STUDY_QWEN_FILE.model, file: resolve('tmp/ref/qwen35/model.gguf') },
				]),
			).resolves.toEqual([
				{
					name: STUDY_QWEN_FILE.model,
					digest: STUDY_QWEN_FILE.inventory,
					blob: STUDY_QWEN_FILE.blob,
				},
			])
		} finally {
			await destroyScratch(owned)
		}
	}, 240_000)

	it('creates a model from a file past 2 GiB at the qwen4b profile’s digests', async () => {
		const file = resolve('tmp/ref/qwen35-4b/model.gguf')
		expect(statSync(file).size).toBeGreaterThan(2 ** 31)
		mkdirSync(stores, { recursive: true })
		const owned = createScratch({ parent: stores, prefix: 'learn-study-daemon-' })
		const daemon = new StudyGenerationDaemon({
			executable: readStudyOllamaExecutable(),
			url: `http://127.0.0.1:${await readStudyFreePort()}`,
			store: owned.path,
			workspace: owned.path,
		})
		try {
			await expect(daemon.prepare([{ name: STUDY_QWEN4B_FILE.model, file }])).resolves.toEqual([
				{
					name: STUDY_QWEN4B_FILE.model,
					digest: STUDY_QWEN4B_FILE.inventory,
					blob: STUDY_QWEN4B_FILE.blob,
				},
			])
		} finally {
			await destroyScratch(owned)
		}
	}, 240_000)
})
