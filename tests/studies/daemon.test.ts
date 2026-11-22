import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { spawn } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, renameSync, writeFileSync } from 'node:fs'
import { extname, join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { afterAll, describe, expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../studies/generation/daemons/StudyGenerationDaemon.js'
import { awaitStudyExit } from '../../studies/generation/index.js'
import { buildTinyChatBase } from '../setup.js'
import { STUDY_OLLAMA_FIXTURE, readStudyFreePort, readStudyPort } from '../setupStudy.js'

// Each daemon here is a real child process: a Node binary running the Ollama protocol fixture in
// tests/studies/fixtures/ollama.ts as its entry, on a loopback port the host left free, which plants
// one refusal by its mode. A protocol-faithful fixture server for the Ollama peer drives the thrown
// paths; the daemon class, its process-tree stop, and the installed OllamaDaemon run unreplaced.
describe('a dedicated daemon’s thrown paths', () => {
	const model = { name: 'learn-tiny:chat', digest: 'a'.repeat(64) }
	const scratch = createScratch({ prefix: 'learn-study-daemon-' })
	const store = join(scratch.path, 'store')
	mkdirSync(store, { recursive: true })

	afterAll(() => destroyScratch(scratch))

	it.each([
		['its model reports video memory', 'vram', 'A model is not loaded on the CPU alone'],
		['its warm request is refused', 'warm', '/api/generate answered 500'],
	])(
		'stops the serving daemon by its tree and rethrows when %s',
		async (_, mode, message) => {
			const port = await readStudyFreePort()
			const daemon = new StudyGenerationDaemon({
				executable: process.execPath,
				arguments: [STUDY_OLLAMA_FIXTURE, String(port), mode, model.name, model.digest],
				url: `http://127.0.0.1:${port}`,
				store,
				workspace: scratch.path,
			})
			try {
				await expect(daemon.start([model])).rejects.toThrow(message)
				expect(await readStudyPort(port)).toBe(true)
			} finally {
				await daemon.stop()
			}
		},
		120_000,
	)

	it('stops the preparation daemon by its tree and rethrows when its create request is refused', async () => {
		const port = await readStudyFreePort()
		const file = join(scratch.path, 'tiny.gguf')
		writeFileSync(file, buildTinyChatBase())
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [STUDY_OLLAMA_FIXTURE, String(port), 'create', model.name, model.digest],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
		})
		await expect(daemon.prepare([{ name: model.name, file }])).rejects.toThrow(
			'/api/create answered 500',
		)
		expect(await readStudyPort(port)).toBe(true)
	}, 120_000)

	it('refuses at once when its signal is already aborted, though the child never listens, and stops the child', async () => {
		const port = await readStudyFreePort()
		const marker = join(scratch.path, 'aborted-child-alive')
		// The child neither listens nor exits within the test's bound, so only the refusal can settle
		// it; it writes its marker 1.5 s after it starts, which only a stopped child never does.
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [
				'-e',
				"setTimeout(() => require('node:fs').writeFileSync(process.argv[1], 'alive'), 1500); setTimeout(() => undefined, 12_000)",
				marker,
			],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
			signal: AbortSignal.abort(),
		})
		await expect(
			daemon.prepare([{ name: model.name, file: join(scratch.path, 'absent.gguf') }]),
		).rejects.toMatchObject({ code: 'DEADLINE' })
		await delay(2500)
		expect(existsSync(marker)).toBe(false)
	}, 8000)

	it('reports a stop it cannot confirm on every later stop too', async () => {
		const port = await readStudyFreePort()
		const executable = join(scratch.path, `node${extname(process.execPath)}`)
		copyFileSync(process.execPath, executable)
		const daemon = new StudyGenerationDaemon({
			executable,
			arguments: [STUDY_OLLAMA_FIXTURE, String(port), 'ok', model.name, model.digest],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
		})
		await daemon.start([model])
		renameSync(executable, `${executable}.moved`)
		writeFileSync(executable, 'a binary replaced while its daemon ran')
		expect([await daemon.stop(), await daemon.stop()]).toEqual([false, false])
		expect(await readStudyPort(port)).toBe(true)
	}, 120_000)

	it('bounds the wait for a process tree to exit, refusing past the bound and resolving on the exit', async () => {
		const port = await readStudyFreePort()
		const child = spawn(process.execPath, [STUDY_OLLAMA_FIXTURE, String(port)], {
			stdio: 'ignore',
			windowsHide: true,
		})
		try {
			await expect(awaitStudyExit(child, 200)).rejects.toThrow(
				'The process tree outlived 200 ms after its stop',
			)
		} finally {
			child.kill()
		}
		await expect(awaitStudyExit(child, 30_000)).resolves.toBeUndefined()
		expect(child.exitCode !== null || child.signalCode !== null).toBe(true)
	}, 60_000)
})
