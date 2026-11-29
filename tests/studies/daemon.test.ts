import { instanceOf, isNumber, parseJSON, recordOf } from '@orkestrel/contract'
import { inspectProcess } from '@orkestrel/process/server'
import { createRecorder, waitForCondition } from '@orkestrel/test'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { ChildProcess, spawn } from 'node:child_process'
import { subscribe, unsubscribe } from 'node:diagnostics_channel'
import {
	copyFileSync,
	existsSync,
	mkdirSync,
	readFileSync,
	renameSync,
	statSync,
	writeFileSync,
} from 'node:fs'
import { extname, join, resolve } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../studies/generation/daemons/StudyGenerationDaemon.js'
import { STUDY_GENERATION_TERMINATION, awaitStudyExit } from '../../studies/generation/index.js'
import { buildTinyChatBase } from '../setup.js'
import {
	STUDY_OLLAMA_FIXTURE,
	STUDY_QWEN4B_FILE,
	STUDY_QWEN_FILE,
	readStudyFreePort,
	readStudyOllamaExecutable,
	readStudyPort,
} from '../setupStudy.js'

// Each daemon here is a real child process on a loopback port the host left free. The thrown paths
// run a Node binary: the Ollama protocol fixture in tests/studies/fixtures/ollama.ts, which plants
// one refusal by its mode, or an inline script. The daemon class, its process-tree stop, and the
// installed OllamaDaemon run unreplaced. The creation cases run the Ollama binary `STUDY_OLLAMA`
// names over the files under tmp/ref/qwen35/ and tmp/ref/qwen35-4b/, each into its own store under
// tmp/studies/ that it removes; an unset variable or a missing file fails them.
describe('StudyGenerationDaemon', () => {
	const model = { name: 'learn-tiny:chat', digest: 'a'.repeat(64) }
	const scratch = createScratch({ prefix: 'learn-study-daemon-' })
	const store = join(scratch.path, 'store')
	mkdirSync(store, { recursive: true })
	const stores = resolve('tmp', 'studies')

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
		// The child never listens, so a daemon that waits for it rejects with `FAULT` when it exits
		// 12 s on. It writes its marker 1.5 s after it starts, which only a stopped child never does.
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
		// Node publishes each child process it creates on this channel, so the stopped child's process
		// id is read here: the stop can end the child before the child could record its own.
		const created = createRecorder<[message: unknown, channel: string | symbol]>()
		subscribe('child_process', created.handler)
		try {
			await expect(
				daemon.prepare([{ name: model.name, file: join(scratch.path, 'absent.gguf') }]),
			).rejects.toMatchObject({ code: 'DEADLINE' })
		} finally {
			unsubscribe('child_process', created.handler)
		}
		const children = created.calls
			.map(([message]) => message)
			.filter(recordOf({ process: instanceOf(ChildProcess) }))
			.filter((message) => message.process.spawnargs.includes(marker))
			.map((message) => message.process.pid)
		expect(children).toEqual([expect.any(Number)])
		await waitForCondition(
			'the aborted child ends',
			() => children.filter(isNumber).every((pid) => inspectProcess(pid) === false),
			{ budget: 20_000 },
		)
		expect(existsSync(marker)).toBe(false)
	}, 30_000)

	// On POSIX the stop signals the child alone, so a descendant there is outside its claim.
	it.skipIf(process.platform !== 'win32')(
		'stops the preparation daemon’s descendants with it, its tree ended through taskkill',
		async () => {
			const port = await readStudyFreePort()
			const marker = join(scratch.path, 'descendant-pid')
			// The child starts a descendant of its own, records its process id, and then announces its
			// listener; `prepare` then refuses the absent file and stops the tree. The descendant is
			// detached, because Node's job object ends any other descendant with the child alone. Each
			// process ends by itself 60 s after it starts.
			const daemon = new StudyGenerationDaemon({
				executable: process.execPath,
				arguments: [
					'-e',
					"const descendant = require('node:child_process').spawn(process.execPath, ['-e', 'setTimeout(() => undefined, 60_000)'], { detached: true, stdio: 'ignore', windowsHide: true }); require('node:fs').writeFileSync(process.argv[1], String(descendant.pid)); process.stderr.write(`Listening on 127.0.0.1:${process.argv[2]} (version 0.40.16)\\n`); setTimeout(() => undefined, 60_000)",
					marker,
					String(port),
				],
				url: `http://127.0.0.1:${port}`,
				store,
				workspace: scratch.path,
			})
			await expect(
				daemon.prepare([{ name: model.name, file: join(scratch.path, 'absent.gguf') }]),
			).rejects.toMatchObject({ code: 'ENOENT' })
			const pid = Number(readFileSync(marker, 'utf8'))
			await waitForCondition('the descendant ends', () => inspectProcess(pid) === false, {
				budget: 10_000,
			})
		},
		30_000,
	)

	it('refuses a stop its preparation daemon outlives, at the bound', async () => {
		const port = await readStudyFreePort()
		const marker = join(scratch.path, 'survivor-pid')
		const root = process.env.SystemRoot
		// The child ignores SIGTERM, which is all a POSIX stop sends. A Windows child cannot ignore
		// taskkill, so while the stop runs SystemRoot names a directory that holds none, and the kill
		// fails as it does on a host without the utility. The child ends by itself 60 s after it
		// starts, past the stop's bound, so an unbounded wait resolves and the refusal is ENOENT. No
		// POSIX host has run this case yet, so its SIGTERM branch waits for a Linux or macOS run.
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [
				'-e',
				"process.on('SIGTERM', () => undefined); require('node:fs').writeFileSync(process.argv[1], String(process.pid)); process.stderr.write(`Listening on 127.0.0.1:${process.argv[2]} (version 0.40.16)\\n`); setTimeout(() => undefined, 60_000)",
				marker,
				String(port),
			],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
		})
		try {
			const prepared = daemon.prepare([
				{ name: model.name, file: join(scratch.path, 'absent.gguf') },
			])
			process.env.SystemRoot = scratch.path
			await expect(prepared).rejects.toMatchObject({
				code: 'DEADLINE',
				message: `The process tree outlived ${STUDY_GENERATION_TERMINATION} ms after its stop`,
			})
			expect(inspectProcess(Number(readFileSync(marker, 'utf8')))).toBe(true)
		} finally {
			if (root === undefined) delete process.env.SystemRoot
			else process.env.SystemRoot = root
			const pid = Number(readFileSync(marker, 'utf8'))
			if (inspectProcess(pid) === true) process.kill(pid, 'SIGKILL')
			await waitForCondition('the survivor ends', () => inspectProcess(pid) === false, {
				budget: 10_000,
			})
		}
	}, 90_000)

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

	it('refuses a projector that has its model file’s name before it uploads a file', async () => {
		const port = await readStudyFreePort()
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [STUDY_OLLAMA_FIXTURE, String(port), 'ok', model.name, model.digest],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
		})
		// Neither file exists, so an upload started before the refusal would reject with ENOENT.
		await expect(
			daemon.prepare([
				{
					name: model.name,
					file: join(scratch.path, 'model.gguf'),
					projector: join(scratch.path, 'vision', 'model.gguf'),
				},
			]),
		).rejects.toMatchObject({
			code: 'CONFIG',
			message: `The projector of ${model.name} has the model file's name, model.gguf; rename one`,
		})
		expect(await readStudyPort(port)).toBe(true)
	}, 120_000)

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
