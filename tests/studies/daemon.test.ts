import { instanceOf, isNumber, recordOf } from '@orkestrel/contract'
import { executeSync, inspectProcess } from '@orkestrel/process/server'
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
	truncateSync,
	writeFileSync,
} from 'node:fs'
import { extname, join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../studies/generation/daemons/StudyGenerationDaemon.js'
import { STUDY_GENERATION_TERMINATION, awaitStudyExit } from '../../studies/generation/index.js'
import { buildTinyChatBase } from '../setup.js'
import { STUDY_OLLAMA_FIXTURE, readStudyFreePort, readStudyPort } from '../setupStudy.js'

// Each daemon here is a real child process on a loopback port the host left free. The thrown paths
// run a Node binary: the Ollama protocol fixture in tests/studies/fixtures/ollama.ts, which plants
// one refusal by its mode, or an inline script. The daemon class, its process-tree stop, and the
// installed OllamaDaemon run unreplaced. The cases that run the real Ollama over a model file are in
// tests/services/ollama/daemon.test.ts.
describe('StudyGenerationDaemon', () => {
	const model = { name: 'learn-tiny:chat', digest: 'a'.repeat(64) }
	const scratch = createScratch({ prefix: 'learn-study-daemon-' })
	const store = join(scratch.path, 'store')

	beforeAll(() => {
		mkdirSync(store, { recursive: true })
	})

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

	it('uploads a file past 4 GiB as the body at its whole size', async () => {
		const port = await readStudyFreePort()
		const file = join(scratch.path, 'large.gguf')
		const size = 2 ** 32 + 2 ** 20
		writeFileSync(file, '')
		// NTFS allocates a truncated file's whole length unless `fsutil` flags it sparse first. The
		// block count asserts the result, and no POSIX host has run this case yet.
		executeSync({ file: 'fsutil', arguments: ['sparse', 'setflag', file] }, { strict: false })
		truncateSync(file, size)
		expect(statSync(file).blocks * 512).toBeLessThan(2 ** 20)
		// The child refuses the blob with the length declared and the bytes received: at once for a
		// length other than the file's, so a short upload cannot stall the case.
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [
				'-e',
				"const [port, size] = process.argv.slice(1); require('node:http').createServer((request, response) => { const declared = Number(request.headers['content-length']); const chunks = []; const refuse = () => response.writeHead(500).end(JSON.stringify({ declared, received: chunks.reduce((total, length) => total + length, 0) })); if (declared !== Number(size)) return refuse(); request.on('data', (chunk) => chunks.push(chunk.length)).on('end', refuse) }).listen(Number(port), '127.0.0.1', () => process.stderr.write(`Listening on 127.0.0.1:${port} (version 0.40.16)\\n`))",
				String(port),
				String(size),
			],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
		})
		await expect(daemon.prepare([{ name: model.name, file }])).rejects.toThrow(
			`answered 500: {"declared":${size},"received":${size}}`,
		)
		expect(await readStudyPort(port)).toBe(true)
	}, 120_000)

	it('settles an upload on a reply that arrives before the body is read', async () => {
		const port = await readStudyFreePort()
		const file = join(scratch.path, 'held.gguf')
		writeFileSync(file, '')
		truncateSync(file, 2 ** 26)
		// The child replies 200 to the blob, takes no more of its body than one buffer, and keeps the
		// connection open, so a daemon that waits to send the whole body meets its signal.
		const daemon = new StudyGenerationDaemon({
			executable: process.execPath,
			arguments: [
				'-e',
				"const server = require('node:http').createServer((request, response) => { if (!request.url.startsWith('/api/blobs/')) return response.writeHead(500).end('planted refusal'); request.read(0); response.writeHead(200).end() }); server.keepAliveTimeout = 0; server.listen(Number(process.argv[1]), '127.0.0.1', () => process.stderr.write(`Listening on 127.0.0.1:${process.argv[1]} (version 0.40.16)\\n`))",
				String(port),
			],
			url: `http://127.0.0.1:${port}`,
			store,
			workspace: scratch.path,
			signal: AbortSignal.timeout(30_000),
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
		// The variable as this host sets it, restored after the stop; a host that sets none keeps it
		// unset.
		const root = process.env.SystemRoot
		const inherited = root === undefined ? {} : { SystemRoot: root }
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
			Reflect.deleteProperty(process.env, 'SystemRoot')
			Object.assign(process.env, inherited)
			const pid = Number(readFileSync(marker, 'utf8'))
			for (const survivor of [pid].filter((candidate) => inspectProcess(candidate) === true)) {
				process.kill(survivor, 'SIGKILL')
			}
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
