// The dedicated CPU-only daemon the s1-sets probes serve their store with. `StudyGenerationDaemon`
// prepares the store; this serves it instead of that class's `start`, because the installed
// `OllamaDaemon` discards the child's standard error and the draft set reads its `draft acceptance`
// lines from that stream. The whole stream is appended to a log file. STUDY_OLLAMA names the binary.
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { createWriteStream, existsSync, mkdirSync, realpathSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { buildOllamaEnvironment, matchesOllamaAnnouncement } from '@orkestrel/ollama/server'
import { killTree } from '@orkestrel/process/server'
import { STUDY_GENERATION_DEVICES } from '../../../studies/generation/constants.ts'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'

export const ROOT = process.cwd()
export const PORT = 11453
export const ORIGIN = `http://127.0.0.1:${PORT}`
export const STORE = resolve(ROOT, 'tmp', 'studies', 's1-sets-store')
export const LOG = resolve(ROOT, 'tmp', 'studies', 's1-sets', 'daemon.log')
export const MODEL = 'sealed-qwen3.5:0.8b'

export function readExecutable(): string {
	const executable = process.env.STUDY_OLLAMA ?? ''
	if (!existsSync(executable)) throw new Error('STUDY_OLLAMA names no Ollama executable')
	return executable
}

// Creates the 0.8B assembly, with its projector, draft, renderer, and parser, in the store.
export async function prepareStore() {
	const daemon = new StudyGenerationDaemon({
		executable: readExecutable(),
		url: ORIGIN,
		store: STORE,
		workspace: ROOT,
	})
	return daemon.prepare([
		{
			name: MODEL,
			file: resolve(ROOT, 'tmp/ref/qwen35/model.gguf'),
			projector: resolve(ROOT, 'tmp/ref/qwen35/projector.gguf'),
			draft: resolve(ROOT, 'tmp/ref/qwen35/draft.gguf'),
			renderer: 'qwen3.5',
			parser: 'qwen3.5',
		},
	])
}

export async function serveStore(log: string = LOG): Promise<ChildProcess> {
	mkdirSync(dirname(log), { recursive: true })
	const stream = createWriteStream(log, { flags: 'a' })
	const child = spawn(realpathSync(readExecutable()), ['serve'], {
		cwd: ROOT,
		env: buildOllamaEnvironment(process.env, STUDY_GENERATION_DEVICES, ORIGIN, STORE),
		stdio: ['ignore', 'ignore', 'pipe'],
		windowsHide: true,
	})
	await new Promise<void>((done, fail) => {
		const stderr = child.stderr
		if (stderr === null) return fail(new Error('The daemon has no standard error'))
		const signal = AbortSignal.timeout(60_000)
		signal.addEventListener('abort', () => fail(new Error('The daemon did not listen in time')), {
			once: true,
		})
		createInterface({ input: stderr }).on('line', (line) => {
			stream.write(`${line}\n`)
			if (matchesOllamaAnnouncement(line, ORIGIN)) done()
		})
		child.once('error', fail)
		child.once('exit', (code) => fail(new Error(`The daemon exited with ${code}`)))
	})
	return child
}

export async function stopStore(child: ChildProcess): Promise<void> {
	if (child.pid === undefined || child.exitCode !== null) return
	const exited = new Promise<void>((done) => child.once('exit', () => done()))
	await killTree(child.pid, 30_000)
	await exited
}
