import type { ChildProcess } from 'node:child_process'
import type {
	OllamaDaemonIdentity,
	OllamaDaemonInterface,
	OllamaModel,
} from '@orkestrel/ollama/server'
import type {
	StudyGenerationDaemonOptions,
	StudyGenerationModel,
	StudyGenerationSource,
} from '../types.js'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import {
	OLLAMA_READINESS,
	buildOllamaEnvironment,
	createOllamaDaemon,
	isOllamaOrigin,
	matchesOllamaAnnouncement,
} from '@orkestrel/ollama/server'
import { StudyError } from '@orkestrel/study'
import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, realpathSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { basename, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import {
	STUDY_GENERATION_DEVICES,
	STUDY_GENERATION_TEMPLATE,
	STUDY_GENERATION_TERMINATION,
	STUDY_GENERATION_TIMEOUT,
} from '../constants.js'
import {
	awaitStudyExit,
	extractStudyGenerationPlacement,
	matchesStudyGenerationPlacement,
} from '../helpers.js'

/**
 * Prepares a dedicated, CPU-only Ollama store and serves its models on a dedicated loopback port.
 * @remarks
 * `prepare` creates the store, starts a short-lived `ollama serve` over it, uploads each GGUF file
 * as the blob its SHA-256 names, creates a model from it whose template is the raw prompt, reads the
 * model's inventory digest, and stops that daemon by its recorded process tree. `start` runs the
 * installed `OllamaDaemon` over the store with `CUDA_VISIBLE_DEVICES` and `GGML_VK_VISIBLE_DEVICES`
 * set to `-1`, loads each model with a one-token reply, and refuses unless `/api/ps` reports every
 * loaded model at `size_vram` 0; `stop` stops that daemon by its process tree. The origin must be a
 * dedicated loopback origin on a port other than 11434. On Windows the preparation daemon's tree
 * ends through `taskkill`, because a Windows child runs no signal handler; elsewhere it receives
 * `SIGTERM`.
 *
 * The bundle's barrel leaves this class out, and callers import it from this module's path: it
 * imports `node:child_process`, and `@orkestrel/study` 0.0.29 refuses to load adapter code that
 * reaches that module ("Artifact alternate loader is unsupported: node:child_process").
 * @example
 * ```ts
 * const daemon = new StudyGenerationDaemon({ executable, url: 'http://127.0.0.1:11436', store: 'tmp/studies/store', workspace: '.' })
 * const [model] = await daemon.prepare([{ name: 'learn-smollm2:135m-instruct', file }])
 * try {
 * 	await daemon.start([{ name: model.name, digest: model.digest }])
 * } finally {
 * 	await daemon.stop()
 * }
 * ```
 */
export class StudyGenerationDaemon {
	readonly #options: StudyGenerationDaemonOptions
	#daemon: OllamaDaemonInterface | undefined

	constructor(options: StudyGenerationDaemonOptions) {
		if (!isOllamaOrigin(options.url))
			throw new StudyError(
				'CONFIG',
				`The daemon's origin ${JSON.stringify(options.url)} is no dedicated loopback origin on a port other than 11434`,
			)
		this.#options = options
	}

	/** Creates the store and, in it, one model from each GGUF file, through a short-lived dedicated daemon stopped by its process tree.
	 * @param sources - Each model's name and GGUF file.
	 * @returns Each model's name, inventory digest, and blob digest, in order.
	 * @throws StudyError - Thrown with code `CONFIG` while the serving daemon runs, `FAULT` when the preparation daemon exits or a request fails, `DEADLINE` when it does not listen in time, its signal is already aborted, or its process tree outlives `STUDY_GENERATION_TERMINATION` after its stop, and `CUSTODY` when the store lacks a model's blob.
	 * @example (await daemon.prepare([{ name: 'learn-smollm2:135m-instruct', file }]))[0].blob // the file's SHA-256
	 */
	async prepare(
		sources: readonly StudyGenerationSource[],
	): Promise<readonly StudyGenerationModel[]> {
		if (this.#daemon !== undefined)
			throw new StudyError('CONFIG', 'The serving daemon holds the port; stop it first')
		const store = resolve(this.#options.store)
		mkdirSync(store, { recursive: true })
		const child = spawn(
			realpathSync(this.#options.executable),
			this.#options.arguments ?? ['serve'],
			{
				cwd: resolve(this.#options.workspace),
				env: buildOllamaEnvironment(
					process.env,
					STUDY_GENERATION_DEVICES,
					this.#options.url,
					store,
				),
				stdio: ['ignore', 'ignore', 'pipe'],
				windowsHide: true,
			},
		)
		const lines: string[] = []
		try {
			await this.#announce(child, lines)
			const models: StudyGenerationModel[] = []
			for (const source of sources) models.push(await this.#create(source, store))
			return models
		} finally {
			await this.#terminate(child)
		}
	}

	/** Starts the serving daemon over the store, loads each model, and checks that every loaded model sits on the CPU alone.
	 * @param models - Each model's name and the inventory digest startup verifies.
	 * @returns The daemon's verified startup identity.
	 * @throws StudyError - Thrown with code `CONFIG` while a serving daemon runs, and `FAULT` when a model's warm request fails or a model is not loaded on the CPU alone; after startup, every thrown path stops the daemon by its process tree before the error propagates.
	 * @example (await daemon.start([{ name: 'learn-smollm2:135m-instruct', digest }])).pid
	 */
	async start(models: readonly OllamaModel[]): Promise<OllamaDaemonIdentity> {
		if (this.#daemon !== undefined)
			throw new StudyError('CONFIG', 'The serving daemon is already started')
		const executable = realpathSync(this.#options.executable)
		const daemon = createOllamaDaemon({
			executable: {
				path: executable,
				digest: createHash('sha256').update(readFileSync(executable)).digest('hex'),
				...(this.#options.arguments === undefined ? {} : { arguments: this.#options.arguments }),
			},
			url: this.#options.url,
			models,
			workspace: resolve(this.#options.workspace),
			store: resolve(this.#options.store),
			environment: STUDY_GENERATION_DEVICES,
			...(this.#options.signal === undefined ? {} : { signal: this.#options.signal }),
		})
		this.#daemon = daemon
		try {
			const identity = await daemon.start()
			for (const model of models)
				await this.#request('/api/generate', {
					model: model.name,
					prompt: 'Warm',
					raw: true,
					stream: false,
					options: { num_predict: 1 },
				})
			const placements = extractStudyGenerationPlacement(await this.#request('/api/ps'))
			if (!models.every((model) => matchesStudyGenerationPlacement(placements, model.name)))
				throw new StudyError(
					'FAULT',
					`A model is not loaded on the CPU alone: ${JSON.stringify(placements)}`,
				)
			return identity
		} catch (error) {
			await this.stop()
			throw error
		}
	}

	/** Stops the serving daemon by its process tree; a stop with no serving daemon does nothing.
	 * @remarks
	 * A stop that cannot confirm the root's exit, or finds the binary changed, keeps the daemon, so
	 * every later stop reports the same result and `start` refuses until one confirms.
	 * @returns True if the daemon's root exit was confirmed or none ran; false otherwise.
	 * @example await daemon.stop() // true
	 */
	async stop(): Promise<boolean> {
		const daemon = this.#daemon
		if (daemon === undefined) return true
		const stopped = await daemon.stop()
		if (stopped) {
			this.#daemon = undefined
			await daemon.destroy()
		}
		return stopped
	}

	// Resolves when the preparation daemon announces its listener, retaining each stderr line.
	#announce(child: ChildProcess, lines: string[]): Promise<void> {
		const signal = AbortSignal.any([
			AbortSignal.timeout(OLLAMA_READINESS),
			...(this.#options.signal === undefined ? [] : [this.#options.signal]),
		])
		// A signal already aborted never fires its event, so the wait below would have no deadline.
		if (signal.aborted)
			throw new StudyError(
				'DEADLINE',
				`The preparation daemon did not listen on ${this.#options.url}: the signal was aborted before the wait began`,
			)
		return new Promise((done, fail) => {
			if (child.stderr !== null)
				createInterface({ input: child.stderr }).on('line', (line) => {
					lines.push(line)
					if (matchesOllamaAnnouncement(line, this.#options.url)) done()
				})
			child.once('error', (error) => fail(error))
			child.once('exit', (code) =>
				fail(
					new StudyError(
						'FAULT',
						`The preparation daemon exited with ${code} before it listened: ${lines.slice(-8).join(' | ')}`,
					),
				),
			)
			signal.addEventListener(
				'abort',
				() =>
					fail(
						new StudyError(
							'DEADLINE',
							`The preparation daemon did not listen on ${this.#options.url}: ${lines.slice(-8).join(' | ')}`,
						),
					),
				{ once: true },
			)
		})
	}

	// Uploads one GGUF file as its blob, creates its model, and reads the model's inventory digest.
	async #create(source: StudyGenerationSource, store: string): Promise<StudyGenerationModel> {
		const bytes = await readFile(resolve(source.file))
		const blob = createHash('sha256').update(bytes).digest('hex')
		await this.#send(`/api/blobs/sha256:${blob}`, new Blob([bytes]))
		await this.#request('/api/create', {
			model: source.name,
			files: { [basename(source.file)]: `sha256:${blob}` },
			template: STUDY_GENERATION_TEMPLATE,
			stream: false,
		})
		if (!existsSync(join(store, 'blobs', `sha256-${blob}`)))
			throw new StudyError('CUSTODY', `The store holds no blob for ${source.name}`)
		const tags = await this.#request('/api/tags')
		const entry = (isRecord(tags) && isArray(tags.models) ? tags.models : [])
			.filter(isRecord)
			.find((model) => model.name === source.name || model.model === source.name)
		if (entry === undefined || !isString(entry.digest))
			throw new StudyError('FAULT', `The store lists no digest for ${source.name}`)
		return { name: source.name, digest: entry.digest, blob }
	}

	// Sends a JSON request, or a GET with no body, and returns its parsed reply.
	async #request(path: string, body?: unknown): Promise<unknown> {
		return parseJSON(await this.#send(path, body === undefined ? undefined : JSON.stringify(body)))
	}

	// Sends one request to the dedicated origin under the preparation's deadline and returns its text.
	async #send(path: string, body?: string | Blob): Promise<string> {
		const response = await fetch(new URL(path, this.#options.url), {
			method: body === undefined ? 'GET' : 'POST',
			...(body === undefined ? {} : { body }),
			signal: AbortSignal.any([
				AbortSignal.timeout(STUDY_GENERATION_TIMEOUT),
				...(this.#options.signal === undefined ? [] : [this.#options.signal]),
			]),
		})
		const text = await response.text()
		if (!response.ok)
			throw new StudyError('FAULT', `${path} answered ${response.status}: ${text.slice(0, 400)}`)
		return text
	}

	// Stops the preparation daemon by its process tree and waits for its exit, within a bound.
	// Untested here: no test drives this wait past its bound, because on Windows `taskkill /T /F`
	// leaves no tree alive to outlive it; `awaitStudyExit`'s own proof covers the bound. A child that
	// survives its kill, such as a POSIX child that ignores `SIGTERM`, would drive it.
	async #terminate(child: ChildProcess): Promise<void> {
		if (child.pid === undefined) return
		const exited = awaitStudyExit(child, STUDY_GENERATION_TERMINATION)
		if (child.exitCode === null && child.signalCode === null) {
			if (process.platform === 'win32')
				spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true })
			else child.kill('SIGTERM')
		}
		await exited
	}
}
