import type { ChildProcess } from 'node:child_process'
import type { IncomingMessage } from 'node:http'
import type {
	OllamaDaemonIdentity,
	OllamaDaemonInterface,
	OllamaModel,
} from '@orkestrel/ollama/server'
import type {
	StudyGenerationAssembly,
	StudyGenerationDaemonOptions,
	StudyGenerationModel,
} from '../types.js'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import {
	OLLAMA_READINESS,
	buildOllamaEnvironment,
	createOllamaDaemon,
	isOllamaOrigin,
	matchesOllamaAnnouncement,
} from '@orkestrel/ollama/server'
import { isExited, killTree } from '@orkestrel/process/server'
import { StudyError } from '@orkestrel/study'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdirSync, readFileSync, realpathSync } from 'node:fs'
import { stat } from 'node:fs/promises'
import { request } from 'node:http'
import { basename, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { text } from 'node:stream/consumers'
import { pipeline } from 'node:stream/promises'
import {
	STUDY_GENERATION_DEVICES,
	STUDY_GENERATION_TEMPLATE,
	STUDY_GENERATION_TERMINATION,
	STUDY_GENERATION_TIMEOUT,
} from '../constants.js'
import {
	awaitStudyExit,
	computeStudyFileDigest,
	extractStudyGenerationPlacement,
	matchesStudyGenerationPlacement,
} from '../helpers.js'

/**
 * Prepares a dedicated, CPU-only Ollama store and serves its models on a dedicated loopback port.
 * @remarks
 * `prepare` creates the store, starts a short-lived `ollama serve` over it, uploads each GGUF file
 * (a model file, and its projector and draft where it has them) as the blob its SHA-256 names,
 * creates a model from them, reads the model's inventory digest, and stops that daemon by its
 * recorded process tree. Each file is streamed from disk as its upload's body, under its size as the
 * `Content-Length`, so a file past 4 GiB uploads whole. The model's template is the raw prompt, and
 * it takes the source's renderer and parser where the source names them. `start` runs the installed
 * `OllamaDaemon` over the store with `CUDA_VISIBLE_DEVICES`
 * and `GGML_VK_VISIBLE_DEVICES` set to `-1`, loads each model with a one-token reply, and refuses
 * unless `/api/ps` reports every loaded model at `size_vram` 0; `stop` stops that daemon by its
 * process tree. The origin must be a dedicated loopback origin on a port other than 11434. On
 * Windows the preparation daemon's tree
 * ends through `killTree`, because a Windows child runs no signal handler; elsewhere it receives
 * `SIGTERM`. `STUDY_GENERATION_TERMINATION` bounds that stop, the wait for the exit included.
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

	/** Creates the store and, in it, one model from each source's files, through a short-lived dedicated daemon stopped by its process tree.
	 * @param sources - Each model's name and GGUF file, with its projector, draft, renderer, and parser where it has them.
	 * @returns Each model's name, inventory digest, and the blob digest of its `file`, in order.
	 * @throws StudyError - Thrown with code `CONFIG` while the serving daemon runs or when a projector has its model file's name, `FAULT` when the preparation daemon exits or a request fails, `DEADLINE` when it does not listen in time, its signal is already aborted, or its process tree outlives `STUDY_GENERATION_TERMINATION` after its stop, and `CUSTODY` when the store lacks a model's blob.
	 * @throws DOMException - Thrown as no `StudyError` when the options' signal aborts a JSON request, with that signal's reason: the name `AbortError` for a plain abort, and `TimeoutError` for a timeout, which `STUDY_GENERATION_TIMEOUT` also raises on such a request.
	 * @throws Error - Thrown with the name `AbortError`, no `StudyError`, when the options' signal aborts or times out, or `STUDY_GENERATION_TIMEOUT` elapses, while a file's upload streams its body.
	 * @example (await daemon.prepare([{ name: 'learn-smollm2:135m-instruct', file }]))[0].blob // the file's SHA-256
	 */
	async prepare(
		sources: readonly StudyGenerationAssembly[],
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
	 * @throws OllamaError - Thrown as no `StudyError` when the serving daemon refuses its startup, with code `aborted` when the options' signal aborts or times out before or during that startup.
	 * @throws DOMException - Thrown as no `StudyError` when the options' signal aborts a model's warm request or the placement request, with that signal's reason: the name `AbortError` for a plain abort, and `TimeoutError` for a timeout, which `STUDY_GENERATION_TIMEOUT` also raises on such a request.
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

	// Uploads each of the model's files as its blob, creates the model, and reads its inventory digest.
	async #create(source: StudyGenerationAssembly, store: string): Promise<StudyGenerationModel> {
		const { file, projector, draft, renderer, parser } = source
		// Ollama's `files` member is keyed by file name, so one shared name would drop a file.
		if (projector !== undefined && basename(projector) === basename(file))
			throw new StudyError(
				'CONFIG',
				`The projector of ${source.name} has the model file's name, ${basename(file)}; rename one`,
			)
		const blob = await this.#upload(file)
		const projected =
			projector === undefined
				? undefined
				: { [basename(projector)]: `sha256:${await this.#upload(projector)}` }
		const drafted =
			draft === undefined ? undefined : { [basename(draft)]: `sha256:${await this.#upload(draft)}` }
		await this.#request('/api/create', {
			model: source.name,
			files: { [basename(file)]: `sha256:${blob}`, ...projected },
			...(drafted === undefined ? {} : { draft_files: drafted }),
			template: STUDY_GENERATION_TEMPLATE,
			...(renderer === undefined ? {} : { renderer }),
			...(parser === undefined ? {} : { parser }),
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

	// Uploads a file as the blob its SHA-256 names; returns the digest.
	async #upload(file: string): Promise<string> {
		const path = resolve(file)
		const digest = await computeStudyFileDigest(path)
		await this.#send(`/api/blobs/sha256:${digest}`, { file: path })
		return digest
	}

	// Sends a JSON request, or a GET with no body, and returns its parsed reply.
	async #request(path: string, body?: unknown): Promise<unknown> {
		return parseJSON(await this.#send(path, body === undefined ? undefined : JSON.stringify(body)))
	}

	// Sends one request to the dedicated origin under the preparation's deadline and returns its text.
	async #send(path: string, body?: string | { readonly file: string }): Promise<string> {
		const url = new URL(path, this.#options.url)
		const signal = AbortSignal.any([
			AbortSignal.timeout(STUDY_GENERATION_TIMEOUT),
			...(this.#options.signal === undefined ? [] : [this.#options.signal]),
		])
		const response =
			typeof body === 'object'
				? await this.#stream(url, body.file, signal)
				: await fetch(url, {
						method: body === undefined ? 'GET' : 'POST',
						...(body === undefined ? {} : { body }),
						signal,
					})
		const reply = await response.text()
		if (!response.ok)
			throw new StudyError('FAULT', `${path} answered ${response.status}: ${reply.slice(0, 400)}`)
		return reply
	}

	// Posts a file as one request's body, streamed from disk under the size `stat` reads as its length.
	async #stream(url: URL, file: string, signal: AbortSignal): Promise<Response> {
		const { size } = await stat(file)
		const upload = request(url, { method: 'POST', headers: { 'content-length': size }, signal })
		const replied = new Promise<IncomingMessage>((done, fail) => {
			upload.once('response', done)
			// Stays attached, because a send that fails after the reply raises the request's error too.
			upload.on('error', fail)
		})
		// The reply alone settles the request, because a daemon can reply before it reads the whole body.
		const sent = Promise.allSettled([pipeline(createReadStream(file), upload)])
		try {
			const reply = await replied
			return new Response(await text(reply), { status: reply.statusCode ?? 502 })
		} finally {
			upload.destroy()
			await sent
		}
	}

	// Stops the preparation daemon by its process tree and waits for its exit, within one bound.
	async #terminate(child: ChildProcess): Promise<void> {
		if (child.pid === undefined || isExited(child)) return
		const exited = awaitStudyExit(child, STUDY_GENERATION_TERMINATION)
		if (process.platform === 'win32') {
			// Awaited together, so a kill that runs to its own bound leaves the wait's refusal handled.
			await Promise.all([killTree(child.pid, STUDY_GENERATION_TERMINATION), exited])
			return
		}
		child.kill('SIGTERM')
		await exited
	}
}
