import type { IncomingMessage, Server, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { SessionFile } from '../types.ts'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { createFileSource, createRangeHandler } from '@orkestrel/infer/server'
import { existsSync, readFileSync } from 'node:fs'
import { createServer as createHTTPServer } from 'node:http'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { createServer } from 'vite'
import {
	EVALUATION_ARGUMENTS,
	EVALUATION_HEADERS,
	EVALUATION_ISOLATION,
	EVALUATION_PROFILE,
} from '../constants.ts'
import { verifyFile } from '../server/helpers.ts'

/**
 * Serves an evaluation's files to one page of the pinned Chromium build and calls the page's driver.
 *
 * @remarks
 * `start` checks every served file's digest, serves the files through the package's range handler,
 * serves the page's source from the workspace with `@orkestrel/infer` bound to `src/core`, and opens
 * the page in the pinned Chromium build. Thrown when a digest differs, or the pinned build is
 * missing. `call` runs one method of the page's `EvaluationPage` with JSON inputs.
 *
 * @example
 * ```ts
 * const session = new BrowserSession(workspace)
 * const { origin } = await session.start(files)
 * await session.call('load', input)
 * await session.destroy()
 * ```
 */
export class BrowserSession {
	readonly #workspace: string
	#models: Server | undefined
	#vite: ViteDevServer | undefined
	#browser: Browser | undefined
	#page: Page | undefined

	/**
	 * Creates a session over a workspace, the directory whose `src` and `studies` the page imports.
	 *
	 * @param workspace - The repository root
	 */
	constructor(workspace: string) {
		this.#workspace = workspace
	}

	/** Checks and serves the files, opens the page, and returns the address that serves the files. */
	async start(
		files: readonly SessionFile[],
	): Promise<{ readonly origin: string; readonly browser: string }> {
		if (this.#page !== undefined) throw new Error('The session already holds a page.')
		const executablePath = chromium.executablePath()
		if (!executablePath.includes(EVALUATION_PROFILE.browser) || !existsSync(executablePath)) {
			throw new Error(`The pinned ${EVALUATION_PROFILE.browser} build is not at ${executablePath}.`)
		}
		for (const file of files) await verifyFile(file.path, file.sha256)
		const handlers = new Map<string, (request: Request) => Response | Promise<Response>>()
		for (const file of files) {
			handlers.set(
				`/${file.name}`,
				createRangeHandler({
					source: await createFileSource(file.path),
					headers: EVALUATION_HEADERS,
					piece: 2 ** 26,
				}),
			)
		}
		const models = createHTTPServer((incoming, outgoing) => {
			this.#answer(handlers, incoming, outgoing).catch((cause: unknown) => {
				console.error(cause)
				outgoing.destroy()
			})
		})
		this.#models = models
		await new Promise<void>((ready) => {
			models.listen(0, '127.0.0.1', ready)
		})
		const address = models.address()
		if (address === null || typeof address === 'string')
			throw new Error('The file server has no port.')
		const manifest = parseJSON(readFileSync(join(this.#workspace, 'package.json'), 'utf8'))
		const dependencies =
			isRecord(manifest) && isRecord(manifest.dependencies)
				? Object.keys(manifest.dependencies)
				: []
		const vite = await createServer({
			configFile: false,
			root: this.#workspace,
			resolve: {
				alias: [
					{ find: /^@orkestrel\/infer$/u, replacement: join(this.#workspace, 'src/core/index.ts') },
				],
			},
			optimizeDeps: { include: dependencies, noDiscovery: true },
			publicDir: false,
			cacheDir: join(this.#workspace, 'tmp', 'vite-evaluation'),
			logLevel: 'error',
			appType: 'mpa',
			server: {
				host: '127.0.0.1',
				port: 0,
				headers: EVALUATION_ISOLATION,
				fs: { allow: [this.#workspace] },
				hmr: false,
				watch: null,
			},
		})
		this.#vite = vite
		await vite.listen()
		const served = vite.resolvedUrls?.local[0]?.replace(/\/$/u, '')
		if (served === undefined) throw new Error('The page server has no address.')
		const browser = await chromium.launch({
			headless: true,
			executablePath,
			args: [...EVALUATION_ARGUMENTS],
		})
		this.#browser = browser
		const page = await browser.newPage()
		page.on('console', (message) => {
			if (message.type() === 'error') console.error(`page: ${message.text()}`)
		})
		page.on('crash', () => {
			console.error('The page crashed.')
		})
		await page.goto(`${served}/studies/evaluation/index.html`)
		this.#page = page
		return { origin: `http://127.0.0.1:${address.port}`, browser: browser.version() }
	}

	/** Calls one method of the page's driver with JSON inputs and returns its JSON result. */
	async call(method: string, ...inputs: readonly unknown[]): Promise<unknown> {
		if (this.#page === undefined) throw new Error('The session holds no page.')
		const passed = inputs.map((input) => JSON.stringify(input)).join(', ')
		return this.#page.evaluate(
			`import('/studies/evaluation/page.ts').then((module) => module.page.${method}(${passed}))`,
		)
	}

	/** Closes the page's browser and both servers. */
	async destroy(): Promise<void> {
		if (this.#page !== undefined) {
			await this.call('destroy').catch((cause: unknown) => {
				console.error(cause)
			})
		}
		await this.#browser?.close()
		await this.#vite?.close()
		this.#models?.close()
		this.#models?.closeAllConnections()
		this.#page = undefined
		this.#browser = undefined
		this.#vite = undefined
		this.#models = undefined
	}

	// Answers one file request through its range handler.
	async #answer(
		handlers: ReadonlyMap<string, (request: Request) => Response | Promise<Response>>,
		incoming: IncomingMessage,
		outgoing: ServerResponse,
	): Promise<void> {
		const path = incoming.url ?? '/'
		const handler = handlers.get(path)
		if (incoming.method === 'OPTIONS' || handler === undefined) {
			outgoing.writeHead(incoming.method === 'OPTIONS' ? 204 : 404, EVALUATION_HEADERS).end()
			return
		}
		const range = incoming.headers.range
		const response = await handler(
			new Request(`http://127.0.0.1${path}`, {
				method: incoming.method ?? 'GET',
				headers: range === undefined ? {} : { range },
			}),
		)
		outgoing.writeHead(response.status, Object.fromEntries(response.headers))
		outgoing.end(new Uint8Array(await response.arrayBuffer()))
	}
}
