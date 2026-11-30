// The browser commands of learn's page tests: the Node half of claim 14's page-and-server rows. Each
// command serves one fixture on a loopback port for the rest of the run: `serve` a tiny base by byte
// range through learn's `createRangeHandler`, `relay` a seeded `LearnProvider` through
// `@orkestrel/agent`'s `createRelay`, and `reply` and `parity` read the server's direct answers.
// Every server answers a cross-origin isolated page: each response carries CORS and
// `Cross-Origin-Resource-Policy` headers, a preflight `OPTIONS` answers 204, and `GET /count`
// reports in band how many other requests the server answered and, for the relay, how many calls
// reached its upstream provider. The module imports only `node:`
// modules and declared packages, because the configuration bundle resolves no workspace alias, and
// loads learn's source inside each command through `context.project.vitest.import`.
import type {
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type { BrowserCommandContext, BrowserConfigOptions } from 'vitest/node'

/** Holds the headers every harness server answer carries, so an isolated page on another origin reads it. */
export const HARNESS_HEADERS: Readonly<Record<string, string>> = Object.freeze({
	'access-control-allow-origin': '*',
	'access-control-allow-headers': 'range, content-type, authorization',
	'access-control-allow-methods': 'GET, HEAD, POST, OPTIONS',
	'access-control-expose-headers': 'content-range, content-length, accept-ranges',
	'cross-origin-resource-policy': 'cross-origin',
})

/** Holds the one-byte range `createHTTPSource` sends to read a file's size, which reads none of the file's bytes a load needs. */
export const SIZE_PROBE = 'bytes=0-0'

/** Holds the request body bound, in bytes, the relay command's handler refuses at and past. */
export const RELAY_LIMIT = 1_048_576

/** Holds the generated tokens of every reply the relay command's provider writes. */
export const RELAY_TOKENS = 12

/** Holds the workspace modules the commands load, by their path from the workspace root. */
export const COMMAND_MODULES = Object.freeze({
	core: '/src/core/index.ts',
	server: '/src/server/index.ts',
	setup: '/tests/setup.ts',
	loopback: '/tests/setupServer.ts',
})

/** Configures the relay command: the provider's seed and whether a page system message and page tools are admitted. */
export interface RelayCommandOptions {
	readonly seed: number
	readonly system: boolean
	readonly tools: boolean
}

/** Names the tool definitions a provider call takes, which `@orkestrel/agent` declares and does not export by name. */
export type ProviderTools = NonNullable<Parameters<ProviderInterface['generate']>[2]>

/** Holds what a serving command returns: the server's origin and the path it serves. */
export interface ServedFixture {
	readonly origin: string
	readonly url: string
}

/** Counts the calls that reach a provider, so a page reads in band whether its request went upstream. */
export class UpstreamCounter implements ProviderInterface {
	#calls = 0
	#provider: ProviderInterface

	/**
	 * Creates a counter over a provider.
	 *
	 * @param provider - The provider each counted call reaches
	 *
	 * @example
	 * ```ts
	 * const upstream = new UpstreamCounter(provider)
	 * ```
	 */
	constructor(provider: ProviderInterface) {
		this.#provider = provider
	}

	/** Holds the provider's id. */
	get id(): string {
		return this.#provider.id
	}

	/** Holds the provider's name. */
	get name(): string {
		return this.#provider.name
	}

	/** Holds the model the provider serves. */
	get model(): string {
		return this.#provider.model
	}

	/** Holds the provider's replay policy, `none` where it declares none, as `ProviderInterface` defaults it. */
	get replay(): NonNullable<ProviderInterface['replay']> {
		return this.#provider.replay ?? 'none'
	}

	/** Holds how many `generate` and `stream` calls reached the provider. */
	get calls(): number {
		return this.#calls
	}

	/**
	 * Counts one call and generates through the provider.
	 *
	 * @param messages - The conversation
	 * @param signal - Bounds the call
	 * @param tools - The call's tools
	 * @param options - The call's options
	 * @returns The provider's result
	 *
	 * @example
	 * ```ts
	 * await upstream.generate(messages, signal)
	 * ```
	 */
	generate(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderTools,
		options?: ProviderStreamOptions,
	): Promise<ProviderResult> {
		this.#calls += 1
		return this.#provider.generate(messages, signal, tools, options)
	}

	/**
	 * Counts one call and streams through the provider.
	 *
	 * @param messages - The conversation
	 * @param signal - Bounds the call
	 * @param tools - The call's tools
	 * @param options - The call's options
	 * @returns The provider's stream
	 *
	 * @example
	 * ```ts
	 * for await (const delta of upstream.stream(messages, signal)) console.info(delta)
	 * ```
	 */
	stream(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderTools,
		options?: ProviderStreamOptions,
	): AsyncGenerator<ProviderDelta, ProviderResult> {
		this.#calls += 1
		return this.#provider.stream(messages, signal, tools, options)
	}
}

/** Counts the requests one harness server answers and adds its headers to each answer. */
export class HarnessCounter {
	#requests = 0
	#bytes = 0
	#handler: (request: Request) => Promise<Response>
	#upstream: UpstreamCounter | undefined

	/**
	 * Creates a counter over a handler.
	 *
	 * @param handler - The handler each counted request reaches
	 * @param upstream - The provider whose calls `GET /count` also reports, where the handler has one
	 *
	 * @example
	 * ```ts
	 * const counter = new HarnessCounter(async () => new Response('ok'))
	 * ```
	 */
	constructor(handler: (request: Request) => Promise<Response>, upstream?: UpstreamCounter) {
		this.#handler = handler
		this.#upstream = upstream
	}

	/** Holds how many requests reached the handler. */
	get requests(): number {
		return this.#requests
	}

	/**
	 * Answers one request: a preflight with 204, `GET /count` with the requests, the range requests for
	 * a file's bytes (every range but `SIZE_PROBE`), and the upstream calls, and every other request
	 * through the handler, counted, each answer with `HARNESS_HEADERS`.
	 *
	 * @param request - The request
	 * @returns The answer
	 *
	 * @example
	 * ```ts
	 * await counter.answer(new Request('http://127.0.0.1/count'))
	 * ```
	 */
	async answer(request: Request): Promise<Response> {
		if (request.method === 'OPTIONS')
			return new Response(null, { status: 204, headers: HARNESS_HEADERS })
		if (request.method === 'GET' && new URL(request.url).pathname === '/count') {
			return Response.json(
				{ requests: this.#requests, bytes: this.#bytes, upstream: this.#upstream?.calls ?? 0 },
				{ headers: HARNESS_HEADERS },
			)
		}
		this.#requests += 1
		const range = request.headers.get('range')
		if (range !== null && range !== SIZE_PROBE) this.#bytes += 1
		const response = await this.#handler(request)
		const headers = new Headers(response.headers)
		for (const [name, value] of Object.entries(HARNESS_HEADERS)) headers.set(name, value)
		return new Response(response.body, { status: response.status, headers })
	}
}

/**
 * Loads one workspace module through the project's module runner and reads its named functions,
 * refusing a module that lacks one.
 *
 * @param context - The command's context
 * @param module - The module's path from the workspace root
 * @param names - The functions to read
 * @returns Each function by name
 *
 * @example
 * ```ts
 * const { buildTinyChatBase } = await loadCommandFunctions(context, COMMAND_MODULES.setup, ['buildTinyChatBase'])
 * ```
 */
export async function loadCommandFunctions(
	context: BrowserCommandContext,
	module: string,
	names: readonly string[],
): Promise<Readonly<Record<string, (...args: readonly unknown[]) => unknown>>> {
	const loaded: unknown = await context.project.vitest.import(module)
	return Object.fromEntries(
		names.map((name) => {
			const value: unknown =
				typeof loaded === 'object' && loaded !== null ? Reflect.get(loaded, name) : undefined
			if (typeof value !== 'function') throw new Error(`${module} exports no function ${name}.`)
			return [name, (...args: readonly unknown[]): unknown => Reflect.apply(value, undefined, args)]
		}),
	)
}

/**
 * Loads one workspace module's named class through the project's module runner, refusing a module
 * that lacks it.
 *
 * @param context - The command's context
 * @param module - The module's path from the workspace root
 * @param name - The class's name
 * @returns A function that constructs the class with its arguments
 *
 * @example
 * ```ts
 * const create = await loadCommandClass(context, COMMAND_MODULES.core, 'MemorySource')
 * ```
 */
export async function loadCommandClass(
	context: BrowserCommandContext,
	module: string,
	name: string,
): Promise<(...args: readonly unknown[]) => unknown> {
	const loaded: unknown = await context.project.vitest.import(module)
	const value: unknown =
		typeof loaded === 'object' && loaded !== null ? Reflect.get(loaded, name) : undefined
	if (typeof value !== 'function') throw new Error(`${module} exports no class ${name}.`)
	return (...args: readonly unknown[]): unknown => Reflect.construct(value, args)
}

/**
 * Serves a counted handler on a loopback port through `serveLoopback`, and closes it when the run
 * closes.
 *
 * @param context - The command's context
 * @param counter - The counted handler
 * @returns The server's origin
 *
 * @example
 * ```ts
 * const origin = await serveCounted(context, new HarnessCounter(handler))
 * ```
 */
export async function serveCounted(
	context: BrowserCommandContext,
	counter: HarnessCounter,
): Promise<string> {
	const { serveLoopback } = await loadCommandFunctions(context, COMMAND_MODULES.loopback, [
		'serveLoopback',
	])
	const loopback: unknown = await serveLoopback?.((request: unknown) =>
		request instanceof Request
			? counter.answer(request)
			: Promise.reject(new Error('A non-request reached the server.')),
	)
	const url: unknown =
		typeof loopback === 'object' && loopback !== null ? Reflect.get(loopback, 'url') : undefined
	const destroy: unknown =
		typeof loopback === 'object' && loopback !== null ? Reflect.get(loopback, 'destroy') : undefined
	if (typeof url !== 'string' || typeof destroy !== 'function') {
		throw new Error('serveLoopback returned no origin and teardown.')
	}
	context.project.vitest.onClose(async () => {
		await Reflect.apply(destroy, loopback, [])
	})
	return url
}

/**
 * Builds the tiny chat base `tests/setup.ts` builds, in Node.
 *
 * @param context - The command's context
 * @returns The base's bytes
 *
 * @example
 * ```ts
 * const base = await buildCommandBase(context)
 * ```
 */
export async function buildCommandBase(context: BrowserCommandContext): Promise<Uint8Array> {
	const { buildTinyChatBase } = await loadCommandFunctions(context, COMMAND_MODULES.setup, [
		'buildTinyChatBase',
	])
	const base: unknown = buildTinyChatBase?.()
	if (!(base instanceof Uint8Array)) throw new Error('buildTinyChatBase returned no bytes.')
	return base
}

/**
 * Creates a seeded learn provider over the tiny chat base in Node, on the serial executor in the
 * strict mode, writing `RELAY_TOKENS` tokens a reply.
 *
 * @param context - The command's context
 * @param seed - The sampler's seed
 * @returns The provider
 *
 * @example
 * ```ts
 * const provider = await createCommandProvider(context, 7)
 * ```
 */
export async function createCommandProvider(
	context: BrowserCommandContext,
	seed: number,
): Promise<unknown> {
	const { createBackbone, createLearnProvider, createSerialExecutor } = await loadCommandFunctions(
		context,
		COMMAND_MODULES.core,
		['createBackbone', 'createLearnProvider', 'createSerialExecutor'],
	)
	const source = (await loadCommandClass(context, COMMAND_MODULES.core, 'MemorySource'))(
		await buildCommandBase(context),
	)
	const backbone: unknown = await createBackbone?.(source, {
		executor: createSerialExecutor?.(),
		strict: true,
		limit: 128,
	})
	return createLearnProvider?.({ backbone, sampler: { seed }, limit: RELAY_TOKENS })
}

/**
 * Serves the tiny chat base by byte range through learn's `createRangeHandler`, counted.
 *
 * @param context - The command's context
 * @returns The server's origin and the base's URL
 *
 * @example
 * ```ts
 * const { url } = await commands.serve()
 * ```
 */
export async function serveBase(context: BrowserCommandContext): Promise<ServedFixture> {
	const { createRangeHandler } = await loadCommandFunctions(context, COMMAND_MODULES.server, [
		'createRangeHandler',
	])
	const source = (await loadCommandClass(context, COMMAND_MODULES.core, 'MemorySource'))(
		await buildCommandBase(context),
	)
	const handler: unknown = createRangeHandler?.({ source })
	if (typeof handler !== 'function') throw new Error('createRangeHandler returned no handler.')
	const origin = await serveCounted(
		context,
		new HarnessCounter(async (request) => {
			const response: unknown = await Reflect.apply(handler, undefined, [request])
			if (!(response instanceof Response))
				throw new Error('The range handler answered no response.')
			return response
		}),
	)
	return { origin, url: `${origin}/base.gguf` }
}

/**
 * Serves `createRelay` over a seeded learn provider on the tiny chat base, counted. The relay's
 * `authorize` admits every request, because the fixture listens on loopback for one run and the page
 * holds no credential.
 *
 * @param context - The command's context
 * @param options - The seed, and whether a page system message and page tools are admitted
 * @returns The server's origin and the relay's URL
 *
 * @example
 * ```ts
 * const { url } = await commands.relay({ seed: 7, system: false, tools: false })
 * ```
 */
export async function serveRelay(
	context: BrowserCommandContext,
	options: RelayCommandOptions,
): Promise<ServedFixture> {
	const provider: unknown = await createCommandProvider(context, options.seed)
	if (!isProvider(provider)) throw new Error('createLearnProvider returned no provider.')
	const upstream = new UpstreamCounter(provider)
	// Imported here, when the command first runs: the root config bundles this file into every config
	// load, and `vite build`'s config load crashed on Windows with an access violation while this
	// module imported `@orkestrel/agent`'s values at the top (journals `tmp/units/s2-harness-78`, `-79`).
	const { createRelay } = await import('@orkestrel/agent')
	const handler = createRelay({
		provider: upstream,
		authorize: () => true,
		limit: RELAY_LIMIT,
		system: { accept: options.system },
		tools: { accept: options.tools },
	})
	const origin = await serveCounted(context, new HarnessCounter(handler, upstream))
	return { origin, url: `${origin}/relay` }
}

/**
 * Writes the seeded learn provider's direct reply to messages in Node, with no relay between.
 *
 * @param context - The command's context
 * @param seed - The sampler's seed
 * @param messages - The conversation
 * @returns The provider's result
 *
 * @example
 * ```ts
 * await commands.reply(7, [{ id: 'm1', role: 'user', content: 'hi' }])
 * ```
 */
export async function writeReply(
	context: BrowserCommandContext,
	seed: number,
	messages: unknown,
): Promise<unknown> {
	const provider: unknown = await createCommandProvider(context, seed)
	if (!isProvider(provider)) throw new Error('createLearnProvider returned no provider.')
	if (!isMessages(messages)) throw new Error('The reply command takes a list of messages.')
	return provider.generate(messages, new AbortController().signal)
}

/**
 * Checks whether a value is a conversation the page sent: a list of messages, each with a string
 * `id`, `role`, and `content`.
 *
 * @param value - The value
 * @returns True if the value is such a list; false otherwise
 *
 * @example
 * ```ts
 * isMessages([{ id: 'm1', role: 'user', content: 'hi' }]) // true
 * ```
 */
export function isMessages(value: unknown): value is readonly Message[] {
	return (
		Array.isArray(value) &&
		value.every(
			(entry: unknown) =>
				typeof entry === 'object' &&
				entry !== null &&
				typeof Reflect.get(entry, 'id') === 'string' &&
				['system', 'user', 'assistant', 'tool'].includes(String(Reflect.get(entry, 'role'))) &&
				typeof Reflect.get(entry, 'content') === 'string',
		)
	)
}

/**
 * Reads the generation digest `computeGenerationParity` reads over the tiny chat base in Node.
 *
 * @param context - The command's context
 * @returns The digest and each case's tokens and reason
 *
 * @example
 * ```ts
 * (await commands.parity()).digest
 * ```
 */
export async function readParity(context: BrowserCommandContext): Promise<unknown> {
	const { computeGenerationParity } = await loadCommandFunctions(context, COMMAND_MODULES.setup, [
		'computeGenerationParity',
	])
	return computeGenerationParity?.(await buildCommandBase(context))
}

/**
 * Checks whether a value carries a provider's `stream` and `generate` methods and its `model`.
 *
 * @param value - The value
 * @returns True if the value is a provider; false otherwise
 *
 * @example
 * ```ts
 * isProvider(await createCommandProvider(context, 7)) // true
 * ```
 */
export function isProvider(value: unknown): value is ProviderInterface {
	return (
		typeof value === 'object' &&
		value !== null &&
		typeof Reflect.get(value, 'stream') === 'function' &&
		typeof Reflect.get(value, 'generate') === 'function' &&
		typeof Reflect.get(value, 'model') === 'string'
	)
}

export const commands: Readonly<NonNullable<BrowserConfigOptions['commands']>> = Object.freeze({
	serve: serveBase,
	relay: serveRelay,
	reply: writeReply,
	parity: readParity,
})
