// The service project's own setup for the harness `s2-read` runs: the page host that launches the
// pinned Chromium with the switch that selects the host's discrete graphics card and serves a cross-
// origin isolated page of learn's source, the Ollama stream reader and request builder the CPU arm
// interleaves with learn, the round statistics and the host's load, the sealed agreement requests,
// and the page replies' parsers. The module only
// exports; it reads no host object at import, and it loads Vite, the root configuration, and the
// browser resolver inside the one function that needs them. The rehearsal's daemon is
// `tests/setupStudy.ts`'s `createStudyGenerationFixture`, and each placement reads through
// `extractStudyGenerationPlacement`.
import type { BrowserPageInterface } from '@orkestrel/browser'
import type {
	BackboneInterface,
	ByteSourceInterface,
	DrafterInterface,
	ExecutorContext,
	ImageTensor,
	SequenceEntry,
	ShaderFeatures,
	TokenSpan,
	TokenizerInterface,
} from '@src/core'
import type { PlaywrightProviderOptions } from '@vitest/browser-playwright'
import type { SpeedReading } from './setup.js'
import type {
	PageAdapter,
	PageBackwardPerformanceReading,
	PageGeneration,
	PageGraphicsPerformanceReading,
	PageGreedy,
	PageSpeedRow,
	PageVisionPerformanceReading,
	PageWebGpuBatchReading,
} from './setupBrowser.js'
import type { RegistryFile } from './setupServer.js'
import type {
	StudyAgreementCriterion,
	StudyAgreementReplay,
	StudyAgreementRows,
	StudyGenerationPlacement,
} from '../studies/generation/index.js'
import { Browser } from '@orkestrel/browser/server'
import { decodeBase64 } from '@orkestrel/codec'
import {
	admitValue,
	createContract,
	isArray,
	isBoolean,
	isNumber,
	isRecord,
	isString,
	parseJSON,
	schemaToShape,
} from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import { computeHostBusy, readHostLoad } from '@orkestrel/test/server'
import { mkdirSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import {
	buildStudyAgreementVocabulary,
	computeStudyAgreementTokens,
	extractStudyGenerationPlacement,
	parseStudyAgreementReplay,
	selectStudyAgreementScenarios,
} from '../studies/generation/index.js'
import {
	BACKBONE_LIMIT,
	buildHeadGGUF,
	buildImageSequence,
	compileKernel,
	compileSchemaGrammar,
	countSequenceRows,
	createBackbone,
	createBatchScheduler,
	createDrafter,
	createEncoder,
	createHead,
	createKernelBackward,
	createKernelForward,
	createInferJudge,
	createInferProvider,
	createQwen35Format,
	createSharedWeights,
	createThreadExecutor,
	MemorySource,
	prepareImage,
	SchemaMask,
	UTF8_ENCODER,
} from '@src/core'
import { createRasterDecoder } from '@orkestrel/image'
import { createFileSource, createNodeThreadHost, createRangeHandler } from '@src/server'
import { StudyGenerationDaemon } from '../studies/generation/daemons/StudyGenerationDaemon.js'
import {
	buildProbeHeadFixtures,
	buildSeededProbeHeads,
	buildSpeedShape,
	collectGeneration,
	computeMedian,
	cutState,
	PROBE_CATEGORIES,
	PROBE_QUESTIONS,
	readGenerationSpeed,
	SPEED_PREFILL,
} from './setup.js'
import {
	OLLAMA_MODELS,
	QWEN35_ROOT,
	readModelFiles,
	serveLoopback,
	WORKSPACE_ROOT,
} from './setupServer.js'
import {
	findStudyQwen35Body,
	parseStudyQwenArm,
	readStudyOllamaExecutable,
	readStudyPort,
	readStudyProfile,
	readStudyQwen35SetRequests,
	STUDY_QWEN_REPLAY,
} from './setupStudy.js'

export const HARNESS_SWITCH = '--force_high_performance_gpu'

/** Holds the argument that turns Chromium's sandbox off; Chromium refuses to start as root on Linux without it. */
export const HARNESS_SANDBOX = '--no-sandbox'

/** Holds the path, from the workspace root, of the empty document the page host serves. */
export const HARNESS_DOCUMENT = '/tests/services/ollama/fixtures/harness.html'

/** Holds the path, from the workspace root, of the module whose page arms the page host calls. */
export const HARNESS_MODULE = '/tests/setupBrowser.ts'

/** Lists the page arms of `HARNESS_MODULE` the page host calls by name, and no other. */
export const HARNESS_PAGE_ARMS: readonly string[] = Object.freeze([
	'readPageHost',
	'readPageAgreement',
	'readPageGreedy',
	'readPageSpeed',
	'readPageJudge',
	'readPageKernels',
	'readPageGeneration',
	'readPageGraphicsPerformance',
	'readPageBackwardPerformance',
	'readPageWebGpuBatch',
	'readPageVisionPerformance',
])

/** Holds the directory, under the workspace's `tmp/`, where the harness writes its readings and Vite its cache. */
export const HARNESS_ROOT = join(WORKSPACE_ROOT, 'tmp', 'harness')

/** Holds the workers each CPU arm runs on: 15, one fewer than the host's 16 logical processors. */
export const HARNESS_WORKERS = 15

/** Holds the paired rounds each interleaved arm reads, after its unread warm round 0. */
export const HARNESS_ROUNDS = 5

/** Holds the prompt length, in tokens, of each prefill reading. */
export const HARNESS_PREFILL = 256

/** Holds the greedy tokens each decode reading generates. */
export const HARNESS_DECODE = 48

/** Holds the context length every request to the dedicated daemon names. */
export const HARNESS_CONTEXT = 2048

/** Holds the backbone limit of each speed arm. */
export const HARNESS_LIMIT = 512

/** Holds the proposals each draft round makes, Ollama's `draft_num_predict`. */
export const HARNESS_COUNT = 2

/** Holds the environment variable that sizes each smoke case: the scenarios, rounds, calls, or repeats one smoke case reads. */
export const HARNESS_SMOKE_VARIABLE = 'LEARN_HARNESS_SMOKE'

/**
 * Reads the size each smoke case runs at from `HARNESS_SMOKE_VARIABLE`: the count of scenarios,
 * rounds, calls, or repeats one smoke case reads on the real file, 1 when the variable is unset. A
 * smoke case shows its arm runs whole on the real file and times one unit of it, claiming no time.
 *
 * @remarks
 * Read inside the function, never at import, so each ticket sets it for its own run. Thrown when the
 * variable holds anything but a positive integer written without a leading zero.
 *
 * @returns The count
 *
 * @example
 * ```ts
 * readHarnessSmoke() // 1 when LEARN_HARNESS_SMOKE is unset
 * ```
 */
export function readHarnessSmoke(): number {
	const value = process.env[HARNESS_SMOKE_VARIABLE]
	if (value === undefined) return 1
	const count = Number(value)
	if (!/^[1-9][0-9]*$/u.test(value) || !Number.isSafeInteger(count)) {
		throw new Error(
			`${HARNESS_SMOKE_VARIABLE} holds a positive integer; it holds ${JSON.stringify(value)}.`,
		)
	}
	return count
}

/** Holds the headers a model file's answers carry, so a cross-origin isolated page reads them by range. */
export const MODEL_HEADERS: Readonly<Record<string, string>> = Object.freeze({
	'access-control-allow-origin': '*',
	'access-control-allow-headers': 'range',
	'access-control-expose-headers': 'content-range, content-length, accept-ranges',
	'cross-origin-resource-policy': 'cross-origin',
})

/** Lists the three sealed draft prompts the decode readings run, each by its name. */
export const HARNESS_PROMPTS: ReadonlyArray<{ readonly name: string; readonly question: string }> =
	Object.freeze([
		Object.freeze({ name: 'moon', question: 'Write three facts about the moon.' }),
		Object.freeze({ name: 'week', question: 'List the days of the week in order.' }),
		Object.freeze({ name: 'product', question: 'What is 12 times 12? Answer in one sentence.' }),
	])

/** Lists the words a request's label opens with, so that no two requests share a cached prefix. */
export const HARNESS_LABELS: readonly string[] = Object.freeze([
	'Amber',
	'Birch',
	'Cobalt',
	'Dune',
	'Ember',
	'Fjord',
	'Garnet',
	'Harbor',
])

/** Configures the page host: whether the switch is on, and the bound of each of its calls. */
export interface HarnessPageOptions {
	/** If `true`, launches Chromium with `HARNESS_SWITCH`; if `false`, with no switch. */
	readonly switched: boolean
	/** Holds the milliseconds each launch, navigation, and page call may take. */
	readonly timeout: number
}

/** Holds an open page host: the page, the origin its server listens on, and its teardown. */
export interface HarnessPage {
	/** Holds the page, on the cross-origin isolated document `HARNESS_DOCUMENT` names. */
	readonly page: BrowserPageInterface
	/** Holds the origin of the Vite server that serves the page and learn's source. */
	readonly origin: string
	/** Holds the process id of the Chromium the page host launched. */
	readonly pid: number
	/** Closes the page, the browser, and the server, in that order. */
	readonly destroy: () => Promise<void>
}

/** Configures one Chromium launch of the page host. */
export interface HarnessLaunchOptions {
	/** If `true`, adds `HARNESS_SWITCH`; if `false`, adds no switch. */
	readonly switched: boolean
	/** If `true`, adds `HARNESS_SANDBOX`, as a launch by root on Linux needs; if `false`, keeps the sandbox. */
	readonly root: boolean
}

/** Holds one Chromium launch of the page host. */
export interface HarnessLaunch {
	/** Holds the path of the Chromium to launch. */
	readonly executable: string
	/** Holds the arguments the launch passes, the browser resolver's first. */
	readonly args: readonly string[]
}

/** Holds one streamed Ollama generation: when it was sent, when each token arrived, and its counts. */
export interface OllamaGeneration {
	/** Holds the `performance.now()` reading when the request was sent. */
	readonly started: number
	/** Holds the `performance.now()` reading when each token's line arrived. */
	readonly times: readonly number[]
	/** Holds the generated text. */
	readonly text: string
	/** Holds `prompt_eval_count`, or `NaN` when the last line carries none. */
	readonly prompt: number
	/** Holds `prompt_eval_duration` in milliseconds, or `NaN`. */
	readonly prefill: number
	/** Holds `eval_count`, or `NaN`. */
	readonly tokens: number
	/** Holds `eval_duration` in milliseconds, or `NaN`. */
	readonly decode: number
	/** Holds `draft_count`, where the daemon reports one. */
	readonly drafted?: number
	/** Holds `draft_accepted_count`, where the daemon reports one. */
	readonly accepted?: number
}

/** Holds one generate request to the dedicated daemon, in Ollama's wire shape. */
export interface OllamaRequest {
	readonly model: string
	readonly prompt: string
	readonly raw: true
	readonly stream: true
	readonly keep_alive: string
	readonly options: Readonly<Record<string, number>>
}

/** Holds one round's inputs for one model: a prefill prompt and the generation prompts, per Ollama arm. */
export interface HarnessInputs {
	/** Holds one prefill prompt per Ollama arm. */
	readonly prefill: readonly string[]
	/** Holds, per Ollama arm, one generation prompt per entry of `HARNESS_PROMPTS`. */
	readonly generation: ReadonlyArray<readonly string[]>
}

/** Holds the spread of one measure's readings: the count, the median, and the lowest and highest. */
export interface Spread {
	readonly count: number
	readonly median: number
	readonly low: number
	readonly high: number
}

/** Holds one timed learn generation: its tokens, when it started, and when each token arrived. */
export interface TimedGeneration {
	readonly tokens: readonly number[]
	readonly started: number
	readonly times: readonly number[]
}

/** Holds one page agreement request: the scenario, its prompt's tokens, and Ollama's forced ids, absent where the recording reads none. */
export interface AgreementRequest {
	readonly id: string
	readonly tokens: readonly number[]
	readonly ids?: readonly number[]
}

/** Names the part of the sealed read one ticket holds: the control subset, or either half of the full set. */
export type AgreementPart = 'subset' | 'first' | 'second'

/**
 * Builds the page host's Chromium launch from the browser resolver's options: its executable path,
 * and its arguments followed by `HARNESS_SANDBOX` for root and `HARNESS_SWITCH` when switched.
 *
 * @remarks
 * Thrown when the resolver names no executable path, as it does for a channel or an endpoint
 * override, because the switch reaches only a browser the page host launches. An argument the
 * resolver already names is not added twice.
 *
 * @param resolved - The options `resolveBrowser` returned
 * @param options - Whether the switch is on, and whether the launch runs as root on Linux
 * @returns The executable and its arguments
 *
 * @example
 * ```ts
 * buildHarnessLaunch(
 * 	{ launchOptions: { executablePath: '/browsers/chrome' } },
 * 	{ switched: true, root: false },
 * ).args // ['--force_high_performance_gpu']
 * ```
 */
export function buildHarnessLaunch(
	resolved: PlaywrightProviderOptions,
	options: HarnessLaunchOptions,
): HarnessLaunch {
	const executable = resolved.launchOptions?.executablePath
	if (executable === undefined) {
		throw new Error(
			'The page host launches the pinned Chromium by its path; the resolver named a channel or an endpoint, which the switch cannot reach.',
		)
	}
	const args = resolved.launchOptions?.args ?? []
	const added = [
		...(options.root ? [HARNESS_SANDBOX] : []),
		...(options.switched ? [HARNESS_SWITCH] : []),
	]
	return { executable, args: [...args, ...added.filter((arg) => !args.includes(arg))] }
}

/**
 * Opens the page host: a Vite server over the workspace root with the `src:browser` project's
 * aliases, pre-bundled dependencies, and cross-origin isolation headers, and the pinned Chromium,
 * launched headless as `buildHarnessLaunch` composes it, on `HARNESS_DOCUMENT`.
 *
 * @remarks
 * Loads `vite`, the root configuration, and `configs/browsers.ts` inside the call. Vite's cache sits
 * under `HARNESS_ROOT`. Thrown as `buildHarnessLaunch` throws. It never attaches to a Chromium that
 * is already listening, whose switches it cannot set.
 *
 * @param options - Whether the switch is on, and each call's bound
 * @returns The open host, which the caller destroys
 *
 * @example
 * ```ts
 * const host = await openHarnessPage({ switched: true, timeout: 120_000 })
 * await host.destroy()
 * ```
 */
export async function openHarnessPage(options: HarnessPageOptions): Promise<HarnessPage> {
	const { createServer } = await import('vite')
	const { srcBrowser } = await import('../vite.config.js')
	const { resolveBrowser, resolvePinnedBrowser } = await import('../configs/browsers.js')
	const launch = buildHarnessLaunch(
		resolveBrowser(resolvePinnedBrowser(), process.platform, process.env),
		{
			switched: options.switched,
			root: process.platform === 'linux' && process.getuid?.() === 0,
		},
	)
	const project = srcBrowser()
	mkdirSync(HARNESS_ROOT, { recursive: true })
	const server = await createServer({
		configFile: false,
		root: WORKSPACE_ROOT,
		...(project.resolve === undefined ? {} : { resolve: project.resolve }),
		optimizeDeps: { ...(project.optimizeDeps ?? {}), noDiscovery: true },
		publicDir: false,
		cacheDir: join(HARNESS_ROOT, 'vite'),
		logLevel: 'error',
		appType: 'mpa',
		server: {
			host: '127.0.0.1',
			port: 0,
			...(project.server?.headers === undefined ? {} : { headers: project.server.headers }),
			fs: { allow: [WORKSPACE_ROOT] },
			hmr: false,
			watch: null,
		},
	})
	await server.listen()
	const origin = requireValue(server.resolvedUrls?.local[0], 'the page server’s origin').replace(
		/\/$/u,
		'',
	)
	const browser = new Browser({
		headless: true,
		executable: launch.executable,
		cdp: { discover: false },
		timeout: options.timeout,
		args: launch.args,
	})
	try {
		await browser.connect()
		const page = await browser.create({
			url: `${origin}${HARNESS_DOCUMENT}`,
			timeout: options.timeout,
		})
		return {
			page,
			origin,
			pid: requireValue(browser.pid, 'the launched browser’s process id'),
			destroy: async () => {
				await page.close()
				await browser.close()
				await browser.destroy()
				await server.close()
			},
		}
	} catch (cause) {
		await browser.destroy()
		await server.close()
		throw cause
	}
}

/**
 * Builds the expression that imports `HARNESS_MODULE` in the page and calls one of its page arms
 * with an input, which the page receives as JSON.
 *
 * @remarks
 * Thrown when `arm` is not a member of `HARNESS_PAGE_ARMS`, so no other code reaches the page.
 *
 * @param arm - The page arm's name
 * @param input - The arm's input, a JSON value
 * @returns The expression
 *
 * @example
 * ```ts
 * buildPageCall('readPageHost', { workers: 15 })
 * ```
 */
export function buildPageCall(arm: string, input: unknown): string {
	if (!HARNESS_PAGE_ARMS.includes(arm)) {
		throw new Error(
			`The page host calls only ${HARNESS_PAGE_ARMS.join(', ')}; it was asked for ${JSON.stringify(arm).slice(0, 80)}.`,
		)
	}
	return `import(${JSON.stringify(HARNESS_MODULE)}).then((module) => module[${JSON.stringify(arm)}](${JSON.stringify(input)}))`
}

/**
 * Reads the value of a `Runtime.evaluate` reply: its `result.value`, or a throw that names the page's
 * exception.
 *
 * @param reply - The CDP reply
 * @returns The value the page returned
 *
 * @example
 * ```ts
 * readPageReply({ result: { type: 'number', value: 2 } }) // 2
 * ```
 */
export function readPageReply(reply: unknown): unknown {
	if (!isRecord(reply)) throw new Error('The page answered no evaluation reply.')
	const { exceptionDetails, result } = reply
	if (isRecord(exceptionDetails)) {
		const exception = exceptionDetails.exception
		const text = isRecord(exception) && isString(exception.description) ? exception.description : ''
		throw new Error(
			`The page arm threw: ${text.length > 0 ? text : JSON.stringify(exceptionDetails).slice(0, 400)}`,
		)
	}
	if (!isRecord(result)) throw new Error('The page’s evaluation reply carries no result.')
	return result.value
}

/**
 * Calls one page arm on the host's page through the page's main world, awaiting the promise it
 * returns and reading its value back as JSON.
 *
 * @param host - The open page host
 * @param arm - The page arm's name, a member of `HARNESS_PAGE_ARMS`
 * @param input - The arm's input, a JSON value
 * @param timeout - The milliseconds the call may take
 * @returns The value the arm resolved with
 *
 * @example
 * ```ts
 * await callHarnessPage(host, 'readPageHost', { workers: 15 }, 60_000)
 * ```
 */
export async function callHarnessPage(
	host: HarnessPage,
	arm: string,
	input: unknown,
	timeout: number,
): Promise<unknown> {
	return readPageReply(
		await host.page.send(
			'Runtime.evaluate',
			{ expression: buildPageCall(arm, input), awaitPromise: true, returnByValue: true },
			{ timeout },
		),
	)
}

/**
 * Renders a Qwen3.5 chat prompt with thinking off, its user turn opened by a label when one is given.
 *
 * @param question - The user's question
 * @param label - The label the turn opens with, or undefined for none
 * @returns The raw prompt
 *
 * @example
 * ```ts
 * renderQwenPrompt('Write three facts about the moon.')
 * ```
 */
export function renderQwenPrompt(question: string, label?: string): string {
	const content = label === undefined ? question : `${label}. ${question}`
	return `<|im_start|>user\n${content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
}

/**
 * Renders a SmolLM2 chat prompt whose user turn opens with a label.
 *
 * @param question - The user's question
 * @param label - The label the turn opens with
 * @returns The raw prompt
 *
 * @example
 * ```ts
 * renderSmolPrompt('List the days of the week in order.', 'Amber 00')
 * ```
 */
export function renderSmolPrompt(question: string, label: string): string {
	return `<|im_start|>user\n${label}. ${question}<|im_end|>\n<|im_start|>assistant\n`
}

/**
 * Renders the label of one request slot in one round, a word of `HARNESS_LABELS` and the two digits.
 *
 * @param round - The round
 * @param slot - The request's slot in the round
 * @returns The label
 *
 * @example
 * ```ts
 * renderHarnessLabel(0, 2) // 'Cobalt 02'
 * ```
 */
export function renderHarnessLabel(round: number, slot: number): string {
	return `${HARNESS_LABELS[(round * 3 + slot) % HARNESS_LABELS.length] ?? ''} ${round}${slot}`
}

/**
 * Builds the inputs of one round for one model: one prefill prompt of `HARNESS_PREFILL` tokens and the
 * `HARNESS_PROMPTS` generation prompts, per Ollama arm, each opened by its own label.
 *
 * @param family - `qwen` for the Qwen3.5 file, which reads a second, drafted Ollama arm, or `smol`
 * @param tokenizer - The model's tokenizer
 * @param readme - The text the prefill prompt is cut from
 * @param round - The round
 * @returns The inputs
 *
 * @example
 * ```ts
 * buildHarnessInputs('smol', backbone.tokenizer, readme, 0).generation[0]?.length // 3
 * ```
 */
export function buildHarnessInputs(
	family: 'qwen' | 'smol',
	tokenizer: TokenizerInterface,
	readme: string,
	round: number,
): HarnessInputs {
	const arms = family === 'qwen' ? [0, 1] : [0]
	return {
		prefill: arms.map((arm) =>
			requireValue(
				cutState(tokenizer, `${renderHarnessLabel(round, arm)}. ${readme}`, HARNESS_PREFILL),
				`a ${HARNESS_PREFILL}-token prompt`,
			),
		),
		generation: arms.map((arm) =>
			HARNESS_PROMPTS.map((entry, index) => {
				const label = renderHarnessLabel(round, arm * 3 + index + 2)
				return family === 'qwen'
					? renderQwenPrompt(entry.question, label)
					: renderSmolPrompt(entry.question, label)
			}),
		),
	}
}

/**
 * Builds one greedy generate request to the dedicated daemon, raw and streamed, with no penalty.
 *
 * @param model - The model's name in the daemon's store
 * @param prompt - The raw prompt
 * @param predict - The tokens to generate
 * @param draft - The proposals each draft round makes, or undefined to leave the daemon's default
 * @returns The request
 *
 * @example
 * ```ts
 * buildOllamaRequest('s2-read:smol', prompt, 48).options.num_predict // 48
 * ```
 */
export function buildOllamaRequest(
	model: string,
	prompt: string,
	predict: number,
	draft?: number,
): OllamaRequest {
	return {
		model,
		prompt,
		raw: true,
		stream: true,
		keep_alive: '30m',
		options: {
			temperature: 0,
			repeat_penalty: 1,
			presence_penalty: 0,
			num_ctx: HARNESS_CONTEXT,
			num_predict: predict,
			...(draft === undefined ? {} : { draft_num_predict: draft }),
		},
	}
}

/**
 * Checks that a daemon's origin is a dedicated loopback origin: `127.0.0.1` on a named port other
 * than Ollama's default 11434.
 *
 * @param url - The origin
 * @returns The origin, unchanged
 *
 * @example
 * ```ts
 * checkDedicatedOrigin('http://127.0.0.1:11449') // 'http://127.0.0.1:11449'
 * ```
 */
export function checkDedicatedOrigin(url: string): string {
	const parsed = new URL(url)
	if (parsed.hostname !== '127.0.0.1' || parsed.port === '' || parsed.port === '11434') {
		throw new Error(`The origin ${url} is no dedicated loopback origin.`)
	}
	return url
}

/**
 * Summarizes one measure's readings: their count, their median as `computeMedian` reads it, and the
 * lowest and highest. Refuses an empty list and any reading that is not a finite positive number.
 *
 * @param values - The readings
 * @returns The spread
 *
 * @example
 * ```ts
 * summarizeSpread([3, 1, 2]) // { count: 3, median: 2, low: 1, high: 3 }
 * ```
 */
export function summarizeSpread(values: readonly number[]): Spread {
	if (values.length === 0 || !values.every((value) => Number.isFinite(value) && value > 0)) {
		throw new Error(
			`A spread reads finite positive values; it was given ${JSON.stringify(values)}.`,
		)
	}
	return {
		count: values.length,
		median: computeMedian(values),
		low: Math.min(...values),
		high: Math.max(...values),
	}
}

/**
 * Summarizes paired ratios, each round's top reading over its bottom one.
 *
 * @param top - The numerators, by round
 * @param bottom - The denominators, by round
 * @returns The ratios' spread
 *
 * @example
 * ```ts
 * summarizeRatio([2, 4], [1, 2]).median // 2
 * ```
 */
export function summarizeRatio(top: readonly number[], bottom: readonly number[]): Spread {
	if (top.length !== bottom.length) {
		throw new Error(
			`Paired ratios read equal counts; the sides hold ${top.length} and ${bottom.length}.`,
		)
	}
	return summarizeSpread(top.map((value, index) => value / (bottom[index] ?? Number.NaN)))
}

/**
 * Times one learn generation: when it started and when each token arrived.
 *
 * @param generator - The generation
 * @returns The tokens and their arrival times
 *
 * @example
 * ```ts
 * await timeGeneration(backbone.generate(prompt, { limit: 48 }))
 * ```
 */
export async function timeGeneration(
	generator: ReturnType<BackboneInterface['generate']>,
): Promise<TimedGeneration> {
	const started = performance.now()
	const tokens: number[] = []
	const times: number[] = []
	for (;;) {
		const step = await generator.next()
		if (step.done === true) return { tokens, started, times }
		tokens.push(step.value)
		times.push(performance.now())
	}
}

/**
 * Computes the tokens per second after the first token, from the tokens' arrival times.
 *
 * @param times - Each token's arrival time, in milliseconds
 * @returns The rate, or `NaN` when fewer than two tokens arrived
 *
 * @example
 * ```ts
 * computeTokenRate([0, 50, 100]) // 20
 * ```
 */
export function computeTokenRate(times: readonly number[]): number {
	const first = times[0] ?? Number.NaN
	const last = times.at(-1) ?? Number.NaN
	return times.length < 2 ? Number.NaN : (1000 * (times.length - 1)) / (last - first)
}

/**
 * Empties a backbone's cache before a timed run: an embed of one token of another id leaves a hybrid
 * base's list empty and a Llama base's prefix unshared.
 *
 * @param backbone - The backbone
 * @param sequence - The sequence the timed run reads next
 *
 * @example
 * ```ts
 * await emptyBackboneCache(backbone, prompt)
 * ```
 */
export async function emptyBackboneCache(
	backbone: BackboneInterface,
	sequence: readonly SequenceEntry[],
): Promise<void> {
	await backbone.embed([sequence[0] === 1 ? 2 : 1], 1)
}

/**
 * Splits a stream's text, which arrived in timed pieces, into its complete lines on `\r\n` or `\n`,
 * NDJSON's terminator, each with the time of the piece that completed it. Text after the last
 * terminator is no line.
 *
 * @param arrived - Each piece's text and its arrival time, in arrival order
 * @returns Each complete line and its time
 *
 * @example
 * ```ts
 * readArrivedLines([['{"a":1}\n{"b"', 5], [':2}\n', 9]]) // [['{"a":1}', 5], ['{"b":2}', 9]]
 * ```
 */
export function readArrivedLines(
	arrived: ReadonlyArray<readonly [text: string, time: number]>,
): ReadonlyArray<readonly [line: string, time: number]> {
	const text = arrived.map(([piece]) => piece).join('')
	const ends = arrived.reduce<readonly number[]>(
		(offsets, [piece]) => [...offsets, (offsets.at(-1) ?? 0) + piece.length],
		[],
	)
	const terminators = [...text.matchAll(/\r\n|\n/gu)].map(
		(match) => [match.index, match.index + match[0].length] as const,
	)
	return terminators.map(([at, end], index) => {
		const start = terminators[index - 1]?.[1] ?? 0
		const piece = ends.findIndex((offset) => offset >= end)
		return [text.slice(start, at), arrived[piece]?.[1] ?? Number.NaN] as const
	})
}

/**
 * Reads one numeric member of a record, `NaN` where it is absent or not a number.
 *
 * @param record - The record
 * @param key - The member's key
 * @returns The number, or `NaN`
 *
 * @example
 * ```ts
 * readNumberMember({ eval_count: 3 }, 'eval_count') // 3
 * ```
 */
export function readNumberMember(record: Readonly<Record<string, unknown>>, key: string): number {
	const value = record[key]
	return isNumber(value) ? value : Number.NaN
}

/**
 * Streams one generate request to a daemon and times it from the send to each token's line.
 *
 * @remarks
 * Splits the stream on `\r\n` or `\n`, NDJSON's terminator, and throws when a line carries Ollama's
 * `error` or the answer is not `ok`.
 *
 * @param url - The daemon's dedicated origin
 * @param request - The request
 * @returns The generation's timings and counts
 *
 * @example
 * ```ts
 * await readOllamaGeneration(url, buildOllamaRequest(name, prompt, 48))
 * ```
 */
export async function readOllamaGeneration(
	url: string,
	request: OllamaRequest,
): Promise<OllamaGeneration> {
	const started = performance.now()
	const response = await fetch(new URL('/api/generate', url), {
		method: 'POST',
		body: JSON.stringify(request),
		signal: AbortSignal.timeout(120_000),
	})
	if (!response.ok || response.body === null) {
		throw new Error(`Ollama answered ${response.status}: ${await response.text()}`)
	}
	const decoder = new TextDecoder()
	const arrived: Array<readonly [text: string, time: number]> = []
	for await (const chunk of response.body) {
		arrived.push([decoder.decode(chunk, { stream: true }), performance.now()])
	}
	// The stream's end completes a last line that carries no terminator, at its last piece's time.
	arrived.push([`${decoder.decode()}\n`, arrived.at(-1)?.[1] ?? performance.now()])
	const records = readArrivedLines(arrived).flatMap(([line, time]) => {
		const value = parseJSON(line)
		return isRecord(value) ? [[value, time] as const] : []
	})
	const failure = records.find(([value]) => isString(value.error))
	if (failure !== undefined) throw new Error(String(failure[0].error))
	const pieces = records.filter(([value]) => isString(value.response) && value.response !== '')
	const last = records.findLast(([value]) => value.done === true)?.[0] ?? {}
	return {
		started,
		times: pieces.map(([, time]) => time),
		text: pieces.map(([value]) => String(value.response)).join(''),
		prompt: readNumberMember(last, 'prompt_eval_count'),
		prefill: readNumberMember(last, 'prompt_eval_duration') / 1e6,
		tokens: readNumberMember(last, 'eval_count'),
		decode: readNumberMember(last, 'eval_duration') / 1e6,
		...(isNumber(last.draft_count) ? { drafted: last.draft_count } : {}),
		...(isNumber(last.draft_accepted_count) ? { accepted: last.draft_accepted_count } : {}),
	}
}

/** Describes one model of the CPU arm: its family, its name in the daemon's store, its backbone, and its control and draft. */
export interface CpuModel {
	readonly family: 'qwen' | 'smol'
	readonly name: string
	readonly backbone: BackboneInterface
	/** Holds the same file on one worker, the control that must read apart, where the arm reads one. */
	readonly single?: BackboneInterface
	/** True if the one-worker control's prefill is timed too; false or absent otherwise. */
	readonly prefilled?: boolean
	/** Holds the drafter of the drafted arm, where the arm reads one. */
	readonly drafter?: DrafterInterface
}

/** Holds one row of the CPU arm: the model, the arm, the measure, the prompt's name, the round, and the value. */
export interface CpuRow {
	readonly model: string
	readonly arm: string
	readonly measure: 'prefill' | 'decode' | 'first' | 'total'
	readonly prompt: string
	readonly round: number
	readonly value: number
}

/** Holds one check of the CPU arm: the round, the model, the arm, the prompt, and the counts both sides read. */
export interface CpuCheck {
	readonly round: number
	readonly model: string
	readonly arm: string
	readonly prompt: string
	readonly learn: number
	readonly ollama?: number
}

/**
 * Reads learn's CPU against a dedicated daemon on the same files, interleaved round by round: per
 * model, one cold prefill of `HARNESS_PREFILL` tokens on each side, then each `HARNESS_PROMPTS`
 * prompt's greedy decode of `HARNESS_DECODE` tokens on each arm, the order turning every round.
 * The prefill reads `single` too where the model sets `prefilled`.
 * Learn's arms are `learn`, `again` (the identical side), `drafted` where a drafter is given, and
 * `single` where a one-worker control is given; Ollama's arms are `ollama` and, beside a drafter,
 * `ollamaDrafted` at `HARNESS_COUNT` proposals. Round 0 warms every arm and the reader skips it.
 *
 * @param url - The daemon's dedicated origin
 * @param models - The models, each loaded in learn and in the daemon's store
 * @param readme - The text the prefill prompts are cut from
 * @param rounds - The rounds after the warm round
 * @returns Every row, every count check, and each round's placement
 *
 * @example
 * ```ts
 * const reading = await readCpuRounds(url, models, readme, HARNESS_ROUNDS)
 * ```
 */
export async function readCpuRounds(
	url: string,
	models: readonly CpuModel[],
	readme: string,
	rounds: number,
): Promise<{
	readonly rows: readonly CpuRow[]
	readonly checks: readonly CpuCheck[]
	readonly placements: ReadonlyArray<readonly StudyGenerationPlacement[]>
}> {
	const rows: CpuRow[] = []
	const checks: CpuCheck[] = []
	const placements: Array<readonly StudyGenerationPlacement[]> = []
	for (const round of Array.from({ length: rounds + 1 }, (_, index) => index)) {
		for (const model of models) {
			const inputs = buildHarnessInputs(model.family, model.backbone.tokenizer, readme, round)
			const drafting = model.drafter !== undefined
			const arms = [
				{ arm: 'learn', backbone: model.backbone, drafter: undefined, cap: HARNESS_DECODE },
				{ arm: 'again', backbone: model.backbone, drafter: undefined, cap: HARNESS_DECODE },
				...(model.drafter === undefined
					? []
					: [
							{
								arm: 'drafted',
								backbone: model.backbone,
								drafter: model.drafter,
								cap: HARNESS_DECODE,
							},
						]),
				...(model.single === undefined
					? []
					: [{ arm: 'single', backbone: model.single, drafter: undefined, cap: 16 }]),
			]
			const prefill = inputs.prefill[0] ?? ''
			const tokens = model.backbone.tokenizer.encode(prefill)
			const prefills = [
				...arms
					.filter(
						({ arm }) =>
							arm === 'learn' || arm === 'again' || (arm === 'single' && model.prefilled === true),
					)
					.map(({ arm, backbone }) => async () => {
						await emptyBackboneCache(backbone, tokens)
						const begun = performance.now()
						await backbone.predict(tokens)
						rows.push({
							model: model.family,
							arm,
							measure: 'prefill',
							prompt: 'prefill',
							round,
							value: (1000 * tokens.length) / (performance.now() - begun),
						})
					}),
				...['ollama'].map((arm) => async () => {
					const reply = await readOllamaGeneration(
						url,
						buildOllamaRequest(model.name, prefill, 1, drafting ? 0 : undefined),
					)
					rows.push({
						model: model.family,
						arm,
						measure: 'prefill',
						prompt: 'prefill',
						round,
						value: (1000 * reply.prompt) / reply.prefill,
					})
					checks.push({
						round,
						model: model.family,
						arm,
						prompt: 'prefill',
						learn: tokens.length,
						ollama: reply.prompt,
					})
				}),
			]
			for (const step of round % 2 === 0 ? prefills : prefills.toReversed()) await step()
			for (const [index, entry] of HARNESS_PROMPTS.entries()) {
				const steps = [
					...arms.map(({ arm, backbone, drafter, cap }) => async () => {
						const prompt = backbone.tokenizer.encode(inputs.generation[0]?.[index] ?? '')
						await emptyBackboneCache(backbone, prompt)
						const run = await timeGeneration(
							backbone.generate(prompt, {
								limit: cap,
								...(drafter === undefined ? {} : { drafter }),
							}),
						)
						const readings: ReadonlyArray<readonly [CpuRow['measure'], number]> = [
							['decode', computeTokenRate(run.times)],
							['first', (run.times[0] ?? Number.NaN) - run.started],
							['total', (run.times.at(-1) ?? Number.NaN) - run.started],
						]
						for (const [measure, value] of readings) {
							rows.push({ model: model.family, arm, measure, prompt: entry.name, round, value })
						}
						checks.push({
							round,
							model: model.family,
							arm,
							prompt: entry.name,
							learn: prompt.length,
						})
					}),
					...[
						{ arm: 'ollama', slot: 0, count: drafting ? 0 : undefined },
						...(drafting ? [{ arm: 'ollamaDrafted', slot: 1, count: HARNESS_COUNT }] : []),
					].map(({ arm, slot, count }) => async () => {
						const text = inputs.generation[slot]?.[index] ?? ''
						const reply = await readOllamaGeneration(
							url,
							buildOllamaRequest(model.name, text, HARNESS_DECODE, count),
						)
						rows.push({
							model: model.family,
							arm,
							measure: 'decode',
							prompt: entry.name,
							round,
							value: (1000 * (reply.tokens - 1)) / reply.decode,
						})
						rows.push({
							model: model.family,
							arm,
							measure: 'first',
							prompt: entry.name,
							round,
							value: (reply.times[0] ?? Number.NaN) - reply.started,
						})
						rows.push({
							model: model.family,
							arm,
							measure: 'total',
							prompt: entry.name,
							round,
							value: (reply.times.at(-1) ?? Number.NaN) - reply.started,
						})
						checks.push({
							round,
							model: model.family,
							arm,
							prompt: entry.name,
							learn: model.backbone.tokenizer.encode(text).length,
							ollama: reply.prompt,
						})
					}),
				]
				for (const step of round % 2 === 0 ? steps : steps.toReversed()) await step()
			}
		}
		placements.push(
			extractStudyGenerationPlacement(
				parseJSON(await (await fetch(new URL('/api/ps', url))).text()),
			),
		)
	}
	return { rows, checks, placements }
}

/** Holds one round's `learn` and `again` rates for the prefill or one prompt of the CPU arm. */
export interface CpuPair {
	readonly round: number
	readonly prompt: string
	readonly learn: number
	readonly again: number
}

/** Holds the CPU arm's summary for one model: each ratio's spread, the checks, the placement, and the daemon's stop. */
export interface CpuArm {
	/** Holds Ollama's prefill rate over learn's. */
	readonly prefill: Spread
	/** Holds Ollama's decode rate over learn's, per prompt. */
	readonly decodes: readonly Spread[]
	/** Holds Ollama's drafted decode rate over learn's drafted one, per prompt; empty where the model reads no draft. */
	readonly drafted: readonly Spread[]
	/** Holds learn's decode rate over its identical side's, per prompt. */
	readonly calibration: readonly Spread[]
	/** Holds learn's decode rate over its one-worker control's, per prompt. */
	readonly control: readonly Spread[]
	/** Holds learn's prefill rate over its identical side's. */
	readonly prefillCalibration: Spread
	/** Holds learn's prefill rate over the one-worker control's, present where its prefill ran. */
	readonly prefillControl?: Spread
	/** Holds, per round past round 0, the `learn` and `again` rates of the prefill and each prompt. */
	readonly pairs: readonly CpuPair[]
	/** Holds every check where learn and Ollama counted one prompt otherwise. */
	readonly mismatched: readonly CpuCheck[]
	/** True if every model sat on the CPU, `size_vram` 0, in every round; false otherwise. */
	readonly placed: boolean
	/** Holds the share of processor time the host spent busy during the reading. */
	readonly busy: number
	/** True if the daemon stopped and its port was free after; false otherwise. */
	readonly stopped: boolean
}

/**
 * Reads the CPU arm on one model: prepares and starts the dedicated daemon on the `qwen` profile's
 * loopback origin with the model in a store under `HARNESS_ROOT`, loads learn's backbone on
 * `HARNESS_WORKERS` workers, its one-worker control, and for Qwen3.5 its drafter, runs
 * `readCpuRounds`, and stops the daemon.
 *
 * @param family - `qwen` for Qwen3.5-0.8B `q8_0` with its draft file, or `smol` for SmolLM2-135M-Instruct `q8_0`
 * @param rounds - The rounds after the warm round
 * @returns The summary
 *
 * @example
 * ```ts
 * (await readCpuArm('smol', HARNESS_ROUNDS)).prefill.median
 * ```
 */
export async function readCpuArm(family: 'qwen' | 'smol', rounds: number): Promise<CpuArm> {
	const url = checkDedicatedOrigin(
		requireValue((await readStudyProfile('qwen')).provider, 'the qwen profile’s provider').url,
	)
	const port = Number(new URL(url).port)
	if (!(await readStudyPort(port))) throw new Error(`The daemon's port ${port} is taken.`)
	const readme = (await readModelFiles()).readme
	const file =
		family === 'qwen'
			? join(QWEN35_ROOT, 'model.gguf')
			: requireValue(OLLAMA_MODELS[0], 'the q8_0 file').path
	const draft = join(QWEN35_ROOT, 'draft.gguf')
	const name = `s2-read:${family}`
	const daemon = new StudyGenerationDaemon({
		executable: readStudyOllamaExecutable(),
		url,
		store: join(HARNESS_ROOT, 'store'),
		workspace: '.',
	})
	const prepared = await daemon.prepare([
		family === 'qwen' ? { name, file, draft } : { name, file },
	])
	await daemon.start(prepared.map((model) => ({ name: model.name, digest: model.digest })))
	const summary = await readLoadedCpuArm(url, family, file, readme, rounds).catch(
		async (cause: unknown) => {
			await daemon.stop()
			throw cause
		},
	)
	const stopped = await daemon.stop()
	return { ...summary, stopped: stopped && (await readStudyPort(port)) }
}

/**
 * Loads the CPU arm's backbones for one model against a started daemon, runs `readCpuRounds`, and
 * destroys them, summarizing each ratio.
 *
 * @param url - The started daemon's origin
 * @param family - The model's family
 * @param file - The model's file
 * @param readme - The text the prefill prompts are cut from
 * @param rounds - The rounds after the warm round
 * @returns The summary, apart from the daemon's stop
 *
 * @example
 * ```ts
 * await readLoadedCpuArm(url, 'smol', path, readme, HARNESS_ROUNDS)
 * ```
 */
export async function readLoadedCpuArm(
	url: string,
	family: 'qwen' | 'smol',
	file: string,
	readme: string,
	rounds: number,
): Promise<Omit<CpuArm, 'stopped'>> {
	const name = `s2-read:${family}`
	const draft = join(QWEN35_ROOT, 'draft.gguf')
	const before = readHostLoad()
	const held: Array<{ destroy(): Promise<void> }> = []
	try {
		const backbone = await createBackbone(await createFileSource(file), {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: false,
			limit: HARNESS_LIMIT,
		})
		held.push(backbone)
		const single = await createBackbone(await createFileSource(file), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
			strict: false,
			limit: HARNESS_LIMIT,
		})
		held.push(single)
		const drafter =
			family === 'qwen'
				? await createDrafter(await createFileSource(draft), {
						backbone,
						executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
						count: HARNESS_COUNT,
					})
				: undefined
		held.unshift(...(drafter === undefined ? [] : [drafter]))
		const prefilled = family === 'smol'
		const { rows, checks, placements } = await readCpuRounds(
			url,
			[
				{
					family,
					name,
					backbone,
					single,
					prefilled,
					...(drafter === undefined ? {} : { drafter }),
				},
			],
			readme,
			rounds,
		)
		const names = HARNESS_PROMPTS.map((entry) => entry.name)
		const learnPrefill = readCpuValues(rows, family, 'learn', 'prefill', 'prefill')
		return {
			prefill: summarizeRatio(
				readCpuValues(rows, family, 'ollama', 'prefill', 'prefill'),
				readCpuValues(rows, family, 'learn', 'prefill', 'prefill'),
			),
			decodes: names.map((prompt) =>
				summarizeRatio(
					readCpuValues(rows, family, 'ollama', 'decode', prompt),
					readCpuValues(rows, family, 'learn', 'decode', prompt),
				),
			),
			drafted:
				drafter === undefined
					? []
					: names.map((prompt) =>
							summarizeRatio(
								readCpuValues(rows, family, 'ollamaDrafted', 'decode', prompt),
								readCpuValues(rows, family, 'drafted', 'decode', prompt),
							),
						),
			calibration: names.map((prompt) =>
				summarizeRatio(
					readCpuValues(rows, family, 'learn', 'decode', prompt),
					readCpuValues(rows, family, 'again', 'decode', prompt),
				),
			),
			control: names.map((prompt) =>
				summarizeRatio(
					readCpuValues(rows, family, 'learn', 'decode', prompt),
					readCpuValues(rows, family, 'single', 'decode', prompt),
				),
			),
			prefillCalibration: summarizeRatio(
				learnPrefill,
				readCpuValues(rows, family, 'again', 'prefill', 'prefill'),
			),
			...(prefilled
				? {
						prefillControl: summarizeRatio(
							learnPrefill,
							readCpuValues(rows, family, 'single', 'prefill', 'prefill'),
						),
					}
				: {}),
			pairs: ['prefill', ...names].flatMap((prompt) => {
				const measure = prompt === 'prefill' ? 'prefill' : 'decode'
				const again = readCpuValues(rows, family, 'again', measure, prompt)
				return readCpuValues(rows, family, 'learn', measure, prompt).map((learn, index) => ({
					round: index + 1,
					prompt,
					learn,
					again: again[index] ?? Number.NaN,
				}))
			}),
			mismatched: checks.filter(
				(check) => check.ollama !== undefined && check.ollama !== check.learn,
			),
			placed:
				placements.every((round) => round.length > 0) &&
				placements.flat().every((placement) => placement.vram === 0),
			busy: computeHostBusy(before, readHostLoad()),
		}
	} finally {
		await Promise.all(held.map((entry) => entry.destroy()))
	}
}

/**
 * Reads one measure of the CPU arm's rows for one model, arm, and prompt, round by round, past the
 * warm round 0.
 *
 * @param rows - The rows
 * @param model - The model's family
 * @param arm - The arm
 * @param measure - The measure
 * @param prompt - The prompt's name, `prefill` for the prefill
 * @returns The values, in round order
 *
 * @example
 * ```ts
 * readCpuValues(rows, 'smol', 'learn', 'decode', 'moon')
 * ```
 */
export function readCpuValues(
	rows: readonly CpuRow[],
	model: string,
	arm: string,
	measure: CpuRow['measure'],
	prompt: string,
): readonly number[] {
	return rows
		.filter(
			(row) =>
				row.round > 0 &&
				row.model === model &&
				row.arm === arm &&
				row.measure === measure &&
				row.prompt === prompt,
		)
		.toSorted((one, two) => one.round - two.round)
		.map((row) => row.value)
}

/**
 * Serves one model file by byte range through learn's `createRangeHandler` on a loopback port, each
 * answer carrying the CORS and `Cross-Origin-Resource-Policy` headers an isolated page on the page
 * host's origin needs, a preflight answered with 204.
 *
 * @param source - The file's bytes
 * @returns The file's URL and the server's teardown
 *
 * @example
 * ```ts
 * const served = await serveModelFile(await createFileSource(path))
 * await served.destroy()
 * ```
 */
export async function serveModelFile(
	source: ByteSourceInterface,
): Promise<{ readonly url: string; readonly destroy: () => Promise<void> }> {
	const handler = createRangeHandler({ source, headers: MODEL_HEADERS, piece: 2 ** 26 })
	const loopback = await serveLoopback(async (request) =>
		request.method === 'OPTIONS'
			? new Response(null, { status: 204, headers: MODEL_HEADERS })
			: handler(request),
	)
	return { url: `${loopback.url}/model.gguf`, destroy: () => loopback.destroy() }
}

/**
 * Fits agreement requests to a tiny base for the rehearsal: each id taken modulo the base's
 * vocabulary, and each prompt cut so its prompt and forced ids fit the base's limit, the scenario
 * count kept.
 *
 * @param requests - The real requests
 * @param vocabulary - The tiny base's vocabulary size
 * @param limit - The tiny base's limit
 * @returns One fitted request per real one
 *
 * @example
 * ```ts
 * fitAgreementRequests([{ id: 'a', tokens: [300, 2], ids: [9] }], 16, 3)
 * ```
 */
export function fitAgreementRequests(
	requests: readonly AgreementRequest[],
	vocabulary: number,
	limit: number,
): readonly AgreementRequest[] {
	return requests.map(({ id, tokens, ids }) => {
		const forced = (ids ?? []).slice(0, Math.floor(limit / 2)).map((token) => token % vocabulary)
		return {
			id,
			tokens: tokens
				.slice(0, Math.max(1, limit - forced.length - 1))
				.map((token) => token % vocabulary),
			...(ids === undefined ? {} : { ids: forced }),
		}
	})
}

/**
 * Reads the committed replay of the Qwen3.5 set, refusing a file that holds none.
 *
 * @returns The replay
 *
 * @example
 * ```ts
 * (await readAgreementReplay()).recording.continuations.size // 310
 * ```
 */
export async function readAgreementReplay(): Promise<StudyAgreementReplay> {
	return requireValue(
		parseStudyAgreementReplay(await readFile(STUDY_QWEN_REPLAY.path, 'utf8')),
		`the replay in ${STUDY_QWEN_REPLAY.path}`,
	)
}

/**
 * Selects the scenarios of one part of the sealed read: the control subset, its `long` stratum cut
 * to its first main scenario, or either half of the scenarios every `bar` criterion selects, in id
 * order.
 *
 * @param criteria - The replay's criteria
 * @param continuations - The replay's continuations
 * @param part - The part
 * @returns The scenarios' ids, sorted
 *
 * @example
 * ```ts
 * selectAgreementPart(criteria, continuations, 'first').length // half the full set's scenarios
 * ```
 */
export function selectAgreementPart(
	criteria: readonly StudyAgreementCriterion[],
	continuations: StudyAgreementRows['continuations'],
	part: AgreementPart,
): readonly string[] {
	const chosen =
		part === 'subset'
			? criteria
					.filter((criterion) => criterion.id.endsWith('-subset'))
					.map((criterion) =>
						criterion.assertion.stratum === 'long'
							? {
									...criterion,
									assertion: { ...criterion.assertion, main: criterion.assertion.main.slice(0, 1) },
								}
							: criterion,
					)
			: criteria.filter((criterion) => criterion.goal === 'learn' && criterion.id.endsWith('-bar'))
	const ids = [
		...new Set(
			chosen.flatMap(
				(criterion) => selectStudyAgreementScenarios(criterion.assertion, continuations).scenarios,
			),
		),
	].toSorted()
	const half = Math.ceil(ids.length / 2)
	return part === 'first' ? ids.slice(0, half) : part === 'second' ? ids.slice(half) : ids
}

/**
 * Builds the page's agreement requests over selected scenarios: each prompt's tokens and Ollama's
 * forced ids as `StudyAgreementReader.read` maps them, the ids absent where the recording maps none.
 *
 * @param replay - The replay
 * @param ids - The scenarios
 * @param tokenizer - The file's tokenizer
 * @param size - The file's vocabulary size
 * @returns One request per scenario the replay holds a prompt and a continuation for
 *
 * @example
 * ```ts
 * buildAgreementRequests(replay, ids, backbone.tokenizer, 248_320)
 * ```
 */
export function buildAgreementRequests(
	replay: StudyAgreementReplay,
	ids: readonly string[],
	tokenizer: TokenizerInterface,
	size: number,
): readonly AgreementRequest[] {
	const { prompts, continuations } = replay.recording
	const vocabulary = buildStudyAgreementVocabulary(tokenizer, size)
	return ids.flatMap((id) => {
		const prompt = prompts.get(id)
		const continuation = continuations.get(id)
		if (prompt === undefined || continuation === undefined) return []
		const tokens = tokenizer.encode(prompt)
		const outcome = computeStudyAgreementTokens(tokens.length, continuation, vocabulary)
		return [{ id, tokens: [...tokens], ...(outcome.success ? { ids: [...outcome.value] } : {}) }]
	})
}

/**
 * Writes one part's page readings under `HARNESS_ROOT`, so a later ticket's verdict reads both halves.
 *
 * @param part - The part
 * @param rows - The part's reads and harness faults
 * @returns The written file's path
 *
 * @example
 * ```ts
 * await writeAgreementPart('first', rows)
 * ```
 */
export async function writeAgreementPart(
	part: AgreementPart,
	rows: Pick<StudyAgreementRows, 'readings' | 'harness'>,
): Promise<string> {
	const path = join(HARNESS_ROOT, `agreement-${part}.json`)
	mkdirSync(dirname(path), { recursive: true })
	await writeFile(
		path,
		`${JSON.stringify({ readings: [...rows.readings], harness: [...rows.harness] })}\n`,
	)
	return path
}

/**
 * Reads one part's page readings that `writeAgreementPart` wrote, refusing a missing or malformed file.
 *
 * @param part - The part
 * @returns The part's reads and harness faults
 *
 * @example
 * ```ts
 * (await readAgreementPart('first')).readings.size
 * ```
 */
export async function readAgreementPart(
	part: AgreementPart,
): Promise<Pick<StudyAgreementRows, 'readings' | 'harness'>> {
	const path = join(HARNESS_ROOT, `agreement-${part}.json`)
	return requireValue(
		parseStudyQwenArm(parseJSON(await readFile(path, 'utf8'))),
		`the page readings in ${path}`,
	)
}

/**
 * Parses the adapter a page reading recorded: its vendor, architecture, and fallback flag.
 *
 * @param value - The page's `adapter` member
 * @returns The adapter, or undefined when the reading recorded none or it is malformed
 *
 * @example
 * ```ts
 * parsePageAdapter({ vendor: 'nvidia', architecture: 'turing', fallback: false })?.fallback // false
 * ```
 */
export function parsePageAdapter(value: unknown): PageAdapter | undefined {
	return isRecord(value) &&
		isString(value.vendor) &&
		isString(value.architecture) &&
		typeof value.fallback === 'boolean'
		? { vendor: value.vendor, architecture: value.architecture, fallback: value.fallback }
		: undefined
}

/**
 * Parses a page agreement read: its reads and harness faults as `parseStudyQwenArm` reads them, its
 * load and read times, the backbone's digest, and the adapter.
 *
 * @param value - The page's reply
 * @returns The read, or undefined when the reply is malformed
 *
 * @example
 * ```ts
 * parseAgreementReply(await callHarnessPage(host, 'readPageAgreement', input, 290_000))
 * ```
 */
export function parseAgreementReply(value: unknown):
	| {
			readonly rows: Pick<StudyAgreementRows, 'readings' | 'harness'>
			readonly load: number
			readonly read: number
			readonly custody: string
			readonly adapter?: PageAdapter
	  }
	| undefined {
	if (
		!isRecord(value) ||
		!isNumber(value.load) ||
		!isNumber(value.read) ||
		!isString(value.custody)
	) {
		return undefined
	}
	const rows = parseStudyQwenArm(value.rows)
	const adapter = parsePageAdapter(value.adapter)
	return rows === undefined
		? undefined
		: {
				rows,
				load: value.load,
				read: value.read,
				custody: value.custody,
				...(adapter === undefined ? {} : { adapter }),
			}
}

/**
 * Parses a page speed reading's rows, refusing a row whose round, side, measure, prompt, or value is
 * malformed.
 *
 * @param value - The page's reply
 * @returns The rows, or undefined when the reply or any row is malformed
 *
 * @example
 * ```ts
 * parseSpeedRows({ rows: [{ round: 0, side: 'graphics', measure: 'first', prompt: 0, value: 9 }] })?.length // 1
 * ```
 */
export function parseSpeedRows(value: unknown): readonly PageSpeedRow[] | undefined {
	if (!isRecord(value) || !isArray(value.rows)) return undefined
	const rows = value.rows.flatMap((row) => {
		if (!isRecord(row) || !isNumber(row.round) || !isNumber(row.prompt) || !isNumber(row.value)) {
			return []
		}
		const side = PAGE_SIDES.find((entry) => entry === row.side)
		const measure = PAGE_MEASURES.find((entry) => entry === row.measure)
		return side === undefined || measure === undefined
			? []
			: [{ round: row.round, side, measure, prompt: row.prompt, value: row.value }]
	})
	return rows.length === value.rows.length ? rows : undefined
}

/** Lists the sides a page speed reading names. */
export const PAGE_SIDES: ReadonlyArray<PageSpeedRow['side']> = Object.freeze([
	'graphics',
	'again',
	'workers',
])

/** Lists the measures a page speed reading names. */
export const PAGE_MEASURES: ReadonlyArray<PageSpeedRow['measure']> = Object.freeze([
	'prefill',
	'decode',
	'first',
])

/**
 * Reads one measure of a speed reading's rows for one side and prompt, round by round, past the warm
 * round 0.
 *
 * @param rows - The rows
 * @param side - The side
 * @param measure - The measure
 * @param prompt - The prompt's index, -1 for the prefill
 * @returns The values, in round order
 *
 * @example
 * ```ts
 * readSpeedValues(rows, 'graphics', 'decode', 0)
 * ```
 */
export function readSpeedValues(
	rows: readonly PageSpeedRow[],
	side: PageSpeedRow['side'],
	measure: PageSpeedRow['measure'],
	prompt: number,
): readonly number[] {
	return rows
		.filter(
			(row) =>
				row.round > 0 && row.side === side && row.measure === measure && row.prompt === prompt,
		)
		.toSorted((one, two) => one.round - two.round)
		.map((row) => row.value)
}

/**
 * Parses a list of number lists, such as a page judge reading's `repeats`.
 *
 * @param value - The page's member
 * @returns The lists, or undefined when any entry is not a list of numbers
 *
 * @example
 * ```ts
 * parseNumberLists([[1, 2], [3]]) // [[1, 2], [3]]
 * ```
 */
export function parseNumberLists(value: unknown): ReadonlyArray<readonly number[]> | undefined {
	if (!isArray(value)) return undefined
	const lists = value.flatMap((entry) =>
		isArray(entry) && entry.every(isNumber) ? [entry.filter(isNumber)] : [],
	)
	return lists.length === value.length ? lists : undefined
}

/**
 * Parses a page kernel timing's rows: each side, format, token count, and repeat times.
 *
 * @param value - The page's reply
 * @returns The rows, or undefined when the reply or any row is malformed
 *
 * @example
 * ```ts
 * parseKernelRows({ rows: [] }) // []
 * ```
 */
export function parseKernelRows(value: unknown):
	| ReadonlyArray<{
			readonly side: string
			readonly format: string
			readonly count: number
			readonly rows: number
			readonly columns: number
			readonly times: readonly number[]
	  }>
	| undefined {
	if (!isRecord(value) || !isArray(value.rows)) return undefined
	const rows = value.rows.flatMap((row) =>
		isRecord(row) &&
		isString(row.side) &&
		isString(row.format) &&
		isNumber(row.count) &&
		isNumber(row.rows) &&
		isNumber(row.columns) &&
		isArray(row.times) &&
		row.times.every(isNumber)
			? [
					{
						side: row.side,
						format: row.format,
						count: row.count,
						rows: row.rows,
						columns: row.columns,
						times: row.times.filter(isNumber),
					},
				]
			: [],
	)
	return rows.length === value.rows.length ? rows : undefined
}

/**
 * Parses a page generation: its tokens, its load and first-token times, its rate, and the adapter.
 *
 * @param value - The page's reply
 * @returns The generation, or undefined when the reply is malformed
 *
 * @example
 * ```ts
 * parseGenerationReply({ tokens: [1], load: 2, first: 3, rate: 4 })?.tokens // [1]
 * ```
 */
export function parseGenerationReply(value: unknown): PageGeneration | undefined {
	if (
		!isRecord(value) ||
		!isArray(value.tokens) ||
		!value.tokens.every(isNumber) ||
		!isNumber(value.load) ||
		!isNumber(value.first) ||
		!isNumber(value.rate)
	) {
		return undefined
	}
	const adapter = parsePageAdapter(value.adapter)
	return {
		tokens: value.tokens.filter(isNumber),
		load: value.load,
		first: value.first,
		rate: value.rate,
		...(adapter === undefined ? {} : { adapter }),
	}
}

/**
 * Parses a page greedy reading: per prompt, the graphics half's tokens and the CPU half's tokens and
 * margins.
 *
 * @param value - The page's reply
 * @returns The readings and the adapter, or undefined when the reply or any reading is malformed
 *
 * @example
 * ```ts
 * parseGreedyReply({ readings: [{ graphics: [1], cpu: [1], margins: [2] }] })?.readings.length // 1
 * ```
 */
export function parseGreedyReply(
	value: unknown,
): { readonly readings: readonly PageGreedy[]; readonly adapter?: PageAdapter } | undefined {
	if (!isRecord(value) || !isArray(value.readings)) return undefined
	const listed = value.readings
	const adapter = parsePageAdapter(value.adapter)
	const readings = listed.flatMap((entry) =>
		isRecord(entry) &&
		isArray(entry.graphics) &&
		entry.graphics.every(isNumber) &&
		isArray(entry.cpu) &&
		entry.cpu.every(isNumber) &&
		isArray(entry.margins) &&
		entry.margins.every(isNumber)
			? [
					{
						graphics: entry.graphics.filter(isNumber),
						cpu: entry.cpu.filter(isNumber),
						margins: entry.margins.filter(isNumber),
					},
				]
			: [],
	)
	return readings.length === listed.length
		? { readings, ...(adapter === undefined ? {} : { adapter }) }
		: undefined
}

/**
 * Finds the first position where a CPU greedy reply is not decisive: its top two logits under
 * `margin` apart. A reply decisive at every position returns its length.
 *
 * @param margins - The CPU reply's top-two gap at each position, in nats
 * @param margin - The decisive margin, in nats
 * @returns The position
 *
 * @example
 * ```ts
 * findUndecided([2, 1.5, 0.4, 3], 1) // 2
 * ```
 */
export function findUndecided(margins: readonly number[], margin: number): number {
	const index = margins.findIndex((gap) => !(gap >= margin))
	return index === -1 ? margins.length : index
}

/** Lists the arms of the draft timing, in the order an even round runs them: the plain run, its identical side, and the drafted run. */
export const HARNESS_DRAFT_ARMS: ReadonlyArray<{ readonly arm: string; readonly draft: boolean }> =
	Object.freeze([
		Object.freeze({ arm: 'learn', draft: false }),
		Object.freeze({ arm: 'again', draft: false }),
		Object.freeze({ arm: 'drafted', draft: true }),
	])

/** Holds one run of the draft timing: the prompt's name, the arm, the round, the total time, and the tokens. */
export interface DraftRow {
	readonly prompt: string
	readonly arm: string
	readonly round: number
	/** Holds the milliseconds from the generation's start to its last token. */
	readonly total: number
	readonly tokens: readonly number[]
}

/** Holds the draft timing's summary for one prompt, over the read rounds. */
export interface DraftPrompt {
	/** Holds the prompt's name in `HARNESS_PROMPTS`. */
	readonly prompt: string
	/** Holds the drafted run's total time over the plain run's, by round. */
	readonly ratio: Spread
	/** Holds the identical side's total time over the plain run's, by round. */
	readonly identical: Spread
	/** Holds the drafted run's total times, in milliseconds. */
	readonly drafted: Spread
	/** Holds the plain run's total times, in milliseconds. */
	readonly plain: Spread
	/** True if every arm's tokens equal the plain run's in its round, the unread round's included; false otherwise. */
	readonly equal: boolean
}

/** Holds the draft timing's reading: the files' digests, each prompt's summary, the runs, and the host's load. */
export interface DraftArm {
	/** Holds the backbone's digest. */
	readonly digest: string
	/** Holds the draft file's digest. */
	readonly draft: string
	readonly prompts: readonly DraftPrompt[]
	/** Holds the count of runs read, the unread round's included. */
	readonly rows: number
	/** Holds the share of processor time the host spent busy during the reading. */
	readonly busy: number
}

/**
 * Reads claim 6's timing: generation with the draft against without it on Qwen3.5-0.8B's `q8_0` file
 * and its draft file, in the fast mode on `HARNESS_WORKERS` workers at `HARNESS_LIMIT`, each
 * `HARNESS_PROMPTS` prompt rendered unsalted with thinking off and generating `HARNESS_DECODE`
 * greedy tokens, the draft at `HARNESS_COUNT` proposals. Each round runs every prompt on each
 * `HARNESS_DRAFT_ARMS` arm on an emptied cache, the order turning every round; round 0 warms every
 * arm and the summary skips it.
 *
 * @remarks
 * `s2-draft-trim`'s solo reading (journal `s2-draft-trim-17`) read 0.955, 0.864, and 0.864 by this
 * method. Thrown as `summarizeRatio` throws on an empty or non-finite reading.
 *
 * @param rounds - The rounds after the warm round
 * @returns The reading
 *
 * @example
 * ```ts
 * (await readDraftArm(HARNESS_ROUNDS)).prompts.map((entry) => entry.ratio.median)
 * ```
 */
export async function readDraftArm(rounds: number): Promise<DraftArm> {
	const before = readHostLoad()
	const backbone = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
		executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
		strict: false,
		limit: HARNESS_LIMIT,
	})
	try {
		const drafter = await createDrafter(await createFileSource(join(QWEN35_ROOT, 'draft.gguf')), {
			backbone,
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			count: HARNESS_COUNT,
		})
		try {
			const rows: DraftRow[] = []
			for (const round of Array.from({ length: rounds + 1 }, (_, index) => index)) {
				for (const entry of HARNESS_PROMPTS) {
					const prompt = backbone.tokenizer.encode(renderQwenPrompt(entry.question))
					const arms = round % 2 === 0 ? HARNESS_DRAFT_ARMS : HARNESS_DRAFT_ARMS.toReversed()
					for (const { arm, draft } of arms) {
						await emptyBackboneCache(backbone, prompt)
						const run = await timeGeneration(
							backbone.generate(prompt, {
								limit: HARNESS_DECODE,
								...(draft ? { drafter } : {}),
							}),
						)
						rows.push({
							prompt: entry.name,
							arm,
							round,
							total: (run.times.at(-1) ?? Number.NaN) - run.started,
							tokens: run.tokens,
						})
					}
				}
			}
			return {
				digest: backbone.digest,
				draft: drafter.digest,
				prompts: HARNESS_PROMPTS.map(({ name }) => {
					const own = rows.filter((row) => row.prompt === name)
					const [plain = [], again = [], drafted = []] = HARNESS_DRAFT_ARMS.map(({ arm }) =>
						own.filter((row) => row.arm === arm && row.round > 0).map((row) => row.total),
					)
					return {
						prompt: name,
						ratio: summarizeRatio(drafted, plain),
						identical: summarizeRatio(again, plain),
						drafted: summarizeSpread(drafted),
						plain: summarizeSpread(plain),
						equal: own.every(
							(row) =>
								row.tokens.join(',') ===
								own
									.find((other) => other.round === row.round && other.arm === 'learn')
									?.tokens.join(','),
						),
					}
				}),
				rows: rows.length,
				busy: computeHostBusy(before, readHostLoad()),
			}
		} finally {
			await drafter.destroy()
		}
	} finally {
		await backbone.destroy()
	}
}

/** Names the sealed `images` request whose one image, 650 × 490 pixels, prepares to a 640 × 480 grid of 300 rows. */
export const HARNESS_IMAGE_SCENARIO = 'images-004'

/** Holds the grid the image of `HARNESS_IMAGE_SCENARIO` prepares to on Qwen3.5-0.8B's projector. */
export const HARNESS_IMAGE_GRID: ImageTensor['grid'] = Object.freeze({
	width: 640,
	height: 480,
	columns: 20,
	rows: 15,
})

/** Holds the name the image arm's model takes in the dedicated daemon's store. */
export const HARNESS_IMAGE_MODEL = 's2-read:image'

/** Holds the tokens each image request to the dedicated daemon generates: more than one, so the reply streams a line with text even when its first token's bytes end inside a character. */
export const HARNESS_IMAGE_PREDICT = 4

/** Lists the arms of the image arm, in the order an even round runs them: learn, its identical side, and Ollama. */
export const HARNESS_IMAGE_ARMS: readonly string[] = Object.freeze(['learn', 'again', 'ollama'])

/** Holds one generate request to the dedicated daemon that carries images, in Ollama's wire shape. */
export interface OllamaImageRequest extends OllamaRequest {
	/** Holds each image, as Base64 text. */
	readonly images: readonly string[]
}

/** Holds one reading of the image arm: the arm, the round, the time to the first token, and the prompt's rows. */
export interface ImageRow {
	readonly arm: string
	readonly round: number
	/** Holds the milliseconds from the request's start to its first token. */
	readonly value: number
	/** Holds the prompt's rows: learn's sequence rows, or Ollama's `prompt_eval_count`. */
	readonly count: number
}

/** Holds the image arm's summary: the first-token ratios, each side's times, the counts, the grid, the placement, and the daemon's stop. */
export interface ImageArm {
	/** Holds learn's time to the first token over Ollama's, by round. */
	readonly ratio: Spread
	/** Holds the identical side's time to the first token over learn's, by round. */
	readonly identical: Spread
	/** Holds learn's times to the first token, in milliseconds. */
	readonly learn: Spread
	/** Holds Ollama's time to the first token in each round, in milliseconds, the warm round 0 first. */
	readonly ollama: readonly number[]
	/** Holds, per round, the prompt rows each learn side counted and Ollama counted, in `HARNESS_IMAGE_ARMS` order. */
	readonly counts: ReadonlyArray<readonly number[]>
	/** Holds the grid the image prepared to. */
	readonly grid: ImageTensor['grid']
	/** Holds the backbone's and the projector's digests. */
	readonly digests: readonly string[]
	/** True if the model sat on the CPU, `size_vram` 0, in every round; false otherwise. */
	readonly placed: boolean
	/** Holds the share of processor time the host spent busy during the reading. */
	readonly busy: number
	/** True if the daemon stopped and its port was free after; false otherwise. */
	readonly stopped: boolean
}

/**
 * Reads claim 8's first-token row: the image prompt of `HARNESS_IMAGE_SCENARIO`, sent to a dedicated
 * daemon on the `qwen` profile's loopback origin with Qwen3.5-0.8B's `q8_0` file and its projector in
 * a store under `HARNESS_ROOT`, against learn on the same files over `HARNESS_WORKERS` workers in the
 * fast mode, interleaved by `readLoadedImageArm`; then stops the daemon.
 *
 * @remarks
 * Thrown when the daemon's port is taken, or when the sealed request carries no prompt or image.
 *
 * @param rounds - The rounds after the warm round
 * @returns The summary
 *
 * @example
 * ```ts
 * (await readImageArm(HARNESS_ROUNDS)).ratio.median
 * ```
 */
export async function readImageArm(rounds: number): Promise<ImageArm> {
	const url = checkDedicatedOrigin(
		requireValue((await readStudyProfile('qwen')).provider, 'the qwen profile’s provider').url,
	)
	const port = Number(new URL(url).port)
	if (!(await readStudyPort(port))) throw new Error(`The daemon's port ${port} is taken.`)
	const body = findStudyQwen35Body(
		await readStudyQwen35SetRequests('images'),
		HARNESS_IMAGE_SCENARIO,
	)
	const daemon = new StudyGenerationDaemon({
		executable: readStudyOllamaExecutable(),
		url,
		store: join(HARNESS_ROOT, 'store'),
		workspace: '.',
	})
	const prepared = await daemon.prepare([
		{
			name: HARNESS_IMAGE_MODEL,
			file: join(QWEN35_ROOT, 'model.gguf'),
			projector: join(QWEN35_ROOT, 'projector.gguf'),
		},
	])
	await daemon.start(prepared.map((model) => ({ name: model.name, digest: model.digest })))
	const summary = await readLoadedImageArm(url, body, rounds).catch(async (cause: unknown) => {
		await daemon.stop()
		throw cause
	})
	const stopped = await daemon.stop()
	return { ...summary, stopped: stopped && (await readStudyPort(port)) }
}

/**
 * Reads the image arm against a started daemon: loads learn's backbone and encoder, then per round
 * opens the sealed prompt's user turn with the round's label, so no request shares a cached prefix
 * with an earlier one, and times the first token on each `HARNESS_IMAGE_ARMS` arm, the order turning
 * every round. A learn side times the image's Base64 decode, its decode and preparation, the encode,
 * and the first token on an emptied cache; Ollama's side times the request from its send to the first
 * token's line. Round 0 warms every arm and the ratios skip it.
 *
 * @param url - The started daemon's origin
 * @param body - The sealed request's body, with its `prompt` and its `images`
 * @param rounds - The rounds after the warm round
 * @returns The summary, apart from the daemon's stop
 *
 * @example
 * ```ts
 * await readLoadedImageArm(url, body, HARNESS_ROUNDS)
 * ```
 */
export async function readLoadedImageArm(
	url: string,
	body: Readonly<Record<string, unknown>>,
	rounds: number,
): Promise<Omit<ImageArm, 'stopped'>> {
	const { prompt, images } = body
	const image = isArray(images) ? images[0] : undefined
	if (!isString(prompt) || !isString(image)) {
		throw new Error(`The sealed ${HARNESS_IMAGE_SCENARIO} request carries no prompt or image.`)
	}
	const before = readHostLoad()
	const backbone = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
		executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
		strict: false,
		limit: HARNESS_LIMIT,
	})
	try {
		const encoder = await createEncoder(
			await createFileSource(join(QWEN35_ROOT, 'projector.gguf')),
			{
				executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
				strict: false,
			},
		)
		try {
			const grid = prepareImage(
				createRasterDecoder(requireValue(decodeBase64(image), 'the image’s bytes'), {
					png: { checksum: false, strict: false },
				}).decode(),
				encoder.projector,
			).grid
			const rows: ImageRow[] = []
			const placements: Array<readonly StudyGenerationPlacement[]> = []
			for (const round of Array.from({ length: rounds + 1 }, (_, index) => index)) {
				const text = prompt.replace(
					'<|im_start|>user\n',
					`<|im_start|>user\n${renderHarnessLabel(round, 0)}. `,
				)
				const steps = [
					...HARNESS_IMAGE_ARMS.filter((arm) => arm !== 'ollama').map((arm) => async () => {
						await emptyBackboneCache(backbone, backbone.tokenizer.encode(text))
						const begun = performance.now()
						const raster = createRasterDecoder(
							requireValue(decodeBase64(image), 'the image’s bytes'),
							{ png: { checksum: false, strict: false } },
						).decode()
						const embedding = await encoder.encode(prepareImage(raster, encoder.projector))
						const sequence = buildImageSequence(backbone.tokenizer, text, [embedding])
						const run = await timeGeneration(backbone.generate(sequence, { limit: 1 }))
						rows.push({
							arm,
							round,
							value: (run.times[0] ?? Number.NaN) - begun,
							count: countSequenceRows(sequence),
						})
					}),
					...HARNESS_IMAGE_ARMS.filter((arm) => arm === 'ollama').map((arm) => async () => {
						const request: OllamaImageRequest = {
							...buildOllamaRequest(HARNESS_IMAGE_MODEL, text, HARNESS_IMAGE_PREDICT),
							images: [image],
						}
						const reply = await readOllamaGeneration(url, request)
						rows.push({
							arm,
							round,
							value: (reply.times[0] ?? Number.NaN) - reply.started,
							count: reply.prompt,
						})
					}),
				]
				for (const step of round % 2 === 0 ? steps : steps.toReversed()) await step()
				placements.push(
					extractStudyGenerationPlacement(
						parseJSON(await (await fetch(new URL('/api/ps', url))).text()),
					),
				)
			}
			const [learn = [], again = [], ollama = []] = HARNESS_IMAGE_ARMS.map((arm) =>
				rows.filter((row) => row.arm === arm && row.round > 0).map((row) => row.value),
			)
			return {
				ratio: summarizeRatio(learn, ollama),
				identical: summarizeRatio(again, learn),
				learn: summarizeSpread(learn),
				ollama: rows.filter((row) => row.arm === 'ollama').map((row) => row.value),
				counts: Array.from({ length: rounds + 1 }, (_, round) =>
					HARNESS_IMAGE_ARMS.map(
						(arm) =>
							rows.find((row) => row.round === round && row.arm === arm)?.count ?? Number.NaN,
					),
				),
				grid,
				digests: [backbone.digest, encoder.digest],
				placed:
					placements.every((round) => round.length > 0) &&
					placements.flat().every((placement) => placement.vram === 0),
				busy: computeHostBusy(before, readHostLoad()),
			}
		} finally {
			await encoder.destroy()
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Holds, per key of `OLLAMA_MODELS`, the floor of tokens per second after the first token that the
 * file's speed gate bars its median at, in the fast mode on `HARNESS_WORKERS` workers. Each floor sits
 * outside the spread of three solo readings.
 *
 * @remarks
 * Fixed on 2026-11-30 from `s2-read-cases`'s solo tickets 10 to 12 on the host `SPEED_READINGS`
 * names, each a median of 5 timed runs: `q8_0` read medians of 47.53, 53.21, and 53.65, the
 * slowest's lowest run 45.82 (floor 45); `q4_K_M` read 50.42, 48.43, and 49.50, its slowest's lowest
 * run 40.86 (floor 40); `q6_K` read medians 52.72, 52.25, and 52.44, amended on 2026-11-30 from 51
 * (`s2-read-cases-12`'s lowest run 49.79 lay below 51) to `Math.floor(SPEED_FLOOR * 52.25)` = 41.
 */
export const COMPRESSED_FLOORS: Readonly<Record<string, number>> = Object.freeze({
	q8: 45,
	q6k: 41,
	q4km: 40,
})

/** Holds one compressed file's speed reading: the backbone's digest, the reading, and the host's load. */
export interface CompressedSpeed {
	/** Holds the backbone's digest, which equals the file's blob digest. */
	readonly digest: string
	readonly reading: SpeedReading
	/** Holds the share of processor time the host spent busy during the reading. */
	readonly busy: number
	/** Holds the host's free bytes of memory after the reading. */
	readonly free: number
}

/**
 * Reads one of Ollama's compressed SmolLM2-135M-Instruct files' generation speed: the speed shape of
 * `buildSpeedShape` over the model card's text, with `runs` timed runs after the warm-up, on a
 * backbone over `HARNESS_WORKERS` workers in the fast mode at `SPEED_PREFILL`.
 *
 * @param file - The file, a member of `OLLAMA_MODELS`
 * @param runs - The timed runs
 * @returns The reading
 *
 * @example
 * ```ts
 * (await readCompressedSpeed(file, SPEED_RUNS)).reading.rate
 * ```
 */
export async function readCompressedSpeed(
	file: RegistryFile,
	runs: number,
): Promise<CompressedSpeed> {
	const before = readHostLoad()
	const [source, card] = await Promise.all([createFileSource(file.path), readModelFiles()])
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
		strict: false,
		limit: SPEED_PREFILL,
	})
	try {
		const reading = await readGenerationSpeed(backbone, {
			...buildSpeedShape(backbone.tokenizer, card.readme),
			runs,
		})
		const after = readHostLoad()
		return {
			digest: backbone.digest,
			reading,
			busy: computeHostBusy(before, after),
			free: after.free,
		}
	} finally {
		await backbone.destroy()
	}
}

/** Holds SmolLM2-135M q8_0 CPU speed measurements on physical-core default workers. */
export interface SmolCpuSpeed {
	readonly digest: string
	readonly workers: number
	readonly reading: SpeedReading
	readonly decodeCalibration: Spread
	readonly busy: number
	readonly free: number
}

/**
 * Measures SmolLM2-135M `q8_0` CPU `M=1` decode rate and 1,024-token prefill latency on default
 * physical-core `NodeThreadHost` workers in fast mode, paired with an identical-side calibration
 * pass.
 *
 * @param runs - The timed runs after warmup
 * @returns The measured decode rate, calibration spread, 1,024-token prefill latency, worker count, and host load
 */
export async function readSmolCpuSpeed(runs: number): Promise<SmolCpuSpeed> {
	const model = requireValue(
		OLLAMA_MODELS.find((entry) => entry.key === 'q8'),
		'the SmolLM2-135M q8_0 model',
	)
	const before = readHostLoad()
	const host = createNodeThreadHost()
	const workers = host.size
	const [source, card] = await Promise.all([createFileSource(model.path), readModelFiles()])
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(host),
		strict: false,
		limit: SPEED_PREFILL,
	})
	try {
		const shape = buildSpeedShape(backbone.tokenizer, card.readme)
		const reading = await readGenerationSpeed(backbone, { ...shape, runs })
		const again = await readGenerationSpeed(backbone, { ...shape, runs })
		const decodeCalibration = summarizeRatio(
			again.runs.map((run) => run.rate),
			reading.runs.map((run) => run.rate),
		)
		const after = readHostLoad()
		return {
			digest: backbone.digest,
			workers,
			reading,
			decodeCalibration,
			busy: computeHostBusy(before, after),
			free: after.free,
		}
	} finally {
		await backbone.destroy()
	}
}

/** Holds Qwen3.5-0.8B q8_0 CPU decode rate and depth-12 128-token judge latency measurements. */
export interface QwenCpuSpeed {
	readonly digest: string
	readonly workers: number
	readonly decodeRates: readonly number[]
	readonly decodeMedian: number
	readonly decodeCalibration: Spread
	readonly judgeP50: number
	readonly judgeP90: number
	readonly judgeFastest: number
	readonly judgeSlowest: number
	readonly busy: number
	readonly free: number
}

/**
 * Measures Qwen3.5-0.8B `q8_0` CPU `M=1` decode rate (48 greedy tokens across `HARNESS_PROMPTS`)
 * and depth-12 128-token `InferJudge` p50 latency on default physical-core `NodeThreadHost` workers.
 *
 * @param rounds - The timed decode rounds after warmup
 * @param judgeCalls - The timed depth-12 judge calls after two warmup calls
 * @returns The measured CPU decode rates, calibration spread, judge percentiles, and host load
 */
export async function readQwenCpuSpeed(rounds: number, judgeCalls: number): Promise<QwenCpuSpeed> {
	const before = readHostLoad()
	const card = await readModelFiles()
	const host = createNodeThreadHost()
	const workers = host.size
	const backbone = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
		executor: createThreadExecutor(host),
		strict: false,
		limit: HARNESS_LIMIT,
	})
	try {
		const prompts = HARNESS_PROMPTS.map((entry) =>
			backbone.tokenizer.encode(renderQwenPrompt(entry.question)),
		)
		const perPrompt: number[][] = prompts.map(() => [])
		const againRates: number[] = []
		for (const round of Array.from({ length: rounds + 1 }, (_, index) => index)) {
			for (const [index, prompt] of prompts.entries()) {
				await emptyBackboneCache(backbone, prompt)
				const run = await timeGeneration(backbone.generate(prompt, { limit: HARNESS_DECODE }))
				const rate = computeTokenRate(run.times)
				if (round > 0) perPrompt[index]?.push(rate)
				if (index === 0) {
					await emptyBackboneCache(backbone, prompt)
					const again = await timeGeneration(backbone.generate(prompt, { limit: HARNESS_DECODE }))
					if (round > 0) againRates.push(computeTokenRate(again.times))
				}
			}
		}
		const decodeRates = perPrompt.map((values) => computeMedian(values))
		const decodeCalibration = summarizeRatio(againRates, perPrompt[0] ?? [])
		const state = requireValue(
			cutState(backbone.tokenizer, card.readme, BACKBONE_LIMIT),
			`a state of ${BACKBONE_LIMIT} tokens`,
		)
		const [, correction] = await buildProbeHeadFixtures(
			buildSeededProbeHeads(backbone.architecture.dimension, PROBE_CATEGORIES.length),
			backbone.digest,
			12,
			'd'.repeat(64),
		)
		const judge = createInferJudge({
			backbone,
			heads: [
				await createHead(new MemorySource(buildHeadGGUF(correction.record, correction.weights)), {
					backbone,
				}),
			],
		})
		const signal = new AbortController().signal
		const request = { state, questions: { correction: PROBE_QUESTIONS.correction } }
		for (const _ of Array.from({ length: 2 })) {
			await judge.ask(request, signal)
		}
		const judgeTimes: number[] = []
		for (const _ of Array.from({ length: judgeCalls })) {
			const begun = performance.now()
			await judge.ask(request, signal)
			judgeTimes.push(performance.now() - begun)
		}
		const sorted = judgeTimes.toSorted((one, two) => one - two)
		const after = readHostLoad()
		return {
			digest: backbone.digest,
			workers,
			decodeRates,
			decodeMedian: computeMedian(decodeRates),
			decodeCalibration,
			judgeP50: requireValue(sorted[Math.floor(sorted.length / 2)], 'p50 judge reading'),
			judgeP90: requireValue(sorted[Math.floor(sorted.length * 0.9)], 'p90 judge reading'),
			judgeFastest: requireValue(sorted[0], 'fastest judge reading'),
			judgeSlowest: requireValue(sorted.at(-1), 'slowest judge reading'),
			busy: computeHostBusy(before, after),
			free: after.free,
		}
	} finally {
		await backbone.destroy()
	}
}

/** Holds `BatchScheduler.step` `B=8` concurrent decode measurements against isolated `Backbone`. */
export interface BatchPerformanceReading {
	readonly digest: string
	readonly workers: number
	readonly slots: number
	readonly tokensPerSlot: number
	readonly weightMemoryBytes: number
	readonly isolatedRates: readonly number[]
	readonly batchRates: readonly number[]
	readonly isolatedMedian: number
	readonly batchMedian: number
	readonly speedup: Spread
	readonly prefixHits: number
	readonly tokensMatch: boolean
	readonly busy: number
}

/**
 * Measures sequential `Backbone.generate()` throughput across `prompts`, clearing caches before each prompt.
 *
 * @param isolated - Dedicated backbone instance
 * @param prompts - Tokenized prompt arrays
 * @param tokensPerSlot - Tokens generated per prompt
 * @returns Measured aggregate token rate and token sequences
 */
export async function runIsolatedBatchRound(
	isolated: BackboneInterface,
	prompts: ReadonlyArray<readonly number[]>,
	tokensPerSlot: number,
): Promise<{ readonly rate: number; readonly outputs: ReadonlyArray<readonly number[]> }> {
	const outputs: Array<readonly number[]> = []
	const begun = performance.now()
	for (const prompt of prompts) {
		await emptyBackboneCache(isolated, prompt)
		const [tokens] = await collectGeneration(isolated.generate(prompt, { limit: tokensPerSlot }))
		outputs.push(tokens)
	}
	const elapsed = performance.now() - begun
	const totalTokens = outputs.reduce((sum, tokens) => sum + tokens.length, 0)
	return { rate: (1000 * totalTokens) / elapsed, outputs }
}

/**
 * Measures concurrent `BatchScheduler.generate()` throughput across `prompts`.
 *
 * @param scheduler - Batch scheduler instance
 * @param prompts - Tokenized prompt arrays
 * @param tokensPerSlot - Tokens generated per prompt
 * @returns Measured aggregate token rate and token sequences
 */
export async function runScheduledBatchRound(
	scheduler: ReturnType<typeof createBatchScheduler>,
	prompts: ReadonlyArray<readonly number[]>,
	tokensPerSlot: number,
): Promise<{ readonly rate: number; readonly outputs: ReadonlyArray<readonly number[]> }> {
	const begun = performance.now()
	const results = await Promise.all(
		prompts.map((prompt) =>
			collectGeneration(scheduler.generate(prompt, { limit: tokensPerSlot })),
		),
	)
	const elapsed = performance.now() - begun
	const outputs = results.map(([tokens]) => tokens)
	const totalTokens = outputs.reduce((sum, tokens) => sum + tokens.length, 0)
	return { rate: (1000 * totalTokens) / elapsed, outputs }
}

/**
 * Measures `BatchScheduler` `B=8` concurrent greedy decode throughput against isolated sequential
 * `Backbone` generation on SmolLM2-135M `q8_0` over a single `1x` shared weight memory.
 *
 * @param rounds - The interleaved timed rounds after warmup
 * @returns The isolated and batched aggregate token rates, speedup spread, and parity status
 */
export async function readBatchThroughput(rounds: number): Promise<BatchPerformanceReading> {
	const model = requireValue(
		OLLAMA_MODELS.find((entry) => entry.key === 'q8'),
		'the SmolLM2-135M q8_0 model',
	)
	const slots = 8
	const tokensPerSlot = 64
	const limit = 160
	const before = readHostLoad()
	const source = await createFileSource(model.path)
	const shared = await createSharedWeights(source, { slots: 1, limit })
	const batchHost = createNodeThreadHost()
	const workers = batchHost.size
	const batchExecutor = createThreadExecutor(batchHost)
	const module = compileKernel(false, true)
	const context: ExecutorContext = {
		memory: shared.memory,
		strict: false,
		architecture: shared.architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	await batchExecutor.start(context)
	const forward = createKernelForward({ context, weights: shared.weights, executor: batchExecutor })
	const scheduler = createBatchScheduler({
		forward,
		tokenizer: shared.tokenizer,
		architecture: shared.architecture,
		digest: shared.digest,
		limit,
		slots,
		block: 16,
		chunk: 64,
		cache: 'F32',
		prefixes: 4,
	})
	const isolated = await createBackbone(await createFileSource(model.path), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: false,
		limit,
	})
	try {
		const baseQuestions = [
			'Write a detailed explanation of how ocean currents shape coastal climates around the world.',
			'Describe in detail how the four seasons change plant growth and animal behavior through the year.',
			'Explain step by step why liquid water expands when it freezes and why ice floats on lakes.',
			'Describe the history, landmarks, and river geography of Paris in a full detailed paragraph.',
			'Compare the rocky inner planets and gas giant outer planets of the solar system in detail.',
			'Explain how weather patterns, daylight length, and temperatures shift across the months of spring.',
			'Explain step by step how place value and multiplication tables help people multiply two-digit numbers.',
			'Describe the phases of the moon, ocean tides, and lunar eclipses in a clear detailed explanation.',
		]
		const systemPrefix =
			'<|im_start|>system\nYou are a clear, accurate scientific assistant. Answer every question in complete, well-structured sentences.<|im_end|>\n<|im_start|>user\n'
		const isolatedRates: number[] = []
		const batchRates: number[] = []
		const parity = { equal: true }
		for (const round of Array.from({ length: rounds + 1 }, (_, index) => index)) {
			const prompts = baseQuestions.map((question, slot) =>
				shared.tokenizer.encode(
					`${systemPrefix}${question} (${renderHarnessLabel(round, slot)})<|im_end|>\n<|im_start|>assistant\n`,
				),
			)
			const firstIsBatch = round % 2 === 1
			const first = firstIsBatch
				? await runScheduledBatchRound(scheduler, prompts, tokensPerSlot)
				: await runIsolatedBatchRound(isolated, prompts, tokensPerSlot)
			const second = firstIsBatch
				? await runIsolatedBatchRound(isolated, prompts, tokensPerSlot)
				: await runScheduledBatchRound(scheduler, prompts, tokensPerSlot)
			const batchOut = firstIsBatch ? first : second
			const isoOut = firstIsBatch ? second : first
			for (const [index, tokens] of batchOut.outputs.entries()) {
				const expected = isoOut.outputs[index] ?? []
				if (tokens.join(',') !== expected.join(',')) parity.equal = false
			}
			if (round > 0) {
				isolatedRates.push(isoOut.rate)
				batchRates.push(batchOut.rate)
			}
		}
		return {
			digest: shared.digest,
			workers,
			slots,
			tokensPerSlot,
			weightMemoryBytes: shared.memory.buffer.byteLength,
			isolatedRates,
			batchRates,
			isolatedMedian: computeMedian(isolatedRates),
			batchMedian: computeMedian(batchRates),
			speedup: summarizeRatio(batchRates, isolatedRates),
			prefixHits: scheduler.stats().hits,
			tokensMatch: parity.equal,
			busy: computeHostBusy(before, readHostLoad()),
		}
	} finally {
		await scheduler.destroy()
		await batchExecutor.destroy()
		await isolated.destroy()
	}
}

/** Holds single-pass `Backbone.prefixes` vs `L` separate `embed` readings at `L = 128`. */
export interface PrefixesPerformanceReading {
	readonly model: string
	readonly digest: string
	readonly length: number
	readonly depth: number
	readonly prefixesMs: number
	readonly separateMs: number
	readonly speedup: number
	readonly maxDiff: number
	readonly busy: number
}

/**
 * Measures one timed `Backbone.prefixes()` call at `depth`.
 *
 * @param backbone - Backbone instance implementing `prefixes`
 * @param tokens - Input prompt token sequence
 * @param depth - Requested layer depth
 * @returns Elapsed milliseconds and packed hidden-state buffer
 */
export async function runPrefixesRound(
	backbone: BackboneInterface,
	tokens: Uint32Array<ArrayBuffer>,
	depth: number,
): Promise<{ readonly elapsed: number; readonly packed: Float32Array }> {
	const prefixes = requireValue(backbone.prefixes?.bind(backbone), 'backbone.prefixes')
	const begun = performance.now()
	const packed = await prefixes(tokens, { depth })
	return { elapsed: performance.now() - begun, packed }
}

/**
 * Measures sequential `Backbone.embed()` calls across every prefix length of `tokens` at `depth`.
 *
 * @param backbone - Backbone instance
 * @param tokens - Token sequence whose prefixes are embedded individually
 * @param depth - Requested layer depth
 * @returns Elapsed milliseconds and per-prefix embeddings
 */
export async function runSeparateEmbedsRound(
	backbone: BackboneInterface,
	tokens: readonly number[],
	depth: number,
): Promise<{ readonly elapsed: number; readonly rows: readonly Float32Array[] }> {
	const rows: Float32Array[] = []
	const begun = performance.now()
	for (const count of Array.from({ length: tokens.length }, (_, index) => index + 1)) {
		rows.push(await backbone.embed(tokens.slice(0, count), depth))
	}
	return { elapsed: performance.now() - begun, rows }
}

/**
 * Measures single-pass `Backbone.prefixes` against `L = 128` separate `embed` calls on SmolLM2-135M
 * `q8_0` (`depth = 18`) and verifies numerical equivalence.
 *
 * @param rounds - The timed rounds after warmup
 * @returns The single-pass and separate timings, speedup factor, and maximum elementwise difference
 */
export async function readPrefixesSpeed(rounds: number): Promise<PrefixesPerformanceReading> {
	const model = requireValue(
		OLLAMA_MODELS.find((entry) => entry.key === 'q8'),
		'the SmolLM2-135M q8_0 model',
	)
	const length = BACKBONE_LIMIT
	const depth = 18
	const before = readHostLoad()
	const [source, card] = await Promise.all([createFileSource(model.path), readModelFiles()])
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: false,
		limit: length,
	})
	try {
		const text = requireValue(cutState(backbone.tokenizer, card.readme, length), '128-token state')
		const tokenList = backbone.tokenizer.encode(text)
		const tokens = Uint32Array.from(tokenList)
		const dim = backbone.architecture.dimension
		const prefixes = requireValue(backbone.prefixes?.bind(backbone), 'backbone.prefixes')
		await prefixes(tokens, { depth })
		await backbone.embed(tokenList.slice(0, 1), depth)
		const prefixTimes: number[] = []
		const separateTimes: number[] = []
		const diff = { max: 0 }
		for (const round of Array.from({ length: rounds }, (_, index) => index)) {
			const firstIsPrefixes = round % 2 === 0
			const prefOut = firstIsPrefixes ? await runPrefixesRound(backbone, tokens, depth) : undefined
			const sepOut = await runSeparateEmbedsRound(backbone, tokenList, depth)
			const prefSecond = firstIsPrefixes
				? requireValue(prefOut, 'prefix reading')
				: await runPrefixesRound(backbone, tokens, depth)
			prefixTimes.push(prefSecond.elapsed)
			separateTimes.push(sepOut.elapsed)
			if (round === 0) {
				for (const [rowIndex, row] of sepOut.rows.entries()) {
					const base = rowIndex * dim
					for (const col of Array.from({ length: dim }, (_, index) => index)) {
						const delta = Math.abs((prefSecond.packed[base + col] ?? 0) - (row[col] ?? 0))
						if (delta > diff.max) diff.max = delta
					}
				}
			}
		}
		const prefixesMs = computeMedian(prefixTimes)
		const separateMs = computeMedian(separateTimes)
		return {
			model: 'SmolLM2-135M-Instruct q8_0',
			digest: backbone.digest,
			length,
			depth,
			prefixesMs,
			separateMs,
			speedup: separateMs / prefixesMs,
			maxDiff: diff.max,
			busy: computeHostBusy(before, readHostLoad()),
		}
	} finally {
		await backbone.destroy()
	}
}

/** Holds CPU `KernelBackward` rank-8 LoRA step measurements on Qwen3.5-0.8B `q8_0`. */
export interface CpuBackwardReading {
	readonly digest: string
	readonly workers: number
	readonly stepMs: readonly number[]
	readonly medianMs: number
	readonly losses: readonly number[]
	readonly norms: readonly number[]
	readonly wasmMemoryBytes: number
	readonly rssBeforeBytes: number
	readonly peakRssBytes: number
	readonly busy: number
}

/**
 * Measures CPU `KernelBackward` rank-8 LoRA step latency (`L = 256`, `K = 64`) and memory footprint
 * on Qwen3.5-0.8B `q8_0` over default physical-core workers.
 *
 * @param steps - The timed optimizer steps after one warmup step
 * @returns The measured step latencies, losses, norms, and memory bytes
 */
export async function readCpuBackward(steps: number): Promise<CpuBackwardReading> {
	const limit = 256
	const segment = 64
	const before = readHostLoad()
	const rssBeforeBytes = process.memoryUsage().rss
	const card = await readModelFiles()
	const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
	const shared = await createSharedWeights(source, { slots: 1, limit })
	const host = createNodeThreadHost()
	const workers = host.size
	const executor = createThreadExecutor(host)
	const module = compileKernel(false, true)
	const context: ExecutorContext = {
		memory: shared.memory,
		strict: false,
		architecture: shared.architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	await executor.start(context)
	const backward = createKernelBackward({
		context,
		weights: shared.weights,
		executor,
		base: shared.digest,
	})
	try {
		await backward.configure({
			mode: 'adapter',
			segment,
			adapter: { rank: 8, alpha: 16, seed: 7 },
		})
		const text = requireValue(cutState(shared.tokenizer, card.readme, limit), '256-token span')
		const span: TokenSpan = {
			tokens: Uint32Array.from(shared.tokenizer.encode(text)),
			prompt: 64,
		}
		const stepMs: number[] = []
		const losses: number[] = []
		const norms: number[] = []
		const peak = { rss: process.memoryUsage().rss }
		for (const step of Array.from({ length: steps + 1 }, (_, index) => index + 1)) {
			const started = performance.now()
			await backward.zero()
			const reading = await backward.accumulate(span)
			const norm = await backward.step({
				step,
				rate: 1e-4,
				decay: 0.01,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
			const elapsed = performance.now() - started
			const currentRss = process.memoryUsage().rss
			if (currentRss > peak.rss) peak.rss = currentRss
			if (step > 1) {
				stepMs.push(elapsed)
				losses.push(reading.loss)
				norms.push(norm)
			}
		}
		return {
			digest: shared.digest,
			workers,
			stepMs,
			medianMs: computeMedian(stepMs),
			losses,
			norms,
			wasmMemoryBytes: shared.memory.buffer.byteLength,
			rssBeforeBytes,
			peakRssBytes: peak.rss,
			busy: computeHostBusy(before, readHostLoad()),
		}
	} finally {
		await backward.destroy()
		await executor.destroy()
	}
}

/**
 * Parses a `ShaderFeatures` record from a page reply.
 *
 * @param value - The page reply's `features` member
 * @returns The shader features, or undefined when malformed
 */
export function parseShaderFeatures(value: unknown): ShaderFeatures | undefined {
	return isRecord(value) && isBoolean(value.subgroups) && isBoolean(value.f16)
		? { subgroups: value.subgroups, f16: value.f16 }
		: undefined
}

/**
 * Parses the Chromium WebGPU speed reply returned by `readPageGraphicsPerformance`.
 *
 * @param value - The page reply
 * @returns The parsed graphics reading, or undefined when malformed
 */
export function parseGraphicsPerformanceReply(
	value: unknown,
): PageGraphicsPerformanceReading | undefined {
	if (!isRecord(value)) return undefined
	const features = parseShaderFeatures(value.features)
	const prefillMs =
		isArray(value.prefillMs) && value.prefillMs.every(isNumber) ? value.prefillMs : undefined
	const prefillAgainMs =
		isArray(value.prefillAgainMs) && value.prefillAgainMs.every(isNumber)
			? value.prefillAgainMs
			: undefined
	const decodeRates =
		isArray(value.decodeRates) &&
		value.decodeRates.every((row) => isArray(row) && row.every(isNumber))
			? value.decodeRates
			: undefined
	const decodeAgainRates =
		isArray(value.decodeAgainRates) && value.decodeAgainRates.every(isNumber)
			? value.decodeAgainRates
			: undefined
	const firstTokenMs =
		isArray(value.firstTokenMs) &&
		value.firstTokenMs.every((row) => isArray(row) && row.every(isNumber))
			? value.firstTokenMs
			: undefined
	if (
		features === undefined ||
		prefillMs === undefined ||
		prefillAgainMs === undefined ||
		decodeRates === undefined ||
		decodeAgainRates === undefined ||
		firstTokenMs === undefined ||
		!isNumber(value.decodeCreateBufferCalls) ||
		!isNumber(value.maxBufferBytes) ||
		!isNumber(value.limitsBuffer)
	) {
		return undefined
	}
	const adapter = parsePageAdapter(value.adapter)
	return {
		...(adapter === undefined ? {} : { adapter }),
		features,
		prefillMs,
		prefillAgainMs,
		decodeRates,
		decodeAgainRates,
		firstTokenMs,
		decodeCreateBufferCalls: value.decodeCreateBufferCalls,
		maxBufferBytes: value.maxBufferBytes,
		limitsBuffer: value.limitsBuffer,
	}
}

/**
 * Parses the Chromium WebGPU backward reply returned by `readPageBackwardPerformance`.
 *
 * @param value - The page reply
 * @returns The parsed backward reading, or undefined when malformed
 */
export function parseBackwardPerformanceReply(
	value: unknown,
): PageBackwardPerformanceReading | undefined {
	if (!isRecord(value)) return undefined
	const features = parseShaderFeatures(value.features)
	const stepMs = isArray(value.stepMs) && value.stepMs.every(isNumber) ? value.stepMs : undefined
	const losses = isArray(value.losses) && value.losses.every(isNumber) ? value.losses : undefined
	const norms = isArray(value.norms) && value.norms.every(isNumber) ? value.norms : undefined
	if (
		features === undefined ||
		stepMs === undefined ||
		losses === undefined ||
		norms === undefined ||
		!isNumber(value.maxBufferBytes) ||
		!isNumber(value.peakLiveBufferBytes) ||
		!isNumber(value.limitsBuffer)
	) {
		return undefined
	}
	const adapter = parsePageAdapter(value.adapter)
	return {
		...(adapter === undefined ? {} : { adapter }),
		features,
		stepMs,
		losses,
		norms,
		maxBufferBytes: value.maxBufferBytes,
		peakLiveBufferBytes: value.peakLiveBufferBytes,
		limitsBuffer: value.limitsBuffer,
	}
}

/**
 * Parses the Chromium WebGPU `BatchScheduler` `B=8` reply returned by `readPageWebGpuBatch`.
 *
 * @param value - The page reply
 * @returns The parsed WebGPU batch reading, or undefined when malformed
 */
export function parseWebGpuBatchReply(value: unknown): PageWebGpuBatchReading | undefined {
	if (!isRecord(value)) return undefined
	const features = parseShaderFeatures(value.features)
	const isolatedRates =
		isArray(value.isolatedRates) && value.isolatedRates.every(isNumber)
			? value.isolatedRates
			: undefined
	const batchRates =
		isArray(value.batchRates) && value.batchRates.every(isNumber) ? value.batchRates : undefined
	if (
		features === undefined ||
		isolatedRates === undefined ||
		batchRates === undefined ||
		!isNumber(value.slots) ||
		!isNumber(value.tokensPerSlot) ||
		!isNumber(value.prefixHits) ||
		!isBoolean(value.tokensMatch) ||
		!isNumber(value.maxBufferBytes) ||
		!isNumber(value.limitsBuffer)
	) {
		return undefined
	}
	const adapter = parsePageAdapter(value.adapter)
	return {
		...(adapter === undefined ? {} : { adapter }),
		features,
		slots: value.slots,
		tokensPerSlot: value.tokensPerSlot,
		isolatedRates,
		batchRates,
		prefixHits: value.prefixHits,
		tokensMatch: value.tokensMatch,
		maxBufferBytes: value.maxBufferBytes,
		limitsBuffer: value.limitsBuffer,
	}
}

/** Holds live real-model `InferProvider` `options.schema` grammar-masked decoding proof results. */
export interface SchemaProofReading {
	readonly model: string
	readonly vocabulary: number
	readonly compileMs: number
	readonly maskedStructuredValid: boolean
	readonly maskedStructuredContent: string
	readonly maskedEscapeUtf8Valid: boolean
	readonly maskedEscapeUtf8Content: string
	readonly maskedControlValid: boolean
	readonly maskedControlContent: string
	readonly unmaskedControlParsesAsJson: boolean
	readonly unmaskedControlContent: string
	readonly utf8TokenCount: number
}

/**
 * Parses the Chromium WebGPU vision `GraphicsEncoder` reply returned by
 * `readPageVisionPerformance`.
 *
 * @param value - The page reply
 * @returns The parsed vision performance reading, or undefined when malformed
 */
export function parseVisionPerformanceReply(
	value: unknown,
): PageVisionPerformanceReading | undefined {
	if (!isRecord(value)) return undefined
	const features = parseShaderFeatures(value.features)
	const encodeMs =
		isArray(value.encodeMs) && value.encodeMs.every(isNumber) ? value.encodeMs : undefined
	const encodeAgainMs =
		isArray(value.encodeAgainMs) && value.encodeAgainMs.every(isNumber)
			? value.encodeAgainMs
			: undefined
	const sampleValues =
		isArray(value.sampleValues) && value.sampleValues.every(isNumber)
			? value.sampleValues
			: undefined
	if (
		features === undefined ||
		encodeMs === undefined ||
		encodeAgainMs === undefined ||
		sampleValues === undefined ||
		!isNumber(value.steadyCreateBufferCalls) ||
		!isNumber(value.maxBufferBytes) ||
		!isNumber(value.limitsBuffer) ||
		!isNumber(value.totalValues) ||
		!isNumber(value.sampleStride)
	) {
		return undefined
	}
	const adapter = parsePageAdapter(value.adapter)
	return {
		...(adapter === undefined ? {} : { adapter }),
		features,
		encodeMs,
		encodeAgainMs,
		steadyCreateBufferCalls: value.steadyCreateBufferCalls,
		maxBufferBytes: value.maxBufferBytes,
		limitsBuffer: value.limitsBuffer,
		totalValues: value.totalValues,
		sampleStride: value.sampleStride,
		sampleValues,
	}
}

/**
 * Proves `InferProvider` `options.schema` grammar-constrained decoding on a live `SmolLM2-135M` or
 * `Qwen3.5-0.8B` (`248K` vocabulary) model over nested objects, enums, numbers, backslash escapes,
 * multi-byte UTF-8 tokens, mask compilation latency, and an unmasked invalid-JSON control.
 *
 * @param target - Which live model to load (`'smollm2'` or `'qwen35'`)
 * @returns Schema validation outcomes, mask compile latency, and unmasked negative control reading
 */
export async function readSchemaProof(target: 'smollm2' | 'qwen35'): Promise<SchemaProofReading> {
	const modelPath =
		target === 'smollm2'
			? requireValue(
					OLLAMA_MODELS.find((entry) => entry.key === 'q8'),
					'the SmolLM2-135M q8_0 model',
				).path
			: join(QWEN35_ROOT, 'model.gguf')
	const source = await createFileSource(modelPath)
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: false,
		limit: 512,
	})
	try {
		const nestedSchema = {
			type: 'object',
			properties: {
				user: {
					type: 'object',
					properties: {
						name: { type: 'string' },
						role: { enum: ['admin', 'member', 'guest'] },
					},
					required: ['name', 'role'],
					additionalProperties: false,
				},
				score: { type: 'number' },
				ok: { type: 'boolean' },
			},
			required: ['user', 'score', 'ok'],
			additionalProperties: false,
		} as const
		const escapeUtf8Schema = {
			type: 'object',
			properties: {
				path: { type: 'string' },
				label: { type: 'string' },
				count: { type: 'integer' },
			},
			required: ['path', 'label', 'count'],
			additionalProperties: false,
		} as const
		const nestedContract = createContract(schemaToShape(nestedSchema))
		const escapeContract = createContract(schemaToShape(escapeUtf8Schema))
		const compileStarted = performance.now()
		const compiledMask = new SchemaMask({
			grammar: compileSchemaGrammar(nestedSchema),
			tokenizer: backbone.tokenizer,
			vocabulary: backbone.architecture.vocabulary,
		})
		const compileMs = performance.now() - compileStarted
		// Count multi-byte UTF-8 tokens in the live vocabulary accepted inside string literals.
		const sampleLogits = new Float32Array(backbone.architecture.vocabulary)
		compiledMask.mask(compiledMask.clear(), sampleLogits)
		let utf8TokenCount = 0
		for (let id = 0; id < backbone.architecture.vocabulary; id += 1) {
			const text = backbone.tokenizer.decode([id])
			if (text.length > 0 && UTF8_ENCODER.encode(text).length > text.length) {
				utf8TokenCount += 1
			}
		}
		const provider = createInferProvider({
			backbone,
			...(target === 'qwen35' ? { format: createQwen35Format() } : {}),
			sampler: { temperature: 0 },
			limit: 128,
		})
		const signal = new AbortController().signal
		const structured = await provider.generate(
			[
				{
					id: `${target}-schema-nested`,
					role: 'user',
					content:
						'Return a JSON object for user name Ada with role admin, score 42.5, and ok true.',
				},
			],
			signal,
			undefined,
			{ schema: nestedSchema },
		)
		const structuredParsed = parseJSON(structured.content)
		const maskedStructuredValid =
			structuredParsed !== undefined && admitValue(nestedContract, structuredParsed).success

		const escapeUtf8 = await provider.generate(
			[
				{
					id: `${target}-schema-utf8`,
					role: 'user',
					content:
						'Return a JSON object with path "C:\\\\data\\\\log.txt", label "café 日本語", and count 3.',
				},
			],
			signal,
			undefined,
			{ schema: escapeUtf8Schema },
		)
		const escapeParsed = parseJSON(escapeUtf8.content)
		const maskedEscapeUtf8Valid =
			escapeParsed !== undefined && admitValue(escapeContract, escapeParsed).success

		// Negative control: same plain-English prompt fails JSON.parse unmasked, passes under schema.
		const controlMessages = [
			{
				id: `${target}-schema-control`,
				role: 'user' as const,
				content:
					'Write one short plain English sentence about the sky. Do not write JSON or curly braces.',
			},
		]
		const unmaskedControl = await provider.generate(controlMessages, signal)
		const unmaskedControlParsesAsJson = parseJSON(unmaskedControl.content) !== undefined
		const maskedControl = await provider.generate(
			[
				{
					id: `${target}-schema-control-masked`,
					role: 'user',
					content:
						'Write one short plain English sentence about the sky. Do not write JSON or curly braces.',
				},
			],
			signal,
			undefined,
			{ schema: nestedSchema },
		)
		const maskedControlParsed = parseJSON(maskedControl.content)
		const maskedControlValid =
			maskedControlParsed !== undefined && admitValue(nestedContract, maskedControlParsed).success

		return {
			model: target === 'smollm2' ? 'SmolLM2-135M-Instruct q8_0' : 'Qwen3.5-0.8B q8_0',
			vocabulary: backbone.architecture.vocabulary,
			compileMs,
			maskedStructuredValid,
			maskedStructuredContent: structured.content,
			maskedEscapeUtf8Valid,
			maskedEscapeUtf8Content: escapeUtf8.content,
			maskedControlValid,
			maskedControlContent: maskedControl.content,
			unmaskedControlParsesAsJson,
			unmaskedControlContent: unmaskedControl.content,
			utf8TokenCount,
		}
	} finally {
		await backbone.destroy()
	}
}
