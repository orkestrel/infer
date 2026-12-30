// Shared setup for the Ollama-free `service:models` project: the Chromium WebGPU page host,
// loopback range server, fixed `PERFORMANCE_CORPUS`, CPU/GPU speed and backward readers,
// page-reply parsers, and live `options.schema` proof helper. Imports nothing from `setupStudy.ts`.
import type { BrowserPageInterface } from '@orkestrel/browser'
import type {
	BackboneInterface,
	ByteSourceInterface,
	ExecutorContext,
	SequenceEntry,
	ShaderFeatures,
	TokenSpan,
} from '@src/core'
import type { PlaywrightProviderOptions } from '@vitest/browser-playwright'
import type { SpeedReading } from './setup.js'
import type {
	PageAdapter,
	PageBackwardPerformanceReading,
	PageGeneration,
	PageGraphicsPerformanceReading,
	PageVisionPerformanceReading,
	PageWebGpuBatchReading,
} from './setupBrowser.js'
import { Browser } from '@orkestrel/browser/server'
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
import { join } from 'node:path'
import {
	BACKBONE_LIMIT,
	buildHeadGGUF,
	compileKernel,
	compileSchemaGrammar,
	createBackbone,
	createBatchScheduler,
	createHead,
	createInferJudge,
	createInferProvider,
	createKernelBackward,
	createKernelForward,
	createQwen35Format,
	createSharedWeights,
	createThreadExecutor,
	MemorySource,
	SchemaMask,
	UTF8_ENCODER,
} from '@src/core'
import { createFileSource, createNodeThreadHost, createRangeHandler } from '@src/server'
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
import { QWEN35_ROOT, serveLoopback, SMOLLM2_Q8_PIN, WORKSPACE_ROOT } from './setupServer.js'

/** Holds the Chromium flag that selects the discrete graphics adapter when present. */
export const HARNESS_SWITCH = '--force_high_performance_gpu'

/** Holds the argument that disables Chromium's sandbox for root Linux launches. */
export const HARNESS_SANDBOX = '--no-sandbox'

/** Holds the path, from the workspace root, of the empty document served to the page host. */
export const HARNESS_DOCUMENT = '/tests/services/models/fixtures/harness.html'

/** Holds the path, from the workspace root, of the module whose page arms the page host invokes. */
export const HARNESS_MODULE = '/tests/setupBrowser.ts'

/** Lists the page arms of `HARNESS_MODULE` that `service:models` invokes by name. */
export const HARNESS_PAGE_ARMS: readonly string[] = Object.freeze([
	'readPageHost',
	'readPageGeneration',
	'readPageGraphicsPerformance',
	'readPageBackwardPerformance',
	'readPageWebGpuBatch',
	'readPageVisionPerformance',
])

/** Holds the directory under `tmp/` where the page host stores Vite's cache. */
export const HARNESS_ROOT = join(WORKSPACE_ROOT, 'tmp', 'harness')

/** Holds the worker count each live CPU measurement uses (15 of 16 logical processors). */
export const HARNESS_WORKERS = 15

/** Holds the paired timed rounds each performance measurement collects after warmup. */
export const HARNESS_ROUNDS = 5

/** Holds the greedy token count each decode measurement generates. */
export const HARNESS_DECODE = 48

/** Holds the backbone context limit used by speed measurements. */
export const HARNESS_LIMIT = 512

/** Holds the HTTP headers allowing a cross-origin isolated page to read a served model by range. */
export const MODEL_HEADERS: Readonly<Record<string, string>> = Object.freeze({
	'access-control-allow-origin': '*',
	'access-control-allow-headers': 'range',
	'access-control-expose-headers': 'content-range, content-length, accept-ranges',
	'cross-origin-resource-policy': 'cross-origin',
})

/** Lists the three fixed prompts used by the decode speed measurements. */
export const HARNESS_PROMPTS: ReadonlyArray<{ readonly name: string; readonly question: string }> =
	Object.freeze([
		Object.freeze({ name: 'moon', question: 'Write three facts about the moon.' }),
		Object.freeze({ name: 'week', question: 'List the days of the week in order.' }),
		Object.freeze({ name: 'product', question: 'What is 12 times 12? Answer in one sentence.' }),
	])

/** Lists slot label prefixes used to keep batched prompts distinct across rounds. */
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

/** Holds a deterministic prose corpus long enough for 1,024-token prefill and 256-token backward slices without reading `MODEL_PIN`'s README. */
export const PERFORMANCE_CORPUS: string = Array.from({ length: 6 }, (_, copy) =>
	[
		`Section ${copy + 1}: Transformer inference combines matrix multiplication, rotary positional embeddings, grouped-query attention, and gated feed-forward layers across sequential blocks.`,
		'Quantized weight formats trade bit precision for lower memory bandwidth while preserving numerical stability through per-block scales and fused accumulation kernels.',
		'Prefill processes an entire prompt span in parallel to populate key-value caches and recurrent state snapshots, whereas decode advances one generated token at a time using cached history.',
		'Paged attention schedules multiple concurrent requests inside a single shared weight allocation, reusing identical system prefixes so repeated context tokens are computed only once.',
		'Streaming byte sources allow multi-gigabyte model files to be verified incrementally with SHA-256 and loaded into WebAssembly or GPU memory without duplicating the full archive in JavaScript heaps.',
		'Structured output masks restrict vocabulary logits at each decode step to bytes that continue at least one valid JSON continuation, rejecting invalid delimiters and premature termination tokens.',
		'Low-rank adapters add trainable down- and up-projection pairs beside frozen base tensors, enabling deterministic gradient verification against central finite differences on both CPU workers and WebGPU shaders.',
		'Vision encoders partition resized images into regular patches, project color planes into token embeddings, and merge adjacent spatial neighborhoods before feeding the language backbone.',
		'Bounded reasoning controllers monitor emitted thinking tokens and inject explicit closing cues before the generation budget expires so final answers remain complete and well-formed.',
		'Cross-origin isolated browser pages expose SharedArrayBuffer and WebGPU adapters, allowing worker-pool CPU execution and discrete-GPU shaders to share identical fixture files served over byte ranges.',
	].join('\n\n'),
).join('\n\n')

/** Configures the page host: discrete-GPU switch flag and call timeout. */
export interface HarnessPageOptions {
	/** If `true`, launches Chromium with `HARNESS_SWITCH`; if `false`, omits it. */
	readonly switched: boolean
	/** Milliseconds each launch, navigation, and page evaluation may take. */
	readonly timeout: number
}

/** Holds an open Chromium page host and its teardown handler. */
export interface HarnessPage {
	/** Page opened on the cross-origin isolated `HARNESS_DOCUMENT`. */
	readonly page: BrowserPageInterface
	/** Origin of the local Vite server hosting the page and source tree. */
	readonly origin: string
	/** Process identifier of the launched Chromium instance. */
	readonly pid: number
	/** Closes the page, browser, and Vite server in order. */
	readonly destroy: () => Promise<void>
}

/** Configures one Chromium launch for `buildHarnessLaunch`. */
export interface HarnessLaunchOptions {
	/** If `true`, appends `HARNESS_SWITCH`. */
	readonly switched: boolean
	/** If `true`, appends `HARNESS_SANDBOX` for root Linux launches. */
	readonly root: boolean
}

/** Holds the Chromium executable path and launch argument list. */
export interface HarnessLaunch {
	/** Filesystem path to the pinned Chromium binary. */
	readonly executable: string
	/** Arguments passed to Chromium, resolver arguments first. */
	readonly args: readonly string[]
}

/** Holds summary statistics across positive finite readings. */
export interface Spread {
	readonly count: number
	readonly median: number
	readonly low: number
	readonly high: number
}

/** Holds tokens and arrival timestamps from one timed generation. */
export interface TimedGeneration {
	readonly tokens: readonly number[]
	readonly started: number
	readonly times: readonly number[]
}

/** Holds SmolLM2-135M `q8_0` CPU speed measurements on default physical-core workers. */
export interface SmolCpuSpeed {
	readonly digest: string
	readonly workers: number
	readonly reading: SpeedReading
	readonly decodeCalibration: Spread
	readonly busy: number
	readonly free: number
}

/** Holds Qwen3.5-0.8B `q8_0` CPU decode rate and depth-12 judge latency measurements. */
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

/** Holds `BatchScheduler` `B=8` concurrent decode measurements against isolated `Backbone`. */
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

/** Holds single-pass `Backbone.prefixes` vs sequential `embed` timings. */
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

/** Holds live `InferProvider` `options.schema` grammar-constrained decoding readings. */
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
 * Builds Chromium launch parameters from the browser resolver output, appending `HARNESS_SANDBOX`
 * and `HARNESS_SWITCH` when requested without duplicating arguments.
 *
 * @param resolved - Options returned by `resolveBrowser`
 * @param options - Switch and root-sandbox flags
 * @returns Executable path and combined argument list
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
 * Opens an isolated Vite-backed Chromium page host on `HARNESS_DOCUMENT`.
 *
 * @param options - Discrete-GPU switch flag and call timeout
 * @returns Open page host with its teardown hook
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
 * Builds the `Runtime.evaluate` expression invoking one permitted arm of `HARNESS_MODULE`.
 *
 * @param arm - Arm name listed in `HARNESS_PAGE_ARMS`
 * @param input - JSON-serializable arm input
 * @returns JavaScript expression string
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
 * Extracts `result.value` from a CDP `Runtime.evaluate` reply or throws on page exceptions.
 *
 * @param reply - Raw CDP evaluation reply
 * @returns Returned JSON value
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
 * Evaluates one permitted page arm inside `host` and returns its resolved JSON value.
 *
 * @param host - Open page host
 * @param arm - Permitted arm name from `HARNESS_PAGE_ARMS`
 * @param input - Arm input object
 * @param timeout - Evaluation timeout in milliseconds
 * @returns Resolved arm value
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
 * Renders a Qwen3.5 user turn with thinking disabled and an optional leading label.
 *
 * @param question - User message text
 * @param label - Optional label prefix
 * @returns Rendered raw prompt string
 */
export function renderQwenPrompt(question: string, label?: string): string {
	const content = label === undefined ? question : `${label}. ${question}`
	return `<|im_start|>user\n${content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
}

/**
 * Formats the round/slot label prefix drawn from `HARNESS_LABELS`.
 *
 * @param round - Round index
 * @param slot - Slot index
 * @returns Distinct label string
 */
export function renderHarnessLabel(round: number, slot: number): string {
	return `${HARNESS_LABELS[(round * 3 + slot) % HARNESS_LABELS.length] ?? ''} ${round}${slot}`
}

/**
 * Summarizes positive finite numbers into count, median, low, and high.
 *
 * @param values - Finite positive readings
 * @returns Summary spread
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
 * Summarizes paired ratios `top[i] / bottom[i]`.
 *
 * @param top - Numerator series
 * @param bottom - Denominator series
 * @returns Ratio spread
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
 * Collects tokens and arrival timestamps from an async generation stream.
 *
 * @param generator - Token generator returned by `backbone.generate`
 * @returns Tokens, start time, and per-token arrival times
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
 * Computes post-first-token throughput in tokens per second from arrival timestamps.
 *
 * @param times - Per-token timestamps in milliseconds
 * @returns Decode rate, or `NaN` when fewer than two timestamps exist
 */
export function computeTokenRate(times: readonly number[]): number {
	const first = times[0] ?? Number.NaN
	const last = times.at(-1) ?? Number.NaN
	return times.length < 2 ? Number.NaN : (1000 * (times.length - 1)) / (last - first)
}

/**
 * Clears a backbone's cached prefix before a timed pass by embedding one mismatched token.
 *
 * @param backbone - Target backbone
 * @param sequence - Next prompt sequence
 */
export async function emptyBackboneCache(
	backbone: BackboneInterface,
	sequence: readonly SequenceEntry[],
): Promise<void> {
	await backbone.embed([sequence[0] === 1 ? 2 : 1], 1)
}

/**
 * Serves a `ByteSourceInterface` over loopback HTTP byte ranges with cross-origin isolation headers.
 *
 * @param source - Byte source to expose at `/model.gguf`
 * @returns Served URL and teardown hook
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
 * Parses a `PageAdapter` record from a page reply.
 *
 * @param value - Adapter property value
 * @returns Parsed adapter metadata, or undefined when malformed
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
 * Parses a `PageGeneration` reply returned by `readPageGeneration`.
 *
 * @param value - Raw page arm reply
 * @returns Parsed generation reading, or undefined when malformed
 */
export function parsePageGeneration(value: unknown): PageGeneration | undefined {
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
		tokens: value.tokens,
		load: value.load,
		first: value.first,
		rate: value.rate,
		...(adapter === undefined ? {} : { adapter }),
	}
}

/**
 * Measures SmolLM2-135M `q8_0` CPU decode rate and 1,024-token prefill latency using `PERFORMANCE_CORPUS`.
 *
 * @param count - Timed iterations after warmup
 * @returns Decode rate, calibration spread, prefill latency, worker count, and host load
 */
export async function readSmolCpuSpeed(count: number): Promise<SmolCpuSpeed> {
	const modelPath = join(SMOLLM2_Q8_PIN.root, 'model.gguf')
	const before = readHostLoad()
	const host = createNodeThreadHost()
	const workers = host.size
	const source = await createFileSource(modelPath)
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(host),
		strict: false,
		limit: SPEED_PREFILL,
	})
	try {
		const shape = buildSpeedShape(backbone.tokenizer, PERFORMANCE_CORPUS)
		const reading = await readGenerationSpeed(backbone, { ...shape, runs: count })
		const again = await readGenerationSpeed(backbone, { ...shape, runs: count })
		const decodeCalibration = summarizeRatio(
			again.runs.map((entry) => entry.rate),
			reading.runs.map((entry) => entry.rate),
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

/**
 * Measures Qwen3.5-0.8B `q8_0` CPU decode rate and depth-12 128-token judge latency using `PERFORMANCE_CORPUS`.
 *
 * @param rounds - Timed decode rounds after warmup
 * @param judgeCalls - Timed depth-12 judge calls after two warmup calls
 * @returns Decode rates, calibration spread, judge percentiles, and host load
 */
export async function readQwenCpuSpeed(rounds: number, judgeCalls: number): Promise<QwenCpuSpeed> {
	const before = readHostLoad()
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
				const generated = await timeGeneration(backbone.generate(prompt, { limit: HARNESS_DECODE }))
				const rate = computeTokenRate(generated.times)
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
			cutState(backbone.tokenizer, PERFORMANCE_CORPUS, BACKBONE_LIMIT),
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

/**
 * Measures sequential `Backbone.generate()` throughput across `prompts`.
 *
 * @param isolated - Dedicated backbone instance
 * @param prompts - Tokenized prompt sequences
 * @param tokensPerSlot - Tokens generated per prompt
 * @returns Aggregate rate and token outputs
 */
export async function measureIsolatedBatchRound(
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
 * @param scheduler - Shared batch scheduler
 * @param prompts - Tokenized prompt sequences
 * @param tokensPerSlot - Tokens generated per prompt
 * @returns Aggregate rate and token outputs
 */
export async function measureScheduledBatchRound(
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
 * Measures `BatchScheduler` `B=8` concurrent greedy decode throughput against isolated `Backbone`
 * generation on SmolLM2-135M `q8_0`.
 *
 * @param rounds - Interleaved timed rounds after warmup
 * @returns Aggregate throughput, speedup spread, and token parity
 */
export async function readBatchThroughput(rounds: number): Promise<BatchPerformanceReading> {
	const modelPath = join(SMOLLM2_Q8_PIN.root, 'model.gguf')
	const slots = 8
	const tokensPerSlot = 64
	const limit = 160
	const before = readHostLoad()
	const source = await createFileSource(modelPath)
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
	const isolated = await createBackbone(await createFileSource(modelPath), {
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
				? await measureScheduledBatchRound(scheduler, prompts, tokensPerSlot)
				: await measureIsolatedBatchRound(isolated, prompts, tokensPerSlot)
			const second = firstIsBatch
				? await measureIsolatedBatchRound(isolated, prompts, tokensPerSlot)
				: await measureScheduledBatchRound(scheduler, prompts, tokensPerSlot)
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

/**
 * Measures one timed `Backbone.prefixes()` call at `depth`.
 *
 * @param backbone - Backbone exposing `prefixes`
 * @param tokens - Prompt token sequence
 * @param depth - Requested layer depth
 * @returns Elapsed milliseconds and packed hidden-state buffer
 */
export async function measurePrefixesRound(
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
 * Measures sequential `Backbone.embed()` calls over every prefix length of `tokens` at `depth`.
 *
 * @param backbone - Backbone instance
 * @param tokens - Token sequence
 * @param depth - Requested layer depth
 * @returns Elapsed milliseconds and per-prefix embeddings
 */
export async function measureSeparateEmbedsRound(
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
 * Measures single-pass `Backbone.prefixes` against `L = 128` separate `embed` calls using `PERFORMANCE_CORPUS`.
 *
 * @param rounds - Timed rounds after warmup
 * @returns Latency timings, speedup factor, and max absolute difference
 */
export async function readPrefixesSpeed(rounds: number): Promise<PrefixesPerformanceReading> {
	const modelPath = join(SMOLLM2_Q8_PIN.root, 'model.gguf')
	const length = BACKBONE_LIMIT
	const depth = 18
	const before = readHostLoad()
	const source = await createFileSource(modelPath)
	const backbone = await createBackbone(source, {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: false,
		limit: length,
	})
	try {
		const text = requireValue(
			cutState(backbone.tokenizer, PERFORMANCE_CORPUS, length),
			'128-token state',
		)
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
			const prefOut = firstIsPrefixes
				? await measurePrefixesRound(backbone, tokens, depth)
				: undefined
			const sepOut = await measureSeparateEmbedsRound(backbone, tokenList, depth)
			const prefSecond = firstIsPrefixes
				? requireValue(prefOut, 'prefix reading')
				: await measurePrefixesRound(backbone, tokens, depth)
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

/**
 * Measures CPU `KernelBackward` rank-8 LoRA step latency and memory footprint on Qwen3.5-0.8B `q8_0`
 * using `PERFORMANCE_CORPUS`.
 *
 * @param steps - Timed optimizer steps after one warmup step
 * @returns Step latencies, losses, norms, and memory bytes
 */
export async function readCpuBackward(steps: number): Promise<CpuBackwardReading> {
	const limit = 256
	const segment = 64
	const before = readHostLoad()
	const rssBeforeBytes = process.memoryUsage().rss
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
		const text = requireValue(
			cutState(shared.tokenizer, PERFORMANCE_CORPUS, limit),
			'256-token span',
		)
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
 * @param value - Reply `features` field
 * @returns Parsed shader feature flags, or undefined when malformed
 */
export function parseShaderFeatures(value: unknown): ShaderFeatures | undefined {
	return isRecord(value) && isBoolean(value.subgroups) && isBoolean(value.f16)
		? { subgroups: value.subgroups, f16: value.f16 }
		: undefined
}

/**
 * Parses the reply returned by `readPageGraphicsPerformance`.
 *
 * @param value - Raw page reply
 * @returns Parsed graphics performance reading, or undefined when malformed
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
 * Parses the reply returned by `readPageBackwardPerformance`.
 *
 * @param value - Raw page reply
 * @returns Parsed backward performance reading, or undefined when malformed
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
 * Parses the reply returned by `readPageWebGpuBatch`.
 *
 * @param value - Raw page reply
 * @returns Parsed WebGPU batch reading, or undefined when malformed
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

/**
 * Parses the reply returned by `readPageVisionPerformance`.
 *
 * @param value - Raw page reply
 * @returns Parsed vision performance reading, or undefined when malformed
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
 * Verifies `InferProvider` `options.schema` grammar-constrained decoding on live `SmolLM2-135M` or
 * `Qwen3.5-0.8B` (`248K` vocabulary), including an unmasked invalid-JSON control.
 *
 * @param target - Live target model (`'smollm2'` or `'qwen35'`)
 * @returns Schema validation readings and mask compilation latency
 */
export async function readSchemaProof(target: 'smollm2' | 'qwen35'): Promise<SchemaProofReading> {
	const modelPath =
		target === 'smollm2' ? join(SMOLLM2_Q8_PIN.root, 'model.gguf') : join(QWEN35_ROOT, 'model.gguf')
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
