// Collects one release's bounded bottleneck snapshot: five runs per seam over the built package,
// each read between two host-load readings, and the first-token calibration against FIRST_BAND.
// A release after 0.0.1, or a call with `--metrics`, also reads the `metric` seams: the Qwen3.5
// prefill rate and the batch scheduler's gap and stall percentiles, each over its own pass after
// the silent passes so the boundary seams measure the path with no listener attached.
// Usage: node studies/collectBottlenecks.ts --version 0.0.2 --out studies/bottlenecks/0.0.2.json
import type {
	BackboneInterface,
	ExecutorContext,
	InferMetricName,
	TokenizerInterface,
} from '@orkestrel/infer'
import type { HostLoad } from '@orkestrel/test/server'
import {
	compileKernel,
	createBackbone,
	createBatchScheduler,
	createKernelForward,
	createSharedWeights,
	createThreadExecutor,
	importBase,
	MemorySource,
} from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { computeHostBusy, readHostLoad } from '@orkestrel/test/server'
import { execFileSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { arch, cpus, platform, totalmem } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { fileURLToPath } from 'node:url'

/** Holds the band a first-token calibration's identical-sides ratios must sit inside. */
const FIRST_BAND = Object.freeze({ low: 0.8, high: 1.25 })

/** Holds the most milliseconds the whole collection runs before it exits with code 2. */
const COLLECT_TIMEOUT = 300_000

/** Holds the number of runs each seam and the calibration read. */
const RUNS = 5

/** Holds the number of worker threads each executor starts. */
const WORKERS = 15

/** Holds the number of prompt tokens each first-token reading prefills. */
const PROMPT_TOKENS = 64

/** Holds the number of tokens a SmolLM2 decode reading draws after its first token. */
const SMOLLM2_DECODE = 64

/** Holds the number of tokens a Qwen3.5 decode reading draws after its first token. */
const QWEN_DECODE = 32

/** Holds the most state tokens one backbone forward reads. */
const LIMIT = 160

/** Holds the number of requests the batch reading runs at once. */
const BATCH_REQUESTS = 4

/** Holds the number of prompt tokens the batch requests share. */
const BATCH_SHARED = 48

/** Holds the text each reading's prompt encodes from. */
const TEXT =
	'The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal type, oil-based ink, and a wooden screw press into a system that could produce books at a scale no scribe could match. Within fifty years, presses operated in more than two hundred European cities, and the price of a book fell sharply.'

/** Holds the texts whose first tokens end each batch request's prompt apart from the others. */
const TAILS: readonly string[] = Object.freeze([
	' Ocean currents carry warm water from the tropics toward the poles.',
	' Prime numbers have exactly two positive divisors, one and themselves.',
	' The mitochondria release energy by oxidizing sugars inside living cells.',
	' A balanced budget matches the money spent to the money received.',
])

/** Holds the most gap or stall values one metric run keeps. */
const METRIC_CAPACITY = 1024

/** Holds the most tokens each batch request draws. */
const BATCH_LIMIT = 8

/** Holds the most tokens the lead request of a staggered batch run draws, enough to decode through every follower's prefill. */
const STAGGER_LIMIT = 32

/** Holds the workspace root, which this script sits one directory below. */
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')

/** Describes one timed generation: its first-token time and its decode rate. */
interface Reading {
	readonly first: number
	readonly rate: number
}

/** Describes one seam run: its value and the host's state around it. */
interface Sample {
	readonly value: number
	readonly busy: number
	readonly free: number
	readonly resident: number
}

/** Names a metric a collection keeps the values of. */
type Tallied = 'prefill' | 'gap' | 'stall'

/** Holds the preallocated buffers and the counts one metric run fills. */
interface Tally {
	readonly buffers: Readonly<Record<Tallied, Float64Array>>
	readonly counts: Record<Tallied, number>
}

/** Describes one seam's collected snapshot. */
interface Seam {
	readonly seam: string
	readonly unit: string
	readonly source: 'boundary' | 'metric'
	readonly runs: readonly number[]
	readonly median: number
	readonly low: number
	readonly high: number
	readonly spread: number
	readonly busy: number
	readonly free: number
	readonly resident: number
}

function computeMedian(values: readonly number[]): number {
	const sorted = values.toSorted((a, b) => a - b)
	const middle = sorted.length >> 1
	const low = sorted[middle - 1] ?? Number.NaN
	const high = sorted[middle] ?? Number.NaN
	return sorted.length % 2 === 1 ? high : (low + high) / 2
}

function round(value: number): number {
	return Number(value.toFixed(4))
}

function computeRank(values: Float64Array, fraction: number): number {
	const sorted = values.toSorted((a, b) => a - b)
	return sorted[Math.max(0, Math.ceil(fraction * sorted.length) - 1)] ?? Number.NaN
}

function summarizeSeam(
	seam: string,
	unit: string,
	samples: readonly Sample[],
	source: Seam['source'] = 'boundary',
): Seam {
	const values = samples.map((sample) => sample.value)
	const median = computeMedian(values)
	const low = Math.min(...values)
	const high = Math.max(...values)
	return {
		seam,
		unit,
		source,
		runs: values.map(round),
		median: round(median),
		low: round(low),
		high: round(high),
		spread: round(median === 0 ? Number.NaN : (high - low) / median),
		busy: round(computeMedian(samples.map((sample) => sample.busy))),
		free: computeMedian(samples.map((sample) => sample.free)),
		resident: computeMedian(samples.map((sample) => sample.resident)),
	}
}

function readSample(before: HostLoad, after: HostLoad, value: number): Sample {
	return {
		value,
		busy: computeHostBusy(before, after),
		free: after.free,
		resident: after.resident,
	}
}

function buildPrompt(tokenizer: TokenizerInterface, seed: number): readonly number[] {
	const tokens = tokenizer.encode(TEXT)
	if (tokens.length < PROMPT_TOKENS) {
		throw new Error(
			`The prompt text encodes to ${tokens.length} tokens; ${PROMPT_TOKENS} are read.`,
		)
	}
	return [seed, ...tokens.slice(1, PROMPT_TOKENS)]
}

async function readGeneration(
	backbone: BackboneInterface,
	seed: number,
	drawn: number,
): Promise<Reading> {
	const prompt = buildPrompt(backbone.tokenizer, seed)
	const stamps: number[] = []
	const started = performance.now()
	for await (const _ of backbone.generate(prompt, { limit: drawn + 1, slot: `collect-${seed}` })) {
		stamps.push(performance.now())
	}
	const first = stamps[0]
	const last = stamps.at(-1)
	if (first === undefined || last === undefined || stamps.length < drawn + 1) {
		throw new Error(`A generation drew ${stamps.length} tokens; ${drawn + 1} are read.`)
	}
	return { first: first - started, rate: 1000 / ((last - first) / drawn) }
}

async function collectModel(
	backbone: BackboneInterface,
	name: string,
	drawn: number,
	seeds: readonly number[],
): Promise<readonly Seam[]> {
	await readGeneration(backbone, 900, 4)
	const firsts: Sample[] = []
	const rates: Sample[] = []
	for (const seed of seeds) {
		const before = readHostLoad()
		const reading = await readGeneration(backbone, seed, drawn)
		const after = readHostLoad()
		firsts.push(readSample(before, after, reading.first))
		rates.push(readSample(before, after, reading.rate))
	}
	return [
		summarizeSeam(`${name}.first`, 'ms', firsts),
		summarizeSeam(`${name}.decode`, 'tok/s', rates),
	]
}

async function collectCalibration(
	backbone: BackboneInterface,
	seeds: readonly number[],
): Promise<readonly number[]> {
	const ratios: number[] = []
	for (const seed of seeds) {
		const sideA = await readGeneration(backbone, seed, 1)
		const sideB = await readGeneration(backbone, seed + 1, 1)
		ratios.push(round(sideA.first / sideB.first))
	}
	return ratios
}

async function drain(generator: AsyncGenerator<number, unknown>): Promise<number> {
	return (await Array.fromAsync(generator)).length
}

async function runBatch(
	tokenizer: TokenizerInterface,
	scheduler: ReturnType<typeof createBatchScheduler>,
	seed: number,
): Promise<void> {
	const prefix = buildPrompt(tokenizer, seed).slice(0, BATCH_SHARED)
	const prompts = TAILS.slice(0, BATCH_REQUESTS).map((tail) => [
		...prefix,
		...tokenizer.encode(tail).slice(0, 16),
	])
	const [lead = [], ...followers] = prompts
	const opening = scheduler.generate(lead, { limit: BATCH_LIMIT })
	await opening.next()
	const pending = [
		drain(opening),
		...followers.map((prompt) => drain(scheduler.generate(prompt, { limit: BATCH_LIMIT }))),
	]
	await Promise.all(pending)
}

async function runStaggered(
	tokenizer: TokenizerInterface,
	scheduler: ReturnType<typeof createBatchScheduler>,
	seed: number,
): Promise<void> {
	const prefix = buildPrompt(tokenizer, seed).slice(0, BATCH_SHARED)
	const prompts = TAILS.slice(0, BATCH_REQUESTS).map((tail) => [
		...prefix,
		...tokenizer.encode(tail).slice(0, 16),
	])
	const [lead = [], ...followers] = prompts
	const opening = scheduler.generate(lead, { limit: STAGGER_LIMIT })
	await opening.next()
	const pending = [drain(opening)]
	for (const prompt of followers) {
		const follower = scheduler.generate(prompt, { limit: BATCH_LIMIT })
		await follower.next()
		pending.push(drain(follower))
	}
	await Promise.all(pending)
}

async function collectBatch(
	tokenizer: TokenizerInterface,
	scheduler: ReturnType<typeof createBatchScheduler>,
	seeds: readonly number[],
): Promise<readonly Seam[]> {
	const hits: Sample[] = []
	const bytes: Sample[] = []
	for (const seed of seeds) {
		const before = readHostLoad()
		const statsBefore = scheduler.stats()
		await runBatch(tokenizer, scheduler, seed)
		const after = readHostLoad()
		const stats = scheduler.stats()
		hits.push(readSample(before, after, stats.hits - statsBefore.hits))
		bytes.push(readSample(before, after, stats.bytes))
	}
	return [summarizeSeam('batch.hits', 'count', hits), summarizeSeam('batch.bytes', 'bytes', bytes)]
}

function createTally(): Tally {
	return {
		buffers: {
			prefill: new Float64Array(METRIC_CAPACITY),
			gap: new Float64Array(METRIC_CAPACITY),
			stall: new Float64Array(METRIC_CAPACITY),
		},
		counts: { prefill: 0, gap: 0, stall: 0 },
	}
}

function resetTally(tally: Tally): void {
	tally.counts.prefill = 0
	tally.counts.gap = 0
	tally.counts.stall = 0
}

function recordMetric(tally: Tally, name: InferMetricName, value: number): void {
	if (name !== 'prefill' && name !== 'gap' && name !== 'stall') return
	const count = tally.counts[name]
	if (count >= METRIC_CAPACITY) return
	tally.buffers[name][count] = value
	tally.counts[name] = count + 1
}

function readTally(tally: Tally, name: Tallied, fraction: number): number {
	const count = tally.counts[name]
	if (count === 0) throw new Error(`A metric run reported no ${name} metric.`)
	return computeRank(tally.buffers[name].subarray(0, count), fraction)
}

async function collectPrefill(
	backbone: BackboneInterface,
	seeds: readonly number[],
): Promise<readonly Seam[]> {
	const tally = createTally()
	if (backbone.emitter === undefined) throw new Error('The backbone carries no emitter.')
	backbone.emitter.on('metric', (name, value) => {
		recordMetric(tally, name, value)
	})
	const rates: Sample[] = []
	for (const seed of seeds) {
		resetTally(tally)
		const before = readHostLoad()
		await readGeneration(backbone, seed, 1)
		const after = readHostLoad()
		rates.push(readSample(before, after, readTally(tally, 'prefill', 0.5)))
	}
	return [summarizeSeam('qwen.prefill', 'rows/s', rates, 'metric')]
}

async function collectSteps(
	tokenizer: TokenizerInterface,
	scheduler: ReturnType<typeof createBatchScheduler>,
	seeds: readonly number[],
): Promise<readonly Seam[]> {
	const tally = createTally()
	scheduler.emitter.on('metric', (name, value) => {
		recordMetric(tally, name, value)
	})
	const gapP50: Sample[] = []
	const gapP95: Sample[] = []
	const stallP50: Sample[] = []
	const stallP95: Sample[] = []
	for (const seed of seeds) {
		resetTally(tally)
		const before = readHostLoad()
		await runStaggered(tokenizer, scheduler, seed)
		const after = readHostLoad()
		if (tally.counts.stall < 2) {
			throw new Error(`A staggered run reported ${tally.counts.stall} stall metrics; 2 are read.`)
		}
		gapP50.push(readSample(before, after, readTally(tally, 'gap', 0.5)))
		gapP95.push(readSample(before, after, readTally(tally, 'gap', 0.95)))
		stallP50.push(readSample(before, after, readTally(tally, 'stall', 0.5)))
		stallP95.push(readSample(before, after, readTally(tally, 'stall', 0.95)))
	}
	return [
		summarizeSeam('batch.gap.p50', 'ms', gapP50, 'metric'),
		summarizeSeam('batch.gap.p95', 'ms', gapP95, 'metric'),
		summarizeSeam('batch.stall.p50', 'ms', stallP50, 'metric'),
		summarizeSeam('batch.stall.p95', 'ms', stallP95, 'metric'),
	]
}

function readDate(): string {
	return new Date().toISOString().slice(0, 10)
}

function readHostKey(): string {
	const processors = cpus()
	const model = processors[0]?.model.trim() ?? 'unknown'
	const gib = Math.round(totalmem() / 2 ** 30)
	return `${model} x${processors.length} ${gib}GiB ${platform()}-${arch()}`
}

const { values } = parseArgs({
	options: {
		version: { type: 'string' },
		out: { type: 'string' },
		metrics: { type: 'boolean' },
	},
})
const version = values.version ?? '0.0.1'
const metrics = values.metrics === true || version !== '0.0.1'
const out = resolve(ROOT, values.out ?? join('studies', 'bottlenecks', `${version}.json`))
const started = performance.now()
const guard = AbortSignal.timeout(COLLECT_TIMEOUT)
guard.addEventListener('abort', () => {
	console.error(`The collection ran past ${COLLECT_TIMEOUT} ms.`)
	process.exit(2)
})

const instructRoot = join(ROOT, 'tmp', 'ref', 'smollm2-135m-instruct')
const instruct = importBase(
	await readFile(join(instructRoot, 'model.safetensors')),
	await readFile(join(instructRoot, 'tokenizer.json'), 'utf8'),
	await readFile(join(instructRoot, 'config.json'), 'utf8'),
	await readFile(join(instructRoot, 'tokenizer_config.json'), 'utf8'),
)
const smollm2 = await createBackbone(new MemorySource(instruct), {
	executor: createThreadExecutor(createNodeThreadHost({ size: WORKERS })),
	strict: true,
	limit: LIMIT,
	signal: guard,
})
const qwen = await createBackbone(
	await createFileSource(join(ROOT, 'tmp', 'ref', 'qwen35', 'model.gguf')),
	{
		executor: createThreadExecutor(createNodeThreadHost({ size: WORKERS })),
		strict: true,
		limit: LIMIT,
		signal: guard,
	},
)
const shared = await createSharedWeights(new MemorySource(instruct), {
	slots: 1,
	limit: LIMIT,
	signal: guard,
})
const batchExecutor = createThreadExecutor(createNodeThreadHost({ size: WORKERS }))
const kernel = compileKernel(true, true)
const context: ExecutorContext = {
	memory: shared.memory,
	strict: true,
	architecture: shared.architecture,
	limit: LIMIT,
	...(kernel === undefined ? {} : { module: kernel }),
}
await batchExecutor.start(context)
const scheduler = createBatchScheduler({
	forward: createKernelForward({ context, weights: shared.weights, executor: batchExecutor }),
	tokenizer: shared.tokenizer,
	architecture: shared.architecture,
	digest: shared.digest,
	limit: LIMIT,
	slots: BATCH_REQUESTS,
	block: 16,
	chunk: 64,
	cache: 'F32',
	prefixes: 4,
})
const seeds = Array.from({ length: RUNS }, (_, index) => index)
try {
	const smollm2Seams = await collectModel(
		smollm2,
		'smollm2',
		SMOLLM2_DECODE,
		seeds.map((index) => 1000 + index),
	)
	const qwenSeams = await collectModel(
		qwen,
		'qwen',
		QWEN_DECODE,
		seeds.map((index) => 2000 + index),
	)
	const prefillSeams = metrics
		? await collectPrefill(
				qwen,
				seeds.map((index) => 2100 + index),
			)
		: []
	const batchSeams = await collectBatch(
		shared.tokenizer,
		scheduler,
		seeds.map((index) => 3000 + index * 10),
	)
	const stepSeams = metrics
		? await collectSteps(
				shared.tokenizer,
				scheduler,
				seeds.map((index) => 3500 + index * 10),
			)
		: []
	const ratios = await collectCalibration(
		smollm2,
		seeds.map((index) => 4000 + index * 10),
	)
	const snapshot = {
		schema: 1,
		version,
		commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim(),
		date: readDate(),
		host: { key: readHostKey(), node: process.version },
		band: FIRST_BAND,
		calibration: {
			ratios,
			median: round(computeMedian(ratios)),
			inside: ratios.every((ratio) => ratio >= FIRST_BAND.low && ratio <= FIRST_BAND.high),
		},
		seams: [...smollm2Seams, ...qwenSeams, ...prefillSeams, ...batchSeams, ...stepSeams],
		elapsed: round((performance.now() - started) / 1000),
	}
	mkdirSync(dirname(out), { recursive: true })
	writeFileSync(out, `${JSON.stringify(snapshot, undefined, '\t')}\n`)
	console.log(
		`Wrote ${out} in ${snapshot.elapsed} s; calibration inside ${snapshot.calibration.inside}.`,
	)
} finally {
	await scheduler.destroy()
	await batchExecutor.destroy()
	await smollm2.destroy()
	await qwen.destroy()
}
process.exit(0)
