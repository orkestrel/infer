// Benchmarks ROADMAP.md item 34 (Step 8a: 15-entrypoint Compact WY C = 64 Gated DeltaNet
// backward in GraphicsBackward) on real Qwen3.5-0.8B (tmp/ref/qwen35/model.gguf, L = 256, K = 64,
// r = 8, 1 warmup + 3 timed steps) through Playwright Chromium WebGPU against the sequential baseline
// recorded in tmp/units/u4-wy-rehearsal.json.
// Writes tmp/units/s8a-wy-benchmark.json and prints a structured summary.
// Run solo from infer's root (or worktree root):
//   node --experimental-strip-types studies/generators/benchmarkWY.ts
import type { IncomingMessage, ServerResponse } from 'node:http'
import { isRecord, parseJSON } from '@orkestrel/contract'
import {
	createReadStream,
	existsSync,
	mkdirSync,
	readdirSync,
	readFileSync,
	statSync,
	writeFileSync,
} from 'node:fs'
import { createServer } from 'node:http'
import { dirname, extname, resolve, sep } from 'node:path'
import { chromium } from 'playwright'
import { resolvePinnedBrowser } from '../../configs/browsers.ts'

const STEP_SPAN = 256
const STEP_SEGMENT = 64
const STEP_RANK = 8
const STEP_TIMED = 3
const WY_RATIO_GATE = 0.372
const LOSS_TOLERANCE = 1e-4

const TARGET = resolve('tmp', 'units', 's8a-wy-benchmark.json')
const BROWSER_ARGUMENTS: readonly string[] = Object.freeze([
	'--force_high_performance_gpu',
	'--enable-unsafe-webgpu',
	'--enable-features=WebGPU',
	'--enable-dawn-features=allow_unsafe_apis',
])
const WY_ENTRIES: readonly string[] = Object.freeze([
	'wyLam',
	'wyGram',
	'wySolve',
	'wyProjB',
	'wySolveR',
	'wyFwdOut',
	'wyFwdState',
	'wyBwdDSK',
	'wyBwdDB',
	'wyBwdPairs',
	'wyBwdQK',
	'wyBwdBetaLam',
	'wyBwdLogSuffix',
	'wyBwdStateUpdate',
	'reduceGrouped',
])
const MIME: Readonly<Record<string, string>> = Object.freeze({
	'.js': 'text/javascript',
	'.json': 'application/json',
	'.html': 'text/html',
})

interface BaselineStep {
	readonly fullStepMedianMs: number
	readonly gpuTotalPassMs: number
	readonly deltaRecurBwdMedianMs: number
	readonly losses: readonly number[]
}

interface StepInput {
	readonly url: string
	readonly limit: number
	readonly tokens: readonly number[]
	readonly prompt: number
	readonly segment: number
	readonly rank: number
	readonly timed: number
}

interface StepSample {
	readonly wallMs: number
	readonly passCount: number
	readonly invalidPasses: number
	readonly gpuTotalMs: number
	readonly byEntryMs: Readonly<Record<string, number>>
	readonly loss: number
}

interface DeltaShape {
	readonly values: number
	readonly head: number
	readonly chunk: number
}

interface StepReport {
	readonly adapter: Readonly<Record<string, string>>
	readonly delta: DeltaShape
	readonly deviceErrors: readonly string[]
	readonly steps: readonly StepSample[]
}

interface PassRecord {
	readonly entry: string
	readonly durationMs: number
	readonly valid: boolean
}

// Raw script text is required by Playwright addInitScript to wrap WebGPU prototypes before page load.
const PROFILE_INIT = `(() => {
	const CAP = 4096
	const state = {
		enabled: false,
		feature: false,
		errors: [],
		sets: [],
		entries: new WeakMap(),
		encoders: new WeakMap(),
		passes: new WeakMap(),
		clear() {
			state.sets = []
		},
		drain() {
			const drained = state.sets
			state.sets = []
			return drained
		},
	}
	globalThis.__profile = state
	const request = GPUAdapter.prototype.requestDevice
	GPUAdapter.prototype.requestDevice = async function (descriptor) {
		state.feature = this.features.has('timestamp-query')
		if (!state.feature) return request.call(this, descriptor)
		const features = new Set((descriptor && descriptor.requiredFeatures) || [])
		features.add('timestamp-query')
		const device = await request.call(this, { ...descriptor, requiredFeatures: [...features] })
		device.addEventListener('uncapturederror', (event) => state.errors.push(String(event.error && event.error.message)))
		return device
	}
	const sync = GPUDevice.prototype.createComputePipeline
	GPUDevice.prototype.createComputePipeline = function (descriptor) {
		const pipeline = sync.call(this, descriptor)
		state.entries.set(pipeline, descriptor.compute.entryPoint)
		return pipeline
	}
	const asyncCreate = GPUDevice.prototype.createComputePipelineAsync
	GPUDevice.prototype.createComputePipelineAsync = async function (descriptor) {
		const pipeline = await asyncCreate.call(this, descriptor)
		state.entries.set(pipeline, descriptor.compute.entryPoint)
		return pipeline
	}
	const create = GPUDevice.prototype.createCommandEncoder
	GPUDevice.prototype.createCommandEncoder = function (descriptor) {
		const encoder = create.call(this, descriptor)
		state.encoders.set(encoder, { device: this, sets: [] })
		return encoder
	}
	const begin = GPUCommandEncoder.prototype.beginComputePass
	GPUCommandEncoder.prototype.beginComputePass = function (descriptor) {
		const held = state.encoders.get(this)
		if (!state.enabled || held === undefined) return begin.call(this, descriptor)
		let set = held.sets[held.sets.length - 1]
		if (set === undefined || set.count * 2 >= CAP) {
			set = {
				count: 0,
				entries: [],
				querySet: held.device.createQuerySet({ type: 'timestamp', count: CAP }),
				resolve: held.device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
				read: held.device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
			}
			held.sets.push(set)
		}
		const index = set.count
		set.count += 1
		const record = { set, index }
		set.entries[index] = 'unknown'
		const pass = begin.call(this, { ...descriptor, timestampWrites: { querySet: set.querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 } })
		state.passes.set(pass, record)
		return pass
	}
	const assign = GPUComputePassEncoder.prototype.setPipeline
	GPUComputePassEncoder.prototype.setPipeline = function (pipeline) {
		const record = state.passes.get(this)
		if (record !== undefined) record.set.entries[record.index] = state.entries.get(pipeline) || 'unknown'
		return assign.call(this, pipeline)
	}
	const finish = GPUCommandEncoder.prototype.finish
	GPUCommandEncoder.prototype.finish = function (descriptor) {
		const held = state.encoders.get(this)
		if (held !== undefined) {
			for (const set of held.sets) {
				this.resolveQuerySet(set.querySet, 0, set.count * 2, set.resolve, 0)
				this.copyBufferToBuffer(set.resolve, 0, set.read, 0, set.count * 16)
				state.sets.push(set)
			}
			held.sets = []
		}
		return finish.call(this, descriptor)
	}
})()`

async function executeBrowserStepBenchmark(input: StepInput): Promise<unknown> {
	try {
		const profile: unknown = Reflect.get(globalThis, '__profile')
		if (typeof profile !== 'object' || profile === null) {
			return { error: 'profile instrumentation state is absent' }
		}
		const core = await import('@orkestrel/infer')
		const browser = await import('@orkestrel/infer/browser')
		const gpu = navigator.gpu
		if (gpu === undefined) return { error: 'navigator.gpu is undefined' }
		const probe = await gpu.requestAdapter({ powerPreference: 'high-performance' })
		if (probe === null) return { error: 'requestAdapter returned null' }
		if (!probe.features.has('timestamp-query')) {
			return {
				error: `adapter lacks 'timestamp-query'; features: ${Array.from(probe.features).join(',')}`,
			}
		}
		const adapterDetails = probe.info
		const source = await core.createHTTPSource(input.url)
		const size = source.size
		const piece = Math.min(
			core.PIECE_LIMIT,
			2 ** Math.max(0, Math.ceil(Math.log2(size / core.LOAD_PIECES))),
		)
		const bytes = new Uint8Array(size)
		for (const [offset, length] of core.computePieces(0, size, piece)) {
			bytes.set(await source.read(offset, length), offset)
		}
		const header = core.readGGUFHeader(bytes)
		const architecture = core.readArchitecture(header.metadata)
		const weights = core.computeWeightLayout(architecture, input.limit, header.tensors)
		const pages = Math.ceil(weights.length / core.MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		core.writeWeights(memory, bytes, header, weights)
		const context = { memory, strict: false, architecture, limit: input.limit }
		const backward = await browser.createGraphicsBackward({ context, weights })
		const hasTimestampFeature: unknown = Reflect.get(profile, 'feature')
		if (hasTimestampFeature !== true) {
			await backward.destroy()
			return { error: "device was created without 'timestamp-query'" }
		}
		try {
			await backward.configure({
				mode: 'adapter',
				segment: input.segment,
				adapter: { rank: input.rank, alpha: 16, seed: 7 },
			})
			const span = { tokens: Uint32Array.from(input.tokens), prompt: input.prompt }
			const steps: StepSample[] = []
			const stepNumbers = Array.from({ length: input.timed + 1 }, (_, index) => index + 1)
			const clearSets: unknown = Reflect.get(profile, 'clear')
			const drainSets: unknown = Reflect.get(profile, 'drain')
			if (typeof clearSets !== 'function' || typeof drainSets !== 'function') {
				return { error: 'profile bridge lacks clear() or drain()' }
			}
			for (const step of stepNumbers) {
				const timed = step > 1
				Reflect.apply(clearSets, profile, [])
				Reflect.set(profile, 'enabled', timed)
				const started = performance.now()
				await backward.zero()
				const reading = await backward.accumulate(span)
				await backward.step({
					step,
					rate: 1e-4,
					decay: 0.01,
					first: 0.9,
					second: 0.999,
					epsilon: 1e-8,
					clip: 1,
				})
				const wallMs = performance.now() - started
				Reflect.set(profile, 'enabled', false)
				if (!timed) continue
				const rawSets: unknown = Reflect.apply(drainSets, profile, [])
				if (!Array.isArray(rawSets)) {
					return { error: 'profile bridge drain() did not return an array' }
				}
				const passLog: PassRecord[] = []
				for (let setIndex = 0; setIndex < rawSets.length; setIndex += 1) {
					const rawRecord: unknown = rawSets[setIndex]
					if (typeof rawRecord !== 'object' || rawRecord === null) {
						return { error: 'profile bridge returned a non-object query set record' }
					}
					const count: unknown = Reflect.get(rawRecord, 'count')
					const entries: unknown = Reflect.get(rawRecord, 'entries')
					const querySet: unknown = Reflect.get(rawRecord, 'querySet')
					const resolveBuffer: unknown = Reflect.get(rawRecord, 'resolve')
					const readBuffer: unknown = Reflect.get(rawRecord, 'read')
					if (
						typeof count !== 'number' ||
						!Array.isArray(entries) ||
						!entries.every((entry: unknown): entry is string => typeof entry === 'string') ||
						!(querySet instanceof GPUQuerySet) ||
						!(resolveBuffer instanceof GPUBuffer) ||
						!(readBuffer instanceof GPUBuffer)
					) {
						return { error: 'profile bridge returned a malformed query set record' }
					}
					await readBuffer.mapAsync(browser.PASS_USAGE.map)
					const stamps = new BigUint64Array(readBuffer.getMappedRange().slice(0))
					readBuffer.unmap()
					for (let index = 0; index < count; index += 1) {
						const begin = stamps[index * 2] ?? 0n
						const end = stamps[index * 2 + 1] ?? 0n
						const valid = end > begin
						passLog.push({
							entry: entries[index] ?? 'unknown',
							durationMs: valid ? Number(end - begin) / 1e6 : 0,
							valid,
						})
					}
					querySet.destroy()
					resolveBuffer.destroy()
					readBuffer.destroy()
				}
				const validPasses = passLog.filter((record) => record.valid)
				const entryNames = Array.from(new Set(validPasses.map((record) => record.entry)))
				const byEntryMs = Object.fromEntries(
					entryNames.map((entry) => [
						entry,
						validPasses.reduce(
							(total, record) => (record.entry === entry ? total + record.durationMs : total),
							0,
						),
					]),
				)
				steps.push({
					wallMs,
					passCount: passLog.length,
					invalidPasses: passLog.length - validPasses.length,
					gpuTotalMs: validPasses.reduce((total, record) => total + record.durationMs, 0),
					byEntryMs,
					loss: reading.loss,
				})
			}
			const rawErrors: unknown = Reflect.get(profile, 'errors')
			return {
				adapter: {
					vendor: adapterDetails.vendor,
					architecture: adapterDetails.architecture,
					device: adapterDetails.device,
					description: adapterDetails.description,
				},
				delta: {
					values: architecture.delta === undefined ? 0 : architecture.delta.values,
					head: architecture.delta === undefined ? 0 : architecture.delta.head,
					chunk: core.DELTA_WY_CHUNK,
				},
				deviceErrors: Array.isArray(rawErrors)
					? rawErrors.map((entry: unknown) => String(entry))
					: [],
				steps,
			}
		} finally {
			await backward.destroy()
		}
	} catch (error) {
		return { error: error instanceof Error ? (error.stack ?? error.message) : String(error) }
	}
}

function isNumbers(value: unknown): value is number[] {
	return Array.isArray(value) && value.every((entry) => typeof entry === 'number')
}

function round(value: number): number {
	return Number(value.toFixed(4))
}

function computeMedian(values: readonly number[]): number {
	const sorted = values.toSorted((a, b) => a - b)
	const middle = sorted.length >> 1
	const low = sorted[middle - 1] ?? Number.NaN
	const high = sorted[middle] ?? Number.NaN
	return sorted.length % 2 === 1 ? high : (low + high) / 2
}

function resolveFixturePath(candidates: readonly string[], label: string): string {
	const found = candidates.find((candidate) => existsSync(candidate))
	if (found === undefined) {
		throw new Error(`Could not locate ${label}; checked: ${candidates.join(', ')}`)
	}
	return found
}

function readNumberField(record: object, key: string): number {
	const value: unknown = Reflect.get(record, key)
	if (typeof value !== 'number') throw new Error(`Missing numeric field "${key}"`)
	return value
}

function readBaseline(path: string): BaselineStep {
	const parsed = parseJSON(readFileSync(path, 'utf8'))
	if (!isRecord(parsed)) throw new Error(`Baseline file ${path} is not a JSON object`)
	const step: unknown = Reflect.get(parsed, 'graphicsBackwardStep')
	if (!isRecord(step)) throw new Error(`Baseline file ${path} lacks graphicsBackwardStep`)
	const losses: unknown = Reflect.get(step, 'losses')
	if (!isNumbers(losses)) throw new Error(`Baseline file ${path} lacks numeric losses`)
	return {
		fullStepMedianMs: readNumberField(step, 'fullStepMedianMs'),
		gpuTotalPassMs: readNumberField(step, 'gpuTotalPassMs'),
		deltaRecurBwdMedianMs: readNumberField(step, 'deltaRecurBwdMedianMs'),
		losses,
	}
}

function readAdapter(record: object): Readonly<Record<string, string>> {
	const value: unknown = Reflect.get(record, 'adapter')
	if (!isRecord(value)) throw new Error('WebGPU page returned no adapter record')
	return Object.fromEntries(
		['vendor', 'architecture', 'device', 'description'].map((key) => {
			const field: unknown = Reflect.get(value, key)
			return [key, typeof field === 'string' ? field : '']
		}),
	)
}

function readStepSample(value: unknown): StepSample {
	if (!isRecord(value)) throw new Error('step sample is not a record')
	const byEntry: unknown = Reflect.get(value, 'byEntryMs')
	if (!isRecord(byEntry)) throw new Error('step sample lacks byEntryMs')
	return {
		wallMs: readNumberField(value, 'wallMs'),
		passCount: readNumberField(value, 'passCount'),
		invalidPasses: readNumberField(value, 'invalidPasses'),
		gpuTotalMs: readNumberField(value, 'gpuTotalMs'),
		loss: readNumberField(value, 'loss'),
		byEntryMs: Object.fromEntries(
			Object.entries(byEntry).filter(
				(entry): entry is [string, number] => typeof entry[1] === 'number',
			),
		),
	}
}

function readDeltaShape(record: object): DeltaShape {
	const value: unknown = Reflect.get(record, 'delta')
	if (!isRecord(value)) throw new Error('WebGPU page returned no delta shape record')
	return {
		values: readNumberField(value, 'values'),
		head: readNumberField(value, 'head'),
		chunk: readNumberField(value, 'chunk'),
	}
}

function readStepReport(value: unknown): StepReport {
	if (!isRecord(value)) throw new Error('step page returned a non-record result')
	const failure: unknown = Reflect.get(value, 'error')
	if (typeof failure === 'string') throw new Error(failure)
	const steps: unknown = Reflect.get(value, 'steps')
	const errors: unknown = Reflect.get(value, 'deviceErrors')
	if (!Array.isArray(steps)) throw new Error('step page returned no steps')
	return {
		adapter: readAdapter(value),
		delta: readDeltaShape(value),
		deviceErrors: Array.isArray(errors) ? errors.map(String) : [],
		steps: steps.map(readStepSample),
	}
}

function buildImportMap(): Readonly<Record<string, string>> {
	const root = resolve('node_modules', '@orkestrel')
	const entries = readdirSync(root).flatMap((name): Array<[string, string]> => {
		try {
			const manifest = parseJSON(readFileSync(resolve(root, name, 'package.json'), 'utf8'))
			const exported: unknown = isRecord(manifest) ? Reflect.get(manifest, 'exports') : undefined
			const entry: unknown = isRecord(exported) ? Reflect.get(exported, '.') : undefined
			const imported: unknown = isRecord(entry) ? Reflect.get(entry, 'import') : undefined
			const target: unknown = isRecord(imported) ? Reflect.get(imported, 'default') : imported
			const path = typeof target === 'string' ? target : undefined
			return path === undefined
				? []
				: [[`@orkestrel/${name}`, `/node_modules/@orkestrel/${name}/${path.replace(/^\.\//, '')}`]]
		} catch {
			return []
		}
	})
	return Object.fromEntries([
		...entries,
		['@orkestrel/infer', '/dist/src/core/index.js'],
		['@orkestrel/infer/browser', '/dist/src/browser/index.js'],
	])
}

function serveRange(request: IncomingMessage, response: ServerResponse, modelPath: string): void {
	const size = statSync(modelPath).size
	const header = request.headers.range
	const match = header === undefined ? undefined : (/^bytes=(\d+)-(\d*)$/.exec(header) ?? undefined)
	if (match === undefined) {
		response.writeHead(200, { 'content-length': size, 'accept-ranges': 'bytes' })
		if (request.method === 'HEAD') response.end()
		else createReadStream(modelPath).pipe(response)
		return
	}
	const start = Number(match[1])
	const end =
		match[2] === '' || match[2] === undefined ? size - 1 : Math.min(Number(match[2]), size - 1)
	response.writeHead(206, {
		'content-type': 'application/octet-stream',
		'content-length': end - start + 1,
		'content-range': `bytes ${start}-${end}/${size}`,
		'accept-ranges': 'bytes',
	})
	if (request.method === 'HEAD') response.end()
	else createReadStream(modelPath, { start, end }).pipe(response)
}

function serveStep(
	request: IncomingMessage,
	response: ServerResponse,
	page: string,
	modelPath: string,
): void {
	const path = decodeURIComponent((request.url ?? '/').split('?')[0] ?? '/')
	if (path === '/') {
		response.writeHead(200, { 'content-type': 'text/html' })
		response.end(page)
		return
	}
	if (path === '/model.gguf') {
		serveRange(request, response, modelPath)
		return
	}
	const file = resolve(`.${path}`)
	const allowed = [resolve('dist'), resolve('node_modules')].some((root) =>
		file.startsWith(root + sep),
	)
	if (!allowed || !existsSync(file) || !statSync(file).isFile()) {
		response.writeHead(404)
		response.end()
		return
	}
	response.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream' })
	createReadStream(file).pipe(response)
}

async function executeStepBenchmark(modelPath: string): Promise<StepReport> {
	const map = JSON.stringify({ imports: buildImportMap() })
	const page = `<html><head><script type="importmap">${map}</script></head><body></body></html>`
	const server = createServer((request, response) => serveStep(request, response, page, modelPath))
	await new Promise<void>((done) => server.listen(0, '127.0.0.1', done))
	const address = server.address()
	if (address === null || typeof address === 'string') {
		server.close()
		throw new Error('server has no port')
	}
	const base = `http://127.0.0.1:${address.port}`
	const executable = resolvePinnedBrowser()
	const browser = await chromium.launch({
		...(executable === undefined ? {} : { executablePath: executable }),
		headless: true,
		args: [...BROWSER_ARGUMENTS],
	})
	try {
		const tab = await browser.newPage()
		tab.on('pageerror', (error) => console.error('pageerror', error.message))
		await tab.addInitScript({ content: PROFILE_INIT })
		await tab.goto(`${base}/`)
		const tokens = Array.from({ length: STEP_SPAN }, (_, index) => 1000 + ((index * 37) % 5000))
		const result: unknown = await tab.evaluate(executeBrowserStepBenchmark, {
			url: `${base}/model.gguf`,
			limit: STEP_SPAN,
			tokens,
			prompt: STEP_SEGMENT,
			segment: STEP_SEGMENT,
			rank: STEP_RANK,
			timed: STEP_TIMED,
		})
		return readStepReport(result)
	} finally {
		await browser.close()
		server.close()
	}
}

function sumWYEntries(sample: StepSample): number {
	return WY_ENTRIES.reduce((total, entry) => total + (sample.byEntryMs[entry] ?? 0), 0)
}

function computeTopEntriesMean(steps: readonly StepSample[]): Readonly<Record<string, number>> {
	const names = Array.from(new Set(steps.flatMap((sample) => Object.keys(sample.byEntryMs))))
	const means = names.map((entry): readonly [string, number] => [
		entry,
		steps.reduce((total, sample) => total + (sample.byEntryMs[entry] ?? 0), 0) / steps.length,
	])
	return Object.fromEntries(
		means
			.toSorted((a, b) => b[1] - a[1])
			.slice(0, 15)
			.map(([entry, ms]) => [entry, round(ms)]),
	)
}

function computeVRAMSummary(delta: DeltaShape): Readonly<Record<string, number>> {
	const deltaInner = delta.values * delta.head
	const deltaMatrixLength = delta.values * delta.head * delta.head
	const wyChunks = Math.max(1, Math.ceil(STEP_SEGMENT / delta.chunk))
	const wyWidth = Math.min(delta.chunk, STEP_SEGMENT)
	const wyScratchFloats =
		3 * delta.values * wyWidth + 6 * delta.values * wyWidth * wyWidth + 7 * wyWidth * deltaInner
	const compactWYFloats = (wyChunks + 1) * deltaMatrixLength + wyScratchFloats
	const sequentialFloats = (STEP_SEGMENT + 1) * deltaMatrixLength
	const bytesPerMiB = 1024 * 1024
	const sequentialTrajectoryMiB = (sequentialFloats * 4) / bytesPerMiB
	const compactWYTrajectoryMiB = (compactWYFloats * 4) / bytesPerMiB
	return {
		sequentialTrajectoryFloats: sequentialFloats,
		compactWYTrajectoryFloats: compactWYFloats,
		sequentialTrajectoryMiB: round(sequentialTrajectoryMiB),
		compactWYTrajectoryMiB: round(compactWYTrajectoryMiB),
		savedMiB: round(sequentialTrajectoryMiB - compactWYTrajectoryMiB),
	}
}

function computeMaxLossDiff(measured: readonly number[], baseline: readonly number[]): number {
	if (measured.length !== baseline.length) return Number.POSITIVE_INFINITY
	return measured.reduce(
		(worst, value, index) => Math.max(worst, Math.abs(value - (baseline[index] ?? Number.NaN))),
		0,
	)
}

async function main(): Promise<void> {
	const modelPath = resolveFixturePath(
		[
			resolve('tmp', 'ref', 'qwen35', 'model.gguf'),
			resolve('..', '..', 'ref', 'qwen35', 'model.gguf'),
		],
		'qwen35 model.gguf',
	)
	const baselinePath = resolveFixturePath(
		[
			resolve('tmp', 'units', 'u4-wy-rehearsal.json'),
			resolve('..', '..', 'units', 'u4-wy-rehearsal.json'),
		],
		'u4-wy-rehearsal.json baseline',
	)
	const baseline = readBaseline(baselinePath)
	const report = await executeStepBenchmark(modelPath)

	const fullStepMedianMs = computeMedian(report.steps.map((sample) => sample.wallMs))
	const gpuTotalPassMs = computeMedian(report.steps.map((sample) => sample.gpuTotalMs))
	const wyTotalMedianMs = computeMedian(report.steps.map(sumWYEntries))
	const wyByEntryMedianMs = Object.fromEntries(
		WY_ENTRIES.map((entry) => [
			entry,
			round(computeMedian(report.steps.map((sample) => sample.byEntryMs[entry] ?? 0))),
		]),
	)
	const wyRatio = wyTotalMedianMs / baseline.deltaRecurBwdMedianMs
	const wySpeedup = baseline.deltaRecurBwdMedianMs / wyTotalMedianMs
	const wallGain = (baseline.fullStepMedianMs - fullStepMedianMs) / baseline.fullStepMedianMs
	const gpuPassGain = (baseline.gpuTotalPassMs - gpuTotalPassMs) / baseline.gpuTotalPassMs
	const measuredLosses = report.steps.map((sample) => sample.loss)
	const maxLossDiff = computeMaxLossDiff(measuredLosses, baseline.losses)
	const invalidPasses = report.steps.map((sample) => sample.invalidPasses)

	const wyRatioGate = wyRatio <= WY_RATIO_GATE
	const deviceErrorsClean = report.deviceErrors.length === 0
	const invalidPassesClean = invalidPasses.every((count) => count === 0)
	const lossParityClean = maxLossDiff <= LOSS_TOLERANCE
	const passed = wyRatioGate && deviceErrorsClean && invalidPassesClean && lossParityClean

	const result = {
		item: 34,
		shape: { L: STEP_SPAN, K: STEP_SEGMENT, r: STEP_RANK, timedSteps: STEP_TIMED },
		adapter: report.adapter,
		baseline,
		measured: {
			stepWallMs: report.steps.map((sample) => round(sample.wallMs)),
			stepGpuPassMs: report.steps.map((sample) => round(sample.gpuTotalMs)),
			passCounts: report.steps.map((sample) => sample.passCount),
			invalidPasses,
			losses: measuredLosses,
			deviceErrors: report.deviceErrors,
			fullStepMedianMs: round(fullStepMedianMs),
			gpuTotalPassMs: round(gpuTotalPassMs),
			wyTotalMedianMs: round(wyTotalMedianMs),
			wyByEntryMedianMs,
			topEntriesMeanMs: computeTopEntriesMean(report.steps),
		},
		comparison: {
			wyRatio: round(wyRatio),
			wySpeedup: round(wySpeedup),
			wallGain: round(wallGain),
			gpuPassGain: round(gpuPassGain),
			maxLossDiff,
		},
		vram: computeVRAMSummary(report.delta),
		gates: {
			wyRatioLimit: WY_RATIO_GATE,
			wyRatioGate,
			deviceErrorsClean,
			invalidPassesClean,
			lossParityClean,
			passed,
		},
	}

	mkdirSync(dirname(TARGET), { recursive: true })
	writeFileSync(TARGET, `${JSON.stringify(result, null, '\t')}\n`)
	console.log(JSON.stringify(result, null, 2))
	if (!passed) process.exitCode = 2
}

await main()
