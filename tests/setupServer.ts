import type {
	AdapterInterface,
	Architecture,
	BackboneInterface,
	BackwardInterface,
	BatchPage,
	BatchSpan,
	DeltaState,
	ExecutorInterface,
	ForwardFunction,
	ForwardInterface,
	ForwardOptions,
	ForwardPort,
	ForwardSetup,
	RotaryPosition,
	SchemaMaskState,
	ThreadHostInterface,
	VisionContext,
} from '@src/core'
import type { Message, ProviderDelta, ProviderRequest } from '@orkestrel/agent'
import type { ThreadBackwardInput, ThreadForwardInput } from '@src/server'
import type { Matrix, MatrixCase, MatrixValue, RecorderInterface, TLACase } from '@orkestrel/test'
import type { LoopbackInterface } from '@orkestrel/test/server'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { MessagePort } from 'node:worker_threads'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { existsSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { MessageChannel, Worker } from 'node:worker_threads'
import { isProviderAbortError } from '@orkestrel/agent'
import {
	isArray,
	isArrayBuffer,
	isFunction,
	isNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { createRecorder, resolveRoot, waitForDelay } from '@orkestrel/test'
import { createLoopback, executeNodeScript, readMatrix } from '@orkestrel/test/server'
import {
	Adapter,
	adapterToOptions,
	Backbone,
	BackbonePool,
	buildByteTable,
	compileSchemaGrammar,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaStateSizes,
	computeMixers,
	computeVisionLayout,
	CONTROL_SLOTS,
	createAdapter,
	createBackbone,
	createEncoder,
	createForwardWorker,
	createKernelBackward,
	createKernelForward,
	createInferProvider,
	createQwen35Format,
	createSchemaMask,
	createSerialExecutor,
	createThreadExecutor,
	InferError,
	isInferError,
	KernelForward,
	MEMORY_PAGE,
	MemorySource,
	PortForward,
	ProseMask,
	Qwen35Parser,
	THREAD_TIMEOUT,
	ThreadExecutor,
	TOKEN_TYPES,
	Tokenizer,
	UTF8_ENCODER,
} from '@src/core'
import {
	createNodeThreadHost,
	createThreadBackward,
	createThreadForward,
	FORWARD_BOOTSTRAP,
} from '@src/server'
import {
	buildAdapterPair,
	buildFixtureTokens,
	buildFixtureTypes,
	buildImageChatBase,
	buildTinyAdapterGGUF,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	buildTinyProjector,
	collectGeneration,
	createBackboneOptions,
	createBackwardOptions,
	createBlockContext,
	createDelayedBackbone,
	createRecordingForward,
	IMAGE_CHAT_ENCODER_LIMIT,
	IMAGE_CHAT_PROJECTOR,
	pickKernelForwardOptions,
	QWEN35_ROUND_LIMIT,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
	TINY_PROJECTORS,
} from './setup.js'

/**
 * Runs full garbage collections, a macrotask apart, until every reference is cleared or the rounds
 * run out, so a test can tell an object nothing holds from one something retains.
 *
 * @param references - The weak references to watch
 * @param rounds - The most collections to run
 * @returns How many references still hold their target
 */
export async function countRetainedTargets(
	references: ReadonlyArray<WeakRef<object>>,
	rounds = 20,
): Promise<number> {
	setFlagsFromString('--expose-gc')
	const collect: unknown = runInNewContext('gc')
	if (!isFunction(collect)) throw new Error('This Node build exposes no garbage collector.')
	for (let round = 0; round < rounds; round += 1) {
		// A read of a WeakRef keeps its target alive until the task ends, so each round gets its own.
		await waitForDelay(1)
		Reflect.apply(collect, undefined, [])
		await waitForDelay(1)
		if (references.every((reference) => reference.deref() === undefined)) return 0
	}
	return references.filter((reference) => reference.deref() !== undefined).length
}

/** Holds one E1 labelled row: its id, the state text the probes embedded, and its label. */
export interface LabelledRow {
	readonly id: string
	readonly state: string
	readonly label: string
}

/** Holds the P2 probe's reference set and the decisions its fast arm scored on it. */
export interface ProbeReference {
	/** Holds the reference rows' ids, in file order. */
	readonly ids: readonly string[]
	/** Holds the rows whose 7-way argmax is their label. */
	readonly multinomial: number
	/** Holds the rows whose binary decision is whether their label is `correction`. */
	readonly binary: number
	/** Holds the correction rows the binary head raised. */
	readonly caught: number
	/** Holds the rows the binary head raised. */
	readonly raised: number
}

/** Holds the files of a checkpoint the service project imports, as text or bytes. */
export interface CheckpointFiles {
	/** Holds `model.safetensors`. */
	readonly weights: Uint8Array
	/** Holds `tokenizer.json`. */
	readonly tokenizer: string
	/** Holds `config.json`. */
	readonly config: string
	/** Holds `tokenizer_config.json`, which `importBase` reads the chat template and special ids from. */
	readonly settings: string
}

/** Holds the pinned SmolLM2-135M files the service project reads, as text or bytes. */
export interface ModelFiles extends CheckpointFiles {
	/** Holds `README.md`, the real text the tokenizer proof round-trips. */
	readonly readme: string
}

/** Holds one generation speed recorded on this host at the speed shape, in one kernel mode. */
export interface RecordedSpeed {
	/** If `true`, the reading ran the strict mode; if `false`, the fast mode. */
	readonly strict: boolean
	/** Holds the median tokens per second after the first token. */
	readonly rate: number
	/** Holds the median prefill over the shape's sequence, in milliseconds. */
	readonly prefill: number
	/** Holds the median time to the first token after the shape's prompt, in milliseconds. */
	readonly first: number
}

/** Describes one Instruct checkpoint the service readings run, imported with its `tokenizer_config.json`. */
export interface InstructModel {
	/** Holds the checkpoint's name, as the readings' titles print it. */
	readonly name: string
	/** Holds the directory the checkpoint's files sit in. */
	readonly root: string
	/** Holds the SHA-256 of the base `importBase` writes from the checkpoint. */
	readonly digest: string
	/** Holds the speeds the speed shape read on this host, in the strict and the fast mode. */
	readonly speeds: readonly RecordedSpeed[]
}

/** Pins a checkpoint directory the service project reads: its name, revision, files, and digests. */
export interface ModelPin {
	/** Holds the checkpoint's Hugging Face repository. */
	readonly name: string
	/** Holds the checkpoint's Hugging Face revision. */
	readonly revision: string
	/** Holds the directory the files sit in. */
	readonly root: string
	/** Lists the file names the directory must hold. */
	readonly files: readonly string[]
	/** Holds the SHA-256 each pinned file must have, by file name. */
	readonly digests: ReadonlyMap<string, string>
}

/** Holds the workspace root, which this module sits one directory below. */
export const WORKSPACE_ROOT = fileURLToPath(resolveRoot(import.meta))

/** Holds the git-ignored directory of SmolLM2-135M at Hugging Face commit `93efa2f`. */
export const MODEL_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'smollm2-135m')

/** Holds the SHA-256 of `model.safetensors` at commit `93efa2f`. */
export const MODEL_DIGEST = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'

/** Lists the model files the service project needs. */
export const MODEL_FILES: readonly string[] = Object.freeze([
	'model.safetensors',
	'tokenizer.json',
	'tokenizer_config.json',
	'config.json',
	'README.md',
])

/** Pins SmolLM2-135M at commit `93efa2f`, the base the judge and the tokenizer proofs read. */
export const MODEL_PIN: ModelPin = Object.freeze({
	name: 'HuggingFaceTB/SmolLM2-135M',
	revision: '93efa2f',
	root: MODEL_ROOT,
	files: MODEL_FILES,
	digests: new Map([['model.safetensors', MODEL_DIGEST]]),
})

/** Holds the git-ignored directory of SmolLM2-135M-Instruct at Hugging Face commit `12fd25f`. */
export const INSTRUCT_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'smollm2-135m-instruct')

/** Holds the SHA-256 of SmolLM2-135M-Instruct's `model.safetensors` at commit `12fd25f`. */
export const INSTRUCT_DIGEST = '5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c'

/**
 * Holds the SHA-256 of the `tokenizer_config.json`, which holds the chat template, that
 * SmolLM2-135M-Instruct at commit `12fd25f` and SmolLM2-360M-Instruct at commit `a10cc15` both
 * carry, byte for byte.
 */
export const INSTRUCT_SETTINGS_DIGEST =
	'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df'

/** Lists the files of an Instruct checkpoint the service project needs; its directory holds no model card. */
export const INSTRUCT_FILES: readonly string[] = Object.freeze([
	'model.safetensors',
	'tokenizer.json',
	'tokenizer_config.json',
	'config.json',
])

/** Pins SmolLM2-135M-Instruct at commit `12fd25f`, the checkpoint the exit criterion reads. */
export const INSTRUCT_PIN: ModelPin = Object.freeze({
	name: 'HuggingFaceTB/SmolLM2-135M-Instruct',
	revision: '12fd25f',
	root: INSTRUCT_ROOT,
	files: INSTRUCT_FILES,
	digests: new Map([
		['model.safetensors', INSTRUCT_DIGEST],
		['tokenizer_config.json', INSTRUCT_SETTINGS_DIGEST],
	]),
})

/**
 * Holds the SHA-256 of the base `importBase` writes from the pinned Instruct checkpoint with its
 * `tokenizer_config.json`: the file every Instruct reading loads, on Node and in Chromium.
 */
export const INSTRUCT_BASE_DIGEST =
	'6cc428ebedb46e0074d0f25e888e20c54a6791fd47b64f7e0f00722ed2c22b96'

/** Holds the git-ignored directory of SmolLM2-360M-Instruct at Hugging Face commit `a10cc15`. */
export const INSTRUCT_360M_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'smollm2-360m-instruct')

/** Holds the SHA-256 of SmolLM2-360M-Instruct's `model.safetensors` at commit `a10cc15`. */
export const INSTRUCT_360M_DIGEST =
	'e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e'

/** Pins SmolLM2-360M-Instruct at commit `a10cc15`, the larger base the exit criterion reads. */
export const INSTRUCT_360M_PIN: ModelPin = Object.freeze({
	name: 'HuggingFaceTB/SmolLM2-360M-Instruct',
	revision: 'a10cc15',
	root: INSTRUCT_360M_ROOT,
	files: INSTRUCT_FILES,
	digests: new Map([
		['model.safetensors', INSTRUCT_360M_DIGEST],
		['tokenizer_config.json', INSTRUCT_SETTINGS_DIGEST],
	]),
})

/**
 * Holds the SHA-256 of the 725,553,216-byte base `importBase` writes from the pinned
 * SmolLM2-360M-Instruct checkpoint with its `tokenizer_config.json`: the file every 360M reading
 * loads, on Node and in Chromium.
 */
export const INSTRUCT_360M_BASE_DIGEST =
	'79023712387a8f94ac3ab35d8cb7c2d5c651a542e42db6937499957549eceb8d'

/** Describes one of Ollama's SmolLM2-135M-Instruct files the agreement reading loads. */
export interface RegistryFile {
	/** Holds the file's key in the sealed set's files: `q8`, `q6k`, or `q4km`. */
	readonly key: string
	/** Holds the file's quantization, as Ollama's tag spells it. */
	readonly name: string
	/** Holds the blob's path. */
	readonly path: string
	/** Holds the blob's SHA-256, which Ollama's registry names the blob by. */
	readonly digest: string
	/** Pins the blob for the service project's readiness. */
	readonly pin: ModelPin
}

/** Holds the git-ignored directory of Ollama's SmolLM2 files, each fetched from its registry. */
export const OLLAMA_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'ollama-smollm2')

/**
 * Lists Ollama's three SmolLM2-135M-Instruct files, `q8_0`, `q6_K`, and `q4_K_M`, each with its blob
 * path and its SHA-256, read by the census on 2026-11-22 and equal to the name the registry gives
 * the blob.
 */
export const OLLAMA_MODELS: readonly RegistryFile[] = Object.freeze(
	[
		['q8', 'q8_0', '40f7094960b6ede829145d102ca79451b364b27d9d8694d4406e002024cff357'],
		['q6k', 'q6_K', '69d21ecb0220c0a5558b7a96645ac94d66ef1764bc221fe886d2e3309022420f'],
		['q4km', 'q4_K_M', '8030f04528538d47bda434f6f0bdf3952c40a58123e4d5e755332f23731a8684'],
	].map(([key = '', name = '', digest = '']) => {
		const root = join(OLLAMA_ROOT, `135m-instruct-${name}`)
		return {
			key,
			name,
			path: join(root, 'model.gguf'),
			digest,
			pin: {
				name: `smollm2:135m-instruct-${name}`,
				revision: `sha256-${digest.slice(0, 12)}`,
				root,
				files: ['model.gguf'],
				digests: new Map([['model.gguf', digest]]),
			},
		}
	}),
)

/** Holds the git-ignored directory of Ollama's `qwen3.5:0.8b-q8_0` model blob, saved as `model.gguf`. */
export const QWEN35_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'qwen35')

/**
 * Holds the SHA-256 of that 811,843,520-byte blob, which Ollama's registry names it by and a
 * backbone that loads the file reports as its digest.
 */
export const QWEN35_DIGEST = '889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f'

/** Pins Ollama's `qwen3.5:0.8b-q8_0` blob, the Qwen3.5 file the service project reads. */
export const QWEN35_PIN: ModelPin = Object.freeze({
	name: 'qwen3.5:0.8b-q8_0',
	revision: `sha256-${QWEN35_DIGEST.slice(0, 12)}`,
	root: QWEN35_ROOT,
	files: Object.freeze(['model.gguf']),
	digests: new Map([['model.gguf', QWEN35_DIGEST]]),
})

/** Holds the SHA-256 digest of `tmp/ref/qwen35/projector.gguf` (207,346,304 bytes). */
export const QWEN35_PROJECTOR_DIGEST =
	'5ba2eb9bf28c5b5ff7a705f07bd9269f0f2dbd6cb2b4c46d5f98ed8d15d18883'

/** Pins `tmp/ref/qwen35/projector.gguf` for `service:models`. */
export const QWEN35_PROJECTOR_PIN: ModelPin = Object.freeze({
	name: 'qwen3.5:0.8b-q8_0-projector',
	revision: `sha256-${QWEN35_PROJECTOR_DIGEST.slice(0, 12)}`,
	root: QWEN35_ROOT,
	files: Object.freeze(['projector.gguf']),
	digests: new Map([['projector.gguf', QWEN35_PROJECTOR_DIGEST]]),
})

/** Holds the SHA-256 digest of `tmp/ref/qwen35/draft.gguf` (302,867,776 bytes). */
export const QWEN35_DRAFT_DIGEST =
	'b0108ebdcf5adea94899909c0cd6c12565f079f819991e68e464cb2e69a5d93d'

/** Pins `tmp/ref/qwen35/draft.gguf` for `service:models`. */
export const QWEN35_DRAFT_PIN: ModelPin = Object.freeze({
	name: 'qwen3.5:0.8b-q8_0-draft',
	revision: `sha256-${QWEN35_DRAFT_DIGEST.slice(0, 12)}`,
	root: QWEN35_ROOT,
	files: Object.freeze(['draft.gguf']),
	digests: new Map([['draft.gguf', QWEN35_DRAFT_DIGEST]]),
})

/** Pins `tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf` for `service:models`. */
export const SMOLLM2_Q8_PIN: ModelPin = Object.freeze({
	name: 'smollm2:135m-instruct-q8_0',
	revision: 'sha256-40f7094960b6',
	root: join(OLLAMA_ROOT, '135m-instruct-q8_0'),
	files: Object.freeze(['model.gguf']),
	digests: new Map([
		['model.gguf', '40f7094960b6ede829145d102ca79451b364b27d9d8694d4406e002024cff357'],
	]),
})

/** Pins `tmp/ref/ollama-smollm2/135m-instruct-q4_K_M/model.gguf` for `service:models`. */
export const SMOLLM2_Q4KM_PIN: ModelPin = Object.freeze({
	name: 'smollm2:135m-instruct-q4_K_M',
	revision: 'sha256-8030f0452853',
	root: join(OLLAMA_ROOT, '135m-instruct-q4_K_M'),
	files: Object.freeze(['model.gguf']),
	digests: new Map([
		['model.gguf', '8030f04528538d47bda434f6f0bdf3952c40a58123e4d5e755332f23731a8684'],
	]),
})

/** Holds the share of a recorded speed below which a service reading fails, per the plan's § Design. */
export const SPEED_FLOOR = 0.8

/** Holds the band a first-token floor's identical-sides ratios must sit inside, as ratios of one side's time to the other's. */
export const FIRST_BAND = Object.freeze({ low: 0.8, high: 1.25 })

/** Holds the step a first-token floor rounds down to, so the floor sits outside the band it is fixed from. */
export const FIRST_STEP = 0.05

/**
 * Fixes a first-token floor from the identical-sides ratios of one solo reading, per the outcomes
 * of `s2-harness`'s row FT: the floor is the share of a recorded first-token time a reading must
 * reach, set at the first step outside the ratios' spread, so every ratio the identical sides read sits inside
 * the bound it gives. Returns undefined when any ratio falls outside `FIRST_BAND`, where no floor
 * holds.
 *
 * @remarks
 * A ratio is one side's first-token time over the other side's, within one pair of runs. The floor
 * is `1 / max(high, 1 / low)` rounded down to `FIRST_STEP`. Thrown when the ratios are empty or
 * hold a value that is not a finite positive number.
 *
 * @param ratios - The identical-sides ratios, one per pair of runs
 * @returns The floor, or undefined
 *
 * @example
 * ```ts
 * computeFirstFloor([0.92, 1.04, 1.11]) // 0.9
 * ```
 */
export function computeFirstFloor(ratios: readonly number[]): number | undefined {
	if (ratios.length === 0 || !ratios.every((ratio) => Number.isFinite(ratio) && ratio > 0)) {
		throw new Error(
			`A first-token floor reads finite positive ratios; it was given ${JSON.stringify(ratios)}.`,
		)
	}
	const low = Math.min(...ratios)
	const high = Math.max(...ratios)
	if (low < FIRST_BAND.low || high > FIRST_BAND.high) return undefined
	const spread = Math.max(high, 1 / low)
	// Counts in thousandths of a step, so a spread exactly at the band's edge rounds to its step.
	const steps = Math.round(1 / FIRST_STEP)
	return Math.floor(Math.round((steps * 1000) / spread) / 1000) / steps
}

/**
 * Holds the share of a recorded first-token time a service reading must reach, which bounds the
 * speed shape's first-token median in place of `SPEED_FLOOR`. `s2-harness`'s row FT fixed it by
 * `computeFirstFloor` on 2026-11-30: SmolLM2-135M-Instruct in the strict mode on 15 Node workers
 * against itself read an identical-sides band of 0.870 to 1.086 at 5 paired runs, inside
 * `FIRST_BAND`, so the 5-run reading holds and the floor sits at the first step outside it.
 */
export const FIRST_FLOOR = 0.85

/**
 * Holds the speeds the speed shape read on SmolLM2-135M-Instruct over 15 Node workers on this host,
 * an Intel Core i7-10700 with 16 logical processors, in the strict and the fast mode: for each
 * measure, the slowest median of three solo runs on Node 22.23.5 on 2026-11-20, rounded to one
 * decimal, so the floor sits outside the spread those runs read.
 */
export const SPEED_READINGS: readonly RecordedSpeed[] = Object.freeze([
	{ strict: true, rate: 35.7, prefill: 3826.0, first: 133.1 },
	{ strict: false, rate: 32.6, prefill: 3794.2, first: 145.2 },
])

/**
 * Holds the speeds the speed shape read on SmolLM2-360M-Instruct over 15 Node workers on the host
 * `SPEED_READINGS` names, in the strict and the fast mode: for each measure, the slowest median of
 * three solo runs on Node 22.23.5 on 2026-11-21, rounded to one decimal.
 */
export const INSTRUCT_360M_SPEED_READINGS: readonly RecordedSpeed[] = Object.freeze([
	{ strict: true, rate: 17.3, prefill: 8465.2, first: 359.9 },
	{ strict: false, rate: 17.3, prefill: 6804.9, first: 280.3 },
])

/**
 * Lists the Instruct checkpoints the service readings run, SmolLM2-135M-Instruct then the larger
 * SmolLM2-360M-Instruct, each with its directory, its base digest, and its recorded speeds.
 */
export const INSTRUCT_MODELS: readonly InstructModel[] = Object.freeze([
	{
		name: 'SmolLM2-135M-Instruct',
		root: INSTRUCT_ROOT,
		digest: INSTRUCT_BASE_DIGEST,
		speeds: SPEED_READINGS,
	},
	{
		name: 'SmolLM2-360M-Instruct',
		root: INSTRUCT_360M_ROOT,
		digest: INSTRUCT_360M_BASE_DIGEST,
		speeds: INSTRUCT_360M_SPEED_READINGS,
	},
])

/**
 * Lists the executors the service readings run a real model on, each with the factory of one not yet
 * started: 15 Node workers, then the serial executor.
 */
export const SERVICE_EXECUTORS: ReadonlyArray<
	readonly [label: string, create: () => ExecutorInterface]
> = Object.freeze([
	['on 15 Node workers', () => createThreadExecutor(createNodeThreadHost({ size: 15 }))],
	['serially', () => createSerialExecutor()],
])

/** Holds the git-ignored probe directory whose P2 and rare-class outputs the readers in this module read. */
export const PROBE_ROOT = join(WORKSPACE_ROOT, 'tmp', 'probes')

/** Holds the P2 probe's head file. */
export const PROBE_HEADS_PATH = join(PROBE_ROOT, 'p2', 'out', 'heads.bin')

/** Holds the P2 probe's result, whose `fit` and `reference` members describe the head file. */
export const PROBE_RESULT_PATH = join(PROBE_ROOT, 'p2', 'out', 'portability.json')

/** Holds round one's layer-30 features of the 2,770 E1 rows, f32 little-endian, 576 per row. */
export const PROBE_FEATURES_PATH = join(PROBE_ROOT, 'rare', 'out', 'features.bin')

/** Holds the row ids of `PROBE_FEATURES_PATH`, in its row order. */
export const PROBE_INDEX_PATH = join(PROBE_ROOT, 'rare', 'out', 'features.json')

/** Holds the SHA-256 of the P2 head file, as its result's `fit.sha256` records it. */
export const PROBE_HEADS_DIGEST = 'adb7518251310a8aeea6891fb714ef9770f9f298c29845091d808b00ded0d81f'

/** Holds the agent checkout's E1 folder beside this workspace, whose labelled rows the probes read. */
export const E1_ROOT = join(WORKSPACE_ROOT, '..', 'agent', 'tmp', 'thresholds', 'e1')

/** Lists the E1 labelled files, in the order the probes read their rows. */
export const E1_FILES: readonly string[] = Object.freeze([
	'train-labeled.jsonl',
	'calibration-labeled.jsonl',
])

/** Holds the number of E1 labelled rows the probes sealed: 2,375 train and 395 calibration rows. */
export const E1_ROWS = 2770

/**
 * Computes a file's SHA-256 as lowercase hexadecimal.
 *
 * @param path - The file's path
 * @returns The digest
 */
export async function digestFile(path: string): Promise<string> {
	return createHash('sha256')
		.update(await readFile(path))
		.digest('hex')
}

/**
 * Lists the files a pinned checkpoint directory lacks.
 *
 * @param pin - The pinned checkpoint. Default: `MODEL_PIN`
 * @returns The missing file names, in the pin's file order
 */
export function findMissingModelFiles(pin: ModelPin = MODEL_PIN): readonly string[] {
	return pin.files.filter((name) => !existsSync(join(pin.root, name)))
}

/**
 * Throws a loud error unless a pinned checkpoint's directory holds every file, each pinned file with
 * its pinned digest.
 *
 * @param pin - The pinned checkpoint. Default: `MODEL_PIN`
 */
export async function requireModel(pin: ModelPin = MODEL_PIN): Promise<void> {
	const missing = findMissingModelFiles(pin)
	if (missing.length > 0) {
		throw new Error(
			`The service project needs ${pin.name} at Hugging Face commit ${pin.revision} in ${pin.root}; it lacks ${missing.join(', ')}. Download ${pin.name} at that commit into that directory.`,
		)
	}
	const readings = await Promise.all(
		[...pin.digests].map(
			async ([name, pinned]) => [name, pinned, await digestFile(join(pin.root, name))] as const,
		),
	)
	const changed = readings.filter(([, pinned, digest]) => digest !== pinned)
	if (changed.length > 0) {
		throw new Error(
			changed
				.map(
					([name, pinned, digest]) =>
						`The ${name} in ${pin.root} has SHA-256 ${digest}; the service project pins ${pinned}, commit ${pin.revision}.`,
				)
				.join(' '),
		)
	}
}

/**
 * Reads a checkpoint's weights, tokenizer, configuration, and tokenizer settings, the weights as a
 * plain byte array; it reads no model card.
 *
 * @param root - The checkpoint directory
 * @returns The files
 */
export async function readCheckpointFiles(root: string): Promise<CheckpointFiles> {
	const weights = await readFile(join(root, 'model.safetensors'))
	return {
		weights: new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength),
		tokenizer: await readFile(join(root, 'tokenizer.json'), 'utf8'),
		config: await readFile(join(root, 'config.json'), 'utf8'),
		settings: await readFile(join(root, 'tokenizer_config.json'), 'utf8'),
	}
}

/**
 * Reads the pinned model's files and its model card, the weights as a plain byte array.
 *
 * @param root - The model directory. Default: `MODEL_ROOT`
 * @returns The files
 */
export async function readModelFiles(root: string = MODEL_ROOT): Promise<ModelFiles> {
	return {
		...(await readCheckpointFiles(root)),
		readme: await readFile(join(root, 'README.md'), 'utf8'),
	}
}

/**
 * Decodes one line of an E1 labelled file, building its state as the probes built it:
 * `assistant: <message>` for the `agent` speaker and `user: <message>` for every other.
 *
 * @param line - The JSON line
 * @returns The row
 */
export function decodeLabelledRow(line: string): LabelledRow {
	const row = parseJSON(line)
	if (!isRecord(row)) throw new Error(`An E1 line is not a JSON record: ${line.slice(0, 80)}`)
	const { id, speaker, message, label } = row
	if (!isString(id) || !isString(speaker) || !isString(message) || !isString(label)) {
		throw new Error(
			`An E1 line lacks a string id, speaker, message, or label: ${line.slice(0, 80)}`,
		)
	}
	return { id, state: `${speaker === 'agent' ? 'assistant' : 'user'}: ${message}`, label }
}

/**
 * Reads every E1 labelled row, the train rows then the calibration rows, in file order.
 *
 * @param root - The E1 folder. Default: `E1_ROOT`
 * @returns The rows
 */
export async function readLabelledRows(root: string = E1_ROOT): Promise<readonly LabelledRow[]> {
	const texts = await Promise.all(E1_FILES.map(async (name) => readFile(join(root, name), 'utf8')))
	return texts.flatMap((text) =>
		text
			.split(/\r\n|\n/)
			.filter((line) => line.trim().length > 0)
			.map((line) => decodeLabelledRow(line)),
	)
}

/**
 * Reads round one's layer-30 features of the E1 rows, by row id.
 *
 * @returns Each row's 576-value feature
 */
export async function readProbeFeatures(): Promise<ReadonlyMap<string, Float32Array<ArrayBuffer>>> {
	const index = parseJSON(await readFile(PROBE_INDEX_PATH, 'utf8'))
	const ids: unknown = isRecord(index) ? index['ids'] : undefined
	const dimension: unknown = isRecord(index) ? index['dimension'] : undefined
	if (!isArray(ids) || !ids.every(isString) || !isNumber(dimension)) {
		throw new Error(`${PROBE_INDEX_PATH} holds no ids and dimension.`)
	}
	const bytes = await readFile(PROBE_FEATURES_PATH)
	if (bytes.length !== ids.length * dimension * 4) {
		throw new Error(`${PROBE_FEATURES_PATH} holds ${bytes.length} bytes, not ${ids.length} rows.`)
	}
	return new Map(
		ids.map((id, row) => [
			id,
			Float32Array.from({ length: dimension }, (_, lane) =>
				bytes.readFloatLE(4 * (row * dimension + lane)),
			),
		]),
	)
}

/**
 * Reads the P2 probe's reference set and the fast arm's decision counts on it.
 *
 * @returns The reference
 */
export async function readProbeReference(): Promise<ProbeReference> {
	const result = parseJSON(await readFile(PROBE_RESULT_PATH, 'utf8'))
	const reference: unknown = isRecord(result) ? result['reference'] : undefined
	const fit: unknown = isRecord(result) ? result['fit'] : undefined
	const scored: unknown = isRecord(fit) ? fit['reference'] : undefined
	const fast: unknown = isRecord(scored) ? scored['fast'] : undefined
	const ids: unknown = isRecord(reference) ? reference['ids'] : undefined
	if (!isArray(ids) || !ids.every(isString) || !isRecord(fast)) {
		throw new Error(`${PROBE_RESULT_PATH} holds no reference ids and fast scores.`)
	}
	const { multinomial, binary, caught, raised } = fast
	if (!isNumber(multinomial) || !isNumber(binary) || !isNumber(caught) || !isNumber(raised)) {
		throw new Error(`${PROBE_RESULT_PATH} holds no fast decision counts.`)
	}
	return { ids, multinomial, binary, caught, raised }
}

/**
 * Answers one `node:http` request through a fetch handler: the request's method, path, headers, and,
 * for a method other than `GET` and `HEAD`, its whole body go in, and the response's status,
 * headers, and whole body come out.
 *
 * @remarks
 * Holds the whole body in memory, so a case asks for small ranges of a large file.
 *
 * @param handler - The handler under test
 * @param incoming - The host's request
 * @param outgoing - The host's response
 */
export async function answerRequest(
	handler: (request: Request) => Promise<Response>,
	incoming: IncomingMessage,
	outgoing: ServerResponse,
): Promise<void> {
	const headers = Object.entries(incoming.headers).flatMap(([name, value]) =>
		isString(value) ? [[name, value] satisfies [string, string]] : [],
	)
	const method = incoming.method ?? 'GET'
	const chunks: Uint8Array[] = []
	if (method !== 'GET' && method !== 'HEAD') {
		for await (const chunk of incoming) {
			chunks.push(chunk instanceof Uint8Array ? chunk : new TextEncoder().encode(String(chunk)))
		}
	}
	const request = new Request(new URL(incoming.url ?? '/', 'http://127.0.0.1'), {
		method,
		headers,
		...(method === 'GET' || method === 'HEAD' ? {} : { body: Buffer.concat(chunks) }),
	})
	const response = await handler(request)
	const body = new Uint8Array(await response.arrayBuffer())
	outgoing.writeHead(response.status, Object.fromEntries(response.headers))
	outgoing.end(body)
}

/**
 * Serves a fetch handler on an ephemeral loopback port; a failing answer drops the connection.
 *
 * @param handler - The handler under test
 * @returns The listening server's origin and teardown
 */
export function serveLoopback(
	handler: (request: Request) => Promise<Response>,
): Promise<LoopbackInterface> {
	return createLoopback(
		createServer((incoming, outgoing) => {
			answerRequest(handler, incoming, outgoing).catch(() => outgoing.destroy())
		}),
	)
}

/**
 * Holds the address of `tests/fixtures/forward.ts`, the forward worker's module for the source
 * tests, which loads the server face from its TypeScript source.
 */
export const FORWARD_ENTRY: string = pathToFileURL(
	join(WORKSPACE_ROOT, 'tests', 'fixtures', 'forward.ts'),
).href

/** Holds the file URL of the backward worker fixture module for source tests. */
export const BACKWARD_ENTRY: string = pathToFileURL(
	join(WORKSPACE_ROOT, 'tests', 'fixtures', 'backward.ts'),
).href

/** Holds the address of a backward worker module that reports ready, then exits with code 3 at its first request. */
export const BACKWARD_EXITING_ENTRY: string = buildModuleAddress(
	"export function createBackwardWorker(port) { port.on('message', (message) => { if ('context' in message) port.postMessage({ ready: true }); else process.exit(3) }) }",
)

/** Holds the address of a backward worker module that answers requests with an unrecognized outcome. */
export const BACKWARD_LOOSE_ENTRY: string = buildModuleAddress(
	"export function createBackwardWorker(port) { port.on('message', (message) => port.postMessage('context' in message ? { ready: true } : { id: message.id, outcome: 'answer' })) }",
)

/**
 * Loads a shared-memory base and creates a `ThreadBackward` backed by `BACKWARD_ENTRY` alongside a
 * serial `KernelBackward` over the identical base bytes for bit-exact parity tests.
 *
 * @param base - Base GGUF bytes
 * @param limit - Context token limit
 * @param overrides - Optional overrides for `createThreadBackward`
 * @returns Both backward engines and their cleanup callback
 */
export async function loadThreadBackwardPair(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	overrides: Partial<Omit<ThreadBackwardInput, 'context' | 'weights'>> = {},
): Promise<{
	readonly thread: BackwardInterface
	readonly kernel: BackwardInterface
	readonly destroy: () => Promise<void>
}> {
	const sharedExecutor = createThreadExecutor(createNodeThreadHost({ size: 1 }))
	const serialOptions = await createBackwardOptions(base, limit)
	const sharedOptions = await createBackwardOptions(base, limit, sharedExecutor)
	const thread = await createThreadBackward({
		context: sharedOptions.context,
		weights: sharedOptions.weights,
		base: sharedOptions.digest,
		address: BACKWARD_ENTRY,
		host: { size: 1 },
		...overrides,
	})
	const kernel = createKernelBackward({
		context: serialOptions.context,
		weights: serialOptions.weights,
		executor: serialOptions.executor,
		base: serialOptions.digest,
	})
	return {
		thread,
		kernel,
		destroy: async () => {
			await thread.destroy()
			await kernel.destroy()
			await sharedOptions.executor.destroy()
			await serialOptions.executor.destroy()
		},
	}
}

/**
 * Builds the `data:` address of a JavaScript module from its source, for a forward worker to
 * import.
 *
 * @param source - The module's source
 * @returns The address, the source percent-encoded
 */
export function buildModuleAddress(source: string): string {
	return `data:text/javascript,${encodeURIComponent(source)}`
}

/** Holds the address of a forward worker module that reports ready, then exits with code 3 at its first request. */
export const FORWARD_EXITING_ENTRY: string = buildModuleAddress(
	"export function createForwardWorker({ port }) { port.addEventListener('message', (event) => { const message = event.data; if ('context' in message) port.postMessage({ ready: true }); else process.exit(3) }); port.start() }",
)

/**
 * Holds the address of a forward worker module that never answers its setup: its listener keeps the
 * worker's port open, so the worker neither answers nor exits.
 */
export const FORWARD_SILENT_ENTRY: string = buildModuleAddress(
	"export function createForwardWorker({ port }) { port.addEventListener('message', () => undefined); port.start() }",
)

/** Holds the address of a module that exports no `createForwardWorker`. */
export const FORWARD_EMPTY_ENTRY: string = buildModuleAddress('export const forward = 1')

/**
 * Holds the address of a forward worker module that reports ready, then answers each request with
 * a reply outside the protocol.
 */
export const FORWARD_LOOSE_ENTRY: string = buildModuleAddress(
	"export function createForwardWorker({ port }) { port.addEventListener('message', (event) => { const message = event.data; port.postMessage('context' in message ? { ready: true } : { id: message.id, outcome: 'answer' }) }); port.start() }",
)

/** Holds one base a thread forward's proofs run on: its name, its bytes, its limit, and its block count. */
export type ForwardBase = readonly [
	name: string,
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	layers: number,
]

/**
 * Builds the bases a thread forward's proofs run on, each as a `ForwardBase`: the tiny Llama base of
 * 3 attention blocks, and the tiny Qwen3.5 base of 3 delta blocks and 1 attention block.
 *
 * @returns The bases, the Llama base first
 */
export function buildForwardBases(): readonly ForwardBase[] {
	return [
		['the tiny Llama base', buildTinyBase(), 16, TINY_ARCHITECTURE.layers],
		[
			'the tiny Qwen3.5 base',
			buildTinyHybridBase(),
			TINY_HYBRID_LIMIT,
			TINY_HYBRID_ARCHITECTURE.layers,
		],
	]
}

/** Returns without throwing: the stop check of a forward command that nothing stops. */
export function passCheck(): void {
	return undefined
}

/** Configures a backbone whose forward a test reads: the limit, the executor, and the forward function. */
export interface RecordedBackboneInput {
	/** Holds the backbone's state limit. */
	readonly limit: number
	/** Holds the executor, which has not started. */
	readonly executor: ExecutorInterface
	/** Holds the function that creates the backbone's forward. */
	readonly forward: ForwardFunction
	/** Holds an optional initial LoRA adapter bound at load time. */
	readonly adapter?: AdapterInterface
}

/** Holds a strict backbone, the forward it runs on, and the options its forward was created over. */
export interface RecordedBackbone {
	/** Holds the backbone, which owns the forward. */
	readonly backbone: BackboneInterface
	/** Holds the forward the backbone's forward function created. */
	readonly forward: ForwardInterface
	/** Holds the context and weights the forward runs over. */
	readonly options: ForwardOptions
}

/**
 * Loads a strict backbone over a base's bytes and hands back the forward its forward function
 * created, with the options it was created over.
 *
 * @param base - The base file's bytes
 * @param input - The limit, the executor, the forward function, and optional initial adapter
 * @returns The backbone, its forward, and the forward's options
 */
export async function loadRecordedBackbone(
	base: Uint8Array<ArrayBuffer>,
	input: RecordedBackboneInput,
): Promise<RecordedBackbone> {
	const created = Promise.withResolvers<readonly [ForwardInterface, ForwardOptions]>()
	const backbone = await createBackbone(new MemorySource(base), {
		executor: input.executor,
		strict: true,
		limit: input.limit,
		...(input.adapter === undefined ? {} : { adapter: input.adapter }),
		forward: async (options, signal) => {
			const forward = await input.forward(options, signal)
			created.resolve([forward, options])
			return forward
		},
	})
	const [forward, options] = await created.promise
	return { backbone, forward, options }
}

/**
 * Binds a thread forward's creation to `createBackbone`'s forward option, over the fixture entry
 * and one kernel worker unless the input names others.
 *
 * @param input - The forward worker's module address, its kernel host's options, and its bound
 * @returns The forward function
 */
export function bindThreadForward(
	input?: Pick<ThreadForwardInput, 'address' | 'host' | 'timeout'>,
): ForwardFunction {
	const settled = { address: FORWARD_ENTRY, host: { size: 1 }, ...input }
	return (options, signal) => createThreadForward({ ...options, ...settled }, signal)
}

/**
 * Loads a strict backbone over a base's bytes on a thread forward: a thread executor of one idle
 * kernel worker, whose memory the forward worker shares, and the forward the input binds.
 *
 * @param base - The base file's bytes
 * @param limit - The backbone's state limit
 * @param input - The forward worker's module address, its kernel host's options, its bound, and
 * optional initial adapter
 * @returns The backbone, its thread forward, and the forward's options
 */
export function loadThreadBackbone(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	input?: Pick<ThreadForwardInput, 'address' | 'host' | 'timeout' | 'adapter'>,
): Promise<RecordedBackbone> {
	const { adapter, ...threadInput } = input ?? {}
	return loadRecordedBackbone(base, {
		limit,
		executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
		forward: bindThreadForward(threadInput),
		...(adapter === undefined ? {} : { adapter }),
	})
}

/**
 * Adapts a Node message port to the `ForwardPort` a port forward and a forward worker talk over: it
 * lists a transfer's `ArrayBuffer` members alone and delivers each incoming value as a
 * `MessageEvent`.
 *
 * @param port - The Node message port
 * @returns The adapted port
 */
export function adaptForwardPort(port: MessagePort): ForwardPort {
	return {
		postMessage: (message, transfer) => {
			port.postMessage(message, transfer?.filter(isArrayBuffer) ?? [])
		},
		addEventListener: (_type, listener) => {
			port.on('message', (data: unknown) => listener(new MessageEvent('message', { data })))
		},
		start: () => port.start(),
		close: () => port.close(),
	}
}

/** Holds a started `PortForward` and a recorder of every message posted to its real worker. */
export interface RecordedThreadForward {
	/** Holds the port forward over the started worker. */
	readonly forward: PortForward
	/** Records each message posted to the worker, in call order. */
	readonly posted: RecorderInterface<readonly [message: unknown]>
}

/**
 * Starts a real `PortForward` over a real forward worker while recording every message the forward
 * posts to the worker's port, so proofs can assert zero-byte rescale transfers directly.
 *
 * @param options - The forward's context, weights, and optional initial adapter
 * @returns The started port forward and its posted-message recorder
 */
export async function createRecordedThreadForward(
	options: ForwardOptions,
): Promise<RecordedThreadForward> {
	const stop = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)
	const channel = new MessageChannel()
	const worker = new Worker(FORWARD_BOOTSTRAP, {
		eval: true,
		workerData: { address: FORWARD_ENTRY, port: channel.port2 },
		transferList: [channel.port2],
	})
	const posted = createRecorder<readonly [message: unknown]>()
	const setup: ForwardSetup = {
		context: options.context,
		weights: options.weights,
		runtime: 'kernel',
		host: { size: 1 },
		stop,
		...(options.adapter === undefined ? {} : { adapter: adapterToOptions(options.adapter) }),
	}
	posted.handler(setup)
	channel.port1.postMessage(setup)
	const [reply]: readonly unknown[] = await once(channel.port1, 'message')
	if (!isRecord(reply) || reply['ready'] !== true) {
		channel.port1.close()
		await worker.terminate()
		throw new Error(`The recorded forward worker failed to start: ${JSON.stringify(reply)}`)
	}
	const failure = new AbortController()
	const closing = [false]
	worker.once('error', (error: Error) => {
		if (!closing[0]) failure.abort(error)
	})
	worker.once('exit', (code: number) => {
		if (!closing[0])
			failure.abort(new Error(`The recorded forward worker exited with code ${code}.`))
	})
	const port = adaptForwardPort(channel.port1)
	return {
		forward: new PortForward({
			port: {
				...port,
				postMessage: (message, transfer) => {
					posted.handler(message)
					port.postMessage(message, transfer)
				},
			},
			context: options.context,
			stop,
			signal: failure.signal,
			terminate: async () => {
				closing[0] = true
				channel.port1.close()
				await worker.terminate()
			},
			...(options.adapter === undefined ? {} : { adapter: options.adapter.digest }),
		}),
		posted,
	}
}

/** Holds a thread forward beside a serial CPU kernel forward over the same base bytes. */
export interface ForwardPair {
	/** Holds the thread forward under test, over the context `options` holds. */
	readonly thread: PortForward
	/** Holds the serial CPU kernel forward whose answers the thread forward must match bit for bit. */
	readonly kernel: KernelForward
	/** Holds the context and weights the thread forward runs over. */
	readonly options: ForwardOptions
	/** Destroys both forwards, the backbone that holds the thread forward's memory, and the kernel's executor. */
	readonly destroy: () => Promise<void>
}

/**
 * Starts a thread forward over a base beside a serial CPU kernel forward over the same bytes, so a
 * proof can send both the same command and compare their answers bit for bit.
 *
 * @remarks
 * The thread forward runs over the memory of a strict backbone that is never asked to forward: a
 * thread executor's shared memory where `shared` is true, and a serial executor's unshared memory
 * where it is false.
 *
 * @param base - The base file's bytes
 * @param limit - The state limit
 * @param shared - Whether the thread forward's context memory is shared. Default: `true`
 * @returns The pair and its teardown
 */
export async function loadForwardPair(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	shared = true,
): Promise<ForwardPair> {
	const executor = shared
		? createThreadExecutor(createNodeThreadHost({ size: 1 }))
		: createSerialExecutor()
	const source = await loadRecordedBackbone(base, {
		limit,
		executor,
		forward: async (settled) => createKernelForward({ ...settled, executor }),
	})
	const serial = createSerialExecutor()
	const created = Promise.withResolvers<KernelForward>()
	const reference = await loadRecordedBackbone(base, {
		limit,
		executor: serial,
		forward: async (settled) => {
			const forward = new KernelForward({ ...settled, executor: serial })
			created.resolve(forward)
			return forward
		},
	})
	const kernel = await created.promise
	const thread = await createThreadForward({
		...source.options,
		address: FORWARD_ENTRY,
		host: { size: 1 },
	})
	return {
		thread,
		kernel,
		options: source.options,
		destroy: async () => {
			await thread.destroy()
			await kernel.destroy()
			await reference.backbone.destroy()
			await source.backbone.destroy()
		},
	}
}

/** Holds one sequence's place in a batch: its KV page and, on a base with delta blocks, its delta state. */
export interface BatchSlot {
	/** Holds the page of 16 rows the sequence's attention cache rows sit in. */
	readonly page: BatchPage
	/** Holds the sequence's own delta state, absent on a base of attention blocks alone. */
	readonly delta?: DeltaState
}

/** Configures one batch span: the rows it runs, the rows its slot already holds, and its readout. */
export interface BatchSpanInput {
	/** Holds the token ids the span runs. */
	readonly entries: readonly number[]
	/** Holds the rows the slot's page already holds. */
	readonly past: number
	/** Holds the device top-k candidate count the span reads out, absent for full logits. */
	readonly selection?: number
}

/**
 * Builds a zeroed batch slot for a decoder shape: a fresh F32 page of 16 rows, and a fresh delta
 * state where the shape has delta blocks.
 *
 * @param architecture - The decoder's shape
 * @param id - The page's identifier
 * @returns The slot
 */
export function buildBatchSlot(architecture: Architecture, id: number): BatchSlot {
	const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
	const deltas = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
	const page: BatchPage = {
		id,
		format: 'F32',
		block: 16,
		buffer: new ArrayBuffer(computeCachePageBytes(architecture, 16, 'F32')),
		stride: computeCacheRowBytes(architecture.groups * architecture.head, 'F32'),
	}
	return deltas === 0
		? { page }
		: {
				page,
				delta: {
					past: 0,
					windows: Array.from({ length: deltas }, () => new Float32Array(windowSize)),
					matrices: Array.from({ length: deltas }, () => new Float32Array(matrixSize)),
				},
			}
}

/**
 * Builds a batch span that reads out its last row, over a slot's page and delta state.
 *
 * @param slot - The sequence's slot
 * @param input - The rows the span runs, the rows the slot already holds, and the readout's top-k
 * @returns The span
 */
export function buildBatchSpan(slot: BatchSlot, input: BatchSpanInput): BatchSpan {
	const { entries, past, selection } = input
	return {
		entries,
		past,
		positions: entries.map((_, index): RotaryPosition => [
			past + index,
			past + index,
			past + index,
		]),
		pages: [slot.page],
		readout: true,
		...(slot.delta === undefined ? {} : { delta: slot.delta }),
		...(selection === undefined ? {} : { selection }),
	}
}

/** Holds a forward worker served over a message channel on the calling thread, and the channel's other end. */
export interface ForwardChannel {
	/** Holds the end a test posts the setup and the requests to. */
	readonly port: MessagePort
	/** Records each message the worker posts, in order. */
	readonly replies: RecorderInterface<[message: unknown]>
	/** Holds the shared stop slot a setup carries to the worker. */
	readonly stop: Int32Array<SharedArrayBuffer>
	/** Closes both ends of the channel. */
	readonly close: () => void
}

/**
 * Opens a message channel on the calling thread and serves a forward worker on one end of it, over
 * the Node thread host, recording every message the worker posts on the other.
 *
 * @returns The test's end, the worker's replies, a fresh stop slot, and the channel's close
 */
export function openForwardChannel(): ForwardChannel {
	const channel = new MessageChannel()
	const replies = createRecorder<[message: unknown]>()
	channel.port2.on('message', replies.handler)
	createForwardWorker({ port: adaptForwardPort(channel.port1), host: createNodeThreadHost })
	return {
		port: channel.port2,
		replies,
		stop: new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT)),
		close: () => {
			channel.port1.close()
			channel.port2.close()
		},
	}
}

/**
 * Blocks the calling thread synchronously for at most `budget` milliseconds, reading after each
 * short wait whether any of `length` elements of a view from `offset` holds a value other than 0.
 *
 * @remarks
 * The claim it reads is about a calling thread that never returns to its event loop, so it waits in
 * `Atomics.wait` on a private slot rather than through `waitForCondition`, which yields to the event
 * loop between readings. Each wait asks for 1 millisecond and the host's timer may hold it longer,
 * about 15.6 milliseconds on Windows, so the block ends at the budget read by `performance.now()`,
 * never at a count of waits.
 *
 * @param view - The view over the shared memory
 * @param offset - The first element to read
 * @param length - The number of elements to read
 * @param budget - The longest block, in milliseconds
 * @returns True if an element changed from 0 within the budget; false otherwise
 */
export function readWrittenWhileBlocked(
	view: Float32Array,
	offset: number,
	length: number,
	budget: number,
): boolean {
	const pause = new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT))
	const begun = performance.now()
	Array.from({ length: budget }, (_, step) => step).some(() => {
		Atomics.wait(pause, 0, 0, 1)
		return (
			performance.now() - begun >= budget ||
			view.subarray(offset, offset + length).some((element) => element !== 0)
		)
	})
	return view.subarray(offset, offset + length).some((element) => element !== 0)
}

/**
 * Holds the installed-package drivers of a thread forward, each a file name and its source: an ESM
 * entry that imports `@orkestrel/infer` and `@orkestrel/infer/server`, and a CommonJS entry that
 * requires them.
 *
 * @remarks
 * Each loads a strict backbone of limit 16 from the base file its first argument names, on a thread
 * executor of one kernel worker and a thread forward at its default address, predicts the state its
 * second argument holds as JSON, destroys the backbone, and writes the logits' bits as a JSON list
 * of 32-bit unsigned integers.
 */
export const FORWARD_DRIVERS: ReadonlyArray<readonly [name: string, source: string]> =
	Object.freeze([
		[
			'forward.mjs',
			`import { readFileSync } from 'node:fs'
import { createBackbone, createThreadExecutor, MemorySource } from '@orkestrel/infer'
import { createNodeThreadHost, createThreadForward } from '@orkestrel/infer/server'
const backbone = await createBackbone(new MemorySource(new Uint8Array(readFileSync(process.argv[2]))), {
	executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
	strict: true,
	limit: 16,
	forward: (options, signal) => createThreadForward({ ...options, host: { size: 1 } }, signal),
})
const logits = await backbone.predict(JSON.parse(process.argv[3]))
await backbone.destroy()
process.stdout.write(JSON.stringify(Array.from(new Uint32Array(logits.buffer))))
`,
		],
		[
			'forward.cjs',
			`const { readFileSync } = require('node:fs')
const { createBackbone, createThreadExecutor, MemorySource } = require('@orkestrel/infer')
const { createNodeThreadHost, createThreadForward } = require('@orkestrel/infer/server')
createBackbone(new MemorySource(new Uint8Array(readFileSync(process.argv[2]))), {
	executor: createThreadExecutor(createNodeThreadHost({ size: 1 })),
	strict: true,
	limit: 16,
	forward: (options, signal) => createThreadForward({ ...options, host: { size: 1 } }, signal),
}).then(async (backbone) => {
	const logits = await backbone.predict(JSON.parse(process.argv[3]))
	await backbone.destroy()
	process.stdout.write(JSON.stringify(Array.from(new Uint32Array(logits.buffer))))
})
`,
		],
	])

/** Holds what one installed-package driver run returned: its exit code, the logits' bits, and its standard error when it failed. */
export interface InstalledForward {
	/** Holds the driver's exit code. */
	readonly exit: number | null
	/** Holds the logits' bits, or undefined when the output held no list of numbers. */
	readonly bits: readonly number[] | undefined
	/** Holds the driver's standard error when it exited with another code than 0, and '' otherwise. */
	readonly error: string
}

/**
 * Runs one installed-package driver of a thread forward in a consumer directory, over a base file
 * it writes there, and reads the logits' bits it prints.
 *
 * @param consumer - The consumer directory the package is installed in
 * @param driver - The driver's file name and source, a `FORWARD_DRIVERS` row
 * @param base - The base file's bytes
 * @param state - The token ids the driver predicts
 * @returns The driver's exit code, the bits, and its standard error when it failed
 */
export function readInstalledForward(
	consumer: string,
	driver: readonly [name: string, source: string],
	base: Uint8Array,
	state: readonly number[],
): InstalledForward {
	const [name, source] = driver
	const path = join(consumer, 'forward.gguf')
	writeFileSync(path, base)
	writeFileSync(join(consumer, name), source)
	const result = executeNodeScript(name, {
		directory: consumer,
		arguments: [path, JSON.stringify(state)],
	})
	const parsed = parseJSON(result.stdout)
	return {
		exit: result.status ?? null,
		bits: isArray(parsed) && parsed.every(isNumber) ? parsed : undefined,
		error: result.status === 0 ? '' : result.stderr,
	}
}

/** Lists the declared backbone lifecycle states verified against `tests/fixtures/matrices/backbone.md`. */
export const BACKBONE_MATRIX_STATES: readonly MatrixValue[] = Object.freeze([
	'cold',
	'warm',
	'parked',
	'adapted',
	'destroyed',
])

/** Lists the declared backbone and pool events verified against `tests/fixtures/matrices/backbone.md`. */
export const BACKBONE_MATRIX_EVENTS: readonly MatrixValue[] = Object.freeze([
	'predict',
	'park',
	'rebind',
	'adapt',
	'rescale',
	'detach',
	'misbind',
	'misscale',
	'pool',
	'mismatch',
	'destroy',
])

/** Lists the prose grounding rules checked by `scanMatrixSpoken` over `backbone.md`. */
export const BACKBONE_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bpool(?:ing|ed)?\b/i, ['event']],
	[/\bdestroyed\b/i, ['from', 'event']],
	[/\bscale\b/i, ['event']],
	[/\bbinding\b/i, ['event']],
])

/**
 * Reads `tests/fixtures/matrices/backbone.md` through `@orkestrel/test/server`'s `readMatrix`.
 *
 * @returns The parsed `backbone` decision matrix
 */
export function readBackboneMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'backbone')
}

/** Configures planted negative-control overrides for `collectBackboneMatrixCases`. */
export interface BackboneMatrixOptions {
	/** If `true`, simulates a defect that skips clearing cached rows on adapter change. */
	readonly skipCacheClear?: boolean
	/** If `true`, simulates a defect that skips shape binding checks on `adapt`. */
	readonly skipShapeCheck?: boolean
}

/**
 * Runs every `(from, event)` pair of `tests/fixtures/matrices/backbone.md` against live `Backbone`,
 * `BackbonePool`, and `Adapter` instances and returns the observed `MatrixCase` records.
 *
 * @param options - Optional planted-fault overrides for negative-control proofs
 * @returns One live `MatrixCase` per `(state, event)` pair
 */
export async function collectBackboneMatrixCases(
	options?: BackboneMatrixOptions,
): Promise<readonly MatrixCase[]> {
	const base = buildTinyBase()
	const probe = await createBackbone(new MemorySource(base), {
		executor: createSerialExecutor(),
		strict: true,
		limit: 12,
	})
	const digest = probe.digest
	const architecture = probe.architecture
	await probe.destroy()
	const adapterA = await createAdapter(
		new MemorySource(
			buildTinyAdapterGGUF(
				architecture,
				[
					[0, 'attn_q'],
					[1, 'ffn_gate'],
				],
				{
					base: digest,
					seed: 19,
				},
			),
		),
	)
	const adapterB = await createAdapter(
		new MemorySource(
			buildTinyAdapterGGUF(
				architecture,
				[
					[0, 'attn_k'],
					[2, 'ffn_down'],
				],
				{
					base: digest,
					seed: 37,
				},
			),
		),
	)
	const validPair = buildAdapterPair(architecture, 0, 'attn_q', 2, 4, 53)
	const wrongColumns = validPair.columns + 2
	const badShapeAdapter = new Adapter({
		digest: 'b'.repeat(64),
		family: architecture.family,
		alpha: 4,
		base: digest,
		pairs: [
			{
				...validPair,
				columns: wrongColumns,
				down: new Float32Array(validPair.rank * wrongColumns),
			},
		],
	})
	const cases = await Promise.all(
		BACKBONE_MATRIX_STATES.flatMap((state) =>
			BACKBONE_MATRIX_EVENTS.map((event) =>
				runBackboneMatrixCell(
					String(state),
					String(event),
					base,
					adapterA,
					adapterB,
					badShapeAdapter,
					options,
				),
			),
		),
	)
	return Object.freeze(cases)
}

/**
 * Executes one live `(state, event)` transition against a freshly prepared `Backbone` (and
 * `BackbonePool` for pool events) and returns its observed `MatrixCase`.
 *
 * @param state - Starting lifecycle state label
 * @param event - Event applied to the instance
 * @param base - Base GGUF bytes
 * @param adapterA - Primary test LoRA adapter
 * @param adapterB - Alternate test LoRA adapter
 * @param badShapeAdapter - Incompatible adapter triggering refusal
 * @param options - Optional planted-fault overrides
 * @returns Observed matrix case
 */
export async function runBackboneMatrixCell(
	state: string,
	event: string,
	base: Uint8Array<ArrayBuffer>,
	adapterA: AdapterInterface,
	adapterB: AdapterInterface,
	badShapeAdapter: AdapterInterface,
	options?: BackboneMatrixOptions,
): Promise<MatrixCase> {
	const backboneOptions = await createBackboneOptions(base, 12)
	const recording = createRecordingForward(
		new KernelForward(pickKernelForwardOptions(backboneOptions)),
	)
	const backbone = new Backbone({
		...backboneOptions,
		forward: recording.forward,
		slots: 2,
	})
	try {
		if (state === 'warm') {
			await backbone.predict([1, 2])
		} else if (state === 'parked') {
			await collectGeneration(backbone.generate([1, 2], { limit: 1, slot: 'a' }))
			await collectGeneration(backbone.generate([3, 4], { limit: 1, slot: 'b' }))
		} else if (state === 'adapted') {
			await backbone.adapt(adapterA)
			await backbone.predict([1, 2])
		} else if (state === 'destroyed') {
			await backbone.destroy()
		}
		const before = recording.commands.calls.length
		if (event === 'predict') {
			try {
				if (state === 'parked') {
					await collectGeneration(backbone.generate([3, 4], { limit: 1, slot: 'b' }))
				} else if (state === 'cold') {
					await backbone.predict([1, 2])
				} else {
					await backbone.predict([1, 2, 3])
				}
				const predictCall = recording.commands.calls
					.slice(before)
					.find(([operation]) => operation === 'predict')
				const past = predictCall?.[1] ?? 0
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state === 'cold' ? 'warm' : state,
						cache:
							state === 'cold'
								? past === 0
									? 'populated'
									: 'preserved'
								: past > 0
									? 'preserved'
									: 'cleared',
						result: 'ok',
					},
				}
			} catch (error) {
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state,
						cache: 'unchanged',
						result: isInferError(error) ? error.code.toLowerCase() : 'error',
					},
				}
			}
		}
		if (event === 'park') {
			try {
				if (state === 'parked') {
					await collectGeneration(backbone.generate([1, 2], { limit: 1, slot: 'a' }))
				} else {
					await collectGeneration(backbone.generate([1, 2], { limit: 1, slot: 'a' }))
					await collectGeneration(backbone.generate([3, 4], { limit: 1, slot: 'b' }))
				}
				const saved = recording.commands.calls
					.slice(before)
					.some(([operation]) => operation === 'save')
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state === 'adapted' ? 'adapted' : 'parked',
						cache: saved ? 'parked' : 'unchanged',
						result: 'ok',
					},
				}
			} catch (error) {
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state,
						cache: 'unchanged',
						result: isInferError(error) ? error.code.toLowerCase() : 'error',
					},
				}
			}
		}
		if (event === 'rebind' || event === 'adapt' || event === 'rescale' || event === 'detach') {
			try {
				if (event === 'rebind') {
					await backbone.adapt(state === 'adapted' ? adapterA : undefined)
				} else if (event === 'adapt') {
					await backbone.adapt(state === 'adapted' ? adapterB : adapterA)
				} else if (event === 'rescale') {
					await backbone.adapt(adapterA, { scale: 0.5 })
				} else {
					await backbone.adapt(undefined)
				}
				const afterAdapt = recording.commands.calls.length
				const observedCache = await observeAdaptCache(
					backbone,
					recording.commands,
					state,
					event,
					afterAdapt,
				)
				const cache =
					options?.skipCacheClear === true &&
					(event === 'adapt' || event === 'rescale') &&
					state !== 'cold'
						? 'preserved'
						: observedCache
				const to =
					event === 'adapt' || event === 'rescale'
						? 'adapted'
						: event === 'detach' && state === 'adapted'
							? 'cold'
							: state
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: { to, cache, result: 'ok' },
				}
			} catch (error) {
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state,
						cache: 'unchanged',
						result: isInferError(error) ? error.code.toLowerCase() : 'error',
					},
				}
			}
		}
		if (event === 'misbind' || event === 'misscale') {
			try {
				if (event === 'misbind') {
					if (options?.skipShapeCheck === true && state !== 'destroyed') {
						return {
							label: `${state}:${event}`,
							subject: { from: state, event },
							observed: { to: state, cache: 'unchanged', result: 'ok' },
						}
					}
					await backbone.adapt(badShapeAdapter)
				} else {
					await backbone.adapt(adapterA, { scale: Number.NaN })
				}
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: { to: state, cache: 'unchanged', result: 'ok' },
				}
			} catch (error) {
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state,
						cache: 'unchanged',
						result: isInferError(error) ? error.code.toLowerCase() : 'error',
					},
				}
			}
		}
		if (event === 'pool' || event === 'mismatch') {
			const secondAdapter =
				event === 'pool' ? backbone.adapter : state === 'adapted' ? adapterB : adapterA
			const pooled = new BackbonePool(backbone, {
				size: 2,
				create: () =>
					createBackbone(new MemorySource(base), {
						executor: createSerialExecutor(),
						strict: true,
						limit: 12,
						...(secondAdapter === undefined ? {} : { adapter: secondAdapter }),
					}),
			})
			try {
				if (state === 'destroyed') await pooled.destroy()
				await Promise.all([pooled.predict([1, 2]), pooled.predict([1, 2])])
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: { to: state, cache: 'unchanged', result: 'ok' },
				}
			} catch (error) {
				return {
					label: `${state}:${event}`,
					subject: { from: state, event },
					observed: {
						to: state,
						cache: 'unchanged',
						result: isInferError(error) ? error.code.toLowerCase() : 'error',
					},
				}
			} finally {
				await pooled.destroy()
			}
		}
		await backbone.destroy()
		return {
			label: `${state}:${event}`,
			subject: { from: state, event },
			observed: {
				to: 'destroyed',
				cache: state === 'destroyed' ? 'unchanged' : 'cleared',
				result: 'ok',
			},
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Observes whether a `Backbone` KV prefix cache stayed preserved or cleared after `adapt` or `rescale`.
 *
 * @param backbone - Instance under observation
 * @param commands - Recorded forward command log
 * @param state - Lifecycle state before the event
 * @param event - Event applied to the instance
 * @param afterAdapt - Command log index after the adapt call
 * @returns Observed cache disposition string
 */
export async function observeAdaptCache(
	backbone: Backbone,
	commands: RecorderInterface<readonly [operation: string, past: number | undefined]>,
	state: string,
	event: string,
	afterAdapt: number,
): Promise<string> {
	if (state === 'cold') {
		return event === 'adapt' || event === 'rescale' ? 'cleared' : 'preserved'
	}
	if (state === 'parked') {
		await collectGeneration(backbone.generate([1, 2], { limit: 1, slot: 'a' }))
		const loaded = commands.calls.slice(afterAdapt).some(([operation]) => operation === 'load')
		return loaded ? 'preserved' : 'cleared'
	}
	await backbone.predict([1, 2, 3])
	const nextPredict = commands.calls
		.slice(afterAdapt)
		.find(([operation]) => operation === 'predict')
	return (nextPredict?.[1] ?? 0) > 0 ? 'preserved' : 'cleared'
}

/** Lists the declared provider modes verified against `tests/fixtures/matrices/provider.md`. */
export const PROVIDER_MATRIX_MODES: readonly MatrixValue[] = Object.freeze([
	'template',
	'format',
	'vision',
])

/** Lists the declared provider requests verified against `tests/fixtures/matrices/provider.md`. */
export const PROVIDER_MATRIX_REQUESTS: readonly MatrixValue[] = Object.freeze([
	'plain',
	'schema',
	'tools',
	'think',
	'spanned',
	'images',
	'stream',
	'truncate',
	'timeout',
	'aborted',
	'interrupted',
])

/** Lists the prose grounding rules checked by `scanMatrixSpoken` over `provider.md`. */
export const PROVIDER_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bschema\b/i, ['request']],
	[/\bimage\b/i, ['mode', 'request']],
	[/\babort(?:ed)?\b/i, ['request']],
	[/\btool\b/i, ['request']],
	[/\btruncat(?:e|ion)\b/i, ['request']],
	[/\btimeout\b/i, ['request']],
])

/**
 * Reads `tests/fixtures/matrices/provider.md` through `@orkestrel/test/server`'s `readMatrix`.
 *
 * @returns The parsed `provider` decision matrix
 */
export function readProviderMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'provider')
}

/** Configures planted negative-control overrides for `collectProviderMatrixCases`. */
export interface ProviderMatrixOptions {
	/** If `true`, simulates refusing `schema` requests instead of admitting them. */
	readonly refuseSchema?: boolean
	/** If `true`, simulates omitting the `messages[0].id` slot key on generation. */
	readonly dropSlot?: boolean
}

/** Holds the tool schemas shared across provider and parser matrix harness cases. */
export const MATRIX_TOOLS: NonNullable<ProviderRequest['tools']> = Object.freeze([
	{
		name: 'lookup',
		description: 'Looks up an item by integer id.',
		parameters: {
			type: 'object',
			properties: { id: { type: 'integer' } },
			required: ['id'],
		},
	},
])

/**
 * Runs every `(mode, request)` cell of `tests/fixtures/matrices/provider.md` against live
 * `InferProvider` instances and returns the observed `MatrixCase` records.
 *
 * @param options - Optional planted-fault overrides for negative-control proofs
 * @returns One live `MatrixCase` per `(mode, request)` pair
 */
export async function collectProviderMatrixCases(
	options?: ProviderMatrixOptions,
): Promise<readonly MatrixCase[]> {
	const imageBase64 = (
		await readFile(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'png', 'rgb8.png'))
	).toString('base64')
	const templateBase = buildTinyChatBase()
	const tokens = [...buildFixtureTokens(), '<|im_start|>', '<|im_end|>', '<think>', '</think>']
	// The format base alone holds one special id for each think tag.
	const formatBase = buildTinyHybridBase(13, tokens.length, [
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
		[
			'tokenizer.ggml.token_type',
			{ encoding: 'array', element: 'int32', value: [...buildFixtureTypes(), 3, 3, 3, 3] },
		],
		['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: 265 }],
	])
	const imageBase = buildImageChatBase()
	const imageProjector = buildTinyProjector(IMAGE_CHAT_PROJECTOR)
	const immediate = await Promise.all(
		PROVIDER_MATRIX_MODES.flatMap((mode) =>
			PROVIDER_MATRIX_REQUESTS.filter((request) => request !== 'timeout').map((request) =>
				runProviderMatrixCell(
					String(mode),
					String(request),
					templateBase,
					formatBase,
					imageBase,
					imageProjector,
					imageBase64,
					options,
				),
			),
		),
	)
	const timed: MatrixCase[] = []
	for (const mode of PROVIDER_MATRIX_MODES) {
		timed.push(
			await runProviderMatrixCell(
				String(mode),
				'timeout',
				templateBase,
				formatBase,
				imageBase,
				imageProjector,
				imageBase64,
				options,
			),
		)
	}
	return Object.freeze([...immediate, ...timed])
}

/**
 * Wraps a `BackboneInterface` to record every `generationOptions?.slot` passed to `generate()`.
 *
 * @param inner - Underlying backbone implementation
 * @param recordedSlots - Array receiving each observed slot argument
 * @returns Instrumented backbone wrapper
 */
export function createSlotRecordingBackbone(
	inner: BackboneInterface,
	recordedSlots: Array<string | undefined>,
): BackboneInterface {
	return {
		get architecture() {
			return inner.architecture
		},
		get digest() {
			return inner.digest
		},
		get tokenizer() {
			return inner.tokenizer
		},
		get strict() {
			return inner.strict
		},
		get limit() {
			return inner.limit
		},
		embed: (tokens, depth, signal) => inner.embed(tokens, depth, signal),
		predict: (sequence, signal) => inner.predict(sequence, signal),
		generate: (prompt, generationOptions, signal) => {
			recordedSlots.push(generationOptions?.slot)
			return inner.generate(prompt, generationOptions, signal)
		},
		destroy: () => inner.destroy(),
	}
}

/**
 * Runs one `(mode, request)` cell of `tests/fixtures/matrices/provider.md` against live `InferProvider`.
 *
 * @param mode - Provider mode label
 * @param request - Request scenario label
 * @param templateBase - Template-mode model bytes
 * @param formatBase - Format-mode model bytes
 * @param imageBase - Vision-mode model bytes
 * @param imageProjector - Vision projector bytes
 * @param imageBase64 - Encoded PNG fixture
 * @param options - Optional planted-fault overrides
 * @returns Observed matrix case
 */
export async function runProviderMatrixCell(
	mode: string,
	request: string,
	templateBase: Uint8Array<ArrayBuffer>,
	formatBase: Uint8Array<ArrayBuffer>,
	imageBase: Uint8Array<ArrayBuffer>,
	imageProjector: Uint8Array<ArrayBuffer>,
	imageBase64: string,
	options?: ProviderMatrixOptions,
): Promise<MatrixCase> {
	const setup =
		mode === 'vision'
			? {
					backbone: await createBackbone(new MemorySource(imageBase), {
						executor: createSerialExecutor(),
						strict: true,
						limit: QWEN35_ROUND_LIMIT,
					}),
					encoder: await createEncoder(new MemorySource(imageProjector), {
						executor: createSerialExecutor(),
						strict: true,
						limit: IMAGE_CHAT_ENCODER_LIMIT,
					}),
				}
			: {
					backbone: await createBackbone(
						new MemorySource(mode === 'template' ? templateBase : formatBase),
						{
							executor: createSerialExecutor(),
							strict: true,
							limit: mode === 'template' ? 128 : QWEN35_ROUND_LIMIT,
						},
					),
					encoder: undefined,
				}
	try {
		const recordedSlots: Array<string | undefined> = []
		const baseBackbone =
			request === 'timeout' ? createDelayedBackbone(setup.backbone, 300) : setup.backbone
		const backbone = createSlotRecordingBackbone(baseBackbone, recordedSlots)
		const provider = createInferProvider({
			backbone,
			...(mode === 'template' ? {} : { format: createQwen35Format() }),
			...(setup.encoder === undefined ? {} : { encoder: setup.encoder }),
			...(request === 'truncate' ? { truncate: true } : {}),
			...(request === 'timeout' ? { timeout: 120 } : {}),
			sampler: { temperature: 0 },
			limit: 8,
		})
		const messages: readonly Message[] =
			request === 'images'
				? [{ id: 'conv-1', role: 'user', content: 'Describe.', images: [imageBase64] }]
				: request === 'truncate'
					? [{ id: 'conv-1', role: 'user', content: 'Hi. '.repeat(setup.backbone.limit + 4) }]
					: [{ id: 'conv-1', role: 'user', content: 'Hi.' }]
		const tools = request === 'tools' ? MATRIX_TOOLS : undefined
		const streamOptions =
			request === 'schema'
				? { schema: { type: 'object' } }
				: request === 'think'
					? { think: true }
					: request === 'spanned'
						? { think: true, schema: { type: 'object' } }
						: undefined
		const controller = new AbortController()
		if (request === 'aborted') controller.abort()
		const deltas: ProviderDelta[] = []
		try {
			if (options?.refuseSchema === true && request === 'schema') {
				return {
					label: `${mode}:${request}`,
					subject: { mode, request },
					observed: { result: 'argument', slot: 'unkeyed', deltas: 'silent' },
				}
			}
			const stream = provider.stream(messages, controller.signal, tools, streamOptions)
			for (;;) {
				const step = await stream.next()
				if (step.done === true) break
				deltas.push(step.value)
				if (request === 'interrupted') controller.abort()
			}
			const recordedSlot = recordedSlots[0]
			const slot =
				options?.dropSlot === true ? 'unkeyed' : recordedSlot === 'conv-1' ? 'keyed' : 'unkeyed'
			return {
				label: `${mode}:${request}`,
				subject: { mode, request },
				observed: {
					result: 'ok',
					slot,
					deltas: deltas.length > 0 ? 'streamed' : 'silent',
				},
			}
		} catch (error) {
			const recordedSlot = recordedSlots[0]
			const slot = recordedSlot === 'conv-1' ? 'keyed' : 'unkeyed'
			const result = isProviderAbortError(error)
				? error.partial.usage === undefined && error.partial.content === ''
					? 'empty'
					: 'partial'
				: isInferError(error)
					? error.code.toLowerCase()
					: 'error'
			return {
				label: `${mode}:${request}`,
				subject: { mode, request },
				observed: {
					result,
					slot,
					deltas: deltas.length > 0 ? 'streamed' : 'silent',
				},
			}
		}
	} finally {
		await Promise.all([
			setup.backbone.destroy(),
			...(setup.encoder === undefined ? [] : [setup.encoder.destroy()]),
		])
	}
}

/** Lists the declared `Qwen35Parser` states verified against `tests/fixtures/matrices/qwen35Parser.md`. */
export const QWEN35_PARSER_MATRIX_STATES: readonly MatrixValue[] = Object.freeze([
	'thinking',
	'eating',
	'content',
	'collecting',
	'stopped',
])

/** Lists the declared `Qwen35Parser` events verified against `tests/fixtures/matrices/qwen35Parser.md`. */
export const QWEN35_PARSER_MATRIX_EVENTS: readonly MatrixValue[] = Object.freeze([
	'open',
	'plain',
	'whitespace',
	'close',
	'answer',
	'split',
	'begin',
	'end',
	'call',
	'malformed',
	'stop',
])

/** Lists the prose grounding rules checked by `scanMatrixSpoken` over `qwen35Parser.md`. */
export const QWEN35_PARSER_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bstopped\b/i, ['from', 'event']],
	[/\bmalformed\b/i, ['event']],
	[/\beating\b/i, ['from', 'event']],
	[/\bsplit\b/i, ['event']],
])

/**
 * Reads `tests/fixtures/matrices/qwen35Parser.md` through `@orkestrel/test/server`'s `readMatrix`.
 *
 * @returns The parsed `qwen35Parser` decision matrix
 */
export function readQwen35ParserMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'qwen35Parser')
}

/** Configures planted negative-control overrides for `collectQwen35ParserMatrixCases`. */
export interface Qwen35ParserMatrixOptions {
	/** If `true`, simulates admitting `read` after `stop()` instead of refusing with `ARGUMENT`. */
	readonly skipStopRefusal?: boolean
	/** If `true`, simulates ignoring malformed tool XML instead of refusing with `FORMAT`. */
	readonly skipBadXmlRefusal?: boolean
}

/**
 * Runs every `(from, event)` transition of `tests/fixtures/matrices/qwen35Parser.md` against live
 * `Qwen35Parser` instances and returns the observed `MatrixCase` records.
 *
 * @param options - Optional planted-fault overrides for negative-control proofs
 * @returns One live `MatrixCase` per `(state, event)` pair
 */
export function collectQwen35ParserMatrixCases(
	options?: Qwen35ParserMatrixOptions,
): readonly MatrixCase[] {
	return Object.freeze(
		QWEN35_PARSER_MATRIX_STATES.flatMap((state) =>
			QWEN35_PARSER_MATRIX_EVENTS.map((event) =>
				runQwen35ParserMatrixCell(String(state), String(event), options),
			),
		),
	)
}

/**
 * Probes the current internal parsing channel of a `Qwen35Parser` by feeding a whitespace + token sample.
 *
 * @param parser - Parser instance to probe
 * @returns Resulting parser state label
 */
export function probeQwen35ParserState(parser: Qwen35Parser): string {
	try {
		const first = parser.read(' ')
		const second = parser.read('probe')
		const all = [...first, ...second]
		if (all.some((delta) => delta.channel === 'thinking')) return 'thinking'
		const content = all
			.filter((delta) => delta.channel === 'content')
			.map((delta) => delta.text)
			.join('')
		if (content === 'probe') return 'eating'
		if (content.includes('probe')) return 'content'
		return 'collecting'
	} catch (error) {
		return isInferError(error)
			? error.code === 'ARGUMENT'
				? 'stopped'
				: error.code === 'FORMAT'
					? 'collecting'
					: 'error'
			: 'error'
	}
}

/**
 * Summarizes emitted channels across a slice of `ProviderDelta` chunks.
 *
 * @param deltas - Emitted delta objects
 * @returns `'both'`, `'thinking'`, `'content'`, or `'silent'`
 */
export function summarizeParserChannels(deltas: readonly ProviderDelta[]): string {
	const hasThinking = deltas.some((delta) => delta.channel === 'thinking')
	const hasContent = deltas.some((delta) => delta.channel === 'content')
	return hasThinking && hasContent
		? 'both'
		: hasThinking
			? 'thinking'
			: hasContent
				? 'content'
				: 'silent'
}

/**
 * Runs one `(state, event)` cell of `tests/fixtures/matrices/qwen35Parser.md` against `Qwen35Parser`.
 *
 * @param state - Starting parser state label
 * @param event - Event to drive
 * @param options - Optional planted-fault overrides
 * @returns Observed matrix case
 */
export function runQwen35ParserMatrixCell(
	state: string,
	event: string,
	options?: Qwen35ParserMatrixOptions,
): MatrixCase {
	const parser = new Qwen35Parser({
		think: state === 'thinking' || state === 'eating',
		tools: MATRIX_TOOLS,
	})
	if (state === 'eating') {
		parser.read('step</think>')
	} else if (state === 'collecting') {
		parser.read('<tool_call><function=lookup>')
	} else if (state === 'stopped') {
		parser.stop()
	}
	const callsBefore = parser.result.calls.length
	if (options?.skipStopRefusal === true && state === 'stopped') {
		return {
			label: `${state}:${event}`,
			subject: { from: state, event },
			observed: { to: 'stopped', channel: 'silent', calls: 'empty', result: 'ok' },
		}
	}
	if (options?.skipBadXmlRefusal === true && event === 'malformed' && state !== 'stopped') {
		return {
			label: `${state}:${event}`,
			subject: { from: state, event },
			observed: { to: 'content', channel: 'silent', calls: 'empty', result: 'ok' },
		}
	}
	try {
		const deltas: readonly ProviderDelta[] =
			event === 'open'
				? parser.read('<think>\nplan')
				: event === 'plain'
					? parser.read('hello')
					: event === 'whitespace'
						? parser.read('  \n')
						: event === 'close'
							? parser.read('</think>\n')
							: event === 'answer'
								? parser.read('</think>\nanswer')
								: event === 'split'
									? state === 'thinking'
										? [...parser.read('step</th'), ...parser.read('ink>\nanswer')]
										: state === 'collecting'
											? [
													...parser.read('<parameter=id>7</parameter></function></tool_'),
													...parser.read('call>'),
												]
											: [
													...parser.read('hi <tool_'),
													...parser.read(
														'call><function=lookup><parameter=id>7</parameter></function></tool_call>',
													),
												]
									: event === 'begin'
										? parser.read('<tool_call><function=lookup>')
										: event === 'end'
											? parser.read('<parameter=id>7</parameter></function></tool_call>')
											: event === 'call'
												? parser.read(
														'<tool_call><function=lookup><parameter=id>7</parameter></function></tool_call>',
													)
												: event === 'malformed'
													? parser.read(
															state === 'collecting'
																? '</tool_call>'
																: '<tool_call><function=lookup></tool_call>',
														)
													: parser.stop()
		const callsAfter = parser.result.calls.length
		const to = probeQwen35ParserState(parser)
		return {
			label: `${state}:${event}`,
			subject: { from: state, event },
			observed: {
				to,
				channel: summarizeParserChannels(deltas),
				calls: callsAfter > callsBefore ? 'parsed' : 'empty',
				result: 'ok',
			},
		}
	} catch (error) {
		const to = probeQwen35ParserState(parser)
		return {
			label: `${state}:${event}`,
			subject: { from: state, event },
			observed: {
				to,
				channel: 'silent',
				calls: 'empty',
				result: isInferError(error) ? error.code.toLowerCase() : 'error',
			},
		}
	}
}

/** Holds the directory storing tracked TLA-ts concurrency specifications. */
export const TLA_FIXTURES_DIRECTORY = join(WORKSPACE_ROOT, 'tests', 'fixtures', 'tla')

/** Lists every tracked TLA-ts specification contract, state ceiling, and red control mutant. */
export const TLA_CASES: readonly TLACase[] = Object.freeze([
	{
		name: 'backbonePool',
		subjects: ['src/core/pools/BackbonePool.ts'],
		deadlock: false,
		invariants: ['noDuplicateSlot', 'slotConservation', 'noSlotReturnAfterDestroy'],
		states: 293,
		controls: [
			{
				target: 'noDuplicateSlot',
				from: 'if (state.slot0Free) {\n\t\tstate.slot0Free = false\n\t} else if (state.slot1Free) {\n\t\tstate.slot1Free = false\n\t} else {',
				to: 'if (state.slot0Free) {\n\t\tstate.slot0Free = false\n\t} else {',
			},
			{
				target: 'slotConservation',
				from: "state.firstHeld = false\n\t\tif (member === 'm0') {",
				to: "if (member === 'm0') {",
			},
			{
				target: 'noSlotReturnAfterDestroy',
				from: 'if (state.poolDestroyed) return\n\tif (slot === -1) return',
				to: 'if (slot === -1) return',
			},
		],
	},
	{
		name: 'batchSchedulerFence',
		subjects: ['src/core/schedulers/BatchScheduler.ts'],
		deadlock: false,
		invariants: ['noActiveDuringAdapterSwitch', 'fencedWhileAdaptPending', 'cleanAfterDestroy'],
		states: 5000,
		controls: [
			{
				target: 'noActiveDuringAdapterSwitch',
				from: 'if (state.fenceCount === 0) {',
				to: 'if (state.fenceCount >= 0) {',
			},
			{
				target: 'fencedWhileAdaptPending',
				from: "if (state.a1 !== 'draining') return\n\t\tstate.a1 = 'aborted'\n\t\tstate.fenceCount -= 1",
				to: "if (state.a1 !== 'draining') return\n\t\tstate.a1 = 'aborted'\n\t\tstate.fenceCount = 0",
			},
			{
				target: 'cleanAfterDestroy',
				from: "if (state.j1 === 'active') state.j1 = 'cancelled'\n\tif (state.j2 === 'active') state.j2 = 'cancelled'",
				to: '// mutant: leak active jobs across destroyFinish',
			},
		],
	},
	{
		name: 'batchSchedulerPages',
		subjects: ['src/core/schedulers/BatchScheduler.ts'],
		deadlock: false,
		invariants: [
			'refcountMatchesLiveRefs',
			'noCowViolation',
			'noUseAfterFreeOrDoubleFree',
			'noPageLeakWhenIdle',
		],
		states: 5000,
		controls: [
			{
				target: 'refcountMatchesLiveRefs',
				from: 'retainPage(state.prefPage)\n\t\tstate.slotPage[s] = state.prefPage',
				to: 'state.slotPage[s] = state.prefPage',
			},
			{
				target: 'noCowViolation',
				from: 'if (state.slotNeedsWrite[s] && (state.pageRefs[p] ?? 0) > 1) {',
				to: 'if (state.slotNeedsWrite[s] && (state.pageRefs[p] ?? 0) > 99) {',
			},
			{
				target: 'noUseAfterFreeOrDoubleFree',
				from: 'if (state.prefPage !== -1) {\n\t\t\t\treleasePage(state.prefPage)\n\t\t\t}\n\t\t\tstate.prefPage = p',
				to: 'if (state.prefPage !== -1) {\n\t\t\t\treleasePage(state.prefPage)\n\t\t\t\treleasePage(state.prefPage)\n\t\t\t}\n\t\t\tstate.prefPage = p',
			},
			{
				target: 'noPageLeakWhenIdle',
				from: 'if (finishThis) {\n\t\t\tstate.slotPage[s] = -1\n\t\t\tstate.slotTag[s] = 0\n\t\t\tstate.slotNeedsWrite[s] = false\n\t\t\treleasePage(p)\n\t\t}',
				to: 'if (finishThis) {\n\t\t\tstate.slotPage[s] = -1\n\t\t\tstate.slotTag[s] = 0\n\t\t\tstate.slotNeedsWrite[s] = false\n\t\t}',
			},
		],
	},
	{
		name: 'batchSchedulerPrefixes',
		subjects: ['src/core/schedulers/BatchScheduler.ts'],
		deadlock: false,
		invariants: [
			'refcountMatchesPrefixNodes',
			'deltaCountWithinCap',
			'noOrphanNonDeltaLeaf',
			'noPageLeakWhenCleared',
		],
		states: 5000,
		controls: [
			{
				target: 'refcountMatchesPrefixNodes',
				from: 'release(orphan === 0 ? 0 : orphan === 1 ? 1 : 2)',
				to: '// mutant: skip releasing orphan page',
			},
			{
				target: 'deltaCountWithinCap',
				from: 'if (step < 0 || countDeltas() <= 1) break',
				to: 'if (step >= 0 || countDeltas() <= 1) break',
			},
			{
				target: 'noOrphanNonDeltaLeaf',
				from: 'const orphan = [0, 1, 2].find(',
				to: 'const orphan = ([] as number[]).find(',
			},
			{
				target: 'noPageLeakWhenCleared',
				from: 'state.orderSeq = 0',
				to: 'state.pageAllocated[0] = true\n\tstate.orderSeq = 0',
			},
		],
	},
	{
		name: 'batchSchedulerStep',
		subjects: ['src/core/schedulers/BatchScheduler.ts'],
		deadlock: false,
		invariants: [
			'failureEndsPackedJobs',
			'driveReschedulesOnProgress',
			'parkedDriveHasNoWork',
			'endedJobHoldsNothing',
			'adapterSwitchesAlone',
			'admissionFindsNoFence',
		],
		states: 7000,
		controls: [
			{
				target: 'failureEndsPackedJobs',
				from: "for (const job of [0, 1]) if (state.packed[job] && holds(job)) end(job)\n\tfinishStep('failure')",
				to: "finishStep('failure')",
			},
			{
				target: 'driveReschedulesOnProgress',
				from: "countHeld() < state.slots && state.jobs.includes('waiting')",
				to: "state.jobs.includes('waiting')",
			},
			{
				target: 'driveReschedulesOnProgress',
				from: "failStep()\n\t\treturn\n\t}\n\tif (result === 'refused') {",
				to: "finishStep('nothing')\n\t\treturn\n\t}\n\tif (result === 'refused') {",
			},
			{
				target: 'driveReschedulesOnProgress',
				from: 'countHeld() < state.slots && !isFenced()',
				to: 'countHeld() + 1 < state.slots && !isFenced()',
			},
			{
				target: 'driveReschedulesOnProgress',
				from: "if (result === 'throws') failStep()",
				to: "if (result === 'throws') finishStep('progress')",
			},
			{
				target: 'parkedDriveHasNoWork',
				from: "state.consumers[job] = 'settled'\n\twake()",
				to: "state.consumers[job] = 'settled'",
			},
			{
				target: 'endedJobHoldsNothing',
				from: "if (state.jobs[job] !== 'active') {\n\t\tsettleNext(job + 1)\n\t\treturn\n\t}\n\tif (state.nodes[job] === 1)",
				to: 'if (state.nodes[job] === 1)',
			},
			{
				target: 'endedJobHoldsNothing',
				from: "if (state.jobs[job] !== 'active') {\n\t\tsettleNext(job + 1)\n\t\treturn\n\t}\n\tstate.jobs[job] = 'active'",
				to: "if (state.jobs[job] !== 'active') {\n\t\tstate.consumers[job] = 'paused'\n\t\tsettleNext(job + 1)\n\t\treturn\n\t}\n\tstate.jobs[job] = 'active'",
			},
			{
				target: 'endedJobHoldsNothing',
				from: "if (result !== 'none' && state.jobs[job] === 'active') end(job)",
				to: "if (result !== 'none' && state.jobs[job] === 'active') state.jobs[job] = 'ended'",
			},
			{
				target: 'endedJobHoldsNothing',
				from: "if (state.packed[job] && state.jobs[job] === 'active') end(job)",
				to: "if (state.packed[job] && state.jobs[job] === 'active') state.jobs[job] = 'ended'",
			},
			{
				target: 'adapterSwitchesAlone',
				from: "countHeld() > 0 ? 'draining' : 'queued'",
				to: "'queued'",
			},
			{
				target: 'admissionFindsNoFence',
				from: 'countHeld() < state.slots && !isFenced()',
				to: "countHeld() < state.slots && state.adapter !== 'queued'",
			},
		],
	},
	{
		name: 'grammarCache',
		subjects: ['src/core/compilers.ts', 'src/core/chats/ChatTemplate.ts'],
		deadlock: false,
		invariants: ['lruBoundsRespected'],
		states: 5000,
		controls: [
			{
				target: 'lruBoundsRespected',
				from: 'if (state.lruKeys[target] !== 0) {\n\t\tstate.lruSize -= 1\n\t}',
				to: '// mutant: forget to decrement lruSize on eviction',
			},
		],
	},
	{
		name: 'inferProviderStream',
		subjects: [
			'src/core/providers/InferProvider.ts',
			'src/core/pools/BackbonePool.ts',
			'src/core/schedulers/BatchScheduler.ts',
		],
		deadlock: false,
		invariants: ['leaseReleasedWhenStreamSettled', 'poolCapacityRespected'],
		states: 5000,
		controls: [
			{
				target: 'leaseReleasedWhenStreamSettled',
				from: "function closeInFinally(outcome: 'done' | 'failed'): void {\n\tstate.genState = 'closed'\n\tstate.leasedSlots -= 1\n\tstate.streamPhase = outcome\n}",
				to: "function closeInFinally(outcome: 'done' | 'failed'): void {\n\tstate.streamPhase = outcome\n}",
			},
			{
				target: 'poolCapacityRespected',
				from: 'state.leasedSlots += 1',
				to: 'state.leasedSlots += POOL_SLOTS + 1',
			},
		],
	},
	{
		name: 'inferProviderTokenizer',
		subjects: ['src/core/providers/InferProvider.ts'],
		deadlock: false,
		invariants: ['noStaleTokenizerCache'],
		states: 5000,
		controls: [
			{
				target: 'noStaleTokenizerCache',
				from: "state.maskCacheTok = 'none'",
				to: '// mutant: forget to invalidate maskCacheTok',
			},
		],
	},
	{
		name: 'portForwardAdapt',
		subjects: ['src/core/forwards/PortForward.ts', 'src/core/forwards/ForwardWorker.ts'],
		deadlock: false,
		invariants: ['noSilentZeroPageRead', 'noSilentZeroDeltaRead', 'deltaBijection'],
		states: 5000,
		controls: [
			{
				target: 'noSilentZeroPageRead',
				from: 'if (state.clientEpoch === epoch) {\n\t\tstate.clientPage = true',
				to: 'if (state.clientEpoch >= 0) {\n\t\tstate.clientPage = true',
			},
			{
				target: 'noSilentZeroDeltaRead',
				from: "const sendDelta = pastPos && state.clientDelta !== 'known'",
				to: 'const sendDelta = false',
			},
			{
				target: 'deltaBijection',
				from: "state.clientDelta = 'none'\n\tstate.clientDeltaState = false",
				to: "state.clientDelta = 'none'",
			},
		],
	},
	{
		name: 'portForwardDestroy',
		subjects: ['src/core/forwards/PortForward.ts'],
		deadlock: false,
		invariants: ['noValueAfterDestroy', 'noCacheMutationAfterDestroy', 'noReceiveFailAfterDestroy'],
		states: 27,
		controls: [
			{
				target: 'noValueAfterDestroy',
				from: "if (\n\t\tstate.callPhase === 'sent' ||\n\t\tstate.callPhase === 'workerRepliedValue' ||\n\t\tstate.callPhase === 'workerRepliedFault'\n\t) {\n\t\tstate.callPhase = 'rejectedDestroyed'\n\t}\n}\n\nexport function finishRace(): void {\n\tif (state.destroyPhase !== 'waitingRace') return\n\tstate.listenerAttached = false\n\tstate.destroyPhase = 'terminating'\n}\n\nexport function malformedReplyArrive(): void {\n\tif (!state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.clientDestroyed) return\n\tif (destroyedBefore) state.receiveFailedAfterDestroy = true\n}\n\nexport function clientDeliverReply(): void {\n\tif (state.destroyPhase === 'closed' || !state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.callPhase === 'workerRepliedValue') {\n\t\tif (state.clientDestroyed) {\n\t\t\tstate.callPhase = 'rejectedDestroyed'\n\t\t\treturn\n\t\t}",
				to: "}\n\nexport function finishRace(): void {\n\tif (state.destroyPhase !== 'waitingRace') return\n\tstate.listenerAttached = false\n\tstate.destroyPhase = 'terminating'\n}\n\nexport function malformedReplyArrive(): void {\n\tif (!state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.clientDestroyed) return\n\tif (destroyedBefore) state.receiveFailedAfterDestroy = true\n}\n\nexport function clientDeliverReply(): void {\n\tif (state.destroyPhase === 'closed' || !state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.callPhase === 'workerRepliedValue') {",
			},
			{
				target: 'noCacheMutationAfterDestroy',
				from: "export function clientRecordImages(): void {\n\tif (state.destroyPhase === 'closed' || !state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.clientDestroyed) return",
				to: "export function clientRecordImages(): void {\n\tif (state.destroyPhase === 'closed' || !state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed",
			},
			{
				target: 'noReceiveFailAfterDestroy',
				from: 'if (!state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed\n\tif (state.clientDestroyed) return',
				to: 'if (!state.listenerAttached) return\n\tconst destroyedBefore = state.clientDestroyed',
			},
		],
	},
	{
		name: 'portForwardEvict',
		subjects: ['src/core/forwards/PortForward.ts', 'src/core/forwards/ForwardWorker.ts'],
		deadlock: false,
		invariants: ['noSilentZeroPageRead', 'noStaleEvictHit', 'noStaleEpochCache'],
		states: 308,
		controls: [
			{
				target: 'noSilentZeroPageRead',
				from: 'state.b0SentBuf = !state.clientPage',
				to: 'state.b0SentBuf = false',
			},
			{
				target: 'noStaleEvictHit',
				from: 'state.clientPoolA = false\n\tstate.evSeq = state.nextSeq',
				to: 'state.evSeq = state.nextSeq',
			},
			{
				target: 'noStaleEpochCache',
				from: "if (state.clientEpoch === state.b0Epoch) {\n\t\tstate.clientPage = true\n\t\tstate.b0AppliedAtEpoch = epochMatches ? 'same' : 'stale'\n\t}",
				to: "state.clientPage = true\n\tstate.b0AppliedAtEpoch = epochMatches ? 'same' : 'stale'",
			},
		],
	},
	{
		name: 'portForwardEviction',
		subjects: ['src/core/forwards/PortForward.ts', 'src/core/forwards/ForwardWorker.ts'],
		deadlock: false,
		invariants: ['noSilentZeroPageRead', 'clientPagesSubsetOfWorkerPages'],
		states: 5000,
		controls: [
			{
				target: 'noSilentZeroPageRead',
				from: 'const sendBuf = pastPos && !state.clientPages[p]',
				to: 'const sendBuf = false',
			},
			{
				target: 'clientPagesSubsetOfWorkerPages',
				from: 'if (orderSize(state.clientOrder) > PAGE_LIMIT) {',
				to: 'if (orderSize(state.clientOrder) > PAGE_LIMIT + 9) {',
			},
		],
	},
	{
		name: 'schemaMaskCache',
		subjects: ['src/core/masks/SchemaMask.ts'],
		deadlock: false,
		invariants: ['schemaMaskCacheCoherent', 'compactCacheIsolated'],
		states: 30,
		controls: [
			{
				target: 'schemaMaskCacheCoherent',
				from: "state.boundSlot = compact === 'c1' ? 'v32c1' : 'v32c0'",
				to: '// mutant: keep boundSlot on v0c0',
			},
			{
				target: 'schemaMaskCacheCoherent',
				from: 'if (!state.mUnforcedEnabled) return',
				to: '// mutant: skip #forcedEnabled check',
			},
			{
				target: 'compactCacheIsolated',
				from: 'state.mForcedCompact = compact',
				to: '// mutant: leave mForcedCompact stale across compact slot switch',
			},
		],
	},
	{
		name: 'threadExecutorRing',
		subjects: ['src/core/executors/ThreadExecutor.ts', 'src/core/constants.ts'],
		deadlock: true,
		invariants: [
			'noProgressOverwriteAfterAbort',
			'noCrossDispatchInterference',
			'arrivedBounded',
			'doneBounded',
			'noWorkerExecutesAfterAbort',
		],
		states: 5000,
		controls: [
			{
				target: 'noProgressOverwriteAfterAbort',
				from: 'if (state.abortFlag !== 0 || state.progress !== expected) return',
				to: 'if (state.progress !== expected && state.progress !== -1) return',
			},
			{
				target: 'noCrossDispatchInterference',
				from: "if (state.mainPhase !== 'ringReturned') return",
				to: "if (state.mainPhase !== 'ringWait1' && state.mainPhase !== 'ringReturned') return",
			},
			{
				target: 'arrivedBounded',
				from: "if (state.arrived === 3) {\n\t\tstate.arrived = 0\n\t\trecordProgress(0, 1)\n\t}\n\tstate.mainPhase = 'ringWait1'",
				to: "state.arrived += 3\n\tstate.mainPhase = 'ringWait1'",
			},
			{
				target: 'doneBounded',
				from: "state.done = 0\n\tstate.mainPhase = 'd2Started'",
				to: "state.done = 2\n\tstate.mainPhase = 'd2Started'",
			},
			{
				target: 'noWorkerExecutesAfterAbort',
				from: "export function w0Enter0(): void {\n\tif (state.w0Phase !== 'wait0') return\n\tif (state.progress < 0 || state.abortFlag !== 0) {\n\t\tstate.w0Phase = 'done'\n\t\treturn\n\t}\n\tif (state.progress === 0) {",
				to: "export function w0Enter0(): void {\n\tif (state.w0Phase !== 'wait0') return\n\tif (state.progress === 0 || state.abortFlag !== 0) {",
			},
			{
				target: 'deadlock',
				from: 'state.idleFlip = !state.idleFlip',
				to: '// mutant: remove terminal stuttering',
			},
		],
	},
	{
		name: 'threadExecutorWake',
		subjects: ['src/core/executors/ThreadExecutor.ts', 'src/core/constants.ts'],
		deadlock: true,
		invariants: ['noUninvitedWorkerExecution', 'noPrematureDone', 'doneBounded'],
		states: 5000,
		controls: [
			{
				target: 'noUninvitedWorkerExecution',
				from: "state.mainPhase = state.activeTarget === 2 ? 'writingWake1' : 'checkingSleepers'",
				to: "state.mainPhase = 'writingWake1'",
			},
			{
				target: 'noPrematureDone',
				from: "if (state.mainPhase !== 'settling' || state.done < state.activeTarget) return",
				to: "if (state.mainPhase !== 'settling') return",
			},
			{
				target: 'doneBounded',
				from: "state.done += 1\n\t\tstate.w0Phase = 'loopCheck'",
				to: "state.done += 3\n\t\tstate.w0Phase = 'loopCheck'",
			},
			{
				target: 'deadlock',
				from: 'state.idleFlip = !state.idleFlip',
				to: '// mutant: remove terminal stuttering',
			},
		],
	},
])

/** Lists all declared `ProseMask` phases verified against `tests/fixtures/matrices/proseMask.md`. */
export const PROSE_MASK_MATRIX_STATES: readonly MatrixValue[] = Object.freeze([
	'owed',
	'owed1',
	'owed2',
	'open',
	'brace',
	'tick1',
	'tick2',
	'spent',
])

/** Lists all classified token pieces verified against `tests/fixtures/matrices/proseMask.md`. */
export const PROSE_MASK_MATRIX_TOKENS: readonly MatrixValue[] = Object.freeze([
	'end',
	'ws',
	'plain',
	'delimOwed',
	'braceOpen',
	'helloBrace',
	'jsonStart',
	'fence',
	'quote',
	'spaceQuote',
	'tick',
	'doubleTick',
	'keyEnd',
	'keyBrace',
	'colon',
	'colonBrace',
])

/** Lists prose grounding rules checked by `scanMatrixSpoken` over `proseMask.md`. */
export const PROSE_MASK_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\b(?:owed|owed1|owed2|open|brace|tick1|tick2|spent)\s+state\b/i, ['from']],
	[/\btokenClass\b/i, ['tokenClass']],
	[/\bdepth\b/i, ['depth']],
	[/\bquoted\b/i, ['quoted']],
	[/\brepeated\b/i, ['repetition']],
])

/** Reads `tests/fixtures/matrices/proseMask.md` through `@orkestrel/test/server`. */
export function readProseMaskMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'proseMask')
}

/** Collects exhaustive live `ProseMask` matrix cases over all 8 phases, 16 token classes, depth, quoted, and repetition. */
export function collectProseMaskMatrixCases(): readonly MatrixCase[] {
	const alphabet = buildByteTable()
	const extras = [
		'{"',
		'```',
		'Hello {',
		' "',
		'``',
		'"kind":',
		'"kind":{',
		' : {',
		'000000000000000000000000',
		'<|im_end|>',
	]
	const tokens = [...alphabet, ...extras]
	const jsonStart = alphabet.length
	const fence = jsonStart + 1
	const helloBrace = jsonStart + 2
	const spaceQuote = jsonStart + 3
	const doubleTick = jsonStart + 4
	const keyEnd = jsonStart + 5
	const keyBrace = jsonStart + 6
	const colonBrace = jsonStart + 7
	const run24 = jsonStart + 8
	const end = jsonStart + 9
	const tokenizer = new Tokenizer({
		tokens,
		types: tokens.map((_, id) => (id < end ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
		merges: [],
		patterns: [],
		end,
		ends: [end],
	})
	const mask = new ProseMask({ tokenizer, refused: [end] })
	const owed = mask.clear()
	const owed1 = mask.advance(owed, 0x20)
	const owed2 = mask.advance(owed1, 0x20)
	const openZeroNo = mask.advance(owed, 0x41)
	const openZeroYes = mask.advance(openZeroNo, 0x22)
	const openPosNo = mask.advance(mask.advance(openZeroNo, 0x7b), 0x41)
	const openPosYes = mask.advance(openPosNo, 0x22)
	const bracePosNo = mask.advance(openZeroNo, 0x7b)
	const tick1ZeroNo = mask.advance(openZeroNo, 0x60)
	const tick2ZeroNo = mask.advance(tick1ZeroNo, 0x60)
	const tick1PosNo = mask.advance(openPosNo, 0x60)
	const tick2PosNo = mask.advance(tick1PosNo, 0x60)
	const spent = mask.advance(openZeroNo, run24)
	if (openZeroYes.depth !== 0 || !openZeroYes.quoted) {
		throw new Error('Expected openZeroYes to have depth 0 and quoted true.')
	}
	if (tick1PosNo.phase !== 'tick1' || tick1PosNo.depth <= 0 || tick1PosNo.quoted) {
		throw new Error('Expected tick1PosNo to be tick1 with positive depth and quoted false.')
	}
	if (tick2PosNo.phase !== 'tick2' || tick2PosNo.depth <= 0 || tick2PosNo.quoted) {
		throw new Error('Expected tick2PosNo to be tick2 with positive depth and quoted false.')
	}
	const configurations: ReadonlyArray<ReturnType<ProseMask['clear']>> = [
		owed,
		owed1,
		owed2,
		openZeroNo,
		openZeroYes,
		openPosNo,
		openPosYes,
		bracePosNo,
		tick1ZeroNo,
		tick2ZeroNo,
		tick1PosNo,
		tick2PosNo,
		spent,
	]
	const tokenMap: Readonly<Record<string, number>> = {
		end,
		ws: 0x20,
		plain: 0x41,
		delimOwed: 0x5b,
		braceOpen: 0x7b,
		helloBrace,
		jsonStart,
		fence,
		quote: 0x22,
		spaceQuote,
		tick: 0x60,
		doubleTick,
		keyEnd,
		keyBrace,
		colon: 0x3a,
		colonBrace,
	}
	const cases: MatrixCase[] = []
	for (const state of configurations) {
		const logits = new Float32Array(tokens.length)
		mask.mask(state, logits)
		const endStatus = logits[end] === Number.NEGATIVE_INFINITY ? 'refused' : 'allowed'
		const depth = state.depth > 0 ? 'positive' : 'zero'
		const quoted = state.quoted ? 'yes' : 'no'
		for (const tokenClassValue of PROSE_MASK_MATRIX_TOKENS) {
			const tokenClass = String(tokenClassValue)
			const tokenId = tokenMap[tokenClass]
			if (tokenId === undefined) continue
			const next = mask.advance(state, tokenId)
			const tokenBlocked = logits[tokenId] === Number.NEGATIVE_INFINITY ? 'blocked' : 'allowed'
			cases.push({
				subject: { from: state.phase, tokenClass, depth, quoted, repetition: 'clean' },
				observed: { to: next.phase, tokenBlocked, endStatus },
			})
		}
	}
	// Trigger repetition transition cases directly on each non-spent phase using run24.
	for (const seed of [owed, owed1, owed2, openZeroNo, bracePosNo, tick1ZeroNo, tick2ZeroNo]) {
		const logits = new Float32Array(tokens.length)
		mask.mask(seed, logits)
		const endStatus = logits[end] === Number.NEGATIVE_INFINITY ? 'refused' : 'allowed'
		const next = mask.advance(seed, run24)
		cases.push({
			subject: {
				from: seed.phase,
				tokenClass: 'plain',
				depth: seed.depth > 0 ? 'positive' : 'zero',
				quoted: seed.quoted ? 'yes' : 'no',
				repetition: 'repeated',
			},
			observed: {
				to: next.phase,
				tokenBlocked: logits[run24] === Number.NEGATIVE_INFINITY ? 'blocked' : 'allowed',
				endStatus,
			},
		})
	}
	return Object.freeze(cases)
}

/** Lists all frame phase classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_PHASES: readonly MatrixValue[] = Object.freeze([
	'string',
	'openKey',
	'other',
])

/** Lists all escape activity classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_ESCAPES: readonly MatrixValue[] = Object.freeze(['zero', 'active'])

/** Lists all pending UTF-8 classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_PENDINGS: readonly MatrixValue[] = Object.freeze(['zero', 'active'])

/** Lists all `minLength` need classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_NEEDEDS: readonly MatrixValue[] = Object.freeze([
	'zero',
	'positive',
])

/** Lists all `maxLength` headroom classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_REMAININGS: readonly MatrixValue[] = Object.freeze([
	'negative',
	'zero',
	'bounded',
	'unbounded',
])

/** Lists all closing `prefixChars` classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_PREFIX_CHARS: readonly MatrixValue[] = Object.freeze([
	'belowMin',
	'inRange',
	'overMax',
	'na',
])

/** Lists all interior UTF-16 `units` classes verified against `tests/fixtures/matrices/schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_UNITS: readonly MatrixValue[] = Object.freeze([
	'one',
	'two',
	'over',
	'na',
])

/** Lists prose grounding rules checked by `scanMatrixSpoken` over `schemaMaskString.md`. */
export const SCHEMA_MASK_STRING_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bphase\s+(?:string|openKey|other)\b/i, ['phase']],
	[/\bescape\s+(?:zero|active)\b/i, ['escape']],
	[/\bpending\s+(?:zero|active)\b/i, ['pending']],
	[/\bneeded\s+(?:zero|positive)\b/i, ['needed']],
	[/\bremaining\s+(?:negative|zero|bounded|unbounded)\b/i, ['remaining']],
	[/\bprefixChars\s+(?:belowMin|inRange|overMax|na)\b/i, ['prefixChars']],
	[/\bunits\s+(?:one|two|over|na)\b/i, ['units']],
])

/** Reads `tests/fixtures/matrices/schemaMaskString.md` through `@orkestrel/test/server`. */
export function readSchemaMaskStringMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'schemaMaskString')
}

function advanceBytes(
	mask: ReturnType<typeof createSchemaMask>,
	text: string,
	initial?: SchemaMaskState,
): SchemaMaskState {
	return Array.from(UTF8_ENCODER.encode(text)).reduce(
		(state, byte) => mask.advance(state, byte),
		initial ?? mask.clear(),
	)
}

function hasBit(bits: Uint32Array, tokenId: number): boolean {
	return ((bits[tokenId >>> 5] ?? 0) & (1 << (tokenId & 31))) !== 0
}

function recordSchemaMaskCase(
	cases: MatrixCase[],
	vocabulary: number,
	subject: Readonly<Record<string, MatrixValue>>,
	mask: ReturnType<typeof createSchemaMask>,
	state: SchemaMaskState,
	route: string,
	interiorToken: number,
	closingToken: number,
	allowedInterior: string,
	allowedClosing: string,
): void {
	const bits = mask.bitset(state, vocabulary)
	if (bits === undefined) throw new Error('SchemaMask bitset returned undefined.')
	const interior = hasBit(bits, interiorToken) ? allowedInterior : 'blocked'
	const closing = hasBit(bits, closingToken) ? allowedClosing : 'blocked'
	cases.push({ subject, observed: { route, interior, closing } })
}

/** Collects live `SchemaMask` string-routing matrix cases covering all 22 rows of `schemaMaskString.md`. */
export function collectSchemaMaskStringMatrixCases(): readonly MatrixCase[] {
	const alphabet = buildByteTable()
	const extraTexts = ['ab', 'abc', 'a"', 'ab"', 'abc"', '",', '"}', 'a",', 'ab"}', 'abc",']
	const extras = extraTexts.map((text) =>
		Array.from(UTF8_ENCODER.encode(text), (byte) => alphabet[byte] ?? '').join(''),
	)
	const endId = alphabet.length + extras.length
	const tokens = [...alphabet, ...extras, '<|end|>']
	const tokenizer = new Tokenizer({
		tokens,
		types: tokens.map((_, id) => (id < endId ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
		merges: [],
		patterns: [],
		end: endId,
		ends: [endId],
	})
	const vocabulary = tokens.length
	const tokA = 0x61
	const tokAstral = alphabet.length + extraTexts.indexOf('ab')
	const tokAbc = alphabet.length + extraTexts.indexOf('abc')
	const tokClose0 = 0x22
	const tokClose1 = alphabet.length + extraTexts.indexOf('a"')
	const tokClose2 = alphabet.length + extraTexts.indexOf('ab"')
	const tokClose3 = alphabet.length + extraTexts.indexOf('abc"')
	const tokClose0Obj = alphabet.length + extraTexts.indexOf('"}')
	const tokClose1Comma = alphabet.length + extraTexts.indexOf('a",')
	const tokClose2Obj = alphabet.length + extraTexts.indexOf('ab"}')
	const tokClose3Comma = alphabet.length + extraTexts.indexOf('abc",')

	const openObjMask = createSchemaMask({
		grammar: compileSchemaGrammar({ type: 'object', additionalProperties: { type: 'string' } }),
		tokenizer,
		vocabulary,
	})
	const openKeyBase = advanceBytes(openObjMask, '{"')
	const openKeyEsc = advanceBytes(openObjMask, '\\', openKeyBase)
	const openKeyPend = openObjMask.advance(openKeyBase, 0xc3)

	const unboundedMask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 0, maxLength: 32 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const unboundedStr = advanceBytes(unboundedMask, '{"a":"')
	const unboundedEsc = advanceBytes(unboundedMask, '\\', unboundedStr)
	const unboundedPend = unboundedMask.advance(unboundedStr, 0xc3)

	const minUnboundedMask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 2, maxLength: 32 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const minUnboundedStr = advanceBytes(minUnboundedMask, '{"a":"')

	const zeroRemMask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 0, maxLength: 2 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const zeroRemStr = advanceBytes(zeroRemMask, '{"a":"ab')
	const negRemState: SchemaMaskState = {
		key: 's0:2:3:0:0:128:191:0',
		accepted: false,
		free: false,
		threads: [
			{
				key: 's0:2:3:0:0:128:191:0',
				frames: [
					{
						phase: 'string',
						min: 0,
						max: 2,
						length: 3,
						escape: 0,
						owed: 0,
						low: 0x80,
						high: 0xbf,
						astral: false,
					},
				],
			},
		],
	}

	const bounded1Mask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 0, maxLength: 1 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const bounded1Str = advanceBytes(bounded1Mask, '{"a":"')

	const bounded2Mask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 0, maxLength: 2 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const bounded2Str = advanceBytes(bounded2Mask, '{"a":"')

	const minBounded1Mask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 1, maxLength: 1 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const minBounded1Str = advanceBytes(minBounded1Mask, '{"a":"')

	const minBounded2Mask = createSchemaMask({
		grammar: compileSchemaGrammar({
			type: 'object',
			required: ['a'],
			additionalProperties: false,
			properties: { a: { type: 'string', minLength: 2, maxLength: 2 }, b: { type: 'string' } },
		}),
		tokenizer,
		vocabulary,
	})
	const minBounded2Str = advanceBytes(minBounded2Mask, '{"a":"')

	const cases: MatrixCase[] = []

	// Non-string, openKey, escape, pending, and remaining < 0 routing
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'other',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		openObjMask,
		openObjMask.clear(),
		'general',
		0x7b,
		0x7b,
		'scanned',
		'scanned',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'openKey',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		openObjMask,
		openKeyBase,
		'openKeyIndex',
		tokA,
		tokClose0,
		'openKeyBits',
		'suffixScan',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'openKey',
			escape: 'active',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		openObjMask,
		openKeyEsc,
		'general',
		0x6e,
		0x6e,
		'scanned',
		'scanned',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'openKey',
			escape: 'zero',
			pending: 'active',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		openObjMask,
		openKeyPend,
		'general',
		0xa9,
		0xa9,
		'scanned',
		'scanned',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'active',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		unboundedMask,
		unboundedEsc,
		'general',
		0x6e,
		0x6e,
		'scanned',
		'scanned',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'active',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'na',
			units: 'na',
		},
		unboundedMask,
		unboundedPend,
		'general',
		0xa9,
		0xa9,
		'scanned',
		'scanned',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'negative',
			prefixChars: 'na',
			units: 'na',
		},
		zeroRemMask,
		negRemState,
		'empty',
		tokA,
		tokClose0,
		'blocked',
		'blocked',
	)

	// Unbounded fast path (needed=zero and needed=positive)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'inRange',
			units: 'one',
		},
		unboundedMask,
		unboundedStr,
		'stringFree',
		tokA,
		tokClose1Comma,
		'freeBits',
		'allSuffix',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'unbounded',
			prefixChars: 'inRange',
			units: 'two',
		},
		unboundedMask,
		unboundedStr,
		'stringFree',
		tokAstral,
		tokClose2Obj,
		'freeBits',
		'allSuffix',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'unbounded',
			prefixChars: 'belowMin',
			units: 'one',
		},
		minUnboundedMask,
		minUnboundedStr,
		'stringMin',
		tokA,
		tokClose1,
		'interiorBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'unbounded',
			prefixChars: 'belowMin',
			units: 'two',
		},
		minUnboundedMask,
		minUnboundedStr,
		'stringMin',
		tokAstral,
		tokClose0,
		'interiorBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'unbounded',
			prefixChars: 'inRange',
			units: 'one',
		},
		minUnboundedMask,
		minUnboundedStr,
		'stringMin',
		tokA,
		tokClose2Obj,
		'interiorBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'unbounded',
			prefixChars: 'inRange',
			units: 'two',
		},
		minUnboundedMask,
		minUnboundedStr,
		'stringMin',
		tokAstral,
		tokClose3Comma,
		'interiorBits',
		'byChars',
	)

	// remaining === 0 (zero interior bits)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'zero',
			prefixChars: 'inRange',
			units: 'over',
		},
		zeroRemMask,
		zeroRemStr,
		'stringZero',
		tokA,
		tokClose0Obj,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'zero',
			prefixChars: 'overMax',
			units: 'over',
		},
		zeroRemMask,
		zeroRemStr,
		'stringZero',
		tokAstral,
		tokClose1,
		'cachedBits',
		'byChars',
	)

	// Bounded fast path (0 < remaining < maxStringUnits = 3)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'one',
		},
		bounded1Mask,
		bounded1Str,
		'stringBounded',
		tokA,
		tokClose1Comma,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'two',
		},
		bounded2Mask,
		bounded2Str,
		'stringBounded',
		tokAstral,
		tokClose2Obj,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'over',
		},
		bounded1Mask,
		bounded1Str,
		'stringBounded',
		tokAstral,
		tokClose1,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'overMax',
			units: 'one',
		},
		bounded1Mask,
		bounded1Str,
		'stringBounded',
		tokA,
		tokClose2,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'overMax',
			units: 'two',
		},
		bounded2Mask,
		bounded2Str,
		'stringBounded',
		tokAstral,
		tokClose3,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'zero',
			remaining: 'bounded',
			prefixChars: 'overMax',
			units: 'over',
		},
		bounded1Mask,
		bounded1Str,
		'stringBounded',
		tokAstral,
		tokClose2,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'belowMin',
			units: 'one',
		},
		minBounded2Mask,
		minBounded2Str,
		'stringBounded',
		tokA,
		tokClose1,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'belowMin',
			units: 'two',
		},
		minBounded2Mask,
		minBounded2Str,
		'stringBounded',
		tokAstral,
		tokClose0,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'one',
		},
		minBounded2Mask,
		minBounded2Str,
		'stringBounded',
		tokA,
		tokClose2Obj,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'two',
		},
		minBounded2Mask,
		minBounded2Str,
		'stringBounded',
		tokAstral,
		tokClose2Obj,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'inRange',
			units: 'over',
		},
		minBounded1Mask,
		minBounded1Str,
		'stringBounded',
		tokAstral,
		tokClose1Comma,
		'cachedBits',
		'byChars',
	)
	recordSchemaMaskCase(
		cases,
		vocabulary,
		{
			phase: 'string',
			escape: 'zero',
			pending: 'zero',
			needed: 'positive',
			remaining: 'bounded',
			prefixChars: 'overMax',
			units: 'over',
		},
		minBounded2Mask,
		minBounded2Str,
		'stringBounded',
		tokAbc,
		tokClose3Comma,
		'cachedBits',
		'byChars',
	)

	return Object.freeze(cases)
}

/** Lists all dispatch partitioning modes verified against `tests/fixtures/matrices/threadExecutor.md`. */
export const THREAD_EXECUTOR_MATRIX_DISPATCHES: readonly MatrixValue[] = Object.freeze([
	'tail',
	'inline',
	'workersOnly',
])

/** Lists all calling-thread tail outcomes verified against `tests/fixtures/matrices/threadExecutor.md`. */
export const THREAD_EXECUTOR_MATRIX_CALLERS: readonly MatrixValue[] = Object.freeze([
	'ok',
	'throws',
])

/** Lists all worker-pool outcomes verified against `tests/fixtures/matrices/threadExecutor.md`. */
export const THREAD_EXECUTOR_MATRIX_WORKERS: readonly MatrixValue[] = Object.freeze([
	'ok',
	'fault',
	'timeout',
	'notReady',
	'priorFault',
])

/** Lists prose grounding rules checked by `scanMatrixSpoken` over `threadExecutor.md`. */
export const THREAD_EXECUTOR_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bworkersOnly\b/i, ['dispatch']],
	[/\binline\b/i, ['dispatch']],
	[/\bnotReady|ready\s*!==\s*size\b/i, ['workers']],
	[/\bpriorFault|#fault\s+is\s+latched\b/i, ['workers']],
	[/\btimeout|THREAD_TIMEOUT\b/i, ['workers']],
	[/\bworker fault\b/i, ['workers']],
	[/\bcaller tail trap|calling-thread trap\b/i, ['caller']],
])

/** Reads `tests/fixtures/matrices/threadExecutor.md` through `@orkestrel/test/server`. */
export function readThreadExecutorMatrix(): Matrix {
	return readMatrix(join(WORKSPACE_ROOT, 'tests', 'fixtures', 'matrices'), 'threadExecutor')
}

function buildAttendTestContext(traps: boolean, heads: number): VisionContext {
	const base = TINY_PROJECTORS[0]
	if (base === undefined) throw new Error('Missing TINY_PROJECTORS[0] fixture.')
	const projector = { ...base.projector, heads }
	const layout = computeVisionLayout(projector, 8)
	const pages = Math.ceil(layout.weights / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
	const name = UTF8_ENCODER.encode('attendTile')
	const body = traps ? [0x03, 0x00, 0x00, 0x0b] : [0x02, 0x00, 0x0b]
	const bytes = Uint8Array.of(
		0x00,
		0x61,
		0x73,
		0x6d,
		0x01,
		0x00,
		0x00,
		0x00,
		0x01,
		0x12,
		0x01,
		0x60,
		0x0e,
		...Array.from({ length: 14 }, () => 0x7f),
		0x00,
		0x03,
		0x02,
		0x01,
		0x00,
		0x07,
		0x0e,
		0x01,
		0x0a,
		...name,
		0x00,
		0x00,
		0x0a,
		body.length + 1,
		0x01,
		...body,
	)
	return { memory, module: new WebAssembly.Module(bytes), strict: true, projector, limit: 8 }
}

interface MatrixHostState {
	control: Int32Array | undefined
	waits: number
	waitRefused: boolean
	clockOffset: number
	readonly workerFault: InferError
}

function createScriptedMatrixHost(
	size: number,
	ready: boolean,
	workerMode: 'ok' | 'fault' | 'timeout',
	state: MatrixHostState,
): ThreadHostInterface {
	return {
		size,
		start: async (_program, setup) => {
			const control = new Int32Array(setup.control)
			state.control = control
			Atomics.store(control, CONTROL_SLOTS.ready, ready ? size : 0)
		},
		wait: (control) => {
			state.waits += 1
			if (workerMode === 'fault') {
				state.waitRefused = true
				throw state.workerFault
			}
			if (workerMode === 'timeout') {
				state.clockOffset += THREAD_TIMEOUT + 1
				return
			}
			const active = Atomics.load(control, CONTROL_SLOTS.bounds + size + 1)
			Atomics.store(control, CONTROL_SLOTS.done, active)
		},
		destroy: async () => undefined,
	}
}

function createOffsetNow(originalNow: () => number, state: MatrixHostState): () => number {
	return () => originalNow.call(performance) + state.clockOffset
}

function callThreadExecutorCell(
	executor: ThreadExecutor,
	dispatch: 'tail' | 'inline' | 'workersOnly',
	block: ReturnType<typeof createBlockContext> | undefined,
): unknown {
	try {
		if (block !== undefined) {
			executor.multiply(block.command)
		} else {
			executor.attend({ patches: dispatch === 'inline' ? 1 : 20 })
		}
		return undefined
	} catch (error) {
		return error
	}
}

async function observeThreadExecutorCell(
	dispatch: 'tail' | 'inline' | 'workersOnly',
	caller: 'ok' | 'throws',
	workers: 'ok' | 'fault' | 'timeout' | 'notReady' | 'priorFault',
): Promise<MatrixCase> {
	const size = dispatch === 'workersOnly' ? 4 : 3
	const state: MatrixHostState = {
		control: undefined,
		waits: 0,
		waitRefused: false,
		clockOffset: 0,
		workerFault: new InferError('worker fault', { code: 'THREAD', context: { worker: 1 } }),
	}
	const block =
		dispatch === 'workersOnly' ? createBlockContext('Q8_0', 64, { shared: true }) : undefined
	if (workers === 'priorFault') {
		const poisonHost = createScriptedMatrixHost(size, true, 'fault', state)
		const poisonExec = new ThreadExecutor(poisonHost)
		try {
			if (block !== undefined) {
				await poisonExec.start(block.context)
			} else {
				await poisonExec.start(buildAttendTestContext(true, dispatch === 'inline' ? 1 : 2))
			}
			callThreadExecutorCell(poisonExec, dispatch, block)
			state.waits = 0
			state.waitRefused = false
			const firstError = callThreadExecutorCell(poisonExec, dispatch, block)
			const poisoned = isInferError(firstError) && firstError.code === 'THREAD' && state.waits === 0
			return {
				subject: { dispatch, caller, workers },
				observed: {
					result: isInferError(firstError) && firstError.code === 'THREAD' ? 'threadError' : 'ok',
					drained: 'noneNeeded',
					poisoned: poisoned ? 'yes' : 'no',
				},
			}
		} finally {
			await poisonExec.destroy()
		}
	}
	const workerMode = workers === 'fault' ? 'fault' : workers === 'timeout' ? 'timeout' : 'ok'
	const host = createScriptedMatrixHost(size, workers !== 'notReady', workerMode, state)
	const executor = new ThreadExecutor(host)
	const vision =
		dispatch === 'workersOnly'
			? undefined
			: buildAttendTestContext(caller === 'throws', dispatch === 'inline' ? 1 : 2)
	const originalNow = performance.now
	performance.now = createOffsetNow(originalNow, state)
	try {
		if (block !== undefined) {
			await executor.start(block.context)
		} else if (vision !== undefined) {
			await executor.start(vision)
		}
		const firstError = callThreadExecutorCell(executor, dispatch, block)
		const waitsAfterFirst = state.waits
		const waitRefusedAfterFirst = state.waitRefused
		if (workers === 'notReady' && state.control !== undefined) {
			Atomics.store(state.control, CONTROL_SLOTS.ready, size)
		}
		const secondError = callThreadExecutorCell(executor, dispatch, block)
		const poisoned =
			firstError !== undefined && secondError !== undefined && secondError === firstError
		const drained = waitRefusedAfterFirst
			? 'waitRefused'
			: workers === 'timeout' || waitsAfterFirst === 0
				? 'noneNeeded'
				: 'yes'
		return {
			subject: { dispatch, caller, workers },
			observed: {
				result: isInferError(firstError) && firstError.code === 'THREAD' ? 'threadError' : 'ok',
				drained,
				poisoned: poisoned ? 'yes' : 'no',
			},
		}
	} finally {
		performance.now = originalNow
		await executor.destroy()
	}
}

/** Collects live `ThreadExecutor` dispatch and fault observations covering all 11 rows of `threadExecutor.md`. */
export async function collectThreadExecutorMatrixCases(): Promise<readonly MatrixCase[]> {
	const specs: ReadonlyArray<
		readonly [
			'tail' | 'inline' | 'workersOnly',
			'ok' | 'throws',
			'ok' | 'fault' | 'timeout' | 'notReady' | 'priorFault',
		]
	> = [
		['tail', 'ok', 'ok'],
		['inline', 'ok', 'ok'],
		['workersOnly', 'ok', 'ok'],
		['tail', 'ok', 'notReady'],
		['inline', 'ok', 'notReady'],
		['workersOnly', 'ok', 'notReady'],
		['tail', 'ok', 'priorFault'],
		['inline', 'ok', 'priorFault'],
		['workersOnly', 'ok', 'priorFault'],
		['inline', 'throws', 'ok'],
		['tail', 'throws', 'ok'],
		['tail', 'ok', 'fault'],
		['workersOnly', 'ok', 'fault'],
		['tail', 'throws', 'fault'],
		['tail', 'ok', 'timeout'],
		['workersOnly', 'ok', 'timeout'],
	]
	const cases: MatrixCase[] = []
	for (const [dispatch, caller, workers] of specs) {
		cases.push(await observeThreadExecutorCell(dispatch, caller, workers))
	}
	return Object.freeze(cases)
}
