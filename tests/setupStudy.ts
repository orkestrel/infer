import type { BackboneInterface, TokenizerInterface } from '@src/core'
import type { OllamaFixtureInterface } from '@orkestrel/ollama/server'
import type {
	StudyAllowance,
	StudyCriterion,
	StudyDefinition,
	StudyEvidence,
	StudyManifest,
	StudyProfile,
	StudyRubric,
	StudyScenario,
	StudyTrial,
} from '@orkestrel/study'
import type { StudyEvidenceTable, StudySealedResult } from '@orkestrel/study/server'
import type { GenerationCase } from './setup.js'
import type {
	StudyAgreementContinuation,
	StudyAgreementCriterion,
	StudyAgreementDraw,
	StudyAgreementFlip,
	StudyAgreementNaming,
	StudyAgreementRecording,
	StudyAgreementRows,
	StudyAgreementSize,
	StudyAgreementStratum,
	StudyAgreementStratumName,
	StudyConsumerReply,
	StudyConsumerTurn,
	StudyGuide,
} from '../studies/generation/index.js'
import { createRasterDecoder } from '@orkestrel/image'
import * as ollama from '@orkestrel/ollama'
import {
	arrayOf,
	isArray,
	isNumber,
	isRecord,
	isString,
	parseJSON,
	recordOf,
	seededRandom,
} from '@orkestrel/contract'
import { createOllamaFixture } from '@orkestrel/ollama/server'
import { StudySeries, buildStudySchedule, parseStudyProfile } from '@orkestrel/study'
import {
	ArtifactLoader,
	StudyResultStore,
	collectStudyEvidence,
	computeStudyFixtureDigest,
	computeStudySetDigest,
	encodeStudyJSON,
	hashStudyBytes,
	readStudyDeclaration,
	readStudyResult,
	resolveStudyInstrument,
	valueToWire,
} from '@orkestrel/study/server'
import { createLoopback, createScratch, destroyScratch } from '@orkestrel/test/server'
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { createServer as createWebServer } from 'node:http'
import { StudyControl, StudyMeter, StudyScope } from '@orkestrel/study'
import { createRecorder } from '@orkestrel/test'
import { StudyQwen35Session } from '../studies/qwen35/sessions/StudyQwen35Session.js'
import { readFile, readdir } from 'node:fs/promises'
import { createServer } from 'node:net'
import { homedir } from 'node:os'
import { join } from 'node:path'
import * as learn from '@src/core'
import {
	STUDY_QWEN4B_QUESTIONS,
	STUDY_QWEN4B_UNICODE,
	STUDY_QWEN_QUESTIONS,
	STUDY_QWEN_TEMPLATE,
	STUDY_QWEN_UNICODE,
	STUDY_SEALED_QUESTIONS,
	STUDY_SEALED_UNICODE,
	STUDY_AGREEMENT_MARGIN,
	STUDY_AGREEMENT_STRATA,
	StudyGenerationDriver,
	computeStudyAgreementStratum,
	isStudyAgreementReading,
	matchesStudyAgreementDecisive,
	matchesStudyKeys,
	readStudyAgreementClean,
	renderStudyAgreementKey,
	selectStudyAgreementScenarios,
} from '../studies/generation/index.js'
import { buildTinyChatBase, collectGeneration, flipScales, RENDERS_SEGMENT_START } from './setup.js'
import {
	INSTRUCT_BASE_DIGEST,
	INSTRUCT_ROOT,
	WORKSPACE_ROOT,
	readCheckpointFiles,
} from './setupServer.js'
import type { ChatFormatOptions, GenerationResult, GoObject, GoValue } from '@src/core'
import type { Message, ProviderRequest } from '@orkestrel/agent'
import type { StudyAgreementEntry } from '../studies/generation/index.js'
import type { StudyQwen35Draft } from '../studies/qwen35/index.js'
import { MESSAGE_ROLES } from '@orkestrel/agent'
import { attempt } from '@orkestrel/contract'
import { collectDrafterGeneration } from './setup.js'
import { mapStudyAgreementTokens, parseStudyAgreementEntry } from '../studies/generation/index.js'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { isDeepStrictEqual } from 'node:util'
import { gunzipSync } from 'node:zlib'
import {
	buildStudyAgreementVocabulary,
	computeStudyAgreementMargin,
} from '../studies/generation/index.js'
import { QWEN35_PIN } from './setupServer.js'

/** Holds the seed item 2's sealed agreement set and its prose supplement were drawn under. */
export const STUDY_AGREEMENT_SEED = 20_261_120

/** Holds the size each stratum of item 2's sealed set drew: 16 main prompts and a reserve of 8. */
export const STUDY_AGREEMENT_SIZE: StudyAgreementSize = Object.freeze({ main: 16, reserve: 8 })

/**
 * Holds item 2's sealed digests, each the SHA-256 of "path LF sha256 LF" over a set's scenario files
 * and rubrics as committed, in byte order of their paths: the main set's 194 files, and each
 * supplement's scenarios and rubric; and the SHA-256 of the committed replay's bytes.
 */
export const STUDY_AGREEMENT_SEALS: Readonly<Record<string, string>> = Object.freeze({
	main: '3dff45cb786918a5940680a56ecd887a2724f3420ba03d9e8db62c09fd262131',
	supplement: '996743df7d6897d67a9008f213cfdae45a745033a2d239658c0f73873e03d732',
	'supplement-2': 'c72328c7681c24a075b30907a95756df11f32920b77668a99a8248f2a53193c4',
	'supplement-prose': '9c5dc0b32a1c3ad2f394b3d0a640e84d62c2f474680301d675d05070139703dd',
	replay: '51bcf0c16fd14466c852c7ac013c6909089b43ae550555be055324afc756fd8f',
})

/**
 * Holds the result ids of item 2's sealed SmolLM2-135M-Instruct recordings the committed replay
 * was distilled from: the agreement set's, then the two non-ASCII supplements', in draw order.
 */
export const STUDY_AGREEMENT_SOURCES: readonly string[] = Object.freeze([
	'cce74c2a-ef21-4034-880d-f67769dfebfb',
	'ce171538-ff52-4ed6-aa20-d891b0e58de9',
	'288e211c-ee8a-4021-b3be-2ca45d5e5212',
])

/**
 * Holds the committed replay of those recordings: what the forced read reads from them, with each
 * recording's result id, seal digest, and date, as `renderStudyAgreementReplay` writes it and the
 * formatter lays it out.
 */
export const STUDY_AGREEMENT_REPLAY = join(
	WORKSPACE_ROOT,
	'tests',
	'services',
	'ollama',
	'fixtures',
	'recording.json',
)

/**
 * Holds the committed guides item 2's sealed set was drawn over: the guides of `@orkestrel/scaffold`
 * 0.0.145 as gzipped JSON, which `studies/generators/drawGuides.ts` draws.
 */
export const STUDY_GUIDES_FIXTURE = join(
	WORKSPACE_ROOT,
	'tests',
	'services',
	'ollama',
	'fixtures',
	'guides.json.gz',
)

/** Holds the SHA-256 of the committed guides' bytes, as their generator printed it. */
export const STUDY_GUIDES_DIGEST =
	'ef4c6d974634049b87643437d0e810e5313a6f0e2b54371e32d88d7d07b70079'

/**
 * Holds item 2's committed SmolLM2-135M-Instruct figures, as `guides/infer.md` § Agreement with
 * Ollama records them: per stratum, the decisive positions read, every one of which agrees.
 */
export const STUDY_AGREEMENT_FIGURES: Readonly<Record<string, number>> = Object.freeze({
	prose: 392,
	code: 401,
	digits: 414,
	unicode: 365,
	chat: 396,
	whitespace: 406,
	long: 403,
})

/** Holds the seed the fresh SmolLM2-135M-Instruct set was drawn under, the date it was sealed. */
export const STUDY_SEALED_SEED = 20_261_122

/**
 * Holds each stratum's size in the fresh set: the item 2 sizing formula (commit `bb24b76`, `v0.0.1`), with the non-ASCII stratum capped at
 * 86 main and 60 reserve where the formula reads 342, for the day's deadline.
 */
export const STUDY_SEALED_SIZES: Readonly<Record<StudyAgreementStratumName, StudyAgreementSize>> =
	Object.freeze({
		prose: { main: 22, reserve: 3 },
		code: { main: 19, reserve: 5 },
		digits: { main: 15, reserve: 3 },
		unicode: { main: 86, reserve: 60 },
		chat: { main: 19, reserve: 3 },
		whitespace: { main: 19, reserve: 8 },
		long: { main: 17, reserve: 3 },
	})

/** Holds how many of each stratum's first main scenarios, in id order, the control subset reads. */
export const STUDY_SEALED_SUBSET = 4

/** Holds the fresh set's scenario prefix and study directory. */
export const STUDY_SEALED_NAMING: StudyAgreementNaming = Object.freeze({
	prefix: 'sealed',
	directory: 'sealed',
})

/**
 * Holds the three Ollama files of SmolLM2-135M-Instruct the fresh set is recorded on, each with its
 * profile, the model its dedicated store serves, the blob's SHA-256 the registry names (read by the
 * census, 2026-11-22), and the model's inventory digest the store creates from that blob.
 */
export const STUDY_SEALED_FILES: Readonly<
	Record<
		string,
		{
			readonly profile: string
			readonly model: string
			readonly blob: string
			readonly inventory: string
		}
	>
> = Object.freeze({
	q8: {
		profile: 'sealed-135m-q8',
		model: 'sealed-smollm2:135m-instruct-q8_0',
		blob: '40f7094960b6ede829145d102ca79451b364b27d9d8694d4406e002024cff357',
		inventory: 'cb86834ad61565072e5149d5e4c1598e63141e0f3792d7745696f99ee3f567e5',
	},
	q6k: {
		profile: 'sealed-135m-q6k',
		model: 'sealed-smollm2:135m-instruct-q6_K',
		blob: '69d21ecb0220c0a5558b7a96645ac94d66ef1764bc221fe886d2e3309022420f',
		inventory: '3cbf0c159e19b5c11740ded4974f66bdcd6062916776122cc232e20ec831251e',
	},
	q4km: {
		profile: 'sealed-135m-q4km',
		model: 'sealed-smollm2:135m-instruct-q4_K_M',
		blob: '8030f04528538d47bda434f6f0bdf3952c40a58123e4d5e755332f23731a8684',
		inventory: 'dbf797e1c75b7fef1a003984c21903e8aabb77e093eb3727cb9687bc0df49a6a',
	},
})

/**
 * Holds the fresh set's seal: Study's fixtures digest and rubric digest of the `sealed` declaration,
 * and learn's `computeStudySetDigest` over its scenario files and rubric.
 */
export const STUDY_SEALED_SEALS: Readonly<Record<string, string>> = Object.freeze({
	fixtures: 'ec78982dd0b3d6055b6e3dbbcddb9a50b5fd1a10684fd6e90796d739ca2f7770',
	rubric: '569a30c82185ec7f690364ea7dee012f63487d06a8763f61f045aaf694e9bcfe',
	files: 'cc2dd8ea26f78f253af8b60749c1568de824cb1171a3e7b927cda77c205ff35c',
})

/**
 * Reads a sealed set's three digests from its committed files: Study's fixtures digest and rubric
 * digest of its declaration, and learn's `computeStudySetDigest` over its scenario files and rubric.
 * @param naming - The set's naming, whose directory holds its declaration. Default: `STUDY_SEALED_NAMING`
 * @returns The digests, keyed `fixtures`, `rubric`, and `files`.
 */
export async function readStudySealedDigests(
	naming: StudyAgreementNaming = STUDY_SEALED_NAMING,
): Promise<Readonly<Record<string, string>>> {
	const declaration = await readStudyDeclaration(WORKSPACE_ROOT, naming.directory)
	const files = await readStudySetFiles([
		...declaration.definition.scenarios.map((id) => `studies/generation/scenarios/${id}.json`),
		`studies/${naming.directory}/rubric.json`,
	])
	return {
		fixtures: computeStudyFixtureDigest(declaration.definition, declaration.fixtures),
		rubric: hashStudyBytes(encodeStudyJSON(declaration.rubric)),
		files: computeStudySetDigest(toStudySetEntries(files)),
	}
}

/** Holds the seed the `qwen3.5:0.8b-q8_0` set was drawn under, the date it was sealed. */
export const STUDY_QWEN_SEED = 20_261_125

/**
 * Holds each stratum's size in the Qwen3.5 set. A main of 15 reaches the floor of 384 decisive
 * positions at the forward probe's yield, 218 decisive of 256 positions over 8 prompts, so 27 a
 * prompt (the Qwen3.5 forward probe yield recorded at tag `v0.0.1`, `60bd63db`). A reserve of 15 reaches it at 13 a prompt. The
 * long stratum's reserve of 9 reaches it at 16 a prompt, and stops there because each of its
 * prompts holds 1,024 to 1,980 tokens for both sides to read. The digits stratum's reserve of 5
 * reaches it at 20 a prompt: the probe's digits prompt was decisive at all 32 positions, and the
 * digits rule's decimal form has 9 prompts, 5 of them held by preceding sets, so a larger draw
 * rarely avoids them. The non-ASCII stratum is 86 main and 60 reserve, the cap of the preceding
 * fresh set.
 */
export const STUDY_QWEN_SIZES: Readonly<Record<StudyAgreementStratumName, StudyAgreementSize>> =
	Object.freeze({
		prose: { main: 15, reserve: 15 },
		code: { main: 15, reserve: 15 },
		digits: { main: 15, reserve: 5 },
		unicode: { main: 86, reserve: 60 },
		chat: { main: 15, reserve: 15 },
		whitespace: { main: 15, reserve: 15 },
		long: { main: 15, reserve: 9 },
	})

/** Holds the Qwen3.5 set's scenario prefix and study directory. */
export const STUDY_QWEN_NAMING: StudyAgreementNaming = Object.freeze({
	prefix: 'qwen',
	directory: 'qwen',
})

/**
 * Holds the Ollama file the Qwen3.5 set is recorded on: its profile, the model its dedicated store
 * serves, the blob's SHA-256, which Ollama's registry names for `qwen3.5:0.8b-q8_0`, and the model's
 * inventory digest the store creates from that blob.
 */
export const STUDY_QWEN_FILE = Object.freeze({
	profile: 'qwen',
	model: 'sealed-qwen3.5:0.8b-q8_0',
	blob: '889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f',
	inventory: '8e93d41317539f57ea80cb2c02278f830377c624d3d3ae91fd209b9030ad427b',
})

/**
 * Holds the tensor the exponent flip plants its fault in on the Qwen3.5 file: the output matrix of
 * the first block's delta mixer, whose result joins the residual stream with no norm between, so
 * no later norm divides the rescale out of that sum.
 */
export const STUDY_QWEN_TENSOR = 'blk.0.ssm_out.weight'

/**
 * Holds the Qwen3.5 set's seal: Study's fixtures digest and rubric digest of the `qwen`
 * declaration, and learn's `computeStudySetDigest` over its scenario files and rubric.
 */
export const STUDY_QWEN_SEALS: Readonly<Record<string, string>> = Object.freeze({
	fixtures: '0f5ee632015d725968adc190cb4ada1cc325217699298b2fe390117138aac456',
	rubric: 'ac4727cfd8fd1802dc5bb4fac7c2cda4c6ea43ba70c17bc4a4ac8255a4a26f23',
	files: '6ef9a1ae62f817efee9bd8b19694357380ea219ede76c9b27230bf12a3829b76',
})

/**
 * Holds the committed replay of the Qwen3.5 set's recording: its path, the SHA-256 of its committed
 * bytes, and per stratum the decisive positions the reserve rule selects from Ollama's replies alone.
 * The replay is the tracked renderer's text of `collectStudyAgreementRecording` over the 310 sealed
 * results under `tmp/studies/qwen`, one result a scenario, laid out by the formatter, rendered
 * 2026-11-25.
 */
export const STUDY_QWEN_REPLAY: Readonly<{
	readonly path: string
	readonly digest: string
	readonly decisive: Readonly<Record<string, number>>
}> = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'qwen.json'),
	digest: '5cae890615a545cb28445413d821cec334765bf061d00373f95026839c59cd6c',
	decisive: Object.freeze({
		prose: 395,
		code: 388,
		digits: 439,
		unicode: 1594,
		chat: 388,
		whitespace: 415,
		long: 400,
	}),
})

/**
 * Holds learn's forced rows over the Qwen3.5 replay: the committed fixture that keeps them, and the
 * SHA-256 `computeStudyRowsDigest` reads over each arm, recorded 2026-11-25 before any score. The
 * `clean` arm reads the file Ollama loads, over every scenario the reserve rule selects; the
 * `flipped` arm reads a copy with the exponent flipped in every block's scale of
 * `STUDY_QWEN_TENSOR`, over the control subset. Both were computed in the strict mode on 15 Node
 * workers at the limit the `qwen` profile names.
 */
export const STUDY_QWEN_ROWS: Readonly<{
	readonly path: string
	readonly clean: string
	readonly flipped: string
}> = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'qwenRows.json'),
	clean: '719cc0017804d70bf199dbee3c4f49035138364f0999ae81729caf3240e9411c',
	flipped: 'cbb8f8122e307cee4cbc18460bddac443d825f6c924d120d601d1ba5bca9a0f5',
})

/** Holds one arm's forced rows without Ollama's continuations: learn's reads and the scenarios whose read was a harness fault. */
export type StudyQwenArm = Pick<StudyAgreementRows, 'readings' | 'harness'>

/** Holds both arms of the Qwen3.5 rows file. */
export interface StudyQwenRows {
	/** Holds the rows of the file as Ollama loads it. */
	readonly clean: StudyQwenArm
	/** Holds the rows of the copy that carries the exponent flip. */
	readonly flipped: StudyQwenArm
}

/**
 * Parses one arm of the Qwen3.5 rows file: its `readings` as id and read pairs, and its `harness`
 * ids.
 * @param value - The parsed arm.
 * @returns The arm, or undefined when a member is missing, malformed, or undeclared, or an id repeats.
 * @example parseStudyQwenArm({ readings: [], harness: [] })?.readings.size // 0
 */
export function parseStudyQwenArm(value: unknown): StudyQwenArm | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['readings', 'harness']) ||
		!isArray(value.readings) ||
		!isArray(value.harness) ||
		!value.harness.every(isString)
	)
		return undefined
	const readings = value.readings.flatMap((pair) => {
		if (!isArray(pair) || pair.length !== 2) return []
		const [id, reading] = pair
		return isString(id) && isStudyAgreementReading(reading) ? [[id, reading] as const] : []
	})
	const map = new Map(readings)
	return map.size === value.readings.length
		? { readings: map, harness: new Set(value.harness) }
		: undefined
}

/**
 * Parses the Qwen3.5 rows file's JSON text.
 * @param text - The text.
 * @returns Both arms, or undefined when the text is no JSON or an arm does not parse.
 * @example parseStudyQwenRows('{}') // undefined
 */
export function parseStudyQwenRows(text: string): StudyQwenRows | undefined {
	const value = parseJSON(text)
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['version', 'clean', 'flipped']) ||
		value.version !== '1'
	)
		return undefined
	const clean = parseStudyQwenArm(value.clean)
	const flipped = parseStudyQwenArm(value.flipped)
	return clean === undefined || flipped === undefined ? undefined : { clean, flipped }
}

/**
 * Collects every recorded scenario whose prompt learn's tokenizer counts otherwise than Ollama's
 * `prompt_eval_count`, a scenario with no prompt included.
 * @param recording - The recording's continuations and prompts.
 * @param tokenizer - The tokenizer that counts.
 * @returns Each such scenario with learn's count, absent when the recording holds no prompt, and Ollama's, in the continuations' order.
 * @example collectStudyAgreementMiscounts(recording, tokenizer) // [] when every count matches
 */
export function collectStudyAgreementMiscounts(
	recording: Pick<StudyAgreementRecording, 'continuations' | 'prompts'>,
	tokenizer: Pick<TokenizerInterface, 'encode'>,
): ReadonlyArray<{
	readonly scenario: string
	readonly learned: number | undefined
	readonly ollama: number
}> {
	return [...recording.continuations].flatMap(([scenario, continuation]) => {
		const prompt = recording.prompts.get(scenario)
		const learned = prompt === undefined ? undefined : tokenizer.encode(prompt).length
		return learned === continuation.prompt
			? []
			: [{ scenario, learned, ollama: continuation.prompt }]
	})
}

/**
 * Builds the Qwen3.5 set's draw: its seed, sizes, authored lists, naming, control subset, and no
 * consumer conversations, over a `qwen35` base's tokenizer and the template
 * `STUDY_QWEN_TEMPLATE`.
 * @param base - The `qwen35` base whose tokenizer counts; its header alone is read.
 * @param guides - The guides the draw reads.
 * @param exclude - The prompts no pool may hold, those of every preceding set.
 * @returns The draw.
 */
export function buildStudyQwenDraw(
	base: Uint8Array,
	guides: readonly StudyGuide[],
	exclude: readonly string[],
): StudyAgreementDraw {
	return {
		random: seededRandom(STUDY_QWEN_SEED),
		guides,
		tokenizer: learn.createTokenizer(learn.readGGUFHeader(base).metadata),
		template: learn.createChatTemplate({ source: STUDY_QWEN_TEMPLATE }),
		size: STUDY_QWEN_SIZES.prose,
		sizes: STUDY_QWEN_SIZES,
		authored: { unicode: STUDY_QWEN_UNICODE, questions: STUDY_QWEN_QUESTIONS },
		exclude,
		naming: STUDY_QWEN_NAMING,
		consumer: false,
		subset: STUDY_SEALED_SUBSET,
	}
}

/** Holds the seed the `qwen3.5:4b-q4_K_M` set was drawn under, the date it was sealed. */
export const STUDY_QWEN4B_SEED = 20_261_128

/**
 * Holds each input class's share of the `qwen4b` set's one mixed stratum: its main and reserve
 * prompts, 30 main and 10 reserve in all. Two priced trials on the file read 44 decisive positions
 * of 64, 22 a prompt (2026-11-28), so the main alone reaches the floor of 384 decisive positions at
 * 12.8 a prompt and the whole stratum at 9.6. The digits class stops at 4 prompts, so its draw never
 * reaches the digits rule's decimal form, which has 9 prompts, most of them held by preceding sets.
 */
export const STUDY_QWEN4B_SIZES: Readonly<Record<StudyAgreementStratumName, StudyAgreementSize>> =
	Object.freeze({
		prose: { main: 5, reserve: 1 },
		code: { main: 4, reserve: 2 },
		digits: { main: 3, reserve: 1 },
		unicode: { main: 5, reserve: 2 },
		chat: { main: 4, reserve: 2 },
		whitespace: { main: 5, reserve: 1 },
		long: { main: 4, reserve: 1 },
	})

/** Holds the `qwen4b` set's scenario prefix and study directory. */
export const STUDY_QWEN4B_NAMING: StudyAgreementNaming = Object.freeze({
	prefix: 'qwen4b',
	directory: 'qwen4b',
})

/**
 * Holds the Ollama file the `qwen4b` set is recorded on: its profile, the model its dedicated store
 * serves, the blob's SHA-256, which is the model layer Ollama's store holds for
 * `qwen3.5:4b-q4_K_M`, and the model's inventory digest the dedicated store creates from that blob.
 */
export const STUDY_QWEN4B_FILE = Object.freeze({
	profile: 'qwen4b',
	model: 'sealed-qwen3.5:4b-q4_K_M',
	blob: 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50',
	inventory: 'a8edc0cbbad0e52df2e5a0f221176c7d1adbd09715adee76ebdadaf4699b13c3',
})

/**
 * Holds the tensor the exponent flip plants its fault in on the 4B file: the beta projection of the
 * first delta block, whose sigmoid is that block's write gate. The file's `Q8_0` matrices, the only
 * ones the planter reads there, are the delta blocks' alpha and beta projections.
 */
export const STUDY_QWEN4B_TENSOR = 'blk.0.ssm_beta.weight'

/**
 * Holds the `qwen4b` set's seal: Study's fixtures digest and rubric digest of the `qwen4b`
 * declaration, and learn's `computeStudySetDigest` over its scenario files and rubric.
 */
export const STUDY_QWEN4B_SEALS: Readonly<Record<string, string>> = Object.freeze({
	fixtures: '861fe053472bc0da8d3c7b909f9db60ba07e625d270f917b8af0bbc0f131e7bd',
	rubric: '90669f66afc6c453b81c1d830357eeb377b4d837930d515c0b87b90742c13f05',
	files: '4096e80dd461c36c7b458faf7f17e91699abeb152f136b7214368befcab4aa3d',
})

/**
 * Holds the committed replay of the `qwen4b` set's recording: its path, the SHA-256 of its committed
 * bytes, and the decisive positions the reserve rule selects from Ollama's replies alone. The replay
 * is the tracked renderer's text of `collectStudyAgreementRecording` over the sealed results under
 * `tmp/studies/qwen4b`, one result a scenario, laid out by the formatter, rendered 2026-11-28.
 */
export const STUDY_QWEN4B_REPLAY: Readonly<{
	readonly path: string
	readonly digest: string
	readonly decisive: Readonly<Record<string, number>>
}> = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'qwen4b.json'),
	digest: '08af09a5db4eb28725fa380a4b90691b83369340abe16ee22b222d28b4bab326',
	decisive: Object.freeze({ mixed: 641 }),
})

/**
 * Holds learn's forced rows over the `qwen4b` replay: the committed fixture that keeps them, and the
 * SHA-256 `computeStudyRowsDigest` reads over each arm, recorded 2026-11-29 before any score. The
 * `clean` arm reads the file Ollama loads, over every scenario the reserve rule selects; the
 * `flipped` arm reads a copy with the exponent flipped in every block's scale of
 * `STUDY_QWEN4B_TENSOR`, over the control subset. Both were computed in the strict mode on 15 Node
 * workers at the limit the `qwen4b` profile names.
 */
export const STUDY_QWEN4B_ROWS: Readonly<{
	readonly path: string
	readonly clean: string
	readonly flipped: string
}> = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'qwen4bRows.json'),
	clean: '729836a7648cf024a41ebe0051eb337d211467ec454f40bc76b998abd7749914',
	flipped: '3e46a77ce727c4c0a3592d0d963b974ea944923b44aabb31251015e5919b77be',
})

/**
 * Holds what learn's clean rows read at the decisive positions of the `qwen4b` replay, pinned
 * 2026-11-29 after the reading: `settled` of the replay's `decisive.mixed` agree with Ollama's token,
 * and `miss` names the decisive position that does not, by its scenario and its position counted
 * from 0.
 */
export const STUDY_QWEN4B_AGREEMENT: Readonly<{
	readonly settled: number
	readonly miss: Readonly<{ readonly scenario: string; readonly position: number }>
}> = Object.freeze({
	settled: 640,
	miss: Object.freeze({ scenario: 'qwen4b-012', position: 2 }),
})

/**
 * Holds the identity of the `qwen4b` set's replacement control, which the set's seal does not cover:
 * it was declared 2026-11-29, before any run of it, because the exponent flip in
 * `STUDY_QWEN4B_TENSOR` passed. The fault is the compressed files' nibble swap on their `q4_K_M`
 * file, `swapStudyNibbles` over `STUDY_FAULT_REGIONS.nibble`, which swaps the nibbles of the `qs`
 * bytes of every `Q4_K` block, here of the file `STUDY_QWEN4B_FILE.blob` names. `tensors` counts the
 * `Q4_K` tensors, `named` the bytes the swap names, and `changed` those whose value it changes.
 * `digest` is the SHA-256 of the planted file's bytes from `first`, the first named byte, up to
 * `end`, the byte after the last named byte.
 *
 * The condition reads the control subset `criterion` names, learn in the strict mode on 15 Node
 * workers at the limit the `qwen4b` profile names, against the clean rows `STUDY_QWEN4B_ROWS` pins.
 * The control fails, as it must, only if the planted read misses no scenario and faults none, holds
 * the clean read's count of decisive positions, above 0, and agrees at fewer than
 * `STUDY_AGREEMENT_BAR` of them and at fewer than the clean read, which agrees at every one. A
 * replacement that passes ends in a design question, with no third candidate.
 */
export const STUDY_QWEN4B_SWAP: Readonly<{
	readonly criterion: string
	readonly tensors: number
	readonly named: number
	readonly changed: number
	readonly first: number
	readonly end: number
	readonly digest: string
}> = Object.freeze({
	criterion: 'mixed-subset',
	tensors: 176,
	named: 1_583_349_760,
	changed: 1_465_823_635,
	first: 532_450_128,
	end: 2_648_582_976,
	digest: '8b3b53ad66b046c41858c4605815b1f263f1cac66df7171a9ce964d1c8dee5cf',
})

/**
 * Builds the `qwen4b` set's draw: its seed, each class's size, its authored lists, naming, control
 * subset, and no consumer conversations, over a `qwen35` file's tokenizer and the template
 * `STUDY_QWEN_TEMPLATE`.
 * @param metadata - The metadata of the file's header, whose tokenizer counts.
 * @param guides - The guides the draw reads.
 * @param exclude - The prompts no pool may hold, those of every preceding set.
 * @returns The draw.
 */
export function buildStudyQwen4bDraw(
	metadata: learn.GGUFHeader['metadata'],
	guides: readonly StudyGuide[],
	exclude: readonly string[],
): StudyAgreementDraw {
	return {
		random: seededRandom(STUDY_QWEN4B_SEED),
		guides,
		tokenizer: learn.createTokenizer(metadata),
		template: learn.createChatTemplate({ source: STUDY_QWEN_TEMPLATE }),
		size: STUDY_QWEN4B_SIZES.prose,
		sizes: STUDY_QWEN4B_SIZES,
		authored: { unicode: STUDY_QWEN4B_UNICODE, questions: STUDY_QWEN4B_QUESTIONS },
		exclude,
		naming: STUDY_QWEN4B_NAMING,
		consumer: false,
		subset: STUDY_SEALED_SUBSET,
	}
}

/**
 * Describes the committed replay of one fresh-set recording: where it sits, the digests that pin it
 * and learn's rows over it, and the decisive positions each stratum holds in it.
 */
export interface StudyCompressedReplay {
	/** Holds the replay's path. */
	readonly path: string
	/** Holds the SHA-256 of the replay's committed bytes. */
	readonly digest: string
	/** Holds the id of the sealed result the replay was rendered from. */
	readonly result: string
	/** Holds the SHA-256 `computeStudyRowsDigest` reads over learn's rows, recorded before any score. */
	readonly rows: string
	/** Holds, per stratum, the decisive positions the reserve rule selects from Ollama's replies alone. */
	readonly decisive: Readonly<Record<string, number>>
}

/**
 * Holds the committed replays of the fresh set's three recordings, by file: each is the tracked
 * renderer's text of the sealed result (`tmp/studies/sealed-135m-<file>`, 282 scenarios), laid out
 * by the formatter, rendered 2026-11-22.
 */
export const STUDY_COMPRESSED_REPLAYS: Readonly<Record<string, StudyCompressedReplay>> =
	Object.freeze({
		q8: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'compressedQ8.json'),
			digest: 'eba30abd5c8975778f3e32019b14c4f15235254470ab9ad57525d62345001ccc',
			result: '72f73199-bc57-4bdc-b41d-2b9ae731a4bd',
			rows: 'cd1fc64945954a746fe8a8363bf23f3dead902ceacb628abb87cfa12524bc802',
			decisive: {
				prose: 392,
				code: 436,
				digits: 400,
				unicode: 663,
				chat: 392,
				whitespace: 461,
				long: 403,
			},
		},
		q6k: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'compressedQ6K.json'),
			digest: '0cc2934b20d2a6918fdd9112e0a87a0ce819bc4b50a6cbb52af9c6dcb5cfd926',
			result: '42adfeab-cb31-4861-bd04-25c4a9907c72',
			rows: '12514c3d1d11838752aa1901d84610f6425d9ada89fbb1750464654b62692787',
			decisive: {
				prose: 390,
				code: 429,
				digits: 402,
				unicode: 608,
				chat: 395,
				whitespace: 445,
				long: 396,
			},
		},
		q4km: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'compressedQ4KM.json'),
			digest: 'f0c13e8d4d2339003eadc82277fc3bb1e14a1babeaef23f3eaeda529b2364035',
			result: '0b709ecd-0b53-43da-b595-ffa6977c443f',
			rows: '1cb2904af51426b812f567e3b6102e8d6d9f33f60cf26cf69de40a70f2b5c737',
			decisive: {
				prose: 432,
				code: 428,
				digits: 393,
				unicode: 622,
				chat: 388,
				whitespace: 515,
				long: 392,
			},
		},
	})

/**
 * Computes the SHA-256 of learn's rows over a recording: each scenario's read in id order, then the
 * scenarios whose read was a harness fault.
 * @param rows - The rows a reader collected; Ollama's continuations are pinned by the replay's digest.
 * @returns The digest in lowercase hexadecimal.
 * @example computeStudyRowsDigest({ readings: new Map(), harness: new Set() }).length // 64
 */
export function computeStudyRowsDigest(
	rows: Pick<StudyAgreementRows, 'readings' | 'harness'>,
): string {
	return hashStudyBytes(
		JSON.stringify({
			readings: [...rows.readings].toSorted(([left], [right]) => left.localeCompare(right)),
			harness: [...rows.harness].toSorted(),
		}),
	)
}

/**
 * Describes one committed rows file of the fidelity reading: where it sits, and the SHA-256
 * `computeStudyRowsDigest` reads over each of its arms, recorded when the rows were generated and
 * before any score was read. Its `clean` arm reads every scenario the reserve rule selects; its
 * `flipped` arm reads the copy that carries the exponent flip `flipStudyScales` plants, over the
 * control subset.
 */
export interface StudyFidelityArm {
	/** Holds the rows file's path. */
	readonly path: string
	/** Holds the digest of the `clean` arm. */
	readonly clean: string
	/** Holds the digest of the `flipped` arm. */
	readonly flipped: string
}

/** Holds one stratum's agreement reading, as `computeStudyAgreementStratum` counts it. */
export interface StudyFidelityStratum {
	/** Counts the decisive positions that agree. */
	readonly settled: number
	/** Counts the decisive positions read. */
	readonly decisive: number
	/** Counts every position that agrees. */
	readonly agreed: number
	/** Counts every position read. */
	readonly positions: number
}

/** Holds learn's top five choices on the quantized arm at one position where its pick lies outside Ollama's five alternatives by bytes. */
export interface StudyFidelityRank {
	/** Holds the scenario's id. */
	readonly scenario: string
	/** Holds the position in the continuation's clean prefix. */
	readonly position: number
	/** Holds learn's five best ids there, its pick first. */
	readonly ranked: readonly number[]
}

/**
 * Describes the AVX2 arm of one compressed file: learn's strict picks over the scenarios that hold
 * item 3's flagged positions, with llama.cpp `b12177`'s AVX2 `Q8_0` activation rounding applied to
 * both of learn's quantizers by temporary mutation, and the figures read against the quantized arm.
 */
export interface StudyFidelityRounding {
	/** Holds the arm's rows file, one `{ readings, harness }` arm. */
	readonly path: string
	/** Holds the SHA-256 `computeStudyRowsDigest` reads over the arm. */
	readonly digest: string
	/** Holds item 3's flagged positions in these scenarios: the outside picks and the margins past 0.5 nat. */
	readonly flagged: ReadonlyArray<{ readonly scenario: string; readonly position: number }>
	/** Counts the flagged positions whose pick the AVX2 arm changes. */
	readonly moved: number
	/** Counts the clean positions of these scenarios whose pick the AVX2 arm changes. */
	readonly changed: number
	/** Counts those changes onto Ollama's token. */
	readonly toward: number
	/** Counts those changes off Ollama's token. */
	readonly away: number
}

/**
 * Describes the fidelity reading of one SmolLM2-135M-Instruct compressed file: learn's rows on the
 * file as Ollama wrote it and on the same file with every tensor decoded to F32, and the figures
 * read from those committed rows.
 */
export interface StudyFidelityFile {
	/** Holds the quantized arm's rows: learn's strict reading of Ollama's file. */
	readonly quantized: StudyFidelityArm
	/** Holds the decoded arm's rows: the same reading through the F32 kernel over the decoded tensors. */
	readonly decoded: StudyFidelityArm
	/** Counts the clean positions where the two arms pick differently. */
	readonly differences: number
	/** Counts those differences where the decoded arm agrees with Ollama and the quantized arm does not. */
	readonly mended: number
	/** Counts those differences where the quantized arm agrees with Ollama and the decoded arm does not. */
	readonly broken: number
	/** Counts those differences at decisive positions. */
	readonly decisive: number
	/** Holds the decoded arm's agreement with Ollama, per stratum in `STUDY_AGREEMENT_STRATA` order. */
	readonly agreement: readonly StudyFidelityStratum[]
	/** Holds learn's top five at each quantized-arm pick outside Ollama's alternatives by bytes. */
	readonly ranks: readonly StudyFidelityRank[]
	/** Counts the quantized arm's picks still outside Ollama's alternatives under the zero-byte match. */
	readonly outside: number
	/** Holds the AVX2 arm over the scenarios that hold item 3's flagged positions. */
	readonly rounding: StudyFidelityRounding
}

/**
 * Holds the fidelity reading of the three SmolLM2-135M-Instruct compressed files, by file. The
 * quantized arm's `clean` digest equals the `rows` digest item 3 recorded in
 * `STUDY_COMPRESSED_REPLAYS`. Both arms were read in the strict mode on 15 Node workers at the
 * limit each sealed profile names, by stratum in ordinary tickets joined by scenario id, on
 * 2026-11-29 (`s2-rounding`). The `ranks` were read on the quantized arm over the scenarios that
 * hold item 3's 13 outside picks, before the zero-byte match counted them again, and the `rounding`
 * arm over the same scenarios under a temporary mutation that `mutate.ts` restored and proved.
 */
export const STUDY_FIDELITY_FILES: Readonly<Record<string, StudyFidelityFile>> = Object.freeze({
	q8: {
		quantized: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'quantizedQ8.json'),
			clean: 'cd1fc64945954a746fe8a8363bf23f3dead902ceacb628abb87cfa12524bc802',
			flipped: '278ea692cbc5afe469f9d2308501d2c3036eb30bc37cbe1919dafa7fa95ec959',
		},
		decoded: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'fidelityQ8.json'),
			clean: 'c82d3205b17bdea231411346852deb3f636dc8596888fefa2ec87440d81dd092',
			flipped: 'e16a3c45f36c7e88e33298e528e1673e21e8b68e7d16e477a4fdc2e05a266513',
		},
		differences: 120,
		mended: 69,
		broken: 49,
		decisive: 0,
		agreement: [
			{ settled: 392, decisive: 392, agreed: 775, positions: 800 },
			{ settled: 436, decisive: 436, agreed: 579, positions: 593 },
			{ settled: 400, decisive: 400, agreed: 502, positions: 512 },
			{ settled: 663, decisive: 663, agreed: 1165, positions: 1210 },
			{ settled: 392, decisive: 392, agreed: 639, positions: 656 },
			{ settled: 461, decisive: 461, agreed: 559, positions: 565 },
			{ settled: 403, decisive: 403, agreed: 544, positions: 555 },
		],
		ranks: [{ scenario: 'sealed-055', position: 0, ranked: [420, 5549, 297, 47316, 267] }],
		outside: 1,
		rounding: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'roundingQ8.json'),
			digest: '6df17eaafb8d70a1a9c1ce63537927fc3124ae8614dde050ba29585587e8b9a4',
			flagged: [{ scenario: 'sealed-055', position: 0 }],
			moved: 1,
			changed: 2,
			toward: 1,
			away: 0,
		},
	},
	q6k: {
		quantized: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'quantizedQ6K.json'),
			clean: '12514c3d1d11838752aa1901d84610f6425d9ada89fbb1750464654b62692787',
			flipped: '74cc83784966c2fc1c746f6b63ad6d95932d82836738f2e1dedbb7fadbdf64e4',
		},
		decoded: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'fidelityQ6K.json'),
			clean: 'f8c7594cbd000198f9ee3ca9c62a8f3c418ce22505bdf95dded124022e49e25a',
			flipped: 'dd45da18e02888c6ae985dadce159335ebc8b966307bdee61f619e33fccaf71b',
		},
		differences: 156,
		mended: 81,
		broken: 68,
		decisive: 0,
		agreement: [
			{ settled: 390, decisive: 390, agreed: 683, positions: 704 },
			{ settled: 429, decisive: 429, agreed: 571, positions: 578 },
			{ settled: 402, decisive: 402, agreed: 502, positions: 512 },
			{ settled: 608, decisive: 608, agreed: 1097, positions: 1168 },
			{ settled: 395, decisive: 395, agreed: 612, positions: 634 },
			{ settled: 445, decisive: 445, agreed: 532, positions: 544 },
			{ settled: 396, decisive: 396, agreed: 554, positions: 572 },
		],
		ranks: [
			{ scenario: 'sealed-187', position: 1, ranked: [5549, 329, 310, 262, 1917] },
			{ scenario: 'sealed-221', position: 0, ranked: [14787, 27819, 16936, 163, 10805] },
			{ scenario: 'sealed-224', position: 0, ranked: [5470, 216, 21986, 38106, 21985] },
			{ scenario: 'sealed-229', position: 3, ranked: [2, 198, 15107, 907, 13138] },
		],
		outside: 3,
		rounding: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'roundingQ6K.json'),
			digest: '0716270e5cb3ccc88a8b1cc3d5a539967e88a0252642a728cd3af1287dba11b6',
			flagged: [
				{ scenario: 'sealed-157', position: 4 },
				{ scenario: 'sealed-187', position: 1 },
				{ scenario: 'sealed-221', position: 0 },
				{ scenario: 'sealed-224', position: 0 },
				{ scenario: 'sealed-229', position: 3 },
			],
			moved: 1,
			changed: 5,
			toward: 4,
			away: 1,
		},
	},
	q4km: {
		quantized: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'quantizedQ4KM.json'),
			clean: '1cb2904af51426b812f567e3b6102e8d6d9f33f60cf26cf69de40a70f2b5c737',
			flipped: '4c6d2c2af8ce9fe22f9ab9973012db267785a6fbd96a0f0a48ff093ad96a2bc9',
		},
		decoded: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'fidelityQ4KM.json'),
			clean: '43e0f2b6f90e5e47a989f637db0055362703fa9ce4fe196a2a8d640d25cee79a',
			flipped: 'dc541812ab8714bbed2d8134256dcd7690623744804fd94179f36cfacbf20df5',
		},
		differences: 145,
		mended: 72,
		broken: 56,
		decisive: 0,
		agreement: [
			{ settled: 432, decisive: 432, agreed: 682, positions: 704 },
			{ settled: 428, decisive: 428, agreed: 578, positions: 593 },
			{ settled: 393, decisive: 393, agreed: 478, positions: 480 },
			{ settled: 622, decisive: 622, agreed: 1119, positions: 1193 },
			{ settled: 388, decisive: 388, agreed: 580, positions: 602 },
			{ settled: 515, decisive: 515, agreed: 583, positions: 586 },
			{ settled: 392, decisive: 392, agreed: 530, positions: 542 },
		],
		ranks: [
			{ scenario: 'sealed-056', position: 27, ranked: [40, 35, 39, 38, 41] },
			{ scenario: 'sealed-066', position: 5, ranked: [2, 198, 669, 378, 1216] },
			{ scenario: 'sealed-109', position: 12, ranked: [16775, 99, 305, 2016, 12297] },
			{ scenario: 'sealed-158', position: 0, ranked: [144, 501, 18811, 304, 1892] },
			{ scenario: 'sealed-199', position: 25, ranked: [5549, 4132, 7314, 13035, 421] },
			{ scenario: 'sealed-218', position: 14, ranked: [5470, 21985, 21986, 216, 40275] },
			{ scenario: 'sealed-229', position: 3, ranked: [15107, 198, 2, 13138, 3717] },
			{ scenario: 'sealed-240', position: 3, ranked: [143, 391, 15486, 30, 5415] },
		],
		outside: 5,
		rounding: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'roundingQ4KM.json'),
			digest: 'a7706df72d990301ed7ab0e2db6d13ea2c297f36494e127371b40463bba24e6f',
			flagged: [
				{ scenario: 'sealed-056', position: 27 },
				{ scenario: 'sealed-066', position: 5 },
				{ scenario: 'sealed-109', position: 12 },
				{ scenario: 'sealed-135', position: 19 },
				{ scenario: 'sealed-158', position: 0 },
				{ scenario: 'sealed-199', position: 25 },
				{ scenario: 'sealed-218', position: 14 },
				{ scenario: 'sealed-229', position: 3 },
				{ scenario: 'sealed-240', position: 3 },
			],
			moved: 7,
			changed: 17,
			toward: 12,
			away: 5,
		},
	},
})

/** Holds the tensor the exponent flip plants its fault in. */
export const STUDY_FAULT_TENSOR = 'blk.0.attn_q.weight'

/**
 * Holds the region of each block a nibble fault swaps: the `qs` bytes of a `Q4_K` block, and the
 * `ql` bytes of a `Q6_K` block.
 */
export const STUDY_FAULT_REGIONS: Readonly<{
	readonly nibble: StudyFaultRegion
	readonly ql: StudyFaultRegion
}> = Object.freeze({
	nibble: Object.freeze({ format: 'Q4_K', offset: 16, length: 128 }),
	ql: Object.freeze({ format: 'Q6_K', offset: 0, length: 128 }),
})

/** Names the bytes of each block of a format that a nibble fault swaps. */
export interface StudyFaultRegion {
	/** Holds the format whose blocks carry the region. */
	readonly format: 'Q4_K' | 'Q6_K'
	/** Holds the region's byte offset in a block. */
	readonly offset: number
	/** Holds the region's length in bytes. */
	readonly length: number
}

/** Holds a faulted copy of a file's bytes, and which bytes the fault names. */
export interface StudyPlantedFault {
	/** Holds the copy, whose named bytes hold the fault's rule applied to the file's. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds 1 at each byte the fault names and 0 elsewhere. */
	readonly mask: Uint8Array<ArrayBuffer>
	/** Holds how many bytes the fault names. */
	readonly named: number
}

/**
 * Flips bit 14 of a half-precision scale's high byte, an exponent bit.
 * @param value - The scale's high byte.
 * @returns The byte with bit 6 flipped.
 * @example flipStudyByte(0x3c) // 0x7c
 */
export function flipStudyByte(value: number): number {
	return value ^ 0x40
}

/**
 * Swaps a byte's two nibbles.
 * @param value - The byte.
 * @returns The byte with its high and low nibbles exchanged.
 * @example swapStudyByte(0x1f) // 0xf1
 */
export function swapStudyByte(value: number): number {
	return ((value & 0x0f) << 4) | (value >> 4)
}

/**
 * Builds a copy of a file with the exponent flipped in every block's scale of a tensor, which must
 * be `Q8_0` or `Q5_0`.
 * @param bytes - The file's bytes; they stay unchanged.
 * @param header - The file's header.
 * @param name - The tensor's name. Default: `STUDY_FAULT_TENSOR`
 * @returns The faulted copy and the bytes it names.
 * @throws Thrown when the tensor is absent or in another format, a flipped scale is not finite, or a flipped block decodes to its old values.
 * @example flipStudyScales(bytes, readGGUFHeader(bytes)).named // 10368
 */
export function flipStudyScales(
	bytes: Uint8Array,
	header: learn.GGUFHeader,
	name: string = STUDY_FAULT_TENSOR,
): StudyPlantedFault {
	const tensor = header.tensors.find((entry) => entry.name === name)
	if (tensor === undefined || (tensor.format !== 'Q8_0' && tensor.format !== 'Q5_0'))
		throw new Error(`${name} is absent or neither Q8_0 nor Q5_0`)
	const geometry = learn.GGUF_BLOCKS[tensor.format]
	const blocks =
		tensor.dimensions.reduce((product, extent) => product * extent, 1) / geometry.elements
	const starts = Array.from(
		{ length: blocks },
		(_, block) => header.offset + tensor.offset + block * geometry.bytes,
	)
	const copy = flipScales(bytes, starts, 14)
	const mask = new Uint8Array(bytes.length)
	for (const start of starts) mask[start + 1] = 1
	const scales = starts.map((start) =>
		learn.widenHalf((copy[start] ?? 0) | ((copy[start + 1] ?? 0) << 8)),
	)
	if (!scales.every((scale) => Number.isFinite(scale)))
		throw new Error(`A flipped scale of ${name} is not finite`)
	const unchanged = starts.filter((start) => {
		const before = learn.widenTensor(bytes.subarray(start, start + geometry.bytes), tensor.format)
		const after = learn.widenTensor(copy.subarray(start, start + geometry.bytes), tensor.format)
		return before.every((value, index) => value === after[index])
	})
	if (unchanged.length > 0)
		throw new Error(`${unchanged.length} flipped blocks of ${name} decode to their old values`)
	return { bytes: copy, mask, named: blocks }
}

/**
 * Builds a copy of a file with the two nibbles of each byte of a region swapped, in every block of
 * every tensor of the region's format.
 * @param bytes - The file's bytes; they stay unchanged.
 * @param header - The file's header.
 * @param region - The region of each block to swap.
 * @returns The faulted copy and the bytes it names.
 * @throws Thrown when the file holds no tensor of the region's format.
 * @example swapStudyNibbles(bytes, readGGUFHeader(bytes), STUDY_FAULT_REGIONS.nibble).named // 128 per block
 */
export function swapStudyNibbles(
	bytes: Uint8Array,
	header: learn.GGUFHeader,
	region: StudyFaultRegion,
): StudyPlantedFault {
	const tensors = header.tensors.filter((tensor) => tensor.format === region.format)
	if (tensors.length === 0) throw new Error(`The file holds no ${region.format} tensor`)
	const geometry = learn.GGUF_BLOCKS[region.format]
	const copy = new Uint8Array(bytes)
	const mask = new Uint8Array(bytes.length)
	for (const tensor of tensors) {
		const blocks =
			tensor.dimensions.reduce((product, extent) => product * extent, 1) / geometry.elements
		for (let block = 0; block < blocks; block++) {
			const base = header.offset + tensor.offset + block * geometry.bytes + region.offset
			copy.set(bytes.subarray(base, base + region.length).map(swapStudyByte), base)
			mask.fill(1, base, base + region.length)
		}
	}
	return {
		bytes: copy,
		mask,
		named: mask.reduce((count, value) => count + value, 0),
	}
}

/**
 * Scans a faulted copy against its source: each named byte must hold the rule's value of its
 * source byte, and every other byte its source value.
 * @param before - The file's bytes.
 * @param fault - The faulted copy and its mask.
 * @param rule - The byte rule the fault applies.
 * @returns Whether the copy is exact, and how many bytes differ from the source.
 * @example scanStudyFault(bytes, flipped, flipStudyByte).exact // true
 */
export function scanStudyFault(
	before: Uint8Array,
	fault: StudyPlantedFault,
	rule: (value: number) => number,
): { readonly exact: boolean; readonly changed: number } {
	return {
		exact:
			before.length === fault.bytes.length &&
			fault.bytes.every(
				(value, at) => value === (fault.mask[at] === 1 ? rule(before[at] ?? 0) : before[at]),
			),
		changed: fault.bytes.reduce((count, value, at) => count + (value === before[at] ? 0 : 1), 0),
	}
}

/** Names one planted file fault: how it plants itself in a file's bytes and the byte rule it applies. */
export interface StudyCompressedFault {
	/** Holds the fault's name: `scale`, `nibble`, or `ql`. */
	readonly name: string
	/** Builds the faulted copy of a file. */
	readonly plant: (bytes: Uint8Array, header: learn.GGUFHeader) => StudyPlantedFault
	/** Holds the rule each named byte takes. */
	readonly rule: (value: number) => number
}

/**
 * Holds the file faults each of the three files is read with: the exponent flip in every block's
 * scale of `blk.0.attn_q.weight` on all three, the nibble swap on the `q4_K_M` file, and the `ql`
 * nibble swap on the `q6_K` file.
 */
export const STUDY_COMPRESSED_FAULTS: Readonly<Record<string, readonly StudyCompressedFault[]>> =
	Object.freeze({
		q8: [{ name: 'scale', plant: flipStudyScales, rule: flipStudyByte }],
		q6k: [
			{ name: 'scale', plant: flipStudyScales, rule: flipStudyByte },
			{
				name: 'ql',
				plant: (bytes, header) => swapStudyNibbles(bytes, header, STUDY_FAULT_REGIONS.ql),
				rule: swapStudyByte,
			},
		],
		q4km: [
			{ name: 'scale', plant: flipStudyScales, rule: flipStudyByte },
			{
				name: 'nibble',
				plant: (bytes, header) => swapStudyNibbles(bytes, header, STUDY_FAULT_REGIONS.nibble),
				rule: swapStudyByte,
			},
		],
	})

/** Holds the generation the 16-token reading runs: a raw prompt, greedy, capped at 16 tokens. */
export const STUDY_COMPRESSED_GENERATION: GenerationCase = Object.freeze({
	name: 'sixteen greedy tokens from a raw prompt',
	prompt: 'Once upon a time, in a small village by the sea,',
	context: 128,
	limit: 16,
	tokens: [],
	reason: 'limit',
})

/**
 * Computes each stratum's agreement over rows, by the criterion of one kind the replay names for it.
 * @param criteria - The replay's criteria.
 * @param name - The criterion's suffix after the stratum: `bar`, `shifted`, `subset`, or `subset-shifted`.
 * @param rows - The continuations and learn's reads.
 * @returns One reading per stratum that has such a `learn` criterion, in stratum order.
 * @example computeStudyAgreementStrata(criteria, 'bar', rows).map((reading) => reading.stratum)
 */
export function computeStudyAgreementStrata(
	criteria: readonly StudyAgreementCriterion[],
	name: string,
	rows: StudyAgreementRows,
): readonly StudyAgreementStratum[] {
	return STUDY_AGREEMENT_STRATA.flatMap((stratum) => {
		const criterion = criteria.find(
			(entry) => entry.goal === 'learn' && entry.id === `${stratum}-${name}`,
		)
		return criterion === undefined
			? []
			: [
					computeStudyAgreementStratum(
						criterion.assertion,
						rows.continuations,
						rows.readings,
						rows.harness,
					),
				]
	})
}

/** Describes one position where learn's pick differs from Ollama's token. */
export interface StudyAgreementMiss {
	/** Holds the scenario's id. */
	readonly scenario: string
	/** Holds the position in the continuation's clean prefix. */
	readonly position: number
	/** If `true`, Ollama's top two separate by the decisive margin there; if `false`, they do not. */
	readonly decisive: boolean
	/** Holds Ollama's top-1 log-probability minus its log-probability of learn's pick; absent when learn's pick is outside Ollama's alternatives. */
	readonly margin?: number
}

/**
 * Collects every position of a stratum's selected scenarios where learn's pick differs from
 * Ollama's token, with Ollama's margin to learn's pick.
 * @param criterion - The stratum's criterion, whose reserve rule selects the scenarios.
 * @param rows - The continuations and learn's reads.
 * @param tokenizer - The tokenizer that gives each of learn's ids its bytes.
 * @returns The misses, in scenario and position order.
 * @example collectStudyAgreementMisses(criterion, rows, tokenizer)[0]?.margin // 0.31
 */
export function collectStudyAgreementMisses(
	criterion: StudyAgreementCriterion,
	rows: StudyAgreementRows,
	tokenizer: Pick<TokenizerInterface, 'bytes'>,
): readonly StudyAgreementMiss[] {
	const { scenarios } = selectStudyAgreementScenarios(criterion.assertion, rows.continuations)
	return scenarios.flatMap((scenario) => {
		const entries = readStudyAgreementClean(rows.continuations.get(scenario))
		const reading = rows.readings.get(scenario)
		return (reading?.tokens ?? []).flatMap((token, position) => {
			const pick = reading?.picks[position]
			const entry = entries[position]
			if (pick === undefined || entry === undefined || pick === token) return []
			const key = renderStudyAgreementKey(tokenizer.bytes(pick))
			const found = entry.top.find((choice) => renderStudyAgreementKey(choice.bytes) === key)
			const [first] = entry.top
			return [
				{
					scenario,
					position,
					decisive: matchesStudyAgreementDecisive(entry),
					...(first === undefined || found === undefined
						? {}
						: { margin: first.logprob - found.logprob }),
				},
			]
		})
	})
}

/**
 * Reads the prompt each scenario file of a prefix holds, in file-name order.
 * @param prefix - The scenario prefix, such as `agreement`.
 * @returns Each scenario's id and its first goal's prompt.
 */
export async function readStudyPrompts(
	prefix: string,
): Promise<ReadonlyArray<{ readonly id: string; readonly prompt: string }>> {
	const directory = join(WORKSPACE_ROOT, 'studies', 'generation', 'scenarios')
	const names = (await readdir(directory))
		.filter((name) => name.startsWith(`${prefix}-`))
		.toSorted()
	return Promise.all(
		names.map(async (name) => {
			const value = parseJSON(await readFile(join(directory, name), 'utf8'))
			const goals = isRecord(value) && Array.isArray(value.goals) ? value.goals : []
			const input = isRecord(goals[0]) ? goals[0].input : undefined
			return {
				id: name.slice(0, -'.json'.length),
				prompt: isRecord(input) && isString(input.prompt) ? input.prompt : '',
			}
		}),
	)
}

/**
 * Builds the fresh set's draw: its seed, sizes, authored lists, naming, control subset, and no
 * consumer conversations, over an imported base's tokenizer and template.
 * @param base - The imported base whose tokenizer counts and whose template renders.
 * @param guides - The guides the draw reads.
 * @param exclude - The prompts no pool may hold, item 2's.
 * @returns The draw.
 */
export function buildStudySealedDraw(
	base: Uint8Array,
	guides: readonly StudyGuide[],
	exclude: readonly string[],
): StudyAgreementDraw {
	return {
		...buildStudyAgreementDraw(STUDY_SEALED_SEED, base, guides),
		size: STUDY_SEALED_SIZES.prose,
		sizes: STUDY_SEALED_SIZES,
		authored: { unicode: STUDY_SEALED_UNICODE, questions: STUDY_SEALED_QUESTIONS },
		exclude,
		naming: STUDY_SEALED_NAMING,
		consumer: false,
		subset: STUDY_SEALED_SUBSET,
	}
}

/** Holds the fleet guides scaffold installs, which the set's prose, code, whitespace, and long strata draw from. */
export const STUDY_GUIDES_ROOT = join(
	WORKSPACE_ROOT,
	'node_modules',
	'@orkestrel',
	'scaffold',
	'dist',
	'host',
	'guides',
)

/** Holds the dedicated origin the live preparation serves on, which item 2's profiles name. */
export const STUDY_OLLAMA_URL = 'http://127.0.0.1:11436'

/** Holds the Ollama protocol fixture the dedicated-daemon proofs start as their daemon's entry. */
export const STUDY_OLLAMA_FIXTURE = join(
	WORKSPACE_ROOT,
	'tests',
	'studies',
	'fixtures',
	'ollama.ts',
)

/**
 * Reads the Ollama binary the live preparation runs, from the `STUDY_OLLAMA` environment variable.
 * @returns The binary's path.
 * @throws Thrown when `STUDY_OLLAMA` is unset or names no file.
 */
export function readStudyOllamaExecutable(): string {
	const path = process.env.STUDY_OLLAMA
	if (path === undefined || !existsSync(path))
		throw new Error(
			`Set STUDY_OLLAMA to the path of the Ollama binary the live preparation runs; it reads ${JSON.stringify(path)}`,
		)
	return path
}

/** Holds the git-ignored file the live preparation writes learn's SmolLM2-135M-Instruct import to. */
export const STUDY_IMPORT_PATH = join(
	WORKSPACE_ROOT,
	'tmp',
	'studies',
	'imports',
	'smollm2-135m-instruct.gguf',
)

/**
 * Reads the Markdown guides in a directory, each with its name and text.
 * @param directory - The guides' directory. Default: `STUDY_GUIDES_ROOT`
 * @returns The guides, in the directory's listing order.
 */
export async function readStudyGuides(
	directory: string = STUDY_GUIDES_ROOT,
): Promise<readonly StudyGuide[]> {
	const names = (await readdir(directory)).filter((name) => name.endsWith('.md'))
	return Promise.all(
		names.map(async (name) => ({ name, text: await readFile(join(directory, name), 'utf8') })),
	)
}

/**
 * Reads the committed guides from their fixture, after checking its bytes against their pinned digest.
 * @param path - The fixture's path. Default: `STUDY_GUIDES_FIXTURE`
 * @returns The guides, in name order.
 * @throws Thrown when the file's SHA-256 differs from `STUDY_GUIDES_DIGEST`, or its rows are no guides.
 */
export async function readStudyGuideFixture(
	path: string = STUDY_GUIDES_FIXTURE,
): Promise<readonly StudyGuide[]> {
	const bytes = await readFile(path)
	if (hashStudyBytes(bytes) !== STUDY_GUIDES_DIGEST)
		throw new Error(`${path} differs from the committed guides' pinned digest`)
	const rows = parseJSON(gunzipSync(bytes).toString('utf8'))
	if (!arrayOf(recordOf({ name: isString, text: isString }))(rows))
		throw new Error(`${path} holds no guide rows`)
	return rows
}

/**
 * Imports the pinned SmolLM2-135M-Instruct checkpoint with its `tokenizer_config.json`, the base
 * every Instruct reading loads.
 * @returns The base's bytes.
 * @throws Thrown when the import's SHA-256 differs from `INSTRUCT_BASE_DIGEST`.
 */
export async function importStudyInstruct(): Promise<Uint8Array<ArrayBuffer>> {
	const files = await readCheckpointFiles(INSTRUCT_ROOT)
	const bytes = learn.importBase(files.weights, files.tokenizer, files.config, files.settings)
	if (hashStudyBytes(bytes) !== INSTRUCT_BASE_DIGEST)
		throw new Error('The SmolLM2-135M-Instruct import differs from its pinned digest')
	return bytes
}

/**
 * Builds a set's draw over the guides it is given, with the tokenizer and chat template of an
 * imported base.
 * @param seed - The draw's seed.
 * @param base - The imported base whose tokenizer counts and whose template renders.
 * @param guides - The guides the draw reads.
 * @returns The draw, at item 2's size.
 */
export function buildStudyAgreementDraw(
	seed: number,
	base: Uint8Array,
	guides: readonly StudyGuide[],
): StudyAgreementDraw {
	const tokenizer = learn.createTokenizer(learn.readGGUFHeader(base).metadata)
	return {
		random: seededRandom(seed),
		guides,
		tokenizer,
		template: learn.createChatTemplate({
			source: tokenizer.template ?? '',
			...(tokenizer.begin === undefined ? {} : { bosToken: tokenizer.decode([tokenizer.begin]) }),
			...(tokenizer.end === undefined ? {} : { eosToken: tokenizer.decode([tokenizer.end]) }),
		}),
		size: STUDY_AGREEMENT_SIZE,
	}
}

/**
 * Projects read set files to strict `{ path, bytes }` entries with exact `Uint8Array` views for
 * `@orkestrel/study/server`'s `computeStudySetDigest`.
 *
 * @param files - Set files returned by `readStudySetFiles`
 * @returns Entries carrying only `path` and `bytes`
 */
export function toStudySetEntries(
	files: ReadonlyArray<{ readonly path: string; readonly bytes: Uint8Array }>,
): ReadonlyArray<{ readonly path: string; readonly bytes: Uint8Array }> {
	return files.map(({ path, bytes }) => ({
		path,
		bytes: new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength),
	}))
}

/**
 * Reads committed files by their slash-separated paths from the workspace root, as bytes and as parsed JSON.
 * @param paths - The files' paths.
 * @returns Each file's path, bytes, and parsed value, in order.
 */
export async function readStudySetFiles(
	paths: readonly string[],
): Promise<
	ReadonlyArray<{ readonly path: string; readonly bytes: Uint8Array; readonly value: unknown }>
> {
	return Promise.all(
		paths.map(async (path) => {
			const bytes = await readFile(join(WORKSPACE_ROOT, path))
			return { path, bytes, value: parseJSON(bytes.toString('utf8')) }
		}),
	)
}

/**
 * Holds `@orkestrel/*` dependencies omitted from the tracked profiles' `roots` (`@orkestrel/agent`
 * and hoisted or nested `@orkestrel/console`); the loader proof admits each root present on disk.
 */
export const STUDY_NESTED_ROOTS: readonly string[] = Object.freeze([
	'node_modules/@orkestrel/console',
	'node_modules/@orkestrel/ollama/node_modules/@orkestrel/agent',
	'node_modules/@orkestrel/study/node_modules/@orkestrel/agent',
	'node_modules/@orkestrel/study/node_modules/@orkestrel/console',
])

/**
 * Loads a bundle's adapter code through Study's own artifact loader, built as `study check` and
 * `study execute` build it: no built entries, the bundle as the consumer source with its
 * `index.ts` entry, the Study package that owns the executable as the trusted instrument, and the
 * 135M profile's roots with each present `STUDY_NESTED_ROOTS` copy.
 * @param source - The bundle directory.
 * @returns The adapter entry's module namespace.
 * @throws Thrown when the loader refuses the adapter code, as Study refuses an import of a loader builtin.
 */
export async function loadStudyAdapter(source: string): Promise<unknown> {
	const profile = await readStudyProfile('smollm2-135m')
	const instrument = resolveStudyInstrument(
		join(WORKSPACE_ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js'),
	)
	const roots = [
		...profile.roots,
		...STUDY_NESTED_ROOTS.filter((root) => existsSync(join(WORKSPACE_ROOT, root))),
	].map((root) => join(WORKSPACE_ROOT, root))
	const entry = join(source, 'index.ts')
	const loader = new ArtifactLoader({
		entries: [],
		roots: [...new Set([...roots, instrument])],
		source: { root: source, entry },
		instrument,
	})
	loader.inspect()
	return loader.load(entry)
}

/**
 * Reads a profile under `studies/generation/profiles` by its name.
 * @param name - The profile's name.
 * @returns The parsed profile.
 */
export async function readStudyProfile(name: string): Promise<StudyProfile> {
	return parseStudyProfile(
		parseJSON(
			await readFile(
				join(WORKSPACE_ROOT, 'studies', 'generation', 'profiles', `${name}.json`),
				'utf8',
			),
		),
	)
}

/**
 * Reads whether a loopback port is free by listening on it once and closing.
 * @param port - The port.
 * @returns True if the listen succeeded; false otherwise.
 */
export function readStudyPort(port: number): Promise<boolean> {
	return new Promise((done) => {
		const server = createServer()
		server.once('error', () => done(false))
		server.listen(port, '127.0.0.1', () => server.close(() => done(true)))
	})
}

/**
 * Reads a loopback port the host leaves free: it listens on an ephemeral port, reads the port, and closes.
 * @returns The port, free when the listener closed.
 */
export async function readStudyFreePort(): Promise<number> {
	const loopback = await createLoopback(createServer())
	await loopback.destroy()
	return loopback.port
}

/** Holds the admitted entries an in-process generation driver runs over, as the profile selects them: learn's core as both agent and subject, and Ollama's core. */
export const STUDY_GENERATION_MODULES = Object.freeze({
	agent: learn,
	subject: learn,
	provider: ollama,
})

/** Names the model the protocol fixture serves, and pins its inventory digest. */
export const STUDY_GENERATION_MODEL = Object.freeze({
	name: 'learn-tiny:chat',
	digest: 'a'.repeat(64),
})

/**
 * Holds the tiny chat base's planted fault: the high exponent bit of its final norm's first gain,
 * about 0.94, which multiplies that gain by 2^128 and leaves it finite. The next gain is 1, which
 * the same bit makes infinite.
 */
export const STUDY_GENERATION_FLIP = Object.freeze({
	tensor: 'output_norm.weight',
	element: 0,
	bit: 30,
})

/** Holds the fixture's metadata allowance for the transport's verification passes. */
export const STUDY_GENERATION_METADATA = Object.freeze({
	calls: 64,
	bytes: 16_777_216,
	duration: 60_000,
})

/** Holds the bounds a fixture-driven series runs under. */
export const STUDY_GENERATION_BOUNDS: StudyAllowance = Object.freeze({
	request: { duration: 60_000, calls: 1, tokens: 2032, bytes: 16_777_216 },
	goal: { duration: 120_000, calls: 64, tokens: 65_536, bytes: 268_435_456 },
	trial: { duration: 300_000, calls: 256, tokens: 262_144, bytes: 1_073_741_824 },
	series: { duration: 600_000, calls: 4096, tokens: 4_194_304, bytes: 4_294_967_296 },
})

/** Holds the main scenarios of the synthetic stratum the agreement grading proofs read. */
export const STUDY_AGREEMENT_MAIN: readonly string[] = Object.freeze(
	Array.from({ length: 16 }, (_, index) => `main-${index}`),
)

/** Holds the sealed reserve of the synthetic stratum. */
export const STUDY_AGREEMENT_RESERVE: readonly string[] = Object.freeze(
	Array.from({ length: 8 }, (_, index) => `reserve-${index}`),
)

/** Holds the synthetic stratum's membership, read at the same position. */
export const STUDY_AGREEMENT_ASSERTION = Object.freeze({
	stratum: 'prose',
	main: STUDY_AGREEMENT_MAIN,
	reserve: STUDY_AGREEMENT_RESERVE,
	shift: 0,
})

/** Holds 32 positions whose Ollama margin is 2 nats, every one decisive. */
export const STUDY_AGREEMENT_DECISIVE: readonly number[] = Object.freeze(
	Array.from({ length: 32 }, () => 2),
)

/** Holds the synthetic agreement declaration over the stratum's main and reserve scenarios. */
export const STUDY_AGREEMENT_DEFINITION: StudyDefinition = Object.freeze({
	name: 'agreement',
	version: '1',
	question: 'agreement',
	purpose: 'mechanism',
	driver: 'generation',
	arms: ['learn'],
	scenarios: [...STUDY_AGREEMENT_MAIN, ...STUDY_AGREEMENT_RESERVE],
	order: [['learn']],
	retries: 0,
	rubric: 'rubric.json',
})

/** Holds the synthetic declaration's scenarios, each the two agreement goals. */
export const STUDY_AGREEMENT_SCENARIOS: readonly StudyScenario[] = Object.freeze(
	[...STUDY_AGREEMENT_MAIN, ...STUDY_AGREEMENT_RESERVE].map((id) => ({
		id,
		goals: [
			{ id: 'ollama', input: { prompt: id } },
			{ id: 'learn', input: {} },
		],
	})),
)

/** Holds the synthetic stratum's bar criterion, anchored on its first main scenario. */
export const STUDY_AGREEMENT_BAR: StudyCriterion = Object.freeze({
	id: 'prose-bar',
	scenario: 'main-0',
	goal: 'learn',
	method: 'state',
	critical: true,
	assertion: STUDY_AGREEMENT_ASSERTION,
})

/** Holds an Ollama position a planted reply puts in place of the fixture's own: the position and the token. */
export interface StudyGenerationPlant {
	readonly position: number
	readonly token: number
}

/** Configures a fixture-driven profile: the fixture's origin, the store holding the base, and the planted fault. */
export interface StudyGenerationProfileOptions {
	readonly url: string
	readonly store: string
	readonly digest: string
	readonly flip: StudyAgreementFlip
}

/** Configures a fixture-driven series: its profile, declaration, scenarios, and result directory. */
export interface StudyGenerationSeriesOptions {
	readonly profile: StudyProfile
	readonly definition: StudyDefinition
	readonly scenarios: readonly StudyScenario[]
	readonly directory: string
}

/** Holds a fixture-driven series' sealed result and its evidence by trial. */
export interface StudyGenerationSeries {
	readonly result: StudySealedResult
	readonly evidence: StudyEvidenceTable
}

/**
 * Writes the tiny chat base into an Ollama-shaped store under a directory, as the blob named by its SHA-256.
 * @param directory - The directory that holds the store.
 * @returns The store's path and the base's digest.
 */
export function writeStudyGenerationStore(directory: string): {
	readonly store: string
	readonly digest: string
} {
	const bytes = buildTinyChatBase()
	const digest = hashStudyBytes(bytes)
	const store = join(directory, 'store')
	mkdirSync(join(store, 'blobs'), { recursive: true })
	writeFileSync(join(store, 'blobs', `sha256-${digest}`), bytes)
	return { store, digest }
}

/**
 * Builds the profile a fixture-driven generation series runs under, with the provider at the fixture's origin.
 * @param options - The fixture's origin, the store and digest of the base, and the planted fault.
 * @returns The profile.
 */
export function buildStudyGenerationProfile(options: StudyGenerationProfileOptions): StudyProfile {
	return {
		name: 'fixture',
		agent: 'dist/src/core/index.js',
		subject: 'dist/src/core/index.js',
		roots: ['.'],
		bounds: STUDY_GENERATION_BOUNDS,
		room: { context: 2048, output: 16, safety: 16, think: false },
		provider: {
			entry: 'node_modules/@orkestrel/ollama/dist/src/core/index.js',
			url: options.url,
			model: STUDY_GENERATION_MODEL.name,
			judge: undefined,
			digest: { model: STUDY_GENERATION_MODEL.digest, judge: undefined },
		},
		qualification: undefined,
		settings: {
			store: options.store,
			digest: options.digest,
			limit: 2048,
			predict: 6,
			reply: 8,
			flip: { ...options.flip },
			metadata: { ...STUDY_GENERATION_METADATA },
		},
	}
}

/**
 * Builds a manifest over a declaration's scenarios, with placeholder identities, for an in-process series.
 * @param definition - The declaration.
 * @param scenarios - Its scenarios.
 * @param bounds - The bounds the series runs under.
 * @returns The manifest.
 */
export function buildStudyGenerationManifest(
	definition: StudyDefinition,
	scenarios: readonly StudyScenario[],
	bounds: StudyAllowance,
): StudyManifest {
	return {
		id: 'a'.repeat(64),
		created: '2026-11-20T12:00:00.000Z',
		identity: {
			runtime: 'e'.repeat(64),
			content: 'f'.repeat(64),
			agent: 'a'.repeat(64),
			subject: 'a'.repeat(64),
			provider: 'b'.repeat(64),
			instrument: 'b'.repeat(64),
			fixtures: 'c'.repeat(64),
			profile: 'd'.repeat(64),
		},
		qualification: undefined,
		host: {},
		definition,
		scenarios,
		schedule: buildStudySchedule(definition, scenarios),
		bounds,
	}
}

/**
 * Executes a declaration in process through `StudySeries` and the generation driver over learn's source, seals it, and reads it back.
 * @param options - The profile, declaration, scenarios, and a result directory that does not exist yet.
 * @returns The sealed result and its evidence by trial.
 */
export async function executeStudyGenerationSeries(
	options: StudyGenerationSeriesOptions,
): Promise<StudyGenerationSeries> {
	const manifest = buildStudyGenerationManifest(
		options.definition,
		options.scenarios,
		options.profile.bounds,
	)
	const store = new StudyResultStore({ directory: options.directory, manifest })
	await store.create()
	await new StudySeries({
		manifest,
		driver: new StudyGenerationDriver({
			...STUDY_GENERATION_MODULES,
			profile: options.profile,
			directory: options.directory,
		}),
		store,
		signal: new AbortController().signal,
	}).execute()
	await store.seal()
	const result = await readStudyResult(options.directory)
	if (result.status !== 'sealed') throw new Error('The series result did not seal')
	return { result, evidence: await collectStudyEvidence(result) }
}

/**
 * Answers one raw generate request as Ollama would, from a backbone's own greedy generation, with its log-probability lists.
 * @remarks
 * Each position's alternatives are the backbone's top five next tokens, with each log-probability
 * read as its logit minus the position's highest, so their differences are the logits'. An end token
 * ends the reply with `done_reason` `stop` and is counted but has no entry, as Ollama 0.40.16 reports
 * it. A plant replaces one position's token with another, put first with a margin of 8.
 * @param backbone - The backbone that answers.
 * @param body - The request's JSON text.
 * @param plant - A position whose token the reply replaces.
 * @returns The reply's JSON value.
 */
export async function answerStudyGenerationRequest(
	backbone: BackboneInterface,
	body: string,
	plant?: StudyGenerationPlant,
): Promise<Readonly<Record<string, unknown>>> {
	const request: unknown = parseJSON(body)
	if (!isRecord(request) || !isString(request.prompt) || !isRecord(request.options))
		throw new Error('The fixture received a malformed generate request')
	const predict = request.options.num_predict
	if (!isNumber(predict)) throw new Error('The fixture received no num_predict')
	const prompt = backbone.tokenizer.encode(request.prompt)
	const [tokens, reason] = await collectGeneration(backbone.generate(prompt, { limit: predict }))
	const entries = await Promise.all(
		tokens.map(async (token, position) => {
			const logits = await backbone.predict([...prompt, ...tokens.slice(0, position)])
			const top = Array.from(learn.computeTopK(logits, 5))
			const peak = logits[top[0] ?? 0] ?? 0
			const planted = plant?.position === position ? plant.token : undefined
			const choices = top.map((id) => ({
				token: backbone.tokenizer.decode([id]),
				bytes: Array.from(backbone.tokenizer.bytes(id)),
				logprob: (logits[id] ?? 0) - peak,
			}))
			const chosen = planted ?? token
			return {
				token: backbone.tokenizer.decode([chosen]),
				bytes: Array.from(backbone.tokenizer.bytes(chosen)),
				logprob: planted === undefined ? (logits[chosen] ?? 0) - peak : 0,
				top_logprobs:
					planted === undefined
						? choices
						: [
								{
									token: backbone.tokenizer.decode([planted]),
									bytes: Array.from(backbone.tokenizer.bytes(planted)),
									logprob: 0,
								},
								...choices.map((choice) => ({ ...choice, logprob: choice.logprob - 8 })),
							].slice(0, 5),
			}
		}),
	)
	return {
		model: request.model,
		response: backbone.tokenizer.decode([...tokens]),
		done: true,
		done_reason: reason === 'end' ? 'stop' : 'length',
		prompt_eval_count: prompt.length,
		eval_count: tokens.length + (reason === 'end' ? 1 : 0),
		logprobs: entries,
	}
}

/**
 * Creates an Ollama protocol fixture that answers raw generate requests from a backbone and reports the model loaded with the given video memory.
 * @param backbone - The backbone whose greedy generation answers each request.
 * @param options - `plants` maps a text to the position the reply to a prompt that contains it replaces; `miscount` names a text whose prompt's reply counts one prompt token too many; `vram` is the `size_vram` `/api/ps` reports. Default: 0.
 * @returns The started fixture.
 */
export function createStudyGenerationFixture(
	backbone: BackboneInterface,
	options: {
		readonly plants?: ReadonlyMap<string, StudyGenerationPlant>
		readonly miscount?: string
		readonly vram?: number
	} = {},
): Promise<OllamaFixtureInterface> {
	return createOllamaFixture({
		models: [{ ...STUDY_GENERATION_MODEL }],
		version: '0.40.16',
		context: 4096,
		reply: async (request) => {
			if (request.path === '/api/ps')
				return Response.json({
					models: [{ name: STUDY_GENERATION_MODEL.name, size_vram: options.vram ?? 0 }],
				})
			if (request.path !== '/api/generate') return undefined
			const body: unknown = parseJSON(request.body)
			if (!isRecord(body) || !isString(body.prompt) || body.raw !== true) return undefined
			const prompt = body.prompt
			const plant = [...(options.plants ?? new Map<string, StudyGenerationPlant>())].find(
				([needle]) => prompt.includes(needle),
			)?.[1]
			const reply = await answerStudyGenerationRequest(backbone, request.body, plant)
			const counted = reply.prompt_eval_count
			return Response.json(
				options.miscount !== undefined && prompt.includes(options.miscount) && isNumber(counted)
					? { ...reply, prompt_eval_count: counted + 1 }
					: reply,
			)
		},
	})
}

/**
 * Reads the value of one trial's first retained row of an event for a goal.
 * @param evidence - The series' evidence by trial.
 * @param trial - The trial.
 * @param event - The event name.
 * @param goal - The goal id.
 * @returns The row's value, or undefined.
 */
export function readStudyGenerationRow(
	evidence: StudyEvidenceTable,
	trial: StudyTrial,
	event: string,
	goal: string,
): StudyEvidence['value'] | undefined {
	return (evidence[trial.id] ?? []).find((row) => row.event === event && row.goal === goal)?.value
}

/**
 * Builds an agreement continuation of synthetic positions, each with the given margin, for the grading tables.
 * @param margins - Ollama's margin at each position.
 * @returns The continuation, whose token at position `i` has bytes `[i]`.
 */
export function buildStudyAgreementContinuation(
	margins: readonly number[],
): StudyAgreementContinuation {
	return {
		prompt: 4,
		completion: margins.length,
		reason: 'length',
		entries: margins.map((margin, position) => ({
			bytes: [position],
			logprob: 0,
			top: [
				{ bytes: [position], logprob: 0 },
				{ bytes: [255], logprob: -margin },
			],
		})),
	}
}

/**
 * Builds a synthetic agreement trial's evidence: Ollama's continuation and learn's read, whose picks agree except at the listed positions.
 * @param margins - Ollama's margin at each position.
 * @param misses - The positions where learn's pick differs.
 * @returns The trial's `continuation` and `reading` rows.
 */
export function buildStudyAgreementEvidence(
	margins: readonly number[],
	misses: readonly number[] = [],
): readonly StudyEvidence[] {
	const tokens = margins.map((_, position) => position)
	return [
		{
			event: 'continuation',
			goal: 'ollama',
			value: valueToWire(buildStudyAgreementContinuation(margins)),
		},
		{
			event: 'reading',
			goal: 'learn',
			value: {
				prompt: 4,
				tokens,
				picks: [...tokens.map((token) => (misses.includes(token) ? 999 : token)), 999],
			},
		},
	]
}

/**
 * Builds a synthetic consumer turn from Ollama's and learn's token lists and reasons.
 * @param options - Ollama's tokens, margins, reason, and counted completion; learn's tokens, reason, and its reply's overrides.
 * @returns The turn.
 */
export function buildStudyConsumerTurn(options: {
	readonly ollama: readonly number[]
	readonly margins?: readonly number[]
	readonly reason?: string
	readonly completion?: number
	readonly learned: readonly number[]
	readonly ended?: StudyConsumerReply['reason']
	readonly reply?: Partial<StudyConsumerReply>
}): StudyConsumerTurn {
	const continuation = buildStudyAgreementContinuation(
		options.margins ?? options.ollama.map(() => 4),
	)
	const completion = options.learned.length + (options.ended === 'end' ? 1 : 0)
	return {
		ollama: {
			...continuation,
			reason: options.reason ?? 'length',
			completion: options.completion ?? options.ollama.length,
		},
		tokens: options.ollama,
		reply: {
			prompt: [1, 2, 3],
			tokens: options.learned,
			reason: options.ended,
			deltas: ['a', 'b'],
			content: 'ab',
			truncated: options.ended === 'limit' || options.ended === 'context',
			usage: { prompt: 3, completion, total: 3 + completion },
			...options.reply,
		},
	}
}

/** Builds a rubric from criteria, at version 1.
 * @param criteria - The criteria.
 * @returns The rubric.
 */
export function buildStudyGenerationRubric(criteria: StudyRubric['criteria']): StudyRubric {
	return { version: '1', criteria }
}

/** Names step 1's sealed Qwen3.5 sets, each a declaration of the `qwen35` driver whose scenario ids carry its name. */
export const STUDY_QWEN35_SETS: readonly string[] = Object.freeze([
	'renders',
	'replies',
	'images',
	'draft',
	'penalty',
])

/**
 * Holds each Qwen3.5 set's seal: Study's fixtures digest and rubric digest of its declaration, and
 * learn's `computeStudySetDigest` over its scenario files and rubric.
 */
export const STUDY_QWEN35_SEALS: Readonly<Record<string, Readonly<Record<string, string>>>> =
	Object.freeze({
		renders: {
			fixtures: '4939f2a7dc10ae21f4e51df0dacca2a6411aa621ad6734e10488334b5c4a9886',
			rubric: 'df94b8086c07e2d28b88eedd7221570694c64b955abfbc49a8da8b078e4ad6f7',
			files: '66bd6b6efa75109911bde055907f73740fbf82adc29004d099d6e04652cdf487',
		},
		replies: {
			fixtures: 'a916757430dfbf7e20030a91bf6da8675be69bba8935e2d373d36c3983caec33',
			rubric: 'de8c672eea8dd3cbde515c756a01b24c63385a0d54c1d148b0b55f7b6a3a352a',
			files: 'a15c13ac0eac8860258e66762e68a035fc4ef050f9c544624bdc4a252fa0177b',
		},
		images: {
			fixtures: '13cc438d125cb5a733dafd0215bd002e0e6bc10ce86f7f240afc501ea0633923',
			rubric: 'c192b14e363f5f69927f7bce6d3307c72b1890e29d5038d0dc24b8d37c4680c0',
			files: 'a4ca826a351f2e1265b8b7ad5a8566cee4812a138921ea14da2b4386e01d88e2',
		},
		draft: {
			fixtures: '141adda9c85bf367c034aefe10420039ebd0312e9c1848c22e58eb80ccece478',
			rubric: 'f12a025c9622e20917d0cc11ab3ceeb8c9f974fde8d68f441280cf82af7ed87a',
			files: '41700949d5057c3fa7e50b1c50b3c06a5baa088e2a98fcdaadec105592500696',
		},
		penalty: {
			fixtures: '8230b76de2ccb953084b914c1c452008b82c9b80c05af6793a17a989ffe783d0',
			rubric: '8258b5ed776e6f86e8d1c3e4be6cfad794f665ed9e9c98c00500dedb540fe097',
			files: 'e8aac569be754a46827bb2dfed3f9eaf4d7ec15b41f8e82e4a987809659183c9',
		},
	})

/**
 * Names the sealed supplement of step 1's Qwen3.5 sets, a declaration of the `qwen35` driver whose
 * scenario ids carry its name: the `thinking` reply rows, and the JPEG image rows.
 */
export const STUDY_QWEN35_ADDENDA = 'addenda'

/** Holds the supplement's seal, keyed as each entry of `STUDY_QWEN35_SEALS` is. */
export const STUDY_QWEN35_ADDENDA_SEALS: Readonly<Record<string, string>> = Object.freeze({
	fixtures: '9949b2434fdba58ecb4db63f2e6069f6eeac505c8f3e4efc2a06330385362cb0',
	rubric: 'e234560e1c9136983561deecc5e2d7aa2248a8d914529b1afad67079c0dd6f18',
	files: 'de4dba4c01581f3226d505d76cdc7bc667bbba1f777bd4870db039613c62f72a',
})

/**
 * Names the sealed set of penalized rows that learn reads while forced on Ollama's tokens, a
 * declaration of the `qwen35` driver whose scenario ids carry its name.
 */
export const STUDY_QWEN35_PRESENCE = 'presence'

/** Holds the `presence` set's seal, keyed as each entry of `STUDY_QWEN35_SEALS` is. */
export const STUDY_QWEN35_PRESENCE_SEALS: Readonly<Record<string, string>> = Object.freeze({
	fixtures: 'e2f4d9ead6907604ca8fc766f8904ed859a286491a3f2a923feb504ee32a3c5d',
	rubric: 'b734c5e6fd96904bdbc3422aa6f7f0518f451a6ed6064137660191952f37f06b',
	files: '2523b855d9ca1d3156c2194845c83481f3185ce9b5924fc0424472a15440fd13',
})

/**
 * Pins the committed replay of the `presence` set's recording: one sealed result a scenario,
 * rendered on 2026-11-29 from the sealed results under the ignored `tmp/studies/presence/`.
 */
export const STUDY_QWEN35_PRESENCE_REPLAY: StudyQwen35Pin = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'presence.json'),
	digest: '266852ce6d9b5002cdcf3a1d4a1c703f688d022bc9e81c3773ec91e823781aa4',
})

/**
 * Pins learn's committed forced picks on the `presence` set's main rows, computed in the strict mode
 * on 2026-11-29 before any comparison with Ollama's tokens.
 */
export const STUDY_QWEN35_PRESENCE_ROWS: StudyQwen35Pin = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'presenceRows.json'),
	digest: '1fdf1995e55443052817da4f0c528da72981eca1fd719749703b94a3954fc3d9',
})

/** Names a part of claim 5's reading: the `images` set's read rows, or the read rows of the supplement `addenda`'s `jpeg-` strata. */
export type StudyQwen35ImagePart = 'images' | 'jpeg'

/** Lists the parts of claim 5's reading, each under its own sealed rubric. */
export const STUDY_QWEN35_IMAGE_PARTS: readonly StudyQwen35ImagePart[] = Object.freeze([
	'images',
	'jpeg',
])

/**
 * Pins the committed replay of each part's read rows, its main and swap rows, one sealed result a
 * scenario, rendered on 2026-11-29 from the sealed results under the ignored `tmp/studies/images/`
 * and `tmp/studies/addenda/`.
 */
export const STUDY_QWEN35_IMAGE_REPLAYS: Readonly<Record<StudyQwen35ImagePart, StudyQwen35Pin>> =
	Object.freeze({
		images: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'images.json'),
			digest: '3a376d68c6f53cf9297fff67d814a48606032b55b7bb1d996a3ab5cd36782cf1',
		},
		jpeg: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'jpeg.json'),
			digest: '3d58e504a8488b2c8d8145cdf3a904561eb3a3a31e772ca984225439b4afe849',
		},
	})

/**
 * Pins learn's committed rows of each part, computed on 2026-11-29 on Ollama's 0.8B files before any
 * comparison with Ollama's tokens: the forced picks in the strict mode, and the `createAgent` replies
 * with default options.
 */
export const STUDY_QWEN35_IMAGE_ROWS: Readonly<Record<StudyQwen35ImagePart, StudyQwen35Pin>> =
	Object.freeze({
		images: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'imagesRows.json'),
			digest: '60a58e48b3e94b0c0edcf6c6195af21f48f5199dc982d86c64a269b7cac5267d',
		},
		jpeg: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'jpegRows.json'),
			digest: 'd4ee5d36a5150d6750fc8b145761cd4170437a7ecc304dd9abea5889be341b9c',
		},
	})

/**
 * Pins the committed recording of claim 5's alternatives: Ollama's reply to each main chat row's
 * sealed body with `"top_logprobs":5` added and no other byte changed, one reply a row, recorded on
 * 2026-11-29 under the ignored `tmp/studies/s1-gen-read/`. Each source names the reply text by its
 * SHA-256 as `result`, and the request bytes by theirs as `seal`.
 */
export const STUDY_QWEN35_ALTERNATIVES_REPLAY: StudyQwen35Pin = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'alternatives.json'),
	digest: '26289b42b88b1cc7659062319a36365fc8d7088fd1f9f3672be53ed0d9108685',
})

/**
 * Holds the amended reproduction gate's bound in nats: the largest difference admitted between a
 * recorded log-probability and the sealed one. Fixed on 2026-11-29, after the exact gate failed.
 */
export const STUDY_QWEN35_IMAGE_BOUND = 1e-3

/**
 * Holds the half-width in nats of the band around `STUDY_AGREEMENT_MARGIN`, inside which a margin of
 * claim 5's recording takes no class. Fixed on 2026-11-29, before any class was read.
 */
export const STUDY_QWEN35_IMAGE_BAND = 0.01

/** Holds the SHA-256 of the projector blob of Ollama's `qwen3.5:0.8b`, which learn's image rows encode with. */
export const STUDY_QWEN35_PROJECTOR_DIGEST =
	'5ba2eb9bf28c5b5ff7a705f07bd9269f0f2dbd6cb2b4c46d5f98ed8d15d18883'

/** Lists the read rows of each part learn waits on: none, in either part. */
export const STUDY_QWEN35_IMAGE_WAITING: Readonly<Record<StudyQwen35ImagePart, readonly string[]>> =
	Object.freeze({
		images: Object.freeze([]),
		jpeg: Object.freeze([]),
	})

/** Holds each part's decisive positions on its main raw rows, counted from Ollama's output alone. */
export const STUDY_QWEN35_IMAGE_DECISIVE: Readonly<
	Record<StudyQwen35ImagePart, Readonly<{ main: number }>>
> = Object.freeze({
	images: { main: 640 },
	jpeg: { main: 547 },
})

/** Holds where learn's reply to one chat row first differs from Ollama's retained tokens: the position, learn's id there as `left`, and Ollama's as `right`. */
export interface StudyQwen35ImageDivergence {
	readonly id: string
	readonly position: number
	readonly left: number
	readonly right: number
}

/**
 * Pins claim 5's `generation` verdict as read on 2026-11-29: each part's main chat rows whose
 * `createAgent` reply, in learn's committed rows, differs from Ollama's retained chat reply, each at
 * its first differing position. The sealed rule asks every main chat row to equal that reply, so it is
 * unmet on these rows.
 */
export const STUDY_QWEN35_IMAGE_DIVERGENCES: Readonly<
	Record<StudyQwen35ImagePart, readonly StudyQwen35ImageDivergence[]>
> = Object.freeze({
	images: Object.freeze([
		{ id: 'images-031', position: 43, left: 11, right: 13 },
		{ id: 'images-036', position: 31, left: 11, right: 17865 },
		{ id: 'images-037', position: 30, left: 8771, right: 561 },
		{ id: 'images-038', position: 52, left: 34099, right: 91020 },
	]),
	jpeg: Object.freeze([
		{ id: 'addenda-048', position: 23, left: 2859, right: 1208 },
		{ id: 'addenda-049', position: 57, left: 4022, right: 11 },
		{ id: 'addenda-050', position: 42, left: 303, right: 4661 },
		{ id: 'addenda-053', position: 26, left: 42842, right: 6121 },
	]),
})

/**
 * Names the replay of the pixel oracle's recording, written by `s1-pixel-run`: Ollama's reply to
 * each read raw row's request with every image replaced by learn's PNG of its decoded and resized
 * pixels, under the row's id, and to each control request, which holds one image's copy with one
 * sample changed by one level, under the row's id followed by `-control-` and the image's index.
 */
export const STUDY_QWEN35_PIXELS_REPLAY = join(
	WORKSPACE_ROOT,
	'tests',
	'services',
	'ollama',
	'fixtures',
	'pixels.json',
)

/** Holds learn's forced picks on one raw row: its prompt's row count, and one pick at each position. */
export interface StudyQwen35ImagePicks {
	readonly id: string
	readonly prompt: number
	readonly picks: readonly number[]
}

/** Holds learn's forced picks on one swap row, read with the prompt and ids of the row it swaps, `of`. */
export interface StudyQwen35ImageSwap {
	readonly id: string
	readonly of: string
	readonly prompt: number
	readonly picks: readonly number[]
}

/** Holds learn's reply to one chat row: its prompt's row count, the tokens it yielded, and why it ended. */
export interface StudyQwen35ImageReply {
	readonly id: string
	readonly prompt: number
	readonly tokens: readonly number[]
	readonly reason: string
}

/** Holds one read row learn has not answered, and why. */
export interface StudyQwen35ImageWaiting {
	readonly id: string
	readonly reason: string
}

/**
 * Holds one part's rows file: the model and projector digests learn ran, the read rows it waits on,
 * its forced picks on the other read raw rows, its swap reads, and its chat replies.
 */
export interface StudyQwen35ImageRows {
	readonly model: string
	readonly projector: string
	readonly waiting: readonly StudyQwen35ImageWaiting[]
	readonly forced: readonly StudyQwen35ImagePicks[]
	readonly controls: readonly StudyQwen35ImageSwap[]
	readonly replies: readonly StudyQwen35ImageReply[]
}

/**
 * Parses every member of a list, admitting the list only whole.
 * @param value - The parsed list.
 * @param parse - The parser of one member.
 * @returns The members, or undefined when the value is no list or a member does not parse.
 * @example parseStudyQwen35List([1], (value) => (isNumber(value) ? value : undefined)) // [1]
 */
export function parseStudyQwen35List<TMember>(
	value: unknown,
	parse: (member: unknown) => TMember | undefined,
): readonly TMember[] | undefined {
	if (!isArray(value)) return undefined
	const members = value.flatMap((member) => {
		const parsed = parse(member)
		return parsed === undefined ? [] : [parsed]
	})
	return members.length === value.length ? members : undefined
}

/**
 * Parses learn's forced picks on one raw row.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35ImagePicks({}) // undefined
 */
export function parseStudyQwen35ImagePicks(value: unknown): StudyQwen35ImagePicks | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'prompt', 'picks']) &&
		isString(value.id) &&
		isNumber(value.prompt) &&
		isArray(value.picks) &&
		value.picks.every(isNumber)
		? { id: value.id, prompt: value.prompt, picks: value.picks.filter(isNumber) }
		: undefined
}

/**
 * Parses learn's forced picks on one swap row.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35ImageSwap({}) // undefined
 */
export function parseStudyQwen35ImageSwap(value: unknown): StudyQwen35ImageSwap | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'of', 'prompt', 'picks']) &&
		isString(value.id) &&
		isString(value.of) &&
		isNumber(value.prompt) &&
		isArray(value.picks) &&
		value.picks.every(isNumber)
		? { id: value.id, of: value.of, prompt: value.prompt, picks: value.picks.filter(isNumber) }
		: undefined
}

/**
 * Parses learn's reply to one chat row.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35ImageReply({}) // undefined
 */
export function parseStudyQwen35ImageReply(value: unknown): StudyQwen35ImageReply | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'prompt', 'tokens', 'reason']) &&
		isString(value.id) &&
		isNumber(value.prompt) &&
		isArray(value.tokens) &&
		value.tokens.every(isNumber) &&
		isString(value.reason)
		? {
				id: value.id,
				prompt: value.prompt,
				tokens: value.tokens.filter(isNumber),
				reason: value.reason,
			}
		: undefined
}

/**
 * Parses one read row learn waits on.
 * @param value - The parsed entry.
 * @returns The entry, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35ImageWaiting({ id: 'images-014', reason: 'too large' })?.id // 'images-014'
 */
export function parseStudyQwen35ImageWaiting(value: unknown): StudyQwen35ImageWaiting | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'reason']) &&
		isString(value.id) &&
		isString(value.reason)
		? { id: value.id, reason: value.reason }
		: undefined
}

/**
 * Parses an image rows file's committed JSON text, admitting the whole value against its shape.
 * @param text - The text.
 * @returns The rows file, or undefined when the text is no JSON, a member is missing, malformed, or undeclared, or a row does not parse.
 * @example parseStudyQwen35ImageRows('{}') // undefined
 */
export function parseStudyQwen35ImageRows(text: string): StudyQwen35ImageRows | undefined {
	const value = parseJSON(text)
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, [
			'version',
			'model',
			'projector',
			'waiting',
			'forced',
			'controls',
			'replies',
		]) ||
		value.version !== '1' ||
		!isString(value.model) ||
		!isString(value.projector)
	)
		return undefined
	const waiting = parseStudyQwen35List(value.waiting, parseStudyQwen35ImageWaiting)
	const forced = parseStudyQwen35List(value.forced, parseStudyQwen35ImagePicks)
	const controls = parseStudyQwen35List(value.controls, parseStudyQwen35ImageSwap)
	const replies = parseStudyQwen35List(value.replies, parseStudyQwen35ImageReply)
	return waiting === undefined ||
		forced === undefined ||
		controls === undefined ||
		replies === undefined
		? undefined
		: { model: value.model, projector: value.projector, waiting, forced, controls, replies }
}

/**
 * Resolves the scenario a swap row swaps from its `recorded` criterion, whose `of` member holds the
 * scenario's id in the supplement's rubric and the id's number in the `images` set's.
 * @param criteria - The rubric's criteria.
 * @param scenario - The swap row's id.
 * @returns The swapped scenario's id.
 * @throws Thrown when no `recorded` criterion of the row names the row it swaps.
 * @example resolveStudyQwen35ImageSwap(criteria, 'images-029') // 'images-001'
 */
export function resolveStudyQwen35ImageSwap(
	criteria: StudyRubric['criteria'],
	scenario: string,
): string {
	const assertion = criteria
		.filter((criterion) => criterion.scenario === scenario)
		.map((criterion): unknown => criterion.assertion)
		.filter(isRecord)
		.find((entry) => entry.rule === 'recorded')
	const of = assertion?.of
	if (isString(of)) return of
	if (isNumber(of)) return `images-${String(of).padStart(3, '0')}`
	throw new Error(`The rubric names no row that ${scenario} swaps`)
}

/**
 * Reads one part of claim 5 from its sealed files and its committed fixtures: the set, the requests,
 * the read rows by role, and the replay and learn's rows with their digests. It compares nothing.
 * @param part - The part.
 * @returns The set's declaration and digests with the seal they must equal, its floor rule, its requests, its main raw and chat rows, its swap rows with the rows they swap, the replay and its digest, and learn's rows and their digest.
 * @throws Thrown when the replay or the rows file does not parse.
 * @example (await readStudyQwen35Images('jpeg')).swaps.map((swap) => swap.of) // ['addenda-021', 'addenda-035']
 */
export async function readStudyQwen35Images(part: StudyQwen35ImagePart) {
	const name = part === 'images' ? 'images' : STUDY_QWEN35_ADDENDA
	const seals = part === 'images' ? STUDY_QWEN35_SEALS.images : STUDY_QWEN35_ADDENDA_SEALS
	const set = await readStudyQwen35Set(name)
	const { criteria } = set.declaration.rubric
	const strata = readStudyQwen35Strata(criteria).filter(
		(stratum) => part === 'images' || stratum.stratum.startsWith('jpeg-'),
	)
	const requests = await readStudyQwen35SetRequests(name)
	const main = strata.flatMap((stratum) => stratum.main).toSorted()
	const raw = main.filter(
		(id) => requests.find((request) => request.scenario === id)?.route === '/api/generate',
	)
	const rule = findStudyQwen35Rule(criteria, 'floor')
	const recorded = await readStudyQwen35Fixture(STUDY_QWEN35_IMAGE_REPLAYS[part])
	const replay = parseStudyQwen35Replay(recorded.text, parseStudyQwen35Greedy)
	if (replay === undefined)
		throw new Error(`${STUDY_QWEN35_IMAGE_REPLAYS[part].path} holds no replay`)
	const held = await readStudyQwen35Fixture(STUDY_QWEN35_IMAGE_ROWS[part])
	const rows = parseStudyQwen35ImageRows(held.text)
	if (rows === undefined) throw new Error(`${STUDY_QWEN35_IMAGE_ROWS[part].path} holds no rows`)
	return {
		set,
		seals,
		floor: { floor: Number(rule.floor), margin: Number(rule.margin) },
		requests,
		raw,
		chat: main.filter((id) => !raw.includes(id)),
		swaps: strata
			.flatMap((stratum) => stratum.control)
			.toSorted()
			.map((id) => ({ id, of: resolveStudyQwen35ImageSwap(criteria, id) })),
		replay: { ...replay, digest: recorded.digest },
		rows: { ...rows, digest: held.digest },
	}
}

/**
 * Counts the decisive positions Ollama's replay holds over some rows, from its output alone.
 * @param scenarios - The rows read.
 * @param replay - The replay's rows.
 * @returns The decisive positions before each row's first merged entry, summed.
 * @throws Thrown when the replay holds no row of a scenario.
 * @example countStudyQwen35ImageDecisive([], []) // 0
 */
export function countStudyQwen35ImageDecisive(
	scenarios: readonly string[],
	replay: readonly StudyQwen35Greedy[],
): number {
	return scenarios
		.flatMap((id) => readStudyAgreementClean(findStudyQwen35Row(replay, id)))
		.filter(matchesStudyAgreementDecisive).length
}

/**
 * Collects what learn's forced picks read against the replay row each was forced on, its own row or,
 * for a swap read, the row it swaps: the positions forced, the picks held, the decisive positions,
 * and each decisive position where the pick differs from Ollama's token.
 * @param rows - Learn's forced rows or swap reads.
 * @param replay - The replay's rows.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One reading a row, in order.
 * @throws Thrown when the replay holds no row, or a token maps to no single id.
 * @example collectStudyQwen35ImageReadings([], [], new Map()) // []
 */
export function collectStudyQwen35ImageReadings(
	rows: ReadonlyArray<StudyQwen35ImagePicks | StudyQwen35ImageSwap>,
	replay: readonly StudyQwen35Greedy[],
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return rows.map((row) => {
		const source = 'of' in row ? row.of : row.id
		const entries = readStudyAgreementClean(findStudyQwen35Row(replay, source))
		const tokens = mapStudyAgreementTokens(entries, vocabulary)
		const decisive = entries.flatMap((entry, position) =>
			matchesStudyAgreementDecisive(entry) ? [position] : [],
		)
		return {
			id: row.id,
			source,
			positions: tokens.length,
			picks: row.picks.length,
			decisive: decisive.length,
			misses: decisive.flatMap((position) =>
				row.picks[position] === tokens[position]
					? []
					: [{ position, token: tokens[position], pick: row.picks[position] }],
			),
		}
	})
}

/**
 * Collects what learn's chat replies read against Ollama's retained chat replies: both prompt counts,
 * and where the tokens first differ.
 * @param replies - Learn's replies.
 * @param replay - The replay's rows.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One reading a reply, in order, with no divergence where learn's tokens equal Ollama's.
 * @throws Thrown when the replay holds no row, or a token maps to no single id.
 * @example collectStudyQwen35ImageReplies([], [], new Map()) // []
 */
export function collectStudyQwen35ImageReplies(
	replies: readonly StudyQwen35ImageReply[],
	replay: readonly StudyQwen35Greedy[],
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return replies.map((reply) => {
		const recorded = findStudyQwen35Row(replay, reply.id)
		const tokens = mapStudyAgreementTokens(recorded.entries, vocabulary)
		return {
			id: reply.id,
			prompt: reply.prompt,
			evaluated: recorded.prompt,
			tokens: reply.tokens.length,
			recorded: tokens.length,
			divergence: findStudyDivergence(reply.tokens, tokens),
		}
	})
}

/**
 * Collects where Ollama's own tokens on each swap row first differ from its tokens on the row it
 * swaps, from Ollama's output alone.
 * @param swaps - Each swap row with the row it swaps.
 * @param replay - The replay's rows.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One reading a swap row, with no divergence where the tokens are equal.
 * @throws Thrown when the replay holds no row, or a token maps to no single id.
 * @example collectStudyQwen35ImageSwaps([], [], new Map()) // []
 */
export function collectStudyQwen35ImageSwaps(
	swaps: ReadonlyArray<Readonly<{ id: string; of: string }>>,
	replay: readonly StudyQwen35Greedy[],
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return swaps.map((swap) => {
		const [own, other] = [swap.id, swap.of].map((id) =>
			mapStudyAgreementTokens(readStudyAgreementClean(findStudyQwen35Row(replay, id)), vocabulary),
		)
		return { ...swap, divergence: findStudyDivergence(own ?? [], other ?? []) }
	})
}

/**
 * Collects the rows the pixel oracle's recording holds for some read raw rows: each row sent with
 * learn's PNGs, then one control a image, that image replaced by its one-sample copy.
 * @param requests - The sealed requests.
 * @param scenarios - The read raw rows.
 * @returns Each recording row's id, the scenario it sends, and whether it is a control.
 * @throws Thrown when no request names a scenario.
 * @example collectStudyQwen35PixelRows(requests, ['images-016']).map((row) => row.id) // ['images-016', 'images-016-control-0', 'images-016-control-1']
 */
export function collectStudyQwen35PixelRows(
	requests: readonly StudyQwen35Request[],
	scenarios: readonly string[],
): ReadonlyArray<Readonly<{ id: string; source: string; control: boolean }>> {
	return scenarios.flatMap((source) => {
		const { images } = findStudyQwen35Body(requests, source)
		return [
			{ id: source, source, control: false },
			...(isArray(images) ? images : []).map((_, index) => ({
				id: `${source}-control-${index}`,
				source,
				control: true,
			})),
		]
	})
}

/**
 * Collects what the pixel oracle's recording reads against the recorded replies to the original
 * images: whether each row repeats the original's prompt count, tokens, and log-probabilities entry
 * for entry, and whether any log-probability differs.
 * @param rows - The recording rows `collectStudyQwen35PixelRows` lists.
 * @param pixels - The pixel recording's rows.
 * @param originals - The replay rows of the original images.
 * @returns One reading a row, in order.
 * @throws Thrown when either replay holds no row of an id.
 * @example collectStudyQwen35PixelReadings([], [], []) // []
 */
export function collectStudyQwen35PixelReadings(
	rows: ReturnType<typeof collectStudyQwen35PixelRows>,
	pixels: readonly StudyQwen35Greedy[],
	originals: readonly StudyQwen35Greedy[],
) {
	return rows.map((row) => {
		const sent = findStudyQwen35Row(pixels, row.id)
		const original = findStudyQwen35Row(originals, row.source)
		return {
			...row,
			same: sent.prompt === original.prompt && isDeepStrictEqual(sent.entries, original.entries),
			moved: !isDeepStrictEqual(
				sent.entries.map((entry) => [entry.logprob, entry.top.map((choice) => choice.logprob)]),
				original.entries.map((entry) => [entry.logprob, entry.top.map((choice) => choice.logprob)]),
			),
		}
	})
}

/**
 * Reads the pixel oracle's recording against both parts' replays, from the sealed requests alone: the
 * recording rows it holds, the rows it must hold, and each row's reading.
 * @returns The recording's row ids, the ids both parts' read raw rows list, and one reading a listed row.
 * @throws Thrown when the recording is absent or does not parse, or it lacks a listed row.
 * @example (await readStudyQwen35Pixels()).readings.filter((reading) => !reading.control)
 */
export async function readStudyQwen35Pixels() {
	const pixels = parseStudyQwen35Replay(
		await readFile(STUDY_QWEN35_PIXELS_REPLAY, 'utf8'),
		parseStudyQwen35Greedy,
	)
	if (pixels === undefined) throw new Error(`${STUDY_QWEN35_PIXELS_REPLAY} holds no replay`)
	const parts = await Promise.all(
		STUDY_QWEN35_IMAGE_PARTS.map((part) => readStudyQwen35Images(part)),
	)
	const rows = parts.flatMap((part) =>
		collectStudyQwen35PixelRows(
			part.requests,
			[...part.raw, ...part.swaps.map((swap) => swap.id)].toSorted(),
		),
	)
	return {
		ids: pixels.rows.map((row) => row.id),
		listed: rows.map((row) => row.id),
		readings: collectStudyQwen35PixelReadings(
			rows,
			pixels.rows,
			parts.flatMap((part) => part.replay.rows),
		),
	}
}

/**
 * Lists the files under `tests/fixtures/` claim 34's rows read: a CgBI PNG and a JPEG with restart
 * markers.
 */
export const STUDY_QWEN35_FIXTURE_FILES: readonly string[] = Object.freeze([
	'png/apple.png',
	'jpeg/restart.jpg',
])

/**
 * Pins claim 34's recording: Ollama 0.40.19's reply to the sealed `images-001` request with its image
 * replaced by each of `STUDY_QWEN35_FIXTURE_FILES`, on a dedicated CPU-only daemon, recorded on
 * 2026-11-29, one row a file under the file's name. On that daemon, learn's decoded and resized
 * pixels of each file read with the same prompt count and entries, and a copy with one sample moved
 * by one level with another log-probability. No sealed result holds the replies, so the recording
 * lists no source.
 */
export const STUDY_QWEN35_FIXTURE_REPLAY: StudyQwen35Pin = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'fixtureImages.json'),
	digest: '22efde315f6cbfa1f05a2b332c22675fdad54f06675b4fe1c7c458c0533318e4',
})

/**
 * Reads claim 34's recording and the prompt its requests sent.
 * @returns The recording's digest and rows, and the sealed `images-001` request's prompt.
 * @throws Thrown when the recording does not parse, or that request holds no prompt.
 * @example (await readStudyQwen35FixtureImages()).rows.map((row) => row.prompt) // [34, 31]
 */
export async function readStudyQwen35FixtureImages(): Promise<
	Readonly<{ digest: string; rows: readonly StudyQwen35Greedy[]; prompt: string }>
> {
	const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_FIXTURE_REPLAY)
	const replay = parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
	const { prompt } = findStudyQwen35Body(await readStudyQwen35SetRequests('images'), 'images-001')
	if (replay === undefined) throw new Error(`${STUDY_QWEN35_FIXTURE_REPLAY.path} holds no replay`)
	if (!isString(prompt)) throw new Error('The request of images-001 holds no prompt')
	return { digest, rows: replay.rows, prompt }
}

/**
 * Loads Ollama's `qwen3.5:0.8b` projector over `STUDY_QWEN35_RUN`'s workers in the strict mode.
 * @returns The encoder, which the caller destroys.
 * @example const encoder = await loadStudyQwen35Encoder()
 */
export async function loadStudyQwen35Encoder(): Promise<learn.EncoderInterface> {
	return learn.createEncoder(await createFileSource(join(QWEN35_PIN.root, 'projector.gguf')), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		strict: true,
	})
}

/**
 * Runs learn forced over one image file: decodes the file under `tests/fixtures/` with
 * `decodeImage`, encodes the prepared raster, places its rows at the prompt's `[img-0]` tag, and
 * predicts after each prefix of Ollama's ids.
 * @param backbone - The backbone.
 * @param encoder - The encoder.
 * @param prompt - The prompt, holding the tag `[img-0]`.
 * @param file - The file's name under `tests/fixtures/`.
 * @param ids - Ollama's reply as learn's ids; each prefix short of the whole reply is read.
 * @param moved - If `true`, the red sample of the decoded raster's middle pixel moves by one level
 * before the encode; if `false`, the raster stays as decoded.
 * @returns The prompt's row count, the logits after each prefix, and learn's pick of each.
 * @example await runStudyQwen35FixtureImage(backbone, encoder, prompt, 'png/apple.png', ids, false)
 */
export async function runStudyQwen35FixtureImage(
	backbone: learn.BackboneInterface,
	encoder: learn.EncoderInterface,
	prompt: string,
	file: string,
	ids: readonly number[],
	moved: boolean,
): Promise<
	Readonly<{ prompt: number; logits: readonly Float32Array[]; picks: readonly number[] }>
> {
	const raster = createRasterDecoder(
		await readFile(join(WORKSPACE_ROOT, 'tests', 'fixtures', file)),
		{ png: { checksum: false, strict: false } },
	).decode()
	const middle = (Math.floor(raster.height / 2) * raster.width + Math.floor(raster.width / 2)) * 3
	const samples = moved
		? raster.samples.map((value, at) => (at !== middle ? value : value === 255 ? 254 : value + 1))
		: raster.samples
	const embedding = await encoder.encode(
		learn.prepareImage({ ...raster, samples }, encoder.projector),
	)
	const sequence = learn.buildImageSequence(backbone.tokenizer, prompt, [embedding])
	const logits: Float32Array[] = []
	for (const position of ids.keys()) {
		logits.push(await backbone.predict([...sequence, ...ids.slice(0, position)]))
	}
	return {
		prompt: learn.countSequenceRows(sequence),
		logits,
		picks: logits.map((row) => learn.computeTopK(row, 1)[0] ?? -1),
	}
}

/**
 * Reads claim 5's recording of Ollama's alternatives beside both parts: the recording's rows and
 * digest, the parts' main chat rows, their sealed replay rows, and learn's replies. It compares
 * nothing.
 * @param pin - The recording's pin.
 * @returns The recording's digest and rows, the chat scenarios of both parts, both sealed replays' rows, and learn's chat replies.
 * @throws Thrown when the recording is absent or does not parse, or a part does not read.
 * @example (await readStudyQwen35Alternatives(STUDY_QWEN35_ALTERNATIVES_REPLAY)).chat.length // 16
 */
export async function readStudyQwen35Alternatives(pin: StudyQwen35Pin) {
	const { text, digest } = await readStudyQwen35Fixture(pin)
	const replay = parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
	if (replay === undefined) throw new Error(`${pin.path} holds no replay`)
	const parts = await Promise.all(
		STUDY_QWEN35_IMAGE_PARTS.map((part) => readStudyQwen35Images(part)),
	)
	return {
		digest,
		rows: replay.rows,
		chat: parts.flatMap((part) => part.chat),
		sealed: parts.flatMap((part) => part.replay.rows),
		replies: parts.flatMap((part) => part.rows.replies),
	}
}

/**
 * Collects whether each recorded reply repeats its sealed reply within a bound. A row holds its
 * identity when its status is 200, its prompt count equals the sealed one, its tokens' bytes equal
 * the sealed ones at every position, and every position's token leads its alternatives. Its gap is
 * the largest absolute difference, over the sealed positions, between the sealed log-probability and
 * each of the recorded token's and the first alternative's; it is absent when the sealed row holds no
 * position or one of those numbers is missing or not finite. A row repeats when it holds its identity
 * and its gap is at most the bound.
 * @param scenarios - The rows read.
 * @param recorded - The recording's rows.
 * @param sealed - The sealed replays' rows.
 * @param bound - The largest gap admitted, in nats; at 0 a row repeats only an exact reply.
 * @returns One reading a scenario, in order.
 * @throws Thrown when either list holds no row of a scenario.
 * @example collectStudyQwen35ImageRepeats([], [], [], 0) // []
 */
export function collectStudyQwen35ImageRepeats(
	scenarios: readonly string[],
	recorded: readonly StudyQwen35Greedy[],
	sealed: readonly StudyQwen35Greedy[],
	bound: number,
) {
	return scenarios.map((id) => {
		const row = findStudyQwen35Row(recorded, id)
		const original = findStudyQwen35Row(sealed, id)
		const led = readStudyAgreementClean(row).length
		const identity =
			row.status === 200 &&
			row.prompt === original.prompt &&
			isDeepStrictEqual(
				row.entries.map((entry) => entry.bytes),
				original.entries.map((entry) => entry.bytes),
			) &&
			led === row.entries.length
		const differences = original.entries.flatMap((entry, position) => {
			const fresh = row.entries[position]
			return [fresh?.logprob, fresh?.top[0]?.logprob].map((logprob) =>
				Math.abs((logprob ?? Number.NaN) - entry.logprob),
			)
		})
		const gap =
			differences.length > 0 && differences.every((difference) => Number.isFinite(difference))
				? Math.max(...differences)
				: undefined
		return {
			id,
			prompt: row.prompt,
			evaluated: original.prompt,
			positions: original.entries.length,
			led,
			identity,
			gap,
			repeats: identity && gap !== undefined && gap <= bound,
		}
	})
}

/**
 * Collects what each token list reads against a recording's alternatives: where it first differs from
 * Ollama's tokens, Ollama's margin and class there as `matchesStudyAgreementDecisive` reads it, and
 * the decisive positions before that difference, or in the whole row when the list equals it.
 * @param replies - Each row's id and the tokens read against it.
 * @param recorded - The recording's rows.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One reading a list, in order; `margin` is undefined and `decisive` false where the list equals Ollama's tokens.
 * @throws Thrown when the recording holds no row of an id, or a token maps to no single id.
 * @example collectStudyQwen35ImageClasses([], [], new Map()) // []
 */
export function collectStudyQwen35ImageClasses(
	replies: ReadonlyArray<Pick<StudyQwen35ImageReply, 'id' | 'tokens'>>,
	recorded: readonly StudyQwen35Greedy[],
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return replies.map((reply) => {
		const row = findStudyQwen35Row(recorded, reply.id)
		const divergence = findStudyDivergence(
			reply.tokens,
			mapStudyAgreementTokens(row.entries, vocabulary),
		)
		const entry = divergence === undefined ? undefined : row.entries[divergence.position]
		return {
			id: reply.id,
			positions: row.entries.length,
			before: row.entries.slice(0, divergence?.position).filter(matchesStudyAgreementDecisive)
				.length,
			divergence,
			margin: entry === undefined ? undefined : computeStudyAgreementMargin(entry),
			decisive: entry !== undefined && matchesStudyAgreementDecisive(entry),
		}
	})
}

/**
 * Builds a planted copy of Ollama's tokens on one row: the runner-up of the alternatives placed at the
 * row's first position of the asked class.
 * @param row - The recording's row.
 * @param decisive - If `true`, the first decisive position; if `false`, the first non-decisive one.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns The row's id, the planted position, and the copy.
 * @throws Thrown when the row holds no position of the class with a runner-up, or a token maps to no single id.
 * @example buildStudyQwen35ImagePlant(row, true, vocabulary).tokens
 */
export function buildStudyQwen35ImagePlant(
	row: Pick<StudyQwen35Greedy, 'id' | 'entries'>,
	decisive: boolean,
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	const position = row.entries.findIndex(
		(entry) => matchesStudyAgreementDecisive(entry) === decisive,
	)
	const runner = row.entries[position]?.top[1]
	const [token] = runner === undefined ? [] : mapStudyAgreementTokens([runner], vocabulary)
	if (token === undefined)
		throw new Error(
			`${row.id} holds no ${decisive ? 'decisive' : 'non-decisive'} position with a runner-up`,
		)
	return {
		id: row.id,
		position,
		tokens: mapStudyAgreementTokens(row.entries, vocabulary).with(position, token),
	}
}

/**
 * Builds the identity control's sealed rows: under each scenario's id, the sealed row of the scenario
 * listed before it, the last scenario's row standing before the first.
 * @param scenarios - The rows read.
 * @param sealed - The sealed replays' rows.
 * @returns One row a scenario, in order.
 * @throws Thrown when the replays hold no row of a scenario.
 * @example buildStudyQwen35ImageCrossed([], []) // []
 */
export function buildStudyQwen35ImageCrossed(
	scenarios: readonly string[],
	sealed: readonly StudyQwen35Greedy[],
): readonly StudyQwen35Greedy[] {
	return scenarios.map((id, index) => ({
		...findStudyQwen35Row(sealed, scenarios.at(index - 1) ?? id),
		id,
	}))
}

/**
 * Builds the bound control's copy of one recorded row: one log-probability at its last position
 * lowered by an offset.
 * @param row - The recording's row.
 * @param offset - The nats subtracted.
 * @param leading - If `true`, the first alternative's log-probability moves; if `false`, the recorded token's.
 * @returns A fresh row; the input stays unchanged.
 * @throws Thrown when the row holds no last position with an alternative.
 * @example buildStudyQwen35ImageDrift(row, 2e-3, false).id // row.id
 */
export function buildStudyQwen35ImageDrift(
	row: StudyQwen35Greedy,
	offset: number,
	leading: boolean,
): StudyQwen35Greedy {
	const entry = row.entries.at(-1)
	const first = entry?.top[0]
	if (entry === undefined || first === undefined)
		throw new Error(`${row.id} holds no last position with an alternative`)
	const moved = leading
		? { ...entry, top: entry.top.with(0, { ...first, logprob: first.logprob - offset }) }
		: { ...entry, logprob: entry.logprob - offset }
	return { ...row, entries: row.entries.with(-1, moved) }
}

/**
 * Checks whether a margin is finite and lies outside the band around `STUDY_AGREEMENT_MARGIN`: at
 * most that margin less `STUDY_QWEN35_IMAGE_BAND`, or at least their sum.
 * @param margin - Ollama's margin in nats, absent where a position reports no runner-up.
 * @returns True if the margin takes a class; false otherwise.
 * @example matchesStudyQwen35ImageClear(1.005) // false
 */
export function matchesStudyQwen35ImageClear(margin: number | undefined): boolean {
	return (
		margin !== undefined &&
		Number.isFinite(margin) &&
		(margin <= STUDY_AGREEMENT_MARGIN - STUDY_QWEN35_IMAGE_BAND ||
			margin >= STUDY_AGREEMENT_MARGIN + STUDY_QWEN35_IMAGE_BAND)
	)
}

/**
 * Reads the profile the Qwen3.5 sets run under, `studies/qwen35/profiles/qwen35.json`.
 * @returns The parsed profile.
 */
export async function readStudyQwen35Profile(): Promise<StudyProfile> {
	return parseStudyProfile(
		parseJSON(
			await readFile(join(WORKSPACE_ROOT, 'studies', 'qwen35', 'profiles', 'qwen35.json'), 'utf8'),
		),
	)
}

/**
 * Reads one Qwen3.5 set from its committed files: its declaration, and its three digests.
 * @param name - The set's name, which names its study directory.
 * @returns The declaration, the scenario files and rubric as bytes, and the digests keyed `fixtures`, `rubric`, and `files`.
 */
export async function readStudyQwen35Set(name: string) {
	const declaration = await readStudyDeclaration(WORKSPACE_ROOT, name)
	const files = await readStudySetFiles([
		...declaration.definition.scenarios.map((id) => `studies/qwen35/scenarios/${id}.json`),
		`studies/${name}/rubric.json`,
	])
	return {
		declaration,
		files,
		digests: {
			fixtures: computeStudyFixtureDigest(declaration.definition, declaration.fixtures),
			rubric: hashStudyBytes(encodeStudyJSON(declaration.rubric)),
			files: computeStudySetDigest(toStudySetEntries(files)),
		},
	}
}

/** Holds one request a sealed Qwen3.5 scenario sends: its set, its scenario, its route, and its parsed body with the body's options. */
export interface StudyQwen35Request {
	readonly set: string
	readonly scenario: string
	readonly route: string
	readonly body: Readonly<Record<string, unknown>>
	readonly options: Readonly<Record<string, unknown>>
}

/**
 * Reads the request each scenario of every sealed Qwen3.5 set sends, in each declaration's order.
 * @returns The requests.
 * @throws Thrown when a scenario holds no goal input with a route and a JSON object body with options.
 */
export async function readStudyQwen35Requests(): Promise<readonly StudyQwen35Request[]> {
	const sets = await Promise.all(STUDY_QWEN35_SETS.map((name) => readStudyQwen35SetRequests(name)))
	return sets.flat()
}

/**
 * Reads the request each scenario of one sealed Qwen3.5 set sends, in its declaration's order,
 * the supplement's included, which `STUDY_QWEN35_SETS` does not name.
 * @param name - The set's name, which names its study directory.
 * @returns The requests.
 * @throws Thrown when a scenario holds no goal input with a route and a JSON object body with options.
 * @example (await readStudyQwen35SetRequests(STUDY_QWEN35_ADDENDA))[0]?.set // 'addenda'
 */
export async function readStudyQwen35SetRequests(
	name: string,
): Promise<readonly StudyQwen35Request[]> {
	const { declaration } = await readStudyQwen35Set(name)
	return declaration.scenarios.map((scenario) => {
		const input = scenario.goals[0]?.input
		const body = isRecord(input) && isString(input.body) ? parseJSON(input.body) : undefined
		if (!isRecord(input) || !isString(input.route) || !isRecord(body) || !isRecord(body.options))
			throw new Error(`Scenario ${scenario.id} sends no request`)
		return {
			set: declaration.definition.name,
			scenario: scenario.id,
			route: input.route,
			body,
			options: body.options,
		}
	})
}

/** Holds one stratum a Qwen3.5 rubric declares: its name, and the scenario ids of each role. */
export interface StudyQwen35Stratum {
	readonly stratum: string
	readonly main: readonly string[]
	readonly reserve: readonly string[]
	readonly open: readonly string[]
	readonly control: readonly string[]
}

/**
 * Reads the strata a Qwen3.5 rubric declares in its `stratum` criteria.
 * @param criteria - The rubric's criteria.
 * @returns Each stratum with its scenario ids by role.
 */
export function readStudyQwen35Strata(
	criteria: StudyRubric['criteria'],
): readonly StudyQwen35Stratum[] {
	return criteria
		.map((criterion): unknown => criterion.assertion)
		.filter(isRecord)
		.filter((assertion) => assertion.rule === 'stratum')
		.map((assertion) => ({
			stratum: String(assertion.stratum),
			main: (isArray(assertion.main) ? assertion.main : []).filter(isString),
			reserve: (isArray(assertion.reserve) ? assertion.reserve : []).filter(isString),
			open: (isArray(assertion.open) ? assertion.open : []).filter(isString),
			control: (isArray(assertion.control) ? assertion.control : []).filter(isString),
		}))
}

/**
 * Names the size classes of each picture the image requests send, read from each PNG's header
 * against llama.cpp's size rule: a picture whose sides are multiples of 32 within the pixel limits
 * is `unresized`, one past 4,194,304 pixels `large`, one under 8,192 pixels `grown`, one taller than
 * wide `portrait`, and one wider than tall with an uneven width `landscape`.
 * @param requests - The image set's requests.
 * @returns The classes any sent picture falls in, sorted.
 */
export function collectStudyQwen35Classes(
	requests: readonly StudyQwen35Request[],
): readonly string[] {
	const sizes = requests
		.flatMap((request) => (isArray(request.body.images) ? request.body.images : []))
		.map((image) => {
			const header = Buffer.from(String(image), 'base64')
			return { width: header.readUInt32BE(16), height: header.readUInt32BE(20) }
		})
	return [
		...new Set(
			sizes.flatMap(({ width, height }) => {
				const area = width * height
				return [
					...(width % 32 === 0 && height % 32 === 0 && area >= 8_192 && area <= 4_194_304
						? ['unresized']
						: []),
					...(area > 4_194_304 ? ['large'] : []),
					...(area < 8_192 ? ['grown'] : []),
					...(height > width ? ['portrait'] : []),
					...(width > height && width % 32 !== 0 ? ['landscape'] : []),
				]
			}),
		),
	].toSorted()
}

/** Configures the Qwen3.5 protocol server: the model it lists, its digest, the video memory it reports, and the log file it appends draft lines to. */
export interface StudyQwen35ServerOptions {
	readonly model: string
	readonly digest: string
	readonly vram: number
	readonly log: string
}

/**
 * Builds the server the Qwen3.5 driver's proofs and rehearsal answer from, which speaks the routes
 * the driver sends: `/api/version`, `/api/tags`, `/api/ps`, `/api/chat`, and `/api/generate`. A
 * generate or chat request is answered with one fixed reply, and a request whose options ask for
 * draft tokens appends `llama-server`'s acceptance line to the log after the reply, as a daemon
 * relays it.
 * @param options - The listed model, its digest, the reported `size_vram`, and the log file.
 * @returns The unstarted server, for `createLoopback` or a fixed port.
 */
export function createStudyQwen35Server(options: StudyQwen35ServerOptions) {
	return createWebServer((request, response) => {
		const chunks: Buffer[] = []
		request.on('data', (chunk: Buffer) => chunks.push(chunk))
		request.on('end', () => {
			const body = parseJSON(Buffer.concat(chunks).toString('utf8'))
			const settings = isRecord(body) && isRecord(body.options) ? body.options : undefined
			const reply =
				request.url === '/api/version'
					? { version: '0.0.0' }
					: request.url === '/api/tags'
						? { models: [{ name: options.model, digest: options.digest }] }
						: request.url === '/api/ps'
							? { models: [{ name: options.model, size_vram: options.vram }] }
							: { model: options.model, done: true, prompt_eval_count: 3, eval_count: 1 }
			response.writeHead(200, { 'content-type': 'application/json' })
			response.end(JSON.stringify(reply))
			if (isNumber(settings?.draft_num_predict) && settings.draft_num_predict > 0)
				appendFileSync(
					options.log,
					'slot print_timing: id  0 | task 0 | draft acceptance = 0.50000 (    3 accepted /     6 generated), mean len =  2.00\n',
				)
		})
	})
}

/**
 * Builds one Qwen3.5 trial against its protocol server: a started server, a session over the
 * tracked profile pointed at it, and a goal context whose meter is Study's own and whose evidence a
 * recorder keeps.
 * @param options - The digest the server lists, when it differs from the profile's, and the video memory it reports.
 * @returns The session, the context, the recorder of evidence rows, and the profile's model, with a teardown.
 */
export async function createStudyQwen35Trial(
	options: { readonly digest?: string; readonly vram?: number } = {},
) {
	const profile = await readStudyQwen35Profile()
	const provider = profile.provider
	if (provider === undefined) throw new Error('The Qwen3.5 profile names no provider')
	const scratch = createScratch({ prefix: 'learn-study-qwen35-' })
	const log = join(scratch.path, 'daemon.log')
	writeFileSync(log, '')
	const loopback = await createLoopback(
		createStudyQwen35Server({
			model: provider.model,
			digest: options.digest ?? provider.digest.model ?? '',
			vram: options.vram ?? 0,
			log,
		}),
	)
	const served = {
		...profile,
		provider: { ...provider, url: loopback.url },
		settings: { log },
	}
	const control = new StudyControl()
	const scope = new StudyScope({ limit: profile.bounds.goal, control, label: 'Goal' })
	const meter = new StudyMeter({ request: profile.bounds.request, scopes: [scope], control })
	const rows = createRecorder<[StudyEvidence]>()
	const session = new StudyQwen35Session({
		...STUDY_GENERATION_MODULES,
		profile: served,
		directory: scratch.path,
		settings: served.settings,
		signal: control.signal,
	})
	return {
		model: provider.model,
		rows,
		session,
		context: {
			signal: control.signal,
			meter,
			evidence: { append: async (row: StudyEvidence) => rows.handler(row) },
		},
		async destroy() {
			await session.close()
			meter.close()
			scope.close()
			control.close()
			await loopback.destroy()
			await destroyScratch(scratch)
		},
	}
}

/** Pins one committed Qwen3.5 fixture: its path, and the SHA-256 of its committed bytes. */
export interface StudyQwen35Pin {
	readonly path: string
	readonly digest: string
}

/**
 * Pins the committed replay of each step 1 set learn reads against Ollama: one sealed result a
 * scenario, rendered on 2026-11-29 from the sets' sealed results under the ignored `tmp/studies/`.
 */
export const STUDY_QWEN35_REPLAYS: Readonly<
	Record<'renders' | 'replies' | 'draft' | 'penalty', StudyQwen35Pin>
> = Object.freeze({
	renders: {
		path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'renders.json'),
		digest: 'c7eaac1859982f5ff92c8df78f68f6e217288dbdc65a9410b69ae8fc641e277a',
	},
	replies: {
		path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'replies.json'),
		digest: '0e473ada5516f9a8e78c372dcbe9c4f24a9a5c667494dfe35040e9b22ce44898',
	},
	draft: {
		path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'draft.json'),
		digest: '2ea5bbfe445b24d129439609c788f5a42f0ac35c95f82e4d82e71f5728053c21',
	},
	penalty: {
		path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'penalty.json'),
		digest: '26b628451209b6f42a0f1035602822d13808b6dff77d52f5bae76726ffe44ac5',
	},
})

/**
 * Pins the committed replay of claim 4's successor reading: the `addenda` supplement's `parse` rows,
 * its main `thinking` rows and the joined reserve row `addenda-013`, one sealed result a scenario,
 * rendered on 2026-11-29 from the sealed results under the ignored `tmp/studies/addenda/`.
 */
export const STUDY_QWEN35_THINKING_REPLAY: StudyQwen35Pin = Object.freeze({
	path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'thinking.json'),
	digest: '91b8c2fc4ae6c099b069ba346879e35821b6ef171b1cc7dbd54756b69dab5b77',
})

/**
 * Holds the class the supplement's count of 2026-11-29 gives each row of claim 4's successor reading:
 * the supplement's `parse` rows, and the `replies` set's main rows of the `thinking` class.
 */
export const STUDY_QWEN35_THINKING_JOURNAL: Readonly<Record<string, string>> = Object.freeze({
	'addenda-001': 'cut-thinking',
	'addenda-002': 'cut-thinking',
	'addenda-003': 'thinking',
	'addenda-004': 'cut-thinking',
	'addenda-005': 'cut-thinking',
	'addenda-006': 'cut-thinking',
	'addenda-007': 'cut-thinking',
	'addenda-008': 'cut-thinking',
	'addenda-009': 'cut-thinking',
	'addenda-010': 'cut-thinking',
	'addenda-011': 'cut-thinking',
	'addenda-012': 'thinking',
	'addenda-013': 'thinking',
	'replies-033': 'thinking',
	'replies-037': 'thinking',
})

/**
 * Pins learn's committed greedy runs on the 0.8B files in the fast mode, for the draft claim and the
 * penalty claim, each recorded before any comparison with Ollama's replay.
 */
export const STUDY_QWEN35_ROWS: Readonly<Record<'draft' | 'penalty', StudyQwen35Pin>> =
	Object.freeze({
		draft: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'draftRows.json'),
			digest: '4935987b4aabd51e3acfd61a12f84028df45085594d3643c8a69341f15d83338',
		},
		penalty: {
			path: join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'penaltyRows.json'),
			digest: '0bd0465e2e37b552ed1049700ef8ebc84e8da753b4ddd7b8afc041140036c611',
		},
	})

/** Holds Ollama's version and the model manifest digest every step 1 result was recorded under. */
export const STUDY_QWEN35_IDENTITY = Object.freeze({
	version: '0.40.19',
	digest: '894ca12faf0f2686487a4bc2f8bd839c2b4ae17464364ec4466804d63c98466c',
})

/**
 * Holds the SHA-256 of the draft file the recording's store names, `qwen3.5:0.8b`'s draft blob, which
 * learn's drafted runs read.
 */
export const STUDY_QWEN35_DRAFT_DIGEST =
	'b0108ebdcf5adea94899909c0cd6c12565f079f819991e68e464cb2e69a5d93d'

/**
 * Holds how learn's rows ran the 0.8B files: the backbone's cache rows, each executor's Node
 * workers, and the output row of the draft's joining matrix the planted wrong row replaces.
 */
export const STUDY_QWEN35_RUN = Object.freeze({ limit: 256, workers: 15, row: 0 })

/**
 * Holds what claim 3's narrowed reading pins on a main row it excludes: the segment Ollama writes for
 * a wire tool's own `items`, and the byte offset at which such a row first differs from learn's
 * render, as recorded on 2026-11-29. The offset is one past `RENDERS_SEGMENT_START`, because the
 * segment and the text of learn's render it displaces both open with a quotation mark.
 */
export const STUDY_QWEN35_EXCLUSION = Object.freeze({
	segment: '"items": {"type": "string"}, ',
	offset: RENDERS_SEGMENT_START + 1,
})

/** Names the reply classes the replies rubric reads, in the order a reply takes the first it fits. */
export const STUDY_QWEN35_CLASSES: readonly string[] = Object.freeze([
	'refused',
	'cut-tag',
	'cut-call',
	'call',
	'cut-thinking',
	'cut',
	'thinking',
	'content',
])

/** Lists the tags a reply cut at its cap can end inside, as the replies rubric names them. */
export const STUDY_QWEN35_TAGS: readonly string[] = Object.freeze([
	'<think>',
	'</think>',
	'<tool_call>',
	'</tool_call>',
	'<function=',
	'<parameter=',
	'</parameter>',
	'</function>',
])

/** Holds one scenario's sealed result: its scenario, its result and seal ids, and its creation date. */
export interface StudyQwen35Source {
	readonly scenario: string
	readonly result: string
	readonly seal: string
	readonly date: string
}

/** Holds one committed replay: its sources, and one row a scenario. */
export interface StudyQwen35Replay<TRow> {
	readonly sources: readonly StudyQwen35Source[]
	readonly rows: readonly TRow[]
}

/** Holds what a renders replay keeps of one scenario: Ollama's rendered prompt and the reply's status. */
export interface StudyQwen35Render {
	readonly id: string
	readonly status: number
	readonly prompt: string
}

/** Holds one tool call as a comparison reads it: its name and its arguments, with no id. */
export interface StudyQwen35Call {
	readonly name: string
	readonly arguments: Readonly<Record<string, unknown>>
}

/** Holds a reply as a parser reads it: its reasoning, its content, and its calls. */
export interface StudyQwen35Parse {
	readonly thinking: string
	readonly content: string
	readonly calls: readonly StudyQwen35Call[]
}

/**
 * Holds what a replies replay keeps of one scenario: the status, the prompt and completion counts, the
 * finish reason, Ollama's parsed message, and the retained token texts in order.
 */
export interface StudyQwen35Reply {
	readonly id: string
	readonly status: number
	readonly prompt: number
	readonly completion: number
	readonly reason: string
	readonly message: StudyQwen35Parse
	readonly tokens: readonly string[]
}

/** Holds one position of a greedy replay row: the entry and its alternatives, as the replay writes them. */
export interface StudyQwen35Greedy {
	readonly id: string
	readonly status: number
	readonly prompt: number
	readonly completion: number
	readonly reason: string
	readonly entries: readonly StudyAgreementEntry[]
	readonly drafts: readonly StudyQwen35Draft[]
}

/** Holds one of learn's greedy runs: the tokens it yielded, why it ended, and the drafter's counts. */
export interface StudyQwen35Run {
	readonly tokens: readonly number[]
	readonly reason: string
	readonly drafter?: Readonly<{ accepted: number; generated: number }>
}

/** Holds learn's runs of one draft pair's prompt: without the draft, with it, and with the planted wrong row. */
export interface StudyQwen35DraftRow {
	readonly pair: string
	readonly prompt: number
	readonly plain: StudyQwen35Run
	readonly drafted: StudyQwen35Run
	readonly faulted: StudyQwen35Run
}

/** Holds learn's runs of one penalty row's prompt: at the sealed presence penalty, and at none. */
export interface StudyQwen35PenaltyRow {
	readonly id: string
	readonly prompt: number
	readonly penalized: StudyQwen35Run
	readonly plain: StudyQwen35Run
}

/** Holds a rows file: the base and draft digests learn ran, and one row a prompt. */
export interface StudyQwen35Rows<TRow> {
	readonly model: string
	readonly draft?: string
	readonly faulted?: string
	readonly rows: readonly TRow[]
}

/**
 * Parses a replay's committed JSON text, admitting the whole value against its shape.
 * @param text - The text.
 * @param parse - The parser of one row.
 * @returns The replay, or undefined when the text is no JSON, a member is missing, malformed, or undeclared, or a row does not parse.
 * @example parseStudyQwen35Replay('{}', parseStudyQwen35Render) // undefined
 */
export function parseStudyQwen35Replay<TRow>(
	text: string,
	parse: (value: unknown) => TRow | undefined,
): StudyQwen35Replay<TRow> | undefined {
	const value = parseJSON(text)
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['version', 'sources', 'rows']) ||
		value.version !== '1' ||
		!isArray(value.sources) ||
		!isArray(value.rows)
	)
		return undefined
	const sources = value.sources.flatMap((source) =>
		isRecord(source) &&
		matchesStudyKeys(source, ['scenario', 'result', 'seal', 'date']) &&
		isString(source.scenario) &&
		isString(source.result) &&
		isString(source.seal) &&
		isString(source.date)
			? [
					{
						scenario: source.scenario,
						result: source.result,
						seal: source.seal,
						date: source.date,
					},
				]
			: [],
	)
	const rows = value.rows.flatMap((row) => {
		const parsed = parse(row)
		return parsed === undefined ? [] : [parsed]
	})
	return sources.length === value.sources.length && rows.length === value.rows.length
		? { sources, rows }
		: undefined
}

/**
 * Parses one row of a renders replay.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35Render({ id: 'renders-001', status: 200, prompt: '' })?.status // 200
 */
export function parseStudyQwen35Render(value: unknown): StudyQwen35Render | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'status', 'prompt']) &&
		isString(value.id) &&
		isNumber(value.status) &&
		isString(value.prompt)
		? { id: value.id, status: value.status, prompt: value.prompt }
		: undefined
}

/**
 * Parses one tool call of a replay's message, or of a rows file.
 * @param value - The parsed call.
 * @returns The call, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35Call({ name: 'refund', arguments: {} })?.name // 'refund'
 */
export function parseStudyQwen35Call(value: unknown): StudyQwen35Call | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['name', 'arguments']) &&
		isString(value.name) &&
		isRecord(value.arguments)
		? { name: value.name, arguments: value.arguments }
		: undefined
}

/**
 * Parses one row of a replies replay.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35Reply({}) // undefined
 */
export function parseStudyQwen35Reply(value: unknown): StudyQwen35Reply | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, [
			'id',
			'status',
			'prompt',
			'completion',
			'reason',
			'message',
			'tokens',
		]) ||
		!isString(value.id) ||
		!isNumber(value.status) ||
		!isNumber(value.prompt) ||
		!isNumber(value.completion) ||
		!isString(value.reason) ||
		!isArray(value.tokens) ||
		!value.tokens.every(isString) ||
		!isRecord(value.message) ||
		!matchesStudyKeys(value.message, ['thinking', 'content', 'calls']) ||
		!isString(value.message.thinking) ||
		!isString(value.message.content) ||
		!isArray(value.message.calls)
	)
		return undefined
	const calls = value.message.calls.flatMap((call) => {
		const parsed = parseStudyQwen35Call(call)
		return parsed === undefined ? [] : [parsed]
	})
	return calls.length === value.message.calls.length
		? {
				id: value.id,
				status: value.status,
				prompt: value.prompt,
				completion: value.completion,
				reason: value.reason,
				message: { thinking: value.message.thinking, content: value.message.content, calls },
				tokens: value.tokens.filter(isString),
			}
		: undefined
}

/**
 * Parses one row of a greedy replay: a draft or penalty row, each position as
 * `renderStudyAgreementEntry` text, with the daemon log's draft lines.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared, or a position does not parse.
 * @example parseStudyQwen35Greedy({}) // undefined
 */
export function parseStudyQwen35Greedy(value: unknown): StudyQwen35Greedy | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, [
			'id',
			'status',
			'prompt',
			'completion',
			'reason',
			'entries',
			'drafts',
		]) ||
		!isString(value.id) ||
		!isNumber(value.status) ||
		!isNumber(value.prompt) ||
		!isNumber(value.completion) ||
		!isString(value.reason) ||
		!isArray(value.entries) ||
		!isArray(value.drafts)
	)
		return undefined
	const entries = value.entries.flatMap((entry) => {
		const parsed = isString(entry) ? parseStudyAgreementEntry(entry) : undefined
		return parsed === undefined ? [] : [parsed]
	})
	const drafts = value.drafts.flatMap((draft) =>
		isRecord(draft) &&
		matchesStudyKeys(draft, ['accepted', 'generated', 'line']) &&
		isNumber(draft.accepted) &&
		isNumber(draft.generated) &&
		isString(draft.line)
			? [{ accepted: draft.accepted, generated: draft.generated, line: draft.line }]
			: [],
	)
	return entries.length === value.entries.length && drafts.length === value.drafts.length
		? {
				id: value.id,
				status: value.status,
				prompt: value.prompt,
				completion: value.completion,
				reason: value.reason,
				entries,
				drafts,
			}
		: undefined
}

/**
 * Parses one of learn's runs from a rows file.
 * @param value - The parsed run.
 * @returns The run, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35Run({ tokens: [1], reason: 'limit' })?.tokens // [1]
 */
export function parseStudyQwen35Run(value: unknown): StudyQwen35Run | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['tokens', 'reason', 'drafter']) ||
		!isArray(value.tokens) ||
		!value.tokens.every(isNumber) ||
		!isString(value.reason)
	)
		return undefined
	const run = { tokens: value.tokens.filter(isNumber), reason: value.reason }
	const { drafter } = value
	if (drafter === undefined) return run
	return isRecord(drafter) &&
		matchesStudyKeys(drafter, ['accepted', 'generated']) &&
		isNumber(drafter.accepted) &&
		isNumber(drafter.generated)
		? { ...run, drafter: { accepted: drafter.accepted, generated: drafter.generated } }
		: undefined
}

/**
 * Parses one row of the draft rows file.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35DraftRow({}) // undefined
 */
export function parseStudyQwen35DraftRow(value: unknown): StudyQwen35DraftRow | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['pair', 'prompt', 'plain', 'drafted', 'faulted']) ||
		!isString(value.pair) ||
		!isNumber(value.prompt)
	)
		return undefined
	const plain = parseStudyQwen35Run(value.plain)
	const drafted = parseStudyQwen35Run(value.drafted)
	const faulted = parseStudyQwen35Run(value.faulted)
	return plain === undefined || drafted === undefined || faulted === undefined
		? undefined
		: { pair: value.pair, prompt: value.prompt, plain, drafted, faulted }
}

/**
 * Parses one row of the penalty rows file.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35PenaltyRow({}) // undefined
 */
export function parseStudyQwen35PenaltyRow(value: unknown): StudyQwen35PenaltyRow | undefined {
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['id', 'prompt', 'penalized', 'plain']) ||
		!isString(value.id) ||
		!isNumber(value.prompt)
	)
		return undefined
	const penalized = parseStudyQwen35Run(value.penalized)
	const plain = parseStudyQwen35Run(value.plain)
	return penalized === undefined || plain === undefined
		? undefined
		: { id: value.id, prompt: value.prompt, penalized, plain }
}

/**
 * Parses a rows file's committed JSON text.
 * @param text - The text.
 * @param parse - The parser of one row.
 * @returns The rows file, or undefined when the text is no JSON, a member is missing, malformed, or undeclared, or a row does not parse.
 * @example parseStudyQwen35Rows('{}', parseStudyQwen35DraftRow) // undefined
 */
export function parseStudyQwen35Rows<TRow>(
	text: string,
	parse: (value: unknown) => TRow | undefined,
): StudyQwen35Rows<TRow> | undefined {
	const value = parseJSON(text)
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['version', 'model', 'draft', 'faulted', 'rows']) ||
		value.version !== '1' ||
		!isString(value.model) ||
		(value.draft !== undefined && !isString(value.draft)) ||
		(value.faulted !== undefined && !isString(value.faulted)) ||
		!isArray(value.rows)
	)
		return undefined
	const rows = value.rows.flatMap((row) => {
		const parsed = parse(row)
		return parsed === undefined ? [] : [parsed]
	})
	return rows.length === value.rows.length
		? {
				model: value.model,
				...(isString(value.draft) ? { draft: value.draft } : {}),
				...(isString(value.faulted) ? { faulted: value.faulted } : {}),
				rows,
			}
		: undefined
}

/**
 * Reads a committed Qwen3.5 fixture's text and the SHA-256 of its bytes.
 * @param pin - The fixture's pin.
 * @returns The text and its digest.
 * @example (await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.renders)).digest.length // 64
 */
export async function readStudyQwen35Fixture(
	pin: StudyQwen35Pin,
): Promise<{ readonly text: string; readonly digest: string }> {
	const text = await readFile(pin.path, 'utf8')
	return { text, digest: hashStudyBytes(text) }
}

/**
 * Builds the conversation a sealed Ollama chat body carries, as learn's chat format reads it.
 * @remarks
 * A tool turn's `tool_name` has no member of `Message` and no part of the `qwen3.5` renderer's text, so it is dropped. Each call takes an id from its position.
 * @param body - The request body.
 * @returns The messages.
 * @throws Thrown when a message holds a role, a member, or a call this reading does not read.
 * @example buildStudyQwen35Messages({ messages: [{ role: 'user', content: 'Hi' }] })[0]?.role // 'user'
 */
export function buildStudyQwen35Messages(
	body: Readonly<Record<string, unknown>>,
): readonly Message[] {
	return (isArray(body.messages) ? body.messages : []).map((value, position) => {
		const role = isRecord(value) ? MESSAGE_ROLES.find((entry) => entry === value.role) : undefined
		if (
			!isRecord(value) ||
			role === undefined ||
			!matchesStudyKeys(value, ['role', 'content', 'thinking', 'tool_calls', 'tool_name']) ||
			!isString(value.content) ||
			(value.thinking !== undefined && !isString(value.thinking)) ||
			(value.tool_calls !== undefined && !isArray(value.tool_calls))
		)
			throw new Error(`Message ${position} is none this reading reads`)
		const calls = (isArray(value.tool_calls) ? value.tool_calls : []).map((call, index) => {
			const target = isRecord(call) ? call.function : undefined
			if (!isRecord(target) || !isString(target.name) || !isRecord(target.arguments))
				throw new Error(`Call ${index} of message ${position} is none this reading reads`)
			return { id: `call-${position}-${index}`, name: target.name, arguments: target.arguments }
		})
		return {
			id: `m${position}`,
			role,
			content: value.content,
			...(isString(value.thinking) ? { thinking: value.thinking } : {}),
			...(value.tool_calls === undefined ? {} : { calls }),
		}
	})
}

/**
 * Builds the chat format options a sealed Ollama chat body carries: its `think` switch, and its tools
 * as the definitions `ProviderRequest` holds.
 * @remarks
 * A tool definition holds a name, a description, and parameters. A wire tool's own `items`, which
 * `ToolDefinition` has no member for, is left out, so a render differs where Ollama writes it.
 * @param body - The request body.
 * @returns The options, each member absent where the body holds none.
 * @throws Thrown when a tool is none this reading reads.
 * @example buildStudyQwen35Options({ think: false }).think // false
 */
export function buildStudyQwen35Options(
	body: Readonly<Record<string, unknown>>,
): ChatFormatOptions {
	const tools: ProviderRequest['tools'] = (isArray(body.tools) ? body.tools : []).map(
		(value, position) => {
			const target = isRecord(value) ? value.function : undefined
			if (
				!isRecord(target) ||
				!matchesStudyKeys(target, ['name', 'description', 'parameters']) ||
				!isString(target.name) ||
				(target.description !== undefined && !isString(target.description)) ||
				(target.parameters !== undefined && !isRecord(target.parameters))
			)
				throw new Error(`Tool ${position} is none this reading reads`)
			return {
				name: target.name,
				...(isString(target.description) ? { description: target.description } : {}),
				...(isRecord(target.parameters) ? { parameters: target.parameters } : {}),
			}
		},
	)
	return {
		...(typeof body.think === 'boolean' ? { think: body.think } : {}),
		...(body.tools === undefined ? {} : { tools }),
	}
}

/**
 * Finds where two texts first differ.
 * @param expected - The text one side holds.
 * @param actual - The text the other side holds.
 * @returns Undefined when the texts are equal; otherwise the byte offset of the first difference in UTF-8, with the 40 characters of each side from 10 characters before it.
 * @example findStudyDifference('ab', 'ac')?.offset // 1
 */
export function findStudyDifference(
	expected: string,
	actual: string,
): Readonly<{ offset: number; expected: string; actual: string }> | undefined {
	if (expected === actual) return undefined
	const found = Array.from(expected).findIndex(
		(character, index) => character !== Array.from(actual)[index],
	)
	const units = Array.from(expected)
		.slice(0, found < 0 ? undefined : found)
		.join('')
	const start = Math.max(0, units.length - 10)
	return {
		offset: Buffer.byteLength(units),
		expected: expected.slice(start, start + 40),
		actual: actual.slice(start, start + 40),
	}
}

/**
 * Moves one key of a tool out of Go's order: the function's `name` moves after its other members.
 * @param tool - The tool, as `buildGoTool` builds it.
 * @returns The tool with that key moved.
 * @throws Thrown when the tool holds no `function` object with a `name`.
 * @example reorderStudyQwen35Tool(buildGoTool({ name: 'refund' }))
 */
export function reorderStudyQwen35Tool(tool: GoObject): GoObject {
	const target = learn.findGoMember(tool, 'function')
	if (
		target === undefined ||
		target === null ||
		typeof target !== 'object' ||
		isArray<GoValue>(target) ||
		learn.findGoMember(target, 'name') === undefined
	)
		throw new Error('The tool holds no function to reorder')
	const moved: GoObject = {
		members: [
			...target.members.filter(([key]) => key !== 'name'),
			...target.members.filter(([key]) => key === 'name'),
		],
	}
	return {
		members: tool.members.map(([key, value]): readonly [string, GoValue] =>
			key === 'function' ? [key, moved] : [key, value],
		),
	}
}

/**
 * Classes a reply as the replies rubric's `classify` rule reads it from Ollama's output alone.
 * @param row - The replay row.
 * @param think - The request body's `think` member.
 * @returns The first class of `STUDY_QWEN35_CLASSES` the reply fits.
 * @example classifyStudyQwen35Reply({ ...row, status: 500 }, undefined) // 'refused'
 */
export function classifyStudyQwen35Reply(row: StudyQwen35Reply, think: unknown): string {
	const raw = row.tokens.join('')
	const cut = row.reason === 'length'
	const prefixed = STUDY_QWEN35_TAGS.some((tag) =>
		Array.from({ length: tag.length - 1 }, (_, index) => tag.slice(0, index + 1)).some((prefix) =>
			raw.endsWith(prefix),
		),
	)
	if (row.status !== 200) return 'refused'
	if (cut && (prefixed || /<(?:function|parameter)=[^<>]*$/.test(raw))) return 'cut-tag'
	if (cut && raw.split('<tool_call>').length > raw.split('</tool_call>').length) return 'cut-call'
	if (row.reason === 'stop' && row.message.calls.length > 0) return 'call'
	if (cut && think !== false && !raw.includes('</think>')) return 'cut-thinking'
	if (cut) return 'cut'
	return row.message.thinking === '' ? 'content' : 'thinking'
}

/**
 * Selects the reply rows the sealed floors read: the main rows, the reserve rows of a class short of
 * its floor, and no row of a class still short.
 * @param rows - Each main and reserve scenario with its class, in scenario order.
 * @param main - The main scenarios.
 * @param floors - Each class's floor.
 * @returns The read scenarios in order, and each class still short with its rows.
 * @example selectStudyQwen35Replies([], [], { thinking: 6 }).waiting // [{ name: 'thinking', rows: [] }]
 */
export function selectStudyQwen35Replies(
	rows: ReadonlyArray<{ readonly scenario: string; readonly name: string }>,
	main: readonly string[],
	floors: Readonly<Record<string, unknown>>,
): Readonly<{
	read: readonly string[]
	waiting: ReadonlyArray<Readonly<{ name: string; rows: readonly string[] }>>
}> {
	const counted = Object.entries(floors).map(([name, floor]) => {
		const own = rows.filter((row) => row.name === name)
		const first = own.filter((row) => main.includes(row.scenario)).map((row) => row.scenario)
		const joined =
			first.length < Number(floor)
				? [
						...first,
						...own.filter((row) => !main.includes(row.scenario)).map((row) => row.scenario),
					]
				: first
		return { name, floor: Number(floor), rows: joined }
	})
	const waiting = counted
		.filter((entry) => entry.rows.length < entry.floor)
		.map((entry) => ({ name: entry.name, rows: entry.rows }))
	const short = new Set(waiting.map((entry) => entry.name))
	const joined = new Set(
		counted.filter((entry) => !short.has(entry.name)).flatMap((entry) => entry.rows),
	)
	return {
		read: rows
			.filter(
				(row) => !short.has(row.name) && (main.includes(row.scenario) || joined.has(row.scenario)),
			)
			.map((row) => row.scenario),
		waiting,
	}
}

/**
 * Finds the assertion of a Qwen3.5 rubric's rule.
 * @param criteria - The rubric's criteria.
 * @param rule - The rule's name, such as `counts`.
 * @returns The assertion.
 * @throws Thrown when no criterion states the rule.
 * @example findStudyQwen35Rule(criteria, 'decisive').margin // 1
 */
export function findStudyQwen35Rule(
	criteria: StudyRubric['criteria'],
	rule: string,
): Readonly<Record<string, unknown>> {
	const found = criteria
		.map((criterion): unknown => criterion.assertion)
		.filter(isRecord)
		.find((assertion) => assertion.rule === rule)
	if (found === undefined) throw new Error(`No criterion states the rule ${rule}`)
	return found
}

/**
 * Reads the sealed `replies` rows learn scores: each main and reserve reply classed by the rubric's
 * `classify` rule, then selected under its `floors` rule.
 * @returns The rubric's class order, the main rows, the main rows' count per class, the rows read, and each class still short with its rows.
 * @throws Thrown when the rubric holds no class order or floors, or the committed replay does not parse.
 * @example (await readStudyQwen35Replies()).waiting // the classes short of their floor
 */
export async function readStudyQwen35Replies() {
	const set = await readStudyQwen35Set('replies')
	const assertions = set.declaration.rubric.criteria
		.map((criterion): unknown => criterion.assertion)
		.filter(isRecord)
	const order = assertions.find((entry) => entry.rule === 'classify')?.order
	const floors = assertions.find((entry) => entry.rule === 'floors')?.floors
	const { text } = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)
	const replay = parseStudyQwen35Replay(text, parseStudyQwen35Reply)
	if (!isArray(order) || !isRecord(floors) || replay === undefined)
		throw new Error('The replies set holds no class order, floors, or replay')
	const strata = readStudyQwen35Strata(set.declaration.rubric.criteria)
	const main = strata.flatMap((stratum) => stratum.main)
	const reserve = strata.flatMap((stratum) => stratum.reserve)
	const requests = await readStudyQwen35Requests()
	const classed = [...main, ...reserve].toSorted().map((scenario) => ({
		scenario,
		name: classifyStudyQwen35Reply(
			findStudyQwen35Row(replay.rows, scenario),
			findStudyQwen35Body(requests, scenario).think,
		),
	}))
	const counts = Object.fromEntries(
		[
			...Map.groupBy(
				classed.filter((row) => main.includes(row.scenario)),
				(row) => row.name,
			),
		].map(([name, rows]) => [name, rows.length]),
	)
	return {
		order: order.filter(isString),
		main,
		counts,
		...selectStudyQwen35Replies(classed, main, floors),
	}
}

/**
 * Reads claim 4's successor reading: the `addenda` supplement's `parse` rows from their committed
 * replay, and the `replies` set's main rows of the `thinking` class its floors leave short. The
 * supplement rubric's `classify` rule classes each row, and its `thinking` floor is reported and not
 * applied.
 * @returns The rubric's class order, `thinking` floor, and `thinking` stratum, the supplement's row ids, the `replies` set's row ids, both sets' rows and requests, and each row's class by id.
 * @throws Thrown when the rubric holds no class order, floors, or `thinking` stratum, or a committed replay does not parse.
 * @example (await readStudyQwen35Thinking()).floor // 6
 */
export async function readStudyQwen35Thinking() {
	const { declaration } = await readStudyQwen35Set(STUDY_QWEN35_ADDENDA)
	const { criteria } = declaration.rubric
	const { order } = findStudyQwen35Rule(criteria, 'classify')
	const { floors } = findStudyQwen35Rule(criteria, 'floors')
	const stratum = readStudyQwen35Strata(criteria).find((entry) => entry.stratum === 'thinking')
	const supplement = parseStudyQwen35Replay(
		(await readStudyQwen35Fixture(STUDY_QWEN35_THINKING_REPLAY)).text,
		parseStudyQwen35Reply,
	)
	const recorded = parseStudyQwen35Replay(
		(await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.replies)).text,
		parseStudyQwen35Reply,
	)
	if (
		!isArray(order) ||
		!isRecord(floors) ||
		stratum === undefined ||
		supplement === undefined ||
		recorded === undefined
	)
		throw new Error('The supplement holds no class order, floors, thinking stratum, or replay')
	const reading = await readStudyQwen35Replies()
	const replies = reading.waiting
		.filter((entry) => entry.name === 'thinking')
		.flatMap((entry) => entry.rows)
		.filter((id) => reading.main.includes(id))
	const requests = [
		...(await readStudyQwen35SetRequests('replies')),
		...(await readStudyQwen35SetRequests(STUDY_QWEN35_ADDENDA)),
	]
	const rows = [...supplement.rows, ...replies.map((id) => findStudyQwen35Row(recorded.rows, id))]
	return {
		order: order.filter(isString),
		floor: Number(floors.thinking),
		stratum,
		supplement: supplement.rows.map((row) => row.id),
		replies,
		rows,
		requests,
		classes: Object.fromEntries(
			rows.map((row) => [
				row.id,
				classifyStudyQwen35Reply(row, findStudyQwen35Body(requests, row.id).think),
			]),
		),
	}
}

/**
 * Parses a reply with learn's `qwen3.5` format, fed Ollama's token texts one at a time, then ended.
 * @param body - The request body the reply answers.
 * @param tokens - The token texts, in order.
 * @returns What the parser read, calls without their ids, or the refusal's message.
 * @example parseStudyQwen35Tokens({ messages: [], think: false }, ['Hi'])
 */
export function parseStudyQwen35Tokens(
	body: Readonly<Record<string, unknown>>,
	tokens: readonly string[],
): StudyQwen35Parse | Readonly<{ refused: string }> {
	const outcome = attempt(() => {
		const parser = learn
			.createQwen35Format()
			.parse(buildStudyQwen35Messages(body), buildStudyQwen35Options(body))
		for (const token of tokens) parser.read(token)
		parser.stop()
		const { thinking, content, calls } = parser.result
		return {
			thinking,
			content,
			calls: calls.map((call) => ({ name: call.name, arguments: call.arguments })),
		}
	})
	return outcome.success ? outcome.value : { refused: String(outcome.error) }
}

/**
 * Pairs the scenarios a Qwen3.5 rubric records by their `pair` member, over some roles.
 * @param criteria - The rubric's criteria.
 * @param roles - The roles read, of `main`, `reserve`, `open`, and `control`.
 * @returns Each pair of those roles with the scenario of each stratum it records.
 * @example readStudyQwen35Pairs([], ['main']).size // 0
 */
export function readStudyQwen35Pairs(
	criteria: StudyRubric['criteria'],
	roles: readonly string[],
): ReadonlyMap<string, ReadonlyMap<string, string>> {
	const recorded = criteria.flatMap((criterion) => {
		const assertion: unknown = criterion.assertion
		return isRecord(assertion) &&
			assertion.rule === 'recorded' &&
			isString(assertion.pair) &&
			isString(assertion.stratum) &&
			isString(assertion.role) &&
			roles.includes(assertion.role)
			? [{ pair: assertion.pair, stratum: assertion.stratum, scenario: criterion.scenario }]
			: []
	})
	return new Map(
		[...Map.groupBy(recorded, (entry) => entry.pair)].map(([pair, entries]) => [
			pair,
			new Map(entries.map((entry) => [entry.stratum, entry.scenario])),
		]),
	)
}

/**
 * Finds where two token lists first differ.
 * @param left - One list.
 * @param right - The other.
 * @returns Undefined when the lists are equal; otherwise the first position where they differ, with each side's token there, absent past its end.
 * @example findStudyDivergence([1, 2], [1, 3])?.position // 1
 */
export function findStudyDivergence(
	left: readonly number[],
	right: readonly number[],
): Readonly<{ position: number; left?: number; right?: number }> | undefined {
	const length = Math.max(left.length, right.length)
	const position = Array.from({ length }, (_, index) => index).find(
		(index) => left[index] !== right[index],
	)
	if (position === undefined) return undefined
	const first = left[position]
	const second = right[position]
	return {
		position,
		...(first === undefined ? {} : { left: first }),
		...(second === undefined ? {} : { right: second }),
	}
}

/**
 * Holds learn's forced picks on one `presence` row: the prompt's count, and at each position before
 * the row's cut the pick under the sealed presence penalty and the pick at no penalty.
 */
export interface StudyQwen35PresenceRow {
	readonly id: string
	readonly prompt: number
	readonly penalized: readonly number[]
	readonly plain: readonly number[]
}

/**
 * Holds what one `presence` row reads from Ollama's output: learn's and Ollama's prompt counts,
 * Ollama's ids up to the row's cut, the decisive positions, and the decisive positions whose
 * unpenalized top token is the token Ollama emitted.
 */
export interface StudyQwen35PresenceReading {
	readonly id: string
	readonly prompt: number
	readonly evaluated: number
	readonly tokens: readonly number[]
	readonly decisive: readonly number[]
	readonly unmoved: readonly number[]
}

/**
 * Parses one row of the `presence` rows file.
 * @param value - The parsed row.
 * @returns The row, or undefined when a member is missing, malformed, or undeclared.
 * @example parseStudyQwen35PresenceRow({}) // undefined
 */
export function parseStudyQwen35PresenceRow(value: unknown): StudyQwen35PresenceRow | undefined {
	return isRecord(value) &&
		matchesStudyKeys(value, ['id', 'prompt', 'penalized', 'plain']) &&
		isString(value.id) &&
		isNumber(value.prompt) &&
		isArray(value.penalized) &&
		value.penalized.every(isNumber) &&
		isArray(value.plain) &&
		value.plain.every(isNumber)
		? {
				id: value.id,
				prompt: value.prompt,
				penalized: value.penalized.filter(isNumber),
				plain: value.plain.filter(isNumber),
			}
		: undefined
}

/**
 * Collects Ollama's ids of a `presence` row up to its cut: the first entry whose bytes map to no
 * single id, such as an entry that stands for several tokens.
 * @remarks
 * `readStudyAgreementClean` cuts at an entry that differs from its own top alternative, as each
 * position the penalty moves does, so it does not read these rows.
 * @param entries - The row's entries.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One id per entry before the cut, in order.
 * @example collectStudyQwen35PresenceIds([{ bytes: [33] }, { bytes: [34] }], new Map([['33', [33]]])) // [33]
 */
export function collectStudyQwen35PresenceIds(
	entries: ReadonlyArray<Pick<StudyAgreementEntry, 'bytes'>>,
	vocabulary: ReadonlyMap<string, readonly number[]>,
): readonly number[] {
	const cut = entries.findIndex(
		(entry) => vocabulary.get(renderStudyAgreementKey(entry.bytes))?.length !== 1,
	)
	return mapStudyAgreementTokens(cut < 0 ? entries : entries.slice(0, cut), vocabulary)
}

/**
 * Runs learn forced over one `presence` row: on the sealed prompt and on Ollama's ids up to the row's
 * cut. At each position, a sampler at temperature 0 and the presence penalty and a sampler at
 * temperature 0 alone pick from learn's next-token logits after the prompt and the ids before the
 * position, and read those same ids.
 * @param backbone - The backbone.
 * @param recorded - The replay row's id and entries.
 * @param body - The scenario's request body.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @param penalty - The presence penalty.
 * @returns The row's picks and learn's prompt count.
 * @throws Thrown when the body holds no prompt.
 * @example await runStudyQwen35PresenceRow(backbone, recorded, body, vocabulary, 1.5)
 */
export async function runStudyQwen35PresenceRow(
	backbone: learn.BackboneInterface,
	recorded: Pick<StudyQwen35Greedy, 'id' | 'entries'>,
	body: Readonly<Record<string, unknown>>,
	vocabulary: ReadonlyMap<string, readonly number[]>,
	penalty: number,
): Promise<StudyQwen35PresenceRow> {
	if (!isString(body.prompt)) throw new Error(`The request of ${recorded.id} holds no prompt`)
	const prompt = backbone.tokenizer.encode(body.prompt)
	const tokens = collectStudyQwen35PresenceIds(recorded.entries, vocabulary)
	const penalized = learn.createSampler({ temperature: 0, presence: penalty })
	const plain = learn.createSampler({ temperature: 0 })
	const picks: Array<Readonly<{ penalized: number; plain: number }>> = []
	for (const position of tokens.keys()) {
		const sequence = [...prompt, ...tokens.slice(0, position)]
		const logits = await backbone.predict(sequence)
		picks.push({
			penalized: penalized.sample(logits, sequence),
			plain: plain.sample(logits, sequence),
		})
	}
	return {
		id: recorded.id,
		prompt: prompt.length,
		penalized: picks.map((pick) => pick.penalized),
		plain: picks.map((pick) => pick.plain),
	}
}

/**
 * Collects what each `presence` row reads from Ollama's output: its ids up to the cut, the positions
 * the rubric's `decisive` rule reads as decisive, and those among them whose listed alternative with
 * the highest log-probability is, by bytes, the token Ollama emitted.
 * @param scenarios - The scenarios read.
 * @param replay - The `presence` replay's rows.
 * @param requests - The set's requests.
 * @param held - The index and the tokenizer `readStudyQwen35Vocabulary` reads.
 * @param rule - The rubric's `penalty`, `window`, and `margin`.
 * @returns One reading a scenario, in order.
 * @throws Thrown when a scenario holds no prompt, or a position before its cut holds no finite lead.
 * @example collectStudyQwen35PresenceReadings([], [], [], held, rule) // []
 */
export function collectStudyQwen35PresenceReadings(
	scenarios: readonly string[],
	replay: readonly StudyQwen35Greedy[],
	requests: readonly StudyQwen35Request[],
	held: Awaited<ReturnType<typeof readStudyQwen35Vocabulary>>,
	rule: Readonly<{ penalty: number; window: number; margin: number }>,
): readonly StudyQwen35PresenceReading[] {
	return scenarios.map((id) => {
		const recorded = findStudyQwen35Row(replay, id)
		const body = findStudyQwen35Body(requests, id)
		if (!isString(body.prompt)) throw new Error(`The request of ${id} holds no prompt`)
		const prompt = held.tokenizer.encode(body.prompt)
		const tokens = collectStudyQwen35PresenceIds(recorded.entries, held.vocabulary)
		const entries = recorded.entries.slice(0, tokens.length)
		const leads = computeStudyPenaltyLeads({ entries }, prompt, held.vocabulary, rule)
		if (!leads.every((lead) => Number.isFinite(lead)))
			throw new Error(`A position of ${id} holds no finite lead`)
		const decisive = leads.flatMap((lead, position) =>
			Number(lead) >= rule.margin ? [position] : [],
		)
		return {
			id,
			prompt: prompt.length,
			evaluated: recorded.prompt,
			tokens,
			decisive,
			unmoved: decisive.filter((position) => {
				const top = entries[position]?.top
					.toSorted((left, right) => right.logprob - left.logprob)
					.at(0)
				return (
					top !== undefined &&
					renderStudyAgreementKey(top.bytes) ===
						renderStudyAgreementKey(entries[position]?.bytes ?? [])
				)
			}),
		}
	})
}

/**
 * Reads the `presence` set from its sealed files and its committed replay, with each main row's reading
 * from Ollama's output. No pick of learn's enters it.
 * @returns The set, the replay and its digest, the main scenarios, the `decisive` rule's numbers, the requests, the index and tokenizer, and the main rows' readings.
 * @throws Thrown when the replay does not parse, or a main row does not read.
 * @example (await readStudyQwen35Presence()).main.length // 24
 */
export async function readStudyQwen35Presence() {
	const set = await readStudyQwen35Set(STUDY_QWEN35_PRESENCE)
	const { criteria } = set.declaration.rubric
	const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_PRESENCE_REPLAY)
	const replay = parseStudyQwen35Replay(text, parseStudyQwen35Greedy)
	if (replay === undefined) throw new Error(`${STUDY_QWEN35_PRESENCE_REPLAY.path} holds no replay`)
	const decisive = findStudyQwen35Rule(criteria, 'decisive')
	const rule = {
		penalty: Number(decisive.penalty),
		window: Number(decisive.window),
		margin: Number(decisive.margin),
	}
	const main = readStudyQwen35Strata(criteria).flatMap((stratum) => stratum.main)
	const requests = await readStudyQwen35SetRequests(STUDY_QWEN35_PRESENCE)
	const held = await readStudyQwen35Vocabulary()
	return {
		set,
		digest,
		replay,
		main,
		rule,
		requests,
		held,
		readings: collectStudyQwen35PresenceReadings(main, replay.rows, requests, held, rule),
	}
}

/**
 * Reads learn's committed forced picks on the `presence` set.
 * @returns The SHA-256 of the file's bytes, and the rows file's members.
 * @throws Thrown when the file does not parse.
 * @example (await readStudyQwen35PresenceRows()).rows.length // 24
 */
export async function readStudyQwen35PresenceRows() {
	const { text, digest } = await readStudyQwen35Fixture(STUDY_QWEN35_PRESENCE_ROWS)
	const held = parseStudyQwen35Rows(text, parseStudyQwen35PresenceRow)
	if (held === undefined) throw new Error(`${STUDY_QWEN35_PRESENCE_ROWS.path} holds no rows`)
	return { digest, ...held }
}

/**
 * Collects the decisive positions where learn's pick under the penalty differs from Ollama's emitted
 * token.
 * @param readings - Ollama's reading of each row.
 * @param rows - Learn's rows.
 * @returns One entry per such position: the row, the position, Ollama's id, and learn's pick.
 * @throws Thrown when a row is absent.
 * @example collectStudyQwen35PresenceMisses([], []) // []
 */
export function collectStudyQwen35PresenceMisses(
	readings: readonly StudyQwen35PresenceReading[],
	rows: readonly StudyQwen35PresenceRow[],
) {
	return readings.flatMap((reading) => {
		const row = findStudyQwen35Row(rows, reading.id)
		return reading.decisive
			.filter((position) => row.penalized[position] !== reading.tokens[position])
			.map((position) => ({
				id: reading.id,
				position,
				token: reading.tokens[position],
				pick: row.penalized[position],
			}))
	})
}

/**
 * Counts, over the readings' decisive positions pooled, learn's picks that equal Ollama's emitted
 * token, under the penalty and at none.
 * @param readings - Ollama's reading of each row.
 * @param rows - Learn's rows.
 * @returns The decisive positions, and the positions where each sampler's pick equals Ollama's token.
 * @throws Thrown when a row is absent, or holds a pick count other than its positions before the cut.
 * @example countStudyQwen35PresenceMatches([], []) // { decisive: 0, penalized: 0, plain: 0 }
 */
export function countStudyQwen35PresenceMatches(
	readings: readonly StudyQwen35PresenceReading[],
	rows: readonly StudyQwen35PresenceRow[],
): Readonly<{ decisive: number; penalized: number; plain: number }> {
	const positions = readings.flatMap((reading) => {
		const row = findStudyQwen35Row(rows, reading.id)
		const { length } = reading.tokens
		if (row.penalized.length !== length || row.plain.length !== length)
			throw new Error(`The row of ${reading.id} holds no pick at each position before its cut`)
		return reading.decisive.map((position) => ({
			penalized: row.penalized[position] === reading.tokens[position],
			plain: row.plain[position] === reading.tokens[position],
		}))
	})
	return {
		decisive: positions.length,
		penalized: positions.filter((position) => position.penalized).length,
		plain: positions.filter((position) => position.plain).length,
	}
}

/**
 * Computes Ollama's lead at each position of a penalized recording, as the penalty rubric's
 * `decisive` rule scores its listed candidates under the penalty.
 * @remarks
 * A candidate whose token is among the last `window` ids of the prompt and the tokens before the position loses `penalty` from its log-probability. A candidate whose bytes map to several ids loses it where any of them is among those ids. The lead is Ollama's token's score less the higher of every other listed score and the last listed log-probability, so a position is decisive when its lead is at least the rubric's `margin`.
 * @param row - The recording's entries.
 * @param prompt - The prompt's ids.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @param rule - The rubric's `penalty` and `window`.
 * @returns One lead a position, negative where another listed score is higher, and undefined where no alternative is listed.
 * @throws StudyError - Thrown with code `FAULT` when a token maps to no id or more than one.
 * @example computeStudyPenaltyLeads({ entries: [] }, [], new Map(), { penalty: 1.5, window: 64 }) // []
 */
export function computeStudyPenaltyLeads(
	row: Pick<StudyQwen35Greedy, 'entries'>,
	prompt: readonly number[],
	vocabulary: ReadonlyMap<string, readonly number[]>,
	rule: Readonly<{ penalty: number; window: number }>,
): ReadonlyArray<number | undefined> {
	const ids = mapStudyAgreementTokens(row.entries, vocabulary)
	const sequence = [...prompt, ...ids]
	return row.entries.map((entry, position) => {
		const recent = new Set(sequence.slice(0, prompt.length + position).slice(-rule.window))
		const score = entry.logprob - (recent.has(ids[position] ?? -1) ? rule.penalty : 0)
		const key = entry.bytes.join(',')
		const others = entry.top
			.filter((candidate) => candidate.bytes.join(',') !== key)
			.map(
				(candidate) =>
					candidate.logprob -
					((vocabulary.get(candidate.bytes.join(',')) ?? []).some((id) => recent.has(id))
						? rule.penalty
						: 0),
			)
		const last = entry.top.at(-1)
		return last === undefined ? undefined : score - Math.max(...others, last.logprob)
	})
}

/**
 * Collects one of learn's generations into a run.
 * @param generation - The generation.
 * @returns The tokens, the reason, and the drafter's counts where it ran with one.
 * @example await collectStudyQwen35Run(backbone.generate(prompt, { limit: 1 }))
 */
export async function collectStudyQwen35Run(
	generation: AsyncGenerator<number, GenerationResult>,
): Promise<StudyQwen35Run> {
	const [tokens, result] = await collectDrafterGeneration(generation)
	return {
		tokens,
		reason: result.reason,
		...(result.drafter === undefined
			? {}
			: {
					drafter: {
						accepted: result.drafter.accepted,
						generated: result.drafter.generated,
					},
				}),
	}
}

/**
 * Builds a copy of the draft file with one output row of its joining matrix, `eh_proj`, replaced:
 * the exponent flipped in every block scale of that row.
 * @param bytes - The draft file's bytes; they stay unchanged.
 * @param header - The draft file's header.
 * @param row - The output row.
 * @returns The faulted copy, its mask, and the scales it names.
 * @throws Thrown when the matrix is absent or not `Q8_0`, the row lies outside it, or a flipped scale is not finite.
 * @example flipStudyDraftRow(bytes, readGGUFHeader(bytes), 0).named // 64
 */
export function flipStudyDraftRow(
	bytes: Uint8Array,
	header: learn.GGUFHeader,
	row: number,
): StudyPlantedFault {
	const tensor = header.tensors.find((entry) => entry.name.endsWith(learn.DRAFTER_TENSORS.block))
	const columns = tensor?.dimensions[0] ?? 0
	if (tensor === undefined || tensor.format !== 'Q8_0' || row >= (tensor.dimensions[1] ?? 0))
		throw new Error('The draft file holds no Q8_0 joining matrix with that row')
	const geometry = learn.GGUF_BLOCKS[tensor.format]
	const blocks = columns / geometry.elements
	const starts = Array.from(
		{ length: blocks },
		(_, block) => header.offset + tensor.offset + (row * blocks + block) * geometry.bytes,
	)
	const copy = flipScales(bytes, starts, 14)
	const mask = new Uint8Array(bytes.length)
	for (const start of starts) mask[start + 1] = 1
	const scales = starts.map((start) =>
		learn.widenHalf((copy[start] ?? 0) | ((copy[start + 1] ?? 0) << 8)),
	)
	if (!scales.every((scale) => Number.isFinite(scale)))
		throw new Error('A flipped scale of the joining row is not finite')
	return { bytes: copy, mask, named: blocks }
}

/**
 * Finds the request body a sealed Qwen3.5 scenario sends.
 * @param requests - The requests `readStudyQwen35Requests` reads.
 * @param scenario - The scenario's id.
 * @returns The body.
 * @throws Thrown when no request names the scenario.
 * @example findStudyQwen35Body(requests, 'renders-001').messages
 */
export function findStudyQwen35Body(
	requests: readonly StudyQwen35Request[],
	scenario: string,
): Readonly<Record<string, unknown>> {
	const request = requests.find((entry) => entry.scenario === scenario)
	if (request === undefined) throw new Error(`No sealed request names ${scenario}`)
	return request.body
}

/**
 * Finds the replay row of a scenario.
 * @param rows - The replay's rows.
 * @param id - The scenario's id.
 * @returns The row.
 * @throws Thrown when no row holds the id.
 * @example findStudyQwen35Row(replay.rows, 'renders-001').id // 'renders-001'
 */
export function findStudyQwen35Row<TRow extends { readonly id: string }>(
	rows: readonly TRow[],
	id: string,
): TRow {
	const row = rows.find((entry) => entry.id === id)
	if (row === undefined) throw new Error(`The replay holds no row of ${id}`)
	return row
}

/** Holds one scenario learn renders apart from Ollama: the first difference, or learn's refusal. */
export interface StudyQwen35Miss {
	readonly scenario: string
	readonly difference?: ReturnType<typeof findStudyDifference>
	readonly refused?: string
}

/**
 * Collects every scenario whose prompt learn's `qwen3.5` format renders apart from Ollama's.
 * @param requests - The sealed requests.
 * @param rows - The renders replay's rows.
 * @param scenarios - The scenarios read.
 * @returns Each such scenario with the first difference, or the refusal learn raised instead.
 * @example collectStudyQwen35RenderMisses(requests, replay.rows, main) // [] when every render agrees
 */
export function collectStudyQwen35RenderMisses(
	requests: readonly StudyQwen35Request[],
	rows: readonly StudyQwen35Render[],
	scenarios: readonly string[],
): readonly StudyQwen35Miss[] {
	return scenarios.flatMap((scenario): readonly StudyQwen35Miss[] => {
		const body = findStudyQwen35Body(requests, scenario)
		const outcome = attempt(() =>
			learn
				.createQwen35Format()
				.render(buildStudyQwen35Messages(body), buildStudyQwen35Options(body)),
		)
		if (!outcome.success) return [{ scenario, refused: String(outcome.error) }]
		const difference = findStudyDifference(findStudyQwen35Row(rows, scenario).prompt, outcome.value)
		return difference === undefined ? [] : [{ scenario, difference }]
	})
}

/**
 * Reads the key-order control of every scenario that advertises tools and that learn renders equal to
 * Ollama's prompt: the render with the first tool's `name` moved after its other members, through the
 * same renderer.
 * @param requests - The sealed requests.
 * @param rows - The renders replay's rows.
 * @param scenarios - The scenarios read.
 * @returns Each such scenario with whether the renderer over the unmoved tools equals the prompt, and the planted render's first difference from it.
 * @example collectStudyQwen35RenderControls(requests, replay.rows, main).every((entry) => entry.planted !== undefined) // true
 */
export function collectStudyQwen35RenderControls(
	requests: readonly StudyQwen35Request[],
	rows: readonly StudyQwen35Render[],
	scenarios: readonly string[],
): ReadonlyArray<
	Readonly<{
		scenario: string
		unmoved: boolean
		planted: ReturnType<typeof findStudyDifference>
	}>
> {
	const missed = new Set(
		collectStudyQwen35RenderMisses(requests, rows, scenarios).map((miss) => miss.scenario),
	)
	return scenarios.flatMap((scenario) => {
		const body = findStudyQwen35Body(requests, scenario)
		if (missed.has(scenario) || body.tools === undefined) return []
		const messages = buildStudyQwen35Messages(body)
		const options = buildStudyQwen35Options(body)
		const tools = (options.tools ?? []).map((tool) => learn.buildGoTool(tool))
		const [first, ...others] = tools
		if (first === undefined) return []
		const expected = findStudyQwen35Row(rows, scenario).prompt
		const think = options.think ?? true
		return [
			{
				scenario,
				unmoved: learn.renderQwen35Prompt(messages, tools, think) === expected,
				planted: findStudyDifference(
					expected,
					learn.renderQwen35Prompt(messages, [reorderStudyQwen35Tool(first), ...others], think),
				),
			},
		]
	})
}

/**
 * Collects what each tool of a sealed chat body holds under its own `items` member, which mirrors the
 * wire field beside `function` that `ToolDefinition` has no member for.
 * @param body - The request body.
 * @returns One value per tool that holds the member, in the tools' order.
 * @example collectStudyQwen35Items({ tools: [{ items: { type: 'string' } }, {}] }) // [{ type: 'string' }]
 */
export function collectStudyQwen35Items(
	body: Readonly<Record<string, unknown>>,
): readonly unknown[] {
	return (isArray(body.tools) ? body.tools : []).flatMap((tool) =>
		isRecord(tool) && Object.hasOwn(tool, 'items') ? [tool.items] : [],
	)
}

/**
 * Selects the render rows claim 3's narrowed reading reads, excluding a row by a property of its
 * request: a tool that holds its own `items`.
 * @param requests - The sealed requests.
 * @param strata - The renders rubric's strata.
 * @returns The main rows, those without such a tool, those with one, and the reserve rows of each stratum that holds an excluded row.
 * @throws Thrown when no request names a main scenario.
 * @example selectStudyQwen35Renders([], []).excluded // []
 */
export function selectStudyQwen35Renders(
	requests: readonly StudyQwen35Request[],
	strata: readonly StudyQwen35Stratum[],
): Readonly<{
	main: readonly string[]
	kept: readonly string[]
	excluded: readonly string[]
	reserve: readonly string[]
}> {
	const main = strata.flatMap((stratum) => stratum.main)
	const excluded = main.filter(
		(scenario) => collectStudyQwen35Items(findStudyQwen35Body(requests, scenario)).length > 0,
	)
	const held = new Set(excluded)
	return {
		main,
		kept: main.filter((scenario) => !held.has(scenario)),
		excluded,
		reserve: strata
			.filter((stratum) => stratum.main.some((scenario) => held.has(scenario)))
			.flatMap((stratum) => stratum.reserve),
	}
}

/**
 * Reads each excluded render row against learn's: Ollama's prompt as recorded, and with the segment
 * `STUDY_QWEN35_EXCLUSION` names removed.
 * @param requests - The sealed requests.
 * @param rows - The renders replay's rows.
 * @param scenarios - The excluded scenarios.
 * @returns Each scenario with its tools' own `items`, how often the prompt holds the segment, the byte offset where the prompt first differs from learn's render, and the first difference left with the segment removed, absent when the two are equal.
 * @throws Thrown when learn refuses a request, or no request or row names a scenario.
 * @example collectStudyQwen35RenderExclusions(requests, replay.rows, excluded)[0]?.remainder // undefined
 */
export function collectStudyQwen35RenderExclusions(
	requests: readonly StudyQwen35Request[],
	rows: readonly StudyQwen35Render[],
	scenarios: readonly string[],
) {
	return scenarios.map((scenario) => {
		const body = findStudyQwen35Body(requests, scenario)
		const { prompt } = findStudyQwen35Row(rows, scenario)
		const learned = learn
			.createQwen35Format()
			.render(buildStudyQwen35Messages(body), buildStudyQwen35Options(body))
		const parts = prompt.split(STUDY_QWEN35_EXCLUSION.segment)
		return {
			scenario,
			items: collectStudyQwen35Items(body),
			occurrences: parts.length - 1,
			offset: findStudyDifference(prompt, learned)?.offset,
			remainder: findStudyDifference(parts.join(''), learned),
		}
	})
}

/**
 * Collects every reply learn's `qwen3.5` parser reads apart from Ollama's message when fed its token
 * texts, call ids aside.
 * @param requests - The sealed requests.
 * @param rows - The replies replay's rows.
 * @param scenarios - The scenarios read.
 * @returns Each such scenario with both sides.
 * @example collectStudyQwen35ParseMisses(requests, replay.rows, read) // [] when every parse agrees
 */
export function collectStudyQwen35ParseMisses(
	requests: readonly StudyQwen35Request[],
	rows: readonly StudyQwen35Reply[],
	scenarios: readonly string[],
): ReadonlyArray<
	Readonly<{
		scenario: string
		learned: ReturnType<typeof parseStudyQwen35Tokens>
		ollama: StudyQwen35Parse
	}>
> {
	return scenarios.flatMap((scenario) => {
		const row = findStudyQwen35Row(rows, scenario)
		const learned = parseStudyQwen35Tokens(findStudyQwen35Body(requests, scenario), row.tokens)
		return isDeepStrictEqual(learned, row.message)
			? []
			: [{ scenario, learned, ollama: row.message }]
	})
}

/**
 * Reads the removed-tag control of every scenario whose tokens hold a closing tag: the parse with that
 * tag's first token removed, against learn's parse of the whole reply.
 * @param requests - The sealed requests.
 * @param rows - The replies replay's rows.
 * @param scenarios - The scenarios read.
 * @param tags - The closing tags removed, one at a time.
 * @returns Each scenario and tag it holds, with whether the planted parse differs and the first token after the removed one that holds more than white space, empty where none follows.
 * @example collectStudyQwen35TagControls(requests, replay.rows, read, ['</think>'])[0]?.differs // true
 */
export function collectStudyQwen35TagControls(
	requests: readonly StudyQwen35Request[],
	rows: readonly StudyQwen35Reply[],
	scenarios: readonly string[],
	tags: readonly string[],
): ReadonlyArray<Readonly<{ scenario: string; tag: string; differs: boolean; next: string }>> {
	return scenarios.flatMap((scenario) => {
		const body = findStudyQwen35Body(requests, scenario)
		const { tokens } = findStudyQwen35Row(rows, scenario)
		const whole = parseStudyQwen35Tokens(body, tokens)
		return tags.flatMap((tag) => {
			const at = tokens.indexOf(tag)
			if (at < 0) return []
			const planted = parseStudyQwen35Tokens(body, tokens.toSpliced(at, 1))
			const next = tokens.slice(at + 1).find((token) => token.trim() !== '') ?? ''
			return [{ scenario, tag, differs: !isDeepStrictEqual(planted, whole), next }]
		})
	})
}

/**
 * Reads the tokenizer of Ollama's `qwen3.5:0.8b-q8_0` blob from its header, and the index of its ids
 * by their bytes.
 * @returns The tokenizer and the index.
 * @example (await readStudyQwen35Vocabulary()).tokenizer.encode('a')
 */
export async function readStudyQwen35Vocabulary(): Promise<
	Readonly<{
		tokenizer: learn.TokenizerInterface
		vocabulary: ReadonlyMap<string, readonly number[]>
	}>
> {
	const header = await learn.readGGUF(await createFileSource(join(QWEN35_PIN.root, 'model.gguf')))
	const tokenizer = learn.createTokenizer(header.metadata)
	return {
		tokenizer,
		vocabulary: buildStudyAgreementVocabulary(
			tokenizer,
			learn.readArchitecture(header.metadata).vocabulary,
		),
	}
}

/**
 * Loads Ollama's `qwen3.5:0.8b-q8_0` blob over `STUDY_QWEN35_RUN`'s workers and cache rows, in the
 * fast mode or, for the forced rows, the strict one.
 * @param strict - Whether the kernels run in the strict mode; the fast mode when omitted.
 * @returns The backbone, which the caller destroys.
 * @example const backbone = await loadStudyQwen35Backbone(true)
 */
export async function loadStudyQwen35Backbone(strict = false): Promise<learn.BackboneInterface> {
	const bytes = new Uint8Array(await readFile(join(QWEN35_PIN.root, 'model.gguf')))
	return learn.createBackbone(new learn.MemorySource(bytes), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		strict,
		limit: STUDY_QWEN35_RUN.limit,
	})
}

/**
 * Loads the draft file and its copy with the planted wrong `eh_proj` row, each bound to a backbone
 * over its own `STUDY_QWEN35_RUN` workers.
 * @param backbone - The backbone the drafters propose for.
 * @param count - The tokens each proposal holds, the sealed rows' `draft_num_predict`.
 * @returns Both drafters, which the caller destroys, and whether the copy changed the named scales alone.
 * @throws Thrown when the draft file's digest differs from `STUDY_QWEN35_DRAFT_DIGEST`.
 * @example const { drafter, faulted } = await loadStudyQwen35Drafters(backbone, 2)
 */
export async function loadStudyQwen35Drafters(
	backbone: learn.BackboneInterface,
	count: number,
): Promise<
	Readonly<{
		drafter: learn.DrafterInterface
		faulted: learn.DrafterInterface
		exact: boolean
	}>
> {
	const bytes = new Uint8Array(await readFile(join(QWEN35_PIN.root, 'draft.gguf')))
	const plant = flipStudyDraftRow(bytes, learn.readGGUFHeader(bytes), STUDY_QWEN35_RUN.row)
	const drafter = await learn.createDrafter(new learn.MemorySource(bytes), {
		backbone,
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		count,
	})
	if (drafter.digest !== STUDY_QWEN35_DRAFT_DIGEST) {
		await drafter.destroy()
		throw new Error(`The draft file's digest is ${drafter.digest}, not the recording's`)
	}
	const faulted = await learn.createDrafter(new learn.MemorySource(plant.bytes), {
		backbone,
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		count,
	})
	return { drafter, faulted, exact: scanStudyFault(bytes, plant, flipStudyByte).exact }
}

/**
 * Reads a member of a sealed greedy request's options as a number.
 * @param body - The request body.
 * @param name - The option's name, such as `num_predict`.
 * @returns The option's value.
 * @throws Thrown when the options hold no number under the name.
 * @example readStudyQwen35Option({ options: { num_predict: 64 } }, 'num_predict') // 64
 */
export function readStudyQwen35Option(
	body: Readonly<Record<string, unknown>>,
	name: string,
): number {
	const value = isRecord(body.options) ? body.options[name] : undefined
	if (!isNumber(value)) throw new Error(`The request holds no ${name}`)
	return value
}

/**
 * Runs learn greedily over a sealed raw request's prompt, without a drafter, with the drafter, and with
 * the faulted drafter, each capped at the request's `num_predict`.
 * @param backbone - The backbone.
 * @param drafters - The drafter and the faulted drafter.
 * @param pair - The pair's name.
 * @param body - The pair's drafting request body.
 * @returns The pair's runs and learn's prompt count.
 * @throws Thrown when the body holds no prompt or cap.
 * @example await runStudyQwen35DraftPair(backbone, drafters, 'main-1', body)
 */
export async function runStudyQwen35DraftPair(
	backbone: learn.BackboneInterface,
	drafters: Readonly<{ drafter: learn.DrafterInterface; faulted: learn.DrafterInterface }>,
	pair: string,
	body: Readonly<Record<string, unknown>>,
): Promise<StudyQwen35DraftRow> {
	if (!isString(body.prompt)) throw new Error(`The request of ${pair} holds no prompt`)
	const prompt = backbone.tokenizer.encode(body.prompt)
	const limit = readStudyQwen35Option(body, 'num_predict')
	const plain = await collectStudyQwen35Run(backbone.generate(prompt, { limit }))
	const drafted = await collectStudyQwen35Run(
		backbone.generate(prompt, { limit, drafter: drafters.drafter }),
	)
	const faulted = await collectStudyQwen35Run(
		backbone.generate(prompt, { limit, drafter: drafters.faulted }),
	)
	return { pair, prompt: prompt.length, plain, drafted, faulted }
}

/**
 * Runs learn greedily over a sealed raw request's prompt, at the request's `presence_penalty` and at
 * none, each capped at its `num_predict`.
 * @param backbone - The backbone.
 * @param id - The penalized scenario's id.
 * @param body - Its request body.
 * @returns The row's runs and learn's prompt count.
 * @throws Thrown when the body holds no prompt, cap, or penalty.
 * @example await runStudyQwen35PenaltyRow(backbone, 'penalty-001', body)
 */
export async function runStudyQwen35PenaltyRow(
	backbone: learn.BackboneInterface,
	id: string,
	body: Readonly<Record<string, unknown>>,
): Promise<StudyQwen35PenaltyRow> {
	if (!isString(body.prompt)) throw new Error(`The request of ${id} holds no prompt`)
	const prompt = backbone.tokenizer.encode(body.prompt)
	const limit = readStudyQwen35Option(body, 'num_predict')
	const presence = readStudyQwen35Option(body, 'presence_penalty')
	const penalized = await collectStudyQwen35Run(
		backbone.generate(prompt, {
			limit,
			sampler: learn.createSampler({ temperature: 0, presence }),
		}),
	)
	const plain = await collectStudyQwen35Run(
		backbone.generate(prompt, { limit, sampler: learn.createSampler({ temperature: 0 }) }),
	)
	return { id, prompt: prompt.length, penalized, plain }
}

/**
 * Reads each draft pair's tokens against each other: learn's drafted run against its plain run and
 * against each of Ollama's rows, the plain run against each of Ollama's rows, and Ollama's rows
 * against each other, each over every position.
 * @param rows - Learn's rows.
 * @param replay - The draft replay's rows.
 * @param pairs - Each pair's drafting and plain scenario.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns Per pair, each comparison's first divergence, absent where the two lists are equal, and the positions compared.
 * @example collectStudyQwen35DraftTokens(rows, replay, pairs, vocabulary)[0]?.drafted // undefined
 */
export function collectStudyQwen35DraftTokens(
	rows: readonly StudyQwen35DraftRow[],
	replay: readonly StudyQwen35Greedy[],
	pairs: ReadonlyMap<string, ReadonlyMap<string, string>>,
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return rows.map((row) => {
		const scenarios = pairs.get(row.pair)
		const first = findStudyQwen35Row(replay, scenarios?.get('draft-2') ?? '')
		const second = findStudyQwen35Row(replay, scenarios?.get('draft-0') ?? '')
		const drafting = mapStudyAgreementTokens(first.entries, vocabulary)
		const plain = mapStudyAgreementTokens(second.entries, vocabulary)
		return {
			pair: row.pair,
			positions: row.drafted.tokens.length,
			ollama: [first.completion, second.completion],
			drafted: findStudyDivergence(row.drafted.tokens, row.plain.tokens),
			draftedDrafting: findStudyDivergence(row.drafted.tokens, drafting),
			draftedPlain: findStudyDivergence(row.drafted.tokens, plain),
			plainDrafting: findStudyDivergence(row.plain.tokens, drafting),
			plainPlain: findStudyDivergence(row.plain.tokens, plain),
			recorded: findStudyDivergence(drafting, plain),
		}
	})
}

/**
 * Collects the first difference of learn's drafted run and of its plain run from each of Ollama's rows
 * of a pair, with Ollama's reading of that position.
 * @param rows - Learn's rows.
 * @param replay - The draft replay's rows.
 * @param pairs - Each pair's drafting and plain scenario.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One entry per run and Ollama row that differ: the pair, learn's arm, the scenario, the position, Ollama's margin there, and whether the position is decisive. The margin is absent, and the position not decisive, where Ollama's row ends before it or lists no second candidate.
 * @throws Thrown when the replay holds no row of a pair's scenario.
 * @example collectStudyQwen35DraftDifferences(rows, replay, pairs, vocabulary).some((entry) => entry.decisive) // false
 */
export function collectStudyQwen35DraftDifferences(
	rows: readonly StudyQwen35DraftRow[],
	replay: readonly StudyQwen35Greedy[],
	pairs: ReadonlyMap<string, ReadonlyMap<string, string>>,
	vocabulary: ReadonlyMap<string, readonly number[]>,
) {
	return rows.flatMap((row) =>
		Array.from(pairs.get(row.pair)?.values() ?? []).flatMap((scenario) => {
			const recorded = findStudyQwen35Row(replay, scenario)
			const ids = mapStudyAgreementTokens(recorded.entries, vocabulary)
			return Object.entries({ drafted: row.drafted, plain: row.plain }).flatMap(([arm, run]) => {
				const position = findStudyDivergence(run.tokens, ids)?.position
				if (position === undefined) return []
				const entry = recorded.entries[position]
				return [
					{
						pair: row.pair,
						arm,
						scenario,
						position,
						margin: entry === undefined ? undefined : computeStudyAgreementMargin(entry),
						decisive: entry !== undefined && matchesStudyAgreementDecisive(entry),
					},
				]
			})
		}),
	)
}

/**
 * Reads the tolerance the draft rubric's `counts` rule states, as a share of the log's total.
 * @param criteria - The rubric's criteria.
 * @returns The share.
 * @throws Thrown when the rule states no share.
 * @example readStudyQwen35Tolerance(criteria) // 0.02
 */
export function readStudyQwen35Tolerance(criteria: StudyRubric['criteria']): number {
	const { tolerance } = findStudyQwen35Rule(criteria, 'counts')
	if (!isRecord(tolerance) || !isNumber(tolerance.share))
		throw new Error('The counts rule states no share')
	return tolerance.share
}

/**
 * Collects the daemon log's draft lines of each pair's drafting row.
 * @param rows - Learn's draft rows.
 * @param replay - The draft replay's rows.
 * @param pairs - Each pair's drafting and plain scenario.
 * @returns Per row, the pair and the lines its drafting scenario holds.
 * @throws Thrown when the replay holds no drafting row of a pair.
 * @example collectStudyQwen35Lines(rows, replay, pairs)[0]?.lines.length // 1
 */
export function collectStudyQwen35Lines(
	rows: readonly StudyQwen35DraftRow[],
	replay: readonly StudyQwen35Greedy[],
	pairs: ReadonlyMap<string, ReadonlyMap<string, string>>,
): ReadonlyArray<Readonly<{ pair: string; lines: readonly StudyQwen35Draft[] }>> {
	return rows.map((row) => ({
		pair: row.pair,
		lines: findStudyQwen35Row(replay, pairs.get(row.pair)?.get('draft-2') ?? '').drafts,
	}))
}

/**
 * Compares learn's prompt count of each pair with Ollama's on every scenario of the pair.
 * @param rows - Learn's draft rows.
 * @param replay - The draft replay's rows.
 * @param pairs - Each pair's drafting and plain scenario.
 * @returns One entry per pair and scenario: Ollama's count less learn's.
 * @example collectStudyQwen35Prompts(rows, replay, pairs).every((entry) => entry.excess === 0) // true
 */
export function collectStudyQwen35Prompts(
	rows: readonly StudyQwen35DraftRow[],
	replay: readonly StudyQwen35Greedy[],
	pairs: ReadonlyMap<string, ReadonlyMap<string, string>>,
): ReadonlyArray<Readonly<{ pair: string; scenario: string; excess: number }>> {
	return rows.flatMap((row) =>
		[...(pairs.get(row.pair)?.values() ?? [])].map((scenario) => ({
			pair: row.pair,
			scenario,
			excess: findStudyQwen35Row(replay, scenario).prompt - row.prompt,
		})),
	)
}

/**
 * Reads the share by which a count differs from the daemon log's count.
 * @param learned - Learn's total.
 * @param logged - The log's total.
 * @returns The absolute difference over the log's total.
 * @throws Thrown when the log's total is not positive.
 * @example computeStudyQwen35Share(102, 100) // 0.02
 */
export function computeStudyQwen35Share(learned: number, logged: number): number {
	if (!(logged > 0)) throw new Error('The daemon log reads no total')
	return Math.abs(learned - logged) / logged
}

/**
 * Sums accepted and generated draft tokens over learn's drafted runs or the daemon log's lines.
 * @param counts - Each run's or line's counts.
 * @returns The totals.
 * @throws Thrown when an entry is absent, as a run without a drafter's counts is.
 * @example sumStudyQwen35Counts([{ accepted: 1, generated: 2 }]) // { accepted: 1, generated: 2 }
 */
export function sumStudyQwen35Counts(
	counts: ReadonlyArray<Readonly<{ accepted: number; generated: number }> | undefined>,
): Readonly<{ accepted: number; generated: number }> {
	const held = counts.map((entry) => {
		if (entry === undefined) throw new Error('A drafted run holds no counts')
		return entry
	})
	return {
		accepted: held.reduce((sum, entry) => sum + entry.accepted, 0),
		generated: held.reduce((sum, entry) => sum + entry.generated, 0),
	}
}

/**
 * Reads each penalized pair against Ollama's recording up to the first position that is not decisive:
 * learn's penalized run, learn's run with no penalty, and Ollama's unpenalized recording of the same
 * prompt.
 * @param rows - Learn's rows.
 * @param replay - The penalty replay's rows.
 * @param pairs - Each pair's penalized and unpenalized scenario.
 * @param vocabulary - The index and the tokenizer `readStudyQwen35Vocabulary` reads.
 * @param requests - The sealed requests, whose prompts the penalty window reads.
 * @param rule - The rubric's `penalty`, `window`, and `margin`.
 * @returns Per pair, the decisive positions before the first that is not, each arm's first divergence inside them, each arm's first divergence from the penalized recording over every position, and Ollama's lead where learn's penalized run leaves it.
 * @example collectStudyQwen35PenaltyReadings(rows, replay, pairs, held, requests, rule)[0]?.learned // undefined
 */
export function collectStudyQwen35PenaltyReadings(
	rows: readonly StudyQwen35PenaltyRow[],
	replay: readonly StudyQwen35Greedy[],
	pairs: ReadonlyMap<string, ReadonlyMap<string, string>>,
	held: Awaited<ReturnType<typeof readStudyQwen35Vocabulary>>,
	requests: readonly StudyQwen35Request[],
	rule: Readonly<{ penalty: number; window: number; margin: number }>,
) {
	return rows.map((row) => {
		const pair = [...pairs.values()].find((entry) => entry.get('penalized') === row.id)
		const recorded = findStudyQwen35Row(replay, row.id)
		const other = findStudyQwen35Row(replay, pair?.get('unpenalized') ?? '')
		const body = findStudyQwen35Body(requests, row.id)
		const prompt = held.tokenizer.encode(String(body.prompt))
		const leads = computeStudyPenaltyLeads(recorded, prompt, held.vocabulary, rule)
		const first = leads.findIndex((lead) => lead === undefined || lead < rule.margin)
		const prefix = first < 0 ? leads.length : first
		const ids = mapStudyAgreementTokens(recorded.entries, held.vocabulary)
		const expected = ids.slice(0, prefix)
		const unpenalized = mapStudyAgreementTokens(other.entries, held.vocabulary)
		const left = findStudyDivergence(row.penalized.tokens, ids)?.position
		return {
			id: row.id,
			prompt: prompt.length,
			ollamaPrompt: recorded.prompt,
			positions: recorded.entries.length,
			prefix,
			learned: findStudyDivergence(row.penalized.tokens.slice(0, prefix), expected),
			next: row.penalized.tokens[prefix] === ids[prefix],
			unpenalized: findStudyDivergence(unpenalized.slice(0, prefix), expected),
			plain: findStudyDivergence(row.plain.tokens.slice(0, prefix), expected),
			whole: {
				learned: left,
				unpenalized: findStudyDivergence(unpenalized, ids)?.position,
				plain: findStudyDivergence(row.plain.tokens, ids)?.position,
			},
			lead: left === undefined ? undefined : leads[left],
		}
	})
}

/**
 * Holds the pins of Ollama's `granite3.1-moe:1b-instruct-q4_K_M` file, the first granitemoe model the
 * live proofs read: its name, its blob's SHA-256 and size, where Ollama keeps the blob, the daemon's
 * origin, the three prompts, the tokens each generation draws, and the expert tensor whose scale
 * bytes the planted fault corrupts.
 */
export const STUDY_GRANITE = Object.freeze({
	model: 'granite3.1-moe:1b-instruct-q4_K_M',
	blob: 'e04bf7092336f190d6bb6d0b71f298e2b3a2281241779ab13e40af7a306a42b8',
	size: 834_037_792,
	path: join(
		process.env['OLLAMA_MODELS'] ?? join(homedir(), '.ollama', 'models'),
		'blobs',
		'sha256-e04bf7092336f190d6bb6d0b71f298e2b3a2281241779ab13e40af7a306a42b8',
	),
	origin: 'http://127.0.0.1:11434',
	prompts: Object.freeze([
		'The capital of France is',
		'1 + 1 = 2\n2 + 2 = 4\n3 + 3 =',
		'function add(a, b) {\n  return',
	]),
	tokens: 16,
	tensor: 'blk.0.ffn_down_exps.weight',
})

/**
 * Holds the token ids the Step 8b-2 probe read on 2026-12-04 under the strict mode, per prompt: the
 * CPU half's and the graphics half's. The halves agree on every id of the first two prompts and part
 * at the thirteenth token of the third.
 */
export const STUDY_GRANITE_IDS: Readonly<{
	readonly cpu: ReadonlyArray<readonly number[]>
	readonly gpu: ReadonlyArray<readonly number[]>
}> = Object.freeze({
	cpu: Object.freeze([
		[2716, 297, 32, 203, 203, 926, 297, 438, 322, 18_926, 432, 45_600, 32, 203, 203, 1318],
		[225, 40, 203, 38, 474, 225, 38, 280, 225, 42, 203, 39, 474, 225, 39, 280],
		[312, 474, 323, 45, 203, 111, 203, 914, 203, 203, 2272, 438, 322, 1340, 436, 322],
	]),
	gpu: Object.freeze([
		[2716, 297, 32, 203, 203, 926, 297, 438, 322, 18_926, 432, 45_600, 32, 203, 203, 1318],
		[225, 40, 203, 38, 474, 225, 38, 280, 225, 42, 203, 39, 474, 225, 39, 280],
		[312, 474, 323, 45, 203, 111, 203, 914, 203, 203, 2272, 438, 312, 4281, 667, 688],
	]),
})

/**
 * Holds the SHA-256 of each half's sealed token ids as JSON, one digest a half, the bytes a later
 * kernel migration must reproduce with no ULP of drift.
 */
export const STUDY_GRANITE_DIGESTS: Readonly<{ readonly cpu: string; readonly gpu: string }> =
	Object.freeze({
		cpu: '214894102a5bcfa1fe0927682b5f1d64cc2064afafb13c098c3b1c0fcf4f668e',
		gpu: '20297eafd0438d4d30eb4c3706b64ebf47ba1e335c02d3d51d807ae790bb14dd',
	})

/**
 * Holds what Ollama read on the same three prompts (raw, temperature 0, seed 0, 16 tokens) on
 * 2026-12-04, and the common prefix, in characters, each half's text shares with it.
 */
export const STUDY_GRANITE_OLLAMA: Readonly<{
	readonly texts: readonly string[]
	readonly prefixes: readonly number[]
}> = Object.freeze({
	texts: Object.freeze([
		' Paris.\n\nParis is the capital of France.\n\nPar',
		' 6\n4 + 4 = 8\n5 + 5 =',
		' a + b;\n}\n\nfunction subtract(a, b) {',
	]),
	prefixes: Object.freeze([42, 20, 10]),
})

/** Names a byte source that corrupts the scale bytes of one tensor on read, and counts what it corrupted. */
export interface StudyCorruptSource {
	/** Holds the source that serves the file with every scale byte of the tensor flipped. */
	readonly source: learn.ByteSourceInterface
	/** Returns how many distinct bytes of the file the source has corrupted so far. */
	readonly mutated: () => number
}

/**
 * Reports whether the Granite file and a daemon that holds its model are both present, so a host
 * without either skips the live proof.
 * @returns True when the blob sits where Ollama keeps it and `/api/tags` lists the model; false otherwise.
 * @example await readStudyGraniteReady() // false on a host with no Ollama
 */
export async function readStudyGraniteReady(): Promise<boolean> {
	if (!existsSync(STUDY_GRANITE.path)) return false
	try {
		const response = await fetch(`${STUDY_GRANITE.origin}/api/tags`, {
			signal: AbortSignal.timeout(5000),
		})
		const body: unknown = await response.json()
		const models = isRecord(body) ? body['models'] : undefined
		return (
			isArray(models) &&
			models.some((entry) => isRecord(entry) && entry['name'] === STUDY_GRANITE.model)
		)
	} catch {
		return false
	}
}

/**
 * Reads one raw greedy generation of the Granite model from the live daemon, 16 tokens at
 * temperature 0 under seed 0, and releases the model after it.
 * @param prompt - The raw prompt, sent with no template.
 * @returns The generated text.
 * @throws Thrown when the daemon answers with a failure or a reply with no text.
 * @example await readStudyGraniteOllama('The capital of France is') // ' Paris.\n\nParis…'
 */
export async function readStudyGraniteOllama(prompt: string): Promise<string> {
	const response = await fetch(`${STUDY_GRANITE.origin}/api/generate`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify({
			model: STUDY_GRANITE.model,
			prompt,
			raw: true,
			stream: false,
			keep_alive: 0,
			options: { temperature: 0, seed: 0, num_predict: STUDY_GRANITE.tokens },
		}),
		signal: AbortSignal.timeout(600_000),
	})
	if (!response.ok) throw new Error(`Ollama answered HTTP ${response.status} for ${prompt}`)
	const body: unknown = await response.json()
	if (!isRecord(body) || !isString(body['response']))
		throw new Error(`Ollama's reply to ${prompt} holds no text`)
	return body['response']
}

/**
 * Counts the leading characters two texts share.
 * @param left - The first text.
 * @param right - The second text.
 * @returns The length of their common prefix.
 * @example computeStudyPrefix('abc', 'abd') // 2
 */
export function computeStudyPrefix(left: string, right: string): number {
	const limit = Math.min(left.length, right.length)
	for (let index = 0; index < limit; index += 1) {
		if (left[index] !== right[index]) return index
	}
	return limit
}

/**
 * Wraps a byte source so every read that covers a block of one quantized tensor returns the block's
 * scale byte flipped in its exponent, with no copy of the file. The source holds the file's other
 * bytes as they are, so its digest and its tensors' weights differ from the blob's only there.
 * @param source - The byte source of the clean file.
 * @param header - The file's header.
 * @param name - The tensor whose blocks are corrupted, a `Q4_K` or `Q6_K` tensor.
 * @returns The corrupting source and the count of bytes it has corrupted.
 * @throws Thrown when the file holds no such tensor or the tensor is no `Q4_K` or `Q6_K` one.
 * @example createStudyCorruptSource(source, header, 'blk.0.ffn_down_exps.weight').mutated() // 0
 */
export function createStudyCorruptSource(
	source: learn.ByteSourceInterface,
	header: learn.GGUFHeader,
	name: string,
): StudyCorruptSource {
	const tensor = header.tensors.find((entry) => entry.name === name)
	if (tensor === undefined || (tensor.format !== 'Q4_K' && tensor.format !== 'Q6_K'))
		throw new Error(`${name} is absent or neither Q4_K nor Q6_K`)
	const geometry = learn.GGUF_BLOCKS[tensor.format]
	const blocks =
		tensor.dimensions.reduce((product, extent) => product * extent, 1) / geometry.elements
	const start = header.offset + tensor.offset
	// The half-precision scale's high byte: the second byte of a Q4_K block, the last of a Q6_K block.
	const scale = tensor.format === 'Q4_K' ? 1 : geometry.bytes - 1
	const touched = new Set<number>()
	return {
		source: {
			size: source.size,
			read: async (offset, length, signal) => {
				const bytes = await source.read(offset, length, signal)
				const first = Math.max(0, Math.ceil((offset - start - scale) / geometry.bytes))
				const last = Math.min(
					blocks - 1,
					Math.floor((offset + length - 1 - start - scale) / geometry.bytes),
				)
				for (let block = first; block <= last; block++) {
					const at = start + block * geometry.bytes + scale
					bytes[at - offset] = (bytes[at - offset] ?? 0) ^ 0x40
					touched.add(at)
				}
				return bytes
			},
		},
		mutated: () => touched.size,
	}
}
