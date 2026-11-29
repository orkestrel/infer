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
import * as ollama from '@orkestrel/ollama'
import { isArray, isNumber, isRecord, isString, parseJSON, seededRandom } from '@orkestrel/contract'
import { createOllamaFixture } from '@orkestrel/ollama/server'
import { StudySeries, buildStudySchedule, parseStudyProfile } from '@orkestrel/study'
import {
	ArtifactLoader,
	StudyResultStore,
	collectStudyEvidence,
	computeStudyFixtureDigest,
	encodeStudyJSON,
	hashStudyBytes,
	readStudyDeclaration,
	readStudyResult,
	resolveStudyInstrument,
	valueToWire,
} from '@orkestrel/study/server'
import { createLoopback } from '@orkestrel/test/server'
import { createHash } from 'node:crypto'
import { appendFileSync } from 'node:fs'
import { createServer as createWebServer } from 'node:http'
import { StudyControl, StudyMeter, StudyScope } from '@orkestrel/study'
import { createRecorder } from '@orkestrel/test'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { StudyQwen35Session } from '../studies/qwen35/sessions/StudyQwen35Session.js'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { readFile, readdir } from 'node:fs/promises'
import { createServer } from 'node:net'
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
	STUDY_AGREEMENT_STRATA,
	StudyGenerationDriver,
	computeStudyAgreementStratum,
	computeStudySetDigest,
	isStudyAgreementReading,
	matchesStudyAgreementDecisive,
	matchesStudyKeys,
	readStudyAgreementClean,
	renderStudyAgreementKey,
	selectStudyAgreementScenarios,
} from '../studies/generation/index.js'
import { buildTinyChatBase, collectGeneration, flipScales } from './setup.js'
import {
	INSTRUCT_BASE_DIGEST,
	INSTRUCT_ROOT,
	WORKSPACE_ROOT,
	readCheckpointFiles,
} from './setupServer.js'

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
	'service',
	'fixtures',
	'recording.json',
)

/**
 * Holds item 2's committed SmolLM2-135M-Instruct figures, as `guides/learn.md` § Agreement with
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
 * Holds each stratum's size in the fresh set: the plan's formula over item 2's recorded yields
 * (`.orkestrel/learn/plan.md` § Design, "Sizing the fresh sets"), with the non-ASCII stratum capped at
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
		files: computeStudySetDigest(files),
	}
}

/** Holds the seed the `qwen3.5:0.8b-q8_0` set was drawn under, the date it was sealed. */
export const STUDY_QWEN_SEED = 20_261_125

/**
 * Holds each stratum's size in the Qwen3.5 set. A main of 15 reaches the floor of 384 decisive
 * positions at the forward probe's yield, 218 decisive of 256 positions over 8 prompts, so 27 a
 * prompt (`.orkestrel/learn/research/qwen.md` § 12). A reserve of 15 reaches it at 13 a prompt. The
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
	path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'qwen.json'),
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
	path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'qwenRows.json'),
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
	path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'qwen4b.json'),
	digest: '08af09a5db4eb28725fa380a4b90691b83369340abe16ee22b222d28b4bab326',
	decisive: Object.freeze({ mixed: 641 }),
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
			path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'compressedQ8.json'),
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
			path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'compressedQ6K.json'),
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
			path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'compressedQ4KM.json'),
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
	return createHash('sha256')
		.update(
			JSON.stringify({
				readings: [...rows.readings].toSorted(([left], [right]) => left.localeCompare(right)),
				harness: [...rows.harness].toSorted(),
			}),
		)
		.digest('hex')
}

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
 * Imports the pinned SmolLM2-135M-Instruct checkpoint with its `tokenizer_config.json`, the base
 * every Instruct reading loads.
 * @returns The base's bytes.
 * @throws Thrown when the import's SHA-256 differs from `INSTRUCT_BASE_DIGEST`.
 */
export async function importStudyInstruct(): Promise<Uint8Array<ArrayBuffer>> {
	const files = await readCheckpointFiles(INSTRUCT_ROOT)
	const bytes = learn.importBase(files.weights, files.tokenizer, files.config, files.settings)
	if (createHash('sha256').update(bytes).digest('hex') !== INSTRUCT_BASE_DIGEST)
		throw new Error('The SmolLM2-135M-Instruct import differs from its pinned digest')
	return bytes
}

/**
 * Builds a set's draw over the installed guides, with the tokenizer and chat template of an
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
 * Holds the nested `@orkestrel/agent` copies `@orkestrel/ollama` 0.0.45 and `@orkestrel/study` 0.0.29
 * install, which the tracked profiles' `roots` omit; the loader proof admits each one present.
 */
export const STUDY_NESTED_ROOTS: readonly string[] = Object.freeze([
	'node_modules/@orkestrel/ollama/node_modules/@orkestrel/agent',
	'node_modules/@orkestrel/study/node_modules/@orkestrel/agent',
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
	const digest = createHash('sha256').update(bytes).digest('hex')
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
			files: computeStudySetDigest(files),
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
	const sets = await Promise.all(STUDY_QWEN35_SETS.map((name) => readStudyQwen35Set(name)))
	return sets.flatMap(({ declaration }) =>
		declaration.scenarios.map((scenario) => {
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
		}),
	)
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
