import type { BackboneInterface } from '@src/core'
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
import type {
	StudyAgreementContinuation,
	StudyAgreementDraw,
	StudyAgreementFlip,
	StudyAgreementNaming,
	StudyAgreementSize,
	StudyAgreementStratumName,
	StudyConsumerReply,
	StudyConsumerTurn,
	StudyGuide,
} from '../studies/generation/index.js'
import * as ollama from '@orkestrel/ollama'
import { isNumber, isRecord, isString, parseJSON, seededRandom } from '@orkestrel/contract'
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
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { readFile, readdir } from 'node:fs/promises'
import { createServer } from 'node:net'
import { join } from 'node:path'
import * as learn from '@src/core'
import {
	STUDY_SEALED_QUESTIONS,
	STUDY_SEALED_UNICODE,
	StudyGenerationDriver,
	computeStudySetDigest,
} from '../studies/generation/index.js'
import { buildTinyChatBase, collectGeneration } from './setup.js'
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
 * Reads the fresh set's three digests from its committed files: Study's fixtures digest and rubric
 * digest of the `sealed` declaration, and learn's `computeStudySetDigest` over its scenario files
 * and rubric.
 * @returns The digests, keyed `fixtures`, `rubric`, and `files`.
 */
export async function readStudySealedDigests(): Promise<Readonly<Record<string, string>>> {
	const declaration = await readStudyDeclaration(WORKSPACE_ROOT, STUDY_SEALED_NAMING.directory)
	const files = await readStudySetFiles([
		...declaration.definition.scenarios.map((id) => `studies/generation/scenarios/${id}.json`),
		`studies/${STUDY_SEALED_NAMING.directory}/rubric.json`,
	])
	return {
		fixtures: computeStudyFixtureDigest(declaration.definition, declaration.fixtures),
		rubric: hashStudyBytes(encodeStudyJSON(declaration.rubric)),
		files: computeStudySetDigest(files),
	}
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
export function readStudyFreePort(): Promise<number> {
	return new Promise((done, fail) => {
		const server = createServer()
		server.once('error', (error) => fail(error))
		server.listen(0, '127.0.0.1', () => {
			const address = server.address()
			const port = isRecord(address) && isNumber(address.port) ? address.port : 0
			server.close(() => done(port))
		})
	})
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
