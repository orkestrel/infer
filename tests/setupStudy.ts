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
	StudyAgreementFlip,
	StudyConsumerReply,
	StudyConsumerTurn,
} from '../studies/generation/index.js'
import * as ollama from '@orkestrel/ollama'
import { isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { createOllamaFixture } from '@orkestrel/ollama/server'
import { StudySeries, buildStudySchedule } from '@orkestrel/study'
import {
	StudyResultStore,
	collectStudyEvidence,
	readStudyResult,
	valueToWire,
} from '@orkestrel/study/server'
import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import * as learn from '@src/core'
import { StudyGenerationDriver } from '../studies/generation/index.js'
import { buildTinyChatBase, collectGeneration } from './setup.js'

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
