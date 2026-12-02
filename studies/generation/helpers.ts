import type { ChildProcess } from 'node:child_process'
import type { JSONValue, RandomFunction, Result } from '@orkestrel/contract'
import type { GGUFHeader, TokenizerInterface } from '@orkestrel/infer'
import type { StudyEvidence, StudyManifest, StudyProfile, StudyRubric } from '@orkestrel/study'
import type {
	StudyAdjudication,
	StudyGradeTarget,
	StudyGradeVerdict,
	StudyOllamaRolePolicy,
	StudyReference,
	StudyValidation,
} from '@orkestrel/study/server'
import type {
	StudyAgreementAssertion,
	StudyAgreementBase,
	StudyAgreementChoice,
	StudyAgreementContinuation,
	StudyAgreementCriterion,
	StudyAgreementDeclarationOptions,
	StudyAgreementDraw,
	StudyAgreementEntry,
	StudyAgreementFlip,
	StudyAgreementJudgment,
	StudyAgreementPools,
	StudyAgreementReading,
	StudyAgreementRecording,
	StudyAgreementReplay,
	StudyAgreementRows,
	StudyAgreementSize,
	StudyAgreementStratum,
	StudyAgreementStratumName,
	StudyAgreementSupplement,
	StudyAgreementSupplementOptions,
	StudyConsumerDivergence,
	StudyConsumerTurn,
	StudyGenerationPlacement,
	StudyGenerationSettings,
	StudyGuideBlock,
	StudyGuideScan,
	StudySetFile,
} from './types.js'
import {
	attempt,
	canonicalStringify,
	isArray,
	isNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { StudyError, isStudyError, parseStudyRubric } from '@orkestrel/study'
import { collectStudyEvidence, readStudyResult } from '@orkestrel/study/server'
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { pipeline } from 'node:stream/promises'
import {
	STUDY_AGREEMENT_ALTERNATIVES,
	STUDY_AGREEMENT_ARMS,
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_FLOOR,
	STUDY_AGREEMENT_GOALS,
	STUDY_AGREEMENT_MARGIN,
	STUDY_AGREEMENT_QUESTIONS,
	STUDY_AGREEMENT_STRATA,
	STUDY_AGREEMENT_SYSTEMS,
	STUDY_AGREEMENT_UNICODE,
	STUDY_CONSUMER_ARM,
	STUDY_CONSUMER_CONVERSATIONS,
	STUDY_GENERATION_DRIVER,
	STUDY_GENERATION_OPTIONS,
} from './constants.js'
import {
	isStudyAgreementAssertion,
	isStudyAgreementContinuation,
	isStudyAgreementInput,
	isStudyAgreementPromptAssertion,
	isStudyAgreementReading,
	isStudyConsumerAssertion,
	isStudyConsumerInput,
	isStudyConsumerTurn,
	isStudyGenerationSettings,
} from './validators.js'

/**
 * Checks a profile a generation driver runs under, and returns its settings.
 * @param profile - The resolved execution profile.
 * @returns The profile's validated settings.
 * @throws StudyError - Thrown with code `CONFIG` when the profile declares no provider, a judge or triage model, malformed settings, a state limit below the room's context, or a cap above the room's output.
 * @example readStudyGenerationSettings(profile).predict // 32
 */
export function readStudyGenerationSettings(profile: StudyProfile): StudyGenerationSettings {
	const settings = profile.settings
	if (!isStudyGenerationSettings(settings))
		throw new StudyError('CONFIG', 'Generation settings are malformed')
	if (
		profile.provider === undefined ||
		profile.provider.judge !== undefined ||
		profile.provider.triage !== undefined ||
		settings.limit < profile.room.context ||
		settings.predict > profile.room.output ||
		settings.reply > profile.room.output
	)
		throw new StudyError('CONFIG', 'Generation profile differs from its settings')
	return settings
}

/**
 * Checks whether a declaration's arms name the agreement family: `learn`, `flipped`, or both.
 * @param arms - The declaration's arms.
 * @returns True if every arm is an agreement arm; false otherwise.
 * @example matchesStudyAgreementArms(['learn', 'flipped']) // true
 */
export function matchesStudyAgreementArms(arms: readonly string[]): boolean {
	return arms.length > 0 && arms.every((arm) => STUDY_AGREEMENT_ARMS.includes(arm))
}

/**
 * Scans a generation declaration for what the driver cannot run: another driver, an unknown arm family, a scenario whose goals don't fit the family, or a criterion it cannot judge.
 * @param input - The declaration, its scenarios, and its rubric.
 * @returns A finding per fault, each naming its scenario or criterion; empty when the declaration fits.
 * @example scanStudyGenerationDeclaration(input) // []
 */
export function scanStudyGenerationDeclaration(
	input: Pick<StudyValidation, 'definition' | 'scenarios' | 'rubric'>,
): readonly string[] {
	const { definition, scenarios, rubric } = input
	const agreement = matchesStudyAgreementArms(definition.arms)
	const consumer = definition.arms.length === 1 && definition.arms[0] === STUDY_CONSUMER_ARM
	const family =
		definition.driver === STUDY_GENERATION_DRIVER && (agreement || consumer)
			? []
			: [
					`driver ${JSON.stringify(definition.driver)} with arms ${JSON.stringify(definition.arms)} is no generation family`,
				]
	const goals = agreement
		? scenarios.filter(
				(scenario) =>
					scenario.goals.length !== 2 ||
					scenario.goals[0]?.id !== STUDY_AGREEMENT_GOALS[0] ||
					!isStudyAgreementInput(scenario.goals[0]?.input) ||
					scenario.goals[1]?.id !== STUDY_AGREEMENT_GOALS[1] ||
					canonicalStringify(scenario.goals[1]?.input) !== '{}',
			)
		: scenarios.filter(
				(scenario) =>
					scenario.goals.length === 0 ||
					!scenario.goals.every((goal) => isStudyConsumerInput(goal.input)) ||
					new Set(
						scenario.goals.map((goal) =>
							isStudyConsumerInput(goal.input)
								? canonicalStringify({ system: goal.input.system, stop: goal.input.stop })
								: undefined,
						),
					).size !== 1,
			)
	const criteria = rubric.criteria.filter((criterion) =>
		agreement
			? criterion.method !== 'state' ||
				!STUDY_AGREEMENT_GOALS.includes(criterion.goal) ||
				!(
					isStudyAgreementAssertion(criterion.assertion) ||
					isStudyAgreementPromptAssertion(criterion.assertion)
				)
			: criterion.method !== 'state' || !isStudyConsumerAssertion(criterion.assertion),
	)
	return [
		...family,
		...goals.map((scenario) => `scenario ${scenario.id} has goals the family cannot run`),
		...criteria.map(
			(criterion) =>
				`criterion ${criterion.id} is no ${agreement ? 'agreement' : 'consumer'} criterion`,
		),
	]
}

/**
 * Builds the transport's role policy: Ollama's raw generate wire, which Study names the judge role, greedy, at one output cap.
 * @param profile - The resolved execution profile, whose provider pins the model.
 * @param predict - The `num_predict` every request sends.
 * @returns The role policy, with the judge role alone.
 * @throws StudyError - Thrown with code `CONFIG` when the profile declares no provider.
 * @example buildStudyGenerationRoles(profile, 32).judge?.options.num_predict // 32
 */
export function buildStudyGenerationRoles(
	profile: StudyProfile,
	predict: number,
): StudyOllamaRolePolicy {
	if (profile.provider === undefined)
		throw new StudyError('CONFIG', 'Generation requires a provider')
	return {
		judge: {
			model: profile.provider.model,
			options: { ...STUDY_GENERATION_OPTIONS, num_predict: predict, num_ctx: profile.room.context },
			think: false,
			strict: false,
			length: true,
		},
	}
}

/**
 * Builds the body of one raw greedy generate request with log-probabilities and their alternatives.
 * @param model - The served model name.
 * @param prompt - The raw prompt text.
 * @param options - The Ollama options the role policy declares.
 * @returns The request body's JSON text.
 * @example JSON.parse(buildStudyGenerationRequest('model', 'Hi', { num_predict: 1 })).raw // true
 */
export function buildStudyGenerationRequest(
	model: string,
	prompt: string,
	options: Readonly<Record<string, number>>,
): string {
	return JSON.stringify({
		model,
		prompt,
		raw: true,
		stream: false,
		logprobs: true,
		top_logprobs: STUDY_AGREEMENT_ALTERNATIVES,
		options,
	})
}

/**
 * Reads one token Ollama reports from a `logprobs` member: its bytes and log-probability.
 * @remarks
 * Ollama 0.40.16 omits `bytes` for a token whose text is empty, as a control token's is, so an
 * absent member reads as no bytes.
 * @param value - The foreign entry.
 * @returns The owned choice.
 * @throws StudyError - Thrown with code `FAULT` when the entry carries a malformed byte list or no finite log-probability.
 * @example readStudyAgreementChoice({ token: '', logprob: -7.1 }) // { bytes: [], logprob: -7.1 }
 */
export function readStudyAgreementChoice(value: unknown): StudyAgreementChoice {
	const bytes = isRecord(value) ? (value.bytes ?? []) : undefined
	if (
		!isRecord(value) ||
		!isArray(bytes) ||
		!bytes.every((byte) => isNumber(byte) && Number.isInteger(byte) && byte >= 0 && byte <= 255) ||
		!isNumber(value.logprob) ||
		!Number.isFinite(value.logprob)
	)
		throw new StudyError('FAULT', 'Ollama log-probability entry is malformed')
	return { bytes: bytes.filter(isNumber), logprob: value.logprob }
}

/**
 * Reads Ollama's raw greedy continuation from a complete generate reply.
 * @remarks
 * Validates only what it reads and owns a copy; unknown members are left behind. A reply with no
 * `logprobs` member generated no token.
 * @param value - The parsed generate reply.
 * @returns The continuation: the prompt and completion counts, the finish reason, and each entry.
 * @throws StudyError - Thrown with code `FAULT` when a read member is malformed.
 * @example readStudyAgreementContinuation({ prompt_eval_count: 5, eval_count: 0, done_reason: 'length' }).entries // []
 */
export function readStudyAgreementContinuation(value: unknown): StudyAgreementContinuation {
	if (
		!isRecord(value) ||
		!isNumber(value.prompt_eval_count) ||
		!Number.isSafeInteger(value.prompt_eval_count) ||
		!isString(value.done_reason) ||
		(value.eval_count !== undefined &&
			(!isNumber(value.eval_count) || !Number.isSafeInteger(value.eval_count))) ||
		(value.logprobs !== undefined && !isArray(value.logprobs))
	)
		throw new StudyError('FAULT', 'Ollama generate reply is malformed')
	const entries = isArray(value.logprobs) ? value.logprobs : []
	return {
		prompt: value.prompt_eval_count,
		...(isNumber(value.eval_count) ? { completion: value.eval_count } : {}),
		reason: value.done_reason,
		entries: entries.map((entry) => ({
			...readStudyAgreementChoice(entry),
			top:
				isRecord(entry) && isArray(entry.top_logprobs)
					? entry.top_logprobs.map((choice) => readStudyAgreementChoice(choice))
					: [],
		})),
	}
}

/**
 * Renders a token's bytes as the key the vocabulary is indexed by.
 * @param bytes - The token's bytes.
 * @returns The bytes in decimal, comma-separated.
 * @example renderStudyAgreementKey([32, 80]) // '32,80'
 */
export function renderStudyAgreementKey(bytes: ArrayLike<number>): string {
	return Array.from(bytes).join(',')
}

/**
 * Builds the index of a vocabulary's ids by their bytes.
 * @param tokenizer - The base file's tokenizer.
 * @param size - The vocabulary's size.
 * @returns Each token's bytes, as `renderStudyAgreementKey` renders them, with every id that stands for them.
 * @example buildStudyAgreementVocabulary(tokenizer, 266).get('33') // [33]
 */
export function buildStudyAgreementVocabulary(
	tokenizer: Pick<TokenizerInterface, 'bytes'>,
	size: number,
): ReadonlyMap<string, readonly number[]> {
	return Map.groupBy(
		Array.from({ length: size }, (_, id) => id),
		(id) => renderStudyAgreementKey(tokenizer.bytes(id)),
	)
}

/**
 * Maps Ollama's emitted tokens to learn's ids by their exact bytes.
 * @param entries - The continuation's entries.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns One id per entry, in order.
 * @throws StudyError - Thrown with code `FAULT` when an entry's bytes match no id or more than one, naming its position.
 * @example mapStudyAgreementTokens([{ bytes: [33], logprob: 0, top: [] }], new Map([['33', [33]]])) // [33]
 */
export function mapStudyAgreementTokens(
	entries: ReadonlyArray<Pick<StudyAgreementEntry, 'bytes'>>,
	vocabulary: ReadonlyMap<string, readonly number[]>,
): readonly number[] {
	return entries.map((entry, position) => {
		const ids = vocabulary.get(renderStudyAgreementKey(entry.bytes)) ?? []
		const [id] = ids
		if (id === undefined || ids.length !== 1)
			throw new StudyError(
				'FAULT',
				`Ollama's token at position ${position} maps to ${ids.length} of learn's ids by its bytes`,
			)
		return id
	})
}

/**
 * Computes the ids learn compares with Ollama's tokens, or names the harness fault that keeps the prompt apart from agreement: a prompt count that differs from Ollama's, or a token that maps to no single id.
 * @param learned - Learn's token count of the prompt.
 * @param continuation - Ollama's continuation.
 * @param vocabulary - The index `buildStudyAgreementVocabulary` builds.
 * @returns The ids on success, or the fault's message.
 * @example computeStudyAgreementTokens(5, { prompt: 6, reason: 'length', entries: [] }, new Map()).success // false
 */
export function computeStudyAgreementTokens(
	learned: number,
	continuation: StudyAgreementContinuation,
	vocabulary: ReadonlyMap<string, readonly number[]>,
): Result<readonly number[], string> {
	if (learned !== continuation.prompt)
		return {
			success: false,
			error: `Learn reads ${learned} prompt tokens where Ollama evaluated ${continuation.prompt}`,
		}
	const outcome = attempt(() =>
		mapStudyAgreementTokens(readStudyAgreementClean(continuation), vocabulary),
	)
	return outcome.success
		? outcome
		: {
				success: false,
				error: isStudyError(outcome.error) ? outcome.error.message : String(outcome.error),
			}
}

/**
 * Computes Ollama's decision margin at a position: its top-1 log-probability minus its top-2.
 * @param entry - The position's entry.
 * @returns The margin in nats, or undefined when the entry reports fewer than two alternatives.
 * @example computeStudyAgreementMargin({ bytes: [], logprob: -0.1, top: [{ bytes: [1], logprob: -0.1 }, { bytes: [2], logprob: -2 }] }) // 1.9
 */
export function computeStudyAgreementMargin(entry: StudyAgreementEntry): number | undefined {
	const [first, second] = entry.top
	return first === undefined || second === undefined ? undefined : first.logprob - second.logprob
}

/**
 * Checks whether a position is decisive: Ollama's margin there reaches `STUDY_AGREEMENT_MARGIN`.
 * @param entry - The position's entry.
 * @returns True if the margin is known and reaches the threshold; false otherwise.
 * @example matchesStudyAgreementDecisive({ bytes: [], logprob: 0, top: [] }) // false
 */
export function matchesStudyAgreementDecisive(entry: StudyAgreementEntry): boolean {
	const margin = computeStudyAgreementMargin(entry)
	return margin !== undefined && margin >= STUDY_AGREEMENT_MARGIN
}

/**
 * Checks whether Ollama prints a token's bytes as some text: whether they open with a complete UTF-8 character.
 * @remarks
 * Read from the recorded replays, not from Ollama's source: Ollama 0.40.16 reports each alternative
 * by the text it prints, and its replays hold zero-byte alternatives beside non-ASCII text and two
 * one-space alternatives at one position, where learn ranks tokens that end inside a character. A
 * token whose bytes open inside or short of a character reads as printing no bytes.
 * @param bytes - The token's bytes.
 * @returns True if the bytes open with a complete UTF-8 character; false otherwise.
 * @example matchesStudyAgreementPrinted([32, 195]) // true
 */
export function matchesStudyAgreementPrinted(bytes: ArrayLike<number>): boolean {
	const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
	const held = Array.from(bytes)
	return Array.from({ length: Math.min(4, held.length) }, (_, index) => index + 1).some(
		(length) => attempt(() => decoder.decode(Uint8Array.from(held.slice(0, length)))).success,
	)
}

/**
 * Collects the ids Ollama prints with no bytes: each `control` token, and each token whose bytes open with no complete UTF-8 character.
 * @param tokenizer - The base file's tokenizer.
 * @param size - The vocabulary's size.
 * @param controls - The ids whose `tokenizer.ggml.token_type` is `control`.
 * @returns The ids.
 * @example collectStudyAgreementSilent(tokenizer, 49152, new Set([2])).has(2) // true
 */
export function collectStudyAgreementSilent(
	tokenizer: Pick<TokenizerInterface, 'bytes'>,
	size: number,
	controls: ReadonlySet<number>,
): ReadonlySet<number> {
	return new Set(
		Array.from({ length: size }, (_, id) => id).filter(
			(id) => controls.has(id) || !matchesStudyAgreementPrinted(tokenizer.bytes(id)),
		),
	)
}

/**
 * Finds the alternative of Ollama's that stands for learn's pick at a position: the one with the pick's bytes, or, for a pick Ollama prints with no bytes, Ollama's one zero-byte alternative while learn ranks no other such token.
 * @remarks
 * Ollama reports a token it prints with no bytes by its log-probability alone, so a zero-byte
 * alternative names no token. It stands for learn's silent pick only when nothing else can fill it
 * on either side: Ollama lists one zero-byte alternative, and learn's top choices, as many as Ollama
 * lists, hold no other silent token.
 * @param entry - Ollama's entry at the position.
 * @param ranked - Learn's top choices at the position, its pick first.
 * @param tokenizer - The tokenizer that gives each of learn's ids its bytes.
 * @param silent - The ids Ollama prints with no bytes, as `collectStudyAgreementSilent` collects them.
 * @returns The alternative, or undefined when none stands for the pick or `ranked` holds fewer choices than Ollama lists.
 * @example findStudyAgreementChoice(entry, [2, 198, 216, 1576, 11298], tokenizer, silent)?.logprob // -1.467
 */
export function findStudyAgreementChoice(
	entry: StudyAgreementEntry,
	ranked: readonly number[],
	tokenizer: Pick<TokenizerInterface, 'bytes'>,
	silent: ReadonlySet<number>,
): StudyAgreementChoice | undefined {
	const [pick] = ranked
	if (pick === undefined || ranked.length < entry.top.length) return undefined
	if (!silent.has(pick)) {
		const key = renderStudyAgreementKey(tokenizer.bytes(pick))
		return entry.top.find((choice) => renderStudyAgreementKey(choice.bytes) === key)
	}
	const zero = entry.top.filter((choice) => choice.bytes.length === 0)
	const rivals = ranked.slice(0, entry.top.length).filter((id) => silent.has(id))
	const [choice] = zero
	return zero.length === 1 && rivals.length === 1 ? choice : undefined
}

/**
 * Builds a base file's bytes with one bit of one F32 element flipped, the planted weight fault.
 * @param bytes - The base file's bytes; they stay unchanged.
 * @param header - The base file's header.
 * @param flip - The tensor, element, and bit to flip.
 * @returns A fresh copy with the bit flipped, and the element's value before and after.
 * @throws StudyError - Thrown with code `CONFIG` when the tensor is absent or not F32, the element lies outside it, or the flipped value is not finite.
 * @example flipStudyAgreementBit(bytes, header, { tensor: 'output_norm.weight', element: 0, bit: 31 }).fault.after // the value negated
 */
export function flipStudyAgreementBit(
	bytes: Uint8Array,
	header: GGUFHeader,
	flip: StudyAgreementFlip,
): StudyAgreementBase {
	const tensor = header.tensors.find((entry) => entry.name === flip.tensor)
	const count = tensor?.dimensions.reduce((product, extent) => product * extent, 1) ?? 0
	if (tensor === undefined || tensor.format !== 'F32' || flip.element >= count)
		throw new StudyError('CONFIG', `The planted fault names no F32 element of ${flip.tensor}`)
	const copy = new Uint8Array(bytes)
	const view = new DataView(copy.buffer)
	const at = header.offset + tensor.offset + flip.element * 4
	const before = view.getFloat32(at, true)
	view.setUint32(at, (view.getUint32(at, true) ^ (2 ** flip.bit)) >>> 0, true)
	const after = view.getFloat32(at, true)
	if (!Number.isFinite(after))
		throw new StudyError('CONFIG', 'The planted fault makes its element non-finite')
	return { bytes: copy, fault: { ...flip, before, after } }
}

/**
 * Reads the base file learn loads: the blob Ollama's store holds under the settings' digest, checked against that digest.
 * @param settings - The driver's settings; `store` resolves against the working directory.
 * @returns The file's bytes.
 * @throws StudyError - Thrown with code `CUSTODY` when the blob's SHA-256 differs from the digest.
 * @example readStudyGenerationBase(settings).length // 270885408
 */
export function readStudyGenerationBase(
	settings: Pick<StudyGenerationSettings, 'store' | 'digest'>,
): Uint8Array<ArrayBuffer> {
	const bytes = new Uint8Array(
		readFileSync(join(resolve(settings.store), 'blobs', `sha256-${settings.digest}`)),
	)
	if (createHash('sha256').update(bytes).digest('hex') !== settings.digest)
		throw new StudyError('CUSTODY', 'The base file differs from its declared digest')
	return bytes
}

/**
 * Selects the scenarios a stratum reads: its main scenarios, then reserve scenarios in order while the decisive count stays under the floor.
 * @remarks
 * Reads Ollama's continuations alone, so the selection is fixed before any of learn's answers is read.
 * @param assertion - The stratum's membership.
 * @param continuations - Ollama's continuation of each scenario the result holds.
 * @returns The selected scenarios, those the rule needs that no continuation answers, and the positions and decisive positions of the selected ones.
 * @example selectStudyAgreementScenarios(assertion, new Map()).missing // assertion.main
 */
export function selectStudyAgreementScenarios(
	assertion: StudyAgreementAssertion,
	continuations: ReadonlyMap<string, StudyAgreementContinuation>,
): Pick<StudyAgreementStratum, 'scenarios' | 'missing' | 'decisive' | 'positions'> {
	const main = countStudyAgreementDecisive(assertion.main, continuations)
	const drawn = assertion.reserve.filter(
		(_, index) =>
			main + countStudyAgreementDecisive(assertion.reserve.slice(0, index), continuations) <
			STUDY_AGREEMENT_FLOOR,
	)
	const scenarios = [...assertion.main, ...drawn]
	return {
		scenarios,
		missing: scenarios.filter((id) => !continuations.has(id)),
		decisive: countStudyAgreementDecisive(scenarios, continuations),
		positions: scenarios.reduce(
			(sum, id) => sum + readStudyAgreementClean(continuations.get(id)).length,
			0,
		),
	}
}

/**
 * Counts the decisive positions of Ollama's continuations of some scenarios.
 * @param scenarios - The scenario ids.
 * @param continuations - Ollama's continuation of each scenario the result holds; an absent one counts none.
 * @returns The decisive positions over every listed scenario.
 * @example countStudyAgreementDecisive(['a'], new Map()) // 0
 */
export function countStudyAgreementDecisive(
	scenarios: readonly string[],
	continuations: ReadonlyMap<string, StudyAgreementContinuation>,
): number {
	return scenarios.reduce(
		(sum, id) =>
			sum +
			readStudyAgreementClean(continuations.get(id)).filter(matchesStudyAgreementDecisive).length,
		0,
	)
}

/**
 * Reads the entries of a continuation that stand for one token each: those before the first entry whose bytes differ from its own top-1 alternative's.
 * @remarks
 * Ollama 0.40.16 merges a token that ends inside a UTF-8 character, and a token it holds back as a
 * possible stop prefix, into the entry of the token after it; that entry's bytes then differ from
 * its top-1 alternative's, which greedy decoding otherwise equals. Learn's forced read and the
 * decisive floor read the entries before the first merged one, decided from Ollama's reply alone.
 * @param continuation - Ollama's continuation; an absent one has no entries.
 * @returns The leading entries that each stand for one token.
 * @example readStudyAgreementClean({ prompt: 1, reason: 'length', entries: [{ bytes: [60, 82], logprob: 0, top: [{ bytes: [82], logprob: 0 }] }] }) // []
 */
export function readStudyAgreementClean(
	continuation: StudyAgreementContinuation | undefined,
): readonly StudyAgreementEntry[] {
	const entries = continuation?.entries ?? []
	const merged = entries.findIndex(
		(entry) =>
			renderStudyAgreementKey(entry.bytes) !== renderStudyAgreementKey(entry.top[0]?.bytes ?? [-1]),
	)
	return merged < 0 ? entries : entries.slice(0, merged)
}

/**
 * Computes one stratum's agreement: learn's pick `shift` positions later against each Ollama token, over the scenarios the reserve rule selects.
 * @param assertion - The stratum's membership and shift.
 * @param continuations - Ollama's continuation of each scenario the result holds.
 * @param readings - Learn's forced read of each scenario the result holds.
 * @returns The stratum's reading; a selected scenario with no reading is missing.
 * @example computeStudyAgreementStratum(assertion, new Map(), new Map()).positions // 0
 */
export function computeStudyAgreementStratum(
	assertion: StudyAgreementAssertion,
	continuations: ReadonlyMap<string, StudyAgreementContinuation>,
	readings: ReadonlyMap<string, StudyAgreementReading>,
	harness: ReadonlySet<string> = new Set(),
): StudyAgreementStratum {
	const selection = selectStudyAgreementScenarios(assertion, continuations)
	const rows = selection.scenarios.flatMap((id) => {
		const continuation = continuations.get(id)
		const reading = readings.get(id)
		if (continuation === undefined || reading === undefined) return []
		return reading.tokens.flatMap((token, position) => {
			const entry = continuation.entries[position]
			const pick = reading.picks[position + assertion.shift]
			return entry === undefined || pick === undefined
				? []
				: [{ agreed: pick === token, decisive: matchesStudyAgreementDecisive(entry) }]
		})
	})
	return {
		stratum: assertion.stratum,
		scenarios: selection.scenarios,
		missing: selection.scenarios.filter(
			(id) => !continuations.has(id) || (!readings.has(id) && !harness.has(id)),
		),
		harness: selection.scenarios.filter((id) => harness.has(id) && !readings.has(id)),
		positions: rows.length,
		agreed: rows.filter((row) => row.agreed).length,
		decisive: rows.filter((row) => row.decisive).length,
		settled: rows.filter((row) => row.agreed && row.decisive).length,
	}
}

/**
 * Collects the continuations, forced reads, and harness faults an arm's trials retained, keyed by scenario.
 * @param input - The sealed result's adjudication.
 * @param arm - The arm whose trials are read.
 * @returns Each scenario's continuation and reading, where its trial retained a valid row, and the scenarios whose read retained a harness fault.
 * @example collectStudyAgreementRows(input, 'learn').continuations.size // 168
 */
export function collectStudyAgreementRows(
	input: Pick<StudyAdjudication, 'manifest' | 'evidence'>,
	arm: string,
): StudyAgreementRows {
	const trials = input.manifest.schedule.filter((trial) => trial.arm === arm)
	return {
		harness: new Set(
			trials
				.filter(
					(trial) =>
						readStudyGenerationEvent(input.evidence[trial.id] ?? [], 'harness') !== undefined,
				)
				.map((trial) => trial.scenario),
		),
		continuations: new Map(
			trials.flatMap((trial) => {
				const found = readStudyGenerationEvent(input.evidence[trial.id] ?? [], 'continuation')
				return isStudyAgreementContinuation(found) ? [[trial.scenario, found] as const] : []
			}),
		),
		readings: new Map(
			trials.flatMap((trial) => {
				const found = readStudyGenerationEvent(input.evidence[trial.id] ?? [], 'reading')
				return isStudyAgreementReading(found) ? [[trial.scenario, found] as const] : []
			}),
		),
	}
}

/**
 * Reads the value of a trial's first retained evidence row of an event.
 * @param rows - The trial's retained rows.
 * @param event - The event name.
 * @returns The row's value, or undefined when no row carries the event.
 * @example readStudyGenerationEvent([{ event: 'reading', goal: 'learn', value: 1 }], 'reading') // 1
 */
export function readStudyGenerationEvent(rows: readonly StudyEvidence[], event: string): unknown {
	return rows.find((row) => row.event === event)?.value
}

/**
 * Describes a stratum reading for a judgment's reason.
 * @param reading - The stratum's reading.
 * @returns One sentence naming the decisive and overall agreement and any missing scenario.
 * @example describeStudyAgreementStratum({ stratum: 'prose', scenarios: ['a'], missing: [], harness: [], positions: 32, agreed: 32, decisive: 20, settled: 20 })
 */
export function describeStudyAgreementStratum(reading: StudyAgreementStratum): string {
	return [
		`${reading.stratum}: ${reading.settled} of ${reading.decisive} decisive positions agree (${renderStudyAgreementShare(reading.settled, reading.decisive)})`,
		`${reading.agreed} of ${reading.positions} positions agree (${renderStudyAgreementShare(reading.agreed, reading.positions)}, no bar)`,
		`over ${reading.scenarios.length} scenarios`,
		...(reading.harness.length === 0
			? []
			: [`harness faults keep apart ${reading.harness.join(', ')}`]),
		...(reading.missing.length === 0 ? [] : [`missing ${reading.missing.join(', ')}`]),
	].join('; ')
}

/**
 * Renders a share as a percentage with two decimals.
 * @param part - The counted part.
 * @param whole - The whole it is a share of.
 * @returns The percentage, or `none` when the whole is 0.
 * @example renderStudyAgreementShare(199, 200) // '99.50%'
 */
export function renderStudyAgreementShare(part: number, whole: number): string {
	return whole === 0 ? 'none' : `${((100 * part) / whole).toFixed(2)}%`
}

/**
 * Finds a trial's first retained evidence row of an event for a goal, as a citation.
 * @param evidence - The trial's retained rows.
 * @param event - The event name.
 * @param goal - The goal id.
 * @returns The row's citation, or none when the trial retained no such row.
 * @example findStudyGenerationRow([], 'turn', 'turn-1') // []
 */
export function findStudyGenerationRow(
	evidence: readonly StudyEvidence[],
	event: string,
	goal: string,
): readonly StudyReference[] {
	const row = evidence.findIndex((entry) => entry.event === event && entry.goal === goal)
	return row < 0 ? [] : [{ file: 'evidence', row }]
}

/**
 * Judges one prompt's criterion: on the `ollama` goal, that Ollama's continuation was retained; on the `learn` goal, that every decisive position of the prompt agrees.
 * @param target - The trial and criterion to judge.
 * @returns The verdict, its reason, and the trial's row as its citation; missing evidence is `unknown`.
 * @example judgeStudyAgreementPrompt(target).method // 'state'
 */
export function judgeStudyAgreementPrompt(target: StudyGradeTarget): StudyGradeVerdict {
	const { scenario, goal, assertion } = target.criterion
	const continuation = readStudyGenerationEvent(target.evidence, 'continuation')
	const continued = findStudyGenerationRow(target.evidence, 'continuation', 'ollama')
	if (!isStudyAgreementPromptAssertion(assertion) || !isStudyAgreementContinuation(continuation))
		return {
			verdict: 'unknown',
			method: 'state',
			reason: 'No retained continuation',
			references: continued,
		}
	if (goal === 'ollama')
		return {
			verdict: 'achieved',
			method: 'state',
			reason: `${continuation.entries.length} positions emitted, ${readStudyAgreementClean(continuation).length} before a merged entry, ${readStudyAgreementClean(continuation).filter(matchesStudyAgreementDecisive).length} of them decisive`,
			references: continued,
		}
	const reading = readStudyGenerationEvent(target.evidence, 'reading')
	const references = findStudyGenerationRow(target.evidence, 'reading', 'learn')
	const harness = readStudyGenerationEvent(target.evidence, 'harness')
	if (isRecord(harness) && isString(harness.reason))
		return {
			verdict: 'unknown',
			method: 'state',
			reason: `harness fault: ${harness.reason}`,
			references: findStudyGenerationRow(target.evidence, 'harness', 'learn'),
		}
	if (!isStudyAgreementReading(reading))
		return { verdict: 'unknown', method: 'state', reason: 'No retained read', references }
	const prompt = computeStudyAgreementStratum(
		{ stratum: assertion.stratum, main: [scenario], reserve: [], shift: 0 },
		new Map([[scenario, continuation]]),
		new Map([[scenario, reading]]),
	)
	return {
		verdict: prompt.settled === prompt.decisive ? 'achieved' : 'unsuccessful',
		method: 'state',
		reason: describeStudyAgreementStratum(prompt),
		references,
	}
}

/**
 * Judges one agreement criterion: a prompt's own criterion, the stratum's decisive floor on the `ollama` goal, or its bar at the criterion's shift on the `learn` goal.
 * @remarks
 * A stratum's verdict is `unknown` whenever a scenario the reserve rule selects has no retained
 * row, or, for the bar, while the stratum holds fewer decisive positions than
 * `STUDY_AGREEMENT_FLOOR`.
 * @param target - The trial and criterion to judge.
 * @param input - The sealed result's adjudication, whose other trials of the arm the stratum reads.
 * @returns The verdict, its reason, and the target trial's own row as its citation.
 * @example judgeStudyAgreement(target, input).method // 'state'
 */
export function judgeStudyAgreement(
	target: StudyGradeTarget,
	input: Pick<StudyAdjudication, 'manifest' | 'evidence'>,
): StudyGradeVerdict {
	const { id, goal, assertion } = target.criterion
	if (isStudyAgreementPromptAssertion(assertion)) return judgeStudyAgreementPrompt(target)
	if (!isStudyAgreementAssertion(assertion))
		return { verdict: 'unknown', method: 'state', reason: 'Malformed assertion', references: [] }
	return {
		...judgeStudyAgreementStratum(
			{ id, goal, assertion },
			collectStudyAgreementRows(input, target.trial.arm),
		),
		method: 'state',
		references: findStudyGenerationRow(target.evidence, 'continuation', 'ollama'),
	}
}

/**
 * Judges one stratum criterion over an arm's rows: the decisive floor on the `ollama` goal, or the bar at the criterion's shift on the `learn` goal.
 * @remarks
 * A verdict is `unknown` whenever a scenario the reserve rule selects has no row, or, for the bar,
 * while the stratum holds fewer decisive positions than `STUDY_AGREEMENT_FLOOR`.
 * @param criterion - The criterion's goal and the stratum's membership.
 * @param rows - The arm's continuations, readings, and harness faults.
 * @returns The verdict and the sentence that explains it.
 * @example judgeStudyAgreementStratum(criterion, rows).verdict // 'achieved'
 */
export function judgeStudyAgreementStratum(
	criterion: StudyAgreementCriterion,
	rows: StudyAgreementRows,
): StudyAgreementJudgment {
	const { assertion } = criterion
	if (criterion.goal === 'ollama') {
		const selection = selectStudyAgreementScenarios(assertion, rows.continuations)
		const drawn = selection.scenarios.length - assertion.main.length
		return {
			verdict:
				selection.missing.length > 0
					? 'unknown'
					: selection.decisive >= STUDY_AGREEMENT_FLOOR
						? 'achieved'
						: 'unsuccessful',
			reason: `${assertion.stratum}: ${selection.decisive} decisive of ${selection.positions} positions over ${selection.scenarios.length} scenarios, ${drawn} drawn from the reserve${selection.missing.length === 0 ? '' : `; missing ${selection.missing.join(', ')}`}`,
		}
	}
	const reading = computeStudyAgreementStratum(
		assertion,
		rows.continuations,
		rows.readings,
		rows.harness,
	)
	return {
		verdict:
			reading.missing.length > 0 || reading.decisive < STUDY_AGREEMENT_FLOOR
				? 'unknown'
				: reading.settled >= STUDY_AGREEMENT_BAR * reading.decisive
					? 'achieved'
					: 'unsuccessful',
		reason: `shift ${assertion.shift}; ${describeStudyAgreementStratum(reading)}`,
	}
}

/**
 * Collects what a forced read needs from sealed recordings: Ollama's continuation of each scenario from the `learn` arm's trials, each scenario's prompt, and the rubric's stratum criteria with each supplement appended, in order, to the reserve of the stratum it extends.
 * @param sources - Each sealed recording's manifest and evidence; the first is the main set's.
 * @param rubric - The main set's rubric.
 * @param supplements - Each supplement's stratum and scenarios, in the order they are drawn.
 * @returns The recording.
 * @example collectStudyAgreementRecording([source], rubric, []).criteria.length // 21
 */
export function collectStudyAgreementRecording(
	sources: ReadonlyArray<Pick<StudyAdjudication, 'manifest' | 'evidence'>>,
	rubric: StudyRubric,
	supplements: readonly StudyAgreementSupplement[],
): StudyAgreementRecording {
	const [arm = 'learn'] = STUDY_AGREEMENT_ARMS
	return {
		continuations: new Map(
			sources.flatMap((source) => [...collectStudyAgreementRows(source, arm).continuations]),
		),
		prompts: new Map(
			sources.flatMap((source) =>
				source.manifest.scenarios.flatMap((scenario) => {
					const input = scenario.goals[0]?.input
					return isStudyAgreementInput(input) ? [[scenario.id, input.prompt] as const] : []
				}),
			),
		),
		criteria: rubric.criteria.flatMap((criterion) => {
			const assertion = criterion.assertion
			return isStudyAgreementAssertion(assertion)
				? [
						{
							id: criterion.id,
							goal: criterion.goal,
							assertion: {
								stratum: assertion.stratum,
								main: assertion.main,
								shift: assertion.shift,
								reserve: [
									...assertion.reserve,
									...supplements
										.filter((supplement) => supplement.stratum === assertion.stratum)
										.flatMap((supplement) => supplement.scenarios),
								],
							},
						},
					]
				: []
		}),
	}
}

/**
 * Extracts the stratum a supplement's rubric assigns to every one of its prompts, and its scenarios in id order.
 * @param manifest - The supplement's sealed manifest.
 * @param rubric - The supplement's rubric.
 * @returns The supplement's stratum and scenarios.
 * @throws StudyError - Thrown with code `CONFIG` when the rubric assigns no single stratum.
 * @example extractStudyAgreementSupplement(manifest, rubric).stratum // 'unicode'
 */
export function extractStudyAgreementSupplement(
	manifest: Pick<StudyManifest, 'scenarios'>,
	rubric: StudyRubric,
): StudyAgreementSupplement {
	const strata = [
		...new Set(
			rubric.criteria.map((criterion) =>
				isStudyAgreementPromptAssertion(criterion.assertion)
					? criterion.assertion.stratum
					: undefined,
			),
		),
	]
	const [stratum] = strata
	if (strata.length !== 1 || stratum === undefined)
		throw new StudyError('CONFIG', 'A supplement rubric assigns no single stratum')
	return { stratum, scenarios: manifest.scenarios.map((scenario) => scenario.id).toSorted() }
}

/**
 * Reads sealed recordings into a replay for a forced read: the main set's result first, then each supplement's in the order its prompts are drawn, each declaration's rubric read from `studies/<name>/rubric.json` under the root.
 * @param directories - The sealed result directories.
 * @param root - The workspace root the declarations live under.
 * @returns The recording `collectStudyAgreementRecording` collects, with each result's id, seal digest, and creation date.
 * @throws StudyError - Thrown with code `CUSTODY` when a directory holds no sealed result, and `CONFIG` when no directory is named or a supplement assigns no single stratum.
 * @example (await readStudyAgreementReplay(['tmp/studies/RESULT_ID'], '.')).recording.prompts.size // 168
 */
export async function readStudyAgreementReplay(
	directories: readonly string[],
	root: string,
): Promise<StudyAgreementReplay> {
	const sources = await Promise.all(
		directories.map(async (directory) => {
			const result = await readStudyResult(directory)
			if (result.status !== 'sealed')
				throw new StudyError('CUSTODY', `${directory} holds no sealed result`)
			const text = await readFile(
				join(root, 'studies', result.manifest.definition.name, 'rubric.json'),
				'utf8',
			)
			return {
				manifest: result.manifest,
				evidence: await collectStudyEvidence(result),
				rubric: parseStudyRubric(parseJSON(text)),
				source: { result: result.manifest.id, seal: result.seal.id, date: result.manifest.created },
			}
		}),
	)
	const [main, ...supplements] = sources
	if (main === undefined) throw new StudyError('CONFIG', 'A recording names no sealed result')
	return {
		sources: sources.map((source) => source.source),
		recording: collectStudyAgreementRecording(
			sources,
			main.rubric,
			supplements.map((source) => extractStudyAgreementSupplement(source.manifest, source.rubric)),
		),
	}
}

/**
 * Renders one position of a continuation as replay text: the chosen token, then each alternative, each as its bytes in decimal, comma-separated, an equals sign, and its log-probability, the tokens space-separated.
 * @param entry - The position's entry.
 * @returns The text.
 * @example renderStudyAgreementEntry({ bytes: [33], logprob: -0.1, top: [{ bytes: [33], logprob: -0.1 }] }) // '33=-0.1 33=-0.1'
 */
export function renderStudyAgreementEntry(entry: StudyAgreementEntry): string {
	return [entry, ...entry.top]
		.map((choice) => `${choice.bytes.join(',')}=${choice.logprob}`)
		.join(' ')
}

/**
 * Renders a replay as the committed JSON text: its version, its sources, its criteria, and each scenario that holds both a prompt and a continuation, in id order, each position of a continuation as `renderStudyAgreementEntry` text.
 * @param replay - The replay.
 * @returns The text, tab-indented, with a final line feed.
 * @example parseStudyAgreementReplay(renderStudyAgreementReplay(replay)) // a replay equal to the one rendered
 */
export function renderStudyAgreementReplay(replay: StudyAgreementReplay): string {
	const { continuations, prompts, criteria } = replay.recording
	return `${JSON.stringify(
		{
			version: '1',
			sources: replay.sources,
			criteria,
			scenarios: [...continuations.keys()].toSorted().flatMap((id) => {
				const prompt = prompts.get(id)
				const continuation = continuations.get(id)
				return prompt === undefined || continuation === undefined
					? []
					: [
							{
								id,
								prompt,
								continuation: {
									prompt: continuation.prompt,
									...(continuation.completion === undefined
										? {}
										: { completion: continuation.completion }),
									reason: continuation.reason,
									entries: continuation.entries.map(renderStudyAgreementEntry),
								},
							},
						]
			}),
		},
		null,
		'\t',
	)}\n`
}

/**
 * Checks whether a record holds no member outside a declared list.
 * @param value - The record.
 * @param keys - The declared members.
 * @returns True if every own key of the record is declared; false otherwise.
 * @example matchesStudyKeys({ id: 'a' }, ['id', 'prompt']) // true
 */
export function matchesStudyKeys(
	value: Readonly<Record<string, unknown>>,
	keys: readonly string[],
): boolean {
	return Object.keys(value).every((key) => keys.includes(key))
}

/**
 * Extracts where a daemon holds its models from an `/api/ps` reply.
 * @param value - The parsed reply.
 * @returns Each listed model's name and `size_vram`, as the reply carries them; empty when it lists none.
 * @example extractStudyGenerationPlacement({ models: [{ name: 'model', size_vram: 0 }] }) // [{ name: 'model', vram: 0 }]
 */
export function extractStudyGenerationPlacement(
	value: unknown,
): readonly StudyGenerationPlacement[] {
	return (isRecord(value) && isArray(value.models) ? value.models : [])
		.filter(isRecord)
		.map((entry) => ({ name: entry.name, vram: entry.size_vram }))
}

/**
 * Checks whether a daemon holds a model on the CPU alone: the model is loaded, and every loaded model reports `size_vram` 0.
 * @param placements - The placements `extractStudyGenerationPlacement` extracts.
 * @param model - The model's name.
 * @returns True if the model is loaded and no model holds video memory; false otherwise.
 * @example matchesStudyGenerationPlacement([{ name: 'model', vram: 0 }], 'model') // true
 */
export function matchesStudyGenerationPlacement(
	placements: readonly StudyGenerationPlacement[],
	model: string,
): boolean {
	return (
		placements.some((entry) => entry.name === model) &&
		placements.every((entry) => entry.vram === 0)
	)
}

/**
 * Waits for a child process to exit, and refuses when it outlives a bound.
 * @param child - The child; one that already exited resolves at once.
 * @param timeout - The bound, in milliseconds.
 * @returns A promise that resolves on the child's exit.
 * @throws StudyError - Thrown with code `DEADLINE` when the child has not exited within the bound.
 * @example await awaitStudyExit(child, 30_000)
 */
export function awaitStudyExit(
	child: Pick<ChildProcess, 'exitCode' | 'signalCode' | 'once'>,
	timeout: number,
): Promise<void> {
	if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve()
	return new Promise((done, fail) => {
		const timer = setTimeout(
			() =>
				fail(new StudyError('DEADLINE', `The process tree outlived ${timeout} ms after its stop`)),
			timeout,
		)
		child.once('exit', () => {
			clearTimeout(timer)
			done()
		})
	})
}

/**
 * Computes a file's SHA-256, reading the file in pieces, so a file of any size is read.
 * @param path - The file's path, resolved against the working directory.
 * @returns The digest, as lowercase hexadecimal.
 * @throws Thrown when the file cannot be read, with the system's error code.
 * @example await computeStudyFileDigest('tmp/ref/qwen35/model.gguf') // the file's 64 hexadecimal characters
 */
export async function computeStudyFileDigest(path: string): Promise<string> {
	const hash = createHash('sha256')
	await pipeline(createReadStream(path), hash)
	return hash.digest('hex')
}

/**
 * Shuffles a list with a seeded generator by the Fisher–Yates draw: from the last position down, each position takes the item at a drawn position at or before it.
 * @param items - The list; it stays unchanged.
 * @param random - The seeded generator, read once per position after the first.
 * @returns A shuffled copy.
 * @example shuffleStudyItems(['a', 'b', 'c'], seededRandom(7)) // the same order on every run
 */
export function shuffleStudyItems<T>(items: readonly T[], random: RandomFunction): readonly T[] {
	const order = Array.from(
		{ length: Math.max(0, items.length - 1) },
		(_, step) => items.length - 1 - step,
	).reduce<readonly number[]>(
		(positions, index) => {
			const other = Math.floor(random() * (index + 1))
			return positions.with(index, positions[other] ?? other).with(other, positions[index] ?? index)
		},
		items.map((_, index) => index),
	)
	const rank = new Map(order.map((original, position) => [original, position] as const))
	return items
		.map((item, original) => ({ item, position: rank.get(original) ?? original }))
		.toSorted((left, right) => left.position - right.position)
		.map((entry) => entry.item)
}

/**
 * Advances a guide's block scan by one line: a fence line opens or closes a fenced block, a blank line closes a run of text, and any other line joins the open block.
 * @param scan - The scan so far.
 * @param line - The next line.
 * @returns The scan after the line.
 * @example advanceStudyGuideScan({ blocks: [], current: undefined, fenced: false }, 'Text').current // { fence: false, lines: ['Text'] }
 */
export function advanceStudyGuideScan(scan: StudyGuideScan, line: string): StudyGuideScan {
	const closed = scan.current === undefined ? scan.blocks : [...scan.blocks, scan.current]
	if (line.startsWith('```'))
		return scan.fenced
			? { blocks: closed, current: undefined, fenced: false }
			: { blocks: closed, current: { fence: true, lines: [] }, fenced: true }
	if (scan.fenced)
		return {
			...scan,
			current:
				scan.current === undefined
					? undefined
					: { ...scan.current, lines: [...scan.current.lines, line] },
		}
	if (line.trim() === '') return { blocks: closed, current: undefined, fenced: false }
	const current = scan.current ?? { fence: false, lines: [] }
	return { ...scan, current: { ...current, lines: [...current.lines, line] } }
}

/**
 * Extracts a guide's blocks: each fenced code block's inner lines, and each run of text lines between blank lines, in order.
 * @param text - The guide's text.
 * @returns The blocks; an unclosed fence or run ends at the last line.
 * @example extractStudyGuideBlocks('One\n\n```\ncode\n```').length // 2
 */
export function extractStudyGuideBlocks(text: string): readonly StudyGuideBlock[] {
	const scan = text.split(/\r\n|\n/).reduce<StudyGuideScan>(advanceStudyGuideScan, {
		blocks: [],
		current: undefined,
		fenced: false,
	})
	return scan.current === undefined ? scan.blocks : [...scan.blocks, scan.current]
}

/**
 * Picks an integer from a closed range with a seeded generator.
 * @param random - The seeded generator, read once.
 * @param low - The least integer.
 * @param high - The greatest integer.
 * @returns The integer.
 * @example pickStudyInteger(seededRandom(7), 1, 6) // the same face on every run
 */
export function pickStudyInteger(random: RandomFunction, low: number, high: number): number {
	return low + Math.floor(random() * (high - low + 1))
}

/**
 * Builds one digits prompt by the form its position selects, cycling through eight: an arithmetic run, sums, a times table, dates, decimals, an invoice, hexadecimal codes, and census years.
 * @param position - The prompt's position in the stratum's pool.
 * @param random - The seeded generator, read in the form's own order.
 * @returns The prompt.
 * @example buildStudyAgreementDigits(0, seededRandom(7)) // an arithmetic run that ends on a comma
 */
export function buildStudyAgreementDigits(position: number, random: RandomFunction): string {
	const form = position % 8
	if (form === 0) {
		const start = pickStudyInteger(random, 2, 90)
		const step = pickStudyInteger(random, 2, 17)
		return `${Array.from({ length: 6 }, (_, index) => start + step * index).join(', ')},`
	}
	if (form === 1) {
		const a = pickStudyInteger(random, 100, 999)
		const b = pickStudyInteger(random, 100, 999)
		const c = pickStudyInteger(random, 100, 999)
		const d = pickStudyInteger(random, 100, 999)
		return `Compute: ${a} + ${b} = ${a + b}\nCompute: ${c} + ${d} =`
	}
	if (form === 2) {
		const base = pickStudyInteger(random, 3, 12)
		const from = pickStudyInteger(random, 2, 6)
		return `${Array.from({ length: 4 }, (_, index) => `${base} x ${from + index} = ${base * (from + index)}`).join('\n')}\n${base} x ${from + 4} =`
	}
	if (form === 3) {
		const year = pickStudyInteger(random, 1990, 2030)
		const month = String(pickStudyInteger(random, 1, 12)).padStart(2, '0')
		const day = pickStudyInteger(random, 1, 20)
		return `${Array.from({ length: 4 }, (_, index) => `${year}-${month}-${String(day + index).padStart(2, '0')}`).join(', ')},`
	}
	if (form === 4) {
		const step = pickStudyInteger(random, 1, 9) / 8
		return `${Array.from({ length: 5 }, (_, index) => (step * (index + 1)).toFixed(3)).join(', ')},`
	}
	if (form === 5) {
		const invoice = pickStudyInteger(random, 1000, 9999)
		const items = pickStudyInteger(random, 2, 9)
		const dollars = pickStudyInteger(random, 5, 99)
		const cents = pickStudyInteger(random, 10, 99)
		return `Invoice ${invoice}: ${items} items at $${dollars}.${cents} each, subtotal $`
	}
	if (form === 6) {
		const start = pickStudyInteger(random, 10, 200)
		return `${Array.from({ length: 5 }, (_, index) => `0x${(start + index).toString(16).toUpperCase().padStart(2, '0')}`).join(', ')},`
	}
	const start = pickStudyInteger(random, 1800, 1990)
	const step = pickStudyInteger(random, 2, 12)
	return `Census years: ${Array.from({ length: 5 }, (_, index) => start + step * index).join(', ')},`
}

/**
 * Checks whether a passage can stand as a prompt: it is well-formed UTF-16 and carries no chat-template marker.
 * @param text - The passage.
 * @returns True if the passage is well-formed and holds no `<|`; false otherwise.
 * @example matchesStudyAgreementPassage('Plain text.') // true
 */
export function matchesStudyAgreementPassage(text: string): boolean {
	return !text.includes('<|') && text.isWellFormed()
}

/**
 * Draws a long prompt from a guide's lines at one start: from the start, eight lines at a time, until the text reaches a token count drawn between 1,100 and 1,899 or the guide ends.
 * @param lines - The guide's lines.
 * @param start - The first line.
 * @param draw - The seeded generator, read once for the target, and the tokenizer that counts.
 * @returns The passage when it holds 1,024 to 1,980 tokens and can stand as a prompt; undefined otherwise.
 * @example buildStudyAgreementLong(lines, 0, draw) // undefined when the guide is short
 */
export function buildStudyAgreementLong(
	lines: readonly string[],
	start: number,
	draw: Pick<StudyAgreementDraw, 'random' | 'tokenizer'>,
): string | undefined {
	const target = 1100 + Math.floor(draw.random() * 800)
	const end =
		Array.from(
			{ length: Math.ceil(Math.max(0, lines.length - start - 1) / 8) + 1 },
			(_, step) => start + 1 + 8 * step,
		).find(
			(candidate) =>
				candidate >= lines.length ||
				draw.tokenizer.encode(lines.slice(start, candidate).join('\n')).length >= target,
		) ?? lines.length
	const text = lines.slice(start, end).join('\n')
	const tokens = draw.tokenizer.encode(text).length
	return tokens >= 1024 && tokens <= 1980 && matchesStudyAgreementPassage(text) ? text : undefined
}

/**
 * Collects each stratum's candidate prompts by its rule, reading the generator in one fixed order, before any prompt is drawn into a set.
 * @remarks
 * The guides are shuffled by name and halved: the first half supplies the long stratum alone, and the
 * second half the prose, code, and whitespace strata, so no long prompt shares a guide with another
 * stratum. Prose takes text runs of 25 words or more and at most 700 characters that open with no
 * table, heading, quote, list, or digit and hold no code span or link; code takes fences of 4 to 24
 * lines and at most 400 tokens; whitespace takes the first 7 lines of a table of 4 lines or more with
 * a run of three spaces and at most 700 tokens; long takes three shuffled starts per guide. Digits are
 * generated; the non-ASCII and chat strata are authored, the chat prompts rendered by the template.
 * The draw's `authored` lists replace the non-ASCII and chat lists, and its `exclude` prompts leave
 * every pool after the shuffles, so neither reads the generator.
 * @param draw - The seeded generator, the guides, the tokenizer, the template, and the sizes.
 * @returns Each stratum's pool, in draw order.
 * @throws StudyError - Thrown with code `CONFIG` when a pool holds fewer prompts than a stratum draws.
 * @example collectStudyAgreementPools(draw).prose.length // every eligible prose passage
 */
export function collectStudyAgreementPools(draw: StudyAgreementDraw): StudyAgreementPools {
	const { random, tokenizer, template } = draw
	const barred = new Set(draw.exclude ?? [])
	const size = readStudyAgreementSize(draw, 'digits')
	const guides = shuffleStudyItems(
		draw.guides
			.filter((guide) => guide.name.endsWith('.md'))
			.toSorted((left, right) => (left.name < right.name ? -1 : left.name > right.name ? 1 : 0)),
		random,
	)
	const half = Math.floor(guides.length / 2)
	const blocks = guides.slice(half).flatMap((guide) => extractStudyGuideBlocks(guide.text))
	const prose = shuffleStudyItems(
		blocks
			.filter((block) => !block.fence)
			.map((block) => block.lines.join(' '))
			.filter(
				(text) =>
					!/^[|#>\-*\d]/.test(text) &&
					!text.includes('`') &&
					!text.includes('](') &&
					text.split(' ').length >= 25 &&
					text.length <= 700 &&
					matchesStudyAgreementPassage(text),
			),
		random,
	)
	const code = shuffleStudyItems(
		blocks
			.filter((block) => block.fence && block.lines.length >= 4 && block.lines.length <= 24)
			.map((block) => block.lines.join('\n'))
			.filter((text) => matchesStudyAgreementPassage(text) && tokenizer.encode(text).length <= 400),
		random,
	)
	const whitespace = shuffleStudyItems(
		blocks
			.filter(
				(block) =>
					!block.fence &&
					block.lines.length >= 4 &&
					block.lines.every((line) => line.startsWith('|')),
			)
			.map((block) => block.lines.slice(0, 7).join('\n'))
			.filter(
				(text) =>
					/  {2,}/.test(text) &&
					matchesStudyAgreementPassage(text) &&
					tokenizer.encode(text).length <= 700,
			),
		random,
	)
	const longs = guides.slice(0, half).flatMap((guide) => {
		const lines = guide.text.split(/\r\n|\n/)
		return shuffleStudyItems(
			Array.from({ length: Math.max(0, lines.length - 40) }, (_, index) => index),
			random,
		)
			.slice(0, 3)
			.flatMap((start) => buildStudyAgreementLong(lines, start, draw) ?? [])
	})
	const chat = shuffleStudyItems(draw.authored?.questions ?? STUDY_AGREEMENT_QUESTIONS, random).map(
		(question, index) =>
			template.render(
				index % 2 === 0
					? [
							{
								id: 's',
								role: 'system',
								content: STUDY_AGREEMENT_SYSTEMS[index % STUDY_AGREEMENT_SYSTEMS.length] ?? '',
							},
							{ id: 'u', role: 'user', content: question },
						]
					: [{ id: 'u', role: 'user', content: question }],
				{ addGenerationPrompt: true },
			),
	)
	const digits = Array.from({ length: size.main + size.reserve }, (_, position) =>
		buildStudyAgreementDigits(position, random),
	)
	const unicode = shuffleStudyItems(draw.authored?.unicode ?? STUDY_AGREEMENT_UNICODE, random)
	const pools: StudyAgreementPools = {
		prose: filterStudyAgreementPool(prose, barred),
		code: filterStudyAgreementPool(code, barred),
		digits: filterStudyAgreementPool(digits, barred),
		unicode: filterStudyAgreementPool(unicode, barred),
		chat: filterStudyAgreementPool(chat, barred),
		whitespace: filterStudyAgreementPool(whitespace, barred),
		long: filterStudyAgreementPool(shuffleStudyItems(longs, random), barred),
	}
	const short = STUDY_AGREEMENT_STRATA.find((stratum) => {
		const wanted = readStudyAgreementSize(draw, stratum)
		return pools[stratum].length < wanted.main + wanted.reserve
	})
	if (short !== undefined) {
		const wanted = readStudyAgreementSize(draw, short)
		throw new StudyError(
			'CONFIG',
			`The ${short} pool holds ${pools[short].length} prompts where a stratum draws ${wanted.main + wanted.reserve}`,
		)
	}
	return pools
}

/**
 * Reads how many prompts a stratum draws: the draw's size for that stratum when it names one, else its default size.
 * @param draw - The draw's default size and per-stratum sizes.
 * @param stratum - The stratum.
 * @returns The stratum's main and reserve counts.
 * @example readStudyAgreementSize({ size: { main: 16, reserve: 8 } }, 'prose') // { main: 16, reserve: 8 }
 */
export function readStudyAgreementSize(
	draw: Pick<StudyAgreementDraw, 'size' | 'sizes'>,
	stratum: StudyAgreementStratumName,
): StudyAgreementSize {
	return draw.sizes?.[stratum] ?? draw.size
}

/**
 * Filters a pool to the prompts a set may hold: those not in the barred set, in order.
 * @param prompts - The pool's prompts.
 * @param barred - The prompts no pool may hold.
 * @returns The prompts that are not barred.
 * @example filterStudyAgreementPool(['a', 'b'], new Set(['a'])) // ['b']
 */
export function filterStudyAgreementPool(
	prompts: readonly string[],
	barred: ReadonlySet<string>,
): readonly string[] {
	return prompts.filter((prompt) => !barred.has(prompt))
}

/**
 * Builds a set from its pools: each stratum's main and reserve prompts, numbered in one seeded shuffle, the consumer conversations numbered in a second, and the agreement and consumer rubrics.
 * @remarks
 * Each agreement scenario holds the `ollama` goal with its prompt and the `learn` goal. Each stratum
 * carries its floor, its bar, and its shifted control, anchored on its first main scenario, and a
 * continuation and a read criterion per prompt; each consumer turn carries a divergence and an
 * invariants criterion. Paths are slash-separated from the workspace root. A draw whose `subset` is
 * set adds, per stratum, `<stratum>-subset` and `<stratum>-subset-shifted` over that many of the
 * stratum's first main scenarios in id order, with no reserve; a draw whose `consumer` is `false`
 * returns no consumer file.
 * @param pools - The pools `collectStudyAgreementPools` collected with the same generator.
 * @param draw - The seeded generator, read after the pools, and the sizes, naming, and options.
 * @returns The scenario files, then the agreement rubric, then the consumer rubric.
 * @example buildStudyAgreementSet(pools, draw).length // 194 at a main of 16 and a reserve of 8
 */
export function buildStudyAgreementSet(
	pools: StudyAgreementPools,
	draw: Pick<StudyAgreementDraw, 'random' | 'size' | 'sizes' | 'naming' | 'consumer' | 'subset'>,
): readonly StudySetFile[] {
	const { random } = draw
	const prefix = draw.naming?.prefix ?? 'agreement'
	const directory = draw.naming?.directory ?? 'agreement'
	const numbered = shuffleStudyItems(
		STUDY_AGREEMENT_STRATA.flatMap((stratum) => {
			const size = readStudyAgreementSize(draw, stratum)
			return pools[stratum]
				.slice(0, size.main + size.reserve)
				.map((prompt, index) => ({ stratum, prompt, reserve: index >= size.main }))
		}),
		random,
	).map((row, index) => ({ ...row, id: `${prefix}-${String(index + 1).padStart(3, '0')}` }))
	const conversations =
		draw.consumer === false
			? []
			: shuffleStudyItems(STUDY_CONSUMER_CONVERSATIONS, random).map((row, index) => ({
					...row,
					id: `consumer-${String(index + 1).padStart(2, '0')}`,
				}))
	const agreement = STUDY_AGREEMENT_STRATA.flatMap((stratum) => {
		const members = numbered.filter((row) => row.stratum === stratum)
		const main = members
			.filter((row) => !row.reserve)
			.map((row) => row.id)
			.toSorted()
		const reserve = members
			.filter((row) => row.reserve)
			.map((row) => row.id)
			.toSorted()
		return [
			...[
				{ id: `${stratum}-floor`, goal: 'ollama', shift: 0 },
				{ id: `${stratum}-bar`, goal: 'learn', shift: 0 },
				{ id: `${stratum}-shifted`, goal: 'learn', shift: 1 },
			].map((criterion) => ({
				id: criterion.id,
				scenario: main[0] ?? '',
				goal: criterion.goal,
				method: 'state',
				critical: criterion.id.endsWith('-bar'),
				assertion: { stratum, main, reserve, shift: criterion.shift },
			})),
			...(draw.subset === undefined
				? []
				: [
						{ id: `${stratum}-subset`, shift: 0 },
						{ id: `${stratum}-subset-shifted`, shift: 1 },
					].map((criterion) => ({
						id: criterion.id,
						scenario: main[0] ?? '',
						goal: 'learn',
						method: 'state',
						critical: false,
						assertion: {
							stratum,
							main: main.slice(0, draw.subset),
							reserve: [],
							shift: criterion.shift,
						},
					}))),
			...buildStudyAgreementCriteria([...main, ...reserve], stratum),
		]
	})
	const consumer = conversations.flatMap((row) =>
		row.turns.flatMap((_, index) =>
			['divergence', 'invariants'].map((property) => ({
				id: `${row.id}-turn-${index + 1}-${property}`,
				scenario: row.id,
				goal: `turn-${index + 1}`,
				method: 'state',
				critical: property === 'divergence',
				assertion: { stratum: row.stratum, property },
			})),
		),
	)
	return [
		...numbered.map((row) => buildStudyAgreementScenario(row.id, row.prompt)),
		...conversations.map((row) => ({
			path: `studies/generation/scenarios/${row.id}.json`,
			value: {
				id: row.id,
				goals: row.turns.map((content, index) => ({
					id: `turn-${index + 1}`,
					input: {
						content,
						...(row.system === undefined ? {} : { system: row.system }),
						...(row.stop === undefined ? {} : { stop: [...row.stop] }),
					},
				})),
			},
		})),
		{ path: `studies/${directory}/rubric.json`, value: { version: '1', criteria: agreement } },
		...(draw.consumer === false
			? []
			: [{ path: 'studies/consumer/rubric.json', value: { version: '1', criteria: consumer } }]),
	]
}

/**
 * Builds one agreement scenario's file: the `ollama` goal with its prompt, then the `learn` goal.
 * @param id - The scenario's id.
 * @param prompt - The raw prompt.
 * @returns The scenario file.
 * @example buildStudyAgreementScenario('agreement-001', 'The capital of France is').path // 'studies/generation/scenarios/agreement-001.json'
 */
export function buildStudyAgreementScenario(id: string, prompt: string): StudySetFile {
	return {
		path: `studies/generation/scenarios/${id}.json`,
		value: {
			id,
			goals: [
				{ id: 'ollama', input: { prompt } },
				{ id: 'learn', input: {} },
			],
		},
	}
}

/**
 * Builds each prompt's own two criteria: Ollama's continuation retained on the `ollama` goal, and every decisive position agreeing on the `learn` goal.
 * @param scenarios - The prompts' scenario ids.
 * @param stratum - The stratum they read in.
 * @returns Two criteria per scenario, in order.
 * @example buildStudyAgreementCriteria(['agreement-001'], 'prose').length // 2
 */
export function buildStudyAgreementCriteria(
	scenarios: readonly string[],
	stratum: string,
): readonly JSONValue[] {
	return scenarios.flatMap((id) =>
		[
			{ suffix: 'continuation', goal: 'ollama' },
			{ suffix: 'read', goal: 'learn' },
		].map((criterion) => ({
			id: `${id}-${criterion.suffix}`,
			scenario: id,
			goal: criterion.goal,
			method: 'state',
			critical: false,
			assertion: { stratum },
		})),
	)
}

/**
 * Builds one sealed supplement to a stratum: its scenarios, numbered on from `first`, its per-prompt rubric, and its declaration, which runs the `learn` arm alone.
 * @param options - The supplement's name, question, stratum, first number, and prompts.
 * @returns The scenario files, then the rubric, then the declaration.
 * @example buildStudyAgreementSupplement({ name: 'supplement', question: 'What does Ollama emit?', stratum: 'unicode', first: 169, prompts: ['Le café'] }).length // 3
 */
export function buildStudyAgreementSupplement(
	options: StudyAgreementSupplementOptions,
): readonly StudySetFile[] {
	const ids = options.prompts.map(
		(_, index) => `agreement-${String(options.first + index).padStart(3, '0')}`,
	)
	return [
		...ids.map((id, index) => buildStudyAgreementScenario(id, options.prompts[index] ?? '')),
		{
			path: `studies/${options.name}/rubric.json`,
			value: { version: '1', criteria: buildStudyAgreementCriteria(ids, options.stratum) },
		},
		buildStudyAgreementDeclaration({
			name: options.name,
			question: options.question,
			scenarios: ids,
		}),
	]
}

/**
 * Builds a declaration that runs the `learn` arm alone over a set's scenarios, with one trial per scenario.
 * @param options - The declaration's name, question, and scenario ids in order.
 * @returns The declaration file, `studies/<name>/study.json`.
 * @example buildStudyAgreementDeclaration({ name: 'sealed', question: 'What does Ollama emit?', scenarios: ['sealed-001'] }).path // 'studies/sealed/study.json'
 */
export function buildStudyAgreementDeclaration(
	options: StudyAgreementDeclarationOptions,
): StudySetFile {
	return {
		path: `studies/${options.name}/study.json`,
		value: {
			name: options.name,
			version: '1',
			question: options.question,
			purpose: 'mechanism',
			driver: STUDY_GENERATION_DRIVER,
			arms: ['learn'],
			order: [['learn']],
			scenarios: [...options.scenarios],
			retries: 0,
			rubric: 'rubric.json',
		},
	}
}

/**
 * Renders a set file's text as a set writes it: tab-indented JSON and a final line feed.
 * @param file - The file.
 * @returns The text.
 * @example renderStudySetFile({ path: 'a.json', value: {} }) // '{}\n'
 */
export function renderStudySetFile(file: StudySetFile): string {
	return `${JSON.stringify(file.value, null, '\t')}\n`
}

/**
 * Computes a set's digest: the SHA-256 of each file's path, a line feed, its own SHA-256, and a line feed, over the files in byte order of their paths.
 * @param files - Each file's slash-separated path from the workspace root and its bytes.
 * @returns The digest as lowercase hexadecimal.
 * @example computeStudySetDigest([{ path: 'a.json', bytes: '{}\n' }]).length // 64
 */
export function computeStudySetDigest(
	files: ReadonlyArray<{ readonly path: string; readonly bytes: string | Uint8Array }>,
): string {
	return files
		.toSorted((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0))
		.reduce(
			(hash, file) =>
				hash.update(`${file.path}\n${createHash('sha256').update(file.bytes).digest('hex')}\n`),
			createHash('sha256'),
		)
		.digest('hex')
}

/**
 * Compares learn's reply with Ollama's raw greedy turn, position by position, an end draw included, to the first token that differs.
 * @remarks
 * Learn's sequence is its yielded tokens plus its end draw when it ended on one. Ollama's is its
 * entries plus an end draw when it stopped with one more counted token than it emitted. The
 * comparison covers the positions both sequences hold.
 * @param turn - The turn's retained evidence.
 * @returns The compared count, and the first differing position with Ollama's margin there.
 * @example compareStudyConsumerTurn(turn).index // undefined when the turns agree
 */
export function compareStudyConsumerTurn(turn: StudyConsumerTurn): StudyConsumerDivergence {
	const { ollama, tokens, reply } = turn
	const learned = reply.tokens.length + (reply.reason === 'end' ? 1 : 0)
	const ended =
		tokens.length === ollama.entries.length &&
		ollama.reason === 'stop' &&
		ollama.completion === ollama.entries.length + 1
	const compared = Math.min(learned, tokens.length + (ended ? 1 : 0))
	const index = Array.from({ length: compared }, (_, position) => position).find(
		(position) => reply.tokens[position] !== tokens[position],
	)
	const entry = index === undefined ? undefined : ollama.entries[index]
	return {
		compared,
		index,
		margin: entry === undefined ? undefined : computeStudyAgreementMargin(entry),
	}
}

/**
 * Scans a consumer reply for broken provider invariants: deltas that don't join to the content, a truncation that doesn't match the generation's reason, and usage that differs from the counts.
 * @param turn - The turn's retained evidence.
 * @returns A finding per broken invariant; empty when all hold.
 * @example scanStudyConsumerReply(turn) // []
 */
export function scanStudyConsumerReply(turn: StudyConsumerTurn): readonly string[] {
	const { reply } = turn
	const completion = reply.tokens.length + (reply.reason === 'end' ? 1 : 0)
	return [
		...(reply.deltas.join('') === reply.content ? [] : ['the deltas do not join to the content']),
		...(reply.truncated === (reply.reason === 'limit' || reply.reason === 'context')
			? []
			: [`truncated is ${reply.truncated} for reason ${reply.reason ?? 'stop'}`]),
		...(reply.usage.prompt === reply.prompt.length
			? []
			: [`usage counts ${reply.usage.prompt} prompt tokens for ${reply.prompt.length}`]),
		...(reply.usage.completion === completion
			? []
			: [`usage counts ${reply.usage.completion} completion tokens for ${completion}`]),
		...(reply.usage.total === reply.usage.prompt + reply.usage.completion
			? []
			: ['usage total differs from its sum']),
	]
}

/**
 * Judges one consumer criterion: no first divergence at a decisive position, or the provider's invariants.
 * @remarks
 * A divergence where Ollama reports no entry, at its own end draw, has no margin, so its verdict is
 * `unknown`; missing evidence is `unknown` too.
 * @param target - The trial and criterion to judge.
 * @returns The verdict, its reason, and the turn's row as its citation.
 * @example judgeStudyConsumer(target).method // 'state'
 */
export function judgeStudyConsumer(target: StudyGradeTarget): StudyGradeVerdict {
	const assertion = target.criterion.assertion
	const references = findStudyGenerationRow(target.evidence, 'turn', target.criterion.goal)
	const [cited] = references
	const turn = cited?.row === undefined ? undefined : target.evidence[cited.row]?.value
	if (!isStudyConsumerAssertion(assertion) || !isStudyConsumerTurn(turn))
		return { verdict: 'unknown', method: 'state', reason: 'No retained turn', references }
	if (assertion.property === 'invariants') {
		const findings = scanStudyConsumerReply(turn)
		return {
			verdict: findings.length === 0 ? 'achieved' : 'unsuccessful',
			method: 'state',
			reason: findings.length === 0 ? 'every invariant holds' : findings.join('; '),
			references,
		}
	}
	if (turn.harness !== undefined)
		return {
			verdict: 'unknown',
			method: 'state',
			reason: `harness fault: ${turn.harness}`,
			references,
		}
	const divergence = compareStudyConsumerTurn(turn)
	if (divergence.index === undefined)
		return {
			verdict: 'achieved',
			method: 'state',
			reason: `no divergence over ${divergence.compared} positions`,
			references,
		}
	return {
		verdict:
			divergence.margin === undefined
				? 'unknown'
				: divergence.margin >= STUDY_AGREEMENT_MARGIN
					? 'unsuccessful'
					: 'achieved',
		method: 'state',
		reason: `first divergence at position ${divergence.index} of ${divergence.compared}, Ollama margin ${divergence.margin === undefined ? 'unreported' : divergence.margin.toFixed(4)}`,
		references,
	}
}
