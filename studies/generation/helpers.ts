import type { Result } from '@orkestrel/contract'
import type { GGUFHeader, TokenizerInterface } from '@orkestrel/learn'
import type { StudyEvidence, StudyProfile } from '@orkestrel/study'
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
	StudyAgreementEntry,
	StudyAgreementFlip,
	StudyAgreementReading,
	StudyAgreementStratum,
	StudyConsumerDivergence,
	StudyConsumerTurn,
	StudyGenerationSettings,
} from './types.js'
import {
	attempt,
	canonicalStringify,
	isArray,
	isNumber,
	isRecord,
	isString,
} from '@orkestrel/contract'
import { StudyError, isStudyError } from '@orkestrel/study'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
	STUDY_AGREEMENT_ALTERNATIVES,
	STUDY_AGREEMENT_ARMS,
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_FLOOR,
	STUDY_AGREEMENT_GOALS,
	STUDY_AGREEMENT_MARGIN,
	STUDY_CONSUMER_ARM,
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
): {
	readonly continuations: ReadonlyMap<string, StudyAgreementContinuation>
	readonly readings: ReadonlyMap<string, StudyAgreementReading>
	readonly harness: ReadonlySet<string>
} {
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
	const assertion = target.criterion.assertion
	if (isStudyAgreementPromptAssertion(assertion)) return judgeStudyAgreementPrompt(target)
	if (!isStudyAgreementAssertion(assertion))
		return { verdict: 'unknown', method: 'state', reason: 'Malformed assertion', references: [] }
	const { continuations, readings, harness } = collectStudyAgreementRows(input, target.trial.arm)
	const references = findStudyGenerationRow(target.evidence, 'continuation', 'ollama')
	if (target.criterion.goal === 'ollama') {
		const selection = selectStudyAgreementScenarios(assertion, continuations)
		const drawn = selection.scenarios.length - assertion.main.length
		const reason = `${assertion.stratum}: ${selection.decisive} decisive of ${selection.positions} positions over ${selection.scenarios.length} scenarios, ${drawn} drawn from the reserve${selection.missing.length === 0 ? '' : `; missing ${selection.missing.join(', ')}`}`
		return {
			verdict:
				selection.missing.length > 0
					? 'unknown'
					: selection.decisive >= STUDY_AGREEMENT_FLOOR
						? 'achieved'
						: 'unsuccessful',
			method: 'state',
			reason,
			references,
		}
	}
	const reading = computeStudyAgreementStratum(assertion, continuations, readings, harness)
	return {
		verdict:
			reading.missing.length > 0 || reading.decisive < STUDY_AGREEMENT_FLOOR
				? 'unknown'
				: reading.settled >= STUDY_AGREEMENT_BAR * reading.decisive
					? 'achieved'
					: 'unsuccessful',
		method: 'state',
		reason: `shift ${assertion.shift}; ${describeStudyAgreementStratum(reading)}`,
		references,
	}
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
