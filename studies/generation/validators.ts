import type {
	StudyAgreementAssertion,
	StudyAgreementChoice,
	StudyAgreementContinuation,
	StudyAgreementEntry,
	StudyAgreementFlip,
	StudyAgreementInput,
	StudyAgreementPromptAssertion,
	StudyAgreementReading,
	StudyConsumerAssertion,
	StudyConsumerInput,
	StudyConsumerReply,
	StudyConsumerTurn,
	StudyGenerationProvider,
	StudyGenerationRuntime,
	StudyGenerationSettings,
} from './types.js'
import {
	arrayOf,
	holds,
	isFunction,
	isNonEmptyString,
	isNumber,
	isObject,
	isRecord,
	isString,
	literalOf,
	recordOf,
} from '@orkestrel/contract'
import { isStudyOllamaMetadata } from '@orkestrel/study/server'

/** Checks whether a value is a positive safe integer.
 * @example isStudyCount(32) // true
 */
export function isStudyCount(value: unknown): value is number {
	return isNumber(value) && Number.isSafeInteger(value) && value > 0
}

/** Checks whether a value is a nonnegative safe integer.
 * @example isStudyIndex(0) // true
 */
export function isStudyIndex(value: unknown): value is number {
	return isNumber(value) && Number.isSafeInteger(value) && value >= 0
}

/** Checks whether a value is a finite log-probability.
 * @example isStudyLogprob(-0.1) // true
 */
export function isStudyLogprob(value: unknown): value is number {
	return isNumber(value) && Number.isFinite(value)
}

/** Checks whether a value indexes a bit of a 32-bit word, from 0 to 31.
 * @example isStudyBit(31) // true
 */
export function isStudyBit(value: unknown): value is number {
	return isStudyIndex(value) && value < 32
}

/** Checks whether a value is a nonempty list of nonempty stop strings.
 * @example isStudyStops(['.']) // true
 */
export function isStudyStops(value: unknown): value is readonly string[] {
	return arrayOf(isNonEmptyString)(value) && Array.isArray(value) && value.length > 0
}

/** Checks whether a value is a byte, an integer from 0 to 255.
 * @example isStudyByte(255) // true
 */
export function isStudyByte(value: unknown): value is number {
	return isStudyIndex(value) && value <= 255
}

/** Checks whether a value is a lowercase hexadecimal SHA-256 digest.
 * @example isStudySHA256('a'.repeat(64)) // true
 */
export function isStudySHA256(value: unknown): value is string {
	return isString(value) && /^[0-9a-f]{64}$/.test(value)
}

/** Checks whether a value is an agreement goal's public input, its prompt and nothing else.
 * @example isStudyAgreementInput({ prompt: 'The capital of France is' }) // true
 */
export function isStudyAgreementInput(value: unknown): value is StudyAgreementInput {
	return recordOf({ prompt: isNonEmptyString })(value)
}

/** Checks whether a value is one token Ollama reports: its bytes and a finite log-probability.
 * @example isStudyAgreementChoice({ bytes: [33], logprob: -0.1 }) // true
 */
export function isStudyAgreementChoice(value: unknown): value is StudyAgreementChoice {
	return recordOf({
		bytes: arrayOf(isStudyByte),
		logprob: isStudyLogprob,
	})(value)
}

/** Checks whether a value is one generated position: a choice and its alternatives.
 * @example isStudyAgreementEntry({ bytes: [33], logprob: -0.1, top: [] }) // true
 */
export function isStudyAgreementEntry(value: unknown): value is StudyAgreementEntry {
	return recordOf({
		bytes: arrayOf(isStudyByte),
		logprob: isStudyLogprob,
		top: arrayOf(isStudyAgreementChoice),
	})(value)
}

/** Checks whether a value is a retained Ollama continuation; an unreported `completion` is absent.
 * @example isStudyAgreementContinuation({ prompt: 5, completion: 1, reason: 'length', entries: [] }) // true
 */
export function isStudyAgreementContinuation(value: unknown): value is StudyAgreementContinuation {
	return recordOf(
		{
			prompt: isStudyIndex,
			completion: isStudyIndex,
			reason: isNonEmptyString,
			entries: arrayOf(isStudyAgreementEntry),
		},
		['completion'],
	)(value)
}

/** Checks whether a value is a retained forced read: one more pick than tokens.
 * @example isStudyAgreementReading({ prompt: 5, tokens: [7], picks: [7, 9] }) // true
 */
export function isStudyAgreementReading(value: unknown): value is StudyAgreementReading {
	return holds(
		() =>
			recordOf({
				prompt: isStudyIndex,
				tokens: arrayOf(isStudyIndex),
				picks: arrayOf(isStudyIndex),
			})(value) &&
			isRecord(value) &&
			Array.isArray(value.picks) &&
			Array.isArray(value.tokens) &&
			value.picks.length === value.tokens.length + 1,
	)
}

/** Checks whether a value names one bit of one element of one tensor.
 * @example isStudyAgreementFlip({ tensor: 'output_norm.weight', element: 0, bit: 26 }) // true
 */
export function isStudyAgreementFlip(value: unknown): value is StudyAgreementFlip {
	return recordOf({
		tensor: isNonEmptyString,
		element: isStudyIndex,
		bit: isStudyBit,
	})(value)
}

/** Checks whether a value is a stratum's membership with a shift of 0 or 1.
 * @example isStudyAgreementAssertion({ stratum: 'prose', main: ['agreement-001'], reserve: [], shift: 0 }) // true
 */
export function isStudyAgreementAssertion(value: unknown): value is StudyAgreementAssertion {
	return holds(
		() =>
			recordOf({
				stratum: isNonEmptyString,
				main: arrayOf(isNonEmptyString),
				reserve: arrayOf(isNonEmptyString),
				shift: literalOf(0, 1),
			})(value) &&
			isRecord(value) &&
			Array.isArray(value.main) &&
			value.main.length > 0,
	)
}

/** Checks whether a value is one prompt's stratum and nothing else.
 * @example isStudyAgreementPromptAssertion({ stratum: 'prose' }) // true
 */
export function isStudyAgreementPromptAssertion(
	value: unknown,
): value is StudyAgreementPromptAssertion {
	return recordOf({ stratum: isNonEmptyString })(value)
}

/** Checks whether a value is a consumer turn's public input, with optional system text and stop strings.
 * @example isStudyConsumerInput({ content: 'Hello' }) // true
 */
export function isStudyConsumerInput(value: unknown): value is StudyConsumerInput {
	return recordOf(
		{
			content: isNonEmptyString,
			system: isNonEmptyString,
			stop: isStudyStops,
		},
		['system', 'stop'],
	)(value)
}

/** Checks whether a value is a retained consumer reply.
 * @example isStudyConsumerReply(undefined) // false
 */
export function isStudyConsumerReply(value: unknown): value is StudyConsumerReply {
	return recordOf(
		{
			prompt: arrayOf(isStudyIndex),
			tokens: arrayOf(isStudyIndex),
			reason: literalOf('end', 'limit', 'context'),
			deltas: arrayOf(isString),
			content: isString,
			truncated: (truncated: unknown) => typeof truncated === 'boolean',
			usage: recordOf({ prompt: isStudyIndex, completion: isStudyIndex, total: isStudyIndex }),
		},
		['reason'],
	)(value)
}

/** Checks whether a value is a retained consumer turn: Ollama's turn, its tokens as learn's ids, and learn's reply.
 * @example isStudyConsumerTurn(undefined) // false
 */
export function isStudyConsumerTurn(value: unknown): value is StudyConsumerTurn {
	return holds(
		() =>
			recordOf(
				{
					ollama: isStudyAgreementContinuation,
					tokens: arrayOf(isStudyIndex),
					reply: isStudyConsumerReply,
					harness: isNonEmptyString,
				},
				['harness'],
			)(value) &&
			isRecord(value) &&
			isRecord(value.ollama) &&
			Array.isArray(value.ollama.entries) &&
			Array.isArray(value.tokens) &&
			(value.harness === undefined
				? value.tokens.length <= value.ollama.entries.length
				: value.tokens.length === 0),
	)
}

/** Checks whether a value is a consumer criterion's stratum and judged property.
 * @example isStudyConsumerAssertion({ stratum: 'plain', property: 'divergence' }) // true
 */
export function isStudyConsumerAssertion(value: unknown): value is StudyConsumerAssertion {
	return recordOf({
		stratum: isNonEmptyString,
		property: literalOf('divergence', 'invariants'),
	})(value)
}

/** Checks whether a value is the driver's settings, with no other member.
 * @example isStudyGenerationSettings({}) // false
 */
export function isStudyGenerationSettings(value: unknown): value is StudyGenerationSettings {
	return recordOf({
		store: isNonEmptyString,
		digest: isStudySHA256,
		limit: isStudyCount,
		predict: isStudyCount,
		reply: isStudyCount,
		flip: isStudyAgreementFlip,
		metadata: isStudyOllamaMetadata,
	})(value)
}

/** Checks whether the admitted learn entry exposes what the sessions load and drive.
 * @example isStudyGenerationRuntime({}) // false
 */
export function isStudyGenerationRuntime(value: unknown): value is StudyGenerationRuntime {
	return holds(
		() =>
			isObject(value) &&
			[
				'computeTopK',
				'createBackbone',
				'createSerialExecutor',
				'createChatTemplate',
				'createInferProvider',
				'readGGUFHeader',
				'MemorySource',
			].every((key) => key in value && isFunction(Reflect.get(value, key))),
	)
}

/** Checks whether the admitted Ollama entry exposes its timing reader.
 * @example isStudyGenerationProvider({}) // false
 */
export function isStudyGenerationProvider(value: unknown): value is StudyGenerationProvider {
	return holds(
		() => isObject(value) && 'extractMetrics' in value && isFunction(value.extractMetrics),
	)
}
