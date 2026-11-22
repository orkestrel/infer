import type { Result } from '@orkestrel/contract'
import type {
	StudyAgreementContinuation,
	StudyAgreementReaderOptions,
	StudyAgreementReading,
	StudyAgreementRecording,
	StudyAgreementRows,
} from '../types.js'
import { StudyError } from '@orkestrel/study'
import {
	buildStudyAgreementVocabulary,
	computeStudyAgreementTokens,
	selectStudyAgreementScenarios,
} from '../helpers.js'

/**
 * Reads learn's greedy pick at every position of an Ollama continuation, with Ollama's tokens forced as the prefix.
 * @remarks
 * The prompt and each emitted token's prefix go through the backbone's `predict`, whose cache
 * forwards the prompt once and one token per later position. A prompt count that differs from
 * Ollama's, or a token that maps to no single id, returns the harness fault instead of a read.
 * @example
 * ```ts
 * const reader = new StudyAgreementReader({ backbone, computeTopK })
 * const outcome = await reader.read('The capital of France is', continuation)
 * outcome.success && outcome.value.picks.length // one more than Ollama's tokens
 * ```
 */
export class StudyAgreementReader {
	readonly #options: StudyAgreementReaderOptions
	readonly #vocabulary: ReadonlyMap<string, readonly number[]>

	constructor(options: StudyAgreementReaderOptions) {
		this.#options = options
		this.#vocabulary = buildStudyAgreementVocabulary(
			options.backbone.tokenizer,
			options.backbone.architecture.vocabulary,
		)
	}

	/** Reads one prompt's continuation.
	 * @param prompt - The raw prompt Ollama continued.
	 * @param continuation - Ollama's continuation.
	 * @param signal - Cancels the read.
	 * @returns The read, or the harness fault that keeps the prompt apart from agreement.
	 * @throws StudyError - Thrown with code `FAULT` when learn predicts no token.
	 * @example await reader.read('The capital of France is', continuation)
	 */
	async read(
		prompt: string,
		continuation: StudyAgreementContinuation,
		signal?: AbortSignal,
	): Promise<Result<StudyAgreementReading, string>> {
		const { backbone, computeTopK } = this.#options
		const tokens = backbone.tokenizer.encode(prompt)
		const outcome = computeStudyAgreementTokens(tokens.length, continuation, this.#vocabulary)
		if (!outcome.success) return outcome
		const ids = outcome.value
		const picks: number[] = []
		for (let position = 0; position <= ids.length; position += 1) {
			const logits = await backbone.predict([...tokens, ...ids.slice(0, position)], signal)
			const [pick] = computeTopK(logits, 1)
			if (pick === undefined) throw new StudyError('FAULT', 'Learn predicted no token')
			picks.push(pick)
		}
		return { success: true, value: { prompt: tokens.length, tokens: ids, picks } }
	}

	/** Reads every scenario of a sealed recording that a stratum criterion's reserve rule selects, in id order.
	 * @param recording - The recording's continuations, prompts, and stratum criteria.
	 * @param signal - Cancels the reads.
	 * @returns The recording's continuations, each selected scenario's read, and the scenarios whose read is a harness fault.
	 * @throws StudyError - Thrown with code `FAULT` when learn predicts no token.
	 * @example (await reader.collect(recording)).readings.size // every selected scenario that maps
	 */
	async collect(
		recording: StudyAgreementRecording,
		signal?: AbortSignal,
	): Promise<StudyAgreementRows> {
		const scenarios = [
			...new Set(
				recording.criteria.flatMap(
					(criterion) =>
						selectStudyAgreementScenarios(criterion.assertion, recording.continuations).scenarios,
				),
			),
		].toSorted()
		const outcomes: Array<readonly [string, Result<StudyAgreementReading, string>]> = []
		for (const id of scenarios) {
			const prompt = recording.prompts.get(id)
			const continuation = recording.continuations.get(id)
			if (prompt === undefined || continuation === undefined) continue
			outcomes.push([id, await this.read(prompt, continuation, signal)])
		}
		return {
			continuations: recording.continuations,
			readings: new Map(
				outcomes.flatMap(([id, outcome]) =>
					outcome.success ? [[id, outcome.value] as const] : [],
				),
			),
			harness: new Set(outcomes.flatMap(([id, outcome]) => (outcome.success ? [] : [id]))),
		}
	}
}
