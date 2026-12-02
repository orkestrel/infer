import type { GenerationReason } from '@orkestrel/infer'
import type { StudyConsumerGeneration, StudyConsumerRecordOptions } from '../types.js'

/**
 * Holds one generation's record while it runs: its prompt, each id it yielded so far, and its reason once it returns.
 * @remarks
 * A consumer that stops reading a generation leaves it suspended, so the record reads every id
 * yielded so far and no reason.
 * @example
 * ```ts
 * const record = new StudyConsumerRecord({ prompt: [1, 2] })
 * record.add(7)
 * record.finish('end')
 * record.generation // { prompt: [1, 2], tokens: [7], reason: 'end' }
 * ```
 */
export class StudyConsumerRecord {
	readonly #prompt: readonly number[]
	readonly #tokens: number[] = []
	#reason: GenerationReason | undefined

	constructor(options: StudyConsumerRecordOptions) {
		this.#prompt = [...options.prompt]
	}

	/** Holds a snapshot of the generation so far. */
	get generation(): StudyConsumerGeneration {
		return { prompt: [...this.#prompt], tokens: [...this.#tokens], reason: this.#reason }
	}

	/** Records one yielded id.
	 * @param token - The id the generation yielded.
	 * @example record.add(7)
	 */
	add(token: number): void {
		this.#tokens.push(token)
	}

	/** Records the reason the generation returned.
	 * @param reason - The generation's reason.
	 * @example record.finish('limit')
	 */
	finish(reason: GenerationReason): void {
		this.#reason = reason
	}
}
