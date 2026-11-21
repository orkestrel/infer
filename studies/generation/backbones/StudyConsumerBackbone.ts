import type {
	Architecture,
	BackboneInterface,
	Digest,
	GenerationOptions,
	GenerationResult,
	TokenizerInterface,
} from '@orkestrel/learn'
import type { StudyConsumerBackboneOptions, StudyConsumerGeneration } from '../types.js'
import { StudyConsumerRecord } from './StudyConsumerRecord.js'

/**
 * Delegates every member to a backbone unchanged and records each generation it runs: its prompt, the ids it yielded, and its reason.
 * @remarks
 * A provider sees text alone; this record holds the token ids a consumer read compares with
 * Ollama's. A generation the consumer stops reading, as a provider does at a stop string, records
 * the ids it yielded and no reason.
 * @example
 * ```ts
 * const recorder = new StudyConsumerBackbone({ backbone })
 * const provider = createLearnProvider({ backbone: recorder, sampler: { temperature: 0 } })
 * recorder.generations // one record per generation the provider ran
 * ```
 */
export class StudyConsumerBackbone implements BackboneInterface {
	readonly #backbone: BackboneInterface
	readonly #records: StudyConsumerRecord[] = []

	constructor(options: StudyConsumerBackboneOptions) {
		this.#backbone = options.backbone
	}

	get architecture(): Architecture {
		return this.#backbone.architecture
	}

	get digest(): Digest {
		return this.#backbone.digest
	}

	get tokenizer(): TokenizerInterface {
		return this.#backbone.tokenizer
	}

	get strict(): boolean {
		return this.#backbone.strict
	}

	get limit(): number {
		return this.#backbone.limit
	}

	/** Holds a snapshot of each generation run so far, in order, a running one as far as it has yielded. */
	get generations(): readonly StudyConsumerGeneration[] {
		return this.#records.map((record) => record.generation)
	}

	/** Embeds one state at a feature depth, as the delegate does.
	 * @example await recorder.embed(tokens, 30)
	 */
	embed(tokens: readonly number[], depth: number, signal?: AbortSignal): Promise<Float32Array> {
		return this.#backbone.embed(tokens, depth, signal)
	}

	/** Predicts the next-token logits for a sequence, as the delegate does.
	 * @example await recorder.predict(tokens)
	 */
	predict(tokens: readonly number[], signal?: AbortSignal): Promise<Float32Array> {
		return this.#backbone.predict(tokens, signal)
	}

	/** Generates token ids after a prompt, as the delegate does, and records each id as it yields it and the reason when it returns.
	 * @example for await (const token of recorder.generate(prompt, { limit: 8 })) tokens.push(token)
	 */
	async *generate(
		tokens: readonly number[],
		options?: GenerationOptions,
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		const record = new StudyConsumerRecord({ prompt: tokens })
		this.#records.push(record)
		const generation = this.#backbone.generate(tokens, options, signal)
		for (;;) {
			const step = await generation.next()
			if (step.done) {
				record.finish(step.value.reason)
				return step.value
			}
			record.add(step.value)
			yield step.value
		}
	}

	/** Releases the delegate's threads and memory.
	 * @example await recorder.destroy()
	 */
	destroy(): Promise<void> {
		return this.#backbone.destroy()
	}
}
