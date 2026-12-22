import type {
	AdapterInterface,
	BackboneInterface,
	GenerationResult,
	MaskInterface,
} from '@orkestrel/infer'
import type { ForwardMeter } from '../meters/ForwardMeter.ts'
import type { EvaluationLogits, EvaluationReading, EvaluationStep } from '../types.ts'
import {
	compileSchemaGrammar,
	computeMixers,
	computeTopK,
	createSchemaMask,
	digestBytes,
} from '@orkestrel/infer'
import { EVALUATION_LOGITS } from '../constants.ts'

/**
 * Runs evaluation steps on one backbone, greedily, and measures what each one computed.
 *
 * @remarks
 * A step binds its arm's pack when the backbone holds another binding, and a `cold` step first
 * predicts one token that differs from the prompt's first, so no cached row serves its prompt. On a
 * base of attention blocks alone the step predicts the prompt and keeps the highest logits, then
 * generates over the rows the prediction cached. On a base with delta blocks, whose states cannot
 * return to an earlier row, a step whose next step repeats its prompt keeps a snapshot of all but
 * the prompt's last row, and the reading carries no logits. A masked arm enforces the row's schema.
 * Thrown when an arm names a pack the runner holds no adapter for, when a masked arm meets a row with
 * no schema, and when a `cold` step computes fewer rows than its prompt holds.
 *
 * @example
 * ```ts
 * const runner = new StepRunner({ backbone, meter, packs: new Map() })
 * const reading = await runner.execute(step)
 * reading.tokens.length <= step.prompt.limit // true
 * ```
 */
export class StepRunner {
	readonly #backbone: BackboneInterface
	readonly #meter: ForwardMeter
	readonly #packs: ReadonlyMap<string, AdapterInterface>
	readonly #hybrid: boolean

	/**
	 * Creates a runner over a backbone whose forward the meter watches.
	 *
	 * @param input - The backbone, the meter watching its forward, and the adapters by pack label
	 */
	constructor(input: {
		readonly backbone: BackboneInterface
		readonly meter: ForwardMeter
		readonly packs: ReadonlyMap<string, AdapterInterface>
	}) {
		this.#backbone = input.backbone
		this.#meter = input.meter
		this.#packs = input.packs
		this.#hybrid = computeMixers(input.backbone.architecture).includes('delta')
	}

	/** Runs one step and returns its reading. */
	async execute(step: EvaluationStep): Promise<EvaluationReading> {
		const { tokens, schema, limit } = step.prompt
		const adapter = step.arm.pack === undefined ? undefined : this.#packs.get(step.arm.pack)
		if (step.arm.pack !== undefined && adapter === undefined) {
			throw new Error(
				`The arm ${step.arm.name} binds ${step.arm.pack}, which the page never loaded.`,
			)
		}
		if (step.arm.masked && schema === undefined) {
			throw new Error(
				`The masked arm ${step.arm.name} meets the row ${step.prompt.id}, which holds no schema.`,
			)
		}
		const binding = performance.now()
		const bound = this.#backbone.adapter?.digest !== adapter?.digest
		if (bound) {
			if (this.#backbone.adapt === undefined) {
				throw new Error(`The arm ${step.arm.name} binds a pack, and the backbone binds none.`)
			}
			await this.#backbone.adapt(adapter)
		}
		const bind = bound ? performance.now() - binding : 0
		const first = tokens[0] ?? 0
		if (step.reuse === 'cold') {
			await this.#backbone.predict([(first + 1) % this.#backbone.architecture.vocabulary])
		}
		this.#meter.take()
		const started = performance.now()
		const logits = this.#hybrid ? undefined : await this.#backbone.predict(tokens)
		const kept = logits === undefined ? undefined : await this.#keep(logits)
		const mask: MaskInterface | undefined =
			step.arm.masked && schema !== undefined
				? createSchemaMask({
						grammar: compileSchemaGrammar(schema),
						tokenizer: this.#backbone.tokenizer,
					})
				: undefined
		const generation = this.#backbone.generate(tokens, {
			limit,
			...(mask === undefined ? {} : { mask }),
			...(this.#hybrid && step.repeated ? { prefix: tokens.length - 1 } : {}),
		})
		const head = await generation.next()
		const computed = this.#meter.take() - (logits === undefined ? 0 : 1)
		const opened = performance.now()
		if (step.reuse === 'cold' && computed < tokens.length) {
			throw new Error(
				`The cold step ${step.key} computed ${computed} of its ${tokens.length} prompt rows.`,
			)
		}
		const drawn =
			head.done === true
				? { ids: [], result: head.value }
				: await this.#drain(generation, head.value)
		return {
			tokens: drawn.ids,
			text: this.#backbone.tokenizer.decode(drawn.ids),
			reason: drawn.result.reason,
			computed,
			bind,
			prefill: opened - started,
			decode: performance.now() - opened,
			...(kept === undefined ? {} : { logits: kept }),
		}
	}

	// Keeps a prediction's highest logits and a digest of every logit's bytes.
	async #keep(logits: Float32Array): Promise<EvaluationLogits> {
		const ids = Array.from(computeTopK(logits, EVALUATION_LOGITS))
		return {
			ids,
			values: ids.map((id) => logits[id] ?? Number.NaN),
			sha256: await digestBytes(new Uint8Array(Float32Array.from(logits).buffer)),
		}
	}

	// Draws the rest of a generation after its first token.
	async #drain(
		generation: AsyncGenerator<number, GenerationResult>,
		first: number,
	): Promise<{ readonly ids: readonly number[]; readonly result: GenerationResult }> {
		const ids = [first]
		for (;;) {
			const next = await generation.next()
			if (next.done === true) return { ids, result: next.value }
			ids.push(next.value)
		}
	}
}
