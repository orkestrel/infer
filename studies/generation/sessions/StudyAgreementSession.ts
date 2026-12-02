import type { BackboneInterface } from '@orkestrel/infer'
import type { StudyContext, StudyGoal, StudyProduct, StudySessionInterface } from '@orkestrel/study'
import type { StudyAgreementContinuation, StudyAgreementSessionOptions } from '../types.js'
import { StudyError } from '@orkestrel/study'
import { valueToWire } from '@orkestrel/study/server'
import { flipStudyAgreementBit, readStudyGenerationBase } from '../helpers.js'
import { isStudyAgreementInput } from '../validators.js'
import { StudyAgreementReader } from '../readers/StudyAgreementReader.js'
import { StudyGenerationTransport } from '../transports/StudyGenerationTransport.js'

/**
 * Owns one agreement trial: Ollama's raw greedy continuation of the prompt, then learn's forced read of it.
 * @remarks
 * The `ollama` goal retains Ollama's continuation. The `learn` goal loads the base Ollama loaded,
 * with the planted fault when the arm is `flipped`, and reads learn's greedy pick at each position
 * from the prompt alone through the prompt and every token Ollama emitted, on a strict serial
 * backbone.
 * @example
 * ```ts
 * const session = new StudyAgreementSession(options)
 * await session.execute({ id: 'ollama', input: { prompt: 'The capital of France is' } }, context)
 * await session.execute({ id: 'learn', input: {} }, context)
 * ```
 */
export class StudyAgreementSession implements StudySessionInterface {
	readonly #options: StudyAgreementSessionOptions
	readonly #abort = new AbortController()
	readonly #transport: StudyGenerationTransport
	#prompt: string | undefined
	#continuation: StudyAgreementContinuation | undefined
	#backbone: BackboneInterface | undefined

	constructor(options: StudyAgreementSessionOptions) {
		this.#options = options
		this.#transport = new StudyGenerationTransport({
			profile: options.profile,
			settings: options.settings,
			provider: options.provider,
			predict: options.settings.predict,
			signal: AbortSignal.any([options.signal, this.#abort.signal]),
			exchanges: options.exchanges,
			replay: options.replay,
		})
	}

	/** Runs the trial's `ollama` or `learn` goal.
	 * @param goal - The declared goal.
	 * @param context - The goal's admission, evidence, and cancellation.
	 * @returns The observed product, without a verdict.
	 * @throws StudyError - Thrown with code `CONFIG` for an undeclared goal or malformed input, and `FAULT` for a read before the continuation. A prompt count that differs from Ollama's, or a token that maps to no single id, is retained as a `harness` row instead.
	 * @example await session.execute({ id: 'learn', input: {} }, context)
	 */
	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		this.#abort.signal.throwIfAborted()
		if (goal.id === 'ollama')
			return this.#transport.execute(goal.id, context, () => this.#continue(goal, context))
		if (goal.id === 'learn')
			return this.#transport.execute(goal.id, context, () => this.#read(goal, context))
		throw new StudyError('CONFIG', `Agreement declares no goal ${JSON.stringify(goal.id)}`)
	}

	/** Releases the trial's transport and backbone.
	 * @example await session.close()
	 */
	async close(): Promise<void> {
		this.#abort.abort(new StudyError('FAULT', 'Agreement session closed'))
		try {
			await this.#transport.close()
		} finally {
			await this.#backbone?.destroy()
		}
	}

	// Asks Ollama for its greedy continuation of the prompt and retains it for the forced read.
	async #continue(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		if (!isStudyAgreementInput(goal.input))
			throw new StudyError('CONFIG', 'Agreement input is malformed')
		if (this.#continuation !== undefined)
			throw new StudyError('FAULT', 'Ollama already continued this trial')
		const continuation = await this.#transport.generate(goal.id, goal.input.prompt, context)
		this.#prompt = goal.input.prompt
		this.#continuation = continuation
		await context.evidence.append({
			event: 'continuation',
			goal: goal.id,
			value: valueToWire(continuation),
		})
		return {
			value: valueToWire({
				prompt: continuation.prompt,
				emitted: continuation.entries.length,
				reason: continuation.reason,
			}),
			partial: false,
		}
	}

	// Reads learn's greedy pick at every position of Ollama's continuation, with Ollama's tokens forced.
	async #read(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		const prompt = this.#prompt
		const continuation = this.#continuation
		if (prompt === undefined || continuation === undefined || this.#backbone !== undefined)
			throw new StudyError('FAULT', 'Learn reads once, after Ollama continued')
		const signal = AbortSignal.any([this.#abort.signal, context.signal])
		const backbone = await this.#load(goal, context, signal)
		const outcome = await new StudyAgreementReader({
			backbone,
			computeTopK: this.#options.subject.computeTopK,
		}).read(prompt, continuation, signal)
		if (!outcome.success) {
			await context.evidence.append({
				event: 'harness',
				goal: goal.id,
				value: { reason: outcome.error },
			})
			return { value: { harness: outcome.error }, partial: false }
		}
		await context.evidence.append({
			event: 'reading',
			goal: goal.id,
			value: valueToWire(outcome.value),
		})
		return {
			value: valueToWire({ prompt: outcome.value.prompt, positions: outcome.value.tokens.length }),
			partial: false,
		}
	}

	// Loads the base Ollama loaded on a strict serial backbone, with the planted fault for the flipped arm.
	async #load(
		goal: StudyGoal,
		context: StudyContext,
		signal: AbortSignal,
	): Promise<BackboneInterface> {
		const { subject, settings } = this.#options
		const bytes = readStudyGenerationBase(settings)
		const base = this.#options.flipped
			? flipStudyAgreementBit(bytes, subject.readGGUFHeader(bytes), settings.flip)
			: undefined
		if (base !== undefined)
			await context.evidence.append({
				event: 'fault',
				goal: goal.id,
				value: valueToWire(base.fault),
			})
		const backbone = await subject.createBackbone(new subject.MemorySource(base?.bytes ?? bytes), {
			executor: subject.createSerialExecutor(),
			strict: true,
			limit: settings.limit,
			signal,
		})
		this.#backbone = backbone
		if (base === undefined && backbone.digest !== settings.digest)
			throw new StudyError('CUSTODY', 'Learn loaded a base whose digest differs from Ollama’s')
		return backbone
	}
}
