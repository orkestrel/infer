import type { StudyContext } from '@orkestrel/study'
import type { StudyAgreementContinuation, StudyGenerationTransportOptions } from '../types.js'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { StudyError } from '@orkestrel/study'
import { StudyOllamaTransport, buildStudyOllamaModels, valueToWire } from '@orkestrel/study/server'
import {
	buildStudyGenerationRequest,
	buildStudyGenerationRoles,
	readStudyAgreementContinuation,
} from '../helpers.js'

/**
 * Sends a trial's raw greedy generate requests to Ollama through Study's transport, with each goal's verification passes and the model's placement check.
 * @remarks
 * Every request is the raw generate wire, which Study's transport names the judge role. After each
 * live request it reads `/api/ps` and refuses unless the model is loaded with `size_vram` 0; a
 * replayed trial reads no daemon, so it reads no placement.
 * @example
 * ```ts
 * const transport = new StudyGenerationTransport({ profile, settings, provider, predict: 32, signal })
 * const continuation = await transport.execute('ollama', context, () =>
 * 	transport.generate('ollama', 'The capital of France is', context),
 * )
 * ```
 */
export class StudyGenerationTransport {
	readonly #options: StudyGenerationTransportOptions
	readonly #transport: StudyOllamaTransport

	constructor(options: StudyGenerationTransportOptions) {
		const provider = options.profile.provider
		if (provider === undefined) throw new StudyError('CONFIG', 'Generation requires a provider')
		this.#options = options
		this.#transport = new StudyOllamaTransport({
			url: provider.url,
			room: options.profile.room,
			limit: options.profile.bounds.request,
			metadata: options.settings.metadata,
			models: buildStudyOllamaModels(provider),
			roles: buildStudyGenerationRoles(options.profile, options.predict),
			signal: options.signal,
			observe: true,
			extract: options.provider.extractTiming,
			...(options.exchanges === undefined ? {} : { exchanges: options.exchanges }),
			...(options.replay === undefined ? {} : { replay: options.replay }),
		})
	}

	/** Runs one goal's work between the transport's verification passes: the preflight before a trial's first goal, the postflight after its last.
	 * @param goal - The goal's id.
	 * @param context - The goal's admission, evidence, and cancellation.
	 * @param work - The goal's work.
	 * @returns What the work returns.
	 * @throws Thrown with the work's or a verification's failure, which the transport also retains.
	 * @example await transport.execute('learn', context, () => read())
	 */
	async execute<T>(goal: string, context: StudyContext, work: () => Promise<T>): Promise<T> {
		this.#transport.prepare({ goal, context, checkpoint: undefined })
		try {
			const goals = this.#options.exchanges?.declaration?.goals
			if (goals === undefined || goals[0] === goal) await this.#transport.verify()
			const result = await work()
			this.#transport.check()
			if (goals === undefined || goals.at(-1) === goal) await this.#transport.verify()
			return result
		} catch (error) {
			this.#transport.fail(error)
			throw error
		} finally {
			this.#transport.clear()
		}
	}

	/** Sends one raw prompt and reads Ollama's greedy continuation with its log-probabilities.
	 * @param goal - The bound goal's id.
	 * @param prompt - The raw prompt text.
	 * @param context - The bound goal's evidence.
	 * @returns The continuation.
	 * @throws StudyError - Thrown with code `FAULT` for a malformed reply, or a live model not loaded on the CPU alone.
	 * @example (await transport.generate('ollama', 'The capital of France is', context)).entries.length // 32
	 */
	async generate(
		goal: string,
		prompt: string,
		context: StudyContext,
	): Promise<StudyAgreementContinuation> {
		const provider = this.#options.profile.provider
		const policy = buildStudyGenerationRoles(this.#options.profile, this.#options.predict).judge
		if (provider === undefined || policy === undefined)
			throw new StudyError('CONFIG', 'Generation requires a provider')
		const response = await this.#transport.fetch('judge', new URL('/api/generate', provider.url), {
			method: 'POST',
			headers: { 'content-type': 'application/json' },
			body: buildStudyGenerationRequest(policy.model, prompt, policy.options),
		})
		const continuation = readStudyAgreementContinuation(parseJSON(await response.text()))
		this.#transport.check()
		if (this.#options.replay === undefined)
			await this.#place(goal, provider.url, policy.model, context)
		return continuation
	}

	/** Closes the transport and releases its readers.
	 * @example await transport.close()
	 */
	close(): Promise<void> {
		return this.#transport.close()
	}

	// Reads where the daemon holds its models and refuses unless the model sits on the CPU alone.
	async #place(goal: string, url: string, model: string, context: StudyContext): Promise<void> {
		const response = await fetch(new URL('/api/ps', url), {
			signal: AbortSignal.any([this.#options.signal, context.signal]),
		})
		const value: unknown = parseJSON(await response.text())
		const models = (isRecord(value) && isArray(value.models) ? value.models : [])
			.filter(isRecord)
			.map((entry) => ({ name: entry.name, vram: entry.size_vram }))
		await context.evidence.append({ event: 'placement', goal, value: valueToWire({ models }) })
		if (!models.some((entry) => entry.name === model) || models.some((entry) => entry.vram !== 0))
			throw new StudyError('FAULT', 'The model is not loaded on the CPU alone')
	}
}
