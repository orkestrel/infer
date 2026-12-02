import type { AgentInterface } from '@orkestrel/agent'
import type { ChatTemplateInterface } from '@orkestrel/infer'
import type { StudyContext, StudyGoal, StudyProduct, StudySessionInterface } from '@orkestrel/study'
import type {
	StudyConsumerInput,
	StudyConsumerReply,
	StudyConsumerSessionOptions,
} from '../types.js'
import { createAgent } from '@orkestrel/agent'
import { canonicalStringify } from '@orkestrel/contract'
import { StudyError } from '@orkestrel/study'
import { valueToWire } from '@orkestrel/study/server'
import {
	buildStudyAgreementVocabulary,
	computeStudyAgreementTokens,
	readStudyGenerationBase,
} from '../helpers.js'
import { isStudyConsumerInput } from '../validators.js'
import { StudyConsumerBackbone } from '../backbones/StudyConsumerBackbone.js'
import { StudyGenerationTransport } from '../transports/StudyGenerationTransport.js'

/**
 * Owns one consumer conversation: each turn, Ollama's raw greedy turn on the text learn renders, then learn's greedy turn through an agent.
 * @remarks
 * The agent is `createAgent(provider)` with its default options, given the conversation's `system`
 * text when it carries one, over a learn provider on a strict serial backbone that records each
 * generation's token ids. The conversation's system text and stop strings come from its first turn
 * and stay fixed. The session imports `createAgent` from `@orkestrel/agent` itself, because Study's
 * server entry imports that package, so a profile with one Agent install selects learn's entry as
 * its `agent`.
 * @example
 * ```ts
 * const session = new StudyConsumerSession(options)
 * await session.execute({ id: 'turn-1', input: { content: 'What is a comet?' } }, context)
 * ```
 */
export class StudyConsumerSession implements StudySessionInterface {
	readonly #options: StudyConsumerSessionOptions
	readonly #abort = new AbortController()
	readonly #transport: StudyGenerationTransport
	#configuration: string | undefined
	#backbone: StudyConsumerBackbone | undefined
	#template: ChatTemplateInterface | undefined
	#agent: AgentInterface | undefined

	constructor(options: StudyConsumerSessionOptions) {
		this.#options = options
		this.#transport = new StudyGenerationTransport({
			profile: options.profile,
			settings: options.settings,
			provider: options.provider,
			predict: options.settings.reply,
			signal: AbortSignal.any([options.signal, this.#abort.signal]),
			exchanges: options.exchanges,
			replay: options.replay,
		})
	}

	/** Runs one turn: Ollama's raw greedy turn on the rendered conversation, then the agent's turn.
	 * @param goal - The declared turn.
	 * @param context - The turn's admission, evidence, and cancellation.
	 * @returns The agent's content and whether the run ended partial.
	 * @throws StudyError - Thrown with code `CONFIG` for malformed input or a changed configuration, and `FAULT` when the agent runs other than one generation; a harness fault is retained with the turn instead.
	 * @example await session.execute({ id: 'turn-2', input: { content: 'How fast?' } }, context)
	 */
	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		this.#abort.signal.throwIfAborted()
		const input = goal.input
		if (!isStudyConsumerInput(input)) throw new StudyError('CONFIG', 'Consumer input is malformed')
		const configuration = canonicalStringify({ system: input.system, stop: input.stop })
		if (this.#configuration !== undefined && this.#configuration !== configuration)
			throw new StudyError('CONFIG', 'Consumer conversation configuration changed')
		this.#configuration ??= configuration
		return this.#transport.execute(goal.id, context, () => this.#turn(goal.id, input, context))
	}

	/** Releases the trial's transport and backbone.
	 * @example await session.close()
	 */
	async close(): Promise<void> {
		this.#abort.abort(new StudyError('FAULT', 'Consumer session closed'))
		this.#agent?.abort()
		try {
			await this.#transport.close()
		} finally {
			await this.#backbone?.destroy()
		}
	}

	// Renders the conversation, asks Ollama for its raw greedy turn, then runs the agent's turn.
	async #turn(
		goal: string,
		input: StudyConsumerInput,
		context: StudyContext,
	): Promise<StudyProduct> {
		const signal = AbortSignal.any([this.#abort.signal, context.signal])
		const backbone = this.#backbone ?? (await this.#open(input, signal))
		const agent = this.#agent
		const template = this.#template
		if (agent === undefined || template === undefined)
			throw new StudyError('FAULT', 'Consumer conversation is not open')
		const rendered = template.render(
			[
				...(input.system === undefined
					? []
					: [{ id: 'system', role: 'system' as const, content: input.system }]),
				...agent.context.messages.messages(),
				{ id: 'prompt', role: 'user', content: input.content },
			],
			{ addGenerationPrompt: true },
		)
		const ollama = await this.#transport.generate(goal, rendered, context)
		const prompt = backbone.tokenizer.encode(rendered)
		const outcome = computeStudyAgreementTokens(
			prompt.length,
			ollama,
			buildStudyAgreementVocabulary(backbone.tokenizer, backbone.architecture.vocabulary),
		)
		const index = backbone.generations.length
		const run = agent.stream({ prompt: { content: input.content }, signal })
		const deltas: string[] = []
		for await (const chunk of run.events) if (chunk.category === 'token') deltas.push(chunk.content)
		const result = await run.result
		const generations = backbone.generations
		const generation = generations[index]
		if (generation === undefined || generations.length !== index + 1 || result.usage === undefined)
			throw new StudyError(
				'FAULT',
				`The agent ran ${generations.length - index} generations where one was due, with usage ${result.usage === undefined ? 'absent' : 'present'}`,
			)
		const harness =
			canonicalStringify(generation.prompt) === canonicalStringify(prompt)
				? outcome.success
					? undefined
					: outcome.error
				: 'The provider generated from another prompt than the rendered one'
		const reply: StudyConsumerReply = {
			prompt: generation.prompt,
			tokens: generation.tokens,
			reason: generation.reason,
			deltas,
			content: result.content,
			truncated: result.stop?.layer === 'model',
			usage: result.usage,
		}
		await context.evidence.append({
			event: 'turn',
			goal,
			value: valueToWire({
				ollama,
				tokens: harness === undefined && outcome.success ? outcome.value : [],
				reply,
				harness,
			}),
		})
		return { value: valueToWire({ content: result.content }), partial: result.partial }
	}

	// Opens the conversation: the strict serial backbone, its recorder, the template, the provider, and the agent.
	async #open(input: StudyConsumerInput, signal: AbortSignal): Promise<StudyConsumerBackbone> {
		const { subject, settings } = this.#options
		const loaded = await subject.createBackbone(
			new subject.MemorySource(readStudyGenerationBase(settings)),
			{ executor: subject.createSerialExecutor(), strict: true, limit: settings.limit, signal },
		)
		const backbone = new StudyConsumerBackbone({ backbone: loaded })
		this.#backbone = backbone
		if (loaded.digest !== settings.digest)
			throw new StudyError('CUSTODY', 'Learn loaded a base whose digest differs from Ollama’s')
		const { begin, end, template } = loaded.tokenizer
		this.#template = subject.createChatTemplate({
			source: template ?? '',
			...(begin === undefined ? {} : { bosToken: loaded.tokenizer.decode([begin]) }),
			...(end === undefined ? {} : { eosToken: loaded.tokenizer.decode([end]) }),
		})
		const provider = subject.createInferProvider({
			backbone,
			sampler: { temperature: 0 },
			limit: settings.reply,
			...(input.stop === undefined ? {} : { stop: input.stop }),
		})
		this.#agent =
			input.system === undefined
				? createAgent(provider)
				: createAgent(provider, { system: input.system })
		return backbone
	}
}
