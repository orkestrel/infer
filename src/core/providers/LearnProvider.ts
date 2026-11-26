import type {
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type {
	BackboneInterface,
	ChatTemplateInterface,
	LearnProviderOptions,
	SamplerOptions,
} from '../types.js'
import { buildProviderResult, ProviderAbortError } from '@orkestrel/agent'
import { LEARN_MODEL_PREFIX, LEARN_PROVIDER_NAME } from '../constants.js'
import { isLearnError, LearnError } from '../errors.js'
import {
	buildCompletion,
	checkProviderOptions,
	checkProviderRequest,
	checkSamplerOptions,
	computeCompletionUsage,
	encodeProviderPrompt,
	joinBytes,
	resolveProviderSampler,
} from '../helpers.js'
import { ChatTemplate } from '../chats/ChatTemplate.js'
import { Sampler } from '../samplers/Sampler.js'

/**
 * Generates assistant turns with a frozen backbone, rendering each conversation with its `template`
 * option, or with the chat template its base file carries when the options hold none.
 *
 * @remarks
 * Implements `ProviderInterface` in-process. Each call refuses what `checkProviderRequest` refuses,
 * renders the messages with the provider's template and its generation prompt, encodes the text with
 * `encodeProviderPrompt`, so the prompt holds one beginning-of-sequence token where the base file's
 * `add_bos_token` holds, and generates through the backbone with a fresh `Sampler` of the provider's
 * sampler options and its `limit`. `stream` assembles each token's bytes through `buildCompletion`
 * with the provider's `stop` strings and yields each settled piece of text as a `content` delta, so
 * the deltas join to the result's `content`; `generate` returns that result alone. The result's
 * `usage` counts the prompt's tokens and the generated ones, an end-of-generation draw included, as
 * `computeCompletionUsage` counts them, and `truncated` is `true` when the text ended at the
 * provider's `limit` or at the backbone's `limit`, and absent otherwise.
 *
 * A cancel through the call's signal throws a `ProviderAbortError` in one of two shapes, and leaves
 * the backbone ready for its next call. A signal that has aborted before the call starts gives a
 * `partial` of `{ content: '' }`, with no usage, and runs no forward. A signal that aborts during the
 * call gives a `partial` whose `content` holds the text the deltas carried and whose `usage` counts
 * the prompt and the tokens the generation yielded so far. A refusal, a template's refusal of the
 * conversation, and a backbone failure reject with their `LearnError`. `model` is
 * `LEARN_MODEL_PREFIX` followed by the base digest. Construction refuses options
 * `checkSamplerOptions` and `checkProviderOptions` refuse with the `ARGUMENT` code, a base that
 * carries no chat template, when the options hold none, with the `FORMAT` code, and the template it
 * renders as the `ChatTemplate` constructor states: with the `FORMAT` code for a source the subset
 * does not admit, and with the `ARGUMENT` code for a `template` option that is not a string.
 *
 * @example
 * ```ts
 * const provider = new LearnProvider({ backbone, sampler: { seed: 7 }, limit: 64 })
 * const result = await provider.generate([{ id: 'm1', role: 'user', content: 'Where is my refund?' }], signal)
 * ```
 */
export class LearnProvider implements ProviderInterface {
	readonly #id: string
	readonly #name: string
	readonly #model: string
	readonly #backbone: BackboneInterface
	readonly #template: ChatTemplateInterface
	readonly #sampler: SamplerOptions
	readonly #limit: number | undefined
	readonly #stop: readonly string[]

	/**
	 * Creates a provider over a backbone, with the template option or the base file's chat template.
	 *
	 * @param options - The provider's id, name, backbone, template, sampler options, token cap, and
	 * stop strings
	 */
	constructor(options: LearnProviderOptions) {
		checkSamplerOptions(options.sampler ?? {})
		checkProviderOptions(options)
		const backbone = options.backbone
		const { begin, end } = backbone.tokenizer
		const given = options.template
		// Only an absent option falls back, so a `null` reaches the template's refusal.
		const source = given === undefined ? backbone.tokenizer.template : given
		if (source === undefined) {
			throw new LearnError(
				`The base ${backbone.digest} carries no chat template and the options hold no template; a learn provider renders each conversation with the template option, or with the template its base file carries.`,
				{ code: 'FORMAT', context: { digest: backbone.digest } },
			)
		}
		this.#template = new ChatTemplate({
			source,
			...(begin === undefined ? {} : { bosToken: backbone.tokenizer.decode([begin]) }),
			...(end === undefined ? {} : { eosToken: backbone.tokenizer.decode([end]) }),
		})
		this.#id = options.id ?? crypto.randomUUID()
		this.#name = options.name ?? LEARN_PROVIDER_NAME
		this.#model = `${LEARN_MODEL_PREFIX}${backbone.digest}`
		this.#backbone = backbone
		this.#sampler = resolveProviderSampler(options.sampler)
		this.#limit = options.limit
		this.#stop = [...(options.stop ?? [])]
	}

	get id(): string {
		return this.#id
	}

	get name(): string {
		return this.#name
	}

	get model(): string {
		return this.#model
	}

	/**
	 * Generates one assistant turn and resolves the assembled result.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call; it then rejects with a `ProviderAbortError` whose `partial` is
	 * `{ content: '' }` when the signal aborted before the call, and otherwise the text so far with its
	 * usage
	 * @param tools - Refused when it advertises a tool
	 * @param options - Refused when it sets `schema` or a `think` of `true`
	 * @returns The turn's content, its usage, and whether it was truncated
	 *
	 * @example
	 * ```ts
	 * const result = await provider.generate([{ id: 'm1', role: 'user', content: 'Hi' }], signal)
	 * result.usage?.completion // the generated tokens, an end-of-generation draw included
	 * ```
	 */
	async generate(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderRequest['tools'],
		options?: ProviderStreamOptions,
	): Promise<ProviderResult> {
		const stream = this.stream(messages, signal, tools, options)
		for (;;) {
			const step = await stream.next()
			if (step.done === true) return step.value
		}
	}

	/**
	 * Streams one assistant turn as `content` deltas and returns the assembled result.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call; it then throws a `ProviderAbortError` whose `partial` is
	 * `{ content: '' }` when the signal aborted before the call, and otherwise the text so far with its
	 * usage
	 * @param tools - Refused when it advertises a tool
	 * @param options - Refused when it sets `schema` or a `think` of `true`
	 * @returns A generator of each settled piece of text, returning the turn's content, its usage, and
	 * whether it was truncated
	 *
	 * @example
	 * ```ts
	 * const stream = provider.stream([{ id: 'm1', role: 'user', content: 'Hi' }], signal)
	 * const step = await stream.next() // { done: false, value: { channel: 'content', text } } until the result
	 * ```
	 */
	async *stream(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderRequest['tools'],
		options?: ProviderStreamOptions,
	): AsyncGenerator<ProviderDelta, ProviderResult> {
		if (signal.aborted) throw new ProviderAbortError({ content: '' })
		checkProviderRequest(messages, tools, options)
		const { tokenizer } = this.#backbone
		const prompt = encodeProviderPrompt(
			tokenizer,
			this.#template.render(messages, { addGenerationPrompt: true }),
		)
		const generation = this.#backbone.generate(
			prompt,
			{
				sampler: new Sampler(this.#sampler),
				...(this.#limit === undefined ? {} : { limit: this.#limit }),
			},
			signal,
		)
		const parts: Uint8Array[] = []
		const deltas: string[] = []
		try {
			for (;;) {
				const step = await generation.next()
				if (step.done !== true) parts.push(tokenizer.bytes(step.value))
				const reason = step.done === true ? step.value.reason : undefined
				const result = buildCompletion(joinBytes(parts), this.#stop, reason)
				const delta = result.text.slice(deltas.join('').length)
				deltas.push(delta)
				if (delta.length > 0) yield { channel: 'content', text: delta }
				if (result.reason !== undefined) {
					return buildProviderResult(
						result.text,
						'',
						[],
						computeCompletionUsage(prompt.length, parts.length, reason),
						result.reason === 'limit' || result.reason === 'context' ? true : undefined,
					)
				}
			}
		} catch (error) {
			if (!signal.aborted) throw error
			throw new ProviderAbortError(
				buildProviderResult(
					deltas.join(''),
					'',
					[],
					computeCompletionUsage(prompt.length, parts.length),
					undefined,
				),
				isLearnError(error) && error.code === 'ABORT' ? undefined : { cause: error },
			)
		}
	}
}
