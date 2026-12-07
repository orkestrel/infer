import type { OptionFieldsFor } from '@orkestrel/contract'
import type { Message } from '@orkestrel/agent'
import type { TemplateTreeInterface } from '@orkestrel/template'
import {
	isArray,
	isMap,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createTemplateTree, isTemplateError } from '@orkestrel/template'
import type {
	ChatTemplateInterface,
	ChatTemplateOptions,
	ChatTemplateRenderOptions,
} from '../types.js'
import { InferError } from '../errors.js'
import { buildChatMessages } from '../helpers.js'

/**
 * Renders a conversation into prompt text with the chat template a base file carries, through
 * `@orkestrel/template`.
 *
 * @remarks
 * The constructor reads its options once and compiles the source with `createTemplateTree`,
 * translating `TemplateError` `'FORMAT'` into `InferError` `'FORMAT'` (preserving `feature`,
 * `line`, and `column`). It refuses options that are not an object, a `source` that is not a
 * string, and a `bosToken` or `eosToken` that is not a string, with the `ARGUMENT` code. A render
 * reads `messages`, `add_generation_prompt`, `bos_token`, and `eos_token`, plus `tools` and
 * `documents` (defaulting to `none` when omitted), and optional `enable_thinking` and
 * `add_vision_id`. It translates `TemplateError` `'EVALUATION'` and `'RAISE'` into `InferError`
 * `'ARGUMENT'` (preserving `context.message` on `raise_exception` and `context.feature` on
 * runtime refusals).
 *
 * @example
 * ```ts
 * const template = new ChatTemplate({ source: '{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}' })
 * template.render([{ id: 'm1', role: 'user', content: 'Hi' }]) // 'user: Hi\n'
 * ```
 */
export class ChatTemplate implements ChatTemplateInterface {
	readonly #source: string
	readonly #tree: TemplateTreeInterface
	readonly #bos: string | undefined
	readonly #eos: string | undefined

	/**
	 * Creates one chat template by compiling its source.
	 *
	 * @param options - The template's Jinja source and the texts of the base file's
	 * beginning-of-sequence and end-of-sequence tokens
	 */
	constructor(options: ChatTemplateOptions) {
		const resolved = resolveOptions(
			options,
			{
				source: requiredOption(isString),
				bosToken: optionalOption(isString),
				eosToken: optionalOption(isString),
			} satisfies OptionFieldsFor<ChatTemplateOptions>,
			{
				door: 'ChatTemplate',
				refuse: (fault) => {
					if (fault.reason === 'record') {
						return new InferError('A chat template takes an options object holding its source.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason !== 'unknown') {
						return new InferError(
							'A chat template takes its source, bosToken, and eosToken as strings.',
							{ code: 'ARGUMENT' },
						)
					}
					const cause = optionFaultToError(fault, 'ChatTemplate')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		try {
			this.#tree = createTemplateTree({ source: resolved.source })
		} catch (error) {
			throw ChatTemplate.#translate(error)
		}
		this.#source = resolved.source
		this.#bos = resolved.bosToken
		this.#eos = resolved.eosToken
	}

	get source(): string {
		return this.#source
	}

	/**
	 * Renders a conversation into prompt text.
	 *
	 * @param messages - The conversation, in order
	 * @param options - Optional generation prompt, tools, documents, thinking, and vision settings
	 * @returns The prompt text
	 *
	 * @example
	 * ```ts
	 * template.render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true })
	 * ```
	 */
	render(messages: readonly Message[], options?: ChatTemplateRenderOptions): string {
		const given: unknown = options
		if (given !== undefined && !isObject(given)) {
			throw new InferError('A chat template render takes an options object.', { code: 'ARGUMENT' })
		}
		const prompt: unknown =
			given === undefined ? false : (Reflect.get(given, 'addGenerationPrompt') ?? false)
		const tools: unknown = given === undefined ? undefined : Reflect.get(given, 'tools')
		const documents: unknown = given === undefined ? undefined : Reflect.get(given, 'documents')
		const enableThinking: unknown =
			given === undefined ? undefined : Reflect.get(given, 'enableThinking')
		const addVisionId: unknown = given === undefined ? undefined : Reflect.get(given, 'addVisionId')
		if (
			typeof prompt !== 'boolean' ||
			(enableThinking !== undefined && typeof enableThinking !== 'boolean') ||
			(addVisionId !== undefined && typeof addVisionId !== 'boolean')
		) {
			throw new InferError(
				'A chat template render takes addGenerationPrompt, enableThinking, and addVisionId as booleans.',
				{ code: 'ARGUMENT' },
			)
		}
		if (
			documents !== undefined &&
			(!isArray(documents) || !documents.every((item) => isRecord(item) || isMap(item)))
		) {
			throw new InferError('A chat template render takes documents as an array of objects.', {
				code: 'ARGUMENT',
			})
		}
		const projectedTools = tools === undefined ? null : ChatTemplate.#projectTools(tools)
		try {
			return this.#tree.evaluate({
				messages: buildChatMessages(messages),
				add_generation_prompt: prompt,
				bos_token: this.#bos,
				eos_token: this.#eos,
				tools: projectedTools,
				documents: documents ?? null,
				...(enableThinking === undefined ? {} : { enable_thinking: enableThinking }),
				...(addVisionId === undefined ? {} : { add_vision_id: addVisionId }),
			})
		} catch (error) {
			throw ChatTemplate.#translate(error)
		}
	}

	// Projects `@orkestrel/agent` tool definitions into Hugging Face's `{ type: 'function', function }` schema.
	static #projectTools(tools: unknown): ReadonlyArray<Readonly<Record<string, unknown>>> {
		if (!isArray(tools)) {
			throw new InferError('A chat template render takes tools as an array of tool definitions.', {
				code: 'ARGUMENT',
			})
		}
		return tools.map((tool, index) => {
			if (!isObject(tool)) {
				throw new InferError(`The tool at index ${index} is not an object.`, {
					code: 'ARGUMENT',
					context: { index },
				})
			}
			const name: unknown = Reflect.get(tool, 'name')
			const description: unknown = Reflect.get(tool, 'description')
			const parameters: unknown = Reflect.get(tool, 'parameters')
			if (
				!isString(name) ||
				(description !== undefined && !isString(description)) ||
				(parameters !== undefined && !isRecord(parameters))
			) {
				throw new InferError(`The tool at index ${index} holds an invalid tool definition.`, {
					code: 'ARGUMENT',
					context: { index },
				})
			}
			return {
				type: 'function',
				function: {
					name,
					...(description === undefined ? {} : { description }),
					...(parameters === undefined ? {} : { parameters }),
				},
			}
		})
	}

	// Translates `@orkestrel/template` errors into `InferError` codes.
	static #translate(error: unknown): unknown {
		if (!isTemplateError(error)) return error
		return new InferError(error.message, {
			code: error.code === 'FORMAT' ? 'FORMAT' : 'ARGUMENT',
			...(error.context === undefined ? {} : { context: error.context }),
			cause: error,
		})
	}
}
