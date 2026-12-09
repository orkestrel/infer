import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
	ThinkingReplay,
	ThinkSplitterInterface,
} from '@orkestrel/agent'
import type {
	BackboneInterface,
	BatchSchedulerInterface,
	ChatFormatInterface,
	ChatFormatOptions,
	ChatParserInterface,
	ChatTemplateInterface,
	DrafterInterface,
	EncoderInterface,
	ImageEmbedding,
	InferProviderOptions,
	MaskInterface,
	SamplerOptions,
	SchemaDocument,
	ShiftOptions,
	ThinkOptions,
	TokenizerInterface,
} from '../types.js'
import {
	buildProviderResult,
	createThinkSplitter,
	ProviderAbortError,
	THINK_CLOSE,
} from '@orkestrel/agent'
import { decodeBase64 } from '@orkestrel/codec'
import { isImageError, readImageDimensions } from '@orkestrel/image'
import {
	attempt,
	canonicalStringify,
	defaultOption,
	isArray,
	isBoolean,
	isNumber,
	isObject,
	isRecord,
	isString,
	lazyOption,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { Timeout } from '@orkestrel/timeout'
import { compileSchemaGrammar } from '../compilers.js'
import { INFER_MODEL_PREFIX, INFER_PROVIDER_NAME, PROVIDER_MASK_CACHE } from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	buildImageSequence,
	checkGeneration,
	checkImageChatOptions,
	checkProviderOptions,
	checkProviderRequest,
	checkSamplerOptions,
	computeCompletionUsage,
	computeImageGrid,
	countSequenceRows,
	encodeImages,
	resolveProviderSampler,
	truncateSequence,
} from '../helpers.js'
import { ChatTemplate } from '../chats/ChatTemplate.js'
import { isThinkOptions } from '../validators.js'
import { SchemaMask } from '../masks/SchemaMask.js'
import { SpanMask } from '../masks/SpanMask.js'
import { Sampler } from '../samplers/Sampler.js'

/**
 * Generates assistant turns with a frozen backbone, rendering each conversation with its `format`
 * option, its `template` option, or the chat template its base file carries when the options hold
 * neither, and reading each image of a conversation with its `encoder` option.
 *
 * @remarks
 * Implements `ProviderInterface` in-process. Each call refuses what `checkProviderRequest` refuses,
 * renders the messages, encodes the conversation's images with `encodeImages` when the provider holds
 * an encoder, builds the prompt with `buildImageSequence`, so the prompt holds one
 * beginning-of-sequence token where the base file's `add_bos_token` holds and each image's rows in
 * place of its tag, and generates through the backbone with a fresh `Sampler` of the provider's
 * sampler options and its `limit`, on the cache slot its first message's `id` keys, so a
 * conversation's next turn on a backbone that keeps several slots forwards only what its slot does
 * not hold. `stream` assembles each token's bytes through `buildCompletion` with the provider's
 * `stop` strings. A `BackbonePool` as the `backbone` serves concurrent calls, one backbone each.
 *
 * With an `encoder` beside its `format`, the provider admits each message's `images`, as base64 PNG
 * or JPEG files, and encodes every image of the conversation on each call, in the encoder's own
 * memory, before the generation starts. Before the first encode, it refuses a prompt that lacks an
 * image's tag, as `buildImageSequence` does, and one whose rows, each image's included, do not fit
 * the backbone's `limit`, as `checkGeneration` does.
 *
 * With a `format`, the provider admits a request's `think`, its tools, and the tool calls its
 * history holds, and passes `think` and the tools to the format's `render` and `parse`. Each settled
 * piece of text goes to the format's parser, and `stream` yields each `thinking` and `content` delta
 * the parser returns; the result's `content`, `thinking`, and `tools` are what the parser read after
 * its `stop`. Without a `format`, the provider renders with its template and its generation prompt,
 * with the texts of the tokenizer's `begin` and `end` tokens as `bos_token` and `eos_token` (passing
 * `enableThinking` when `think` is set), and routes each settled piece of text through
 * `@orkestrel/agent`'s `createThinkSplitter()` so `<think>…</think>` spans separate cleanly into
 * `thinking` and `content` deltas and join into `result.thinking` and `result.content`. When `think`
 * is passed as a `ThinkOptions` record, reasoning defaults to enabled and an optional non-negative
 * safe integer `limit` bounds the free-phase tokens before `SpanMask` forces `</think>` beside a
 * schema when no per-call `think` override is passed. `generate`
 * returns the result alone. The result's `usage` counts the prompt's rows, one
 * per token and one per image token, and the generated tokens, an end-of-generation draw included,
 * as `computeCompletionUsage` counts them, and `truncated` is `true` when the text ended at the
 * provider's `limit` or at the backbone's `limit`, and absent otherwise.
 *
 * A cancel through the call's signal throws a `ProviderAbortError` in one of two shapes, and leaves
 * the backbone ready for its next call. A signal that has aborted before the call starts, or while
 * its images encode, gives a `partial` of `{ content: '' }`, with no usage, and runs no forward. A
 * signal that aborts during the generation gives a `partial` whose `content` and `thinking` hold
 * what the deltas carried and whose `usage` counts the prompt and the tokens the generation yielded
 * so far. A refusal, a render's refusal of the conversation, an image's refusal, a parser's refusal
 * of a tool call, and a backbone or encoder failure reject with their `InferError`. `model` is
 * `INFER_MODEL_PREFIX` followed by the base digest. Construction refuses options
 * `checkSamplerOptions`, `checkProviderOptions`, and `checkImageChatOptions` refuse with the
 * `ARGUMENT` code, a base that carries no chat template, when the options hold neither a template
 * nor a format, with
 * the `FORMAT` code, and the template it renders as the `ChatTemplate` constructor states: with the
 * `FORMAT` code for a source the subset does not admit, and with the `ARGUMENT` code for a
 * `template` option that is not a string.
 *
 * @example
 * ```ts
 * const provider = new InferProvider({ backbone, format: createQwen35Format(), sampler: { seed: 7 }, limit: 64 })
 * const result = await provider.generate([{ id: 'm1', role: 'user', content: 'Where is my refund?' }], signal)
 * ```
 */
export class InferProvider implements ProviderInterface {
	readonly #id: string
	readonly #name: string
	readonly #model: string
	readonly #backbone: BackboneInterface | BatchSchedulerInterface
	readonly #template: ChatTemplateInterface | undefined
	readonly #format: ChatFormatInterface | undefined
	readonly #encoder: EncoderInterface | undefined
	readonly #sampler: SamplerOptions
	readonly #limit: number | undefined
	readonly #stop: readonly string[]
	readonly #stopTables: readonly Int32Array[]
	readonly #think: boolean | undefined
	readonly #thinkLimit: number | undefined
	readonly #replay: ThinkingReplay
	readonly #shift: ShiftOptions | undefined
	readonly #drafter: DrafterInterface | undefined
	readonly #truncate: boolean
	readonly #timeout: number | undefined
	readonly #masks = new Map<string, SchemaMask>()

	/**
	 * Creates a provider over a backbone or batch scheduler, with the format option, the template
	 * option, or the base file's chat template, and the encoder option.
	 *
	 * @param options - The provider's identity, model override, backbone or scheduler, template or
	 * format, encoder, sampler options, token cap, stop strings, reasoning defaults, replay policy,
	 * shift or drafter settings, truncation switch, and per-call deadline
	 */
	constructor(options: InferProviderOptions) {
		const resolved = resolveOptions(
			options,
			{
				id: lazyOption(isString, () => crypto.randomUUID()),
				name: defaultOption(isString, INFER_PROVIDER_NAME),
				model: optionalOption(isString),
				backbone: requiredOption(
					(value): value is BackboneInterface | BatchSchedulerInterface =>
						isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
				),
				template: optionalOption(isString),
				format: optionalOption(
					(value): value is ChatFormatInterface =>
						isObject(value) && 'render' in value && 'parse' in value,
				),
				encoder: optionalOption(
					(value): value is EncoderInterface =>
						isObject(value) && 'encode' in value && 'projector' in value,
				),
				sampler: optionalOption((value): value is SamplerOptions => isRecord(value)),
				limit: optionalOption(isNumber),
				stop: optionalOption((value): value is readonly string[] => isArray(value)),
				think: optionalOption(
					(value): value is boolean | ThinkOptions => isBoolean(value) || isRecord(value),
				),
				replay: optionalOption((value): value is ThinkingReplay => isString(value)),
				shift: optionalOption((value): value is ShiftOptions => isRecord(value)),
				drafter: optionalOption(
					(value): value is DrafterInterface =>
						isObject(value) && 'propose' in value && 'count' in value,
				),
				truncate: defaultOption(isBoolean, false),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<InferProviderOptions>,
			{
				door: 'InferProvider',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkSamplerOptions(
							isRecord(options) && isRecord(options.sampler) ? options.sampler : {},
						)
						if (isRecord(options)) {
							checkProviderOptions(options)
							checkImageChatOptions(options)
						}
					}
					const cause = optionFaultToError(fault, 'InferProvider')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkSamplerOptions(candidate.sampler ?? {})
					checkProviderOptions(candidate)
					checkImageChatOptions(candidate)
				},
			},
		)
		const backbone = resolved.backbone
		this.#format = resolved.format
		this.#encoder = resolved.encoder
		this.#template = resolved.format === undefined ? InferProvider.#compile(resolved) : undefined
		this.#id = resolved.id
		this.#name = resolved.name
		this.#model = resolved.model ?? `${INFER_MODEL_PREFIX}${backbone.digest}`
		this.#backbone = backbone
		this.#sampler = resolveProviderSampler(resolved.sampler)
		this.#limit = resolved.limit
		this.#stop = [...(resolved.stop ?? [])]
		this.#stopTables = this.#stop.map((stop) => InferProvider.#buildStopTable(stop))
		this.#think =
			resolved.think === undefined ? undefined : isBoolean(resolved.think) ? resolved.think : true
		this.#thinkLimit = isThinkOptions(resolved.think) ? resolved.think.limit : undefined
		this.#replay = resolved.replay ?? 'none'
		this.#shift = resolved.shift === undefined ? undefined : pickDefined(resolved.shift)
		this.#drafter = resolved.drafter
		this.#truncate = resolved.truncate
		this.#timeout = resolved.timeout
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

	get replay(): ThinkingReplay {
		return this.#replay
	}

	/**
	 * Generates one assistant turn and resolves the assembled result.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call; it then rejects with a `ProviderAbortError` whose `partial` is
	 * `{ content: '' }` when the signal aborted before the call, and otherwise the text so far with its
	 * usage
	 * @param tools - The tools the turn may call; refused without a format when it advertises one
	 * @param options - Optional reasoning switch and JSON Schema for constrained decoding; wraps
	 * the compiled `SchemaMask` in a `SpanMask` gated on `</think>` when `think` is `true` outside
	 * an assistant content prefill, and refuses malformed, unsatisfiable, or unencodable inputs
	 * with `ARGUMENT`
	 * @returns The turn's content, its reasoning and tool calls when present, its usage, and whether
	 * it was truncated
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
	 * Streams one assistant turn as `content` and `thinking` deltas and returns the assembled result.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call; it then throws a `ProviderAbortError` whose `partial` is
	 * `{ content: '' }` when the signal aborted before the call, and otherwise the text so far with its
	 * usage
	 * @param tools - The tools the turn may call; refused without a format when it advertises one
	 * @param options - Optional reasoning switch and JSON Schema for constrained decoding; wraps
	 * the compiled `SchemaMask` in a `SpanMask` gated on `</think>` when `think` is `true` outside
	 * an assistant content prefill, and refuses malformed, unsatisfiable, or unencodable inputs
	 * with `ARGUMENT`
	 * @returns A generator of each settled delta, returning the turn's content, its reasoning and tool
	 * calls when present, its usage, and whether it was truncated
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
		const format = this.#format
		const requestedThink = options?.think ?? this.#think
		checkProviderRequest(messages, tools, format !== undefined, this.#encoder !== undefined)
		const { tokenizer } = this.#backbone
		const last = messages.at(-1)
		const prefill = last?.role === 'assistant' && last.content !== ''
		const schemaMask = this.#resolveMask(options?.schema, tokenizer)
		const think = requestedThink ?? (schemaMask === undefined ? undefined : false)
		const thinkLimit = options?.think === undefined ? this.#thinkLimit : undefined
		const mask = this.#resolveGenerationMask(schemaMask, think, thinkLimit, prefill, tokenizer)
		const settings: ChatFormatOptions = {
			...(think === undefined ? {} : { think }),
			...(tools === undefined || tools.length === 0 ? {} : { tools }),
		}
		const text =
			format === undefined
				? (this.#template?.render(messages, {
						addGenerationPrompt: true,
						...(think === undefined ? {} : { enableThinking: think }),
					}) ?? '')
				: format.render(messages, settings)
		const parser = format?.parse(messages, settings)
		const splitter = format === undefined && think === true ? createThinkSplitter() : undefined
		this.#admit(messages, text)
		const deadline =
			this.#timeout === undefined
				? undefined
				: new Timeout({ ms: Math.ceil(this.#timeout), signal })
		deadline?.start()
		const active = deadline === undefined ? signal : AbortSignal.any([signal, deadline.signal])
		try {
			const embeddings = await this.#encode(messages, active)
			// An encoder reads the signal between its blocks, so an abort in the last one resolves.
			if (embeddings.length > 0 && active.aborted) throw new ProviderAbortError({ content: '' })
			const built = buildImageSequence(tokenizer, text, embeddings)
			const prompt = this.#truncate ? truncateSequence(built, this.#backbone.limit - 1) : built
			const rows = countSequenceRows(prompt)
			const slot = messages[0]?.id
			const generation = this.#backbone.generate(
				prompt,
				{
					sampler: new Sampler(this.#sampler),
					...(mask === undefined ? {} : { mask }),
					...(this.#limit === undefined ? {} : { limit: this.#limit }),
					...(slot === undefined ? {} : { slot }),
					...(this.#shift === undefined ? {} : { shift: this.#shift }),
					...(this.#drafter === undefined ? {} : { drafter: this.#drafter }),
				},
				active,
			)
			const decoder = new TextDecoder()
			const settled: string[] = []
			const pending = { count: 0, tail: '' }
			try {
				for (;;) {
					const step = await generation.next()
					if (step.done !== true) pending.count += 1
					const reason = step.done === true ? step.value.reason : undefined
					const decoded =
						step.done !== true
							? decoder.decode(tokenizer.bytes(step.value), { stream: true })
							: decoder.decode()
					const combined = `${pending.tail}${decoded}`
					const match = InferProvider.#matchStop(combined, this.#stop, this.#stopTables)
					const settledReason = match !== undefined ? 'stop' : reason
					const settleCount =
						match !== undefined
							? match[0]
							: settledReason !== undefined
								? combined.length
								: combined.length - InferProvider.#holdback(combined, this.#stop, this.#stopTables)
					const piece = combined.slice(0, settleCount)
					pending.tail = settledReason !== undefined ? '' : combined.slice(settleCount)
					if (piece.length > 0) settled.push(piece)
					const found = InferProvider.#read(parser, splitter, piece, settledReason !== undefined)
					yield* found
					if (settledReason !== undefined) {
						return InferProvider.#assemble(
							parser,
							splitter,
							settled.join(''),
							computeCompletionUsage(rows, pending.count, reason),
							settledReason === 'limit' || settledReason === 'context' ? true : undefined,
						)
					}
				}
			} catch (error) {
				if (!active.aborted) throw error
				throw new ProviderAbortError(
					InferProvider.#assemble(
						parser,
						splitter,
						settled.join(''),
						computeCompletionUsage(rows, pending.count),
						undefined,
					),
					isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
				)
			}
		} finally {
			deadline?.clear()
		}
	}

	// Refuses, before any image encodes, what the prompt of the images' grids refuses. It leaves an
	// image `encodeImages` refuses to that call, which refuses it before its first encode.
	#admit(messages: readonly Message[], text: string): void {
		const encoder = this.#encoder
		if (encoder === undefined) return
		const images = messages.flatMap((message) => message.images ?? [])
		const files = images.flatMap((image) => {
			const bytes = decodeBase64(image)
			return bytes === undefined ? [] : [bytes]
		})
		if (images.length === 0 || files.length < images.length) return
		const grids = files.map((file) => {
			try {
				const { format, width, height } = readImageDimensions(file)
				if (format !== 'png' && format !== 'jpeg') {
					throw new InferError(
						`An infer provider accepts only PNG and JPEG images; received ${format}.`,
						{ code: 'FORMAT', context: { format } },
					)
				}
				return computeImageGrid(width, height, encoder.projector)
			} catch (error) {
				if (isImageError(error)) {
					throw new InferError(error.message, {
						code: error.code === 'ARGUMENT' ? 'ARGUMENT' : 'FORMAT',
						...(error.context === undefined ? {} : { context: error.context }),
						cause: error,
					})
				}
				throw error
			}
		})
		if (grids.some(({ columns, rows }) => columns * rows > encoder.limit)) return
		const { architecture, digest, limit, tokenizer } = this.#backbone
		// The sequence's tags and rows depend on each image's grid alone, not on its embedding rows.
		const built = buildImageSequence(
			tokenizer,
			text,
			grids.map((grid) => ({ grid, values: new Float32Array(0), digest })),
		)
		const sequence = this.#truncate ? truncateSequence(built, limit - 1) : built
		checkGeneration(sequence, {}, architecture, limit)
	}

	// Encodes the conversation's images, turning an abort during the encodes into the provider's abort.
	async #encode(
		messages: readonly Message[],
		signal: AbortSignal,
	): Promise<readonly ImageEmbedding[]> {
		const encoder = this.#encoder
		if (encoder === undefined) return []
		try {
			return await encodeImages(messages, encoder, signal)
		} catch (error) {
			if (!signal.aborted) throw error
			throw new ProviderAbortError(
				{ content: '' },
				isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
			)
		}
	}

	// Resolves or caches a compiled SchemaMask instance keyed by canonical schema representation.
	#resolveMask(
		schema: SchemaDocument | undefined,
		tokenizer: TokenizerInterface,
	): SchemaMask | undefined {
		if (schema === undefined) return undefined
		const schemaKey = attempt(() => canonicalStringify(schema))
		if (!schemaKey.success || schemaKey.value === undefined) {
			return new SchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary: this.#backbone.architecture.vocabulary,
			})
		}
		const cached = this.#masks.get(schemaKey.value)
		if (cached !== undefined) {
			this.#masks.delete(schemaKey.value)
			this.#masks.set(schemaKey.value, cached)
			return cached
		}
		const built = new SchemaMask({
			grammar: compileSchemaGrammar(schema),
			tokenizer,
			vocabulary: this.#backbone.architecture.vocabulary,
		})
		if (this.#masks.size >= PROVIDER_MASK_CACHE) {
			const oldest = this.#masks.keys().next().value
			if (oldest !== undefined) this.#masks.delete(oldest)
		}
		this.#masks.set(schemaKey.value, built)
		return built
	}

	// Wraps a compiled schema mask in a SpanMask gated on THINK_CLOSE when reasoning precedes JSON.
	#resolveGenerationMask(
		schemaMask: SchemaMask | undefined,
		think: boolean | undefined,
		thinkLimit: number | undefined,
		prefill: boolean,
		tokenizer: TokenizerInterface,
	): MaskInterface | undefined {
		if (schemaMask === undefined || think !== true || prefill) return schemaMask
		const encoded = attempt(() => {
			const prefix = tokenizer.encode('').length
			return tokenizer.encode(THINK_CLOSE).slice(prefix)
		})
		const open = encoded.success ? encoded.value : []
		const decoded = open.length > 0 ? attempt(() => tokenizer.decode(open)) : undefined
		if (
			!encoded.success ||
			open.length === 0 ||
			!decoded?.success ||
			decoded.value !== THINK_CLOSE
		) {
			throw new InferError(
				`The tokenizer cannot encode ${JSON.stringify(THINK_CLOSE)} for reasoning beside a schema.`,
				{ code: 'ARGUMENT', context: { think: true, schema: true } },
			)
		}
		return new SpanMask({ inner: schemaMask, open, ...pickDefined({ limit: thinkLimit }) })
	}

	// Compiles the template option, or the base file's template when the options hold none.
	static #compile(options: InferProviderOptions): ChatTemplateInterface {
		const backbone = options.backbone
		const { begin, end } = backbone.tokenizer
		const given = options.template
		// Only an absent option falls back, so a `null` reaches the template's refusal.
		const source = given === undefined ? backbone.tokenizer.template : given
		if (source === undefined) {
			throw new InferError(
				`The base ${backbone.digest} carries no chat template and the options hold no template or format; an infer provider renders each conversation with the format option, the template option, or the template its base file carries.`,
				{ code: 'FORMAT', context: { digest: backbone.digest } },
			)
		}
		return new ChatTemplate({
			source,
			...pickDefined({
				bosToken: begin === undefined ? undefined : backbone.tokenizer.decode([begin]),
				eosToken: end === undefined ? undefined : backbone.tokenizer.decode([end]),
			}),
		})
	}

	// Precomputes the KMP prefix function over one stop string at provider construction.
	static #buildStopTable(stop: string): Int32Array {
		const table = new Int32Array(stop.length)
		const state = { matched: 0 }
		for (let i = 1; i < stop.length; i += 1) {
			const code = stop.charCodeAt(i)
			while (state.matched > 0 && stop.charCodeAt(state.matched) !== code) {
				state.matched = table[state.matched - 1] ?? 0
			}
			if (stop.charCodeAt(state.matched) === code) state.matched += 1
			table[i] = state.matched
		}
		return table
	}

	// Returns the `[start, length]` pair of the earliest-completing stop string in `text`.
	static #matchStop(
		text: string,
		stops: readonly string[],
		tables: readonly Int32Array[],
	): readonly [number, number] | undefined {
		const textLength = text.length
		const best = { start: -1, length: 0, end: Number.POSITIVE_INFINITY }
		for (let index = 0; index < stops.length; index += 1) {
			const stop = stops[index] ?? ''
			const table = tables[index]
			if (stop.length === 0 || table === undefined || textLength < stop.length) continue
			const state = { matched: 0, start: -1 }
			for (let i = 0; i < textLength; i += 1) {
				const code = text.charCodeAt(i)
				while (state.matched > 0 && stop.charCodeAt(state.matched) !== code) {
					state.matched = table[state.matched - 1] ?? 0
				}
				if (stop.charCodeAt(state.matched) === code) state.matched += 1
				if (state.matched === stop.length) {
					state.start = i + 1 - stop.length
					break
				}
			}
			if (state.start < 0) continue
			const end = state.start + stop.length
			if (end < best.end || (end === best.end && state.start < best.start)) {
				best.start = state.start
				best.length = stop.length
				best.end = end
			}
		}
		return best.start >= 0 ? [best.start, best.length] : undefined
	}

	// Computes the longest suffix of `text` matching a proper prefix of any configured stop using cached tables.
	static #holdback(text: string, stops: readonly string[], tables: readonly Int32Array[]): number {
		const textLength = text.length
		if (textLength === 0) return 0
		const state = { best: 0, overlap: 0 }
		for (let index = 0; index < stops.length; index += 1) {
			const stop = stops[index] ?? ''
			const table = tables[index]
			const prefixLength = Math.min(stop.length - 1, textLength)
			if (prefixLength <= state.best || table === undefined) continue
			state.overlap = 0
			const start = textLength - prefixLength
			for (let i = 0; i < prefixLength; i += 1) {
				const code = text.charCodeAt(start + i)
				while (state.overlap > 0 && stop.charCodeAt(state.overlap) !== code) {
					state.overlap = table[state.overlap - 1] ?? 0
				}
				if (stop.charCodeAt(state.overlap) === code) state.overlap += 1
			}
			if (state.overlap > state.best) state.best = state.overlap
		}
		return state.best
	}

	// Passes one settled piece through the format parser or think splitter, ending it on the last piece.
	static #read(
		parser: ChatParserInterface | undefined,
		splitter: ThinkSplitterInterface | undefined,
		piece: string,
		last: boolean,
	): readonly ProviderDelta[] {
		if (parser !== undefined) {
			const read = piece.length > 0 ? parser.read(piece) : []
			return last ? [...read, ...parser.stop()] : read
		}
		if (splitter === undefined) {
			return piece.length > 0 ? [{ channel: 'content', text: piece }] : []
		}
		const thinkingBefore = splitter.thinking.length
		const clean = piece.length > 0 ? splitter.split(piece) : ''
		const tail = last ? splitter.flush() : ''
		const thinkingDelta = splitter.thinking.slice(thinkingBefore)
		const contentDelta = `${clean}${tail}`
		const out: ProviderDelta[] = []
		if (thinkingDelta.length > 0) out.push({ channel: 'thinking', text: thinkingDelta })
		if (contentDelta.length > 0) out.push({ channel: 'content', text: contentDelta })
		return out
	}

	// Assembles the result from the format parser, think splitter, or raw settled text.
	static #assemble(
		parser: ChatParserInterface | undefined,
		splitter: ThinkSplitterInterface | undefined,
		text: string,
		usage: NonNullable<ProviderResult['usage']>,
		truncated: boolean | undefined,
	): ProviderResult {
		if (parser !== undefined) {
			const { content, thinking, calls } = parser.result
			return buildProviderResult(content, thinking, calls, usage, truncated)
		}
		return buildProviderResult(
			splitter === undefined ? text : splitter.content,
			splitter?.thinking ?? '',
			[],
			usage,
			truncated,
		)
	}
}
