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
	ChatFormatResult,
	ChatParserInterface,
	ChatTemplateInterface,
	DrafterInterface,
	EncoderInterface,
	ImageDecodeHandler,
	ImageEmbedding,
	InferProviderOptions,
	MaskInterface,
	SamplerOptions,
	SchemaDocument,
	SchemaMaskState,
	SequenceEntry,
	ShiftOptions,
	SpanMaskState,
	TextRange,
	ThinkOptions,
	TokenPiece,
	TokenizerInterface,
} from '../types.js'
import {
	buildProviderResult,
	createThinkSplitter,
	ProviderAbortError,
	THINK_CLOSE,
	THINK_OPEN,
} from '@orkestrel/agent'
import { decodeBase64 } from '@orkestrel/codec'
import { isImageError, readImageDimensions } from '@orkestrel/image'
import {
	attempt,
	defaultOption,
	isArray,
	isBoolean,
	isFunction,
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
import {
	INFER_MODEL_PREFIX,
	INFER_PROVIDER_NAME,
	PROVIDER_MASK_CACHE,
	QWEN35_TOOL_CLOSE,
	QWEN35_TOOL_OPEN,
} from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	buildImageSequence,
	buildSchemaKey,
	checkGeneration,
	checkImageChatOptions,
	checkProviderOptions,
	checkProviderRequest,
	checkSamplerOptions,
	checkTemplateSpecials,
	collectSpecialTexts,
	computeCompletionUsage,
	computeImageGrid,
	countSequenceRows,
	encodeImageFiles,
	encodeImages,
	findSpecialToken,
	resolveProviderSampler,
	sliceTokenPieces,
	truncateSequence,
} from '../helpers.js'
import { ChatTemplate } from '../chats/ChatTemplate.js'
import { ThinkParser } from '../chats/ThinkParser.js'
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
 * or JPEG files, or also WebP and GIF files when its `decoder` option turns each file into a
 * raster, and encodes every image of the conversation on each call, in the encoder's own
 * memory, before the generation starts. Before the first encode, it refuses a prompt that lacks an
 * image's tag, as `buildImageSequence` does, and one whose rows, each image's included, do not fit
 * the backbone's `limit`, as `checkGeneration` does.
 *
 * With a `format`, the provider admits a request's `think`, its tools, and the tool calls its
 * history holds, and renders through `format.frame` when `trust` is `false` (falling back to
 * `checkTemplateSpecials` before `format.render` for a custom format without `frame`) or
 * `format.render` when `trust` is `true`, passing `think` and the tools to `parse`. When `trust` is
 * `false` and the tokenizer exposes the required special token ids, decoded pieces carry token
 * provenance into the parser so only genuine special tokens drive channel switches (gated to match
 * `SpanMask` phases when constrained decoding is active); otherwise settled text feeds the parser
 * directly. Without a `format`, the provider renders with its template and its generation prompt,
 * with the texts of the tokenizer's `begin` and `end` tokens as `bos_token` and `eos_token` (passing
 * `enableThinking` when `think` is set and `trust` as configured), and routes `<think>…</think>`
 * replies through `ThinkParser` when `trust` is `false` and the tokenizer exposes `</think>` as a
 * special token, or `@orkestrel/agent`'s `createThinkSplitter()` otherwise, so reasoning and content
 * separate cleanly into deltas and join into `result.thinking` and `result.content`. When `think`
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
	static readonly #textDecoder = new TextDecoder()
	readonly #id: string
	readonly #name: string
	readonly #model: string
	readonly #backbone: BackboneInterface | BatchSchedulerInterface
	readonly #template: ChatTemplateInterface | undefined
	readonly #format: ChatFormatInterface | undefined
	readonly #encoder: EncoderInterface | undefined
	readonly #decoder: ImageDecodeHandler | undefined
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
	readonly #trust: boolean
	readonly #masks = new Map<string, SchemaMask>()
	readonly #spanMasks = new Map<string, SpanMask<SchemaMaskState>>()
	#cachedTokenizer: TokenizerInterface | undefined
	#specials: ReadonlySet<number> | undefined
	#specialThink: boolean | undefined
	#specialTool: boolean | undefined
	#thinkCloseResolved = false
	#thinkCloseOpen: readonly number[] | undefined
	#denied: readonly string[] | undefined

	/**
	 * Creates a provider over a backbone or batch scheduler, with the format option, the template
	 * option, or the base file's chat template, and the encoder option.
	 *
	 * @param options - The provider's identity, model override, backbone or scheduler, template or
	 * format, encoder, image decoder, sampler options, token cap, stop strings, reasoning
	 * defaults, replay policy, shift or drafter settings, truncation switch, per-call deadline, and
	 * trust switch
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
				decoder: optionalOption((value): value is ImageDecodeHandler => isFunction(value)),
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
				trust: defaultOption(isBoolean, false),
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
		this.#decoder = resolved.decoder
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
		this.#trust = resolved.trust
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
		const [schemaMask, schemaKey] = this.#resolveMask(options?.schema, tokenizer)
		const think = requestedThink ?? (schemaMask === undefined ? undefined : false)
		const thinkLimit = options?.think === undefined ? this.#thinkLimit : undefined
		const [mask, spanMask] = this.#resolveGenerationMask(
			schemaMask,
			schemaKey,
			think,
			thinkLimit,
			prefill,
			tokenizer,
		)
		const settings: ChatFormatOptions = {
			...(think === undefined ? {} : { think }),
			...(tools === undefined || tools.length === 0 ? {} : { tools }),
		}
		const framed = this.#renderPrompt(messages, format, settings, think, tools, tokenizer, true)
		const specials = this.#resolveSpecials(tokenizer)
		const specialThink = this.#resolveSpecialThink(tokenizer)
		const specialTool = this.#resolveSpecialTool(tokenizer)
		const idDrivenFormat =
			format !== undefined &&
			!this.#trust &&
			specialThink &&
			(spanMask !== undefined || (tools?.length ?? 0) === 0 || specialTool)
		const idDrivenTemplate = format === undefined && think === true && !this.#trust && specialThink
		const parser: ChatParserInterface | undefined =
			format !== undefined
				? format.parse(messages, settings)
				: idDrivenTemplate
					? new ThinkParser({
							open: spanMask !== undefined || framed.text.trimEnd().endsWith(THINK_OPEN),
						})
					: undefined
		const splitter: ThinkSplitterInterface | undefined =
			format === undefined && think === true && !idDrivenTemplate
				? createThinkSplitter()
				: undefined
		const idDriven = idDrivenFormat || idDrivenTemplate
		const singleSpanOpen = spanMask !== undefined && spanMask.open.length === 1
		const decodedImages = this.#admit(messages, framed.text, framed.literal)
		const deadline =
			this.#timeout === undefined
				? undefined
				: new Timeout({ ms: Math.ceil(this.#timeout), signal })
		deadline?.start()
		const active = deadline === undefined ? signal : AbortSignal.any([signal, deadline.signal])
		try {
			const embeddings = await this.#encode(messages, active, decodedImages)
			// An encoder reads the signal between its blocks, so an abort in the last one resolves.
			if (embeddings.length > 0 && active.aborted) throw new ProviderAbortError({ content: '' })
			const built = buildImageSequence(tokenizer, framed.text, embeddings, framed.literal)
			const prompt = this.#truncate ? truncateSequence(built, this.#backbone.limit - 1) : built
			const rows = countSequenceRows(prompt)
			const slot = messages[0]?.id
			const prior =
				messages.length < 2
					? undefined
					: this.#renderPrior(messages.slice(0, -1), format, settings, think, tools, tokenizer)
			// The earlier turns' tokens bound a prefix snapshot only where the prompt starts with them
			// exactly, as token ids, and runs past them.
			const prefix =
				prior !== undefined &&
				prior.length > 0 &&
				prior.length < prompt.length &&
				prior.every((entry, index) => typeof entry === 'number' && entry === prompt[index])
					? prior.length
					: undefined
			const generation = this.#backbone.generate(
				prompt,
				{
					sampler: new Sampler(this.#sampler),
					...(mask === undefined ? {} : { mask }),
					...(this.#limit === undefined ? {} : { limit: this.#limit }),
					...(slot === undefined ? {} : { slot }),
					...(this.#shift === undefined ? {} : { shift: this.#shift }),
					...(this.#drafter === undefined ? {} : { drafter: this.#drafter }),
					...(prefix === undefined ? {} : { prefix }),
				},
				active,
			)
			const decoder = new TextDecoder()
			const steps: Array<{
				readonly settled: string
				readonly count: number
				readonly tail: readonly TokenPiece[]
				readonly span: SpanMaskState<SchemaMaskState> | undefined
			}> = []
			try {
				for (;;) {
					const previous = steps.at(-1)
					const prevTail = previous?.tail ?? []
					const prevCount = previous?.count ?? 0
					const prevSpan = previous === undefined ? spanMask?.clear() : previous.span
					const step = await generation.next()
					const count = step.done === true ? prevCount : prevCount + 1
					const reason = step.done === true ? step.value.reason : undefined
					const nextSpan =
						step.done !== true && spanMask !== undefined && prevSpan !== undefined
							? spanMask.advance(prevSpan, step.value)
							: prevSpan
					const spanTransition = prevSpan?.phase === 'free' && nextSpan?.phase === 'inner'
					const isSpecial =
						step.done !== true && (specials.has(step.value) || (singleSpanOpen && spanTransition))
					const spanGate: 'none' | 'free' | 'transition' | 'inner' =
						step.done === true || spanMask === undefined
							? 'none'
							: spanTransition
								? 'transition'
								: nextSpan?.phase === 'inner'
									? 'inner'
									: 'free'
					const incoming = InferProvider.#decodeStep(
						decoder,
						tokenizer,
						step.done === true ? undefined : step.value,
						isSpecial,
						spanGate,
					)
					const queued = [...prevTail, ...incoming]
					const combined = queued.map((entry) => entry.text).join('')
					const match = InferProvider.#matchStop(combined, this.#stop, this.#stopTables)
					const settledReason = match !== undefined ? 'stop' : reason
					const settleCount =
						match !== undefined
							? match[0]
							: settledReason !== undefined
								? combined.length
								: combined.length - InferProvider.#holdback(combined, this.#stop, this.#stopTables)
					const [settledPieces, restTail] = sliceTokenPieces(
						queued,
						settleCount,
						settledReason === undefined,
					)
					const settledText = settledPieces.map((entry) => entry.text).join('')
					steps.push({
						settled: settledText,
						count,
						tail: settledReason !== undefined ? [] : restTail,
						span: nextSpan,
					})
					const found = InferProvider.#read(
						parser,
						splitter,
						settledPieces,
						idDriven,
						settledReason !== undefined,
					)
					yield* found
					if (settledReason !== undefined) {
						return InferProvider.#assemble(
							parser,
							splitter,
							steps.map((entry) => entry.settled).join(''),
							computeCompletionUsage(rows, count, reason),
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
						steps.map((entry) => entry.settled).join(''),
						computeCompletionUsage(rows, steps.at(-1)?.count ?? 0),
						undefined,
					),
					isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
				)
			} finally {
				await generation.return({ reason: 'end' }).catch(() => undefined)
			}
		} finally {
			deadline?.clear()
		}
	}

	// Renders the conversation with the format or template, honoring `trust` policy; `opening` adds the
	// template's generation prompt.
	#renderPrompt(
		messages: readonly Message[],
		format: ChatFormatInterface | undefined,
		settings: ChatFormatOptions,
		think: boolean | undefined,
		tools: ProviderRequest['tools'],
		tokenizer: TokenizerInterface,
		opening: boolean,
	): ChatFormatResult {
		if (format === undefined) {
			return {
				text:
					this.#template?.render(messages, {
						addGenerationPrompt: opening,
						...(think === undefined ? {} : { enableThinking: think }),
						trust: this.#trust,
					}) ?? '',
				literal: [],
			}
		}
		if (this.#trust) {
			return { text: format.render(messages, settings), literal: [] }
		}
		if (format.frame !== undefined) {
			return format.frame(messages, settings)
		}
		// Custom ChatFormatInterface without `frame` fails closed under `trust: false`.
		const denied = this.#resolveDeniedSpecials(tokenizer)
		checkTemplateSpecials(messages, denied, tools === undefined ? {} : { tools })
		return { text: format.render(messages, settings), literal: [] }
	}

	// Renders and encodes the conversation before its last message, without the template's generation
	// prompt and without image rows. A render that refuses the shorter conversation keeps no prefix
	// snapshot rather than failing a turn whose whole conversation renders.
	#renderPrior(
		messages: readonly Message[],
		format: ChatFormatInterface | undefined,
		settings: ChatFormatOptions,
		think: boolean | undefined,
		tools: ProviderRequest['tools'],
		tokenizer: TokenizerInterface,
	): readonly SequenceEntry[] | undefined {
		try {
			const framed = this.#renderPrompt(messages, format, settings, think, tools, tokenizer, false)
			return buildImageSequence(tokenizer, framed.text, [], framed.literal)
		} catch {
			return undefined
		}
	}

	// Refuses, before any image encodes, what the prompt of the images' grids refuses, and returns
	// the decoded byte buffers for #encode to reuse. It leaves an image `encodeImages` refuses to
	// that call, which refuses it before its first encode.
	#admit(
		messages: readonly Message[],
		text: string,
		literal: readonly TextRange[],
	): readonly Uint8Array[] | undefined {
		const encoder = this.#encoder
		if (encoder === undefined) return undefined
		const images = messages.flatMap((message) => message.images ?? [])
		const files = images.flatMap((image) => {
			const bytes = decodeBase64(image)
			return bytes === undefined ? [] : [bytes]
		})
		if (images.length === 0) return []
		if (files.length < images.length) return undefined
		const grids = files.map((file) => {
			try {
				const { format, width, height } = readImageDimensions(file)
				if (this.#decoder === undefined && format !== 'png' && format !== 'jpeg') {
					throw new InferError(
						`An infer provider without a decoder accepts only PNG and JPEG images; received ${format}.`,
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
		if (grids.some(({ columns, rows }) => columns * rows > encoder.limit)) return files
		const { architecture, digest, limit, tokenizer } = this.#backbone
		// The sequence's tags and rows depend on each image's grid alone, not on its embedding rows.
		const built = buildImageSequence(
			tokenizer,
			text,
			grids.map((grid) => ({ grid, values: new Float32Array(0), digest })),
			literal,
		)
		const sequence = this.#truncate ? truncateSequence(built, limit - 1) : built
		checkGeneration(sequence, {}, architecture, limit)
		return files
	}

	// Encodes the conversation's images, turning an abort during the encodes into the provider's abort.
	async #encode(
		messages: readonly Message[],
		signal: AbortSignal,
		decoded?: readonly Uint8Array[],
	): Promise<readonly ImageEmbedding[]> {
		const encoder = this.#encoder
		if (encoder === undefined) return []
		if (decoded !== undefined && decoded.length === 0) return []
		try {
			return decoded === undefined
				? await encodeImages(messages, encoder, signal, this.#decoder)
				: await encodeImageFiles(decoded, encoder, signal, this.#decoder)
		} catch (error) {
			if (!signal.aborted) throw error
			throw new ProviderAbortError(
				{ content: '' },
				isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
			)
		}
	}

	// Clears per-tokenizer cached masks and token metadata whenever the active tokenizer changes.
	#invalidateTokenizer(tokenizer: TokenizerInterface): void {
		if (this.#cachedTokenizer === tokenizer) return
		this.#cachedTokenizer = tokenizer
		this.#masks.clear()
		this.#spanMasks.clear()
		this.#specials = undefined
		this.#specialThink = undefined
		this.#specialTool = undefined
		this.#thinkCloseResolved = false
		this.#thinkCloseOpen = undefined
		this.#denied = undefined
	}

	// Returns cached specials set for `tokenizer`.
	#resolveSpecials(tokenizer: TokenizerInterface): ReadonlySet<number> {
		this.#invalidateTokenizer(tokenizer)
		const cached = this.#specials
		if (cached !== undefined) return cached
		const resolved = tokenizer.specials
		this.#specials = resolved
		return resolved
	}

	// Returns whether `THINK_CLOSE` resolves to a single special token on `tokenizer`.
	#resolveSpecialThink(tokenizer: TokenizerInterface): boolean {
		this.#invalidateTokenizer(tokenizer)
		const cached = this.#specialThink
		if (cached !== undefined) return cached
		const resolved = findSpecialToken(tokenizer, THINK_CLOSE) !== undefined
		this.#specialThink = resolved
		return resolved
	}

	// Returns whether Qwen3.5 tool delimiter tags resolve to single special tokens on `tokenizer`.
	#resolveSpecialTool(tokenizer: TokenizerInterface): boolean {
		this.#invalidateTokenizer(tokenizer)
		const cached = this.#specialTool
		if (cached !== undefined) return cached
		const resolved =
			findSpecialToken(tokenizer, QWEN35_TOOL_OPEN) !== undefined &&
			findSpecialToken(tokenizer, QWEN35_TOOL_CLOSE) !== undefined
		this.#specialTool = resolved
		return resolved
	}

	// Returns the cached list of special-token texts refused inside untrusted template inputs.
	#resolveDeniedSpecials(tokenizer: TokenizerInterface): readonly string[] {
		this.#invalidateTokenizer(tokenizer)
		const cached = this.#denied
		if (cached !== undefined) return cached
		const resolved =
			this.#encoder === undefined
				? collectSpecialTexts(tokenizer)
				: Object.freeze([...collectSpecialTexts(tokenizer), '[img-', '[img]'])
		this.#denied = resolved
		return resolved
	}

	// Resolves or caches the non-empty token sequence encoding `THINK_CLOSE` for SpanMask gating.
	#resolveThinkCloseOpen(tokenizer: TokenizerInterface): readonly number[] {
		this.#invalidateTokenizer(tokenizer)
		if (this.#thinkCloseResolved) {
			const cached = this.#thinkCloseOpen
			if (cached === undefined) {
				throw new InferError(
					`The tokenizer cannot encode ${JSON.stringify(THINK_CLOSE)} for reasoning beside a schema.`,
					{ code: 'ARGUMENT', context: { think: true, schema: true } },
				)
			}
			return cached
		}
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
			this.#thinkCloseResolved = true
			this.#thinkCloseOpen = undefined
			throw new InferError(
				`The tokenizer cannot encode ${JSON.stringify(THINK_CLOSE)} for reasoning beside a schema.`,
				{ code: 'ARGUMENT', context: { think: true, schema: true } },
			)
		}
		this.#thinkCloseResolved = true
		this.#thinkCloseOpen = open
		return open
	}

	// Resolves or caches a compiled SchemaMask instance keyed by canonical schema representation.
	#resolveMask(
		schema: SchemaDocument | undefined,
		tokenizer: TokenizerInterface,
	): readonly [mask: SchemaMask | undefined, key: string | undefined] {
		this.#invalidateTokenizer(tokenizer)
		if (schema === undefined) return [undefined, undefined]
		const schemaKey = buildSchemaKey(schema)
		if (schemaKey === undefined) {
			return [
				new SchemaMask({
					grammar: compileSchemaGrammar(schema),
					tokenizer,
					vocabulary: this.#backbone.architecture.vocabulary,
				}),
				undefined,
			]
		}
		const cached = this.#masks.get(schemaKey)
		if (cached !== undefined) {
			this.#masks.delete(schemaKey)
			this.#masks.set(schemaKey, cached)
			return [cached, schemaKey]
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
		this.#masks.set(schemaKey, built)
		return [built, schemaKey]
	}

	// Wraps a compiled schema mask in a SpanMask gated on THINK_CLOSE when reasoning precedes JSON.
	#resolveGenerationMask(
		schemaMask: SchemaMask | undefined,
		schemaKey: string | undefined,
		think: boolean | undefined,
		thinkLimit: number | undefined,
		prefill: boolean,
		tokenizer: TokenizerInterface,
	): readonly [mask: MaskInterface | undefined, spanMask: SpanMask<SchemaMaskState> | undefined] {
		if (schemaMask === undefined || think !== true || prefill) return [schemaMask, undefined]
		const open = this.#resolveThinkCloseOpen(tokenizer)
		if (schemaKey === undefined) {
			const spanMask = new SpanMask({
				inner: schemaMask,
				open,
				...pickDefined({ limit: thinkLimit }),
			})
			return [spanMask, spanMask]
		}
		const spanKey = `${schemaKey}\0${thinkLimit === undefined ? '' : String(thinkLimit)}`
		const cached = this.#spanMasks.get(spanKey)
		if (cached !== undefined) {
			this.#spanMasks.delete(spanKey)
			this.#spanMasks.set(spanKey, cached)
			return [cached, cached]
		}
		const spanMask = new SpanMask({
			inner: schemaMask,
			open,
			...pickDefined({ limit: thinkLimit }),
		})
		if (this.#spanMasks.size >= PROVIDER_MASK_CACHE) {
			const oldest = this.#spanMasks.keys().next().value
			if (oldest !== undefined) this.#spanMasks.delete(oldest)
		}
		this.#spanMasks.set(spanKey, spanMask)
		return [spanMask, spanMask]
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
			specials: collectSpecialTexts(backbone.tokenizer),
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

	// Decodes one stream step into tagged pieces, flushing incomplete UTF-8 before any special token.
	static #decodeStep(
		decoder: TextDecoder,
		tokenizer: TokenizerInterface,
		token: number | undefined,
		isSpecial: boolean,
		spanGate: 'none' | 'free' | 'transition' | 'inner',
	): readonly TokenPiece[] {
		if (token === undefined) {
			const flushed = decoder.decode()
			return flushed.length > 0 ? [{ text: flushed, special: false }] : []
		}
		if (isSpecial) {
			const flushed = decoder.decode()
			const specialText = InferProvider.#textDecoder.decode(tokenizer.bytes(token))
			const specialAllowed =
				spanGate === 'none'
					? true
					: spanGate === 'transition'
						? specialText === THINK_CLOSE
						: spanGate === 'free'
							? specialText === THINK_OPEN
							: false
			return [
				...(flushed.length > 0 ? [{ text: flushed, special: false }] : []),
				...(specialText.length > 0 ? [{ text: specialText, special: specialAllowed }] : []),
			]
		}
		const text = decoder.decode(tokenizer.bytes(token), { stream: true })
		return text.length > 0 ? [{ text, special: false }] : []
	}

	// Passes settled pieces through the format/think parser or think splitter, ending it on the last piece.
	static #read(
		parser: ChatParserInterface | undefined,
		splitter: ThinkSplitterInterface | undefined,
		pieces: readonly TokenPiece[],
		idDriven: boolean,
		last: boolean,
	): readonly ProviderDelta[] {
		if (parser !== undefined) {
			if (idDriven) {
				const read = pieces.flatMap((entry) =>
					entry.text.length > 0 ? parser.read(entry.text, { special: entry.special }) : [],
				)
				return last ? [...read, ...parser.stop()] : read
			}
			const joined = pieces.map((entry) => entry.text).join('')
			const read = joined.length > 0 ? parser.read(joined) : []
			return last ? [...read, ...parser.stop()] : read
		}
		const piece = pieces.map((entry) => entry.text).join('')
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
