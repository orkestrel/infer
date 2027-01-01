import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	Message,
	ProviderDelta,
	ProviderRequest,
	ProviderResult,
	ThinkingReplay,
	ThinkSplitterInterface,
} from '@orkestrel/agent'
import type {
	AdapterInterface,
	AdapterManagerInterface,
	AdaptOptions,
	BackboneInterface,
	BatchSchedulerInterface,
	ChatFormatInterface,
	ChatFormatOptions,
	ChatFormatResult,
	ChatParserInterface,
	ChatTemplateInterface,
	ClosureRule,
	Digest,
	DrafterInterface,
	EncoderInterface,
	ImageDecodeHandler,
	ImageEmbedding,
	InferProviderInterface,
	InferProviderOptions,
	InferProviderResult,
	InferProviderStreamOptions,
	MaskInterface,
	SamplerOptions,
	SchemaDocument,
	SequenceEntry,
	ShiftOptions,
	SpanMaskState,
	ThinkOptions,
	ThinkUsage,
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
	ADAPTER_RANK_LIMIT,
	ADAPTER_SUM_LIMIT,
	INFER_MODEL_PREFIX,
	INFER_PROVIDER_NAME,
	PROVIDER_MASK_CACHE,
	QWEN35_TOOL_CLOSE,
	QWEN35_TOOL_OPEN,
} from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	buildAdapterSum,
	buildImageSequence,
	buildProviderSequence,
	buildSchemaKey,
	checkGeneration,
	checkImageChatOptions,
	checkImageTokens,
	checkProviderOptions,
	checkProviderRequest,
	checkSamplerOptions,
	checkTemplateSpecials,
	collectImageFiles,
	collectSpecialTexts,
	computeCompletionUsage,
	computeImageGrid,
	computeThinkLimit,
	computeThinkUsage,
	countSequenceRows,
	encodeImageFiles,
	findSpecialToken,
	renderNumber,
	resolveProviderSampler,
	sliceTokenPieces,
} from '../helpers.js'
import { AdapterManager } from '../adapters/AdapterManager.js'
import { ChatTemplate } from '../chats/ChatTemplate.js'
import { ThinkParser } from '../chats/ThinkParser.js'
import { isClosureRule, isPositiveInteger, isThinkOptions } from '../validators.js'
import { AnswerMask } from '../masks/AnswerMask.js'
import { ClosureMask } from '../masks/ClosureMask.js'
import { ProseMask } from '../masks/ProseMask.js'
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
 * renders the messages, reads the conversation's images with `collectImageFiles` and encodes them
 * with `encodeImageFiles` when the provider holds an encoder, builds the prompt with
 * `buildProviderSequence`, so the prompt holds one beginning-of-sequence token where the base
 * file's `add_bos_token` holds and each image's rows in place of its tag, and generates through
 * the backbone with a fresh `Sampler` of the provider's sampler options and its `limit`, on the
 * cache slot its first message's `id` keys, so a conversation's next turn on a backbone that keeps
 * several slots forwards only what its slot does not hold. `stream` assembles each token's bytes
 * through a `TextDecoder` and ends the text before the first of the provider's `stop` strings. A
 * `BackbonePool` as the `backbone` serves concurrent calls, one backbone each. `measure` runs the
 * same steps up to the prompt and counts its rows, with no encode and no forward, so it returns the
 * `usage.prompt` the turn reports.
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
 * is passed as a `ThinkOptions` record, reasoning defaults to enabled, and its `limit` and `reserve`
 * bound each call that reasons, one that passes `think: true` included.
 *
 * A call's reasoning is gated by a `SpanMask` beside a schema, and without a schema when the
 * provider bounds reasoning, the rendered prompt leaves a think block open, and `</think>` is one
 * special id. At the limit
 * `computeThinkLimit` computes, the mask forces the `cue`, `</think>`, and, without a schema, the
 * line breaks the renderer writes after an empty think block, and the answer follows in the same
 * generation. A bounded call refuses the tokenizer's end and special tokens while it reasons, and
 * without a schema until the answer holds visible text or a tool call. A bounded call without a
 * schema runs unmasked, as `think: true` does, where the prompt leaves no think block open, where
 * `</think>` is no special id, and where nothing yields a limit: a `reserve` alone beside `shift`
 * without a `limit`. A gated call reports
 * its reasoning counts as `result.reasoning`, on an abort's `partial` too. `generate`
 * returns the result alone. The result's `usage` counts the prompt's rows, one
 * per token and one per image token, and the generated tokens, an end-of-generation draw included,
 * as `computeCompletionUsage` counts them, and `truncated` is `true` when the text ended at the
 * provider's `limit` or at the backbone's `limit`, and absent otherwise.
 *
 * Each generation names up to two boundaries as its `prefix`, so a backbone whose `prefixes` is
 * more than 0 keeps a snapshot at each and the conversation's next step forwards the rows after the
 * last one alone. The head is the leading system message, where another message follows it, and
 * the conversation is every message but a last assistant message, which the prompt continues. Each
 * is rendered closed, with the format's `closed` option or without the template's generation
 * prompt, and encoded apart from the prompt; the provider names its row count only where the
 * prompt the generation runs starts with exactly those token ids and runs past them. A format that
 * leaves `closed` unread, a boundary whose rows hold an image, a `truncate` that cuts rows the
 * boundary holds, and a closed render that throws each name no count there, and the turn runs as it
 * does without one.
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
export class InferProvider implements InferProviderInterface {
	static readonly #textDecoder = new TextDecoder()
	// Shares adapter-epoch locking and default binding across sibling providers on one backbone object.
	// A `Backbone` and a wrapping `BatchScheduler` have distinct object identities and gate keys.
	// Evicted weights from one sibling reload from source if another sibling references them later.
	static readonly #gates = new WeakMap<
		object,
		{
			readonly waiters: Array<{
				readonly mode: 'read' | 'write'
				readonly targetKey: string | undefined
				readonly requestedInput: string | readonly string[] | undefined
				readonly localRevision: number
				readonly gateRevision: number
				readonly provider: InferProvider
				readonly resolve: (enteredAsWriter: boolean) => void
				readonly reject: (error: unknown) => void
			}>
			readonly activeWaiters: Set<object>
			defaultAdapter: AdapterInterface | undefined
			defaultDirty: boolean
			revision: number
			overridden: boolean
			overrideKey: string | undefined
			activeReaders: number
			readerTargetKey: string | undefined
			writerActive: boolean
		}
	>()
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
	// Holds the reasoning bounds, only where a `limit` or a `reserve` bounds the reasoning.
	readonly #bounds: ThinkOptions | undefined
	readonly #replay: ThinkingReplay
	readonly #shift: ShiftOptions | undefined
	readonly #drafter: DrafterInterface | undefined
	readonly #truncate: boolean
	readonly #compact: boolean
	readonly #prose: boolean
	readonly #timeout: number | undefined
	readonly #trust: boolean
	readonly #adapters: AdapterManager
	readonly #gate: {
		readonly waiters: Array<{
			readonly mode: 'read' | 'write'
			readonly targetKey: string | undefined
			readonly requestedInput: string | readonly string[] | undefined
			readonly localRevision: number
			readonly gateRevision: number
			readonly provider: InferProvider
			readonly resolve: (enteredAsWriter: boolean) => void
			readonly reject: (error: unknown) => void
		}>
		readonly activeWaiters: Set<object>
		defaultAdapter: AdapterInterface | undefined
		defaultDirty: boolean
		revision: number
		overridden: boolean
		overrideKey: string | undefined
		activeReaders: number
		readerTargetKey: string | undefined
		writerActive: boolean
	}
	// Holds at most `ADAPTER_SUM_LIMIT` compositions, the least recently used first.
	readonly #composed = new Map<
		string,
		{ readonly adapter: AdapterInterface; readonly sources: readonly AdapterInterface[] }
	>()
	readonly #masks = new Map<string, SchemaMask>()
	readonly #closureMasks = new Map<string, ClosureMask>()
	#proseMask: ProseMask | undefined
	#adapterRevision = 0
	#cachedTokenizer: TokenizerInterface | undefined
	#specials: ReadonlySet<number> | undefined
	#specialThink: boolean | undefined
	#specialTool: boolean | undefined
	#thinkCloseResolved = false
	#thinkCloseOpen: readonly number[] | undefined
	#lineBreak: readonly number[] | undefined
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
				adapters: optionalOption((value): value is Readonly<Record<string, AdapterInterface>> =>
					isRecord(value),
				),
				mask: optionalOption(
					(value): value is { readonly compact?: boolean; readonly prose?: boolean } =>
						isRecord(value),
				),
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
					if (candidate.mask !== undefined) {
						resolveOptions(
							candidate.mask,
							{
								compact: defaultOption(isBoolean, false),
								prose: defaultOption(isBoolean, false),
							},
							{
								door: 'InferProvider',
								refuse: (fault) => {
									const field = fault.key === undefined ? 'mask' : `mask.${fault.key}`
									const cause = optionFaultToError({ ...fault, key: field }, 'InferProvider')
									return new InferError(cause.message, {
										code: 'ARGUMENT',
										context: { field },
										cause,
									})
								},
							},
						)
					}
					if (
						candidate.adapters !== undefined &&
						Object.keys(candidate.adapters).length > 0 &&
						candidate.backbone.adapt === undefined
					) {
						throw new InferError(
							'The infer provider runs over a backbone that does not support adapters; remove adapters or use a backbone or batch scheduler that implements adapt.',
							{ code: 'UNSUPPORTED' },
						)
					}
				},
			},
		)
		const backbone = resolved.backbone
		this.#format = resolved.format
		this.#encoder = resolved.encoder
		this.#decoder = resolved.decoder
		this.#template = resolved.format === undefined ? this.#compile(resolved) : undefined
		this.#id = resolved.id
		this.#name = resolved.name
		this.#model = resolved.model ?? `${INFER_MODEL_PREFIX}${backbone.digest}`
		this.#backbone = backbone
		this.#sampler = resolveProviderSampler(resolved.sampler)
		this.#limit = resolved.limit
		this.#stop = [...(resolved.stop ?? [])]
		this.#stopTables = this.#stop.map((stop) => this.#buildStopTable(stop))
		this.#think =
			resolved.think === undefined ? undefined : isBoolean(resolved.think) ? resolved.think : true
		this.#bounds =
			isThinkOptions(resolved.think) &&
			(resolved.think.limit !== undefined || resolved.think.reserve !== undefined)
				? { ...resolved.think }
				: undefined
		this.#replay = resolved.replay ?? 'none'
		this.#shift = resolved.shift === undefined ? undefined : pickDefined(resolved.shift)
		this.#drafter = resolved.drafter
		this.#truncate = resolved.truncate
		this.#compact = resolved.mask?.compact ?? false
		this.#prose = resolved.mask?.prose ?? false
		this.#timeout = resolved.timeout
		this.#trust = resolved.trust
		const previousGate = InferProvider.#gates.get(backbone)
		const sharedGate = previousGate ?? {
			waiters: [],
			activeWaiters: new Set(),
			defaultAdapter: backbone.adapter,
			defaultDirty: false,
			revision: 0,
			overridden: false,
			overrideKey: undefined,
			activeReaders: 0,
			readerTargetKey: undefined,
			writerActive: false,
		}
		if (previousGate === undefined) InferProvider.#gates.set(backbone, sharedGate)
		this.#gate = sharedGate
		this.#adapters = new AdapterManager({
			architecture: backbone.architecture,
			base: backbone.digest,
			...pickDefined({ adapters: resolved.adapters }),
			change: (removed, replacement) => this.#handleAdaptersChange(removed, replacement),
		})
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

	get adapter(): AdapterInterface | undefined {
		return this.#backbone.adapter
	}

	get adapters(): AdapterManagerInterface {
		return this.#adapters
	}

	/**
	 * Binds, rescales, composes, or clears the active LoRA adapter on the underlying backbone or
	 * batch scheduler.
	 *
	 * @remarks
	 * Passing a list composes active adapters through `buildAdapterSum` in digest-sorted order.
	 * Passing `[]` or `undefined` clears to the unadapted base. Rejects with the `UNSUPPORTED` code
	 * when the underlying backbone leaves `adapt` out.
	 *
	 * @param adapter - One LoRA adapter, a list composed with `buildAdapterSum`, or `[]`/`undefined` to clear
	 * @param options - Optional scale override and abort signal
	 */
	async adapt(
		adapter?: AdapterInterface | readonly AdapterInterface[],
		options?: AdaptOptions,
	): Promise<void> {
		if (this.#backbone.adapt === undefined) {
			throw new InferError(
				'The infer provider runs over a backbone that does not support adapters; use a backbone or batch scheduler that implements adapt.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (options?.signal?.aborted) {
			throw new InferError('The adapter switch was aborted.', {
				code: 'ABORT',
				cause: options.signal.reason,
			})
		}
		const target =
			adapter === undefined
				? undefined
				: isArray(adapter)
					? adapter.length === 0
						? undefined
						: buildAdapterSum(adapter)
					: adapter
		if (target !== undefined) {
			if (!isArray(target.pairs)) {
				throw new InferError('The adapter must carry an array of pairs.', { code: 'ARGUMENT' })
			}
			const rank = target.pairs.reduce((most, pair) => {
				if (!isRecord(pair) || !isPositiveInteger(pair.rank)) {
					throw new InferError(
						'The adapter holds a malformed pair without a positive integer rank.',
						{ code: 'ARGUMENT' },
					)
				}
				return Math.max(most, pair.rank)
			}, 0)
			if (rank > ADAPTER_RANK_LIMIT) {
				throw new InferError(
					`The adapter holds a pair of rank ${renderNumber(rank)}; a provider adapter takes a rank of at most ${renderNumber(ADAPTER_RANK_LIMIT)}.`,
					{ code: 'ARGUMENT', context: { rank, limit: ADAPTER_RANK_LIMIT } },
				)
			}
		}
		await this.#acquireWriter(options?.signal)
		try {
			await this.#backbone.adapt(target, options)
			this.#gate.defaultAdapter = this.#backbone.adapter
			this.#gate.overridden = false
			this.#gate.overrideKey = undefined
			this.#gate.defaultDirty = false
			this.#gate.revision += 1
		} finally {
			this.#releaseWriter()
		}
	}

	/**
	 * Generates one assistant turn and resolves the assembled result.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call; it then rejects with a `ProviderAbortError` whose `partial` is
	 * `{ content: '' }` when the signal aborted before the call, and otherwise the text so far with its
	 * usage
	 * @param tools - The tools the turn may call; refused without a format when it advertises one
	 * @param options - Optional reasoning switch, JSON Schema for constrained decoding, and named
	 * adapter key registered on `InferProviderOptions.adapters`
	 * @returns The turn's content, its reasoning and tool calls when present, its usage, whether it
	 * was truncated, and the active adapter label or digest when applicable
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
		options?: InferProviderStreamOptions,
	): Promise<InferProviderResult> {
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
	 * @param options - Optional reasoning switch, JSON Schema for constrained decoding, and named
	 * adapter key registered on `InferProviderOptions.adapters`
	 * @returns A generator of each settled delta, returning the turn's content, its reasoning and tool
	 * calls when present, its usage, whether it was truncated, and the active adapter label or digest
	 * when applicable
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
		options?: InferProviderStreamOptions,
	): AsyncGenerator<ProviderDelta, InferProviderResult> {
		if (signal.aborted) throw new ProviderAbortError({ content: '' })
		const samplerOverride = options?.sampler
		if (samplerOverride !== undefined) {
			if (!isRecord(samplerOverride)) {
				throw new InferError('Infer provider received invalid sampler options.', {
					code: 'ARGUMENT',
					context: { sampler: samplerOverride },
				})
			}
			checkSamplerOptions(samplerOverride)
		}
		const requestedInput = options?.adapter
		const requested = this.#resolveRequestedAdapter(requestedInput)
		const format = this.#format
		const {
			tokenizer,
			activeMask,
			hasSchema,
			think,
			reasons,
			settings,
			framed,
			files,
			sequence,
			parser: reader,
		} = this.#prepare(messages, tools, options)
		const opened = framed.text.trimEnd().endsWith(THINK_OPEN)
		const specials = this.#resolveSpecials(tokenizer)
		const specialThink = this.#resolveSpecialThink(tokenizer)
		// A model can write a closing tag of ordinary ids with other ids than the mask matches.
		const gated =
			reasons &&
			(hasSchema ||
				((this.#bounds !== undefined || activeMask !== undefined) && opened && specialThink))
		const specialTool = this.#resolveSpecialTool(tokenizer)
		const idDrivenFormat =
			format !== undefined &&
			!this.#trust &&
			specialThink &&
			((gated && hasSchema) || (tools?.length ?? 0) === 0 || specialTool)
		const idDrivenTemplate = format === undefined && think === true && !this.#trust && specialThink
		const parser: ChatParserInterface | undefined =
			reader ?? (idDrivenTemplate ? new ThinkParser({ open: gated || opened }) : undefined)
		const splitter: ThinkSplitterInterface | undefined =
			format === undefined && think === true && !idDrivenTemplate
				? createThinkSplitter()
				: undefined
		const idDriven = idDrivenFormat || idDrivenTemplate
		// A prompt with images is refused for its rows before its first encode, by its header grids.
		if (files.length > 0) {
			checkGeneration(sequence, {}, this.#backbone.architecture, this.#backbone.limit)
		}
		const deadline =
			this.#timeout === undefined
				? undefined
				: new Timeout({ ms: Math.ceil(this.#timeout), signal })
		deadline?.start()
		const active = deadline === undefined ? signal : AbortSignal.any([signal, deadline.signal])
		const lease = { held: false }
		try {
			const usedAdapter = await this.#acquireReader(requestedInput, requested, active)
			lease.held = true
			const embeddings = await this.#encode(files, active)
			// An encoder reads the signal between its blocks, so an abort in the last one resolves.
			if (embeddings.length > 0 && active.aborted) throw new ProviderAbortError({ content: '' })
			// A prompt without images is the sequence `measure` counts; one with images is built
			// again over the rows the encoder wrote, by the same build and the same cut.
			const prompt =
				embeddings.length === 0
					? sequence
					: buildProviderSequence(
							tokenizer,
							framed,
							embeddings,
							this.#truncate ? this.#backbone.limit - 1 : undefined,
						)
			const rows = countSequenceRows(prompt)
			const spanMask = gated
				? this.#resolveGenerationMask(
						activeMask,
						hasSchema,
						opened,
						(tools?.length ?? 0) > 0,
						this.#shift === undefined ? this.#backbone.limit - rows : Number.POSITIVE_INFINITY,
						tokenizer,
					)
				: undefined
			const mask = spanMask ?? activeMask
			const slot = messages[0]?.id
			// The conversation is every message but a last assistant message, which the prompt continues;
			// the head is its leading system message, where another of its messages follows, so the two
			// never name the same rows. Each bounds a prefix snapshot only where the prompt starts with
			// its closed render exactly, as token ids, and runs past it.
			const turns = messages.at(-1)?.role === 'assistant' ? messages.slice(0, -1) : messages
			const head = turns.length > 1 && turns[0]?.role === 'system' ? turns.slice(0, 1) : []
			const prefix = [head, turns].flatMap((leading) => {
				const boundary = this.#renderBoundary(leading, format, settings, think, tools, tokenizer)
				return boundary.length > 0 &&
					boundary.length < prompt.length &&
					boundary.every((entry, index) => entry === prompt[index])
					? [boundary.length]
					: []
			})
			const generation = this.#backbone.generate(
				prompt,
				{
					sampler: new Sampler(
						samplerOverride === undefined
							? this.#sampler
							: { ...this.#sampler, ...pickDefined(samplerOverride) },
					),
					...(mask === undefined ? {} : { mask }),
					...(this.#limit === undefined ? {} : { limit: this.#limit }),
					...(slot === undefined ? {} : { slot }),
					...(this.#shift === undefined ? {} : { shift: this.#shift }),
					...(this.#drafter === undefined ? {} : { drafter: this.#drafter }),
					...(prefix.length === 0 ? {} : { prefix }),
				},
				active,
			)
			const decoder = new TextDecoder()
			// A gated call reports its counts from the first token on, and an ungated one reports none.
			const unread: ThinkUsage | undefined =
				spanMask === undefined ? undefined : { tokens: 0, cut: false, forced: 0 }
			const steps: Array<{
				readonly settled: string
				readonly count: number
				readonly tail: readonly TokenPiece[]
				readonly span: SpanMaskState | undefined
				readonly reasoning: ThinkUsage | undefined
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
					const previousReasoning = previous === undefined ? unread : previous.reasoning
					const reasoning =
						step.done !== true &&
						previousReasoning !== undefined &&
						prevSpan !== undefined &&
						nextSpan !== undefined
							? computeThinkUsage(previousReasoning, prevSpan, nextSpan)
							: previousReasoning
					// A conclusion ends past its closing tag, so the tag's own id marks the transition.
					const spanTransition =
						step.done !== true &&
						spanMask?.open.length === 1 &&
						prevSpan?.phase !== 'inner' &&
						step.value === spanMask.open[0]
					const isSpecial = step.done !== true && (specials.has(step.value) || spanTransition)
					const spanGate: 'none' | 'free' | 'transition' | 'inner' =
						step.done === true || spanMask === undefined
							? 'none'
							: spanTransition
								? 'transition'
								: nextSpan?.phase !== 'inner'
									? 'free'
									: !hasSchema
										? 'none'
										: 'inner'
					const incoming = this.#decodeStep(
						decoder,
						tokenizer,
						step.done === true ? undefined : step.value,
						isSpecial,
						spanGate,
					)
					const queued = [...prevTail, ...incoming]
					const combined = queued.map((entry) => entry.text).join('')
					const match = this.#matchStop(combined, this.#stop, this.#stopTables)
					const settledReason = match !== undefined ? 'stop' : reason
					const settleCount =
						match !== undefined
							? match[0]
							: settledReason !== undefined
								? combined.length
								: combined.length - this.#holdback(combined, this.#stop, this.#stopTables)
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
						reasoning,
					})
					const found = this.#read(
						parser,
						splitter,
						settledPieces,
						idDriven,
						settledReason !== undefined,
					)
					yield* found
					if (settledReason !== undefined) {
						return this.#assemble(
							parser,
							splitter,
							steps.map((entry) => entry.settled).join(''),
							computeCompletionUsage(rows, count, reason),
							settledReason === 'limit' || settledReason === 'context' ? true : undefined,
							reasoning,
							usedAdapter,
						)
					}
				}
			} catch (error) {
				if (!active.aborted) throw error
				throw new ProviderAbortError(
					this.#assemble(
						parser,
						splitter,
						steps.map((entry) => entry.settled).join(''),
						computeCompletionUsage(rows, steps.at(-1)?.count ?? 0),
						undefined,
						steps.at(-1)?.reasoning ?? unread,
					),
					isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
				)
			} finally {
				await generation.return({ reason: 'end' }).catch(() => undefined)
			}
		} finally {
			if (lease.held) this.#releaseReader()
			deadline?.clear()
		}
	}

	/**
	 * Measures the rows a conversation's prompt fills, as `stream` reports them in `usage.prompt`,
	 * without running a forward.
	 *
	 * @remarks
	 * The count is the one a `stream` call with the same messages, tools, and options reports. The
	 * call resolves the reasoning switch and the schema, checks the request, renders the prompt,
	 * builds its sequence, and truncates it as `stream` does, then counts its rows. An image counts
	 * the rows of the grid its header gives. The call binds no adapter, encodes no image, and waits
	 * on no turn, so it answers while a turn streams. It throws what `stream` rejects with before
	 * `stream` binds an adapter or runs a forward, with the same code and message, and for an image:
	 * one that is not canonical Base64, a header the reader refuses, a grid over the encoder's
	 * `limit`, and a format the provider has no decoder for. An image whose bytes fail to decode
	 * after a readable header is measured, not refused; `stream` rejects it. It refuses no prompt
	 * for its length: a count of the backbone's `limit` or more is a prompt `stream` refuses.
	 *
	 * @param messages - The conversation so far
	 * @param tools - Optional tools the turn may call
	 * @param options - Optional reasoning switch, JSON Schema, and named adapter key or keys
	 * @returns The rows the prompt fills
	 *
	 * @example
	 * ```ts
	 * const measure = (messages: readonly Message[]) => provider.measure(messages, tools)
	 * measure(messages) // the next turn's usage.prompt
	 * ```
	 */
	measure(
		messages: readonly Message[],
		tools?: ProviderRequest['tools'],
		options?: InferProviderStreamOptions,
	): number {
		this.#resolveRequestedAdapter(options?.adapter)
		return countSequenceRows(this.#prepare(messages, tools, options).sequence)
	}

	// Invalidates the compositions and the default binding a live registry mutation affects, and evicts
	// the weights no registered label or kept composition still names.
	#handleAdaptersChange(
		removed: readonly AdapterInterface[],
		replacement: AdapterInterface | undefined,
	): void {
		this.#adapterRevision += 1
		const removedDigests = new Set(removed.map((entry) => entry.digest))
		// A composition goes stale where one of its labels no longer names the adapter it was summed
		// from. Its members alone cannot tell, because a sum leaves its zero-scale adapters out.
		const stale = Array.from(this.#composed).filter(([key, { sources }]) =>
			key.split('\0').some((label, index) => this.#adapters.get(label) !== sources[index]),
		)
		for (const [key] of stale) this.#composed.delete(key)
		this.#evict([...removedDigests, ...stale.map(([, { adapter }]) => adapter.digest)])
		if (this.#gate.defaultAdapter === undefined) return
		const hit =
			removedDigests.has(this.#gate.defaultAdapter.digest) ||
			(this.#gate.defaultAdapter.members?.some((member) => removedDigests.has(member.digest)) ??
				false)
		if (!hit) return
		if (
			replacement !== undefined &&
			removed.length === 1 &&
			this.#gate.defaultAdapter.digest === removed[0]?.digest
		) {
			this.#gate.defaultAdapter = replacement
		} else {
			this.#gate.defaultAdapter = undefined
		}
		this.#gate.defaultDirty = true
		this.#gate.revision += 1
	}

	// Asks the backbone to drop the resident weights of each digest that no registered adapter, member
	// of a registered composition, or kept composition still names. The backbone keeps an active match
	// until its next switch, so readers in flight finish on it.
	#evict(digests: readonly Digest[]): void {
		const held = new Set<Digest>()
		for (const label of this.#adapters.list()) {
			const adapter = this.#adapters.get(label)
			if (adapter === undefined) continue
			held.add(adapter.digest)
			for (const member of adapter.members ?? []) held.add(member.digest)
		}
		for (const { adapter } of this.#composed.values()) held.add(adapter.digest)
		const retired = Array.from(new Set(digests)).filter((digest) => !held.has(digest))
		if (retired.length === 0) return
		// A failed eviction leaves the weights to the pool's own bounds, so the mutation still stands.
		void this.#backbone.evict?.(retired).catch(() => undefined)
	}

	// Validates a per-call adapter key or list of keys and composes multi-adapter selections through
	// `buildAdapterSum` in canonical sorted order.
	#resolveRequestedAdapter(input: string | readonly string[] | undefined):
		| { readonly mode: 'default' }
		| {
				readonly mode: 'override'
				readonly labels: readonly string[]
				readonly adapter: AdapterInterface | undefined
		  } {
		if (input === undefined) return { mode: 'default' }
		if (isString(input)) {
			if (input.trim().length === 0 || input !== input.trim() || /[>#@]/.test(input)) {
				throw new InferError(
					`An infer provider adapter label must be a non-empty trimmed string without '>', '#', or '@'; received ${JSON.stringify(input)}.`,
					{ code: 'ARGUMENT', context: { adapter: input } },
				)
			}
			const adapter = this.#adapters.get(input)
			if (adapter === undefined) {
				throw new InferError(
					`The infer provider holds no registered adapter named ${JSON.stringify(input)}.`,
					{ code: 'ARGUMENT', context: { adapter: input } },
				)
			}
			if (this.#backbone.adapt === undefined) {
				throw new InferError(
					'The infer provider runs over a backbone that does not support adapters; use a backbone or batch scheduler that implements adapt.',
					{ code: 'UNSUPPORTED' },
				)
			}
			return { mode: 'override', labels: [input], adapter }
		}
		if (!isArray(input)) {
			throw new InferError(
				`An infer provider adapter selection must be a label string or array of label strings; received ${JSON.stringify(input)}.`,
				{ code: 'ARGUMENT', context: { adapter: input } },
			)
		}
		if (this.#backbone.adapt === undefined) {
			throw new InferError(
				'The infer provider runs over a backbone that does not support adapters; use a backbone or batch scheduler that implements adapt.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (input.length === 0) {
			return { mode: 'override', labels: [], adapter: undefined }
		}
		for (const item of input) {
			if (
				!isString(item) ||
				item.trim().length === 0 ||
				item !== item.trim() ||
				/[>#@]/.test(item)
			) {
				throw new InferError(
					`An infer provider adapter label must be a non-empty trimmed string without '>', '#', or '@'; received ${JSON.stringify(item)}.`,
					{ code: 'ARGUMENT', context: { adapter: item } },
				)
			}
		}
		const labels = Array.from(new Set(input)).toSorted()
		const resolvedItems: AdapterInterface[] = []
		for (const label of labels) {
			const adapter = this.#adapters.get(label)
			if (adapter === undefined) {
				throw new InferError(
					`The infer provider holds no registered adapter named ${JSON.stringify(label)}.`,
					{ code: 'ARGUMENT', context: { adapter: label } },
				)
			}
			resolvedItems.push(adapter)
		}
		if (labels.length === 1) {
			return { mode: 'override', labels, adapter: resolvedItems[0] }
		}
		const cacheKey = labels.join('\0')
		const cached = this.#composed.get(cacheKey)
		if (cached !== undefined) {
			// The map iterates in insertion order, so this makes the composition the most recent.
			this.#composed.delete(cacheKey)
			this.#composed.set(cacheKey, cached)
			return { mode: 'override', labels, adapter: cached.adapter }
		}
		const composed = buildAdapterSum(resolvedItems)
		if (composed !== undefined) {
			this.#composed.set(cacheKey, { adapter: composed, sources: resolvedItems })
			const oldest = Array.from(this.#composed).slice(
				0,
				Math.max(0, this.#composed.size - ADAPTER_SUM_LIMIT),
			)
			for (const [key] of oldest) this.#composed.delete(key)
			this.#evict(oldest.map(([, { adapter }]) => adapter.digest))
		}
		return { mode: 'override', labels, adapter: composed }
	}

	// Builds the canonical binding key used by the adapter-epoch readers-writer gate.
	#adapterKey(adapter: AdapterInterface | undefined): string {
		if (adapter === undefined || adapter.scale === 0) return 'none'
		return `${adapter.digest}:${adapter.scale === 0 ? 0 : adapter.scale}`
	}

	// Resolves canonical label(s) or digest matching one `(digest, scale)` pair in `#adapters`.
	#findAdapterLabel(digest: string, scale: number): string | undefined {
		const normalized = scale === 0 ? 0 : scale
		for (const label of this.#adapters.list()) {
			const candidate = this.#adapters.get(label)
			if (candidate === undefined) continue
			const candidateScale = candidate.scale === 0 ? 0 : candidate.scale
			if (candidate.digest === digest && candidateScale === normalized) return label
		}
		return undefined
	}

	// Returns canonical active adapter attribution (label, sorted label list, or digest) when active.
	#resolveActiveAdapterLabel(
		request:
			| { readonly mode: 'default' }
			| {
					readonly mode: 'override'
					readonly labels: readonly string[]
					readonly adapter: AdapterInterface | undefined
			  },
	): string | readonly string[] | undefined {
		if (request.mode === 'override') {
			const active = request.labels.filter((label) => {
				const found = this.#adapters.get(label)
				return found !== undefined && found.scale !== 0
			})
			if (active.length === 0) return undefined
			if (active.length === 1) return active[0]
			return Object.freeze(active)
		}
		const active = this.#backbone.adapter
		if (active === undefined || active.scale === 0) return undefined
		if (active.members === undefined) {
			return this.#findAdapterLabel(active.digest, active.scale) ?? active.digest
		}
		const labels = Array.from(
			new Set(
				active.members.map(
					(member) => this.#findAdapterLabel(member.digest, member.scale) ?? member.digest,
				),
			),
		).toSorted()
		if (labels.length === 0) return undefined
		if (labels.length === 1) return labels[0]
		return Object.freeze(labels)
	}

	// Acquires a reader lease for the requested adapter binding, switching under writer exclusivity
	// when needed and restoring `#defaultAdapter` when returning from a per-call override or mutation.
	async #acquireReader(
		requestedInput: string | readonly string[] | undefined,
		initialRequest:
			| { readonly mode: 'default' }
			| {
					readonly mode: 'override'
					readonly labels: readonly string[]
					readonly adapter: AdapterInterface | undefined
			  },
		signal: AbortSignal,
	): Promise<string | readonly string[] | undefined> {
		const startLocalRevision = this.#adapterRevision
		const startGateRevision = this.#gate.revision
		const currentKey = this.#adapterKey(this.#backbone.adapter)
		if (this.#gate.overridden && currentKey !== this.#gate.overrideKey) {
			this.#gate.overridden = false
			this.#gate.overrideKey = undefined
		}
		const restoreDefault =
			initialRequest.mode === 'default' && (this.#gate.overridden || this.#gate.defaultDirty)
		const desiredAdapter =
			initialRequest.mode === 'override'
				? initialRequest.adapter
				: restoreDefault
					? this.#gate.defaultAdapter
					: this.#backbone.adapter
		const targetKey = this.#adapterKey(desiredAdapter)
		const deferred = Promise.withResolvers<boolean>()
		if (
			!this.#gate.writerActive &&
			this.#gate.waiters.length === 0 &&
			!restoreDefault &&
			(this.#gate.activeReaders === 0 || this.#gate.readerTargetKey === targetKey) &&
			currentKey === targetKey
		) {
			this.#gate.activeReaders += 1
			this.#gate.readerTargetKey = targetKey
			deferred.resolve(false)
		} else if (signal.aborted) {
			throw new ProviderAbortError({ content: '' })
		} else {
			const waiter = {
				mode: 'read' as const,
				targetKey,
				requestedInput,
				localRevision: startLocalRevision,
				gateRevision: startGateRevision,
				provider: this,
				resolve: deferred.resolve,
				reject: deferred.reject,
			}
			this.#gate.activeWaiters.add(waiter)
			signal.addEventListener(
				'abort',
				() => {
					if (!this.#gate.activeWaiters.delete(waiter)) return
					const idx = this.#gate.waiters.indexOf(waiter)
					if (idx !== -1) this.#gate.waiters.splice(idx, 1)
					waiter.reject(new ProviderAbortError({ content: '' }))
					this.#pumpGate()
				},
				{ once: true },
			)
			this.#gate.waiters.push(waiter)
			this.#pumpGate()
		}
		const enteredAsWriter = await deferred.promise
		if (enteredAsWriter) {
			try {
				if (signal.aborted) throw new ProviderAbortError({ content: '' })
				const effectiveRequest =
					initialRequest.mode === 'override' && this.#adapterRevision !== startLocalRevision
						? this.#resolveRequestedAdapter(requestedInput)
						: initialRequest
				const current = this.#backbone.adapter
				if (this.#gate.overridden && this.#adapterKey(current) !== this.#gate.overrideKey) {
					this.#gate.overridden = false
					this.#gate.overrideKey = undefined
				}
				const nextRestore =
					effectiveRequest.mode === 'default' && (this.#gate.overridden || this.#gate.defaultDirty)
				const nextAdapter =
					effectiveRequest.mode === 'override'
						? effectiveRequest.adapter
						: nextRestore
							? this.#gate.defaultAdapter
							: current
				const needsSwitch =
					current?.digest !== nextAdapter?.digest || current?.scale !== nextAdapter?.scale
				if (needsSwitch && this.#backbone.adapt !== undefined) {
					if (effectiveRequest.mode === 'override' && !this.#gate.overridden) {
						this.#gate.defaultAdapter = current
					}
					await this.#backbone.adapt(nextAdapter, { signal })
				} else if (effectiveRequest.mode === 'override' && !this.#gate.overridden) {
					this.#gate.defaultAdapter = current
				}
				if (effectiveRequest.mode === 'override') {
					this.#gate.overridden = true
					this.#gate.overrideKey = this.#adapterKey(this.#backbone.adapter)
				} else if (nextRestore) {
					this.#gate.overridden = false
					this.#gate.overrideKey = undefined
					this.#gate.defaultDirty = false
				}
				const activeKey = this.#adapterKey(this.#backbone.adapter)
				this.#gate.writerActive = false
				this.#gate.activeReaders = 1
				this.#gate.readerTargetKey = activeKey
				this.#pumpGate()
				return this.#resolveActiveAdapterLabel(effectiveRequest)
			} catch (error) {
				this.#gate.writerActive = false
				this.#pumpGate()
				if (signal.aborted) {
					throw new ProviderAbortError(
						{ content: '' },
						isInferError(error) && error.code === 'ABORT' ? undefined : { cause: error },
					)
				}
				throw error
			}
		}
		return this.#resolveActiveAdapterLabel(initialRequest)
	}

	// Acquires an exclusive writer lease for `provider.adapt()`.
	async #acquireWriter(signal: AbortSignal | undefined): Promise<void> {
		if (
			!this.#gate.writerActive &&
			this.#gate.activeReaders === 0 &&
			this.#gate.waiters.length === 0
		) {
			this.#gate.writerActive = true
			return
		}
		if (signal?.aborted) {
			throw new InferError('The adapter switch was aborted.', {
				code: 'ABORT',
				cause: signal.reason,
			})
		}
		const deferred = Promise.withResolvers<boolean>()
		const waiter = {
			mode: 'write' as const,
			targetKey: undefined,
			requestedInput: undefined,
			localRevision: this.#adapterRevision,
			gateRevision: this.#gate.revision,
			provider: this,
			resolve: deferred.resolve,
			reject: deferred.reject,
		}
		this.#gate.activeWaiters.add(waiter)
		signal?.addEventListener(
			'abort',
			() => {
				if (!this.#gate.activeWaiters.delete(waiter)) return
				const idx = this.#gate.waiters.indexOf(waiter)
				if (idx !== -1) this.#gate.waiters.splice(idx, 1)
				waiter.reject(
					new InferError('The adapter switch was aborted.', {
						code: 'ABORT',
						cause: signal.reason,
					}),
				)
				this.#pumpGate()
			},
			{ once: true },
		)
		this.#gate.waiters.push(waiter)
		this.#pumpGate()
		await deferred.promise
	}

	// Releases one reader lease and advances queued writers or readers.
	#releaseReader(): void {
		if (this.#gate.activeReaders > 0) this.#gate.activeReaders -= 1
		if (this.#gate.activeReaders === 0) {
			this.#gate.readerTargetKey = undefined
			this.#pumpGate()
		}
	}

	// Releases the exclusive writer lease and advances queued writers or readers.
	#releaseWriter(): void {
		this.#gate.writerActive = false
		this.#pumpGate()
	}

	// Advances FIFO waiters on the shared backbone adapter-epoch readers-writer gate without writer starvation.
	#pumpGate(): void {
		if (this.#gate.writerActive) return
		const head = this.#gate.waiters[0]
		if (head === undefined) return
		const activeKey = this.#adapterKey(this.#backbone.adapter)
		if (this.#gate.overridden && activeKey !== this.#gate.overrideKey) {
			this.#gate.overridden = false
			this.#gate.overrideKey = undefined
		}
		if (head.mode === 'write') {
			if (this.#gate.activeReaders > 0) return
			this.#gate.waiters.shift()
			this.#gate.activeWaiters.delete(head)
			this.#gate.writerActive = true
			head.resolve(true)
			return
		}
		const effectiveRestore =
			head.requestedInput === undefined && (this.#gate.overridden || this.#gate.defaultDirty)
		const effectiveKey =
			head.requestedInput !== undefined
				? head.targetKey
				: effectiveRestore
					? this.#adapterKey(this.#gate.defaultAdapter)
					: activeKey
		const needsSwitch =
			effectiveRestore ||
			effectiveKey !== activeKey ||
			head.localRevision !== head.provider.#adapterRevision ||
			head.gateRevision !== this.#gate.revision
		if (needsSwitch) {
			if (this.#gate.activeReaders > 0) return
			this.#gate.waiters.shift()
			this.#gate.activeWaiters.delete(head)
			this.#gate.writerActive = true
			head.resolve(true)
			return
		}
		if (this.#gate.activeReaders > 0 && this.#gate.readerTargetKey !== effectiveKey) return
		for (;;) {
			const next = this.#gate.waiters[0]
			if (next === undefined || next.mode !== 'read') return
			const nextRestore =
				next.requestedInput === undefined && (this.#gate.overridden || this.#gate.defaultDirty)
			const nextKey =
				next.requestedInput !== undefined
					? next.targetKey
					: nextRestore
						? this.#adapterKey(this.#gate.defaultAdapter)
						: activeKey
			if (
				nextRestore ||
				nextKey !== activeKey ||
				next.localRevision !== next.provider.#adapterRevision ||
				next.gateRevision !== this.#gate.revision
			) {
				return
			}
			this.#gate.waiters.shift()
			this.#gate.activeWaiters.delete(next)
			this.#gate.activeReaders += 1
			this.#gate.readerTargetKey = activeKey
			next.resolve(false)
		}
	}

	// Renders the conversation with the format or template, honoring `trust` policy. If `closed` is
	// `true`, the render ends after the last message: the template writes no generation prompt and
	// the format reads `closed`; if `false`, the render opens the reply.
	#renderPrompt(
		messages: readonly Message[],
		format: ChatFormatInterface | undefined,
		settings: ChatFormatOptions,
		think: boolean | undefined,
		tools: ProviderRequest['tools'],
		tokenizer: TokenizerInterface,
		closed: boolean,
	): ChatFormatResult {
		if (format === undefined) {
			return {
				text:
					this.#template?.render(messages, {
						addGenerationPrompt: !closed,
						...(think === undefined ? {} : { enableThinking: think }),
						trust: this.#trust,
					}) ?? '',
				literal: [],
			}
		}
		const chat: ChatFormatOptions = closed ? { ...settings, closed } : settings
		if (this.#trust) {
			return { text: format.render(messages, chat), literal: [] }
		}
		if (format.frame !== undefined) {
			return format.frame(messages, chat)
		}
		// Custom ChatFormatInterface without `frame` fails closed under `trust: false`.
		const denied = this.#resolveDeniedSpecials(tokenizer)
		checkTemplateSpecials(messages, denied, tools === undefined ? {} : { tools })
		return { text: format.render(messages, chat), literal: [] }
	}

	// Renders a run of the conversation's leading messages closed and encodes it without image rows,
	// as the boundary of a prefix snapshot. No messages, and a render that refuses the run, give no
	// rows, which keeps no snapshot rather than failing a turn whose whole conversation renders.
	#renderBoundary(
		messages: readonly Message[],
		format: ChatFormatInterface | undefined,
		settings: ChatFormatOptions,
		think: boolean | undefined,
		tools: ProviderRequest['tools'],
		tokenizer: TokenizerInterface,
	): readonly SequenceEntry[] {
		if (messages.length === 0) return []
		try {
			const framed = this.#renderPrompt(messages, format, settings, think, tools, tokenizer, true)
			return buildImageSequence(tokenizer, framed.text, [], framed.literal)
		} catch {
			return []
		}
	}

	// Runs what a turn does before it binds an adapter or runs a forward, for `stream` and `measure`
	// alike: checks the request, resolves the schema and the reasoning switch, renders the prompt,
	// reads each image's file and header grid, builds and cuts the sequence, and last asks the format
	// for the parser of the reply, which a format may refuse. An image stands in the sequence as rows
	// without values, since its grid alone decides the rows it fills, so the sequence of a prompt
	// without images is the one the turn runs.
	#prepare(
		messages: readonly Message[],
		tools: ProviderRequest['tools'],
		options: InferProviderStreamOptions | undefined,
	): {
		readonly tokenizer: TokenizerInterface
		readonly activeMask: MaskInterface | undefined
		readonly hasSchema: boolean
		readonly think: boolean | undefined
		readonly reasons: boolean
		readonly settings: ChatFormatOptions
		readonly framed: ChatFormatResult
		readonly files: readonly Uint8Array[]
		readonly sequence: readonly SequenceEntry[]
		readonly parser: ChatParserInterface | undefined
	} {
		const chat = this.#format
		const encoder = this.#encoder
		const requestedThink = options?.think ?? this.#think
		checkProviderRequest(messages, tools, chat !== undefined, encoder !== undefined)
		const hasSchema = options?.schema !== undefined
		if (options?.closure !== undefined) {
			if (!hasSchema) {
				throw new InferError('A closure rule requires options.schema.', {
					code: 'ARGUMENT',
					context: { field: 'closure' },
				})
			}
			if (!isClosureRule(options.closure)) {
				throw new InferError('Infer provider received an invalid closure rule.', {
					code: 'ARGUMENT',
					context: { field: 'closure' },
				})
			}
		}
		const { digest, limit, tokenizer } = this.#backbone
		const last = messages.at(-1)
		const prefill = last?.role === 'assistant' && last.content !== ''
		const activeMask = this.#resolveMask(
			options?.schema,
			options?.closure,
			(tools?.length ?? 0) > 0,
			tokenizer,
		)
		const think = requestedThink ?? (hasSchema ? false : undefined)
		const reasons = think === true && !prefill
		if (reasons && hasSchema && !this.#resolveSpecialThink(tokenizer)) {
			throw new InferError(
				`Reasoning beside a schema needs a tokenizer that holds ${JSON.stringify(THINK_CLOSE)} as one special token.`,
				{ code: 'ARGUMENT', context: { think: true } },
			)
		}
		const settings: ChatFormatOptions = {
			...(think === undefined ? {} : { think }),
			...(tools === undefined || tools.length === 0 ? {} : { tools }),
		}
		const framed = this.#renderPrompt(messages, chat, settings, think, tools, tokenizer, false)
		const prepared = { tokenizer, activeMask, hasSchema, think, reasons, settings, framed }
		const cut = this.#truncate ? limit - 1 : undefined
		if (encoder === undefined) {
			const sequence = buildProviderSequence(tokenizer, framed, [], cut)
			return { ...prepared, files: [], sequence, parser: chat?.parse(messages, settings) }
		}
		const files = collectImageFiles(messages)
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
		// A grid over the encoder's limit is refused after every header, as an encode refuses it.
		for (const grid of grids) checkImageTokens(grid, encoder.limit)
		const sequence = buildProviderSequence(
			tokenizer,
			framed,
			grids.map((grid) => ({ grid, values: new Float32Array(0), digest })),
			cut,
		)
		return { ...prepared, files, sequence, parser: chat?.parse(messages, settings) }
	}

	// Encodes the image files a prompt carries, turning an abort during the encodes into the
	// provider's abort.
	async #encode(
		files: readonly Uint8Array[],
		signal: AbortSignal,
	): Promise<readonly ImageEmbedding[]> {
		const encoder = this.#encoder
		if (encoder === undefined || files.length === 0) return []
		try {
			return await encodeImageFiles(files, encoder, signal, this.#decoder)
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
		this.#closureMasks.clear()
		this.#proseMask = undefined
		this.#specials = undefined
		this.#specialThink = undefined
		this.#specialTool = undefined
		this.#thinkCloseResolved = false
		this.#thinkCloseOpen = undefined
		this.#lineBreak = undefined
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
					`The tokenizer cannot encode ${JSON.stringify(THINK_CLOSE)} for reasoning.`,
					{ code: 'ARGUMENT', context: { think: true } },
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
				`The tokenizer cannot encode ${JSON.stringify(THINK_CLOSE)} for reasoning.`,
				{ code: 'ARGUMENT', context: { think: true } },
			)
		}
		this.#thinkCloseResolved = true
		this.#thinkCloseOpen = open
		return open
	}

	// Resolves or caches a compiled SchemaMask for `schema` under `schemaKey`.
	#resolveSchemaMask(
		schema: SchemaDocument,
		schemaKey: string | undefined,
		tokenizer: TokenizerInterface,
	): SchemaMask {
		if (schemaKey === undefined) {
			return new SchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary: this.#backbone.architecture.vocabulary,
				compact: this.#compact,
			})
		}
		const cached = this.#masks.get(schemaKey)
		if (cached !== undefined) {
			this.#masks.delete(schemaKey)
			this.#masks.set(schemaKey, cached)
			return cached
		}
		const built = new SchemaMask({
			grammar: compileSchemaGrammar(schema),
			tokenizer,
			vocabulary: this.#backbone.architecture.vocabulary,
			compact: this.#compact,
		})
		if (this.#masks.size >= PROVIDER_MASK_CACHE) {
			const oldest = this.#masks.keys().next().value
			if (oldest !== undefined) this.#masks.delete(oldest)
		}
		this.#masks.set(schemaKey, built)
		return built
	}

	// Resolves or caches a SchemaMask (optionally wrapped in ClosureMask) or ProseMask for unschematized tool-free calls.
	#resolveMask(
		schema: SchemaDocument | undefined,
		closure: ClosureRule | undefined,
		advertisedTools: boolean,
		tokenizer: TokenizerInterface,
	): MaskInterface | undefined {
		this.#invalidateTokenizer(tokenizer)
		if (schema === undefined) {
			if (!this.#prose || advertisedTools) return undefined
			if (this.#proseMask === undefined) {
				this.#proseMask = new ProseMask({
					tokenizer,
					refused: [...new Set([...tokenizer.specials, ...tokenizer.ends])],
				})
			}
			return this.#proseMask
		}
		const schemaKey = buildSchemaKey(schema)
		const base = this.#resolveSchemaMask(schema, schemaKey, tokenizer)
		if (closure === undefined) return base
		const vocabulary = this.#backbone.architecture.vocabulary
		const ruleKey = buildSchemaKey(closure)
		if (schemaKey === undefined || ruleKey === undefined) {
			return new ClosureMask({ inner: base, tokenizer, rule: closure, vocabulary })
		}
		const closureKey = `${schemaKey}\0${ruleKey}`
		const cachedClosure = this.#closureMasks.get(closureKey)
		if (cachedClosure !== undefined) {
			this.#closureMasks.delete(closureKey)
			this.#closureMasks.set(closureKey, cachedClosure)
			return cachedClosure
		}
		const wrapped = new ClosureMask({ inner: base, tokenizer, rule: closure, vocabulary })
		if (this.#closureMasks.size >= PROVIDER_MASK_CACHE) {
			const oldest = this.#closureMasks.keys().next().value
			if (oldest !== undefined) this.#closureMasks.delete(oldest)
		}
		this.#closureMasks.set(closureKey, wrapped)
		return wrapped
	}

	// Gates the answer behind THINK_CLOSE, bounded where the provider's options yield a limit in the
	// `window` of rows after the prompt; returns undefined for an answer with neither a mask nor a limit.
	#resolveGenerationMask(
		activeMask: MaskInterface | undefined,
		hasSchema: boolean,
		opened: boolean,
		advertised: boolean,
		window: number,
		tokenizer: TokenizerInterface,
	): SpanMask | undefined {
		const open = this.#resolveThinkCloseOpen(tokenizer)
		const bounds = this.#bounds
		if (bounds === undefined) {
			return activeMask === undefined ? undefined : new SpanMask({ inner: activeMask, open })
		}
		const cue = bounds.cue === undefined ? [] : this.#encodeText(bounds.cue, tokenizer)
		const closing = hasSchema ? open : [...open, ...this.#resolveLineBreak(tokenizer)]
		const room = Math.min(this.#limit ?? Number.POSITIVE_INFINITY, window)
		const limit = computeThinkLimit(bounds, room, cue.length + closing.length)
		if (limit === undefined) {
			return activeMask === undefined ? undefined : new SpanMask({ inner: activeMask, open })
		}
		const denied = [...new Set([...tokenizer.specials, ...tokenizer.ends])]
		const tag = findSpecialToken(tokenizer, THINK_OPEN)
		// Beside a schema, a model whose prompt opens no think block opens it itself.
		const refused = denied.filter(
			(id) => !open.includes(id) && (!hasSchema || opened || id !== tag),
		)
		const inner: MaskInterface =
			activeMask ??
			new AnswerMask({
				tokenizer,
				// A tool call opens with its own special tag, so tools leave only the ends and think tags out.
				refused: advertised
					? denied.filter((id) => tokenizer.ends.includes(id) || open.includes(id) || id === tag)
					: denied,
			})
		return new SpanMask({
			inner,
			open,
			refused,
			limit,
			conclusion: limit === 0 ? closing : [...cue, ...closing],
		})
	}

	// Encodes text as ordinary token ids, without the tokenizer's beginning-of-sequence token.
	#encodeText(text: string, tokenizer: TokenizerInterface): readonly number[] {
		return tokenizer.encode(text, { special: false }).slice(tokenizer.encode('').length)
	}

	// Resolves or caches the ids of the line breaks the renderer writes after an empty think block, so
	// a forced closing tag continues as the model's own does. A renderer that writes other text there,
	// or refuses the render, yields none.
	#resolveLineBreak(tokenizer: TokenizerInterface): readonly number[] {
		this.#invalidateTokenizer(tokenizer)
		const cached = this.#lineBreak
		if (cached !== undefined) return cached
		const rendered = attempt(
			() =>
				this.#renderPrompt(
					[{ id: 'break', role: 'user', content: 'Hi' }],
					this.#format,
					{ think: false },
					false,
					undefined,
					tokenizer,
					false,
				).text,
		)
		const text = rendered.success ? rendered.value : ''
		const close = text.lastIndexOf(THINK_CLOSE)
		const tail = close < 0 ? '' : text.slice(close + THINK_CLOSE.length)
		const resolved =
			tail.length > 0 && tail.trim().length === 0 ? this.#encodeText(tail, tokenizer) : []
		this.#lineBreak = resolved
		return resolved
	}

	// Compiles the template option, or the base file's template when the options hold none.
	#compile(options: InferProviderOptions): ChatTemplateInterface {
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
	#buildStopTable(stop: string): Int32Array {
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
	#matchStop(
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
	#holdback(text: string, stops: readonly string[], tables: readonly Int32Array[]): number {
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
	#decodeStep(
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
	#read(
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
	#assemble(
		parser: ChatParserInterface | undefined,
		splitter: ThinkSplitterInterface | undefined,
		text: string,
		usage: NonNullable<ProviderResult['usage']>,
		truncated: boolean | undefined,
		reasoning: ThinkUsage | undefined,
		adapter?: string | readonly string[],
	): InferProviderResult {
		const base =
			parser !== undefined
				? buildProviderResult(
						parser.result.content,
						parser.result.thinking,
						parser.result.calls,
						usage,
						truncated,
					)
				: buildProviderResult(
						splitter === undefined ? text : splitter.content,
						splitter?.thinking ?? '',
						[],
						usage,
						truncated,
					)
		return { ...base, ...pickDefined({ adapter, reasoning }) }
	}
}
