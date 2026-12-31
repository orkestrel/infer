import type { EmitterErrorHandler, EmitterHooks } from '@orkestrel/emitter'
import type { OptionFieldsFor } from '@orkestrel/contract'
import type { JudgeInterface } from '@orkestrel/agent'
import type { EmbedderInterface } from '@orkestrel/vector'
import type { TimeoutInterface } from '@orkestrel/timeout'
import type {
	AdapterInput,
	AdapterInterface,
	BackboneEventMap,
	BackboneFunction,
	BackboneInput,
	BackboneInterface,
	BackbonePoolOptions,
	BackwardInterface,
	BatchSchedulerInterface,
	BatchSchedulerOptions,
	ByteSourceInterface,
	ChatFormatInterface,
	ChatTemplateInterface,
	ChatTemplateOptions,
	CLIPTokenizerInterface,
	ClosureMaskInterface,
	ClosureMaskOptions,
	DiffuserAdapterInput,
	DiffuserContext,
	DiffuserInput,
	DiffuserSource,
	DiffuserTokenizerSource,
	DrafterInput,
	DrafterInterface,
	DraftRound,
	EncoderInput,
	EncoderInterface,
	ExecutorContext,
	ExecutorInterface,
	BatchForwardInterface,
	ForwardFunction,
	ForwardWorkerInterface,
	ForwardWorkerOptions,
	VisionContext,
	GGUFValue,
	GraphicsDeviceOptions,
	GraphicsDiffuserInput,
	GraphicsEncoderInput,
	GraphicsBackwardInput,
	GraphicsDrafterInput,
	GraphicsForwardInput,
	HeadInput,
	HeadInterface,
	HTTPSourceInput,
	CacheSnapshot,
	PeerHandler,
	PeerHandlerOptions,
	PeerOptions,
	SpeculatorOptions,
	KernelBackwardOptions,
	KernelForwardOptions,
	InferEmbedderOptions,
	InferJudgeOptions,
	InferProviderInterface,
	InferProviderOptions,
	MaskState,
	SamplerInterface,
	SamplerOptions,
	SchemaMaskInterface,
	SchemaMaskOptions,
	SectionInput,
	SectionInterface,
	SelectForwardInterface,
	SHA256State,
	SharedBackboneInput,
	SharedWeights,
	SharedWeightsInput,
	SpanMaskInterface,
	SpanMaskOptions,
	ThreadHostInterface,
	WeightLayout,
} from './types.js'
import {
	arrayOf,
	defaultOption,
	isArray,
	isBoolean,
	isFiniteNumber,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	isString,
	keyOf,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptionFields,
	resolveOptions,
} from '@orkestrel/contract'
import { createEmitter } from '@orkestrel/emitter'
import { createTimeout, isTimeoutSignal } from '@orkestrel/timeout'
import { compileKernel } from './compilers.js'
import {
	BACKBONE_LIMIT,
	DIFFUSER_LIMIT,
	DRAFTER_COUNT,
	ENCODER_LIMIT,
	GGUF_KEYS,
	KERNEL_PAGES,
	LLAMA_TENSORS,
	LOAD_PIECES,
	MEMORY_PAGE,
	PEER_SLOTS,
	PIECE_LIMIT,
	SHA256_LIMIT,
	SHA256_PIECE,
	SHA256_START,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	TOKEN_TYPES,
	TOKENIZER_PATTERNS,
	UTF8_ENCODER,
} from './constants.js'
import { InferError } from './errors.js'
import {
	alignOffset,
	buildRangeHeaders,
	checkAdapterBinding,
	checkCacheFormat,
	checkCount,
	checkDrafterBinding,
	checkIsolation,
	checkSectionBinding,
	checkSignal,
	computeDrafterLayout,
	computeMemoryLength,
	computePieces,
	computePrefixStamp,
	computeSharedPoolLayout,
	computeMemoryLayout,
	computeTensorBytes,
	createPassBuffer,
	decodeDraftRound,
	decodeDraftVerdict,
	digestBytes,
	encodeDraftRound,
	extractDrafterTensors,
	finishSHA256,
	listProjectorRegions,
	listProjectorShapes,
	loadDiffuserSource,
	matchesCount,
	mergeDiffuserAdapters,
	planVisionPasses,
	readAdapter,
	readCLIPTokenizerSource,
	readDeviceLimits,
	readDiffuserAdapter,
	readDrafterArchitecture,
	readGGUF,
	readSection,
	readSharedEmbedding,
	writeSharedEmbedding,
	resolvePassBank,
	updateSHA256,
	widenTensor,
	writeDrafterSlices,
	writeDrafterWeights,
	computeProjectorLayout,
	computeTensorCount,
	computeVisionLayout,
	readProjector,
	writeProjectorWeights,
	computeRoundLayout,
	computeWeightLayout,
	readArchitecture,
	readGGUFFile,
	readGGUFHeader,
	readHeadRecord,
	readHeadWeights,
	readMetadataBoolean,
	readMetadataInteger,
	readMetadataIntegers,
	readMetadataString,
	readMetadataStrings,
	renderArchitectureKey,
	renderNumber,
	quoteFaultText,
	renderRangeResponse,
	requestRange,
	requireMetadata,
	resolveGraphicsDevice,
	resolveThreadTimeout,
	verifyGraphicsStartup,
	streamWeights,
	writeWeights,
} from './helpers.js'
import { servePeer } from './handlers.js'
import { parseRangeResponse } from './parsers.js'
import {
	isByteSource,
	isCacheFormat,
	isCLIPTokenizer,
	isDiffuserAdapter,
	isDiffuserTokenizerSource,
	isExpertPager,
	isPositiveNumber,
} from './validators.js'
import { Adapter } from './adapters/Adapter.js'
import { DiffuserAdapter } from './adapters/DiffuserAdapter.js'
import { Backbone } from './backbones/Backbone.js'
import { GraphicsBackward } from './backwards/GraphicsBackward.js'
import { KernelBackward } from './backwards/KernelBackward.js'
import { ChatTemplate } from './chats/ChatTemplate.js'
import { Diffuser } from './diffusers/Diffuser.js'
import { GraphicsDiffuser } from './diffusers/GraphicsDiffuser.js'
import { Drafter } from './drafters/Drafter.js'
import { GraphicsDrafter } from './drafters/GraphicsDrafter.js'
import { Encoder } from './encoders/Encoder.js'
import { GraphicsEncoder } from './encoders/GraphicsEncoder.js'
import { SerialExecutor } from './executors/SerialExecutor.js'
import { ThreadExecutor } from './executors/ThreadExecutor.js'
import { Qwen35Format } from './formats/Qwen35Format.js'
import { ForwardWorker } from './forwards/ForwardWorker.js'
import { GraphicsForward } from './forwards/GraphicsForward.js'
import { KernelForward } from './forwards/KernelForward.js'
import { Head } from './heads/Head.js'
import { InferEmbedder } from './embedders/InferEmbedder.js'
import { InferJudge } from './judges/InferJudge.js'
import { ClosureMask } from './masks/ClosureMask.js'
import { SchemaMask } from './masks/SchemaMask.js'
import { SpanMask } from './masks/SpanMask.js'
import { Peer } from './peers/Peer.js'
import { BackbonePool } from './pools/BackbonePool.js'
import { InferProvider } from './providers/InferProvider.js'
import { Sampler } from './samplers/Sampler.js'
import { BatchScheduler } from './schedulers/BatchScheduler.js'
import { Section } from './sections/Section.js'
import { Speculator } from './speculators/Speculator.js'
import { HTTPSource } from './sources/HTTPSource.js'
import { CLIPTokenizer } from './tokenizers/CLIPTokenizer.js'
import { Tokenizer } from './tokenizers/Tokenizer.js'

/**
 * Creates the tokenizer a GGUF base file's `tokenizer.ggml.*` metadata defines.
 *
 * @remarks
 * Base metadata is foreign, so only the tokenizer keys are read: `tokenizer.ggml.model` is `gpt2`,
 * `tokenizer.ggml.pre` names an entry of `TOKENIZER_PATTERNS`, `tokenizer.ggml.tokens` and
 * `tokenizer.ggml.merges` are string arrays, and `tokenizer.ggml.token_type`, when present, is an
 * integer array; absent, every token is `normal`. When `tokenizer.ggml.add_bos_token` is `true`, the
 * `tokenizer.ggml.bos_token_id` is prepended to every encoding. The `begin`, `end`, `turn`,
 * `message`, and `template` keys of `GGUF_KEYS`, each when present, give the tokenizer's `begin`,
 * its `end`, the end-of-turn and end-of-message ids its `ends` holds, and its `template`. Thrown with
 * the `FORMAT` code when a key is missing, holds another encoding or an unread value, or the
 * vocabulary fails `checkVocabulary`.
 *
 * @param metadata - The base file's metadata
 * @returns The tokenizer
 *
 * @example
 * ```ts
 * const tokenizer = createTokenizer((await readGGUF(source)).metadata)
 * tokenizer.decode(tokenizer.encode('Hello')) // 'Hello'
 * ```
 */
export function createTokenizer(metadata: ReadonlyMap<string, GGUFValue>): Tokenizer {
	const model = requireMetadata(readMetadataString(metadata, GGUF_KEYS.model), GGUF_KEYS.model)
	if (model !== 'gpt2') {
		throw new InferError(
			`The tokenizer model is ${quoteFaultText(model)}; the runtime reads the byte-level BPE model "gpt2".`,
			{ code: 'FORMAT', context: { key: GGUF_KEYS.model } },
		)
	}
	const pre = requireMetadata(readMetadataString(metadata, GGUF_KEYS.pre), GGUF_KEYS.pre)
	if (!keyOf(TOKENIZER_PATTERNS)(pre)) {
		throw new InferError(
			`The pre-tokenizer is ${quoteFaultText(pre)}; the runtime reads ${Object.keys(
				TOKENIZER_PATTERNS,
			)
				.map((name) => JSON.stringify(name))
				.join(', ')}.`,
			{ code: 'FORMAT', context: { key: GGUF_KEYS.pre } },
		)
	}
	const tokens = requireMetadata(readMetadataStrings(metadata, GGUF_KEYS.tokens), GGUF_KEYS.tokens)
	const types =
		readMetadataIntegers(metadata, GGUF_KEYS.types) ?? tokens.map(() => TOKEN_TYPES.normal)
	const merges = requireMetadata(readMetadataStrings(metadata, GGUF_KEYS.merges), GGUF_KEYS.merges)
	const prepend = readMetadataBoolean(metadata, GGUF_KEYS.prepend) === true
	const begin = prepend
		? requireMetadata(readMetadataInteger(metadata, GGUF_KEYS.begin), GGUF_KEYS.begin)
		: readMetadataInteger(metadata, GGUF_KEYS.begin)
	const ends = [GGUF_KEYS.turn, GGUF_KEYS.message].flatMap(
		(key) => readMetadataInteger(metadata, key) ?? [],
	)
	return new Tokenizer({
		tokens,
		types,
		merges,
		patterns: TOKENIZER_PATTERNS[pre],
		begin,
		prepend,
		end: readMetadataInteger(metadata, GGUF_KEYS.end),
		ends,
		template: readMetadataString(metadata, GGUF_KEYS.template),
	})
}

/**
 * Creates an executor that runs the forward's kernels on the calling thread alone.
 *
 * @example
 * ```ts
 * const executor = createSerialExecutor()
 * executor.shared // false
 * ```
 */
export function createSerialExecutor(): ExecutorInterface {
	return new SerialExecutor()
}

/**
 * Creates an executor that runs the forward's kernels across a thread host's workers, and owns that
 * host.
 *
 * @remarks
 * Throws with the `HOST` code where the host withholds `SharedArrayBuffer`.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * executor.shared // true
 * ```
 */
export function createThreadExecutor(host: ThreadHostInterface): ExecutorInterface {
	return new ThreadExecutor(host)
}

/**
 * Creates the status buffer a thread host shares with its workers, zeroed, holding every slot of
 * `THREAD_STATUS_SLOTS` and the text region that follows `text`.
 *
 * @remarks
 * Needs `SharedArrayBuffer`, so a browser host calls it only after it confirms the page is
 * `crossOriginIsolated`. The text region holds `THREAD_FAULT_LIMIT + 1` UTF-16 code units of a
 * failed worker's error name, then as many of its message, in `THREAD_FAULT_LIMIT + 1` slots.
 *
 * @example
 * ```ts
 * const status = createThreadStatus()
 * Atomics.load(status, THREAD_STATUS_SLOTS.fault) // 0
 * ```
 */
export function createThreadStatus(): Int32Array<SharedArrayBuffer> {
	return new Int32Array(
		new SharedArrayBuffer(
			(THREAD_STATUS_SLOTS.text + THREAD_FAULT_LIMIT + 1) * Int32Array.BYTES_PER_ELEMENT,
		),
	)
}

/**
 * Creates the deadline that bounds a thread host's start, unarmed, linked to the caller's signal.
 *
 * @remarks
 * The deadline is a `TimeoutInterface` of `@orkestrel/timeout`: its signal aborts when `ms`
 * milliseconds pass after `start`, and the caller's abort clears it instead, so the host reads the
 * caller's abort from the caller's own signal. Thrown with the `ARGUMENT` code when `ms` is not a
 * positive integer no larger than `MAX_TIMEOUT_MS` or the signal is not a native `AbortSignal`, and
 * with the `ABORT` code, carrying the signal's reason, when the signal has already aborted. Every
 * refusal comes before the deadline exists.
 *
 * @param ms - The start bound, in milliseconds
 * @param signal - The caller's signal, or undefined when the start cannot be cancelled
 * @returns The unarmed deadline
 *
 * @example
 * ```ts
 * const deadline = createThreadDeadline(250, undefined)
 * deadline.start()
 * deadline.expired // false until 250 ms pass
 * ```
 */
export function createThreadDeadline(
	ms: number,
	signal: AbortSignal | undefined,
): TimeoutInterface {
	const bound = resolveThreadTimeout(ms)
	if (signal !== undefined && !isTimeoutSignal(signal)) {
		throw new InferError('The thread start needs a native AbortSignal as its signal.', {
			code: 'ARGUMENT',
		})
	}
	checkSignal(signal, 'The thread start')
	return createTimeout(signal === undefined ? { ms: bound } : { ms: bound, signal })
}

/**
 * Creates a backbone by loading a Llama or a Qwen3.5 base file onto an executor, which the backbone
 * then owns.
 *
 * @remarks
 * Reads the whole file through the source, digests it, reads its architecture and tokenizer, lays
 * every block's weights, each matrix in its file's format, into a memory sized by
 * `computeWeightLayout` and the `computeRoundLayout` region after it, shared when `input.shared` is
 * `true`, which defaults to the executor's `shared`, compiles the kernel for that sharing and the
 * mode, and starts the executor. Refuses `input.shared` of `false` over an executor whose `shared`
 * is `true` with the `ARGUMENT` code, and a shared memory on a host that withholds
 * `SharedArrayBuffer` with the `HOST` code.
 *
 * A file of fewer than `SHA256_LIMIT` bytes loads whole and digests through `digestBytes`. A longer
 * one loads through `streamWeights`, so the load never holds the file beside the memory it fills. The
 * adapter and patch bindings are checked against the digest before the executor starts. The memory holds every
 * block, so one backbone embeds at every depth from 1 to `architecture.layers`. Rejects with the
 * `ARGUMENT` code for a `limit` or `slots` that is not a positive integer or whose memory exceeds
 * one WebAssembly memory of `KERNEL_PAGES` pages, or a `prefixes` that is not a non-negative
 * integer, the `ABORT` code when the signal aborts, the `FORMAT` code for a file that is not a
 * Llama or Qwen3.5 base the forward reads or that exceeds that memory at a limit of 1, the
 * `SOURCE` code for a read the source refuses, and the `HOST` code where a file of fewer than
 * `SHA256_LIMIT` bytes loads on a host that withholds `crypto.subtle`; each of those leaves the
 * executor unstarted. When the executor's start fails, it destroys the executor and rejects with
 * the start's failure.
 *
 * With a `forward` function, it creates the backbone's forward seam over the context and the weights
 * once the executor has started, passing the load's signal; when that creation or the backbone's
 * construction rejects, it destroys any created forward and the executor and rejects with that failure.
 * Without one, the backbone runs a `KernelForward` over the executor.
 *
 * A forward that runs on a graphics device and reads no kernel memory after its creation, as
 * `createGraphicsForward` creates, leaves the loaded memory unread: its weights, its cache, and its
 * activations. The load then destroys `input.executor`, which the backbone owns, and keeps no
 * reference to that memory, so the host can reclaim it. The backbone's `destroy` calls the
 * executor's `destroy` again, which does nothing. A caller that reuses that executor meets the
 * `DESTROYED` code; run a CPU engine beside such a backbone over an executor of its own, started on
 * the context `forward` receives. A qwen35 base keeps a compact copy of its token embedding alone,
 * which a draft file that shares the embedding reads from the CPU or from another device; a base of
 * any other family keeps no weights in CPU memory. The memory still exists at its full size during
 * the load. `createSharedBackbone` and a `Backbone` constructed directly release no executor and
 * no memory before their `destroy`.
 *
 * The file is read in order, in pieces of a power-of-two length, at most `LOAD_PIECES` of them as
 * that constant states, and each read starts on a piece boundary of a cached source whose pieces are
 * a power of two long. After each piece the load emits `load` with the bytes read so far and the file's size, to the
 * `on` hooks alone, through an emitter of its own that routes a listener's throw to `error`; the last
 * piece's event reports the size, and a file of 0 bytes reports one event of 0 bytes. The load hands
 * `forward` a `progress` callback that emits `upload` through the same emitter, so a graphics forward
 * that passes it on reports the bytes the device has taken. The backbone it returns takes the same
 * `on` and `error`.
 *
 * Nothing is built per layer before two checks pass. A header holding fewer tensors than
 * `computeTensorCount` gives for its family's `block_count` refuses with the `FORMAT` code, naming
 * the declared count. Then the memory is counted in bytes before any of it exists: first the
 * regions `computeMemoryLength` derives from the shape and the limit, then the weights
 * `computeWeightLayout` places from the tensor records. A malformed layer count costs no more than
 * the file's own header, and a base whose bytes pass one memory is refused before anything is built.
 *
 * A base that stores its own output projection, `output.weight`, loads and embeds; its backbone's
 * `predict` refuses with the `FORMAT` code, because the forward projects through the embedding.
 *
 * @param source - The base file's bytes
 * @param input - The executor, which has not started, the kernel mode, the state limit, the load's
 * signal, the function that creates the forward seam, the event hooks and their error handler, and
 * the most cache slots and prefix snapshots the backbone keeps
 * @returns The loaded backbone
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(new MemorySource(bytes), {
 * 	executor: createSerialExecutor(),
 * 	strict: true,
 * })
 * backbone.architecture.layers // 30, for SmolLM2-135M
 * ```
 */
export async function createBackbone(
	source: ByteSourceInterface,
	input: BackboneInput,
): Promise<BackboneInterface> {
	const resolved = resolveOptions(
		input,
		{
			executor: requiredOption(
				(value): value is ExecutorInterface =>
					isObject(value) &&
					'shared' in value &&
					'start' in value &&
					'multiply' in value &&
					'destroy' in value,
			),
			shared: optionalOption(isBoolean),
			strict: defaultOption(isBoolean, false),
			limit: defaultOption(isNumber, BACKBONE_LIMIT),
			signal: optionalOption(isTimeoutSignal),
			forward: optionalOption((value): value is ForwardFunction => isFunction(value)),
			on: optionalOption((value): value is EmitterHooks<BackboneEventMap> => isRecord(value)),
			error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
			slots: optionalOption(isNumber),
			prefixes: optionalOption(isNumber),
			bindings: optionalOption(isNumber),
			budget: optionalOption(isNumber),
			adapter: optionalOption(
				(value): value is AdapterInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'scale' in value &&
					'pairs' in value,
			),
			patch: optionalOption(
				(value): value is SectionInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'entries' in value &&
					'entry' in value,
			),
			pager: optionalOption(isExpertPager),
		} satisfies OptionFieldsFor<BackboneInput>,
		{
			door: 'createBackbone',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createBackbone')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.limit, 'A backbone', 'limit')
				if (candidate.slots !== undefined) checkCount(candidate.slots, 'A backbone', 'slots')
				if (candidate.bindings !== undefined)
					checkCount(candidate.bindings, 'A backbone', 'bindings')
				if (candidate.budget !== undefined) checkCount(candidate.budget, 'A backbone', 'budget')
				if (candidate.prefixes !== undefined && !matchesCount(candidate.prefixes, 0)) {
					throw new InferError(
						`A backbone needs a non-negative integer prefixes; ${renderNumber(candidate.prefixes)} is not one.`,
						{ code: 'ARGUMENT', context: { prefixes: candidate.prefixes } },
					)
				}
				if (candidate.adapter !== undefined && !isFiniteNumber(candidate.adapter.scale)) {
					throw new InferError(
						`A backbone adapter needs a finite scale; it received ${renderNumber(candidate.adapter.scale)}.`,
						{ code: 'ARGUMENT', context: { scale: candidate.adapter.scale } },
					)
				}
				const shared = candidate.shared ?? candidate.executor.shared
				if (!shared && candidate.executor.shared) {
					throw new InferError(
						'A backbone on an executor of shared threads needs a shared memory.',
						{
							code: 'ARGUMENT',
							context: { shared },
						},
					)
				}
			},
		},
	)
	const { executor, strict, limit, signal, adapter, patch } = resolved
	const shared = resolved.shared ?? executor.shared
	if (shared && typeof SharedArrayBuffer !== 'function') {
		throw new InferError('The host withholds SharedArrayBuffer, which a shared memory needs.', {
			code: 'HOST',
			context: { capability: 'SharedArrayBuffer' },
		})
	}
	checkSignal(signal, 'The backbone load')
	const { size } = source
	const emitter = createEmitter<BackboneEventMap>(
		pickDefined({ on: resolved.on, error: resolved.error }),
	)
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const pieces: ReadonlyArray<readonly [number, number]> =
		size === 0 ? [[0, 0]] : computePieces(0, size, piece)
	const streamed = size >= SHA256_LIMIT
	const bytes = new Uint8Array(streamed ? 0 : size)
	for (const [offset, length] of streamed ? [] : pieces) {
		bytes.set(await source.read(offset, length, signal), offset)
		emitter.emit('load', offset + length, size)
	}
	const whole = streamed ? undefined : await digestBytes(bytes)
	checkSignal(signal, 'The backbone load')
	const header = streamed ? await readGGUF(source, signal) : readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	if (whole !== undefined) {
		if (adapter !== undefined) checkAdapterBinding(adapter, architecture, whole)
		if (patch !== undefined) checkSectionBinding(patch, architecture, whole)
	}
	const { family, layers } = architecture
	const tokenizer = createTokenizer(header.metadata)
	const count = computeTensorCount(architecture, true)
	if (header.tensors.length < count) {
		throw new InferError(
			`The base declares ${layers} layers in ${renderArchitectureKey(family, 'layers')}, which need at least ${count} tensors; its header holds ${header.tensors.length}.`,
			{ code: 'FORMAT', context: { layers, needed: count, tensors: header.tensors.length } },
		)
	}
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = 4 * computeMemoryLength(architecture, limit)
	const weights =
		regions > most ? undefined : computeWeightLayout(architecture, limit, header.tensors)
	const length =
		weights === undefined ? regions : computeRoundLayout(architecture, weights.length).length
	const pages = Math.ceil(length / MEMORY_PAGE)
	if (weights === undefined || pages > KERNEL_PAGES) {
		const floor = 4 * computeMemoryLength(architecture, 1)
		const least =
			floor > most
				? floor
				: computeRoundLayout(
						architecture,
						computeWeightLayout(architecture, 1, header.tensors).length,
					).length
		throw new InferError(
			`The base at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: least > most ? 'FORMAT' : 'ARGUMENT', context: { limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared })
	if (whole !== undefined) writeWeights(memory, bytes, header, weights)
	const digest =
		whole ??
		(await streamWeights({
			source,
			pieces,
			header,
			weights,
			memory,
			progress: (loaded) => emitter.emit('load', loaded, size),
			...pickDefined({ signal }),
		}))
	if (whole === undefined) {
		if (adapter !== undefined) checkAdapterBinding(adapter, architecture, digest)
		if (patch !== undefined) checkSectionBinding(patch, architecture, digest)
	}
	const module = compileKernel(strict, shared)
	const context: ExecutorContext = {
		memory,
		strict,
		architecture,
		limit,
		...pickDefined({ module }),
	}
	try {
		await executor.start(context, signal)
		const forward = await resolved.forward?.(
			{
				context,
				weights,
				...pickDefined({ adapter, patch }),
			},
			signal,
			(sent, total) => emitter.emit('upload', sent, total),
		)
		try {
			const output = LLAMA_TENSORS['lm_head.weight']
			const tied = !header.tensors.some((tensor) => tensor.name === output)
			const bound: ExecutorContext = { ...context }
			const resident = forward === undefined ? undefined : readSharedEmbedding(forward)
			if (resident?.graphics !== undefined && resident.context === undefined) {
				// The device holds every weight and cache row. The handle bound to the backbone's own context
				// tells it to keep no reference to the memory, and holds what outlives it: for a qwen35
				// base, the embedding rows an inline drafter reads, behind one row's workspace.
				const { embedding } = weights
				if (family === 'qwen35') {
					const { delta: _delta, predictors: _predictors, ...shape } = architecture
					const compact = { ...shape, layers: 1 }
					const start = computeMemoryLayout(compact, 1).weights
					const span = computeTensorBytes({
						name: 'token_embd.weight',
						dimensions: [architecture.dimension, embedding.rows],
						format: embedding.format,
						offset: embedding.offset,
					})
					const least = Math.ceil((start + span) / MEMORY_PAGE)
					const kept = new WebAssembly.Memory({ initial: least, maximum: least, shared })
					new Uint8Array(kept.buffer).set(
						new Uint8Array(memory.buffer, embedding.offset, span),
						start,
					)
					writeSharedEmbedding(bound, {
						embedding: { ...embedding, offset: start },
						context: {
							memory: kept,
							strict,
							architecture: compact,
							limit: 1,
							...pickDefined({ module }),
						},
						check: resident.check,
					})
				} else {
					writeSharedEmbedding(bound, { embedding, check: resident.check })
				}
				await executor.destroy()
			}
			return new Backbone({
				context: bound,
				weights,
				executor,
				digest,
				tokenizer,
				tied,
				...pickDefined({
					adapter,
					patch,
					forward,
					on: resolved.on,
					error: resolved.error,
					slots: resolved.slots,
					prefixes: resolved.prefixes,
					bindings: resolved.bindings,
					budget: resolved.budget,
					pager: resolved.pager,
				}),
			})
		} catch (error) {
			try {
				await forward?.destroy()
			} catch {
				// Keep the construction failure as createBackbone's rejection.
			}
			throw error
		}
	} catch (error) {
		try {
			await executor.destroy()
		} catch {
			// Keep the original failure as createBackbone's rejection.
		}
		throw error
	}
}

/**
 * Creates a pool of backbones over one base, loading its first backbone through the options'
 * `create`.
 *
 * @remarks
 * Refuses a `size` that is no positive integer with the `ARGUMENT` code before it loads anything.
 * A failure of the first `create` rejects with that failure. The pool then creates each later
 * backbone when a call finds none idle, as `BackbonePool` states.
 *
 * @param options - The function that creates each backbone, and the most backbones the pool holds
 * @returns The pool, holding its first backbone
 *
 * @example
 * ```ts
 * const pool = await createBackbonePool({ create: () => createBackbone(source, input), size: 2 })
 * const provider = createInferProvider({ backbone: pool, sampler: { seed: 7 } })
 * ```
 */
export async function createBackbonePool(options: BackbonePoolOptions): Promise<BackboneInterface> {
	const resolved = resolveOptions(
		options,
		{
			create: requiredOption((value): value is BackboneFunction => isFunction(value)),
			size: requiredOption(isNumber),
		} satisfies OptionFieldsFor<BackbonePoolOptions>,
		{
			door: 'createBackbonePool',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createBackbonePool')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.size, 'A backbone pool', 'size')
			},
		},
	)
	return new BackbonePool(await resolved.create(0), resolved)
}

/**
 * Creates the CPU half of the forward seam over a started executor's context and a base's weights.
 *
 * @remarks
 * The forward runs its mixers and multiplies through `executor`, which stays the caller's to destroy.
 * A backbone constructs one by default; pass one through `BackboneOptions.forward`, or create one
 * from `BackboneInput.forward`'s options and the executor the caller holds.
 *
 * @param options - The context the executor started on, where the base's weights sit in its memory,
 * and the started executor
 * @returns The forward
 *
 * @example
 * ```ts
 * const forward = createKernelForward({ context, weights, executor })
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * logits.length === context.architecture.vocabulary // true
 * ```
 */
export function createKernelForward(options: KernelForwardOptions): BatchForwardInterface {
	return new KernelForward(options)
}

/**
 * Creates a CPU backward engine over a started executor's context and a base's frozen weights.
 *
 * @param options - The started executor's context, base weight layout, executor, and optional base digest
 * @returns The backward engine
 *
 * @example
 * ```ts
 * const backward = createKernelBackward({ context, weights, executor })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * ```
 */
export function createKernelBackward(options: KernelBackwardOptions): BackwardInterface {
	return new KernelBackward(options)
}

/**
 * Creates an encoder by reading a projector file into a memory of its own and starting its executor
 * on that memory.
 *
 * @remarks
 * Reads the whole file through the source, digests it, reads its projector as `readProjector`
 * states, lays its weights out as `computeProjectorLayout` places them after the activations
 * `computeVisionLayout` places for the limit, writes them into a WebAssembly memory sized for that
 * layout, shared when the executor's `shared` is `true`, compiles the kernel for the mode, and starts
 * the executor on the vision context. The memory and the executor are the encoder's alone, so pass
 * an executor no backbone holds. Rejects with the `ARGUMENT` code for a limit that is not a positive
 * integer and for one whose layout passes `KERNEL_PAGES` pages, with the `FORMAT` code for a file
 * `readProjector` or `computeProjectorLayout` refuses, and with the `ABORT` code when the signal
 * aborts; an executor whose start fails is destroyed.
 *
 * @param source - The projector file's bytes
 * @param input - The executor, not yet started, the kernel mode, the token limit, and the signal.
 * Default `strict`: `false`; default `limit`: `ENCODER_LIMIT`
 * @returns The encoder, loaded and started
 *
 * @example
 * ```ts
 * const encoder = await createEncoder(new MemorySource(bytes), { executor: createSerialExecutor() })
 * const embedding = await encoder.encode(image)
 * ```
 */
export async function createEncoder(
	source: ByteSourceInterface,
	input: EncoderInput,
): Promise<EncoderInterface> {
	const resolved = resolveOptions(
		input,
		{
			executor: requiredOption(
				(value): value is ExecutorInterface =>
					isObject(value) &&
					'shared' in value &&
					'start' in value &&
					'multiply' in value &&
					'destroy' in value,
			),
			strict: defaultOption(isBoolean, false),
			limit: defaultOption(isNumber, ENCODER_LIMIT),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<EncoderInput>,
		{
			door: 'createEncoder',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createEncoder')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.limit, 'An encoder', 'limit')
			},
		},
	)
	const { executor, strict, limit, signal } = resolved
	checkSignal(signal, 'The encoder load')
	const [bytes, digest, header] = await readGGUFFile(source, 'The encoder load', signal)
	const projector = readProjector(header.metadata)
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = computeVisionLayout(projector, limit).weights
	const weights =
		regions > most ? undefined : computeProjectorLayout(projector, limit, header.tensors)
	const pages = Math.ceil((weights?.length ?? regions) / MEMORY_PAGE)
	if (weights === undefined || pages > KERNEL_PAGES) {
		throw new InferError(
			`The projector at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: 'ARGUMENT', context: { limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: executor.shared })
	writeProjectorWeights(memory, bytes, header, weights)
	const module = compileKernel(strict, executor.shared)
	const context: VisionContext = {
		memory,
		strict,
		projector,
		limit,
		...pickDefined({ module }),
	}
	try {
		await executor.start(context, signal)
	} catch (error) {
		await executor.destroy()
		throw error
	}
	return new Encoder({ context, weights, executor, digest })
}

/**
 * Creates a WebGPU vision encoder by streaming a projector file's tensors directly into GPU weight
 * buffers on a device it borrows or requests, without staging the file in a WebAssembly memory.
 *
 * @remarks
 * Reads the GGUF header through `readGGUF`, lays out the projector's weights as
 * `computeProjectorLayout` places them for `limit`, digests the file in streaming `SHA256_PIECE`
 * chunks, and acquires `input.device` or requests one through `resolveGraphicsDevice`. Each tensor
 * is read through positioned source reads and written directly to its GPU weight bank buffer (keeping
 * native `BF16` linear matrices unexpanded and widening `F16` and non-matrix tensors to `F32`)
 * while extracting the `F32` position table for CPU patch interpolation, then warms all programs
 * inside `verifyGraphicsStartup`. Rejects with the `ARGUMENT` code for a `limit` that is no
 * positive integer, the `FORMAT` code for a file that is no projector the encoder reads, the `HOST`
 * code where neither `input.device` nor `globalThis.navigator?.gpu` exists, the `DEVICE` code when
 * no adapter or device serves the request or the upload fails, and the `ABORT` code when the signal
 * aborts. A device it requested is destroyed on any startup failure and by the encoder's `destroy`;
 * a borrowed device stays alive.
 *
 * @param source - The projector file's bytes
 * @param input - The kernel mode, the most image tokens one encode reads, the signal, and the device
 * options. Default `limit`: `ENCODER_LIMIT`
 * @returns The encoder, owning its device unless `input.device` was supplied
 *
 * @example
 * ```ts
 * const encoder = await createGraphicsEncoder(new MemorySource(bytes), { limit: 1024 })
 * const embedding = await encoder.encode(image)
 * ```
 */
export async function createGraphicsEncoder(
	source: ByteSourceInterface,
	input: GraphicsEncoderInput = {},
): Promise<GraphicsEncoder> {
	const resolved = resolveOptions(
		input,
		{
			strict: defaultOption(isBoolean, false),
			limit: defaultOption(isNumber, ENCODER_LIMIT),
			signal: optionalOption(isTimeoutSignal),
			device: optionalOption(
				(value): value is GPUDevice =>
					isObject(value) && 'queue' in value && 'pushErrorScope' in value,
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<GraphicsDeviceOptions['languages']> =>
					isArray(value) || isObject(value),
			),
		} satisfies OptionFieldsFor<GraphicsEncoderInput>,
		{
			door: 'createGraphicsEncoder',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createGraphicsEncoder')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.limit, 'A graphics encoder', 'limit')
			},
		},
	)
	const { strict, limit, signal } = resolved
	checkSignal(signal, 'The graphics encoder load')
	const header = await readGGUF(source, signal)
	checkSignal(signal, 'The graphics encoder load')
	const projector = readProjector(header.metadata)
	const weights = computeProjectorLayout(projector, limit, header.tensors)
	const hashState = await computePieces(0, source.size, SHA256_PIECE).reduce<Promise<SHA256State>>(
		async (pending, [start, length]) => {
			const previous = await pending
			checkSignal(signal, 'The graphics encoder load')
			const chunk = await source.read(start, length, signal)
			checkSignal(signal, 'The graphics encoder load')
			return updateSHA256(previous, chunk)
		},
		Promise.resolve(SHA256_START),
	)
	const digest = finishSHA256(hashState)
	const [device, owned, languages] = await resolveGraphicsDevice(
		resolved,
		'The graphics encoder',
		signal,
	)
	return verifyGraphicsStartup(
		device,
		owned,
		'The graphics encoder',
		async () => {
			const limits = readDeviceLimits(device.limits)
			const representative = planVisionPasses({
				projector,
				weights,
				limit,
				columns: projector.merge,
				rows: projector.merge,
				limits,
			})
			const weightBuffers = representative.banks.map((bank) =>
				createPassBuffer(device, alignOffset(bank.end - bank.start, 4)),
			)
			try {
				const named = new Map(header.tensors.map((tensor) => [tensor.name, tensor]))
				const shapes = listProjectorShapes(projector)
				const regions = listProjectorRegions(weights)
				const chunkLimit = 64 * 1024 * 1024
				const uploaded = await shapes.reduce<
					Promise<{ readonly position: Float32Array | undefined; readonly queued: number }>
				>(
					async (pending, [name], index) => {
						const state = await pending
						checkSignal(signal, 'The graphics encoder load')
						const tensor = named.get(name)
						const region = regions[index]
						if (tensor === undefined || region === undefined) {
							throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
								code: 'FORMAT',
								context: { name },
							})
						}
						const raw = await source.read(
							header.offset + tensor.offset,
							computeTensorBytes(tensor),
							signal,
						)
						checkSignal(signal, 'The graphics encoder load')
						const keepRaw =
							tensor.format === 'F32' || (tensor.format === 'BF16' && region.format === 'BF16')
						const widened = keepRaw ? undefined : widenTensor(raw, tensor.format)
						const payload =
							widened === undefined
								? raw
								: new Uint8Array(widened.buffer, widened.byteOffset, widened.byteLength)
						const nextPosition =
							name === 'v.position_embd.weight'
								? (widened ??
									new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice())
								: state.position
						const [localOffset, bankBuffer] = resolvePassBank(representative.banks, region.offset)
						const gpuBuffer = weightBuffers[bankBuffer - 1]
						if (gpuBuffer !== undefined) {
							for (let pos = 0; pos < payload.byteLength; pos += chunkLimit) {
								const len = Math.min(chunkLimit, payload.byteLength - pos)
								if (len % 4 === 0) {
									device.queue.writeBuffer(gpuBuffer, localOffset + pos, payload, pos, len)
								} else {
									const aligned = alignOffset(len, 4)
									const tail = new Uint8Array(aligned)
									tail.set(payload.subarray(pos, pos + len))
									device.queue.writeBuffer(gpuBuffer, localOffset + pos, tail)
								}
							}
						}
						const nextQueued = state.queued + payload.byteLength
						if (nextQueued >= chunkLimit) {
							await device.queue.onSubmittedWorkDone()
							return { position: nextPosition, queued: 0 }
						}
						return { position: nextPosition, queued: nextQueued }
					},
					Promise.resolve({ position: undefined, queued: 0 }),
				)
				if (uploaded.position === undefined) {
					throw new InferError('The file lacks the tensor "v.position_embd.weight".', {
						code: 'FORMAT',
						context: { name: 'v.position_embd.weight' },
					})
				}
				const context: VisionContext = {
					memory: new WebAssembly.Memory({ initial: 0, maximum: 0 }),
					strict,
					projector,
					limit,
				}
				const encoder = new GraphicsEncoder(device, {
					context,
					weights,
					digest,
					buffers: weightBuffers,
					position: uploaded.position,
					owned,
					...pickDefined({
						features: resolved.features,
						languages,
					}),
				})
				await encoder.warmup()
				return encoder
			} catch (cause) {
				for (const buffer of weightBuffers) buffer.destroy()
				throw cause
			}
		},
		signal,
	)
}

/**
 * Creates the worker side of a forward seam over a message port, which answers the port forward
 * on the port's other end.
 *
 * @remarks
 * The worker waits for its `ForwardSetup`, starts the rung it names, and answers `{ ready: true }`
 * or `{ error }`, as `ForwardWorker` states. `options.host` creates the thread host of the threaded
 * kernel rung, so each environment plugs in its own host.
 *
 * @param options - The port and the factory of the thread host
 * @returns The forward worker
 *
 * @example
 * ```ts
 * const worker = createForwardWorker({ port: self, host: createWebThreadHost })
 * ```
 */
export function createForwardWorker(options: ForwardWorkerOptions): ForwardWorkerInterface {
	return new ForwardWorker(options)
}

/**
 * Creates a drafter by reading a draft file into a memory of its own, bound to the backbone it
 * proposes for, and starting its executor on that memory.
 *
 * @remarks
 * Reads the whole file through the source, digests it, reads its shape as `readDrafterArchitecture`
 * states, refuses a shape `checkDrafterBinding` refuses against the backbone's, lays its weights out
 * as `computeDrafterLayout` places them for the backbone's `limit`, writes them into a WebAssembly
 * memory sized for that layout, shared when the executor's `shared` is `true`, compiles the kernel
 * for the backbone's mode, and starts the executor. The memory and the executor are the drafter's
 * alone, so pass an executor no backbone holds. Rejects with the `ARGUMENT` code for a `count` that is
 * no positive integer and for a layout that passes `KERNEL_PAGES` pages, with the `BINDING` code for
 * a shape that does not fit the backbone, with the `FORMAT` code for a file that is no draft file the
 * forward reads, and with the `ABORT` code when the signal aborts; each leaves the executor
 * unstarted. An executor whose start fails is destroyed.
 *
 * @param source - The draft file's bytes
 * @param input - The backbone, the executor, not yet started, the tokens each proposal holds, and the
 * signal. Default `count`: `DRAFTER_COUNT`
 * @returns The drafter, loaded and started
 *
 * @example
 * ```ts
 * const drafter = await createDrafter(new MemorySource(bytes), {
 * 	backbone,
 * 	executor: createSerialExecutor(),
 * })
 * const tokens = await Array.fromAsync(backbone.generate(prompt, { drafter, limit: 8 }))
 * ```
 */
export async function createDrafter(
	source: ByteSourceInterface,
	input: DrafterInput,
): Promise<DrafterInterface> {
	const resolved = resolveOptions(
		input,
		{
			backbone: requiredOption(
				(value): value is BackboneInterface =>
					isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
			),
			executor: requiredOption(
				(value): value is ExecutorInterface =>
					isObject(value) &&
					'shared' in value &&
					'start' in value &&
					'multiply' in value &&
					'destroy' in value,
			),
			count: defaultOption(isNumber, DRAFTER_COUNT),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<DrafterInput>,
		{
			door: 'createDrafter',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createDrafter')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.count, 'A drafter', 'count')
			},
		},
	)
	const { backbone, executor, count, signal } = resolved
	const { strict, limit } = backbone
	checkSignal(signal, 'The drafter load')
	const header = await readGGUF(source, signal)
	const fullArchitecture = readArchitecture(header.metadata)
	const architecture = readDrafterArchitecture(header.metadata)
	checkDrafterBinding(architecture, backbone.architecture)
	const blockPrefix = `blk.${fullArchitecture.layers}.`
	const hasBackboneBlocks = header.tensors.some(
		(tensor) => tensor.name.startsWith('blk.') && !tensor.name.startsWith(blockPrefix),
	)
	const hasMtpPrefix = header.tensors.some((tensor) => tensor.name.startsWith('mtp.'))
	const tokenEmbedding = header.tensors.find((tensor) => tensor.name === 'token_embd.weight')
	const inline = hasBackboneBlocks || hasMtpPrefix || tokenEmbedding === undefined
	const shared = inline ? readSharedEmbedding(backbone) : undefined
	const useShared = shared?.context !== undefined
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = 4 * computeMemoryLength(architecture, limit)
	const weights =
		regions > most
			? undefined
			: computeDrafterLayout(
					architecture,
					limit,
					header.tensors,
					inline ? { layers: fullArchitecture.layers, shared: useShared } : undefined,
				)
	const pages = Math.ceil((weights?.length ?? regions) / MEMORY_PAGE)
	if (weights === undefined || pages > KERNEL_PAGES) {
		throw new InferError(
			`The draft file at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: 'ARGUMENT', context: { limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: executor.shared })
	const extracted = inline
		? extractDrafterTensors(header.tensors, fullArchitecture.layers)
		: undefined
	const standalone = inline ? undefined : await readGGUFFile(source, 'The drafter load', signal)
	if (standalone !== undefined) {
		writeDrafterWeights(memory, standalone[0], standalone[2], weights)
	}
	const digest =
		standalone !== undefined
			? standalone[1]
			: await writeDrafterSlices(
					memory,
					source,
					header,
					weights,
					useShared || tokenEmbedding === undefined
						? (extracted ?? [])
						: [tokenEmbedding, ...(extracted ?? [])],
					signal,
				)
	const module = compileKernel(strict, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict,
		architecture,
		limit,
		...pickDefined({ module }),
	}
	try {
		await executor.start(context, signal)
	} catch (error) {
		await executor.destroy()
		throw error
	}
	return new Drafter({
		context,
		weights,
		executor,
		digest,
		base: backbone.digest,
		count,
		...(useShared && shared !== undefined ? { embedding: shared } : {}),
	})
}

/**
 * Creates a head by reading a head file and binding it to the backbone it was fitted on.
 *
 * @remarks
 * Reads the whole file through the source, digests it, admits its `orkestrel.*` record, and reads
 * its `HEAD_TENSORS` weights. The head takes the backbone's `strict` mode for its softmax. Rejects
 * with the `RECORD` code for a record that fails its contract, the `FORMAT` code for a file that is
 * not GGUF or lacks a head tensor, the `ARGUMENT` code for weights `checkHeadWeights` refuses, and
 * the `BINDING` code for a head fitted on another base digest, reading a depth past the backbone's
 * layers, or over another feature width than the backbone's dimension.
 *
 * @param source - The head file's bytes
 * @param input - The backbone the head reads features from, and the signal that cancels the read;
 * it then rejects with the `ABORT` code
 * @returns The head
 *
 * @example
 * ```ts
 * const head = await createHead(await createFileSource('heads/category.gguf'), { backbone })
 * head.predict(await backbone.embed(tokens, head.record.depth))
 * ```
 */
export async function createHead(
	source: ByteSourceInterface,
	input: HeadInput,
): Promise<HeadInterface> {
	const { backbone, signal } = resolveOptionFields(
		input,
		{
			backbone: requiredOption(
				(value): value is BackboneInterface =>
					isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
			),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<HeadInput>,
		{
			door: 'createHead',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createHead')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	const [bytes, digest, header] = await readGGUFFile(source, 'The head load', signal)
	const record = readHeadRecord(header.metadata)
	const { dimension, layers } = backbone.architecture
	if (record.base !== backbone.digest || record.depth > layers) {
		throw new InferError(
			`The head was fitted on the base ${quoteFaultText(record.base)} at depth ${record.depth}; the backbone is the base ${quoteFaultText(backbone.digest)} with ${layers} layers.`,
			{ code: 'BINDING', context: { base: record.base, depth: record.depth } },
		)
	}
	const weights = readHeadWeights(bytes, header, record.labels.length)
	if (weights.mean.length !== dimension) {
		throw new InferError(
			`The head reads features of ${weights.mean.length} values; the backbone's are ${dimension}.`,
			{ code: 'BINDING', context: { width: weights.mean.length, dimension } },
		)
	}
	return new Head({ digest, record, weights, strict: backbone.strict })
}

/**
 * Creates a LoRA adapter by reading a GGUF adapter file through a byte source and optionally
 * verifying its binding against a backbone.
 *
 * @remarks
 * Rejects with the `ARGUMENT` code when `input.scale` is not a finite number, with the `ABORT` code
 * when `input.signal` aborts, with the `FORMAT` code when `readAdapter` refuses the file, and with
 * the `BINDING` code when `input.backbone` is provided and `checkAdapterBinding` refuses the fit.
 *
 * @param source - The adapter GGUF byte source
 * @param input - Optional backbone to bind against, initial finite scale, and abort signal
 * @returns The immutable LoRA adapter
 *
 * @example
 * ```ts
 * const adapter = await createAdapter(new MemorySource(bytes), { backbone, scale: 1 })
 * adapter.pairs.length > 0 // true
 * ```
 */
export async function createAdapter(
	source: ByteSourceInterface,
	input?: AdapterInput,
): Promise<AdapterInterface> {
	const resolved = resolveOptions(
		input,
		{
			backbone: optionalOption(
				(value): value is BackboneInterface =>
					isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
			),
			scale: optionalOption(isNumber),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<AdapterInput>,
		{
			door: 'createAdapter',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createAdapter')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (candidate.scale !== undefined && !isFiniteNumber(candidate.scale)) {
					throw new InferError(
						`An adapter needs a finite scale; it received ${renderNumber(candidate.scale)}.`,
						{ code: 'ARGUMENT', context: { scale: candidate.scale } },
					)
				}
			},
		},
	)
	checkSignal(resolved.signal, 'The adapter load')
	const options = await readAdapter(source, resolved.signal)
	const adapter = new Adapter(
		resolved.scale === undefined ? options : { ...options, scale: resolved.scale },
	)
	if (resolved.backbone !== undefined) {
		checkAdapterBinding(adapter, resolved.backbone.architecture, resolved.backbone.digest)
	}
	return adapter
}

/**
 * Creates an immutable full-rank section patch by reading a GGUF section patch file through a byte
 * source and optionally verifying its binding against a backbone.
 *
 * @remarks
 * Rejects with the `ABORT` code when `input.signal` aborts, with the `FORMAT` code when
 * `readSection` refuses the file, and with the `BINDING` code when `input.backbone` is provided
 * and `checkSectionBinding` refuses the fit.
 *
 * @param source - The section patch GGUF byte source
 * @param input - Optional backbone to bind against and abort signal
 * @returns The immutable section patch
 *
 * @example
 * ```ts
 * const patch = await createSection(new MemorySource(bytes), { backbone })
 * patch.entries.length > 0 // true
 * ```
 */
export async function createSection(
	source: ByteSourceInterface,
	input?: SectionInput,
): Promise<SectionInterface> {
	const resolved = resolveOptionFields(
		input,
		{
			backbone: optionalOption(
				(value): value is BackboneInterface =>
					isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
			),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<SectionInput>,
		{
			door: 'createSection',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createSection')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	checkSignal(resolved.signal, 'The section patch load')
	const options = await readSection(source, resolved.signal)
	const patch = new Section(options)
	if (resolved.backbone !== undefined) {
		checkSectionBinding(patch, resolved.backbone.architecture, resolved.backbone.digest)
	}
	return patch
}

/**
 * Creates a sampler that draws token ids from next-token logits under its options.
 *
 * @remarks
 * Throws with the `ARGUMENT` code for options `checkSamplerOptions` refuses. Without options, the
 * sampler is greedy, keeps every token, and takes a seed from `crypto.getRandomValues`, which it
 * reports as its `seed`.
 *
 * @param options - The temperature, the top-k and top-p cuts, and the seed
 * @returns The sampler
 *
 * @example
 * ```ts
 * const sampler = createSampler({ temperature: 0.8, topK: 40, topP: 0.9, seed: 7 })
 * sampler.seed // 7
 * ```
 */
export function createSampler(options?: SamplerOptions): SamplerInterface {
	return new Sampler(options)
}

/**
 * Creates an infer judge over a backbone and its heads, behind `JudgeInterface`.
 *
 * @remarks
 * Throws with the `BINDING` code as the `InferJudge` constructor states.
 *
 * @param options - The judge's id, name, backbone, and heads
 * @returns The judge
 *
 * @example
 * ```ts
 * const judge = createInferJudge({ backbone, heads: [category, correction] })
 * const result = await judge.ask({ state: 'user: Refund my order', questions }, signal)
 * ```
 */
export function createInferJudge(options: InferJudgeOptions): JudgeInterface {
	return new InferJudge(options)
}

/**
 * Creates an infer embedder over a backbone or `BackbonePool`, behind `EmbedderInterface`.
 *
 * @param options - The backbone, optional block depth, and optional logical model id
 * @returns The embedder
 *
 * @example
 * ```ts
 * const embedder = createInferEmbedder({ backbone })
 * const [vector] = await embedder.embed(['Refund my order'])
 * vector?.length === backbone.architecture.dimension // true
 * ```
 */
export function createInferEmbedder(options: InferEmbedderOptions): EmbedderInterface<string> {
	return new InferEmbedder(options)
}

/**
 * Creates a chat template from the Jinja source a base file carries, behind
 * `ChatTemplateInterface`.
 *
 * @remarks
 * Throws as the `ChatTemplate` constructor states: with the `FORMAT` code for a source the subset
 * does not admit, and with the `ARGUMENT` code for options that are not an object of strings.
 *
 * @param options - The template's Jinja source and the texts of the base file's
 * beginning-of-sequence and end-of-sequence tokens
 * @returns The template
 *
 * @example
 * ```ts
 * const template = createChatTemplate({ source, bosToken: '<|im_start|>', eosToken: '<|im_end|>' })
 * const prompt = template.render(messages, { addGenerationPrompt: true })
 * ```
 */
export function createChatTemplate(options: ChatTemplateOptions): ChatTemplateInterface {
	return new ChatTemplate(options)
}

/**
 * Creates the chat format of Ollama's built-in `qwen3.5` renderer and parser, behind
 * `ChatFormatInterface`.
 *
 * @returns The format
 *
 * @example
 * ```ts
 * const provider = createInferProvider({ backbone, format: createQwen35Format() })
 * ```
 */
export function createQwen35Format(): ChatFormatInterface {
	return new Qwen35Format()
}

/**
 * Creates an infer provider that generates assistant turns with a backbone, behind
 * `ProviderInterface`.
 *
 * @remarks
 * Throws as the `InferProvider` constructor states: with the `ARGUMENT` code for sampler options, a
 * token cap, or stop strings it refuses, and for a `template` option that is not a string; and with
 * the `FORMAT` code for a base that carries no chat template when the options hold none, and for a
 * template the subset does not admit.
 *
 * @param options - The provider's id, name, backbone, template, sampler options, token cap, and
 * stop strings
 * @returns The provider
 *
 * @example
 * ```ts
 * const agent = createAgent(createInferProvider({ backbone, sampler: { seed: 7 }, limit: 64 }))
 * const result = await agent.generate({ prompt: { content: 'Where is my refund?' } })
 * ```
 */
export function createInferProvider(options: InferProviderOptions): InferProviderInterface {
	return new InferProvider(options)
}

/**
 * Creates a byte source over a file at a URL, reading its size from a one-byte range request.
 *
 * @remarks
 * Sends `Range: bytes=0-0` and reads the file's length from the `Content-Range` of the `206`
 * answer, which also proves the server serves ranges. It discards the answer's body. It rejects with
 * the `SOURCE` code when the server answers `200`, which means it ignores ranges and would send the
 * whole file to every read; when it answers any other status; or when the `Content-Range` is absent,
 * unreadable, or hidden from a cross-origin page by a missing `Access-Control-Expose-Headers`. It
 * rejects with the `ABORT` code when `input.signal` aborts. The source keeps `input.headers` and
 * `input.fetch` for every later read.
 *
 * @param url - The file's URL
 * @param input - The request headers, the `fetch` function, and the signal for this request
 * @returns The source
 *
 * @example
 * ```ts
 * const source = await createHTTPSource('/models/smollm2.gguf')
 * const header = await readGGUF(source)
 * ```
 */
export async function createHTTPSource(
	url: string | URL,
	input?: HTTPSourceInput,
): Promise<HTTPSource> {
	const resolved = resolveOptionFields(
		input,
		{
			headers: optionalOption((value): value is Readonly<Record<string, string>> =>
				isRecord(value),
			),
			fetch: optionalOption((value): value is typeof fetch => isFunction(value)),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<HTTPSourceInput>,
		{
			door: 'createHTTPSource',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createHTTPSource')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	const { signal, headers, fetch: load } = resolved
	checkSignal(signal, 'The read')
	const address = String(url)
	const response = await requestRange(
		load ?? globalThis.fetch,
		address,
		buildRangeHeaders(headers, 0, 0),
		signal,
	)
	await response.body?.cancel()
	const range = parseRangeResponse(response)
	if (range === undefined || range[0] !== 0) {
		throw new InferError(
			response.status === 200
				? `The server at ${quoteFaultText(address)} ignores range requests; a byte source reads ranges.`
				: `The server at ${quoteFaultText(address)} answered a one-byte range request with ${renderRangeResponse(response)}; a byte source needs 206 with a readable Content-Range, exposed to a cross-origin page.`,
			{ code: 'SOURCE', context: { url: address, status: response.status } },
		)
	}
	return new HTTPSource(url, {
		size: range[2],
		...pickDefined({ headers, fetch: load }),
	})
}

/**
 * Creates a schema mask that enforces a compiled `SchemaGrammar` over next-token logits, behind
 * `SchemaMaskInterface`.
 *
 * @remarks
 * Throws with the `ARGUMENT` code when `options.grammar` is not a valid compiled `SchemaGrammar` or
 * `options.vocabulary` is not a positive integer. `SchemaMask` is stateless across requests
 * (`clear()` returns an immutable initial state), so callers enforcing fixed schemas can reuse one
 * `SchemaMask` instance rather than constructing per request; vocabulary indices, lazy string
 * bitsets, and resolved bitmask and forced-token maps are also shared across instances bound to
 * the same `(tokenizer, grammar, vocabulary)` through `WeakMap` caches.
 *
 * @param options - The compiled grammar, tokenizer, and optional vocabulary size
 * @returns The schema mask
 *
 * @example
 * ```ts
 * const mask = createSchemaMask({ grammar: compileSchemaGrammar({ type: 'boolean' }), tokenizer })
 * const state = mask.clear()
 * mask.accepts(state) // false
 * ```
 */
export function createSchemaMask(options: SchemaMaskOptions): SchemaMaskInterface {
	return new SchemaMask(options)
}

/**
 * Creates a closure mask enforcing dynamic identifier definition/reference closure on top of an
 * inner `MaskInterface`, behind `ClosureMaskInterface`.
 *
 * @param options - Inner mask, tokenizer, declarative closure rule, and optional vocabulary bound
 * @returns The closure mask
 *
 * @example
 * ```ts
 * const mask = createClosureMask({ inner, tokenizer, rule })
 * const state = mask.clear()
 * mask.accepts(state) // false
 * ```
 */
export function createClosureMask<TInner extends MaskState = MaskState>(
	options: ClosureMaskOptions<TInner>,
): ClosureMaskInterface<TInner> {
	return new ClosureMask(options)
}

/**
 * Creates a span mask gating an inner `MaskInterface` behind a multi-token opening delimiter
 * sequence, behind `SpanMaskInterface`.
 *
 * @remarks
 * Throws with the `ARGUMENT` code when `options.inner` is not a valid `MaskInterface`,
 * `options.open` is empty or contains non-integer token ids, `options.limit` is negative or not
 * a safe integer, `options.conclusion` comes without a limit or does not hold `options.open` exactly
 * once, or `options.refused` holds an id of `options.open`.
 *
 * @param options - The inner mask, opening delimiter token ids, optional free-phase limit with the
 * conclusion it forces, optional refused ids, and repeat switch
 * @returns The span mask
 *
 * @example
 * ```ts
 * const mask = createSpanMask({ inner, open: [10], limit: 32 })
 * const state = mask.clear()
 * state.phase // 'free'
 * ```
 */
export function createSpanMask<TInner extends MaskState = MaskState>(
	options: SpanMaskOptions<TInner>,
): SpanMaskInterface<TInner> {
	return new SpanMask(options)
}

/**
 * Creates an iteration-level continuous batch scheduler over a batch-capable forward seam, behind
 * `BatchSchedulerInterface`.
 *
 * @param options - The forward seam, tokenizer, architecture, digest, slot/page/chunk/cache
 * bounds, prefix snapshot budget, initial adapter, and emitter hooks
 * @returns The continuous batch scheduler
 *
 * @example
 * ```ts
 * const scheduler = createBatchScheduler({ forward, tokenizer, architecture, digest, slots: 8 })
 * const stats = scheduler.stats()
 * stats.slots // 8
 * ```
 */
export function createBatchScheduler(options: BatchSchedulerOptions): BatchSchedulerInterface {
	return new BatchScheduler(options)
}

/**
 * Loads one base GGUF file once into a single `SharedArrayBuffer`-backed `WebAssembly.Memory`
 * containing one read-only weight copy and `input.slots` disjoint per-slot workspaces so pooled
 * backbones share one weight allocation instead of duplicating base weights per slot.
 *
 * @param source - The base file's byte source
 * @param input - The slot count, state limit, progress hooks, and abort signal
 * @returns The shared read-only weight allocation and disjoint per-slot workspace offsets
 *
 * @example
 * ```ts
 * const shared = await createSharedWeights(new MemorySource(bytes), { slots: 2, limit: 16 })
 * shared.offsets.length // 2
 * ```
 */
export async function createSharedWeights(
	source: ByteSourceInterface,
	input: SharedWeightsInput,
): Promise<SharedWeights> {
	checkIsolation(typeof SharedArrayBuffer === 'function')
	const resolved = resolveOptions(
		input,
		{
			slots: requiredOption(isNumber),
			limit: defaultOption(isNumber, BACKBONE_LIMIT),
			signal: optionalOption(isTimeoutSignal),
			on: optionalOption((value): value is EmitterHooks<BackboneEventMap> => isRecord(value)),
			error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
		} satisfies OptionFieldsFor<SharedWeightsInput>,
		{
			door: 'createSharedWeights',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createSharedWeights')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.slots, 'Shared weights', 'slots')
				checkCount(candidate.limit, 'Shared weights', 'limit')
			},
		},
	)
	const { slots, limit, signal } = resolved
	checkSignal(signal, 'The shared weights load')
	const { size } = source
	const emitter = createEmitter<BackboneEventMap>(
		pickDefined({ on: resolved.on, error: resolved.error }),
	)
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const bytes = new Uint8Array(size)
	for (const [offset, length] of size === 0 ? [[0, 0] as const] : computePieces(0, size, piece)) {
		bytes.set(await source.read(offset, length, signal), offset)
		emitter.emit('load', offset + length, size)
	}
	const digest = await digestBytes(bytes)
	checkSignal(signal, 'The shared weights load')
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const { family, layers } = architecture
	const tokenizer = createTokenizer(header.metadata)
	const count = computeTensorCount(architecture, true)
	if (header.tensors.length < count) {
		throw new InferError(
			`The base declares ${layers} layers in ${renderArchitectureKey(family, 'layers')}, which need at least ${count} tensors; its header holds ${header.tensors.length}.`,
			{ code: 'FORMAT', context: { layers, needed: count, tensors: header.tensors.length } },
		)
	}
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = 4 * computeMemoryLength(architecture, limit)
	const weights =
		regions > most ? undefined : computeWeightLayout(architecture, limit, header.tensors)
	const poolLayout =
		weights === undefined
			? undefined
			: computeSharedPoolLayout(architecture, limit, weights.length, slots)
	const pages = Math.ceil((poolLayout?.length ?? regions) / MEMORY_PAGE)
	if (weights === undefined || poolLayout === undefined || pages > KERNEL_PAGES) {
		throw new InferError(
			`The shared weights for ${slots} slots at a limit of ${limit} need ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: 'ARGUMENT', context: { slots, limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
	writeWeights(memory, bytes, header, weights)
	const output = LLAMA_TENSORS['lm_head.weight']
	const tied = !header.tensors.some((tensor) => tensor.name === output)
	return {
		memory,
		weights,
		architecture,
		digest,
		tokenizer,
		tied,
		limit,
		offsets: poolLayout.offsets,
	}
}

/**
 * Binds one pooled backbone slot onto a `SharedWeights` allocation, sharing its single read-only
 * `SharedArrayBuffer` weight region while isolating this slot's cache, activations, quantized
 * scratch, and verification round region at `shared.offsets[input.slot]`.
 *
 * @remarks
 * Each bind creates its own forward, which uploads its own weights, so each bind hands `forward` a
 * `progress` callback that emits `upload` to its `on` hooks, as `createBackbone` does.
 *
 * @param shared - The loaded shared-weight memory allocation
 * @param input - The slot index, unstarted executor, strict mode, optional forward seam, adapter,
 * section patch, and abort signal
 * @returns The bound backbone sharing `shared.memory`
 *
 * @example
 * ```ts
 * const shared = await createSharedWeights(new MemorySource(bytes), { slots: 2, limit: 16 })
 * const pool = await createBackbonePool({
 * 	size: 2,
 * 	create: (slot = 0) => createSharedBackbone(shared, { slot, executor: createSerialExecutor(), strict: true }),
 * })
 * ```
 */
export async function createSharedBackbone(
	shared: SharedWeights,
	input: SharedBackboneInput,
): Promise<BackboneInterface> {
	const resolved = resolveOptions(
		input,
		{
			slot: requiredOption(isNumber),
			executor: requiredOption(
				(value): value is ExecutorInterface =>
					isObject(value) &&
					'shared' in value &&
					'start' in value &&
					'multiply' in value &&
					'destroy' in value,
			),
			strict: defaultOption(isBoolean, false),
			signal: optionalOption(isTimeoutSignal),
			forward: optionalOption((value): value is ForwardFunction => isFunction(value)),
			adapter: optionalOption(
				(value): value is AdapterInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'scale' in value &&
					'pairs' in value,
			),
			patch: optionalOption(
				(value): value is SectionInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'entries' in value &&
					'entry' in value,
			),
			on: optionalOption((value): value is EmitterHooks<BackboneEventMap> => isRecord(value)),
			error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
			slots: optionalOption(isNumber),
			prefixes: optionalOption(isNumber),
			bindings: optionalOption(isNumber),
			budget: optionalOption(isNumber),
			pager: optionalOption(isExpertPager),
		} satisfies OptionFieldsFor<SharedBackboneInput>,
		{
			door: 'createSharedBackbone',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createSharedBackbone')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (
					!Number.isInteger(candidate.slot) ||
					candidate.slot < 0 ||
					candidate.slot >= shared.offsets.length
				) {
					throw new InferError(
						`A shared backbone slot must be an integer from 0 to ${shared.offsets.length - 1}; it received ${String(candidate.slot)}.`,
						{ code: 'ARGUMENT', context: { slot: candidate.slot, slots: shared.offsets.length } },
					)
				}
				if (candidate.slots !== undefined) checkCount(candidate.slots, 'A backbone', 'slots')
				if (candidate.bindings !== undefined)
					checkCount(candidate.bindings, 'A backbone', 'bindings')
				if (candidate.budget !== undefined) checkCount(candidate.budget, 'A backbone', 'budget')
				if (candidate.prefixes !== undefined && !matchesCount(candidate.prefixes, 0)) {
					throw new InferError(
						`A backbone needs a non-negative integer prefixes; ${renderNumber(candidate.prefixes)} is not one.`,
						{ code: 'ARGUMENT', context: { prefixes: candidate.prefixes } },
					)
				}
				if (candidate.adapter !== undefined) {
					if (!isFiniteNumber(candidate.adapter.scale)) {
						throw new InferError(
							`A backbone adapter needs a finite scale; it received ${renderNumber(candidate.adapter.scale)}.`,
							{ code: 'ARGUMENT', context: { scale: candidate.adapter.scale } },
						)
					}
					checkAdapterBinding(candidate.adapter, shared.architecture, shared.digest)
				}
				if (candidate.patch !== undefined) {
					checkSectionBinding(candidate.patch, shared.architecture, shared.digest)
				}
			},
		},
	)
	const { slot, executor, strict, signal, adapter, patch } = resolved
	checkSignal(signal, 'The shared backbone bind')
	const emitter = createEmitter<BackboneEventMap>(
		pickDefined({ on: resolved.on, error: resolved.error }),
	)
	const offset = shared.offsets[slot] ?? 0
	const module = compileKernel(strict, true)
	const context: ExecutorContext = {
		memory: shared.memory,
		strict,
		architecture: shared.architecture,
		limit: shared.limit,
		...pickDefined({
			offset: offset === 0 ? undefined : offset,
			module,
		}),
	}
	try {
		await executor.start(context, signal)
		const forward = await resolved.forward?.(
			{
				context,
				weights: shared.weights,
				...pickDefined({ adapter, patch }),
			},
			signal,
			(sent, total) => emitter.emit('upload', sent, total),
		)
		try {
			return new Backbone({
				context,
				weights: shared.weights,
				executor,
				digest: shared.digest,
				tokenizer: shared.tokenizer,
				tied: shared.tied,
				...pickDefined({
					adapter,
					patch,
					forward,
					on: resolved.on,
					error: resolved.error,
					slots: resolved.slots,
					prefixes: resolved.prefixes,
					bindings: resolved.bindings,
					budget: resolved.budget,
					pager: resolved.pager,
				}),
			})
		} catch (error) {
			try {
				await forward?.destroy()
			} catch {
				// Keep the construction failure as createSharedBackbone's rejection.
			}
			throw error
		}
	} catch (error) {
		try {
			await executor.destroy()
		} catch {
			// Keep the original failure as createSharedBackbone's rejection.
		}
		throw error
	}
}

/**
 * Creates the graphics half of the forward seam: borrows `options.device` when supplied, or
 * requests the host's WebGPU adapter and a device with the requested limits and optional
 * `'subgroups'`/`'shader-f16'` features, writes the base's weights to the device, and warms up
 * core pipelines in parallel.
 *
 * @remarks
 * A fallback adapter is admitted, because it proves correctness, though not speed. Rejects with the
 * `HOST` code when neither `options.device` nor `globalThis.navigator?.gpu` is present; with the
 * `ARGUMENT` code for a `chunk`, `taper`, or `cap` that is no positive integer, as the forward's
 * constructor refuses it; with the `DEVICE` code when the host offers no adapter for the request,
 * the adapter refuses the device, the device's limits cannot hold the plan, or the weights' write
 * reports a validation or an out-of-memory error; and with the `ABORT` code when the signal
 * aborts, stopping the weights' upload at the segment of at most `UPLOAD_CHUNK` bytes in flight.
 * `options.progress` receives the bytes uploaded so far and the upload's size after each segment.
 * When `options.device` is omitted, destroys the created device on any startup rejection
 * and on `destroy()`. When `options.device` is supplied, frees only internal GPU buffers and
 * leaves the caller's device alive.
 *
 * @param options - The context and weights the forward runs over, optional borrowed device,
 * adapter request, device limits, optional shader feature overrides, and chunk/taper/cap bounds.
 * Default `chunk` scales inversely with `layers * width` inside `[PASS_GEMM_TILE, FORWARD_CHUNK]`;
 * default `taper`: `FORWARD_TAPER`; default `cap`: `PASS_BANK_CAP`
 * @param signal - Cancels the creation
 * @returns The forward, owning its device unless `options.device` was supplied
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(source, {
 * 	executor: createSerialExecutor(),
 * 	forward: (options, signal) => createGraphicsForward({ ...options, request: { powerPreference: 'high-performance' } }, signal),
 * })
 * ```
 */
export async function createGraphicsForward(
	options: GraphicsForwardInput,
	signal?: AbortSignal,
): Promise<SelectForwardInterface & BatchForwardInterface> {
	const resolved = resolveOptions(
		options,
		{
			context: requiredOption(
				(value): value is ExecutorContext =>
					isObject(value) &&
					'memory' in value &&
					'strict' in value &&
					'architecture' in value &&
					'limit' in value,
			),
			weights: requiredOption(
				(value): value is WeightLayout =>
					isObject(value) &&
					'embedding' in value &&
					'blocks' in value &&
					'norm' in value &&
					'length' in value,
			),
			adapter: optionalOption(
				(value): value is AdapterInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'scale' in value &&
					'pairs' in value,
			),
			patch: optionalOption(
				(value): value is SectionInterface =>
					isObject(value) &&
					'digest' in value &&
					'family' in value &&
					'entries' in value &&
					'entry' in value,
			),
			pager: optionalOption(isExpertPager),
			chunk: optionalOption(isNumber),
			taper: optionalOption(isNumber),
			cap: optionalOption(isNumber),
			cache: optionalOption(isCacheFormat),
			adapters: optionalOption(isNumber),
			budget: optionalOption(isNumber),
			device: optionalOption(
				(value): value is GPUDevice =>
					isObject(value) && 'queue' in value && 'pushErrorScope' in value,
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<GraphicsDeviceOptions['languages']> =>
					isArray(value) || isObject(value),
			),
			progress: optionalOption((value): value is NonNullable<GraphicsForwardInput['progress']> =>
				isFunction(value),
			),
		} satisfies OptionFieldsFor<GraphicsForwardInput>,
		{
			door: 'createGraphicsForward',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createGraphicsForward')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (candidate.chunk !== undefined)
					checkCount(candidate.chunk, 'A graphics forward', 'chunk')
				if (candidate.taper !== undefined)
					checkCount(candidate.taper, 'A graphics forward', 'taper')
				if (candidate.cap !== undefined) checkCount(candidate.cap, 'A graphics forward', 'cap')
				checkCacheFormat(
					candidate.cache,
					candidate.context.architecture,
					candidate.context.strict,
					'A graphics forward',
				)
				if (candidate.adapters !== undefined)
					checkCount(candidate.adapters, 'A graphics forward', 'adapters')
				if (candidate.budget !== undefined)
					checkCount(candidate.budget, 'A graphics forward', 'budget')
			},
		},
	)
	const [device, owned, languages] = await resolveGraphicsDevice(
		resolved,
		'The graphics forward',
		signal,
	)
	return verifyGraphicsStartup(
		device,
		owned,
		'The graphics forward',
		async () => {
			checkSignal(signal, 'The graphics forward')
			const forward = new GraphicsForward(device, {
				context: resolved.context,
				weights: resolved.weights,
				owned,
				...pickDefined({
					adapter: resolved.adapter,
					patch: resolved.patch,
					pager: resolved.pager,
					chunk: resolved.chunk,
					taper: resolved.taper,
					cap: resolved.cap,
					cache: resolved.cache,
					adapters: resolved.adapters,
					budget: resolved.budget,
					features: resolved.features,
					languages,
					progress: resolved.progress,
				}),
			})
			// A destroyed forward stops its upload at the segment in flight, so an abort waits for no more.
			const settled = new AbortController()
			signal?.addEventListener('abort', () => void forward.destroy(), {
				once: true,
				signal: settled.signal,
			})
			try {
				await forward.warmup()
				return forward
			} catch (cause) {
				await forward.destroy()
				checkSignal(signal, 'The graphics forward')
				throw cause
			} finally {
				settled.abort()
			}
		},
		signal,
	)
}

/**
 * Creates the WebGPU backward training engine (`GraphicsBackward`), borrowing `options.device`
 * when supplied or requesting the host's WebGPU adapter and device with optional
 * `'subgroups'`/`'shader-f16'` features and uploading immutable base weights.
 *
 * @remarks
 * Rejects with `HOST` when neither `options.device` nor `globalThis.navigator?.gpu` is present,
 * `DEVICE` when no adapter or device satisfies the limits or base weight upload fails, and `ABORT`
 * when `signal` aborts. Destroys an owned device on any error during startup, and leaves a
 * caller-supplied `options.device` alive.
 *
 * @param options - Executor context, base weight layout, optional base digest, optional borrowed
 * device, adapter request, device limits, and optional shader feature overrides
 * @param signal - Cancels engine creation
 * @returns The `GraphicsBackward` engine
 *
 * @example
 * ```ts
 * const backward = await createGraphicsBackward({ context, weights })
 * await backward.configure({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } })
 * await backward.destroy()
 * ```
 */
export async function createGraphicsBackward(
	options: GraphicsBackwardInput,
	signal?: AbortSignal,
): Promise<BackwardInterface> {
	const resolved = resolveOptions(
		options,
		{
			context: requiredOption(
				(value): value is ExecutorContext =>
					isObject(value) &&
					'memory' in value &&
					'strict' in value &&
					'architecture' in value &&
					'limit' in value,
			),
			weights: requiredOption(
				(value): value is WeightLayout =>
					isObject(value) &&
					'embedding' in value &&
					'blocks' in value &&
					'norm' in value &&
					'length' in value,
			),
			base: optionalOption(isString),
			cap: optionalOption(isNumber),
			device: optionalOption(
				(value): value is GPUDevice =>
					isObject(value) && 'queue' in value && 'pushErrorScope' in value,
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<GraphicsDeviceOptions['languages']> =>
					isArray(value) || isObject(value),
			),
		} satisfies OptionFieldsFor<GraphicsBackwardInput>,
		{
			door: 'createGraphicsBackward',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createGraphicsBackward')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (candidate.cap !== undefined)
					checkCount(candidate.cap, 'A graphics backward engine', 'cap')
			},
		},
	)
	const [device, owned, languages] = await resolveGraphicsDevice(
		resolved,
		'The graphics backward engine',
		signal,
	)
	return verifyGraphicsStartup(
		device,
		owned,
		'The graphics backward engine',
		() =>
			new GraphicsBackward(device, {
				context: resolved.context,
				weights: resolved.weights,
				owned,
				...pickDefined({
					base: resolved.base,
					cap: resolved.cap,
					features: resolved.features,
					languages,
				}),
			}),
		signal,
	)
}

/**
 * Creates a WebGPU speculative drafter by reading a draft file into a memory of its own, bound to
 * the backbone it proposes for, borrowing `input.device` when supplied or acquiring a WebGPU
 * device, and uploading its repacked weights.
 *
 * @remarks
 * Rejects with `ARGUMENT` for a `count` that is no positive integer or a layout exceeding
 * `KERNEL_PAGES` pages, `ABORT` when `signal` aborts, `HOST` when neither `input.device` nor
 * `globalThis.navigator?.gpu` is present, `DEVICE` when no adapter/device satisfies the limits or
 * GPU weight upload fails, `FORMAT` for an invalid draft file, and `BINDING` when the draft shape
 * does not fit `input.backbone`. Destroys an owned device on any startup error, and leaves a
 * caller-supplied `input.device` alive.
 *
 * @param source - The draft file's bytes
 * @param input - The backbone, proposal count, optional abort signal, and optional WebGPU device
 * configuration. Default `count`: `DRAFTER_COUNT`
 * @returns The WebGPU drafter
 *
 * @example
 * ```ts
 * const drafter = await createGraphicsDrafter(new MemorySource(bytes), { backbone, count: 2 })
 * const tokens = await Array.fromAsync(backbone.generate(prompt, { drafter, limit: 8 }))
 * ```
 */
export async function createGraphicsDrafter(
	source: ByteSourceInterface,
	input: GraphicsDrafterInput,
): Promise<DrafterInterface> {
	const resolved = resolveOptions(
		input,
		{
			backbone: requiredOption(
				(value): value is BackboneInterface =>
					isObject(value) &&
					'architecture' in value &&
					'digest' in value &&
					'strict' in value &&
					'limit' in value,
			),
			count: defaultOption(isNumber, DRAFTER_COUNT),
			signal: optionalOption(isTimeoutSignal),
			device: optionalOption(
				(value): value is GPUDevice =>
					isObject(value) && 'queue' in value && 'pushErrorScope' in value,
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<GraphicsDeviceOptions['languages']> =>
					isArray(value) || isObject(value),
			),
		} satisfies OptionFieldsFor<GraphicsDrafterInput>,
		{
			door: 'createGraphicsDrafter',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createGraphicsDrafter')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.count, 'A drafter', 'count')
			},
		},
	)
	const { backbone, count, signal } = resolved
	const { strict, limit } = backbone
	checkSignal(signal, 'The drafter load')
	const header = await readGGUF(source, signal)
	const fullArchitecture = readArchitecture(header.metadata)
	const architecture = readDrafterArchitecture(header.metadata)
	checkDrafterBinding(architecture, backbone.architecture)
	const blockPrefix = `blk.${fullArchitecture.layers}.`
	const hasBackboneBlocks = header.tensors.some(
		(tensor) => tensor.name.startsWith('blk.') && !tensor.name.startsWith(blockPrefix),
	)
	const hasMtpPrefix = header.tensors.some((tensor) => tensor.name.startsWith('mtp.'))
	const tokenEmbedding = header.tensors.find((tensor) => tensor.name === 'token_embd.weight')
	const inline = hasBackboneBlocks || hasMtpPrefix || tokenEmbedding === undefined
	const shared = inline ? readSharedEmbedding(backbone) : undefined
	const borrowGraphics = inline && resolved.device === undefined && shared?.graphics !== undefined
	if (borrowGraphics && shared !== undefined) shared.check()
	const [device, owned, languages] =
		borrowGraphics && shared?.graphics !== undefined
			? ([shared.graphics.device, false, undefined] as const)
			: await resolveGraphicsDevice(resolved, 'The graphics drafter', signal)
	try {
		const useShared =
			shared !== undefined && (shared.graphics?.device === device || shared.context !== undefined)
		const most = KERNEL_PAGES * MEMORY_PAGE
		const regions = 4 * computeMemoryLength(architecture, limit)
		const weights =
			regions > most
				? undefined
				: computeDrafterLayout(
						architecture,
						limit,
						header.tensors,
						inline ? { layers: fullArchitecture.layers, shared: useShared } : undefined,
					)
		const pages = Math.ceil((weights?.length ?? regions) / MEMORY_PAGE)
		if (weights === undefined || pages > KERNEL_PAGES) {
			throw new InferError(
				`The draft file at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
				{ code: 'ARGUMENT', context: { limit, pages } },
			)
		}
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const extracted = inline
			? extractDrafterTensors(header.tensors, fullArchitecture.layers)
			: undefined
		const standalone = inline ? undefined : await readGGUFFile(source, 'The drafter load', signal)
		if (standalone !== undefined) {
			writeDrafterWeights(memory, standalone[0], standalone[2], weights)
		}
		const digest =
			standalone !== undefined
				? standalone[1]
				: await writeDrafterSlices(
						memory,
						source,
						header,
						weights,
						useShared || tokenEmbedding === undefined
							? (extracted ?? [])
							: [tokenEmbedding, ...(extracted ?? [])],
						signal,
					)
		const context: ExecutorContext = { memory, strict, architecture, limit }
		return await verifyGraphicsStartup(
			device,
			owned,
			'The graphics drafter',
			() =>
				new GraphicsDrafter(device, {
					context,
					weights,
					digest,
					base: backbone.digest,
					count,
					owned,
					...pickDefined({
						features: resolved.features,
						languages,
						embedding: useShared ? shared : undefined,
					}),
				}),
			signal,
		)
	} catch (error) {
		if (owned) device.destroy()
		throw error
	}
}

/**
 * Creates the answering side of a peer: a handler that answers each frame with its reply frame over
 * a backbone, keeping up to `slots` prefixes.
 *
 * @remarks
 * Throws a `InferError` with the `ARGUMENT` code when `options.slots` is no positive integer. The
 * handler serves one frame at a time, in the order frames arrive, through `servePeer`, so a fault
 * answers a `0xff` frame and never rejects. With one slot the backbone holds the one prefix a frame
 * last settled. With more, the handler keys each prefix by its `computePrefixStamp` stamp, so two
 * prefixes of equal length never collide: it parks the backbone's prefix as an `'F32'` snapshot
 * before a prefill, or a round that carries another prefix, takes its place, drops the parked prefix
 * used least recently when every slot is held, and loads a parked prefix back when a round without
 * prefix tokens names its stamp, or its length where the round carries no stamp, then forwards that
 * round with the parked prefix's tokens. A round that continues the live prefix runs with no save or
 * load, and a round that names no prefix the handler holds reaches the backbone as it came, which
 * answers it `'missing'`. The handler holds no transport: a caller carries the frames.
 *
 * @param options - The backbone that answers and the most prefixes kept, default `PEER_SLOTS`
 * @returns The handler
 *
 * @example
 * ```ts
 * const handler = createPeerHandler({ backbone })
 * const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
 * ```
 */
export function createPeerHandler(options: PeerHandlerOptions): PeerHandler {
	const resolved = resolveOptions(
		options,
		{
			backbone: requiredOption(
				(value): value is BackboneInterface =>
					isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
			),
			slots: defaultOption(isNumber, PEER_SLOTS),
		} satisfies OptionFieldsFor<PeerHandlerOptions>,
		{
			door: 'createPeerHandler',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createPeerHandler')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.slots, 'A peer handler', 'slots')
			},
		},
	)
	const { backbone, slots } = resolved
	const settled: PeerHandlerOptions = { backbone, slots }
	const parked = new Map<
		string,
		{ readonly snapshot: CacheSnapshot; readonly tokens: Uint32Array }
	>()
	const live: { stamp: string | undefined; tokens: Uint32Array | undefined } = {
		stamp: undefined,
		tokens: undefined,
	}
	const gate: { tail: Promise<void> } = { tail: Promise.resolve() }
	return async (frame, signal) => {
		const turn = Promise.withResolvers<void>()
		const prior = gate.tail
		gate.tail = turn.promise
		await prior
		try {
			const command = frame.byteLength >= 16 ? frame[5] : undefined
			const route: {
				round: DraftRound | undefined
				prefill: Uint32Array | undefined
				prefix: Uint32Array | undefined
				key: string | undefined
				forward: Uint8Array
			} = {
				round: undefined,
				prefill: undefined,
				prefix: undefined,
				key: undefined,
				forward: frame,
			}
			try {
				const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
				const count = command === 0x02 && frame.byteLength >= 24 ? view.getUint32(20, true) : 0
				const prefill =
					count >= 1 && frame.byteLength === 24 + count * 4
						? Uint32Array.from({ length: count }, (_, index) =>
								view.getUint32(24 + index * 4, true),
							)
						: undefined
				const round = command === 0x03 ? decodeDraftRound(frame) : undefined
				const carried = round !== undefined && round.tokens.length > 0 ? round.tokens : undefined
				const incoming = carried ?? prefill
				const stamp = incoming === undefined ? round?.stamp : computePrefixStamp(incoming)
				const key =
					stamp === undefined
						? undefined
						: Array.from(stamp, (byte) => byte.toString(16).padStart(2, '0')).join('')
				route.round = round
				route.prefill = prefill
				route.key = key
				route.prefix = carried
				const hit =
					round !== undefined &&
					carried === undefined &&
					live.tokens !== undefined &&
					live.tokens.length === round.past &&
					(key === undefined || key === live.stamp)
				const targetKey =
					round === undefined || hit || (carried !== undefined && key === live.stamp)
						? undefined
						: key === undefined
							? Array.from(parked).find(([, entry]) => entry.tokens.length === round.past)?.[0]
							: parked.get(key)?.tokens.length === round.past
								? key
								: undefined
				const target = targetKey === undefined ? undefined : parked.get(targetKey)
				if (targetKey !== undefined) parked.delete(targetKey)
				if (prefill !== undefined && key !== undefined) parked.delete(key)
				const continues =
					carried !== undefined &&
					live.tokens !== undefined &&
					carried.length >= live.tokens.length &&
					live.tokens.every((token, index) => token === carried[index])
				const parks =
					slots > 1 &&
					backbone.save !== undefined &&
					backbone.load !== undefined &&
					(prefill !== undefined
						? key !== live.stamp
						: carried !== undefined
							? key !== live.stamp && !continues
							: target !== undefined)
				const { stamp: held, tokens: kept } = live
				if (parks && held !== undefined && kept !== undefined) {
					const snapshot = await backbone.save?.({ format: 'F32', delta: 'F32' }, signal)
					if (snapshot !== undefined) {
						parked.delete(held)
						const oldest = parked.keys().next()
						if (parked.size >= slots - 1 && oldest.done !== true) parked.delete(oldest.value)
						parked.set(held, { snapshot, tokens: kept })
					}
				}
				if (hit) route.prefix = live.tokens
				if (target !== undefined && targetKey !== undefined && backbone.load !== undefined) {
					await backbone.load(target.snapshot, signal)
					live.tokens = target.tokens
					live.stamp = targetKey
					if (round !== undefined && carried === undefined) {
						route.prefix = target.tokens
						route.forward = encodeDraftRound({ ...round, tokens: target.tokens }, true)
					}
				}
			} catch {
				// A frame the router cannot read still reaches `servePeer`, which answers it with a fault frame.
			}
			const reply = await servePeer(route.forward, settled, signal)
			const tag = reply.byteLength >= 16 ? reply[5] : undefined
			if (tag === 0x82 && route.prefill !== undefined) {
				live.tokens = route.prefill
				live.stamp = route.key
			} else if (tag === 0x83 && route.round !== undefined) {
				const verdict = decodeDraftVerdict(reply)
				if (verdict.status === 'settled' && route.prefix !== undefined) {
					const next = Uint32Array.from([
						...route.prefix,
						...route.round.proposals.slice(0, verdict.accepted).map((item) => item.token),
						verdict.token,
					])
					const stamp = computePrefixStamp(next)
					live.tokens = next
					live.stamp = Array.from(stamp, (byte) => byte.toString(16).padStart(2, '0')).join('')
				} else if (verdict.status === 'settled') {
					live.tokens = undefined
					live.stamp = undefined
				}
			} else if (tag === 0xff && route.prefill !== undefined) {
				live.tokens = undefined
				live.stamp = undefined
			}
			return reply
		} finally {
			turn.resolve()
		}
	}
}

/**
 * Creates the calling side of a peer: it probes a remote backbone, prefills on it, and verifies
 * drafted rounds on it through a handler.
 *
 * @remarks
 * Throws a `InferError` with the `ARGUMENT` code when `options.handler` is no function,
 * `options.binding` is no 8-byte `Uint8Array`, or `options.timeout` is no duration
 * `@orkestrel/timeout` accepts.
 *
 * @param options - The handler that carries each frame, the binding key every frame carries, and the
 * milliseconds one call may take
 * @returns The peer
 *
 * @example
 * ```ts
 * const peer = createPeer({ handler, binding, timeout: 5_000 })
 * const { link } = await peer.probe()
 * ```
 */
export function createPeer(options: PeerOptions): Peer {
	return new Peer(options)
}

/**
 * Creates a speculator that drafts on one backbone and verifies on a local or remote verifier.
 *
 * @remarks
 * Throws a `InferError` with the `ARGUMENT` code when `options.count` is no positive integer,
 * `options.margin` is negative or not finite, or the verifier has no `couple` function, and with
 * the `UNSUPPORTED` code when the drafter's forward leaves `draft` out.
 *
 * @param options - The drafter, the verifier, the most proposals per round, the early-stop margin,
 * the listeners, and the handler of their errors
 * @returns The speculator
 *
 * @example
 * ```ts
 * const speculator = createSpeculator({ drafter, verifier: target, count: 4 })
 * const tokens = await Array.fromAsync(speculator.generate(prompt, { limit: 8 }))
 * ```
 */
export function createSpeculator(options: SpeculatorOptions): Speculator {
	return new Speculator(options)
}

/**
 * Creates a CLIP word-boundary BPE tokenizer from Hugging Face tokenizer files or a GGUF file's
 * embedded tokenizer metadata.
 *
 * @remarks
 * Reads `vocab.json`, `merges.txt`, and optional `tokenizer_config.json` from a
 * `DiffuserTokenizerSource`, or `tokenizer.ggml.*` metadata from a GGUF `ByteSourceInterface`,
 * through `readCLIPTokenizerSource`, then constructs a `CLIPTokenizer`. Rejects with the
 * `ARGUMENT` code when `source` or `signal` is invalid, the `FORMAT` code when metadata or JSON is
 * malformed, and the `ABORT` code when `signal` aborts.
 *
 * @param source - A GGUF byte source or split `vocabulary` and `merges` tokenizer source
 * @param signal - Cancels tokenizer loading with the `ABORT` code
 * @returns The constructed CLIP tokenizer
 *
 * @example
 * ```ts
 * const tokenizer = await createCLIPTokenizer({ vocabulary, merges })
 * tokenizer.encode('a red apple').length // 77
 * ```
 */
export async function createCLIPTokenizer(
	source: ByteSourceInterface | DiffuserTokenizerSource,
	signal?: AbortSignal,
): Promise<CLIPTokenizer> {
	if (signal !== undefined && !isTimeoutSignal(signal)) {
		throw new InferError(
			`createCLIPTokenizer expected signal to be an AbortSignal; it received ${typeof signal}.`,
			{ code: 'ARGUMENT', context: { field: 'signal' } },
		)
	}
	checkSignal(signal, 'The CLIP tokenizer load')
	const options = await readCLIPTokenizerSource(source, signal)
	return new CLIPTokenizer(options)
}

/**
 * Creates a CPU and WebAssembly latent diffusion pipeline by loading a Hugging Face `DiffuserSource`
 * or single-file GGUF/safetensors checkpoint into linear memory.
 *
 * @remarks
 * Validates `input` through `resolveOptions`, loads component architectures and packed weights
 * through `loadDiffuserSource`, resolves the CLIP tokenizer from `input.tokenizer` (accepting a
 * prebuilt `CLIPTokenizerInterface`, a GGUF `ByteSourceInterface`, or a `DiffuserTokenizerSource`)
 * or the checkpoint's embedded tokenizer metadata, compiles the SIMD kernel module for `strict`
 * when the host supports SIMD, and constructs a `Diffuser`. Rejects with the `ARGUMENT` code for
 * invalid options or a tokenizer-less checkpoint without `input.tokenizer`, the `FORMAT` code for
 * malformed weights or configs, and the `ABORT` code when `signal` aborts.
 *
 * @param source - A Hugging Face `DiffuserSource` or single-file GGUF/safetensors byte source
 * @param input - Mode, output side limit, optional tokenizer override, and abort signal. Default
 * `strict`: `false`; default `limit`: `DIFFUSER_LIMIT`
 * @returns The loaded CPU/WASM diffuser
 *
 * @example
 * ```ts
 * const diffuser = await createDiffuser(source, { limit: 512 })
 * const result = await diffuser.generate({ prompt: 'a red apple', seed: 42 })
 * await diffuser.destroy()
 * ```
 */
export async function createDiffuser(
	source: ByteSourceInterface | DiffuserSource,
	input: DiffuserInput = {},
): Promise<Diffuser> {
	const resolved = resolveOptions(
		input,
		{
			strict: defaultOption(isBoolean, false),
			limit: defaultOption(isNumber, DIFFUSER_LIMIT),
			tokenizer: optionalOption(
				(value): value is CLIPTokenizerInterface | ByteSourceInterface | DiffuserTokenizerSource =>
					isCLIPTokenizer(value) || isByteSource(value) || isDiffuserTokenizerSource(value),
			),
			adapters: optionalOption(arrayOf(isDiffuserAdapter)),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<DiffuserInput>,
		{
			door: 'createDiffuser',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createDiffuser')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.limit, 'A diffuser', 'limit')
			},
		},
	)
	const { strict, limit, signal } = resolved
	checkSignal(signal, 'The diffuser load')
	const [loadedContext, loadedWeights, baseDigest, embeddedTokenizer] = await loadDiffuserSource(
		source,
		limit,
		strict,
		signal,
	)
	const [mergedContext, weights] =
		resolved.adapters !== undefined && resolved.adapters.length > 0
			? mergeDiffuserAdapters(loadedContext, loadedWeights, resolved.adapters)
			: ([loadedContext, loadedWeights] as const)
	const activeAdapters = (resolved.adapters ?? []).filter((adapter) => adapter.scale !== 0)
	const digest =
		activeAdapters.length === 0
			? baseDigest
			: await digestBytes(
					UTF8_ENCODER.encode(
						[
							baseDigest,
							...activeAdapters.map(
								(adapter) =>
									`${adapter.digest}:${Object.is(adapter.scale, -0) ? 0 : adapter.scale}`,
							),
						].join('\n'),
					),
				)
	const tokenizer: CLIPTokenizerInterface | undefined =
		resolved.tokenizer !== undefined
			? isCLIPTokenizer(resolved.tokenizer)
				? resolved.tokenizer
				: await createCLIPTokenizer(resolved.tokenizer, signal)
			: embeddedTokenizer !== undefined
				? new CLIPTokenizer(embeddedTokenizer)
				: undefined
	if (tokenizer === undefined) {
		throw new InferError(
			'This diffusion checkpoint carries no embedded tokenizer; pass options.tokenizer as a CLIPTokenizerInterface, ByteSourceInterface, or DiffuserTokenizerSource.',
			{ code: 'ARGUMENT', context: { field: 'tokenizer' } },
		)
	}
	const module = compileKernel(strict, false)
	const context: DiffuserContext = {
		...mergedContext,
		...pickDefined({ module }),
	}
	return new Diffuser({ context, weights, tokenizer, digest })
}

/**
 * Creates a WebGPU latent diffusion pipeline by loading a Hugging Face `DiffuserSource` or
 * single-file GGUF/safetensors checkpoint, resolving a `GPUDevice`, uploading weight banks, and
 * warming compute pipelines.
 *
 * @remarks
 * Validates `input` through `resolveOptions`, loads packed weights and resolves the CLIP tokenizer
 * identically to `createDiffuser`, borrows `input.device` or requests one through
 * `resolveGraphicsDevice`, constructs `GraphicsDiffuser`, and runs `warmup()` inside
 * `verifyGraphicsStartup`. Rejects with the `ARGUMENT` code for invalid options or missing
 * tokenizer, the `FORMAT` code for malformed weights, the `HOST` code when neither `input.device`
 * nor `globalThis.navigator?.gpu` exists, the `DEVICE` code when adapter/device resolution or
 * upload fails, and the `ABORT` code when `signal` aborts. Any device requested internally is
 * destroyed on startup failure and on `destroy()`; a borrowed device stays alive.
 *
 * @param source - A Hugging Face `DiffuserSource` or single-file GGUF/safetensors byte source
 * @param input - Mode, output side limit, tokenizer override, abort signal, and WebGPU device
 * options. Default `strict`: `false`; default `limit`: `DIFFUSER_LIMIT`
 * @returns The warmed WebGPU diffuser
 *
 * @example
 * ```ts
 * const diffuser = await createGraphicsDiffuser(source, { limit: 512 })
 * const result = await diffuser.generate({ prompt: 'a red apple', seed: 42 })
 * await diffuser.destroy()
 * ```
 */
export async function createGraphicsDiffuser(
	source: ByteSourceInterface | DiffuserSource,
	input: GraphicsDiffuserInput = {},
): Promise<GraphicsDiffuser> {
	const resolved = resolveOptions(
		input,
		{
			strict: defaultOption(isBoolean, false),
			limit: defaultOption(isNumber, DIFFUSER_LIMIT),
			tokenizer: optionalOption(
				(value): value is CLIPTokenizerInterface | ByteSourceInterface | DiffuserTokenizerSource =>
					isCLIPTokenizer(value) || isByteSource(value) || isDiffuserTokenizerSource(value),
			),
			adapters: optionalOption(arrayOf(isDiffuserAdapter)),
			signal: optionalOption(isTimeoutSignal),
			device: optionalOption(
				(value): value is GPUDevice =>
					isObject(value) && 'queue' in value && 'pushErrorScope' in value,
			),
			request: optionalOption(isRecord),
			limits: optionalOption(isRecord),
			features: optionalOption(isRecord),
			languages: optionalOption(
				(value): value is NonNullable<GraphicsDeviceOptions['languages']> =>
					isArray(value) || isObject(value),
			),
		} satisfies OptionFieldsFor<GraphicsDiffuserInput>,
		{
			door: 'createGraphicsDiffuser',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createGraphicsDiffuser')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				checkCount(candidate.limit, 'A graphics diffuser', 'limit')
			},
		},
	)
	const { strict, limit, signal } = resolved
	checkSignal(signal, 'The graphics diffuser load')
	const [loadedContext, loadedWeights, baseDigest, embeddedTokenizer] = await loadDiffuserSource(
		source,
		limit,
		strict,
		signal,
	)
	const [context, weights] =
		resolved.adapters !== undefined && resolved.adapters.length > 0
			? mergeDiffuserAdapters(loadedContext, loadedWeights, resolved.adapters)
			: ([loadedContext, loadedWeights] as const)
	const activeAdapters = (resolved.adapters ?? []).filter((adapter) => adapter.scale !== 0)
	const digest =
		activeAdapters.length === 0
			? baseDigest
			: await digestBytes(
					UTF8_ENCODER.encode(
						[
							baseDigest,
							...activeAdapters.map(
								(adapter) =>
									`${adapter.digest}:${Object.is(adapter.scale, -0) ? 0 : adapter.scale}`,
							),
						].join('\n'),
					),
				)
	const tokenizer: CLIPTokenizerInterface | undefined =
		resolved.tokenizer !== undefined
			? isCLIPTokenizer(resolved.tokenizer)
				? resolved.tokenizer
				: await createCLIPTokenizer(resolved.tokenizer, signal)
			: embeddedTokenizer !== undefined
				? new CLIPTokenizer(embeddedTokenizer)
				: undefined
	if (tokenizer === undefined) {
		throw new InferError(
			'This diffusion checkpoint carries no embedded tokenizer; pass options.tokenizer as a CLIPTokenizerInterface, ByteSourceInterface, or DiffuserTokenizerSource.',
			{ code: 'ARGUMENT', context: { field: 'tokenizer' } },
		)
	}
	const [device, owned, languages] = await resolveGraphicsDevice(
		resolved,
		'The graphics diffuser',
		signal,
	)
	return verifyGraphicsStartup(
		device,
		owned,
		'The graphics diffuser',
		async () => {
			const diffuser = new GraphicsDiffuser(device, {
				context,
				weights,
				tokenizer,
				digest,
				owned,
				...pickDefined({
					features: resolved.features,
					languages,
				}),
			})
			try {
				await diffuser.warmup()
			} catch (error) {
				await diffuser.destroy()
				throw error
			}
			return diffuser
		},
		signal,
	)
}

/**
 * Creates an immutable diffusion LoRA adapter by reading a safetensors checkpoint through a byte
 * source.
 *
 * @remarks
 * Validates `input` through `resolveOptions`, checking that `scale` is finite, `alpha` (when
 * supplied) is positive and finite, and `signal` is a native `AbortSignal`. Rejects with the
 * `ARGUMENT` code for invalid options, the `ABORT` code when `signal` aborts, and the `FORMAT`
 * code when `readDiffuserAdapter` refuses the checkpoint.
 *
 * @param source - The diffusion LoRA safetensors byte source
 * @param input - Optional initial scale, fallback alpha, and abort signal
 * @returns The immutable diffusion LoRA adapter
 *
 * @example
 * ```ts
 * const adapter = await createDiffuserAdapter(new MemorySource(bytes), { scale: 0.8 })
 * adapter.pairs.length > 0 // true
 * ```
 */
export async function createDiffuserAdapter(
	source: ByteSourceInterface,
	input?: DiffuserAdapterInput,
): Promise<DiffuserAdapter> {
	const resolved = resolveOptions(
		input,
		{
			scale: optionalOption(isNumber),
			alpha: optionalOption(isNumber),
			signal: optionalOption(isTimeoutSignal),
		} satisfies OptionFieldsFor<DiffuserAdapterInput>,
		{
			door: 'createDiffuserAdapter',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createDiffuserAdapter')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (candidate.scale !== undefined && !isFiniteNumber(candidate.scale)) {
					throw new InferError(
						`A diffuser adapter needs a finite scale; it received ${renderNumber(candidate.scale)}.`,
						{ code: 'ARGUMENT', context: { scale: candidate.scale } },
					)
				}
				if (candidate.alpha !== undefined && !isPositiveNumber(candidate.alpha)) {
					throw new InferError(
						`A diffuser adapter needs a positive finite alpha; it received ${renderNumber(candidate.alpha)}.`,
						{ code: 'ARGUMENT', context: { alpha: candidate.alpha } },
					)
				}
			},
		},
	)
	checkSignal(resolved.signal, 'The diffuser adapter load')
	const options = await readDiffuserAdapter(source, resolved)
	return new DiffuserAdapter(
		resolved.scale === undefined ? options : { ...options, scale: resolved.scale },
	)
}
