import type { JudgeInterface, ProviderInterface } from '@orkestrel/agent'
import type { TimeoutInterface } from '@orkestrel/timeout'
import type {
	AdapterInput,
	AdapterInterface,
	BackboneEventMap,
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
	DrafterInput,
	DrafterInterface,
	EncoderInput,
	EncoderInterface,
	ExecutorContext,
	ExecutorInterface,
	BatchForwardInterface,
	VisionContext,
	GGUFValue,
	GraphicsBackwardOptions,
	GraphicsForwardOptions,
	HeadInput,
	HeadInterface,
	HTTPSourceInput,
	KernelBackwardOptions,
	KernelForwardOptions,
	InferJudgeOptions,
	InferProviderOptions,
	SamplerInterface,
	SamplerOptions,
	SchemaMaskInterface,
	SchemaMaskOptions,
	SectionInput,
	SectionInterface,
	SelectForwardInterface,
	SharedBackboneInput,
	SharedWeights,
	SharedWeightsInput,
	ThreadHostInterface,
} from './types.js'
import { isFiniteNumber, keyOf } from '@orkestrel/contract'
import { createEmitter } from '@orkestrel/emitter'
import { createTimeout, isTimeoutSignal } from '@orkestrel/timeout'
import { compileKernel } from './compilers.js'
import {
	BACKBONE_LIMIT,
	DRAFTER_COUNT,
	ENCODER_LIMIT,
	GGUF_KEYS,
	KERNEL_PAGES,
	LLAMA_TENSORS,
	LOAD_PIECES,
	MEMORY_PAGE,
	PIECE_LIMIT,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	TOKEN_TYPES,
	TOKENIZER_PATTERNS,
} from './constants.js'
import { InferError } from './errors.js'
import {
	buildRangeHeaders,
	checkAdapterBinding,
	checkCount,
	checkDrafterBinding,
	checkIsolation,
	checkSectionBinding,
	checkSignal,
	computeDrafterLayout,
	computeMemoryLength,
	computePieces,
	computeSharedPoolLayout,
	digestBytes,
	readAdapter,
	readDrafterArchitecture,
	readSection,
	writeDrafterWeights,
	computeProjectorLayout,
	computeTensorCount,
	computeVisionLayout,
	readProjector,
	writeProjectorWeights,
	computeRoundLayout,
	computeWeightLayout,
	readArchitecture,
	readDeviceLimits,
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
	resolveRequiredFeatures,
	resolveRequiredLimits,
	resolveThreadTimeout,
	writeWeights,
} from './helpers.js'
import { parseRangeResponse } from './parsers.js'
import { Adapter } from './adapters/Adapter.js'
import { Backbone } from './backbones/Backbone.js'
import { GraphicsBackward } from './backwards/GraphicsBackward.js'
import { KernelBackward } from './backwards/KernelBackward.js'
import { ChatTemplate } from './chats/ChatTemplate.js'
import { Drafter } from './drafters/Drafter.js'
import { Encoder } from './encoders/Encoder.js'
import { SerialExecutor } from './executors/SerialExecutor.js'
import { ThreadExecutor } from './executors/ThreadExecutor.js'
import { Qwen35Format } from './formats/Qwen35Format.js'
import { GraphicsForward } from './forwards/GraphicsForward.js'
import { KernelForward } from './forwards/KernelForward.js'
import { Head } from './heads/Head.js'
import { InferJudge } from './judges/InferJudge.js'
import { SchemaMask } from './masks/SchemaMask.js'
import { BackbonePool } from './pools/BackbonePool.js'
import { InferProvider } from './providers/InferProvider.js'
import { Sampler } from './samplers/Sampler.js'
import { BatchScheduler } from './schedulers/BatchScheduler.js'
import { Section } from './sections/Section.js'
import { HTTPSource } from './sources/HTTPSource.js'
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
 * `computeWeightLayout` and the `computeRoundLayout` region after it, and shared when the executor's
 * `shared` is `true`, compiles the kernel for
 * the mode, and starts the executor. The memory holds
 * every block, so one backbone embeds at every depth from 1 to `architecture.layers`. Rejects with
 * the `ARGUMENT` code for a `limit` or `slots` that is not a positive integer or whose memory exceeds one
 * WebAssembly memory of `KERNEL_PAGES` pages, the `ABORT` code when the signal aborts, the `FORMAT`
 * code for a file that is not a Llama or Qwen3.5 base the forward reads or that exceeds that memory
 * at a limit of 1, the `SOURCE` code
 * for a read the source refuses, and the `HOST` code where a file of fewer than `SHA256_LIMIT` bytes
 * loads on a host that withholds `crypto.subtle`; each of those leaves the executor unstarted. When
 * the executor's start fails, it destroys the executor and rejects with the start's failure.
 *
 * With a `forward` function, it creates the backbone's forward seam over the context and the weights
 * once the executor has started, passing the load's signal; when that creation or the backbone's
 * construction rejects, it destroys any created forward and the executor and rejects with that failure.
 * Without one, the backbone runs a `KernelForward` over the executor.
 *
 * The file is read in order, in pieces of a power-of-two length, at most `LOAD_PIECES` of them as
 * that constant states, and each read starts on a piece boundary of a cached source whose pieces are
 * a power of two long. After each piece the load emits `load` with the bytes read so far and the file's size, to the
 * `on` hooks alone, through an emitter of its own that routes a listener's throw to `error`; the last
 * piece's event reports the size, and a file of 0 bytes reports one event of 0 bytes. The backbone
 * it returns takes the same `on` and `error`.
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
 * the most cache slots the backbone keeps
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
	const { executor, signal, adapter, patch } = input
	const strict = input.strict ?? false
	const limit = input.limit ?? BACKBONE_LIMIT
	checkCount(limit, 'A backbone', 'limit')
	if (input.slots !== undefined) checkCount(input.slots, 'A backbone', 'slots')
	if (adapter !== undefined && !isFiniteNumber(adapter.scale)) {
		throw new InferError(
			`A backbone adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
			{ code: 'ARGUMENT', context: { scale: adapter.scale } },
		)
	}
	checkSignal(signal, 'The backbone load')
	const { size } = source
	const emitter = createEmitter<BackboneEventMap>(input)
	const piece = Math.min(PIECE_LIMIT, 2 ** Math.max(0, Math.ceil(Math.log2(size / LOAD_PIECES))))
	const bytes = new Uint8Array(size)
	for (const [offset, length] of size === 0 ? [[0, 0] as const] : computePieces(0, size, piece)) {
		bytes.set(await source.read(offset, length, signal), offset)
		emitter.emit('load', offset + length, size)
	}
	const digest = await digestBytes(bytes)
	checkSignal(signal, 'The backbone load')
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	if (adapter !== undefined) checkAdapterBinding(adapter, architecture, digest)
	if (patch !== undefined) checkSectionBinding(patch, architecture, digest)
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
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: executor.shared,
	})
	writeWeights(memory, bytes, header, weights)
	const module = compileKernel(strict, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	try {
		await executor.start(context, signal)
		const forward = await input.forward?.(
			{
				context,
				weights,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
			},
			signal,
		)
		try {
			const output = LLAMA_TENSORS['lm_head.weight']
			const tied = !header.tensors.some((tensor) => tensor.name === output)
			return new Backbone({
				context,
				weights,
				executor,
				digest,
				tokenizer,
				tied,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
				...(forward === undefined ? {} : { forward }),
				...(input.on === undefined ? {} : { on: input.on }),
				...(input.error === undefined ? {} : { error: input.error }),
				...(input.slots === undefined ? {} : { slots: input.slots }),
				...(input.pager === undefined ? {} : { pager: input.pager }),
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
	checkCount(options.size, 'A backbone pool', 'size')
	return new BackbonePool(await options.create(0), options)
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
	const { executor, signal } = input
	const strict = input.strict ?? false
	const limit = input.limit ?? ENCODER_LIMIT
	checkCount(limit, 'An encoder', 'limit')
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
		...(module === undefined ? {} : { module }),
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
	const { backbone, executor, signal } = input
	const count = input.count ?? DRAFTER_COUNT
	const { strict, limit } = backbone
	checkCount(count, 'A drafter', 'count')
	checkSignal(signal, 'The drafter load')
	const [bytes, digest, header] = await readGGUFFile(source, 'The drafter load', signal)
	const architecture = readDrafterArchitecture(header.metadata)
	checkDrafterBinding(architecture, backbone.architecture)
	const most = KERNEL_PAGES * MEMORY_PAGE
	const regions = 4 * computeMemoryLength(architecture, limit)
	const weights =
		regions > most ? undefined : computeDrafterLayout(architecture, limit, header.tensors)
	const pages = Math.ceil((weights?.length ?? regions) / MEMORY_PAGE)
	if (weights === undefined || pages > KERNEL_PAGES) {
		throw new InferError(
			`The draft file at a limit of ${limit} needs ${pages} memory pages; one WebAssembly memory holds ${KERNEL_PAGES}.`,
			{ code: 'ARGUMENT', context: { limit, pages } },
		)
	}
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: executor.shared })
	writeDrafterWeights(memory, bytes, header, weights)
	const module = compileKernel(strict, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	try {
		await executor.start(context, signal)
	} catch (error) {
		await executor.destroy()
		throw error
	}
	return new Drafter({ context, weights, executor, digest, base: backbone.digest, count })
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
	const { backbone, signal } = input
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
	if (input?.scale !== undefined && !isFiniteNumber(input.scale)) {
		throw new InferError(
			`An adapter needs a finite scale; it received ${renderNumber(input.scale)}.`,
			{ code: 'ARGUMENT', context: { scale: input.scale } },
		)
	}
	checkSignal(input?.signal, 'The adapter load')
	const options = await readAdapter(source, input?.signal)
	const adapter = new Adapter(
		input?.scale === undefined ? options : { ...options, scale: input.scale },
	)
	if (input?.backbone !== undefined) {
		checkAdapterBinding(adapter, input.backbone.architecture, input.backbone.digest)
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
	checkSignal(input?.signal, 'The section patch load')
	const options = await readSection(source, input?.signal)
	const patch = new Section(options)
	if (input?.backbone !== undefined) {
		checkSectionBinding(patch, input.backbone.architecture, input.backbone.digest)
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
export function createInferProvider(options: InferProviderOptions): ProviderInterface {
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
	const { signal, ...request } = input ?? {}
	checkSignal(signal, 'The read')
	const address = String(url)
	const response = await requestRange(
		request.fetch ?? globalThis.fetch,
		address,
		buildRangeHeaders(request.headers, 0, 0),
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
	return new HTTPSource(url, { ...request, size: range[2] })
}

/**
 * Creates a schema mask that enforces a compiled `SchemaGrammar` over next-token logits, behind
 * `SchemaMaskInterface`.
 *
 * @remarks
 * Throws with the `ARGUMENT` code when `options.grammar` is not a valid compiled `SchemaGrammar` or
 * `options.vocabulary` is not a positive integer.
 *
 * @param options - The compiled grammar, tokenizer, and optional vocabulary size
 * @returns The schema mask
 *
 * @example
 * ```ts
 * const mask = createSchemaMask({ grammar: compileSchemaGrammar({ type: 'boolean' }), tokenizer })
 * const state = mask.reset()
 * mask.accepts(state) // false
 * ```
 */
export function createSchemaMask(options: SchemaMaskOptions): SchemaMaskInterface {
	return new SchemaMask(options)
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
	const { slots, signal } = input
	const limit = input.limit ?? BACKBONE_LIMIT
	checkCount(slots, 'Shared weights', 'slots')
	checkCount(limit, 'Shared weights', 'limit')
	checkSignal(signal, 'The shared weights load')
	const { size } = source
	const emitter = createEmitter<BackboneEventMap>(input)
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
	const { slot, executor, signal, adapter, patch } = input
	const strict = input.strict ?? false
	if (!Number.isInteger(slot) || slot < 0 || slot >= shared.offsets.length) {
		throw new InferError(
			`A shared backbone slot must be an integer from 0 to ${shared.offsets.length - 1}; it received ${String(slot)}.`,
			{ code: 'ARGUMENT', context: { slot, slots: shared.offsets.length } },
		)
	}
	if (input.slots !== undefined) checkCount(input.slots, 'A backbone', 'slots')
	if (adapter !== undefined) {
		if (!isFiniteNumber(adapter.scale)) {
			throw new InferError(
				`A backbone adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: adapter.scale } },
			)
		}
		checkAdapterBinding(adapter, shared.architecture, shared.digest)
	}
	if (patch !== undefined) {
		checkSectionBinding(patch, shared.architecture, shared.digest)
	}
	checkSignal(signal, 'The shared backbone bind')
	const offset = shared.offsets[slot] ?? 0
	const module = compileKernel(strict, true)
	const context: ExecutorContext = {
		memory: shared.memory,
		strict,
		architecture: shared.architecture,
		limit: shared.limit,
		...(offset === 0 ? {} : { offset }),
		...(module === undefined ? {} : { module }),
	}
	try {
		await executor.start(context, signal)
		const forward = await input.forward?.(
			{
				context,
				weights: shared.weights,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
			},
			signal,
		)
		try {
			return new Backbone({
				context,
				weights: shared.weights,
				executor,
				digest: shared.digest,
				tokenizer: shared.tokenizer,
				tied: shared.tied,
				...(adapter === undefined ? {} : { adapter }),
				...(patch === undefined ? {} : { patch }),
				...(forward === undefined ? {} : { forward }),
				...(input.on === undefined ? {} : { on: input.on }),
				...(input.error === undefined ? {} : { error: input.error }),
				...(input.slots === undefined ? {} : { slots: input.slots }),
				...(input.pager === undefined ? {} : { pager: input.pager }),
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
 * `ARGUMENT` code for a `chunk` or a `taper` that is no positive integer, as the forward's
 * constructor refuses it; with the `DEVICE` code when the host offers no adapter for the request,
 * the adapter refuses the device, the device's limits cannot hold the plan, or the weights' write
 * reports a validation or an out-of-memory error; and with the `ABORT` code when the signal
 * aborts. When `options.device` is omitted, destroys the created device on any startup rejection
 * and on `destroy()`. When `options.device` is supplied, frees only internal GPU buffers and
 * leaves the caller's device alive.
 *
 * @param options - The context and weights the forward runs over, optional borrowed device,
 * adapter request, device limits, optional shader feature overrides, and chunk/taper bounds.
 * Default chunk: `FORWARD_CHUNK`; default taper: `FORWARD_TAPER`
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
	options: GraphicsForwardOptions,
	signal?: AbortSignal,
): Promise<SelectForwardInterface & BatchForwardInterface> {
	checkSignal(signal, 'The graphics forward')
	if (options.device !== undefined) {
		const device = options.device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const forward = await Promise.resolve()
			.then(() => new GraphicsForward(device, options))
			.catch(async (cause: unknown) => {
				await device.popErrorScope().catch(() => null)
				await device.popErrorScope().catch(() => null)
				throw cause
			})
		try {
			await forward.warmup()
			await device.queue.onSubmittedWorkDone()
		} catch (cause) {
			await device.popErrorScope().catch(() => null)
			await device.popErrorScope().catch(() => null)
			await forward.destroy()
			throw cause
		}
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			await forward.destroy()
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		try {
			checkSignal(signal, 'The graphics forward')
		} catch (cause) {
			await forward.destroy()
			throw cause
		}
		return forward
	}
	const host: { readonly gpu?: GPU } | undefined =
		typeof globalThis.navigator === 'object' && globalThis.navigator !== null
			? globalThis.navigator
			: undefined
	const gpu = host?.gpu
	if (gpu === undefined) {
		throw new InferError('The host offers no WebGPU, which the graphics forward runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const adapter = await gpu.requestAdapter(options.request ?? {})
	if (adapter === null) {
		throw new InferError('The host offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: options.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics forward')
	const requiredFeatures = resolveRequiredFeatures(adapter, options.features)
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), options.limits),
			...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
		})
		.catch((cause: unknown) => {
			throw new InferError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: options.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const forward = new GraphicsForward(device, options)
		await forward.warmup()
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics forward')
		return forward
	} catch (cause) {
		device.destroy()
		throw cause
	}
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
	options: GraphicsBackwardOptions,
	signal?: AbortSignal,
): Promise<BackwardInterface> {
	checkSignal(signal, 'The graphics backward engine')
	if (options.device !== undefined) {
		const device = options.device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const backward = await Promise.resolve()
			.then(() => new GraphicsBackward(device, options))
			.catch(async (cause: unknown) => {
				await device.popErrorScope().catch(() => null)
				await device.popErrorScope().catch(() => null)
				throw cause
			})
		try {
			await device.queue.onSubmittedWorkDone()
		} catch (cause) {
			await device.popErrorScope().catch(() => null)
			await device.popErrorScope().catch(() => null)
			await backward.destroy()
			throw cause
		}
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			await backward.destroy()
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		try {
			checkSignal(signal, 'The graphics backward engine')
		} catch (cause) {
			await backward.destroy()
			throw cause
		}
		return backward
	}
	const host: { readonly gpu?: GPU } | undefined =
		typeof globalThis.navigator === 'object' && globalThis.navigator !== null
			? globalThis.navigator
			: undefined
	const gpu = host?.gpu
	if (gpu === undefined) {
		throw new InferError('The host offers no WebGPU, which the graphics backward engine runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const adapter = await gpu.requestAdapter(options.request ?? {})
	if (adapter === null) {
		throw new InferError('The host offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: options.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics backward engine')
	const requiredFeatures = resolveRequiredFeatures(adapter, options.features)
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), options.limits),
			...(requiredFeatures.length === 0 ? {} : { requiredFeatures: [...requiredFeatures] }),
		})
		.catch((cause: unknown) => {
			throw new InferError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: options.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const backward = new GraphicsBackward(device, options)
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new InferError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics backward engine')
		return backward
	} catch (cause) {
		device.destroy()
		throw cause
	}
}
