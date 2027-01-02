import type {
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
	ThinkingReplay,
} from '@orkestrel/agent'
import type { JSONSchema } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type { Raster } from '@orkestrel/image'
import type {
	PDFGridPreset,
	PDFJob,
	PDFJobOutcome,
	PDFLimitInput,
	PDFPageCategory,
	PDFPageProfile,
	PDFTextPage,
} from '@orkestrel/pdf'
import type { WGSLFieldMap, WGSLSlotMap, WGSLStatementInterface } from '@orkestrel/wgsl'
import type {
	ACTIVATION_FORMATS,
	ADAPTER_GROUPS,
	ADAPTER_SLOTS,
	ADAPTER_TARGETS,
	ARCHITECTURE_FAMILIES,
	CACHE_FORMATS,
	CLIP_ACTIVATIONS,
	DELTA_FORMATS,
	DEVICE_REFUSALS,
	DEVICE_TIERS,
	DIFFUSER_ADAPTER_TARGETS,
	DIFFUSER_PREDICTIONS,
	DIFFUSER_PROGRAMS,
	DIFFUSER_SPACINGS,
	FORWARD_OUTCOMES,
	FORWARD_RUNTIMES,
	GGUF_ENCODINGS,
	GGUF_FORMATS,
	HOST_MODES,
	HOST_REFUSALS,
	HOST_SIDES,
	HOST_SIMDS,
	INFER_ERROR_CODES,
	INFER_METRICS,
	PASS_PROGRAMS,
	QUANTIZATION_FORMATS,
	QUANTIZATION_RECIPES,
	SAFETENSORS_FORMATS,
	SECTION_FORMATS,
	SECTION_TARGETS,
	STACKED_TARGETS,
	VERDICT_STATUSES,
} from './constants.js'

/**
 * Names the condition an infer failure carries, one of the `INFER_ERROR_CODES` members.
 *
 * @example
 * ```ts
 * const code: InferErrorCode = 'FORMAT'
 * ```
 */
export type InferErrorCode = (typeof INFER_ERROR_CODES)[number]

/**
 * Carries structured facts about an infer failure beside its message.
 *
 * @example
 * ```ts
 * const context: InferErrorContext = { offset: 8, length: 4 }
 * ```
 */
export type InferErrorContext = Readonly<Record<string, unknown>>

/**
 * Carries one row of a check's fault table: the facts the row adds to the refusal's context, whether
 * the checked value passes, and the text that names the fault.
 *
 * @remarks
 * `checkFaults` refuses with every row whose `valid` is `false`, in table order.
 *
 * @example
 * ```ts
 * const fault: CheckFault = [{ limit: 0 }, false, 'its limit is 0, not a positive integer']
 * ```
 */
export type CheckFault = readonly [detail: InferErrorContext, valid: boolean, fault: string]

/**
 * Configures one infer failure's condition, optional context, and optional cause.
 *
 * @example
 * ```ts
 * const options: InferErrorOptions = { code: 'SOURCE', context: { offset: 0 } }
 * ```
 */
export interface InferErrorOptions {
	/** Names the failure's condition. */
	readonly code: InferErrorCode
	/** Holds the values that locate the failure. */
	readonly context?: InferErrorContext
	/** Holds the failure this one wraps, kept without coercion. */
	readonly cause?: unknown
}

/**
 * Names a lowercase hexadecimal SHA-256 digest: of a model file, of a training dataset, or of a
 * question's content.
 *
 * @remarks
 * Every digest is computed through `digestBytes`: below `SHA256_LIMIT` bytes through
 * `crypto.subtle.digest('SHA-256', bytes)`, which Node and every secure-context page expose as a
 * global, and from it through `updateSHA256`, so `src/core` computes it with no host import. A question's
 * signature is the digest of its canonical content, so a head binds to what a question asks and never
 * to the id a caller keys it by.
 *
 * @example
 * ```ts
 * const digest: Digest = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
 * ```
 */
export type Digest = string

/**
 * Holds a SHA-256 computation between the pieces it absorbs.
 *
 * @remarks
 * `words` are the eight chaining words after every whole 64-byte block absorbed so far, `tail` the
 * fewer than 64 bytes after them, and `length` the count of bytes absorbed. `updateSHA256` returns a
 * fresh state and `finishSHA256` its digest; `SHA256_START` is the empty state.
 *
 * @example
 * ```ts
 * const state: SHA256State = updateSHA256(SHA256_START, new TextEncoder().encode('abc'))
 * ```
 */
export interface SHA256State {
	/** Holds the eight chaining words, each an unsigned 32-bit integer. */
	readonly words: readonly number[]
	/** Holds the bytes after the last whole block, fewer than 64. */
	readonly tail: Uint8Array
	/** Holds the count of bytes absorbed. */
	readonly length: number
}

/**
 * Reads bytes of one model file by offset and length.
 *
 * @remarks
 * The seam the runtime reads a file through. `src/core` ships an in-memory source and a source over
 * HTTP range requests, and `src/server` a file source. A read returns a fresh array the caller owns,
 * and refuses a range past `size` with the `SOURCE` code.
 *
 * @example
 * ```ts
 * const magic = await source.read(0, 4, signal) // the GGUF magic bytes
 * ```
 */
export interface ByteSourceInterface {
	/** Holds the file's length in bytes. */
	readonly size: number
	/**
	 * Reads `length` bytes starting at `offset`.
	 *
	 * @param offset - The first byte to read
	 * @param length - The number of bytes to read
	 * @param signal - Cancels the read; it then rejects with the `ABORT` code
	 * @returns A fresh array of exactly `length` bytes
	 */
	read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>>
}

/**
 * Configures a byte source that reads a model file through HTTP range requests.
 *
 * @remarks
 * `size` is the file's length in bytes, a non-negative integer; `createHTTPSource` reads it from the
 * server. `headers` are sent with every request, such as an `authorization` header for a private
 * host. `fetch` replaces the global `fetch`. Default: `globalThis.fetch`. `piece` is the most bytes
 * one range request asks for, an integer from 1 to `PIECE_LIMIT`; a longer read sends one request
 * per piece, in order. Default: `PIECE_LIMIT`.
 *
 * @example
 * ```ts
 * const options: HTTPSourceOptions = { size: 269_060_552, headers: { authorization: `Bearer ${token}` } }
 * ```
 */
export interface HTTPSourceOptions {
	/** Holds the file's length in bytes. */
	readonly size: number
	/** Holds the headers each request sends. */
	readonly headers?: Readonly<Record<string, string>>
	/** Holds the function each request is sent through. */
	readonly fetch?: typeof fetch
	/** Holds the most bytes one range request asks for. */
	readonly piece?: number
}

/**
 * Carries what `createHTTPSource` reads a file's size with: the request headers, the `fetch`
 * function, and the request's signal.
 *
 * @remarks
 * `headers` and `fetch` serve the one-byte range request that reads the file's size, and the source
 * keeps both for every later read, as `HTTPSourceOptions` states. `signal` cancels that first request
 * alone.
 *
 * @example
 * ```ts
 * const input: HTTPSourceInput = { headers: { authorization: `Bearer ${token}` }, signal }
 * ```
 */
export interface HTTPSourceInput {
	/** Holds the headers each request sends. */
	readonly headers?: Readonly<Record<string, string>>
	/** Holds the function each request is sent through. */
	readonly fetch?: typeof fetch
	/** Cancels the request that reads the file's size. */
	readonly signal?: AbortSignal
}

/**
 * Names a GGUF metadata value encoding, one of the `GGUF_ENCODINGS` keys.
 *
 * @example
 * ```ts
 * const encoding: GGUFEncoding = 'uint32'
 * ```
 */
export type GGUFEncoding = keyof typeof GGUF_ENCODINGS

/**
 * Names the GGUF encodings a JavaScript number holds exactly.
 *
 * @example
 * ```ts
 * const encoding: GGUFNumberEncoding = 'float32'
 * ```
 */
export type GGUFNumberEncoding = Exclude<
	GGUFEncoding,
	'bool' | 'string' | 'array' | 'uint64' | 'int64'
>

/**
 * Names the GGUF 64-bit integer encodings, which a value holds as a `bigint`.
 *
 * @example
 * ```ts
 * const encoding: GGUFBigIntEncoding = 'uint64'
 * ```
 */
export type GGUFBigIntEncoding = Extract<GGUFEncoding, 'uint64' | 'int64'>

/**
 * Carries one GGUF metadata value with the encoding the file stores it in.
 *
 * @remarks
 * An array carries its element encoding under `element`. The reader refuses an array of arrays
 * with the `FORMAT` code, because a Llama-style file holds none.
 *
 * @example
 * ```ts
 * const value: GGUFValue = { encoding: 'uint32', value: 30 }
 * const tokens: GGUFValue = { encoding: 'array', element: 'string', value: ['<|endoftext|>'] }
 * ```
 */
export type GGUFValue =
	| { readonly encoding: GGUFNumberEncoding; readonly value: number }
	| { readonly encoding: GGUFBigIntEncoding; readonly value: bigint }
	| { readonly encoding: 'bool'; readonly value: boolean }
	| { readonly encoding: 'string'; readonly value: string }
	| {
			readonly encoding: 'array'
			readonly element: GGUFNumberEncoding
			readonly value: readonly number[]
	  }
	| {
			readonly encoding: 'array'
			readonly element: GGUFBigIntEncoding
			readonly value: readonly bigint[]
	  }
	| { readonly encoding: 'array'; readonly element: 'bool'; readonly value: readonly boolean[] }
	| { readonly encoding: 'array'; readonly element: 'string'; readonly value: readonly string[] }

/**
 * Names a tensor format the runtime reads, one of the `GGUF_FORMATS` keys.
 *
 * @remarks
 * `F32`, `F16`, and `BF16` store one value an element; `Q5_0`, `Q8_0`, `Q4_K`, and `Q6_K` store
 * blocks of quantized weights, as `GGUF_BLOCKS` sizes them. `Q8_K` is no member: llama.cpp writes
 * it only for activations, and the reader refuses a tensor that stores it.
 *
 * @example
 * ```ts
 * const format: GGUFFormat = 'Q4_K'
 * ```
 */
export type GGUFFormat = keyof typeof GGUF_FORMATS

/**
 * Names a tensor format a safetensors checkpoint stores, one of the `SAFETENSORS_FORMATS` members.
 *
 * @remarks
 * Each member is also a `GGUFFormat`. The block-quantized GGUF formats are no member, so a
 * checkpoint tensor in one fails to compile.
 *
 * @example
 * ```ts
 * const format: SafetensorsFormat = 'BF16'
 * ```
 */
export type SafetensorsFormat = (typeof SAFETENSORS_FORMATS)[number]

/**
 * Describes one tensor a safetensors header lists, as a GGUF tensor record whose format is a
 * `SafetensorsFormat`.
 *
 * @example
 * ```ts
 * const tensor: SafetensorsTensor = { name: 'w', dimensions: [3, 2], format: 'BF16', offset: 0 }
 * ```
 */
export interface SafetensorsTensor extends GGUFTensor {
	/** Holds the tensor's format; mirrors the safetensors `dtype` field. */
	readonly format: SafetensorsFormat
}

/**
 * Describes one tensor a GGUF file holds.
 *
 * @remarks
 * The tensor's data takes `dimensions[0] / GGUF_BLOCKS[format].elements` blocks a row, so its
 * innermost extent is a whole number of its format's blocks.
 *
 * @example
 * ```ts
 * const tensor: GGUFTensor = {
 * 	name: 'blk.0.ffn_down.weight',
 * 	dimensions: [1536, 576],
 * 	format: 'Q6_K',
 * 	offset: 0,
 * }
 * ```
 */
export interface GGUFTensor {
	/** Holds the tensor's name, such as `blk.0.attn_q.weight`. */
	readonly name: string
	/** Holds the extent of each dimension, innermost first, as GGUF stores them. */
	readonly dimensions: readonly number[]
	/** Holds the tensor's format; mirrors the GGUF `ggml_type` field. */
	readonly format: GGUFFormat
	/** Holds the tensor's byte offset from the start of the tensor data, as GGUF stores it. */
	readonly offset: number
}

/**
 * Describes the header of a GGUF file: its version, its metadata, and its tensor records.
 *
 * @remarks
 * Base metadata is foreign, so a reader validates only the keys it reads. `offset` is where the
 * tensor data begins, aligned to the file's `general.alignment`.
 *
 * @example
 * ```ts
 * header.metadata.get('general.architecture') // { encoding: 'string', value: 'llama' }
 * header.tensors.length // 272
 * ```
 */
export interface GGUFHeader {
	/** Holds the GGUF format version. */
	readonly version: number
	/** Holds each metadata value by key, in file order. */
	readonly metadata: ReadonlyMap<string, GGUFValue>
	/** Holds each tensor record, in file order. */
	readonly tensors: readonly GGUFTensor[]
	/** Holds the byte offset in the file where the tensor data begins. */
	readonly offset: number
}

/**
 * Describes one tensor a Hugging Face checkpoint stores, under its checkpoint name, with its data.
 *
 * @remarks
 * A checkpoint reader returns these for one safetensors file or for every shard an index names,
 * whatever architecture the checkpoint holds. `bytes` views the caller's file without a copy.
 *
 * @example
 * ```ts
 * const tensor: CheckpointTensor = {
 * 	name: 'model.norm.weight',
 * 	dimensions: [576],
 * 	format: 'BF16',
 * 	bytes: new Uint8Array(1152),
 * }
 * ```
 */
export interface CheckpointTensor {
	/** Holds the tensor's checkpoint name, such as `model.layers.0.self_attn.q_proj.weight`. */
	readonly name: string
	/** Holds the extent of each dimension, innermost first, as GGUF orders them. */
	readonly dimensions: readonly number[]
	/** Holds the tensor's element format; mirrors the safetensors `dtype` field. */
	readonly format: SafetensorsFormat
	/** Holds the tensor's little-endian data. */
	readonly bytes: Uint8Array
}

/**
 * Names the checkpoint weight layout supplied to `streamBase`: one safetensors file, or shards
 * mapped beside a `model.safetensors.index.json` text.
 *
 * @example
 * ```ts
 * const source: BaseImportSource = { layout: 'single', weights }
 * ```
 */
export type BaseImportSource =
	| {
			/** Identifies a single-file safetensors checkpoint. */
			readonly layout: 'single'
			/** Holds the `model.safetensors` byte source. */
			readonly weights: ByteSourceInterface
	  }
	| {
			/** Identifies a sharded safetensors checkpoint backed by an index file. */
			readonly layout: 'sharded'
			/** Holds the `model.safetensors.index.json` text. */
			readonly index: string
			/** Maps each shard filename named in `index` to its byte source. */
			readonly shards: ReadonlyMap<string, ByteSourceInterface>
	  }

/**
 * Configures streaming conversion of a Hugging Face Llama or Qwen3.5 safetensors base checkpoint
 * into GGUF byte chunks through `streamBase`.
 *
 * @remarks
 * - `source` — the single or sharded safetensors byte source(s).
 * - `tokenizer` — the `tokenizer.json` text.
 * - `config` — the `config.json` text.
 * - `settings` — optional `tokenizer_config.json` text.
 * - `template` — optional standalone `chat_template.jinja` text used when `tokenizer_config.json`
 *   provides no `chat_template`.
 * - `recipe` — optional quantization recipe (`'Q8_0'` or `'Q4_K_M'`) applied while streaming the
 *   imported base model.
 * - `chunk` — maximum tensor slice size in bytes per yielded chunk. Default: `IMPORT_CHUNK`.
 * - `progress` — optional callback receiving cumulative GGUF bytes emitted and total output byte
 *   length.
 * - `signal` — cancels the stream; rejects with the `ABORT` code.
 *
 * @example
 * ```ts
 * const input: BaseImportInput = { source: { layout: 'single', weights }, tokenizer, config }
 * ```
 */
export interface BaseImportInput {
	/** Holds the single or sharded safetensors byte source. */
	readonly source: BaseImportSource
	/** Holds the `tokenizer.json` text. */
	readonly tokenizer: string
	/** Holds the `config.json` text. */
	readonly config: string
	/** Holds the optional `tokenizer_config.json` text. */
	readonly settings?: string
	/** Holds the optional standalone `chat_template.jinja` text. */
	readonly template?: string
	/** Holds the optional quantization recipe applied during streaming conversion. */
	readonly recipe?: QuantizationRecipe
	/** Holds the maximum slice length in bytes per yielded chunk. */
	readonly chunk?: number
	/** Receives cumulative GGUF bytes emitted and total output byte length. */
	readonly progress?: (bytes: number, size: number) => void
	/** Cancels the stream; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Names a GGUF base quantization recipe, one of the `QUANTIZATION_RECIPES` keys.
 *
 * @example
 * ```ts
 * const recipe: QuantizationRecipe = 'Q4_K_M'
 * ```
 */
export type QuantizationRecipe = keyof typeof QUANTIZATION_RECIPES

/**
 * Names a quantized GGUF tensor format emitted by the quantizer, one of `QUANTIZATION_FORMATS`.
 *
 * @example
 * ```ts
 * const format: QuantizationFormat = 'Q4_K'
 * ```
 */
export type QuantizationFormat = (typeof QUANTIZATION_FORMATS)[number]

/**
 * Carries the inputs `streamQuantizedBase` needs to stream-quantize an unquantized GGUF base
 * `ByteSourceInterface` into a quantized GGUF byte stream.
 *
 * @remarks
 * - `source` — unquantized GGUF base file `ByteSourceInterface`.
 * - `recipe` — target quantization recipe (`'Q8_0'` or `'Q4_K_M'`).
 * - `chunk` — maximum read/strip size hint in bytes. Default: `IMPORT_CHUNK`.
 * - `progress` — optional callback receiving cumulative GGUF bytes emitted and total output byte
 *   length.
 * - `signal` — cancels the stream; rejects with the `ABORT` code.
 *
 * @example
 * ```ts
 * const input: BaseQuantizeInput = { source, recipe: 'Q4_K_M' }
 * ```
 */
export interface BaseQuantizeInput {
	/** Holds the unquantized GGUF byte source. */
	readonly source: ByteSourceInterface
	/** Holds the target quantization recipe. */
	readonly recipe: QuantizationRecipe
	/** Holds the maximum strip length hint in bytes. */
	readonly chunk?: number
	/** Receives cumulative GGUF bytes emitted and total output byte length. */
	readonly progress?: (bytes: number, size: number) => void
	/** Cancels the stream; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Names a decoder family the metadata reader reads, one of the `ARCHITECTURE_FAMILIES` keys; mirrors
 * `general.architecture`.
 *
 * @example
 * ```ts
 * const family: ArchitectureFamily = 'qwen35'
 * ```
 */
export type ArchitectureFamily = keyof typeof ARCHITECTURE_FAMILIES

/**
 * Names what a decoder block mixes its tokens with: causal attention, or the gated delta rule.
 *
 * @remarks
 * `computeMixers` derives each block's mixer from the architecture, which stores none of them.
 *
 * @example
 * ```ts
 * const mixer: BlockMixer = 'delta'
 * ```
 */
export type BlockMixer = 'attention' | 'delta'

/**
 * Describes the gated delta blocks of a hybrid decoder, as the file's `ssm.*` keys record them, and
 * how often an attention block takes a delta block's place.
 *
 * @remarks
 * Block `i` is an attention block when `interval` divides `i + 1`, and a delta block otherwise.
 * `interval` mirrors `full_attention_interval`, `keys` mirrors `ssm.group_count`, `values` mirrors
 * `ssm.time_step_rank`, `head` mirrors `ssm.state_size`, and `taps` mirrors `ssm.conv_kernel`. Value
 * head `j` reads key head `j % keys`.
 *
 * @example
 * ```ts
 * const delta: DeltaBlock = { interval: 4, keys: 16, values: 16, head: 128, taps: 4 }
 * ```
 */
export interface DeltaBlock {
	/** Holds the number of blocks from one attention block to the next. */
	readonly interval: number
	/** Holds the number of query heads, and of key heads. */
	readonly keys: number
	/** Holds the number of value heads, each with a matrix of its own. */
	readonly values: number
	/** Holds the width of every query, key, and value head. */
	readonly head: number
	/** Holds the number of tokens the causal convolution reads for each channel. */
	readonly taps: number
}

/**
 * Describes the routed mixture-of-experts feed-forward block shape of a sparse decoder, as its
 * `expert_count` and `expert_used_count` metadata keys record it.
 *
 * @example
 * ```ts
 * const moe: MoEBlock = { experts: 32, active: 8 }
 * ```
 */
export interface MoEBlock {
	/** Holds the total number of routed experts in each block. */
	readonly experts: number
	/** Holds the number of routed experts activated per token. */
	readonly active: number
}

/**
 * Holds explicit scalar multipliers applied to token embeddings, attention dot products, residual
 * updates, and final vocabulary logits.
 *
 * @remarks
 * `embedding` mirrors `embedding_scale`, `attention` mirrors `attention.scale`, `residual` mirrors
 * `residual_scale`, and `logit` mirrors `logit_scale` (by which final logits are divided).
 *
 * @example
 * ```ts
 * const scales: ArchitectureScales = { embedding: 12, attention: 0.015625, residual: 0.22, logit: 6 }
 * ```
 */
export interface ArchitectureScales {
	/** Holds the positive scalar multiplier applied to token embedding rows. */
	readonly embedding: number
	/** Holds the positive scalar multiplier applied to query-key dot products. */
	readonly attention: number
	/** Holds the positive scalar multiplier applied to attention and feed-forward residual additions. */
	readonly residual: number
	/** Holds the positive divisor applied to final vocabulary logits. */
	readonly logit: number
}

/**
 * Describes a decoder, as a base file's `general.architecture` and family-prefixed metadata keys
 * record it.
 *
 * @remarks
 * `family` mirrors `general.architecture`, and every other key carries it as its prefix, such as
 * `llama.block_count`. `dimension` mirrors `embedding_length`, `layers` mirrors `block_count` less
 * `nextn_predict_layers`, `queries` mirrors `attention.head_count`, `groups` mirrors
 * `attention.head_count_kv`, `head` mirrors `attention.key_length`, `rotary` mirrors
 * `rope.dimension_count`, `width` mirrors `feed_forward_length`, `vocabulary` mirrors `vocab_size` or
 * the tokenizer's token count, `theta` mirrors `rope.freq_base`, and `epsilon` mirrors
 * `attention.layer_norm_rms_epsilon`. `sections` mirrors `rope.dimension_sections`: how many rotary
 * pairs turn by each axis of a `RotaryPosition`, time first, which an image's rows need. In the
 * `llama` family `head` is `dimension / queries`, `rotary` is `head`, and `delta` and `sections` are
 * absent. What the family alone implies is in `ARCHITECTURE_FAMILIES`, and which mixer each block
 * runs is what `computeMixers` derives from `delta`.
 *
 * @example
 * ```ts
 * const architecture: Architecture = {
 * 	family: 'llama',
 * 	dimension: 576,
 * 	layers: 30,
 * 	queries: 9,
 * 	groups: 3,
 * 	head: 64,
 * 	rotary: 64,
 * 	width: 1536,
 * 	vocabulary: 49152,
 * 	theta: 100000,
 * 	epsilon: 1e-5,
 * }
 * ```
 */
export interface Architecture {
	/** Names the decoder family. */
	readonly family: ArchitectureFamily
	/** Holds the width of the residual stream. */
	readonly dimension: number
	/** Holds the number of decoder blocks. */
	readonly layers: number
	/** Holds the number of query heads in each attention block. */
	readonly queries: number
	/** Holds the number of key-value heads each attention block shares among its query heads. */
	readonly groups: number
	/** Holds the width of each attention head. */
	readonly head: number
	/** Holds the number of leading elements of each query and key head that rotate by position. */
	readonly rotary: number
	/** Holds the inner width of each feed-forward block. */
	readonly width: number
	/** Holds the number of tokens the embedding holds. */
	readonly vocabulary: number
	/** Holds the rotary position embedding's frequency base. */
	readonly theta: number
	/** Holds the epsilon of each RMS normalization. */
	readonly epsilon: number
	/** Holds the shape of the gated delta blocks, or undefined where every block is an attention block. */
	readonly delta?: DeltaBlock
	/** Holds the rotary pairs each position axis turns, or undefined where every pair turns by one position. */
	readonly sections?: readonly number[]
	/** Holds the mixture-of-experts feed-forward shape, or undefined for dense feed-forward blocks. */
	readonly moe?: MoEBlock
	/** Holds explicit scalar multipliers for embeddings, attention, residuals, and logits. */
	readonly scales?: ArchitectureScales
	/** Holds the number of multi-token prediction blocks carried after the decoder blocks, or undefined when none are declared. */
	readonly predictors?: number
}

/**
 * Names how a head pools the per-token features into one feature.
 *
 * @remarks
 * `mean` averages the final-normed feature over the state's tokens. A head record carrying any other
 * value fails its contract with the `RECORD` code.
 *
 * @example
 * ```ts
 * const pooling: HeadPooling = 'mean'
 * ```
 */
export type HeadPooling = 'mean'

/**
 * Carries the calibration a head applies to its logits before the softmax.
 *
 * @example
 * ```ts
 * const calibration: Calibration = { temperature: 1.4, bias: [0, -0.2, 0.1] }
 * ```
 */
export interface Calibration {
	/** Holds the positive temperature each logit is divided by. */
	readonly temperature: number
	/** Holds the bias added to each label's calibrated logit, in label order. */
	readonly bias: readonly number[]
}

/**
 * Describes a head file's owned `orkestrel.*` record, which a reader admits whole.
 *
 * @remarks
 * `base` binds the head to the digest of the base file it was fitted on, and `depth` names the layer
 * whose pooled feature it reads. `signature` is the digest of the question content the head answers.
 * `dataset` is the digest of the rows it was fitted on, and `seed` the seed of that fit. `metrics`
 * holds the fit's named readings, such as a cross-validated AUC.
 *
 * @example
 * ```ts
 * const record: HeadRecord = {
 * 	base: baseDigest,
 * 	depth: 18,
 * 	pooling: 'mean',
 * 	signature: questionDigest,
 * 	labels: ['billing', 'bug', 'other'],
 * 	calibration: { temperature: 1.4, bias: [0, -0.2, 0.1] },
 * 	dataset: datasetDigest,
 * 	seed: 7,
 * 	metrics: { auc: 0.93 },
 * }
 * ```
 */
export interface HeadRecord {
	/** Holds the digest of the base file the head was fitted on. */
	readonly base: Digest
	/** Holds the number of decoder blocks the feature runs through. */
	readonly depth: number
	/** Holds how the feature pools the state's tokens. */
	readonly pooling: HeadPooling
	/** Holds the digest of the question content the head answers. */
	readonly signature: Digest
	/** Holds the labels the head distributes over, in output order. */
	readonly labels: readonly string[]
	/** Holds the temperature and per-label bias of the readout. */
	readonly calibration: Calibration
	/** Holds the digest of the rows the head was fitted on. */
	readonly dataset: Digest
	/** Holds the seed of the fit. */
	readonly seed: number
	/** Holds each named reading the fit recorded. */
	readonly metrics: Readonly<Record<string, number>>
}

/**
 * Carries a half-open UTF-16 code-unit interval `[start, end)` inside a prompt string.
 *
 * @example
 * ```ts
 * const range: TextRange = { start: 17, end: 27 }
 * ```
 */
export interface TextRange {
	/** Holds the inclusive UTF-16 start offset (`0 <= start <= end`). */
	readonly start: number
	/** Holds the exclusive UTF-16 end offset (`start <= end <= text.length`). */
	readonly end: number
}

/**
 * Configures one call to `TokenizerInterface.encode`: whether special tokens split out of the text,
 * and optional literal ranges inside which special-token matches stay ordinary text.
 *
 * @remarks
 * If `special` is `false`, no control or defined token splits out of the text. Default: `true`.
 * When `special` is `true`, `literal` names half-open UTF-16 ranges whose overlapping special-token
 * matches fall through to ordinary BPE with their surrounding text. Default: none.
 *
 * @example
 * ```ts
 * const options: TokenizerEncodeOptions = { special: true, literal: [{ start: 17, end: 27 }] }
 * ```
 */
export interface TokenizerEncodeOptions {
	/** If `true`, special tokens outside `literal` ranges encode as their special ids; if `false`, none do. */
	readonly special?: boolean
	/** Holds half-open UTF-16 ranges inside which special-token matches encode as ordinary text. */
	readonly literal?: readonly TextRange[]
}

/**
 * Encodes text into token ids and decodes token ids into text, as the base file's tokenizer
 * metadata defines.
 *
 * @example
 * ```ts
 * const tokens = tokenizer.encode('Refund my order')
 * tokenizer.decode(tokens) // 'Refund my order'
 * ```
 */
export interface TokenizerInterface {
	/**
	 * Holds the most UTF-8 bytes of text one token stands for, so a text of more than `limit * span`
	 * bytes encodes to more than `limit` tokens.
	 */
	readonly span: number
	/**
	 * Holds the chat template source the base file carries, or undefined when it carries none; mirrors
	 * `tokenizer.chat_template`.
	 */
	readonly template?: string | undefined
	/**
	 * Holds the beginning-of-sequence token id, or undefined when the base file names none; mirrors
	 * `tokenizer.ggml.bos_token_id`.
	 */
	readonly begin?: number | undefined
	/**
	 * Holds the end-of-sequence token id, or undefined when the base file names none; mirrors
	 * `tokenizer.ggml.eos_token_id`.
	 */
	readonly end?: number | undefined
	/**
	 * Holds every token id that ends a generation, ascending: the end-of-sequence, end-of-turn, and
	 * end-of-message ids, and each token whose text `END_TOKEN_NAMES` lists. It holds `end` whenever
	 * `end` is defined.
	 */
	readonly ends: readonly number[]
	/**
	 * Holds every `control` and `defined` special token id in the vocabulary.
	 */
	readonly specials: ReadonlySet<number>
	/**
	 * Encodes text into token ids.
	 *
	 * @param text - The text to encode
	 * @param options - Optional special-token switch and literal ranges
	 * @returns The token ids, in order
	 */
	encode(text: string, options?: TokenizerEncodeOptions): readonly number[]
	/**
	 * Decodes token ids into text.
	 *
	 * @param tokens - The token ids to decode
	 * @returns The decoded text
	 */
	decode(tokens: readonly number[]): string
	/**
	 * Returns the UTF-8 bytes one token id stands for.
	 *
	 * @param token - The token id
	 * @returns A fresh array of the token's bytes
	 *
	 * @example
	 * ```ts
	 * const parts = tokenizer.encode('café').map((token) => tokenizer.bytes(token))
	 * new TextDecoder().decode(joinBytes(parts)) // 'café'
	 * ```
	 */
	bytes(token: number): Uint8Array
}

/**
 * Configures a tokenizer: its byte-level BPE vocabulary, the patterns that split text, and the ids
 * and chat template the base file names.
 *
 * @remarks
 * `tokens`, `types`, and `merges` mirror `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, and
 * `tokenizer.ggml.merges`: the tokens and each token's `TOKEN_TYPES` value by id, and the merges, each
 * as `"a b"`, in rank order. `patterns` are the global patterns that split text into pieces, in
 * order, such as an entry of `TOKENIZER_PATTERNS`. `begin` is the beginning-of-sequence id; if
 * `prepend` is `true`, every encoding opens with it, and if `false`, none does. Default: `false`.
 * `end` is the end-of-sequence id, `ends` the end-of-turn and end-of-message ids, and `template` the
 * chat template source. Default: none of them.
 *
 * @example
 * ```ts
 * const options: TokenizerOptions = { tokens, types, merges, patterns: TOKENIZER_PATTERNS.smollm }
 * ```
 */
export interface TokenizerOptions {
	/** Holds the tokens, by id. */
	readonly tokens: readonly string[]
	/** Holds each token's `TOKEN_TYPES` value, by id. */
	readonly types: readonly number[]
	/** Holds the merges, each as `"a b"`, in rank order. */
	readonly merges: readonly string[]
	/** Holds the global patterns that split text into pieces, in order. */
	readonly patterns: readonly RegExp[]
	/** Holds the beginning-of-sequence id. */
	readonly begin?: number | undefined
	/** If `true`, every encoding opens with `begin`; if `false`, none does. */
	readonly prepend?: boolean
	/** Holds the end-of-sequence id. */
	readonly end?: number | undefined
	/** Holds the end-of-turn and end-of-message ids. */
	readonly ends?: readonly number[]
	/** Holds the chat template source. */
	readonly template?: string | undefined
}

/**
 * Configures the merge of one word: the ranks of a BPE merge list.
 *
 * @remarks
 * `ranks` maps each merge, written as `"a b"`, to its position in the merge list, so the lower rank
 * merges first.
 *
 * @example
 * ```ts
 * const options: WordMergeOptions = { ranks: new Map([['a b', 0], ['ab c', 1]]) }
 * ```
 */
export interface WordMergeOptions {
	/** Holds each merge, as `"a b"`, by rank. */
	readonly ranks: ReadonlyMap<string, number>
}

/**
 * Merges one word's symbols by a BPE merge list's ranks: the adjacent pair ranked first, the
 * leftmost among equal ranks, until no adjacent pair has a rank.
 *
 * @example
 * ```ts
 * const merge: WordMergeInterface = new WordMerge(['a', 'b', 'c'], {
 * 	ranks: new Map([['a b', 0], ['ab c', 1]]),
 * })
 * merge.execute() // ['abc']
 * ```
 */
export interface WordMergeInterface {
	/**
	 * Merges the word until no adjacent pair has a rank.
	 *
	 * @returns The merged symbols, in order
	 */
	execute(): readonly string[]
}

/**
 * Carries what an executor needs to run the forward's kernels: the memory, the compiled kernel, the
 * kernel mode, and the shape the memory is laid out for.
 *
 * @remarks
 * The forward owns `memory` and creates it at a fixed size, shared when the executor's `shared` is
 * `true` and private otherwise. The kernel module imports it as `env.memory`, so every thread's
 * instance reads and writes the same bytes. `module` is absent where `WebAssembly.validate` refuses
 * the SIMD build; the executor then runs the TypeScript kernel. The memory's layout derives from
 * `architecture` and `limit`, so a worker computes it rather than receiving it.
 *
 * @example
 * ```ts
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export interface ExecutorContext {
	/** Holds the memory every thread's kernel instance imports. */
	readonly memory: WebAssembly.Memory
	/** Holds the compiled SIMD kernel, or undefined where the host refuses SIMD. */
	readonly module?: WebAssembly.Module
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict: boolean
	/** Holds the shape the memory is laid out for. */
	readonly architecture: Architecture
	/** Holds the most state tokens one forward admits. */
	readonly limit: number
	/** Holds the optional 32-bit float element offset of this slot's private workspace in a shared memory. */
	readonly offset?: number
}

/**
 * Names a format a weight matrix keeps in the kernel memory: every `GGUFFormat` but `F16`, whose
 * matrices widen to `F32` on load.
 *
 * @example
 * ```ts
 * const format: WeightFormat = 'Q8_0'
 * ```
 */
export type WeightFormat = Exclude<GGUFFormat, 'F16'>

/**
 * Names the format a multiply's activations take, one of the `ACTIVATION_FORMATS` values.
 *
 * @remarks
 * `F32` reads the activation rows as they are. `Q8_0` and `Q8_K` quantize them first, in blocks of
 * 32 and of 256 values, mirroring the activation types of llama.cpp's CPU multiply. `Q8_K` is an
 * activation format alone and never a `GGUFFormat`.
 *
 * @example
 * ```ts
 * const format: ActivationFormat = 'Q8_K'
 * ```
 */
export type ActivationFormat = (typeof ACTIVATION_FORMATS)[WeightFormat]

/**
 * Locates one run of a weight matrix's rows in the kernel memory: where it starts, the format it
 * keeps, and how many rows it holds.
 *
 * @remarks
 * `offset` is a byte offset from byte 0, aligned to `MEMORY_ALIGNMENT` elements. Each of the run's
 * `rows` rows takes `columns / GGUF_BLOCKS[format].elements` blocks, copied from the file unrepacked:
 * the quantized formats as their block bytes, `BF16` as 16-bit values, and `F32` as 32-bit floats. A
 * multiply over the run names `offset` as its `weight` and `format` as its `format`.
 *
 * @example
 * ```ts
 * const run: MatrixLayout = { offset: 1_048_576, format: 'Q5_0', rows: 768 }
 * ```
 */
export interface MatrixLayout {
	/** Holds the byte offset of the run's first row. */
	readonly offset: number
	/** Holds the format the run's rows keep. */
	readonly format: WeightFormat
	/** Holds the number of rows the run holds. */
	readonly rows: number
}

/**
 * Locates a 3D stacked weight tensor holding `experts` contiguous 2D matrices of `rows` rows each
 * in kernel memory.
 *
 * @example
 * ```ts
 * const stack: StackedMatrixLayout = { offset: 1_048_576, format: 'Q4_K', rows: 512, experts: 32, stride: 294_912 }
 * ```
 */
export interface StackedMatrixLayout extends MatrixLayout {
	/** Holds the number of stacked expert matrices. */
	readonly experts: number
	/** Holds the byte stride from one expert matrix to the next. */
	readonly stride: number
}

/**
 * Locates the router and 3D stacked expert matrices of one mixture-of-experts feed-forward block
 * in kernel memory.
 *
 * @example
 * ```ts
 * block.experts?.gate.experts // 32
 * ```
 */
export interface ExpertFeedLayout {
	/** Holds the resident `[experts, dimension]` F32 router matrix. */
	readonly router: MatrixLayout
	/** Holds the stacked `[experts, width, dimension]` expert gate matrices. */
	readonly gate: StackedMatrixLayout
	/** Holds the stacked `[experts, width, dimension]` expert up matrices. */
	readonly up: StackedMatrixLayout
	/** Holds the stacked `[experts, dimension, width]` expert down matrices. */
	readonly down: StackedMatrixLayout
}

/**
 * Carries the routed top-k expert indices and renormalized weights for a batch of tokens.
 *
 * @example
 * ```ts
 * const route = computeExpertRoute(logits, 32, 8, 1, true)
 * route.indices.length // 8
 * ```
 */
export interface ExpertRoute {
	/** Holds the `count * active` selected expert indices, ordered by descending score with ascending tie-break. */
	readonly indices: Int32Array
	/** Holds the `count * active` renormalized routing weights summing to 1 per token. */
	readonly weights: Float32Array
	/** Holds the number of active experts selected per token. */
	readonly active: number
	/** Holds the number of routed tokens. */
	readonly count: number
}

/**
 * Reports hit and miss tallies recorded across 1-layer speculative expert lookahead verification.
 *
 * @example
 * ```ts
 * const result: ExpertLookaheadResult = { hits: 7, misses: 1 }
 * ```
 */
export interface ExpertLookaheadResult {
	/** Holds the number of verified expert activations predicted by the prior layer. */
	readonly hits: number
	/** Holds the number of verified expert activations requiring synchronous staging. */
	readonly misses: number
}

/**
 * Stages routed experts ahead of execution for mixture-of-experts layers and optionally records
 * exact lookahead verification telemetry.
 *
 * @example
 * ```ts
 * pager.stage(1, [0, 3, 7])
 * ```
 */
export interface ExpertPagerInterface {
	/**
	 * Stages the given expert indices for a decoder layer.
	 *
	 * @param layer - The zero-based decoder block index
	 * @param experts - The distinct expert indices to stage
	 */
	stage(layer: number, experts: readonly number[]): void
	/**
	 * Verifies the exact routed experts for a decoder layer against speculative staging and returns
	 * the resulting hit and miss tallies.
	 *
	 * @param layer - The zero-based decoder block index
	 * @param experts - The exact active expert indices selected for the layer
	 * @returns The recorded lookahead hit and miss counts
	 */
	verify?(layer: number, experts: readonly number[]): ExpertLookaheadResult
}

/**
 * Locates the scratch buffers a mixture-of-experts architecture reserves in kernel memory, as
 * 32-bit element offsets from `MemoryLayout.activations`.
 *
 * @example
 * ```ts
 * computeMemoryLayout(architecture, 32).experts?.routes // element offset of route indices
 * ```
 */
export interface ExpertScratchLayout {
	/** Holds the element offset of the `EXPERT_DESCRIPTOR_SLOTS.length` (19-word) descriptor padded to `MEMORY_ALIGNMENT` (32 words). */
	readonly descriptor: number
	/** Holds the element offset of the `limit * active` `Int32` routed expert indices. */
	readonly routes: number
	/** Holds the element offset of the `limit * max(experts, active)` router score scratch. */
	readonly scores: number
	/** Holds the element offset of the `limit * active` renormalized top-k routing weights, apart from `scores`. */
	readonly weights: number
	/** Holds the element offset of the `limit * active * 2 * width` per-item gate/up/quantized scratch. */
	readonly scratch: number
	/** Holds the element offset of the `limit * active * dimension` per-item expert output scratch. */
	readonly output: number
	/** Holds the element offset of the `1 + 2 * layers * ceil(experts / 32)` word expert ledger. */
	readonly ledger: number
}

/**
 * Reports what a graphics forward's expert ledger recorded: whether a route faulted, and which
 * experts each mixture-of-experts layer predicted and routed.
 *
 * @remarks
 * The ledger is a run of 32-bit words at `ExpertScratchLayout.ledger`. Word 0 is the fault word,
 * nonzero after a route read a non-finite router logit or an expert index of at least `experts`.
 * Each layer `l` then holds two masks of `ceil(experts / 32)` words, the predicted mask at word
 * `1 + 2 * l * words` and the routed mask after it, where bit `e % 32` of mask word `e / 32` marks
 * expert `e`. `predicted` and `routed` list each layer's marked experts in ascending order.
 *
 * @example
 * ```ts
 * const ledger: ExpertLedger = { fault: false, predicted: [[0, 3]], routed: [[0, 5]] }
 * ```
 */
export interface ExpertLedger {
	/** If `true`, a route read a non-finite router logit or an out-of-range expert index; if `false`, none did. */
	readonly fault: boolean
	/** Holds each layer's predicted experts, ascending. */
	readonly predicted: ReadonlyArray<readonly number[]>
	/** Holds each layer's routed experts, ascending. */
	readonly routed: ReadonlyArray<readonly number[]>
}

/**
 * Locates one attention block's weights in the kernel memory, each from byte 0.
 *
 * @remarks
 * `attention` and `feedforward` are the byte offsets of the gains of the block's two RMS
 * normalizations, `dimension` 32-bit floats each, and `query` and `key` those of the per-head gains
 * of `head` 32-bit floats, present where the family's `normed` is `true`. `projection` holds the
 * fused query, key, and value rows, and `gate` the fused gate and up rows, each as runs in row order:
 * consecutive tensors that keep one format share a run, and a change of format starts the next run.
 * `output` holds the `[dimension, queries * head]` attention output matrix, and `down` the
 * `[dimension, width]` down matrix, each one run.
 *
 * @example
 * ```ts
 * // A block whose value rows keep another format than its query and key rows
 * weights.blocks[0]?.projection.map((run) => run.format) // ['Q5_0', 'Q8_0']
 * ```
 */
export interface AttentionLayout {
	/** Names the block's mixer. */
	readonly mixer: 'attention'
	/** Holds the byte offset of the attention normalization's gain. */
	readonly attention: number
	/** Holds the runs of the fused query, key, and value rows. */
	readonly projection: readonly MatrixLayout[]
	/** Holds the byte offset of the query normalization's gain, where the family normalizes queries. */
	readonly query?: number
	/** Holds the byte offset of the key normalization's gain, where the family normalizes keys. */
	readonly key?: number
	/** Holds the attention output matrix. */
	readonly output: MatrixLayout
	/** Holds the byte offset of the feed-forward normalization's gain. */
	readonly feedforward: number
	/** Holds the runs of the fused gate and up rows. */
	readonly gate: readonly MatrixLayout[]
	/** Holds the down matrix. */
	readonly down: MatrixLayout
	/** Holds the router and stacked expert matrices when the block uses mixture-of-experts feed-forward. */
	readonly experts?: ExpertFeedLayout
}

/**
 * Locates one gated delta block's weights in the kernel memory, each from byte 0.
 *
 * @remarks
 * `delta` and `feedforward` are the byte offsets of the gains of the block's two RMS normalizations,
 * `dimension` 32-bit floats each, and `norm` that of the gated normalization's gain, `delta.head`
 * 32-bit floats every value head shares. `projection` holds the fused rows of the query, key, and
 * value channels, the gate, the beta, and the alpha, mirroring `attn_qkv`, `attn_gate`, `ssm_beta`,
 * and `ssm_alpha`, as runs in that order. `taps` is the byte offset of the convolution's
 * `[channels, taps]` 32-bit floats, and `bias` and `decay` those of one 32-bit float per value head,
 * mirroring `ssm_conv1d`, `ssm_dt`, and `ssm_a`. `output` holds the `[dimension, values * head]`
 * output matrix, mirroring `ssm_out`. `gate` and `down` are the feed-forward block's, as an
 * `AttentionLayout` holds them.
 *
 * @example
 * ```ts
 * weights.blocks.flatMap((block) => (block.mixer === 'delta' ? [block.taps] : [])).length // 18
 * ```
 */
export interface DeltaLayout {
	/** Names the block's mixer. */
	readonly mixer: 'delta'
	/** Holds the byte offset of the delta normalization's gain. */
	readonly delta: number
	/** Holds the runs of the fused channel, gate, beta, and alpha rows. */
	readonly projection: readonly MatrixLayout[]
	/** Holds the byte offset of the convolution's taps, `taps` values for each channel. */
	readonly taps: number
	/** Holds the byte offset of the bias added to each value head's alpha. */
	readonly bias: number
	/** Holds the byte offset of the factor each value head's decay exponent takes. */
	readonly decay: number
	/** Holds the byte offset of the gated normalization's gain. */
	readonly norm: number
	/** Holds the output matrix. */
	readonly output: MatrixLayout
	/** Holds the byte offset of the feed-forward normalization's gain. */
	readonly feedforward: number
	/** Holds the runs of the fused gate and up rows. */
	readonly gate: readonly MatrixLayout[]
	/** Holds the down matrix. */
	readonly down: MatrixLayout
	/** Holds the router and stacked expert matrices when the block uses mixture-of-experts feed-forward. */
	readonly experts?: ExpertFeedLayout
}

/**
 * Locates one decoder block's weights in the kernel memory, under the mixer the block runs.
 *
 * @example
 * ```ts
 * weights.blocks[0]?.mixer // 'delta', for a qwen35 base
 * ```
 */
export type BlockLayout = AttentionLayout | DeltaLayout

/**
 * Locates one tensor of a base file in the kernel memory, in the format its run keeps.
 *
 * @example
 * ```ts
 * const placements: readonly WeightPlacement[] = listWeightPlacements(header, weights)
 * ```
 */
export interface WeightPlacement {
	/** Holds the tensor's record in the file's header. */
	readonly tensor: GGUFTensor
	/** Holds the format the memory keeps the tensor in. */
	readonly format: WeightFormat
	/** Holds the byte offset of the tensor's first row in the memory. */
	readonly offset: number
}

/**
 * Holds what `streamWeights` reads a base file's weights from and writes them into.
 *
 * @example
 * ```ts
 * const input: WeightStreamInput = { source, pieces, header, weights, memory }
 * ```
 */
export interface WeightStreamInput {
	/** Reads the base file. */
	readonly source: ByteSourceInterface
	/** Lists the file's ranges to read, in file order, which cover it from its first byte to its last. */
	readonly pieces: ReadonlyArray<readonly [offset: number, length: number]>
	/** Holds the file's header. */
	readonly header: GGUFHeader
	/** Holds where the weights go. */
	readonly weights: WeightLayout
	/** Holds the kernel memory, at least `weights.length` bytes long. */
	readonly memory: WebAssembly.Memory
	/** Aborts the reads. */
	readonly signal?: AbortSignal
	/** Receives the count of bytes read after each piece. */
	readonly progress?: (loaded: number) => void
}

/**
 * Locates every weight of a base in the kernel memory, from the byte where `MemoryLayout` begins the
 * weights.
 *
 * @remarks
 * It derives from the base file's tensor formats as well as its shape. `embedding` holds the
 * `[vocabulary, dimension]` embedding, which a tied base's logits multiply reads as its weights.
 * `blocks` holds each block's weights, in layer order. `norm` is the byte offset of the final
 * normalization's gain, `dimension` 32-bit floats. Every one-dimensional tensor sits as 32-bit floats.
 * The weights end the memory, so `length` is the number of bytes the memory holds.
 *
 * @example
 * ```ts
 * weights.blocks.length === architecture.layers // true
 * ```
 */
export interface WeightLayout {
	/** Holds the embedding matrix. */
	readonly embedding: MatrixLayout
	/** Holds the weights of each decoder block, in layer order. */
	readonly blocks: readonly BlockLayout[]
	/** Holds the byte offset of the final normalization's gain. */
	readonly norm: number
	/** Holds the untied output projection matrix when the base stores `output.weight`. */
	readonly output?: MatrixLayout
	/** Holds the number of bytes the memory holds. */
	readonly length: number
}

/**
 * Locates one attention block's cache in the kernel memory, as element offsets.
 *
 * @remarks
 * `keys` and `values` hold the block's cached key rows and value rows, `limit` rows of
 * `groups * head` elements each.
 *
 * @example
 * ```ts
 * const cache: AttentionCache = { mixer: 'attention', keys: 0, values: 24_576 }
 * ```
 */
export interface AttentionCache {
	/** Names the block's mixer. */
	readonly mixer: 'attention'
	/** Holds the element offset of the cached key rows. */
	readonly keys: number
	/** Holds the element offset of the cached value rows. */
	readonly values: number
}

/**
 * Locates one gated delta block's cache in the kernel memory, as element offsets.
 *
 * @remarks
 * `window` holds the last `taps - 1` projected rows of the convolution's channels, and `matrix` the
 * block's `values` matrices of `head * head` elements. Neither grows with the tokens the block has
 * read, so neither can return to an earlier position.
 *
 * @example
 * ```ts
 * const cache: DeltaCache = { mixer: 'delta', window: 0, matrix: 18_432 }
 * ```
 */
export interface DeltaCache {
	/** Names the block's mixer. */
	readonly mixer: 'delta'
	/** Holds the element offset of the convolution's earlier rows. */
	readonly window: number
	/** Holds the element offset of the value heads' matrices. */
	readonly matrix: number
}

/**
 * Locates one decoder block's cache in the kernel memory, under the mixer the block runs.
 *
 * @example
 * ```ts
 * computeMemoryLayout(architecture, 128).blocks[0]?.mixer // 'delta', for a qwen35 base
 * ```
 */
export type BlockCache = AttentionCache | DeltaCache

/**
 * Locates every region of the kernel memory that a decoder shape and a state limit fix: the cache,
 * the activations, the quantized activations, and where the weights begin.
 *
 * @remarks
 * Every member derives from the architecture and the limit alone, so a worker computes it rather than
 * receiving it. The regions follow one another in this order, each aligned to `MEMORY_ALIGNMENT`
 * elements: the blocks' caches from element 0, the activations, the quantized activations, and then
 * the weights, which `WeightLayout` locates. `blocks` holds each block's cache, one after another in
 * layer order. The activation members count elements from `activations`, `limit` rows each:
 * `projected` holds each block's fused projection rows, as wide as the widest of them, which the
 * executor's `attend` reads; `attended` the rows of `queries * head` elements it writes; `residual`
 * the residual stream; `normed` the normalized rows and each projection's output; `gated` the gate
 * and up rows; and `product` the gated product rows. `logits` follows them, one row of `vocabulary`
 * elements holding the next-token logits. `gates` follows it, `limit` rows of `queries * head`
 * elements holding each query head's gate, and no row where the family's `gated` is `false`.
 * `quantized` and `weights` count bytes. The quantized region holds `4 * limit * widest` bytes, where
 * `widest` is the widest input any multiply reads: the largest of `dimension`, the attention output's
 * `queries * head`, and `width`, which a delta block's `values * head` never passes. That is the
 * 32-bit size of the rows a multiply quantizes, which bounds every `ActivationFormat`'s encoding of
 * them.
 *
 * @example
 * ```ts
 * const layout = computeMemoryLayout(architecture, 128)
 * layout.blocks.length === architecture.layers // true
 * ```
 */
export interface MemoryLayout {
	/** Holds the element offset of the blocks' caches. */
	readonly cache: number
	/** Holds each block's cache, in layer order. */
	readonly blocks: readonly BlockCache[]
	/** Holds the element offset of the activations. */
	readonly activations: number
	/** Holds the offset, from the activations, of the fused projection rows. */
	readonly projected: number
	/** Holds the offset, from the activations, of the attention output rows. */
	readonly attended: number
	/** Holds the offset, from the activations, of the residual rows. */
	readonly residual: number
	/** Holds the offset, from the activations, of the normalized rows. */
	readonly normed: number
	/** Holds the offset, from the activations, of the gate and up rows. */
	readonly gated: number
	/** Holds the offset, from the activations, of the gated product rows. */
	readonly product: number
	/** Holds the offset, from the activations, of the next-token logits row. */
	readonly logits: number
	/** Holds the offset, from the activations, of the query gate rows. */
	readonly gates: number
	/** Holds the mixture-of-experts scratch offsets when the architecture declares `moe`. */
	readonly experts?: ExpertScratchLayout
	/** Holds the byte offset of the quantized activation rows. */
	readonly quantized: number
	/** Holds the byte offset where the weights begin. */
	readonly weights: number
}

/**
 * Locates the rows a backbone's verification round writes after its weights: a final state row and
 * a logits row for each position the round checks.
 *
 * @remarks
 * Every member counts bytes from byte 0, so the region leaves every byte `MemoryLayout` and
 * `WeightLayout` place unchanged. `states` holds `rows` rows of `dimension` 32-bit floats, and
 * `logits` holds `rows` rows of `vocabulary` 32-bit floats. `projections` holds, for each delta
 * block in layer order, `rows` rows of `computeDeltaProjection` 32-bit floats: the block's fused
 * projection rows before its convolution reads them, which a delta mixer keeps during a round and
 * reads back in `replay`. Each region starts on a `MEMORY_ALIGNMENT` element boundary. `rows` is the
 * most positions one round checks: the sampled token and every token a drafter proposes. `length` is
 * the number of bytes the memory holds.
 *
 * @example
 * ```ts
 * const round: RoundLayout = computeRoundLayout(architecture, weights.length)
 * round.states >= weights.length // true
 * ```
 */
export interface RoundLayout {
	/** Holds the byte offset of the final state rows. */
	readonly states: number
	/** Holds the byte offset of the logits rows. */
	readonly logits: number
	/** Holds the byte offset of the delta blocks' kept projection rows. */
	readonly projections: number
	/** Holds the most positions one round checks. */
	readonly rows: number
	/** Holds the number of bytes the memory holds. */
	readonly length: number
}

/**
 * Carries one row's rotary position on the three axes a multi-axis rotary turns: time, row, and
 * column.
 *
 * @remarks
 * A text token at position `p` takes `[p, p, p]`. Image token `i` of a grid `columns` wide, after the
 * text position `p`, takes `[p, p + Math.floor(i / columns), p + (i % columns)]`, as llama.cpp's
 * `mtmd` places it. A row's position is apart from the cache row it fills: an image of `columns * rows`
 * tokens fills that many cache rows, and the text after it resumes at `p` plus the longer side of the
 * grid. A family that turns every pair by one position reads `time` alone.
 *
 * @example
 * ```ts
 * const position: RotaryPosition = [12, 13, 14]
 * ```
 */
export type RotaryPosition = readonly [time: number, row: number, column: number]

/**
 * Carries a copy of every delta block's convolution window and value matrices, held outside the
 * kernel memory, so a verification round can return the blocks to the rows it keeps.
 *
 * @remarks
 * `windows` and `matrices` hold one copy for each delta block, in layer order, of the regions its
 * `DeltaCache` locates, and `past` the number of cache rows the blocks had read when the copy was
 * taken. Writing both back and rerunning each delta block's `convolve` and `recur` over the kept
 * rows' saved projection rows leaves the blocks as a forward over the kept tokens alone leaves them.
 * The copy is 20,201,472 bytes on Qwen3.5-0.8B.
 *
 * @example
 * ```ts
 * state.windows.length === state.matrices.length // true, one of each per delta block
 * ```
 */
export interface DeltaState {
	/** Holds the number of cache rows the delta blocks had read when the copy was taken. */
	readonly past: number
	/** Holds each delta block's convolution window, in layer order. */
	readonly windows: readonly Float32Array[]
	/** Holds each delta block's value matrices, in layer order. */
	readonly matrices: readonly Float32Array[]
}

/**
 * Carries a resting hybrid `DeltaState` prefix snapshot in one `DeltaSnapshotFormat`: narrowed to
 * IEEE-754 binary16 (`'F16'`), kept at full single precision (`'F32'`, also the `'F16'` overflow
 * fallback), or block-quantized (`'Q8_0'`, opt-in and never a default).
 *
 * @remarks
 * A `'Q8_0'` buffer of `elements` values holds `Math.ceil(elements / 32)` blocks in order, each a
 * 2-byte little-endian binary16 scale followed by up to 32 signed 8-bit quantized values, the last
 * block holding the remainder, as `writeCacheRow` lays out a `'Q8_0'` cache row. A strict backbone
 * reads only `'F32'` snapshots.
 *
 * @example
 * ```ts
 * const snapshot: DeltaSnapshot = { past: 4, format: 'F16', windows: [new Uint16Array(4)], matrices: [new Uint16Array(8)] }
 * ```
 */
export type DeltaSnapshot =
	| {
			/** Holds the number of cache rows read when the snapshot was taken. */
			readonly past: number
			/** Identifies IEEE-754 binary16 encoded resting snapshot storage. */
			readonly format: 'F16'
			/** Holds each delta block's binary16 convolution window bits, in layer order. */
			readonly windows: readonly Uint16Array[]
			/** Holds each delta block's binary16 value matrix bits, in layer order. */
			readonly matrices: readonly Uint16Array[]
	  }
	| {
			/** Holds the number of cache rows read when the snapshot was taken. */
			readonly past: number
			/** Identifies full single-precision resting snapshot storage. */
			readonly format: 'F32'
			/** Holds each delta block's convolution window, in layer order. */
			readonly windows: readonly Float32Array[]
			/** Holds each delta block's value matrices, in layer order. */
			readonly matrices: readonly Float32Array[]
	  }
	| {
			/** Holds the number of cache rows read when the snapshot was taken. */
			readonly past: number
			/** Identifies opt-in `Q8_0` block-quantized resting snapshot storage. */
			readonly format: 'Q8_0'
			/** Holds each delta block's `Q8_0` convolution window bytes, in layer order. */
			readonly windows: ReadonlyArray<Uint8Array<ArrayBuffer>>
			/** Holds each delta block's `Q8_0` value matrix bytes, in layer order. */
			readonly matrices: ReadonlyArray<Uint8Array<ArrayBuffer>>
	  }

/**
 * Locates one layer normalization's gain and bias in a vision encoder's memory, each from byte 0.
 *
 * @remarks
 * Each is the byte offset of `projector.dimension` 32-bit floats, mirroring a `.weight` and a `.bias`
 * tensor such as `v.blk.0.ln1.weight` and `v.blk.0.ln1.bias`.
 *
 * @example
 * ```ts
 * const norm: NormLayout = { gain: 25_202_688, bias: 25_206_784 }
 * ```
 */
export interface NormLayout {
	/** Holds the byte offset of the gain. */
	readonly gain: number
	/** Holds the byte offset of the bias. */
	readonly bias: number
}

/**
 * Locates one linear layer of a vision encoder: its weight matrix and the bias added to each output.
 *
 * @remarks
 * `matrix` holds the weight rows as one run, and `bias` is the byte offset of one 32-bit float per
 * row, mirroring a `.weight` and a `.bias` tensor such as `v.blk.0.attn_qkv.weight` and
 * `v.blk.0.attn_qkv.bias`. The matrix keeps `F32` or native `BF16`, while an `F16` file matrix
 * widens to `F32` on load.
 *
 * @example
 * ```ts
 * const layer: LinearLayout = { matrix: { offset: 2_113_536, format: 'F32', rows: 3072 }, bias: 2_101_248 }
 * ```
 */
export interface LinearLayout {
	/** Holds the weight matrix. */
	readonly matrix: MatrixLayout
	/** Holds the byte offset of the bias. */
	readonly bias: number
}

/**
 * Locates one vision encoder block's weights in the encoder's memory.
 *
 * @remarks
 * `attention` and `feedforward` are the block's two layer normalizations, mirroring `ln1` and `ln2`.
 * `projection` holds the fused query, key, and value rows, mirroring `attn_qkv`, and `output` the
 * attention output, mirroring `attn_out`. `up` and `down` are the feed-forward block's layers,
 * mirroring `ffn_up` and `ffn_down`.
 *
 * @example
 * ```ts
 * weights.blocks[0]?.projection.matrix.rows // 3 * projector.dimension
 * ```
 */
export interface VisionBlockLayout {
	/** Holds the normalization before the attention. */
	readonly attention: NormLayout
	/** Holds the fused query, key, and value layer. */
	readonly projection: LinearLayout
	/** Holds the attention output layer. */
	readonly output: LinearLayout
	/** Holds the normalization before the feed-forward block. */
	readonly feedforward: NormLayout
	/** Holds the feed-forward up layer. */
	readonly up: LinearLayout
	/** Holds the feed-forward down layer. */
	readonly down: LinearLayout
}

/**
 * Locates every weight of a projector file's vision encoder in the encoder's memory, from the byte
 * where `VisionLayout` begins the weights.
 *
 * @remarks
 * It derives from the projector's shape and the file's tensor records: every 1D vector and every
 * `F16` tensor widens to `F32` on load, while linear weight matrices keep `F32` or native `BF16`. `patch` holds the patch
 * convolution's kernels, mirroring `v.patch_embd.weight` and `v.patch_embd.weight.1`, the two
 * temporal slices of a still frame, each as `projector.dimension` rows of `patch * patch * 3` values;
 * `bias` is the byte offset of the convolution's bias, mirroring `v.patch_embd.bias`. `position` is
 * the byte offset of the position embedding, mirroring `v.position_embd.weight`: a grid of
 * `size / patch` patches a side, `projector.dimension` 32-bit floats a patch. `blocks` holds each
 * block's weights, in layer order, and `norm` the final normalization, mirroring `v.post_ln`.
 * `hidden` and `output` are the merger's two layers, mirroring `mm.0` and `mm.2`. The weights end the
 * memory, so `length` is the number of bytes the memory holds.
 *
 * @example
 * ```ts
 * weights.blocks.length === projector.layers // true
 * ```
 */
export interface ProjectorLayout {
	/** Holds the patch convolution's kernels, one per temporal slice. */
	readonly patch: readonly MatrixLayout[]
	/** Holds the byte offset of the patch convolution's bias. */
	readonly bias: number
	/** Holds the byte offset of the position embedding. */
	readonly position: number
	/** Holds the weights of each encoder block, in layer order. */
	readonly blocks: readonly VisionBlockLayout[]
	/** Holds the final normalization. */
	readonly norm: NormLayout
	/** Holds the merger's first layer. */
	readonly hidden: LinearLayout
	/** Holds the merger's second layer, which writes the text model's embedding rows. */
	readonly output: LinearLayout
	/** Holds the number of bytes the memory holds. */
	readonly length: number
}

/**
 * Locates every region of a vision encoder's memory that a projector's shape and a token limit fix:
 * the activations, the quantized activations, and where the weights begin.
 *
 * @remarks
 * Every member derives from the projector and the limit alone, so a worker computes it rather than
 * receiving it. The regions follow one another in this order, each aligned to `MEMORY_ALIGNMENT`
 * elements: the disjoint live-range activation slabs from element 0, the GELU lookup table, the
 * quantized activations, and then the weights, which `ProjectorLayout` locates. `table` counts
 * elements from element 0 and holds one `f32` GELU value for each of the 65,536 half-precision bit
 * patterns, as `buildGELUTable` builds them; a WebGPU encoder omits `table` from its state buffer.
 * The image holds `P = merge * merge * limit` patches at most. `residual` opens at element 0
 * (`[0, P * dimension)`), `normed` follows at `P * dimension`, `patches`, `projected`, `up`, and
 * `output` alias dead lifetimes starting at `2 * P * dimension`, `attended` sits at
 * `2 * P * dimension + max(3 * P * dimension, P * 3 * patch * patch)` disjoint from both `patches`
 * and `projected`, and `merged` aliases dead `residual` at element 0 after `v.post_ln`.
 * `quantized` and `weights` count bytes, as `MemoryLayout`'s do. The quantized region holds no
 * byte, because an encoder reads `F32` and `BF16` weights directly without quantizing activations,
 * so `quantized` equals `weights`.
 *
 * @example
 * ```ts
 * layout.activations // 0: the activations open the encoder's memory
 * layout.quantized === layout.weights // true
 * ```
 */
export interface VisionLayout {
	/** Holds the element offset of the activations. */
	readonly activations: number
	/** Holds the offset, from the activations, of the patch input rows. */
	readonly patches: number
	/** Holds the offset, from the activations, of the residual rows. */
	readonly residual: number
	/** Holds the offset, from the activations, of the normalized rows. */
	readonly normed: number
	/** Holds the offset, from the activations, of the fused query, key, and value rows. */
	readonly projected: number
	/** Holds the offset, from the activations, of the attention output rows. */
	readonly attended: number
	/** Holds the offset, from the activations, of the feed-forward up rows. */
	readonly up: number
	/** Holds the offset, from the activations, of the merger's hidden rows. */
	readonly merged: number
	/** Holds the offset, from the activations, of the embedding rows the encoder writes. */
	readonly output: number
	/** Holds the element offset of the 65,536-entry half-precision GELU lookup table. */
	readonly table: number
	/** Holds the byte offset of the quantized activation rows. */
	readonly quantized: number
	/** Holds the byte offset where the weights begin. */
	readonly weights: number
}

/**
 * Carries what an executor needs to run a vision encoder's kernels: the encoder's own memory, the
 * compiled kernel, the kernel mode, and the shape the memory is laid out for.
 *
 * @remarks
 * The encoder owns `memory`, apart from every backbone's, so a projector's bytes never add to a text
 * model's memory. The memory's layout derives from `projector` and `limit`, as `VisionLayout` places
 * it, so a worker computes it rather than receiving it. An executor started on a vision context runs
 * `multiply` and the attention pass of a `VisionAttendCommand`: a vision memory holds no decoder
 * cache, so `attend` with an `AttendCommand`, `gate`, `convolve`, and `recur` refuse with the
 * `ARGUMENT` code.
 *
 * @example
 * ```ts
 * await executor.start({ memory, module, strict: false, projector, limit: 1024 })
 * ```
 */
export interface VisionContext {
	/** Holds the memory every thread's kernel instance imports. */
	readonly memory: WebAssembly.Memory
	/** Holds the compiled SIMD kernel, or undefined where the host refuses SIMD. */
	readonly module?: WebAssembly.Module
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict: boolean
	/** Holds the shape the memory is laid out for. */
	readonly projector: Projector
	/** Holds the most image tokens one encode admits. */
	readonly limit: number
}

/**
 * Locates every weight of a drafter in its memory: a one-block decoder's weights, and the stage that
 * joins a token's embedding with a target state.
 *
 * @remarks
 * A drafter's memory is laid out as a decoder's of one attention block, so `MemoryLayout` places its
 * cache and activations. `embedding` mirrors the draft file's `token_embd`, which its logits multiply
 * also reads. `blocks` holds the one attention block, whose `feedforward` gain mirrors
 * `post_attention_norm`, and `norm` mirrors `nextn.shared_head_norm`. `token` and `state` are the
 * byte offsets of the gains of the token embedding's and the target state's RMS normalizations,
 * mirroring `nextn.enorm` and `nextn.hnorm`, `dimension` 32-bit floats each. `projection` holds the
 * `[dimension, 2 * dimension]` matrix that joins them, the embedding's half first, mirroring
 * `nextn.eh_proj`.
 *
 * @example
 * ```ts
 * weights.blocks.length // 1
 * ```
 */
export interface DrafterLayout extends WeightLayout {
	/** Holds the byte offset of the token embedding normalization's gain. */
	readonly token: number
	/** Holds the byte offset of the target state normalization's gain. */
	readonly state: number
	/** Holds the matrix that joins the normalized embedding and state. */
	readonly projection: MatrixLayout
}

/**
 * Configures how `computeDrafterLayout` selects and sizes a draft block's tensors.
 *
 * @remarks
 * Passing `layers` extracts inline prediction tensors from a combined model header instead of
 * requiring a standalone draft header. Setting `shared` to `true` omits `token_embd.weight` from
 * the drafter's own memory layout so the drafter reuses its backbone's resident embedding.
 *
 * @example
 * ```ts
 * const options: DrafterLayoutOptions = { layers: 32, shared: true }
 * ```
 */
export interface DrafterLayoutOptions {
	/** Holds the backbone decoder layer count used to extract inline prediction tensors, or undefined for standalone draft files. */
	readonly layers?: number
	/** If `true`, omits `token_embd.weight` from the drafter layout; if `false`, includes it. Default: `false`. */
	readonly shared?: boolean
}

/**
 * Carries a live backbone's WebGPU token embedding buffer slice for zero-copy drafter reuse.
 *
 * @example
 * ```ts
 * const graphics: SharedGraphicsEmbedding = { device, buffer, offset: 0, ready, check }
 * ```
 */
export interface SharedGraphicsEmbedding {
	/** Holds the WebGPU device that owns `buffer`. */
	readonly device: GPUDevice
	/** Holds the resident weight bank buffer storing `token_embd.weight`. */
	readonly buffer: GPUBuffer
	/** Holds the byte offset of `token_embd.weight` inside `buffer`. */
	readonly offset: number
	/** Resolves after the owning forward finishes uploading its weight banks. */
	readonly ready: Promise<void>
	/** Throws with the `DESTROYED` code after the owning forward has been destroyed. */
	readonly check: () => void
}

/**
 * Carries a live backbone's resident token embedding metadata for zero-grow drafter sharing across
 * CPU and WebGPU runtimes.
 *
 * @example
 * ```ts
 * const shared: SharedEmbedding = { embedding: weights.embedding, context, check }
 * ```
 */
export interface SharedEmbedding {
	/** Holds the token embedding matrix layout in the backbone's weight space. */
	readonly embedding: MatrixLayout
	/** Holds the backbone executor context whose memory stores `embedding`, when CPU memory is retained. */
	readonly context?: ExecutorContext
	/** Runs a CPU shared-embedding readout serialized behind active backbone forwards and before teardown. */
	readonly lock?: <T>(work: () => Promise<T> | T) => Promise<T>
	/** Holds the WebGPU buffer slice storing `embedding` when the backbone runs on WebGPU. */
	readonly graphics?: SharedGraphicsEmbedding
	/** Throws with the `DESTROYED` code after the owning backbone or forward has been destroyed. */
	readonly check: () => void
}

/**
 * Describes one matrix multiply the executor splits across its threads by weight rows.
 *
 * @remarks
 * `weight` is the byte offset of the matrix's first row, which keeps `format`. Each row takes
 * `columns / GGUF_BLOCKS[format].elements` blocks, so `columns` is a whole number of the format's
 * blocks. `input` and `output` are element offsets into the memory's activations. The multiply reads
 * `count` activation rows of `columns` elements and writes `count` rows of `rows` elements, each
 * output row `stride` elements after the one before it, so a run of a fused matrix writes its own
 * columns of the fused rows; a whole matrix takes a `stride` of `rows`. The activations take
 * `ACTIVATION_FORMATS[format]`, which no field of the command repeats.
 *
 * @example
 * ```ts
 * executor.multiply({ weight: 1_048_576, format: 'Q8_0', rows: 1536, columns: 576, input: 0, output: 9216, stride: 1536, count: 16 })
 * ```
 */
export interface MultiplyCommand {
	/** Holds the byte offset of the `[rows, columns]` weight matrix. */
	readonly weight: number
	/** Holds the format the weight matrix keeps. */
	readonly format: WeightFormat
	/** Holds the number of weight rows, which is the output width. */
	readonly rows: number
	/** Holds the number of weight columns, which is the input width. */
	readonly columns: number
	/** Holds the element offset of the input activation rows. */
	readonly input: number
	/** Holds the element offset of the output activation rows. */
	readonly output: number
	/** Holds the number of elements from one output row to the next. */
	readonly stride: number
	/** Holds the number of activation rows. */
	readonly count: number
}

/**
 * Describes one causal attention pass the executor splits across its threads by query head and
 * token.
 *
 * @example
 * ```ts
 * executor.attend({ layer: 0, count: 16, past: 0 })
 * ```
 */
export interface AttendCommand {
	/** Holds the decoder block whose cache the pass reads. */
	readonly layer: number
	/** Holds the number of tokens the pass attends from. */
	readonly count: number
	/** Holds the number of cached tokens before them. */
	readonly past: number
}

/**
 * Describes one attention pass of a vision encoder block, in which every patch attends every patch,
 * unmasked, split by patch and by head.
 *
 * @remarks
 * The pass reads the block's fused query, key, and value rows, one row per patch from
 * `VisionLayout.projected`, and writes each patch's output row from `VisionLayout.attended`. Its
 * items are a patch times the heads plus a head. A thread executor dispatches every tile's heads at
 * once, a tile holding up to `ATTEND_TILE` patches.
 *
 * @example
 * ```ts
 * executor.attend({ patches: 1200 })
 * ```
 */
export interface VisionAttendCommand {
	/** Holds the number of patches the image holds. */
	readonly patches: number
}

/**
 * Describes one SwiGLU gate the executor splits across its threads by element.
 *
 * @remarks
 * `input` and `output` are element offsets into the memory's activations. The gate reads `count`
 * rows of `2 * width` elements, each row's gate values and then its up values, and writes `count`
 * rows of `width` elements: `gate / (1 + exp(-gate)) * up`, in double precision, stored in single
 * precision.
 *
 * @example
 * ```ts
 * executor.gate({ input: 3072, output: 9216, width: 1536, count: 16 })
 * ```
 */
export interface GateCommand {
	/** Holds the element offset of the gate and up activation rows. */
	readonly input: number
	/** Holds the element offset of the gated product rows. */
	readonly output: number
	/** Holds the number of gate values in one row, which is the output width. */
	readonly width: number
	/** Holds the number of activation rows. */
	readonly count: number
}

/**
 * Describes one causal convolution of a delta block's channels, which the executor splits across its
 * threads by channel.
 *
 * @remarks
 * The convolution runs in place over the channels of the block's fused projection rows, `count` rows
 * from activation element `projected`, each `computeDeltaProjection` elements wide. Each channel's
 * output is the SiLU of the sum of its four taps, the oldest first, times its three earlier inputs and
 * its own, in double precision, stored in single precision. The three earlier inputs come from the
 * block's cached window, which the convolution then replaces with the channel's last three inputs.
 * `weight` is the byte offset of the block's taps, four 32-bit floats per channel.
 *
 * @example
 * ```ts
 * executor.convolve({ layer: 0, weight: 1_048_576, count: 16 })
 * ```
 */
export interface ConvolveCommand {
	/** Holds the delta block whose window the convolution reads and replaces. */
	readonly layer: number
	/** Holds the byte offset of the block's taps. */
	readonly weight: number
	/** Holds the number of rows the convolution reads. */
	readonly count: number
}

/**
 * Describes one pass of the gated delta rule over a delta block's value heads, which the executor
 * splits across its threads by value head.
 *
 * @remarks
 * The pass reads `count` fused projection rows from activation element `projected`: each row's unit
 * query and key heads, its value heads, and, over the slots of the beta and the alpha, each value
 * head's beta and decay. For each value head and each token in order, it decays the head's matrix,
 * corrects each matrix row towards the value along the key, and reads the row with the query, scaled
 * by `1 / √head`, every product and sum rounded to single precision. Value head `j` reads key head
 * `j % keys`. It writes each row's output heads over the up slots of the gate and up rows, where the
 * gated normalization reads them.
 *
 * @example
 * ```ts
 * executor.recur({ layer: 0, count: 16 })
 * ```
 */
export interface RecurCommand {
	/** Holds the delta block whose matrices the pass updates. */
	readonly layer: number
	/** Holds the number of rows the pass reads. */
	readonly count: number
}

/**
 * Describes one single-wakeup mixture-of-experts execution pass spanning `count * active` routed
 * `(token, slot)` evaluations across stacked expert weights.
 *
 * @example
 * ```ts
 * executor.experts?.(command)
 * ```
 */
export interface ExpertCommand {
	/** Holds the stacked `[experts, width, dimension]` gate weight layout. */
	readonly gate: StackedMatrixLayout
	/** Holds the stacked `[experts, width, dimension]` up weight layout. */
	readonly up: StackedMatrixLayout
	/** Holds the stacked `[experts, dimension, width]` down weight layout. */
	readonly down: StackedMatrixLayout
	/** Holds the element offset from activations of the `[count, dimension]` normalized input rows. */
	readonly input: number
	/** Holds the element offset from activations of the `[count * active]` `Int32` expert indices. */
	readonly routes: number
	/** Holds the element offset from activations of the `[count * active, 2 * width]` per-item scratch. */
	readonly scratch: number
	/** Holds the element offset from activations of the `[count * active, dimension]` per-item outputs. */
	readonly output: number
	/** Holds the residual model dimension `D`. */
	readonly dimension: number
	/** Holds the per-expert inner width `F`. */
	readonly width: number
	/** Holds the number of active experts per token `k`. */
	readonly active: number
	/** Holds the number of token rows `count`. */
	readonly count: number
	/** Holds the element offset from activations of `[count * active]` routing weights. */
	readonly weights?: number
	/** Holds the element offset from activations of `[count, dimension]` scatter-sum outputs. */
	readonly target?: number
}

/**
 * Runs the forward's kernels over one context's memory on the calling thread, one share at a time.
 *
 * @example
 * ```ts
 * const kernel: KernelInterface = new Kernel({ memory, module, strict: true, architecture, limit: 128 })
 * kernel.quantize(command)
 * kernel.multiply(command, 0, 768)
 * ```
 */
export interface KernelInterface {
	/** Holds the context the kernel runs over. */
	readonly context: ExecutorContext | VisionContext
	/**
	 * Quantizes a multiply's or an expert pass's input rows into the memory's quantized region, as
	 * `ACTIVATION_FORMATS` pairs the command's format, and does nothing for `F32` activations.
	 *
	 * @param command - The multiply or expert command whose input rows to quantize
	 */
	quantize(command: MultiplyCommand | ExpertCommand): void
	/**
	 * Runs a matrix multiply over weight rows `[start, end)`.
	 *
	 * @param command - The multiply to run
	 * @param start - The share's first weight row
	 * @param end - The weight row after the share's last
	 */
	multiply(command: MultiplyCommand, start: number, end: number): void
	/**
	 * Runs a decoder's or a vision encoder's attention pass over items `[start, end)`, where an item
	 * is a token or a patch times its heads plus a head.
	 *
	 * @param command - The attention pass to run
	 * @param start - The share's first item
	 * @param end - The item after the share's last
	 */
	attend(command: AttendCommand | VisionAttendCommand, start: number, end: number): void
	/**
	 * Runs a SwiGLU gate over items `[start, end)`, where an item is a row times the gate's width
	 * plus a lane.
	 *
	 * @param command - The gate to run
	 * @param start - The share's first item
	 * @param end - The item after the share's last
	 */
	gate(command: GateCommand, start: number, end: number): void
	/**
	 * Runs a delta block's causal convolution over channels `[start, end)`.
	 *
	 * @param command - The convolution to run
	 * @param start - The share's first channel
	 * @param end - The channel after the share's last
	 */
	convolve(command: ConvolveCommand, start: number, end: number): void
	/**
	 * Runs the gated delta rule over value heads `[start, end)`.
	 *
	 * @param command - The pass to run
	 * @param start - The share's first value head
	 * @param end - The value head after the share's last
	 */
	recur(command: RecurCommand, start: number, end: number): void
	/**
	 * Runs a transposed matrix multiply `dX += dY * W` over columns `[start, end)`.
	 *
	 * @param command - The transposed multiply to run
	 * @param start - The share's first column
	 * @param end - The column after the share's last
	 */
	multiplyTranspose(command: MultiplyCommand, start: number, end: number): void
	/**
	 * Runs RMS normalization over rows `[start, end)`.
	 *
	 * @param command - The normalization command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	normalize(command: NormalizeCommand, start: number, end: number): void
	/**
	 * Runs in-place rotary turns over work items `[start, end)` (`token * heads + head`).
	 *
	 * @param command - The rotation command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	rotate(command: RotateCommand, start: number, end: number): void
	/**
	 * Scales contiguous heads to unit L2 norm in place over items `[start, end)` (`token * rows + head`).
	 *
	 * @param command - The unit normalization command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	unit(command: UnitCommand, start: number, end: number): void
	/**
	 * Applies sigmoid to delta-block betas and decay to alphas over items `[start, end)` (`token * values + head`).
	 *
	 * @param command - The decay command
	 * @param start - First work item
	 * @param end - One past the last work item
	 */
	decay(command: DecayCommand, start: number, end: number): void
	/**
	 * Adds a source float slice into a target float slice in place over `[start, end)`.
	 *
	 * @param command - The addition command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	add(command: AddCommand, start: number, end: number): void
	/**
	 * Replaces each `gate` element with its sigmoid and scales `target` by it in place over
	 * `[start, end)`.
	 *
	 * @param command - The modulation command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	modulate(command: ModulateCommand, start: number, end: number): void
	/**
	 * Applies the table GELU in place over elements `[start, end)` of a vision encoder's slice.
	 *
	 * @param command - The activation command
	 * @param start - First element
	 * @param end - One past the last element
	 */
	activate(command: ActivateCommand, start: number, end: number): void
	/**
	 * Adds a bias vector in place to rows `[start, end)`.
	 *
	 * @param command - The bias command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	bias(command: BiasCommand, start: number, end: number): void
	/**
	 * Runs layer normalization with gain and bias over rows `[start, end)`.
	 *
	 * @param command - The layer normalization command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	center(command: CenterCommand, start: number, end: number): void
	/**
	 * Copies rows `[start, end)` of kernel memory, keeping every bit pattern.
	 *
	 * @param command - The row copy command
	 * @param start - First row
	 * @param end - One past the last row
	 */
	copy(command: CopyCommand, start: number, end: number): void
	/**
	 * Runs a single-wakeup mixture-of-experts pass over `(token, slot)` work indices `[start, end)`.
	 *
	 * @param command - The expert pass to run
	 * @param start - First work index
	 * @param end - One past the last work index
	 */
	experts(command: ExpertCommand, start: number, end: number): void
	/**
	 * Scatters and accumulates routed mixture-of-experts outputs into the destination tensor over
	 * tokens `[start, end)`.
	 *
	 * @param command - The expert pass carrying `weights` and `target` offsets
	 * @param start - First token index
	 * @param end - One past the last token index
	 */
	scatterExperts(command: ExpertCommand, start: number, end: number): void
}

/**
 * Runs the forward's kernels over one WebAssembly memory, on one thread or across several.
 *
 * @remarks
 * The thread seam. `src/core` ships a one-thread executor and an executor that runs the shared-memory
 * protocol over a `ThreadHostInterface`, which each host face implements. `multiply`, `attend`,
 * `gate`, `convolve`, and `recur` return once every share has finished, so the forward runs its steps
 * in order. An executor starts on a decoder's `ExecutorContext` or on a vision encoder's
 * `VisionContext`, and on a vision context it runs `multiply` and the attention pass of a
 * `VisionAttendCommand`. `destroy` releases every thread; a later call rejects or throws with the
 * `DESTROYED` code.
 *
 * @example
 * ```ts
 * await executor.start(context)
 * executor.multiply(command)
 * await executor.destroy()
 * ```
 */
export interface ExecutorInterface {
	/** True if the executor's threads need a shared memory; false otherwise. */
	readonly shared: boolean
	/**
	 * Starts the executor's threads over a context's memory and kernel.
	 *
	 * @param context - The memory, kernel, mode, and shape to run: a decoder's, or a vision encoder's
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	start(context: ExecutorContext | VisionContext, signal?: AbortSignal): Promise<void>
	/**
	 * Runs a matrix multiply, one share of weight rows per thread, and returns when every share is done.
	 *
	 * @remarks
	 * When `ACTIVATION_FORMATS` pairs the command's format with `Q8_0` or `Q8_K`, the multiply first
	 * quantizes the `count` input rows into the memory's quantized region on the calling thread, as
	 * llama.cpp's `quantize_row_q8_0_ref` and `quantize_row_q8_K_ref` quantize them. The shares then
	 * take integer dot products of those rows with the stored blocks. The shares of an `F32` or a
	 * `BF16` command read the input rows as 32-bit floats.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void
	/**
	 * Runs a decoder's or a vision encoder's attention pass, split across threads, and returns when
	 * every share is done.
	 *
	 * @param command - The pass to run: a decoder context takes an `AttendCommand`, its causal pass;
	 * a vision context a `VisionAttendCommand`, its unmasked pass over every patch
	 */
	attend(command: AttendCommand | VisionAttendCommand): void
	/**
	 * Runs a SwiGLU gate, one share of elements per thread, and returns when every share is done.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void
	/**
	 * Runs a delta block's causal convolution, one share of channels per thread, and returns when every
	 * share is done.
	 *
	 * @param command - The convolution to run
	 */
	convolve(command: ConvolveCommand): void
	/**
	 * Runs the gated delta rule over a delta block's value heads, one share of value heads per thread,
	 * and returns when every share is done.
	 *
	 * @param command - The pass to run
	 */
	recur(command: RecurCommand): void
	/**
	 * Runs a transposed matrix multiply `dX += dY * W`, splitting columns across threads, and returns
	 * when every share is done.
	 *
	 * @param command - The transposed multiply to run
	 *
	 * @example
	 * ```ts
	 * executor.multiplyTranspose?.(command)
	 * ```
	 */
	multiplyTranspose?(command: MultiplyCommand): void
	/**
	 * Runs RMS normalization over rows, writing scaled outputs into kernel memory.
	 *
	 * @param command - The normalization pass to run
	 *
	 * @example
	 * ```ts
	 * executor.normalize?.({ gain: weights.norm, source: 0, target: 64, rows: 4, width: 16, epsilon: 1e-5 })
	 * ```
	 */
	normalize?(command: NormalizeCommand): void
	/**
	 * Runs rotary pair turns over attention query or key heads in place.
	 *
	 * @param command - The rotation pass to run
	 *
	 * @example
	 * ```ts
	 * executor.rotate?.({ base: 0, stride: 64, heads: 4, head: 16, pairs: 8, interleaved: true, table: 0, count: 2 })
	 * ```
	 */
	rotate?(command: RotateCommand): void
	/**
	 * Scales delta-block query and key heads to unit length in place.
	 *
	 * @param command - The unit normalization pass to run
	 *
	 * @example
	 * ```ts
	 * executor.unit?.({ base: 0, stride: 64, rows: 4, width: 16, epsilon: 1e-6, count: 2 })
	 * ```
	 */
	unit?(command: UnitCommand): void
	/**
	 * Applies sigmoid to delta-block betas and decay to alphas in place.
	 *
	 * @param command - The decay pass to run
	 *
	 * @example
	 * ```ts
	 * executor.decay?.({ base: 0, stride: 64, bias: 1024, factor: 1088, values: 4, count: 2 })
	 * ```
	 */
	decay?(command: DecayCommand): void
	/**
	 * Adds a source float slice into a target float slice in place.
	 *
	 * @param command - The elementwise addition pass to run
	 *
	 * @example
	 * ```ts
	 * executor.add?.({ base: 0, source: 64, length: 64 })
	 * ```
	 */
	add?(command: AddCommand): void
	/**
	 * Replaces each `gate` element with its sigmoid and scales `target` by it in place.
	 *
	 * @param command - The gated-output modulation pass to run
	 *
	 * @example
	 * ```ts
	 * executor.modulate?.({ target: 0, gate: 64, length: 64 })
	 * ```
	 */
	modulate?(command: ModulateCommand): void
	/**
	 * Runs a single-wakeup mixture-of-experts pass over `command.count * command.active` routed
	 * `(token, slot)` expert evaluations, quantizing shared token inputs once before dispatching.
	 *
	 * @remarks
	 * When `command.weights` and `command.target` are provided, the executor also performs the
	 * weighted mixture-of-experts scatter-sum into `command.target`, accumulating each token's slots
	 * in slot order `0` through `command.active - 1`. The forward relies on this when `experts` is
	 * defined, and runs its own scatter-sum only when expert overrides apply.
	 *
	 * @param command - The mixture-of-experts pass to run
	 *
	 * @example
	 * ```ts
	 * executor.experts?.(command)
	 * ```
	 */
	experts?(command: ExpertCommand): void
	/**
	 * Copies strided rows of kernel memory, preserving every bit pattern, and returns when every
	 * share is done.
	 *
	 * @param command - The row copy to run
	 *
	 * @example
	 * ```ts
	 * executor.copy?.({ source: 0, target: 4096, width: 64, count: 4, stride: 64, pitch: 128 })
	 * ```
	 */
	copy?(command: CopyCommand): void
	/**
	 * Opens command recording, so later commands queue in the command ring until `execute`.
	 *
	 * @remarks
	 * Does nothing when recording is already open or the context carries no module.
	 *
	 * @example
	 * ```ts
	 * executor.defer?.()
	 * ```
	 */
	defer?(): void
	/**
	 * Runs every recorded command to completion, in order, and closes recording.
	 *
	 * @remarks
	 * Returns immediately when nothing is recorded. Throws the executor's latched fault when one
	 * exists.
	 *
	 * @example
	 * ```ts
	 * executor.execute?.()
	 * ```
	 */
	execute?(): void
	/**
	 * Applies GELU in place over a vision encoder's slice through the memory's lookup table.
	 *
	 * @param command - The activation pass to run
	 *
	 * @example
	 * ```ts
	 * executor.activate?.({ target: 4096, length: 1024 })
	 * ```
	 */
	activate?(command: ActivateCommand): void
	/**
	 * Adds a bias vector to each of a run of rows in place.
	 *
	 * @param command - The bias pass to run
	 *
	 * @example
	 * ```ts
	 * executor.bias?.({ bias: 1024, target: 4096, width: 64, count: 4 })
	 * ```
	 */
	bias?(command: BiasCommand): void
	/**
	 * Runs layer normalization over rows, writing gained and biased outputs into kernel memory.
	 *
	 * @param command - The layer normalization pass to run
	 *
	 * @example
	 * ```ts
	 * executor.center?.({ gain: 1024, bias: 1280, source: 0, target: 64, rows: 4, width: 16, epsilon: 1e-6 })
	 * ```
	 */
	center?(command: CenterCommand): void
	/** Stops every thread and releases it; a second call does nothing. */
	destroy(): Promise<void>
}

/**
 * Runs one kind of decoder block's mixer over the kernel memory's activation rows.
 *
 * @remarks
 * A backbone holds one mixer for each `BlockMixer` its architecture's blocks run, and calls the mixer
 * a block's layout names for each block in turn. `mix` reads the residual rows, normalizes them with
 * the block's gain, mixes the tokens with the block's cache, and writes the rows the residual adds into
 * the normed rows; the backbone adds them. A token's cache row and its rotary position are apart: the
 * tokens fill the cache rows from `past` on, and each turns by its own `RotaryPosition`, so the rows of
 * an image turn by their grid. `clear` resets the block's cache, so a forward from position 0 starts
 * from nothing. A block whose cache holds a state that cannot return to an earlier row, a delta
 * block, keeps a round's projection rows in the `RoundLayout` region when `mix` is asked to, and
 * `replay` reruns its state over the first of them; an attention block keeps and replays nothing,
 * because a forward reads only the cache rows it wrote. Each refuses a layer whose block runs another
 * mixer with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * mixer.clear(0)
 * mixer.mix(0, tokens.length, 0)
 * ```
 */
export interface MixerInterface {
	/**
	 * Mixes `count` tokens into cache rows `past` onward through one block.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when `keep` is `true` and `count` passes the round's `rows`, or
	 * the memory ends before the `RoundLayout` region does.
	 *
	 * @param layer - The block
	 * @param count - The number of tokens
	 * @param past - The number of tokens the block's cache already holds
	 * @param positions - Each token's rotary position, in order. Default: `[past + i, past + i, past + i]`
	 * for token `i`
	 * @param keep - If `true`, a delta block keeps its projection rows for `replay`; if `false`, it
	 * keeps nothing. Default: `false`
	 */
	mix(
		layer: number,
		count: number,
		past: number,
		positions?: readonly RotaryPosition[],
		keep?: boolean,
		adapter?: AdapterInterface,
		patch?: SectionInterface,
	): void
	/**
	 * Reruns one block's state over the first `count` projection rows its last kept `mix` holds, after
	 * the caller has written back the state that `mix` started from.
	 *
	 * @remarks
	 * A delta block reruns its convolution, the per-token steps between, and its delta rule, so its
	 * window and matrices hold what a forward over those rows alone leaves; an attention block does
	 * nothing. Thrown with the `ARGUMENT` code when `count` passes the round's `rows`.
	 *
	 * @param layer - The block
	 * @param count - The number of kept rows to rerun, from 0 to the round's `rows`
	 *
	 * @example
	 * ```ts
	 * restoreDeltaState(memory, layout, state)
	 * mixer.replay(0, 1)
	 * ```
	 */
	replay(layer: number, count: number): void
	/**
	 * Resets one block's cache.
	 *
	 * @param layer - The block
	 */
	clear(layer: number): void
}

/**
 * Carries what a mixer runs over: the context the executor started on, the started executor, and
 * where the base's weights sit in the context's memory.
 *
 * @example
 * ```ts
 * const options: MixerOptions = { context, executor, weights }
 * ```
 */
export interface MixerOptions {
	/** Holds the context the executor started on. */
	readonly context: ExecutorContext
	/** Holds the started executor, which the backbone owns. */
	readonly executor: ExecutorInterface
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
}

/**
 * Carries the JavaScript a thread host runs on each of its workers.
 *
 * @remarks
 * `source` is the text of a classic script that imports nothing and declares a top-level
 * `serveThread(setup, post)` function. Each host appends one bootstrap line that calls
 * `serveThread` with the worker's first message, the setup with the worker's `index` and the host's
 * `size` added, and a `post` function that sends a message to the calling thread. The program
 * reports ready by posting `{ ready: true }` and refuses to start by posting
 * `{ error: 'reason' }`; the host reads only that first message. The host runs the text with the
 * caller's own authority: never build a program from untrusted text.
 *
 * @example
 * ```ts
 * const program: ThreadProgram = {
 * 	source: 'function serveThread(setup, post) { post({ ready: true }) }',
 * }
 * ```
 */
export interface ThreadProgram {
	/** Holds the script that declares `serveThread(setup, post)`. */
	readonly source: string
}

/**
 * Carries the structured-cloneable record a thread host sends each worker of a program, whose
 * `control` buffer the threads synchronize through.
 *
 * @remarks
 * The host posts each worker its own copy of the record's own enumerable members with the worker's
 * `index` and the host's `size` added, so every worker can compute its share. A program declares
 * any other member it reads, such as a shared memory or a module, beside `control`.
 *
 * @example
 * ```ts
 * await host.start(program, { control: new SharedArrayBuffer(64) })
 * ```
 */
export interface ThreadSetup {
	/** Holds the control slots the calling thread and the workers synchronize through. */
	readonly control: SharedArrayBuffer
}

/**
 * Carries the first message a thread host posts each worker: the setup with the worker's `index`
 * and the host's `size` added, and the host's status buffer.
 *
 * @remarks
 * Each host's bootstrap line hands `setup` to the program's `serveThread`, and records a failure of
 * the worker in `status`, as `THREAD_STATUS_SLOTS` lays it out.
 *
 * @example
 * ```ts
 * const message: ThreadMessage = { setup: { control, index: 0, size: 2 }, status: status.buffer }
 * ```
 */
export interface ThreadMessage {
	/** Holds the setup, with the worker's index and the host's size added. */
	readonly setup: ThreadSetup & { readonly index: number; readonly size: number }
	/** Holds the host's status buffer. */
	readonly status: SharedArrayBuffer
}

/**
 * Carries what a thread executor sends each worker of `KERNEL_PROGRAM`: the executor's context, a
 * decoder's or a vision encoder's, the control buffer of the shared-memory protocol, and the command
 * ring buffer.
 *
 * @remarks
 * A worker reads `memory` and `module` alone, which both contexts carry, so one program serves a
 * backbone's executor and an encoder's. `ring` holds `RING_LIMIT` command descriptors of
 * `RING_STRIDE` 32-bit words each, laid out as `RING_FIELDS` names them. No thread waits on a word of
 * `ring`; every word a thread waits on lives in `control`.
 *
 * @example
 * ```ts
 * await host.start(KERNEL_PROGRAM, {
 * 	...context,
 * 	control: new SharedArrayBuffer(64),
 * 	ring: new SharedArrayBuffer(RING_LIMIT * RING_STRIDE * 4),
 * })
 * ```
 */
export type ThreadContext = (ExecutorContext | VisionContext) &
	ThreadSetup & { readonly ring: SharedArrayBuffer }

/**
 * Starts, waits on, and destroys the worker threads of one host.
 *
 * @remarks
 * The host adapter of the thread seam: `src/server` implements it over `node:worker_threads`, and
 * `src/browser` over Web Workers, refusing with the `HOST` code unless `crossOriginIsolated` holds.
 * `start` runs the program its caller names, infer's `KERNEL_PROGRAM` or another package's own, and
 * refuses a malformed program record with the `ARGUMENT` code. `wait` mirrors `Atomics.wait`, and
 * belongs to the host because a page's main thread may not call `Atomics.wait`: the browser host
 * spins on `Atomics.load` instead. A worker that fails after a successful start never crashes the
 * calling thread's process: the host records the first such failure, a wait it interrupts returns
 * early, and that wait and every later one throw with the `THREAD` code, naming the worker in
 * `context.worker`. Destroy the host then.
 *
 * @example
 * ```ts
 * await host.start(program, setup, signal)
 * host.wait(control, 1, 0, 60_000)
 * await host.destroy()
 * ```
 */
export interface ThreadHostInterface {
	/** Holds the number of worker threads the host starts. */
	readonly size: number
	/**
	 * Starts every worker on a program and its setup, and resolves once each reports ready.
	 *
	 * @param program - The program each worker runs
	 * @param setup - The record each worker receives, with its index and the host's size added
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	start(program: ThreadProgram, setup: ThreadSetup, signal?: AbortSignal): Promise<void>
	/**
	 * Blocks the calling thread while `control[index]` holds `value`, for at most `timeout`
	 * milliseconds.
	 *
	 * @remarks
	 * Thrown with the `THREAD` code, naming the worker in `context.worker`, when a worker has failed
	 * after the host started.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void
	/** Terminates every worker. */
	destroy(): Promise<void>
}

/**
 * Configures a thread host.
 *
 * @remarks
 * `size` is the number of worker threads. Default: one fewer than the host's logical processors,
 * and at least 1. `timeout` is the longest time, in milliseconds, a start waits for every worker to
 * report ready, a positive integer no larger than `MAX_TIMEOUT_MS` of `@orkestrel/timeout`.
 * Default: `THREAD_TIMEOUT`.
 *
 * @example
 * ```ts
 * const options: ThreadHostOptions = { size: 15, timeout: 10_000 }
 * ```
 */
export interface ThreadHostOptions {
	/** Holds the number of worker threads. */
	readonly size?: number
	/** Holds the longest time, in milliseconds, a start waits for every worker to report ready. */
	readonly timeout?: number
}

/**
 * Describes the size an image is prepared at and the grid of tokens it yields, as Ollama's size rule
 * computes them.
 *
 * @remarks
 * `width` and `height` are the prepared size in pixels, each a multiple of the projector's
 * `patch * merge`. `columns` and `rows` count the image's tokens across and down,
 * `width / (patch * merge)` and `height / (patch * merge)`, so the image takes `columns * rows`
 * tokens, from 8 to 4,096 under llama.cpp's limits for a Qwen3.5 projector.
 *
 * @example
 * ```ts
 * const grid: ImageGrid = { width: 640, height: 480, columns: 20, rows: 15 } // 300 tokens
 * ```
 */
export interface ImageGrid {
	/** Holds the prepared width in pixels. */
	readonly width: number
	/** Holds the prepared height in pixels. */
	readonly height: number
	/** Holds the number of tokens across. */
	readonly columns: number
	/** Holds the number of tokens down. */
	readonly rows: number
}

/**
 * Carries one prepared image: its grid and its normalized samples, as a vision encoder reads them.
 *
 * @remarks
 * `values` holds three planes of `grid.width * grid.height` single-precision values, red, then green,
 * then blue, each row by row from the top. Each value is `(sample / 255 - mean) / scale`, with its
 * channel's `mean` and `scale` from the projector, as llama.cpp normalizes them.
 *
 * @example
 * ```ts
 * image.values.length === 3 * image.grid.width * image.grid.height // true
 * ```
 */
export interface ImageTensor {
	/** Holds the size the image is prepared at and its token grid. */
	readonly grid: ImageGrid
	/** Holds the normalized samples, as three planes. */
	readonly values: Float32Array
}

/**
 * Carries one image's rows in a text model's embedding space, with its token grid and the digest that
 * identifies it.
 *
 * @remarks
 * `values` holds `grid.columns * grid.rows` rows, one per token in raster order of the grid, each the
 * text model's `dimension` wide. A backbone reads the rows in place of token embeddings, one cache row
 * each, and turns each by its `RotaryPosition` on the grid. `digest` is the digest of `values`' bytes,
 * so a backbone's cache matches an image by its content.
 *
 * @example
 * ```ts
 * embedding.values.length === embedding.grid.columns * embedding.grid.rows * backbone.architecture.dimension // true
 * ```
 */
export interface ImageEmbedding {
	/** Holds the image's token grid. */
	readonly grid: ImageGrid
	/** Holds one embedding row per token, in raster order. */
	readonly values: Float32Array
	/** Holds the digest of the rows' bytes. */
	readonly digest: Digest
}

/**
 * Names one entry of a backbone's sequence: a token id, or an image's embedding rows.
 *
 * @example
 * ```ts
 * const sequence: readonly SequenceEntry[] = [start, embedding, end, ...tokenizer.encode(' Describe it.')]
 * ```
 */
export type SequenceEntry = number | ImageEmbedding

/**
 * Describes a vision encoder, as a projector file's `clip.vision.*` metadata keys record it.
 *
 * @remarks
 * `dimension` mirrors `embedding_length`, `layers` mirrors `block_count`, `heads` mirrors
 * `attention.head_count`, `width` mirrors `feed_forward_length`, and `epsilon` mirrors
 * `attention.layer_norm_epsilon`; each head is `dimension / heads` wide. `projection` mirrors
 * `projection_dim`: the width of each row the encoder writes, which is the text model's `dimension`.
 * `patch` mirrors `patch_size`, `merge` mirrors `spatial_merge_size`, and `size` mirrors
 * `image_size`, the side in pixels of the image the position embedding's grid is stored for. `mean`
 * and `scale` mirror `image_mean` and `image_std`, one value per red, green, and blue channel.
 *
 * @example
 * ```ts
 * const projector: Projector = {
 * 	dimension: 768,
 * 	layers: 12,
 * 	heads: 12,
 * 	width: 3072,
 * 	projection: 1024,
 * 	patch: 16,
 * 	merge: 2,
 * 	size: 768,
 * 	epsilon: 1e-6,
 * 	mean: [0.5, 0.5, 0.5],
 * 	scale: [0.5, 0.5, 0.5],
 * }
 * ```
 */
export interface Projector {
	/** Holds the width of the encoder's residual stream. */
	readonly dimension: number
	/** Holds the number of encoder blocks. */
	readonly layers: number
	/** Holds the number of attention heads in each block. */
	readonly heads: number
	/** Holds the inner width of each feed-forward block. */
	readonly width: number
	/** Holds the width of each row the encoder writes into the text model's embedding space. */
	readonly projection: number
	/** Holds the side of one patch, in pixels. */
	readonly patch: number
	/** Holds the side, in patches, of the square of patches one token merges. */
	readonly merge: number
	/** Holds the side, in pixels, of the image the position embedding's grid is stored for. */
	readonly size: number
	/** Holds the epsilon of each layer normalization. */
	readonly epsilon: number
	/** Holds the mean subtracted from each channel's sample, red, green, and blue. */
	readonly mean: readonly number[]
	/** Holds the scale each channel's centered sample is divided by, red, green, and blue. */
	readonly scale: readonly number[]
}

/**
 * Configures a backbone: its started executor and that executor's context, where the base's weights
 * sit in the context's memory, the base file's digest and tokenizer, and whether the base ties its
 * output projection to its embedding.
 *
 * @remarks
 * `context` is the context `executor` started on; the backbone reads its `strict` mode, its
 * `architecture`, and its `limit` from it. `weights` locates the base's weights in the context's
 * memory, each matrix in its file's format, as `computeWeightLayout` places them for that
 * `architecture` and `limit` and `writeWeights` writes them; the memory holds at least
 * `weights.length` bytes. `executor` is the started executor, which the backbone then owns and
 * destroys. `digest` is the digest of the base file, and `tokenizer` the tokenizer its metadata
 * defines. If `tied` is `true`, the base's output projection is its embedding; if `false`, the base
 * stores its own, which `predict` refuses. `createBackbone` derives each of them from the base file.
 *
 * `forward` is the forward seam every `embed`, `predict`, and `verify` runs through, which the
 * backbone then owns and destroys before the executor. Default: the CPU half over `context`,
 * `weights`, and `executor`. A forward that leaves `verify` out runs no rounds, so the backbone's
 * `verify` and a generation with a drafter then reject with the `UNSUPPORTED` code; a forward that
 * leaves `prefill` out also refuses a generation with a drafter with that code. `on` wires the
 * initial listeners of the backbone's `BackboneEventMap`, and `error` receives a listener's throw,
 * as `@orkestrel/emitter`'s `EmitterOptions` states.
 *
 * `slots` is the most conversations whose caches the backbone keeps at once over the one base's
 * weights, a positive integer: the slot the forward holds, and the copies the forward's `save`
 * parks outside it. Default: 1. More than one over a forward that leaves `save` or `load` out
 * refuses with the `UNSUPPORTED` code.
 *
 * `prefixes` caps the LRU prefix state snapshots the backbone keeps, a non-negative integer: each
 * a copy the forward's `save` took at a generation's `prefix` boundary, which a later forward
 * whose sequence starts with those token ids loads instead of running them again. A `load` keeps
 * none, since a cache snapshot's tokens hold an image's rows as zero ids, and a `prefix` over the
 * rows it wrote runs from row 0 or a kept snapshot. 2 keeps one conversation's system head and
 * its latest boundary through a loop of any length. Under `InferProvider`, which names a head and
 * a conversation boundary, 1 keeps the conversation boundary alone, so requests that share only
 * their system message run it from row 0 each time, and 2 keeps that head. Beyond 2 the snapshots
 * are kept least recently used. Each step of another conversation keeps one more boundary, and
 * naming a head marks it used, so a conversation that idles while one under another head, or with
 * no system message, steps loses its head first, then its boundary. A snapshot rests exact in
 * both kernel modes, as 32-bit floats, so a forward that loads it computes what a forward from
 * row 0 computes: on Qwen3.5-0.8B and on Qwen3.5-2B a snapshot is 24,576 bytes a row plus
 * 20,201,472 bytes. With `slots` above 1 outside the strict mode a parked slot does not rest
 * exact, so a snapshot taken over rows a parked slot loaded holds that slot's loss. `budget`
 * bounds the snapshots with the parked slots and bindings, and a
 * snapshot that does not fit in it is not kept. Default: 0, so the backbone keeps none. A count
 * that is no non-negative integer refuses with the `ARGUMENT` code, and more than 0 over a forward
 * that leaves `save` or `load` out with the `UNSUPPORTED` code.
 *
 * @example
 * ```ts
 * const options: BackboneOptions = { context, weights, executor, digest, tokenizer, tied: true }
 * ```
 */
export interface BackboneOptions {
	/** Holds the context the executor started on. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
	/** Holds the started executor, which the backbone owns. */
	readonly executor: ExecutorInterface
	/** Holds the digest of the base file. */
	readonly digest: Digest
	/** Holds the tokenizer the base file defines. */
	readonly tokenizer: TokenizerInterface
	/** If `true`, the base's output projection is its embedding; if `false`, the base stores its own. */
	readonly tied: boolean
	/** Holds the forward seam the backbone runs its forwards through, which the backbone owns. */
	readonly forward?: ForwardInterface
	/** Holds the initial listeners of the backbone's events. */
	readonly on?: EmitterHooks<BackboneEventMap>
	/** Holds the handler a throwing listener's error is routed to. */
	readonly error?: EmitterErrorHandler
	/** Holds the most conversations whose cache slots the backbone keeps at once. */
	readonly slots?: number
	/** Holds the most LRU prefix state snapshots the backbone keeps. Default: 0. */
	readonly prefixes?: number
	/** Holds the most distinct `(adapter, scale, patch)` bindings kept parked. Default: `1` (`> 1` requires `forward.save` and `forward.load`). */
	readonly bindings?: number
	/** Holds the maximum CPU memory bytes across all parked bindings, slots, and snapshots. Default: `BINDING_BUDGET`. */
	readonly budget?: number
	/** Holds the active LoRA adapter bound to the backbone at construction. */
	readonly adapter?: AdapterInterface
	/** Holds the active full-rank section patch bound to the backbone at construction. */
	readonly patch?: SectionInterface
	/** Holds the optional expert pager used for 1-layer speculative lookahead staging on MoE bases. */
	readonly pager?: ExpertPagerInterface
}

/**
 * Carries what `createBackbone` loads a base file with: the executor, the kernel mode, the state
 * limit, and the load's signal.
 *
 * @remarks
 * `executor` is an executor that has not started; it runs the forward's kernels, and the backbone
 * owns it once the load starts it. `strict` selects the kernel mode. If `true`, the kernel runs
 * non-relaxed SIMD with an arithmetic exponential, whose bits agree across hosts; if `false`, it
 * runs relaxed SIMD with the host's `Math.exp`. The P2 probe read the strict mode at 1.23 to 1.35
 * times the fast mode's time on Node 22 and Chromium. Default: `false`. `limit` is the most tokens
 * one forward reads: one `embed`'s state, one `predict`'s sequence, and one generation's prompt and
 * drawn tokens together. It sizes the memory. Default: 128. `signal` cancels the load.
 *
 * `forward` creates the forward seam the loaded backbone runs through, over the context and the
 * weights the load lays out, once the executor has started. Default: the CPU half over them and
 * `executor`. `on` wires the initial listeners of `BackboneEventMap`: the load's `load` and
 * `upload` events reach these hooks alone, because they fire before the backbone exists, and the
 * backbone's later events reach them too. `error` receives a listener's throw. `slots` and
 * `prefixes` are the backbone's, as `BackboneOptions` states them.
 *
 * `shared` selects whether the load allocates a shared memory and compiles the kernel for it.
 * Default: the executor's `shared`. Thrown with the `ARGUMENT` code for `shared: false` under a
 * shared executor, and with the `HOST` code for `shared: true` where the host has no
 * `SharedArrayBuffer`.
 *
 * @example
 * ```ts
 * const input: BackboneInput = { executor: createSerialExecutor(), strict: true, limit: 128 }
 * ```
 */
export interface BackboneInput {
	/** Holds the executor that runs the forward's kernels, not yet started. */
	readonly executor: ExecutorInterface
	/** If `true`, the load allocates a shared memory; defaults to the executor's `shared`. */
	readonly shared?: boolean
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict?: boolean
	/** Holds the most tokens one `embed`, one `predict`, or one generation reads. */
	readonly limit?: number
	/** Cancels the load. */
	readonly signal?: AbortSignal
	/** Holds the function that creates the loaded backbone's forward seam. */
	readonly forward?: ForwardFunction
	/** Holds the initial listeners of the load's and the backbone's events. */
	readonly on?: EmitterHooks<BackboneEventMap>
	/** Holds the handler a throwing listener's error is routed to. */
	readonly error?: EmitterErrorHandler
	/** Holds the most conversations whose cache slots the loaded backbone keeps at once. */
	readonly slots?: number
	/**
	 * Holds the most LRU prefix state snapshots the loaded backbone keeps, as `BackboneOptions`
	 * states it. Default: 0.
	 */
	readonly prefixes?: number
	/** Holds the most distinct `(adapter, scale, patch)` bindings kept parked. Default: `1` (`> 1` requires `save` and `load`). */
	readonly bindings?: number
	/** Holds the maximum CPU memory bytes across all parked bindings, slots, and snapshots. Default: `BINDING_BUDGET`. */
	readonly budget?: number
	/** Holds the initial LoRA adapter bound to the loaded backbone. */
	readonly adapter?: AdapterInterface
	/** Holds the initial full-rank section patch bound to the loaded backbone. */
	readonly patch?: SectionInterface
	/** Holds the optional expert pager used for lookahead prefetching and exact verification. */
	readonly pager?: ExpertPagerInterface
}

/**
 * Embeds token states, predicts next-token logits, and generates token ids with a loaded base file,
 * frozen.
 *
 * @remarks
 * A backbone is created loaded: its creation reads the base through a byte source, digests it, lays
 * its weights into memory, builds its tokenizer, and starts its executor, so a caller never holds an
 * unloaded one. `embed` runs a cold forward over the state's tokens alone, stops after `depth`
 * decoder blocks, applies the final normalization, and mean-pools the tokens into one feature of
 * `architecture.dimension` elements. It refuses a state above `limit` or a depth past
 * `architecture.layers` with the `ARGUMENT` code. `predict` runs every block and projects the last
 * token through the tied output embedding into `architecture.vocabulary` logits. `generate` predicts
 * and draws one token at a time after a prompt.
 *
 * A `predict` sequence holds `SequenceEntry` values: token ids, and image embeddings whose rows stand
 * in place of token embeddings. An image fills one cache row per token of its grid, and its rows turn
 * by their `RotaryPosition`, so `limit` counts cache rows. `predict` refuses an embedding whose rows
 * are not `architecture.dimension` wide, and any embedding on a base whose architecture holds no
 * `sections`, with the `ARGUMENT` code. A `generate` prompt holds the same values.
 *
 * The backbone keeps the token list its caches hold. On a base of attention blocks alone, a `predict`
 * reuses the longest prefix its sequence shares with that list, short of the last token, and runs the
 * forward over the rest alone, and an `embed` keeps the prefix its state shares with the list and
 * drops the rest. On a base with delta blocks, whose states cannot return to an earlier position, a
 * `predict` reuses the list only when its sequence extends it, and an `embed` empties it. In the
 * strict mode the cache never changes a `predict` result's bits, so generations and other calls can
 * interleave on one backbone. Calls run one at a time, in the order they arrive. `destroy` releases
 * the executor's threads.
 *
 * `verify` runs a verification round: one forward over a sequence's last rows, which gives each of
 * them its final state and its logits. On a base with delta blocks a round that starts past row 0
 * copies the delta blocks' states before those rows and keeps their projection rows, so the next
 * `predict` or `verify` whose sequence
 * leaves the list inside those rows returns the delta blocks to the rows it keeps, rerunning their
 * convolution and delta rule over the kept rows alone, rather than running from position 0. An
 * implementation that runs no rounds leaves `verify` out.
 *
 * `emitter` carries the `BackboneEventMap` events a backbone emits after its creation: one `token`
 * per token a generation yields. An implementation that emits no events leaves it out.
 *
 * @example
 * ```ts
 * const feature = await backbone.embed(backbone.tokenizer.encode('Refund my order'), 18)
 * feature.length // 576
 * await backbone.destroy()
 * ```
 */
export interface BackboneInterface {
	/** Holds the decoder's shape. */
	readonly architecture: Architecture
	/** Holds the digest of the base file. */
	readonly digest: Digest
	/** Holds the tokenizer the base file defines. */
	readonly tokenizer: TokenizerInterface
	/** True if the kernel runs the strict mode; false otherwise. */
	readonly strict: boolean
	/**
	 * Holds the most cache rows one `embed`, one `predict`, or one generation reads: one per token, and
	 * one per token of each image's grid.
	 */
	readonly limit: number
	/** Holds the emitter of the backbone's events, where the implementation emits them. */
	readonly emitter?: EmitterInterface<BackboneEventMap>
	/** Holds the active LoRA adapter bound to the backbone, or undefined when running unadapted. */
	readonly adapter?: AdapterInterface | undefined
	/** Holds the active full-rank section patch bound to the backbone, or undefined when unpatched. */
	readonly patch?: SectionInterface | undefined
	/**
	 * Holds the reading of the graphics device the backbone's forward runs on, or undefined where the
	 * forward reports none, as `ForwardInterface.device` states it.
	 */
	readonly device?: DeviceReading | undefined
	/**
	 * Embeds one state at a feature depth.
	 *
	 * @param tokens - The state's token ids, at most `limit`
	 * @param depth - The number of decoder blocks to run, from 1 to `architecture.layers`
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	embed(tokens: readonly number[], depth: number, signal?: AbortSignal): Promise<Float32Array>
	/**
	 * Predicts the next-token logits for a sequence, reusing what the cache holds of it.
	 *
	 * @remarks
	 * Projects the final hidden state through `output.weight` when the base stores an untied output
	 * projection and through `token_embd.weight` when tied. Rejects with the `ARGUMENT` code for an
	 * empty sequence, one above `limit`, or an id outside the vocabulary.
	 *
	 * The forward checks the signal when its turn comes and before each block after the first, and
	 * nowhere after the last block's check. An abort that lands after that check rejects nothing: the
	 * forward completes, and `predict` resolves with the logits.
	 *
	 * @param sequence - The sequence's token ids and image embeddings, filling at least 1 and at most
	 * `limit` cache rows, and ending with a token id
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code
	 * @returns A fresh array of `architecture.vocabulary` logits, the score of each token after the
	 * sequence
	 *
	 * @example
	 * ```ts
	 * const logits = await backbone.predict(backbone.tokenizer.encode('The capital of France is'))
	 * logits.length === backbone.architecture.vocabulary // true
	 * ```
	 */
	predict(sequence: readonly SequenceEntry[], signal?: AbortSignal): Promise<Float32Array>
	/**
	 * Predicts the final state and the next-token logits at each of a sequence's last `count` rows in
	 * one forward, reusing what the cache holds of the rows before them.
	 *
	 * @remarks
	 * The rows before the last `count` run as `predict` runs them, and the last `count` rows always run
	 * in this forward. In the strict mode each row's state and logits equal, bit for bit, what a
	 * one-token `predict` at that row gives for its logits. Rejects as `predict` does, and with the
	 * `ARGUMENT` code for a `count` that is no integer from 1 to `ROUND_ROWS`, a sequence whose last
	 * `count` entries are not all token ids, and a memory that ends before the `RoundLayout` region.
	 *
	 * @param sequence - The sequence's token ids and image embeddings, as `predict` takes them
	 * @param count - The number of rows at the end of the sequence to check, from 1 to `ROUND_ROWS`
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code
	 * @returns Each checked row's final state and logits, in order, each a fresh array
	 *
	 * @example
	 * ```ts
	 * const round = await backbone.verify([...prompt, token, ...proposals], 1 + proposals.length)
	 * round.logits.length === 1 + proposals.length // true
	 * ```
	 */
	verify?(
		sequence: readonly SequenceEntry[],
		count: number,
		signal?: AbortSignal,
	): Promise<ForwardResult>
	/**
	 * Generates token ids after a prompt, one at a time, over the cache.
	 *
	 * @remarks
	 * Each step predicts over the prompt and every token drawn so far, so the cache forwards the prompt
	 * once and one token per later step, then draws with `options.sampler`, or takes the highest
	 * logit, the lowest id among equal logits, when no sampler is given. The generation ends as
	 * llama.cpp's server ends a completion with its context shift off, its default
	 * (`tools/server/server-context.cpp`, `process_token`), whose stop types Ollama 0.40.16 relays:
	 * `end` when a draw is a token of `tokenizer.ends`, which is not yielded, as llama.cpp leaves an
	 * end-of-generation token's text out; `limit` once `options.limit` tokens are yielded, before a
	 * further draw; and `context` once the prompt and the yielded tokens fill `limit`, after the token
	 * that fills it, which is never forwarded. An end token wins at any step, and `context` wins when
	 * the token that fills `limit` is also the last the cap admits, as llama.cpp checks the context
	 * first.
	 *
	 * A prompt holds token ids and image embeddings, as a `predict` sequence does, and fills 1 to
	 * `limit` − 1 cache rows, as llama.cpp refuses a prompt that fills its context. The first `next()`
	 * rejects with the `ARGUMENT` code for a prompt or an `options.limit` `checkGeneration` refuses,
	 * and for a prompt `predict` refuses, and with the `DESTROYED` code after `destroy`. A draw outside the vocabulary rejects
	 * with the `ARGUMENT` code. An abort rejects the pending `next()` with the `ABORT` code, at the
	 * forward's next block or when the generation resumes, and ends the generation; a `return()` ends
	 * it too. Neither leaves a forward running, so the backbone's next call gives what a fresh
	 * backbone gives. An abort that lands after a step's last block check, as `predict` states, lets
	 * that step finish: it yields its token, and the next `next()` rejects with the `ABORT` code, or,
	 * when the draw is an end token, it returns `end`.
	 *
	 * With `options.drafter`, the prompt's rows run through the forward's `prefill`, in one forward,
	 * so the drafter reads the target's state at every position. Each step after the prompt checks the
	 * drawn token and the drafter's proposals in one `verify`, draws at each position in turn (keeping
	 * each proposal while it equals the sampler's draw so the generation yields the exact tokens a
	 * generation without the drafter yields when uncoupled — `options.sampler` absent, `temperature`
	 * undefined or `0`, coupling sampler methods absent, or `drafter.draft` absent — and matching
	 * exact target marginal distributions through Doeblin–Thorisson maximal coupling when
	 * `drafter.draft` runs with a coupling sampler at positive `temperature`), and the next `verify`
	 * returns the delta blocks to the rows it keeps. A step proposes at most
	 * `drafter.count` tokens, one fewer than the tokens the cap and `limit` still admit, and none
	 * where the drafter's own rows would pass `limit`, as llama.cpp's server caps a draft. The
	 * result's `drafter` counts the proposals and the kept ones. The drafter is off while the prompt
	 * holds an image embedding, so each step then forwards one token, and the result carries no
	 * drafter counts.
	 *
	 * With `options.shift`, a generation that fills `limit` shifts its context, as `ShiftOptions`
	 * states, and continues, so it ends with `end`, or with `limit` at its cap, and with `context`
	 * only when the shift can drop no row; the cap wins over the shift when the token that fills
	 * `limit` is the last the cap admits, as llama.cpp stops at `n_predict` first with its shift on.
	 * The sampler still reads every token drawn, the dropped ones included, as llama.cpp's sampler
	 * keeps its own history. Without a cap, the generation runs until an end token. After a Llama
	 * shift, the kept rows' turned keys differ in their last bits from the keys a cold forward over
	 * the cut sequence writes, so a later step's bits depend on whether another call ran on the slot
	 * between the steps. The first `next()` rejects with the `ARGUMENT` code for a `keep` that is no
	 * non-negative integer and a `discard` that is no positive integer, and with the `UNSUPPORTED`
	 * code for a shift beside a drafter, and over a prompt that holds an image embedding, as
	 * llama.cpp's server turns its shift off with a projector loaded.
	 *
	 * @param sequence - The prompt's token ids and image embeddings, filling at least 1 and fewer than
	 * `limit` cache rows
	 * @param options - The sampler, the cap on new tokens, the drafter, the slot key, and the shift
	 * @param signal - Cancels the generation; the pending `next()` then rejects with the `ABORT` code
	 * @returns A generator of each drawn token id, returning why the generation ended
	 *
	 * @example
	 * ```ts
	 * const prompt = backbone.tokenizer.encode('Refund my order')
	 * const tokens = await Array.fromAsync(backbone.generate(prompt, { limit: 8 }))
	 * tokens.length <= 8 // true
	 * ```
	 */
	generate(
		sequence: readonly SequenceEntry[],
		options?: GenerationOptions,
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult>
	/**
	 * Binds, rescales, or removes a LoRA adapter on the backbone, clearing cached states whenever the
	 * active digest or scale changes.
	 *
	 * @remarks
	 * Serializes behind forwards in flight. Refuses a non-finite scale with the `ARGUMENT` code, an
	 * adapter that fails `checkAdapterBinding` with the `BINDING` code, an active adapter over a
	 * forward that leaves `adapt` out with the `UNSUPPORTED` code, an aborted signal with the `ABORT`
	 * code, and a call after `destroy` with the `DESTROYED` code.
	 *
	 * @param adapter - The LoRA adapter to bind, or undefined to run the base unadapted
	 * @param options - The optional override scale and abort signal
	 *
	 * @example
	 * ```ts
	 * await backbone.adapt(adapter, { scale: 0.5 })
	 * await backbone.adapt(undefined)
	 * ```
	 */
	adapt?(adapter?: AdapterInterface, options?: AdaptOptions): Promise<void>
	/**
	 * Drops the adapter weights the backbone's forward keeps resident for the named digests, as
	 * `ForwardInterface.evict` states.
	 *
	 * @remarks
	 * Serializes behind forwards in flight and changes no active binding and no cached state. Resolves
	 * without work over a forward that leaves `evict` out, and rejects with the `DESTROYED` code after
	 * `destroy`.
	 *
	 * @param digests - The digests of the adapters to drop
	 *
	 * @example
	 * ```ts
	 * await backbone.evict?.([retired.digest])
	 * ```
	 */
	evict?(digests: readonly Digest[]): Promise<void>
	/**
	 * Binds or clears an immutable full-rank section patch on the backbone, clearing cached states
	 * whenever the active patch digest changes.
	 *
	 * @param patch - The section patch to bind, or undefined to run the base unpatched
	 * @param options - Optional abort signal
	 *
	 * @example
	 * ```ts
	 * await backbone.section?.(patch)
	 * await backbone.section?.(undefined)
	 * ```
	 */
	section?(patch?: SectionInterface, options?: SectionInput): Promise<void>
	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position log-probabilities over
	 * a sequence, excluding tokens before `options.prompt`.
	 *
	 * @param sequence - The token ids and optional prompt image embeddings, filling 2 to `limit` rows
	 * @param options - Optional prompt token boundary (default `1`) and abort signal
	 * @returns The mean cross-entropy loss, scored token count, and per-position log-probabilities
	 *
	 * @example
	 * ```ts
	 * const reading = await backbone.score?.(tokens, { prompt: 4 })
	 * reading?.logprobs.length === reading?.count // true
	 * ```
	 */
	score?(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult>
	/**
	 * Computes mean-pooled prefix embeddings for every prefix `tokens[0..t]` at `options.depth` in a
	 * single causal forward pass.
	 *
	 * @param tokens - The token ids, from 1 to `limit`
	 * @param options - Optional layer depth (default `architecture.layers`) and abort signal
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 *
	 * @example
	 * ```ts
	 * const vectors = await backbone.prefixes?.(Uint32Array.of(1, 2, 3), { depth: 2 })
	 * vectors?.length === 3 * backbone.architecture.dimension // true
	 * ```
	 */
	prefixes?(tokens: Uint32Array | readonly number[], options?: PrefixInput): Promise<Float32Array>
	/**
	 * Drafts one speculative round after a token prefix, for a local or remote verifier to couple.
	 *
	 * @remarks
	 * The round carries token ids only: a prefix that holds an image embedding is refused with the
	 * `UNSUPPORTED` code, and an image conversation hands off through `save` and `load`. A sampled
	 * round draws from the SplitMix32 stream `0` of `computeRoundSeed`, and truncates each proposal's
	 * support to `DRAFT_SPARSE_LIMIT` ids before it normalizes and draws, so the round carries exactly
	 * the distribution it drew from. A greedy round carries token ids alone. The round stops early
	 * where the top-two logit gap falls under `input.margin`. The backbone keeps one private delta
	 * checkpoint per round and restores it on the next `draft` or `predict` after a rejection.
	 *
	 * @param input - The prefix tokens, the proposal count, the sampler, and the early-stop margin
	 * @param signal - Cancels the round; it then rejects with the `ABORT` code
	 * @returns The drafted round, keyed by the backbone's binding key and the prefix length
	 *
	 * @example
	 * ```ts
	 * const round = await drafter.draft?.({ tokens: prompt, count: 4 })
	 * round?.proposals.length // at most 4
	 * ```
	 */
	draft?(input: DraftInput, signal?: AbortSignal): Promise<DraftRound>
	/**
	 * Verifies a drafted round against the backbone's own distribution and settles its accepted
	 * prefix and the following token.
	 *
	 * @remarks
	 * A greedy round verifies with `selection`; a sampled round couples each proposal against the
	 * target's distribution with a fresh sampler on the SplitMix32 stream `1` of `computeRoundSeed`,
	 * so the draft draw and the acceptance draw stay independent and the output keeps the target's
	 * marginal. The round carries token ids only, and a prefix that holds an image embedding is
	 * refused with the `UNSUPPORTED` code. A round whose binding key differs from the backbone's is
	 * refused with the `BINDING` code. The verdict's `status` is `'missing'` where the backbone no
	 * longer holds the round's `past` prefix, and `'settled'` otherwise.
	 *
	 * @param round - The drafted round to verify
	 * @param signal - Cancels the verification; it then rejects with the `ABORT` code
	 * @returns The verdict: the accepted count, the following token, the status, and the forward time
	 *
	 * @example
	 * ```ts
	 * const verdict = await target.couple?.(round)
	 * verdict?.accepted // from 0 to round.proposals.length
	 * ```
	 */
	couple?(round: DraftRound, signal?: AbortSignal): Promise<DraftVerdict>
	/**
	 * Saves the backbone's cached prefix as a portable cache snapshot keyed by its binding key.
	 *
	 * @remarks
	 * A strict backbone defaults to `'F32'` pages and an `'F32'` delta, and refuses any other format
	 * with the `BINDING` code. Otherwise the pages default to `'Q8_0'` rows and the delta to `'F16'`;
	 * a `'Q8_0'` delta is opt-in through `input.delta`. The snapshot carries no compression.
	 *
	 * @param input - The optional cache page format and delta snapshot format
	 * @param signal - Cancels the save; it then rejects with the `ABORT` code
	 * @returns The snapshot of the cached tokens, their cache pages, and the hybrid delta state
	 *
	 * @example
	 * ```ts
	 * const snapshot = await backbone.save?.({ format: 'F16' })
	 * snapshot?.tokens.length // the cached prefix length
	 * ```
	 */
	save?(input?: SaveInput, signal?: AbortSignal): Promise<CacheSnapshot>
	/**
	 * Loads a cache snapshot into the backbone's cache, so the next forward resumes after its tokens.
	 *
	 * @remarks
	 * A snapshot whose binding key differs from the backbone's is refused with the `BINDING` code, and
	 * a strict backbone refuses any snapshot whose pages or delta are not `'F32'` with the `BINDING`
	 * code.
	 *
	 * @param snapshot - The snapshot to load, as `save` returns it
	 * @param signal - Cancels the load; it then rejects with the `ABORT` code
	 * @returns A promise that settles when the cache holds the snapshot's prefix
	 *
	 * @example
	 * ```ts
	 * await backbone.load?.(snapshot)
	 * ```
	 */
	load?(snapshot: CacheSnapshot, signal?: AbortSignal): Promise<void>
	/** Releases the executor's threads and the memory. */
	destroy(): Promise<void>
}

/**
 * Carries the parameters of a linear head over standardized features.
 *
 * @remarks
 * `matrix` holds one row of `width` weights per label, in label order, and `bias` one value per
 * label. `mean` and `scale` hold one value per feature element: the head reads element `c` of a
 * feature as `(feature[c] - mean[c]) / scale[c]`. A head file stores them as the `HEAD_TENSORS`
 * tensors, in F32.
 *
 * @example
 * ```ts
 * const weights: HeadWeights = {
 * 	matrix: Float32Array.of(1, 0, 0, 1),
 * 	bias: Float32Array.of(0, 0),
 * 	mean: Float32Array.of(0, 0),
 * 	scale: Float32Array.of(1, 1),
 * }
 * ```
 */
export interface HeadWeights {
	/** Holds the `[labels, width]` weight matrix, row-major. */
	readonly matrix: Float32Array
	/** Holds the bias of each label. */
	readonly bias: Float32Array
	/** Holds the mean subtracted from each feature element. */
	readonly mean: Float32Array
	/** Holds the positive scale each centered feature element is divided by. */
	readonly scale: Float32Array
}

/**
 * Turns a backbone feature into a calibrated distribution over its labels.
 *
 * @remarks
 * A head is read from a head file whose record binds it to its base by digest. Its creation refuses a
 * head whose base digest, depth, or feature width does not fit the backbone with the `BINDING` code.
 *
 * @example
 * ```ts
 * const probabilities = head.predict(await backbone.embed(tokens, head.record.depth))
 * probabilities.length === head.record.labels.length // true
 * ```
 */
export interface HeadInterface {
	/** Holds the digest of the head file. */
	readonly digest: Digest
	/** Holds the head file's `orkestrel.*` record. */
	readonly record: HeadRecord
	/**
	 * Predicts the calibrated distribution over the head's labels.
	 *
	 * @param feature - A feature the backbone pooled at the record's depth
	 * @returns The probability of each label, in label order, summing to 1
	 */
	predict(feature: Float32Array): readonly number[]
}

/**
 * Configures a head: its file's digest, its record, its weights, and its softmax mode.
 *
 * @remarks
 * `digest` is the digest of the head file, a 64-character lowercase hexadecimal SHA-256, and `record`
 * its `orkestrel.*` record. `weights` holds one row per label. If `strict` is `true`, the softmax
 * exponentiates through `exponentiate`; if `false`, through `Math.exp`. `createHead` passes its
 * backbone's `strict`, so a head and the backbone it reads run one mode.
 *
 * @example
 * ```ts
 * const options: HeadOptions = { digest, record, weights, strict: true }
 * ```
 */
export interface HeadOptions {
	/** Holds the digest of the head file. */
	readonly digest: Digest
	/** Holds the head's `orkestrel.*` record. */
	readonly record: HeadRecord
	/** Holds the head's weights, one row per label. */
	readonly weights: HeadWeights
	/** If `true`, the softmax exponentiates through `exponentiate`; if `false`, through `Math.exp`. */
	readonly strict: boolean
}

/**
 * Carries what `createHead` binds a head file with: the backbone it was fitted on, and the read's
 * signal.
 *
 * @remarks
 * `backbone` is the backbone the head reads features from: the head file must name its digest, read
 * a depth within its layers, and read features of its dimension, and the head takes its `strict`
 * mode. `signal` cancels the read.
 *
 * @example
 * ```ts
 * const input: HeadInput = { backbone, signal: AbortSignal.timeout(10_000) }
 * ```
 */
export interface HeadInput {
	/** Holds the backbone the head reads features from. */
	readonly backbone: BackboneInterface
	/** Cancels the read. */
	readonly signal?: AbortSignal
}

/**
 * Encodes a prepared image into rows of a text model's embedding space with a projector file's vision
 * encoder, frozen.
 *
 * @remarks
 * An encoder is created loaded: its creation reads the projector through a byte source, digests it,
 * lays its weights into a memory of its own, and starts its own executor on a `VisionContext`, so a
 * projector's bytes never add to a backbone's memory. `encode` runs llama.cpp's `qwen3vl` graph: the
 * patch convolution, the position embedding, and in each block the layer normalization, the two-axis
 * rotary, attention over every patch with no mask, and the GELU feed-forward; then the final
 * normalization and the merger, which writes one row of `projector.projection` values per token. It
 * refuses an image of more than `limit` tokens, or one whose grid is not a whole number of the
 * projector's `patch * merge`, with the `ARGUMENT` code. Calls run one at a time, in the order they
 * arrive. `destroy` releases the executor's threads and the memory.
 *
 * @example
 * ```ts
 * const embedding = await encoder.encode(image)
 * embedding.values.length === image.grid.columns * image.grid.rows * encoder.projector.projection // true
 * ```
 */
export interface EncoderInterface {
	/** Holds the vision encoder's shape. */
	readonly projector: Projector
	/** Holds the digest of the projector file. */
	readonly digest: Digest
	/** True if the kernel runs the strict mode; false otherwise. */
	readonly strict: boolean
	/** Holds the most image tokens one `encode` reads. */
	readonly limit: number
	/**
	 * Encodes one prepared image into embedding rows.
	 *
	 * @param image - The prepared image, of at most `limit` tokens
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns The image's rows, grid, and digest
	 *
	 * @example
	 * ```ts
	 * const embedding = await encoder.encode(image, AbortSignal.timeout(60_000))
	 * ```
	 */
	encode(image: ImageTensor, signal?: AbortSignal): Promise<ImageEmbedding>
	/** Releases the executor's threads and the memory. */
	destroy(): Promise<void>
}

/**
 * Configures how `renderPDFImages` renders a PDF's pages into PNG images for a provider.
 *
 * @remarks
 * `pages` lists the zero-based page indices to render, in the order given; default: every page in
 * order. `preset` names the vision token budget each page is rendered at, as `@orkestrel/pdf`'s
 * `computePDFGrid` reads it. Default: `'balanced'`. `tokens` caps each page's tokens and takes
 * precedence over `preset`. `align` is the side in pixels of one token, which each rendered side is a
 * multiple of. Default: 32, a Qwen3.5 projector's `patch * merge`. `limits` overrides the PDF
 * reader's safety caps.
 *
 * @example
 * ```ts
 * const options: PDFRenderImagesOptions = { pages: [0, 2], preset: 'dense' }
 * ```
 */
export interface PDFRenderImagesOptions {
	/** Holds the zero-based indices of the pages to render, in order. */
	readonly pages?: readonly number[]
	/** Holds the vision token budget preset each page renders at. */
	readonly preset?: PDFGridPreset
	/** Holds the most tokens each page renders at, taking precedence over `preset`. */
	readonly tokens?: number
	/** Holds the side in pixels of one token, which each rendered side is a multiple of. */
	readonly align?: number
	/** Holds overrides of the PDF reader's safety caps. */
	readonly limits?: PDFLimitInput
}

/**
 * Defines a structured-cloneable PDF worker pool capable of running core `@orkestrel/pdf` jobs,
 * satisfied structurally by `@orkestrel/pdf/server`'s `createPDFNodeWorker` and
 * `@orkestrel/pdf/browser`'s `createPDFWebWorker`.
 *
 * @remarks
 * Callers own and destroy the pool. When passed to `encodePDFPages` or `extractPDFPages` with a
 * `Uint8Array` source, each job copies the source bytes into its own buffer before enqueuing so the
 * caller's `Uint8Array` is never detached across worker transfers, forwards `limits` to every job,
 * maps any `PDFJobRefusal` settlement into a thrown `PDFError`, and settles results in requested
 * page order.
 *
 * @example
 * ```ts
 * const pool: PDFJobPoolInterface = { enqueue: (job, options) => executePDFJob(job, bytes, options?.signal) }
 * ```
 */
export interface PDFJobPoolInterface {
	/**
	 * Enqueues one PDF job for off-thread execution and settles with its result or deterministic refusal.
	 *
	 * @param job - Structured-cloneable PDF job descriptor
	 * @param options - Optional cancellation signal for this job entry
	 *
	 * @example
	 * ```ts
	 * const outcome = await pool.enqueue({ operation: 'count', source: { via: 'bytes', bytes } })
	 * ```
	 */
	enqueue(job: PDFJob, options?: { readonly signal?: AbortSignal }): Promise<PDFJobOutcome>
}

/**
 * Configures how `encodePDFPage` renders a single opened PDF page for an encoder.
 *
 * @remarks
 * `preset` names the vision token budget the page renders at, as `@orkestrel/pdf`'s
 * `PDF_GRID_PRESET_TOKENS` maps it. Default: `'balanced'`. `tokens` caps the page's tokens and
 * takes precedence over `preset`. Either budget is capped at the encoder's `limit`, and the page
 * renders at a multiple of the projector's `patch * merge`.
 *
 * @example
 * ```ts
 * const options: PDFEncodePageOptions = { preset: 'dense' }
 * ```
 */
export interface PDFEncodePageOptions {
	/** Holds the vision token budget preset the page renders at. */
	readonly preset?: PDFGridPreset
	/** Holds the most tokens the page renders at, taking precedence over `preset`. */
	readonly tokens?: number
}

/**
 * Configures how `encodePDFPages` renders a PDF's pages for an encoder.
 *
 * @remarks
 * `pages` lists the zero-based page indices to encode, in the order given; default: every page in
 * order. `preset` names the vision token budget each page is rendered at, as `@orkestrel/pdf`'s
 * `PDF_GRID_PRESET_TOKENS` maps it. Default: `'balanced'`. `tokens` caps each page's tokens and takes
 * precedence over `preset`. Either budget is capped at the encoder's `limit`, and each page renders
 * at a multiple of the encoder's `patch * merge`. `limits` overrides the PDF reader's safety caps.
 * `pool` supplies an optional `@orkestrel/pdf` worker pool (`createPDFNodeWorker` or
 * `createPDFWebWorker`) to render in-memory `Uint8Array` sources off the calling thread while
 * copying source bytes per job, forwarding `limits`, mapping `PDFJobRefusal` to `PDFError`, and
 * preserving page order; the caller owns and destroys `pool`.
 *
 * @example
 * ```ts
 * const options: PDFEncodePagesOptions = { pages: [0], tokens: 300 }
 * ```
 */
export interface PDFEncodePagesOptions extends PDFEncodePageOptions {
	/** Holds the zero-based indices of the pages to encode, in order. */
	readonly pages?: readonly number[]
	/** Holds overrides of the PDF reader's safety caps. */
	readonly limits?: PDFLimitInput
	/** Holds an optional worker pool for off-thread page rendering of `Uint8Array` sources. */
	readonly pool?: PDFJobPoolInterface
}

/**
 * Configures how `extractPDFPages` extracts text, profiles, and selective page embeddings from a
 * PDF document.
 *
 * @remarks
 * Inherits `pages`, `preset`, `tokens`, `limits`, and `pool` from `PDFEncodePagesOptions`.
 * `categories` selects which `PDFPageCategory` values (`'blank'`, `'scanned'`, `'digital'`,
 * `'mixed'`), as `@orkestrel/pdf`'s `inferPDFPageCategory(profile)` classifies them, receive a
 * vision `embedding`. Default: all four categories.
 *
 * @example
 * ```ts
 * const options: PDFExtractPagesOptions = { categories: ['scanned', 'mixed'], preset: 'balanced' }
 * ```
 */
export interface PDFExtractPagesOptions extends PDFEncodePagesOptions {
	/** Holds the page categories to vision-encode into `embedding`. Default: every category. */
	readonly categories?: readonly PDFPageCategory[]
}

/**
 * Carries one PDF page's extracted reading-order text, drawing profile, and optional vision
 * embedding returned by `extractPDFPages`.
 *
 * @remarks
 * `text.index` holds the zero-based page index, and `@orkestrel/pdf`'s
 * `inferPDFPageCategory(profile)` derives the page's category. `embedding` is present when the
 * derived category is included in `PDFExtractPagesOptions.categories`.
 *
 * @example
 * ```ts
 * const category = inferPDFPageCategory(content.profile)
 * ```
 */
export interface PDFPageContent {
	/** Holds the page's zero-based index, point geometry, and reading-order text blocks. */
	readonly text: PDFTextPage
	/** Holds the page's glyph, image, path, and coverage profile. */
	readonly profile: PDFPageProfile
	/** Holds the page's vision embedding when its derived category was selected for vision encoding. */
	readonly embedding?: ImageEmbedding
}

/**
 * Configures an encoder: its started executor and that executor's vision context, where the
 * projector's weights sit in the context's memory, and the projector file's digest.
 *
 * @remarks
 * `context` is the context `executor` started on; the encoder reads its `strict` mode, its
 * `projector`, and its `limit` from it. `weights` locates the projector's weights in the context's
 * memory, which holds at least `weights.length` bytes. `executor` is the started executor, which the
 * encoder then owns and destroys. `digest` is the digest of the projector file. An encoder's factory
 * derives each of them from the projector file.
 *
 * @example
 * ```ts
 * const options: EncoderOptions = { context, weights, executor, digest }
 * ```
 */
export interface EncoderOptions {
	/** Holds the vision context the executor started on. */
	readonly context: VisionContext
	/** Holds where the projector's weights sit in the context's memory. */
	readonly weights: ProjectorLayout
	/** Holds the started executor, which the encoder owns. */
	readonly executor: ExecutorInterface
	/** Holds the digest of the projector file. */
	readonly digest: Digest
}

/**
 * Carries what an encoder's factory loads a projector file with: the executor, the kernel mode, the
 * token limit, and the load's signal.
 *
 * @remarks
 * `executor` is an executor that has not started, and a different one from every backbone's; the
 * encoder owns it once the load starts it. `strict` selects the kernel mode, as `BackboneInput`'s
 * does. Default: `false`. `limit` is the most image tokens one `encode` reads, which sizes the memory.
 * Default: 1,024. `signal` cancels the load.
 *
 * @example
 * ```ts
 * const input: EncoderInput = { executor: createSerialExecutor(), strict: true, limit: 512 }
 * ```
 */
export interface EncoderInput {
	/** Holds the executor that runs the encoder's multiplies, not yet started. */
	readonly executor: ExecutorInterface
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict?: boolean
	/** Holds the most image tokens one `encode` reads. */
	readonly limit?: number
	/** Cancels the load. */
	readonly signal?: AbortSignal
}

/**
 * Carries what one verification forward reads at each position it checks: the final state and the
 * next-token logits.
 *
 * @remarks
 * `states[i]` holds the `architecture.dimension` values of the residual row after the final
 * normalization at the `i`th checked position, before the output projection: the state a drafter
 * pairs with the token after it. `logits[i]` holds the `architecture.vocabulary` logits that row
 * projects to. Both hold one fresh row per checked position, in order.
 *
 * @example
 * ```ts
 * result.states.length === result.logits.length // true
 * ```
 */
export interface ForwardResult {
	/** Holds each checked position's final state, in order. */
	readonly states: readonly Float32Array[]
	/** Holds each checked position's next-token logits, in order. */
	readonly logits: readonly Float32Array[]
}

/**
 * Carries what one `prefill` reads: the final state of each row it runs, and the next-token logits
 * of its last row.
 *
 * @remarks
 * `states[i]` holds the `architecture.dimension` values of row `past + i` after the final
 * normalization, as `ForwardResult` holds a checked position's state: the state a drafter pairs with
 * the token after it. `logits` holds the `architecture.vocabulary` logits the last row projects to.
 * Each array is fresh.
 *
 * @example
 * ```ts
 * result.states.length === rows - command.past // true
 * ```
 */
export interface PrefillResult {
	/** Holds each row's final state, in order. */
	readonly states: readonly Float32Array[]
	/** Holds the last row's next-token logits. */
	readonly logits: Float32Array<ArrayBuffer>
}

/**
 * Describes one `embed` forward: a state's tokens run cold from position 0 through its first
 * `depth` blocks, then pooled.
 *
 * @remarks
 * The forward writes each token's embedding row into the residual rows, runs the first `depth`
 * blocks, clearing each before it runs, applies the final normalization to each token's row, and
 * averages them, each element rounded to single precision first. `check` throws when the call must
 * stop, with the `ABORT` or the `DESTROYED` code; `ForwardInterface` states where each half calls
 * it. The backbone admits `tokens` and `depth` before the command reaches the seam.
 *
 * @example
 * ```ts
 * const command: EmbedCommand = { tokens: [1, 2, 3], depth: 12, check: () => checkSignal(signal, 'The forward') }
 * ```
 */
export interface EmbedCommand {
	/** Holds the state's token ids, from 1 to the context's `limit` of them. */
	readonly tokens: readonly number[]
	/** Holds the number of decoder blocks to run, from 1 to `architecture.layers`. */
	readonly depth: number
	/** Throws when the forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
}

/**
 * Describes one `predict` forward: a sequence's rows from cache row `past` on, run through every
 * block, the last row projected into the next-token logits.
 *
 * @remarks
 * `sequence` is the whole sequence, whose rows before `past` the blocks' caches already hold. The
 * forward writes each entry's rows from `past` on into the residual rows, each token id's embedding
 * row and each image's rows, turns each by its `RotaryPosition`, runs every block, clearing each
 * first when `past` is 0, final-normalizes the last row, and multiplies it by the tied embedding.
 * The backbone chooses `past` from the cached list it keeps and admits the sequence first. `check`
 * is as `EmbedCommand` states.
 *
 * @example
 * ```ts
 * const command: PredictCommand = { sequence: tokens, past: 12, check: () => checkSignal(signal, 'The forward') }
 * ```
 */
export interface PredictCommand {
	/** Holds the whole sequence's token ids and image embeddings. */
	readonly sequence: readonly SequenceEntry[]
	/** Holds the number of cache rows the blocks already hold of the sequence. */
	readonly past: number
	/** Throws when the forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
}

/**
 * Describes one `verify` round: a sequence's rows from `past` to before its last `count`, run as
 * `predict` runs them, then its last `count` rows in one forward that keeps them for a later
 * `restore`.
 *
 * @remarks
 * On a base with delta blocks the round copies every delta block's window and matrices after the
 * rows before the last `count`, into the result's `state`, when those rows hold at least one: a
 * round from row 0 clears every block, so it copies none. It keeps the last `count` rows'
 * projection rows in the `RoundLayout` region. It final-normalizes each of the last `count` rows
 * and projects each into its logits. `count` runs from 1 to `ROUND_ROWS`, and the last `count`
 * entries are token ids; the backbone admits both first.
 *
 * @example
 * ```ts
 * const command: RoundCommand = { sequence: [...tokens, ...proposals], past: 12, count: 3, check }
 * ```
 */
export interface RoundCommand extends PredictCommand {
	/** Holds the number of rows at the end of the sequence the round checks. */
	readonly count: number
	/** Holds the optional device top-k candidate count (`1` to `PASS_SELECT_LIMIT`) selected per checked row; when honored, `logits` entries hold empty `Float32Array(0)` placeholders and results arrive in `selections`. */
	readonly selection?: number
}

/**
 * Carries what one `verify` round reads at each checked row, and the delta blocks' state before
 * those rows.
 *
 * @remarks
 * `states` and `logits` are as `ForwardResult` holds them; when `RoundCommand.selection` is honored,
 * `logits` carries empty `Float32Array(0)` placeholders in checked-row order and `selections` holds
 * each row's `SelectResult`. `state` holds every delta block's window and matrices after the rows
 * before the checked ones, which a later `restore` writes back; it is absent on a base of attention
 * blocks alone, whose caches need no copy, and after a round from row 0, which a later rewind runs
 * cold. A forward can reuse `state`'s arrays at its next round, as the default `KernelForward` does,
 * so `state` holds until that round.
 *
 * @example
 * ```ts
 * result.state?.past === rows - command.count // true, on a base with delta blocks
 * ```
 */
export interface RoundResult extends ForwardResult {
	/** Holds the delta blocks' state before the checked rows, where the base has delta blocks. */
	readonly state?: DeltaState
	/** Holds the per-row device top-k selections when `RoundCommand.selection` was honored, in checked row order. */
	readonly selections?: readonly SelectResult[]
}

/**
 * Describes one `restore`: a round's delta state written back, then the first `count` rows that
 * round kept rerun through every delta block.
 *
 * @remarks
 * After a `restore`, every delta block holds what a forward over the rows up to `state.past` plus
 * `count` leaves. `count` runs from 0 to the round's `count`. The backbone decides when a sequence
 * leaves its cached list inside a round's rows and how many of them it keeps.
 *
 * @example
 * ```ts
 * const command: RestoreCommand = { state, count: kept - state.past }
 * ```
 */
export interface RestoreCommand {
	/** Holds the delta state the last round copied. */
	readonly state: DeltaState
	/** Holds the number of the round's kept rows to rerun. */
	readonly count: number
}

/**
 * Describes one `shift`: a run of cache rows dropped after the kept ones, and the rows after that run
 * moved down to follow them, their keys turned back.
 *
 * @remarks
 * The blocks hold `rows` cache rows of one sequence. Every attention block drops rows `keep` to
 * before `keep + discard`, moves rows `keep + discard` to before `rows` down by `discard`, and turns
 * each moved key head's rotary elements back by `discard` positions, so the blocks hold `rows` −
 * `discard` rows. `keep` runs from 0, `discard` from 1, and `keep + discard` stays below `rows`; the
 * backbone admits all three, as `ShiftOptions` states, and sends a `shift` only on a base of
 * attention blocks alone.
 *
 * @example
 * ```ts
 * const command: ShiftCommand = { keep: 4, discard: 62, rows: 127 }
 * ```
 */
export interface ShiftCommand {
	/** Holds the number of leading cache rows kept. */
	readonly keep: number
	/** Holds the number of cache rows dropped after the kept ones. */
	readonly discard: number
	/** Holds the number of cache rows the blocks hold before the shift. */
	readonly rows: number
}

/**
 * Runs a backbone's whole forward pass behind one asynchronous seam: the embedding rows, every
 * block, the final normalization, and the readout, and a round's state save and restore.
 *
 * @remarks
 * The forward seam. A backbone keeps above it the call queue, the cached list, the rewind decision,
 * and the generation's accept, step, walk, settle, and draw, and sends each forward through it as
 * one command. The CPU half runs the forward over the kernel memory with the mixers and the
 * executor, its strict bits equal to the forward it replaces. The graphics half runs it on a
 * graphics device with one readback per command, and no graphics claim is a bit claim.
 *
 * Each command's `check` throws to stop the forward. The CPU half yields to the host before each
 * block after the first and calls `check` then, so an abort or a `destroy` rejects at the next
 * block, and no check follows the last block's. The graphics half cannot stop a submission the
 * device holds: under `embed`, `predict`, `select`, `prefill`, `verify`, `score`, and `batch` it calls
 * `check` before each submission after the first and after it reads back, and holds at most
 * `FORWARD_FLIGHT` of them unfinished, so an abort rejects after the device finishes those. Its
 * `predict` runs passes of at most its `chunk` rows, and its `embed` one pass.
 *
 * `verify` and `restore` run a verification round and return the delta blocks to its kept rows,
 * and `prefill` runs a drafted generation's prompt in one forward, keeping each row's final state.
 * An implementation that runs no rounds, the graphics half, leaves all three out. `save` copies the
 * cache rows the blocks hold of a sequence out of the forward, and `load` writes such a copy back,
 * so a backbone parks one conversation's slot while another's runs; an implementation that keeps no
 * slots, the graphics half, leaves both out. `shift` drops a run of cache rows on a base of
 * attention blocks alone and turns the moved rows' keys, for a generation's context shift; an
 * implementation that leaves it out, the graphics half, makes a backbone run the cut sequence again
 * instead. Each command's array results are fresh arrays the caller owns. `destroy` releases what
 * the forward holds; a later command rejects with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * logits.length === architecture.vocabulary // true
 * ```
 */
export interface ForwardInterface {
	/**
	 * Holds the reading of the graphics device the forward runs on, or undefined where it runs on none
	 * or cannot report it.
	 *
	 * @remarks
	 * Plain data, not the live `GPUDevice`. `limits` and `features` are the running device's, which can
	 * be smaller than its adapter's. A CPU forward and a forward behind a port report none.
	 */
	readonly device?: DeviceReading | undefined
	/**
	 * Runs a state cold through its first `depth` blocks and pools its final-normalized rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>>
	/**
	 * Runs a sequence's rows from `past` on through every block and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>>
	/**
	 * Runs a verification round over a sequence's last `count` rows.
	 *
	 * @param command - The sequence, the rows its caches hold, the rows to check, and the stop check
	 * @returns Each checked row's final state and logits, and the delta state before them
	 *
	 * @example
	 * ```ts
	 * const round = await forward.verify?.({ sequence: [...tokens, ...proposals], past, count: 3, check })
	 * round?.logits.length // 3
	 * ```
	 */
	verify?(command: RoundCommand): Promise<RoundResult>
	/**
	 * Runs a sequence's rows from `past` on through every block in one forward, keeps each row's final
	 * state, and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns Each row's final state, and the last row's logits
	 *
	 * @example
	 * ```ts
	 * const opening = await forward.prefill?.({ sequence: prompt, past: 0, check })
	 * opening?.states.length === prompt.length // true
	 * ```
	 */
	prefill?(command: PredictCommand): Promise<PrefillResult>
	/**
	 * Writes a round's delta state back and reruns the first `count` of its kept rows.
	 *
	 * @param command - The round's delta state and the number of kept rows to rerun
	 *
	 * @example
	 * ```ts
	 * await forward.restore?.({ state, count: 1 }) // the delta blocks hold the round's first kept row
	 * ```
	 */
	restore?(command: RestoreCommand): Promise<void>
	/**
	 * Copies the cache rows the blocks hold of a sequence's first `rows` rows out of the forward.
	 *
	 * @param command - The number of cache rows to copy
	 * @returns A fresh copy of those rows, and of the delta blocks' state after them
	 *
	 * @example
	 * ```ts
	 * const cache = await forward.save?.({ rows: 12 })
	 * cache?.rows // 12
	 * ```
	 */
	save?(command: SaveCommand): Promise<CacheState>
	/**
	 * Writes a saved copy back, so the blocks hold what they held when it was saved.
	 *
	 * @param command - The copy to write back
	 *
	 * @example
	 * ```ts
	 * await forward.load?.({ state: cache }) // a predict from `cache.rows` continues the saved sequence
	 * ```
	 */
	load?(command: LoadCommand): Promise<void>
	/**
	 * Drops a run of cache rows after the kept ones and moves the later rows down, turning their keys
	 * back by the dropped count.
	 *
	 * @param command - The kept rows, the dropped rows, and the rows the blocks hold
	 *
	 * @example
	 * ```ts
	 * await forward.shift?.({ keep: 4, discard: 62, rows: 127 }) // the blocks then hold 65 rows
	 * ```
	 */
	shift?(command: ShiftCommand): Promise<void>
	/**
	 * Applies, rescales, or removes a LoRA adapter on the forward without mutating base weights.
	 *
	 * @param command - The adapter to bind, or undefined to clear it, and an optional scale override
	 *
	 * @example
	 * ```ts
	 * await forward.adapt?.({ adapter, scale: 0.5 })
	 * ```
	 */
	adapt?(command: AdaptCommand): Promise<void>
	/**
	 * Drops the adapter weights the forward keeps resident for the named digests.
	 *
	 * @remarks
	 * Matches each kept adapter by its own `digest` and by the `digest` of each of its `members`, so
	 * one digest drops the adapter and every composition that holds it. Releases an inactive match at
	 * once. The active adapter keeps running and releases its weights when a later `adapt` replaces or
	 * clears it. Ignores a digest the forward does not hold, and keeps every other adapter resident. An
	 * implementation that keeps no inactive adapter leaves `evict` out.
	 *
	 * @param command - The digests of the adapters to drop
	 *
	 * @example
	 * ```ts
	 * await forward.evict?.({ digests: [retired.digest] })
	 * ```
	 */
	evict?(command: EvictCommand): Promise<void>
	/**
	 * Applies or removes an immutable full-rank section patch on the forward without mutating base
	 * weights.
	 *
	 * @param command - The section patch to bind, or undefined to clear
	 *
	 * @example
	 * ```ts
	 * await forward.section?.({ patch })
	 * ```
	 */
	section?(command: SectionCommand): Promise<void>
	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position log-probabilities over
	 * a sequence from row 0 using strip-mined vocabulary readout.
	 *
	 * @param command - The sequence, prompt boundary, and stop check
	 * @returns The mean cross-entropy loss, scored token count, and per-position log-probabilities
	 *
	 * @example
	 * ```ts
	 * const result = await forward.score?.({ sequence: tokens, prompt: 1, check })
	 * ```
	 */
	score?(command: ScoreCommand): Promise<ScoreResult>
	/**
	 * Computes packed `[tokens.length, architecture.dimension]` mean-pooled prefix embeddings at
	 * `command.depth` in one cold causal pass.
	 *
	 * @param command - The tokens, depth, and stop check
	 * @returns Packed prefix embeddings
	 *
	 * @example
	 * ```ts
	 * const vectors = await forward.prefixes?.({ tokens: [1, 2, 3], depth: 2, check })
	 * ```
	 */
	prefixes?(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>>
	/** Releases what the forward holds; a second call does nothing. */
	destroy(): Promise<void>
}

/**
 * Carries the recent-token penalties a device-side selection applies before its top-k cut.
 *
 * @remarks
 * Each key reads as `SamplerOptions` states it, with the same defaults: `presence` 0, `frequency`
 * 0, `repeat` 1, and `window` `PRESENCE_WINDOW`.
 *
 * @example
 * ```ts
 * const penalty: SelectPenalty = { presence: 1.5, window: 64 }
 * ```
 */
export type SelectPenalty = Pick<SamplerOptions, 'presence' | 'frequency' | 'repeat' | 'window'>

/**
 * Describes one top-k token selection command sent to a forward seam that selects candidates on the
 * device without reading back the whole vocabulary.
 *
 * @remarks
 * `penalty` reads the last `window` token ids of `sequence`, skipping image embeddings, and adjusts
 * each one's logit as `Sampler` does: `repeat`, then `frequency`, then `presence`, then `bias`. The
 * top-k cut runs over the adjusted logits, and `SelectResult.logits` holds the adjusted values.
 *
 * @example
 * ```ts
 * const command: SelectCommand = { sequence: [1, 2, 3], past: 2, limit: 1, check: () => undefined }
 * ```
 */
export interface SelectCommand extends PredictCommand {
	/** Holds the number of top candidates to return (`1` to `PASS_SELECT_LIMIT`). */
	readonly limit: number
	/** Holds additive logit offsets keyed by token id, as `SamplerOptions.bias` states it. */
	readonly bias?: Readonly<Record<number, number>>
	/** Holds the recent-token penalties, read over the last `window` token ids of `sequence`. */
	readonly penalty?: SelectPenalty
	/** Holds an optional allowed-token bitset of at least `Math.ceil(vocabulary / 32)` 32-bit words where bit `id` is `1` when token `id` is admitted and `0` when masked to `-Infinity` before bias, penalties, and the top-k cut. */
	readonly bitset?: Uint32Array
}

/**
 * Carries the top-k token ids and their logits returned by a device-side selection pass, ordered by
 * descending logit and ascending token id on ties.
 *
 * @example
 * ```ts
 * const result: SelectResult = { ids: Uint32Array.of(7), logits: Float32Array.of(4.5) }
 * ```
 */
export interface SelectResult {
	/** Holds the selected token ids, ordered by descending logit and ascending id on ties. */
	readonly ids: Uint32Array<ArrayBuffer>
	/** Holds the logit of each selected token id, in the same order. */
	readonly logits: Float32Array<ArrayBuffer>
}

/**
 * Describes one multi-step greedy autoregressive decode command submitted to a forward seam.
 *
 * @example
 * ```ts
 * const command: AdvanceCommand = { sequence: [1, 2, 3], past: 2, count: 4, check: () => undefined }
 * ```
 */
export interface AdvanceCommand extends PredictCommand {
	/** Holds the number of consecutive greedy tokens (`1` to `PASS_ADVANCE_LIMIT`) to decode in one command. */
	readonly count: number
}

/**
 * Carries the winning token ids and their logits from a multi-step greedy `advance` command, plus
 * the pre-batch delta state on hybrid bases.
 *
 * @remarks
 * `state` holds the pre-batch delta state on hybrid bases when the unrolled device advance path
 * runs, which a later `restore` uses to rewind on early end tokens or mask transitions. It is
 * omitted on attention-only bases, when the rolling single-step path runs, and on CPU
 * `ForwardWorker` advances.
 *
 * @example
 * ```ts
 * const result: AdvanceResult = { ids: Uint32Array.of(7, 8), logits: Float32Array.of(4.5, 3.2) }
 * ```
 */
export interface AdvanceResult {
	/** Holds the decoded greedy token ids, in generation order. */
	readonly ids: Uint32Array<ArrayBuffer>
	/** Holds the winning logit of each decoded token id, in the same order. */
	readonly logits: Float32Array<ArrayBuffer>
	/** Holds the delta blocks' state before the advanced rows, where the base has delta blocks. */
	readonly state?: DeltaState
}

/**
 * Extends `ForwardInterface` with device-side top-k selection for greedy and bounded top-k decoding
 * without reading back the full vocabulary.
 *
 * @example
 * ```ts
 * const selected = await forward.select({ sequence: tokens, past: 0, limit: 1, check: () => undefined })
 * selected.ids[0] // highest-logit token id
 * ```
 */
export interface SelectForwardInterface extends ForwardInterface {
	/**
	 * Runs a sequence from `past` onward and returns the top `command.limit` token ids and logits
	 * selected on the device.
	 *
	 * @param command - The sequence, cached row count, candidate limit, and stop check
	 * @returns The top candidate ids and logits, ordered by descending logit and ascending id on ties
	 */
	select(command: SelectCommand): Promise<SelectResult>
	/**
	 * Decodes `command.count` consecutive greedy tokens from `past` onward on the device in one
	 * readback.
	 *
	 * @param command - The sequence, cached row count, token count, and stop check
	 * @returns The decoded greedy token ids and their winning logits, in generation order, plus the
	 * optional pre-batch delta state on hybrid bases
	 */
	advance?(command: AdvanceCommand): Promise<AdvanceResult>
}

/**
 * Names optional WebGPU shader features enabled when compiling WGSL pass programs.
 *
 * @example
 * ```ts
 * const features: ShaderFeatures = { subgroups: true, f16: true }
 * ```
 */
export interface ShaderFeatures {
	/** True when the device enables WGSL `subgroups` (`subgroupAdd` / `subgroupMax`). */
	readonly subgroups: boolean
	/** True when the device enables WGSL `shader-f16` (`f16` tile staging with `f32` accumulation). */
	readonly f16: boolean
}

/**
 * Locates one full-rank `Section` replacement tensor inside the graphics section device buffer.
 *
 * @example
 * ```ts
 * const entry: PassSectionEntry = { offset: 0, size: 1024, rows: 16, columns: 16 }
 * ```
 */
export interface PassSectionEntry {
	/** Holds the aligned byte offset of the replacement `F32` tensor in the section buffer. */
	readonly offset: number
	/** Holds the byte length of the replacement tensor. */
	readonly size: number
	/** Holds the row count (`1` for 1D gain, bias, or factor vectors). */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
}

/**
 * Locates every full-rank `Section` replacement tensor packed into the graphics section device
 * buffer, aligned to the device's storage buffer offset alignment.
 *
 * @example
 * ```ts
 * const layout = computePassSectionLayout(patch, 256)
 * layout.length > 0 // true
 * ```
 */
export interface PassSectionLayout {
	/** Maps canonical keys (`<layer>:<target>` or `top:<target>`) to their aligned byte locations. */
	readonly entries: ReadonlyMap<string, PassSectionEntry>
	/** Holds the total byte length of the packed section buffer. */
	readonly length: number
}

/**
 * Carries what every forward seam runs over: the context whose memory holds the base's weights,
 * and where they sit in it.
 *
 * @remarks
 * `context` is the context the backbone's executor started on, and `weights` locates the base's
 * weights in its memory, as `BackboneOptions` holds both. The graphics half reads the weights' bytes
 * from that memory.
 *
 * @example
 * ```ts
 * const options: ForwardOptions = { context, weights }
 * ```
 */
export interface ForwardOptions {
	/** Holds the context the executor started on. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
	/** Holds the initial LoRA adapter bound to the forward, if any. */
	readonly adapter?: AdapterInterface
	/** Holds the initial full-rank section patch bound to the forward, if any. */
	readonly patch?: SectionInterface
	/** Holds the optional expert pager used for 1-layer speculative lookahead staging on MoE bases. */
	readonly pager?: ExpertPagerInterface
}

/**
 * Configures the CPU half of the forward seam: the context, the weights, and the started executor
 * its mixers run over.
 *
 * @remarks
 * `executor` is the started executor, which the backbone owns and destroys; the CPU half runs its
 * multiplies, attention passes, gates, convolutions, and delta rules through it.
 *
 * `chunk` turns chunked prefill on: the most rows one pass through the blocks runs, a positive
 * integer. A `predict`, a `prefill`, and the rows a `verify` runs before its checked ones then run
 * in passes of at most `chunk` rows, each through every block before the next starts, so a pass
 * writes at most `chunk` activation rows, the rows from row 0 that every pass reuses. In the strict
 * mode each row's cache, state, and logits equal the unchunked forward's bit for bit, as a forward
 * over the rows its cache holds does. An `embed` and a round's checked rows run in one pass. The
 * memory stays sized for the context's `limit` activation rows. Default: none, so every forward
 * runs its rows in one pass. Thrown with the `ARGUMENT` code at construction for a `chunk` that is
 * no positive integer.
 *
 * @example
 * ```ts
 * const options: KernelForwardOptions = { context, weights, executor }
 * ```
 */
export interface KernelForwardOptions extends ForwardOptions {
	/** Holds the started executor, which the backbone owns. */
	readonly executor: ExecutorInterface
	/** Holds the most rows one pass through the blocks runs, which turns chunked prefill on. */
	readonly chunk?: number
}

/**
 * Creates a forward seam over a loaded base's context and weights.
 *
 * @remarks
 * `createBackbone` calls it after its executor has started, and the backbone then owns the forward.
 * `signal` cancels the creation; it then rejects with the `ABORT` code. `progress` receives the bytes
 * of the weights the device has taken so far and the whole upload's size, as
 * `GraphicsForwardOptions.progress` states them. A forward that uploads nothing, or that runs behind
 * a worker's or a thread's port, never calls it.
 *
 * @example
 * ```ts
 * const forward: ForwardFunction = (options, signal, progress) =>
 * 	createGraphicsForward({ ...options, ...pickDefined({ progress }) }, signal)
 * ```
 */
export type ForwardFunction = (
	options: ForwardOptions,
	signal?: AbortSignal,
	progress?: (bytes: number, size: number) => void,
) => Promise<ForwardInterface>

/**
 * Names the events a backbone and its load emit, each to its listener's arguments.
 *
 * @remarks
 * `load` reports the bytes of the base file read so far and the file's size: its `bytes` never
 * decrease, and it reports `bytes` equal to `size` exactly once, last. `upload` reports the bytes of
 * the weights the graphics device has taken so far and the upload's size, by the same rule: it fires
 * after the last `load`, while the load's forward uploads, and starts again from 0. A load whose
 * forward uploads nothing or runs behind a port reports no `upload`. `token` reports each token a
 * generation yields, once per token, before the generator yields it; its `forced` is `true` for a
 * token the mask forced and `false` for one the model drew, so a decode rate counts the tokens whose
 * `forced` is `false`. The ids a mask forces before the first forward are reported after that forward
 * has read the prompt, or at the end of a generation that runs no forward. `metric` reports one named
 * measure of a generation or of a forward pass: `first` and `decode` per drawn token, `draft` per
 * drafter call, and `prefill` and `restore` per forward pass, whether a generation, `predict`,
 * `select`, or a prefill ran it. `first` is the time from the generation's start to its first drawn
 * token, which includes the whole prompt forward; `decode` is the time from one drawn token to the
 * next, so it includes the consumer's own time between pulls and the time of the forced tokens
 * between the two. `prefill` is the rate of one forward pass over
 * its own rows, so it differs from `first`, which also carries sampling and the generator's start.
 * With no `metric` listener attached, a generation reads no clock. A throwing listener never stops
 * the work; its error reaches the `error` handler.
 *
 * @example
 * ```ts
 * const on: EmitterHooks<BackboneEventMap> = { load: (bytes, size) => render(bytes / size) }
 * ```
 */
export type BackboneEventMap = {
	readonly load: readonly [bytes: number, size: number]
	readonly upload: readonly [bytes: number, size: number]
	readonly token: readonly [token: number, forced: boolean]
	readonly metric: readonly [name: InferMetricName, value: number]
}

/**
 * Names a metric a backbone or a batch scheduler reports to a `metric` listener, one of the `INFER_METRICS` members.
 *
 * @example
 * ```ts
 * const name: InferMetricName = 'decode'
 * ```
 */
export type InferMetricName = (typeof INFER_METRICS)[number]

/**
 * Names a program a graphics forward's compute pass runs, one of the `PASS_PROGRAMS` members.
 *
 * @remarks
 * Each program mirrors one step of the CPU forward: `embed` the embedding row write, `normalize`
 * the RMS normalization with a gain, `multiply` a matrix multiply in its weight's format, `sigmoid`
 * a gate or a beta replaced by its sigmoid, `rotate` the rotary turn, `copy` a row copy, `attend`
 * the causal attention pass, `scale` the gated attention output, `add` the residual sum, `gate` the
 * SwiGLU gate, `convolve` a delta block's convolution, `unit` the unit-length query and key heads,
 * `decay` an alpha replaced by its decay, `recur` the gated delta rule, `pool` the mean of the
 * final-normalized rows, and `lora` a low-rank adapter projection and in-place accumulation.
 * `route` the router softmax, top-k selection, and ledger tally of a mixture-of-experts block,
 * `expert` one routed expert's multiply per routed item in its weight's format, `mixture` the
 * weighted sum of each token's routed expert outputs, and `factor` a row scale by one
 * `ArchitectureScales` multiplier.
 *
 * @example
 * ```ts
 * const program: PassProgram = 'multiply'
 * ```
 */
export type PassProgram = (typeof PASS_PROGRAMS)[number]

/**
 * Locates one LoRA adapter pair's aligned `down` and `up` weight matrices inside device buffer 2.
 *
 * @example
 * ```ts
 * const entry: PassAdapterPair = { down: 256, up: 1024 }
 * ```
 */
export interface PassAdapterPair {
	/** Holds the byte offset of the pair's `[rank, columns]` `down` matrix in buffer 2. */
	readonly down: number
	/** Holds the byte offset of the pair's `[rows, rank]` `up` matrix in buffer 2. */
	readonly up: number
}

/**
 * Locates the rank scratch region and every adapter pair's matrices inside device buffer 2, each
 * aligned to the device's storage buffer offset alignment.
 *
 * @example
 * ```ts
 * const layout = computePassAdapterLayout(adapter, 128, 256)
 * layout.scratch // 0
 * ```
 */
export interface PassAdapterLayout {
	/** Holds the byte offset of the `h` rank scratch region in buffer 2. */
	readonly scratch: number
	/** Holds each pair's aligned byte offsets in buffer 2, in `adapter.pairs` order. */
	readonly pairs: readonly PassAdapterPair[]
	/** Holds the total byte length of buffer 2. */
	readonly length: number
}

/**
 * Locates one contiguous weight bank window in a model's packed kernel memory, as `[start, end)`.
 *
 * @remarks
 * `start` and `end` count bytes from the start of the kernel memory, aligned to the device's
 * storage buffer offset alignment at `start` relative to the weight image base so every tensor
 * inside the bank preserves its offset modulo `limits.alignment`. `planPassBanks` plans one or
 * more banks in `WeightLayout` order, and `PassPlan.banks` carries them in device buffer order
 * (`1..banks.length`).
 *
 * @example
 * ```ts
 * const bank: PassBank = { start: 1_048_576, end: 1_074_790_400 }
 * ```
 */
export interface PassBank {
	/** Holds the inclusive byte offset where the bank begins in kernel memory. */
	readonly start: number
	/** Holds the exclusive byte offset where the bank ends in kernel memory. */
	readonly end: number
}

/**
 * Carries one write of a weight bank's bytes to its device buffer.
 *
 * @remarks
 * `offset` and the length of `bytes` are multiples of 4. The writes of one bank cover each of its
 * bytes one time, in ascending order.
 *
 * @example
 * ```ts
 * const write: PassWrite = { offset: 0, bytes: new Uint8Array(4) }
 * ```
 */
export interface PassWrite {
	/** Holds the byte offset in the bank's device buffer where the write begins. */
	readonly offset: number
	/** Holds the bytes to write, a view of the kernel memory where they need no repacking. */
	readonly bytes: Uint8Array
}

/**
 * Locates one storage binding of a compute pass: a byte window of one device buffer.
 *
 * @remarks
 * `buffer` indexes the plan's `buffers`, and `offset` and `size` count bytes in it. `offset` is a
 * multiple of the limits' `alignment`, and `size` is at most their `binding`. A matrix whose bytes
 * pass `binding` splits by runs of whole rows across several bindings.
 *
 * @example
 * ```ts
 * const binding: PassBinding = { buffer: 0, offset: 1_048_576, size: 270_172_160 }
 * ```
 */
export interface PassBinding {
	/** Holds the index of the device buffer the binding reads or writes. */
	readonly buffer: number
	/** Holds the byte offset of the binding's window in the buffer. */
	readonly offset: number
	/** Holds the byte length of the binding's window. */
	readonly size: number
}

/**
 * Describes one compute pass a graphics forward dispatches: its program, its bindings, its
 * workgroups, and its uniform values.
 *
 * @remarks
 * `format` is the weight format a `PassFamily` pass (`multiply`, `multiplyBitset`, `transpose`,
 * `embed`, `expert`, `expertGate`) or `multiplyLora` decodes, and absent for every other program. `bindings` are in the order the program's binding slots declare them. `groups` is the
 * workgroup count on each of the three axes, each at most the limits' `groups`. `parameters` are the
 * values the program's uniform block holds, in its order, each written as the 32-bit type the
 * program declares at its position.
 *
 * @example
 * ```ts
 * const dispatch: PassDispatch = { program: 'add', bindings, groups: [4, 1, 1], parameters: [1024] }
 * ```
 */
export interface PassDispatch {
	/** Names the program the pass runs. */
	readonly program: PassProgram
	/** Names the weight format the program decodes, where it decodes one. */
	readonly format?: WeightFormat
	/** Holds the pass's storage bindings, in slot order. */
	readonly bindings: readonly PassBinding[]
	/** Holds the workgroup count on each axis. */
	readonly groups: readonly [x: number, y: number, z: number]
	/** Holds the values of the program's uniform block, in order. */
	readonly parameters: readonly number[]
}

/**
 * Names the skinny backward program an `F32` low-rank pass dispatch routes to, and its workgroups.
 *
 * @remarks
 * `resolveSkinnyPass` returns one for a `multiply` whose rows, or a `transpose` whose columns, number
 * at most `PASS_SKINNY_RANK` over a long axis of at least `PASS_SKINNY_SPAN`. The program keeps the
 * dispatch's bindings and parameters, and runs one 64-invocation workgroup per token row.
 *
 * @example
 * ```ts
 * const pass: SkinnyPass = { program: 'skinnyMultiply', groups: [64, 1, 1] }
 * ```
 */
export interface SkinnyPass {
	/** Names the skinny backward program the dispatch runs. */
	readonly program: 'skinnyMultiply' | 'skinnyTranspose'
	/** Holds the workgroup count on each axis: one per token row. */
	readonly groups: readonly [number, number, number]
}

/**
 * Carries what the pass planner plans one graphics forward's block passes from: the shape, the
 * weights, the state limit, the device's limits, and the rows the forward runs.
 *
 * @remarks
 * `architecture`, `weights`, and `limit` are the backbone's, as `ForwardOptions` and its context
 * hold them. `limits` are the limits the device was created with. The forward runs `count` rows
 * into cache rows `past` onward through the first `depth` blocks. The planner reads nothing else,
 * so it runs on every host.
 *
 * @example
 * ```ts
 * const input: PassPlanInput = { architecture, weights, limit: 128, limits, count: 1, past: 12, depth: 24 }
 * ```
 */
export interface PassPlanInput {
	/** Holds the decoder's shape. */
	readonly architecture: Architecture
	/** Holds where the base's weights sit in the kernel memory. */
	readonly weights: WeightLayout
	/** Holds the most cache rows one forward holds. */
	readonly limit: number
	/** Holds the limits the device was created with. */
	readonly limits: DeviceLimits
	/** Holds the number of rows the forward runs. */
	readonly count: number
	/** Holds the number of cache rows the blocks already hold. */
	readonly past: number
	/** Holds the number of decoder blocks the forward runs. */
	readonly depth: number
	/** Holds an optional active LoRA adapter whose pairs run in device buffer `1 + banks.length + (rotarySpill ? 1 : 0)`. */
	readonly adapter?: AdapterInterface
	/** Holds an optional active full-rank section patch whose replacement tensors run in a dedicated device buffer. */
	readonly patch?: SectionInterface
	/** Enables the lookahead route pass for the next MoE layer when true or omitted. */
	readonly lookahead?: boolean
	/** Holds an optional per-bank weight byte cap; defaults to `PASS_BANK_CAP`. */
	readonly cap?: number
	/** Holds the single-sequence attention KV cache format; defaults to `'F32'`. */
	readonly cache?: CacheFormat
}

/**
 * Carries the options the pass fuser reads when merging adjacent compute passes and picking fast kernels.
 *
 * @remarks
 * `limits` supplies the hardware alignment and workgroup bounds, and `strict` keeps strict-mode
 * floating-point order when `true` while permitting reordered fast kernels when `false`.
 *
 * @example
 * ```ts
 * const options: PassFuseOptions = { limits, strict: false }
 * ```
 */
export interface PassFuseOptions {
	/** Holds the limits the device was created with. */
	readonly limits: DeviceLimits
	/** Preserves strict-mode addition order when true and enables reordered fast kernels when false. */
	readonly strict: boolean
}

/**
 * Carries one graphics forward's planned Buffer 0 activation and scratch layout, with element
 * offsets starting at zero.
 *
 * @remarks
 * Holds per-pass working tensors for at most `Math.min(limit, FORWARD_CHUNK)` rows. Dense
 * decoders omit the `hidden` LoRA scratch region, while mixture-of-experts decoders include both
 * `experts` and `hidden`.
 *
 * @example
 * ```ts
 * const state = computePassStateLayout(architecture, 128)
 * state.projected // 0
 * ```
 */
export interface PassStateLayout {
	/** Holds the element offset where projected mixer inputs begin (`0`). */
	readonly projected: number
	/** Holds the element offset where attended head outputs begin. */
	readonly attended: number
	/** Holds the element offset where residual activation rows begin. */
	readonly residual: number
	/** Holds the element offset where normalized activation rows begin. */
	readonly normed: number
	/** Holds the element offset where gated feed-forward rows begin. */
	readonly gated: number
	/** Holds the element offset where gated product rows begin. */
	readonly product: number
	/** Holds the element offset where vocabulary readout logits begin. */
	readonly logits: number
	/** Holds the element offset where attention gate rows begin. */
	readonly gates: number
	/** Holds optional mixture-of-experts scratch offsets in elements. */
	readonly experts?: ExpertScratchLayout
	/** Holds the element offset of stacked LoRA hidden scratch on mixture-of-experts models. */
	readonly hidden?: number
	/** Holds the total Buffer 0 allocation length in bytes. */
	readonly length: number
}

/**
 * Carries where a planned forward's cosine/sine rotary table sits across weight banks or an
 * overflow buffer.
 *
 * @example
 * ```ts
 * const rotary: PassRotary = { buffer: 1, offset: 0, size: 32_768 }
 * ```
 */
export interface PassRotary {
	/** Holds the device buffer index carrying the rotary table (`buffer > banks.length` indicates spill). */
	readonly buffer: number
	/** Holds the aligned byte offset of the rotary table within `buffer`. */
	readonly offset: number
	/** Holds the aligned byte size of the rotary table. */
	readonly size: number
}

/**
 * Carries one attention block's device cache slice and relative `K`/`V` offsets.
 *
 * @example
 * ```ts
 * cache.mixer // 'attention'
 * ```
 */
export interface PassAttentionCache extends PassBinding {
	/** Identifies an attention mixer cache slice. */
	readonly mixer: 'attention'
	/** Holds the relative offset of keys in 32-bit elements from the slice start. */
	readonly keys: number
	/** Holds the relative offset of values in 32-bit elements from the slice start. */
	readonly values: number
	/** Holds one cached KV row width in bytes. */
	readonly stride: number
	/** Holds the stored attention KV cache format; absent means `'F32'`. */
	readonly format?: CacheFormat
}

/**
 * Carries one Gated DeltaNet block's device cache slice and relative state offsets.
 *
 * @example
 * ```ts
 * cache.mixer // 'delta'
 * ```
 */
export interface PassDeltaCache extends PassBinding {
	/** Identifies a gated delta mixer cache slice. */
	readonly mixer: 'delta'
	/** Holds the relative offset of the convolution window in 32-bit elements from the slice start. */
	readonly window: number
	/** Holds the relative offset of the recurrent matrix in 32-bit elements from the slice start. */
	readonly matrix: number
}

/**
 * Discriminates one decoder block's device cache slice between attention and Gated DeltaNet layers.
 *
 * @example
 * ```ts
 * const kind: PassBlockCache['mixer'] = block.mixer
 * ```
 */
export type PassBlockCache = PassAttentionCache | PassDeltaCache

/**
 * Carries all planned cache bank buffer sizes and per-block cache slices for one graphics forward.
 *
 * @example
 * ```ts
 * plan.caches.buffers.length // >= 1
 * ```
 */
export interface PassCachePlan {
	/** Holds each planned cache buffer's byte length, ordered from the first cache buffer index. */
	readonly buffers: readonly number[]
	/** Holds one cache slice per decoder block in layer order. */
	readonly blocks: readonly PassBlockCache[]
}

/**
 * Carries one graphics forward's plan: the device buffers it binds, its weight bank windows, and
 * its block passes, in dispatch order.
 *
 * @remarks
 * `buffers` holds each device buffer's byte length, each at most the limits' `buffer`, ordered as
 * `[state, ...banks, rotary?, ...caches, table?, adapter?, section?]`. `banks` holds the planned
 * kernel-memory byte windows backing device buffers `1..banks.length`; when the rotary table does
 * not fit at the aligned tail of the last bank, it spills into buffer `1 + banks.length`; `caches`
 * holds the planned attention KV and delta cache buffers right after the weight banks and any
 * spilled rotary buffer; when `cache` is `'F16'` or `'Q8_0'`, `table` holds the single-sequence
 * descriptor table buffer right after `caches`, shifting any active `adapter` and `section` buffers
 * by their count. Every binding of `passes` lies inside one of them.
 * `passes` runs the embedding rows and the blocks the input names, in order, and the readout's
 * passes follow them. `spans` holds the number of the embedding rows' passes, then the number of
 * each block's, in order, so it sums to the length of `passes`; `computePassSubmissions` groups the
 * blocks into submissions by it.
 *
 * @example
 * ```ts
 * plan.passes.every((pass) => pass.bindings.every((binding) => binding.buffer < plan.buffers.length)) // true
 * ```
 */
export interface PassPlan {
	/** Holds each device buffer's byte length. */
	readonly buffers: readonly number[]
	/** Holds the planned weight bank windows in kernel memory, matching device buffers `1..banks.length`. */
	readonly banks: readonly PassBank[]
	/** Holds where the rotary table sits when at least one attention block is present. */
	readonly rotary?: PassRotary
	/** Holds the planned cache buffer sizes and per-block cache slices. */
	readonly caches: PassCachePlan
	/** Holds the device buffer index of the single-sequence descriptor table when `cache` is `'F16'` or `'Q8_0'`. */
	readonly table?: number
	/** Holds the device buffer index of the active LoRA adapter when bound. */
	readonly adapter?: number
	/** Holds the device buffer index of the active section patch when bound. */
	readonly section?: number
	/** Holds the forward's compute passes, in dispatch order. */
	readonly passes: readonly PassDispatch[]
	/** Holds the number of the embedding rows' passes, then of each block's, in order. */
	readonly spans: readonly number[]
}

/**
 * Carries the graphics device limits the pass planner and the device chooser read.
 *
 * @remarks
 * Each member mirrors a WebGPU `GPUSupportedLimits` member: `buffer` mirrors `maxBufferSize`,
 * `binding` `maxStorageBufferBindingSize`, `bindings` `maxStorageBuffersPerShaderStage`, `alignment`
 * `minStorageBufferOffsetAlignment`, `groups` `maxComputeWorkgroupsPerDimension`, `invocations`
 * `maxComputeInvocationsPerWorkgroup`, and `storage` `maxComputeWorkgroupStorageSize`. Byte members
 * count bytes.
 *
 * @example
 * ```ts
 * const limits: DeviceLimits = {
 * 	buffer: 2_147_483_648,
 * 	binding: 2_147_483_644,
 * 	bindings: 8,
 * 	alignment: 256,
 * 	groups: 65_535,
 * 	invocations: 256,
 * 	storage: 16_384,
 * }
 * ```
 */
export interface DeviceLimits {
	/** Holds the most bytes one device buffer holds. */
	readonly buffer: number
	/** Holds the most bytes one storage binding spans. */
	readonly binding: number
	/** Holds the most storage bindings one compute stage takes. */
	readonly bindings: number
	/** Holds the byte multiple a storage binding's offset takes. */
	readonly alignment: number
	/** Holds the most workgroups one dispatch takes on each axis. */
	readonly groups: number
	/** Holds the most invocations one workgroup runs. */
	readonly invocations: number
	/** Holds the most bytes of workgroup storage one workgroup holds. */
	readonly storage: number
}

/**
 * Classifies a WebGPU adapter's hardware tier, one of the `DEVICE_TIERS` members.
 *
 * @example
 * ```ts
 * const tier: DeviceTier = 'discrete'
 * ```
 */
export type DeviceTier = (typeof DEVICE_TIERS)[number]

/**
 * Carries what a page read of its graphics adapter, or a forward of the device it runs on: who made
 * it, its hardware tier, whether it is a fallback adapter, its limits, and its features.
 *
 * @remarks
 * `vendor` and `architecture` mirror `GPUAdapterInfo`'s members of those names, `tier` classifies
 * the adapter from its metadata and fallback flag, and `fallback` mirrors `isFallbackAdapter`: a
 * fallback adapter runs WGSL on the CPU, so it proves correctness but not speed. `limits` holds the
 * adapter's limits. `features` mirrors the adapter's `features` and `language` the
 * `wgslLanguageFeatures` of `navigator.gpu`, each a list of names, while `subgroups` and `f16`
 * report whether optional `'subgroups'` and `'shader-f16'` acceleration features are advertised.
 * The reading is plain data, so the chooser reads it on every host.
 *
 * @example
 * ```ts
 * const reading: DeviceReading = { vendor: 'nvidia', architecture: 'turing', tier: 'discrete', fallback: false, subgroups: true, f16: true, limits, features: ['shader-f16', 'subgroups'], language: [] }
 * ```
 */
export interface DeviceReading {
	/** Holds the adapter's vendor. */
	readonly vendor: string
	/** Holds the adapter's architecture family. */
	readonly architecture: string
	/** Classifies the adapter's hardware tier. */
	readonly tier: DeviceTier
	/** True if the adapter is a fallback adapter; false otherwise. */
	readonly fallback: boolean
	/** True if the adapter advertises the optional `subgroups` feature; false otherwise. */
	readonly subgroups: boolean
	/** True if the adapter advertises the optional `shader-f16` feature; false otherwise. */
	readonly f16: boolean
	/** Holds the adapter's limits. */
	readonly limits: DeviceLimits
	/** Holds the names of the adapter's features. */
	readonly features: readonly string[]
	/** Holds the names of the WGSL language features the page's WebGPU supports. */
	readonly language: readonly string[]
}

/**
 * Names why the device chooser refuses a graphics run, one of the `DEVICE_REFUSALS` members.
 *
 * @remarks
 * `absent` names a page with no adapter, `fallback` a fallback adapter, `buffer` a run whose largest
 * buffer passes the adapter's `buffer` limit, and `binding` a run whose largest binding passes its
 * `binding` limit.
 *
 * @example
 * ```ts
 * const refusal: DeviceRefusal = 'fallback'
 * ```
 */
export type DeviceRefusal = (typeof DEVICE_REFUSALS)[number]

/**
 * Carries what the device chooser judges: the page's device reading and the largest buffer and
 * binding the graphics run needs.
 *
 * @remarks
 * `reading` is absent where the page has no adapter. `buffer` and `binding` count bytes: the most
 * one device buffer and one storage binding of the run must hold whole, as the run's pass plan
 * gives them.
 *
 * @example
 * ```ts
 * const input: DeviceChoiceInput = { reading, buffer: 811_843_520, binding: 270_172_160 }
 * ```
 */
export interface DeviceChoiceInput {
	/** Holds the page's device reading, or undefined where it has no adapter. */
	readonly reading?: DeviceReading
	/** Holds the most bytes one device buffer of the run holds. */
	readonly buffer: number
	/** Holds the most bytes one storage binding of the run spans. */
	readonly binding: number
}

/**
 * Carries the device chooser's verdict and adapter diagnostics: every reason it refuses the
 * graphics run in `DEVICE_REFUSALS` order, together with the adapter's vendor, architecture, tier,
 * and optional shader feature availability.
 *
 * @remarks
 * An empty `refusals` admits the run. What a refused page does next is the consumer's decision: it
 * can run the CPU half, or hand the conversation to a server through `@orkestrel/agent`'s relay.
 *
 * @example
 * ```ts
 * result.refusals.length === 0 // true, where the device admits the run
 * ```
 */
export interface DeviceChoiceResult {
	/** Holds each reason the chooser refuses the run, in `DEVICE_REFUSALS` order. */
	readonly refusals: readonly DeviceRefusal[]
	/** Holds the adapter's vendor, or an empty string when absent. */
	readonly vendor: string
	/** Holds the adapter's architecture family, or an empty string when absent. */
	readonly architecture: string
	/** Classifies the adapter's hardware tier (`'unknown'` when absent). */
	readonly tier: DeviceTier
	/** True if the adapter advertises the optional `subgroups` feature; false otherwise. */
	readonly subgroups: boolean
	/** True if the adapter advertises the optional `shader-f16` feature; false otherwise. */
	readonly f16: boolean
}

/**
 * Proposes the next tokens of a backbone's generation from its final states, so the backbone checks
 * several in one forward.
 *
 * @remarks
 * A drafter is read from a draft file, Qwen3.5's multi-token-prediction block, and binds to the
 * backbone it drafts for: its creation refuses a draft file whose vocabulary or dimension differs
 * from the backbone's with the `BINDING` code, and its `base` holds that backbone's digest. It runs
 * one attention block with a cache of its own, in a memory of its own. Its row `p` pairs the target's
 * token at position `p` with the target's final state at position `p − 1`, and row 0 with a state of
 * zeros, as llama.cpp's draft context catches up. `propose` keeps the leading rows its cache holds
 * whose token and state equal what it last fed, short of the last token, and can trust a state
 * array it was fed before to hold the bytes it held then, so a changed state comes in a new array.
 * It feeds the rest through the embedding's and the state's normalizations, the joining matrix, the
 * block, the
 * shared normalization, and the embedding's logits. It then takes its own top token `count` times,
 * the lowest id among equal logits, each step feeding the token it took with its own state at the
 * next row, and resolves those tokens, as llama.cpp's greedy draft does. Calls run one at a time, in
 * the order they arrive. `destroy` releases the executor's threads and the memory.
 *
 * @example
 * ```ts
 * const proposals = await drafter.propose(tokens, states)
 * proposals.length === drafter.count // true
 * ```
 */
export interface DrafterInterface {
	/** Holds the digest of the draft file. */
	readonly digest: Digest
	/** Holds the digest of the base file the drafter proposes for. */
	readonly base: Digest
	/** Holds the number of tokens each `propose` resolves; mirrors Ollama's `draft_num_predict`. */
	readonly count: number
	/**
	 * Feeds the target's tokens and states its cache does not hold, then proposes `count` tokens.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code when `tokens` is empty, holds an id outside the vocabulary, or
	 * leaves fewer than `count` − 1 rows of `limit` after it, when `states` holds another count than
	 * one fewer than `tokens`, or when a state is not `dimension` wide; with the `ABORT` code when the
	 * signal aborts; and with the `DESTROYED` code after `destroy`.
	 *
	 * @param tokens - The target's sequence: its prompt, the tokens it drew, and the token it drew last
	 * @param states - The target's final state at each position of `tokens` but the last
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns The proposed token ids, in order
	 *
	 * @example
	 * ```ts
	 * const proposals = await drafter.propose(tokens, states) // drafter.count token ids
	 * ```
	 */
	propose(
		tokens: readonly number[],
		states: readonly Float32Array[],
		signal?: AbortSignal,
	): Promise<readonly number[]>
	/**
	 * Feeds the target's tokens and states its cache does not hold, then proposes `count`
	 * candidate tokens together with each step's `TokenDistribution` for maximal coupling.
	 *
	 * @param tokens - The target's sequence: its prompt, the tokens it drew, and the token it drew last
	 * @param states - The target's final state at each position of `tokens` but the last
	 * @param sampler - The sampler supplying distribution normalization and random draws
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns The proposed tokens paired with their exact sampling distributions, in order
	 */
	draft?(
		tokens: readonly number[],
		states: readonly Float32Array[],
		sampler: SamplerInterface,
		signal?: AbortSignal,
	): Promise<readonly DraftProposal[]>
	/** Releases the executor's threads and the memory. */
	destroy(): Promise<void>
}

/**
 * Configures a drafter: its started executor and that executor's context, where the draft block's
 * weights sit in the context's memory, the draft file's digest, and the tokens each proposal holds.
 *
 * @remarks
 * `context` is the context `executor` started on, laid out for a decoder of one attention block.
 * `weights` locates the draft block's weights in the context's memory, which holds at least
 * `weights.length` bytes. `executor` is the started executor, which the drafter then owns and
 * destroys. `digest` is the digest of the draft file, `base` that of the base file it proposes for,
 * and `count` the positive integer number of tokens each `propose` resolves. A drafter's factory
 * derives each of them from the draft file and the backbone it binds to.
 *
 * @example
 * ```ts
 * const options: DrafterOptions = { context, weights, executor, digest, base, count: 2 }
 * ```
 */
export interface DrafterOptions {
	/** Holds the context the executor started on. */
	readonly context: ExecutorContext
	/** Holds where the draft block's weights sit in the context's memory. */
	readonly weights: DrafterLayout
	/** Holds the started executor, which the drafter owns. */
	readonly executor: ExecutorInterface
	/** Holds the digest of the draft file. */
	readonly digest: Digest
	/** Holds the digest of the base file the drafter proposes for. */
	readonly base: Digest
	/** Holds the number of tokens each `propose` resolves. */
	readonly count: number
	/** Holds the backbone's resident embedding handle when the drafter omits its own `token_embd.weight`. */
	readonly embedding?: SharedEmbedding
}

/**
 * Carries what a drafter's factory binds a draft file with: the backbone it drafts for, the executor,
 * the tokens each proposal holds, and the load's signal.
 *
 * @remarks
 * `backbone` is the backbone the drafter proposes for: the draft file must match its vocabulary and
 * its dimension, and the drafter takes its `strict` mode and its `limit`. `executor` is an executor
 * that has not started, and a different one from the backbone's; the drafter owns it once the load
 * starts it. `count` is the positive integer number of tokens each `propose` resolves; it mirrors
 * Ollama's `draft_num_predict`. Default: 2, the `qwen3.5:0.8b` tag's. `signal` cancels the load.
 *
 * @example
 * ```ts
 * const input: DrafterInput = { backbone, executor: createSerialExecutor(), count: 2 }
 * ```
 */
export interface DrafterInput {
	/** Holds the backbone the drafter proposes for. */
	readonly backbone: BackboneInterface
	/** Holds the executor that runs the draft block's kernels, not yet started. */
	readonly executor: ExecutorInterface
	/** Holds the number of tokens each `propose` resolves; mirrors Ollama's `draft_num_predict`. */
	readonly count?: number
	/** Cancels the load. */
	readonly signal?: AbortSignal
}

/**
 * Carries how many of a generation's proposals a drafter made and how many the backbone kept.
 *
 * @remarks
 * `generated` counts every token the drafter proposed, and `accepted` the proposals the generation
 * kept, mirroring the `draft acceptance` line llama.cpp's server writes for each request,
 * `(accepted accepted / generated generated)`.
 *
 * @example
 * ```ts
 * const result: DrafterResult = { accepted: 41, generated: 64 }
 * ```
 */
export interface DrafterResult {
	/** Holds the number of proposals the generation kept. */
	readonly accepted: number
	/** Holds the number of tokens the drafter proposed. */
	readonly generated: number
}

/**
 * Configures an infer judge: its identity, the backbone it embeds or scores states with, the heads
 * that answer its questions, and optional constrained-choice log-likelihood `readout` fallback.
 *
 * @remarks
 * The judge binds each question to the head whose record's `signature` is the digest of the
 * question's content, never to the id the request keys it by. `id` defaults to a random UUID, and
 * `name` defaults to `'infer'`.
 *
 * @example
 * ```ts
 * const options: InferJudgeOptions = { backbone, heads: [category, correction] }
 * ```
 */
export interface InferJudgeOptions {
	/** Holds the judge's trace id. */
	readonly id?: string
	/** Holds the judge's display name. */
	readonly name?: string
	/** Holds the backbone that embeds each state. */
	readonly backbone: BackboneInterface
	/** Holds the heads that answer the judge's questions. Default: none. */
	readonly heads?: readonly HeadInterface[]
	/** Enables constrained candidate option scoring through `backbone.score` for questions with no bound head. Default: `false`. */
	readonly readout?: boolean
}

/**
 * Configures construction of an `InferEmbedder` over a `BackboneInterface` or `BackbonePool`.
 */
export interface InferEmbedderOptions {
	/** Loaded backbone or `BackbonePool` (leased FIFO per `embed` call). */
	readonly backbone: BackboneInterface
	/** Decoder block depth (`1..backbone.architecture.layers`). Defaults to `backbone.architecture.layers`. */
	readonly depth?: number
	/** Optional logical model id stamped onto `EmbedderModel.id` (defaults to `backbone.digest`). */
	readonly id?: string
}

/**
 * Configures a sampler: temperature, top-k/top-p/min-p cuts, presence/frequency/repetition
 * penalties and window, token-id logit bias, and seed.
 *
 * @remarks
 * `temperature` is a finite number of at least 0, and 0 picks the token with the highest logit, the
 * lowest id among equal logits. Default: 0. `topK` keeps the given positive integer count of tokens
 * with the highest logits; it mirrors Ollama's and llama.cpp's `top_k` option. Default: every token.
 * `topP` keeps the shortest run of the highest-logit tokens whose probability reaches it, never fewer
 * than one, from a number above 0 and at most 1; it mirrors their `top_p` option. Default: 1, every
 * token. `presence` is a finite number subtracted from the logit of each token among the last 64 ids
 * the sampled sequence holds, Ollama's default `repeat_last_n` window, before every other step and at
 * every temperature, as llama.cpp's penalty sampler opens its chain; it mirrors their
 * `presence_penalty` option. Default: 0, no penalty. `seed` is an integer from 0 to 2³² − 1. Default:
 * one drawn from `crypto.getRandomValues`,
 * which the sampler reports as its `seed`. A value outside these ranges refuses with the `ARGUMENT`
 * code.
 *
 * @example
 * ```ts
 * const options: SamplerOptions = { temperature: 0.8, topK: 40, topP: 0.9, presence: 1.5, seed: 7 }
 * ```
 */
export interface SamplerOptions {
	/** Holds the temperature each logit is divided by before the draw, or 0 for the highest logit. */
	readonly temperature?: number
	/** Holds the count of highest-logit tokens kept; mirrors the `top_k` option. */
	readonly topK?: number
	/** Holds the probability the kept highest-logit tokens reach; mirrors the `top_p` option. */
	readonly topP?: number
	/** Holds the minimum relative probability floor (`0` to `1`); mirrors the `min_p` option. */
	readonly minP?: number
	/** Holds the penalty subtracted from each recent token's logit; mirrors `presence_penalty`. */
	readonly presence?: number
	/** Holds the per-occurrence penalty subtracted from each recent token's logit; mirrors `frequency_penalty`. */
	readonly frequency?: number
	/** Holds the positive multiplicative penalty applied to recent tokens' logits; mirrors `repeat_penalty`. */
	readonly repeat?: number
	/** Holds the number of trailing token ids examined by recent-token penalties; `0` disables them. Default: `PRESENCE_WINDOW`. */
	readonly window?: number
	/** Holds additive logit offsets keyed by token id (finite numbers or `-Infinity`), applied before masking. */
	readonly bias?: Readonly<Record<number, number>>
	/** Holds the seed of the draws, an integer from 0 to 2³² − 1. */
	readonly seed?: number
}

/**
 * Holds a normalized candidate sampling distribution over sorted token ids and matching
 * double-precision probabilities summing to `1`.
 *
 * @example
 * ```ts
 * const distribution: TokenDistribution = { ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.75, 0.25) }
 * ```
 */
export interface TokenDistribution {
	/** Holds candidate token ids in sampling order. */
	readonly ids: Uint32Array
	/** Holds the probability of each id in `ids`, summing to `1` when non-empty. */
	readonly probabilities: Float64Array
}

/**
 * Carries one speculative draft proposal paired with the exact normalized candidate distribution it
 * was drawn from, enabling exact Doeblin–Thorisson maximal coupling at positive temperatures.
 *
 * @example
 * ```ts
 * const proposal: DraftProposal = { token: 0, distribution: { ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.75, 0.25) } }
 * ```
 */
export interface DraftProposal {
	/** Holds the proposed token id drawn from `distribution`. */
	readonly token: number
	/** Holds the normalized proposal distribution from which `token` was drawn. */
	readonly distribution: TokenDistribution
}

/**
 * Draws the next token id from a backbone's next-token logits, repeatably under its seed.
 *
 * @remarks
 * The sampler takes the presence penalty off the logits of the recent tokens, cuts to the top-k
 * tokens, then to the top-p tokens by a softmax over the unscaled logits, then divides by the
 * temperature and draws, as llama.cpp's chain orders those steps. Every
 * step orders tokens by logit, highest first, then by id, lowest first. One seed gives one sequence
 * of draws on every host. `sample` never changes the logits it reads.
 *
 * @example
 * ```ts
 * const sampler = createSampler({ temperature: 0.8, seed: 7 })
 * const token = sampler.sample(await backbone.predict(tokens))
 * ```
 */
export interface SamplerInterface {
	/** Holds the seed of the draws. */
	readonly seed: number
	/** Holds the configured sampling temperature, `0` for greedy sampling. */
	readonly temperature?: number | undefined
	/** Holds the bounded top-k candidate count when device-side selection can run, or `undefined` when full logits are required. */
	readonly limit?: number | undefined
	/** Holds the configured sampler options for coordination and speculator parity, where exposed. */
	readonly options?: SamplerOptions | undefined
	/**
	 * Draws one token id from next-token logits.
	 *
	 * @param logits - The score of each token in the vocabulary, by id
	 * @param tokens - The token ids the logits follow, prompt and draws, whose last 64 the presence
	 * penalty reads. Default: none, so no token is penalized
	 * @returns The drawn token id
	 *
	 * @example
	 * ```ts
	 * const token = sampler.sample(logits) // one id below logits.length
	 * ```
	 */
	sample(logits: Float32Array, tokens?: readonly number[]): number
	/**
	 * Draws one token id from pre-selected top-k candidates ordered by descending logit and ascending
	 * token id on ties.
	 *
	 * @param candidates - The top-k token ids and logits returned by device-side selection
	 * @returns The drawn token id
	 */
	select?(candidates: SelectResult): number
	/**
	 * Computes the candidate token distribution induced by this sampler's penalties, bias, mask,
	 * top-k, top-p, min-p, and temperature without advancing the RNG stream.
	 *
	 * @param logits - The score of each token in the vocabulary, by id
	 * @param tokens - Preceding token ids read by recent-token penalties
	 * @returns The normalized candidate token distribution
	 */
	distribute?(logits: Float32Array, tokens?: readonly number[]): TokenDistribution
	/**
	 * Draws one token id from a precomputed `TokenDistribution` using this sampler's RNG stream.
	 *
	 * @param distribution - Normalized candidate token distribution
	 * @returns The drawn token id
	 */
	draw?(distribution: TokenDistribution): number
	/**
	 * Executes one exact Doeblin–Thorisson maximal-coupling step between a target distribution `p`
	 * and a draft proposal `(x, q)` using this sampler's RNG stream.
	 *
	 * @param target - The target model's normalized `TokenDistribution` `p`
	 * @param proposal - The drafter's `DraftProposal` `{ token, distribution: q }`
	 * @returns The sampled token matching `p` marginally, and whether the draft token was accepted
	 */
	couple?(
		target: TokenDistribution,
		proposal: DraftProposal,
	): readonly [token: number, accepted: boolean]
}

/**
 * Names why a backbone's generation ended.
 *
 * @remarks
 * `end` reports that the backbone drew a token of the tokenizer's end-of-generation set. `limit`
 * reports that the generation reached its caller's token cap. `context` reports that the sequence
 * reached the backbone's `limit` with the context shift off, or with a shift that can drop no row.
 *
 * @example
 * ```ts
 * const reason: GenerationReason = 'end'
 * ```
 */
export type GenerationReason = 'end' | 'limit' | 'context'

/**
 * Configures one generation: the sampler that draws each token, the per-step token mask, the cap
 * on new tokens, and the drafter that proposes tokens ahead.
 *
 * @remarks
 * `sampler` draws each token. Default: the token with the highest logit, the lowest id among equal
 * logits, with no randomness. `limit` is the most tokens the generation draws, a positive integer.
 * Default: no cap, so the generation runs until an end-of-generation token or the backbone's `limit`.
 * `drafter` proposes the tokens after each drawn one, which the backbone checks in one forward; it
 * changes no token the generation yields when running uncoupled (`sampler` absent,
 * `sampler.temperature` undefined or `0`, coupling sampler methods absent, or `drafter.draft`
 * absent), and preserves exact target marginal distributions through Doeblin–Thorisson maximal
 * coupling when `drafter.draft` couples with a coupling sampler at positive `temperature`. A
 * drafter whose `base` is not the backbone's `digest`
 * refuses with the `BINDING` code on the first `next()`. Default: none, so each step forwards one
 * token. `slot` keys the conversation the generation continues: on a backbone that keeps several
 * cache slots, each step runs on that key's slot, so the conversation's next turn forwards only what
 * its slot does not hold. A `slot` that is not a string refuses with the `ARGUMENT` code on the
 * first `next()`. Default: none, so the generation runs on the slot the forward holds.
 *
 * `shift` turns the context shift on, as `ShiftOptions` states: once the prompt and the drawn tokens
 * fill the backbone's `limit`, the generation drops a run of rows after a kept prefix and continues,
 * rather than ending with `context`. Default: none, so the shift is off, as llama.cpp's server
 * leaves it.
 *
 * `prefix` names the prompt's leading rows the generation keeps as reusable prefix state
 * snapshots: one count of rows or a list of counts, each a non-negative integer, such as the rows
 * of a conversation's system message and the rows of the conversation before the reply opens. On a
 * backbone whose `prefixes` is more than 0, a generation without a drafter takes the counts in
 * ascending order, whatever order the option lists them in: it runs the rows up to the first,
 * copies the cache after them, continues from there to the next, and runs the rest after the last.
 * A count whose rows hold an image embedding keeps no snapshot, a count at or past the prompt's
 * last row keeps the rows before that last one, counts that name the same rows keep one snapshot,
 * and of more counts than the backbone's `prefixes` the generation keeps the longest. A count no
 * snapshot holds keeps none while a longer held snapshot starts the prompt, because the generation
 * loads that one, and none while the slot's rows start the prompt and run past the count, because
 * the generation continues those rows; the count is kept the next time a generation runs through
 * its rows. A count that ends exactly where the slot's rows that start the prompt end is copied
 * with no forward, on a base with delta blocks only where the slot holds no row past it. A later
 * forward whose sequence starts with a snapshot's token ids loads the copy instead of running
 * them again. A batch scheduler keeps each boundary rounded down to its `block`, and its own
 * `prefixes` option bounds the snapshots it holds, the one used least recently dropping first: a
 * head that conversations share is the first dropped when one conversation's loop holds more
 * boundaries than that option, as `BatchScheduler` states. A `prefix` that is neither a
 * non-negative integer nor a list of them refuses with the `ARGUMENT` code on the first `next()`.
 * Default: none; `0` and an empty list keep no snapshot.
 *
 * @example
 * ```ts
 * const options: GenerationOptions = { sampler: createSampler({ seed: 7 }), limit: 256 }
 * ```
 */
export interface GenerationOptions {
	/** Holds the sampler that draws each token. */
	readonly sampler?: SamplerInterface
	/** Holds an optional pull-based token mask constraining each draw. */
	readonly mask?: MaskInterface
	/** Holds the most tokens the generation draws. */
	readonly limit?: number
	/** Holds the drafter that proposes tokens ahead. */
	readonly drafter?: DrafterInterface
	/** Holds the key of the conversation whose cache slot the generation runs on. */
	readonly slot?: string
	/** Holds the context shift's kept prefix and dropped run, which turn the shift on. */
	readonly shift?: ShiftOptions
	/**
	 * Holds the counts of leading prompt rows the generation keeps as reusable prefix state
	 * snapshots, one count or a list.
	 */
	readonly prefix?: number | readonly number[]
}

/**
 * Configures a generation's context shift: the rows it keeps at the front and the rows it drops after
 * them, each time the sequence fills the backbone's `limit`.
 *
 * @remarks
 * The shift mirrors llama.cpp's server (`tools/server/server-context.cpp`, `pre_decode`), whose
 * `n_keep` and `n_discard` request fields these mirror. It runs when the prompt and the drawn tokens
 * fill `limit` and a drawn token waits to be forwarded, so the cache holds `limit` − 1 rows. `keep`
 * is the number of leading rows kept, a non-negative integer, capped at `limit` − 4, as llama.cpp
 * caps `n_keep`; llama.cpp adds 1 to a request's `n_keep` for a file that adds a begin token, and
 * `keep` takes the count after that addition. Default: 0. `discard` is the number of rows dropped
 * after them, a positive integer, clamped to 1 fewer than the rows after the kept ones. Default: half
 * the rows after the kept ones, rounded down. The rows after the dropped run move down to follow the
 * kept ones, and the generation continues. On a base of attention blocks alone, the forward's
 * `shift` moves those rows and turns their keys back by `discard` positions, as llama.cpp's key
 * shift turns them; on a base with delta blocks, whose state cannot drop a row, and over a forward
 * that leaves `shift` out, the cut sequence runs again from the rows the cache still holds of it.
 *
 * @example
 * ```ts
 * const options: GenerationOptions = { limit: 512, shift: { keep: 4 } }
 * ```
 */
export interface ShiftOptions {
	/** Holds the number of leading rows the shift keeps, llama.cpp's `n_keep`. */
	readonly keep?: number
	/** Holds the number of rows the shift drops after the kept ones, llama.cpp's `n_discard`. */
	readonly discard?: number
}

/**
 * Carries how a backbone's generation ended, and what its drafter proposed.
 *
 * @remarks
 * `drafter` is present only when the generation ran with one.
 *
 * @example
 * ```ts
 * const result: GenerationResult = { reason: 'limit' }
 * ```
 */
export interface GenerationResult {
	/** Holds why the generation ended. */
	readonly reason: GenerationReason
	/** Holds the drafter's proposed and kept counts, where the generation ran with one. */
	readonly drafter?: DrafterResult
}

/**
 * Names why a completion's text ended: a generation reason, or a stop string.
 *
 * @remarks
 * A completion is the text a generation's tokens decode to, cut at the first stop string. `stop`
 * reports that the text reached a stop string, which the text then excludes. Every other member
 * passes the generation's own reason through.
 *
 * @example
 * ```ts
 * const reason: CompletionReason = 'stop'
 * ```
 */
export type CompletionReason = GenerationReason | 'stop'

/**
 * Carries the text a completion has settled so far, and why it ended once it has.
 *
 * @remarks
 * `text` holds the decoded tokens up to the first byte of an unfinished UTF-8 sequence and up to the
 * first character of a tail that begins a stop string, so no later token takes back text it holds.
 * Once a stop string matches, `text` ends before it. Each later result's `text` begins with each
 * earlier one's, so the difference is the next delta. `reason` is absent while the completion
 * continues.
 *
 * @example
 * ```ts
 * const result: CompletionResult = { text: 'The refund is on its way.', reason: 'stop' }
 * ```
 */
export interface CompletionResult {
	/** Holds the text no later token can take back. */
	readonly text: string
	/** Holds why the completion ended, or undefined while it continues. */
	readonly reason?: CompletionReason
}

/**
 * Configures one render of a chat template.
 *
 * @remarks
 * `addGenerationPrompt` mirrors Hugging Face's `add_generation_prompt` argument and the template
 * variable of that name. If `true`, the render ends with the text that opens an assistant turn; if
 * `false`, it ends after the last message. Default: `false`, as Hugging Face's. `tools` mirrors
 * Hugging Face's `tools` argument, `documents` mirrors `documents`, `enableThinking` mirrors
 * `enable_thinking`, and `addVisionId` mirrors `add_vision_id`. When `tools` or `documents` is
 * omitted, the render passes `null` (`none`), as `transformers` does.
 *
 * @example
 * ```ts
 * const options: ChatTemplateRenderOptions = { addGenerationPrompt: true, enableThinking: false }
 * ```
 */
export interface ChatTemplateRenderOptions {
	/** If `true`, the render ends by opening an assistant turn; if `false`, after the last message. */
	readonly addGenerationPrompt?: boolean
	/** Holds the tool definitions the template advertises; mirrors Hugging Face's `tools`. */
	readonly tools?: ProviderRequest['tools']
	/** Holds retrieval documents exposed to the template; mirrors Hugging Face's `documents`. */
	readonly documents?: ReadonlyArray<Readonly<Record<string, unknown>>>
	/** Controls reasoning output in templates that read Hugging Face's `enable_thinking`. */
	readonly enableThinking?: boolean
	/** Enables vision index labels in templates that read Hugging Face's `add_vision_id`. */
	readonly addVisionId?: boolean
	/** If `true`, skips special-token refusal on untrusted inputs; if `false`, refuses configured special tokens in untrusted inputs. Default: `false`. */
	readonly trust?: boolean
}

/**
 * Renders a conversation into prompt text with the chat template a base file carries.
 *
 * @remarks
 * The template is a Jinja source compiled once through `@orkestrel/template`. It renders with
 * Hugging Face's `trim_blocks` and `lstrip_blocks` settings and its loop controls. Its variables are
 * `messages`, `add_generation_prompt`, `bos_token`, and `eos_token`, plus optional `tools`,
 * `documents`, `enable_thinking`, and `add_vision_id` (`tools` and `documents` default to `none`).
 * A render the template refuses, through `raise_exception` or an invalid runtime operation, throws
 * with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const prompt = template.render(messages, { addGenerationPrompt: true })
 * const tokens = backbone.tokenizer.encode(prompt)
 * ```
 */
export interface ChatTemplateInterface {
	/** Holds the Jinja source the template compiled from. */
	readonly source: string
	/**
	 * Renders a conversation into prompt text.
	 *
	 * @param messages - The conversation, in order
	 * @param options - Whether the text opens an assistant turn
	 * @returns The prompt text
	 *
	 * @example
	 * ```ts
	 * template.render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true })
	 * ```
	 */
	render(messages: readonly Message[], options?: ChatTemplateRenderOptions): string
}

/**
 * Configures one render of a chat format, and the parse of the reply after it: the reasoning
 * switch, the tools the request advertises, and whether the render ends closed.
 *
 * @remarks
 * `think` mirrors Ollama's `think` request field. If `true`, the prompt opens the reply's reasoning
 * and the parser reads it apart from the content; if `false`, the prompt closes an empty reasoning
 * block and the parser reads content alone. Default: the format's own, `true` for Ollama's `qwen3.5`
 * renderer. `tools` holds the tool definitions the system turn advertises, which the parser also
 * types each call's arguments by. Default: none.
 *
 * `closed` ends the render after the conversation's last message. If `true`, the text ends with
 * that message's end marker: it opens no reply, and a last assistant message is closed as every
 * earlier turn is, not left open to continue. If `false`, the text opens the assistant's reply, or
 * leaves a last assistant message open. Default: `false`. A chat template states the same switch
 * the other way round, as `ChatTemplateRenderOptions.addGenerationPrompt`. `InferProvider` reads a
 * closed render's token ids as the boundary of a prefix snapshot, and only where the prompt starts
 * with exactly those ids, so a format that leaves `closed` unread keeps no snapshot there. A parse
 * does not read it.
 *
 * @example
 * ```ts
 * const options: ChatFormatOptions = { think: false, tools: [{ name: 'refund', parameters }] }
 * ```
 */
export interface ChatFormatOptions {
	/** If `true`, the reply opens with reasoning; if `false`, it opens with content. */
	readonly think?: boolean
	/** Holds the tool definitions the request advertises. */
	readonly tools?: ProviderRequest['tools']
	/** If `true`, the render ends after the last message and opens no reply; if `false`, it opens the reply. */
	readonly closed?: boolean
}

/**
 * Carries one structural or literal text part used to assemble a framed prompt and its literal
 * ranges.
 *
 * @example
 * ```ts
 * const part: PromptPart = { text: 'Hello', literal: true }
 * ```
 */
export interface PromptPart {
	/** Holds the text contributed by this part. */
	readonly text: string
	/** If `true`, special tokens and image tags inside `text` stay ordinary text; if `false`, `text` is structural framing. */
	readonly literal: boolean
}

/**
 * Carries one decoded token piece alongside whether it arrived from a special token id.
 *
 * @example
 * ```ts
 * const piece: TokenPiece = { text: '</think>', special: true }
 * ```
 */
export interface TokenPiece {
	/** Holds the decoded text of this piece. */
	readonly text: string
	/** If `true`, this piece came from a `control` or `defined` special token id; if `false`, from ordinary BPE tokens. */
	readonly special: boolean
}

/**
 * Carries a framed chat prompt's text and the half-open UTF-16 ranges that hold untrusted literal
 * content.
 *
 * @example
 * ```ts
 * const framed: ChatFormatResult = { text: '<|im_start|>user\nHi<|im_end|>\n', literal: [{ start: 17, end: 19 }] }
 * ```
 */
export interface ChatFormatResult {
	/** Holds the rendered prompt text. */
	readonly text: string
	/** Holds the half-open UTF-16 ranges of untrusted content inside `text`. */
	readonly literal: readonly TextRange[]
}

/**
 * Configures one `ChatParserInterface.read` call with whether the piece came from a special token
 * id.
 *
 * @example
 * ```ts
 * const options: ChatParserReadOptions = { special: false }
 * ```
 */
export interface ChatParserReadOptions {
	/** If `true`, structural tags in the piece trigger transitions; if `false`, the piece stays in-channel; omitted keeps text matching. */
	readonly special?: boolean
}

/**
 * Configures a `ThinkParser` for token-id-driven `<think>…</think>` channel separation.
 *
 * @example
 * ```ts
 * const options: ThinkParserOptions = { open: true }
 * ```
 */
export interface ThinkParserOptions {
	/** If `true`, the parser starts inside a reasoning span; if `false`, outside one. Default: `false`. */
	readonly open?: boolean
}

/**
 * Carries what a chat parser has read of one reply: its reasoning, its content, and its tool calls.
 *
 * @remarks
 * `thinking` joins every `thinking` delta the parser returned, and `content` every `content` delta,
 * each in order. `calls` holds each tool call the reply closed, in reply order, with its arguments
 * typed by the tool's declared schema.
 *
 * @example
 * ```ts
 * const result: ChatParserResult = { thinking: 'The order is late.', content: '', calls: [call] }
 * ```
 */
export interface ChatParserResult {
	/** Holds the reasoning read so far. */
	readonly thinking: string
	/** Holds the content read so far. */
	readonly content: string
	/** Holds each tool call read so far, in reply order. */
	readonly calls: NonNullable<ProviderResult['tools']>
}

/**
 * Splits one reply's generated text into reasoning, content, and tool calls as the text streams.
 *
 * @remarks
 * `read` takes each piece of decoded text in order and returns the deltas it settles; text that may
 * still open or close a tag is held back until a later piece settles it. `stop` ends the reply and
 * returns the deltas the held text settles, as the format's own parser settles them. `result` holds
 * everything read so far. A call the parser cannot read throws with the `FORMAT` code, and a `read`
 * or `stop` after `stop` throws with the `ARGUMENT` code. One parser reads one reply.
 *
 * @example
 * ```ts
 * const parser = format.parse(messages, { think: true })
 * const deltas = [...parser.read('The order is late.\n</think>\n\nIt ships today.'), ...parser.stop()]
 * parser.result.content // 'It ships today.'
 * ```
 */
export interface ChatParserInterface {
	/** Holds what the parser has read of the reply so far. */
	readonly result: ChatParserResult
	/**
	 * Reads one piece of the reply's text and returns the deltas it settles.
	 *
	 * @param text - The next piece of decoded text
	 * @param options - Optional provenance flag stating whether the piece arrived as a special token id
	 * @returns The `thinking` and `content` deltas the piece settles, in order
	 *
	 * @example
	 * ```ts
	 * parser.read('The order is late.\n</th') // [{ channel: 'thinking', text: 'The order is late.' }]
	 * ```
	 */
	read(text: string, options?: ChatParserReadOptions): readonly ProviderDelta[]
	/**
	 * Ends the reply and returns the deltas the held text settles.
	 *
	 * @returns The `thinking` and `content` deltas the held text settles, in order
	 *
	 * @example
	 * ```ts
	 * const deltas = parser.stop() // what the held text settles
	 * parser.result.content // every content delta of the reply, joined
	 * ```
	 */
	stop(): readonly ProviderDelta[]
}

/**
 * Renders a conversation into prompt text and opens the parser of the reply, as one model's chat
 * format writes and reads them.
 *
 * @remarks
 * The seam beside the Jinja `ChatTemplateInterface`: a format writes what a template cannot, such as
 * the built-in renderer Ollama writes a model's prompt with in place of the model's own template.
 * `render` writes every message with its reasoning, its tool calls, and its tool results, each image
 * as the tag that marks its place, the tools `options` advertises, and the text that opens the
 * assistant's reply unless `options.closed` is `true`; it refuses a conversation the format cannot
 * write with the `ARGUMENT` code.
 * `parse` returns a fresh parser for the reply that follows the text `render` writes for the same
 * messages and options.
 *
 * @example
 * ```ts
 * const prompt = format.render(messages, { think: false })
 * const parser = format.parse(messages, { think: false })
 * ```
 */
export interface ChatFormatInterface {
	/**
	 * Renders a conversation into prompt text, which opens the assistant's reply unless the options
	 * close it.
	 *
	 * @param messages - The conversation, in order
	 * @param options - The reasoning switch, the advertised tools, and whether the render ends closed
	 * @returns The prompt text
	 *
	 * @example
	 * ```ts
	 * format.render([{ id: 'm1', role: 'user', content: 'Hi' }], { think: false })
	 * ```
	 */
	render(messages: readonly Message[], options?: ChatFormatOptions): string
	/**
	 * Frames a conversation into prompt text and the UTF-16 ranges of its untrusted literal content.
	 *
	 * @param messages - The conversation, in order
	 * @param options - The reasoning switch, the advertised tools, and whether the render ends closed
	 * @returns The prompt text and its literal ranges
	 *
	 * @example
	 * ```ts
	 * format.frame?.([{ id: 'm1', role: 'user', content: 'Hi' }], { think: false })
	 * ```
	 */
	frame?(messages: readonly Message[], options?: ChatFormatOptions): ChatFormatResult
	/**
	 * Returns a fresh parser for the reply that follows a render.
	 *
	 * @param messages - The conversation the render wrote
	 * @param options - The reasoning switch and the advertised tools the render read
	 * @returns The parser of one reply
	 *
	 * @example
	 * ```ts
	 * const parser = format.parse([{ id: 'm1', role: 'user', content: 'Hi' }], { think: false })
	 * ```
	 */
	parse(messages: readonly Message[], options?: ChatFormatOptions): ChatParserInterface
}

/**
 * Describes a JSON value as Go's `encoding/json` package writes it, each object's members in the
 * order they are written.
 *
 * @remarks
 * A `GoObject` keeps its members as an ordered list, because a JavaScript object moves keys that
 * read as array indices to its front, and Go writes a struct in field order and a map in sorted key
 * order. A number is a 64-bit float, as Go decodes a JSON number into an `any`.
 *
 * @example
 * ```ts
 * const value: GoValue = { members: [['type', 'function']] }
 * ```
 */
export type GoValue = null | boolean | number | string | readonly GoValue[] | GoObject

/**
 * Carries a JSON object as Go writes it: its members, in order.
 *
 * @example
 * ```ts
 * const object: GoObject = { members: [['name', 'refund'], ['parameters', null]] }
 * ```
 */
export interface GoObject {
	/** Holds each member's key and value, in the order Go writes them. */
	readonly members: ReadonlyArray<readonly [key: string, value: GoValue]>
}

/**
 * Carries the scan of one tool call's XML, token by token, as Go's XML decoder unmarshals it.
 *
 * @remarks
 * `stack` holds the names of the open elements, the root first. `name` holds the root's `name`
 * attribute once the root opens. `parameters` holds each closed parameter, and `open` the parameter
 * open directly inside the root, with its character data so far. `closed` reports that the root has
 * closed, after which the scan reads nothing more.
 *
 * @example
 * ```ts
 * const scan: ToolScan = { stack: [], parameters: [], closed: false }
 * ```
 */
export interface ToolScan {
	/** Holds the names of the open elements, the root first. */
	readonly stack: readonly string[]
	/** Holds the root's `name` attribute once the root opens. */
	readonly name?: string
	/** Holds each closed parameter's name and character data, in reply order. */
	readonly parameters: ReadonlyArray<readonly [name: string, text: string]>
	/** Holds the open parameter's name and its character data so far. */
	readonly open?: readonly [name: string, text: string]
	/** Reports that the root element has closed. */
	readonly closed: boolean
}

/**
 * Names the state of Ollama's `qwen3.5` reply parser.
 *
 * @remarks
 * `thinking` collects reasoning until `</think>`. `eating` drops the whitespace after a
 * `</think>` that closed its piece, until content starts. `content` passes text to the tool-call
 * reader.
 *
 * @example
 * ```ts
 * const state: Qwen35ParserState = 'thinking'
 * ```
 */
export type Qwen35ParserState = 'thinking' | 'eating' | 'content'

/**
 * Configures a `Qwen35Parser`: the tools its calls are typed by, and whether the reply opens with
 * reasoning.
 *
 * @remarks
 * `think` holds whether the reply opens in reasoning, as Ollama's parser starts: when thinking is on
 * and the conversation ends with no assistant prefill. Default: `true`. `tools` holds the tool
 * definitions each call's arguments are typed by. Default: none, so every argument is a string.
 *
 * @example
 * ```ts
 * const options: Qwen35ParserOptions = { think: false, tools: [{ name: 'refund', parameters }] }
 * ```
 */
export interface Qwen35ParserOptions {
	/** If `true`, the reply opens with reasoning; if `false`, it opens with content. */
	readonly think?: boolean
	/** Holds the tool definitions the calls are typed by. */
	readonly tools?: ProviderRequest['tools']
}

/**
 * Configures a chat template: its Jinja source and the texts its `bos_token` and `eos_token`
 * variables hold.
 *
 * @remarks
 * `source` is the Jinja source the template compiles once, the `chat_template` a base file carries.
 * `bosToken` and `eosToken` mirror the `bos_token` and `eos_token` entries of Hugging Face's
 * `special_tokens_map`, which `apply_chat_template` passes to every render: the text of the base
 * file's beginning-of-sequence and end-of-sequence tokens. Default: undefined, so the template reads
 * either variable as Jinja's undefined value, which prints as empty and is false.
 *
 * @example
 * ```ts
 * const options: ChatTemplateOptions = { source, bosToken: '<|im_start|>', eosToken: '<|im_end|>' }
 * ```
 */
export interface ChatTemplateOptions {
	/** Holds the Jinja source the template compiles. */
	readonly source: string
	/** Holds the text of the beginning-of-sequence token; mirrors Hugging Face's `bos_token`. */
	readonly bosToken?: string
	/** Holds the text of the end-of-sequence token; mirrors Hugging Face's `eos_token`. */
	readonly eosToken?: string
	/** Holds special-token strings refused inside untrusted inputs when rendering with `trust: false`. */
	readonly specials?: readonly string[]
}

/**
 * Configures reasoning when passed as `InferProviderOptions.think`: reasoning defaults to on, and
 * `limit` or `reserve` bounds it.
 *
 * @remarks
 * A bounded call closes the reasoning at its limit and writes the answer in the same generation.
 * With `reserve`, the limit is the smaller of `limit` and the share of the room that remains after
 * the reserve and the forced text, as `computeThinkLimit` computes it; the room is the smaller of
 * the provider's `limit` and the backbone's rows after the prompt, without the latter when the
 * provider shifts its context. At a limit of 0 the closing tag is forced without the `cue`. `cue` has
 * no default: a closing tag without one can leave a model drafting in the answer. Without a schema, a
 * call is bounded only when its rendered prompt leaves a think block open, or it generates unbounded.
 * It also generates unbounded when the tokenizer holds no special `</think>` id.
 * Beside a schema, a call that reasons is refused with the `ARGUMENT` code without that id.
 * A bounded call generates under a mask, so it refuses a `drafter` with the `UNSUPPORTED` code.
 *
 * @example
 * ```ts
 * const options: ThinkOptions = { reserve: 512, cue: 'I will answer from what I have.' }
 * ```
 */
export interface ThinkOptions {
	/** Holds the most reasoning tokens generated before the closing think tag is forced. */
	readonly limit?: number
	/** Holds the tokens of the room kept for the answer, at most half of the room. */
	readonly reserve?: number
	/** Holds the text forced before the closing think tag at the limit; refused without `limit` or `reserve`. */
	readonly cue?: string
}

/**
 * Counts the reasoning of one gated generation: the tokens the model drew before the closing think
 * tag, and what the limit forced.
 *
 * @example
 * ```ts
 * const usage: ThinkUsage = { tokens: 494, cut: true, forced: 18 }
 * ```
 */
export interface ThinkUsage {
	/** Holds the count of reasoning tokens, without the closing think tag and the forced conclusion. */
	readonly tokens: number
	/** True if the reasoning reached its limit and the whole conclusion was yielded; false otherwise. */
	readonly cut: boolean
	/** Holds the count of conclusion ids the generation yielded. */
	readonly forced: number
}

/**
 * Configures an infer provider: identity, model override, backbone or scheduler, template or format, encoder, image decoder, sampler, cap, stop strings, think default, replay policy, context shift, drafter, truncation, timeout, trust, adapters, and mask options (`compact`).
 *
 * @remarks
 * `id` defaults to a random UUID, and `name` defaults to `'infer'`. `template` is a chat template's
 * Jinja source, in the subset the `ChatTemplate` class admits, which the provider renders in place
 * of the base file's `chat_template`; the file's template is then never compiled, so a base whose own
 * template the subset refuses, or that carries none, takes one here. The tokenizer's `begin` and
 * `end` texts stay its `bos_token` and `eos_token` variables. Default: the template the base file
 * carries. `format` renders each conversation and parses each reply in place of a template: the
 * provider then admits a request's `think` and `tools` and the tool calls its history holds, passes
 * them to the format, and returns the reasoning and the calls the format's parser reads. Options that
 * hold both `template` and `format` refuse with the `ARGUMENT` code. Default: none, so the provider
 * renders with a template (passing `enableThinking` when `think` is set) and splits `<think>…</think>`
 * reasoning through a `ThinkParser` where `</think>` is one special id and `trust` is `false`, and through
 * `@orkestrel/agent`'s `createThinkSplitter()` otherwise. `encoder` reads the images of a request's
 * messages beside a `format`: the provider encodes each image into the encoder's own memory and
 * generates after the image rows, which `buildImageSequence` places. Options that hold an encoder
 * that `checkImageChatOptions` refuses refuse with the `ARGUMENT` code. Default: none, so the
 * provider refuses images. `decoder` turns each image file into a raster before `prepareImage`
 * reads it, so the provider admits WebP and GIF files beside PNG and JPEG. Options whose `decoder`
 * is not a function refuse with the `ARGUMENT` code. Default: none, so the provider decodes PNG
 * and JPEG files through `@orkestrel/image`'s `createRasterDecoder` and refuses other formats with
 * the `FORMAT` code. `sampler` configures the sampler
 * the provider builds for each call, so a set `seed` repeats the same text on every call. Each of its
 * keys defaults alone to Ollama's default: `temperature` 0.8, `topK` 40, and `topP` 0.9. `limit` is
 * the most tokens one call generates, a positive integer. Default: no cap, so a call runs until an
 * end-of-generation token or the backbone's `limit`. `stop` mirrors Ollama's `stop` option: the
 * non-empty strings that end a call's text, which the text then excludes. Default: none.
 *
 * @example
 * ```ts
 * const options: InferProviderOptions = { backbone, sampler: { seed: 7 }, limit: 256 }
 * ```
 */
export interface InferProviderOptions {
	/** Holds the provider's trace id. */
	readonly id?: string
	/** Holds the provider's display name. */
	readonly name?: string
	/** Holds an optional non-empty model identifier override. Default: `${INFER_MODEL_PREFIX}${backbone.digest}`. */
	readonly model?: string
	/** Holds the backbone or batch scheduler that generates each turn. */
	readonly backbone: BackboneInterface | BatchSchedulerInterface
	/** Holds the chat template's Jinja source rendered in place of the base file's. */
	readonly template?: string
	/** Holds the chat format that renders each conversation and parses each reply. */
	readonly format?: ChatFormatInterface
	/** Holds the vision encoder that reads each image of a request, beside a format. */
	readonly encoder?: EncoderInterface
	/**
	 * Holds the image file decoder that turns each image into a raster, which widens the admitted
	 * formats from PNG and JPEG to PNG, JPEG, WebP, and GIF.
	 */
	readonly decoder?: ImageDecodeHandler
	/** Holds the options of the sampler each call builds. */
	readonly sampler?: SamplerOptions
	/** Holds the most tokens one call generates. */
	readonly limit?: number
	/** Holds the strings that end a call's text; mirrors Ollama's `stop` option. */
	readonly stop?: readonly string[]
	/** Holds the default reasoning switch, which a per-call `ProviderStreamOptions.think` overrides, or the bounds of every call that reasons, which `think: true` keeps. */
	readonly think?: boolean | ThinkOptions
	/** Holds the stored-thinking replay policy exposed on `ProviderInterface.replay`. */
	readonly replay?: ThinkingReplay
	/** Holds optional context-shift settings forwarded to each generation. */
	readonly shift?: ShiftOptions
	/** Holds an optional speculative drafter forwarded to each generation. */
	readonly drafter?: DrafterInterface
	/** If `true`, drops leading prompt rows when the prompt exceeds `backbone.limit - 1`; if `false`, refuses over-window prompts. Default: `false`. */
	readonly truncate?: boolean
	/** Holds an optional per-call deadline in positive finite milliseconds, up to `MAX_TIMEOUT_MS`. */
	readonly timeout?: number
	/** If `true`, enables special tokens and caller-typed `[img-K]` tags inside message text; if `false`, keeps untrusted content literal and refuses special tokens in Jinja template inputs. Default: `false`. */
	readonly trust?: boolean
	/** Holds named LoRA adapters selectable per call through `InferProviderStreamOptions.adapter`. */
	readonly adapters?: Readonly<Record<string, AdapterInterface>>
	/** Holds provider-level mask settings applied across constrained and prose calls. */
	readonly mask?: { readonly compact?: boolean; readonly prose?: boolean }
}

/**
 * Configures an `AdapterManager`: optional target architecture and base digest bindings, optional
 * initial labeled adapters, and an optional change callback fired on `replace`, `remove`, or
 * `clear`.
 *
 * @example
 * ```ts
 * const options: AdapterManagerOptions = { architecture, base, adapters: { support } }
 * ```
 */
export interface AdapterManagerOptions {
	/** Holds the decoder architecture every registered adapter must bind to when present. */
	readonly architecture?: Architecture
	/** Holds the 64-character lowercase SHA-256 base digest every registered adapter must declare when present. */
	readonly base?: Digest
	/** Holds initial labeled LoRA adapters to register at construction. */
	readonly adapters?: Readonly<Record<string, AdapterInterface>>
	/** Fires after `replace`, `remove`, or `clear` mutates registered entries. */
	readonly change?: (removed: readonly AdapterInterface[], replacement?: AdapterInterface) => void
}

/**
 * Manages a live labeled registry of validated LoRA adapters selectable by name on an
 * `InferProvider`.
 *
 * @example
 * ```ts
 * provider.adapters.add('support', supportAdapter)
 * provider.adapters.list() // ['support']
 * ```
 */
export interface AdapterManagerInterface {
	/**
	 * Registers a validated LoRA adapter under a unique label.
	 *
	 * @param label - Non-empty trimmed label without `>`, `#`, or `@`
	 * @param adapter - Validated LoRA adapter bound to the manager's architecture and base
	 */
	add(label: string, adapter: AdapterInterface): void
	/**
	 * Atomically replaces an existing registered adapter under `label`.
	 *
	 * @param label - Existing registered label
	 * @param adapter - Replacement LoRA adapter bound to the manager's architecture and base
	 */
	replace(label: string, adapter: AdapterInterface): void
	/**
	 * Removes a registered adapter by label.
	 *
	 * @param label - Registered label to delete
	 * @returns `true` if a binding was removed; `false` otherwise
	 */
	remove(label: string): boolean
	/**
	 * Looks up a registered adapter by label.
	 *
	 * @param label - Registered label to look up
	 * @returns The bound adapter, or `undefined` when absent
	 */
	get(label: string): AdapterInterface | undefined
	/**
	 * Checks whether `label` is registered.
	 *
	 * @param label - Registered label to test
	 * @returns `true` when registered; `false` otherwise
	 */
	has(label: string): boolean
	/**
	 * Lists every registered adapter label in ascending code-unit order.
	 *
	 * @returns Sorted list of registered labels
	 */
	list(): readonly string[]
	/** Removes every registered adapter binding. */
	clear(): void
}

/**
 * Configures one `InferProvider` call with an optional named LoRA adapter key or list of keys
 * registered on `InferProvider.adapters`.
 *
 * @example
 * ```ts
 * const options: InferProviderStreamOptions = { adapter: ['support', 'tone'], think: false }
 * ```
 */
export interface InferProviderStreamOptions extends ProviderStreamOptions {
	/** Names one or more registered adapter keys on `InferProvider.adapters`; `[]` selects explicit unadapted base. */
	readonly adapter?: string | readonly string[]
	/** Supplies an optional JSON reference-closure rule composed over `options.schema`. */
	readonly closure?: ClosureRule
	/** Overrides constructed sampler fields per call without discarding omitted keys. */
	readonly sampler?: SamplerOptions
}

/**
 * Carries one `InferProvider` turn result together with the active adapter label or digest when an
 * active non-zero-scale adapter served the turn.
 *
 * @example
 * ```ts
 * const result: InferProviderResult = await provider.generate(messages, signal)
 * result.adapter // 'support', ['support', 'tone'], or undefined
 * ```
 */
export interface InferProviderResult extends ProviderResult {
	/** Holds the active canonical registered label, sorted label list, or digest when non-zero-scale adapters served the turn. */
	readonly adapter?: string | readonly string[]
	/** Holds the reasoning counts of a call whose reasoning was gated; named `reasoning` because `thinking` holds the reasoning text. */
	readonly reasoning?: ThinkUsage
}

/**
 * Exposes `ProviderInterface` together with the active LoRA adapter, live adapter registry, prompt
 * measure, and hot-swap method on an in-process `InferProvider`.
 *
 * @example
 * ```ts
 * await provider.adapt([first, second])
 * provider.adapter?.members?.length // 2
 * ```
 */
export interface InferProviderInterface extends ProviderInterface {
	/** Holds the active LoRA adapter bound to the underlying backbone or scheduler, or undefined when unadapted. */
	readonly adapter: AdapterInterface | undefined
	/** Holds the live labeled adapter registry used by per-call `adapter` selection. */
	readonly adapters: AdapterManagerInterface
	/**
	 * Generates one assistant turn with optional per-call adapter selection.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call
	 * @param tools - Optional tools the turn may call
	 * @param options - Optional reasoning switch, JSON Schema, and named adapter key or keys
	 * @returns The assembled turn result with optional adapter attribution
	 */
	generate(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderRequest['tools'],
		options?: InferProviderStreamOptions,
	): Promise<InferProviderResult>
	/**
	 * Streams one assistant turn with optional per-call adapter selection.
	 *
	 * @param messages - The conversation so far
	 * @param signal - Cancels the call
	 * @param tools - Optional tools the turn may call
	 * @param options - Optional reasoning switch, JSON Schema, and named adapter key or keys
	 * @returns A generator of deltas returning the assembled result with optional adapter attribution
	 */
	stream(
		messages: readonly Message[],
		signal: AbortSignal,
		tools?: ProviderRequest['tools'],
		options?: InferProviderStreamOptions,
	): AsyncGenerator<ProviderDelta, InferProviderResult>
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
	): number
	/**
	 * Binds, rescales, composes, or clears the active LoRA adapter on the underlying backbone or
	 * batch scheduler.
	 *
	 * @param adapter - One LoRA adapter, a list composed with `buildAdapterSum`, or `[]`/`undefined` to clear
	 * @param options - Optional scale override and abort signal
	 */
	adapt(
		adapter?: AdapterInterface | readonly AdapterInterface[],
		options?: AdaptOptions,
	): Promise<void>
}

/**
 * Carries a copy of the cache rows a forward's blocks hold for a sequence's first rows, held outside
 * the forward, so a backbone can park one conversation's slot while another's runs.
 *
 * @remarks
 * `keys` and `values` hold, for each attention block in layer order, its first `rows` key rows and
 * value rows, `groups * head` elements each, as its `AttentionCache` locates them. `delta` holds
 * every delta block's window and matrices after those rows, with its `past` equal to `rows`, on a
 * base with delta blocks, and is absent on a base of attention blocks alone. A copy takes
 * `8 * rows * groups * head` bytes for each attention block, and one `DeltaState` beside them.
 *
 * @example
 * ```ts
 * cache.keys.length === cache.values.length // true, one of each per attention block
 * ```
 */
export interface CacheState {
	/** Holds the number of cache rows the copy holds. */
	readonly rows: number
	/** Holds each attention block's first `rows` key rows, in layer order. */
	readonly keys: readonly Float32Array[]
	/** Holds each attention block's first `rows` value rows, in layer order. */
	readonly values: readonly Float32Array[]
	/** Holds the delta blocks' state after those rows, where the base has delta blocks. */
	readonly delta?: DeltaState
}

/**
 * Describes one `save`: the number of a sequence's cache rows the forward copies out.
 *
 * @remarks
 * `rows` runs from 1 to the context's `limit`, and the blocks hold those rows of one sequence; the
 * backbone saves the rows its cached list claims.
 *
 * @example
 * ```ts
 * const command: SaveCommand = { rows: countSequenceRows(cached) }
 * ```
 */
export interface SaveCommand {
	/** Holds the number of cache rows to copy. */
	readonly rows: number
}

/**
 * Describes one `load`: a copy a `save` of the same forward returned, written back.
 *
 * @example
 * ```ts
 * const command: LoadCommand = { state: cache }
 * ```
 */
export interface LoadCommand {
	/** Holds the copy to write back. */
	readonly state: CacheState
}

/**
 * Carries one parked cache slot: the sequence its copy holds, the copy, and the order it was parked
 * in.
 *
 * @remarks
 * A backbone keeps one for each conversation it has parked, keyed by the conversation's key.
 * `order` is 1 more than the highest `order` the other parked slots held when this one was parked,
 * so the parked slot with the lowest `order` is the least recently used.
 *
 * @example
 * ```ts
 * const slot: CacheSlot = { cached: [1, 2, 3], cache, order: 1 }
 * ```
 */
export interface CacheSlot {
	/** Holds the sequence whose rows the copy holds. */
	readonly cached: readonly SequenceEntry[]
	/** Holds the copy of those rows. */
	readonly cache: CacheState
	/** Holds the order the slot was parked in, the earliest lowest. */
	readonly order: number
}

/**
 * Creates one backbone of a pool, loaded, such as `createBackbone` over a base file.
 *
 * @example
 * ```ts
 * const create: BackboneFunction = () => createBackbone(source, { executor: createSerialExecutor() })
 * ```
 */
export type BackboneFunction = (slot?: number) => Promise<BackboneInterface>

/**
 * Configures a pool of backbones over one base: the function that creates each one, and the most it
 * holds.
 *
 * @remarks
 * `create` loads one backbone of the pool's base when a call finds none idle and the pool holds
 * fewer than `size`, and once more after a backbone that failed with the `THREAD` code is destroyed.
 * Each backbone it creates must carry the first one's digest, mode, and limit. `size` is the most
 * backbones the pool holds, a positive integer; each holds its own copy of the base's weights.
 *
 * @example
 * ```ts
 * const options: BackbonePoolOptions = { create: () => createBackbone(source, input), size: 2 }
 * ```
 */
export interface BackbonePoolOptions {
	/** Holds the function that creates each backbone. */
	readonly create: BackboneFunction
	/** Holds the most backbones the pool holds. */
	readonly size: number
}

/**
 * Names the decoder block group a LoRA adapter pair modifies, one of the `ADAPTER_GROUPS` members.
 *
 * @example
 * ```ts
 * const group: AdapterGroup = 'attention'
 * ```
 */
export type AdapterGroup = (typeof ADAPTER_GROUPS)[number]

/**
 * Names the projection slot a LoRA adapter pair modifies within its group, one of the
 * `ADAPTER_SLOTS` members.
 *
 * @example
 * ```ts
 * const slot: AdapterSlot = 'query'
 * ```
 */
export type AdapterSlot = (typeof ADAPTER_SLOTS)[number]

/**
 * Names the GGUF projection target stem a LoRA adapter pair modifies, one of the `ADAPTER_TARGETS`
 * members.
 *
 * @example
 * ```ts
 * const target: AdapterTarget = 'attn_q'
 * ```
 */
export type AdapterTarget = (typeof ADAPTER_TARGETS)[number]

/**
 * Names a GGUF target stem whose tensor stacks one `[rows, columns]` matrix per expert, one of the
 * `STACKED_TARGETS` members.
 *
 * @example
 * ```ts
 * const target: StackedTarget = 'ffn_down_exps'
 * ```
 */
export type StackedTarget = (typeof STACKED_TARGETS)[number]

/**
 * Carries one low-rank LoRA matrix pair bound to one decoder block projection.
 *
 * @remarks
 * `name` is the base GGUF tensor name (`blk.<layer>.<target>.weight`). `down` holds the `[rank,
 * columns]` row-major `lora_a` projection and `up` holds the `[rows, rank]` row-major `lora_b`
 * projection, both in single precision. A pair of an `Adapter` or an `AdapterSum` can build `down`
 * and `up` on every read, so a caller that reads one repeatedly keeps the array.
 *
 * @example
 * ```ts
 * const pair: AdapterPair = {
 * 	name: 'blk.0.attn_q.weight',
 * 	layer: 0,
 * 	group: 'attention',
 * 	slot: 'query',
 * 	target: 'attn_q',
 * 	columns: 16,
 * 	rows: 16,
 * 	rank: 2,
 * 	alpha: 4,
 * 	down: new Float32Array(32),
 * 	up: new Float32Array(32),
 * }
 * ```
 */
export interface AdapterPair {
	/** Holds the base GGUF tensor name this pair adapts. */
	readonly name: string
	/** Holds the zero-based decoder block index. */
	readonly layer: number
	/** Names the block group this pair belongs to. */
	readonly group: AdapterGroup
	/** Names the projection slot within the group. */
	readonly slot: AdapterSlot
	/** Names the GGUF target stem. */
	readonly target: AdapterTarget
	/** Holds the input width of the base linear projection. */
	readonly columns: number
	/** Holds the output width of the base linear projection. */
	readonly rows: number
	/** Holds the low-rank inner dimension shared by `down` and `up`. */
	readonly rank: number
	/** Holds the positive scaling numerator applied as `scale * (alpha / rank)`. */
	readonly alpha: number
	/** Holds the `[rank, columns]` row-major `lora_a` weights (or `[experts, rank, columns]` for 3D expert pairs). */
	readonly down: Float32Array
	/** Holds the `[rows, rank]` row-major `lora_b` weights (or `[experts, rows, rank]` for 3D expert pairs). */
	readonly up: Float32Array
	/** Holds the expert stack count for 3D expert LoRA pairs; omitted for 2D projections. */
	readonly experts?: number
}

/**
 * Identifies one constituent adapter and its positive finite scale inside a composed adapter
 * returned by `buildAdapterSum`.
 *
 * @example
 * ```ts
 * const member: AdapterMember = { digest, scale: 0.5 }
 * ```
 */
export interface AdapterMember {
	/** Holds the 64-character lowercase SHA-256 digest of the constituent adapter. */
	readonly digest: Digest
	/** Holds the positive finite scale multiplier applied to the constituent adapter. */
	readonly scale: number
}

/**
 * Configures a LoRA adapter: its file digest, architecture family, scaling numerator, pairs,
 * optional base digest binding, optional scale multiplier, and optional composed member list.
 *
 * @remarks
 * `scale` defaults to `1`; `0` disables weight application while keeping binding checks active.
 *
 * @example
 * ```ts
 * const options: AdapterOptions = { digest, family: 'llama', alpha: 4, pairs }
 * ```
 */
export interface AdapterOptions {
	/** Holds the SHA-256 digest of the adapter file. */
	readonly digest: Digest
	/** Names the decoder family the adapter targets. */
	readonly family: ArchitectureFamily
	/** Holds the adapter-level LoRA scaling numerator, a positive finite number. */
	readonly alpha: number
	/** Holds the non-empty list of low-rank projection pairs. */
	readonly pairs: readonly AdapterPair[]
	/** Holds the optional base file SHA-256 digest the adapter binds to. */
	readonly base?: Digest | undefined
	/** Holds the optional finite scale multiplier. Default: `1`. */
	readonly scale?: number
	/** Holds the constituent adapters and scales of a composed adapter; undefined on atomic adapters. */
	readonly members?: readonly AdapterMember[] | undefined
}

/**
 * Holds an immutable LoRA adapter whose pairs modify decoder projections without mutating base
 * weights.
 *
 * @remarks
 * `scaled` returns a fresh immutable adapter view sharing the stored weights with zero weight
 * copying.
 *
 * @example
 * ```ts
 * const halved = adapter.scaled(0.5)
 * halved.scale // 0.5
 * ```
 */
export interface AdapterInterface {
	/** Holds the SHA-256 digest of the adapter file. */
	readonly digest: Digest
	/** Names the decoder family the adapter targets. */
	readonly family: ArchitectureFamily
	/** Holds the adapter-level LoRA scaling numerator. */
	readonly alpha: number
	/** Holds the optional base file SHA-256 digest the adapter binds to. */
	readonly base?: Digest | undefined
	/** Holds the active finite scale multiplier. */
	readonly scale: number
	/** Holds the immutable low-rank projection pairs. */
	readonly pairs: readonly AdapterPair[]
	/** Holds the constituent adapters and scales of a composed adapter; undefined on atomic adapters. */
	readonly members?: readonly AdapterMember[] | undefined
	/**
	 * Returns an immutable adapter view with another finite scale, sharing every pair's stored weights.
	 *
	 * @param scale - The finite scale multiplier for the returned view
	 * @returns The scaled adapter view
	 *
	 * @example
	 * ```ts
	 * const disabled = adapter.scaled(0)
	 * disabled.scale // 0
	 * ```
	 */
	scaled(scale: number): AdapterInterface
}

/**
 * Carries what `createAdapter` loads a GGUF LoRA file with: an optional backbone to bind against,
 * an optional initial scale, and an optional abort signal.
 *
 * @example
 * ```ts
 * const input: AdapterInput = { backbone, scale: 0.5 }
 * ```
 */
export interface AdapterInput {
	/** Holds the optional backbone to verify binding against during load. */
	readonly backbone?: BackboneInterface
	/** Holds the optional finite scale multiplier. Default: `1`. */
	readonly scale?: number
	/** Cancels the read; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Configures one `Backbone.adapt` call: an optional scale override and an optional abort signal.
 *
 * @example
 * ```ts
 * const options: AdaptOptions = { scale: 0.5 }
 * ```
 */
export interface AdaptOptions {
	/** Holds an optional finite scale override applied to the adapter. */
	readonly scale?: number
	/** Cancels the wait behind earlier forwards; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Describes one `adapt` command sent to a forward seam: the adapter to activate or clear and an
 * optional scale override.
 *
 * @example
 * ```ts
 * const command: AdaptCommand = { adapter, scale: 1 }
 * ```
 */
export interface AdaptCommand {
	/** Holds the adapter to bind, or undefined to clear the active adapter. */
	readonly adapter?: AdapterInterface
	/** Holds an optional finite scale override. */
	readonly scale?: number
}

/**
 * Describes one `evict` command sent to a forward seam: the digests of the adapters whose resident
 * weights it drops.
 *
 * @example
 * ```ts
 * const command: EvictCommand = { digests: [adapter.digest] }
 * ```
 */
export interface EvictCommand {
	/** Holds the digests to match against each kept adapter and its composition members. */
	readonly digests: readonly Digest[]
}

/**
 * Describes one RMS normalization pass the executor runs over contiguous rows in kernel memory.
 *
 * @example
 * ```ts
 * const command: NormalizeCommand = { gain: 1024, source: 0, target: 64, rows: 4, width: 16, epsilon: 1e-5 }
 * ```
 */
export interface NormalizeCommand {
	/** Holds the byte offset of the `width`-element F32 gain vector in kernel memory. */
	readonly gain: number
	/** Holds the element offset of the input rows in kernel memory. */
	readonly source: number
	/** Holds the element offset of the normalized output rows in kernel memory. */
	readonly target: number
	/** Holds the number of rows to normalize. */
	readonly rows: number
	/** Holds the number of elements per row. */
	readonly width: number
	/** Holds the stride in elements between consecutive input rows, defaulting to `width`. */
	readonly stride?: number
	/** Holds the stride in elements between consecutive output rows, defaulting to `width`. */
	readonly spacing?: number
	/** Holds the RMS normalization variance floor. */
	readonly epsilon: number
}

/**
 * Describes one in-place rotary turn pass over attention query or key heads in kernel memory.
 *
 * @example
 * ```ts
 * const command: RotateCommand = { base: 0, stride: 64, heads: 4, head: 16, pairs: 8, interleaved: true, table: 0, count: 2 }
 * ```
 */
export interface RotateCommand {
	/** Holds the element offset of the first row's first head in kernel memory. */
	readonly base: number
	/** Holds the element stride from one token row to the next. */
	readonly stride: number
	/** Holds the number of heads per token row to rotate. */
	readonly heads: number
	/** Holds the element width of one head. */
	readonly head: number
	/** Holds the number of rotary coordinate pairs per head. */
	readonly pairs: number
	/** True when rotary pairs occupy adjacent lanes `(2p, 2p+1)`; false for half-split `(p, p+pairs)`. */
	readonly interleaved: boolean
	/** Holds the byte offset of the precomputed `f64` `(cos, sin)` pair table `[count, pairs, 2]`. */
	readonly table: number
	/** Holds the number of token rows to rotate. */
	readonly count: number
}

/**
 * Describes one in-place L2 unit normalization pass over contiguous heads in kernel memory.
 *
 * @example
 * ```ts
 * const command: UnitCommand = { base: 0, stride: 64, rows: 4, width: 16, epsilon: 1e-6, count: 2 }
 * ```
 */
export interface UnitCommand {
	/** Holds the element offset of the first token row's first head in kernel memory. */
	readonly base: number
	/** Holds the element stride from one token row to the next. */
	readonly stride: number
	/** Holds the number of contiguous heads per token row to normalize. */
	readonly rows: number
	/** Holds the element width of each head. */
	readonly width: number
	/** Holds the L2 norm variance floor. */
	readonly epsilon: number
	/** Holds the number of token rows to normalize. */
	readonly count: number
}

/**
 * Describes one in-place delta-block beta sigmoid and alpha decay transform in kernel memory.
 *
 * @example
 * ```ts
 * const command: DecayCommand = { base: 0, stride: 64, bias: 1024, factor: 1088, values: 4, count: 2 }
 * ```
 */
export interface DecayCommand {
	/** Holds the element offset of the first token row's beta values (followed immediately by alpha values). */
	readonly base: number
	/** Holds the element stride from one token row to the next. */
	readonly stride: number
	/** Holds the byte offset of the `values`-element F32 decay bias vector in kernel memory. */
	readonly bias: number
	/** Holds the byte offset of the `values`-element F32 decay factor vector in kernel memory. */
	readonly factor: number
	/** Holds the number of value heads per token row. */
	readonly values: number
	/** Holds the number of token rows to transform. */
	readonly count: number
}

/**
 * Describes one in-place residual elementwise addition `base[i] += source[i]` in kernel memory.
 *
 * @example
 * ```ts
 * const command: AddCommand = { base: 0, source: 64, length: 64 }
 * ```
 */
export interface AddCommand {
	/** Holds the element offset of the target slice updated in place. */
	readonly base: number
	/** Holds the element offset of the source slice added to `base`. */
	readonly source: number
	/** Holds the number of 32-bit float elements to add. */
	readonly length: number
	/** Holds the scalar factor applied to each source element before addition; defaults to `1`. */
	readonly scale?: number
}

/**
 * Describes one in-place gated modulation pass in kernel memory: stores `sigmoid(gate[i])` back
 * to `gate[i]` and multiplies `target[i]` by it across `length` elements.
 *
 * @example
 * ```ts
 * const command: ModulateCommand = { target: 0, gate: 64, length: 64 }
 * ```
 */
export interface ModulateCommand {
	/** Holds the element offset of the target slice scaled in place. */
	readonly target: number
	/** Holds the element offset of the gate logits replaced with their sigmoids. */
	readonly gate: number
	/** Holds the number of 32-bit float elements to modulate. */
	readonly length: number
}

/**
 * Describes one strided row copy in kernel memory: `count` rows of `width` elements each.
 *
 * @remarks
 * Row `r` reads `width` elements from `source + r * stride` and writes them to
 * `target + r * pitch`, in ascending order, preserving every bit pattern. A target range that
 * overlaps its source and starts at a higher offset is refused with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const command: CopyCommand = { source: 0, target: 4096, width: 64, count: 4, stride: 64, pitch: 128 }
 * ```
 */
export interface CopyCommand {
	/** Holds the element offset of the first source row in kernel memory. */
	readonly source: number
	/** Holds the element offset of the first target row in kernel memory. */
	readonly target: number
	/** Holds the number of elements per row. */
	readonly width: number
	/** Holds the number of rows to copy. */
	readonly count: number
	/** Holds the stride in elements between consecutive source rows. */
	readonly stride: number
	/** Holds the stride in elements between consecutive target rows. */
	readonly pitch: number
}

/**
 * Describes one in-place GELU pass over a contiguous slice of a vision encoder's kernel memory.
 *
 * @remarks
 * Each element is replaced by its entry in the half-precision GELU table `VisionLayout.table`
 * locates, as `computeTableGELU` reads it, so the pass matches the reference bit for bit.
 *
 * @example
 * ```ts
 * const command: ActivateCommand = { target: 4096, length: 1024 }
 * ```
 */
export interface ActivateCommand {
	/** Holds the element offset of the first element to activate in kernel memory. */
	readonly target: number
	/** Holds the number of 32-bit float elements to activate. */
	readonly length: number
}

/**
 * Describes one in-place bias addition over contiguous rows in kernel memory.
 *
 * @remarks
 * Each of the `count` rows of `width` elements at `target` adds the `width`-element bias vector
 * element by element. Rows follow one another at `width` elements.
 *
 * @example
 * ```ts
 * const command: BiasCommand = { bias: 1024, target: 4096, width: 64, count: 4 }
 * ```
 */
export interface BiasCommand {
	/** Holds the byte offset of the `width`-element F32 bias vector in kernel memory. */
	readonly bias: number
	/** Holds the element offset of the first target row in kernel memory. */
	readonly target: number
	/** Holds the number of elements per row. */
	readonly width: number
	/** Holds the number of rows to update. */
	readonly count: number
}

/**
 * Describes one layer normalization pass over contiguous rows in kernel memory.
 *
 * @remarks
 * Each row subtracts its mean, scales by the reciprocal square root of its variance plus
 * `epsilon`, multiplies by the gain, and adds the bias, as `writeLayerNormRows` computes it.
 * `source` may equal `target`; a partial overlap is refused with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const command: CenterCommand = { gain: 1024, bias: 1280, source: 0, target: 64, rows: 4, width: 16, epsilon: 1e-6 }
 * ```
 */
export interface CenterCommand {
	/** Holds the byte offset of the `width`-element F32 gain vector in kernel memory. */
	readonly gain: number
	/** Holds the byte offset of the `width`-element F32 bias vector in kernel memory. */
	readonly bias: number
	/** Holds the element offset of the input rows in kernel memory. */
	readonly source: number
	/** Holds the element offset of the normalized output rows in kernel memory. */
	readonly target: number
	/** Holds the number of rows to normalize. */
	readonly rows: number
	/** Holds the number of elements per row. */
	readonly width: number
	/** Holds the variance floor added before the square root. */
	readonly epsilon: number
}

/**
 * Names one attention KV cache element format admitted by paged batch scheduling, one of the
 * `CACHE_FORMATS` members.
 *
 * @example
 * ```ts
 * const format: CacheFormat = 'Q8_0'
 * ```
 */
export type CacheFormat = (typeof CACHE_FORMATS)[number]

/**
 * Configures one `Backbone.score` evaluation: the number of leading prompt rows excluded from loss
 * and an optional abort signal.
 *
 * @example
 * ```ts
 * const options: ScoreInput = { prompt: 4 }
 * ```
 */
export interface ScoreInput {
	/** Holds the number of leading rows excluded from loss targets. Default: `1`. */
	readonly prompt?: number
	/** Cancels the scoring forward; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries what `Backbone.score` computes over a sequence: mean next-token cross-entropy loss, the
 * number of scored target tokens, and each target token's natural log-probability.
 *
 * @example
 * ```ts
 * const reading: ScoreResult = { loss: 1.25, count: 3, logprobs: Float32Array.of(-1.1, -1.4, -1.25) }
 * ```
 */
export interface ScoreResult {
	/** Holds the mean negative log-likelihood across the `count` scored target tokens. */
	readonly loss: number
	/** Holds the number of scored target tokens (`sequence.length - prompt`). */
	readonly count: number
	/** Holds each scored target token's natural log-probability, in sequence order. */
	readonly logprobs: Float32Array
}

/**
 * Describes one `score` command sent to a forward seam.
 *
 * @example
 * ```ts
 * const command: ScoreCommand = { sequence: [1, 2, 3], prompt: 1, check: () => {} }
 * ```
 */
export interface ScoreCommand {
	/** Holds the full token and optional image-embedding sequence to score. */
	readonly sequence: readonly SequenceEntry[]
	/** Holds the number of leading sequence rows excluded from loss targets. */
	readonly prompt: number
	/** Throws when the forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
}

/**
 * Configures one `Backbone.prefixes` evaluation: the layer depth to pool at and an optional abort
 * signal.
 *
 * @example
 * ```ts
 * const options: PrefixInput = { depth: 4 }
 * ```
 */
export interface PrefixInput {
	/** Holds the number of decoder blocks to run, from `1` to `architecture.layers`. Default: `architecture.layers`. */
	readonly depth?: number
	/** Cancels the forward; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Describes one `prefixes` command sent to a forward seam.
 *
 * @example
 * ```ts
 * const command: PrefixesCommand = { tokens: Uint32Array.of(1, 2, 3), depth: 4, check: () => {} }
 * ```
 */
export interface PrefixesCommand {
	/** Holds the token ids, from 1 to the context's `limit` of them. */
	readonly tokens: Uint32Array
	/** Holds the number of decoder blocks to run, from 1 to `architecture.layers`. */
	readonly depth: number
	/** Throws when the forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
}

/**
 * Names one tensor storage format admitted in a section patch GGUF file, one of the
 * `SECTION_FORMATS` members.
 *
 * @example
 * ```ts
 * const format: SectionFormat = 'BF16'
 * ```
 */
export type SectionFormat = (typeof SECTION_FORMATS)[number]

/**
 * Names one GGUF weight stem a full-rank `Section` patch can replace, one of the `SECTION_TARGETS`
 * members.
 *
 * @example
 * ```ts
 * const target: SectionTarget = 'ffn_down'
 * ```
 */
export type SectionTarget = (typeof SECTION_TARGETS)[number]

/**
 * Carries one full-rank replacement tensor inside a `Section`: its GGUF tensor name, optional
 * decoder layer index, target stem, row and column shape, and finite `F32` values.
 *
 * @example
 * ```ts
 * const entry: SectionEntry = { name: 'output_norm.weight', target: 'output_norm', rows: 1, columns: 64, values: new Float32Array(64) }
 * ```
 */
export interface SectionEntry {
	/** Holds the canonical GGUF tensor name (for example `blk.0.ffn_down.weight` or `output.weight`). */
	readonly name: string
	/** Holds the 0-based decoder block index for block targets; omitted for top-level tensors. */
	readonly layer?: number
	/** Names the weight target stem replaced by this tensor. */
	readonly target: SectionTarget
	/** Holds the row count (`1` for 1D gain, bias, or factor vectors). */
	readonly rows: number
	/** Holds the column count (vector width for 1D tensors). */
	readonly columns: number
	/** Holds the row-major `F32` replacement weights of length `(experts ?? 1) * rows * columns`. */
	readonly values: Float32Array
	/** Holds the expert stack count for 3D expert section entries; omitted for 1D and 2D tensors. */
	readonly experts?: number
}

/**
 * Configures an immutable full-rank `Section` patch: its SHA-256 digest, decoder family, optional
 * bound base digest, and non-empty distinct replacement entries.
 *
 * @example
 * ```ts
 * const options: SectionOptions = { digest, family: 'llama', base, entries }
 * ```
 */
export interface SectionOptions {
	/** Holds the 64-character lowercase hexadecimal SHA-256 digest of the section patch. */
	readonly digest: Digest
	/** Names the decoder architecture family this section patch targets. */
	readonly family: ArchitectureFamily
	/** Holds the optional 64-character SHA-256 digest of the bound base file. */
	readonly base?: Digest
	/** Holds the non-empty list of distinct full-rank replacement tensors. */
	readonly entries: readonly SectionEntry[]
}

/**
 * Configures one `createSection` or `Backbone.section` call: an optional backbone to validate
 * binding against during load and an optional abort signal.
 *
 * @example
 * ```ts
 * const options: SectionInput = { backbone }
 * ```
 */
export interface SectionInput {
	/** Holds the optional backbone to verify binding against during load. */
	readonly backbone?: BackboneInterface
	/** Cancels the read or wait behind earlier forwards; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Describes one `section` command sent to a forward seam.
 *
 * @example
 * ```ts
 * const command: SectionCommand = { patch }
 * ```
 */
export interface SectionCommand {
	/** Holds the full-rank section patch to bind, or undefined to clear the active patch. */
	readonly patch?: SectionInterface
}

/**
 * Holds an immutable full-rank weight patch that overrides named decoder tensors without mutating
 * the base model's storage.
 *
 * @example
 * ```ts
 * const entry = patch.entry('output_norm')
 * entry?.columns // 576
 * ```
 */
export interface SectionInterface {
	/** Holds the 64-character SHA-256 digest of the section patch. */
	readonly digest: Digest
	/** Names the decoder architecture family this section patch targets. */
	readonly family: ArchitectureFamily
	/** Holds the optional 64-character SHA-256 digest of the bound base file. */
	readonly base?: Digest | undefined
	/** Holds the frozen replacement tensor entries, in canonical order. */
	readonly entries: readonly SectionEntry[]
	/**
	 * Looks up the replacement entry for a target stem and optional block layer index in O(1) time.
	 *
	 * @param target - The weight target stem to look up
	 * @param layer - The 0-based block layer index for block targets; omitted for top-level tensors
	 * @returns The matching section entry, or undefined if the patch does not override it
	 */
	entry(target: SectionTarget, layer?: number): SectionEntry | undefined
}

/**
 * Configures LoRA adapter parameters inside a `TrainPlan`.
 *
 * @example
 * ```ts
 * const plan: TrainAdapterPlan = { rank: 8, alpha: 16, targets: ['attn_q', 'attn_v'] }
 * ```
 */
export interface TrainAdapterPlan {
	/** Holds the positive LoRA rank. */
	readonly rank: number
	/** Holds the positive LoRA alpha scaling numerator. */
	readonly alpha: number
	/** Holds the subset of adapter target stems to train; defaults to the family's standard targets. */
	readonly targets?: readonly AdapterTarget[]
	/** Holds the 0-based decoder layer indices to adapt; defaults to all layers. */
	readonly layers?: readonly number[]
	/** Holds the deterministic PRNG seed used for LoRA `down` initialization. */
	readonly seed?: number
}

/**
 * Configures full-rank surgical or LISA section parameters inside a `TrainPlan`.
 *
 * @example
 * ```ts
 * const plan: TrainSectionPlan = { blocks: 1, interval: 10, norms: true, format: 'BF16' }
 * ```
 */
export interface TrainSectionPlan {
	/** Holds the explicit 0-based decoder layers to unfreeze in static surgical mode. */
	readonly layers?: readonly number[]
	/** Holds the subset of section target stems to train. */
	readonly targets?: readonly SectionTarget[]
	/** Holds the number of active blocks rotated per LISA interval. */
	readonly blocks?: number
	/** Holds the number of optimizer steps between LISA block rotations. */
	readonly interval?: number
	/** True to keep all RMSNorm gain vectors unfrozen across layers. */
	readonly norms?: boolean
	/** Holds the compact storage format used for inactive rotated block overlays. */
	readonly format?: SectionFormat
	/**
	 * If `true`, rounds rotated block overlays stochastically with a counter-seeded dither; if
	 * `false`, rounds them to nearest. Default: `false`.
	 */
	readonly stochastic?: boolean
	/** Holds the base seed of the stochastic overlay dither, an integer from 0 to `SEED_LIMIT`. Default: `0`. */
	readonly seed?: number
}

/**
 * Configures one counter-seeded stochastic rounding pass of `encodeCompactTensor`: the base seed,
 * the optimizer step, the tensor ordinal, and the element offset the first value takes.
 *
 * @example
 * ```ts
 * const dither: CompactDither = { seed: 7, step: 10, tensor: 3 }
 * ```
 */
export interface CompactDither {
	/** Holds the base seed mixed into every element's dither. */
	readonly seed: number
	/** Holds the optimizer step the encode runs at. */
	readonly step: number
	/** Holds the ordinal that tells one tensor's dither stream from another's. */
	readonly tensor: number
	/** Holds the element index the first value takes in the dither stream. Default: `0`. */
	readonly offset?: number
}

/**
 * Configures one `BackwardInterface.configure` training session: adapter or full-rank section mode,
 * activation checkpoint segment length, and mode-specific target selection.
 *
 * @example
 * ```ts
 * const plan: TrainPlan = { mode: 'adapter', segment: 64, adapter: { rank: 8, alpha: 16 } }
 * ```
 */
export interface TrainPlan {
	/** Selects LoRA adapter fine-tuning or full-rank surgical/LISA section retraining. */
	readonly mode: 'adapter' | 'section'
	/** Holds the activation checkpoint segment width in tokens. Default: `64`. */
	readonly segment?: number
	/** Holds LoRA configuration when `mode` is `'adapter'`. */
	readonly adapter?: TrainAdapterPlan
	/** Holds surgical or LISA configuration when `mode` is `'section'`. */
	readonly section?: TrainSectionPlan
}

/**
 * Carries one teacher-forced training example for `BackwardInterface.accumulate`: token ids, prompt
 * boundary, optional loss multiplier, per-token loss flag, and non-negative per-target weights.
 *
 * @example
 * ```ts
 * const span: TokenSpan = { tokens: Uint32Array.of(1, 2, 3, 4), prompt: 2 }
 * ```
 */
export interface TokenSpan {
	/** Holds the full token id sequence (`2 <= tokens.length <= limit`). */
	readonly tokens: Uint32Array
	/** Holds the number of leading prompt tokens excluded from cross-entropy loss (`1 <= prompt < tokens.length`). */
	readonly prompt: number
	/** Holds an optional non-zero finite weight scaling loss and gradients; negative values subtract gradients. Default: `1`. */
	readonly scale?: number
	/** If `true`, populates `StepReading.losses` with unscaled per-target-token cross-entropy in nats. Default: `false`. */
	readonly detailed?: boolean
	/**
	 * Optional per-target-token loss weights (`weights.length === tokens.length - prompt`), where
	 * `weights[i]` weights target token `tokens[prompt + i]` (`weights[i] >= 0`, finite, positive
	 * total sum). Normalized by `sum(weights)` in `f64` so total gradient mass scales solely by `scale`.
	 */
	readonly weights?: Float32Array
}

/**
 * Carries the scalar cross-entropy loss, scored token count, and optional per-token cross-entropy
 * losses returned by one `BackwardInterface.accumulate` pass.
 *
 * @example
 * ```ts
 * const reading: StepReading = { loss: 1.42, count: 16 }
 * ```
 */
export interface StepReading {
	/** Holds the scaled mean cross-entropy loss across the example's `count` target tokens (negative when `TokenSpan.scale` is negative). */
	readonly loss: number
	/** Holds the number of target tokens scored in this example. */
	readonly count: number
	/**
	 * Holds unscaled per-target-token cross-entropy losses in nats (`losses.length === count`,
	 * every element `>= 0`, `losses[i]` scoring `tokens[prompt + i]`) when `TokenSpan.detailed` is
	 * `true`; omitted otherwise.
	 */
	readonly losses?: Float32Array
}

/**
 * Carries decoupled AdamW hyperparameters and gradient clipping controls for one
 * `BackwardInterface.step` update.
 *
 * @example
 * ```ts
 * const update: OptimizerStep = { step: 1, rate: 1e-4, decay: 0.01, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 }
 * ```
 */
/** Defines per-parameter multiplier overrides applied to an {@link OptimizerStep}. */
export interface ParameterScale {
	/** Holds an optional multiplier applied to {@link OptimizerStep.rate}. */
	readonly rate?: number
	/** Holds an optional multiplier applied to {@link OptimizerStep.decay}. */
	readonly decay?: number
}

/**
 * Defines optimizer update hyperparameters for one backward step.
 */
export interface OptimizerStep {
	/** Holds the 1-based optimizer step index used for AdamW bias correction. */
	readonly step: number
	/** Holds the current learning rate. */
	readonly rate: number
	/** Holds the decoupled weight decay coefficient. */
	readonly decay: number
	/** Holds the first-moment exponential decay rate (`beta1`). */
	readonly first: number
	/** Holds the second-moment exponential decay rate (`beta2`). */
	readonly second: number
	/** Holds the denominator stability floor. */
	readonly epsilon: number
	/** Holds the maximum global L2 gradient norm before scaling. */
	readonly clip: number
	/** Holds an optional multiplier applied to accumulated gradients before norm clipping. */
	readonly scale?: number
	/** Holds optional per-parameter rate and decay multipliers keyed by parameter name. */
	readonly parameters?: Readonly<Record<string, ParameterScale>>
	/** Holds whether Cautious AdamW masks opposing updates on multi-dimensional tensors while keeping decoupled decay unmasked. */
	readonly cautious?: boolean
	/** Holds whether Knuth TwoSum error-free compensation tracks sub-ULP weight residuals across steps. */
	readonly compensated?: boolean
}

/**
 * Carries one trainable parameter tensor together with its first and second AdamW moments (and
 * optional Knuth TwoSum residual) for checkpoint snapshotting and exact resume.
 *
 * @example
 * ```ts
 * const state: ParameterState = { name: 'blk.0.attn_q.weight.lora_a', shape: [8, 576], values: new Float32Array(4608), first: new Float32Array(4608), second: new Float32Array(4608) }
 * ```
 */
export interface ParameterState {
	/** Holds the canonical parameter tensor name. */
	readonly name: string
	/** Holds the tensor shape dimensions in row-major order. */
	readonly shape: readonly number[]
	/** Holds the `F32` parameter values. */
	readonly values: Float32Array
	/** Holds the `F32` AdamW first-moment buffer. */
	readonly first: Float32Array
	/** Holds the `F32` AdamW second-moment buffer. */
	readonly second: Float32Array
	/** Holds the optional `F32` Knuth TwoSum weight-update residual buffer persisted when compensated AdamW is active (empty only on inactive LISA overlays). */
	readonly compensation?: Float32Array
}

/**
 * Carries one active trainable parameter tensor's diagnostic norms as `BackwardInterface.measure`
 * computes them without mutating parameters, gradients, or moments.
 *
 * @remarks
 * `gradient`, `weight`, and `update` are L2 norms, `peak` is the L-infinity norm of the scaled
 * gradient, and `alignment` is the fraction of elements whose post-update first moment and scaled
 * clipped gradient share a strict non-zero sign; a non-finite value reports a poisoned tensor.
 * Callers derive the relative update ratio as `update / weight`.
 *
 * @example
 * ```ts
 * const reading: ParameterReading = { name: 'output_norm.weight', shape: [96], gradient: 0.12, peak: 0.03, weight: 9.8, update: 0.004, alignment: 0.55 }
 * ```
 */
export interface ParameterReading {
	/** Holds the canonical parameter tensor name, matching `ParameterState.name`. */
	readonly name: string
	/** Holds the tensor shape dimensions in row-major order. */
	readonly shape: readonly number[]
	/** Holds the L2 norm of the accumulated gradient after `OptimizerStep.scale` and before clipping. */
	readonly gradient: number
	/** Holds the largest absolute element of that scaled gradient. */
	readonly peak: number
	/** Holds the L2 norm of the tensor's current `F32` values. */
	readonly weight: number
	/** Holds the L2 norm of the parameter delta `step(update)` would apply to this tensor. */
	readonly update: number
	/** Holds the fraction of elements where the post-update first moment and clipped scaled gradient share a strict non-zero sign, in `[0, 1]` (`NaN` when poisoned). */
	readonly alignment?: number
}

/**
 * Runs differentiable forward/backward passes, on-device AdamW steps, non-mutating parameter norm
 * measurements, checkpoint snapshots, and immutable artifact export over frozen base weights on any
 * host.
 *
 * @example
 * ```ts
 * await backward.configure({ mode: 'adapter', adapter: { rank: 8, alpha: 16 } })
 * await backward.zero()
 * const reading = await backward.accumulate({ tokens, prompt: 4 })
 * const norm = await backward.step({ step: 1, rate: 1e-4, decay: 0.01, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 })
 * ```
 */
export interface BackwardInterface {
	/**
	 * Initializes trainable parameter slabs and optimizer moment buffers for a training plan.
	 *
	 * @param plan - The training mode, checkpoint segment width, and target selection
	 */
	configure(plan: TrainPlan): Promise<void>
	/**
	 * Clears all accumulated gradient buffers to zero ahead of a new optimizer batch.
	 */
	zero(): Promise<void>
	/**
	 * Runs teacher-forced forward and segmented backward passes for one token span, adding its
	 * parameter gradients into the device gradient accumulators.
	 *
	 * @param example - The token sequence, prompt length, and optional loss weight
	 * @param signal - Cancels the pass; it then rejects with the `ABORT` code
	 * @returns The example's mean cross-entropy loss and scored token count
	 */
	accumulate(example: TokenSpan, signal?: AbortSignal): Promise<StepReading>
	/**
	 * Runs teacher-forced forward and segmented backward passes over a batch of token spans, adding
	 * every example's parameter gradients into the device gradient accumulators and returning each
	 * example's reading in input order.
	 *
	 * @param examples - The token sequences, prompt lengths, and optional loss scale multipliers
	 * @param signal - Cancels the batch; it then rejects with the `ABORT` code
	 * @returns Ordered mean cross-entropy loss and scored token count per example
	 */
	batch(examples: readonly TokenSpan[], signal?: AbortSignal): Promise<readonly StepReading[]>
	/**
	 * Clips accumulated gradients to `update.clip`, applies one decoupled AdamW step in place, and
	 * returns the pre-clip global L2 gradient norm.
	 *
	 * @param update - The optimizer step index, learning rate, decay, moments, epsilon, and clip bound
	 * @param signal - Cancels the step; it then rejects with the `ABORT` code
	 * @returns The pre-clip global L2 gradient norm
	 */
	step(update: OptimizerStep, signal?: AbortSignal): Promise<number>
	/**
	 * Measures every active trainable tensor's gradient, peak, weight, and projected AdamW update
	 * norms without mutating parameters, gradients, or moments. Readings follow `snapshot` order
	 * and omit inactive LISA overlays.
	 *
	 * @param update - The optimizer step hyperparameters the following `step` call will apply
	 * @param signal - Cancels the measurement; it then rejects with the `ABORT` code
	 * @returns Ordered diagnostic readings for each active trainable tensor
	 */
	measure(update: OptimizerStep, signal?: AbortSignal): Promise<readonly ParameterReading[]>
	/**
	 * Materializes all trainable parameter values and AdamW moments for GGUF checkpoint persistence.
	 *
	 * @param signal - Cancels the snapshot; it then rejects with the `ABORT` code
	 * @returns Ordered `F32` parameter and moment triples
	 */
	snapshot(signal?: AbortSignal): Promise<readonly ParameterState[]>
	/**
	 * Restores trainable parameter values and AdamW moments from a prior checkpoint snapshot.
	 *
	 * @param states - Ordered `F32` parameter and moment triples previously returned by `snapshot`
	 * @param signal - Cancels the restore; it then rejects with the `ABORT` code
	 */
	restore(states: readonly ParameterState[], signal?: AbortSignal): Promise<void>
	/**
	 * Materializes the trained weights as immutable `AdapterOptions` or `SectionOptions`.
	 *
	 * @param signal - Cancels the export; it then rejects with the `ABORT` code
	 * @returns Immutable adapter or section patch options ready to instantiate or serialize
	 */
	export(signal?: AbortSignal): Promise<AdapterOptions | SectionOptions>
	/** Releases all training buffers, workers, and device resources. */
	destroy(): Promise<void>
}

/**
 * Configures the CPU backward engine over a started executor's context and a base's weights.
 *
 * @example
 * ```ts
 * const options: KernelBackwardOptions = { context, weights, executor }
 * ```
 */
export interface KernelBackwardOptions {
	/** Holds the context the executor started on. */
	readonly context: ExecutorContext
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
	/** Holds the started executor whose kernels run base multiplies and transposes. */
	readonly executor: ExecutorInterface
	/** Holds the optional 64-character lowercase SHA-256 digest of the bound base file. */
	readonly base?: Digest
}

/**
 * Holds a compact inactive full-rank overlay tensor stored in `F32`, `BF16`, or `Q8_0` between
 * LISA block rotations without keeping optimizer moments.
 *
 * @example
 * ```ts
 * const compact: CompactTensor = { format: 'F32', rows: 1, columns: 4, floats: new Float32Array(4) }
 * ```
 */
export interface CompactTensor {
	/** Names the compact storage encoding used for the overlay values. */
	readonly format: SectionFormat
	/** Holds the row count (`1` for 1D gain, bias, or factor vectors). */
	readonly rows: number
	/** Holds the column count (vector width for 1D tensors). */
	readonly columns: number
	/** Holds full-precision values when `format` is `'F32'`. */
	readonly floats?: Float32Array
	/** Holds packed bfloat16 code units when `format` is `'BF16'`. */
	readonly halves?: Uint16Array
	/** Holds packed Q8_0 block bytes when `format` is `'Q8_0'`. */
	readonly bytes?: Uint8Array
	/** Holds the expert stack count for 3D expert tensors; omitted for 1D and 2D tensors. */
	readonly experts?: number
}

/**
 * Holds one active trainable parameter buffer together with its gradient accumulator and AdamW
 * moment buffers.
 *
 * @example
 * ```ts
 * const slot: TrainSlot = {
 * 	name: 'output_norm.weight',
 * 	shape: [4],
 * 	values: new Float32Array(4),
 * 	gradients: new Float32Array(4),
 * 	first: new Float32Array(4),
 * 	second: new Float32Array(4),
 * }
 * ```
 */
export interface TrainSlot {
	/** Holds the canonical GGUF parameter name. */
	readonly name: string
	/** Holds the tensor shape dimensions in row-major order. */
	readonly shape: readonly number[]
	/** Holds the trainable `F32` parameter values. */
	readonly values: Float32Array
	/** Holds the accumulated `F32` gradients. */
	readonly gradients: Float32Array
	/** Holds the `F32` AdamW first-moment buffer. */
	readonly first: Float32Array
	/** Holds the `F32` AdamW second-moment buffer. */
	readonly second: Float32Array
}

/**
 * Holds one active LoRA adapter pair's trainable `down` and `up` parameter slots beside its target
 * metadata.
 *
 * @example
 * ```ts
 * const pair: TrainAdapterSlot = {
 * 	name: 'blk.0.attn_q.weight',
 * 	layer: 0,
 * 	target: 'attn_q',
 * 	rows: 4,
 * 	columns: 4,
 * 	rank: 2,
 * 	alpha: 4,
 * 	down,
 * 	up,
 * }
 * ```
 */
export interface TrainAdapterSlot {
	/** Holds the base GGUF tensor name this pair adapts. */
	readonly name: string
	/** Holds the zero-based decoder block index. */
	readonly layer: number
	/** Names the GGUF target stem. */
	readonly target: AdapterTarget
	/** Holds the output width of the base linear projection. */
	readonly rows: number
	/** Holds the input width of the base linear projection. */
	readonly columns: number
	/** Holds the low-rank inner dimension. */
	readonly rank: number
	/** Holds the positive scaling numerator applied as `alpha / rank`. */
	readonly alpha: number
	/** Holds the `[rank, columns]` `lora_a` trainable slot. */
	readonly down: TrainSlot
	/** Holds the `[rows, rank]` `lora_b` trainable slot. */
	readonly up: TrainSlot
	/** Holds the expert stack count for 3D expert LoRA slots; omitted for 2D projections. */
	readonly experts?: number
}

/**
 * Holds one active full-rank section parameter slot beside its canonical target metadata.
 *
 * @example
 * ```ts
 * const entry: TrainSectionSlot = {
 * 	name: 'output_norm.weight',
 * 	target: 'output_norm',
 * 	rows: 1,
 * 	columns: 4,
 * 	anchor: true,
 * 	slot,
 * }
 * ```
 */
export interface TrainSectionSlot {
	/** Holds the canonical GGUF tensor name. */
	readonly name: string
	/** Holds the zero-based decoder block index, or undefined for top-level tensors. */
	readonly layer?: number
	/** Names the weight target stem replaced by this slot. */
	readonly target: SectionTarget
	/** Holds the row count (`1` for 1D vectors). */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** True when this slot is a persistent anchor norm kept active across LISA rotations. */
	readonly anchor: boolean
	/** Holds the active trainable parameter and optimizer moment buffers. */
	readonly slot: TrainSlot
	/** Holds the expert stack count for 3D expert section slots; omitted for 1D and 2D tensors. */
	readonly experts?: number
}

/**
 * Admits an `@orkestrel/contract` JSON Schema or an open JSON Schema record passed to
 * `compileSchemaGrammar`.
 *
 * @example
 * ```ts
 * const schema: SchemaDocument = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] }
 * ```
 */
export type SchemaDocument = JSONSchema | Readonly<Record<string, unknown>>

/**
 * Describes one declared property inside a compiled object node of a `SchemaGrammar`.
 *
 * @example
 * ```ts
 * const property: SchemaObjectProperty = { name: 'ok', bytes: new TextEncoder().encode('"ok"'), node: 1, required: true }
 * ```
 */
export interface SchemaObjectProperty {
	/** Holds the property name. */
	readonly name: string
	/** Holds the UTF-8 bytes of the JSON-encoded property name literal. */
	readonly bytes: Uint8Array
	/** Holds the index of the property's value node inside `SchemaGrammar.nodes`. */
	readonly node: number
	/** True if the property is listed in the object's `required` array; false otherwise. */
	readonly required: boolean
}

/**
 * Represents one compiled grammar node in a `SchemaGrammar`, discriminated by `form`.
 *
 * @example
 * ```ts
 * const node: SchemaNode = { form: 'boolean' }
 * ```
 */
export type SchemaNode =
	| { readonly form: 'null' }
	| { readonly form: 'boolean' }
	| { readonly form: 'literal'; readonly bytes: Uint8Array }
	| { readonly form: 'enum'; readonly values: readonly Uint8Array[] }
	| { readonly form: 'string'; readonly min: number; readonly max?: number }
	| {
			readonly form: 'number'
			readonly integer: boolean
			readonly min?: number
			readonly max?: number
			readonly exclusive: { readonly min: boolean; readonly max: boolean }
	  }
	| {
			readonly form: 'array'
			readonly element: number
			readonly min: number
			readonly max?: number
			readonly prefix?: readonly number[]
			readonly unique?: boolean
	  }
	| {
			readonly form: 'object'
			readonly properties: readonly SchemaObjectProperty[]
			readonly required: readonly string[]
			readonly additional: number | false
			readonly refused?: readonly string[]
			readonly max?: number
			readonly names?: { readonly max: number }
	  }
	| { readonly form: 'union'; readonly branches: readonly number[] }
	| { readonly form: 'any' }

/**
 * Carries a compiled, immutable JSON Schema grammar ready to drive a `SchemaMask`.
 *
 * @example
 * ```ts
 * const grammar = compileSchemaGrammar({ type: 'boolean' })
 * grammar.nodes[grammar.root]?.form // 'boolean'
 * ```
 */
export interface SchemaGrammar {
	/** Holds the index of the root node inside `nodes`. */
	readonly root: number
	/** Holds the compiled grammar nodes indexed by node id. */
	readonly nodes: readonly SchemaNode[]
}

/**
 * Records one JSON Schema keyword dropped while preparing a tool schema for
 * `compileSchemaGrammar`.
 *
 * @example
 * ```ts
 * const drop: ToolSchemaDrop = { path: 'properties.url', keyword: 'format' }
 * ```
 */
export interface ToolSchemaDrop {
	/** Holds the dotted or bracketed path to the node, with `''` naming the root schema. */
	readonly path: string
	/** Holds the removed JSON Schema keyword name. */
	readonly keyword: string
}

/**
 * Holds a sanitized tool schema together with the keywords dropped and object paths closed so
 * callers can decide whether post-generation validation is required.
 *
 * @example
 * ```ts
 * const result: ToolSchemaResult = {
 * 	schema: { type: 'object', properties: {}, additionalProperties: false },
 * 	dropped: [],
 * 	closed: [''],
 * }
 * ```
 */
export interface ToolSchemaResult {
	/** Holds the sanitized schema ready for `compileSchemaGrammar`. */
	readonly schema: SchemaDocument
	/** Holds every keyword stripped from the input schema, in traversal order. */
	readonly dropped: readonly ToolSchemaDrop[]
	/** Holds every object path where `additionalProperties: false` was injected, with `''` for root. */
	readonly closed: readonly string[]
}

/**
 * Describes what a UTF-8 lead byte requires of the bytes after it: the continuation count, the
 * lowest and highest value of the next byte, and whether the character takes a surrogate pair.
 *
 * @example
 * ```ts
 * const lead: UTF8Lead = [1, 0x80, 0xbf, false]
 * ```
 */
export type UTF8Lead = readonly [remaining: number, low: number, high: number, astral: boolean]

/**
 * Represents one pushdown stack frame inside an active `MaskThread`, discriminated by `phase`.
 *
 * @example
 * ```ts
 * const frame: MaskFrame = { phase: 'value', node: 0, spaces: 0 }
 * ```
 */
export type MaskFrame =
	| { readonly phase: 'value'; readonly node: number; readonly spaces: number }
	| { readonly phase: 'bytes'; readonly bytes: Uint8Array; readonly offset: number }
	| {
			readonly phase: 'enum'
			readonly node: number
			readonly offset: number
			readonly choices: readonly number[]
	  }
	| {
			readonly phase: 'string'
			readonly min: number
			readonly max?: number
			readonly length: number
			readonly escape: 0 | 1 | 2 | 3 | 4 | 5
			readonly owed: number
			readonly low: number
			readonly high: number
			readonly astral: boolean
	  }
	| { readonly phase: 'number'; readonly node: number; readonly text: string }
	| {
			readonly phase: 'array'
			readonly node: number
			readonly stage: 'open' | 'after' | 'comma'
			readonly count: number
			readonly spaces: number
			readonly seen?: readonly string[]
	  }
	| {
			readonly phase: 'object'
			readonly node: number
			readonly stage: 'open' | 'after' | 'comma' | 'colon' | 'beforeValue'
			readonly seen: readonly string[]
			readonly active?: number
			readonly spaces: number
			readonly count?: number
	  }
	| {
			readonly phase: 'key'
			readonly node: number
			readonly offset: number
			readonly choices: readonly number[]
	  }
	| {
			readonly phase: 'openKey'
			readonly node: number
			readonly escape: 0 | 1 | 2 | 3 | 4 | 5
			readonly owed: number
			readonly low: number
			readonly high: number
			readonly raw: string
	  }
	| {
			readonly phase: 'unique'
			readonly node: number
			readonly min: number
			readonly max: number
			readonly escape: 0 | 1 | 2 | 3 | 4 | 5
			readonly owed: number
			readonly low: number
			readonly high: number
			readonly raw: string
	  }

/**
 * Represents one deterministic pushdown execution thread inside a `SchemaMaskState`.
 *
 * @example
 * ```ts
 * const thread: MaskThread = { key: 'v0:0', frames: [{ phase: 'value', node: 0, spaces: 0 }] }
 * ```
 */
export interface MaskThread {
	/** Holds the canonical key identifying this stack configuration. */
	readonly key: string
	/** Holds the pushdown stack frames from root (index 0) to active top frame (last element). */
	readonly frames: readonly MaskFrame[]
}

/**
 * Carries an immutable domain-free token mask decoding state produced by `MaskInterface.clear`
 * and `MaskInterface.advance`.
 *
 * @example
 * ```ts
 * const state: MaskState = { key: 'root', accepted: false, free: true }
 * ```
 */
export interface MaskState {
	/** Holds the canonical cache key identifying this mask state across token steps. */
	readonly key: string
	/** True when end-of-generation is admitted in this state; false otherwise. */
	readonly accepted: boolean
	/** True when this state masks zero tokens, keeping fast selection active. */
	readonly free: boolean
}

/**
 * Carries an immutable JSON Schema grammar decoding state produced by `SchemaMask.clear` and
 * `SchemaMask.advance`.
 *
 * @example
 * ```ts
 * const state = mask.clear()
 * mask.accepts(state) // false
 * ```
 */
export interface SchemaMaskState extends MaskState {
	/** Holds the deduplicated live pushdown threads in canonical key order. */
	readonly threads: readonly MaskThread[]
}

/**
 * Describes a JSON path segment list targeting an object property, array index, or index range inside
 * a {@link ClosureRule}.
 *
 * @example
 * ```ts
 * const field: ClosureField = ['steps', [0], [2]]
 * ```
 */
export type ClosureField = ReadonlyArray<string | number | readonly [from: number, to?: number]>

/**
 * Declares one identifier scope tracked by a {@link ClosureRule}, optionally cleared whenever the
 * tracker exits a matching `root` container.
 *
 * @example
 * ```ts
 * const scope: ClosureScope = { name: 'steps', root: ['exports', [0]] }
 * ```
 */
export interface ClosureScope {
	/** Unique scope name within its branch. */
	readonly name: string
	/** Optional container path whose exit clears committed names in this scope. */
	readonly root?: ClosureField
}

/**
 * Declares one identifier definition site inside a {@link ClosureBranch}.
 *
 * @example
 * ```ts
 * const definition: ClosureDefinition = { scope: 'in', field: ['in'], keyed: true, limit: 24 }
 * ```
 */
export interface ClosureDefinition {
	/** Scope name that receives committed identifiers from this site. */
	readonly scope: string
	/** Field path matching the object container (`keyed: true`) or string value. */
	readonly field: ClosureField
	/** True when property keys of the object at `field` define names; false for string values. */
	readonly keyed?: boolean
	/** Explicit non-empty ASCII head and tail character lists allowed in defined names. */
	readonly charset?: { readonly head: string; readonly tail: string }
	/** Maximum length in Unicode code points for defined names. */
	readonly limit?: number
	/** Exact names forbidden at this definition site. */
	readonly refused?: readonly string[]
	/** Other scopes whose committed names may not collide with names defined here. */
	readonly distinct?: readonly string[]
	/** True when the holder container may not close while this site defined no names. */
	readonly required?: boolean
}

/**
 * Declares one identifier reference site inside a {@link ClosureBranch}.
 *
 * @example
 * ```ts
 * const reference: ClosureReference = { field: ['out'], scopes: ['steps'], limit: 16 }
 * ```
 */
export interface ClosureReference {
	/** Field path matching the string value referencing declared names. */
	readonly field: ClosureField
	/** Scope names whose committed identifiers form the admitted candidate set. */
	readonly scopes: readonly string[]
	/** Additional exact literal values admitted alongside `scopes`. */
	readonly literals?: readonly string[]
	/** Maximum candidate length in Unicode code points admitted at this site. */
	readonly limit?: number
}

/**
 * Declares one scope/definition/reference rule set selected by a {@link ClosureRule}.
 *
 * @example
 * ```ts
 * const branch: ClosureBranch = { scopes: [{ name: 'in' }], definitions: [], references: [] }
 * ```
 */
export interface ClosureBranch {
	/** Selector string values activating this branch; omitted when `selector` is absent. */
	readonly values?: readonly string[]
	/** Identifier scopes declared for this branch. */
	readonly scopes: readonly ClosureScope[]
	/** Definition sites active in this branch. */
	readonly definitions: readonly ClosureDefinition[]
	/** Reference sites active in this branch. */
	readonly references: readonly ClosureReference[]
}

/**
 * Declares branch-selectable identifier reference-closure rules enforced by `ClosureMask`.
 *
 * @example
 * ```ts
 * const rule: ClosureRule = { branches: [{ scopes: [{ name: 'in' }], definitions: [], references: [] }] }
 * ```
 */
export interface ClosureRule {
	/** Optional string field path selecting which branch activates once that string closes. */
	readonly selector?: ClosureField
	/** Rule branches evaluated for the JSON document. */
	readonly branches: readonly ClosureBranch[]
}

/**
 * Configures a `ClosureMask` wrapping an inner `MaskInterface` over a tokenizer and closure rule.
 *
 * @example
 * ```ts
 * const options: ClosureMaskOptions = { inner, tokenizer, rule }
 * ```
 */
export interface ClosureMaskOptions<TInner extends MaskState = MaskState> {
	/** Inner mask composed beneath closure enforcement (such as `SchemaMask`). */
	readonly inner: MaskInterface<TInner>
	/** Tokenizer supplying UTF-8 byte pieces and end-of-generation token ids. */
	readonly tokenizer: TokenizerInterface
	/** Declarative closure rule compiled at construction. */
	readonly rule: ClosureRule
	/** Optional vocabulary size bound; defaults to the logits length observed on the first mask call. */
	readonly vocabulary?: number
}

/**
 * Carries an immutable closure-mask decoding state produced by `ClosureMask.clear` and
 * `ClosureMask.advance`.
 *
 * @example
 * ```ts
 * const state = mask.clear()
 * state.phase // 'open'
 * ```
 */
export interface ClosureMaskState<TInner extends MaskState = MaskState> extends MaskState {
	/** Active tracker phase: `open` (enforced), `idle` (unmatched branch), or `spent` (backstop). */
	readonly phase: 'open' | 'idle' | 'spent'
	/** Inner mask state paired with this closure state. */
	readonly inner: TInner
	/** Zero-based active branch index once selected. */
	readonly branch?: number
	/** Active JSON container and scalar lexer frame stack. */
	readonly frames: ReadonlyArray<
		| {
				readonly phase: 'object'
				readonly stage: 'open' | 'key' | 'colon' | 'value' | 'after'
				readonly name?: string
				readonly count: number
		  }
		| {
				readonly phase: 'array'
				readonly stage: 'open' | 'value' | 'after'
				readonly count: number
		  }
		| {
				readonly phase: 'string'
				readonly role: 'plain' | 'selector' | 'definition' | 'reference'
				readonly index?: number
				readonly text: string
				readonly escape: 0 | 1 | 2 | 3 | 4 | 5
				readonly owed: number
		  }
		| { readonly phase: 'scalar' }
	>
	/** Committed identifier lists keyed by declared scope name. */
	readonly names: Readonly<Record<string, readonly string[]>>
	/** Staged `[scope, name]` pairs awaiting close of their enclosing range element. */
	readonly held: ReadonlyArray<readonly [scope: string, name: string]>
}

/**
 * Enforces dynamic identifier definition/reference closure on top of an inner `MaskInterface`.
 *
 * @example
 * ```ts
 * const mask = createClosureMask({ inner, tokenizer, rule })
 * const state = mask.clear()
 * mask.accepts(state) // false
 * ```
 */
export interface ClosureMaskInterface<TInner extends MaskState = MaskState> extends MaskInterface<
	ClosureMaskState<TInner>
> {
	/** Inner mask wrapped by this closure mask. */
	readonly inner: MaskInterface<TInner>
	/** Declarative closure rule enforced by this mask. */
	readonly rule: ClosureRule
	/**
	 * Checks whether `state` represents a complete valid document with no held names or unsatisfied
	 * required definitions.
	 *
	 * @param state - The closure mask state to inspect
	 * @returns True when end-of-generation is admitted; false otherwise
	 */
	accepts(state: ClosureMaskState<TInner>): boolean
	/**
	 * Returns the longest prefix of `inner.force(state.inner)` admitted by closure transitions, or
	 * undefined when none is admitted.
	 *
	 * @param state - The current closure mask state
	 * @returns Admitted forced token ids, or undefined
	 */
	force(state: ClosureMaskState<TInner>): readonly number[] | undefined
	/**
	 * Returns a packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for `state`,
	 * or delegates straight to `inner.bitset` when `phase` is `'idle'`.
	 *
	 * @param state - The current closure mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns Packed allowed-token bitset, or undefined when `idle` and `inner.bitset` returns undefined
	 */
	bitset(state: ClosureMaskState<TInner>, vocabulary: number): Uint32Array | undefined
}

/**
 * Carries an immutable prose decoding state produced by `ProseMask.clear` and `ProseMask.advance`, including optional in-brace string state, held brace depth, and streaming UTF-8 carry bytes.
 *
 * @example
 * ```ts
 * const state = mask.clear()
 * state.phase // 'owed'
 * ```
 */
export interface ProseMaskState extends MaskState {
	/** Holds the active prose transition phase, including bounded owed states and terminal `spent`. */
	readonly phase: 'owed' | 'owed1' | 'owed2' | 'open' | 'brace' | 'tick1' | 'tick2' | 'spent'
	/** Holds the exact count of unclosed `{` braces emitted in prose. */
	readonly depth: number
	/** True when the last visible emitted character was `"`; false otherwise. */
	readonly quoted: boolean
	/** Holds the bounded trailing text window inspected for repetition runs and periodic cycles. */
	readonly tail: string
	/** True when an unclosed `"` string literal is open inside the innermost `{` brace. */
	readonly string?: boolean
	/** Holds the count of `}` braces held while inside an unclosed quoted string at `depth > 0`. */
	readonly held?: number
	/** Holds up to three incomplete trailing UTF-8 bytes carried into the next token decode. */
	readonly carry?: readonly number[]
}

/**
 * Describes a repeated alphanumeric character run or periodic cycle detected in trailing text (`form: 'run' | 'cycle'`).
 *
 * @example
 * ```ts
 * const finding: RepetitionFinding = { form: 'run', onset: 10, period: 1, span: 24, preview: '0' }
 * ```
 */
export interface RepetitionFinding {
	/** Names whether a repeated alphanumeric character run or a periodic cycle matched. */
	readonly form: 'run' | 'cycle'
	/** Holds the character offset in the inspected text where the repetition starts. */
	readonly onset: number
	/** Holds `1` for `'run'`, or the repeating cycle period (`<= REPETITION_PERIOD_LIMIT`) for `'cycle'`. */
	readonly period: number
	/** Holds the total matched length in UTF-16 code units (`>= REPETITION_RUN_LIMIT` or `REPETITION_SPAN_LIMIT`). */
	readonly span: number
	/** Holds a short snippet of the repeating character or cycle text. */
	readonly preview: string
}

/**
 * Configures a `SchemaMask` over a compiled grammar and a tokenizer.
 *
 * @example
 * ```ts
 * const options: SchemaMaskOptions = { grammar: compileSchemaGrammar({ type: 'boolean' }), tokenizer }
 * ```
 */
export interface SchemaMaskOptions {
	/** Holds the compiled schema grammar enforcing valid JSON structure. */
	readonly grammar: SchemaGrammar
	/** Holds the tokenizer supplying each token's UTF-8 byte piece and end-of-generation ids. */
	readonly tokenizer: TokenizerInterface
	/** Holds an optional vocabulary size bound; defaults to the logits length observed on the first mask call. */
	readonly vocabulary?: number
	/** If `true`, `force` emits BPE-safe deterministic token runs; if `false`, `force` always returns `undefined` so every step samples from logits. Default: `true`. */
	readonly forced?: boolean
	/** If `true`, disallows structural JSON whitespace outside strings; if `false`, allows up to `SCHEMA_SPACE_LIMIT` bytes. Default: `false`. */
	readonly compact?: boolean
}

/**
 * Masks next-token logits in place against a constraint state machine and advances immutable
 * mask states token by token without tying generation to a specific constraint family.
 *
 * @example
 * ```ts
 * const state = mask.clear()
 * mask.mask(state, logits)
 * ```
 */
export interface MaskInterface<TState extends MaskState = MaskState> {
	/**
	 * Returns a fresh initial mask state for a generation call.
	 *
	 * @returns The initial immutable mask state
	 *
	 * @example
	 * ```ts
	 * const state = mask.clear()
	 * ```
	 */
	clear(): TState
	/**
	 * Masks disallowed token logits in place for the given mask state.
	 *
	 * @param state - The current mask state
	 * @param logits - Next-token logits modified in place
	 *
	 * @example
	 * ```ts
	 * mask.mask(state, logits)
	 * ```
	 */
	mask(state: TState, logits: Float32Array): void
	/**
	 * Advances a mask state by one emitted token id.
	 *
	 * @param state - The current mask state
	 * @param token - The emitted token id
	 * @returns The next immutable mask state
	 *
	 * @example
	 * ```ts
	 * const next = mask.advance(state, token)
	 * ```
	 */
	advance(state: TState, token: number): TState
	/**
	 * Returns a deterministic run of next token ids implied by the current mask state, or
	 * undefined when sampling must choose.
	 *
	 * @param state - The current mask state
	 * @returns Deterministic forced token ids, or undefined when multiple choices remain
	 *
	 * @example
	 * ```ts
	 * const forced = mask.force?.(state)
	 * ```
	 */
	force?(state: TState): readonly number[] | undefined
	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * `state` (bit `id` is `1` when token `id` is admitted), or undefined when unconstrained or
	 * unavailable so callers fall back to `mask`.
	 *
	 * @param state - The current mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined
	 *
	 * @example
	 * ```ts
	 * const words = mask.bitset?.(state, 32)
	 * ```
	 */
	bitset?(state: TState, vocabulary: number): Uint32Array | undefined
}

/**
 * Masks next-token logits in place against a compiled JSON Schema grammar and advances immutable
 * grammar states token by token.
 *
 * @example
 * ```ts
 * const mask = createSchemaMask({ grammar: compileSchemaGrammar({ type: 'boolean' }), tokenizer })
 * const state = mask.clear()
 * mask.mask(state, logits)
 * ```
 */
export interface SchemaMaskInterface extends MaskInterface<SchemaMaskState> {
	/** Holds the compiled schema grammar enforced by this mask. */
	readonly grammar: SchemaGrammar
	/** True if `force` emits BPE-safe deterministic token runs; false if forcing is disabled. */
	readonly forced: boolean
	/** True if structural JSON whitespace outside strings is disallowed; false otherwise. */
	readonly compact: boolean
	/**
	 * Checks whether the grammar state represents a complete valid JSON document.
	 *
	 * @param state - The grammar state to inspect
	 * @returns True if end-of-generation is admitted in this state; false otherwise
	 *
	 * @example
	 * ```ts
	 * mask.accepts(state) // false before root closes
	 * ```
	 */
	accepts(state: SchemaMaskState): boolean
	/**
	 * Returns BPE-safe deterministic forced token ids implied by the current grammar state, failing
	 * closed to `undefined` when `forced` is `false`, when a non-terminal run cannot be verified
	 * because the vocabulary is unindexed, or when an admitted vocabulary token merges across the
	 * forced boundary.
	 *
	 * @param state - The grammar state to inspect
	 * @returns BPE-safe deterministic forced token ids, or undefined when sampling must choose
	 *
	 * @example
	 * ```ts
	 * const forced = mask.force(state)
	 * ```
	 */
	force(state: SchemaMaskState): readonly number[] | undefined
	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * `state`, or undefined when empty.
	 *
	 * @param state - The current grammar state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined
	 *
	 * @example
	 * ```ts
	 * const words = mask.bitset(state, 32)
	 * ```
	 */
	bitset(state: SchemaMaskState, vocabulary: number): Uint32Array | undefined
}

/**
 * Carries an immutable delimiter-gated span mask decoding state produced by `SpanMask.clear` and
 * `SpanMask.advance`, discriminated by `phase`.
 *
 * @remarks
 * `free` counts the tokens drawn before `open` completes, and `matched` the ids of `open` the last of
 * them match. `concluding` forces the conclusion: `count` keeps the tokens drawn before it, without
 * the ids of `open` the model began, and `position` is the index in the conclusion of the next forced
 * id. `inner` runs the inner mask.
 *
 * @example
 * ```ts
 * const state: SpanMaskState = { key: 'free:0:0:1', accepted: false, free: true, phase: 'free', count: 0, matched: 0 }
 * ```
 */
export type SpanMaskState<TInner extends MaskState = MaskState> =
	| (MaskState & { readonly phase: 'free'; readonly count: number; readonly matched: number })
	| (MaskState & {
			readonly phase: 'concluding'
			readonly count: number
			readonly position: number
	  })
	| (MaskState & {
			readonly phase: 'inner'
			readonly count: number
			readonly matched: number
			readonly inner: TInner
	  })

/**
 * Configures a `SpanMask` over an inner mask, an opening delimiter token sequence, an optional
 * free-phase token limit with the token ids it forces, the ids the free phase refuses, and a repeat
 * policy.
 *
 * @example
 * ```ts
 * const options: SpanMaskOptions = { inner, open: [10], limit: 32, conclusion: [7, 8, 10], repeat: false }
 * ```
 */
export interface SpanMaskOptions<TInner extends MaskState = MaskState> {
	/** Holds the inner constraint mask activated once the `open` delimiter completes. */
	readonly inner: MaskInterface<TInner>
	/** Holds the non-empty token id sequence whose completion activates `inner`. */
	readonly open: readonly number[]
	/** Holds an optional non-negative safe integer bound on free-phase tokens before forcing `conclusion`. */
	readonly limit?: number
	/** Holds the token ids forced at `limit`, which contain `open` exactly once; refused without `limit`. Default: `open`. */
	readonly conclusion?: readonly number[]
	/** Holds the token ids refused during the free phase, none of them in `open`. Default: none. */
	readonly refused?: readonly number[]
	/** If `true`, resets back to the free phase when `inner` accepts; if `false`, remains in `inner`. Default: `false`. */
	readonly repeat?: boolean
}

/**
 * Configures an `AnswerMask` over a tokenizer and the token ids it refuses until the answer starts.
 *
 * @example
 * ```ts
 * const options: AnswerMaskOptions = { tokenizer, refused: tokenizer.ends }
 * ```
 */
export interface AnswerMaskOptions {
	/** Holds the tokenizer that decodes each drawn token. */
	readonly tokenizer: TokenizerInterface
	/** Holds the token ids refused until a token with visible text is drawn. */
	readonly refused: readonly number[]
}

/**
 * Configures a `ProseMask` over a tokenizer and the token ids it refuses until prose starts.
 *
 * @example
 * ```ts
 * const options: ProseMaskOptions = { tokenizer, refused: tokenizer.ends }
 * ```
 */
export interface ProseMaskOptions {
	/** Holds the tokenizer that decodes each drawn token. */
	readonly tokenizer: TokenizerInterface
	/** Holds the token ids refused until visible non-delimiter prose text is drawn. */
	readonly refused: readonly number[]
}

/**
 * Gates an inner `MaskInterface` behind a multi-token opening delimiter sequence, supporting
 * optional free-phase token limits and repeated spans.
 *
 * @example
 * ```ts
 * const mask = createSpanMask({ inner, open: [10] })
 * const state = mask.clear()
 * mask.force(state) // undefined while free
 * ```
 */
export interface SpanMaskInterface<TInner extends MaskState = MaskState> extends MaskInterface<
	SpanMaskState<TInner>
> {
	/** Holds the inner constraint mask activated once `open` completes. */
	readonly inner: MaskInterface<TInner>
	/** Holds the immutable non-empty delimiter token id sequence. */
	readonly open: readonly number[]
	/** Holds the maximum free-phase tokens admitted before forcing the conclusion, or undefined when unbounded. */
	readonly limit: number | undefined
	/** True if reaching an accepted inner state resets back to the free phase; false otherwise. */
	readonly repeat: boolean
	/**
	 * Returns deterministic forced token ids from the conclusion or the inner mask, or
	 * undefined when sampling must choose.
	 *
	 * @param state - The current span mask state
	 * @returns Deterministic forced token ids, or undefined when multiple choices remain
	 *
	 * @example
	 * ```ts
	 * const forced = mask.force(state)
	 * ```
	 */
	force(state: SpanMaskState<TInner>): readonly number[] | undefined
	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * `state` when forcing the conclusion, refusing the `refused` ids while free, or delegating to
	 * `inner.bitset`, or undefined while unconstrained or when `inner` provides none.
	 *
	 * @param state - The current span mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined
	 *
	 * @example
	 * ```ts
	 * const words = mask.bitset(state, 32)
	 * ```
	 */
	bitset(state: SpanMaskState<TInner>, vocabulary: number): Uint32Array | undefined
}

/**
 * Describes one attention or delta mixer layer's byte range inside a `BatchWindow` GPU buffer bank.
 *
 * @example
 * ```ts
 * const slice: BatchWindowSlice = { buffer, offset: 0, size: 4096 }
 * ```
 */
export interface BatchWindowSlice {
	/** Holds the GPU buffer backing this layer's slice. */
	readonly buffer: GPUBuffer
	/** Holds the aligned byte offset of this slice within `buffer`. */
	readonly offset: number
	/** Holds the byte length allocated to this layer's slice. */
	readonly size: number
}

/**
 * Describes one resident window of contiguous batch cache slots allocated across banked GPU buffers.
 *
 * @example
 * ```ts
 * const window: BatchWindow = { slots: 8, buffers: [buffer], layers: [{ buffer, offset: 0, size: 4096 }] }
 * ```
 */
export interface BatchWindow {
	/** Holds the number of batch sequence slots in this window. */
	readonly slots: number
	/** Holds the GPU buffers allocated for this window's layer banks. */
	readonly buffers: readonly GPUBuffer[]
	/** Holds the per-mixer layer slices referencing `buffers` in layer rank order. */
	readonly layers: readonly BatchWindowSlice[]
}

/**
 * Carries one physical attention KV page storing `block` token rows across every attention block
 * in the configured cache format (`F32`, `F16`, or `Q8_0`).
 *
 * @example
 * ```ts
 * const page: BatchPage = { id: 0, format: 'F32', block: 16, buffer: new ArrayBuffer(64), stride: 4 }
 * ```
 */
export interface BatchPage {
	/** Holds the unique physical page identifier inside the paged KV arena. */
	readonly id: number
	/** Holds the attention KV element format stored in this page. */
	readonly format: CacheFormat
	/** Holds the number of token rows per page. */
	readonly block: number
	/** Holds the byte buffer storing packed keys and values for every attention block in this page. */
	readonly buffer: ArrayBuffer
	/** Holds the byte length of one layer's key or value row in `buffer`. */
	readonly stride: number
}

/**
 * Describes one sequence's ragged slice packed into a coalesced batch iteration.
 *
 * @example
 * ```ts
 * const span: BatchSpan = { entries: [1, 2], past: 0, positions: [[0, 0, 0], [1, 1, 1]], pages: [], readout: true }
 * ```
 */
export interface BatchSpan {
	/** Holds the contiguous row slice of token ids or image embeddings processed in this iteration. */
	readonly entries: readonly SequenceEntry[]
	/** Holds the number of cached sequence rows preceding `entries`. */
	readonly past: number
	/** Holds the rotary position for each row in `entries`. */
	readonly positions: readonly RotaryPosition[]
	/** Holds the ordered physical KV pages covering positions `0` through `past + rows - 1`. */
	readonly pages: readonly BatchPage[]
	/** Holds the sequence's exclusive mutable `DeltaState` slot on hybrid architectures, if any. */
	readonly delta?: DeltaState
	/** True if the forward computes and returns next-token logits for this span's last row; false otherwise. */
	readonly readout: boolean
	/** If `true`, writes updated KV pages and hybrid `DeltaState` back to host `pages` and `delta`; if `false`, a device-resident forward can leave them on device without host writeback. Default: `true`. */
	readonly writeback?: boolean
	/** Holds the optional device top-k candidate count (`1` to `PASS_SELECT_LIMIT`) honored when `readout` is true; when honored, `BatchResult.logits` holds an empty `Float32Array(0)` placeholder at that readout position and results arrive in `BatchResult.selections`. */
	readonly selection?: number
	/** Holds an optional allowed-token bitset of at least `Math.ceil(vocabulary / 32)` 32-bit words applied before device-side `selection` when `readout` and `selection` are set. */
	readonly bitset?: Uint32Array
}

/**
 * Describes one coalesced ragged batch iteration submitted to a batch-capable forward seam.
 *
 * @example
 * ```ts
 * const command: BatchCommand = { spans: [], check: () => undefined }
 * ```
 */
export interface BatchCommand {
	/** Holds the ordered sequence spans packed into contiguous activation rows for this iteration. */
	readonly spans: readonly BatchSpan[]
	/** Throws when the batch iteration must stop for an abort or teardown. */
	readonly check: () => void
}

/**
 * Carries the next-token logits and optional device top-k selections produced by one coalesced
 * batch iteration.
 *
 * @example
 * ```ts
 * const result: BatchResult = { logits: [new Float32Array(264)] }
 * ```
 */
export interface BatchResult {
	/** Holds `[vocabulary]` logits for each readout span without an active `selection`, or an empty `Float32Array(0)` placeholder where `selections` carries the device-selected candidates. */
	readonly logits: ReadonlyArray<Float32Array<ArrayBuffer>>
	/** Holds optional device top-k selections aligned 1-to-1 with readout spans when any readout span requested `selection`. */
	readonly selections?: ReadonlyArray<SelectResult | undefined>
}

/**
 * Extends `ForwardInterface` with coalesced ragged iteration execution over paged attention KV
 * blocks and exclusive per-slot delta states.
 *
 * @example
 * ```ts
 * const result = await forward.batch({ spans, check: () => undefined })
 * result.logits.length // readout span count
 * ```
 */
export interface BatchForwardInterface extends ForwardInterface {
	/**
	 * Executes one coalesced ragged iteration over packed request spans and returns next-token
	 * logits for each span requesting readout.
	 *
	 * @param command - The packed ragged spans and stop check
	 * @returns The readout logits per requesting span, in span order
	 */
	batch(command: BatchCommand): Promise<BatchResult>
}

/**
 * Names the rung a forward worker runs its forward on, one of the `FORWARD_RUNTIMES` members.
 *
 * @remarks
 * `'graphics'` runs the WebGPU graphics half; `'kernel'` runs the CPU kernel half, over a thread
 * host where the host is cross-origin isolated and over a serial executor otherwise. A setup that
 * names no rung lets the worker derive it from the host.
 *
 * @example
 * ```ts
 * const runtime: ForwardRuntime = 'kernel'
 * ```
 */
export type ForwardRuntime = (typeof FORWARD_RUNTIMES)[number]

/**
 * Names the outcome a forward worker's reply carries, one of the `FORWARD_OUTCOMES` members.
 *
 * @example
 * ```ts
 * const outcome: ForwardOutcome = 'value'
 * ```
 */
export type ForwardOutcome = (typeof FORWARD_OUTCOMES)[number]

/**
 * Abstracts the message channel end a port forward and its forward worker talk over: a dedicated
 * `Worker`, a worker's global scope, or a `MessagePort`.
 *
 * @remarks
 * Both sides call `addEventListener('message', …)` and then `start?.()`, and call `close?.()` on
 * teardown. `type` mirrors the DOM signature; the port carries no other event.
 *
 * @example
 * ```ts
 * const port: ForwardPort = new MessageChannel().port1
 * ```
 */
export interface ForwardPort {
	/** Posts a message, transferring the listed buffers. */
	postMessage(message: unknown, transfer?: Transferable[]): void
	/** Registers a listener for the port's incoming messages. */
	addEventListener(type: 'message', listener: (event: MessageEvent) => void): void
	/** Removes a listener the port holds, where the port supports it. */
	removeEventListener?(type: 'message', listener: (event: MessageEvent) => void): void
	/** Starts the delivery of queued messages, where the port queues them. */
	start?(): void
	/** Closes the port, where the port closes. */
	close?(): void
}

/**
 * Carries a failure a forward worker reports in place of a value: an infer error's code, message,
 * and context.
 *
 * @remarks
 * The calling side rebuilds it as an `InferError` with the same code, message, and context. A
 * thrown value that is no infer error crosses with the `THREAD` code and its message. A setup
 * failure posts the same record as a call failure, so the `HOST` and `DEVICE` codes survive the
 * crossing.
 *
 * @example
 * ```ts
 * const fault: ForwardFault = { code: 'DESTROYED', message: 'The forward has been destroyed.' }
 * ```
 */
export interface ForwardFault {
	/** Holds the failure's code. */
	readonly code: InferErrorCode
	/** Holds the failure's message. */
	readonly message: string
	/** Holds the failure's structured context, where it carried one. */
	readonly context?: InferErrorContext
}

/**
 * Carries the first message a port forward posts its forward worker: the context and weights, the
 * rung, the kernel host's options, the stop slot, the initial adapter and patch, and the graphics
 * rung's device options.
 *
 * @remarks
 * `context` carries the kernel mode, the architecture, the limit, and the compiled module. Over a
 * shared memory it carries the memory itself, so the worker's kernels read and write the bytes the
 * calling side holds. Over an unshared memory it leaves `memory` out, which a structured clone
 * refuses, and `bytes` carries the base's weight bytes sliced from it, transferred, with `offset`
 * the byte offset they start at; the worker then allocates its own memory. `weights` locates the
 * base's weights in that memory.
 *
 * `runtime` forces a rung; absent, the worker derives it from the host. `host` sizes the thread
 * host of the threaded kernel rung. `stop` is the shared stop slot the worker's `check` reads,
 * absent where no shared memory exists. `adapter` and `patch` are plain descriptors loaded at
 * start. `adapters` bounds the pooled adapter entries kept resident on the graphics rung and the
 * worker (Default: 1). `budget` bounds pooled adapter VRAM bytes on the graphics rung. `bindings`
 * bounds worker-side batch page and delta cache slots retained across adapter swaps (Default: 1).
 * `request`, `limits`, `features`, and `languages` configure the graphics rung's device, and
 * `chunk` and `taper` bound its passes, as `GraphicsForwardOptions` holds them.
 *
 * @example
 * ```ts
 * const setup: ForwardSetup = { context, weights, host: { size: 8 }, stop: new SharedArrayBuffer(4) }
 * ```
 */
export interface ForwardSetup {
	/** Holds the context the worker's forward runs over, its memory left out where it is unshared. */
	readonly context: Omit<ExecutorContext, 'memory'> & { readonly memory?: WebAssembly.Memory }
	/** Holds where the base's weights sit in the memory. */
	readonly weights: WeightLayout
	/** Holds the base's weight bytes, transferred, where the memory is unshared. */
	readonly bytes?: Uint8Array<ArrayBuffer>
	/** Holds the byte offset in the memory where `bytes` start. */
	readonly offset?: number
	/** Holds the rung the worker runs its forward on. */
	readonly runtime?: ForwardRuntime
	/** Holds the options of the thread host the threaded kernel rung starts. */
	readonly host?: ThreadHostOptions
	/** Holds the optional initial LoRA adapter descriptor loaded when the worker starts. */
	readonly adapter?: AdapterOptions
	/** Holds the optional initial section patch descriptor loaded when the worker starts. */
	readonly patch?: SectionOptions
	/** Holds the shared stop slot the worker's `check` reads. */
	readonly stop?: SharedArrayBuffer
	/** Holds the WebGPU adapter request of the graphics rung. */
	readonly request?: GPURequestAdapterOptions
	/** Holds the device limits the graphics rung requests. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds the most rows one pass of the graphics rung's `predict` runs. */
	readonly chunk?: number
	/** Holds the row at which a pass of the graphics rung runs half of `chunk` rows. */
	readonly taper?: number
	/** Holds an optional per-bank byte ceiling for multi-bank weight layouts of the graphics rung. */
	readonly cap?: number
	/** Holds the single-sequence GPU attention KV cache format of the graphics rung. */
	readonly cache?: CacheFormat
	/** Holds the maximum adapter `GPUBuffer` entries kept resident in VRAM by the graphics rung. Default: 1. */
	readonly adapters?: number
	/** Holds the maximum VRAM bytes across pooled adapter buffers on the graphics rung. */
	readonly budget?: number
	/** Holds the maximum binding cache slots retained across adapter swaps on the worker. Default: 1. */
	readonly bindings?: number
	/** Holds optional shader feature overrides of the graphics rung. */
	readonly features?: Partial<ShaderFeatures>
	/** Holds optional WGSL language extensions of the graphics rung, as a list a clone carries. */
	readonly languages?: readonly string[]
}

/**
 * Carries one worker-hosted `batch` iteration's logits, packed attention cache page rows, updated
 * delta states, and evicted delta slots back to a port forward.
 *
 * @remarks
 * `evictedDeltas` lists the delta slots the worker evicted in its page-eviction pass, those no
 * active span names; the port forward forgets each before its next call.
 *
 * @example
 * ```ts
 * const value: ForwardBatchValue = { logits: [], pages: [], deltas: [], evictedDeltas: [] }
 * ```
 */
export interface ForwardBatchValue extends BatchResult {
	/** Holds packed appended cache row bytes per span, empty where no attention block exists. */
	readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
	/** Holds updated delta window and matrix slices per span, `undefined` for a non-hybrid span. */
	readonly deltas: ReadonlyArray<DeltaState | undefined>
	/** Holds the ids of the delta slots the worker evicted. */
	readonly evictedDeltas: readonly number[]
}

/**
 * Carries an `adapt` request's input across the worker boundary: an empty record to clear the
 * active adapter, a `{ digest, scale }` rescale transferring zero weight bytes where the worker
 * holds that adapter, or `{ adapter, scale? }` carrying a full `AdapterOptions` descriptor.
 *
 * @example
 * ```ts
 * const rescale: ForwardAdaptInput = { digest: 'a'.repeat(64), scale: 0.5 }
 * ```
 */
export type ForwardAdaptInput =
	| Readonly<Record<string, never>>
	| { readonly digest: Digest; readonly scale: number }
	| { readonly adapter: AdapterOptions; readonly scale?: number }

/**
 * Carries a `section` request's input across the worker boundary: an empty record to clear the
 * active patch, or `{ patch }` carrying a full `SectionOptions` descriptor.
 *
 * @example
 * ```ts
 * const clear: ForwardSectionInput = {}
 * ```
 */
export type ForwardSectionInput =
	| Readonly<Record<string, never>>
	| { readonly patch: SectionOptions }

/**
 * Names a command a port forward sends its forward worker: a seam operation, `abort`, or
 * `destroy`.
 *
 * @example
 * ```ts
 * const command: ForwardCommand = 'verify'
 * ```
 */
export type ForwardCommand =
	| 'embed'
	| 'predict'
	| 'select'
	| 'advance'
	| 'verify'
	| 'prefill'
	| 'restore'
	| 'save'
	| 'load'
	| 'shift'
	| 'adapt'
	| 'evict'
	| 'section'
	| 'score'
	| 'prefixes'
	| 'batch'
	| 'abort'
	| 'destroy'

/**
 * Carries a compact packed `Q8_0` or `F16` attention KV cache without `Float32Array` materialization.
 *
 * @example
 * ```ts
 * const buffer = new ArrayBuffer(2 * 2 * 4 * 68)
 * const carrier: PackedCacheCarrier = { layout: 'contiguous', format: 'Q8_0', rows: 4, layers: 2, span: 64, stride: 68, buffer }
 * ```
 */
export type PackedCacheCarrier =
	| {
			/** Names the contiguous layer-major buffer layout emitted by `GraphicsForward.save`. */
			readonly layout: 'contiguous'
			/** Names the packed attention KV cache format (`'F16'` or `'Q8_0'`). */
			readonly format: CacheFormat
			/** Holds the number of cache rows the carrier holds. */
			readonly rows: number
			/** Holds the number of attention layers stored in `buffer`. */
			readonly layers: number
			/** Holds the flattened KV width per row (`groups * head`). */
			readonly span: number
			/** Holds the byte stride per packed KV row. */
			readonly stride: number
			/** Holds the raw packed bytes across all attention layers (`layers * 2 * rows * stride`). */
			readonly buffer: ArrayBuffer
	  }
	| {
			/** Names the paged block layout emitted by `Backbone` packed storage. */
			readonly layout: 'pages'
			/** Names the packed attention KV cache format (`'F16'` or `'Q8_0'`). */
			readonly format: CacheFormat
			/** Holds the number of cache rows the carrier holds. */
			readonly rows: number
			/** Holds the number of attention layers stored across `pages`. */
			readonly layers: number
			/** Holds the flattened KV width per row (`groups * head`). */
			readonly span: number
			/** Holds the byte stride per packed KV row. */
			readonly stride: number
			/** Holds the packed pages covering `[0, rows)` in `BATCH_BLOCK`-row slices. */
			readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
	  }

/**
 * Carries a compact packed `Q8_0` or `F16` attention KV cache across a worker message port without
 * materializing `Float32Array` key or value arrays.
 *
 * @remarks
 * Validated by `isPackedCacheWire`, which requires `format` to be `'F16'` or `'Q8_0'`, positive
 * safe-integer dimensions, a row `stride` at least the format's packed row width, a safe-integer
 * total byte count, and attached backing buffers matching the layout (`'contiguous'` or `'pages'`).
 *
 * @example
 * ```ts
 * const buffer = new ArrayBuffer(2 * 2 * 4 * 68)
 * const contiguous: PackedCacheWire = { packed: true, layout: 'contiguous', format: 'Q8_0', rows: 4, layers: 2, span: 64, stride: 68, buffer }
 * const paged: PackedCacheWire = { packed: true, layout: 'pages', format: 'Q8_0', rows: 4, layers: 2, span: 64, stride: 68, pages: [new Uint8Array(buffer)] }
 * ```
 */
export type PackedCacheWire =
	| {
			/** Marks this value as a compact packed cache wire carrier. */
			readonly packed: true
			/** Names the contiguous layer-major buffer layout emitted by `GraphicsForward.save`. */
			readonly layout: 'contiguous'
			/** Names the packed attention KV cache format (`'F16'` or `'Q8_0'`). */
			readonly format: CacheFormat
			/** Holds the number of cache rows the carrier holds. */
			readonly rows: number
			/** Holds the number of attention layers stored in `buffer`. */
			readonly layers: number
			/** Holds the flattened KV width per row (`groups * head`). */
			readonly span: number
			/** Holds the byte stride per packed KV row. */
			readonly stride: number
			/** Holds the raw packed bytes across all attention layers (`layers * 2 * rows * stride`). */
			readonly buffer: ArrayBuffer
			/** Holds the delta blocks' state after those rows, where the base has delta blocks. */
			readonly delta?: DeltaState
	  }
	| {
			/** Marks this value as a compact packed cache wire carrier. */
			readonly packed: true
			/** Names the paged block layout emitted by `Backbone` packed storage. */
			readonly layout: 'pages'
			/** Names the packed attention KV cache format (`'F16'` or `'Q8_0'`). */
			readonly format: CacheFormat
			/** Holds the number of cache rows the carrier holds. */
			readonly rows: number
			/** Holds the number of attention layers stored across `pages`. */
			readonly layers: number
			/** Holds the flattened KV width per row (`groups * head`). */
			readonly span: number
			/** Holds the byte stride per packed KV row. */
			readonly stride: number
			/** Holds the packed pages covering `[0, rows)` in `BATCH_BLOCK`-row slices. */
			readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
			/** Holds the delta blocks' state after those rows, where the base has delta blocks. */
			readonly delta?: DeltaState
	  }

/**
 * Names the result of any command a forward worker answers with a value, on either rung.
 *
 * @example
 * ```ts
 * const value: ForwardValue = Float32Array.of(1, 2)
 * ```
 */
export type ForwardValue =
	| Float32Array<ArrayBuffer>
	| SelectResult
	| AdvanceResult
	| RoundResult
	| PrefillResult
	| CacheState
	| PackedCacheWire
	| ScoreResult
	| ForwardBatchValue

/**
 * Carries one request a port forward posts its forward worker: its id, its command, the request an
 * `abort` targets, and the command's input.
 *
 * @remarks
 * `id` is a positive integer, one more than the forward's last request's, and every reply to the
 * request carries it. `target` names the id of the request an `abort` stops. `input` is the seam
 * command with its `check` left out, which the worker narrows by `command`.
 *
 * @example
 * ```ts
 * const request: ForwardRequest = { id: 3, command: 'save', input: { rows: 12 } }
 * ```
 */
export interface ForwardRequest {
	/** Holds the request's id. */
	readonly id: number
	/** Names the command the worker runs. */
	readonly command: ForwardCommand
	/** Holds the id of the request an `abort` stops. */
	readonly target?: number
	/** Holds the command's input. */
	readonly input?: unknown
}

/**
 * Carries a forward worker's answer to a request: the command's value.
 *
 * @remarks
 * `value` is absent for `restore`, `load`, `shift`, `adapt`, `evict`, `section`, and `destroy`, and
 * is the command's result for the others, its arrays transferred rather than copied; the calling
 * side narrows it by the command the request named.
 *
 * @example
 * ```ts
 * const reply: ForwardValueReply = { id: 3, outcome: 'value', value: logits }
 * ```
 */
export interface ForwardValueReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'value'
	/** Holds the command's result, where it returns one. */
	readonly value?: ForwardValue
}

/**
 * Carries a forward worker's answer to a request that failed: the failure.
 *
 * @example
 * ```ts
 * const reply: ForwardFaultReply = { id: 3, outcome: 'fault', error: { code: 'ARGUMENT', message } }
 * ```
 */
export interface ForwardFaultReply {
	/** Holds the id of the request it answers. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'fault'
	/** Holds the failure. */
	readonly error: ForwardFault
}

/**
 * Carries a forward worker's report that a request's forward reached a block or finished a pass:
 * the calling side runs the request's `check` on it.
 *
 * @remarks
 * It settles nothing; the request's value or fault reply follows.
 *
 * @example
 * ```ts
 * const reply: ForwardProgressReply = { id: 3, outcome: 'block' }
 * ```
 */
export interface ForwardProgressReply {
	/** Holds the id of the request whose forward progressed. */
	readonly id: number
	/** Names the reply's outcome. */
	readonly outcome: 'block' | 'pass'
}

/**
 * Carries one reply a forward worker posts: a request's value, its fault, or its progress.
 *
 * @example
 * ```ts
 * const reply: ForwardReply = { id: 3, outcome: 'pass' }
 * ```
 */
export type ForwardReply = ForwardValueReply | ForwardFaultReply | ForwardProgressReply

/**
 * Carries one request a port forward has in flight: its stop check, the controller that records
 * the check's first throw, and the resolvers of its settling reply.
 *
 * @remarks
 * The forward keeps one per request in a registry keyed by the request's id, from the request's
 * post until its value or fault reply arrives, the worker fails, or the forward is destroyed.
 * `stop` aborts with the error `check` threw on a progress reply, and the request rejects with that
 * error when its settling reply arrives.
 *
 * @example
 * ```ts
 * const call: ForwardCall = { check, stop: new AbortController(), reply: Promise.withResolvers() }
 * ```
 */
export interface ForwardCall {
	/** Throws when the request's forward must stop: the caller's abort and destroy check. */
	readonly check: () => void
	/** Records the first error `check` threw on a progress reply. */
	readonly stop: AbortController
	/** Holds the resolvers of the request's value or fault reply. */
	readonly reply: PromiseWithResolvers<ForwardValueReply | ForwardFaultReply>
}

/**
 * Configures a port forward over a started forward worker: the port, the context, the digests of
 * the initial adapter and patch, the stop slot, the worker's failure signal, its termination, and
 * the bound of its destroy.
 *
 * @remarks
 * `port` is the channel end the worker answers on. `context` is the calling side's context.
 * `adapter` and `patch` hold the digests of the descriptors the setup carried, and `members` lists
 * the initial composed adapter's member digests so `evict` stays synchronized with the worker.
 * `adapters` bounds pooled adapter digests tracked across swaps without re-transferring weights
 * (Default: 1). `bindings` bounds worker-side batch page and delta cache slots retained across
 * adapter swaps (Default: 1). `stop` is the one-slot buffer the setup carried,
 * `Int32Array.BYTES_PER_ELEMENT` bytes; the forward stores a request's id there when that request's
 * `check` throws. `signal` aborts with the worker's failure, and every call in flight rejects with
 * its reason. `terminate` ends the worker when the forward is destroyed. `timeout` is the longest
 * wait, in milliseconds, for the worker's reply to a destroy before the forward ends it, a positive
 * integer up to `MAX_TIMEOUT_MS`. Default: `THREAD_TIMEOUT`.
 *
 * @example
 * ```ts
 * const options: PortForwardOptions = { port: worker, context, terminate: () => worker.terminate() }
 * ```
 */
export interface PortForwardOptions {
	/** Holds the channel end the worker answers on. */
	readonly port: ForwardPort
	/** Holds the calling side's context. */
	readonly context: ExecutorContext
	/** Holds the digest of the initial adapter the setup carried. */
	readonly adapter?: Digest
	/** Holds the member digests of the initial composed adapter the setup carried. */
	readonly members?: readonly string[]
	/** Holds the digest of the initial section patch the setup carried. */
	readonly patch?: Digest
	/** Holds the maximum pooled adapter digests tracked across swaps without re-transferring weights. Default: 1. */
	readonly adapters?: number
	/** Holds the maximum binding cache slots retained across adapter swaps on the worker. Default: 1. */
	readonly bindings?: number
	/** Holds the shared stop slot the worker reads. */
	readonly stop?: SharedArrayBuffer
	/** Aborts with the worker's failure; every call in flight rejects with its reason. */
	readonly signal?: AbortSignal
	/** Ends the worker when the forward is destroyed. */
	readonly terminate?: () => void | Promise<void>
	/** Holds the bound of the worker's destroy, in milliseconds. */
	readonly timeout?: number
}

/**
 * Configures a forward worker: the port it answers on and the factory of the thread host its
 * threaded kernel rung starts.
 *
 * @remarks
 * `host` creates the thread host from the setup's `host` options, so each environment plugs in its
 * own host without the core importing it. Default: none, and the kernel rung runs over a serial
 * executor.
 *
 * @example
 * ```ts
 * const options: ForwardWorkerOptions = { port: self, host: createWebThreadHost }
 * ```
 */
export interface ForwardWorkerOptions {
	/** Holds the channel end the worker answers on. */
	readonly port: ForwardPort
	/** Holds the factory of the thread host the threaded kernel rung starts. */
	readonly host?: (options?: ThreadHostOptions) => ThreadHostInterface
}

/**
 * Serves a `PortForward`'s requests on the far side of a message port: the worker side of the
 * forward seam, which owns the forward, its executor, and its device.
 *
 * @example
 * ```ts
 * const worker: ForwardWorkerInterface = createForwardWorker({ port: self, host: createWebThreadHost })
 * await worker.destroy()
 * ```
 */
export interface ForwardWorkerInterface {
	/**
	 * Destroys the forward, its executor, and its device, stops listening, and closes the port; a
	 * second call does nothing.
	 */
	destroy(): Promise<void>
}

/**
 * Carries live queue, slot, paged KV arena, prefix cache, and epoch telemetry from a continuous
 * batch scheduler.
 *
 * @example
 * ```ts
 * const snapshot: BatchStats = scheduler.stats()
 * snapshot.active <= snapshot.slots // true
 * ```
 */
export interface BatchStats {
	/** Holds the number of admitted requests waiting behind full active slots or an adapter fence. */
	readonly queued: number
	/** Holds the number of active concurrent request slots. */
	readonly active: number
	/** Holds the maximum concurrent slot capacity. */
	readonly slots: number
	/** Holds the number of allocated live physical KV pages. */
	readonly pages: number
	/** Holds the number of tokens stored per physical KV page. */
	readonly capacity: number
	/** Holds the cumulative count of prefix cache token hits. */
	readonly hits: number
	/** Holds the cumulative count of prefix cache misses. */
	readonly misses: number
	/** Holds the number of cached radix prefix nodes. */
	readonly prefixes: number
	/** Holds the monotonically increasing adapter epoch counter. */
	readonly epoch: number
	/** Holds the total resident bytes across live paged KV buffers, delta slots, and prefix snapshots. */
	readonly bytes: number
}

/**
 * Names the events a continuous batch scheduler emits, each to its listener's arguments.
 *
 * @remarks
 * `token` reports each generated token before its request receives it; its `forced` is `true` for a
 * token the mask forced and `false` for one the model drew. The ids a mask forces before a request's
 * prompt is read are reported after the step that reads the last prompt row, or at the end of a
 * reply that runs no step.
 * `metric` reports the duration of a step that ran decode rows: `gap` for a decode-only step and
 * `stall` for a step that also ran prefill rows. With no `metric` listener attached, a step reads
 * no clock.
 *
 * @example
 * ```ts
 * const on: EmitterHooks<BatchEventMap> = { step: (rows, active) => void [rows, active] }
 * ```
 */
export type BatchEventMap = {
	readonly step: readonly [rows: number, active: number]
	readonly token: readonly [slot: number, token: number, forced: boolean]
	readonly adapt: readonly [epoch: number, digest: Digest | undefined]
	readonly evict: readonly [prefixes: number]
	readonly metric: readonly [name: InferMetricName, value: number]
}

/**
 * Configures an iteration-level continuous batch scheduler over a batch-capable forward seam.
 *
 * @remarks
 * `forward` runs coalesced ragged `batch` iterations and is owned by the scheduler on `destroy`.
 * `slots` caps concurrent active sequences (default `BATCH_SLOTS`). `block` sets tokens per paged
 * attention KV block (default `BATCH_BLOCK`). `chunk` caps total packed rows `M = B_dec + rows_prefill`
 * per iteration (default `BATCH_CHUNK`). `cache` selects attention KV storage format (`'F32'`,
 * `'F16'`, or `'Q8_0'`; default `'F32'`), keeping live hybrid `#deltaPool` slots strictly `'F32'`
 * while narrowing resting `'F16'`/`'Q8_0'` prefix snapshots once to `'F16'` with `'F32'` fallback
 * on out-of-range values. `prefixes` caps LRU `DeltaState` prefix boundary snapshots (default
 * `BATCH_PREFIXES`).
 *
 * @example
 * ```ts
 * const options: BatchSchedulerOptions = { forward, tokenizer, architecture, digest, slots: 8 }
 * ```
 */
export interface BatchSchedulerOptions {
	/** Holds the batch-capable forward seam owned by the scheduler. */
	readonly forward: BatchForwardInterface
	/** Holds the tokenizer matching the base model. */
	readonly tokenizer: TokenizerInterface
	/** Holds the decoder architecture shape. */
	readonly architecture: Architecture
	/** Holds the 64-character lowercase SHA-256 digest of the bound base file. */
	readonly digest: Digest
	/** Holds the maximum sequence length per request. Default: `BACKBONE_LIMIT`. */
	readonly limit?: number
	/** Holds the maximum concurrent active slots. Default: `BATCH_SLOTS`. */
	readonly slots?: number
	/** Holds the number of tokens per paged attention KV block. Default: `BATCH_BLOCK`. */
	readonly block?: number
	/** Holds the maximum packed rows per coalesced iteration. Default: `BATCH_CHUNK`. */
	readonly chunk?: number
	/** Holds the attention KV cache storage format. Default: `'F32'`. */
	readonly cache?: CacheFormat
	/** Holds the maximum cached hybrid `DeltaState` prefix snapshots. Default: `BATCH_PREFIXES`. */
	readonly prefixes?: number
	/** Holds the maximum distinct adapter bindings whose prefix subtrees stay cached across `adapt()` calls. Default: `1`. */
	readonly bindings?: number
	/** Holds the initial LoRA adapter already bound to `forward`, if any. */
	readonly adapter?: AdapterInterface
	/** Holds the event hooks registered on the scheduler's emitter. */
	readonly on?: EmitterHooks<BatchEventMap>
	/** Holds the error handler for throwing event listeners. */
	readonly error?: EmitterErrorHandler
}

/**
 * Runs iteration-level continuous batching with paged attention KV blocks, exclusive per-slot
 * hybrid delta states, LRU radix prefix caching, and epoch-fenced adapter swaps.
 *
 * @example
 * ```ts
 * const scheduler = createBatchScheduler({ forward, tokenizer, architecture, digest })
 * const logits = await scheduler.predict([1, 2, 3])
 * await scheduler.destroy()
 * ```
 */
export interface BatchSchedulerInterface {
	/** Holds the decoder architecture shape. */
	readonly architecture: Architecture
	/** Holds the bound base file's SHA-256 digest. */
	readonly digest: Digest
	/** Holds the tokenizer bound to the base model. */
	readonly tokenizer: TokenizerInterface
	/** Holds the maximum sequence rows admitted per request. */
	readonly limit: number
	/** Holds the active LoRA adapter, or undefined when unadapted. */
	readonly adapter: AdapterInterface | undefined
	/** Holds the scheduler's typed event emitter. */
	readonly emitter: EmitterInterface<BatchEventMap>
	/**
	 * Executes one coalesced iteration over active decode and chunked prefill requests, returning
	 * the total packed token rows `M` processed (`0` when idle).
	 *
	 * @param signal - Cancels the iteration; rejects with the `ABORT` code
	 * @returns The total packed row count processed in this iteration
	 */
	step(signal?: AbortSignal): Promise<number>
	/**
	 * Generates token ids after a prompt through continuous batched iterations.
	 *
	 * @param sequence - Prompt token ids and optional image embeddings
	 * @param options - Optional sampler and new-token cap
	 * @param signal - Cancels this request without disturbing sibling slots
	 * @returns An async generator yielding drawn token ids and settling with `GenerationResult`
	 */
	generate(
		sequence: readonly SequenceEntry[],
		options?: GenerationOptions,
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult>
	/**
	 * Predicts next-token logits for a sequence through continuous batching and prefix caching.
	 *
	 * @param sequence - Token ids and optional image embeddings
	 * @param signal - Cancels this request without disturbing sibling slots
	 * @returns A fresh `[vocabulary]` logit array
	 */
	predict(
		sequence: readonly SequenceEntry[],
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>>
	/**
	 * Evaluates teacher-forced cross-entropy loss and per-position log-probabilities over a sequence.
	 *
	 * @param sequence - Token ids and optional prompt image embeddings
	 * @param options - Optional prompt boundary and abort signal
	 * @returns Mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	score(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult>
	/**
	 * Computes packed `[tokens.length, architecture.dimension]` mean-pooled prefix embeddings in one pass.
	 *
	 * @param tokens - Token ids, from 1 to `limit`
	 * @param options - Optional layer depth and abort signal
	 * @returns Packed prefix embeddings
	 */
	prefixes(
		tokens: Uint32Array | readonly number[],
		options?: PrefixInput,
	): Promise<Float32Array<ArrayBuffer>>
	/**
	 * Drains the active adapter epoch behind a fence, switches or clears the active LoRA adapter,
	 * and clears the prefix cache whenever `(adapter?.digest, scale)` changes.
	 *
	 * @param adapter - The LoRA adapter to bind, or undefined to clear
	 * @param options - Optional scale override and abort signal
	 */
	adapt(adapter?: AdapterInterface, options?: AdaptOptions): Promise<void>
	/**
	 * Drops the adapter weights the scheduler's forward keeps resident for the named digests, between
	 * iterations and without draining the active epoch.
	 *
	 * @remarks
	 * Matches digests as `ForwardInterface.evict` states, and changes no active binding. Resolves
	 * without work over a forward that leaves `evict` out, and rejects with the `DESTROYED` code after
	 * `destroy`.
	 *
	 * @param digests - The digests of the adapters to drop
	 *
	 * @example
	 * ```ts
	 * await scheduler.evict?.([retired.digest])
	 * ```
	 */
	evict?(digests: readonly Digest[]): Promise<void>
	/**
	 * Returns a point-in-time snapshot of queue, slot, paged KV, prefix cache, and epoch telemetry.
	 *
	 * @returns The telemetry snapshot
	 */
	stats(): BatchStats
	/**
	 * Rejects pending work, releases all slots, KV pages, delta pools, and prefix snapshots, and
	 * destroys the underlying forward and emitter; a second call does nothing.
	 */
	destroy(): Promise<void>
}

/**
 * Describes the disjoint per-slot workspace offsets and total byte length of a shared-weight
 * `WebAssembly.Memory` pool.
 *
 * @example
 * ```ts
 * const layout: SharedPoolLayout = computeSharedPoolLayout(architecture, 128, weights.length, 4)
 * layout.offsets.length // 4
 * ```
 */
export interface SharedPoolLayout {
	/** Holds the 32-bit float element offset of each slot's private workspace inside the shared memory. */
	readonly offsets: readonly number[]
	/** Holds the total byte length required by the shared memory. */
	readonly length: number
}

/**
 * Holds a single shared read-only base weight allocation inside one `SharedArrayBuffer`-backed
 * `WebAssembly.Memory` with disjoint per-slot workspace offsets for pooled backbones.
 *
 * @example
 * ```ts
 * const shared = await createSharedWeights(source, { slots: 4, limit: 128 })
 * shared.offsets.length // 4
 * ```
 */
export interface SharedWeights {
	/** Holds the single shared `WebAssembly.Memory` storing one copy of base weights and `slots` workspaces. */
	readonly memory: WebAssembly.Memory
	/** Holds where the single read-only base weights sit inside `memory`. */
	readonly weights: WeightLayout
	/** Holds the decoder architecture shape. */
	readonly architecture: Architecture
	/** Holds the 64-character lowercase SHA-256 digest of the base file. */
	readonly digest: Digest
	/** Holds the tokenizer parsed from the base file. */
	readonly tokenizer: TokenizerInterface
	/** True if the base ties its output projection to its embedding; false otherwise. */
	readonly tied: boolean
	/** Holds the maximum sequence rows per slot. */
	readonly limit: number
	/** Holds the 32-bit float element offset of each slot's disjoint private workspace inside `memory`. */
	readonly offsets: readonly number[]
}

/**
 * Carries what `createSharedWeights` loads one shared-weight base allocation with: slot count,
 * state limit, progress hooks, and abort signal.
 *
 * @example
 * ```ts
 * const input: SharedWeightsInput = { slots: 4, limit: 128 }
 * ```
 */
export interface SharedWeightsInput {
	/** Holds the number of disjoint concurrent slot workspaces allocated beside the single weight copy. */
	readonly slots: number
	/** Holds the maximum sequence rows per slot. Default: `BACKBONE_LIMIT`. */
	readonly limit?: number
	/** Cancels the base load; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
	/** Holds optional load progress event hooks. */
	readonly on?: EmitterHooks<BackboneEventMap>
	/** Holds optional error handler for throwing load event listeners. */
	readonly error?: EmitterErrorHandler
}

/**
 * Carries what `createSharedBackbone` binds one pooled slot over `SharedWeights` with.
 *
 * @example
 * ```ts
 * const input: SharedBackboneInput = { slot: 0, executor: createSerialExecutor(), strict: true }
 * ```
 */
export interface SharedBackboneInput {
	/** Holds the zero-based slot index into `SharedWeights.offsets`. */
	readonly slot: number
	/** Holds the unstarted executor owned by the created backbone. */
	readonly executor: ExecutorInterface
	/** If `true`, compiles and runs the strict kernel; if `false`, the fast kernel. Default: `false`. */
	readonly strict?: boolean
	/** Cancels executor startup and forward creation; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
	/** Holds an optional forward seam factory such as `createThreadForward`. */
	readonly forward?: ForwardFunction
	/** Holds an optional initial LoRA adapter bound to this backbone. */
	readonly adapter?: AdapterInterface
	/** Holds an optional initial full-rank section patch bound to this backbone. */
	readonly patch?: SectionInterface
	/** Holds optional backbone event hooks. */
	readonly on?: EmitterHooks<BackboneEventMap>
	/** Holds optional error handler for throwing event listeners. */
	readonly error?: EmitterErrorHandler
	/** Holds the maximum parked cache slots kept by this backbone. Default: `1`. */
	readonly slots?: number
	/**
	 * Holds the most LRU prefix state snapshots this backbone keeps, as `BackboneOptions` states
	 * it. Default: `0`.
	 */
	readonly prefixes?: number
	/** Holds the most distinct `(adapter, scale, patch)` bindings kept parked. Default: `1`. */
	readonly bindings?: number
	/** Holds the maximum CPU memory bytes across all parked bindings, slots, and snapshots. Default: `BINDING_BUDGET`. */
	readonly budget?: number
	/** Holds the optional expert pager used for lookahead prefetching and exact verification. */
	readonly pager?: ExpertPagerInterface
}

/**
 * Names every WGSL compute program dispatched by a WebGPU vision `GraphicsEncoder`.
 *
 * @example
 * ```ts
 * const program: VisionPassProgram = 'layernorm'
 * ```
 */
export type VisionPassProgram =
	| 'multiply'
	| 'add'
	| 'rotate'
	| 'layernorm'
	| 'bias'
	| 'gelu'
	| 'attend'

/**
 * Names each `@orkestrel/wgsl` program a WebGPU vision `GraphicsEncoder` prepares: one per vision
 * pass program, with the multiply split into its `F32` (`decode`, `tile32`, `tile`) and `BF16`
 * (`decodeBF16`, `tile32BF16`, `tileBF16`) entries.
 *
 * @example
 * ```ts
 * const program: VisionProgram = 'tile32'
 * ```
 */
export type VisionProgram =
	| 'layernorm'
	| 'bias'
	| 'gelu'
	| 'attend'
	| 'add'
	| 'rotate'
	| 'decode'
	| 'tile32'
	| 'tile'
	| 'decodeBF16'
	| 'tile32BF16'
	| 'tileBF16'

/**
 * Describes one planned compute dispatch of a WebGPU vision `GraphicsEncoder` pass: its program
 * name, optional weight format (`multiply`), storage buffer bindings, workgroup grid, and `u32`
 * uniform parameters.
 *
 * @example
 * ```ts
 * const pass: VisionPassDispatch = { program: 'gelu', bindings: [], groups: [1, 1, 1], parameters: [0, 64] }
 * ```
 */
export interface VisionPassDispatch {
	/** Holds which vision pass shader program runs. */
	readonly program: VisionPassProgram
	/** Holds the matrix storage format when `program === 'multiply'`. */
	readonly format?: WeightFormat
	/** Holds the storage bindings bound at `@group(0)` in slot order. */
	readonly bindings: readonly PassBinding[]
	/** Holds the `[x, y, z]` workgroup dispatch counts. */
	readonly groups: readonly [number, number, number]
	/** Holds the packed `u32` uniform parameters bound at `@group(1) @binding(0)`. */
	readonly parameters: readonly number[]
}

/**
 * Carries what `planVisionPasses` plans one WebGPU vision encoder invocation from.
 *
 * @example
 * ```ts
 * const input: VisionPassPlanInput = { projector, weights, limit: 16, columns: 4, rows: 4, limits }
 * ```
 */
export interface VisionPassPlanInput {
	/** Holds the vision projector shape. */
	readonly projector: Projector
	/** Holds the laid-out projector weights in kernel memory. */
	readonly weights: ProjectorLayout
	/** Holds the maximum image token limit configured for this encoder. */
	readonly limit: number
	/** Holds the image's patch grid width (`image.grid.width / projector.patch`). */
	readonly columns: number
	/** Holds the image's patch grid height (`image.grid.height / projector.patch`). */
	readonly rows: number
	/** Holds the WebGPU device limits constraining bindings and workgroup dispatches. */
	readonly limits: DeviceLimits
}

/**
 * Holds the complete pass plan, weight bank windows, and device buffer byte sizes for one
 * `GraphicsEncoder` encode call.
 *
 * @example
 * ```ts
 * const [stateBytes, weightBytes, anglesBytes] = plan.buffers
 * ```
 */
export interface VisionPassPlan {
	/** Holds the byte sizes of buffer 0 (`state`), buffers `1..banks.length` (`weights`), and the trailing `angles` buffer. */
	readonly buffers: readonly number[]
	/** Holds the planned weight bank windows in vision memory order, matching buffers `1..banks.length`. */
	readonly banks: readonly PassBank[]
	/** Holds the patch-stem passes before transformer block `0`. */
	readonly stem: readonly VisionPassDispatch[]
	/** Holds the ordered pass sequence for each vision transformer block. */
	readonly blocks: ReadonlyArray<readonly VisionPassDispatch[]>
	/** Holds the final layer normalization and merger projection passes after the blocks. */
	readonly head: readonly VisionPassDispatch[]
}

/**
 * Names the six graphics forward program families whose `@orkestrel/wgsl` programs differ by
 * weight format: `multiply`, `multiplyBitset`, `transpose`, `embed`, `expert`, and `expertGate`.
 *
 * @remarks
 * Every other `PassProgram` member runs one program per entry whatever the format. A family's
 * programs are keyed by `WeightFormat` first and by `PassEntryMap` entry second.
 *
 * @example
 * ```ts
 * const family: PassFamily = 'multiply'
 * ```
 */
export type PassFamily = Extract<
	PassProgram,
	'multiply' | 'multiplyBitset' | 'transpose' | 'embed' | 'expert' | 'expertGate'
>

/**
 * Maps each graphics forward pass program to the entry names its legacy WGSL module declared, one
 * `@orkestrel/wgsl` program per entry.
 *
 * @remarks
 * A `@orkestrel/wgsl` program holds exactly one entry point, so a module that declared several
 * `@compute` entries becomes one program per entry, each entry named by the function it replaces.
 * `multiply` and `transpose` split into `decode` below `PASS_GEMM_MIN` activation rows and `tile32`
 * from there; `multiply` adds the 64-wide `tile` from `PASS_GEMM_TILE` rows, `fast` for coalesced
 * fast-mode decode, and `gate` / `gateFast` for fused Gate+Up+SwiGLU projections. `rotate` adds
 * the `inverse` and `shift` modes, `lora` its `project` and `accumulate` halves, `select` its
 * `argmax1`, `argmax2`, `topk1`, `topk2`, and `mask` stages, `adamw` its `norm`, `reduce`, and
 * `update` stages, `route` its `tally` and `combined` modes, `expert` its `gradient`, `fast`, and
 * `tile32` modes, `expertGate` its `main`, `fast`, and `tile32` entries, `attend` its `main`,
 * `slot`, `fast`, `slotFast`, `slots`, `slotsFast`, `slotsF16Fast`, `slotsQ8_0Fast`, `decode`,
 * `slotsDecode`, `slotsF16Decode`, and `slotsQ8_0Decode` entries, `copy` its `main`, `slot`,
 * `slots`, `slotsF16`, and `slotsQ8_0` entries, `multiplyBitset` its `main` and `compact` entries,
 * `addNorm` its `main` and `fast` entries, and `convolve` and `recur` their GPU-resident batched
 * `slot` entries and multi-slot batched `slots` entries alongside `main`. Every other member keeps
 * the one entry `main`. The fused passes are
 * `addNorm`, `ropeCache`, `deltaPrep`, `deltaGateNorm`, and `routeFused`; `expertBucket` is a
 * single-entry tile-bucketing pass whose one program runs on the `state` and `buckets` buffers
 * in every weight format.
 *
 * @example
 * ```ts
 * const entry: PassEntryMap['select'] = 'topk2'
 * ```
 */
export interface PassEntryMap {
	/** Names the entry of the `embed` pass program. */
	readonly embed: 'main'
	/** Names the entry of the `normalize` pass program. */
	readonly normalize: 'main'
	/** Names the entries of the `multiply` pass program. */
	readonly multiply: 'decode' | 'tile32' | 'tile' | 'fast' | 'gate' | 'gateFast'
	/** Names the entry of the `sigmoid` pass program. */
	readonly sigmoid: 'main'
	/** Names the entries of the `rotate` pass program. */
	readonly rotate: 'main' | 'inverse' | 'shift'
	/** Names the entries of the `copy` pass program. */
	readonly copy: 'main' | 'slot' | 'slots' | 'slotsF16' | 'slotsQ8_0'
	/** Names the entries of the `attend` pass program. */
	readonly attend:
		| 'main'
		| 'slot'
		| 'fast'
		| 'slotFast'
		| 'slots'
		| 'slotsFast'
		| 'slotsF16Fast'
		| 'slotsQ8_0Fast'
		| 'decode'
		| 'slotDecode'
		| 'slotsDecode'
		| 'slotsF16Decode'
		| 'slotsQ8_0Decode'
	/** Names the entry of the `scale` pass program. */
	readonly scale: 'main'
	/** Names the entry of the `add` pass program. */
	readonly add: 'main'
	/** Names the entry of the `gate` pass program. */
	readonly gate: 'main'
	/** Names the entries of the `convolve` pass program. */
	readonly convolve: 'main' | 'slot' | 'slots'
	/** Names the entry of the `unit` pass program. */
	readonly unit: 'main'
	/** Names the entry of the `decay` pass program. */
	readonly decay: 'main'
	/** Names the entries of the `recur` pass program. */
	readonly recur: 'main' | 'slot' | 'slots'
	/** Names the entry of the `pool` pass program. */
	readonly pool: 'main'
	/** Names the entries of the `lora` pass program. */
	readonly lora: 'project' | 'projectFast' | 'accumulate'
	/** Names the entries of the `select` pass program. */
	readonly select: 'argmax1' | 'argmax2' | 'topk1' | 'topk2' | 'mask' | 'bitset'
	/** Names the entries of the `transpose` pass program. */
	readonly transpose: 'decode' | 'tile32' | 'tile'
	/** Names the entries of the `outer` pass program. */
	readonly outer: 'main' | 'tile' | 'tile128' | 'reduce'
	/** Names the entries of the `adamw` pass program. */
	readonly adamw:
		| 'norm'
		| 'reduce'
		| 'update'
		| 'count'
		| 'tally'
		| 'cautious'
		| 'updateCompensated'
		| 'cautiousCompensated'
	/** Names the entries of the `route` pass program. */
	readonly route: 'main' | 'tally' | 'combined'
	/** Names the entries of the `expert` pass program. */
	readonly expert: 'main' | 'gradient' | 'fast' | 'tile32'
	/** Names the entry of the `mixture` pass program. */
	readonly mixture: 'main'
	/** Names the entry of the `factor` pass program. */
	readonly factor: 'main'
	/** Names the entries of the `addNorm` pass program. */
	readonly addNorm: 'main' | 'fast'
	/** Names the entries of the `ropeCache` pass program. */
	readonly ropeCache: 'main' | 'slot'
	/** Names the entry of the `deltaPrep` pass program. */
	readonly deltaPrep: 'main'
	/** Names the entry of the `deltaGateNorm` pass program. */
	readonly deltaGateNorm: 'main'
	/** Names the entry of the `routeFused` pass program. */
	readonly routeFused: 'main'
	/** Names the entries of the `expertGate` pass program. */
	readonly expertGate: 'main' | 'fast' | 'tile32'
	/** Names the entry of the `expertBucket` pass program. */
	readonly expertBucket: 'main'
	/** Names the entries of the `multiplyBitset` pass program. */
	readonly multiplyBitset: 'main' | 'compact'
	/** Names the entries of the `multiplyLora` pass program. */
	readonly multiplyLora:
		| 'fast1'
		| 'fast'
		| 'gateFast1'
		| 'gateFast'
		| 'q4kFast1'
		| 'q4kFast'
		| 'q4kGateFast1'
		| 'q4kGateFast'
}

/**
 * Names one entry of any graphics forward pass program, a value of `PassEntryMap`.
 *
 * @example
 * ```ts
 * const entry: PassEntry = 'tile32'
 * ```
 */
export type PassEntry = PassEntryMap[PassProgram]

/**
 * Names which `@orkestrel/wgsl` program a planned graphics forward pass runs: its pass program, its
 * entry, and the weight format it decodes where its family decodes one.
 *
 * @remarks
 * `resolvePassProgram` returns it from a `PassDispatch` at plan time for dispatch lookup.
 * `format` is present exactly when `program` is a `PassFamily` member, and `entry` is a member of
 * `PassEntryMap[program]`. The selection holds no extension flag: a session's `extensions` and
 * each fragment's `variant` pick the `subgroups` and `f16` bodies, and an `F32` family program
 * links its own variant-free tile fragment.
 *
 * @example
 * ```ts
 * const selection: PassSelection<'multiply'> = { program: 'multiply', entry: 'tile32', format: 'Q8_0' }
 * ```
 */
export type PassSelection<P extends PassProgram = PassProgram> = {
	[K in P]: K extends PassFamily
		? {
				/** Names the pass program the selection runs. */
				readonly program: K
				/** Names the entry of `program` the selection runs. */
				readonly entry: PassEntryMap[K]
				/** Names the weight format the program decodes. */
				readonly format: WeightFormat
			}
		: {
				/** Names the pass program the selection runs. */
				readonly program: K
				/** Names the entry of `program` the selection runs. */
				readonly entry: PassEntryMap[K]
			}
}[P]

/**
 * Maps each backward and loss WGSL module `GraphicsBackward` and the graphics forward's `score`
 * dispatch to the entry names it declares, one `@orkestrel/wgsl` program per entry.
 *
 * @remarks
 * `lossStrip` serves both `GraphicsBackward` and the forward's `score`, which runs its `stats` and
 * `finalize` entries. `lossCache` adds the readout cache to `stats`. `deltaRecurBwd` holds the
 * `wy*` gated delta rule entries and `reduceGrouped`. `skinnyMultiply` and `skinnyTranspose` each
 * declare one `main` entry on 64-invocation workgroups, which `resolveSkinnyPass` routes an `F32`
 * low-rank `multiply` or `transpose` pass to outside strict mode. `wideMultiply` (`128×64×16`),
 * `wideMultiplyQ8_0` (`128×64×32`), `tallMultiply` (`64×128×16`), `tallTranspose` (`64×128×16`),
 * `tallTransposeQ8_0` (`64×128×32`), and `wideOuter` (`64×128×16`) run 256-invocation `vec4<f32>`
 * wide/tall tile passes outside strict mode, while outside strict mode `attendBwd.fwdStatsFast`
 * (`128`), `attendBwd.bwdQFast` (`128`), and `attendBwd.bwdKVFast` (`64`) run `head <= 16` `lse2`
 * fast-path attention passes and `attendBwd.fwdStatsFast64`, `attendBwd.bwdQFast64`, and
 * `attendBwd.bwdKVFast64` (`128`) run `16 < head <= 64` (`head % 4 === 0`) `lse2` fast-path
 * attention passes.
 *
 * @example
 * ```ts
 * const entry: BackwardEntryMap['normBwd'] = 'dgain'
 * ```
 */
export interface BackwardEntryMap {
	/** Names the entries of the strip-mined cross-entropy loss program. */
	readonly lossStrip: 'stats' | 'grad' | 'finalize'
	/** Names the entries of the loss program that also writes the readout cache. */
	readonly lossCache: 'stats' | 'grad'
	/** Names the entries of the normalization backward program. */
	readonly normBwd: 'dx' | 'dgain'
	/** Names the entries of the gated feed-forward activation backward program. */
	readonly swigluBwd: 'main' | 'fast'
	/** Names the entry of the fast vec4 SwiGLU gate forward program. */
	readonly gateFast: 'main'
	/** Names the entry of the attention output gate backward program. */
	readonly gateBwd: 'main'
	/** Names the entries of the batched rotary position encoding program. */
	readonly rotateBatch: 'main' | 'inverse'
	/** Names the entries of the attention backward program. */
	readonly attendBwd:
		| 'fwdStats'
		| 'fwdStatsFast'
		| 'fwdStatsFast64'
		| 'prepDelta'
		| 'prepDeltaFast'
		| 'bwdQ'
		| 'bwdQFast'
		| 'bwdQFast64'
		| 'bwdKV'
		| 'bwdKVFast'
		| 'bwdKVFast64'
	/** Names the entry of the unit normalization backward program. */
	readonly unitBwd: 'main'
	/** Names the entries of the causal convolution backward program. */
	readonly convolveBwd: 'fwd' | 'bwd'
	/** Names the entries of the gated delta rule backward program. */
	readonly deltaRecurBwd:
		| 'wyLam'
		| 'wyGram'
		| 'wySolve'
		| 'wyProjB'
		| 'wySolveR'
		| 'wyFwdOut'
		| 'wyFwdState'
		| 'wyBwdDSK'
		| 'wyBwdDB'
		| 'wyBwdPairs'
		| 'wyBwdQK'
		| 'wyBwdBetaLam'
		| 'wyBwdLogSuffix'
		| 'wyBwdStateUpdate'
		| 'reduceGrouped'
	/** Names the entries of the gated delta rule decay backward program. */
	readonly deltaDecayBwd: 'logDecayFwd' | 'main'
	/** Names the entry of the embedding scatter-add program. */
	readonly scatterEmb: 'main'
	/** Names the entries of the sparse row gather and scatter program. */
	readonly rows: 'gather' | 'scatter'
	/** Names the entry of the scaled row copy program. */
	readonly scaleCopy: 'main'
	/** Names the entries of the mixture-of-experts backward program. */
	readonly mixtureBwd: 'combine' | 'router' | 'gather' | 'outer'
	/** Names the entry of the skinny `F32` low-rank multiply program. */
	readonly skinnyMultiply: 'main'
	/** Names the entry of the skinny `F32` low-rank transposed multiply program. */
	readonly skinnyTranspose: 'main'
	/** Names the entry of the wide `F32` tiled multiply program (`128×64×16`). */
	readonly wideMultiply: 'main'
	/** Names the entry of the wide `Q8_0` tiled multiply program (`128×64×32`). */
	readonly wideMultiplyQ8_0: 'main'
	/** Names the entry of the tall `F32` tiled multiply program (`64×128×16`). */
	readonly tallMultiply: 'main'
	/** Names the entry of the tall `F32` tiled transposed multiply program (`64×128×16`). */
	readonly tallTranspose: 'main'
	/** Names the entry of the tall `Q8_0` tiled transposed multiply program (`64×128×32`). */
	readonly tallTransposeQ8_0: 'main'
	/** Names the entry of the wide `F32` tiled outer-product gradient program (`64×128×16`). */
	readonly wideOuter: 'main'
}

/**
 * Names one backward or loss WGSL module, a key of `BackwardEntryMap`.
 *
 * @example
 * ```ts
 * const program: BackwardPassProgram = 'lossStrip'
 * ```
 */
export type BackwardPassProgram = keyof BackwardEntryMap

/**
 * Names which `@orkestrel/wgsl` program a backward or loss dispatch runs: its module and its entry.
 *
 * @example
 * ```ts
 * const selection: BackwardSelection<'lossStrip'> = { program: 'lossStrip', entry: 'finalize' }
 * ```
 */
export type BackwardSelection<P extends BackwardPassProgram = BackwardPassProgram> = {
	[K in P]: {
		/** Names the backward or loss module the selection runs. */
		readonly program: K
		/** Names the entry of `program` the selection runs. */
		readonly entry: BackwardEntryMap[K]
	}
}[P]

/**
 * Holds reusable double-precision and single-head scratch buffers for Difference-Form Compact WY
 * gated delta rule forward (`forwardDeltaWY`) and backward (`backwardDeltaWY`) passes.
 *
 * @example
 * ```ts
 * const scratch = createDeltaWYScratch(128)
 * scratch.chunk // 64
 * ```
 */
export interface DeltaWYScratch {
	/** Holds the maximum chunk width in tokens supported by this scratch allocation. */
	readonly chunk: number
	/** Holds the maximum key and query head count supported by grouped gradient accumulators. */
	readonly keys: number
	/** Holds the value head dimension supported by this scratch allocation. */
	readonly head: number
	/** Holds per-token scalar scratch vectors (`[chunk]`). */
	readonly scalars: {
		/** Holds cumulative log-decay `Lambda_t = sum_{j<=t} g_j <= 0`. */
		readonly cumulative: Float64Array
		/** Holds boundary decay `a_t = exp(Lambda_t)`. */
		readonly boundary: Float64Array
		/** Holds chunk-final decay `e_s = exp(Lambda_{M-1} - Lambda_s)`. */
		readonly final: Float64Array
		/** Holds packed write strength `beta_t` for the active head. */
		readonly beta: Float64Array
	}
	/** Holds per-chunk square scratch matrices (`[chunk, chunk]`). */
	readonly matrices: {
		/** Holds lower key-key Gram matrix `K * K^T`. */
		readonly gram: Float64Array
		/** Holds strictly lower-triangular WY factor `L`. */
		readonly lower: Float64Array
		/** Holds exact triangular solve inverse `T = (I + L)^{-1}`. */
		readonly inverse: Float64Array
		/** Holds causal intra-chunk attention matrix `A * QK^T`. */
		readonly attention: Float64Array
	}
	/** Holds contiguous head-local token panels (`[chunk, head]`). */
	readonly panels: {
		/** Holds contiguous head-local queries `q_t`. */
		readonly queries: Float64Array
		/** Holds contiguous head-local keys `k_t`. */
		readonly keys: Float64Array
		/** Holds contiguous head-local values `v_t`. */
		readonly values: Float64Array
		/** Holds initial state key projections `u_t = S_{-1} k_t`. */
		readonly projected: Float64Array
		/** Holds initial state query projections `c_t = S_{-1} q_t`. */
		readonly carried: Float64Array
		/** Holds right-hand vectors `b_t = beta_t (v_t - a_t u_t)`. */
		readonly targets: Float64Array
		/** Holds corrected write vectors `r_t = sum T_{t,s} b_s`. */
		readonly writes: Float64Array
	}
	/** Holds backward-pass gradient scratch buffers. */
	readonly gradients: {
		/** Holds cumulative log-decay gradients `dLambda_t` (`[chunk]`). */
		readonly cumulative: Float64Array
		/** Holds boundary decay gradients `da_t` (`[chunk]`). */
		readonly boundary: Float64Array
		/** Holds double-precision write-strength gradient accumulator (`[chunk]`). */
		readonly beta: Float64Array
		/** Holds write-vector gradients `dr_s` (`[chunk, head]`). */
		readonly writes: Float64Array
		/** Holds right-hand-side gradients `db_s = sum T_{t,s} dr_t` (`[chunk, head]`). */
		readonly targets: Float64Array
		/** Holds end-state key projections `dS_end k_s` (`[chunk, head]`). */
		readonly state: Float64Array
		/** Holds scale-adjusted output gradients `scale * dOut_t` (`[chunk, head]`). */
		readonly output: Float64Array
		/** Holds double-precision grouped query gradient accumulator (`[chunk, keys, head]`). */
		readonly queries: Float64Array
		/** Holds double-precision grouped key gradient accumulator (`[chunk, keys, head]`). */
		readonly keys: Float64Array
	}
}

/**
 * Configures the WebGPU forward engine (`GraphicsForward`) over a provided `GPUDevice`, context,
 * weight layout, and optional shader or device-ownership settings.
 *
 * @remarks
 * `context`, `weights`, and optional LoRA `adapter` are as `ForwardOptions` holds them; the
 * graphics half streams the weights' bytes from the context's memory to the provided `device`.
 * Default `chunk` scales inversely with `layers * width` inside `[PASS_GEMM_TILE, FORWARD_CHUNK]`;
 * default `taper`: `FORWARD_TAPER`; default `cap`: `PASS_BANK_CAP`. Thrown with the `ARGUMENT` code
 * at construction for a `chunk`, `taper`, or `cap` that is no positive integer.
 *
 * @example
 * ```ts
 * const options: GraphicsForwardOptions = { context, weights }
 * ```
 */
export interface GraphicsForwardOptions extends ForwardOptions, GraphicsShaderOptions {
	/** Holds the most rows one pass of a `predict` runs and the most row-blocks one of its submissions holds. */
	readonly chunk?: number
	/** Holds the row at which a pass runs half of `chunk` rows. */
	readonly taper?: number
	/** Holds an optional per-bank weight byte cap; defaults to `PASS_BANK_CAP`. */
	readonly cap?: number
	/** Holds the single-sequence GPU attention KV cache format; defaults to `'F32'`. */
	readonly cache?: CacheFormat
	/** Holds the maximum adapter `GPUBuffer` entries kept resident in VRAM. Default: `1`. */
	readonly adapters?: number
	/** Holds the maximum VRAM bytes across pooled adapter buffers. Default: `ADAPTER_BUDGET`. */
	readonly budget?: number
	/**
	 * Receives the bytes uploaded to the device so far and the total upload size; must not throw.
	 *
	 * @remarks
	 * The first upload alone reports: every weight bank, then the first adapter and section. `bytes`
	 * never decreases, and it equals `size` exactly once, last. A refused or destroyed upload reports no
	 * further, and a throw rejects the forward's commands.
	 */
	readonly progress?: (bytes: number, size: number) => void
	/** True when the instance owns the passed `GPUDevice` and destroys it on `destroy()`. Default: `false`. */
	readonly owned?: boolean
}

/**
 * Configures `createGraphicsForward`: forward options together with optional WebGPU device
 * acquisition settings (`device`, `request`, `limits`, `features`, `languages`).
 *
 * @example
 * ```ts
 * const input: GraphicsForwardInput = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export type GraphicsForwardInput = Omit<GraphicsForwardOptions, 'owned'> & GraphicsDeviceOptions

/**
 * Configures the WebGPU backward training engine (`GraphicsBackward`).
 *
 * @example
 * ```ts
 * const options: GraphicsBackwardOptions = { context, weights, base }
 * ```
 */
export interface GraphicsBackwardOptions extends GraphicsShaderOptions {
	/** Holds the started executor's context whose memory holds immutable base weights. */
	readonly context: ForwardOptions['context']
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
	/** Holds the optional 64-character lowercase SHA-256 digest of the bound base file. */
	readonly base?: Digest
	/** Holds an optional per-bank weight byte cap; defaults to `PASS_BANK_CAP`. */
	readonly cap?: number
	/** True when the instance owns the passed `GPUDevice` and destroys it on `destroy()`. Default: `false`. */
	readonly owned?: boolean
}

/**
 * Configures `createGraphicsBackward`: backward options together with optional WebGPU device
 * acquisition settings (`device`, `request`, `limits`, `features`, `languages`).
 *
 * @example
 * ```ts
 * const input: GraphicsBackwardInput = { context, weights, base, request: { powerPreference: 'high-performance' } }
 * ```
 */
export type GraphicsBackwardInput = Omit<GraphicsBackwardOptions, 'owned'> & GraphicsDeviceOptions

/**
 * Configures a WebGPU speculative `GraphicsDrafter`: the context whose memory holds the draft
 * block's weights, layout, bound digests, candidate count, and optional shader configuration.
 *
 * @example
 * ```ts
 * const options: GraphicsDrafterOptions = { context, weights, digest, base, count: 2 }
 * ```
 */
export interface GraphicsDrafterOptions extends GraphicsShaderOptions {
	/** Holds the executor context whose memory holds the draft block's weights. */
	readonly context: ExecutorContext
	/** Holds where the draft block's weights sit in `context.memory`. */
	readonly weights: DrafterLayout
	/** Holds the digest of the draft file. */
	readonly digest: Digest
	/** Holds the digest of the base file the drafter proposes for. */
	readonly base: Digest
	/** Holds the number of tokens each `propose` resolves. */
	readonly count: number
	/** True when the instance owns the passed `GPUDevice` and destroys it on `destroy()`. Default: `false`. */
	readonly owned?: boolean
	/** Holds the backbone's resident embedding handle when the drafter omits its own `token_embd.weight`. */
	readonly embedding?: SharedEmbedding
}

/**
 * Carries what `createGraphicsDrafter` binds a draft file with: the target backbone, proposal
 * count, load abort signal, and optional WebGPU device configuration.
 *
 * @example
 * ```ts
 * const input: GraphicsDrafterInput = { backbone, count: 2 }
 * ```
 */
export interface GraphicsDrafterInput extends GraphicsDeviceOptions {
	/** Holds the backbone the drafter proposes for. */
	readonly backbone: BackboneInterface
	/** Holds the number of tokens each `propose` resolves; mirrors Ollama's `draft_num_predict`. */
	readonly count?: number
	/** Cancels the load. */
	readonly signal?: AbortSignal
}

/**
 * Describes one active trainable parameter slice inside `GraphicsBackward`'s contiguous GPU slabs.
 *
 * @example
 * ```ts
 * const slot: GraphicsTrainSlot = { key: '0:attn_q', name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 4, columns: 4, shape: [4, 4], offset: 0, length: 16, anchor: false }
 * ```
 */
export interface GraphicsTrainSlot {
	/** Holds the canonical slot key. */
	readonly key: string
	/** Holds the GGUF parameter tensor name. */
	readonly name: string
	/** Holds the optional block layer index. */
	readonly layer?: number
	/** Holds the target identifier. */
	readonly target: string
	/** Holds the row count. */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** Holds the tensor shape dimensions. */
	readonly shape: readonly number[]
	/** Holds the element offset in the contiguous parameter, gradient, and moment GPU buffers. */
	readonly offset: number
	/** Holds the element count. */
	readonly length: number
	/** Holds whether this slot stays anchored across LISA rotations. */
	readonly anchor: boolean
	/** Holds the stacked expert count of an `[experts, rows, columns]` slot; absent for a 1D or 2D slot. */
	readonly experts?: number
}

/**
 * Describes one trainable LoRA adapter pair (`down` and `up`) inside `GraphicsBackward`.
 *
 * @example
 * ```ts
 * const pair: GraphicsAdapterSlot = { name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 8, columns: 8, rank: 2, alpha: 4, down, up }
 * ```
 */
export interface GraphicsAdapterSlot {
	/** Holds the adapted base tensor name. */
	readonly name: string
	/** Holds the target block layer index. */
	readonly layer: number
	/** Holds the adapted projection target. */
	readonly target: AdapterTarget
	/** Holds the projection output rows. */
	readonly rows: number
	/** Holds the projection input columns. */
	readonly columns: number
	/** Holds the LoRA rank. */
	readonly rank: number
	/** Holds the LoRA alpha scale. */
	readonly alpha: number
	/** Holds the `lora_a` down-projection slot. */
	readonly down: GraphicsTrainSlot
	/** Holds the `lora_b` up-projection slot. */
	readonly up: GraphicsTrainSlot
	/** Holds the stacked expert count of a `StackedTarget` pair; absent for a 2D pair. */
	readonly experts?: number
}

/**
 * Describes one inactive LISA overlay slice uploaded into `GraphicsBackward`'s GPU overlay buffer.
 *
 * @example
 * ```ts
 * const overlay: GraphicsOverlaySlot = { name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 8, columns: 8, offset: 0 }
 * ```
 */
export interface GraphicsOverlaySlot {
	/** Holds the GGUF tensor name. */
	readonly name: string
	/** Holds the optional block layer index. */
	readonly layer?: number
	/** Holds the section target identifier. */
	readonly target: SectionTarget
	/** Holds the row count. */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** Holds the element offset in the GPU overlay buffer. */
	readonly offset: number
	/** Holds the stacked expert count of an `[experts, rows, columns]` overlay; absent for a 1D or 2D overlay. */
	readonly experts?: number
}

/**
 * Describes one sub-target slice inside a fused projection or gate matrix group, with optional
 * direct destination or source overrides.
 *
 * @example
 * ```ts
 * const slice: GraphicsLinearSlice = { target: 'ffn_gate', start: 0, rows: 16, offset: 0 }
 * ```
 */
export interface GraphicsLinearSlice {
	/** Holds the section/adapter target identifier. */
	readonly target: SectionTarget
	/** Holds the starting row index in the fused matrix. */
	readonly start: number
	/** Holds the row count of this sub-target. */
	readonly rows: number
	/** Holds the element offset within each output row. */
	readonly offset: number
	/** Holds an optional direct destination override for non-gated attention projection writes. */
	readonly destination?: {
		/** Holds the starting element offset in the work buffer. */
		readonly offset: number
		/** Holds the row stride in elements. */
		readonly stride: number
	}
	/** Holds an optional direct source override for non-gated attention projection gradient reads. */
	readonly source?: {
		/** Holds the starting element offset in the work buffer. */
		readonly offset: number
		/** Holds the row stride in elements. */
		readonly stride: number
	}
}

/**
 * Describes one contiguous weight-and-activation linear pass run produced by coalescing adjacent
 * section slices within a linear group.
 *
 * @example
 * ```ts
 * const run: SectionRun = { buffer: 2, weightOffset: 0, rows: 192, activationOffset: 0, activationStride: 192, activeOffset: 0 }
 * ```
 */
export interface SectionRun {
	/** Holds the GPU storage buffer index holding the slice weights (`2` active section or `7` overlay). */
	readonly buffer: number
	/** Holds the starting `F32` element offset inside that weight buffer. */
	readonly weightOffset: number
	/** Holds the output row count covered by this contiguous run. */
	readonly rows: number
	/** Holds the starting activation or gradient element offset per token row. */
	readonly activationOffset: number
	/** Holds the activation or gradient row stride in elements. */
	readonly activationStride: number
	/** Holds the starting active gradient slab offset in elements when trainable; absent for read-only overlays. */
	readonly activeOffset?: number
}

/**
 * Holds element offsets for every segment scratch region inside `GraphicsBackward`'s unified GPU
 * workspace buffer.
 *
 * @example
 * ```ts
 * const layout: GraphicsWorkLayout = workspaceLayout
 * ```
 */
export interface GraphicsWorkLayout {
	/** Holds the total number of single-precision floats in the workspace buffer. */
	readonly floats: number
	/** Holds the token sequence capacity this workspace covers. */
	readonly sequence: number
	/** Holds the maximum segment width this workspace covers. */
	readonly segment: number
	/** Holds the temporary token ids offset. */
	readonly tokens: number
	/** Holds readout strip sizing and logits offsets. */
	readonly readout: {
		/** Holds the readout strip width in vocabulary rows. */
		readonly strip: number
		/** Holds the readout batch size in rows. */
		readonly batch: number
		/** Holds the readout strip logits offset. */
		readonly logits: number
	}
	/** Holds element offsets inside the dedicated active-layer key/value cache and gradient buffers. */
	readonly layer: {
		/** Holds the active attention layer's cached keys offset inside the dedicated key/value buffer. */
		readonly keys: number
		/** Holds the active attention layer's cached values offset inside the dedicated key/value buffer. */
		readonly values: number
		/** Holds the active attention layer's key and value gradient offsets inside the dedicated gradient buffer. */
		readonly gradients: {
			/** Holds the active attention layer's key gradients offset inside the dedicated gradient buffer. */
			readonly keys: number
			/** Holds the active attention layer's value gradients offset inside the dedicated gradient buffer. */
			readonly values: number
		}
	}
	/** Holds segment residual, norm, projection, gate, and product offsets. */
	readonly residual: {
		/** Holds the segment input residual offset. */
		readonly input: number
		/** Holds the segment normalized input offset. */
		readonly normed: number
		/** Holds the segment post-mixer residual offset. */
		readonly middle: number
		/** Holds the RMSNorm reciprocal-RMS scales offset. */
		readonly scales: number
		/** Holds the segment projection output offset. */
		readonly projected: number
		/** Holds the segment gated buffer offset. */
		readonly gated: number
		/** Holds the segment SwiGLU/gate product offset. */
		readonly product: number
		/** Holds gradient scratch offsets matching each residual buffer. */
		readonly gradients: {
			/** Holds the segment upstream gradient offset. */
			readonly output: number
			/** Holds the segment post-mixer gradient offset. */
			readonly middle: number
			/** Holds the segment normalized gradient offset. */
			readonly normed: number
			/** Holds the segment temporary gradient offset. */
			readonly scratch: number
			/** Holds the segment projection gradient offset. */
			readonly projected: number
			/** Holds the segment gated gradient offset. */
			readonly gated: number
			/** Holds the segment SwiGLU/gate product gradient offset. */
			readonly product: number
		}
	}
	/** Holds attention query, key, value, gate, and online softmax offsets. */
	readonly attention: {
		/** Holds query pre-norm, rotated, and gradient offsets. */
		readonly queries: {
			/** Holds the pre-norm queries offset. */
			readonly raw: number
			/** Holds the post-norm/rotated queries offset. */
			readonly rotated: number
			/** Holds rotated and pre-norm query gradient offsets. */
			readonly gradients: {
				/** Holds the pre-norm query gradients offset. */
				readonly raw: number
				/** Holds the query gradients offset. */
				readonly rotated: number
			}
		}
		/** Holds key pre-norm and gradient offsets. */
		readonly keys: {
			/** Holds the pre-norm keys offset. */
			readonly raw: number
			/** Holds pre-norm and segment key gradient offsets. */
			readonly gradients: {
				/** Holds the pre-norm key gradients offset. */
				readonly raw: number
				/** Holds the segment key gradients offset. */
				readonly segment: number
			}
		}
		/** Holds segment value and gradient offsets. */
		readonly values: {
			/** Holds the segment values offset. */
			readonly segment: number
			/** Holds the segment value gradients offset. */
			readonly gradient: number
		}
		/** Holds the attention output offset. */
		readonly output: number
		/** Holds attention output and post-attention gate gradient offsets. */
		readonly gradients: {
			/** Holds the attention output gradient offset. */
			readonly output: number
			/** Holds the post-attention gate gradient offset. */
			readonly gate: number
		}
		/** Holds the online attention row maxima offset. */
		readonly maxima: number
		/** Holds the online attention row denominators offset. */
		readonly denominators: number
		/** Holds the attention backward output-gradient dot product offset. */
		readonly deltas: number
	}
	/** Holds DeltaNet convolution, recurrence, gate, and norm offsets. */
	readonly delta: {
		/** Holds causal depthwise convolution forward and backward offsets. */
		readonly convolution: {
			/** Holds the DeltaNet convolution window offset. */
			readonly window: number
			/** Holds the DeltaNet pre-SiLU convolution sum offset. */
			readonly sum: number
			/** Holds the DeltaNet pre-convolution inputs offset. */
			readonly input: number
			/** Holds the DeltaNet reverse convolution carry offset. */
			readonly carry: number
			/** Holds the DeltaNet post-convolution outputs offset. */
			readonly output: number
			/** Holds the DeltaNet post-convolution gradients offset. */
			readonly gradient: number
		}
		/** Holds unit-normalized query/key forward and gradient offsets. */
		readonly unit: {
			/** Holds the DeltaNet unit-normalized Q/K offset. */
			readonly values: number
			/** Holds the DeltaNet unit-normalized Q/K gradient offset. */
			readonly gradient: number
		}
		/** Holds beta, decay, alpha, and output gate offsets. */
		readonly gates: {
			/** Holds the DeltaNet sigmoid beta offset. */
			readonly beta: number
			/** Holds the DeltaNet exponential decay offset. */
			readonly decay: number
			/** Holds the DeltaNet raw alpha offset. */
			readonly alpha: number
			/** Holds the DeltaNet output gate offset. */
			readonly output: number
			/** Holds gate gradient offsets. */
			readonly gradients: {
				/** Holds the DeltaNet sigmoid dBeta offset. */
				readonly beta: number
				/** Holds the DeltaNet exponential dDecay offset. */
				readonly decay: number
				/** Holds the DeltaNet pre-sigmoid dBeta offset. */
				readonly raw: number
				/** Holds the DeltaNet pre-softplus dAlpha offset. */
				readonly alpha: number
				/** Holds the DeltaNet output gate gradient offset. */
				readonly output: number
			}
		}
		/** Holds recurrence trajectory, state, output, and gradient offsets. */
		readonly recurrence: {
			/** Holds the DeltaNet forward recurrence trajectory offset. */
			readonly trajectory: number
			/** Holds the DeltaNet reverse recurrence state gradient offset. */
			readonly state: number
			/** Holds the DeltaNet recurrence output offset. */
			readonly output: number
			/** Holds recurrence output, query, key, and value gradient offsets. */
			readonly gradients: {
				/** Holds the DeltaNet recurrence output gradient offset. */
				readonly output: number
				/** Holds the DeltaNet per-value-head dQ offset. */
				readonly queries: number
				/** Holds the DeltaNet per-value-head dK offset. */
				readonly keys: number
				/** Holds the DeltaNet recurrence dV offset. */
				readonly values: number
			}
		}
		/** Holds DeltaNet normed output and gradient offsets. */
		readonly normed: {
			/** Holds the DeltaNet normed output offset. */
			readonly output: number
			/** Holds the DeltaNet normed output gradient offset. */
			readonly gradient: number
		}
	}
	/** Holds LoRA adapter forward/backward rank hidden and scratch offsets. */
	readonly adapter: {
		/** Holds the forward LoRA rank hidden offset. */
		readonly forward: number
		/** Holds the backward LoRA rank hidden offset. */
		readonly backward: number
		/** Holds the temporary LoRA projection offset. */
		readonly scratch: number
	}
	/** Holds mixture-of-experts routing, per-item scratch, and gradient offsets; absent for a dense base. */
	readonly experts?: {
		/** Holds the segment's `sequence * active` routed expert indices offset. */
		readonly routes: number
		/** Holds the segment's `sequence * active` renormalized routing weights offset. */
		readonly weights: number
		/** Holds the `sequence * active` routed item indices offset, grouped by expert in `counts` order. */
		readonly lists: number
		/** Holds the `experts + 1` exclusive prefix offsets of each expert's run in `lists`. */
		readonly counts: number
		/** Holds the segment's `sequence * experts` router logits offset. */
		readonly scores: number
		/** Holds the per-item `2 * width` gate and up rows offset. */
		readonly gated: number
		/** Holds the per-item `width` SwiGLU product rows offset. */
		readonly product: number
		/** Holds the per-item `dimension` expert output rows offset. */
		readonly output: number
		/** Holds gradient offsets matching each per-item buffer. */
		readonly gradients: {
			/** Holds the routing weight gradients offset. */
			readonly weights: number
			/** Holds the per-item expert output gradients offset. */
			readonly output: number
			/** Holds the per-item SwiGLU product gradients offset. */
			readonly product: number
			/** Holds the per-item gate and up gradients offset. */
			readonly gated: number
			/** Holds the router logit gradients offset. */
			readonly scores: number
		}
	}
}

/**
 * Configures optional WebGPU shader toggles and WGSL language extensions shared by `Graphics*`
 * constructors and device factories.
 *
 * @example
 * ```ts
 * const options: GraphicsShaderOptions = { features: { f16: false } }
 * ```
 */
export interface GraphicsShaderOptions {
	/** Holds optional shader feature toggles (`subgroups`, `f16`). */
	readonly features?: Partial<ShaderFeatures>
	/** Holds optional WGSL language extensions (such as `navigator.gpu.wgslLanguageFeatures`). */
	readonly languages?: ReadonlySet<string> | readonly string[]
}

/**
 * Configures device acquisition for `resolveGraphicsDevice`: an optional caller-owned `GPUDevice`,
 * adapter request, limit overrides, and optional shader feature toggles for `navigator.gpu`.
 *
 * @example
 * ```ts
 * const options: GraphicsDeviceOptions = { request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface GraphicsDeviceOptions extends GraphicsShaderOptions {
	/** Holds an optional caller-owned WebGPU device to borrow instead of requesting `navigator.gpu`. */
	readonly device?: GPUDevice
	/** Holds the WebGPU adapter request passed to `navigator.gpu.requestAdapter`. */
	readonly request?: GPURequestAdapterOptions
	/** Holds device limit overrides requested on the WebGPU device. */
	readonly limits?: Partial<DeviceLimits>
}

/**
 * Configures a WebGPU vision `GraphicsEncoder` over a `VisionContext`: the projector's weights,
 * its digest, and optional shader configuration.
 *
 * @example
 * ```ts
 * const options: GraphicsEncoderOptions = { context, weights, digest }
 * ```
 */
export interface GraphicsEncoderOptions extends GraphicsShaderOptions {
	/** Holds the vision context whose memory holds the projector's weights. */
	readonly context: VisionContext
	/** Holds where the projector's weights sit in the context's memory. */
	readonly weights: ProjectorLayout
	/** Holds the 64-character lowercase SHA-256 digest of the bound projector file. */
	readonly digest: Digest
	/** Holds optional pre-uploaded weight bank buffers matching `planVisionPasses`, paired with `position` to skip reading `context.memory`. */
	readonly buffers?: readonly GPUBuffer[]
	/** Holds an optional pre-extracted `F32` position embedding table, paired with `buffers`. */
	readonly position?: Float32Array
	/** True when the instance owns the passed `GPUDevice` and destroys it on `destroy()`. Default: `false`. */
	readonly owned?: boolean
}

/**
 * Maps each vision program to the statement a `GraphicsEncoder`'s `@orkestrel/wgsl` session
 * prepared from `VISION_PROGRAMS`.
 *
 * @example
 * ```ts
 * const statements: VisionStatementMap = { layernorm, bias, gelu, attend, add, rotate, decode, tile32, tile }
 * ```
 */
export type VisionStatementMap = Readonly<
	Record<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
>

/**
 * Configures what `createGraphicsEncoder` loads a projector file and acquires a WebGPU device
 * with: the kernel mode, the image token bound, the load's signal, and the device options.
 *
 * @remarks
 * `strict` turns optional `f16` staging off unless `features` requests it. Default: `false`.
 * `limit` is the most image tokens one `encode` reads. Default: `ENCODER_LIMIT`. `signal` cancels
 * loading and device setup; the creation then rejects with the `ABORT` code. A provided `device` is
 * borrowed and outlives the encoder.
 *
 * @example
 * ```ts
 * const input: GraphicsEncoderInput = { limit: 512, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface GraphicsEncoderInput extends GraphicsDeviceOptions {
	/** If `true`, disables optional `f16` staging unless explicitly requested. Default: `false`. */
	readonly strict?: boolean
	/** Holds the most image tokens one `encode` reads. Default: `ENCODER_LIMIT`. */
	readonly limit?: number
	/** Cancels loading and device setup; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Identifies the exact weights and vocabulary a backbone runs, so a local and a remote side agree
 * on what a round or a snapshot means.
 *
 * @remarks
 * The key is the leading 8 bytes of a SHA-256 digest over the base digest, the adapter digest and
 * scale, the patch digest, the strict flag, and the vocabulary. A round, a verdict, or a snapshot
 * whose key differs from the receiving backbone's is refused with the `BINDING` code.
 *
 * @example
 * ```ts
 * const binding: BindingKey = new Uint8Array(8)
 * ```
 */
export type BindingKey = Uint8Array<ArrayBuffer>

/**
 * Names how a verifier answered a drafted round, one of the `VERDICT_STATUSES` members.
 *
 * @remarks
 * `'settled'` names a verdict over the round's prefix. `'missing'` names a verifier that no longer
 * holds the round's `past` prefix, so the round is resent with its prefix tokens.
 *
 * @example
 * ```ts
 * const status: VerdictStatus = 'settled'
 * ```
 */
export type VerdictStatus = (typeof VERDICT_STATUSES)[number]

/**
 * Names where a generation decodes, one of the `HOST_MODES` members.
 *
 * @remarks
 * `'local'` decodes on the local host alone and `'remote'` on the remote host alone. `'draft'`
 * drafts on the local host for a remote verifier, and `'verify'` verifies on the local host behind
 * a remote drafter.
 *
 * @example
 * ```ts
 * const mode: HostMode = 'draft'
 * ```
 */
export type HostMode = (typeof HOST_MODES)[number]

/**
 * Names one side of a coordinated generation, one of the `HOST_SIDES` members.
 *
 * @example
 * ```ts
 * const side: HostSide = 'remote'
 * ```
 */
export type HostSide = (typeof HOST_SIDES)[number]

/**
 * Names the WebAssembly SIMD support a host offers, one of the `HOST_SIMDS` members.
 *
 * @remarks
 * `'relaxed'` names relaxed SIMD, `'fixed'` fixed-width 128-bit SIMD alone, and `'none'` no SIMD.
 *
 * @example
 * ```ts
 * const simd: HostSimd = 'relaxed'
 * ```
 */
export type HostSimd = (typeof HOST_SIMDS)[number]

/**
 * Names why the host chooser refuses a remote mode, one of the `HOST_REFUSALS` members.
 *
 * @remarks
 * `'binding'` names a remote host that holds a different base, `'memory'` a host without the memory
 * the model needs, `'latency'` a link whose round trip outweighs the gain, and `'slope'` a verifier
 * whose cost per extra verified row leaves speculation no gain.
 *
 * @example
 * ```ts
 * const refusal: HostRefusal = 'latency'
 * ```
 */
export type HostRefusal = (typeof HOST_REFUSALS)[number]

/**
 * Names the storage format of a resting `DeltaSnapshot`, one of the `DELTA_FORMATS` members.
 *
 * @remarks
 * `'F32'` keeps full single precision, `'F16'` narrows to IEEE-754 binary16, and `'Q8_0'` stores
 * 32-value blocks of a binary16 scale and signed 8-bit values. `'Q8_0'` is opt-in and never a
 * default.
 *
 * @example
 * ```ts
 * const format: DeltaSnapshotFormat = 'F16'
 * ```
 */
export type DeltaSnapshotFormat = (typeof DELTA_FORMATS)[number]

/**
 * Configures one `draft` round: the prefix tokens, the proposal count, the sampler, and the early
 * stop margin.
 *
 * @remarks
 * The prefix holds token ids only. Without `sampler`, or with a `temperature` of `0`, the round is
 * greedy. The signal is the trailing parameter of `draft`, not a member of the input.
 *
 * @example
 * ```ts
 * const input: DraftInput = { tokens: Uint32Array.of(1, 2, 3), count: 4, margin: 2 }
 * ```
 */
export interface DraftInput {
	/** Holds the prefix token ids the round drafts after. */
	readonly tokens: Uint32Array | readonly number[]
	/** Holds the most proposals the round drafts. */
	readonly count?: number
	/** Holds the sampler options the drafter draws with; absent, the round is greedy. */
	readonly sampler?: SamplerOptions
	/** Ends the round early when the top-two logit gap falls under it. */
	readonly margin?: number
}

/**
 * Carries one drafted round from a drafter to a verifier, addressed by its binding key and prefix
 * length.
 *
 * @remarks
 * The round carries token ids only, so it crosses any transport as plain data. A sampled round's
 * proposals each carry the exact sparse distribution, at most `DRAFT_SPARSE_LIMIT` ids, the
 * drafter drew from; a greedy round's verifier reads the proposal tokens alone.
 *
 * @example
 * ```ts
 * const round: DraftRound = { binding, tokens: Uint32Array.of(1, 2, 3), past: 3, proposals: [], greedy: true, sampler: {} }
 * ```
 */
export interface DraftRound {
	/** Holds the drafter's binding key. */
	readonly binding: BindingKey
	/** Holds the prefix token ids the round drafts after. */
	readonly tokens: Uint32Array
	/** Holds the prefix length the round drafts after, in cache rows. */
	readonly past: number
	/** Holds each proposal and the distribution it was drawn from, in draft order. */
	readonly proposals: readonly DraftProposal[]
	/** True if the round drafted by highest logit; false if it drew from `sampler`. */
	readonly greedy: boolean
	/** Holds the sampler options the drafter drew with, which the verifier's sampler reuses. */
	readonly sampler: SamplerOptions
	/** Holds an 8-byte prefix stamp carried on prefix-less wire rounds so equal-length prefixes never collide. */
	readonly stamp?: Uint8Array | undefined
}

/**
 * Carries a verifier's answer to one drafted round: the kept proposals and the token after them.
 *
 * @remarks
 * `token` is the verifier's correction where it rejects a proposal and its bonus token where it
 * keeps every proposal. A `'missing'` verdict holds no settled tokens: its `accepted` is `0` and
 * the round is resent with its prefix tokens.
 *
 * @example
 * ```ts
 * const verdict: DraftVerdict = { past: 3, accepted: 2, token: 7, status: 'settled', elapsed: 12 }
 * ```
 */
export interface DraftVerdict {
	/** Holds the prefix length of the round the verdict answers. */
	readonly past: number
	/** Holds the number of leading proposals the verifier kept. */
	readonly accepted: number
	/** Holds the token the verifier draws after the kept proposals. */
	readonly token: number
	/** Names whether the verifier settled the round or lacked its prefix. */
	readonly status: VerdictStatus
	/** Holds the verifier's forward time in milliseconds. */
	readonly elapsed: number
}

/**
 * Verifies drafted rounds, local or remote: the one seam a speculator drives its verifier through.
 *
 * @example
 * ```ts
 * const verifier: VerifierInterface = { couple: (round) => target.couple?.(round) ?? Promise.reject(error) }
 * ```
 */
export interface VerifierInterface {
	/**
	 * Verifies a drafted round and settles its accepted prefix and the following token.
	 *
	 * @param round - The drafted round to verify
	 * @param signal - Cancels the verification; it then rejects with the `ABORT` code
	 * @returns The verdict over the round
	 *
	 * @example
	 * ```ts
	 * const verdict = await verifier.couple(round)
	 * ```
	 */
	couple(round: DraftRound, signal?: AbortSignal): Promise<DraftVerdict>
}

/**
 * Configures one `save`: the cache page format and the delta snapshot format.
 *
 * @remarks
 * On a strict backbone both default to `'F32'`, and any other format is refused with the `BINDING`
 * code. Otherwise `format` defaults to `'Q8_0'` and `delta` to `'F16'`; a `'Q8_0'` delta is opt-in.
 *
 * @example
 * ```ts
 * const input: SaveInput = { format: 'F16', delta: 'F16' }
 * ```
 */
export interface SaveInput {
	/** Holds the attention cache page format of the snapshot. */
	readonly format?: CacheFormat
	/** Holds the hybrid delta snapshot format of the snapshot. */
	readonly delta?: DeltaSnapshotFormat
}

/**
 * Carries a backbone's cached prefix as portable data, so a local and a remote backbone hand a
 * conversation to each other, image embeddings included.
 *
 * @remarks
 * `pages` holds the packed attention cache rows in `format`, in page order, and is empty for a
 * backbone with no attention block. `delta` holds the hybrid delta state at `tokens.length` rows
 * and is absent for a backbone with no delta block. The snapshot carries no compression.
 *
 * @example
 * ```ts
 * const snapshot: CacheSnapshot = { binding, tokens: Uint32Array.of(1, 2), format: 'F32', pages: [] }
 * ```
 */
export interface CacheSnapshot {
	/** Holds the saving backbone's binding key. */
	readonly binding: BindingKey
	/** Holds the cached prefix token ids, one per cache row. */
	readonly tokens: Uint32Array
	/** Holds the attention cache page format of `pages`. */
	readonly format: CacheFormat
	/** Holds the packed attention cache page bytes, in page order. */
	readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
	/** Holds the hybrid delta snapshot, absent for a backbone with no delta block. */
	readonly delta?: DeltaSnapshot
}

/**
 * Carries how sure one next-token draw is: the top probability, the top-two margin, and the
 * entropy of the candidates.
 *
 * @example
 * ```ts
 * const confidence: TokenConfidence = { probability: 0.9, margin: 3.2, entropy: 0.4 }
 * ```
 */
export interface TokenConfidence {
	/** Holds the top candidate's probability. */
	readonly probability: number
	/** Holds the top-two logit gap, the reading `DraftInput.margin` bounds. */
	readonly margin: number
	/** Holds the Shannon entropy of the candidate distribution. */
	readonly entropy: number
}

/**
 * Carries a host's measured decode, verify, and prefill rates.
 *
 * @example
 * ```ts
 * const rates: HostRates = { decode: 25, slope: 0.1, prefill: 900 }
 * ```
 */
export interface HostRates {
	/** Milliseconds per decoded token. */
	readonly decode: number
	/** Marginal cost of one more verified row, as a share of one decode. */
	readonly slope: number
	/** Prefill tokens per second. */
	readonly prefill: number
}

/**
 * Carries what one host offers a generation: its device, threads, isolation, SIMD, memory, base,
 * and measured rates.
 *
 * @remarks
 * The reading is plain data, so the host chooser reads a local and a remote reading alike.
 *
 * @example
 * ```ts
 * const reading: HostReading = { threads: 8, isolated: true, simd: 'relaxed' }
 * ```
 */
export interface HostReading {
	/** Holds the graphics device reading, absent where the host has no adapter. */
	readonly device?: DeviceReading
	/** Holds the number of threads the host runs kernels on. */
	readonly threads: number
	/** True if the host is cross-origin isolated, so its threads share memory; false otherwise. */
	readonly isolated: boolean
	/** Holds the WebAssembly SIMD support of the host. */
	readonly simd: HostSimd
	/** Holds the bytes of memory the host offers the model. */
	readonly memory?: number
	/** Holds the digest of the base model the host holds. */
	readonly base?: Digest
	/** Holds the host's measured rates. */
	readonly rates?: HostRates
}

/**
 * Carries a measured link between the local and the remote host.
 *
 * @example
 * ```ts
 * const link: LinkReading = { latency: 20, up: 1_250_000, down: 12_500_000 }
 * ```
 */
export interface LinkReading {
	/** Round-trip milliseconds. */
	readonly latency: number
	/** Bytes per second toward the peer. */
	readonly up: number
	/** Bytes per second from the peer. */
	readonly down: number
}

/**
 * Carries what `computeDraftCount` weighs: the acceptance rate, the draft and verify costs, the
 * verifier slope, the link, and the round's wire size.
 *
 * @example
 * ```ts
 * const input: DraftCountInput = { acceptance: 0.7, draft: 4, verify: 25, slope: 0.1, link, bytes: 2048 }
 * ```
 */
export interface DraftCountInput {
	/** Holds the share of proposals the verifier keeps, from 0 to 1. */
	readonly acceptance: number
	/** Holds the drafter's milliseconds per proposal. */
	readonly draft: number
	/** Holds the verifier's milliseconds per decoded token. */
	readonly verify: number
	/** Holds the marginal cost of one more verified row, as a share of one decode. */
	readonly slope: number
	/** Holds the link the round crosses. */
	readonly link: LinkReading
	/** Holds the bytes one round sends. */
	readonly bytes: number
}

/**
 * Carries what `chooseHost` judges: the local and remote readings, the link, the prompt length,
 * and the expected acceptance rate.
 *
 * @remarks
 * Without `remote` or `link`, the chooser decodes and prefills on the local host.
 *
 * @example
 * ```ts
 * const input: HostChoiceInput = { local, remote, link, prompt: 512, acceptance: 0.7 }
 * ```
 */
export interface HostChoiceInput {
	/** Holds the local host's reading. */
	readonly local: HostReading
	/** Holds the remote host's reading, absent where no peer answers. */
	readonly remote?: HostReading
	/** Holds the link to the remote host, absent where no peer answers. */
	readonly link?: LinkReading
	/** Holds the prompt length in tokens. */
	readonly prompt: number
	/** Holds the expected share of proposals the verifier keeps, from 0 to 1. */
	readonly acceptance?: number
}

/**
 * Carries the host chooser's verdict: the decode mode, the prefill side, the proposal count, and
 * each refused remote mode's reason.
 *
 * @example
 * ```ts
 * const choice: HostChoiceResult = { decode: 'local', prefill: 'local', count: 0, refusals: ['latency'] }
 * ```
 */
export interface HostChoiceResult {
	/** Names where the generation decodes. */
	readonly decode: HostMode
	/** Names the side that prefills the prompt. */
	readonly prefill: HostSide
	/** Holds the proposals per round, `0` where speculation loses. */
	readonly count: number
	/** Holds why each refused remote mode was refused. */
	readonly refusals: readonly HostRefusal[]
}

/**
 * Decodes one image file's bytes into an 8-bit RGB raster for an infer provider's encoder.
 *
 * @remarks
 * An `InferProvider` calls it through its `decoder` option for each image of a request, after the
 * image's header names a PNG, JPEG, WebP, or GIF file, and checks the signal before and after each
 * call. A thrown `ImageError` from `@orkestrel/image` maps to an `InferError` with the `ABORT`
 * code for its own `ABORT` code, the `ARGUMENT` code for its own `ARGUMENT` code, and with the
 * `FORMAT` code otherwise.
 *
 * @example
 * ```ts
 * const handler: ImageDecodeHandler = (bytes, signal) => decodeWebImage(bytes, signal)
 * ```
 */
export type ImageDecodeHandler = (
	bytes: Uint8Array,
	signal?: AbortSignal,
) => Raster | Promise<Raster>

/**
 * Answers one peer frame with its reply frame: the whole transport contract between a local peer
 * and a remote backbone.
 *
 * @remarks
 * Frames are resendable and addressed by binding key and prefix length, so any transport that
 * carries bytes carries them. A fault crosses as a reply frame, not a rejection.
 *
 * @example
 * ```ts
 * const handler: PeerHandler = (frame, signal) => servePeer(frame, { backbone }, signal)
 * ```
 */
export type PeerHandler = (frame: Uint8Array, signal?: AbortSignal) => Promise<Uint8Array>

/**
 * Configures the answering side of a peer: the backbone it serves and its prefix slots.
 *
 * @example
 * ```ts
 * const options: PeerHandlerOptions = { backbone, slots: 8 }
 * ```
 */
export interface PeerHandlerOptions {
	/** Holds the backbone that answers each frame. */
	readonly backbone: BackboneInterface
	/** Holds the most prefixes the handler keeps. Default: `PEER_SLOTS`. */
	readonly slots?: number
}

/**
 * Configures the calling side of a peer: its handler, its binding key, and its call bound.
 *
 * @example
 * ```ts
 * const options: PeerOptions = { handler, binding, timeout: 5_000 }
 * ```
 */
export interface PeerOptions {
	/** Holds the handler that carries each frame to the remote backbone. */
	readonly handler: PeerHandler
	/** Holds the binding key every frame carries. */
	readonly binding: BindingKey
	/** Holds the milliseconds one call may take before it rejects. */
	readonly timeout?: number
}

/**
 * Carries a peer probe's answer: the remote host's reading and the measured link.
 *
 * @example
 * ```ts
 * const probe: PeerProbe = { reading, link }
 * ```
 */
export interface PeerProbe {
	/** Holds the remote host's reading. */
	readonly reading: HostReading
	/** Holds the link measured by the probe. */
	readonly link: LinkReading
}

/**
 * Drives a remote backbone through a `PeerHandler`: probes it, prefills on it, and verifies rounds
 * on it.
 *
 * @remarks
 * `couple` resends a round with its prefix tokens one time where the verdict is `'missing'`; a
 * second `'missing'` rejects with the `SOURCE` code.
 *
 * @example
 * ```ts
 * const peer: PeerInterface = createPeer({ handler, binding })
 * const { link } = await peer.probe()
 * ```
 */
export interface PeerInterface extends VerifierInterface {
	/**
	 * Reads the remote host and measures the link.
	 *
	 * @param signal - Cancels the probe; it then rejects with the `ABORT` code
	 * @returns The remote host's reading and the measured link
	 *
	 * @example
	 * ```ts
	 * const { reading, link } = await peer.probe()
	 * ```
	 */
	probe(signal?: AbortSignal): Promise<PeerProbe>
	/**
	 * Prefills a prompt on the remote backbone and returns its cache snapshot.
	 *
	 * @param tokens - The prompt token ids
	 * @param input - The optional cache page format and delta snapshot format
	 * @param signal - Cancels the prefill; it then rejects with the `ABORT` code
	 * @returns The remote backbone's snapshot of the prefilled prompt
	 *
	 * @example
	 * ```ts
	 * const snapshot = await peer.prefill(prompt, { format: 'F16' })
	 * ```
	 */
	prefill(
		tokens: Uint32Array | readonly number[],
		input?: SaveInput,
		signal?: AbortSignal,
	): Promise<CacheSnapshot>
	/**
	 * Destroys the peer; later calls reject with the `DESTROYED` code.
	 *
	 * @returns A promise that settles when the peer is destroyed
	 *
	 * @example
	 * ```ts
	 * await peer.destroy()
	 * ```
	 */
	destroy(): Promise<void>
}

/**
 * Names the events a speculator emits, each to its listener's arguments.
 *
 * @remarks
 * `round` reports each verdict a round settles, before the generator yields its tokens.
 *
 * @example
 * ```ts
 * const on: EmitterHooks<SpeculatorEventMap> = { round: (verdict) => void verdict.accepted }
 * ```
 */
export type SpeculatorEventMap = {
	readonly round: readonly [verdict: DraftVerdict]
}

/**
 * Configures a speculator: its drafter, its verifier, the proposal count, the early stop margin,
 * and its listeners.
 *
 * @example
 * ```ts
 * const options: SpeculatorOptions = { drafter, verifier: peer, count: 4 }
 * ```
 */
export interface SpeculatorOptions {
	/** Holds the backbone that drafts each round. */
	readonly drafter: BackboneInterface
	/** Holds the local or remote verifier that couples each round. */
	readonly verifier: VerifierInterface
	/** Holds the most proposals per round. */
	readonly count?: number
	/** Ends a round early when the top-two logit gap falls under it. */
	readonly margin?: number
	/** Holds the listeners attached at creation. */
	readonly on?: EmitterHooks<SpeculatorEventMap>
	/** Handles an error a listener throws. */
	readonly error?: EmitterErrorHandler
}

/**
 * Generates tokens by drafting on one backbone and verifying on a local or remote verifier, with
 * the target's exact greedy tokens and, at positive temperature, the target's marginal.
 *
 * @example
 * ```ts
 * const speculator: SpeculatorInterface = createSpeculator({ drafter, verifier: peer })
 * const tokens = await Array.fromAsync(speculator.generate(prompt, { limit: 8 }))
 * ```
 */
export interface SpeculatorInterface {
	/** Holds the emitter that reports each settled round. */
	readonly emitter: EmitterInterface<SpeculatorEventMap>
	/**
	 * Generates token ids after a prompt, drafting and verifying each round.
	 *
	 * @remarks
	 * Matches `BackboneInterface.generate`, so a provider drives it unchanged. A prompt that holds an
	 * image embedding is refused with the `UNSUPPORTED` code.
	 *
	 * @param sequence - The prompt's token ids
	 * @param options - The sampler, the cap on generated tokens, and the slot key
	 * @param signal - Cancels the generation; the pending `next()` then rejects with the `ABORT` code
	 * @returns A generator of each settled token id, returning why the generation ended
	 *
	 * @example
	 * ```ts
	 * const tokens = await Array.fromAsync(speculator.generate(prompt, { limit: 8 }))
	 * ```
	 */
	generate(
		sequence: readonly SequenceEntry[],
		options?: GenerationOptions,
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult>
	/**
	 * Destroys the speculator; later calls reject with the `DESTROYED` code.
	 *
	 * @returns A promise that settles when the speculator is destroyed
	 *
	 * @example
	 * ```ts
	 * await speculator.destroy()
	 * ```
	 */
	destroy(): Promise<void>
}

/**
 * Names a CLIP transformer feed-forward activation function, one of `CLIP_ACTIVATIONS`.
 *
 * @example
 * ```ts
 * const activation: CLIPActivation = 'quickgelu'
 * ```
 */
export type CLIPActivation = (typeof CLIP_ACTIVATIONS)[number]

/**
 * Names a diffusion schedule's prediction target convention, one of `DIFFUSER_PREDICTIONS`.
 *
 * @example
 * ```ts
 * const prediction: DiffuserPrediction = 'epsilon'
 * ```
 */
export type DiffuserPrediction = (typeof DIFFUSER_PREDICTIONS)[number]

/**
 * Names a diffusion schedule's discrete timestep spacing rule, one of `DIFFUSER_SPACINGS`; mirrors
 * `scheduler_config.json` `timestep_spacing`.
 *
 * @example
 * ```ts
 * const spacing: DiffuserSpacing = 'trailing'
 * ```
 */
export type DiffuserSpacing = (typeof DIFFUSER_SPACINGS)[number]

/**
 * Names a WebGPU compute kernel key prepared by a `GraphicsDiffuser`, one of `DIFFUSER_PROGRAMS`.
 *
 * @example
 * ```ts
 * const program: DiffuserProgram = 'groupnorm'
 * ```
 */
export type DiffuserProgram = (typeof DIFFUSER_PROGRAMS)[number]

/**
 * Names a diffusion pipeline component a LoRA adapter pair modifies, one of
 * `DIFFUSER_ADAPTER_TARGETS`.
 *
 * @example
 * ```ts
 * const target: DiffuserAdapterTarget = 'unet'
 * ```
 */
export type DiffuserAdapterTarget = (typeof DIFFUSER_ADAPTER_TARGETS)[number]

/**
 * Carries an encoded NHWC diffusion latent tensor alongside its spatial and channel dimensions.
 *
 * @example
 * ```ts
 * const latent: DiffuserLatent = {
 * 	width: 64,
 * 	height: 64,
 * 	channels: 4,
 * 	samples: new Float32Array(64 * 64 * 4),
 * }
 * ```
 */
export interface DiffuserLatent {
	/** Holds the latent width in spatial elements (`imageWidth / 8`). */
	readonly width: number
	/** Holds the latent height in spatial elements (`imageHeight / 8`). */
	readonly height: number
	/** Holds the latent channel count (`4` for Stable Diffusion checkpoints). */
	readonly channels: number
	/** Holds the NHWC `[height, width, channels]` scaled latent values in single precision. */
	readonly samples: Float32Array<ArrayBuffer>
}

/**
 * Carries one low-rank LoRA matrix pair targeting a canonical CLIP or UNet weight tensor.
 *
 * @remarks
 * `name` is the canonical tensor weight key within `target` (`'clip'` or `'unet'`). `down` holds
 * the `[rank, columns]` row-major projection and `up` holds the `[rows, rank]` row-major
 * projection, both in single precision over unshared `ArrayBuffer` storage.
 *
 * @example
 * ```ts
 * const pair: DiffuserAdapterPair = {
 * 	target: 'unet',
 * 	name: 'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight',
 * 	rows: 320,
 * 	columns: 320,
 * 	rank: 4,
 * 	alpha: 4,
 * 	down: new Float32Array(4 * 320),
 * 	up: new Float32Array(320 * 4),
 * }
 * ```
 */
export interface DiffuserAdapterPair {
	/** Names the diffusion component (`'clip'` or `'unet'`) this pair adapts. */
	readonly target: DiffuserAdapterTarget
	/** Holds the canonical base weight tensor name within `target`. */
	readonly name: string
	/** Holds the output row count of the adapted base weight tensor. */
	readonly rows: number
	/** Holds the input column count of the adapted base weight tensor. */
	readonly columns: number
	/** Holds the low-rank inner dimension shared by `down` and `up`. */
	readonly rank: number
	/** Holds the positive scaling numerator applied as `scale * (alpha / rank)`. */
	readonly alpha: number
	/** Holds the `[rank, columns]` row-major down-projection weights in single precision. */
	readonly down: Float32Array<ArrayBuffer>
	/** Holds the `[rows, rank]` row-major up-projection weights in single precision. */
	readonly up: Float32Array<ArrayBuffer>
}

/**
 * Configures an immutable diffusion LoRA adapter from its file digest, low-rank pairs, and
 * optional scale multiplier.
 *
 * @remarks
 * `scale` defaults to `1`; `0` disables weight merging while keeping pair validation active.
 *
 * @example
 * ```ts
 * const options: DiffuserAdapterOptions = { digest, pairs, scale: 1 }
 * ```
 */
export interface DiffuserAdapterOptions {
	/** Holds the 64-character lowercase SHA-256 digest of the adapter source bytes. */
	readonly digest: Digest
	/** Holds the non-empty list of low-rank CLIP and UNet projection pairs. */
	readonly pairs: readonly DiffuserAdapterPair[]
	/** Holds the optional finite scale multiplier. Default: `1`. */
	readonly scale?: number
}

/**
 * Holds an immutable diffusion LoRA adapter whose low-rank pairs merge into CLIP and UNet weights
 * at load time.
 *
 * @remarks
 * `scaled` returns a fresh immutable adapter view sharing the underlying `down` and `up` typed
 * arrays with zero weight copying.
 *
 * @example
 * ```ts
 * const halved = adapter.scaled(0.5)
 * halved.scale // 0.5
 * ```
 */
export interface DiffuserAdapterInterface {
	/** Holds the 64-character lowercase SHA-256 digest of the adapter source bytes. */
	readonly digest: Digest
	/** Holds the active finite scale multiplier. */
	readonly scale: number
	/** Holds the immutable list of low-rank CLIP and UNet projection pairs. */
	readonly pairs: readonly DiffuserAdapterPair[]
	/**
	 * Returns a fresh immutable adapter view with another finite scale, sharing every pair's weight
	 * arrays.
	 *
	 * @param scale - The finite scale multiplier for the returned view
	 * @returns The scaled adapter view
	 *
	 * @example
	 * ```ts
	 * const disabled = adapter.scaled(0)
	 * disabled.scale // 0
	 * ```
	 */
	scaled(scale: number): DiffuserAdapterInterface
}

/**
 * Configures `createDiffuserAdapter` when loading a diffusion LoRA safetensors checkpoint.
 *
 * @example
 * ```ts
 * const input: DiffuserAdapterInput = { scale: 0.75 }
 * ```
 */
export interface DiffuserAdapterInput {
	/** Holds the optional finite scale multiplier. Default: `1`. */
	readonly scale?: number
	/** Holds an optional fallback positive finite alpha for pairs that omit a `.alpha` tensor. */
	readonly alpha?: number
	/** Cancels the adapter read, rejecting with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Describes a CLIP text encoder's transformer dimensions, activation, and token boundaries.
 *
 * @example
 * ```ts
 * const clip: CLIPArchitecture = {
 * 	vocabulary: 49_408,
 * 	length: 77,
 * 	dimension: 768,
 * 	heads: 12,
 * 	layers: 12,
 * 	feedforward: 3072,
 * 	activation: 'quickgelu',
 * 	skip: 1,
 * 	norm: true,
 * 	epsilon: 1e-5,
 * 	begin: 49_406,
 * 	end: 49_407,
 * 	pad: 49_407,
 * }
 * ```
 */
export interface CLIPArchitecture {
	/** Holds the token vocabulary count. */
	readonly vocabulary: number
	/** Holds the fixed sequence context length in tokens. */
	readonly length: number
	/** Holds the embedding and hidden state width. */
	readonly dimension: number
	/** Holds the attention head count per block. */
	readonly heads: number
	/** Holds the transformer layer count in the checkpoint. */
	readonly layers: number
	/** Holds the feed-forward intermediate width. */
	readonly feedforward: number
	/** Names the feed-forward activation function. */
	readonly activation: CLIPActivation
	/** Holds the trailing layers skipped from the top, 1 for final layer or 2 for penultimate. */
	readonly skip: number
	/** If `true`, applies the final layer normalization after skipping. */
	readonly norm: boolean
	/** Holds the layer normalization variance constant. */
	readonly epsilon: number
	/** Holds the beginning-of-text token id. */
	readonly begin: number
	/** Holds the end-of-text token id. */
	readonly end: number
	/** Holds the padding token id. */
	readonly pad: number
}

/**
 * Describes one resolution stage of a conditional UNet encoder/decoder tower.
 *
 * @example
 * ```ts
 * const stage: UNetStage = {
 * 	channels: 320,
 * 	layers: 2,
 * 	transformers: 1,
 * 	heads: 8,
 * 	head: 40,
 * 	downsample: true,
 * }
 * ```
 */
export interface UNetStage {
	/** Holds the channel count across this resolution stage. */
	readonly channels: number
	/** Holds the residual block count per down pass at this stage. */
	readonly layers: number
	/** Holds the spatial transformer depth per attention block, or 0 when absent. */
	readonly transformers: number
	/** Holds the attention head count when transformers are present. */
	readonly heads: number
	/** Holds the width per attention head when transformers are present. */
	readonly head: number
	/** If `true`, appends a spatial downsampler after the stage in the down tower. */
	readonly downsample: boolean
	/** If `true`, the block's first attention layer reads text conditioning (`only_cross_attention`). */
	readonly cross?: boolean
}

/**
 * Describes the optional bottleneck middle block of a conditional UNet.
 *
 * @example
 * ```ts
 * const middle: UNetMiddle = { transformers: 1, heads: 8, head: 160 }
 * ```
 */
export interface UNetMiddle {
	/** Holds the spatial transformer depth between the two middle residual blocks. */
	readonly transformers: number
	/** Holds the attention head count. */
	readonly heads: number
	/** Holds the width per attention head. */
	readonly head: number
}

/**
 * Describes a conditional 2D diffusion UNet backbone's dimensions, normalization, and stage topology.
 *
 * @example
 * ```ts
 * const unet: UNetArchitecture = {
 * 	channels: 4,
 * 	model: 320,
 * 	time: 1280,
 * 	context: 768,
 * 	groups: 32,
 * 	epsilon: 1e-5,
 * 	linear: false,
 * 	stages: [{ channels: 320, layers: 2, transformers: 1, heads: 8, head: 40, downsample: true }],
 * }
 * ```
 */
export interface UNetArchitecture {
	/** Holds the input and output latent channel count. */
	readonly channels: number
	/** Holds the base channel width after the input stem convolution. */
	readonly model: number
	/** Holds the timestep embedding projection width. */
	readonly time: number
	/** Holds the cross-attention text conditioning width. */
	readonly context: number
	/** Holds the group count for GroupNorm layers. */
	readonly groups: number
	/** Holds the GroupNorm variance constant. */
	readonly epsilon: number
	/** If `true`, projects transformer inputs and outputs through linear layers rather than 1x1 convolutions. */
	readonly linear: boolean
	/** Lists the resolution stages from highest resolution to bottleneck. */
	readonly stages: readonly UNetStage[]
	/** Describes the bottleneck middle block, or undefined when omitted by distilled models. */
	readonly middle?: UNetMiddle
	/** Holds the sinusoidal guidance projection width (`time_cond_proj_dim`) for guidance-distilled checkpoints, or undefined when absent. */
	readonly guidance?: number
	/** Holds the UNet input stem channel count (`9` for native inpainting checkpoints), defaulting to `channels` when omitted. */
	readonly inputs?: number
}

/**
 * Describes a variational autoencoder latent-to-pixel decoder topology and scaling constants.
 *
 * @example
 * ```ts
 * const vae: VAEArchitecture = {
 * 	channels: 4,
 * 	out: 3,
 * 	scale: 0.18215,
 * 	shift: 0,
 * 	groups: 32,
 * 	epsilon: 1e-6,
 * 	stages: [512, 512, 256, 128],
 * 	layers: [3, 3, 3, 3],
 * 	attention: true,
 * 	post: true,
 * }
 * ```
 */
export interface VAEArchitecture {
	/** Holds the input latent channel count. */
	readonly channels: number
	/** Holds the decoded color channel count. */
	readonly out: number
	/** Holds the latent divisor (`scaling_factor`) applied as `latents / scale + shift` prior to decoding. */
	readonly scale: number
	/** Holds the latent offset (`shift_factor`) added after dividing by `scale`. */
	readonly shift: number
	/** Holds the group count for GroupNorm layers, or `0` when normalization is omitted. */
	readonly groups: number
	/** Holds the GroupNorm variance constant. */
	readonly epsilon: number
	/** Lists the channel widths per decoder stage from latent bottleneck to pixel output. */
	readonly stages: readonly number[]
	/** Lists residual block counts per decoder stage (`[3, 3, 3, 3]` for `AutoencoderKL`, `[3, 3, 3, 1]` for `AutoencoderTiny`). */
	readonly layers: readonly number[]
	/** If `true`, includes a middle self-attention block prior to up stages. */
	readonly attention: boolean
	/** If `true`, applies the post-quantization 1x1 convolution at decoder entry. */
	readonly post: boolean
	/** If `true`, selects the three-convolution `relu` residual decoder used by `AutoencoderTiny` (`TAESD`); default `false`. */
	readonly tiny?: boolean
	/** If `true`, the loaded weights include the VAE encoder tower required for `encode`, image-to-image, and inpainting. */
	readonly encoder?: boolean
	/** If `true`, the VAE encoder applies the pre-quantization `quant_conv` 1x1 convolution. */
	readonly pre?: boolean
	/** If `true`, VAE encoder downsamplers use asymmetric right/bottom padding rather than symmetric padding. */
	readonly padded?: boolean
}

/**
 * Configures a diffusion noise schedule's forward beta bounds and default inference settings.
 *
 * @example
 * ```ts
 * const schedule: DiffuserScheduleOptions = {
 * 	prediction: 'epsilon',
 * 	timesteps: 1000,
 * 	start: 0.00085,
 * 	end: 0.012,
 * 	spacing: 'trailing',
 * 	rescale: false,
 * 	steps: 4,
 * 	guidance: 1,
 * }
 * ```
 */
export interface DiffuserScheduleOptions {
	/** Names whether the model predicts noise, velocity, or the clean sample. */
	readonly prediction: DiffuserPrediction
	/** Holds the training noise schedule length (`num_train_timesteps`). */
	readonly timesteps: number
	/** Holds the scaled-linear schedule start variance (`beta_start`). */
	readonly start: number
	/** Holds the scaled-linear schedule end variance (`beta_end`). */
	readonly end: number
	/** Names the discrete timestep selection spacing strategy; mirrors `scheduler_config.json` `timestep_spacing`. */
	readonly spacing: DiffuserSpacing
	/** If `true`, enforces zero terminal SNR at the final training timestep. */
	readonly rescale: boolean
	/** Holds the default denoising step count. */
	readonly steps: number
	/** Holds the default guidance scale; models with `UNetArchitecture.guidance` embed `guidance - 1` in one pass, while others run a second unconditional pass when it exceeds `1`. */
	readonly guidance: number
}

/**
 * Bundles every component architecture of a latent text-to-image diffusion model.
 *
 * @example
 * ```ts
 * const architecture: DiffuserArchitecture = { clip, unet, vae, schedule }
 * ```
 */
export interface DiffuserArchitecture {
	/** Describes the text encoder component. */
	readonly clip: CLIPArchitecture
	/** Describes the denoising UNet component. */
	readonly unet: UNetArchitecture
	/** Describes the latent decoder component. */
	readonly vae: VAEArchitecture
	/** Configures the noise schedule defaults. */
	readonly schedule: DiffuserScheduleOptions
}

/**
 * Carries exact precomputed linear coefficients for one denoising update step.
 *
 * @example
 * ```ts
 * const step: DiffuserStep = { timestep: 999, input: 0.068, state: 0, output: 1.002, noise: 0 }
 * ```
 */
export interface DiffuserStep {
	/** Holds the integer conditioning timestep supplied to the UNet. */
	readonly timestep: number
	/** Holds the multiplier scaling the noisy latent before UNet evaluation. */
	readonly input: number
	/** Holds the multiplier applied to the current latent sample during the update. */
	readonly state: number
	/** Holds the multiplier applied to the UNet prediction during the update. */
	readonly output: number
	/** Holds the stochastic noise standard deviation added after the update. */
	readonly noise: number
}

/**
 * Holds the initial noise multiplier and ordered per-step coefficients of a denoising trajectory.
 *
 * @example
 * ```ts
 * const schedule: DiffuserSchedule = { scale: 14.6146, steps: [] }
 * ```
 */
export interface DiffuserSchedule {
	/** Holds the initial standard-normal latent scale (`init_noise_sigma`). */
	readonly scale: number
	/** Lists the denoising steps in execution order. */
	readonly steps: readonly DiffuserStep[]
}

/**
 * Reports progress after completing one denoising step during image generation.
 *
 * @example
 * ```ts
 * const progress: DiffuserProgress = { step: 1, steps: 4, timestep: 999 }
 * ```
 */
export interface DiffuserProgress {
	/** Holds the 1-based index of the completed step. */
	readonly step: number
	/** Holds the total scheduled step count. */
	readonly steps: number
	/** Holds the timestep value evaluated in the completed step. */
	readonly timestep: number
}

/**
 * Handles step-level progress updates emitted during diffusion generation.
 *
 * @example
 * ```ts
 * const handler: DiffuserProgressHandler = (progress) => void progress.step
 * ```
 */
export type DiffuserProgressHandler = (progress: DiffuserProgress) => void

/**
 * Locates one stored tensor in a diffusion model's linear weight memory.
 *
 * @example
 * ```ts
 * const tensor: DiffuserTensor = {
 * 	offset: 0,
 * 	bytes: 2048,
 * 	rows: 32,
 * 	columns: 32,
 * 	format: 'F16',
 * 	shape: [32, 32],
 * }
 * ```
 */
export interface DiffuserTensor {
	/** Holds the byte offset into the diffusion `WebAssembly.Memory`. */
	readonly offset: number
	/** Holds the stored byte span of the tensor. */
	readonly bytes: number
	/** Holds the matrix row count (outer dimension). */
	readonly rows: number
	/** Holds the matrix column count (innermost reduction dimension). */
	readonly columns: number
	/** Names the stored numerical representation of the tensor bytes. */
	readonly format: GGUFFormat
	/** Holds the logical tensor extents in row-major order. */
	readonly shape: readonly number[]
}

/**
 * Maps component tensor names to their offsets and shapes inside a diffusion model's memory.
 *
 * @example
 * ```ts
 * const weights: DiffuserWeights = { clip: new Map(), unet: new Map(), vae: new Map(), length: 0 }
 * ```
 */
export interface DiffuserWeights {
	/** Maps CLIP text encoder tensor names to their stored descriptors. */
	readonly clip: ReadonlyMap<string, DiffuserTensor>
	/** Maps conditional UNet tensor names to their stored descriptors. */
	readonly unet: ReadonlyMap<string, DiffuserTensor>
	/** Maps VAE decoder tensor names to their stored descriptors. */
	readonly vae: ReadonlyMap<string, DiffuserTensor>
	/** Holds the total byte span occupied by all packed weights. */
	readonly length: number
}

/**
 * Carries contiguous byte offsets separating weight and workspace regions inside diffusion memory.
 *
 * @example
 * ```ts
 * const layout: DiffuserLayout = {
 * 	weights: 0,
 * 	activations: 8192,
 * 	quantized: 16_384,
 * 	length: 20_480,
 * }
 * ```
 */
export interface DiffuserLayout {
	/** Holds the base byte offset where packed weights start. */
	readonly weights: number
	/** Holds the byte offset of the single-precision activation and strip-im2col workspace region. */
	readonly activations: number
	/** Holds the byte offset of the quantized input-row scratch region for block matrix multiplies. */
	readonly quantized: number
	/** Holds the total byte length spanning weights and workspace reservations. */
	readonly length: number
}

/**
 * Holds the runtime memory, optional compiled module, mode flags, and architecture for a diffuser.
 *
 * @example
 * ```ts
 * const context: DiffuserContext = { memory, strict: false, architecture, limit: 512 }
 * ```
 */
export interface DiffuserContext {
	/** Holds the WebAssembly linear memory containing packed model weights. */
	readonly memory: WebAssembly.Memory
	/** Holds an optional compiled WebAssembly kernel module linked against `memory`. */
	readonly module?: WebAssembly.Module
	/** If `true`, disables fast relaxed math optimizations for deterministic parity. */
	readonly strict: boolean
	/** Describes the diffusion model architecture backed by `memory`. */
	readonly architecture: DiffuserArchitecture
	/** Holds the maximum output side length in pixels admitted by `generate`. */
	readonly limit: number
}

/**
 * Locates one Hugging Face Diffusers component's JSON configuration and safetensors byte sources.
 *
 * @example
 * ```ts
 * const source: DiffuserComponentSource = { config, weights }
 * ```
 */
export interface DiffuserComponentSource {
	/** Supplies the component's `config.json` bytes. */
	readonly config: ByteSourceInterface
	/** Supplies one safetensors file or a filename map for sharded checkpoints. */
	readonly weights: ByteSourceInterface | ReadonlyMap<string, ByteSourceInterface>
	/** Supplies optional `model.safetensors.index.json` shard index bytes. */
	readonly index?: ByteSourceInterface
}

/**
 * Locates the vocabulary, BPE merges, and optional config sources of a CLIP tokenizer.
 *
 * @example
 * ```ts
 * const source: DiffuserTokenizerSource = { vocabulary, merges }
 * ```
 */
export interface DiffuserTokenizerSource {
	/** Supplies `vocab.json` bytes mapping token strings to integer ids. */
	readonly vocabulary: ByteSourceInterface
	/** Supplies `merges.txt` bytes listing ranked BPE merge pairs. */
	readonly merges: ByteSourceInterface
	/** Supplies optional `tokenizer_config.json` bytes defining `pad_token` and limits. */
	readonly config?: ByteSourceInterface
}

/**
 * Bundles all Hugging Face Diffusers component byte sources needed to construct a diffuser.
 *
 * @example
 * ```ts
 * const source: DiffuserSource = { clip, unet, vae, tokenizer }
 * ```
 */
export interface DiffuserSource {
	/** Locates the CLIP text encoder component. */
	readonly clip: DiffuserComponentSource
	/** Locates the denoising UNet component. */
	readonly unet: DiffuserComponentSource
	/** Locates the VAE decoder component. */
	readonly vae: DiffuserComponentSource
	/** Locates the CLIP tokenizer metadata or split vocabulary and merges sources. */
	readonly tokenizer: ByteSourceInterface | DiffuserTokenizerSource
	/** Supplies optional `scheduler_config.json` bytes overriding default schedule settings. */
	readonly schedule?: ByteSourceInterface
}

/**
 * Configures a CLIP word-boundary BPE tokenizer.
 *
 * @example
 * ```ts
 * const options: CLIPTokenizerOptions = {
 * 	tokens: ['<|startoftext|>', '<|endoftext|>', 'a</w>'],
 * 	merges: [],
 * 	begin: 0,
 * 	end: 1,
 * 	pad: 1,
 * }
 * ```
 */
export interface CLIPTokenizerOptions {
	/** Lists vocabulary tokens indexed by token id. */
	readonly tokens: readonly string[]
	/** Lists ranked BPE merge pairs `"a b"` in merge priority order. */
	readonly merges: readonly string[]
	/** Holds the beginning-of-text token id. */
	readonly begin: number
	/** Holds the end-of-text token id. */
	readonly end: number
	/** Holds the padding token id. */
	readonly pad: number
	/** Holds the fixed output sequence length in tokens; defaults to `CLIP_CONTEXT_LENGTH`. */
	readonly length?: number
}

/**
 * Tokenizes prompts into fixed-length CLIP token sequences and decodes token sequences back to text.
 *
 * @example
 * ```ts
 * const ids = tokenizer.encode('a red apple')
 * ids.length // 77
 * ```
 */
export interface CLIPTokenizerInterface {
	/** Holds the vocabulary token count. */
	readonly vocabulary: number
	/** Holds the fixed sequence length emitted by `encode`. */
	readonly length: number
	/** Holds the beginning-of-text token id. */
	readonly begin: number
	/** Holds the end-of-text token id. */
	readonly end: number
	/** Holds the padding token id. */
	readonly pad: number
	/**
	 * Encodes text into a fixed-length array of token ids padded or truncated to `length`.
	 *
	 * @param text - The prompt text to tokenize
	 * @returns The fixed-length token id sequence
	 *
	 * @example
	 * ```ts
	 * tokenizer.encode('a red apple').length // 77
	 * ```
	 */
	encode(text: string): readonly number[]
	/**
	 * Decodes CLIP token ids back into readable UTF-8 text.
	 *
	 * @param tokens - The token ids to decode
	 * @returns The decoded text
	 *
	 * @example
	 * ```ts
	 * tokenizer.decode(tokenizer.encode('a red apple')) // 'a red apple'
	 * ```
	 */
	decode(tokens: readonly number[]): string
}

/**
 * Configures one image generation pass on a diffuser.
 *
 * @example
 * ```ts
 * const request: DiffuserRequest = { prompt: 'a red apple', width: 512, height: 512, seed: 42 }
 * ```
 */
export interface DiffuserRequest {
	/** Holds the conditioning prompt text. */
	readonly prompt: string
	/** Holds optional negative prompt text evaluated when standard CFG is active (`guidance > 1` without `UNetArchitecture.guidance`). */
	readonly negative?: string
	/** Supplies an input 8-bit RGB raster for image-to-image or inpainting generation. */
	readonly image?: Raster
	/** Supplies an 8-bit RGB mask raster (`>= 128` repainted, `< 128` preserved) for inpainting when `image` is also supplied. */
	readonly mask?: Raster
	/** Holds the denoising strength in `(0, 1]` applied when `image` is supplied. Default: `DIFFUSER_STRENGTH`. */
	readonly strength?: number
	/** Holds the requested output width in pixels, a positive multiple of `8 * 2^downsamples` within `limit`. */
	readonly width?: number
	/** Holds the requested output height in pixels, a positive multiple of `8 * 2^downsamples` within `limit`. */
	readonly height?: number
	/** Holds the denoising step count, overriding the model schedule default. */
	readonly steps?: number
	/** Holds the guidance scale; checkpoints with `UNetArchitecture.guidance` embed `guidance - 1` in one pass, while others run an unconditional pass when it exceeds `1`. */
	readonly guidance?: number
	/** Holds an unsigned 32-bit deterministic noise seed; generated randomly when omitted. */
	readonly seed?: number
	/** Supplies explicit denoising step coefficients, overriding `steps`. */
	readonly schedule?: DiffuserSchedule
	/** Receives progress reports after each completed denoising step. */
	readonly progress?: DiffuserProgressHandler
	/** Aborts the active generation, rejecting with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries a generated 8-bit RGB raster alongside the resolved seed and step count.
 *
 * @example
 * ```ts
 * const bytes = createPNGEncoder(result.raster).encode()
 * ```
 */
export interface DiffuserResult {
	/** Holds the decoded 8-bit RGB output image. */
	readonly raster: Raster
	/** Holds the unsigned 32-bit seed used to initialize latent noise. */
	readonly seed: number
	/** Holds the number of denoising steps executed. */
	readonly steps: number
}

/**
 * Generates 8-bit RGB rasters from text prompts over a latent diffusion pipeline.
 *
 * @example
 * ```ts
 * const result = await diffuser.generate({ prompt: 'a mountain lake', seed: 1 })
 * result.raster.samples.length // 512 * 512 * 3
 * ```
 */
export interface DiffuserInterface {
	/** Describes the diffusion model architecture run by this instance. */
	readonly architecture: DiffuserArchitecture
	/** Holds the canonical SHA-256 digest of the loaded model sources. */
	readonly digest: Digest
	/** True if relaxed math optimizations are disabled; false otherwise. */
	readonly strict: boolean
	/** Holds the maximum output side length in pixels admitted by `generate`. */
	readonly limit: number
	/**
	 * Generates one 8-bit RGB raster matching the conditioning prompt and request bounds.
	 *
	 * @param request - The prompt, size, seed, schedule overrides, and abort signal
	 * @returns The generated raster, resolved seed, and executed step count
	 *
	 * @example
	 * ```ts
	 * const result = await diffuser.generate({ prompt: 'sunrise', width: 512, height: 512 })
	 * ```
	 */
	generate(request: DiffuserRequest): Promise<DiffuserResult>
	/**
	 * Encodes one 8-bit RGB raster into a scaled diffusion latent tensor through the VAE encoder.
	 *
	 * @param image - The 8-bit RGB raster to encode
	 * @param signal - Optional abort signal
	 * @returns The encoded NHWC diffusion latent
	 *
	 * @example
	 * ```ts
	 * const latent = await diffuser.encode(image)
	 * latent.channels // 4
	 * ```
	 */
	encode(image: Raster, signal?: AbortSignal): Promise<DiffuserLatent>
	/**
	 * Decodes one scaled diffusion latent tensor into an 8-bit RGB raster through the VAE decoder.
	 *
	 * @param latent - The NHWC diffusion latent to decode
	 * @param signal - Optional abort signal
	 * @returns The decoded 8-bit RGB raster
	 *
	 * @example
	 * ```ts
	 * const raster = await diffuser.decode(latent)
	 * raster.width // latent.width * 8
	 * ```
	 */
	decode(latent: DiffuserLatent, signal?: AbortSignal): Promise<Raster>
	/**
	 * Waits for active generations, releases owned buffers or devices, and rejects further calls.
	 *
	 * @returns A promise that settles when teardown completes
	 *
	 * @example
	 * ```ts
	 * await diffuser.destroy()
	 * ```
	 */
	destroy(): Promise<void>
}

/**
 * Configures a CPU and WebAssembly `Diffuser` over preloaded context memory and weight maps.
 *
 * @example
 * ```ts
 * const options: DiffuserOptions = { context, weights, tokenizer, digest }
 * ```
 */
export interface DiffuserOptions {
	/** Holds the linear memory, optional module, mode flag, architecture, and size limit. */
	readonly context: DiffuserContext
	/** Maps component tensor names to offsets and shapes in `context.memory`. */
	readonly weights: DiffuserWeights
	/** Supplies the CLIP tokenizer matching `context.architecture.clip`. */
	readonly tokenizer: CLIPTokenizerInterface
	/** Holds the 64-character lowercase SHA-256 digest of the loaded model. */
	readonly digest: Digest
}

/**
 * Configures `createDiffuser` when loading a diffusion checkpoint on CPU and WebAssembly.
 *
 * @example
 * ```ts
 * const input: DiffuserInput = { strict: false, limit: 512 }
 * ```
 */
export interface DiffuserInput {
	/** If `true`, disables relaxed SIMD or fast paths in favor of strict reproducibility. */
	readonly strict?: boolean
	/** Holds the maximum output side length in pixels; defaults to `DIFFUSER_LIMIT`. */
	readonly limit?: number
	/** Supplies an explicit CLIP tokenizer or tokenizer byte source when loading a single-file checkpoint. */
	readonly tokenizer?: CLIPTokenizerInterface | ByteSourceInterface | DiffuserTokenizerSource
	/** Supplies optional diffusion LoRA adapters merged into CLIP and UNet weights during load. */
	readonly adapters?: readonly DiffuserAdapterInterface[]
	/** Cancels checkpoint loading with the `ABORT` error code. */
	readonly signal?: AbortSignal
}

/**
 * Configures a WebGPU `GraphicsDiffuser` over preloaded context memory, weights, and a device.
 *
 * @example
 * ```ts
 * const options: GraphicsDiffuserOptions = { context, weights, tokenizer, digest, owned: true }
 * ```
 */
export interface GraphicsDiffuserOptions extends DiffuserOptions, GraphicsShaderOptions {
	/** If `true`, `destroy()` destroys the supplied `GPUDevice`. Default: `false`. */
	readonly owned?: boolean
}

/**
 * Configures `createGraphicsDiffuser` when loading a diffusion checkpoint onto WebGPU.
 *
 * @example
 * ```ts
 * const input: GraphicsDiffuserInput = { limit: 512 }
 * ```
 */
export interface GraphicsDiffuserInput extends GraphicsDeviceOptions {
	/** If `true`, disables optional `f16` shader extensions in favor of strict reproducibility. */
	readonly strict?: boolean
	/** Holds the maximum output side length in pixels; defaults to `DIFFUSER_LIMIT`. */
	readonly limit?: number
	/** Supplies an explicit CLIP tokenizer or tokenizer byte source when loading a single-file checkpoint. */
	readonly tokenizer?: CLIPTokenizerInterface | ByteSourceInterface | DiffuserTokenizerSource
	/** Supplies optional diffusion LoRA adapters merged into CLIP and UNet weights during load. */
	readonly adapters?: readonly DiffuserAdapterInterface[]
	/** Cancels device resolution or checkpoint loading with the `ABORT` error code. */
	readonly signal?: AbortSignal
}
