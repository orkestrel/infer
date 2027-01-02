import type {
	AdapterGroup,
	AdapterSlot,
	AdapterTarget,
	ArchitectureFamily,
	AttentionLayout,
	BackwardEntryMap,
	BackwardPassProgram,
	DeltaLayout,
	DiffuserProgram,
	GGUFFormat,
	PassEntryMap,
	PassFamily,
	PassProgram,
	SHA256State,
	ThreadProgram,
	VisionPassProgram,
	VisionProgram,
	WeightFormat,
} from './types.js'
import type { WGSLFragment, WGSLProgram, WGSLStruct } from '@orkestrel/wgsl'
import {
	createWGSLArgReduce,
	createWGSLButterfly,
	createWGSLFragment,
	createWGSLMonoidReduce,
	createWGSLPairSort,
	createWGSLProgram,
	createWGSLReduce,
	createWGSLScan,
	createWGSLStruct,
	WGSL_ACTIVATION,
	WGSL_BFLOAT,
	WGSL_BYTES,
	WGSL_COMPENSATED,
	WGSL_EFT,
	WGSL_FLOAT,
	WGSL_HALF,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_NORMALIZATION,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_QUANTIZED,
	WGSL_RANDOM,
	WGSL_SPECIAL,
	WGSL_SUM,
	WGSL_TILE,
} from '@orkestrel/wgsl'

/**
 * Lists the conditions an infer failure carries.
 *
 * @remarks
 * `ARGUMENT` names a call the contract refuses, such as a state above the admitted limit or a
 * depth past the last layer. `FORMAT` names bytes or source text infer cannot read: model-file
 * bytes with a wrong magic, an unsupported version, encoding, or tensor format, a truncated header,
 * or a missing architecture or tokenizer key; PNG, deflate, or JPEG bytes a decoder refuses, and an
 * image of any other signature; a chat template `@orkestrel/template` refuses; and a tool call a
 * chat format cannot read. `RECORD` names an `orkestrel.*` head record that fails its contract.
 * `BINDING` names a head or a drafter that does not fit its backbone: another base digest, a depth
 * past the last layer, another feature width, or a draft block of another shape; it also names two
 * heads that answer one question signature. `SOURCE` names a byte source that cannot answer a read.
 * `HOST` names a host capability the operation needs and the host lacks, such as
 * `crossOriginIsolated`, `SharedArrayBuffer`, or `crypto.subtle`. `THREAD` names a worker that
 * failed to start, raised, exited, or missed its deadline. `DEVICE` names a graphics device that
 * refused a request, raised a validation or an out-of-memory error, or was lost, and a pass plan the
 * device's limits cannot hold. `UNSUPPORTED`
 * names a call the backbone's forward seam does not run: a verification round, or a generation with
 * a drafter, over a forward that runs no rounds, such as the graphics half, and a generation with a
 * drafter over a forward that runs no prefill. `ABORT` names work the caller's signal cancelled.
 * `DESTROYED` names a call on a destroyed entity.
 *
 * @example
 * ```ts
 * INFER_ERROR_CODES.includes('FORMAT') // true
 * ```
 */
export const INFER_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'FORMAT',
	'RECORD',
	'BINDING',
	'SOURCE',
	'HOST',
	'THREAD',
	'DEVICE',
	'UNSUPPORTED',
	'ABORT',
	'DESTROYED',
] as const)

/**
 * Lists the programs a graphics forward's compute passes run, one per step of the CPU forward.
 *
 * @remarks
 * `PassProgram` names each member's step.
 *
 * @example
 * ```ts
 * PASS_PROGRAMS.includes('recur') // true
 * ```
 */
export const PASS_PROGRAMS = Object.freeze([
	'embed',
	'normalize',
	'multiply',
	'sigmoid',
	'rotate',
	'copy',
	'attend',
	'scale',
	'add',
	'gate',
	'convolve',
	'unit',
	'decay',
	'recur',
	'pool',
	'lora',
	'select',
	'transpose',
	'outer',
	'adamw',
	'route',
	'expert',
	'mixture',
	'factor',
	'addNorm',
	'ropeCache',
	'deltaPrep',
	'deltaGateNorm',
	'routeFused',
	'expertGate',
	'expertBucket',
	'multiplyBitset',
	'multiplyLora',
] as const)

/**
 * Lists the metrics a backbone and a batch scheduler report to a `metric` listener.
 *
 * @remarks
 * `InferMetricName` names each member. A `first`, `decode`, `draft`, `restore`, `gap`, or `stall` value is a duration in milliseconds; a `prefill` value is rows per second.
 *
 * @example
 * ```ts
 * INFER_METRICS.includes('first') // true
 * ```
 */
export const INFER_METRICS = Object.freeze([
	'first',
	'prefill',
	'decode',
	'draft',
	'restore',
	'gap',
	'stall',
] as const)

/**
 * Lists the reasons the device chooser refuses a graphics run, in the order it reports them.
 *
 * @remarks
 * `DeviceRefusal` names each member's condition.
 *
 * @example
 * ```ts
 * DEVICE_REFUSALS.includes('fallback') // true
 * ```
 */
export const DEVICE_REFUSALS = Object.freeze(['absent', 'fallback', 'buffer', 'binding'] as const)

/**
 * Lists the hardware tiers a WebGPU adapter reading classifies into.
 *
 * @example
 * ```ts
 * DEVICE_TIERS.includes('discrete') // true
 * ```
 */
export const DEVICE_TIERS = Object.freeze([
	'discrete',
	'integrated',
	'software',
	'unknown',
] as const)

/**
 * Holds the invocations of one workgroup of every pass program but the multiply.
 *
 * @example
 * ```ts
 * PASS_WORKGROUP // 64
 * ```
 */
export const PASS_WORKGROUP = 64

/**
 * Holds the weight rows one workgroup of a multiply's decode entry reduces.
 *
 * @example
 * ```ts
 * PASS_DECODE // 8
 * ```
 */
export const PASS_DECODE = 8

/**
 * Holds the minimum activation row count at which forward and backward matrix multiplies dispatch
 * the 2D `32x32` `var<workgroup>` tiled WGSL GEMM instead of the row-wise `decode` entry.
 *
 * @example
 * ```ts
 * PASS_GEMM_MIN // 4
 * ```
 */
export const PASS_GEMM_MIN = 4

/**
 * Holds the most short-axis rows of a `multiply`, or columns of a `transpose`, that
 * `resolveSkinnyPass` routes to a skinny backward program.
 *
 * @example
 * ```ts
 * PASS_SKINNY_RANK // 16
 * ```
 */
export const PASS_SKINNY_RANK = 16

/**
 * Holds the fewest long-axis columns of a `multiply`, or rows of a `transpose`, that
 * `resolveSkinnyPass` routes to a skinny backward program.
 *
 * @example
 * ```ts
 * PASS_SKINNY_SPAN // 256
 * ```
 */
export const PASS_SKINNY_SPAN = 256

/**
 * Holds the output row and column tile width of the 2D `var<workgroup>` tiled WGSL GEMM kernel.
 *
 * @example
 * ```ts
 * PASS_GEMM_TILE // 32
 * ```
 */
export const PASS_GEMM_TILE = 32

/**
 * Holds the maximum `topK` candidate count served by the GPU two-pass `select` kernel (`512` bytes
 * readback at `64` candidates).
 *
 * @example
 * ```ts
 * PASS_SELECT_LIMIT // 64
 * ```
 */
export const PASS_SELECT_LIMIT = 64

/**
 * Holds the default greedy token count decoded per WebGPU `advance` submission.
 *
 * @example
 * ```ts
 * ADVANCE_COUNT // 4
 * ```
 */
export const ADVANCE_COUNT = 4

/**
 * Holds the maximum greedy token count accepted by a single WebGPU `advance` command.
 *
 * @example
 * ```ts
 * PASS_ADVANCE_LIMIT // 8
 * ```
 */
export const PASS_ADVANCE_LIMIT = 8

/**
 * Holds the cooperative main-thread slice budget in milliseconds (`16 ms`, one 60 Hz frame) before
 * yielding through `yieldFrame`.
 *
 * @example
 * ```ts
 * FRAME_SLICE_MS // 16
 * ```
 */
export const FRAME_SLICE_MS = 16

/**
 * Holds the default per-bank byte cap (`1 GiB`) when partitioning model weights across multiple
 * WebGPU device buffers.
 *
 * @remarks
 * `planPassBanks` caps greedy bank packing at `Math.min(cap ?? PASS_BANK_CAP, limits.buffer)` so
 * multi-gigabyte models fit within `1 GiB` WebGPU buffer budgets while keeping smaller models in a
 * single bank.
 *
 * @example
 * ```ts
 * PASS_BANK_CAP // 1073741824
 * ```
 */
export const PASS_BANK_CAP = 2 ** 30

/**
 * Holds the weight rows, and the activation rows, one workgroup of a multiply's legacy 64x64 tile
 * entry computes.
 *
 * @example
 * ```ts
 * PASS_TILE // 64
 * ```
 */
export const PASS_TILE = 64

/**
 * Maps each base weight format to its `[weightMask, scaleMask, columnMask]` alignment bitmasks
 * required to dispatch fast vectorized WGSL kernels instead of scalar/strict fallbacks.
 *
 * @example
 * ```ts
 * PASS_FAST_MASKS.Q8_0 // [3, 1, 31]
 * ```
 */
export const PASS_FAST_MASKS: Readonly<
	Record<WeightFormat, readonly [weightMask: number, scaleMask: number, colMask: number]>
> = Object.freeze({
	F32: Object.freeze([3, 0, 0] as const),
	BF16: Object.freeze([3, 0, 1] as const),
	Q8_0: Object.freeze([3, 1, 31] as const),
	Q5_0: Object.freeze([1, 0, 31] as const),
	Q4_K: Object.freeze([3, 0, 255] as const),
	Q6_K: Object.freeze([1, 0, 255] as const),
})

/**
 * Keys the global brand an infer error carries, so another installed copy recognizes it.
 *
 * @remarks
 * The key follows the package-and-class form, `Symbol.for('<package>.<ClassName>')`. The brand is
 * a recognition marker and never proof that the class's constructor ran.
 *
 * @example
 * ```ts
 * INFER_ERROR_BRAND === Symbol.for('@orkestrel/infer.InferError') // true
 * ```
 */
export const INFER_ERROR_BRAND: unique symbol = Symbol.for('@orkestrel/infer.InferError')

/**
 * Holds the fewest tokens an image takes under llama.cpp's limits for a Qwen vision projector, as
 * `set_limit_image_tokens(8, 4096)` sets them.
 *
 * @example
 * ```ts
 * IMAGE_TOKEN_FLOOR // 8
 * ```
 */
export const IMAGE_TOKEN_FLOOR = 8

/**
 * Holds the most tokens an image takes under llama.cpp's limits for a Qwen vision projector.
 *
 * @example
 * ```ts
 * IMAGE_TOKEN_CEILING // 4096
 * ```
 */
export const IMAGE_TOKEN_CEILING = 4096

/**
 * Maps each GGUF metadata value encoding to the identifier the file stores.
 *
 * @remarks
 * Mirrors the `gguf_metadata_value_type` enumeration of the GGUF specification, in its lowercase
 * names.
 *
 * @example
 * ```ts
 * GGUF_ENCODINGS.string // 8
 * ```
 */
export const GGUF_ENCODINGS = Object.freeze({
	uint8: 0,
	int8: 1,
	uint16: 2,
	int16: 3,
	uint32: 4,
	int32: 5,
	float32: 6,
	bool: 7,
	string: 8,
	array: 9,
	uint64: 10,
	int64: 11,
	float64: 12,
} as const)

/**
 * Maps every ggml tensor type to the identifier a GGUF file stores.
 *
 * @remarks
 * Mirrors the `ggml_type` enumeration of `ggml/include/ggml.h` at llama.cpp commit
 * `8d60873dfb8619f2b5ed31adfbab07cccb40db5c`, in its names without the `GGML_TYPE_` prefix. The
 * enumeration retired the identifiers 4, 5, 31 to 33, and 36 to 38, so no name maps to them. The
 * reader names a format it refuses through this table, and `GGUF_FORMATS` takes each identifier it
 * reads from here.
 *
 * @example
 * ```ts
 * GGML_TYPES.Q8_K // 15
 * ```
 */
export const GGML_TYPES = Object.freeze({
	F32: 0,
	F16: 1,
	Q4_0: 2,
	Q4_1: 3,
	Q5_0: 6,
	Q5_1: 7,
	Q8_0: 8,
	Q8_1: 9,
	Q2_K: 10,
	Q3_K: 11,
	Q4_K: 12,
	Q5_K: 13,
	Q6_K: 14,
	Q8_K: 15,
	IQ2_XXS: 16,
	IQ2_XS: 17,
	IQ3_XXS: 18,
	IQ1_S: 19,
	IQ4_NL: 20,
	IQ3_S: 21,
	IQ2_S: 22,
	IQ4_XS: 23,
	I8: 24,
	I16: 25,
	I32: 26,
	I64: 27,
	F64: 28,
	IQ1_M: 29,
	BF16: 30,
	TQ1_0: 34,
	TQ2_0: 35,
	MXFP4: 39,
	NVFP4: 40,
	Q1_0: 41,
	Q2_0: 42,
	F8_E4M3: 43,
} as const)

/**
 * Maps each tensor format the runtime reads to the identifier a GGUF file stores.
 *
 * @remarks
 * Each identifier is the `GGML_TYPES` one. The reader refuses every other ggml type, `Q8_K`
 * included, with the `FORMAT` code, naming it by its `GGML_TYPES` name and its identifier. A
 * safetensors checkpoint admits only the `SAFETENSORS_FORMATS` members.
 *
 * @example
 * ```ts
 * GGUF_FORMATS.Q4_K // 12
 * ```
 */
export const GGUF_FORMATS = Object.freeze({
	F32: GGML_TYPES.F32,
	F16: GGML_TYPES.F16,
	Q5_0: GGML_TYPES.Q5_0,
	Q8_0: GGML_TYPES.Q8_0,
	Q4_K: GGML_TYPES.Q4_K,
	Q6_K: GGML_TYPES.Q6_K,
	BF16: GGML_TYPES.BF16,
} as const)

/**
 * Lists the safetensors `dtype` values the checkpoint reader reads.
 *
 * @remarks
 * Each value names the `GGUF_FORMATS` format of the same name. The reader refuses every other
 * `dtype` with the `FORMAT` code, so the compressed GGUF formats stay outside a checkpoint.
 *
 * @example
 * ```ts
 * SAFETENSORS_FORMATS.includes('BF16') // true
 * ```
 */
export const SAFETENSORS_FORMATS = Object.freeze([
	'F32',
	'F16',
	'BF16',
] as const satisfies readonly GGUFFormat[])

/**
 * Holds the four bytes that open every GGUF file, `GGUF` in ASCII, read as a little-endian
 * unsigned 32-bit integer.
 *
 * @example
 * ```ts
 * new DataView(bytes.buffer).getUint32(0, true) === GGUF_MAGIC // true for a GGUF file
 * ```
 */
export const GGUF_MAGIC = 0x46554747

/**
 * Lists the GGUF format versions the reader reads.
 *
 * @remarks
 * Versions 2 and 3 share one layout: 64-bit counts and lengths, little-endian. Version 1, with
 * 32-bit counts, and every later version refuse with the `FORMAT` code.
 *
 * @example
 * ```ts
 * GGUF_VERSIONS.includes(3) // true
 * ```
 */
export const GGUF_VERSIONS = Object.freeze([2, 3] as const)

/**
 * Holds the GGUF format version the builder writes.
 *
 * @example
 * ```ts
 * readGGUFHeader(buildGGUF(new Map(), [], new Uint8Array(0)), 32).version // 3
 * ```
 */
export const GGUF_VERSION = 3

/**
 * Holds the tensor-data alignment a GGUF file uses when its `general.alignment` key is absent.
 *
 * @example
 * ```ts
 * alignOffset(33, GGUF_ALIGNMENT) // 64
 * ```
 */
export const GGUF_ALIGNMENT = 32

/**
 * Maps each tensor format the runtime reads to its block: the elements one block holds and the
 * bytes it occupies.
 *
 * @remarks
 * A tensor stores its innermost extent as whole blocks, so the extent is a multiple of `elements`
 * and a row takes `extent / elements * bytes` bytes. `F32`, `F16`, and `BF16` hold one element a
 * block. The quantized formats mirror the block structures of llama.cpp's `ggml-common.h`:
 * `block_q5_0` and `block_q8_0` hold 32 weights, and `block_q4_K` and `block_q6_K` hold 256.
 *
 * @example
 * ```ts
 * GGUF_BLOCKS.Q4_K // { elements: 256, bytes: 144 }
 * ```
 */
export const GGUF_BLOCKS = Object.freeze({
	F32: Object.freeze({ elements: 1, bytes: 4 } as const),
	F16: Object.freeze({ elements: 1, bytes: 2 } as const),
	Q5_0: Object.freeze({ elements: 32, bytes: 22 } as const),
	Q8_0: Object.freeze({ elements: 32, bytes: 34 } as const),
	Q4_K: Object.freeze({ elements: 256, bytes: 144 } as const),
	Q6_K: Object.freeze({ elements: 256, bytes: 210 } as const),
	BF16: Object.freeze({ elements: 1, bytes: 2 } as const),
} as const satisfies Readonly<
	Record<GGUFFormat, { readonly elements: number; readonly bytes: number }>
>)

/**
 * Holds the quantization version tag written to `general.quantization_version`, mirroring
 * llama.cpp's `GGML_QNT_VERSION`.
 *
 * @example
 * ```ts
 * QUANTIZATION_VERSION // 2
 * ```
 */
export const QUANTIZATION_VERSION = 2

/**
 * Maps each named GGUF quantization recipe to the `general.file_type` code it stores (`MOSTLY_Q8_0`
 * = 7, `MOSTLY_Q4_K_M` = 15 in llama.cpp).
 *
 * @example
 * ```ts
 * QUANTIZATION_RECIPES.Q4_K_M // 15
 * ```
 */
export const QUANTIZATION_RECIPES = Object.freeze({
	Q8_0: 7,
	Q4_K_M: 15,
} as const)

/**
 * Lists the quantized tensor formats written by the GGUF quantizer.
 *
 * @example
 * ```ts
 * QUANTIZATION_FORMATS.includes('Q4_K') // true
 * ```
 */
export const QUANTIZATION_FORMATS = Object.freeze([
	'Q8_0',
	'Q5_0',
	'Q4_K',
	'Q6_K',
] as const satisfies readonly GGUFFormat[])

/**
 * Maps each format a weight matrix keeps in the kernel memory to the format its multiply's
 * activations take.
 *
 * @remarks
 * Mirrors the `vec_dot_type` pairing of llama.cpp's CPU type traits: `Q5_0` and `Q8_0` weights take
 * `Q8_0` activations, and `Q4_K` and `Q6_K` weights take `Q8_K`. `F32` and `BF16` weights take `F32`
 * activations. A quantized activation row equals the one llama.cpp's reference quantizer,
 * `quantize_row_q8_0_ref` or `quantize_row_q8_K_ref`, writes, and never follows a host's SIMD build.
 *
 * @example
 * ```ts
 * ACTIVATION_FORMATS.Q4_K // 'Q8_K'
 * ```
 */
export const ACTIVATION_FORMATS = Object.freeze({
	F32: 'F32',
	Q5_0: 'Q8_0',
	Q8_0: 'Q8_0',
	Q4_K: 'Q8_K',
	Q6_K: 'Q8_K',
	BF16: 'F32',
} as const satisfies Readonly<Record<WeightFormat, keyof typeof GGML_TYPES>>)

/**
 * Holds whether the host stores typed array elements little-endian.
 *
 * @remarks
 * The module reads it from the bytes of one `Uint16Array` element when it loads. `widenTensor`
 * reads 16-bit values through a `Uint16Array` view only when it is `true`, because a GGUF file
 * stores them little-endian and a typed array reads in the host's order.
 *
 * @example
 * ```ts
 * LITTLE_ENDIAN // true on x86-64 and on ARM64
 * ```
 */
export const LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1

/**
 * Maps each fixed-width GGUF metadata encoding to the bytes one value occupies.
 *
 * @remarks
 * `string` and `array` are variable-width and absent.
 *
 * @example
 * ```ts
 * GGUF_ENCODING_BYTES.uint64 // 8
 * ```
 */
export const GGUF_ENCODING_BYTES = Object.freeze({
	uint8: 1,
	int8: 1,
	uint16: 2,
	int16: 2,
	uint32: 4,
	int32: 4,
	float32: 4,
	bool: 1,
	uint64: 8,
	int64: 8,
	float64: 8,
} as const)

/**
 * Maps each GGUF integer encoding a JavaScript number holds to its inclusive lowest and highest
 * value.
 *
 * @example
 * ```ts
 * GGUF_INTEGER_BOUNDS.uint8 // [0, 255]
 * ```
 */
export const GGUF_INTEGER_BOUNDS = Object.freeze({
	uint8: Object.freeze([0, 255] as const),
	int8: Object.freeze([-128, 127] as const),
	uint16: Object.freeze([0, 65_535] as const),
	int16: Object.freeze([-32_768, 32_767] as const),
	uint32: Object.freeze([0, 4_294_967_295] as const),
	int32: Object.freeze([-2_147_483_648, 2_147_483_647] as const),
} as const)

/**
 * Maps each GGUF 64-bit integer encoding to its inclusive lowest and highest value.
 *
 * @example
 * ```ts
 * GGUF_BIGINT_BOUNDS.int64[0] // -9223372036854775808n
 * ```
 */
export const GGUF_BIGINT_BOUNDS = Object.freeze({
	uint64: Object.freeze([0n, 18_446_744_073_709_551_615n] as const),
	int64: Object.freeze([-9_223_372_036_854_775_808n, 9_223_372_036_854_775_807n] as const),
} as const)

/**
 * Holds the UTF-8 encoder the builder and the tokenizer encode text with.
 *
 * @example
 * ```ts
 * UTF8_ENCODER.encode('GG') // Uint8Array [71, 71]
 * ```
 */
export const UTF8_ENCODER = new TextEncoder()

/**
 * Caps the dimensions one GGUF tensor record declares, as the `GGML_MAX_DIMS` constant of ggml does.
 *
 * @example
 * ```ts
 * GGUF_DIMENSION_LIMIT // 4
 * ```
 */
export const GGUF_DIMENSION_LIMIT = 4

/**
 * Holds the number of bytes the reader requests first when it reads a GGUF header through a byte
 * source.
 *
 * @remarks
 * When the header runs past the bytes read, the reader requests a prefix at least twice as long, up
 * to `GGUF_HEADER_LIMIT`.
 *
 * @example
 * ```ts
 * GGUF_CHUNK // 1048576, one MiB
 * ```
 */
export const GGUF_CHUNK = 1_048_576

/**
 * Caps the bytes a GGUF header may span before its tensor data, at 256 MiB.
 *
 * @remarks
 * A header that needs more refuses with the `FORMAT` code, so a hostile count cannot make the reader
 * request an unbounded prefix.
 *
 * @example
 * ```ts
 * GGUF_HEADER_LIMIT // 268435456
 * ```
 */
export const GGUF_HEADER_LIMIT = 268_435_456

/**
 * Maps each GGUF metadata key the reader, the builder, and the importer use to its key text, but the
 * keys a decoder family prefixes, which `ARCHITECTURE_KEYS` holds.
 *
 * @remarks
 * The keys mirror the GGUF specification and the llama.cpp converter: `general.*` names the file, and
 * `tokenizer.ggml.*` a byte-level BPE tokenizer. `types` mirrors
 * `tokenizer.ggml.token_type`; `begin`, `end`, `turn`, and `message` mirror the `bos_token_id`,
 * `eos_token_id`, `eot_token_id`, and `eom_token_id` keys, the beginning-of-sequence,
 * end-of-sequence, end-of-turn, and end-of-message ids; `prepend` mirrors
 * `tokenizer.ggml.add_bos_token`; `template` mirrors `tokenizer.chat_template`; `fileType` mirrors
 * `general.file_type`; and `quantizationVersion` mirrors `general.quantization_version`.
 *
 * @example
 * ```ts
 * GGUF_KEYS.tokens // 'tokenizer.ggml.tokens'
 * ```
 */
export const GGUF_KEYS = Object.freeze({
	architecture: 'general.architecture',
	alignment: 'general.alignment',
	fileType: 'general.file_type',
	quantizationVersion: 'general.quantization_version',
	model: 'tokenizer.ggml.model',
	pre: 'tokenizer.ggml.pre',
	tokens: 'tokenizer.ggml.tokens',
	types: 'tokenizer.ggml.token_type',
	merges: 'tokenizer.ggml.merges',
	begin: 'tokenizer.ggml.bos_token_id',
	end: 'tokenizer.ggml.eos_token_id',
	turn: 'tokenizer.ggml.eot_token_id',
	message: 'tokenizer.ggml.eom_token_id',
	prepend: 'tokenizer.ggml.add_bos_token',
	template: 'tokenizer.chat_template',
} as const)

/**
 * Maps each decoder family the metadata reader reads, by its `general.architecture` value, to what
 * the name alone implies.
 *
 * @remarks
 * If `interleaved` is `true`, a rotary pair is elements `2j` and `2j + 1` of a head; if `false`, it
 * is elements `j` and `j + rotary / 2`. If `normed` is `true`, each query and key head is
 * RMS-normalized before it rotates; if `false`, it isn't. If `gated` is `true`, the query rows hold a
 * gate beside each head's query, whose sigmoid multiplies what the head attends; if `false`, they
 * hold the queries alone.
 *
 * @example
 * ```ts
 * ARCHITECTURE_FAMILIES.qwen35.gated // true
 * ```
 */
export const ARCHITECTURE_FAMILIES = Object.freeze({
	llama: Object.freeze({
		interleaved: true,
		normed: false,
		gated: false,
	} as const),
	qwen35: Object.freeze({
		interleaved: false,
		normed: true,
		gated: true,
	} as const),
	granitemoe: Object.freeze({
		interleaved: true,
		normed: false,
		gated: false,
	} as const),
} as const)

/**
 * Maps each metadata key a decoder family prefixes to its key text after the prefix.
 *
 * @remarks
 * A file's key is its `general.architecture` value, a period, and this text, as
 * `renderArchitectureKey` joins them. `inner` mirrors `ssm.inner_size`, `value` mirrors
 * `attention.value_length`, `recurrent` mirrors `attention.recurrent_layers`, `predictors` mirrors
 * `nextn_predict_layers`, `experts` mirrors `expert_count`, `active` mirrors `expert_used_count`,
 * `shared` mirrors `expert_shared_feed_forward_length`, `embedding` mirrors `embedding_scale`,
 * `attention` mirrors `attention.scale`, `residual` mirrors `residual_scale`, and `logit` mirrors
 * `logit_scale`. The other members name the `Architecture` and `DeltaBlock` members they give,
 * `state` giving a delta block's `head`.
 *
 * @example
 * ```ts
 * ARCHITECTURE_KEYS.layers // 'block_count'
 * ```
 */
export const ARCHITECTURE_KEYS = Object.freeze({
	context: 'context_length',
	dimension: 'embedding_length',
	layers: 'block_count',
	predictors: 'nextn_predict_layers',
	width: 'feed_forward_length',
	queries: 'attention.head_count',
	groups: 'attention.head_count_kv',
	head: 'attention.key_length',
	value: 'attention.value_length',
	epsilon: 'attention.layer_norm_rms_epsilon',
	theta: 'rope.freq_base',
	rotary: 'rope.dimension_count',
	vocabulary: 'vocab_size',
	interval: 'full_attention_interval',
	recurrent: 'attention.recurrent_layers',
	keys: 'ssm.group_count',
	values: 'ssm.time_step_rank',
	state: 'ssm.state_size',
	inner: 'ssm.inner_size',
	taps: 'ssm.conv_kernel',
	experts: 'expert_count',
	active: 'expert_used_count',
	shared: 'expert_shared_feed_forward_length',
	embedding: 'embedding_scale',
	attention: 'attention.scale',
	residual: 'residual_scale',
	logit: 'logit_scale',
} as const)

/**
 * Holds the rotary frequency base a file implies when its `rope.freq_base` key is absent, as
 * llama.cpp reads it.
 *
 * @example
 * ```ts
 * LLAMA_THETA // 10000
 * ```
 */
export const LLAMA_THETA = 10_000

/**
 * Holds the metadata key text, after a decoder family's prefix, that holds how many rotary pairs turn
 * by each axis of a `RotaryPosition`, mirroring `rope.dimension_sections`.
 *
 * @example
 * ```ts
 * `qwen35.${ROTARY_SECTIONS}` // 'qwen35.rope.dimension_sections'
 * ```
 */
export const ROTARY_SECTIONS = 'rope.dimension_sections'

/**
 * Holds the most rows one verification round checks: the sampled token and up to eight drafted
 * tokens.
 *
 * @remarks
 * A round of `DRAFT_COUNT` drafted tokens checks `DRAFT_COUNT + 1` rows, well inside this bound;
 * a caller that asks a drafter for more tokens per step stays within it up to eight.
 *
 * @example
 * ```ts
 * ROUND_ROWS // 9
 * ```
 */
export const ROUND_ROWS = 9

/**
 * Holds the number of tokens the multi-token-prediction drafter proposes each step by default:
 * the `qwen3.5:0.8b` tag's `draft_num_predict`.
 *
 * @example
 * ```ts
 * DRAFT_COUNT + 1 <= ROUND_ROWS // true
 * ```
 */
export const DRAFT_COUNT = 2

/**
 * Holds the number of tokens a drafter proposes each step by default: the `qwen3.5:0.8b` tag's
 * `draft_num_predict`.
 *
 * @example
 * ```ts
 * DRAFTER_COUNT // 2
 * ```
 */
export const DRAFTER_COUNT = 2

/**
 * Holds the names a draft file's tensors take after `mapDrafterTensors` renames them: the joining
 * stage's two gains and matrix, which a decoder of one attention block holds no place for.
 *
 * @remarks
 * `token` mirrors `nextn.enorm`, `state` mirrors `nextn.hnorm`, and `projection` mirrors
 * `nextn.eh_proj`, each under block 0. `norm` and `block` are the suffixes `mapDrafterTensors`
 * reads: the shared head normalization, which takes `output_norm.weight`'s place, and the joining
 * matrix, whose block index names the draft block.
 *
 * @example
 * ```ts
 * DRAFTER_TENSORS.projection // 'blk.0.nextn.eh_proj.weight'
 * ```
 */
export const DRAFTER_TENSORS = Object.freeze({
	token: 'blk.0.nextn.enorm.weight',
	state: 'blk.0.nextn.hnorm.weight',
	projection: 'blk.0.nextn.eh_proj.weight',
	norm: 'nextn.shared_head_norm.weight',
	block: 'nextn.eh_proj.weight',
})

/**
 * Holds the context length the importer records when a Hugging Face configuration declares no
 * `max_position_embeddings`, which is the Hugging Face Llama default.
 *
 * @example
 * ```ts
 * LLAMA_CONTEXT // 2048
 * ```
 */
export const LLAMA_CONTEXT = 2048

/**
 * Maps each token type a GGUF tokenizer records to the identifier `tokenizer.ggml.token_type`
 * stores.
 *
 * @remarks
 * Mirrors the `llama_token_type` enumeration of llama.cpp. A `control` or `defined` token is split
 * out of text before byte-level encoding and decodes as its own text.
 *
 * @example
 * ```ts
 * TOKEN_TYPES.control // 3
 * ```
 */
export const TOKEN_TYPES = Object.freeze({
	normal: 1,
	unknown: 2,
	control: 3,
	defined: 4,
	unused: 5,
	byte: 6,
} as const)

/**
 * Holds the GPT-2 pre-tokenization pattern a byte-level BPE tokenizer splits words with.
 *
 * @remarks
 * Mirrors the regular expression the Hugging Face `ByteLevel` pre-tokenizer applies when its
 * `use_regex` is `true`.
 *
 * @example
 * ```ts
 * Array.from('Hello world'.matchAll(BYTE_LEVEL_PATTERN), (match) => match[0]) // ['Hello', ' world']
 * ```
 */
export const BYTE_LEVEL_PATTERN =
	/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

/**
 * Holds the pattern that splits every numeric character into a piece of its own.
 *
 * @remarks
 * Mirrors the Hugging Face `Digits` pre-tokenizer with `individual_digits` set.
 *
 * @example
 * ```ts
 * Array.from('a12'.matchAll(DIGIT_PATTERN), (match) => match[0]) // ['1', '2']
 * ```
 */
export const DIGIT_PATTERN = /\p{N}/gu

/**
 * Holds the pattern the Qwen3.5 pre-tokenizer splits text with.
 *
 * @remarks
 * Mirrors the expression llama.cpp names `LLAMA_VOCAB_PRE_TYPE_QWEN35`, in `src/llama-vocab.cpp` at
 * tag `b12177`, which writes the case-insensitive contractions of the Hugging Face `Split`
 * pre-tokenizer letter by letter. A run of letters takes the combining marks among them, and each
 * digit stands alone.
 *
 * @example
 * ```ts
 * Array.from("We'LL pay 12".matchAll(QWEN35_PATTERN), (match) => match[0]) // ['We', "'LL", ' pay', ' ', '1', '2']
 * ```
 */
export const QWEN35_PATTERN =
	/(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu

/**
 * Holds the pre-tokenization pattern a CLIP word-boundary BPE tokenizer splits text with.
 *
 * @remarks
 * Mirrors the `pat` regular expression of OpenAI CLIP's `simple_tokenizer.py` and the Hugging Face
 * `CLIPTokenizer` pre-tokenizer: embedded boundary tokens, lowercase English contractions, runs of
 * letters, individual digits, and runs of non-whitespace symbols.
 *
 * @example
 * ```ts
 * Array.from("cat's 42".matchAll(CLIP_PATTERN), (match) => match[0]) // ['cat', "'s", '4', '2']
 * ```
 */
export const CLIP_PATTERN =
	/<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu

/**
 * Maps each `tokenizer.ggml.pre` value the tokenizer reads to the patterns it splits text with, in
 * order.
 *
 * @remarks
 * `smollm` and `refact` name the SmolLM and Refact pre-tokenizers of llama.cpp: each digit alone,
 * then the GPT-2 pattern. `gpt-2` names the GPT-2 pattern alone, and `qwen35` the Qwen3.5 pattern
 * alone. Every other value refuses with the `FORMAT` code.
 *
 * @example
 * ```ts
 * TOKENIZER_PATTERNS.smollm.length // 2
 * ```
 */
export const TOKENIZER_PATTERNS = Object.freeze({
	smollm: Object.freeze([DIGIT_PATTERN, BYTE_LEVEL_PATTERN]),
	refact: Object.freeze([DIGIT_PATTERN, BYTE_LEVEL_PATTERN]),
	'gpt-2': Object.freeze([BYTE_LEVEL_PATTERN]),
	qwen35: Object.freeze([QWEN35_PATTERN]),
} as const)

/**
 * Lists the token texts that end a generation wherever a vocabulary holds them, as llama.cpp's
 * vocabulary loader reads them.
 *
 * @remarks
 * Mirrors the names `llama_vocab::impl::load` matches when it builds `special_eog_ids` in
 * `src/llama-vocab.cpp` of llama.cpp at commit `919794500475862f6768c353255469dc661cb734`. It leaves
 * out `<|user|>` and `<|observation|>`, which that loader matches only under the `flint`
 * pre-tokenizer, which the tokenizer refuses.
 *
 * @example
 * ```ts
 * END_TOKEN_NAMES.includes('<|im_end|>') // true
 * ```
 */
export const END_TOKEN_NAMES: readonly string[] = Object.freeze([
	'<|eot_id|>',
	'<|eot|>',
	'<|im_end|>',
	'<|end|>',
	'<|return|>',
	'<|call|>',
	'<|flush|>',
	'<|calls|>',
	'<end_of_turn>',
	'<|endoftext|>',
	'</s>',
	'<|eom_id|>',
	'<EOT>',
	'_<EOT>',
	'[EOT]',
	'[EOS]',
	'<|end_of_text|>',
	'<end_of_utterance>',
	'<eos>',
	'<turn|>',
	'<|tool_response>',
	'<｜end▁of▁sentence｜>',
	'[e~[',
	'<|ifm|im_end|>',
])

/**
 * Holds the prefix every key of a head file's owned record carries.
 *
 * @example
 * ```ts
 * `${HEAD_RECORD_PREFIX}depth` // 'orkestrel.depth'
 * ```
 */
export const HEAD_RECORD_PREFIX = 'orkestrel.'

/**
 * Holds the pattern a digest matches: 64 lowercase hexadecimal characters.
 *
 * @example
 * ```ts
 * SHA256_PATTERN.test('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855') // true
 * ```
 */
export const SHA256_PATTERN = /^[0-9a-f]{64}$/

/**
 * Holds the pattern a satisfied byte-range response's `Content-Range` header matches: the first and
 * last byte sent and the file's full length.
 *
 * @remarks
 * Mirrors the `bytes first-last/length` form of RFC 9110 § 14.4. The range unit matches without
 * regard to case, as the RFC reads it; a `*` length, which names no length, does not match.
 *
 * @example
 * ```ts
 * CONTENT_RANGE_PATTERN.test('bytes 0-0/269060552') // true
 * ```
 */
export const CONTENT_RANGE_PATTERN = /^bytes (\d+)-(\d+)\/(\d+)$/i

/**
 * Caps the bytes a safetensors header may span, at 100 MB, as the safetensors format does.
 *
 * @example
 * ```ts
 * SAFETENSORS_HEADER_LIMIT // 100000000
 * ```
 */
export const SAFETENSORS_HEADER_LIMIT = 100_000_000

/**
 * Maps each Hugging Face Llama tensor outside the decoder blocks to its GGUF name.
 *
 * @remarks
 * Mirrors the tensor map of the llama.cpp converter. `lm_head.weight` is present only when the
 * output projection is not tied to the embedding.
 *
 * @example
 * ```ts
 * LLAMA_TENSORS['model.embed_tokens.weight'] // 'token_embd.weight'
 * ```
 */
export const LLAMA_TENSORS = Object.freeze({
	'model.embed_tokens.weight': 'token_embd.weight',
	'model.norm.weight': 'output_norm.weight',
	'lm_head.weight': 'output.weight',
} as const)

/**
 * Maps each Hugging Face Llama decoder-block tensor suffix to its GGUF suffix, in the order the
 * importer lays a block out.
 *
 * @remarks
 * Mirrors the tensor map of the llama.cpp converter: the Hugging Face name is
 * `model.layers.<n>.<suffix>` and the GGUF name is `blk.<n>.<suffix>`.
 *
 * @example
 * ```ts
 * LLAMA_BLOCK_TENSORS['self_attn.q_proj.weight'] // 'attn_q.weight'
 * ```
 */
export const LLAMA_BLOCK_TENSORS = Object.freeze({
	'input_layernorm.weight': 'attn_norm.weight',
	'self_attn.q_proj.weight': 'attn_q.weight',
	'self_attn.k_proj.weight': 'attn_k.weight',
	'self_attn.v_proj.weight': 'attn_v.weight',
	'self_attn.o_proj.weight': 'attn_output.weight',
	'post_attention_layernorm.weight': 'ffn_norm.weight',
	'mlp.gate_proj.weight': 'ffn_gate.weight',
	'mlp.up_proj.weight': 'ffn_up.weight',
	'mlp.down_proj.weight': 'ffn_down.weight',
} as const)

/**
 * Maps each decoder family and mixer to the GGUF tensors of one block, in the order the weight layout
 * places them, each by the layout member that holds it.
 *
 * @remarks
 * A key is the part of a GGUF name after `blk.<n>.`, and its value a member of `AttentionLayout`,
 * `DeltaLayout`, or `ExpertFeedLayout`; the tensors that share a member are one fused matrix, in
 * this order. The `llama` and `granitemoe` families have no delta block.
 *
 * @example
 * ```ts
 * Object.keys(BLOCK_TENSORS.qwen35.delta).length // 14
 * ```
 */
export const BLOCK_TENSORS = Object.freeze({
	llama: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_output.weight': 'output',
			'ffn_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
		delta: Object.freeze({} as const),
	}),
	qwen35: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_q_norm.weight': 'query',
			'attn_k_norm.weight': 'key',
			'attn_output.weight': 'output',
			'post_attention_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
		delta: Object.freeze({
			'attn_norm.weight': 'delta',
			'attn_qkv.weight': 'projection',
			'attn_gate.weight': 'projection',
			'ssm_beta.weight': 'projection',
			'ssm_alpha.weight': 'projection',
			'ssm_conv1d.weight': 'taps',
			'ssm_dt.bias': 'bias',
			ssm_a: 'decay',
			'ssm_norm.weight': 'norm',
			'ssm_out.weight': 'output',
			'post_attention_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
	}),
	granitemoe: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_output.weight': 'output',
			'ffn_norm.weight': 'feedforward',
			'ffn_gate_inp.weight': 'router',
			'ffn_gate_exps.weight': 'gate',
			'ffn_up_exps.weight': 'up',
			'ffn_down_exps.weight': 'down',
		} as const),
		delta: Object.freeze({} as const),
	}),
} as const satisfies Readonly<
	Record<
		ArchitectureFamily,
		{
			readonly attention: Readonly<
				Record<string, Exclude<keyof AttentionLayout, 'mixer'> | 'router' | 'up'>
			>
			readonly delta: Readonly<Record<string, Exclude<keyof DeltaLayout, 'mixer'>>>
		}
	>
>)

/**
 * Holds the file name a Hugging Face saver gives the index of a sharded safetensors checkpoint.
 *
 * @remarks
 * Mirrors the `SAFE_WEIGHTS_INDEX_NAME` constant of `transformers`. The index is a JSON object whose
 * `weight_map` member maps each tensor name to the shard file that stores it.
 *
 * @example
 * ```ts
 * SAFETENSORS_INDEX // 'model.safetensors.index.json'
 * ```
 */
export const SAFETENSORS_INDEX = 'model.safetensors.index.json'

/**
 * Lists the patterns of the bookkeeping tensors a Hugging Face Llama checkpoint can store and the
 * forward recomputes, which the importer drops.
 *
 * @remarks
 * One pattern: a name that ends in `.rotary_emb.inv_freq`. `transformers` releases before 4.31
 * registered `LlamaRotaryEmbedding.inv_freq` as a persistent buffer, so their checkpoints store
 * `model.layers.<n>.self_attn.rotary_emb.inv_freq`. `transformers` itself ignores the stored value
 * on load and recomputes it from `rope_theta`, as the forward does, and the llama.cpp converter's
 * `prepare_tensors` skips every name with this ending. That converter also skips
 * `.attention.masked_bias` and `.attention.bias`, which are GPT-2 and GPT-J causal-mask buffers no
 * Llama checkpoint holds, so the importer refuses them as unmapped.
 *
 * @example
 * ```ts
 * LLAMA_BOOKKEEPING.some((pattern) => pattern.test('model.layers.0.self_attn.rotary_emb.inv_freq')) // true
 * ```
 */
export const LLAMA_BOOKKEEPING: readonly RegExp[] = Object.freeze([/\.rotary_emb\.inv_freq$/])

/**
 * Holds the context length the importer records when a Hugging Face Qwen3.5 configuration declares
 * no `max_position_embeddings`.
 *
 * @example
 * ```ts
 * QWEN35_CONTEXT // 262144
 * ```
 */
export const QWEN35_CONTEXT = 262_144

/**
 * Holds the rotary frequency base a Qwen3.5 configuration implies when its `rope_theta` key is
 * absent.
 *
 * @example
 * ```ts
 * QWEN35_THETA // 10000000
 * ```
 */
export const QWEN35_THETA = 10_000_000

/**
 * Holds the Hugging Face `Split` regular expression source that identifies the Qwen3.5
 * pre-tokenizer (`tokenizer.ggml.pre = 'qwen35'`).
 *
 * @example
 * ```ts
 * typeof QWEN35_SPLIT_PATTERN // 'string'
 * ```
 */
export const QWEN35_SPLIT_PATTERN: string =
	"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

/**
 * Maps each Hugging Face Qwen3.5 text-decoder tensor suffix outside the blocks to its GGUF name.
 *
 * @remarks
 * Prefixed with `model.language_model.` in multimodal `qwen3_5` checkpoints and `model.` in
 * text-only `qwen3_5_text` checkpoints, except `lm_head.weight` which sits at root.
 *
 * @example
 * ```ts
 * QWEN35_TENSORS['embed_tokens.weight'] // 'token_embd.weight'
 * ```
 */
export const QWEN35_TENSORS = Object.freeze({
	'embed_tokens.weight': 'token_embd.weight',
	'norm.weight': 'output_norm.weight',
	'lm_head.weight': 'output.weight',
} as const)

/**
 * Maps each Hugging Face Qwen3.5 decoder-block tensor suffix to its GGUF suffix, split by block
 * mixer (`attention` or `delta`), in canonical GGUF order.
 *
 * @example
 * ```ts
 * Object.keys(QWEN35_BLOCK_TENSORS.delta).length // 14
 * ```
 */
export const QWEN35_BLOCK_TENSORS = Object.freeze({
	attention: Object.freeze({
		'input_layernorm.weight': 'attn_norm.weight',
		'self_attn.q_proj.weight': 'attn_q.weight',
		'self_attn.k_proj.weight': 'attn_k.weight',
		'self_attn.v_proj.weight': 'attn_v.weight',
		'self_attn.q_norm.weight': 'attn_q_norm.weight',
		'self_attn.k_norm.weight': 'attn_k_norm.weight',
		'self_attn.o_proj.weight': 'attn_output.weight',
		'post_attention_layernorm.weight': 'post_attention_norm.weight',
		'mlp.gate_proj.weight': 'ffn_gate.weight',
		'mlp.up_proj.weight': 'ffn_up.weight',
		'mlp.down_proj.weight': 'ffn_down.weight',
	} as const),
	delta: Object.freeze({
		'input_layernorm.weight': 'attn_norm.weight',
		'linear_attn.in_proj_qkv.weight': 'attn_qkv.weight',
		'linear_attn.in_proj_z.weight': 'attn_gate.weight',
		'linear_attn.in_proj_b.weight': 'ssm_beta.weight',
		'linear_attn.in_proj_a.weight': 'ssm_alpha.weight',
		'linear_attn.conv1d.weight': 'ssm_conv1d.weight',
		'linear_attn.dt_bias': 'ssm_dt.bias',
		'linear_attn.A_log': 'ssm_a',
		'linear_attn.norm.weight': 'ssm_norm.weight',
		'linear_attn.out_proj.weight': 'ssm_out.weight',
		'post_attention_layernorm.weight': 'post_attention_norm.weight',
		'mlp.gate_proj.weight': 'ffn_gate.weight',
		'mlp.up_proj.weight': 'ffn_up.weight',
		'mlp.down_proj.weight': 'ffn_down.weight',
	} as const),
})

/**
 * Maps each Hugging Face Qwen3.5 multi-token prediction tensor suffix after `mtp.` and outside its
 * decoder block to the GGUF suffix of the inline prediction block.
 *
 * @remarks
 * The importer places each one under `blk.<layers>.`, the block after the trunk's last, beside the
 * `mtp.layers.0.*` block tensors `QWEN35_BLOCK_TENSORS.attention` maps, as llama.cpp's converter
 * names them.
 *
 * @example
 * ```ts
 * QWEN35_MTP_TENSORS['fc.weight'] // 'nextn.eh_proj.weight'
 * ```
 */
export const QWEN35_MTP_TENSORS = Object.freeze({
	'pre_fc_norm_embedding.weight': 'nextn.enorm.weight',
	'pre_fc_norm_hidden.weight': 'nextn.hnorm.weight',
	'fc.weight': 'nextn.eh_proj.weight',
	'norm.weight': 'nextn.shared_head_norm.weight',
} as const)

/**
 * Lists the patterns of non-decoder and bookkeeping tensors a Hugging Face Qwen3.5 checkpoint can
 * store (`*.rotary_emb.inv_freq` and `model.visual.*` / `visual.*`), which the text-decoder
 * importer drops.
 *
 * @remarks
 * The `mtp.*` tensors of a multi-token prediction block are kept and mapped through
 * `QWEN35_MTP_TENSORS` rather than dropped.
 *
 * @example
 * ```ts
 * QWEN35_BOOKKEEPING.some((pattern) => pattern.test('model.visual.patch_embed.weight')) // true
 * QWEN35_BOOKKEEPING.some((pattern) => pattern.test('mtp.fc.weight')) // false
 * ```
 */
export const QWEN35_BOOKKEEPING: readonly RegExp[] = Object.freeze([
	/\.rotary_emb\.inv_freq$/,
	/^(?:model\.)?visual\./,
])

/**
 * Holds the default maximum slice length, in bytes, streamed per chunk by `streamBase`.
 *
 * @example
 * ```ts
 * IMPORT_CHUNK // 4194304
 * ```
 */
export const IMPORT_CHUNK = 4 * 1024 * 1024

/**
 * Holds the number of activation rows the WebAssembly multiply walks per token tile.
 *
 * @remarks
 * A tile keeps its rows' inputs in the second-level cache while each two-row band of weights stays
 * in the first-level cache. The speed probe passed its exactness gate at this tile.
 *
 * @example
 * ```ts
 * KERNEL_TILE // 32
 * ```
 */
export const KERNEL_TILE = 32

/**
 * Holds the number of weight rows one WebAssembly register tile reads at a time.
 *
 * @remarks
 * A share of a multiply's rows holds whole bands, so each thread's band loop runs without a tail
 * except at the matrix's last row.
 *
 * @example
 * ```ts
 * KERNEL_BAND // 2
 * ```
 */
export const KERNEL_BAND = 2

/**
 * Holds the number of activation rows one WebAssembly register tile reads at a time.
 *
 * @example
 * ```ts
 * KERNEL_GROUP // 4
 * ```
 */
export const KERNEL_GROUP = 4

/**
 * Holds the maximum, in 64 KiB pages, of the memory the kernel module imports.
 *
 * @remarks
 * A shared memory import must declare a maximum. This one is the whole 32-bit address space, so the
 * import admits any shared memory a forward creates.
 *
 * @example
 * ```ts
 * KERNEL_PAGES * 65536 // 4294967296
 * ```
 */
export const KERNEL_PAGES = 65536

/**
 * Holds the alignment, in 32-bit elements, of each region of the kernel memory.
 *
 * @remarks
 * Sixteen elements are 64 bytes, one cache line.
 *
 * @example
 * ```ts
 * MEMORY_ALIGNMENT * 4 // 64
 * ```
 */
export const MEMORY_ALIGNMENT = 16

/**
 * Holds the number of taps a delta block's causal convolution reads for each channel: its own input
 * and the three before it, which the convolution carries from one row to the next.
 *
 * @remarks
 * Mirrors `ssm.conv_kernel` of every Qwen3.5 file; `checkContext` refuses a delta block of another.
 *
 * @example
 * ```ts
 * CONVOLUTION_TAPS // 4
 * ```
 */
export const CONVOLUTION_TAPS = 4

/**
 * Maps each WebAssembly value and form type the kernel module declares to its binary code.
 *
 * @remarks
 * Mirrors the `valtype`, `blocktype`, and `functype` codes of the WebAssembly binary format.
 * `empty` is the empty block type, and `function` opens a function type.
 *
 * @example
 * ```ts
 * WASM_TYPES.f64 // 0x7c
 * ```
 */
export const WASM_TYPES = Object.freeze({
	i32: 0x7f,
	i64: 0x7e,
	f32: 0x7d,
	f64: 0x7c,
	v128: 0x7b,
	empty: 0x40,
	function: 0x60,
} as const)

/**
 * Maps each WebAssembly instruction the kernel module emits to its one-byte opcode.
 *
 * @remarks
 * Mirrors the instruction mnemonics of the WebAssembly specification in camel case: `localGet`
 * mirrors `local.get`, and `f64ConvertI32U` mirrors `f64.convert_i32_u`. `simd` is the prefix byte
 * every `WASM_SIMD` opcode follows.
 *
 * @example
 * ```ts
 * WASM_OPCODES.localGet // 0x20
 * ```
 */
export const WASM_OPCODES = Object.freeze({
	block: 0x02,
	loop: 0x03,
	if: 0x04,
	else: 0x05,
	end: 0x0b,
	br: 0x0c,
	brIf: 0x0d,
	return: 0x0f,
	call: 0x10,
	select: 0x1b,
	localGet: 0x20,
	localSet: 0x21,
	i32Load: 0x28,
	f32Load: 0x2a,
	f64Load: 0x2b,
	i32Load8S: 0x2c,
	i32Load8U: 0x2d,
	i32Load16U: 0x2f,
	f32Store: 0x38,
	i32Store16: 0x3b,
	i32Const: 0x41,
	i64Const: 0x42,
	f32Const: 0x43,
	f64Const: 0x44,
	i32LtS: 0x48,
	i32LtU: 0x49,
	i32GtS: 0x4a,
	i32GtU: 0x4b,
	i32GeS: 0x4e,
	i32GeU: 0x4f,
	i32Eqz: 0x45,
	i32Eq: 0x46,
	i32Ne: 0x47,
	f32Eq: 0x5b,
	f32Ne: 0x5c,
	f32Lt: 0x5d,
	f32Gt: 0x5e,
	f32Le: 0x5f,
	f32Ge: 0x60,
	f64Eq: 0x61,
	f64Ne: 0x62,
	f64Lt: 0x63,
	f64Gt: 0x64,
	f64Le: 0x65,
	f64Ge: 0x66,
	i32Ctz: 0x68,
	i32Add: 0x6a,
	i32Sub: 0x6b,
	i32Mul: 0x6c,
	i32DivU: 0x6e,
	i32RemU: 0x70,
	i32And: 0x71,
	i32Or: 0x72,
	i32Shl: 0x74,
	i32ShrS: 0x75,
	i32ShrU: 0x76,
	i64Add: 0x7c,
	i64Sub: 0x7d,
	i64And: 0x83,
	i64Or: 0x84,
	i64Shl: 0x86,
	i64ShrU: 0x88,
	f32Abs: 0x8b,
	f32Neg: 0x8c,
	f32Sqrt: 0x91,
	f32Add: 0x92,
	f32Sub: 0x93,
	f32Mul: 0x94,
	f32Div: 0x95,
	f32Max: 0x97,
	f64Abs: 0x99,
	f64Neg: 0x9a,
	f64Floor: 0x9c,
	f64Sqrt: 0x9f,
	f64Add: 0xa0,
	f64Sub: 0xa1,
	f64Mul: 0xa2,
	f64Div: 0xa3,
	i32WrapI64: 0xa7,
	i32TruncF64S: 0xaa,
	i64ExtendI32S: 0xac,
	i64ExtendI32U: 0xad,
	f32ConvertI32S: 0xb2,
	f32ConvertI32U: 0xb3,
	f32DemoteF64: 0xb6,
	f64ConvertI32S: 0xb7,
	f64ConvertI32U: 0xb8,
	f64PromoteF32: 0xbb,
	i32ReinterpretF32: 0xbc,
	i64ReinterpretF64: 0xbd,
	f32ReinterpretI32: 0xbe,
	f64ReinterpretI64: 0xbf,
	simd: 0xfd,
} as const)

/**
 * Maps each SIMD instruction the kernel module emits to the opcode that follows the `simd` prefix.
 *
 * @remarks
 * Mirrors the fixed-width SIMD and relaxed SIMD proposals of the WebAssembly specification:
 * `load` and `store` mirror `v128.load` and `v128.store`, `const` mirrors `v128.const`, `and` and
 * `or` mirror `v128.and` and `v128.or`, and `swizzle` mirrors `i8x16.swizzle`. A name that opens
 * with a lane shape mirrors that shape's instruction: `i8Splat` mirrors `i8x16.splat`, `i16LowS`
 * mirrors `i16x8.extend_low_i8x16_s`, `i32LowU` mirrors `i32x4.extend_low_i16x8_u`, `i32Shl`
 * mirrors `i32x4.shl`, `load64Zero` mirrors `v128.load64_zero`, `i32Dot` mirrors
 * `i32x4.dot_i16x8_s`, `i8Narrow` and `i16Narrow` mirror the signed narrowing instructions, and
 * `i32MinS` mirrors `i32x4.min_s`. The rest mirror the `f32x4` instructions of the same name:
 * `truncate` mirrors `i32x4.trunc_sat_f32x4_s`, `convert` mirrors `f32x4.convert_i32x4_s`, and `madd` mirrors
 * `f32x4.relaxed_madd`, the one relaxed instruction. The binary format writes each opcode as an
 * unsigned LEB128 integer.
 *
 * @example
 * ```ts
 * WASM_SIMD.madd // 0x105
 * ```
 */
export const WASM_SIMD = Object.freeze({
	load: 0x00,
	store: 0x0b,
	const: 0x0c,
	shuffle: 0x0d,
	swizzle: 0x0e,
	i8Splat: 0x0f,
	i16Splat: 0x10,
	i32Splat: 0x11,
	splat: 0x13,
	i32Extract: 0x1b,
	i32Replace: 0x1c,
	extract: 0x1f,
	f32Replace: 0x20,
	i8Eq: 0x23,
	eq: 0x41,
	ge: 0x46,
	and: 0x4e,
	or: 0x50,
	load32Zero: 0x5c,
	load64Zero: 0x5d,
	i8Narrow: 0x65,
	trunc: 0x69,
	nearest: 0x6a,
	i8Shl: 0x6b,
	i8ShrU: 0x6d,
	i8Sub: 0x71,
	i16Narrow: 0x85,
	i16LowS: 0x87,
	i16HighS: 0x88,
	i16LowU: 0x89,
	i16HighU: 0x8a,
	i16Mul: 0x95,
	i32Bitmask: 0xa4,
	i32LowS: 0xa7,
	i32HighS: 0xa8,
	i32LowU: 0xa9,
	i32Shl: 0xab,
	i32ShrS: 0xac,
	i32Add: 0xae,
	i32Sub: 0xb1,
	i32Mul: 0xb5,
	i32MinS: 0xb6,
	i32Dot: 0xba,
	abs: 0xe0,
	neg: 0xe1,
	sqrt: 0xe3,
	add: 0xe4,
	sub: 0xe5,
	mul: 0xe6,
	div: 0xe7,
	max: 0xe9,
	pmin: 0xea,
	pmax: 0xeb,
	truncate: 0xf8,
	convert: 0xfa,
	madd: 0x105,
	i32RelaxedDotAdd: 0x113,
} as const)

/**
 * Maps each parameter and local of the kernel's `multiply` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the weight, input, and output byte addresses,
 * then `rows`, `columns`, `count`, the output row `stride` in elements, and the share's `start` and
 * `end` rows. Fourteen `i32` locals follow, from `row` to the last group pointer, then eleven `v128`
 * locals: eight accumulators, two weight lanes, and one input value. `pitch` holds the bytes from
 * one weight row to the next, `span` from one input row to the next, and `limit` the bytes one
 * reduction walks. `band`, `group`, `sum`, and `lane` index the first of their run; a band's or a
 * group's local adds its position to that first index, and an accumulator adds its band times
 * `KERNEL_GROUP` plus its group.
 *
 * `block` maps the locals of each multiply over quantized blocks, `multiplyQ5_0`, `multiplyQ8_0`,
 * `multiplyQ4_K`, and `multiplyQ6_K`, which take the same parameters. Its `i32` locals run from
 * `row` to the last group pointer, its `f32` locals from `scale` to `factor`, and its `v128` locals
 * from `sum` to `bits`; `group`, `sum`, `dot`, and `weight` index the first of a run of
 * `KERNEL_GROUP`, one per group token or weight vector. `origin` and `bound` hold the current weight
 * row's first and last byte, `pointer` the current block, and `quants`, `scales`, and `sums` the
 * byte offsets, within a quantized activation row, of the current block's quants, scale, and sums.
 *
 * `quantize` maps the locals of `quantizeQ8_0` and `quantizeQ8_K`: the input and output byte
 * addresses, `columns`, and `count` first, then their `i32`, `f32`, and `v128` locals; `lanes`
 * indexes the first of four integer vectors.
 *
 * @example
 * ```ts
 * MULTIPLY_LOCALS.sum + 1 * KERNEL_GROUP + 2 // 29, the accumulator of band 1 and group 2
 * ```
 */
export const MULTIPLY_LOCALS = Object.freeze({
	weights: 0,
	input: 1,
	output: 2,
	rows: 3,
	columns: 4,
	count: 5,
	stride: 6,
	start: 7,
	end: 8,
	row: 9,
	token: 10,
	column: 11,
	pitch: 12,
	span: 13,
	limit: 14,
	tile: 15,
	stop: 16,
	band: 17,
	group: 19,
	sum: 23,
	lane: 31,
	value: 33,
	block: Object.freeze({
		weights: 0,
		input: 1,
		output: 2,
		rows: 3,
		columns: 4,
		count: 5,
		stride: 6,
		start: 7,
		end: 8,
		row: 9,
		token: 10,
		tile: 11,
		stop: 12,
		origin: 13,
		bound: 14,
		pointer: 15,
		pitch: 16,
		span: 17,
		blocks: 18,
		scratch: 19,
		quants: 20,
		scales: 21,
		sums: 22,
		scalesLow: 23,
		scalesHigh: 24,
		minsLow: 25,
		minsHigh: 26,
		group: 27,
		scale: 31,
		shift: 32,
		factor: 33,
		sum: 34,
		dot: 38,
		weight: 42,
		multiplier: 46,
		raw: 47,
		value: 48,
		bits: 49,
	} as const),
	quantize: Object.freeze({
		input: 0,
		output: 1,
		columns: 2,
		count: 3,
		token: 4,
		blocks: 5,
		source: 6,
		target: 7,
		block: 8,
		quants: 9,
		scales: 10,
		sums: 11,
		word: 12,
		shifted: 13,
		bias: 14,
		cursor: 15,
		bound: 16,
		peak: 17,
		top: 18,
		value: 19,
		base: 20,
		step: 21,
		inverse: 22,
		vector: 23,
		whole: 24,
		lanes: 25,
		multiplier: 29,
		total: 30,
	} as const),
} as const)

/**
 * Maps each parameter and local of the kernel's `attend` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the query, key, value, and output byte
 * addresses, then `past`, `heads`, `ratio`, `head`, `projection`, `span`, `dimension`, `bits` (the
 * IEEE-754 single-precision attention scale bit pattern), and the share's `start` and `end` items.
 * Fourteen `i32` locals follow, from `item` to `address`, then three `f32` locals, two `f64`
 * locals, and two `v128` locals.
 *
 * @example
 * ```ts
 * ATTEND_LOCALS.start // 12
 * ```
 */
export const ATTEND_LOCALS = Object.freeze({
	queries: 0,
	keys: 1,
	values: 2,
	output: 3,
	past: 4,
	heads: 5,
	ratio: 6,
	head: 7,
	projection: 8,
	span: 9,
	dimension: 10,
	bits: 11,
	start: 12,
	end: 13,
	item: 14,
	token: 15,
	index: 16,
	group: 17,
	query: 18,
	last: 19,
	position: 20,
	lane: 21,
	width: 22,
	key: 23,
	value: 24,
	target: 25,
	stride: 26,
	address: 27,
	score: 28,
	peak: 29,
	scale: 30,
	mass: 31,
	weight: 32,
	sum: 33,
	splat: 34,
} as const)

/**
 * Holds the most patches one tile of a vision attention pass holds.
 *
 * @remarks
 * The kernel's `attendTile` export runs one head of a tile's patches together, so each key row and
 * value row it reads from memory serves every patch of the tile while the row sits in the cache. At
 * a head width of 64, a head's 16 query rows and 16 output rows take 8 KiB, which a 32 KiB
 * first-level data cache holds beside one key row and one value row.
 *
 * @example
 * ```ts
 * ATTEND_TILE // 16
 * ```
 */
export const ATTEND_TILE = 16

/**
 * Maps each parameter and local of the kernel's `attendTile` function that differs from `attend`'s
 * to its local index.
 *
 * @remarks
 * `attendTile` takes `attend`'s parameters in `attend`'s order, except its seventh, `count`, which
 * holds the run's patches, where `attend` holds `ratio`: a vision pass reads one key-value group per
 * head. It declares `attend`'s locals in `attend`'s order, so every other index is the one
 * `ATTEND_LOCALS` names, and the steps `emitDot` and `emitPosition` emit run in it unchanged; its
 * `token` local holds the item's tile's first patch in the run. Two `i32` locals follow: `first`,
 * the byte address of the item's head in the tile's first query row, and `row`, the same in its
 * first output row. Then `ATTEND_TILE` `f32` locals from `peaks`, each patch's peak score, and
 * `ATTEND_TILE` `f64` locals from `masses`, each patch's softmax mass; a patch's local adds its
 * position in the tile to the first index. Last, the `i32` local `size` holds the run's patches from
 * the tile's first, so a patch at a position below it belongs to the tile.
 *
 * @example
 * ```ts
 * TILE_LOCALS.masses + 3 // 56, the mass of the tile's fourth patch
 * ```
 */
export const TILE_LOCALS = Object.freeze({
	count: 6,
	first: 35,
	row: 36,
	peaks: 37,
	masses: 53,
	size: 69,
} as const)

/**
 * Maps each parameter and local of the kernel's `gate` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the input and output byte addresses, then
 * `width` and the share's `start` and `end` items, where an item is a row times `width` plus a
 * lane. Four `i32` locals follow: the item, its row, the byte address of its gate value, and the
 * byte width of one half row. One `f64` local holds the gate value.
 *
 * @example
 * ```ts
 * GATE_LOCALS.value // 9
 * ```
 */
export const GATE_LOCALS = Object.freeze({
	input: 0,
	output: 1,
	width: 2,
	start: 3,
	end: 4,
	item: 5,
	token: 6,
	address: 7,
	stride: 8,
	value: 9,
} as const)

/**
 * Maps each parameter and local of the kernel's `convolve` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the byte addresses of the projection rows, of
 * the window, and of the taps, then `count`, `channels`, the projection row `stride` in elements, and
 * the share's `start` and `end` channels. Seven `i32` locals follow: the channel, the token, the byte
 * address of the channel's input in the current row, of its taps, and of its first window element,
 * and the bytes from one projection row and from one window row to the next. Nine `f64` locals
 * follow: the four taps, oldest first, the three inputs the channel carries, oldest first, the
 * current input, and the sum.
 *
 * @example
 * ```ts
 * CONVOLVE_LOCALS.sum // 23
 * ```
 */
export const CONVOLVE_LOCALS = Object.freeze({
	rows: 0,
	window: 1,
	taps: 2,
	count: 3,
	channels: 4,
	stride: 5,
	start: 6,
	end: 7,
	channel: 8,
	token: 9,
	address: 10,
	weights: 11,
	cache: 12,
	pitch: 13,
	span: 14,
	oldest: 15,
	older: 16,
	old: 17,
	own: 18,
	first: 19,
	second: 20,
	third: 21,
	input: 22,
	sum: 23,
} as const)

/**
 * Maps each parameter and local of the kernel's `recur` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the byte addresses of the projection rows, of
 * the matrices, and of the output rows, then `count`, `keys`, `values`, the `head` width, the
 * projection row `stride`, the output row `spacing`, all in elements, and the share's `start` and
 * `end` value heads. Fifteen `i32` locals follow: the value head, the token, the byte addresses of
 * the current projection row, query head, key head, value head, and output head, of the current
 * matrix row, and of the value head's first matrix row; the byte offsets of the current matrix row's
 * element within a head and of the current column within a row; the bytes of one head, of one projection
 * row, and from a row's start to its betas; and the byte offset of the key head a value head reads
 * within the query or key heads. Four `f32` locals hold the scale, the beta, the decay factor, and
 * the correction, and three `v128` locals the four-lane sum, the splatted factor, and the current
 * four elements.
 *
 * @example
 * ```ts
 * RECUR_LOCALS.sum // 30
 * ```
 */
export const RECUR_LOCALS = Object.freeze({
	rows: 0,
	matrix: 1,
	output: 2,
	count: 3,
	keys: 4,
	values: 5,
	head: 6,
	stride: 7,
	spacing: 8,
	start: 9,
	end: 10,
	index: 11,
	token: 12,
	row: 13,
	query: 14,
	key: 15,
	value: 16,
	target: 17,
	cell: 18,
	cells: 19,
	line: 20,
	column: 21,
	width: 22,
	pitch: 23,
	extras: 24,
	lane: 25,
	scale: 26,
	beta: 27,
	decay: 28,
	change: 29,
	sum: 30,
	splat: 31,
	element: 32,
} as const)

/**
 * Maps the parameter and each local of the kernel's `exponentiate` function to its local index.
 *
 * @remarks
 * `value` is the argument. `whole`, `rest`, and `polynomial` are `f64` locals: the whole binary
 * exponent, the reduced argument, and the polynomial's value. `exponent` is the `i32` local that
 * holds the whole exponent as an integer.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LOCALS.exponent // 4
 * ```
 */
export const EXPONENTIAL_LOCALS = Object.freeze({
	value: 0,
	whole: 1,
	rest: 2,
	polynomial: 3,
	exponent: 4,
} as const)

/**
 * Holds the high part of fdlibm's two-part split of the natural logarithm of 2.
 *
 * @remarks
 * Its low 32 bits are zero, so its product with any whole number below 2^20 in magnitude is exact.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LN2_HIGH + EXPONENTIAL_LN2_LOW // Math.LN2, to double precision
 * ```
 */
export const EXPONENTIAL_LN2_HIGH = 6.9314718036912381649e-1

/**
 * Holds the low part of fdlibm's two-part split of the natural logarithm of 2.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LN2_LOW < 1e-9 // true
 * ```
 */
export const EXPONENTIAL_LN2_LOW = 1.90821492927058770002e-10

/**
 * Holds the binary logarithm of e, the factor that turns a natural exponent into a binary one.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LOG2E // 1.442695040888963387
 * ```
 */
export const EXPONENTIAL_LOG2E = 1.442695040888963387

/**
 * Holds the largest argument whose exponential is finite in double precision.
 *
 * @example
 * ```ts
 * exponentiate(EXPONENTIAL_OVERFLOW + 1) // Infinity
 * ```
 */
export const EXPONENTIAL_OVERFLOW = 7.09782712893383973096e2

/**
 * Holds the smallest argument whose exponential is above zero in double precision.
 *
 * @example
 * ```ts
 * exponentiate(EXPONENTIAL_UNDERFLOW - 1) // 0
 * ```
 */
export const EXPONENTIAL_UNDERFLOW = -7.4513321910194110842e2

/**
 * Holds the single-precision range-reduction and degree-7 Taylor constants for fast WebAssembly exponentials.
 *
 * @example
 * ```ts
 * EXPONENTIAL_FAST.terms.length // 8
 * ```
 */
export const EXPONENTIAL_FAST = Object.freeze({
	log2e: Math.fround(1.4426950408889634),
	ln2High: Math.fround(-0.693145751953125),
	ln2Low: Math.fround(-1.428606765330187e-6),
	max: Math.fround(88.3762626647949),
	min: Math.fround(-87.3365447505531),
	terms: Object.freeze([
		Math.fround(1),
		Math.fround(1),
		Math.fround(0.5),
		Math.fround(1 / 6),
		Math.fround(1 / 24),
		Math.fround(1 / 120),
		Math.fround(1 / 720),
		Math.fround(1 / 5040),
	]),
})

/**
 * Lists the Taylor coefficients 1/n! of the exponential, for n from 0 to 13.
 *
 * @remarks
 * Each coefficient is one correctly rounded division of 1 by an exact integer, so every host holds
 * the same bits. The degree-13 polynomial's truncation term stays under 5e-18 on the reduced range.
 *
 * @example
 * ```ts
 * EXPONENTIAL_TAYLOR[3] === 1 / 6 // true
 * ```
 */
export const EXPONENTIAL_TAYLOR: readonly number[] = Object.freeze([
	1,
	1,
	1 / 2,
	1 / 6,
	1 / 24,
	1 / 120,
	1 / 720,
	1 / 5040,
	1 / 40320,
	1 / 362880,
	1 / 3628800,
	1 / 39916800,
	1 / 479001600,
	1 / 6227020800,
])

/**
 * Holds the magnitude of the smallest subnormal power of two's exponent, which offsets each index of
 * `EXPONENTIAL_POWERS`.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL] // 1
 * ```
 */
export const EXPONENTIAL_SUBNORMAL = 1074

/**
 * Holds the largest exponent of a finite power of two in double precision.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL + EXPONENTIAL_LARGEST] === 2 ** 1023 // true
 * ```
 */
export const EXPONENTIAL_LARGEST = 1023

/**
 * Holds the smallest exponent of a normal power of two in double precision.
 *
 * @example
 * ```ts
 * EXPONENTIAL_SMALLEST // -1022
 * ```
 */
export const EXPONENTIAL_SMALLEST = -1022

/**
 * Holds the extra binary exponent that carries a subnormal result through the normal range in two
 * exact steps.
 *
 * @example
 * ```ts
 * EXPONENTIAL_RESCUE // 60
 * ```
 */
export const EXPONENTIAL_RESCUE = 60

/**
 * Lists every power of two from 2^-1074 to 2^1023, each exact, indexed by its exponent plus
 * `EXPONENTIAL_SUBNORMAL`.
 *
 * @remarks
 * Each entry comes from integer arithmetic and correctly rounded division by exact powers of two,
 * never from a host's `Math.pow`, so every host holds the same bits.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL - 1] // 0.5
 * ```
 */
export const EXPONENTIAL_POWERS: readonly number[] = Object.freeze(
	Array.from({ length: EXPONENTIAL_SUBNORMAL + EXPONENTIAL_LARGEST + 1 }, (_, index) =>
		index >= EXPONENTIAL_SUBNORMAL
			? Number(2n ** BigInt(index - EXPONENTIAL_SUBNORMAL))
			: 1 /
				Number(2n ** BigInt(Math.min(EXPONENTIAL_SUBNORMAL - index, EXPONENTIAL_LARGEST))) /
				Number(2n ** BigInt(Math.max(0, EXPONENTIAL_SUBNORMAL - index - EXPONENTIAL_LARGEST))),
	),
)

/**
 * Maps each slot of the thread protocol's control buffer to its 32-bit index.
 *
 * @remarks
 * The calling thread writes a command's `arity` argument slots from `arguments`, each worker's share
 * bound from `bounds` (worker `i` reads slots `bounds + i` and `bounds + i + 1`), and the `opcode`,
 * then resets `done`, raises `generation`, and notifies it. Each worker counts itself into `ready`
 * before it reports ready and out after it stops, and adds itself to `done` when its share ends. A
 * share that throws ends its worker's program instead, which the thread host records as a failure.
 * `arguments` holds 12 slots, and a control buffer holds `bounds + size + 1` slots in all.
 *
 * @example
 * ```ts
 * new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4 + 1) * 4)) // a four-worker control
 * ```
 */
export const CONTROL_SLOTS = Object.freeze({
	generation: 0,
	done: 1,
	opcode: 2,
	arity: 3,
	ready: 4,
	arguments: 5,
	bounds: 17,
} as const)

/**
 * Maps each command of the thread protocol to the opcode the calling thread writes.
 *
 * @remarks
 * `multiply` runs the kernel's `multiply` export, which multiplies `F32` weights, over the worker's
 * share. `multiplyQ5_0`, `multiplyQ8_0`, `multiplyQ4_K`, `multiplyQ6_K`, and `multiplyBF16` each run
 * the export of the same name, which multiplies weights of the format the name ends with, so the
 * opcode alone selects the export and no argument slot carries a format. `attend` runs the `attend`
 * export, `attendTile` runs the `attendTile` export over a share of a vision run's tile heads, `gate`
 * runs the `gate` export, `convolve` runs the `convolve` export over a share of a
 * delta block's channels, `recur` runs the `recur` export over a share of its value heads, and
 * `stop` ends the worker's command loop. `activate`, `bias`, `center`, and `copy` run the export of
 * the same name over the worker's share, and `ring` runs the commands a ring records, as
 * `RING_SLOTS` and `RING_FIELDS` lay them out.
 *
 * @example
 * ```ts
 * THREAD_OPCODES.stop // 3
 * ```
 */
export const THREAD_OPCODES = Object.freeze({
	multiply: 1,
	attend: 2,
	stop: 3,
	gate: 4,
	multiplyQ5_0: 5,
	multiplyQ8_0: 6,
	multiplyQ4_K: 7,
	multiplyQ6_K: 8,
	multiplyBF16: 9,
	convolve: 10,
	recur: 11,
	attendTile: 12,
	quantizeQ8_0Share: 13,
	quantizeQ8_KShare: 14,
	multiplyTranspose: 15,
	multiplyTransposeBF16: 16,
	multiplyTransposeQ5_0: 17,
	multiplyTransposeQ8_0: 18,
	multiplyTransposeQ4_K: 19,
	multiplyTransposeQ6_K: 20,
	normalize: 21,
	rotate: 22,
	unit: 23,
	decay: 24,
	add: 25,
	experts: 26,
	activate: 27,
	bias: 28,
	center: 29,
	copy: 30,
	ring: 31,
	modulate: 32,
	scatterExperts: 33,
} as const)

/**
 * Maps each coordination word of a command ring to its offset from `CONTROL_SLOTS.arguments`.
 *
 * @remarks
 * The words are valid only while the control's `opcode` slot holds `THREAD_OPCODES.ring`. `length`
 * holds the ring's command count, `participants` the woken workers plus the caller, `spin` 1 when
 * waits may spin `THREAD_SPIN_MS` and 0 otherwise, and `abort` 1 after a fault or a timeout.
 * `sleepers` counts the participants parked on `progress`, `progress` holds the index of the command
 * allowed to run (`length` when done, negative after a fault), and `arrived` counts the shares
 * finished for the current command.
 *
 * @example
 * ```ts
 * Atomics.load(control, CONTROL_SLOTS.arguments + RING_SLOTS.progress)
 * ```
 */
export const RING_SLOTS = Object.freeze({
	length: 0,
	participants: 1,
	spin: 2,
	abort: 3,
	sleepers: 4,
	progress: 5,
	arrived: 6,
} as const)

/**
 * Maps each field of a command ring descriptor to its 32-bit word offset within the descriptor.
 *
 * @remarks
 * `opcode` holds a `THREAD_OPCODES` value other than `stop` and `ring`. `shares` holds the command's
 * share count: positive when the caller runs the tail share, 1 when the caller runs the command
 * alone, and negative when workers run every share. `total` holds the upper bound in the command's
 * units, `band` its granularity, and `arguments` opens the twelve kernel argument words.
 *
 * @example
 * ```ts
 * ring[command * RING_STRIDE + RING_FIELDS.opcode] = THREAD_OPCODES.copy
 * ```
 */
export const RING_FIELDS = Object.freeze({
	opcode: 0,
	shares: 1,
	total: 2,
	band: 3,
	arguments: 4,
} as const)

/**
 * Holds the most commands one command ring records before it executes.
 *
 * @remarks
 * A full ring executes and recording continues, so the limit is never an error.
 *
 * @example
 * ```ts
 * RING_LIMIT // 64
 * ```
 */
export const RING_LIMIT = 64

/**
 * Holds the number of 32-bit words each command ring descriptor occupies.
 *
 * @example
 * ```ts
 * RING_STRIDE // 16
 * ```
 */
export const RING_STRIDE = 16

/**
 * Maps each weight storage format to its integer code in the WebAssembly `experts` descriptor.
 *
 * @example
 * ```ts
 * EXPERT_FORMAT_CODES.Q4_K // 4
 * ```
 */
export const EXPERT_FORMAT_CODES = Object.freeze({
	F32: 0,
	BF16: 1,
	Q5_0: 2,
	Q8_0: 3,
	Q4_K: 4,
	Q6_K: 5,
} as const)

/**
 * Maps each logical group of the WebAssembly `experts` descriptor to its starting 32-bit word slot.
 *
 * @remarks
 * `gate`, `up`, and `down` each occupy three consecutive 32-bit words (`offset`, `stride`,
 * `format`). `input` occupies four consecutive 32-bit words (gate input byte address, gate input
 * byte stride, up input byte address, up input byte stride). `routes`, `scratch`, `output`,
 * `dimension`, `width`, and `active` occupy one 32-bit word each, and `length` is the total slot
 * count.
 *
 * @example
 * ```ts
 * EXPERT_DESCRIPTOR_SLOTS.length // 19
 * ```
 */
export const EXPERT_DESCRIPTOR_SLOTS = Object.freeze({
	gate: 0,
	up: 3,
	down: 6,
	input: 9,
	routes: 13,
	scratch: 14,
	output: 15,
	dimension: 16,
	width: 17,
	active: 18,
	length: 19,
} as const)

/**
 * Maps each parameter and local of the WebAssembly `experts` function to its local index.
 *
 * @example
 * ```ts
 * EXPERT_LOCALS.work // 3
 * ```
 */
export const EXPERT_LOCALS = Object.freeze({
	descriptor: 0,
	start: 1,
	end: 2,
	work: 3,
	token: 4,
	expert: 5,
	active: 6,
	dimension: 7,
	width: 8,
	scratch: 9,
	output: 10,
	input: 11,
	weight: 12,
	format: 13,
	stride: 14,
	quantized: 15,
} as const)

/**
 * Holds the longest time, in milliseconds, a thread may take to report ready or to finish its share.
 *
 * @remarks
 * A thread host's `timeout` option sets another bound for its start; a thread executor bounds every
 * share by this one.
 *
 * @example
 * ```ts
 * THREAD_TIMEOUT // 60000
 * ```
 */
export const THREAD_TIMEOUT = 60_000

/**
 * Holds the bounded busy-spin window, in milliseconds, that `KERNEL_PROGRAM` workers and
 * `ThreadExecutor` spin before parking on `Atomics.wait`.
 *
 * @example
 * ```ts
 * THREAD_SPIN_MS // 0.25
 * ```
 */
export const THREAD_SPIN_MS = 0.25

/**
 * Holds the most UTF-16 code units a thread fault keeps of each text: the reason a worker gives for
 * failing to start, and the name and the message of the error a worker raises after it started.
 *
 * @example
 * ```ts
 * THREAD_FAULT_LIMIT // 500
 * ```
 */
export const THREAD_FAULT_LIMIT = 500

/**
 * Maps each slot of a thread host's status buffer to its 32-bit index.
 *
 * @remarks
 * A host creates the buffer when it starts and sends it to every worker beside the setup. A worker
 * that raises or exits with a nonzero code after it starts records its failure, and so do the host's
 * own listeners for a failure only the calling thread observes; the first failure wins, and the
 * record never resets. A failure claims the record by writing its worker's index plus one in
 * `claim`, writes the raised error's name and message, and only then publishes the index plus one in
 * `fault`, so a thread that reads a nonzero `fault` reads the whole record. `name` and `message` hold
 * each text's length in UTF-16 code units plus one, and 0 when the failure carries no such text: an
 * exit carries neither, and a thrown value that is not an `Error` carries a message alone. The code
 * units follow from `text`: `THREAD_FAULT_LIMIT + 1` of the name, then as many of the message, each
 * text cut at that length. While a server host's `wait` blocks on a slot of the setup's control
 * buffer, it records that slot's index plus one in `watch` and the value it waits on in `value`, so
 * a failing worker can change that slot and wake it. A zero `fault`, `claim`, or `watch` records
 * nothing.
 *
 * @example
 * ```ts
 * Atomics.load(status, THREAD_STATUS_SLOTS.fault) // 0 while every worker runs
 * ```
 */
export const THREAD_STATUS_SLOTS = Object.freeze({
	fault: 0,
	watch: 1,
	value: 2,
	claim: 3,
	name: 4,
	message: 5,
	text: 6,
} as const)

/**
 * Holds the source of the function expression each thread host's bootstrap calls to record its
 * worker's failure in the host's status buffer.
 *
 * @remarks
 * A bootstrap runs in a worker, which imports nothing, so each host face interpolates this one-line
 * source into its bootstrap line. The function takes the status buffer, the setup's control buffer,
 * the worker's index, and `{ error }` holding the thrown value, or no fourth argument for a failure
 * that threw nothing, such as an exit. Unless an earlier failure holds the record, it claims the
 * record, writes an `Error`'s name and message, or another value's `String` form as the message
 * alone, each cut at `THREAD_FAULT_LIMIT + 1` code units, and publishes the worker in `fault`; a
 * value whose name or text cannot be read writes the message `an unreadable value`. It then changes
 * the control slot a server host's `wait` records in `watch` away from the value it waits on, and
 * notifies that slot, so the wait wakes.
 *
 * @example
 * ```ts
 * `const report = ${THREAD_FAULT_RECORDER}; report(status, setup.control, setup.index, { error })`
 * ```
 */
export const THREAD_FAULT_RECORDER: string = `(status, control, index, failure) => { const cells = new Int32Array(status); if (Atomics.compareExchange(cells, ${THREAD_STATUS_SLOTS.claim}, 0, index + 1) !== 0) return; if (failure !== undefined) { const texts = ((error) => { try { return error instanceof Error ? [String(error.name), String(error.message)] : [undefined, String(error)] } catch { return [undefined, 'an unreadable value'] } })(failure.error); const units = new Uint16Array(status, ${THREAD_STATUS_SLOTS.text * Int32Array.BYTES_PER_ELEMENT}, ${2 * (THREAD_FAULT_LIMIT + 1)}); for (const [half, text] of texts.entries()) { if (text === undefined) continue; const length = Math.min(text.length, ${THREAD_FAULT_LIMIT + 1}); for (let unit = 0; unit < length; unit += 1) units[half * ${THREAD_FAULT_LIMIT + 1} + unit] = text.charCodeAt(unit); Atomics.store(cells, half === 0 ? ${THREAD_STATUS_SLOTS.name} : ${THREAD_STATUS_SLOTS.message}, length + 1) } } Atomics.store(cells, ${THREAD_STATUS_SLOTS.fault}, index + 1); const watch = Atomics.load(cells, ${THREAD_STATUS_SLOTS.watch}); if (watch === 0) return; const slots = new Int32Array(control); const value = Atomics.load(cells, ${THREAD_STATUS_SLOTS.value}); Atomics.compareExchange(slots, watch - 1, value, ~value); Atomics.notify(slots, watch - 1) }`

/**
 * Holds the program of the kernel's command loop, which a thread executor runs on every worker.
 *
 * @remarks
 * A worker starts from text, because the package ships one bundle per face, and a worker file beside
 * the bundle would differ between the `.ts` source tree and the built `.js` output. Each host face
 * appends one bootstrap line that hands the first message, a `ThreadContext`, to `serveThread`. The
 * program imports nothing: it instantiates the kernel module over the shared memory, counts itself
 * into the control's `ready` slot, reports ready, and serves commands until `stop`, calling the
 * export the opcode's `THREAD_OPCODES` name names over the share bounds its slots name. On a control
 * buffer holding `activeSlot`, `sleepersSlot`, and per-worker wake slots (`sleepersSlot + 1 + index`),
 * each active worker waits on its own wake slot and may spin up to `THREAD_SPIN_MS` ms before
 * sleeping with its Dekker bit published in `sleepersSlot`, so inactive trailing workers are never
 * woken on active-subset dispatches and active commands avoid OS futex wakes while busy. It reads its
 * initial wait counter before reporting ready, so a command sent the moment every worker is ready is
 * never missed. It waits again while its wait slot still holds the counter it last served, so a spurious
 * wake runs no share and counts nothing done. A share that throws, such as a WebAssembly trap, ends the
 * program with that error: the worker counts itself neither done nor out of `ready`, and its host records
 * the failure with the error's name and message and refuses the waiting thread.
 *
 * At its start the program maps each opcode other than `stop` and `ring` to its export and to the
 * export's arity, its parameter count less the two share bounds, and allocates every scratch array it
 * reads later. One `call` function runs a share by a direct call for arities 1, 2, 3, 5, 6, 7, 8, 9,
 * and 12, with no argument array and no spread, and throws for any other arity. On `ring`, a worker
 * reads the ring's length, participants, and spin flag from the `RING_SLOTS` words, and copies the
 * commands it holds a share of from the setup's `ring` buffer into a local plan: the share bounds
 * come from an inlined copy of `computeShare`, so each thread runs the rows a single-command dispatch
 * gives it. It runs each planned command after `progress` reaches that command's index, spinning
 * `THREAD_SPIN_MS` ms when the ring's spin flag is 1 and 64 polls when it is 0, then parking in 50 ms
 * waits. After its share it counts itself into `arrived`, and the last share holder resets `arrived`
 * and raises `progress`. On its last planned command a worker counts itself into `done` before it
 * arrives, so `done` is settled when `progress` reaches the ring's length. A negative `progress` or
 * a nonzero `abort` ends the worker's ring early: it counts itself into `done` and stops spinning. A
 * setup without a `ring` buffer runs single commands alone.
 *
 * @example
 * ```ts
 * KERNEL_PROGRAM.source.startsWith('function serveThread(setup, post) {') // true
 * ```
 */
export const KERNEL_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	const exports = ${JSON.stringify(Object.fromEntries(Object.entries(THREAD_OPCODES).map(([name, opcode]) => [opcode, name])))}
	let kernel
	try {
		kernel = new WebAssembly.Instance(setup.module, { env: { memory: setup.memory, exp: Math.exp } }).exports
	} catch (error) {
		post({ error: String(error) })
		return
	}
	const fns = []
	const arity = []
	for (const [key, name] of Object.entries(exports)) {
		const code = Number(key)
		if (code === ${THREAD_OPCODES.stop} || code === ${THREAD_OPCODES.ring}) continue
		const fn = kernel[name]
		if (typeof fn === 'function') {
			fns[code] = fn
			arity[code] = fn.length - 2
		}
	}
	const single = new Int32Array(12)
	const ring = setup.ring === undefined ? undefined : new Int32Array(setup.ring)
	const planStride = 17
	const plan = setup.ring === undefined ? undefined : new Int32Array(${RING_LIMIT * 17})
	const ringLengthSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.length}
	const ringParticipantsSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.participants}
	const ringSpinSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.spin}
	const ringAbortSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.abort}
	const ringSleepersSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.sleepers}
	const ringProgressSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.progress}
	const ringArrivedSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.arrived}
	function computeShare(total, index, shares, band) {
		return Math.min(total, band * Math.floor((index * Math.ceil(total / band)) / shares))
	}
	function call(fn, count, source, base, start, end) {
		let from = source
		let at = base
		if (source === control) {
			for (let slot = 0; slot < count; slot += 1) single[slot] = Atomics.load(control, base + slot)
			from = single
			at = 0
		}
		switch (count) {
			case 1:
				fn(from[at], start, end)
				return
			case 2:
				fn(from[at], from[at + 1], start, end)
				return
			case 3:
				fn(from[at], from[at + 1], from[at + 2], start, end)
				return
			case 5:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], start, end)
				return
			case 6:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], start, end)
				return
			case 7:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], from[at + 6], start, end)
				return
			case 8:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], from[at + 6], from[at + 7], start, end)
				return
			case 9:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], from[at + 6], from[at + 7], from[at + 8], start, end)
				return
			case 12:
				fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], from[at + 6], from[at + 7], from[at + 8], from[at + 9], from[at + 10], from[at + 11], start, end)
				return
			default:
				throw new Error('Unsupported kernel arity: ' + count)
		}
	}
	const activeSlot = ${CONTROL_SLOTS.bounds} + setup.size + 1
	const sleepersSlot = activeSlot + 1
	const wakeSlot = sleepersSlot + 1 + setup.index
	const hasFast = control.length >= sleepersSlot + 1 + setup.size
	const waitSlot = hasFast ? wakeSlot : ${CONTROL_SLOTS.generation}
	const hasBit = hasFast && setup.index < 31
	const myBit = hasBit ? (1 << setup.index) : 0
	if (hasFast) Atomics.or(control, sleepersSlot, 1 << 31)
	let busy = false
	let seen = Atomics.load(control, waitSlot)
	Atomics.add(control, ${CONTROL_SLOTS.ready}, 1)
	post({ ready: true })
	for (;;) {
		while (Atomics.load(control, waitSlot) === seen) {
			if (hasFast && busy) {
				const spinStart = performance.now()
				for (let spins = 0; ; spins += 1) {
					if (Atomics.load(control, waitSlot) !== seen) break
					if ((spins & 255) === 255 && performance.now() - spinStart >= ${THREAD_SPIN_MS}) {
						busy = false
						break
					}
				}
			}
			if (Atomics.load(control, waitSlot) !== seen) break
			if (hasBit) {
				Atomics.or(control, sleepersSlot, myBit)
				if (Atomics.load(control, waitSlot) !== seen) {
					Atomics.and(control, sleepersSlot, ~myBit)
					break
				}
				Atomics.wait(control, waitSlot, seen)
				Atomics.and(control, sleepersSlot, ~myBit)
			} else {
				Atomics.wait(control, waitSlot, seen)
			}
		}
		seen = Atomics.load(control, waitSlot)
		const opcode = Atomics.load(control, ${CONTROL_SLOTS.opcode})
		if (opcode === ${THREAD_OPCODES.stop}) break
		if (opcode === ${THREAD_OPCODES.ring} && ring !== undefined && plan !== undefined) {
			const length = Atomics.load(control, ringLengthSlot)
			const workerCount = Atomics.load(control, ringParticipantsSlot) - 1
			const ringSpin = Atomics.load(control, ringSpinSlot)
			let planCount = 0
			for (let k = 0; k < length; k += 1) {
				const rBase = k * ${RING_STRIDE}
				const rawShares = ring[rBase + ${RING_FIELDS.shares}]
				const workerShares = rawShares < 0 ? -rawShares : rawShares - 1
				if (setup.index >= workerShares) continue
				const totalShares = rawShares < 0 ? -rawShares : rawShares
				const op = ring[rBase + ${RING_FIELDS.opcode}]
				const total = ring[rBase + ${RING_FIELDS.total}]
				const band = ring[rBase + ${RING_FIELDS.band}]
				const pBase = planCount * planStride
				plan[pBase] = k
				plan[pBase + 1] = op
				plan[pBase + 2] = totalShares
				plan[pBase + 3] = computeShare(total, setup.index, totalShares, band)
				plan[pBase + 4] = computeShare(total, setup.index + 1, totalShares, band)
				const argCount = arity[op] ?? 0
				for (let slot = 0; slot < argCount; slot += 1) plan[pBase + 5 + slot] = ring[rBase + ${RING_FIELDS.arguments} + slot]
				planCount += 1
			}
			if (planCount === 0) {
				if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === workerCount && Atomics.load(control, ringAbortSlot) !== 0) Atomics.notify(control, ${CONTROL_SLOTS.done})
				busy = hasFast && ringSpin === 1
				continue
			}
			let aborted = false
			for (let p = 0; p < planCount; p += 1) {
				const pBase = p * planStride
				const k = plan[pBase]
				const op = plan[pBase + 1]
				const totalShares = plan[pBase + 2]
				const start = plan[pBase + 3]
				const end = plan[pBase + 4]
				let progress = Atomics.load(control, ringProgressSlot)
				if (progress < 0 || Atomics.load(control, ringAbortSlot) !== 0) {
					aborted = true
					break
				}
				if (progress !== k) {
					if (progress < 0 || Atomics.load(control, ringAbortSlot) !== 0) {
						aborted = true
						break
					}
					if (ringSpin === 1) {
						const spinStart = performance.now()
						for (let spins = 0; ; spins += 1) {
							progress = Atomics.load(control, ringProgressSlot)
							if (progress === k || progress < 0 || Atomics.load(control, ringAbortSlot) !== 0) break
							if ((spins & 255) === 255 && performance.now() - spinStart >= ${THREAD_SPIN_MS}) break
						}
					} else {
						for (let spins = 0; spins < 64; spins += 1) {
							progress = Atomics.load(control, ringProgressSlot)
							if (progress === k || progress < 0 || Atomics.load(control, ringAbortSlot) !== 0) break
						}
					}
					while (progress !== k && progress >= 0 && Atomics.load(control, ringAbortSlot) === 0) {
						Atomics.add(control, ringSleepersSlot, 1)
						progress = Atomics.load(control, ringProgressSlot)
						if (progress !== k && progress >= 0 && Atomics.load(control, ringAbortSlot) === 0) Atomics.wait(control, ringProgressSlot, progress, 50)
						Atomics.sub(control, ringSleepersSlot, 1)
						progress = Atomics.load(control, ringProgressSlot)
					}
					if (progress < 0 || Atomics.load(control, ringAbortSlot) !== 0) {
						aborted = true
						break
					}
				}
				if (end > start) call(fns[op], arity[op], plan, pBase + 5, start, end)
				if (p === planCount - 1) {
					if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === workerCount && Atomics.load(control, ringAbortSlot) !== 0) {
						Atomics.notify(control, ${CONTROL_SLOTS.done})
					}
				}
				if (Atomics.add(control, ringArrivedSlot, 1) + 1 === totalShares) {
					Atomics.store(control, ringArrivedSlot, 0)
					if (Atomics.load(control, ringAbortSlot) === 0 && Atomics.compareExchange(control, ringProgressSlot, k, k + 1) === k) {
						if (Atomics.load(control, ringSleepersSlot) > 0) Atomics.notify(control, ringProgressSlot)
					}
				}
			}
			if (aborted) {
				if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === workerCount) Atomics.notify(control, ${CONTROL_SLOTS.done})
				busy = false
			} else {
				busy = hasFast && ringSpin === 1
			}
			continue
		}
		const active = hasFast ? (Atomics.load(control, activeSlot) || setup.size) : setup.size
		const start = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index)
		const end = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index + 1)
		if (end > start) call(fns[opcode], Atomics.load(control, ${CONTROL_SLOTS.arity}), control, ${CONTROL_SLOTS.arguments}, start, end)
		busy = hasFast && end > start && (active < setup.size || setup.size <= 4)
		if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === active) Atomics.notify(control, ${CONTROL_SLOTS.done})
	}
	Atomics.sub(control, ${CONTROL_SLOTS.ready}, 1)
	post({ stopped: true })
}
`,
})

/**
 * Holds the most state tokens one backbone `embed` admits when its options name no `limit`.
 *
 * @remarks
 * The P1 probe read a 128-token state on SmolLM2-135M within 450 ms on 15 Node workers, so this is
 * the admitted state limit.
 *
 * @example
 * ```ts
 * BACKBONE_LIMIT // 128
 * ```
 */
export const BACKBONE_LIMIT = 128

/**
 * Holds the most image tokens one encoder `encode` admits when its input names no `limit`.
 *
 * @example
 * ```ts
 * ENCODER_LIMIT // 1024
 * ```
 */
export const ENCODER_LIMIT = 1024

/**
 * Holds the `general.architecture` value of a projector file, mirroring llama.cpp's `clip` files.
 *
 * @example
 * ```ts
 * CLIP_ARCHITECTURE // 'clip'
 * ```
 */
export const CLIP_ARCHITECTURE = 'clip'

/**
 * Holds the `clip.projector_type` value of the one projector graph the encoder runs, llama.cpp's
 * `qwen3vl` graph (`tools/mtmd/models/qwen3vl.cpp`).
 *
 * @example
 * ```ts
 * CLIP_PROJECTOR // 'qwen3vl_merger'
 * ```
 */
export const CLIP_PROJECTOR = 'qwen3vl_merger'

/**
 * Maps the facts a projector file states about its graph to the `clip.*` metadata keys that hold
 * them.
 *
 * @remarks
 * `vision` mirrors `clip.has_vision_encoder`, `projector` mirrors `clip.projector_type`, `gelu`
 * mirrors `clip.use_gelu`, and `deepstack` mirrors `clip.vision.is_deepstack_layers`, one flag per
 * block.
 *
 * @example
 * ```ts
 * CLIP_KEYS.projector // 'clip.projector_type'
 * ```
 */
export const CLIP_KEYS = Object.freeze({
	vision: 'clip.has_vision_encoder',
	projector: 'clip.projector_type',
	gelu: 'clip.use_gelu',
	deepstack: 'clip.vision.is_deepstack_layers',
} as const)

/**
 * Maps each `Projector` member to the `clip.vision.*` metadata key that holds it.
 *
 * @example
 * ```ts
 * PROJECTOR_KEYS.dimension // 'clip.vision.embedding_length'
 * ```
 */
export const PROJECTOR_KEYS = Object.freeze({
	dimension: 'clip.vision.embedding_length',
	layers: 'clip.vision.block_count',
	heads: 'clip.vision.attention.head_count',
	width: 'clip.vision.feed_forward_length',
	projection: 'clip.vision.projection_dim',
	patch: 'clip.vision.patch_size',
	merge: 'clip.vision.spatial_merge_size',
	size: 'clip.vision.image_size',
	epsilon: 'clip.vision.attention.layer_norm_epsilon',
	mean: 'clip.vision.image_mean',
	scale: 'clip.vision.image_std',
} as const)

/**
 * Holds the name of the normalization before the vision blocks, which llama.cpp's `qwen3vl` graph
 * applies when a file holds it and the encoder refuses.
 *
 * @example
 * ```ts
 * VISION_PRE_NORM // 'v.pre_ln.weight'
 * ```
 */
export const VISION_PRE_NORM = 'v.pre_ln.weight'

/**
 * Holds the frequency base of the vision encoder's two-axis rotary, as llama.cpp's `qwen3vl` graph
 * passes it to `ggml_rope_multi`.
 *
 * @example
 * ```ts
 * VISION_THETA // 10000
 * ```
 */
export const VISION_THETA = 10_000

/**
 * Holds the cubic coefficient of the tanh GELU, `GELU_COEF_A` in llama.cpp's `ggml-cpu/vec.h`, in
 * single precision.
 *
 * @example
 * ```ts
 * GELU_COEFFICIENT === Math.fround(0.044715) // true
 * ```
 */
export const GELU_COEFFICIENT = Math.fround(0.044715)

/**
 * Holds √(2/π) in single precision, `SQRT_2_OVER_PI` in llama.cpp's `ggml-cpu/vec.h`.
 *
 * @example
 * ```ts
 * GELU_SCALE === Math.fround(Math.sqrt(2 / Math.PI)) // true
 * ```
 */
export const GELU_SCALE = Math.fround(0.7978845608028654)

/**
 * Holds the magnitude past which llama.cpp's table GELU returns 0 below and the input above.
 *
 * @example
 * ```ts
 * GELU_LIMIT // 10
 * ```
 */
export const GELU_LIMIT = 10

/**
 * Holds the largest seed a sampler takes, 2³² − 1.
 *
 * @remarks
 * `seededRandom` of `@orkestrel/contract` reads its seed as an unsigned 32-bit integer, so a larger
 * seed would wrap onto a smaller one.
 *
 * @example
 * ```ts
 * SEED_LIMIT // 4294967295
 * ```
 */
export const SEED_LIMIT = 4_294_967_295

/**
 * Holds the largest top-k count `computeTopK` selects in one pass over the logits; a larger count
 * sorts every token.
 *
 * @remarks
 * On 49,152 logits, SmolLM2's vocabulary, one solo Node run on 2026-11-20 read the selection at
 * 0.38 ms for this count on seeded logits, and at 12.9 ms when the logits ascend by id, its worst
 * case, against 11.6 ms for the full sort of the seeded logits. The worst case grows with the count:
 * an earlier probe of the same selection read 21.5 ms at 128 and 216 ms at 1,024.
 *
 * @example
 * ```ts
 * SAMPLER_SELECTION_LIMIT // 64
 * ```
 */
export const SAMPLER_SELECTION_LIMIT = 64

/**
 * Holds the bytes in one WebAssembly memory page.
 *
 * @remarks
 * Mirrors the page size the WebAssembly specification fixes for a 32-bit memory.
 *
 * @example
 * ```ts
 * Math.ceil(bytes / MEMORY_PAGE) // the pages a memory of `bytes` bytes needs
 * ```
 */
export const MEMORY_PAGE = 65_536

/**
 * Maps each parameter of a head to the name of the GGUF tensor a head file stores it under.
 *
 * @remarks
 * `matrix` holds the `[labels, width]` weight matrix, which GGUF records innermost first as
 * `[width, labels]`; `bias` holds `[labels]`; `mean` and `scale` hold `[width]`.
 *
 * @example
 * ```ts
 * HEAD_TENSORS.matrix // 'head.weight'
 * ```
 */
export const HEAD_TENSORS = Object.freeze({
	matrix: 'head.weight',
	bias: 'head.bias',
	mean: 'head.mean',
	scale: 'head.scale',
} as const)

/**
 * Holds the provider name an infer embedder stamps onto its model identity.
 *
 * @example
 * ```ts
 * INFER_EMBED_NAME // 'infer'
 * ```
 */
export const INFER_EMBED_NAME = 'infer'

/**
 * Holds the display name an infer judge takes when its options name none.
 *
 * @example
 * ```ts
 * INFER_JUDGE_NAME // 'infer'
 * ```
 */
export const INFER_JUDGE_NAME = 'infer'

/**
 * Holds the text that opens every infer judge's `model`, before the base digest and the head
 * digests.
 *
 * @example
 * ```ts
 * judge.model.startsWith(INFER_MODEL_PREFIX) // true
 * ```
 */
export const INFER_MODEL_PREFIX = 'infer:'

/**
 * Holds the display name an infer provider takes when its options name none.
 *
 * @example
 * ```ts
 * INFER_PROVIDER_NAME // 'infer'
 * ```
 */
export const INFER_PROVIDER_NAME = 'infer'

/**
 * Holds the sampler options an infer provider takes for each key its options leave out: a
 * temperature of 0.8, a top-k of 40, and a top-p of 0.9.
 *
 * @remarks
 * Each value mirrors the default Ollama gives its `temperature`, `top_k`, and `top_p` options.
 *
 * @example
 * ```ts
 * INFER_PROVIDER_SAMPLER.topK // 40
 * ```
 */
export const INFER_PROVIDER_SAMPLER = Object.freeze({
	temperature: 0.8,
	topK: 40,
	topP: 0.9,
})

/**
 * Holds the maximum number of compiled `SchemaMask` instances retained by an `InferProvider`'s
 * bounded LRU schema cache.
 *
 * @example
 * ```ts
 * PROVIDER_MASK_CACHE // 16
 * ```
 */
export const PROVIDER_MASK_CACHE = 16

/**
 * Holds the maximum number of compiled `SchemaGrammar` instances retained by the canonical LRU
 * grammar cache in `compileSchemaGrammar`.
 *
 * @example
 * ```ts
 * SCHEMA_GRAMMAR_CACHE // 64
 * ```
 */
export const SCHEMA_GRAMMAR_CACHE = 64

/**
 * Lists the JSON Schema constraint keywords refused by `compileSchemaGrammar` and stripped by
 * `sanitizeToolSchema`.
 *
 * @example
 * ```ts
 * SCHEMA_GRAMMAR_KEYWORDS.includes('format') // true
 * ```
 */
export const SCHEMA_GRAMMAR_KEYWORDS: readonly string[] = Object.freeze([
	'pattern',
	'format',
	'multipleOf',
	'allOf',
	'$ref',
	'if',
	'then',
	'else',
	'dependentRequired',
	'minProperties',
	'contains',
	'unevaluatedProperties',
])

/**
 * Holds the maximum number of compiled chat template AST trees retained by `ChatTemplate`'s
 * bounded LRU template-tree cache.
 *
 * @example
 * ```ts
 * TEMPLATE_TREE_CACHE // 32
 * ```
 */
export const TEMPLATE_TREE_CACHE = 32

/**
 * Holds the maximum consecutive RFC 8259 whitespace bytes admitted at one JSON structural gap in
 * `SchemaMask`.
 *
 * @example
 * ```ts
 * SCHEMA_SPACE_LIMIT // 16
 * ```
 */
export const SCHEMA_SPACE_LIMIT = 16

/**
 * Holds the maximum consecutive deterministic bytes coalesced in one `SchemaMask.force` call.
 *
 * @example
 * ```ts
 * SCHEMA_FORCE_LIMIT // 128
 * ```
 */
export const SCHEMA_FORCE_LIMIT = 128

/**
 * Holds the maximum cached bitset states retained per `ClosureMask` instance.
 *
 * @example
 * ```ts
 * CLOSURE_MASK_CACHE_LIMIT // 256
 * ```
 */
export const CLOSURE_MASK_CACHE_LIMIT = 256

/**
 * Holds the maximum non-opening tokens admitted while `ProseMask` remains in an owed phase before
 * refusing non-opening tokens in `owed2`.
 *
 * @example
 * ```ts
 * PROSE_OWED_LIMIT // 2
 * ```
 */
export const PROSE_OWED_LIMIT = 2

/**
 * Holds the minimum consecutive alphanumeric character run length flagged by `scanRepetition`.
 *
 * @example
 * ```ts
 * REPETITION_RUN_LIMIT // 24
 * ```
 */
export const REPETITION_RUN_LIMIT = 24

/**
 * Holds the minimum periodic cycle span floor in UTF-16 code units flagged by `scanRepetition`.
 *
 * @example
 * ```ts
 * REPETITION_SPAN_LIMIT // 24
 * ```
 */
export const REPETITION_SPAN_LIMIT = 24

/**
 * Holds the maximum periodic cycle period in UTF-16 code units inspected by `scanRepetition`.
 *
 * @example
 * ```ts
 * REPETITION_PERIOD_LIMIT // 120
 * ```
 */
export const REPETITION_PERIOD_LIMIT = 120

/** Matches one Unicode letter or number character inside `scanRepetition`. */
export const REPETITION_ALNUM_PATTERN: RegExp = /[\p{L}\p{N}]/u

/** Matches one Unicode combining mark attached to a preceding base code point inside `scanRepetition`. */
export const REPETITION_MARK_PATTERN: RegExp = /\p{M}/u

/**
 * Holds how many of the last token ids the presence penalty reads: Ollama's default
 * `repeat_last_n`, which it passes to llama.cpp's penalty sampler as `penalty_last_n`.
 *
 * @example
 * ```ts
 * PRESENCE_WINDOW // 64
 * ```
 */
export const PRESENCE_WINDOW = 64

/**
 * Holds the text that opens a chat turn in Qwen3.5's format, Ollama's `imStartTag`.
 *
 * @example
 * ```ts
 * QWEN35_TURN_OPEN // '<|im_start|>'
 * ```
 */
export const QWEN35_TURN_OPEN = '<|im_start|>'

/**
 * Holds the text that ends a chat turn in Qwen3.5's format, Ollama's `imEndTag`.
 *
 * @example
 * ```ts
 * QWEN35_TURN_CLOSE // '<|im_end|>'
 * ```
 */
export const QWEN35_TURN_CLOSE = '<|im_end|>'

/**
 * Holds the tag that opens a tool call in a Qwen3.5 reply.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_OPEN // '<tool_call>'
 * ```
 */
export const QWEN35_TOOL_OPEN = '<tool_call>'

/**
 * Holds the tag that closes a tool call in a Qwen3.5 reply.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_CLOSE // '</tool_call>'
 * ```
 */
export const QWEN35_TOOL_CLOSE = '</tool_call>'

/**
 * Holds the tag that opens a tool result in a Qwen3.5 prompt.
 *
 * @example
 * ```ts
 * QWEN35_RESPONSE_OPEN // '<tool_response>'
 * ```
 */
export const QWEN35_RESPONSE_OPEN = '<tool_response>'

/**
 * Holds the tag that closes a tool result in a Qwen3.5 prompt.
 *
 * @example
 * ```ts
 * QWEN35_RESPONSE_CLOSE // '</tool_response>'
 * ```
 */
export const QWEN35_RESPONSE_CLOSE = '</tool_response>'

/**
 * Holds the text Ollama's `qwen3.5` renderer writes after `system` and a line break, before the
 * first tool definition, when a request advertises tools.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/renderers/qwen35.go`, line 235.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_PREAMBLE.endsWith('<tools>') // true
 * ```
 */
export const QWEN35_TOOL_PREAMBLE: string =
	'# Tools\n\nYou have access to the following functions:\n\n<tools>'

/**
 * Holds the text Ollama's `qwen3.5` renderer writes after the last tool definition: the closing
 * `</tools>` tag, the call format, and the reminder.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/renderers/qwen35.go`, lines 19 to 43, its `qwen35ToolPostamble`.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_POSTAMBLE.endsWith('</IMPORTANT>') // true
 * ```
 */
export const QWEN35_TOOL_POSTAMBLE: string =
	'\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>'

/**
 * Holds the pattern of a tag Ollama's tool-call reader rewrites into an XML element with a `name`
 * attribute: `<tag=value>` becomes `<tag name="value">`, `qwenTagRegex`.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/parsers/qwen3coder.go`, line 421. Go's `\w` is the ASCII word
 * class JavaScript's `\w` matches without the `u` flag.
 *
 * @example
 * ```ts
 * '<function=refund>'.replace(QWEN35_TAG_PATTERN, '<$1 name="$2">') // '<function name="refund">'
 * ```
 */
export const QWEN35_TAG_PATTERN = /<(\w+)=([^>]+)>/g

/**
 * Holds the pattern of an element tag Ollama's tool-call reader keeps as markup, `qwenXMLTagRegex`:
 * an opening or closing `function` or `parameter` tag, with an optional `name` attribute.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/parsers/qwen3coder.go`, line 422. Go's `\s` is the class of tab,
 * line feed, form feed, carriage return, and space, written out here.
 *
 * @example
 * ```ts
 * '<parameter name="order">'.match(QWEN35_ELEMENT_PATTERN) // ['<parameter name="order">']
 * ```
 */
export const QWEN35_ELEMENT_PATTERN = /<\/?(?:function|parameter)(?:[\t\n\f\r ]+name="[^"]*")?>/g

/**
 * Holds the strict identifier pattern admitted for Qwen3.5 tool-call function names and parameter
 * keys: an ASCII letter or underscore followed by ASCII letters, digits, underscores, dots, colons,
 * or hyphens.
 *
 * @example
 * ```ts
 * QWEN35_IDENTIFIER_PATTERN.test('get_weather') // true
 * QWEN35_IDENTIFIER_PATTERN.test('bad><|im_end|>') // false
 * ```
 */
export const QWEN35_IDENTIFIER_PATTERN = /^[A-Za-z_][A-Za-z0-9_.:-]*$/

/**
 * Holds the prefix of a tool call's id, as Ollama's `toolCallId` writes it.
 *
 * @example
 * ```ts
 * TOOL_ID_PREFIX // 'call_'
 * ```
 */
export const TOOL_ID_PREFIX = 'call_'

/**
 * Holds the characters of a tool call's id after its prefix, as Ollama's `toolCallId` draws them.
 *
 * @example
 * ```ts
 * TOOL_ID_ALPHABET.length // 36
 * ```
 */
export const TOOL_ID_ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789'

/**
 * Holds how many characters a tool call's id draws after its prefix, as Ollama's `toolCallId` does.
 *
 * @example
 * ```ts
 * TOOL_ID_LENGTH // 8
 * ```
 */
export const TOOL_ID_LENGTH = 8

/**
 * Lists SHA-256's 64 round constants, FIPS 180-4 § 4.2.2.
 *
 * @example
 * ```ts
 * SHA256_ROUNDS[0] // 0x428a2f98
 * ```
 */
export const SHA256_ROUNDS: readonly number[] = Object.freeze([
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
])

/**
 * Holds SHA-256's 64 round constants as signed 32-bit words, the `SHA256_ROUNDS` values in the
 * form `compressSHA256` adds them.
 *
 * @remarks
 * Each word holds the same 32 bits as the matching `SHA256_ROUNDS` entry, so `compressSHA256` reads
 * one typed array element per round with no conversion. Treat the array as read-only.
 *
 * @example
 * ```ts
 * SHA256_WORDS[0] >>> 0 // 0x428a2f98
 * ```
 */
export const SHA256_WORDS: Int32Array<ArrayBuffer> = Int32Array.from(SHA256_ROUNDS)

/**
 * Holds the state a SHA-256 computation starts from: FIPS 180-4 § 5.3.3's initial hash value, no
 * buffered bytes, and no bytes absorbed.
 *
 * @example
 * ```ts
 * finishSHA256(SHA256_START) // 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
 * ```
 */
export const SHA256_START: SHA256State = Object.freeze({
	words: Object.freeze([
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
	]),
	tail: Object.freeze(new Uint8Array(0)),
	length: 0,
})

/**
 * Holds the length from which `digestBytes` digests through `updateSHA256` rather than
 * `crypto.subtle`, which refuses 2^31 bytes or more on Node 22 (read 2026-11-28 on Node 22.23.5).
 *
 * @example
 * ```ts
 * SHA256_LIMIT // 2147483648
 * ```
 */
export const SHA256_LIMIT = 2 ** 31

/**
 * Holds the most bytes `digestBytes` absorbs between two yields to the event loop on its
 * `updateSHA256` path.
 *
 * @example
 * ```ts
 * SHA256_PIECE // 67108864
 * ```
 */
export const SHA256_PIECE = 2 ** 26

/**
 * Holds the most 64-byte blocks `updateSHA256` hands one `compressSHA256` call, so the call's
 * message schedule stays at 256 KiB.
 *
 * @example
 * ```ts
 * SHA256_BLOCKS // 1024
 * ```
 */
export const SHA256_BLOCKS = 1024

/**
 * Holds the most bytes one host read of a byte source takes, and its default: a longer range reads
 * in pieces of this length, under the 2^31 bytes one `node:fs` read admits.
 *
 * @example
 * ```ts
 * PIECE_LIMIT // 1073741824
 * ```
 */
export const PIECE_LIMIT = 2 ** 30

/**
 * Holds the most pieces `createBackbone` reads a base file in, one `load` event after each, for a
 * file below 16 GiB.
 *
 * @remarks
 * Each piece is the smallest power of two that splits the file into at most this many, capped at
 * `PIECE_LIMIT` bytes, so a file of 16 GiB or more reads in more pieces, and every read starts on a
 * piece boundary of a cached source whose pieces are a power of two long.
 *
 * @example
 * ```ts
 * LOAD_PIECES // 16
 * ```
 */
export const LOAD_PIECES = 16

/**
 * Lists the decoder block groups a LoRA adapter pair can modify.
 *
 * @example
 * ```ts
 * ADAPTER_GROUPS.includes('delta') // true
 * ```
 */
export const ADAPTER_GROUPS = Object.freeze(['attention', 'delta', 'feedforward', 'moe'] as const)

/**
 * Lists the projection slots a LoRA adapter pair can modify within its group.
 *
 * @example
 * ```ts
 * ADAPTER_SLOTS.includes('qkv') // true
 * ```
 */
export const ADAPTER_SLOTS = Object.freeze([
	'query',
	'key',
	'value',
	'output',
	'qkv',
	'gate',
	'beta',
	'alpha',
	'up',
	'down',
	'router',
] as const)

/**
 * Lists the GGUF projection target stems a LoRA adapter can modify across Llama, Qwen3.5, and
 * Granite MoE blocks.
 *
 * @example
 * ```ts
 * ADAPTER_TARGETS.includes('attn_qkv') // true
 * ```
 */
export const ADAPTER_TARGETS = Object.freeze([
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_output',
	'attn_qkv',
	'attn_gate',
	'ssm_beta',
	'ssm_alpha',
	'ssm_out',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
	'ffn_gate_inp',
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
] as const)

/**
 * Maps each GGUF LoRA target stem to its decoder block group and projection slot.
 *
 * @example
 * ```ts
 * ADAPTER_TARGET_SPECS.ssm_out // { group: 'delta', slot: 'output' }
 * ```
 */
export const ADAPTER_TARGET_SPECS = Object.freeze({
	attn_q: Object.freeze({ group: 'attention', slot: 'query' } as const),
	attn_k: Object.freeze({ group: 'attention', slot: 'key' } as const),
	attn_v: Object.freeze({ group: 'attention', slot: 'value' } as const),
	attn_output: Object.freeze({ group: 'attention', slot: 'output' } as const),
	attn_qkv: Object.freeze({ group: 'delta', slot: 'qkv' } as const),
	attn_gate: Object.freeze({ group: 'delta', slot: 'gate' } as const),
	ssm_beta: Object.freeze({ group: 'delta', slot: 'beta' } as const),
	ssm_alpha: Object.freeze({ group: 'delta', slot: 'alpha' } as const),
	ssm_out: Object.freeze({ group: 'delta', slot: 'output' } as const),
	ffn_gate: Object.freeze({ group: 'feedforward', slot: 'gate' } as const),
	ffn_up: Object.freeze({ group: 'feedforward', slot: 'up' } as const),
	ffn_down: Object.freeze({ group: 'feedforward', slot: 'down' } as const),
	ffn_gate_inp: Object.freeze({ group: 'moe', slot: 'router' } as const),
	ffn_gate_exps: Object.freeze({ group: 'moe', slot: 'gate' } as const),
	ffn_up_exps: Object.freeze({ group: 'moe', slot: 'up' } as const),
	ffn_down_exps: Object.freeze({ group: 'moe', slot: 'down' } as const),
} as const satisfies Readonly<
	Record<AdapterTarget, { readonly group: AdapterGroup; readonly slot: AdapterSlot }>
>)

/**
 * Maps each GGUF LoRA adapter metadata entry to its key text.
 *
 * @remarks
 * Mirrors llama.cpp's GGUF adapter metadata (`general.type`, `adapter.type`, `adapter.lora.alpha`)
 * and `@orkestrel/infer`'s optional base binding digest (`orkestrel.base`).
 *
 * @example
 * ```ts
 * ADAPTER_KEYS.alpha // 'adapter.lora.alpha'
 * ```
 */
export const ADAPTER_KEYS = Object.freeze({
	role: 'general.type',
	format: 'adapter.type',
	alpha: 'adapter.lora.alpha',
	base: 'orkestrel.base',
} as const)

/**
 * Lists the tensor formats a GGUF LoRA adapter file admits, each widened to `F32` on load.
 *
 * @example
 * ```ts
 * ADAPTER_FORMATS.includes('BF16') // true
 * ```
 */
export const ADAPTER_FORMATS = Object.freeze(['F32', 'F16', 'BF16'] as const)

/**
 * Matches one GGUF LoRA adapter tensor name: `blk.<layer>.<target>.weight.lora_a` or `.lora_b`.
 *
 * @example
 * ```ts
 * ADAPTER_TENSOR_PATTERN.test('blk.0.attn_q.weight.lora_a') // true
 * ```
 */
export const ADAPTER_TENSOR_PATTERN = /^blk\.(\d+)\.([a-z0-9_]+)\.weight\.(lora_a|lora_b)$/

/**
 * Holds the default CPU memory cap in bytes across all parked bindings, slots, and prefix
 * snapshots kept by a `Backbone` (`256 MiB`).
 *
 * @example
 * ```ts
 * BINDING_BUDGET // 268435456
 * ```
 */
export const BINDING_BUDGET = 2 ** 28

/**
 * Holds the default GPU memory cap in bytes across pooled adapter buffers kept resident by a
 * `GraphicsForward` (`160 MiB`).
 *
 * @example
 * ```ts
 * ADAPTER_BUDGET // 167772160
 * ```
 */
export const ADAPTER_BUDGET = 160 * 2 ** 20

/**
 * Holds the highest pair rank accepted for a registered adapter in `AdapterManager`, a direct
 * `InferProvider.adapt` call, and the combined rank of the active adapters in one composition,
 * each adapter counting the highest rank among its pairs; `Backbone.adapt` and `GraphicsForward`
 * remain uncapped mechanism.
 *
 * @example
 * ```ts
 * ADAPTER_RANK_LIMIT // 16
 * ```
 */
export const ADAPTER_RANK_LIMIT = 16

/**
 * Holds the most compositions an `InferProvider` keeps for reuse; one more evicts the least
 * recently used.
 *
 * @example
 * ```ts
 * ADAPTER_SUM_LIMIT // 8
 * ```
 */
export const ADAPTER_SUM_LIMIT = 8

/**
 * Holds the most bytes a graphics upload queues before it waits for the device (`4 MiB`), which
 * bounds the staging memory the upload keeps.
 *
 * @example
 * ```ts
 * UPLOAD_CHUNK // 4194304
 * ```
 */
export const UPLOAD_CHUNK = 4 * 2 ** 20

/**
 * Holds the vocabulary strip width used by strip-mined cross-entropy scoring and readout passes.
 *
 * @example
 * ```ts
 * VOCABULARY_STRIP // 16384
 * ```
 */
export const VOCABULARY_STRIP = 16_384

/**
 * Holds the minimum activation row count at which `ThreadExecutor` dispatches activation
 * quantization across worker threads instead of quantizing on the calling thread.
 *
 * @example
 * ```ts
 * QUANTIZE_PARALLEL_THRESHOLD // 8
 * ```
 */
export const QUANTIZE_PARALLEL_THRESHOLD = 8

/**
 * Lists the attention KV cache element formats admitted by paged batch scheduling.
 *
 * @example
 * ```ts
 * CACHE_FORMATS.includes('Q8_0') // true
 * ```
 */
export const CACHE_FORMATS = Object.freeze(['F32', 'F16', 'Q8_0'] as const)

/**
 * Lists the tensor formats admitted in a full-rank section patch GGUF file, each widened to `F32`
 * on load.
 *
 * @example
 * ```ts
 * SECTION_FORMATS.includes('Q8_0') // true
 * ```
 */
export const SECTION_FORMATS = Object.freeze(['F32', 'BF16', 'Q8_0'] as const)

/**
 * Lists the GGUF tensor target stems a full-rank `Section` patch can override across decoder
 * blocks and top-level readout weights.
 *
 * @example
 * ```ts
 * SECTION_TARGETS.includes('output') // true
 * ```
 */
export const SECTION_TARGETS = Object.freeze([
	'attn_norm',
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_q_norm',
	'attn_k_norm',
	'attn_output',
	'attn_qkv',
	'attn_gate',
	'ssm_beta',
	'ssm_alpha',
	'ssm_conv1d',
	'ssm_dt',
	'ssm_a',
	'ssm_norm',
	'ssm_out',
	'ffn_norm',
	'post_attention_norm',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
	'ffn_gate_inp',
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
	'token_embd',
	'output_norm',
	'output',
] as const)

/**
 * Lists the GGUF target stems whose tensors stack one `[rows, columns]` matrix per expert, stored
 * `[columns, rows, experts]` on disk and `[experts, rows, columns]` at run time.
 *
 * @example
 * ```ts
 * STACKED_TARGETS.includes('ffn_up_exps') // true
 * ```
 */
export const STACKED_TARGETS = Object.freeze([
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
] as const)

/**
 * Maps each full-rank section target stem to its GGUF tensor suffix.
 *
 * @example
 * ```ts
 * SECTION_TARGET_SUFFIXES.ssm_dt // 'ssm_dt.bias'
 * ```
 */
export const SECTION_TARGET_SUFFIXES = Object.freeze({
	attn_norm: 'attn_norm.weight',
	attn_q: 'attn_q.weight',
	attn_k: 'attn_k.weight',
	attn_v: 'attn_v.weight',
	attn_q_norm: 'attn_q_norm.weight',
	attn_k_norm: 'attn_k_norm.weight',
	attn_output: 'attn_output.weight',
	attn_qkv: 'attn_qkv.weight',
	attn_gate: 'attn_gate.weight',
	ssm_beta: 'ssm_beta.weight',
	ssm_alpha: 'ssm_alpha.weight',
	ssm_conv1d: 'ssm_conv1d.weight',
	ssm_dt: 'ssm_dt.bias',
	ssm_a: 'ssm_a',
	ssm_norm: 'ssm_norm.weight',
	ssm_out: 'ssm_out.weight',
	ffn_norm: 'ffn_norm.weight',
	post_attention_norm: 'post_attention_norm.weight',
	ffn_gate: 'ffn_gate.weight',
	ffn_up: 'ffn_up.weight',
	ffn_down: 'ffn_down.weight',
	ffn_gate_inp: 'ffn_gate_inp.weight',
	ffn_gate_exps: 'ffn_gate_exps.weight',
	ffn_up_exps: 'ffn_up_exps.weight',
	ffn_down_exps: 'ffn_down_exps.weight',
	token_embd: 'token_embd.weight',
	output_norm: 'output_norm.weight',
	output: 'output.weight',
} as const)

/**
 * Maps each GGUF section patch metadata entry to its key text.
 *
 * @example
 * ```ts
 * SECTION_KEYS.role // 'general.type'
 * ```
 */
export const SECTION_KEYS = Object.freeze({
	role: 'general.type',
	version: 'orkestrel.patch.version',
	base: 'orkestrel.base',
} as const)

/**
 * Matches one GGUF section patch tensor name: a block tensor (`blk.<layer>.<suffix>`) or a
 * top-level tensor (`token_embd.weight`, `output_norm.weight`, or `output.weight`).
 *
 * @example
 * ```ts
 * SECTION_TENSOR_PATTERN.test('blk.0.ffn_down.weight') // true
 * ```
 */
export const SECTION_TENSOR_PATTERN =
	/^(?:blk\.(\d+)\.([a-z0-9_]+(?:\.(?:weight|bias))?)|(token_embd|output_norm|output)\.weight)$/

/**
 * Holds the default activation checkpointing segment width in tokens for segmented backward passes.
 *
 * @example
 * ```ts
 * BACKWARD_SEGMENT // 64
 * ```
 */
export const BACKWARD_SEGMENT = 64

/**
 * Holds the canonical token chunk width `C = 64` for Difference-Form Compact WY gated delta rule
 * forward and backward passes.
 *
 * @example
 * ```ts
 * DELTA_WY_CHUNK // 64
 * ```
 */
export const DELTA_WY_CHUNK = 64

/**
 * Lists the full-rank section target stems that hold 1D RMS normalization gains kept active as
 * persistent anchors during LISA block rotation.
 *
 * @example
 * ```ts
 * SECTION_NORM_TARGETS.includes('output_norm') // true
 * ```
 */
export const SECTION_NORM_TARGETS = Object.freeze([
	'attn_norm',
	'attn_q_norm',
	'attn_k_norm',
	'ssm_norm',
	'ffn_norm',
	'post_attention_norm',
	'output_norm',
] as const)

/**
 * Holds the distance from a whole `Q8_0` quantum within which a dithered `encodeCompactTensor`
 * rounds a scaled lane to nearest instead of stochastically, so a tensor decoded from `Q8_0`
 * re-encodes to the same bytes.
 *
 * @example
 * ```ts
 * DITHER_SNAP // 0.000244140625
 * ```
 */
export const DITHER_SNAP = 2 ** -12

/**
 * Holds the default maximum concurrent request slots admitted by `BatchScheduler`.
 *
 * @example
 * ```ts
 * BATCH_SLOTS // 8
 * ```
 */
export const BATCH_SLOTS = 8

/**
 * Holds the default number of token rows stored per physical paged attention KV block.
 *
 * @example
 * ```ts
 * BATCH_BLOCK // 16
 * ```
 */
export const BATCH_BLOCK = 16

/**
 * Holds the default maximum packed activation rows per coalesced CPU `BatchScheduler.step`
 * iteration (`M = B_dec + rows_prefill`).
 *
 * @example
 * ```ts
 * BATCH_CHUNK // 32
 * ```
 */
export const BATCH_CHUNK = 32

/**
 * Holds the default maximum number of hybrid `DeltaState` prefix boundary snapshots retained in the
 * LRU prefix cache.
 *
 * @example
 * ```ts
 * BATCH_PREFIXES // 4
 * ```
 */
export const BATCH_PREFIXES = 4

/**
 * Holds the maximum finite magnitude representable in an `'F16'` resting `DeltaSnapshot` before
 * `encodeDeltaSnapshot` preserves exact `'F32'` arrays instead.
 *
 * @example
 * ```ts
 * DELTA_SNAPSHOT_MAX // 65504
 * ```
 */
export const DELTA_SNAPSHOT_MAX = 65_504

/**
 * Holds the 32-bit word that opens every peer frame header, the ASCII bytes `OKP1` read
 * little-endian.
 *
 * @example
 * ```ts
 * PEER_MAGIC.toString(16) // '31504b4f'
 * ```
 */
export const PEER_MAGIC = 0x3150_4b4f

/**
 * Holds the version byte a peer frame header carries at byte 4.
 *
 * @example
 * ```ts
 * PEER_VERSION // 1
 * ```
 */
export const PEER_VERSION = 1

/**
 * Holds the default count of prefixes a peer handler keeps.
 *
 * @example
 * ```ts
 * PEER_SLOTS // 8
 * ```
 */
export const PEER_SLOTS = 8

/**
 * Holds the most token ids one drafted proposal's sparse distribution carries.
 *
 * @remarks
 * A drafter cuts its proposal support to this many ids before it normalizes and draws, and sends
 * exactly that vector.
 *
 * @example
 * ```ts
 * DRAFT_SPARSE_LIMIT // 64
 * ```
 */
export const DRAFT_SPARSE_LIMIT = 64

/**
 * Lists every place a generation decodes: the local host alone, the remote host alone, a local
 * drafter for a remote verifier, or a local verifier behind a remote drafter.
 *
 * @example
 * ```ts
 * HOST_MODES // ['local', 'remote', 'draft', 'verify']
 * ```
 */
export const HOST_MODES = Object.freeze(['local', 'remote', 'draft', 'verify'] as const)

/**
 * Lists both sides of a coordinated generation.
 *
 * @example
 * ```ts
 * HOST_SIDES // ['local', 'remote']
 * ```
 */
export const HOST_SIDES = Object.freeze(['local', 'remote'] as const)

/**
 * Lists the WebAssembly SIMD support a host offers: relaxed SIMD, fixed-width 128-bit SIMD alone,
 * or no SIMD.
 *
 * @example
 * ```ts
 * HOST_SIMDS // ['relaxed', 'fixed', 'none']
 * ```
 */
export const HOST_SIMDS = Object.freeze(['relaxed', 'fixed', 'none'] as const)

/**
 * Lists every reason the host chooser refuses a remote mode: a different base, too little memory, a
 * round trip that outweighs the gain, or a verify slope that leaves speculation no gain.
 *
 * @example
 * ```ts
 * HOST_REFUSALS // ['binding', 'memory', 'latency', 'slope']
 * ```
 */
export const HOST_REFUSALS = Object.freeze(['binding', 'memory', 'latency', 'slope'] as const)

/**
 * Lists how a verifier answers a drafted round: a verdict over the round's prefix, or a report that
 * it no longer holds that prefix.
 *
 * @example
 * ```ts
 * VERDICT_STATUSES // ['settled', 'missing']
 * ```
 */
export const VERDICT_STATUSES = Object.freeze(['settled', 'missing'] as const)

/**
 * Lists the storage formats of a resting `DeltaSnapshot`: full single precision, IEEE-754 binary16,
 * or 32-value blocks of a binary16 scale and signed 8-bit values.
 *
 * @example
 * ```ts
 * DELTA_FORMATS // ['F32', 'F16', 'Q8_0']
 * ```
 */
export const DELTA_FORMATS = Object.freeze(['F32', 'F16', 'Q8_0'] as const)

/**
 * Maps each vision pass program to the uniform struct its `@orkestrel/wgsl` programs read, every
 * member a 32-bit unsigned integer that `planVisionPasses` writes in member order.
 *
 * @remarks
 * The `multiply` struct serves the `decode`, `tile32`, and `tile` programs. A float, such as the
 * `layernorm` epsilon, travels as its single-precision bits, as `readFloatBits` gives them, and the
 * program reads it back through `bitcast<f32>`.
 *
 * @example
 * ```ts
 * VISION_SHAPES.gelu.offsets // { offset: 0, length: 4 }
 * ```
 */
export const VISION_SHAPES: Readonly<Record<VisionPassProgram, WGSLStruct>> = Object.freeze({
	multiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	multiplyBitset: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		v0: 'u32',
		count: 'u32',
		groupsOffset: 'u32',
	}),
	add: createWGSLStruct('Shape', {
		base: 'u32',
		source: 'u32',
		length: 'u32',
	}),
	rotate: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		heads: 'u32',
		pitch: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
	}),
	layernorm: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		gain: 'u32',
		bias: 'u32',
		count: 'u32',
		width: 'u32',
		epsilon: 'u32',
	}),
	bias: createWGSLStruct('Shape', {
		destination: 'u32',
		bias: 'u32',
		width: 'u32',
		count: 'u32',
	}),
	gelu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	attend: createWGSLStruct('Shape', {
		projected: 'u32',
		attended: 'u32',
		patches: 'u32',
		heads: 'u32',
		head: 'u32',
		dimension: 'u32',
	}),
})

/**
 * Holds the WGSL fragments the vision programs link beside `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`,
 * `WGSL_BFLOAT`, and `WGSL_FLOAT` of `@orkestrel/wgsl`: the `F32` and `BF16` weight readers, the
 * multiply's row reduction, its two tile bodies, and the attention pass's workgroup storage.
 *
 * @remarks
 * `weight` declares `readWeight(row, column)` over the `weights` slot as 32-bit floats at the byte
 * offset `shape.weights`, rows `shape.columns` wide; `weightBF16` declares `readWeight(row,
 * column)` over packed 16-bit bfloat words using `WGSL_BFLOAT`'s `widenBFloat`. `row` declares
 * `writeRow`, which sums 32 lanes of one weight row: 8 lanes sum 4 each, then one lane sums those
 * 8; its `subgroups` variant sums each subgroup of at most 32 invocations through `subgroupAdd`,
 * then one lane sums the 32 entries. `tile32` and `tile` declare the multiply's 32x32 and 64x64
 * tile bodies, which stage decoded weight rows and activation rows in workgroup storage; each `f16`
 * variant stages the weights as halves and keeps every sum in single precision. The `tile32` and
 * `tile` programs list `weight` or `weightBF16` beside them. `attention` declares the attention
 * pass's query and score storage.
 *
 * @example
 * ```ts
 * VISION_FRAGMENTS.row.variants[0]?.extensions // ['subgroups']
 * ```
 */
export const VISION_FRAGMENTS: Readonly<
	Record<'weight' | 'weightBF16' | 'row' | 'tile32' | 'tile' | 'attention', WGSLFragment>
> = Object.freeze({
	weight: createWGSLFragment({
		name: 'weight',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return bitcast<f32>(weights[(shape.weights >> 2u) + row * shape.columns + column]);
}
`,
	}),
	weightBF16: createWGSLFragment({
		name: 'weightBF16',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let address = shape.weights + 2u * (row * shape.columns + column);
	let half = (weights[address >> 2u] >> ((address & 2u) * 8u)) & 0xffffu;
	return widenBFloat(half);
}
`,
		uses: [WGSL_BFLOAT],
	}),
	row: createWGSLFragment({
		name: 'row',
		source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;
var<workgroup> eighths: array<f32, 64>;

fn writeRow(invocation: Invocation, dispatch: Dispatch, live: bool, sum: f32, address: u32) {
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	lanes[local] = sum;
	workgroupBarrier();
	if (lane < 8u) {
		let at = slot * 32u + lane * 4u;
		eighths[slot * 8u + lane] = lanes[at] + lanes[at + 1u] + lanes[at + 2u] + lanes[at + 3u];
	}
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		for (var part = 0u; part < 8u; part += 1u) {
			total = total + eighths[slot * 8u + part];
		}
		state[address] = total;
	}
}
`,
		variants: [
			{
				extensions: ['subgroups'],
				source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;

fn writeRow(invocation: Invocation, dispatch: Dispatch, live: bool, sum: f32, address: u32) {
	if (dispatch.subgroup_size == 32u) {
		let total = subgroupAdd(sum) + 0.0;
		if (live && (invocation.local_invocation_index % 32u) == 0u) {
			state[address] = total;
		}
		return;
	}
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	let sgSum = subgroupAdd(sum);
	let first = select(0.0, sgSum, invocation.subgroup_invocation_id == 0u);
	lanes[local] = select(sum, first, dispatch.subgroup_size < 32u);
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		let base = slot * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			total = total + lanes[base + i];
		}
		state[address] = total;
	}
}
`,
			},
		],
	}),
	tile32: createWGSLFragment({
		name: 'tile32',
		source: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let column = chunk * 32u + k;
			let at = k * 32u + loaderRow;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights32[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs32[at] = value;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeights32[base + rOff];
			let w1 = tileWeights32[base + rOff + 1u];
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderVec = local % 8u;
	let kBase = loaderVec * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		let colBase = chunk * 32u + kBase;
		var wVec = vec4<f32>(0.0);
		var aVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (colBase < shape.columns) { wVec.x = readWeight(row, colBase); }
			if (colBase + 1u < shape.columns) { wVec.y = readWeight(row, colBase + 1u); }
			if (colBase + 2u < shape.columns) { wVec.z = readWeight(row, colBase + 2u); }
			if (colBase + 3u < shape.columns) { wVec.w = readWeight(row, colBase + 3u); }
		}
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + colBase;
			if (colBase < shape.columns) { aVec.x = state[src]; }
			if (colBase + 1u < shape.columns) { aVec.y = state[src + 1u]; }
			if (colBase + 2u < shape.columns) { aVec.z = state[src + 2u]; }
			if (colBase + 3u < shape.columns) { aVec.w = state[src + 3u]; }
		}
		let wh = vec4<f16>(clampHalfQuad(wVec));
		tileWeights32[kBase * 32u + loaderRow] = wh.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wh.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wh.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wh.w;
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeights32[base + rOff]);
			let w1 = f32(tileWeights32[base + rOff + 1u]);
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	tile: createWGSLFragment({
		name: 'tile',
		source: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		for (var part = 0u; part < 8u; part += 1u) {
			let column = chunk * 32u + 8u * quarter + part;
			let at = (8u * quarter + part) * 64u + loader;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs[at] = value;
		}
		workgroupBarrier();
		var partial = array<vec4<f32>, 4>();
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(tileInputs[deep], tileInputs[deep + 1u], tileInputs[deep + 2u], tileInputs[deep + 3u]);
			partial[0] = partial[0] + tileWeights[wide] * inputs;
			partial[1] = partial[1] + tileWeights[wide + 1u] * inputs;
			partial[2] = partial[2] + tileWeights[wide + 2u] * inputs;
			partial[3] = partial[3] + tileWeights[wide + 3u] * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		let col0 = chunk * 32u + kBase;
		let col1 = col0 + 4u;
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (col0 < shape.columns) { w0.x = readWeight(row, col0); }
			if (col0 + 1u < shape.columns) { w0.y = readWeight(row, col0 + 1u); }
			if (col0 + 2u < shape.columns) { w0.z = readWeight(row, col0 + 2u); }
			if (col0 + 3u < shape.columns) { w0.w = readWeight(row, col0 + 3u); }
			if (col1 < shape.columns) { w1.x = readWeight(row, col1); }
			if (col1 + 1u < shape.columns) { w1.y = readWeight(row, col1 + 1u); }
			if (col1 + 2u < shape.columns) { w1.z = readWeight(row, col1 + 2u); }
			if (col1 + 3u < shape.columns) { w1.w = readWeight(row, col1 + 3u); }
		}
		let wh0 = vec4<f16>(clampHalfQuad(w0));
		let wh1 = vec4<f16>(clampHalfQuad(w1));
		tileWeights[kBase * 64u + loader] = wh0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = wh0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = wh0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = wh0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = wh1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = wh1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = wh1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = wh1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src0 = shape.source + activation * shape.columns + col0;
			let src1 = src0 + 4u;
			if (col0 < shape.columns) { a0.x = state[src0]; }
			if (col0 + 1u < shape.columns) { a0.y = state[src0 + 1u]; }
			if (col0 + 2u < shape.columns) { a0.z = state[src0 + 2u]; }
			if (col0 + 3u < shape.columns) { a0.w = state[src0 + 3u]; }
			if (col1 < shape.columns) { a1.x = state[src1]; }
			if (col1 + 1u < shape.columns) { a1.y = state[src1 + 1u]; }
			if (col1 + 2u < shape.columns) { a1.z = state[src1 + 2u]; }
			if (col1 + 3u < shape.columns) { a1.w = state[src1 + 3u]; }
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial = array<vec4<f32>, 4>();
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(
				tileInputs[deep],
				tileInputs[deep + 1u],
				tileInputs[deep + 2u],
				tileInputs[deep + 3u],
			);
			partial[0] = partial[0] + f32(tileWeights[wide]) * inputs;
			partial[1] = partial[1] + f32(tileWeights[wide + 1u]) * inputs;
			partial[2] = partial[2] + f32(tileWeights[wide + 2u]) * inputs;
			partial[3] = partial[3] + f32(tileWeights[wide + 3u]) * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	attention: createWGSLFragment({
		name: 'attention',
		source: /* wgsl */ `
var<workgroup> qShared: array<f32, 1024>;
var<workgroup> kvShared: array<f32, 1040>;
var<workgroup> sShared: array<f32, 256>;

fn storeVisionQ(index: u32, value: f32) {
	qShared[index] = value;
}

fn loadVisionQ(index: u32) -> f32 {
	return qShared[index];
}

fn storeVisionK(index: u32, value: f32) {
	kvShared[index] = value;
}

fn loadVisionK(index: u32) -> f32 {
	return kvShared[index];
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> qShared: array<f16, 1024>;
var<workgroup> kvShared: array<f16, 1040>;
var<workgroup> sShared: array<f32, 256>;

fn storeVisionQ(index: u32, value: f32) {
	qShared[index] = f16(clampHalf(value));
}

fn loadVisionQ(index: u32) -> f32 {
	return f32(qShared[index]);
}

fn storeVisionK(index: u32, value: f32) {
	kvShared[index] = f16(clampHalf(value));
}

fn loadVisionK(index: u32) -> f32 {
	return f32(kvShared[index]);
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
})

/**
 * Maps each vision program to its `@orkestrel/wgsl` declaration, which a `GraphicsEncoder`
 * prepares once on its session: fused mean and variance `layernorm`, per-channel `bias`, `tanh`
 * `gelu`, unmasked bidirectional online-softmax `attend`, the residual `add`, the rotary `rotate`,
 * and the `F32` and `BF16` multiply `decode`, `tile32`, and `tile` entries.
 *
 * @remarks
 * Every program binds the state as its first slot and reads its uniform as `shape`, of the
 * `VISION_SHAPES` struct its pass program names. `layernorm` and `bias` read their gains and biases
 * from the weights' buffer as 32-bit words, `rotate` reads the angle table, and the multiply reads
 * the weights as 32-bit floats (`decode`, `tile32`, `tile`) or native 16-bit bfloats (`decodeBF16`,
 * `tile32BF16`, `tileBF16`). `resolveVisionProgram` picks the program a planned pass runs. Each
 * body keeps the arithmetic of the hand-written source it replaces, in the same order, reading its
 * workgroup index through `WGSL_PLACE`, its workgroup sums through `WGSL_SUM`, and its attention
 * tile maxima through `WGSL_PEAK`.
 *
 * @example
 * ```ts
 * VISION_PROGRAMS.tile32.entry.size // [256, 1, 1]
 * ```
 */
export const VISION_PROGRAMS: Readonly<Record<VisionProgram, WGSLProgram>> = Object.freeze({
	layernorm: createWGSLProgram({
		name: 'layernorm',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count;
	let src = shape.source + row * shape.width;
	let dst = shape.destination + row * shape.width;
	var total = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			total = total + state[src + lane];
		}
	}
	let mean = sumPartials(invocation, total) / f32(shape.width);
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let centered = state[src + lane] - mean;
			squares = squares + centered * centered;
		}
	}
	let scale = computeNormalizationScale(sumPartials(invocation, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[dst + lane] =
				(state[src + lane] - mean) * scale * bitcast<f32>(gain[shape.gain + lane]) +
				bitcast<f32>(bias[shape.bias + lane]);
		}
	}
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			gain: { access: 'read', element: 'u32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.layernorm },
		uses: [WGSL_PLACE, WGSL_SUM, WGSL_NORMALIZATION],
	}),
	bias: createWGSLProgram({
		name: 'bias',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.count * shape.width) {
		return;
	}
	state[shape.destination + index] =
		state[shape.destination + index] + bitcast<f32>(bias[shape.bias + (index % shape.width)]);
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.bias },
		uses: [WGSL_PLACE],
	}),
	gelu: createWGSLProgram({
		name: 'gelu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	if (x <= -10.0) {
		state[shape.offset + index] = 0.0;
		return;
	}
	if (x >= 10.0) {
		return;
	}
	let inner = 0.7978845608028654 * x * (1.0 + 0.044715 * x * x);
	state[shape.offset + index] = 0.5 * x * (1.0 + tanh(inner));
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.gelu },
		uses: [WGSL_PLACE],
	}),
	attend: createWGSLProgram({
		name: 'attend',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let qTiles = (shape.patches + 3u) / 4u;
	let wg = readPlace(dispatch);
	let live = wg < qTiles * shape.heads;
	let qTileBase = (wg / shape.heads) * 4u;
	let headIdx = wg % shape.heads;
	let qCount = select(0u, min(4u, shape.patches - qTileBase), live);
	let iterCount = (shape.head + 63u) / 64u;
	for (var rLoad = 0u; rLoad < qCount; rLoad += 1u) {
		let qBase = shape.projected + (qTileBase + rLoad) * 3u * shape.dimension + headIdx * shape.head;
		for (var d = local; d < shape.head; d += 64u) {
			storeVisionQ(rLoad * shape.head + d, state[qBase + d]);
		}
	}
	workgroupBarrier();
	let invSqrtHead = inverseSqrt(f32(shape.head));
	let kHeadOffset = shape.dimension + headIdx * shape.head;
	let vHeadOffset = 2u * shape.dimension + headIdx * shape.head;
	let r = local >> 4u;
	let p = local & 15u;
	var acc0 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
	var acc1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
	var acc2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
	var acc3 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
	var runningMax0 = -3.4028234663852886e38;
	var runningMax1 = -3.4028234663852886e38;
	var runningMax2 = -3.4028234663852886e38;
	var runningMax3 = -3.4028234663852886e38;
	var runningSum0 = 0.0;
	var runningSum1 = 0.0;
	var runningSum2 = 0.0;
	var runningSum3 = 0.0;
	for (var tile = 0u; tile < shape.patches; tile += 64u) {
		let subBound = min(4u, (shape.patches - tile + 15u) >> 4u);
		for (var sub = 0u; sub < subBound; sub += 1u) {
			let subStart = tile + sub * 16u;
			var accScore = 0.0;
			for (var dBase = 0u; dBase < shape.head; dBase += 64u) {
				let dLen = min(64u, shape.head - dBase);
				for (var pIdx = 0u; pIdx < 16u; pIdx += 1u) {
					let pos = subStart + pIdx;
					if (live && pos < shape.patches && local < dLen) {
						storeVisionK(
							pIdx * 65u + local,
							state[shape.projected + pos * 3u * shape.dimension + kHeadOffset + dBase + local],
						);
					}
				}
				workgroupBarrier();
				if (live && r < qCount && subStart + p < shape.patches) {
					let qOff = r * shape.head + dBase;
					let kOff = p * 65u;
					var d = 0u;
					for (; d + 4u <= dLen; d += 4u) {
						let qv = vec4<f32>(
							loadVisionQ(qOff + d),
							loadVisionQ(qOff + d + 1u),
							loadVisionQ(qOff + d + 2u),
							loadVisionQ(qOff + d + 3u),
						);
						let kv = vec4<f32>(
							loadVisionK(kOff + d),
							loadVisionK(kOff + d + 1u),
							loadVisionK(kOff + d + 2u),
							loadVisionK(kOff + d + 3u),
						);
						accScore = accScore + dot(qv, kv);
					}
					for (; d < dLen; d += 1u) {
						accScore = accScore + loadVisionQ(qOff + d) * loadVisionK(kOff + d);
					}
				}
				workgroupBarrier();
			}
			if (r < qCount) {
				sShared[r * 64u + sub * 16u + p] = accScore * invSqrtHead;
			}
		}
		workgroupBarrier();
		let inPatch = live && tile + local < shape.patches;
		if (qCount > 0u) {
			let sc0 = select(-3.4028234663852886e38, sShared[local], inPatch);
			let tm0 = peakPartials(invocation, sc0);
			let nm0 = max(runningMax0, tm0);
			let rs0 = select(0.0, exp(runningMax0 - nm0), tile > 0u);
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				acc0[iter] = acc0[iter] * rs0;
			}
			let w0 = select(0.0, exp(sc0 - nm0), inPatch);
			sShared[local] = w0;
			runningMax0 = nm0;
			runningSum0 = runningSum0 * rs0 + sumPartials(invocation, w0);
		}
		if (qCount > 1u) {
			let sc1 = select(-3.4028234663852886e38, sShared[64u + local], inPatch);
			let tm1 = peakPartials(invocation, sc1);
			let nm1 = max(runningMax1, tm1);
			let rs1 = select(0.0, exp(runningMax1 - nm1), tile > 0u);
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				acc1[iter] = acc1[iter] * rs1;
			}
			let w1 = select(0.0, exp(sc1 - nm1), inPatch);
			sShared[64u + local] = w1;
			runningMax1 = nm1;
			runningSum1 = runningSum1 * rs1 + sumPartials(invocation, w1);
		}
		if (qCount > 2u) {
			let sc2 = select(-3.4028234663852886e38, sShared[128u + local], inPatch);
			let tm2 = peakPartials(invocation, sc2);
			let nm2 = max(runningMax2, tm2);
			let rs2 = select(0.0, exp(runningMax2 - nm2), tile > 0u);
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				acc2[iter] = acc2[iter] * rs2;
			}
			let w2 = select(0.0, exp(sc2 - nm2), inPatch);
			sShared[128u + local] = w2;
			runningMax2 = nm2;
			runningSum2 = runningSum2 * rs2 + sumPartials(invocation, w2);
		}
		if (qCount > 3u) {
			let sc3 = select(-3.4028234663852886e38, sShared[192u + local], inPatch);
			let tm3 = peakPartials(invocation, sc3);
			let nm3 = max(runningMax3, tm3);
			let rs3 = select(0.0, exp(runningMax3 - nm3), tile > 0u);
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				acc3[iter] = acc3[iter] * rs3;
			}
			let w3 = select(0.0, exp(sc3 - nm3), inPatch);
			sShared[192u + local] = w3;
			runningMax3 = nm3;
			runningSum3 = runningSum3 * rs3 + sumPartials(invocation, w3);
		}
		workgroupBarrier();
		let tileEnd = min(shape.patches - tile, 64u);
		for (var iter = 0u; iter < iterCount; iter += 1u) {
			let d = local + iter * 64u;
			if (live && d < shape.head) {
				var a0 = acc0[iter];
				var a1 = acc1[iter];
				var a2 = acc2[iter];
				var a3 = acc3[iter];
				let baseD = shape.projected + vHeadOffset + d;
				for (var j = 0u; j < tileEnd; j += 1u) {
					let v = state[baseD + (tile + j) * 3u * shape.dimension];
					a0 = a0 + sShared[j] * v;
					if (qCount > 1u) { a1 = a1 + sShared[64u + j] * v; }
					if (qCount > 2u) { a2 = a2 + sShared[128u + j] * v; }
					if (qCount > 3u) { a3 = a3 + sShared[192u + j] * v; }
				}
				acc0[iter] = a0;
				if (qCount > 1u) { acc1[iter] = a1; }
				if (qCount > 2u) { acc2[iter] = a2; }
				if (qCount > 3u) { acc3[iter] = a3; }
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let outHeadOffset = headIdx * shape.head;
		if (qCount > 0u) {
			let out0 = shape.attended + qTileBase * shape.dimension + outHeadOffset;
			let inv0 = 1.0 / runningSum0;
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				let d = local + iter * 64u;
				if (d < shape.head) { state[out0 + d] = acc0[iter] * inv0; }
			}
		}
		if (qCount > 1u) {
			let out1 = shape.attended + (qTileBase + 1u) * shape.dimension + outHeadOffset;
			let inv1 = 1.0 / runningSum1;
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				let d = local + iter * 64u;
				if (d < shape.head) { state[out1 + d] = acc1[iter] * inv1; }
			}
		}
		if (qCount > 2u) {
			let out2 = shape.attended + (qTileBase + 2u) * shape.dimension + outHeadOffset;
			let inv2 = 1.0 / runningSum2;
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				let d = local + iter * 64u;
				if (d < shape.head) { state[out2 + d] = acc2[iter] * inv2; }
			}
		}
		if (qCount > 3u) {
			let out3 = shape.attended + (qTileBase + 3u) * shape.dimension + outHeadOffset;
			let inv3 = 1.0 / runningSum3;
			for (var iter = 0u; iter < iterCount; iter += 1u) {
				let d = local + iter * 64u;
				if (d < shape.head) { state[out3 + d] = acc3[iter] * inv3; }
			}
		}
	}
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.attend },
		uses: [WGSL_PLACE, WGSL_PEAK, WGSL_SUM, VISION_FRAGMENTS.attention],
	}),
	add: createWGSLProgram({
		name: 'add',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] + state[shape.source + index];
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.add },
		uses: [WGSL_PLACE],
	}),
	rotate: createWGSLProgram({
		name: 'rotate',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine - second * sine;
	state[partner] = second * cosine + first * sine;
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'f32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.rotate },
		uses: [WGSL_PLACE],
	}),
	decode: createWGSLProgram({
		name: 'decode',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var column = lane; column < shape.columns; column += 32u) {
				sum = sum + readWeight(row, column) * state[start + column];
			}
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + activation * shape.stride + row);
	}
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [WGSL_PLACE, VISION_FRAGMENTS.weight, VISION_FRAGMENTS.row],
	}),
	tile32: createWGSLProgram({
		name: 'tile32',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: '\ttile32(invocation, dispatch);',
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weight, VISION_FRAGMENTS.tile32],
	}),
	tile: createWGSLProgram({
		name: 'tile',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: '\ttile(invocation, dispatch);',
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weight, VISION_FRAGMENTS.tile],
	}),
	decodeBF16: createWGSLProgram({
		name: 'decodeBF16',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var column = lane; column < shape.columns; column += 32u) {
				sum = sum + readWeight(row, column) * state[start + column];
			}
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + activation * shape.stride + row);
	}
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [WGSL_PLACE, VISION_FRAGMENTS.weightBF16, VISION_FRAGMENTS.row],
	}),
	tile32BF16: createWGSLProgram({
		name: 'tile32BF16',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: '\ttile32(invocation, dispatch);',
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weightBF16, VISION_FRAGMENTS.tile32],
	}),
	tileBF16: createWGSLProgram({
		name: 'tileBF16',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: '\ttile(invocation, dispatch);',
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weightBF16, VISION_FRAGMENTS.tile],
	}),
})

/**
 * Holds the most rows one pass of a graphics forward's `predict` runs, and the most row-blocks one
 * of its submissions holds, when its options name no `chunk`: 320.
 *
 * @remarks
 * A pass from row 0 runs up to 320 rows and submits one block at a time, later passes run fewer as
 * `FORWARD_TAPER` shortens them, and a one-row step submits up to 320 blocks at once. The value is
 * fitted on Qwen3.5-0.8B's `Q8_0` file and a GeForce GTX 1660 SUPER (2026-11-30): a pass long enough
 * that splitting a prompt into passes costs under 5% of it, and short enough that a pass on that card
 * stays under 1 s. `FORWARD_FLIGHT`, not this value, bounds the submissions the device holds.
 *
 * @example
 * ```ts
 * FORWARD_CHUNK // 320
 * ```
 */
export const FORWARD_CHUNK: number = 320

/**
 * Holds the row at which a pass of a graphics forward's `predict` runs half of its `chunk` rows,
 * when its options name no `taper`: 4096.
 *
 * @remarks
 * A pass from row `start` runs `max(1, round(chunk × taper / (taper + start)))` rows, as
 * `computeRowPasses` splits them, so each pass does about the same work as the rows before it grow.
 * The value is fitted on the same file and card as `FORWARD_CHUNK` (2026-11-30): the ratio of a
 * row's fixed cost to its cost per cached row.
 *
 * @example
 * ```ts
 * FORWARD_TAPER // 4096
 * ```
 */
export const FORWARD_TAPER: number = 4096

/**
 * Holds the most submissions of one graphics forward command the device holds unfinished: 2.
 *
 * @remarks
 * A forward records the next submission of a prompt after the device finishes the one this many
 * before it, and calls the command's `check` before it records, so an abort waits for at most this
 * many submissions. The value is fitted on Qwen3.5-0.8B's `Q8_0` file, a GeForce GTX 1660 SUPER, and
 * an Intel UHD Graphics 630 (2026-12-23): the smallest of 2, 4, and 8 whose mean prompt time stays
 * inside the range of the runs without a bound.
 *
 * @example
 * ```ts
 * FORWARD_FLIGHT // 2
 * ```
 */
export const FORWARD_FLIGHT: number = 2

/**
 * Holds the most image embeddings a port forward and its worker each keep by digest: 16.
 *
 * @remarks
 * Both sides keep a first-in, first-out cache of this many embeddings keyed by `digest`. An
 * embedding's values cross the port a single time; a later call that names the same digest sends
 * only its `digest` and `grid`.
 *
 * @example
 * ```ts
 * FORWARD_IMAGE_LIMIT // 16
 * ```
 */
export const FORWARD_IMAGE_LIMIT = 16

/**
 * Lists the rungs a forward worker runs its forward on: the WebGPU graphics half, or the CPU
 * kernel half.
 *
 * @remarks
 * `ForwardRuntime` names each member. A worker whose options name no rung derives it from the
 * host: `'graphics'` where the device chooser admits an adapter, and `'kernel'` otherwise.
 *
 * @example
 * ```ts
 * FORWARD_RUNTIMES.includes('kernel') // true
 * ```
 */
export const FORWARD_RUNTIMES = Object.freeze(['graphics', 'kernel'] as const)

/**
 * Lists the outcomes a forward worker's reply carries: a value, a fault, a block its forward
 * reached, or a pass it finished.
 *
 * @remarks
 * `ForwardOutcome` names each member. A `'value'` or `'fault'` reply settles its request; a
 * `'block'` or `'pass'` reply settles nothing, and the port forward runs the request's `check` on
 * it.
 *
 * @example
 * ```ts
 * FORWARD_OUTCOMES.includes('fault') // true
 * ```
 */
export const FORWARD_OUTCOMES = Object.freeze(['value', 'fault', 'block', 'pass'] as const)

/**
 * Holds buffer sizing and uniform slab limits used by `GraphicsBackward`.
 *
 * @example
 * ```ts
 * BACKWARD_LIMITS.scalarBytes // 12
 * ```
 */
export const BACKWARD_LIMITS = Object.freeze({
	uniformCapacity: 16_384,
	headLimit: 512,
	scalarWords: 260,
	scalarBytes: 12,
	bufferLimit: 2 * 1024 * 1024 * 1024,
	flushWorkBudget: 120_000_000_000,
	flushDispatchCap: 10_000,
	activationCacheCap: 512 * 1024 * 1024,
	readoutCacheCap: 128 * 1024 * 1024,
	outerSplitFloats: 2 * 1024 * 1024,
})

/**
 * Maps each graphics forward pass program to the uniform struct its `@orkestrel/wgsl` programs
 * read, every member a 32-bit unsigned integer that the pass planner writes in member order.
 *
 * @remarks
 * Every struct is named `Shape` but `expert`'s, which is named `Expert` and read through the
 * uniform variable `expert`. A float travels as its single-precision bits, as `readFloatBits`
 * gives them, and the program reads it back through `bitcast<f32>`. `lora`, `select`, and `adamw`
 * carry their `mode` word first; it selects their entry and is also a real member. `rotate`,
 * `route`, and `expert` carry one more `PassDispatch.parameters` word than their struct holds, at
 * index 9, 12, and 15, which selects their entry and which `buildPassValues` drops. One struct
 * serves every entry and every weight format of its program. `expertBucket` reads `routes`,
 * `items`, `experts`, `maxTiles`, and `tileM`, and carries `used` for the planner unread.
 *
 * @example
 * ```ts
 * PASS_SHAPES.add.offsets // { base: 0, source: 4, length: 8 }
 * ```
 */
export const PASS_SHAPES: Readonly<Record<PassProgram, WGSLStruct>> = Object.freeze({
	embed: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		first: 'u32',
		columns: 'u32',
		ids: 'u32',
		destination: 'u32',
		count: 'u32',
	}),
	normalize: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		sourcePitch: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		destinationPitch: 'u32',
		count: 'u32',
		heads: 'u32',
		width: 'u32',
		gain: 'u32',
		epsilon: 'u32',
	}),
	multiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	multiplyBitset: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		v0: 'u32',
		count: 'u32',
		groupsOffset: 'u32',
	}),
	sigmoid: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		span: 'u32',
		pitch: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		width: 'u32',
	}),
	rotate: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		heads: 'u32',
		pitch: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
	}),
	copy: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		width: 'u32',
	}),
	attend: createWGSLStruct('Shape', {
		queries: 'u32',
		queryStride: 'u32',
		queryPitch: 'u32',
		keys: 'u32',
		values: 'u32',
		span: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		past: 'u32',
		count: 'u32',
		heads: 'u32',
		ratio: 'u32',
		width: 'u32',
		scale: 'u32',
	}),
	scale: createWGSLStruct('Shape', {
		base: 'u32',
		factors: 'u32',
		length: 'u32',
	}),
	add: createWGSLStruct('Shape', {
		base: 'u32',
		source: 'u32',
		length: 'u32',
	}),
	gate: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		width: 'u32',
		count: 'u32',
	}),
	convolve: createWGSLStruct('Shape', {
		rows: 'u32',
		stride: 'u32',
		window: 'u32',
		count: 'u32',
		channels: 'u32',
		taps: 'u32',
		cold: 'u32',
	}),
	unit: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		rows: 'u32',
		width: 'u32',
		count: 'u32',
		epsilon: 'u32',
	}),
	decay: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		width: 'u32',
		count: 'u32',
		bias: 'u32',
		factor: 'u32',
	}),
	recur: createWGSLStruct('Shape', {
		rows: 'u32',
		cells: 'u32',
		destination: 'u32',
		spacing: 'u32',
		count: 'u32',
		keys: 'u32',
		values: 'u32',
		width: 'u32',
		stride: 'u32',
		cold: 'u32',
		scale: 'u32',
	}),
	pool: createWGSLStruct('Shape', {
		source: 'u32',
		count: 'u32',
		width: 'u32',
		gain: 'u32',
		epsilon: 'u32',
		destination: 'u32',
	}),
	lora: createWGSLStruct('Shape', {
		mode: 'u32',
		matrix: 'u32',
		scratch: 'u32',
		offset: 'u32',
		stride: 'u32',
		rows: 'u32',
		columns: 'u32',
		rank: 'u32',
		count: 'u32',
		factor: 'u32',
	}),
	select: createWGSLStruct('Shape', {
		mode: 'u32',
		source: 'u32',
		scratch: 'u32',
		destination: 'u32',
		length: 'u32',
		limit: 'u32',
		blocks: 'u32',
	}),
	transpose: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		accumulate: 'u32',
	}),
	outer: createWGSLStruct('Shape', {
		leftOffset: 'u32',
		leftStride: 'u32',
		rightOffset: 'u32',
		rightStride: 'u32',
		destination: 'u32',
		rows: 'u32',
		columns: 'u32',
		count: 'u32',
		scale: 'u32',
		accumulate: 'u32',
	}),
	adamw: createWGSLStruct('Shape', {
		mode: 'u32',
		offset: 'u32',
		length: 'u32',
		blocks: 'u32',
		gradScale: 'u32',
		clip: 'u32',
		rate: 'u32',
		decay: 'u32',
		beta1: 'u32',
		beta2: 'u32',
		corr1: 'u32',
		corr2: 'u32',
		epsilon: 'u32',
		partialOffset: 'u32',
	}),
	route: createWGSLStruct('Shape', {
		logits: 'u32',
		stride: 'u32',
		routes: 'u32',
		weights: 'u32',
		count: 'u32',
		experts: 'u32',
		used: 'u32',
		fault: 'u32',
		mask: 'u32',
		counts: 'u32',
		lists: 'u32',
		listed: 'u32',
	}),
	expert: createWGSLStruct('Expert', {
		weights: 'u32',
		scales: 'u32',
		span: 'u32',
		pitch: 'u32',
		experts: 'u32',
		rows: 'u32',
		columns: 'u32',
		routes: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		spread: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		accumulate: 'u32',
	}),
	mixture: createWGSLStruct('Shape', {
		output: 'u32',
		outputStride: 'u32',
		weights: 'u32',
		used: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		width: 'u32',
		accumulate: 'u32',
	}),
	factor: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		width: 'u32',
		scale: 'u32',
	}),
	addNorm: createWGSLStruct('Shape', {
		residual: 'u32',
		branch: 'u32',
		destination: 'u32',
		count: 'u32',
		width: 'u32',
		gain: 'u32',
		epsilon: 'u32',
		scale: 'u32',
		scaled: 'u32',
	}),
	ropeCache: createWGSLStruct('Shape', {
		qBase: 'u32',
		kBase: 'u32',
		vBase: 'u32',
		stride: 'u32',
		qHeads: 'u32',
		qPitch: 'u32',
		kvHeads: 'u32',
		head: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
		keyCache: 'u32',
		valCache: 'u32',
	}),
	deltaPrep: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		rows: 'u32',
		width: 'u32',
		betas: 'u32',
		values: 'u32',
		count: 'u32',
		epsilon: 'u32',
		bias: 'u32',
		factor: 'u32',
	}),
	deltaGateNorm: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		sourcePitch: 'u32',
		gate: 'u32',
		gateStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		heads: 'u32',
		width: 'u32',
		gain: 'u32',
		epsilon: 'u32',
	}),
	routeFused: createWGSLStruct('Shape', {
		weights: 'u32',
		columns: 'u32',
		source: 'u32',
		logits: 'u32',
		routes: 'u32',
		weightsOut: 'u32',
		experts: 'u32',
		used: 'u32',
		fault: 'u32',
		mask: 'u32',
	}),
	expertGate: createWGSLStruct('Shape', {
		gateWeights: 'u32',
		gateScales: 'u32',
		gateSpan: 'u32',
		gatePitch: 'u32',
		upWeights: 'u32',
		upScales: 'u32',
		upSpan: 'u32',
		upPitch: 'u32',
		experts: 'u32',
		rows: 'u32',
		columns: 'u32',
		routes: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		spread: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
	}),
	expertBucket: createWGSLStruct('Shape', {
		routes: 'u32',
		items: 'u32',
		experts: 'u32',
		maxTiles: 'u32',
		tileM: 'u32',
		used: 'u32',
	}),
	multiplyLora: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
		hStride: 'u32',
		row0: 'u32',
		end0: 'u32',
		up0: 'u32',
		h0: 'u32',
		rank0: 'u32',
		factor0: 'u32',
		row1: 'u32',
		end1: 'u32',
		up1: 'u32',
		h1: 'u32',
		rank1: 'u32',
		factor1: 'u32',
		row2: 'u32',
		end2: 'u32',
		up2: 'u32',
		h2: 'u32',
		rank2: 'u32',
		factor2: 'u32',
	}),
})

/**
 * Holds the WGSL fragments the graphics forward programs link beside `WGSL_PLACE`, `WGSL_SUM`,
 * `WGSL_PEAK`, `WGSL_HALF`, `WGSL_BYTES`, `WGSL_BFLOAT`, `WGSL_FLOAT`, `WGSL_JOIN`, and `WGSL_MATH`
 * of `@orkestrel/wgsl`: the byte readers, the format readers, the
 * multiply's row reduction and its `Q8_0` vector helpers, the family entry functions, the expert
 * binding, the tile bodies, and the workgroup storage and helpers of single programs.
 *
 * @remarks
 * `bytes` declares `readByte`, `readHalf`, and `signByte` over the `weights` slot, since storage
 * holds no 8- or 16-bit type. Each `reader` fragment declares `readWeight(row, column)` over the part
 * the uniform's `shape.weights` byte offset names, rows `shape.columns` wide, equal to
 * `widenTensor`'s decode of that element, and `Q8_0`'s also `readScale`, which reads the `scales`
 * slot. Programs other than `F32` link `bytes` ahead of their reader, and every reader other than
 * `F32`'s and `BF16`'s uses `WGSL_HALF`. `row` declares `writeRow`, which sums 32 lanes of
 * one weight row: 8 lanes sum 4 each, then one lane sums those 8; its `subgroups` variant sums each
 * subgroup of at most 32 invocations through `subgroupAdd`, then one lane sums the 32 entries.
 * `vector` declares `signBytes` and `readInputs`, the `Q8_0` decode's four-lane helpers.
 *
 * `decodeMultiply`, `decodeVector`, `decodeTranspose`, `embedRows`, `multiplyExperts`, and
 * `gradientExperts` hold the entry bodies the family programs share across formats, each a function
 * of `(invocation, dispatch)` the program's entry calls. `expertBinding` declares the expert
 * pass's private `shape` and `bindExpert(item)`, which points `shape` at the routed expert's matrix
 * so the readers keep reading `shape.weights`; `lanes` declares its 256-lane workgroup storage. No
 * `expert` program links `row`, whose `lanes` would clash with it.
 *
 * The tile fragments declare `tile32` or `tile`, a function of `(invocation, dispatch)` that stages
 * decoded weight rows and activation rows in workgroup storage. Each `f16` variant stages the
 * weights as halves and keeps every sum in single precision; a quantized or `BF16` program links
 * the variant-bearing fragment, and an `F32` program links a variant-free fragment built from that
 * fragment's `.source`, so an `F32` pass never enables `f16` on a device that has it. `rowFast`,
 * `expertRowFast`, `dot*`, `decodeMultiplyDot`, `decodeGateDot`, `multiplyExpertsDot`,
 * `multiplyExpertsFast`, and `expertGate*` hold coalesced word readers, block-hoisted strict dot
 * kernels, and subgroup-direct fast/fused Gate+Up+SwiGLU kernels; `routeFusedBody` merges router
 * GEMV, top-k, and normalization into one workgroup pass. `attention` and `attentionSlot` declare
 * the attention pass's score storage (`attentionSlot` indexing a caller-supplied KV cache binding);
 * `q80BatchTile` and `recurTile` stage batched `Q8_0` activations and 128-wide delta state rows in
 * workgroup storage; `selection` declares the `select` pass's candidate storage and `isBetter`;
 * `outerTiles` declares the outer product's tile storage; `outerTile64` and `outerTile128` declare the 64×64 and 128×64 tiled outer-product storage; `routing` declares `readLogit` and
 * `follows` (while flag joins come from `WGSL_JOIN`); and `scanCounts`, `sumRow`, `peakRow`, and
 * `argMaxSelect` hold `@orkestrel/wgsl` workgroup-64 scan, deterministic exact sum/peak, and
 * argmax collective fragments.
 *
 * `expertBuckets` declares `bucketExperts`, the `expertBucket` pass's body, and its two 256-entry
 * atomic workgroup arrays. `expertTile32Q4_K` and `expertTile32Q6_K` each declare `expertTile32`,
 * the 32-row by 32-item `expert` tile over the `buckets` slot, with its workgroup storage, and
 * `expertTile32Write` declares the tile's accumulating `writeTile32`. `expertGateTile32Q4_K`
 * declares `expertGateTile32`, the fused Gate+Up+SwiGLU tile of `Q4_K` weights.
 *
 * @example
 * ```ts
 * FORWARD_FRAGMENTS.row.variants[0]?.extensions // ['subgroups']
 * ```
 */
export const FORWARD_FRAGMENTS = Object.freeze({
	bytes: createWGSLFragment({
		name: 'weightBytes',
		source: /* wgsl */ `
fn readByte(address: u32) -> u32 {
	return readWordByte(weights[address >> 2u], address);
}

fn readHalfAligned(address: u32) -> u32 {
	return readWordHalf(weights[address >> 2u], address >> 1u);
}

fn readHalf(address: u32) -> u32 {
	return readByte(address) | (readByte(address + 1u) << 8u);
}

fn readQ4KWord(byteOffset: u32) -> u32 {
	let word = byteOffset >> 2u;
	if ((byteOffset & 3u) == 0u) {
		return weights[word];
	}
	return readUnalignedWord(weights[word], weights[word + 1u], byteOffset);
}
`,
		uses: [WGSL_BYTES],
	}),
	readerF32: createWGSLFragment({
		name: 'readerF32',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return bitcast<f32>(weights[(shape.weights >> 2u) + row * shape.columns + column]);
}
`,
	}),
	readerBF16: createWGSLFragment({
		name: 'readerBF16',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return widenBFloat(readHalfAligned(shape.weights + 2u * (row * shape.columns + column)));
}
`,
		uses: [WGSL_BFLOAT],
	}),
	readerQ8_0: createWGSLFragment({
		name: 'readerQ8_0',
		source: /* wgsl */ `
fn readScale(block: u32) -> f32 {
	let address = shape.scales + 2u * block;
	return widenHalf(readWordHalf(scales[address >> 2u], address >> 1u));
}

fn readWeight(row: u32, column: u32) -> f32 {
	let code = signByte(readByte(shape.weights + row * shape.columns + column));
	return f32(code) * readScale(row * (shape.columns / 32u) + column / 32u);
}
`,
		uses: [WGSL_HALF, WGSL_BYTES],
	}),
	readerQ5_0: createWGSLFragment({
		name: 'readerQ5_0',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 32u) + column / 32u) * 22u;
	let lane = column % 32u;
	let scale = widenHalf(readHalf(start));
	let fifths = readHalf(start + 2u) | (readHalf(start + 4u) << 16u);
	let packed = readByte(start + 6u + lane % 16u);
	var code: u32;
	if (lane < 16u) {
		code = (packed & 0xfu) | (((fifths >> lane) << 4u) & 0x10u);
	} else {
		code = (packed >> 4u) | ((fifths >> (lane - 4u)) & 0x10u);
	}
	return f32(i32(code) - 16) * scale;
}
`,
		uses: [WGSL_HALF],
	}),
	readerQ4_K: createWGSLFragment({
		name: 'readerQ4_K',
		source: /* wgsl */ `
fn readScaleMin(offset: u32, part: u32) -> vec2<u32> {
	if (part < 4u) {
		return vec2<u32>(readByte(offset + part) & 63u, readByte(offset + part + 4u) & 63u);
	}
	let pair = readByte(offset + part + 4u);
	return vec2<u32>(
		(pair & 0xfu) | ((readByte(offset + part - 4u) >> 6u) << 4u),
		(pair >> 4u) | ((readByte(offset + part) >> 6u) << 4u),
	);
}

fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 256u) + column / 256u) * 144u;
	let within = column % 256u;
	let run = within / 64u;
	let upper = (within % 64u) >= 32u;
	let lane = within % 32u;
	let scale = widenHalf(readHalf(start));
	let least = widenHalf(readHalf(start + 2u));
	let pairs = readScaleMin(start + 4u, 2u * run + select(0u, 1u, upper));
	let spacing = scale * f32(pairs.x);
	let shift = least * f32(pairs.y);
	let packed = readByte(start + 16u + run * 32u + lane);
	let code = select(packed & 0xfu, packed >> 4u, upper);
	return spacing * f32(code) - shift;
}
`,
		uses: [WGSL_HALF],
	}),
	readerQ6_K: createWGSLFragment({
		name: 'readerQ6_K',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 256u) + column / 256u) * 210u;
	let within = column % 256u;
	let upper = within / 128u;
	let part = (within % 128u) / 32u;
	let lane = within % 32u;
	let scale = widenHalf(readHalfAligned(start + 208u));
	let packed = readByte(start + upper * 64u + (part % 2u) * 32u + lane);
	let nibble = select(packed & 0xfu, packed >> 4u, part >= 2u);
	let pair = (readByte(start + 128u + upper * 32u + lane) >> (2u * part)) & 3u;
	let code = i32(nibble | (pair << 4u)) - 32;
	let factor = signByte(readByte(start + 192u + upper * 8u + lane / 16u + 2u * part));
	return (scale * f32(factor)) * f32(code);
}
`,
		uses: [WGSL_HALF],
	}),
	row: createWGSLFragment({
		name: 'row',
		source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;
var<workgroup> eighths: array<f32, 64>;

fn reduceRow(invocation: Invocation, dispatch: Dispatch, sum: f32) -> f32 {
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	lanes[local] = sum;
	workgroupBarrier();
	if (lane < 8u) {
		let at = slot * 32u + lane * 4u;
		eighths[slot * 8u + lane] = lanes[at] + lanes[at + 1u] + lanes[at + 2u] + lanes[at + 3u];
	}
	workgroupBarrier();
	var total = 0.0;
	if (lane == 0u) {
		for (var part = 0u; part < 8u; part += 1u) {
			total = total + eighths[slot * 8u + part];
		}
	}
	return total;
}

fn writeRow(invocation: Invocation, dispatch: Dispatch, live: bool, sum: f32, address: u32) {
	let total = reduceRow(invocation, dispatch, sum);
	if (live && (invocation.local_invocation_index % 32u) == 0u) {
		state[address] = total;
	}
}
`,
		variants: [
			{
				extensions: ['subgroups'],
				source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;

fn reduceRow(invocation: Invocation, dispatch: Dispatch, sum: f32) -> f32 {
	if (dispatch.subgroup_size == 32u) {
		return subgroupAdd(sum) + 0.0;
	}
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	let sgSum = subgroupAdd(sum);
	let first = select(0.0, sgSum, invocation.subgroup_invocation_id == 0u);
	lanes[local] = select(sum, first, dispatch.subgroup_size < 32u);
	workgroupBarrier();
	var total = 0.0;
	if (lane == 0u) {
		let base = slot * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			total = total + lanes[base + i];
		}
	}
	workgroupBarrier();
	return total;
}

fn writeRow(invocation: Invocation, dispatch: Dispatch, live: bool, sum: f32, address: u32) {
	let total = reduceRow(invocation, dispatch, sum);
	if (live && (invocation.local_invocation_index % 32u) == 0u) {
		state[address] = total;
	}
}
`,
			},
		],
	}),
	rowFast: createWGSLFragment({
		name: 'rowFast',
		source: /* wgsl */ `
fn reduceRow(invocation: Invocation, dispatch: Dispatch, sum: f32) -> f32 {
	return reduceRowFast(invocation, dispatch, sum);
}

fn writeRow(invocation: Invocation, dispatch: Dispatch, live: bool, sum: f32, address: u32) {
	let total = reduceRowFast(invocation, dispatch, sum);
	if (live && (invocation.local_invocation_index % 32u) == 0u) {
		state[address] = total;
	}
}
`,
		uses: [
			createWGSLReduce({
				name: 'reduceRowFast',
				workgroup: 256,
				width: 32,
				operation: 'sum',
				element: 'f32',
				reordered: true,
			}),
		],
	}),
	multiplyTile32: createWGSLFragment({
		name: 'multiplyTile32',
		source: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1056>;
var<workgroup> tileInputs32: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let kLane = local % 32u;
	let loadBase = local / 32u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let column = chunk * 32u + kLane;
		let colIn = column < shape.columns;
		let kOff = kLane * 33u;
		for (var step = 0u; step < 4u; step += 1u) {
			let idx = loadBase + step * 8u;
			let row = rowBase + idx;
			let activation = activationBase + idx;
			var weight = 0.0;
			if (row < shape.rows && colIn) {
				weight = readWeight(row, column);
			}
			tileWeights32[kOff + idx] = weight;
			var value = 0.0;
			if (activation < shape.count && colIn) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs32[kOff + idx] = value;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let r0Off = rowGroup;
		let r1Off = rowGroup + 16u;
		let a0Off = activationGroup;
		let a1Off = activationGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let w0 = tileWeights32[base + r0Off];
			let w1 = tileWeights32[base + r1Off];
			let a0 = tileInputs32[base + a0Off];
			let a1 = tileInputs32[base + a1Off];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1056>;
var<workgroup> tileInputs32: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let kLane = local % 32u;
	let loadBase = local / 32u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let column = chunk * 32u + kLane;
		let colIn = column < shape.columns;
		let kOff = kLane * 33u;
		for (var step = 0u; step < 4u; step += 1u) {
			let idx = loadBase + step * 8u;
			let row = rowBase + idx;
			let activation = activationBase + idx;
			var weight = 0.0;
			if (row < shape.rows && colIn) {
				weight = readWeight(row, column);
			}
			tileWeights32[kOff + idx] = f16(clampHalf(weight));
			var value = 0.0;
			if (activation < shape.count && colIn) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs32[kOff + idx] = value;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let r0Off = rowGroup;
		let r1Off = rowGroup + 16u;
		let a0Off = activationGroup;
		let a1Off = activationGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let w0 = f32(tileWeights32[base + r0Off]);
			let w1 = f32(tileWeights32[base + r1Off]);
			let a0 = tileInputs32[base + a0Off];
			let a1 = tileInputs32[base + a1Off];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	multiplyTile: createWGSLFragment({
		name: 'multiplyTile',
		source: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let kLane = local % 16u;
	let loadBase = local / 16u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let column = chunk * 16u + kLane;
		let colIn = column < shape.columns;
		let kOff = kLane * 66u;
		for (var step = 0u; step < 4u; step += 1u) {
			let idx = loadBase + step * 16u;
			let row = rowBase + idx;
			let activation = activationBase + idx;
			var weight = 0.0;
			if (row < shape.rows && colIn) {
				weight = readWeight(row, column);
			}
			tileWeights[kOff + idx] = weight;
			var value = 0.0;
			if (activation < shape.count && colIn) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs[kOff + idx] = value;
		}
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let base = lane * 66u;
			let w = vec4<f32>(
				tileWeights[base + rowGroup],
				tileWeights[base + rowGroup + 16u],
				tileWeights[base + rowGroup + 32u],
				tileWeights[base + rowGroup + 48u],
			);
			let a0 = tileInputs[base + activationGroup];
			let a1 = tileInputs[base + activationGroup + 16u];
			let a2 = tileInputs[base + activationGroup + 32u];
			let a3 = tileInputs[base + activationGroup + 48u];
			s0 = s0 + w * a0;
			s1 = s1 + w * a1;
			s2 = s2 + w * a2;
			s3 = s3 + w * a3;
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	let a2 = a0 + 32u;
	let a3 = a0 + 48u;
	if (a0 < shape.count) {
		let base = shape.destination + a0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (a1 < shape.count) {
		let base = shape.destination + a1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (a2 < shape.count) {
		let base = shape.destination + a2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (a3 < shape.count) {
		let base = shape.destination + a3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let kLane = local % 16u;
	let loadBase = local / 16u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let column = chunk * 16u + kLane;
		let colIn = column < shape.columns;
		let kOff = kLane * 66u;
		for (var step = 0u; step < 4u; step += 1u) {
			let idx = loadBase + step * 16u;
			let row = rowBase + idx;
			let activation = activationBase + idx;
			var weight = 0.0;
			if (row < shape.rows && colIn) {
				weight = readWeight(row, column);
			}
			tileWeights[kOff + idx] = f16(clampHalf(weight));
			var value = 0.0;
			if (activation < shape.count && colIn) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs[kOff + idx] = value;
		}
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let base = lane * 66u;
			let w = vec4<f32>(
				f32(tileWeights[base + rowGroup]),
				f32(tileWeights[base + rowGroup + 16u]),
				f32(tileWeights[base + rowGroup + 32u]),
				f32(tileWeights[base + rowGroup + 48u]),
			);
			let a0 = tileInputs[base + activationGroup];
			let a1 = tileInputs[base + activationGroup + 16u];
			let a2 = tileInputs[base + activationGroup + 32u];
			let a3 = tileInputs[base + activationGroup + 48u];
			s0 = s0 + w * a0;
			s1 = s1 + w * a1;
			s2 = s2 + w * a2;
			s3 = s3 + w * a3;
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	let a2 = a0 + 32u;
	let a3 = a0 + 48u;
	if (a0 < shape.count) {
		let base = shape.destination + a0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (a1 < shape.count) {
		let base = shape.destination + a1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (a2 < shape.count) {
		let base = shape.destination + a2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (a3 < shape.count) {
		let base = shape.destination + a3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	stateFloat: createWGSLFragment({
		name: 'stateFloat',
		source: /* wgsl */ `
fn readState(address: u32) -> f32 {
	return state[address];
}

fn readStateVec4(address: u32) -> vec4<f32> {
	return vec4<f32>(state[address], state[address + 1u], state[address + 2u], state[address + 3u]);
}
`,
	}),
	vector: createWGSLFragment({
		name: 'vector',
		source: /* wgsl */ `
fn readInputs(address: u32) -> vec4<f32> {
	return vec4<f32>(state[address], state[address + 1u], state[address + 2u], state[address + 3u]);
}
`,
	}),
	decodeMultiply: createWGSLFragment({
		name: 'decodeMultiply',
		source: /* wgsl */ `
fn decodeMultiply(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var column = lane; column < shape.columns; column += 32u) {
				sum = sum + readWeight(row, column) * state[start + column];
			}
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + activation * shape.stride + row);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	decodeVector: createWGSLFragment({
		name: 'decodeVector',
		source: /* wgsl */ `
fn decodeVector(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let pieces = shape.columns / 16u;
	let codes = (shape.weights >> 2u) + row * (shape.columns / 4u);
	let blocks = row * (shape.columns / 32u);
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var piece = lane; piece < pieces; piece += 32u) {
				let word = codes + 4u * piece;
				let column = start + 16u * piece;
				let part = dot(vec4<f32>(unpackSignedBytes(weights[word])), readInputs(column)) +
					dot(vec4<f32>(unpackSignedBytes(weights[word + 1u])), readInputs(column + 4u)) +
					dot(vec4<f32>(unpackSignedBytes(weights[word + 2u])), readInputs(column + 8u)) +
					dot(vec4<f32>(unpackSignedBytes(weights[word + 3u])), readInputs(column + 12u));
				sum = sum + part * readScale(blocks + piece / 2u);
			}
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + activation * shape.stride + row);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	decodeTranspose: createWGSLFragment({
		name: 'decodeTranspose',
		source: /* wgsl */ `
fn decodeTranspose(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch) * 64u + local;
	let activation = item / shape.columns;
	if (activation >= shape.count) {
		return;
	}
	let column = item % shape.columns;
	let dyBase = shape.source + activation * shape.sourceStride;
	var sum = 0.0;
	for (var row = 0u; row < shape.rows; row += 1u) {
		sum = sum + state[dyBase + row] * readWeight(row, column);
	}
	let dst = shape.destination + activation * shape.destinationStride + column;
	if (shape.accumulate == 1u) {
		state[dst] = state[dst] + sum;
	} else {
		state[dst] = sum;
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	embedRows: createWGSLFragment({
		name: 'embedRows',
		source: /* wgsl */ `
fn embedRows(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let index = readPlace(dispatch) * 64u + local;
	let token = index / shape.columns;
	if (token >= shape.count) {
		return;
	}
	let id = state[shape.ids + token];
	if (id < shape.first || id - shape.first >= shape.rows) {
		return;
	}
	let lane = index % shape.columns;
	state[shape.destination + token * shape.columns + lane] = bitcast<u32>(readWeight(id - shape.first, lane));
}
`,
		uses: [WGSL_PLACE],
	}),
	expertBinding: createWGSLFragment({
		name: 'expertBinding',
		source: /* wgsl */ `
struct Shape {
	weights: u32,
	scales: u32,
	columns: u32,
}

var<private> shape: Shape;

fn bindExpert(item: u32) -> bool {
	let chosen = state[expert.routes + item];
	shape = Shape(expert.weights + chosen * expert.span, expert.scales + chosen * expert.pitch, expert.columns);
	return chosen < expert.experts;
}

fn readState(address: u32) -> f32 {
	return bitcast<f32>(state[address]);
}

fn readStateVec4(address: u32) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(state[address]),
		bitcast<f32>(state[address + 1u]),
		bitcast<f32>(state[address + 2u]),
		bitcast<f32>(state[address + 3u]),
	);
}

fn writeExpert(address: u32, value: f32) {
	state[address] = bitcast<u32>(select(value, bitcast<f32>(state[address]) + value, expert.accumulate == 1u));
}
`,
	}),
	lanes: createWGSLFragment({
		name: 'lanes',
		source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;
`,
	}),
	expertRowFast: createWGSLReduce({
		name: 'reduceExpertFast',
		workgroup: 256,
		width: 32,
		operation: 'sum',
		element: 'f32',
		reordered: true,
	}),
	dotF32: createWGSLFragment({
		name: 'dotF32',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	var sum = 0.0;
	for (var column = lane; column < shape.columns; column += 32u) {
		sum = sum + readWeight(row, column) * readState(start + column);
	}
	return sum;
}
`,
	}),
	dotBF16: createWGSLFragment({
		name: 'dotBF16',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let rowByte = shape.weights + 2u * row * shape.columns;
	var sum = 0.0;
	for (var column = lane; column < shape.columns; column += 32u) {
		let w = widenBFloat(readHalfAligned(rowByte + 2u * column));
		sum = sum + w * readState(start + column);
	}
	return sum;
}
`,
		uses: [WGSL_BFLOAT],
	}),
	dotBF16Fast: createWGSLFragment({
		name: 'dotBF16Fast',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let pairs = shape.columns >> 1u;
	let baseWord = (shape.weights >> 2u) + row * pairs;
	var sum = 0.0;
	for (var pair = lane; pair < pairs; pair += 32u) {
		let w = widenBFloatPair(weights[baseWord + pair]);
		let col = start + pair * 2u;
		sum = sum + w.x * readState(col) + w.y * readState(col + 1u);
	}
	return sum;
}
`,
		uses: [WGSL_BFLOAT],
	}),
	dotQ8_0: createWGSLFragment({
		name: 'dotQ8_0',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let pieces = shape.columns / 16u;
	let codes = (shape.weights >> 2u) + row * (shape.columns / 4u);
	let blocks = row * (shape.columns / 32u);
	var sum = 0.0;
	for (var piece = lane; piece < pieces; piece += 32u) {
		let word = codes + 4u * piece;
		let column = start + 16u * piece;
		let part = dot(vec4<f32>(unpackSignedBytes(weights[word])), readStateVec4(column)) +
			dot(vec4<f32>(unpackSignedBytes(weights[word + 1u])), readStateVec4(column + 4u)) +
			dot(vec4<f32>(unpackSignedBytes(weights[word + 2u])), readStateVec4(column + 8u)) +
			dot(vec4<f32>(unpackSignedBytes(weights[word + 3u])), readStateVec4(column + 12u));
		sum = sum + part * readScale(blocks + piece / 2u);
	}
	return sum;
}
`,
	}),
	dotQ8_0Fast: createWGSLFragment({
		name: 'dotQ8_0Fast',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let blocks = shape.columns / 32u;
	let codes = (shape.weights >> 2u) + row * (shape.columns >> 2u);
	let rowBlocks = row * blocks;
	let blockOff = lane >> 3u;
	let colOff = (lane & 7u) * 4u;
	var sum = 0.0;
	for (var bBase = 0u; bBase < blocks; bBase += 4u) {
		let b = bBase + blockOff;
		if (b < blocks) {
			let word = weights[codes + bBase * 8u + lane];
			let col = start + b * 32u + colOff;
			let scAddr = shape.scales + 2u * (rowBlocks + b);
			let scPair = unpack2x16float(scales[scAddr >> 2u]);
			let sc = select(scPair.x, scPair.y, (scAddr & 2u) != 0u);
			sum = sum + dot(vec4<f32>(unpackSignedBytes(word)), readStateVec4(col)) * sc;
		}
	}
	return sum;
}
`,
	}),
	dotQ8_0StrictExpert: createWGSLFragment({
		name: 'dotQ8_0StrictExpert',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let blocks = shape.columns / 32u;
	let rowBlocks = row * blocks;
	let rowByte = shape.weights + row * shape.columns;
	var sum = 0.0;
	for (var b = 0u; b < blocks; b += 1u) {
		let scale = readScale(rowBlocks + b);
		let column = b * 32u + lane;
		let code = signByte(readByte(rowByte + column));
		sum = sum + (f32(code) * scale) * readState(start + column);
	}
	return sum;
}
`,
	}),
	dotQ5_0: createWGSLFragment({
		name: 'dotQ5_0',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let blocks = shape.columns / 32u;
	let rowBlocks = row * blocks;
	let halfIdx = lane % 16u;
	var sum = 0.0;
	for (var b = 0u; b < blocks; b += 1u) {
		let blockBase = shape.weights + (rowBlocks + b) * 22u;
		let scale = widenHalf(readHalfAligned(blockBase));
		let fifths = readHalfAligned(blockBase + 2u) | (readHalfAligned(blockBase + 4u) << 16u);
		let packed = readByte(blockBase + 6u + halfIdx);
		var code: u32;
		if (lane < 16u) {
			code = (packed & 0xfu) | (((fifths >> lane) << 4u) & 0x10u);
		} else {
			code = (packed >> 4u) | ((fifths >> (lane - 4u)) & 0x10u);
		}
		sum = sum + (f32(i32(code) - 16) * scale) * readState(start + b * 32u + lane);
	}
	return sum;
}
`,
		uses: [WGSL_HALF],
	}),
	dotQ4_K: createWGSLFragment({
		name: 'dotQ4_K',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let sbs = shape.columns / 256u;
	let rowWord = (shape.weights >> 2u) + row * sbs * 36u;
	let shiftBits = (lane & 3u) * 8u;
	let laneWord = lane >> 2u;
	var sum = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sw = rowWord + sb * 36u;
		let w0 = weights[sw];
		let scale = widenHalf(w0 & 0xffffu);
		let least = widenHalf(w0 >> 16u);
		let w1 = weights[sw + 1u];
		let w2 = weights[sw + 2u];
		let w3 = weights[sw + 3u];
		let xb = start + sb * 256u + lane;
		for (var run = 0u; run < 4u; run += 1u) {
			let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
			let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
			let packed = (weights[sw + 4u + run * 8u + laneWord] >> shiftBits) & 0xffu;
			let spacing0 = scale * f32(pm0.x);
			let shift0 = least * f32(pm0.y);
			let spacing1 = scale * f32(pm1.x);
			let shift1 = least * f32(pm1.y);
			let col = xb + run * 64u;
			sum = sum + (spacing0 * f32(packed & 0xfu) - shift0) * readState(col);
			sum = sum + (spacing1 * f32(packed >> 4u) - shift1) * readState(col + 32u);
		}
	}
	return sum;
}
`,
	}),
	dotQ4_KFast: createWGSLFragment({
		name: 'dotQ4_KFast',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let sbs = shape.columns / 256u;
	let rowWord = (shape.weights >> 2u) + row * sbs * 36u;
	let run = lane / 8u;
	let k = lane & 7u;
	let colLow = run * 64u + k * 4u;
	let colHigh = colLow + 32u;
	var sum = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sw = rowWord + sb * 36u;
		let w0 = weights[sw];
		let d = widenHalf(w0 & 0xffffu);
		let dmin = widenHalf(w0 >> 16u);
		let w1 = weights[sw + 1u];
		let w2 = weights[sw + 2u];
		let w3 = weights[sw + 3u];
		let pmLow = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
		let pmHigh = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
		let spLow = d * f32(pmLow.x);
		let shLow = dmin * f32(pmLow.y);
		let spHigh = d * f32(pmHigh.x);
		let shHigh = dmin * f32(pmHigh.y);
		let qword = weights[sw + 4u + lane];
		let xb = start + sb * 256u;
		let xl = readStateVec4(xb + colLow);
		let xh = readStateVec4(xb + colHigh);
		let q4l = vec4<f32>(f32(qword & 0xfu), f32((qword >> 8u) & 0xfu), f32((qword >> 16u) & 0xfu), f32((qword >> 24u) & 0xfu));
		let q4h = vec4<f32>(f32((qword >> 4u) & 0xfu), f32((qword >> 12u) & 0xfu), f32((qword >> 20u) & 0xfu), f32((qword >> 28u) & 0xfu));
		sum = sum + dot(spLow * q4l - vec4<f32>(shLow), xl) + dot(spHigh * q4h - vec4<f32>(shHigh), xh);
	}
	return sum;
}
`,
	}),
	dotQ6_K: createWGSLFragment({
		name: 'dotQ6_K',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let sbs = shape.columns / 256u;
	let rowByte = shape.weights + row * sbs * 210u;
	let hiShift = lane >> 4u;
	var sum = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let blockBase = rowByte + sb * 210u;
		let scale = widenHalf(readHalfAligned(blockBase + 208u));
		for (var upper = 0u; upper < 2u; upper += 1u) {
			let xb = start + sb * 256u + upper * 128u + lane;
			let ql0 = readByte(blockBase + upper * 64u + lane);
			let ql1 = readByte(blockBase + upper * 64u + 32u + lane);
			let qh = readByte(blockBase + 128u + upper * 32u + lane);
			let scOff = blockBase + 192u + upper * 8u + hiShift;
			let f0 = signByte(readByte(scOff));
			let f1 = signByte(readByte(scOff + 2u));
			let f2 = signByte(readByte(scOff + 4u));
			let f3 = signByte(readByte(scOff + 6u));
			let c0 = i32((ql0 & 0xfu) | ((qh & 3u) << 4u)) - 32;
			let c1 = i32((ql1 & 0xfu) | (((qh >> 2u) & 3u) << 4u)) - 32;
			let c2 = i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
			let c3 = i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
			sum = sum + ((scale * f32(f0)) * f32(c0)) * readState(xb);
			sum = sum + ((scale * f32(f1)) * f32(c1)) * readState(xb + 32u);
			sum = sum + ((scale * f32(f2)) * f32(c2)) * readState(xb + 64u);
			sum = sum + ((scale * f32(f3)) * f32(c3)) * readState(xb + 96u);
		}
	}
	return sum;
}
`,
		uses: [WGSL_HALF],
	}),
	dotQ6_KFast: createWGSLFragment({
		name: 'dotQ6_KFast',
		source: /* wgsl */ `
fn dotRow(row: u32, lane: u32, start: u32) -> f32 {
	let sbs = shape.columns / 256u;
	let rowByte = shape.weights + row * sbs * 210u;
	let scShift = (lane >> 4u) * 8u;
	var sum = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let st = rowByte + sb * 210u;
		let d = widenHalf(readHalfAligned(st + 208u));
		let wA0 = readByte(st + lane);
		let wA1 = readByte(st + 32u + lane);
		let wB0 = readByte(st + 64u + lane);
		let wB1 = readByte(st + 96u + lane);
		let qh0 = readByte(st + 128u + lane);
		let qh1 = readByte(st + 160u + lane);
		let s0 = f32(signByte((readHalfAligned(st + 192u) >> scShift) & 0xffu));
		let s1 = f32(signByte((readHalfAligned(st + 194u) >> scShift) & 0xffu));
		let s2 = f32(signByte((readHalfAligned(st + 196u) >> scShift) & 0xffu));
		let s3 = f32(signByte((readHalfAligned(st + 198u) >> scShift) & 0xffu));
		let s4 = f32(signByte((readHalfAligned(st + 200u) >> scShift) & 0xffu));
		let s5 = f32(signByte((readHalfAligned(st + 202u) >> scShift) & 0xffu));
		let s6 = f32(signByte((readHalfAligned(st + 204u) >> scShift) & 0xffu));
		let s7 = f32(signByte((readHalfAligned(st + 206u) >> scShift) & 0xffu));
		let qa = vec4<f32>(unpackQ6KQuad(wA0, wA1, qh0));
		let qb = vec4<f32>(unpackQ6KQuad(wB0, wB1, qh1));
		let xb = start + sb * 256u + lane;
		sum = sum + d * (
			s0 * qa.x * readState(xb) +
			s1 * qa.y * readState(xb + 32u) +
			s2 * qa.z * readState(xb + 64u) +
			s3 * qa.w * readState(xb + 96u) +
			s4 * qb.x * readState(xb + 128u) +
			s5 * qb.y * readState(xb + 160u) +
			s6 * qb.z * readState(xb + 192u) +
			s7 * qb.w * readState(xb + 224u)
		);
	}
	return sum;
}
`,
		uses: [WGSL_HALF, WGSL_QUANTIZED],
	}),
	decodeMultiplyDot: createWGSLFragment({
		name: 'decodeMultiplyDot',
		source: /* wgsl */ `
fn decodeMultiplyDot(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			sum = dotRow(row, lane, shape.source + activation * shape.columns);
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + activation * shape.stride + row);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	decodeGateDot: createWGSLFragment({
		name: 'decodeGateDot',
		source: /* wgsl */ `
fn decodeGateDot(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		let start = shape.source + activation * shape.columns;
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			sumGate = dotRow(row, lane, start);
			sumUp = dotRow(row + shape.rows, lane, start);
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + activation * shape.stride + row] = computeSwiglu(g, u);
		}
	}
}
`,
		uses: [WGSL_PLACE, WGSL_ACTIVATION],
	}),
	multiplyExpertsDot: createWGSLFragment({
		name: 'multiplyExpertsDot',
		source: /* wgsl */ `
fn multiplyExpertsDot(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let blocks = (expert.rows + 7u) / 8u;
	let group = readPlace(dispatch);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < expert.count && row < expert.rows;
	var sum = 0.0;
	if (inside && bindExpert(item)) {
		sum = dotRow(row, lane, expert.source + (item / expert.spread) * expert.sourceStride);
	}
	lanes[local] = sum;
	workgroupBarrier();
	if (inside && lane == 0u) {
		var total = 0.0;
		for (var at = 0u; at < 32u; at += 1u) {
			total = total + lanes[local + at];
		}
		writeExpert(expert.destination + item * expert.destinationStride + row, total);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	multiplyExpertsFast: createWGSLFragment({
		name: 'multiplyExpertsFast',
		source: /* wgsl */ `
fn multiplyExpertsFast(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let blocks = (expert.rows + 7u) / 8u;
	let group = readPlace(dispatch);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < expert.count && row < expert.rows;
	var sum = 0.0;
	if (inside && bindExpert(item)) {
		sum = dotRow(row, lane, expert.source + (item / expert.spread) * expert.sourceStride);
	}
	let total = reduceExpertFast(invocation, dispatch, sum);
	if (inside && lane == 0u) {
		writeExpert(expert.destination + item * expert.destinationStride + row, total);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	expertGateHelpers: createWGSLFragment({
		name: 'expertGateHelpers',
		source: /* wgsl */ `
fn readStateF32(address: u32) -> f32 {
	return bitcast<f32>(state[address]);
}

fn readStateF32Vec4(address: u32) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(state[address]),
		bitcast<f32>(state[address + 1u]),
		bitcast<f32>(state[address + 2u]),
		bitcast<f32>(state[address + 3u]),
	);
}

fn readGateByte(address: u32) -> u32 {
	return readWordByte(gateWeights[address >> 2u], address);
}

fn readGateHalfAligned(address: u32) -> u32 {
	return readWordHalf(gateWeights[address >> 2u], address >> 1u);
}

fn readUpByte(address: u32) -> u32 {
	return readWordByte(upWeights[address >> 2u], address);
}

fn readUpHalfAligned(address: u32) -> u32 {
	return readWordHalf(upWeights[address >> 2u], address >> 1u);
}
`,
		uses: [WGSL_BYTES],
	}),
	expertGateDriver: createWGSLFragment({
		name: 'expertGateDriver',
		source: /* wgsl */ `
var<workgroup> lanesGate: array<f32, 256>;
var<workgroup> lanesUp: array<f32, 256>;

fn expertGateMain(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let blocks = (shape.rows + 7u) / 8u;
	let group = readPlace(dispatch);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < shape.count && row < shape.rows;
	var sums = vec2<f32>(0.0, 0.0);
	if (inside) {
		let chosen = state[shape.routes + item];
		if (chosen < shape.experts) {
			sums = dotGateUp(chosen, row, lane, shape.source + (item / shape.spread) * shape.sourceStride);
		}
	}
	lanesGate[local] = sums.x;
	lanesUp[local] = sums.y;
	workgroupBarrier();
	if (inside && lane == 0u) {
		var g = 0.0;
		var u = 0.0;
		for (var at = 0u; at < 32u; at += 1u) {
			g = g + lanesGate[local + at];
			u = u + lanesUp[local + at];
		}
		state[shape.destination + item * shape.destinationStride + row] = bitcast<u32>(computeSwiglu(g, u));
	}
}
`,
		uses: [WGSL_PLACE, WGSL_ACTIVATION],
	}),
	expertGateFastDriver: createWGSLFragment({
		name: 'expertGateFastDriver',
		source: /* wgsl */ `
fn expertGateFast(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let blocks = (shape.rows + 7u) / 8u;
	let group = readPlace(dispatch);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < shape.count && row < shape.rows;
	var sums = vec2<f32>(0.0, 0.0);
	if (inside) {
		let chosen = state[shape.routes + item];
		if (chosen < shape.experts) {
			sums = dotGateUp(chosen, row, lane, shape.source + (item / shape.spread) * shape.sourceStride);
		}
	}
	let total = reduceGateFast(invocation, dispatch, sums);
	if (inside && lane == 0u) {
		state[shape.destination + item * shape.destinationStride + row] = bitcast<u32>(computeSwiglu(total.x, total.y));
	}
}
`,
		uses: [
			WGSL_PLACE,
			WGSL_ACTIVATION,
			createWGSLReduce({
				name: 'reduceGateFast',
				workgroup: 256,
				width: 32,
				operation: 'sum',
				element: 'vec2f',
				reordered: true,
			}),
		],
	}),
	expertGateF32: createWGSLFragment({
		name: 'expertGateF32',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let gBase = ((shape.gateWeights + chosen * shape.gateSpan) >> 2u) + row * shape.columns;
	let uBase = ((shape.upWeights + chosen * shape.upSpan) >> 2u) + row * shape.columns;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var col = lane; col < shape.columns; col += 32u) {
		let x = readStateF32(start + col);
		sumG = sumG + bitcast<f32>(gateWeights[gBase + col]) * x;
		sumU = sumU + bitcast<f32>(upWeights[uBase + col]) * x;
	}
	return vec2<f32>(sumG, sumU);
}
`,
	}),
	expertGateBF16: createWGSLFragment({
		name: 'expertGateBF16',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let gBase = shape.gateWeights + chosen * shape.gateSpan + 2u * row * shape.columns;
	let uBase = shape.upWeights + chosen * shape.upSpan + 2u * row * shape.columns;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var col = lane; col < shape.columns; col += 32u) {
		let x = readStateF32(start + col);
		sumG = sumG + widenBFloat(readGateHalfAligned(gBase + 2u * col)) * x;
		sumU = sumU + widenBFloat(readUpHalfAligned(uBase + 2u * col)) * x;
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_BFLOAT],
	}),
	expertGateBF16Fast: createWGSLFragment({
		name: 'expertGateBF16Fast',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let pairs = shape.columns >> 1u;
	let gWord = ((shape.gateWeights + chosen * shape.gateSpan) >> 2u) + row * pairs;
	let uWord = ((shape.upWeights + chosen * shape.upSpan) >> 2u) + row * pairs;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var p = lane; p < pairs; p += 32u) {
		let x0 = readStateF32(start + p * 2u);
		let x1 = readStateF32(start + p * 2u + 1u);
		let gw = widenBFloatPair(gateWeights[gWord + p]);
		let uw = widenBFloatPair(upWeights[uWord + p]);
		sumG = sumG + gw.x * x0 + gw.y * x1;
		sumU = sumU + uw.x * x0 + uw.y * x1;
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_BFLOAT],
	}),
	expertGateQ8_0: createWGSLFragment({
		name: 'expertGateQ8_0',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let blocks = shape.columns / 32u;
	let rowBlocks = row * blocks;
	let gByte = shape.gateWeights + chosen * shape.gateSpan + row * shape.columns;
	let gScale = shape.gateScales + chosen * shape.gatePitch;
	let uByte = shape.upWeights + chosen * shape.upSpan + row * shape.columns;
	let uScale = shape.upScales + chosen * shape.upPitch;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var b = 0u; b < blocks; b += 1u) {
		let ga = gScale + 2u * (rowBlocks + b);
		let ua = uScale + 2u * (rowBlocks + b);
		let gs = widenHalf(readWordHalf(gateScales[ga >> 2u], ga >> 1u));
		let us = widenHalf(readWordHalf(upScales[ua >> 2u], ua >> 1u));
		let column = b * 32u + lane;
		let x = readStateF32(start + column);
		sumG = sumG + (f32(signByte(readGateByte(gByte + column))) * gs) * x;
		sumU = sumU + (f32(signByte(readUpByte(uByte + column))) * us) * x;
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_HALF],
	}),
	expertGateQ8_0Fast: createWGSLFragment({
		name: 'expertGateQ8_0Fast',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let blocks = shape.columns / 32u;
	let rowBlocks = row * blocks;
	let gCodes = ((shape.gateWeights + chosen * shape.gateSpan) >> 2u) + row * (shape.columns >> 2u);
	let gScale = shape.gateScales + chosen * shape.gatePitch;
	let uCodes = ((shape.upWeights + chosen * shape.upSpan) >> 2u) + row * (shape.columns >> 2u);
	let uScale = shape.upScales + chosen * shape.upPitch;
	let blockOff = lane >> 3u;
	let colOff = (lane & 7u) * 4u;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var bBase = 0u; bBase < blocks; bBase += 4u) {
		let b = bBase + blockOff;
		if (b < blocks) {
			let wIdx = bBase * 8u + lane;
			let xv = readStateF32Vec4(start + b * 32u + colOff);
			let ga = gScale + 2u * (rowBlocks + b);
			let ua = uScale + 2u * (rowBlocks + b);
			let gp = unpack2x16float(gateScales[ga >> 2u]);
			let up = unpack2x16float(upScales[ua >> 2u]);
			let gs = select(gp.x, gp.y, (ga & 2u) != 0u);
			let us = select(up.x, up.y, (ua & 2u) != 0u);
			sumG = sumG + dot(vec4<f32>(unpackSignedBytes(gateWeights[gCodes + wIdx])), xv) * gs;
			sumU = sumU + dot(vec4<f32>(unpackSignedBytes(upWeights[uCodes + wIdx])), xv) * us;
		}
	}
	return vec2<f32>(sumG, sumU);
}
`,
	}),
	expertGateQ5_0: createWGSLFragment({
		name: 'expertGateQ5_0',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let blocks = shape.columns / 32u;
	let rowBlocks = row * blocks;
	let halfIdx = lane % 16u;
	let gBase = shape.gateWeights + chosen * shape.gateSpan;
	let uBase = shape.upWeights + chosen * shape.upSpan;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var b = 0u; b < blocks; b += 1u) {
		let off = (rowBlocks + b) * 22u;
		let gb = gBase + off;
		let ub = uBase + off;
		let gs = widenHalf(readGateHalfAligned(gb));
		let us = widenHalf(readUpHalfAligned(ub));
		let gf = readGateHalfAligned(gb + 2u) | (readGateHalfAligned(gb + 4u) << 16u);
		let uf = readUpHalfAligned(ub + 2u) | (readUpHalfAligned(ub + 4u) << 16u);
		let gp = readGateByte(gb + 6u + halfIdx);
		let up = readUpByte(ub + 6u + halfIdx);
		var gc: u32;
		var uc: u32;
		if (lane < 16u) {
			gc = (gp & 0xfu) | (((gf >> lane) << 4u) & 0x10u);
			uc = (up & 0xfu) | (((uf >> lane) << 4u) & 0x10u);
		} else {
			gc = (gp >> 4u) | ((gf >> (lane - 4u)) & 0x10u);
			uc = (up >> 4u) | ((uf >> (lane - 4u)) & 0x10u);
		}
		let x = readStateF32(start + b * 32u + lane);
		sumG = sumG + (f32(i32(gc) - 16) * gs) * x;
		sumU = sumU + (f32(i32(uc) - 16) * us) * x;
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_HALF],
	}),
	expertGateQ4_K: createWGSLFragment({
		name: 'expertGateQ4_K',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let sbs = shape.columns / 256u;
	let rowWords = row * sbs * 36u;
	let gWord = ((shape.gateWeights + chosen * shape.gateSpan) >> 2u) + rowWords;
	let uWord = ((shape.upWeights + chosen * shape.upSpan) >> 2u) + rowWords;
	let shiftBits = (lane & 3u) * 8u;
	let laneWord = lane >> 2u;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let gw = gWord + sb * 36u;
		let uw = uWord + sb * 36u;
		let gw0 = gateWeights[gw];
		let gd = widenHalf(gw0 & 0xffffu);
		let gmin = widenHalf(gw0 >> 16u);
		let gw1 = gateWeights[gw + 1u];
		let gw2 = gateWeights[gw + 2u];
		let gw3 = gateWeights[gw + 3u];
		let uw0 = upWeights[uw];
		let ud = widenHalf(uw0 & 0xffffu);
		let umin = widenHalf(uw0 >> 16u);
		let uw1 = upWeights[uw + 1u];
		let uw2 = upWeights[uw + 2u];
		let uw3 = upWeights[uw + 3u];
		let xb = start + sb * 256u + lane;
		for (var run = 0u; run < 4u; run += 1u) {
			let col = xb + run * 64u;
			let x0 = readStateF32(col);
			let x1 = readStateF32(col + 32u);
			let gpm0 = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run);
			let gpm1 = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run + 1u);
			let gp = (gateWeights[gw + 4u + run * 8u + laneWord] >> shiftBits) & 0xffu;
			sumG = sumG + ((gd * f32(gpm0.x)) * f32(gp & 0xfu) - (gmin * f32(gpm0.y))) * x0;
			sumG = sumG + ((gd * f32(gpm1.x)) * f32(gp >> 4u) - (gmin * f32(gpm1.y))) * x1;
			let upm0 = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run);
			let upm1 = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run + 1u);
			let up = (upWeights[uw + 4u + run * 8u + laneWord] >> shiftBits) & 0xffu;
			sumU = sumU + ((ud * f32(upm0.x)) * f32(up & 0xfu) - (umin * f32(upm0.y))) * x0;
			sumU = sumU + ((ud * f32(upm1.x)) * f32(up >> 4u) - (umin * f32(upm1.y))) * x1;
		}
	}
	return vec2<f32>(sumG, sumU);
}
`,
	}),
	expertGateQ4_KFast: createWGSLFragment({
		name: 'expertGateQ4_KFast',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let sbs = shape.columns / 256u;
	let rowWords = row * sbs * 36u;
	let gWord = ((shape.gateWeights + chosen * shape.gateSpan) >> 2u) + rowWords;
	let uWord = ((shape.upWeights + chosen * shape.upSpan) >> 2u) + rowWords;
	let run = lane / 8u;
	let k = lane & 7u;
	let colLow = run * 64u + k * 4u;
	let colHigh = colLow + 32u;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let xb = start + sb * 256u;
		let xl = readStateF32Vec4(xb + colLow);
		let xh = readStateF32Vec4(xb + colHigh);
		let gw = gWord + sb * 36u;
		let gw0 = gateWeights[gw];
		let gd = widenHalf(gw0 & 0xffffu);
		let gmin = widenHalf(gw0 >> 16u);
		let gw1 = gateWeights[gw + 1u];
		let gw2 = gateWeights[gw + 2u];
		let gw3 = gateWeights[gw + 3u];
		let gpmL = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run);
		let gpmH = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run + 1u);
		let gq = gateWeights[gw + 4u + lane];
		let g4l = vec4<f32>(f32(gq & 0xfu), f32((gq >> 8u) & 0xfu), f32((gq >> 16u) & 0xfu), f32((gq >> 24u) & 0xfu));
		let g4h = vec4<f32>(f32((gq >> 4u) & 0xfu), f32((gq >> 12u) & 0xfu), f32((gq >> 20u) & 0xfu), f32((gq >> 28u) & 0xfu));
		sumG = sumG + dot((gd * f32(gpmL.x)) * g4l - vec4<f32>(gmin * f32(gpmL.y)), xl) +
			dot((gd * f32(gpmH.x)) * g4h - vec4<f32>(gmin * f32(gpmH.y)), xh);
		let uw = uWord + sb * 36u;
		let uw0 = upWeights[uw];
		let ud = widenHalf(uw0 & 0xffffu);
		let umin = widenHalf(uw0 >> 16u);
		let uw1 = upWeights[uw + 1u];
		let uw2 = upWeights[uw + 2u];
		let uw3 = upWeights[uw + 3u];
		let upmL = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run);
		let upmH = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run + 1u);
		let uq = upWeights[uw + 4u + lane];
		let u4l = vec4<f32>(f32(uq & 0xfu), f32((uq >> 8u) & 0xfu), f32((uq >> 16u) & 0xfu), f32((uq >> 24u) & 0xfu));
		let u4h = vec4<f32>(f32((uq >> 4u) & 0xfu), f32((uq >> 12u) & 0xfu), f32((uq >> 20u) & 0xfu), f32((uq >> 28u) & 0xfu));
		sumU = sumU + dot((ud * f32(upmL.x)) * u4l - vec4<f32>(umin * f32(upmL.y)), xl) +
			dot((ud * f32(upmH.x)) * u4h - vec4<f32>(umin * f32(upmH.y)), xh);
	}
	return vec2<f32>(sumG, sumU);
}
`,
	}),
	expertGateQ6_K: createWGSLFragment({
		name: 'expertGateQ6_K',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let sbs = shape.columns / 256u;
	let rowBytes = row * sbs * 210u;
	let gBase = shape.gateWeights + chosen * shape.gateSpan + rowBytes;
	let uBase = shape.upWeights + chosen * shape.upSpan + rowBytes;
	let hiShift = lane >> 4u;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let gb = gBase + sb * 210u;
		let ub = uBase + sb * 210u;
		let gd = widenHalf(readGateHalfAligned(gb + 208u));
		let ud = widenHalf(readUpHalfAligned(ub + 208u));
		for (var upper = 0u; upper < 2u; upper += 1u) {
			let xb = start + sb * 256u + upper * 128u + lane;
			let x0 = readStateF32(xb);
			let x1 = readStateF32(xb + 32u);
			let x2 = readStateF32(xb + 64u);
			let x3 = readStateF32(xb + 96u);
			let gql0 = readGateByte(gb + upper * 64u + lane);
			let gql1 = readGateByte(gb + upper * 64u + 32u + lane);
			let gqh = readGateByte(gb + 128u + upper * 32u + lane);
			let gsOff = gb + 192u + upper * 8u + hiShift;
			sumG = sumG + ((gd * f32(signByte(readGateByte(gsOff)))) * f32(i32((gql0 & 0xfu) | ((gqh & 3u) << 4u)) - 32)) * x0;
			sumG = sumG + ((gd * f32(signByte(readGateByte(gsOff + 2u)))) * f32(i32((gql1 & 0xfu) | (((gqh >> 2u) & 3u) << 4u)) - 32)) * x1;
			sumG = sumG + ((gd * f32(signByte(readGateByte(gsOff + 4u)))) * f32(i32((gql0 >> 4u) | (((gqh >> 4u) & 3u) << 4u)) - 32)) * x2;
			sumG = sumG + ((gd * f32(signByte(readGateByte(gsOff + 6u)))) * f32(i32((gql1 >> 4u) | (((gqh >> 6u) & 3u) << 4u)) - 32)) * x3;
			let uql0 = readUpByte(ub + upper * 64u + lane);
			let uql1 = readUpByte(ub + upper * 64u + 32u + lane);
			let uqh = readUpByte(ub + 128u + upper * 32u + lane);
			let usOff = ub + 192u + upper * 8u + hiShift;
			sumU = sumU + ((ud * f32(signByte(readUpByte(usOff)))) * f32(i32((uql0 & 0xfu) | ((uqh & 3u) << 4u)) - 32)) * x0;
			sumU = sumU + ((ud * f32(signByte(readUpByte(usOff + 2u)))) * f32(i32((uql1 & 0xfu) | (((uqh >> 2u) & 3u) << 4u)) - 32)) * x1;
			sumU = sumU + ((ud * f32(signByte(readUpByte(usOff + 4u)))) * f32(i32((uql0 >> 4u) | (((uqh >> 4u) & 3u) << 4u)) - 32)) * x2;
			sumU = sumU + ((ud * f32(signByte(readUpByte(usOff + 6u)))) * f32(i32((uql1 >> 4u) | (((uqh >> 6u) & 3u) << 4u)) - 32)) * x3;
		}
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_HALF],
	}),
	expertGateQ6_KFast: createWGSLFragment({
		name: 'expertGateQ6_KFast',
		source: /* wgsl */ `
fn dotGateUp(chosen: u32, row: u32, lane: u32, start: u32) -> vec2<f32> {
	let sbs = shape.columns / 256u;
	let rowBytes = row * sbs * 210u;
	let gBase = shape.gateWeights + chosen * shape.gateSpan + rowBytes;
	let uBase = shape.upWeights + chosen * shape.upSpan + rowBytes;
	let scShift = (lane >> 4u) * 8u;
	var sumG = 0.0;
	var sumU = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let xb = start + sb * 256u + lane;
		let x0 = readStateF32(xb);
		let x1 = readStateF32(xb + 32u);
		let x2 = readStateF32(xb + 64u);
		let x3 = readStateF32(xb + 96u);
		let x4 = readStateF32(xb + 128u);
		let x5 = readStateF32(xb + 160u);
		let x6 = readStateF32(xb + 192u);
		let x7 = readStateF32(xb + 224u);
		let gb = gBase + sb * 210u;
		let gd = widenHalf(readGateHalfAligned(gb + 208u));
		let ga0 = readGateByte(gb + lane);
		let ga1 = readGateByte(gb + 32u + lane);
		let gb0 = readGateByte(gb + 64u + lane);
		let gb1 = readGateByte(gb + 96u + lane);
		let gqh0 = readGateByte(gb + 128u + lane);
		let gqh1 = readGateByte(gb + 160u + lane);
		sumG = sumG + gd * (
			f32(signByte((readGateHalfAligned(gb + 192u) >> scShift) & 0xffu)) * f32(i32((ga0 & 0xfu) | ((gqh0 & 3u) << 4u)) - 32) * x0 +
			f32(signByte((readGateHalfAligned(gb + 194u) >> scShift) & 0xffu)) * f32(i32((ga1 & 0xfu) | (((gqh0 >> 2u) & 3u) << 4u)) - 32) * x1 +
			f32(signByte((readGateHalfAligned(gb + 196u) >> scShift) & 0xffu)) * f32(i32((ga0 >> 4u) | (((gqh0 >> 4u) & 3u) << 4u)) - 32) * x2 +
			f32(signByte((readGateHalfAligned(gb + 198u) >> scShift) & 0xffu)) * f32(i32((ga1 >> 4u) | (((gqh0 >> 6u) & 3u) << 4u)) - 32) * x3 +
			f32(signByte((readGateHalfAligned(gb + 200u) >> scShift) & 0xffu)) * f32(i32((gb0 & 0xfu) | ((gqh1 & 3u) << 4u)) - 32) * x4 +
			f32(signByte((readGateHalfAligned(gb + 202u) >> scShift) & 0xffu)) * f32(i32((gb1 & 0xfu) | (((gqh1 >> 2u) & 3u) << 4u)) - 32) * x5 +
			f32(signByte((readGateHalfAligned(gb + 204u) >> scShift) & 0xffu)) * f32(i32((gb0 >> 4u) | (((gqh1 >> 4u) & 3u) << 4u)) - 32) * x6 +
			f32(signByte((readGateHalfAligned(gb + 206u) >> scShift) & 0xffu)) * f32(i32((gb1 >> 4u) | (((gqh1 >> 6u) & 3u) << 4u)) - 32) * x7
		);
		let ub = uBase + sb * 210u;
		let ud = widenHalf(readUpHalfAligned(ub + 208u));
		let ua0 = readUpByte(ub + lane);
		let ua1 = readUpByte(ub + 32u + lane);
		let ub0 = readUpByte(ub + 64u + lane);
		let ub1 = readUpByte(ub + 96u + lane);
		let uqh0 = readUpByte(ub + 128u + lane);
		let uqh1 = readUpByte(ub + 160u + lane);
		sumU = sumU + ud * (
			f32(signByte((readUpHalfAligned(ub + 192u) >> scShift) & 0xffu)) * f32(i32((ua0 & 0xfu) | ((uqh0 & 3u) << 4u)) - 32) * x0 +
			f32(signByte((readUpHalfAligned(ub + 194u) >> scShift) & 0xffu)) * f32(i32((ua1 & 0xfu) | (((uqh0 >> 2u) & 3u) << 4u)) - 32) * x1 +
			f32(signByte((readUpHalfAligned(ub + 196u) >> scShift) & 0xffu)) * f32(i32((ua0 >> 4u) | (((uqh0 >> 4u) & 3u) << 4u)) - 32) * x2 +
			f32(signByte((readUpHalfAligned(ub + 198u) >> scShift) & 0xffu)) * f32(i32((ua1 >> 4u) | (((uqh0 >> 6u) & 3u) << 4u)) - 32) * x3 +
			f32(signByte((readUpHalfAligned(ub + 200u) >> scShift) & 0xffu)) * f32(i32((ub0 & 0xfu) | ((uqh1 & 3u) << 4u)) - 32) * x4 +
			f32(signByte((readUpHalfAligned(ub + 202u) >> scShift) & 0xffu)) * f32(i32((ub1 & 0xfu) | (((uqh1 >> 2u) & 3u) << 4u)) - 32) * x5 +
			f32(signByte((readUpHalfAligned(ub + 204u) >> scShift) & 0xffu)) * f32(i32((ub0 >> 4u) | (((uqh1 >> 4u) & 3u) << 4u)) - 32) * x6 +
			f32(signByte((readUpHalfAligned(ub + 206u) >> scShift) & 0xffu)) * f32(i32((ub1 >> 4u) | (((uqh1 >> 6u) & 3u) << 4u)) - 32) * x7
		);
	}
	return vec2<f32>(sumG, sumU);
}
`,
		uses: [WGSL_HALF],
	}),
	routeFusedBody: createWGSLFragment({
		name: 'routeFusedBody',
		source: /* wgsl */ `
var<workgroup> wgLogits: array<f32, 64>;

fn routeFused(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	let baseWord = shape.weights >> 2u;
	for (var block = 0u; block < shape.experts; block += 32u) {
		let e0 = block + slot;
		let e1 = e0 + 8u;
		let e2 = e0 + 16u;
		let e3 = e0 + 24u;
		let live0 = e0 < shape.experts;
		let live1 = e1 < shape.experts;
		let live2 = e2 < shape.experts;
		let live3 = e3 < shape.experts;
		let r0 = baseWord + e0 * shape.columns;
		let r1 = baseWord + e1 * shape.columns;
		let r2 = baseWord + e2 * shape.columns;
		let r3 = baseWord + e3 * shape.columns;
		var sums = vec4<f32>(0.0);
		if (live3) {
			for (var col = lane; col < shape.columns; col += 32u) {
				let x = bitcast<f32>(state[shape.source + col]);
				let w = vec4<f32>(
					bitcast<f32>(weights[r0 + col]),
					bitcast<f32>(weights[r1 + col]),
					bitcast<f32>(weights[r2 + col]),
					bitcast<f32>(weights[r3 + col]),
				);
				sums = sums + w * x;
			}
		} else if (live0) {
			for (var col = lane; col < shape.columns; col += 32u) {
				let x = bitcast<f32>(state[shape.source + col]);
				sums.x = sums.x + bitcast<f32>(weights[r0 + col]) * x;
				if (live1) {
					sums.y = sums.y + bitcast<f32>(weights[r1 + col]) * x;
				}
				if (live2) {
					sums.z = sums.z + bitcast<f32>(weights[r2 + col]) * x;
				}
			}
		}
		let totals = reduceRouterRow(invocation, dispatch, sums);
		if (lane == 0u) {
			if (live0) {
				wgLogits[e0] = totals.x;
				state[shape.logits + e0] = bitcast<u32>(totals.x);
			}
			if (live1) {
				wgLogits[e1] = totals.y;
				state[shape.logits + e1] = bitcast<u32>(totals.y);
			}
			if (live2) {
				wgLogits[e2] = totals.z;
				state[shape.logits + e2] = bitcast<u32>(totals.z);
			}
			if (live3) {
				wgLogits[e3] = totals.w;
				state[shape.logits + e3] = bitcast<u32>(totals.w);
			}
		}
	}
	workgroupBarrier();
	let isExpert = local < shape.experts;
	let logit = select(0.0, wgLogits[select(0u, local, isExpert)], isExpert);
	let laneFault = select(0u, 1u, isExpert && !isFiniteFloat(logit));
	let anyFault = reduceRouterOr(invocation, dispatch, laneFault);
	var expInput = emptyOnlineExp();
	if (isExpert) {
		expInput = pushOnlineExp(expInput, logit);
	}
	let expTotal = reduceRouterExp(invocation, dispatch, expInput);
	let prob = select(bitcast<f32>(0x7fc00000u | (local & 0u)), exp(logit - expTotal.peak) / expTotal.mass, isExpert);
	let sorted = sortRouterPairs(invocation, dispatch, prob, select(0xffffffffu, local, isExpert));
	let isSelected = local < shape.used;
	let validTop = isSelected && sorted.index < shape.experts && isFiniteFloat(sorted.value);
	let chosenExpert = select(local, sorted.index, validTop);
	let chosenProb = select(0.0, sorted.value, validTop);
	let selectedMass = reduceRouterMass(invocation, dispatch, select(0.0, chosenProb, isSelected));
	let bit0 = select(0u, 1u << (chosenExpert & 31u), isSelected && chosenExpert < min(32u, shape.experts));
	let words0 = reduceRouterOr(invocation, dispatch, bit0);
	var words1 = 0u;
	if (shape.experts > 32u) {
		let bit1 = select(
			0u,
			1u << ((chosenExpert - 32u) & 31u),
			isSelected && chosenExpert >= 32u && chosenExpert < shape.experts,
		);
		words1 = reduceRouterOr(invocation, dispatch, bit1);
	}
	if (isSelected) {
		state[shape.routes + local] = chosenExpert;
		let w = select(1.0 / f32(shape.used), chosenProb / selectedMass, selectedMass > 0.0);
		state[shape.weightsOut + local] = bitcast<u32>(w);
	}
	if (local == 0u) {
		state[shape.fault] = state[shape.fault] | anyFault | select(0u, 1u, shape.used > shape.experts);
		state[shape.mask] = words0;
		if (shape.experts > 32u) {
			state[shape.mask + 1u] = words1;
		}
	}
}
`,
		uses: [
			WGSL_FLOAT,
			createWGSLReduce({
				name: 'reduceRouterRow',
				workgroup: 256,
				width: 32,
				operation: 'sum',
				element: 'vec4f',
				reordered: true,
			}),
			createWGSLMonoidReduce({
				name: 'reduceRouterExp',
				workgroup: 256,
				width: 64,
				monoid: 'exp',
			}),
			createWGSLReduce({
				name: 'reduceRouterMass',
				workgroup: 256,
				width: 64,
				operation: 'sum',
				element: 'f32',
				reordered: true,
			}),
			createWGSLReduce({
				name: 'reduceRouterOr',
				workgroup: 256,
				width: 64,
				operation: 'or',
				element: 'u32',
			}),
			createWGSLPairSort({
				name: 'sortRouterPairs',
				workgroup: 256,
				width: 64,
				order: 'descending',
				element: 'f32',
			}),
		],
	}),
	multiplyExperts: createWGSLFragment({
		name: 'multiplyExperts',
		source: /* wgsl */ `
fn multiplyExperts(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let blocks = (expert.rows + 7u) / 8u;
	let group = readPlace(dispatch);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < expert.count && row < expert.rows;
	var sum = 0.0;
	if (inside) {
		if (bindExpert(item)) {
			let start = expert.source + (item / expert.spread) * expert.sourceStride;
			for (var column = lane; column < expert.columns; column += 32u) {
				sum = sum + readWeight(row, column) * bitcast<f32>(state[start + column]);
			}
		}
	}
	lanes[local] = sum;
	workgroupBarrier();
	if (inside && lane == 0u) {
		var total = 0.0;
		for (var at = 0u; at < 32u; at += 1u) {
			total = total + lanes[local + at];
		}
		writeExpert(expert.destination + item * expert.destinationStride + row, total);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	gradientExperts: createWGSLFragment({
		name: 'gradientExperts',
		source: /* wgsl */ `
fn gradientExperts(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let index = readPlace(dispatch) * 64u + local;
	let item = index / expert.columns;
	if (item >= expert.count) {
		return;
	}
	let column = index % expert.columns;
	var total = 0.0;
	if (bindExpert(item)) {
		let start = expert.source + (item / expert.spread) * expert.sourceStride;
		for (var row = 0u; row < expert.rows; row += 1u) {
			total = total + bitcast<f32>(state[start + row]) * readWeight(row, column);
		}
	}
	writeExpert(expert.destination + item * expert.destinationStride + column, total);
}
`,
		uses: [WGSL_PLACE],
	}),
	q80MultiplyTile32: createWGSLFragment({
		name: 'q80MultiplyTile32',
		source: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let kBase = loaderWord * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		var wVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			let scale = readScale(row * chunks + chunk);
			let word = weights[codeOrigin + row * colWords + chunk * 8u + loaderWord];
			wVec = vec4<f32>(unpackSignedBytes(word)) * scale;
		}
		tileWeights32[kBase * 32u + loaderRow] = wVec.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wVec.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wVec.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wVec.w;
		var aVec = vec4<f32>(0.0);
		if (activation < shape.count) {
			aVec = readInputs(shape.source + activation * shape.columns + chunk * 32u + kBase);
		}
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeights32[base + rOff];
			let w1 = tileWeights32[base + rOff + 1u];
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;
var<workgroup> tileScales32: array<f32, 32>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let kBase = loaderWord * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		if (loaderWord == 0u) {
			var scale = 0.0;
			if (row < shape.rows) {
				scale = readScale(row * chunks + chunk);
			}
			tileScales32[loaderRow] = scale;
		}
		var wVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			let word = weights[codeOrigin + row * colWords + chunk * 8u + loaderWord];
			wVec = vec4<f32>(unpackSignedBytes(word));
		}
		var aVec = vec4<f32>(0.0);
		if (activation < shape.count) {
			aVec = readInputs(shape.source + activation * shape.columns + chunk * 32u + kBase);
		}
		let wh = vec4<f16>(wVec);
		tileWeights32[kBase * 32u + loaderRow] = wh.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wh.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wh.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wh.w;
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeights32[base + rOff]);
			let w1 = f32(tileWeights32[base + rOff + 1u]);
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		let sc0 = tileScales32[rOff];
		let sc1 = tileScales32[rOff + 1u];
		s00 = s00 + sc0 * p00;
		s01 = s01 + sc0 * p01;
		s10 = s10 + sc1 * p10;
		s11 = s11 + sc1 * p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
			},
		],
	}),
	q80MultiplyTile: createWGSLFragment({
		name: 'q80MultiplyTile',
		source: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			let scale = readScale(row * chunks + chunk);
			let word = codeOrigin + row * colWords + chunk * 8u + quarter * 2u;
			w0 = vec4<f32>(unpackSignedBytes(weights[word])) * scale;
			w1 = vec4<f32>(unpackSignedBytes(weights[word + 1u])) * scale;
		}
		tileWeights[kBase * 64u + loader] = w0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = w0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = w0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = w0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = w1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = w1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = w1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = w1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + chunk * 32u + kBase;
			a0 = readInputs(src);
			a1 = readInputs(src + 4u);
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial = array<vec4<f32>, 4>();
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(tileInputs[deep], tileInputs[deep + 1u], tileInputs[deep + 2u], tileInputs[deep + 3u]);
			partial[0] = partial[0] + tileWeights[wide] * inputs;
			partial[1] = partial[1] + tileWeights[wide + 1u] * inputs;
			partial[2] = partial[2] + tileWeights[wide + 2u] * inputs;
			partial[3] = partial[3] + tileWeights[wide + 3u] * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;
var<workgroup> tileScales: array<f32, 64>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		if (quarter == 0u) {
			var scale = 0.0;
			if (row < shape.rows) {
				scale = readScale(row * chunks + chunk);
			}
			tileScales[loader] = scale;
		}
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			let word = codeOrigin + row * colWords + chunk * 8u + quarter * 2u;
			w0 = vec4<f32>(unpackSignedBytes(weights[word]));
			w1 = vec4<f32>(unpackSignedBytes(weights[word + 1u]));
		}
		let wh0 = vec4<f16>(w0);
		let wh1 = vec4<f16>(w1);
		tileWeights[kBase * 64u + loader] = wh0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = wh0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = wh0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = wh0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = wh1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = wh1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = wh1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = wh1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + chunk * 32u + kBase;
			a0 = readInputs(src);
			a1 = readInputs(src + 4u);
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial = array<vec4<f32>, 4>();
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(
				tileInputs[deep],
				tileInputs[deep + 1u],
				tileInputs[deep + 2u],
				tileInputs[deep + 3u],
			);
			partial[0] = partial[0] + f32(tileWeights[wide]) * inputs;
			partial[1] = partial[1] + f32(tileWeights[wide + 1u]) * inputs;
			partial[2] = partial[2] + f32(tileWeights[wide + 2u]) * inputs;
			partial[3] = partial[3] + f32(tileWeights[wide + 3u]) * inputs;
		}
		let rScale = rowGroup * 4u;
		sums[0] = sums[0] + tileScales[rScale] * partial[0];
		sums[1] = sums[1] + tileScales[rScale + 1u] * partial[1];
		sums[2] = sums[2] + tileScales[rScale + 2u] * partial[2];
		sums[3] = sums[3] + tileScales[rScale + 3u] * partial[3];
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
			},
		],
	}),
	transposeTile32: createWGSLFragment({
		name: 'transposeTile32',
		source: /* wgsl */ `
var<workgroup> tileWeightsT: array<f32, 1056>;
var<workgroup> tileDyT: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let idx32 = local % 32u;
	let stepBase = local / 32u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wCol = colBase + idx32;
		let dyRow = kRowBase + idx32;
		let wColIn = wCol < shape.columns;
		let dyRowIn = dyRow < shape.rows;
		for (var step = 0u; step < 4u; step += 1u) {
			let k = stepBase + step * 8u;
			let wRow = kRowBase + k;
			var w = 0.0;
			if (wRow < shape.rows && wColIn) {
				w = readWeight(wRow, wCol);
			}
			tileWeightsT[k * 33u + idx32] = w;
			let a = stepBase + step * 8u;
			let activation = actBase + a;
			var dy = 0.0;
			if (activation < shape.count && dyRowIn) {
				dy = state[shape.source + activation * shape.sourceStride + dyRow];
			}
			tileDyT[idx32 * 33u + a] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let c0Off = colGroup;
		let c1Off = colGroup + 16u;
		let a0Off = actGroup;
		let a1Off = actGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let w0 = tileWeightsT[base + c0Off];
			let w1 = tileWeightsT[base + c1Off];
			let d0 = tileDyT[base + a0Off];
			let d1 = tileDyT[base + a1Off];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup;
	let c1 = c0 + 16u;
	let a0 = actBase + actGroup;
	let a1 = a0 + 16u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			if (c0 < shape.columns) { let dst = shape.destination + a0 * shape.destinationStride + c0; state[dst] = state[dst] + s00; }
			if (c1 < shape.columns) { let dst = shape.destination + a0 * shape.destinationStride + c1; state[dst] = state[dst] + s10; }
		}
		if (a1 < shape.count) {
			if (c0 < shape.columns) { let dst = shape.destination + a1 * shape.destinationStride + c0; state[dst] = state[dst] + s01; }
			if (c1 < shape.columns) { let dst = shape.destination + a1 * shape.destinationStride + c1; state[dst] = state[dst] + s11; }
		}
	} else {
		if (a0 < shape.count) {
			if (c0 < shape.columns) { state[shape.destination + a0 * shape.destinationStride + c0] = s00; }
			if (c1 < shape.columns) { state[shape.destination + a0 * shape.destinationStride + c1] = s10; }
		}
		if (a1 < shape.count) {
			if (c0 < shape.columns) { state[shape.destination + a1 * shape.destinationStride + c0] = s01; }
			if (c1 < shape.columns) { state[shape.destination + a1 * shape.destinationStride + c1] = s11; }
		}
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeightsT: array<f16, 1056>;
var<workgroup> tileDyT: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let idx32 = local % 32u;
	let stepBase = local / 32u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wCol = colBase + idx32;
		let dyRow = kRowBase + idx32;
		let wColIn = wCol < shape.columns;
		let dyRowIn = dyRow < shape.rows;
		for (var step = 0u; step < 4u; step += 1u) {
			let k = stepBase + step * 8u;
			let wRow = kRowBase + k;
			var w = 0.0;
			if (wRow < shape.rows && wColIn) {
				w = readWeight(wRow, wCol);
			}
			tileWeightsT[k * 33u + idx32] = f16(clampHalf(w));
			let a = stepBase + step * 8u;
			let activation = actBase + a;
			var dy = 0.0;
			if (activation < shape.count && dyRowIn) {
				dy = state[shape.source + activation * shape.sourceStride + dyRow];
			}
			tileDyT[idx32 * 33u + a] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let c0Off = colGroup;
		let c1Off = colGroup + 16u;
		let a0Off = actGroup;
		let a1Off = actGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let w0 = f32(tileWeightsT[base + c0Off]);
			let w1 = f32(tileWeightsT[base + c1Off]);
			let d0 = tileDyT[base + a0Off];
			let d1 = tileDyT[base + a1Off];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup;
	let c1 = c0 + 16u;
	let a0 = actBase + actGroup;
	let a1 = a0 + 16u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			if (c0 < shape.columns) { let dst = shape.destination + a0 * shape.destinationStride + c0; state[dst] = state[dst] + s00; }
			if (c1 < shape.columns) { let dst = shape.destination + a0 * shape.destinationStride + c1; state[dst] = state[dst] + s10; }
		}
		if (a1 < shape.count) {
			if (c0 < shape.columns) { let dst = shape.destination + a1 * shape.destinationStride + c0; state[dst] = state[dst] + s01; }
			if (c1 < shape.columns) { let dst = shape.destination + a1 * shape.destinationStride + c1; state[dst] = state[dst] + s11; }
		}
	} else {
		if (a0 < shape.count) {
			if (c0 < shape.columns) { state[shape.destination + a0 * shape.destinationStride + c0] = s00; }
			if (c1 < shape.columns) { state[shape.destination + a0 * shape.destinationStride + c1] = s10; }
		}
		if (a1 < shape.count) {
			if (c0 < shape.columns) { state[shape.destination + a1 * shape.destinationStride + c0] = s01; }
			if (c1 < shape.columns) { state[shape.destination + a1 * shape.destinationStride + c1] = s11; }
		}
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	transposeTile: createWGSLFragment({
		name: 'transposeTile',
		source: /* wgsl */ `
var<workgroup> tileWeightsT64: array<f32, 1040>;
var<workgroup> tileDyT64: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let wCol64 = local % 64u;
	let wKBase = local / 64u;
	let dK16 = local % 16u;
	let dActBase = local / 16u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 15u) / 16u;
	let wCol = colBase + wCol64;
	let wColIn = wCol < shape.columns;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 16u;
		let dyRow = kRowBase + dK16;
		let dyRowIn = dyRow < shape.rows;
		for (var step = 0u; step < 4u; step += 1u) {
			let k = wKBase + step * 4u;
			let wRow = kRowBase + k;
			var w = 0.0;
			if (wRow < shape.rows && wColIn) {
				w = readWeight(wRow, wCol);
			}
			tileWeightsT64[k * 65u + wCol64] = w;
			let a = dActBase + step * 16u;
			let activation = actBase + a;
			var dy = 0.0;
			if (activation < shape.count && dyRowIn) {
				dy = state[shape.source + activation * shape.sourceStride + dyRow];
			}
			tileDyT64[dK16 * 66u + a] = dy;
		}
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let wBase = lane * 65u;
			let w = vec4<f32>(
				tileWeightsT64[wBase + colGroup],
				tileWeightsT64[wBase + colGroup + 16u],
				tileWeightsT64[wBase + colGroup + 32u],
				tileWeightsT64[wBase + colGroup + 48u],
			);
			let dBase = lane * 66u;
			let d0 = tileDyT64[dBase + actGroup];
			let d1 = tileDyT64[dBase + actGroup + 16u];
			let d2 = tileDyT64[dBase + actGroup + 32u];
			let d3 = tileDyT64[dBase + actGroup + 48u];
			s0 = s0 + w * d0;
			s1 = s1 + w * d1;
			s2 = s2 + w * d2;
			s3 = s3 + w * d3;
		}
		workgroupBarrier();
	}
	let c0 = colBase + colGroup;
	let c1 = c0 + 16u;
	let c2 = c0 + 32u;
	let c3 = c0 + 48u;
	let a0 = actBase + actGroup;
	let a1 = a0 + 16u;
	let a2 = a0 + 32u;
	let a3 = a0 + 48u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			let base = shape.destination + a0 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s0.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s0.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s0.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s0.w; }
		}
		if (a1 < shape.count) {
			let base = shape.destination + a1 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s1.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s1.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s1.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s1.w; }
		}
		if (a2 < shape.count) {
			let base = shape.destination + a2 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s2.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s2.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s2.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s2.w; }
		}
		if (a3 < shape.count) {
			let base = shape.destination + a3 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s3.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s3.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s3.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s3.w; }
		}
	} else {
		if (a0 < shape.count) {
			let base = shape.destination + a0 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s0.x; }
			if (c1 < shape.columns) { state[base + c1] = s0.y; }
			if (c2 < shape.columns) { state[base + c2] = s0.z; }
			if (c3 < shape.columns) { state[base + c3] = s0.w; }
		}
		if (a1 < shape.count) {
			let base = shape.destination + a1 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s1.x; }
			if (c1 < shape.columns) { state[base + c1] = s1.y; }
			if (c2 < shape.columns) { state[base + c2] = s1.z; }
			if (c3 < shape.columns) { state[base + c3] = s1.w; }
		}
		if (a2 < shape.count) {
			let base = shape.destination + a2 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s2.x; }
			if (c1 < shape.columns) { state[base + c1] = s2.y; }
			if (c2 < shape.columns) { state[base + c2] = s2.z; }
			if (c3 < shape.columns) { state[base + c3] = s2.w; }
		}
		if (a3 < shape.count) {
			let base = shape.destination + a3 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s3.x; }
			if (c1 < shape.columns) { state[base + c1] = s3.y; }
			if (c2 < shape.columns) { state[base + c2] = s3.z; }
			if (c3 < shape.columns) { state[base + c3] = s3.w; }
		}
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeightsT64: array<f16, 1040>;
var<workgroup> tileDyT64: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let wCol64 = local % 64u;
	let wKBase = local / 64u;
	let dK16 = local % 16u;
	let dActBase = local / 16u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 15u) / 16u;
	let wCol = colBase + wCol64;
	let wColIn = wCol < shape.columns;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 16u;
		let dyRow = kRowBase + dK16;
		let dyRowIn = dyRow < shape.rows;
		for (var step = 0u; step < 4u; step += 1u) {
			let k = wKBase + step * 4u;
			let wRow = kRowBase + k;
			var w = 0.0;
			if (wRow < shape.rows && wColIn) {
				w = readWeight(wRow, wCol);
			}
			tileWeightsT64[k * 65u + wCol64] = f16(clampHalf(w));
			let a = dActBase + step * 16u;
			let activation = actBase + a;
			var dy = 0.0;
			if (activation < shape.count && dyRowIn) {
				dy = state[shape.source + activation * shape.sourceStride + dyRow];
			}
			tileDyT64[dK16 * 66u + a] = dy;
		}
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let wBase = lane * 65u;
			let w = vec4<f32>(
				f32(tileWeightsT64[wBase + colGroup]),
				f32(tileWeightsT64[wBase + colGroup + 16u]),
				f32(tileWeightsT64[wBase + colGroup + 32u]),
				f32(tileWeightsT64[wBase + colGroup + 48u]),
			);
			let dBase = lane * 66u;
			let d0 = tileDyT64[dBase + actGroup];
			let d1 = tileDyT64[dBase + actGroup + 16u];
			let d2 = tileDyT64[dBase + actGroup + 32u];
			let d3 = tileDyT64[dBase + actGroup + 48u];
			s0 = s0 + w * d0;
			s1 = s1 + w * d1;
			s2 = s2 + w * d2;
			s3 = s3 + w * d3;
		}
		workgroupBarrier();
	}
	let c0 = colBase + colGroup;
	let c1 = c0 + 16u;
	let c2 = c0 + 32u;
	let c3 = c0 + 48u;
	let a0 = actBase + actGroup;
	let a1 = a0 + 16u;
	let a2 = a0 + 32u;
	let a3 = a0 + 48u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			let base = shape.destination + a0 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s0.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s0.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s0.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s0.w; }
		}
		if (a1 < shape.count) {
			let base = shape.destination + a1 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s1.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s1.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s1.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s1.w; }
		}
		if (a2 < shape.count) {
			let base = shape.destination + a2 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s2.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s2.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s2.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s2.w; }
		}
		if (a3 < shape.count) {
			let base = shape.destination + a3 * shape.destinationStride;
			if (c0 < shape.columns) { let d = base + c0; state[d] = state[d] + s3.x; }
			if (c1 < shape.columns) { let d = base + c1; state[d] = state[d] + s3.y; }
			if (c2 < shape.columns) { let d = base + c2; state[d] = state[d] + s3.z; }
			if (c3 < shape.columns) { let d = base + c3; state[d] = state[d] + s3.w; }
		}
	} else {
		if (a0 < shape.count) {
			let base = shape.destination + a0 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s0.x; }
			if (c1 < shape.columns) { state[base + c1] = s0.y; }
			if (c2 < shape.columns) { state[base + c2] = s0.z; }
			if (c3 < shape.columns) { state[base + c3] = s0.w; }
		}
		if (a1 < shape.count) {
			let base = shape.destination + a1 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s1.x; }
			if (c1 < shape.columns) { state[base + c1] = s1.y; }
			if (c2 < shape.columns) { state[base + c2] = s1.z; }
			if (c3 < shape.columns) { state[base + c3] = s1.w; }
		}
		if (a2 < shape.count) {
			let base = shape.destination + a2 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s2.x; }
			if (c1 < shape.columns) { state[base + c1] = s2.y; }
			if (c2 < shape.columns) { state[base + c2] = s2.z; }
			if (c3 < shape.columns) { state[base + c3] = s2.w; }
		}
		if (a3 < shape.count) {
			let base = shape.destination + a3 * shape.destinationStride;
			if (c0 < shape.columns) { state[base + c0] = s3.x; }
			if (c1 < shape.columns) { state[base + c1] = s3.y; }
			if (c2 < shape.columns) { state[base + c2] = s3.z; }
			if (c3 < shape.columns) { state[base + c3] = s3.w; }
		}
	}
}
`,
			},
		],
		uses: [WGSL_FLOAT],
	}),
	q80TransposeTile32: createWGSLFragment({
		name: 'q80TransposeTile32',
		source: /* wgsl */ `
var<workgroup> tileWeightsT: array<f32, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	let colBlocks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	let blockCol = dispatch.workgroup_id.x;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wRow = kRowBase + loaderRow;
		var wVec = vec4<f32>(0.0);
		if (wRow < shape.rows && colBase < shape.columns) {
			let scale = readScale(wRow * colBlocks + blockCol);
			let word = weights[codeOrigin + wRow * colWords + blockCol * 8u + loaderWord];
			wVec = vec4<f32>(unpackSignedBytes(word)) * scale;
		}
		let wAt = loaderRow * 32u + loaderWord * 4u;
		tileWeightsT[wAt] = wVec.x;
		tileWeightsT[wAt + 1u] = wVec.y;
		tileWeightsT[wAt + 2u] = wVec.z;
		tileWeightsT[wAt + 3u] = wVec.w;
		let activation = actBase + loaderRow;
		let kBase = loaderWord * 4u;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = kBase + part;
			let row = kRowBase + k;
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[k * 32u + loaderRow] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeightsT[base + cOff];
			let w1 = tileWeightsT[base + cOff + 1u];
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
		variants: [
			{
				extensions: ['f16'],
				source: /* wgsl */ `
var<workgroup> tileWeightsT: array<f16, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;
var<workgroup> tileScalesT: array<f32, 32>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	let colBlocks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	let blockCol = dispatch.workgroup_id.x;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wRow = kRowBase + loaderRow;
		if (loaderWord == 0u) {
			var scale = 0.0;
			if (wRow < shape.rows && colBase < shape.columns) {
				scale = readScale(wRow * colBlocks + blockCol);
			}
			tileScalesT[loaderRow] = scale;
		}
		var wVec = vec4<f32>(0.0);
		if (wRow < shape.rows && colBase < shape.columns) {
			let word = weights[codeOrigin + wRow * colWords + blockCol * 8u + loaderWord];
			wVec = vec4<f32>(unpackSignedBytes(word));
		}
		let wHalf = vec4<f16>(wVec);
		let wAt = loaderRow * 32u + loaderWord * 4u;
		tileWeightsT[wAt] = wHalf.x;
		tileWeightsT[wAt + 1u] = wHalf.y;
		tileWeightsT[wAt + 2u] = wHalf.z;
		tileWeightsT[wAt + 3u] = wHalf.w;
		let activation = actBase + loaderRow;
		let kBase = loaderWord * 4u;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = kBase + part;
			let row = kRowBase + k;
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[k * 32u + loaderRow] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let sc = tileScalesT[lane];
			let w0 = f32(tileWeightsT[base + cOff]) * sc;
			let w1 = f32(tileWeightsT[base + cOff + 1u]) * sc;
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
			},
		],
		uses: [WGSL_BYTES],
	}),
	attention: createWGSLFragment({
		name: 'attention',
		source: /* wgsl */ `
var<workgroup> masses: array<f32, 64>;

fn readScore(query: u32, key: u32) -> f32 {
	var sum = 0.0;
	for (var lane = 0u; lane < shape.width; lane += 1u) {
		sum = sum + state[query + lane] * state[key + lane];
	}
	return sum * bitcast<f32>(shape.scale);
}
`,
	}),
	attentionSlot: createWGSLFragment({
		name: 'attentionSlot',
		source: /* wgsl */ `
var<workgroup> masses: array<f32, 64>;

fn readScoreSlot(query: u32, key: u32) -> f32 {
	var sum = 0.0;
	for (var lane = 0u; lane < shape.width; lane += 1u) {
		sum = sum + state[query + lane] * cache[key + lane];
	}
	return sum * bitcast<f32>(shape.scale);
}
`,
	}),
	attentionSlotF16: createWGSLFragment({
		name: 'attentionSlotF16',
		source: /* wgsl */ `
var<workgroup> masses: array<f32, 64>;

fn readScoreSlotF16(query: u32, key: u32) -> f32 {
	var sum = 0.0;
	let pairs = shape.width >> 1u;
	for (var pair = 0u; pair < pairs; pair += 1u) {
		let k = unpack2x16float(cache[key + pair]);
		let qOff = query + pair * 2u;
		sum = sum + state[qOff] * k.x + state[qOff + 1u] * k.y;
	}
	return sum * bitcast<f32>(shape.scale);
}
`,
	}),
	q80BatchTile: createWGSLFragment({
		name: 'q80BatchTile',
		source: /* wgsl */ `
var<workgroup> actTile: array<vec4<f32>, 256>;

fn loadActTile(local: u32, srcBase: u32, batch: u32, bBase: u32) {
	let act = local >> 5u;
	let lane = local & 31u;
	let col = bBase * 32u + lane * 4u;
	var v = vec4<f32>(0.0);
	if (act < batch && col < shape.columns) {
		let off = srcBase + act * shape.columns + col;
		v = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
	}
	actTile[act * 32u + lane] = v;
}

fn readActTileVec4(act: u32, lane: u32) -> vec4<f32> {
	return actTile[act * 32u + lane];
}
`,
	}),
	bf16BatchTile: createWGSLFragment({
		name: 'bf16BatchTile',
		source: /* wgsl */ `
var<workgroup> actTileBF16: array<vec2<f32>, 512>;

fn loadActTileBF16(local: u32, srcBase: u32, batch: u32, pairBase: u32, pairs: u32) {
	let act = local >> 5u;
	let lane = local & 31u;
	let p0 = pairBase + lane;
	let p1 = p0 + 32u;
	var v0 = vec2<f32>(0.0);
	var v1 = vec2<f32>(0.0);
	if (act < batch) {
		let rowSrc = srcBase + act * shape.columns;
		if (p0 < pairs) {
			let o0 = rowSrc + p0 * 2u;
			v0 = vec2<f32>(state[o0], state[o0 + 1u]);
		}
		if (p1 < pairs) {
			let o1 = rowSrc + p1 * 2u;
			v1 = vec2<f32>(state[o1], state[o1 + 1u]);
		}
	}
	actTileBF16[act * 64u + lane] = v0;
	actTileBF16[act * 64u + 32u + lane] = v1;
}
`,
	}),
	q4kBatchTile: createWGSLFragment({
		name: 'q4kBatchTile',
		source: /* wgsl */ `
var<workgroup> actTile256: array<vec4<f32>, 512>;

fn loadActTile256(local: u32, srcBase: u32, batch: u32, sb: u32) {
	let act = local >> 5u;
	let lane = local & 31u;
	var v0 = vec4<f32>(0.0);
	var v1 = vec4<f32>(0.0);
	if (act < batch) {
		let base = srcBase + act * shape.columns + sb * 256u + lane * 4u;
		v0 = vec4<f32>(state[base], state[base + 1u], state[base + 2u], state[base + 3u]);
		let base1 = base + 128u;
		v1 = vec4<f32>(state[base1], state[base1 + 1u], state[base1 + 2u], state[base1 + 3u]);
	}
	actTile256[act * 64u + lane] = v0;
	actTile256[act * 64u + 32u + lane] = v1;
}
`,
	}),
	q6kBatchTile: createWGSLFragment({
		name: 'q6kBatchTile',
		source: /* wgsl */ `
var<workgroup> actTile256F: array<f32, 2048>;

fn loadActTile256F(local: u32, srcBase: u32, batch: u32, sb: u32) {
	let act = local >> 5u;
	let lane = local & 31u;
	let dst = act * 256u + lane;
	if (act < batch) {
		let src = srcBase + act * shape.columns + sb * 256u + lane;
		actTile256F[dst] = state[src];
		actTile256F[dst + 32u] = state[src + 32u];
		actTile256F[dst + 64u] = state[src + 64u];
		actTile256F[dst + 96u] = state[src + 96u];
		actTile256F[dst + 128u] = state[src + 128u];
		actTile256F[dst + 160u] = state[src + 160u];
		actTile256F[dst + 192u] = state[src + 192u];
		actTile256F[dst + 224u] = state[src + 224u];
	} else {
		actTile256F[dst] = 0.0;
		actTile256F[dst + 32u] = 0.0;
		actTile256F[dst + 64u] = 0.0;
		actTile256F[dst + 96u] = 0.0;
		actTile256F[dst + 128u] = 0.0;
		actTile256F[dst + 160u] = 0.0;
		actTile256F[dst + 192u] = 0.0;
		actTile256F[dst + 224u] = 0.0;
	}
}
`,
	}),
	recurTile: createWGSLFragment({
		name: 'recurTile',
		source: /* wgsl */ `
var<workgroup> sTile: array<f32, 2048>;
var<workgroup> kTile: array<f32, 128>;
var<workgroup> qTile: array<f32, 128>;
var<workgroup> p4: array<f32, 64>;
`,
	}),
	selection: createWGSLFragment({
		name: 'selection',
		source: /* wgsl */ `
var<workgroup> bestVals: array<f32, 64>;
var<workgroup> bestIds: array<u32, 64>;
var<workgroup> candVals: array<f32, 64>;
var<workgroup> candIds: array<u32, 64>;
var<workgroup> anyBetter: atomic<u32>;

fn isBetter(valA: f32, idA: u32, valB: f32, idB: u32) -> bool {
	if (idB == 0xffffffffu) {
		return idA != 0xffffffffu;
	}
	if (idA == 0xffffffffu) {
		return false;
	}
	if (valA != valB) {
		return valA > valB;
	}
	return idA < idB;
}
`,
	}),
	outerTiles: createWGSLFragment({
		name: 'outerTiles',
		source: /* wgsl */ `
var<workgroup> tileLeft: array<f32, 1056>;
var<workgroup> tileRight: array<f32, 1056>;
`,
	}),
	outerTile64: createWGSLFragment({
		name: 'outerTile64',
		source: /* wgsl */ `
var<workgroup> tileLeft64: array<vec4<f32>, 272>;
var<workgroup> tileRight64: array<vec4<f32>, 272>;
`,
	}),
	outerTile128: createWGSLFragment({
		name: 'outerTile128',
		source: /* wgsl */ `
var<workgroup> tileLeft128: array<vec4<f32>, 528>;
var<workgroup> tileRight128: array<vec4<f32>, 272>;
`,
	}),
	routing: createWGSLFragment({
		name: 'routing',
		source: /* wgsl */ `
fn readLogit(row: u32, expert: u32) -> f32 {
	return bitcast<f32>(state[row + expert]);
}

fn follows(probability: f32, expert: u32, bound: f32, last: u32) -> bool {
	return probability < bound || (probability == bound && expert > last);
}
`,
		uses: [WGSL_FLOAT],
	}),
	scanCounts: createWGSLScan({
		name: 'scanCounts',
		workgroup: 64,
		element: 'u32',
		exclusive: false,
	}),
	sumRow: createWGSLReduce({
		name: 'sumRow',
		workgroup: 64,
		operation: 'sum',
		element: 'f32',
		reordered: false,
	}),
	sumRowFast: createWGSLReduce({
		name: 'sumRowFast',
		workgroup: 64,
		operation: 'sum',
		element: 'f32',
		reordered: true,
	}),
	peakBlock32: createWGSLReduce({
		name: 'peakBlock32',
		workgroup: 64,
		width: 32,
		operation: 'max',
		element: 'f32',
		reordered: true,
	}),
	loraProjectShared: createWGSLFragment({
		name: 'loraProjectShared',
		source: /* wgsl */ `
var<workgroup> xTile: array<f32, 256>;
`,
	}),
	q8SlotShared: createWGSLFragment({
		name: 'q8SlotShared',
		source: /* wgsl */ `
var<workgroup> q8Bytes: array<u32, 64>;
var<workgroup> q8Scales: array<u32, 2>;
`,
		uses: [WGSL_PLACE],
	}),
	peakRow: createWGSLReduce({
		name: 'peakRow',
		workgroup: 64,
		operation: 'max',
		element: 'f32',
		reordered: false,
	}),
	argMaxSelect: createWGSLArgReduce({
		name: 'argMaxSelect',
		workgroup: 64,
		operation: 'max',
		element: 'f32',
	}),
	expertBuckets: createWGSLFragment({
		name: 'expertBuckets',
		source: /* wgsl */ `
var<workgroup> wCounts: array<atomic<u32>, 256>;
var<workgroup> wCursors: array<atomic<u32>, 256>;

fn bucketExperts(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	atomicStore(&wCounts[local], 0u);
	atomicStore(&wCursors[local], 0u);
	workgroupBarrier();
	for (var i = local; i < shape.items; i += 256u) {
		let e = state[shape.routes + i];
		if (e < shape.experts && e < 256u) {
			atomicAdd(&wCounts[e], 1u);
		}
	}
	workgroupBarrier();
	let itemsBase = 4u + shape.maxTiles * 3u;
	if (local == 0u) {
		var off = 0u;
		var tIdx = 0u;
		let experts = min(shape.experts, 256u);
		for (var e = 0u; e < experts; e += 1u) {
			let c = atomicLoad(&wCounts[e]);
			atomicStore(&wCursors[e], off);
			var rem = c;
			var cur = off;
			while (rem > 0u && tIdx < shape.maxTiles) {
				let take = min(shape.tileM, rem);
				buckets[4u + tIdx * 3u] = e;
				buckets[4u + tIdx * 3u + 1u] = cur;
				buckets[4u + tIdx * 3u + 2u] = take;
				cur += take;
				rem -= take;
				tIdx += 1u;
			}
			off += c;
		}
		buckets[0u] = tIdx;
		buckets[1u] = itemsBase;
		buckets[2u] = 0u;
		buckets[3u] = 0u;
		for (var k = tIdx; k < shape.maxTiles; k += 1u) {
			buckets[4u + k * 3u + 2u] = 0u;
		}
	}
	workgroupBarrier();
	for (var i = local; i < shape.items; i += 256u) {
		let e = state[shape.routes + i];
		if (e < shape.experts && e < 256u) {
			let pos = atomicAdd(&wCursors[e], 1u);
			buckets[itemsBase + pos] = i;
		}
	}
}
`,
	}),
	expertTile32Q4_K: createWGSLFragment({
		name: 'expertTile32Q4_K',
		source: /* wgsl */ `
var<workgroup> tItems: array<u32, 32>;
var<workgroup> tSrcRows: array<u32, 32>;
var<workgroup> sbD: array<f32, 32>;
var<workgroup> sbDm: array<f32, 32>;
var<workgroup> sbW1: array<u32, 32>;
var<workgroup> sbW2: array<u32, 32>;
var<workgroup> sbW3: array<u32, 32>;
var<workgroup> tW: array<vec4<f32>, 288>;
var<workgroup> tA: array<vec4<f32>, 288>;

fn expertTile32(invocation: Invocation, dispatch: Dispatch) {
	let tileIdx = dispatch.workgroup_id.y;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let tileLen = buckets[4u + tileIdx * 3u + 2u];
	if (tileLen == 0u) {
		return;
	}
	let chosen = buckets[4u + tileIdx * 3u];
	let tileStart = buckets[4u + tileIdx * 3u + 1u];
	let itemsBase = buckets[1u];
	let local = invocation.local_invocation_index;
	if (local < 32u) {
		var it = 0u;
		var sr = 0u;
		if (local < tileLen) {
			it = buckets[itemsBase + tileStart + local];
			sr = it / expert.spread;
		}
		tItems[local] = it;
		tSrcRows[local] = sr;
	}
	workgroupBarrier();
	let lRow = local >> 3u;
	let lWord = local & 7u;
	let rOff = (local >> 4u) * 2u;
	let tOff = (local & 15u) * 2u;
	let sbs = expert.columns / 256u;
	let expBaseWord = (expert.weights + chosen * expert.span) >> 2u;
	let wRow = rowBase + lRow;
	let wRowValid = wRow < expert.rows;
	let wRowBase = expBaseWord + wRow * sbs * 36u;
	let aValid = lRow < tileLen;
	let aSrcBase = expert.source + tSrcRows[lRow] * expert.sourceStride;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		if (lWord == 0u) {
			var d = 0.0;
			var dm = 0.0;
			var w1 = 0u;
			var w2 = 0u;
			var w3 = 0u;
			if (wRowValid) {
				let sw = wRowBase + sb * 36u;
				let w0 = weights[sw];
				d = widenHalf(w0 & 0xffffu);
				dm = widenHalf(w0 >> 16u);
				w1 = weights[sw + 1u];
				w2 = weights[sw + 2u];
				w3 = weights[sw + 3u];
			}
			sbD[lRow] = d;
			sbDm[lRow] = dm;
			sbW1[lRow] = w1;
			sbW2[lRow] = w2;
			sbW3[lRow] = w3;
		}
		workgroupBarrier();
		let d = sbD[lRow];
		let dm = sbDm[lRow];
		let w1 = sbW1[lRow];
		let w2 = sbW2[lRow];
		let w3 = sbW3[lRow];
		let sw = wRowBase + sb * 36u;
		for (var run = 0u; run < 4u; run += 1u) {
			var wLo = vec4<f32>(0.0);
			var wHi = vec4<f32>(0.0);
			if (wRowValid) {
				let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
				let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
				let q = weights[sw + 4u + run * 8u + lWord];
				let ql = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
				let qh = vec4<f32>(f32((q >> 4u) & 0xfu), f32((q >> 12u) & 0xfu), f32((q >> 20u) & 0xfu), f32((q >> 28u) & 0xfu));
				wLo = (d * f32(pm0.x)) * ql - vec4<f32>(dm * f32(pm0.y));
				wHi = (d * f32(pm1.x)) * qh - vec4<f32>(dm * f32(pm1.y));
			}
			let kCol0 = sb * 256u + run * 64u + lWord * 4u;
			var aLo = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0;
				aLo = vec4<f32>(bitcast<f32>(state[off]), bitcast<f32>(state[off + 1u]), bitcast<f32>(state[off + 2u]), bitcast<f32>(state[off + 3u]));
			}
			tW[lRow * 9u + lWord] = wLo;
			tA[lRow * 9u + lWord] = aLo;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = tW[rOff * 9u + kv];
				let vw1 = tW[(rOff + 1u) * 9u + kv];
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 += dot(vw0, va0);
				s01 += dot(vw0, va1);
				s10 += dot(vw1, va0);
				s11 += dot(vw1, va1);
			}
			workgroupBarrier();
			var aHi = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0 + 32u;
				aHi = vec4<f32>(bitcast<f32>(state[off]), bitcast<f32>(state[off + 1u]), bitcast<f32>(state[off + 2u]), bitcast<f32>(state[off + 3u]));
			}
			tW[lRow * 9u + lWord] = wHi;
			tA[lRow * 9u + lWord] = aHi;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = tW[rOff * 9u + kv];
				let vw1 = tW[(rOff + 1u) * 9u + kv];
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 += dot(vw0, va0);
				s01 += dot(vw0, va1);
				s10 += dot(vw1, va0);
				s11 += dot(vw1, va1);
			}
			workgroupBarrier();
		}
	}
	writeTile32(rowBase + rOff, tOff, tileLen, s00, s01, s10, s11);
}
`,
		uses: [WGSL_HALF],
	}),
	expertTile32Q6_K: createWGSLFragment({
		name: 'expertTile32Q6_K',
		source: /* wgsl */ `
var<workgroup> tItems: array<u32, 32>;
var<workgroup> tSrcRows: array<u32, 32>;
var<workgroup> tW: array<vec4<f32>, 288>;
var<workgroup> tA: array<vec4<f32>, 288>;

fn readHalfWord(address: u32) -> u32 {
	let word = address >> 2u;
	if ((address & 2u) == 0u) {
		return weights[word];
	}
	return (weights[word] >> 16u) | (weights[word + 1u] << 16u);
}

fn decodeQ6_K(ql: u32, qh: u32, low: u32, high: u32, scale: f32) -> vec4<f32> {
	return scale * vec4<f32>(
		f32(i32(((ql >> low) & 0xfu) | (((qh >> high) & 3u) << 4u)) - 32),
		f32(i32(((ql >> (low + 8u)) & 0xfu) | (((qh >> (high + 8u)) & 3u) << 4u)) - 32),
		f32(i32(((ql >> (low + 16u)) & 0xfu) | (((qh >> (high + 16u)) & 3u) << 4u)) - 32),
		f32(i32(((ql >> (low + 24u)) & 0xfu) | (((qh >> (high + 24u)) & 3u) << 4u)) - 32),
	);
}

fn expertTile32(invocation: Invocation, dispatch: Dispatch) {
	let tileIdx = dispatch.workgroup_id.y;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let tileLen = buckets[4u + tileIdx * 3u + 2u];
	if (tileLen == 0u) {
		return;
	}
	let chosen = buckets[4u + tileIdx * 3u];
	let tileStart = buckets[4u + tileIdx * 3u + 1u];
	let itemsBase = buckets[1u];
	let local = invocation.local_invocation_index;
	if (local < 32u) {
		var it = 0u;
		var sr = 0u;
		if (local < tileLen) {
			it = buckets[itemsBase + tileStart + local];
			sr = it / expert.spread;
		}
		tItems[local] = it;
		tSrcRows[local] = sr;
	}
	workgroupBarrier();
	let lRow = local >> 3u;
	let lWord = local & 7u;
	let hiSc = lWord >> 2u;
	let rOff = (local >> 4u) * 2u;
	let tOff = (local & 15u) * 2u;
	let sbs = expert.columns / 256u;
	let expByte = expert.weights + chosen * expert.span;
	let wRow = rowBase + lRow;
	let wRowValid = wRow < expert.rows;
	let rowByte = expByte + wRow * sbs * 210u;
	let aValid = lRow < tileLen;
	let aSrcBase = expert.source + tSrcRows[lRow] * expert.sourceStride;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let st = rowByte + sb * 210u;
		var d = 0.0;
		if (wRowValid) {
			d = widenHalf(readHalfAligned(st + 208u));
		}
		for (var upper = 0u; upper < 2u; upper += 1u) {
			var chunks = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
			if (wRowValid) {
				let ql0 = readHalfWord(st + upper * 64u + lWord * 4u);
				let ql1 = readHalfWord(st + upper * 64u + 32u + lWord * 4u);
				let qh = readHalfWord(st + 128u + upper * 32u + lWord * 4u);
				let scBase = st + 192u + upper * 8u + hiSc;
				chunks[0] = decodeQ6_K(ql0, qh, 0u, 0u, d * f32(signByte(readByte(scBase))));
				chunks[1] = decodeQ6_K(ql1, qh, 0u, 2u, d * f32(signByte(readByte(scBase + 2u))));
				chunks[2] = decodeQ6_K(ql0, qh, 4u, 4u, d * f32(signByte(readByte(scBase + 4u))));
				chunks[3] = decodeQ6_K(ql1, qh, 4u, 6u, d * f32(signByte(readByte(scBase + 6u))));
			}
			let kBase = sb * 256u + upper * 128u + lWord * 4u;
			for (var chunk = 0u; chunk < 4u; chunk += 1u) {
				var a = vec4<f32>(0.0);
				if (aValid) {
					let o = aSrcBase + kBase + chunk * 32u;
					a = vec4<f32>(bitcast<f32>(state[o]), bitcast<f32>(state[o + 1u]), bitcast<f32>(state[o + 2u]), bitcast<f32>(state[o + 3u]));
				}
				tW[lRow * 9u + lWord] = chunks[chunk];
				tA[lRow * 9u + lWord] = a;
				workgroupBarrier();
				for (var kv = 0u; kv < 8u; kv += 1u) {
					let vw0 = tW[rOff * 9u + kv];
					let vw1 = tW[(rOff + 1u) * 9u + kv];
					let va0 = tA[tOff * 9u + kv];
					let va1 = tA[(tOff + 1u) * 9u + kv];
					s00 += dot(vw0, va0);
					s01 += dot(vw0, va1);
					s10 += dot(vw1, va0);
					s11 += dot(vw1, va1);
				}
				workgroupBarrier();
			}
		}
	}
	writeTile32(rowBase + rOff, tOff, tileLen, s00, s01, s10, s11);
}
`,
		uses: [WGSL_HALF],
	}),
	expertTile32Write: createWGSLFragment({
		name: 'expertTile32Write',
		source: /* wgsl */ `
fn writeTile32Cell(row: u32, token: u32, tileLen: u32, value: f32) {
	if (row < expert.rows && token < tileLen) {
		let address = expert.destination + tItems[token] * expert.destinationStride + row;
		state[address] = bitcast<u32>(select(value, bitcast<f32>(state[address]) + value, expert.accumulate == 1u));
	}
}

fn writeTile32(row: u32, token: u32, tileLen: u32, s00: f32, s01: f32, s10: f32, s11: f32) {
	writeTile32Cell(row, token, tileLen, s00);
	writeTile32Cell(row, token + 1u, tileLen, s01);
	writeTile32Cell(row + 1u, token, tileLen, s10);
	writeTile32Cell(row + 1u, token + 1u, tileLen, s11);
}
`,
	}),
	expertGateTile32Q4_K: createWGSLFragment({
		name: 'expertGateTile32Q4_K',
		source: /* wgsl */ `
var<workgroup> tItems: array<u32, 32>;
var<workgroup> tSrcRows: array<u32, 32>;
var<workgroup> gSbD: array<f32, 32>;
var<workgroup> gSbDm: array<f32, 32>;
var<workgroup> gSbW1: array<u32, 32>;
var<workgroup> gSbW2: array<u32, 32>;
var<workgroup> gSbW3: array<u32, 32>;
var<workgroup> uSbD: array<f32, 32>;
var<workgroup> uSbDm: array<f32, 32>;
var<workgroup> uSbW1: array<u32, 32>;
var<workgroup> uSbW2: array<u32, 32>;
var<workgroup> uSbW3: array<u32, 32>;
var<workgroup> tWG: array<vec4<f32>, 288>;
var<workgroup> tWU: array<vec4<f32>, 288>;
var<workgroup> tA: array<vec4<f32>, 288>;

fn decodeQ4_KRun(q: u32, scale: f32, shift: f32, high: u32) -> vec4<f32> {
	let base = high * 4u;
	let nibbles = vec4<f32>(
		f32((q >> base) & 0xfu),
		f32((q >> (base + 8u)) & 0xfu),
		f32((q >> (base + 16u)) & 0xfu),
		f32((q >> (base + 24u)) & 0xfu),
	);
	return scale * nibbles - vec4<f32>(shift);
}

fn writeGateTile32Cell(row: u32, token: u32, tileLen: u32, gate: f32, up: f32) {
	if (row < shape.rows && token < tileLen) {
		state[shape.destination + tItems[token] * shape.destinationStride + row] = bitcast<u32>(computeSwiglu(gate, up));
	}
}

fn expertGateTile32(invocation: Invocation, dispatch: Dispatch) {
	let tileIdx = dispatch.workgroup_id.y;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let tileLen = buckets[4u + tileIdx * 3u + 2u];
	if (tileLen == 0u) {
		return;
	}
	let chosen = buckets[4u + tileIdx * 3u];
	let tileStart = buckets[4u + tileIdx * 3u + 1u];
	let itemsBase = buckets[1u];
	let local = invocation.local_invocation_index;
	if (local < 32u) {
		var it = 0u;
		var sr = 0u;
		if (local < tileLen) {
			it = buckets[itemsBase + tileStart + local];
			sr = it / shape.spread;
		}
		tItems[local] = it;
		tSrcRows[local] = sr;
	}
	workgroupBarrier();
	let lRow = local >> 3u;
	let lWord = local & 7u;
	let rOff = (local >> 4u) * 2u;
	let tOff = (local & 15u) * 2u;
	let sbs = shape.columns / 256u;
	let gExpWord = (shape.gateWeights + chosen * shape.gateSpan) >> 2u;
	let uExpWord = (shape.upWeights + chosen * shape.upSpan) >> 2u;
	let wRow = rowBase + lRow;
	let wRowValid = wRow < shape.rows;
	let gRowBase = gExpWord + wRow * sbs * 36u;
	let uRowBase = uExpWord + wRow * sbs * 36u;
	let aValid = lRow < tileLen;
	let aSrcBase = shape.source + tSrcRows[lRow] * shape.sourceStride;
	var g00 = 0.0;
	var g01 = 0.0;
	var g10 = 0.0;
	var g11 = 0.0;
	var u00 = 0.0;
	var u01 = 0.0;
	var u10 = 0.0;
	var u11 = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		if (lWord == 0u) {
			var gd = 0.0;
			var gdm = 0.0;
			var gw1 = 0u;
			var gw2 = 0u;
			var gw3 = 0u;
			var ud = 0.0;
			var udm = 0.0;
			var uw1 = 0u;
			var uw2 = 0u;
			var uw3 = 0u;
			if (wRowValid) {
				let gsw = gRowBase + sb * 36u;
				let gw0 = gateWeights[gsw];
				gd = widenHalf(gw0 & 0xffffu);
				gdm = widenHalf(gw0 >> 16u);
				gw1 = gateWeights[gsw + 1u];
				gw2 = gateWeights[gsw + 2u];
				gw3 = gateWeights[gsw + 3u];
				let usw = uRowBase + sb * 36u;
				let uw0 = upWeights[usw];
				ud = widenHalf(uw0 & 0xffffu);
				udm = widenHalf(uw0 >> 16u);
				uw1 = upWeights[usw + 1u];
				uw2 = upWeights[usw + 2u];
				uw3 = upWeights[usw + 3u];
			}
			gSbD[lRow] = gd;
			gSbDm[lRow] = gdm;
			gSbW1[lRow] = gw1;
			gSbW2[lRow] = gw2;
			gSbW3[lRow] = gw3;
			uSbD[lRow] = ud;
			uSbDm[lRow] = udm;
			uSbW1[lRow] = uw1;
			uSbW2[lRow] = uw2;
			uSbW3[lRow] = uw3;
		}
		workgroupBarrier();
		let gd = gSbD[lRow];
		let gdm = gSbDm[lRow];
		let gw1 = gSbW1[lRow];
		let gw2 = gSbW2[lRow];
		let gw3 = gSbW3[lRow];
		let ud = uSbD[lRow];
		let udm = uSbDm[lRow];
		let uw1 = uSbW1[lRow];
		let uw2 = uSbW2[lRow];
		let uw3 = uSbW3[lRow];
		let gsw = gRowBase + sb * 36u;
		let usw = uRowBase + sb * 36u;
		for (var run = 0u; run < 4u; run += 1u) {
			var gHalves = array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0));
			var uHalves = array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0));
			if (wRowValid) {
				let gpm0 = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run);
				let gpm1 = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run + 1u);
				let gq = gateWeights[gsw + 4u + run * 8u + lWord];
				gHalves[0] = decodeQ4_KRun(gq, gd * f32(gpm0.x), gdm * f32(gpm0.y), 0u);
				gHalves[1] = decodeQ4_KRun(gq, gd * f32(gpm1.x), gdm * f32(gpm1.y), 1u);
				let upm0 = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run);
				let upm1 = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run + 1u);
				let uq = upWeights[usw + 4u + run * 8u + lWord];
				uHalves[0] = decodeQ4_KRun(uq, ud * f32(upm0.x), udm * f32(upm0.y), 0u);
				uHalves[1] = decodeQ4_KRun(uq, ud * f32(upm1.x), udm * f32(upm1.y), 1u);
			}
			let kCol0 = sb * 256u + run * 64u + lWord * 4u;
			for (var part = 0u; part < 2u; part += 1u) {
				var a = vec4<f32>(0.0);
				if (aValid) {
					let off = aSrcBase + kCol0 + part * 32u;
					a = vec4<f32>(bitcast<f32>(state[off]), bitcast<f32>(state[off + 1u]), bitcast<f32>(state[off + 2u]), bitcast<f32>(state[off + 3u]));
				}
				tA[lRow * 9u + lWord] = a;
				tWG[lRow * 9u + lWord] = gHalves[part];
				tWU[lRow * 9u + lWord] = uHalves[part];
				workgroupBarrier();
				for (var kv = 0u; kv < 8u; kv += 1u) {
					let va0 = tA[tOff * 9u + kv];
					let va1 = tA[(tOff + 1u) * 9u + kv];
					let vg0 = tWG[rOff * 9u + kv];
					let vg1 = tWG[(rOff + 1u) * 9u + kv];
					let vu0 = tWU[rOff * 9u + kv];
					let vu1 = tWU[(rOff + 1u) * 9u + kv];
					g00 += dot(vg0, va0);
					g01 += dot(vg0, va1);
					g10 += dot(vg1, va0);
					g11 += dot(vg1, va1);
					u00 += dot(vu0, va0);
					u01 += dot(vu0, va1);
					u10 += dot(vu1, va0);
					u11 += dot(vu1, va1);
				}
				workgroupBarrier();
			}
		}
	}
	let r0 = rowBase + rOff;
	writeGateTile32Cell(r0, tOff, tileLen, g00, u00);
	writeGateTile32Cell(r0, tOff + 1u, tileLen, g01, u01);
	writeGateTile32Cell(r0 + 1u, tOff, tileLen, g10, u10);
	writeGateTile32Cell(r0 + 1u, tOff + 1u, tileLen, g11, u11);
}
`,
		uses: [WGSL_HALF, WGSL_ACTIVATION],
	}),
	multiplyBitsetMask: createWGSLFragment({
		name: 'multiplyBitsetMask',
		source: /* wgsl */ `
var<workgroup> sharedMask8: u32;

fn loadBitsetMask8(local: u32, wgV0: u32) -> u32 {
	if (local == 0u) {
		let wordIdx = wgV0 >> 5u;
		let bitShift = wgV0 & 31u;
		let lo = bitset[wordIdx] >> bitShift;
		var hi = 0u;
		if (bitShift > 24u) {
			hi = bitset[wordIdx + 1u] << (32u - bitShift);
		}
		sharedMask8 = (lo | hi) & 0xffu;
	}
	return workgroupUniformLoad(&sharedMask8);
}

fn writeDisallowedMask8(local: u32, wgRow0: u32) {
	let row = wgRow0 + local;
	if (local < 8u && row < shape.rows) {
		state[shape.destination + row] = bitcast<f32>(0xff7fffffu);
	}
}
`,
	}),
	multiplyBitsetDot: createWGSLFragment({
		name: 'multiplyBitsetDot',
		source: /* wgsl */ `
fn decodeBitsetDot(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wgRow0 = readPlace(dispatch) * 8u;
	let mask8 = loadBitsetMask8(local, shape.v0 + wgRow0);
	if (mask8 == 0u) {
		writeDisallowedMask8(local, wgRow0);
		return;
	}
	let subRow = local / 32u;
	let row = wgRow0 + subRow;
	let lane = local % 32u;
	let live = row < shape.rows;
	let allowed = live && (((mask8 >> subRow) & 1u) != 0u);
	var sum = 0.0;
	if (allowed) {
		sum = dotRow(row, lane, shape.source);
	}
	let total = reduceRow(invocation, dispatch, sum);
	if (live && lane == 0u) {
		state[shape.destination + row] = select(bitcast<f32>(0xff7fffffu), total, allowed);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	multiplyBitsetDotCompact: createWGSLFragment({
		name: 'multiplyBitsetDotCompact',
		source: /* wgsl */ `
fn decodeBitsetDotCompact(invocation: Invocation, dispatch: Dispatch) {
	let compactIdx = readPlace(dispatch);
	if (compactIdx >= shape.count) {
		return;
	}
	let local = invocation.local_invocation_index;
	let groupIdx = bitset[shape.groupsOffset + compactIdx];
	let wgRow0 = groupIdx * 8u;
	let mask8 = loadBitsetMask8(local, shape.v0 + wgRow0);
	let subRow = local / 32u;
	let row = wgRow0 + subRow;
	let lane = local % 32u;
	let live = row < shape.rows;
	let allowed = live && (((mask8 >> subRow) & 1u) != 0u);
	var sum = 0.0;
	if (allowed) {
		sum = dotRow(row, lane, shape.source);
	}
	let total = reduceRow(invocation, dispatch, sum);
	if (live && lane == 0u) {
		state[shape.destination + row] = select(bitcast<f32>(0xff7fffffu), total, allowed);
	}
}
`,
		uses: [WGSL_PLACE],
	}),
	attendDecodeState: createWGSLFragment({
		name: 'attendDecodeState',
		source: /* wgsl */ `
var<workgroup> qDecode: array<f32, 256>;
var<workgroup> wPeaks: array<f32, 8>;
var<workgroup> wMasses: array<f32, 8>;
var<workgroup> wOuts: array<f32, 2048>;
var<workgroup> wRowPositions: u32;

fn finishAttendDecode(live: bool, local: u32, width: u32, token: u32, headIdx: u32) {
	if (live && local < width) {
		var gPeak = -3.4028234663852886e38;
		for (var w = 0u; w < 8u; w += 1u) {
			if (wMasses[w] > 0.0) {
				gPeak = max(gPeak, wPeaks[w]);
			}
		}
		var gMass = 0.0;
		var gVal = 0.0;
		for (var w = 0u; w < 8u; w += 1u) {
			let wm = wMasses[w];
			if (wm > 0.0) {
				let f = exp(wPeaks[w] - gPeak);
				gMass = gMass + wm * f;
				gVal = gVal + wOuts[w * 256u + local] * f;
			}
		}
		let dst = shape.destination + token * shape.destinationStride + headIdx * width;
		state[dst + local] = select(0.0, gVal / gMass, gMass > 0.0);
	}
}
`,
	}),
	attendDecode: createWGSLFragment({
		name: 'attendDecode',
		source: /* wgsl */ `
var<workgroup> warpRed: array<f32, 256>;

fn warpSum32(invocation: Invocation, dispatch: Dispatch, val: f32) -> f32 {
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	warpRed[local] = val;
	workgroupBarrier();
	if (lane == 0u) {
		var s = 0.0;
		let base = warp * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			s = s + warpRed[base + i];
		}
		warpRed[base] = s;
	}
	workgroupBarrier();
	let total = warpRed[warp * 32u];
	workgroupBarrier();
	return total;
}
`,
		variants: [
			{
				extensions: ['subgroups'],
				source: /* wgsl */ `
var<workgroup> warpRed: array<f32, 256>;

fn warpSum32(invocation: Invocation, dispatch: Dispatch, val: f32) -> f32 {
	if (dispatch.subgroup_size == 32u) {
		return subgroupAdd(val);
	}
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	warpRed[local] = val;
	workgroupBarrier();
	if (lane == 0u) {
		var s = 0.0;
		let base = warp * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			s = s + warpRed[base + i];
		}
		warpRed[base] = s;
	}
	workgroupBarrier();
	let total = warpRed[warp * 32u];
	workgroupBarrier();
	return total;
}
`,
			},
		],
	}),
	loraSingle: createWGSLFragment({
		name: 'loraSingle',
		source: /* wgsl */ `
fn addLoraSliceSingle(row: u32, lane: u32, upWord: u32, rowStart: u32, hAddr: u32, rank: u32, factor: f32) -> f32 {
	let bRow = upWord + (row - rowStart) * rank;
	var acc = 0.0;
	for (var r = lane; r < rank; r += 32u) {
		acc = acc + factor * adapter[bRow + r] * adapter[hAddr + r];
	}
	return acc;
}

fn addLoraSingle(row: u32, lane: u32, initial: f32) -> f32 {
	var sum = initial;
	if (shape.rank0 > 0u && row >= shape.row0 && row < shape.end0) {
		sum = sum + addLoraSliceSingle(row, lane, shape.up0, shape.row0, shape.h0, shape.rank0, bitcast<f32>(shape.factor0));
	}
	if (shape.rank1 > 0u && row >= shape.row1 && row < shape.end1) {
		sum = sum + addLoraSliceSingle(row, lane, shape.up1, shape.row1, shape.h1, shape.rank1, bitcast<f32>(shape.factor1));
	}
	if (shape.rank2 > 0u && row >= shape.row2 && row < shape.end2) {
		sum = sum + addLoraSliceSingle(row, lane, shape.up2, shape.row2, shape.h2, shape.rank2, bitcast<f32>(shape.factor2));
	}
	return sum;
}

fn addLoraGateSingle(row: u32, lane: u32, initial: vec2<f32>) -> vec2<f32> {
	var gate = initial.x;
	var up = initial.y;
	if (shape.rank0 > 0u) {
		gate = gate + addLoraSliceSingle(row, lane, shape.up0, 0u, shape.h0, shape.rank0, bitcast<f32>(shape.factor0));
	}
	if (shape.rank1 > 0u) {
		up = up + addLoraSliceSingle(row, lane, shape.up1, 0u, shape.h1, shape.rank1, bitcast<f32>(shape.factor1));
	}
	return vec2<f32>(gate, up);
}
`,
	}),
	loraBatch: createWGSLFragment({
		name: 'loraBatch',
		source: /* wgsl */ `
fn addLoraSliceBatch(
	row: u32,
	lane: u32,
	actBase: u32,
	batch: u32,
	upWord: u32,
	rowStart: u32,
	hWord: u32,
	rank: u32,
	factor: f32,
	initial: array<f32, 8>,
) -> array<f32, 8> {
	var out = initial;
	let bRow = upWord + (row - rowStart) * rank;
	let hBase = hWord + actBase * shape.hStride;
	for (var r = lane; r < rank; r += 32u) {
		let bv = factor * adapter[bRow + r];
		out[0u] = out[0u] + bv * adapter[hBase + r];
		if (batch > 1u) { out[1u] = out[1u] + bv * adapter[hBase + shape.hStride + r]; }
		if (batch > 2u) { out[2u] = out[2u] + bv * adapter[hBase + 2u * shape.hStride + r]; }
		if (batch > 3u) { out[3u] = out[3u] + bv * adapter[hBase + 3u * shape.hStride + r]; }
		if (batch > 4u) { out[4u] = out[4u] + bv * adapter[hBase + 4u * shape.hStride + r]; }
		if (batch > 5u) { out[5u] = out[5u] + bv * adapter[hBase + 5u * shape.hStride + r]; }
		if (batch > 6u) { out[6u] = out[6u] + bv * adapter[hBase + 6u * shape.hStride + r]; }
		if (batch > 7u) { out[7u] = out[7u] + bv * adapter[hBase + 7u * shape.hStride + r]; }
	}
	return out;
}

fn addLoraBatch(row: u32, lane: u32, actBase: u32, batch: u32, initial: array<f32, 8>) -> array<f32, 8> {
	var acc = initial;
	if (shape.rank0 > 0u && row >= shape.row0 && row < shape.end0) {
		acc = addLoraSliceBatch(row, lane, actBase, batch, shape.up0, shape.row0, shape.h0, shape.rank0, bitcast<f32>(shape.factor0), acc);
	}
	if (shape.rank1 > 0u && row >= shape.row1 && row < shape.end1) {
		acc = addLoraSliceBatch(row, lane, actBase, batch, shape.up1, shape.row1, shape.h1, shape.rank1, bitcast<f32>(shape.factor1), acc);
	}
	if (shape.rank2 > 0u && row >= shape.row2 && row < shape.end2) {
		acc = addLoraSliceBatch(row, lane, actBase, batch, shape.up2, shape.row2, shape.h2, shape.rank2, bitcast<f32>(shape.factor2), acc);
	}
	return acc;
}

fn writeLoraBatch(
	invocation: Invocation,
	dispatch: Dispatch,
	live: bool,
	row: u32,
	actBase: u32,
	batch: u32,
	acc: array<f32, 8>,
) {
	writeRow(invocation, dispatch, live, acc[0u], shape.destination + actBase * shape.stride + row);
	if (batch > 1u) { writeRow(invocation, dispatch, live, acc[1u], shape.destination + (actBase + 1u) * shape.stride + row); }
	if (batch > 2u) { writeRow(invocation, dispatch, live, acc[2u], shape.destination + (actBase + 2u) * shape.stride + row); }
	if (batch > 3u) { writeRow(invocation, dispatch, live, acc[3u], shape.destination + (actBase + 3u) * shape.stride + row); }
	if (batch > 4u) { writeRow(invocation, dispatch, live, acc[4u], shape.destination + (actBase + 4u) * shape.stride + row); }
	if (batch > 5u) { writeRow(invocation, dispatch, live, acc[5u], shape.destination + (actBase + 5u) * shape.stride + row); }
	if (batch > 6u) { writeRow(invocation, dispatch, live, acc[6u], shape.destination + (actBase + 6u) * shape.stride + row); }
	if (batch > 7u) { writeRow(invocation, dispatch, live, acc[7u], shape.destination + (actBase + 7u) * shape.stride + row); }
}

fn writeLoraGateBatch(
	invocation: Invocation,
	dispatch: Dispatch,
	live: bool,
	row: u32,
	lane: u32,
	actBase: u32,
	batch: u32,
	accGate: array<f32, 8>,
	accUp: array<f32, 8>,
) {
	let rg0 = reduceRow(invocation, dispatch, accGate[0u]);
	let ru0 = reduceRow(invocation, dispatch, accUp[0u]);
	if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
	if (batch > 1u) {
		let rg1 = reduceRow(invocation, dispatch, accGate[1u]);
		let ru1 = reduceRow(invocation, dispatch, accUp[1u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
	}
	if (batch > 2u) {
		let rg2 = reduceRow(invocation, dispatch, accGate[2u]);
		let ru2 = reduceRow(invocation, dispatch, accUp[2u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
	}
	if (batch > 3u) {
		let rg3 = reduceRow(invocation, dispatch, accGate[3u]);
		let ru3 = reduceRow(invocation, dispatch, accUp[3u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
	}
	if (batch > 4u) {
		let rg4 = reduceRow(invocation, dispatch, accGate[4u]);
		let ru4 = reduceRow(invocation, dispatch, accUp[4u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
	}
	if (batch > 5u) {
		let rg5 = reduceRow(invocation, dispatch, accGate[5u]);
		let ru5 = reduceRow(invocation, dispatch, accUp[5u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
	}
	if (batch > 6u) {
		let rg6 = reduceRow(invocation, dispatch, accGate[6u]);
		let ru6 = reduceRow(invocation, dispatch, accUp[6u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
	}
	if (batch > 7u) {
		let rg7 = reduceRow(invocation, dispatch, accGate[7u]);
		let ru7 = reduceRow(invocation, dispatch, accUp[7u]);
		if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
	}
}
`,
		uses: [WGSL_ACTIVATION],
	}),
})

/**
 * Maps each graphics forward pass family, then each weight format, then each entry to the
 * `@orkestrel/wgsl` program that runs it: 36 `multiply` programs, 12 `multiplyBitset`,
 * 18 `transpose`, 6 `embed`, 24 `expert`, and 18 `expertGate` (114 programs in all).
 *
 * @remarks
 * Every program names its entry `main`, the function its fragment's entry body calls, and takes its
 * program name from its family, format, and entry. `multiply`, `transpose`, and `expertGate` read
 * the uniform `shape` over `PASS_SHAPES`, and `expert` reads `expert` over `PASS_SHAPES.expert`,
 * whose readers read the private `shape` `bindExpert` points at the routed expert's matrix.
 * `multiply` runs `decode`, `fast`, `gate`, `gateFast`, `tile32`, and `tile` at 256 invocations;
 * `transpose` runs `decode` at 64 and `tile32` at 256; `embed` runs `main` at 64; `expert` runs
 * `main`, `fast`, and `tile32` at 256 and `gradient` at 64; and `expertGate` runs `main`, `fast`,
 * and `tile32` at 256. `expert.Q4_K.tile32`, `expert.Q6_K.tile32`, and `expertGate.Q4_K.tile32`
 * each run one 32-row by 32-item tile per workgroup over the `buckets` slot that
 * `FORWARD_PROGRAMS.expertBucket.main` writes, the workgroup's `y` index naming the tile; every
 * other `tile32` program carries its format's `fast` entry, slots, and fragments under its own
 * name. The `embed` and `expert` state binds as words, so a token id or a routed index reads as an
 * integer and a
 * float reads through `bitcast<f32>`. `Q8_0` adds the `scales` slot its reader reads, and its
 * `multiply` decode and tiles use the four-lane `vector` helpers over `repackQ8_0Run`'s layout.
 * `transpose` decode keeps its tree reduction and links no `row`, and no `expert` program links
 * `row`. An `F32` `multiply` or `transpose` tile builds its variant-free copy from the default
 * tile fragment's `.source`, so an `F32` pass never enables `f16`; every other format links the
 * fragment with its `f16` variant, which a session's `extensions` switch on. Programs other than
 * `F32` link `FORWARD_FRAGMENTS.bytes` before their reader, and quantized readers pull `WGSL_HALF`.
 *
 * @example
 * ```ts
 * FORWARD_FAMILIES.multiply.Q8_0.tile32.entry.size // [256, 1, 1]
 * ```
 */
export const FORWARD_FAMILIES: {
	readonly [F in PassFamily]: Readonly<
		Record<WeightFormat, Readonly<Record<PassEntryMap[F], WGSLProgram>>>
	>
} = Object.freeze({
	multiply: Object.freeze({
		F32: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.F32.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiply(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeMultiply,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.F32.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					createWGSLFragment({
						name: 'multiplyTile32F32',
						source: FORWARD_FRAGMENTS.multiplyTile32.source,
					}),
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.F32.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					createWGSLFragment({
						name: 'multiplyTileF32',
						source: FORWARD_FRAGMENTS.multiplyTile.source,
					}),
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.F32.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sum = 0.0;
		if (live) {
			sum = dotRow(row, lane, shape.source);
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + row);
		return;
	}
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let src0 = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		if (live) {
			for (var col = lane; col < shape.columns; col += 32u) {
				let w = readWeight(row, col);
				s0 = s0 + w * readState(src0 + col);
				if (batch > 1u) { s1 = s1 + w * readState(src0 + shape.columns + col); }
				if (batch > 2u) { s2 = s2 + w * readState(src0 + 2u * shape.columns + col); }
				if (batch > 3u) { s3 = s3 + w * readState(src0 + 3u * shape.columns + col); }
				if (batch > 4u) { s4 = s4 + w * readState(src0 + 4u * shape.columns + col); }
				if (batch > 5u) { s5 = s5 + w * readState(src0 + 5u * shape.columns + col); }
				if (batch > 6u) { s6 = s6 + w * readState(src0 + 6u * shape.columns + col); }
				if (batch > 7u) { s7 = s7 + w * readState(src0 + 7u * shape.columns + col); }
			}
		}
		writeRow(invocation, dispatch, live, s0, shape.destination + actBase * shape.stride + row);
		if (batch > 1u) { writeRow(invocation, dispatch, live, s1, shape.destination + (actBase + 1u) * shape.stride + row); }
		if (batch > 2u) { writeRow(invocation, dispatch, live, s2, shape.destination + (actBase + 2u) * shape.stride + row); }
		if (batch > 3u) { writeRow(invocation, dispatch, live, s3, shape.destination + (actBase + 3u) * shape.stride + row); }
		if (batch > 4u) { writeRow(invocation, dispatch, live, s4, shape.destination + (actBase + 4u) * shape.stride + row); }
		if (batch > 5u) { writeRow(invocation, dispatch, live, s5, shape.destination + (actBase + 5u) * shape.stride + row); }
		if (batch > 6u) { writeRow(invocation, dispatch, live, s6, shape.destination + (actBase + 6u) * shape.stride + row); }
		if (batch > 7u) { writeRow(invocation, dispatch, live, s7, shape.destination + (actBase + 7u) * shape.stride + row); }
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.rowFast,
					WGSL_PLACE,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.F32.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.F32.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			sumGate = dotRow(row, lane, shape.source);
			sumUp = dotRow(row + shape.rows, lane, shape.source);
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + row] = computeSwiglu(g, u);
		}
		return;
	}
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let src0 = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		if (live) {
			for (var col = lane; col < shape.columns; col += 32u) {
				let wg = readWeight(row, col);
				let wu = readWeight(row + shape.rows, col);
				let x0 = readState(src0 + col);
				g0 = g0 + wg * x0;
				u0 = u0 + wu * x0;
				if (batch > 1u) {
					let x1 = readState(src0 + shape.columns + col);
					g1 = g1 + wg * x1;
					u1 = u1 + wu * x1;
				}
				if (batch > 2u) {
					let x2 = readState(src0 + 2u * shape.columns + col);
					g2 = g2 + wg * x2;
					u2 = u2 + wu * x2;
				}
				if (batch > 3u) {
					let x3 = readState(src0 + 3u * shape.columns + col);
					g3 = g3 + wg * x3;
					u3 = u3 + wu * x3;
				}
				if (batch > 4u) {
					let x4 = readState(src0 + 4u * shape.columns + col);
					g4 = g4 + wg * x4;
					u4 = u4 + wu * x4;
				}
				if (batch > 5u) {
					let x5 = readState(src0 + 5u * shape.columns + col);
					g5 = g5 + wg * x5;
					u5 = u5 + wu * x5;
				}
				if (batch > 6u) {
					let x6 = readState(src0 + 6u * shape.columns + col);
					g6 = g6 + wg * x6;
					u6 = u6 + wu * x6;
				}
				if (batch > 7u) {
					let x7 = readState(src0 + 7u * shape.columns + col);
					g7 = g7 + wg * x7;
					u7 = u7 + wu * x7;
				}
			}
		}
		let rg0 = reduceRow(invocation, dispatch, g0);
		let ru0 = reduceRow(invocation, dispatch, u0);
		if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
		if (batch > 1u) {
			let rg1 = reduceRow(invocation, dispatch, g1);
			let ru1 = reduceRow(invocation, dispatch, u1);
			if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
		}
		if (batch > 2u) {
			let rg2 = reduceRow(invocation, dispatch, g2);
			let ru2 = reduceRow(invocation, dispatch, u2);
			if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
		}
		if (batch > 3u) {
			let rg3 = reduceRow(invocation, dispatch, g3);
			let ru3 = reduceRow(invocation, dispatch, u3);
			if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
		}
		if (batch > 4u) {
			let rg4 = reduceRow(invocation, dispatch, g4);
			let ru4 = reduceRow(invocation, dispatch, u4);
			if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
		}
		if (batch > 5u) {
			let rg5 = reduceRow(invocation, dispatch, g5);
			let ru5 = reduceRow(invocation, dispatch, u5);
			if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
		}
		if (batch > 6u) {
			let rg6 = reduceRow(invocation, dispatch, g6);
			let ru6 = reduceRow(invocation, dispatch, u6);
			if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
		}
		if (batch > 7u) {
			let rg7 = reduceRow(invocation, dispatch, g7);
			let ru7 = reduceRow(invocation, dispatch, u7);
			if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
		}
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.rowFast,
					WGSL_ACTIVATION,
					WGSL_PLACE,
				],
			}),
		}),
		BF16: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.BF16.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiplyDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeMultiplyDot,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.BF16.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					createWGSLFragment({
						name: 'bf16MultiplyTile32',
						source: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1056>;
var<workgroup> tileInputs32: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local >> 3u;
	let kBase = (local & 7u) * 4u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 31u) / 32u;
	let aligned = (shape.weights & 3u) == 0u && (shape.columns & 1u) == 0u;
	let weightBaseWord = shape.weights >> 2u;
	let pairsPerRow = shape.columns >> 1u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 32u + kBase;
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		var w0 = 0.0;
		var w1 = 0.0;
		var w2 = 0.0;
		var w3 = 0.0;
		if (row < shape.rows) {
			if (aligned && col + 3u < shape.columns) {
				let wordAt = weightBaseWord + row * pairsPerRow + (col >> 1u);
				let lo = widenBFloatPair(weights[wordAt]);
				let hi = widenBFloatPair(weights[wordAt + 1u]);
				w0 = lo.x;
				w1 = lo.y;
				w2 = hi.x;
				w3 = hi.y;
			} else {
				if (col < shape.columns) { w0 = readWeight(row, col); }
				if (col + 1u < shape.columns) { w1 = readWeight(row, col + 1u); }
				if (col + 2u < shape.columns) { w2 = readWeight(row, col + 2u); }
				if (col + 3u < shape.columns) { w3 = readWeight(row, col + 3u); }
			}
		}
		tileWeights32[kBase * 33u + loaderRow] = w0;
		tileWeights32[(kBase + 1u) * 33u + loaderRow] = w1;
		tileWeights32[(kBase + 2u) * 33u + loaderRow] = w2;
		tileWeights32[(kBase + 3u) * 33u + loaderRow] = w3;
		var a0 = 0.0;
		var a1 = 0.0;
		var a2 = 0.0;
		var a3 = 0.0;
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + col;
			if (col < shape.columns) { a0 = state[src]; }
			if (col + 1u < shape.columns) { a1 = state[src + 1u]; }
			if (col + 2u < shape.columns) { a2 = state[src + 2u]; }
			if (col + 3u < shape.columns) { a3 = state[src + 3u]; }
		}
		tileInputs32[kBase * 33u + loaderRow] = a0;
		tileInputs32[(kBase + 1u) * 33u + loaderRow] = a1;
		tileInputs32[(kBase + 2u) * 33u + loaderRow] = a2;
		tileInputs32[(kBase + 3u) * 33u + loaderRow] = a3;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let r0Off = rowGroup;
		let r1Off = rowGroup + 16u;
		let a0Off = activationGroup;
		let a1Off = activationGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let wLo = tileWeights32[base + r0Off];
			let wHi = tileWeights32[base + r1Off];
			let aLo = tileInputs32[base + a0Off];
			let aHi = tileInputs32[base + a1Off];
			p00 = p00 + wLo * aLo;
			p01 = p01 + wLo * aHi;
			p10 = p10 + wHi * aLo;
			p11 = p11 + wHi * aHi;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
						variants: [
							{
								extensions: ['f16'],
								source: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1056>;
var<workgroup> tileInputs32: array<f32, 1056>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let activationBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local >> 3u;
	let kBase = (local & 7u) * 4u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 31u) / 32u;
	let aligned = (shape.weights & 3u) == 0u && (shape.columns & 1u) == 0u;
	let weightBaseWord = shape.weights >> 2u;
	let pairsPerRow = shape.columns >> 1u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 32u + kBase;
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		var w0 = 0.0;
		var w1 = 0.0;
		var w2 = 0.0;
		var w3 = 0.0;
		if (row < shape.rows) {
			if (aligned && col + 3u < shape.columns) {
				let wordAt = weightBaseWord + row * pairsPerRow + (col >> 1u);
				let lo = widenBFloatPair(weights[wordAt]);
				let hi = widenBFloatPair(weights[wordAt + 1u]);
				w0 = lo.x;
				w1 = lo.y;
				w2 = hi.x;
				w3 = hi.y;
			} else {
				if (col < shape.columns) { w0 = readWeight(row, col); }
				if (col + 1u < shape.columns) { w1 = readWeight(row, col + 1u); }
				if (col + 2u < shape.columns) { w2 = readWeight(row, col + 2u); }
				if (col + 3u < shape.columns) { w3 = readWeight(row, col + 3u); }
			}
		}
		tileWeights32[kBase * 33u + loaderRow] = f16(clampHalf(w0));
		tileWeights32[(kBase + 1u) * 33u + loaderRow] = f16(clampHalf(w1));
		tileWeights32[(kBase + 2u) * 33u + loaderRow] = f16(clampHalf(w2));
		tileWeights32[(kBase + 3u) * 33u + loaderRow] = f16(clampHalf(w3));
		var a0 = 0.0;
		var a1 = 0.0;
		var a2 = 0.0;
		var a3 = 0.0;
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + col;
			if (col < shape.columns) { a0 = state[src]; }
			if (col + 1u < shape.columns) { a1 = state[src + 1u]; }
			if (col + 2u < shape.columns) { a2 = state[src + 2u]; }
			if (col + 3u < shape.columns) { a3 = state[src + 3u]; }
		}
		tileInputs32[kBase * 33u + loaderRow] = a0;
		tileInputs32[(kBase + 1u) * 33u + loaderRow] = a1;
		tileInputs32[(kBase + 2u) * 33u + loaderRow] = a2;
		tileInputs32[(kBase + 3u) * 33u + loaderRow] = a3;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let r0Off = rowGroup;
		let r1Off = rowGroup + 16u;
		let a0Off = activationGroup;
		let a1Off = activationGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let wLo = f32(tileWeights32[base + r0Off]);
			let wHi = f32(tileWeights32[base + r1Off]);
			let aLo = tileInputs32[base + a0Off];
			let aHi = tileInputs32[base + a1Off];
			p00 = p00 + wLo * aLo;
			p01 = p01 + wLo * aHi;
			p10 = p10 + wHi * aLo;
			p11 = p11 + wHi * aHi;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let a0 = activationBase + activationGroup;
	let a1 = a0 + 16u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
							},
						],
						uses: [WGSL_BFLOAT, WGSL_FLOAT],
					}),
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.BF16.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					createWGSLFragment({
						name: 'bf16MultiplyTile',
						source: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local >> 2u;
	let kBase = (local & 3u) * 4u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	let aligned = (shape.weights & 3u) == 0u && (shape.columns & 1u) == 0u;
	let weightBaseWord = shape.weights >> 2u;
	let pairsPerRow = shape.columns >> 1u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 16u + kBase;
		let row = rowBase + loader;
		let activation = activationBase + loader;
		var w0 = 0.0;
		var w1 = 0.0;
		var w2 = 0.0;
		var w3 = 0.0;
		if (row < shape.rows) {
			if (aligned && col + 3u < shape.columns) {
				let wordAt = weightBaseWord + row * pairsPerRow + (col >> 1u);
				let lo = widenBFloatPair(weights[wordAt]);
				let hi = widenBFloatPair(weights[wordAt + 1u]);
				w0 = lo.x;
				w1 = lo.y;
				w2 = hi.x;
				w3 = hi.y;
			} else {
				if (col < shape.columns) { w0 = readWeight(row, col); }
				if (col + 1u < shape.columns) { w1 = readWeight(row, col + 1u); }
				if (col + 2u < shape.columns) { w2 = readWeight(row, col + 2u); }
				if (col + 3u < shape.columns) { w3 = readWeight(row, col + 3u); }
			}
		}
		tileWeights[kBase * 66u + loader] = w0;
		tileWeights[(kBase + 1u) * 66u + loader] = w1;
		tileWeights[(kBase + 2u) * 66u + loader] = w2;
		tileWeights[(kBase + 3u) * 66u + loader] = w3;
		var a0 = 0.0;
		var a1 = 0.0;
		var a2 = 0.0;
		var a3 = 0.0;
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + col;
			if (col < shape.columns) { a0 = state[src]; }
			if (col + 1u < shape.columns) { a1 = state[src + 1u]; }
			if (col + 2u < shape.columns) { a2 = state[src + 2u]; }
			if (col + 3u < shape.columns) { a3 = state[src + 3u]; }
		}
		tileInputs[kBase * 66u + loader] = a0;
		tileInputs[(kBase + 1u) * 66u + loader] = a1;
		tileInputs[(kBase + 2u) * 66u + loader] = a2;
		tileInputs[(kBase + 3u) * 66u + loader] = a3;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let base = lane * 66u;
			let w = vec4<f32>(
				tileWeights[base + rowGroup],
				tileWeights[base + rowGroup + 16u],
				tileWeights[base + rowGroup + 32u],
				tileWeights[base + rowGroup + 48u],
			);
			let x0 = tileInputs[base + activationGroup];
			let x1 = tileInputs[base + activationGroup + 16u];
			let x2 = tileInputs[base + activationGroup + 32u];
			let x3 = tileInputs[base + activationGroup + 48u];
			s0 = s0 + w * x0;
			s1 = s1 + w * x1;
			s2 = s2 + w * x2;
			s3 = s3 + w * x3;
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let act0 = activationBase + activationGroup;
	let act1 = act0 + 16u;
	let act2 = act0 + 32u;
	let act3 = act0 + 48u;
	if (act0 < shape.count) {
		let base = shape.destination + act0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (act1 < shape.count) {
		let base = shape.destination + act1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (act2 < shape.count) {
		let base = shape.destination + act2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (act3 < shape.count) {
		let base = shape.destination + act3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
						variants: [
							{
								extensions: ['f16'],
								source: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let activationBase = dispatch.workgroup_id.y * 64u;
	let loader = local >> 2u;
	let kBase = (local & 3u) * 4u;
	let rowGroup = local % 16u;
	let activationGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	let aligned = (shape.weights & 3u) == 0u && (shape.columns & 1u) == 0u;
	let weightBaseWord = shape.weights >> 2u;
	let pairsPerRow = shape.columns >> 1u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 16u + kBase;
		let row = rowBase + loader;
		let activation = activationBase + loader;
		var w0 = 0.0;
		var w1 = 0.0;
		var w2 = 0.0;
		var w3 = 0.0;
		if (row < shape.rows) {
			if (aligned && col + 3u < shape.columns) {
				let wordAt = weightBaseWord + row * pairsPerRow + (col >> 1u);
				let lo = widenBFloatPair(weights[wordAt]);
				let hi = widenBFloatPair(weights[wordAt + 1u]);
				w0 = lo.x;
				w1 = lo.y;
				w2 = hi.x;
				w3 = hi.y;
			} else {
				if (col < shape.columns) { w0 = readWeight(row, col); }
				if (col + 1u < shape.columns) { w1 = readWeight(row, col + 1u); }
				if (col + 2u < shape.columns) { w2 = readWeight(row, col + 2u); }
				if (col + 3u < shape.columns) { w3 = readWeight(row, col + 3u); }
			}
		}
		tileWeights[kBase * 66u + loader] = f16(clampHalf(w0));
		tileWeights[(kBase + 1u) * 66u + loader] = f16(clampHalf(w1));
		tileWeights[(kBase + 2u) * 66u + loader] = f16(clampHalf(w2));
		tileWeights[(kBase + 3u) * 66u + loader] = f16(clampHalf(w3));
		var a0 = 0.0;
		var a1 = 0.0;
		var a2 = 0.0;
		var a3 = 0.0;
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + col;
			if (col < shape.columns) { a0 = state[src]; }
			if (col + 1u < shape.columns) { a1 = state[src + 1u]; }
			if (col + 2u < shape.columns) { a2 = state[src + 2u]; }
			if (col + 3u < shape.columns) { a3 = state[src + 3u]; }
		}
		tileInputs[kBase * 66u + loader] = a0;
		tileInputs[(kBase + 1u) * 66u + loader] = a1;
		tileInputs[(kBase + 2u) * 66u + loader] = a2;
		tileInputs[(kBase + 3u) * 66u + loader] = a3;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let base = lane * 66u;
			let w = vec4<f32>(
				f32(tileWeights[base + rowGroup]),
				f32(tileWeights[base + rowGroup + 16u]),
				f32(tileWeights[base + rowGroup + 32u]),
				f32(tileWeights[base + rowGroup + 48u]),
			);
			let x0 = tileInputs[base + activationGroup];
			let x1 = tileInputs[base + activationGroup + 16u];
			let x2 = tileInputs[base + activationGroup + 32u];
			let x3 = tileInputs[base + activationGroup + 48u];
			s0 = s0 + w * x0;
			s1 = s1 + w * x1;
			s2 = s2 + w * x2;
			s3 = s3 + w * x3;
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let act0 = activationBase + activationGroup;
	let act1 = act0 + 16u;
	let act2 = act0 + 32u;
	let act3 = act0 + 48u;
	if (act0 < shape.count) {
		let base = shape.destination + act0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (act1 < shape.count) {
		let base = shape.destination + act1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (act2 < shape.count) {
		let base = shape.destination + act2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (act3 < shape.count) {
		let base = shape.destination + act3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
							},
						],
						uses: [WGSL_BFLOAT, WGSL_FLOAT],
					}),
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.BF16.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sum = 0.0;
		if (live) {
			sum = dotRow(row, lane, shape.source);
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + row);
		return;
	}
	let pairs = shape.columns >> 1u;
	let baseWord = (shape.weights >> 2u) + row * pairs;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var pairBase = 0u; pairBase < pairs; pairBase += 64u) {
			loadActTileBF16(local, srcBase, batch, pairBase, pairs);
			workgroupBarrier();
			if (live) {
				let p0 = pairBase + lane;
				if (p0 < pairs) {
					let w0 = widenBFloatPair(weights[baseWord + p0]);
					s0 = s0 + dot(w0, actTileBF16[lane]);
					s1 = s1 + dot(w0, actTileBF16[64u + lane]);
					s2 = s2 + dot(w0, actTileBF16[128u + lane]);
					s3 = s3 + dot(w0, actTileBF16[192u + lane]);
					s4 = s4 + dot(w0, actTileBF16[256u + lane]);
					s5 = s5 + dot(w0, actTileBF16[320u + lane]);
					s6 = s6 + dot(w0, actTileBF16[384u + lane]);
					s7 = s7 + dot(w0, actTileBF16[448u + lane]);
				}
				let p1 = p0 + 32u;
				if (p1 < pairs) {
					let w1 = widenBFloatPair(weights[baseWord + p1]);
					s0 = s0 + dot(w1, actTileBF16[32u + lane]);
					s1 = s1 + dot(w1, actTileBF16[96u + lane]);
					s2 = s2 + dot(w1, actTileBF16[160u + lane]);
					s3 = s3 + dot(w1, actTileBF16[224u + lane]);
					s4 = s4 + dot(w1, actTileBF16[288u + lane]);
					s5 = s5 + dot(w1, actTileBF16[352u + lane]);
					s6 = s6 + dot(w1, actTileBF16[416u + lane]);
					s7 = s7 + dot(w1, actTileBF16[480u + lane]);
				}
			}
			workgroupBarrier();
		}
		writeRow(invocation, dispatch, live, s0, shape.destination + actBase * shape.stride + row);
		if (batch > 1u) { writeRow(invocation, dispatch, live, s1, shape.destination + (actBase + 1u) * shape.stride + row); }
		if (batch > 2u) { writeRow(invocation, dispatch, live, s2, shape.destination + (actBase + 2u) * shape.stride + row); }
		if (batch > 3u) { writeRow(invocation, dispatch, live, s3, shape.destination + (actBase + 3u) * shape.stride + row); }
		if (batch > 4u) { writeRow(invocation, dispatch, live, s4, shape.destination + (actBase + 4u) * shape.stride + row); }
		if (batch > 5u) { writeRow(invocation, dispatch, live, s5, shape.destination + (actBase + 5u) * shape.stride + row); }
		if (batch > 6u) { writeRow(invocation, dispatch, live, s6, shape.destination + (actBase + 6u) * shape.stride + row); }
		if (batch > 7u) { writeRow(invocation, dispatch, live, s7, shape.destination + (actBase + 7u) * shape.stride + row); }
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.bf16BatchTile,
					WGSL_PLACE,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.BF16.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.BF16.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			sumGate = dotRow(row, lane, shape.source);
			sumUp = dotRow(row + shape.rows, lane, shape.source);
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + row] = computeSwiglu(g, u);
		}
		return;
	}
	let pairs = shape.columns >> 1u;
	let gBase = (shape.weights >> 2u) + row * pairs;
	let uBase = (shape.weights >> 2u) + (row + shape.rows) * pairs;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var pairBase = 0u; pairBase < pairs; pairBase += 64u) {
			loadActTileBF16(local, srcBase, batch, pairBase, pairs);
			workgroupBarrier();
			if (live) {
				let p0 = pairBase + lane;
				if (p0 < pairs) {
					let wg0 = widenBFloatPair(weights[gBase + p0]);
					let wu0 = widenBFloatPair(weights[uBase + p0]);
					let x0 = actTileBF16[lane];
					g0 = g0 + dot(wg0, x0);
					u0 = u0 + dot(wu0, x0);
					let x1 = actTileBF16[64u + lane];
					g1 = g1 + dot(wg0, x1);
					u1 = u1 + dot(wu0, x1);
					let x2 = actTileBF16[128u + lane];
					g2 = g2 + dot(wg0, x2);
					u2 = u2 + dot(wu0, x2);
					let x3 = actTileBF16[192u + lane];
					g3 = g3 + dot(wg0, x3);
					u3 = u3 + dot(wu0, x3);
					let x4 = actTileBF16[256u + lane];
					g4 = g4 + dot(wg0, x4);
					u4 = u4 + dot(wu0, x4);
					let x5 = actTileBF16[320u + lane];
					g5 = g5 + dot(wg0, x5);
					u5 = u5 + dot(wu0, x5);
					let x6 = actTileBF16[384u + lane];
					g6 = g6 + dot(wg0, x6);
					u6 = u6 + dot(wu0, x6);
					let x7 = actTileBF16[448u + lane];
					g7 = g7 + dot(wg0, x7);
					u7 = u7 + dot(wu0, x7);
				}
				let p1 = p0 + 32u;
				if (p1 < pairs) {
					let wg1 = widenBFloatPair(weights[gBase + p1]);
					let wu1 = widenBFloatPair(weights[uBase + p1]);
					let y0 = actTileBF16[32u + lane];
					g0 = g0 + dot(wg1, y0);
					u0 = u0 + dot(wu1, y0);
					let y1 = actTileBF16[96u + lane];
					g1 = g1 + dot(wg1, y1);
					u1 = u1 + dot(wu1, y1);
					let y2 = actTileBF16[160u + lane];
					g2 = g2 + dot(wg1, y2);
					u2 = u2 + dot(wu1, y2);
					let y3 = actTileBF16[224u + lane];
					g3 = g3 + dot(wg1, y3);
					u3 = u3 + dot(wu1, y3);
					let y4 = actTileBF16[288u + lane];
					g4 = g4 + dot(wg1, y4);
					u4 = u4 + dot(wu1, y4);
					let y5 = actTileBF16[352u + lane];
					g5 = g5 + dot(wg1, y5);
					u5 = u5 + dot(wu1, y5);
					let y6 = actTileBF16[416u + lane];
					g6 = g6 + dot(wg1, y6);
					u6 = u6 + dot(wu1, y6);
					let y7 = actTileBF16[480u + lane];
					g7 = g7 + dot(wg1, y7);
					u7 = u7 + dot(wu1, y7);
				}
			}
			workgroupBarrier();
		}
		let rg0 = reduceRow(invocation, dispatch, g0);
		let ru0 = reduceRow(invocation, dispatch, u0);
		if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
		if (batch > 1u) {
			let rg1 = reduceRow(invocation, dispatch, g1);
			let ru1 = reduceRow(invocation, dispatch, u1);
			if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
		}
		if (batch > 2u) {
			let rg2 = reduceRow(invocation, dispatch, g2);
			let ru2 = reduceRow(invocation, dispatch, u2);
			if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
		}
		if (batch > 3u) {
			let rg3 = reduceRow(invocation, dispatch, g3);
			let ru3 = reduceRow(invocation, dispatch, u3);
			if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
		}
		if (batch > 4u) {
			let rg4 = reduceRow(invocation, dispatch, g4);
			let ru4 = reduceRow(invocation, dispatch, u4);
			if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
		}
		if (batch > 5u) {
			let rg5 = reduceRow(invocation, dispatch, g5);
			let ru5 = reduceRow(invocation, dispatch, u5);
			if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
		}
		if (batch > 6u) {
			let rg6 = reduceRow(invocation, dispatch, g6);
			let ru6 = reduceRow(invocation, dispatch, u6);
			if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
		}
		if (batch > 7u) {
			let rg7 = reduceRow(invocation, dispatch, g7);
			let ru7 = reduceRow(invocation, dispatch, u7);
			if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
		}
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.bf16BatchTile,
					WGSL_ACTIVATION,
					WGSL_PLACE,
				],
			}),
		}),
		Q8_0: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.Q8_0.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeVector(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.vector,
					FORWARD_FRAGMENTS.decodeVector,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.Q8_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.vector,
					FORWARD_FRAGMENTS.q80MultiplyTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.Q8_0.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.vector,
					FORWARD_FRAGMENTS.q80MultiplyTile,
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.Q8_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let blocks = shape.columns / 32u;
	let codes = (shape.weights >> 2u) + row * (shape.columns >> 2u);
	let rowBlocks = row * blocks;
	let blockOff = lane >> 3u;
	let colOff = (lane & 7u) * 4u;
	if (shape.count == 1u) {
		var sum = 0.0;
		if (live) {
			for (var bBase = 0u; bBase < blocks; bBase += 4u) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let word = weights[codes + bBase * 8u + lane];
					let col = shape.source + b * 32u + colOff;
					let scAddr = shape.scales + 2u * (rowBlocks + b);
					let scPair = unpack2x16float(scales[scAddr >> 2u]);
					let sc = select(scPair.x, scPair.y, (scAddr & 2u) != 0u);
					sum = sum + dot(vec4<f32>(unpackSignedBytes(word)), readStateVec4(col)) * sc;
				}
			}
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + row);
		return;
	}
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var bBase = 0u; bBase < blocks; bBase += 4u) {
			loadActTile(local, srcBase, batch, bBase);
			workgroupBarrier();
			if (live) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let word = weights[codes + bBase * 8u + lane];
					let scAddr = shape.scales + 2u * (rowBlocks + b);
					let scPair = unpack2x16float(scales[scAddr >> 2u]);
					let sc = select(scPair.x, scPair.y, (scAddr & 2u) != 0u);
					let wv = vec4<f32>(unpackSignedBytes(word)) * sc;
					s0 = s0 + dot(wv, readActTileVec4(0u, lane));
					s1 = s1 + dot(wv, readActTileVec4(1u, lane));
					s2 = s2 + dot(wv, readActTileVec4(2u, lane));
					s3 = s3 + dot(wv, readActTileVec4(3u, lane));
					s4 = s4 + dot(wv, readActTileVec4(4u, lane));
					s5 = s5 + dot(wv, readActTileVec4(5u, lane));
					s6 = s6 + dot(wv, readActTileVec4(6u, lane));
					s7 = s7 + dot(wv, readActTileVec4(7u, lane));
				}
			}
			workgroupBarrier();
		}
		writeRow(invocation, dispatch, live, s0, shape.destination + actBase * shape.stride + row);
		if (batch > 1u) { writeRow(invocation, dispatch, live, s1, shape.destination + (actBase + 1u) * shape.stride + row); }
		if (batch > 2u) { writeRow(invocation, dispatch, live, s2, shape.destination + (actBase + 2u) * shape.stride + row); }
		if (batch > 3u) { writeRow(invocation, dispatch, live, s3, shape.destination + (actBase + 3u) * shape.stride + row); }
		if (batch > 4u) { writeRow(invocation, dispatch, live, s4, shape.destination + (actBase + 4u) * shape.stride + row); }
		if (batch > 5u) { writeRow(invocation, dispatch, live, s5, shape.destination + (actBase + 5u) * shape.stride + row); }
		if (batch > 6u) { writeRow(invocation, dispatch, live, s6, shape.destination + (actBase + 6u) * shape.stride + row); }
		if (batch > 7u) { writeRow(invocation, dispatch, live, s7, shape.destination + (actBase + 7u) * shape.stride + row); }
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q80BatchTile,
					WGSL_PLACE,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.Q8_0.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ8_0,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.Q8_0.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let blocks = shape.columns / 32u;
	let rowWords = shape.columns >> 2u;
	let gCodes = (shape.weights >> 2u) + row * rowWords;
	let uCodes = (shape.weights >> 2u) + (row + shape.rows) * rowWords;
	let gBlocks = row * blocks;
	let uBlocks = (row + shape.rows) * blocks;
	let blockOff = lane >> 3u;
	let colOff = (lane & 7u) * 4u;
	if (shape.count == 1u) {
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			for (var bBase = 0u; bBase < blocks; bBase += 4u) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let wIdx = bBase * 8u + lane;
					let xv = readStateVec4(shape.source + b * 32u + colOff);
					let ga = shape.scales + 2u * (gBlocks + b);
					let ua = shape.scales + 2u * (uBlocks + b);
					let gp = unpack2x16float(scales[ga >> 2u]);
					let up = unpack2x16float(scales[ua >> 2u]);
					let gs = select(gp.x, gp.y, (ga & 2u) != 0u);
					let us = select(up.x, up.y, (ua & 2u) != 0u);
					sumGate = sumGate + dot(vec4<f32>(unpackSignedBytes(weights[gCodes + wIdx])), xv) * gs;
					sumUp = sumUp + dot(vec4<f32>(unpackSignedBytes(weights[uCodes + wIdx])), xv) * us;
				}
			}
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + row] = computeSwiglu(g, u);
		}
		return;
	}
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var bBase = 0u; bBase < blocks; bBase += 4u) {
			loadActTile(local, srcBase, batch, bBase);
			workgroupBarrier();
			if (live) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let wIdx = bBase * 8u + lane;
					let ga = shape.scales + 2u * (gBlocks + b);
					let ua = shape.scales + 2u * (uBlocks + b);
					let gp = unpack2x16float(scales[ga >> 2u]);
					let up = unpack2x16float(scales[ua >> 2u]);
					let gs = select(gp.x, gp.y, (ga & 2u) != 0u);
					let us = select(up.x, up.y, (ua & 2u) != 0u);
					let wvG = vec4<f32>(unpackSignedBytes(weights[gCodes + wIdx])) * gs;
					let wvU = vec4<f32>(unpackSignedBytes(weights[uCodes + wIdx])) * us;
					let x0 = readActTileVec4(0u, lane);
					g0 = g0 + dot(wvG, x0);
					u0 = u0 + dot(wvU, x0);
					let x1 = readActTileVec4(1u, lane);
					g1 = g1 + dot(wvG, x1);
					u1 = u1 + dot(wvU, x1);
					let x2 = readActTileVec4(2u, lane);
					g2 = g2 + dot(wvG, x2);
					u2 = u2 + dot(wvU, x2);
					let x3 = readActTileVec4(3u, lane);
					g3 = g3 + dot(wvG, x3);
					u3 = u3 + dot(wvU, x3);
					let x4 = readActTileVec4(4u, lane);
					g4 = g4 + dot(wvG, x4);
					u4 = u4 + dot(wvU, x4);
					let x5 = readActTileVec4(5u, lane);
					g5 = g5 + dot(wvG, x5);
					u5 = u5 + dot(wvU, x5);
					let x6 = readActTileVec4(6u, lane);
					g6 = g6 + dot(wvG, x6);
					u6 = u6 + dot(wvU, x6);
					let x7 = readActTileVec4(7u, lane);
					g7 = g7 + dot(wvG, x7);
					u7 = u7 + dot(wvU, x7);
				}
			}
			workgroupBarrier();
		}
		let rg0 = reduceRow(invocation, dispatch, g0);
		let ru0 = reduceRow(invocation, dispatch, u0);
		if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
		if (batch > 1u) {
			let rg1 = reduceRow(invocation, dispatch, g1);
			let ru1 = reduceRow(invocation, dispatch, u1);
			if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
		}
		if (batch > 2u) {
			let rg2 = reduceRow(invocation, dispatch, g2);
			let ru2 = reduceRow(invocation, dispatch, u2);
			if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
		}
		if (batch > 3u) {
			let rg3 = reduceRow(invocation, dispatch, g3);
			let ru3 = reduceRow(invocation, dispatch, u3);
			if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
		}
		if (batch > 4u) {
			let rg4 = reduceRow(invocation, dispatch, g4);
			let ru4 = reduceRow(invocation, dispatch, u4);
			if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
		}
		if (batch > 5u) {
			let rg5 = reduceRow(invocation, dispatch, g5);
			let ru5 = reduceRow(invocation, dispatch, u5);
			if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
		}
		if (batch > 6u) {
			let rg6 = reduceRow(invocation, dispatch, g6);
			let ru6 = reduceRow(invocation, dispatch, u6);
			if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
		}
		if (batch > 7u) {
			let rg7 = reduceRow(invocation, dispatch, g7);
			let ru7 = reduceRow(invocation, dispatch, u7);
			if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
		}
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q80BatchTile,
					WGSL_ACTIVATION,
					WGSL_PLACE,
				],
			}),
		}),
		Q5_0: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.Q5_0.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiplyDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeMultiplyDot,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.Q5_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.multiplyTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.Q5_0.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.multiplyTile,
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.Q5_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiplyDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.decodeMultiplyDot,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.Q5_0.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.Q5_0.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
		}),
		Q4_K: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.Q4_K.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiplyDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_K,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeMultiplyDot,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.Q4_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					WGSL_HALF,
					WGSL_QUANTIZED,
					createWGSLFragment({
						name: 'q4kMultiplyTile32',
						source: /* wgsl */ `
var<workgroup> sbD: array<f32, 32>;
var<workgroup> sbDm: array<f32, 32>;
var<workgroup> sbW1: array<u32, 32>;
var<workgroup> sbW2: array<u32, 32>;
var<workgroup> sbW3: array<u32, 32>;
var<workgroup> tW: array<vec4<f32>, 288>;
var<workgroup> tA: array<vec4<f32>, 288>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let lRow = local >> 3u;
	let lWord = local & 7u;
	let rOff = (local >> 4u) * 2u;
	let tOff = (local & 15u) * 2u;
	let sbs = shape.columns / 256u;
	let wRow = rowBase + lRow;
	let wRowValid = wRow < shape.rows;
	let wRowByte = shape.weights + wRow * sbs * 144u;
	let actRow = actBase + lRow;
	let aValid = actRow < shape.count;
	let aSrcBase = shape.source + actRow * shape.columns;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sbByte = wRowByte + sb * 144u;
		if (lWord == 0u) {
			var d = 0.0;
			var dm = 0.0;
			var w1 = 0u;
			var w2 = 0u;
			var w3 = 0u;
			if (wRowValid) {
				let w0 = readQ4KWord(sbByte);
				d = widenHalf(w0 & 0xffffu);
				dm = widenHalf(w0 >> 16u);
				w1 = readQ4KWord(sbByte + 4u);
				w2 = readQ4KWord(sbByte + 8u);
				w3 = readQ4KWord(sbByte + 12u);
			}
			sbD[lRow] = d;
			sbDm[lRow] = dm;
			sbW1[lRow] = w1;
			sbW2[lRow] = w2;
			sbW3[lRow] = w3;
		}
		workgroupBarrier();
		let d = sbD[lRow];
		let dm = sbDm[lRow];
		let w1 = sbW1[lRow];
		let w2 = sbW2[lRow];
		let w3 = sbW3[lRow];
		for (var run = 0u; run < 4u; run += 1u) {
			var wLo = vec4<f32>(0.0);
			var wHi = vec4<f32>(0.0);
			if (wRowValid) {
				let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
				let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
				let q = readQ4KWord(sbByte + 16u + run * 32u + lWord * 4u);
				let ql = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
				let qh = vec4<f32>(f32((q >> 4u) & 0xfu), f32((q >> 12u) & 0xfu), f32((q >> 20u) & 0xfu), f32((q >> 28u) & 0xfu));
				wLo = (d * f32(pm0.x)) * ql - vec4<f32>(dm * f32(pm0.y));
				wHi = (d * f32(pm1.x)) * qh - vec4<f32>(dm * f32(pm1.y));
			}
			let kCol0 = sb * 256u + run * 64u + lWord * 4u;
			var aLo = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0;
				aLo = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
			}
			tW[lRow * 9u + lWord] = wLo;
			tA[lRow * 9u + lWord] = aLo;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = tW[rOff * 9u + kv];
				let vw1 = tW[(rOff + 1u) * 9u + kv];
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 = s00 + dot(vw0, va0);
				s01 = s01 + dot(vw0, va1);
				s10 = s10 + dot(vw1, va0);
				s11 = s11 + dot(vw1, va1);
			}
			workgroupBarrier();
			var aHi = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0 + 32u;
				aHi = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
			}
			tW[lRow * 9u + lWord] = wHi;
			tA[lRow * 9u + lWord] = aHi;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = tW[rOff * 9u + kv];
				let vw1 = tW[(rOff + 1u) * 9u + kv];
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 = s00 + dot(vw0, va0);
				s01 = s01 + dot(vw0, va1);
				s10 = s10 + dot(vw1, va0);
				s11 = s11 + dot(vw1, va1);
			}
			workgroupBarrier();
		}
	}
	let r0 = rowBase + rOff;
	let r1 = r0 + 1u;
	let a0 = actBase + tOff;
	let a1 = a0 + 1u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
						variants: [
							{
								extensions: ['f16'],
								source: /* wgsl */ `
var<workgroup> sbD: array<f32, 32>;
var<workgroup> sbDm: array<f32, 32>;
var<workgroup> sbW1: array<u32, 32>;
var<workgroup> sbW2: array<u32, 32>;
var<workgroup> sbW3: array<u32, 32>;
var<workgroup> tW: array<vec4<f16>, 288>;
var<workgroup> tA: array<vec4<f32>, 288>;

fn tile32(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let actBase = dispatch.workgroup_id.y * 32u;
	let lRow = local >> 3u;
	let lWord = local & 7u;
	let rOff = (local >> 4u) * 2u;
	let tOff = (local & 15u) * 2u;
	let sbs = shape.columns / 256u;
	let wRow = rowBase + lRow;
	let wRowValid = wRow < shape.rows;
	let wRowByte = shape.weights + wRow * sbs * 144u;
	let actRow = actBase + lRow;
	let aValid = actRow < shape.count;
	let aSrcBase = shape.source + actRow * shape.columns;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sbByte = wRowByte + sb * 144u;
		if (lWord == 0u) {
			var d = 0.0;
			var dm = 0.0;
			var w1 = 0u;
			var w2 = 0u;
			var w3 = 0u;
			if (wRowValid) {
				let w0 = readQ4KWord(sbByte);
				d = widenHalf(w0 & 0xffffu);
				dm = widenHalf(w0 >> 16u);
				w1 = readQ4KWord(sbByte + 4u);
				w2 = readQ4KWord(sbByte + 8u);
				w3 = readQ4KWord(sbByte + 12u);
			}
			sbD[lRow] = d;
			sbDm[lRow] = dm;
			sbW1[lRow] = w1;
			sbW2[lRow] = w2;
			sbW3[lRow] = w3;
		}
		workgroupBarrier();
		let d = sbD[lRow];
		let dm = sbDm[lRow];
		let w1 = sbW1[lRow];
		let w2 = sbW2[lRow];
		let w3 = sbW3[lRow];
		for (var run = 0u; run < 4u; run += 1u) {
			var wLo = vec4<f32>(0.0);
			var wHi = vec4<f32>(0.0);
			if (wRowValid) {
				let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
				let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
				let q = readQ4KWord(sbByte + 16u + run * 32u + lWord * 4u);
				let ql = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
				let qh = vec4<f32>(f32((q >> 4u) & 0xfu), f32((q >> 12u) & 0xfu), f32((q >> 20u) & 0xfu), f32((q >> 28u) & 0xfu));
				wLo = (d * f32(pm0.x)) * ql - vec4<f32>(dm * f32(pm0.y));
				wHi = (d * f32(pm1.x)) * qh - vec4<f32>(dm * f32(pm1.y));
			}
			let kCol0 = sb * 256u + run * 64u + lWord * 4u;
			var aLo = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0;
				aLo = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
			}
			tW[lRow * 9u + lWord] = vec4<f16>(
				f16(clampHalf(wLo.x)),
				f16(clampHalf(wLo.y)),
				f16(clampHalf(wLo.z)),
				f16(clampHalf(wLo.w)),
			);
			tA[lRow * 9u + lWord] = aLo;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = vec4<f32>(tW[rOff * 9u + kv]);
				let vw1 = vec4<f32>(tW[(rOff + 1u) * 9u + kv]);
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 = s00 + dot(vw0, va0);
				s01 = s01 + dot(vw0, va1);
				s10 = s10 + dot(vw1, va0);
				s11 = s11 + dot(vw1, va1);
			}
			workgroupBarrier();
			var aHi = vec4<f32>(0.0);
			if (aValid) {
				let off = aSrcBase + kCol0 + 32u;
				aHi = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
			}
			tW[lRow * 9u + lWord] = vec4<f16>(
				f16(clampHalf(wHi.x)),
				f16(clampHalf(wHi.y)),
				f16(clampHalf(wHi.z)),
				f16(clampHalf(wHi.w)),
			);
			tA[lRow * 9u + lWord] = aHi;
			workgroupBarrier();
			for (var kv = 0u; kv < 8u; kv += 1u) {
				let vw0 = vec4<f32>(tW[rOff * 9u + kv]);
				let vw1 = vec4<f32>(tW[(rOff + 1u) * 9u + kv]);
				let va0 = tA[tOff * 9u + kv];
				let va1 = tA[(tOff + 1u) * 9u + kv];
				s00 = s00 + dot(vw0, va0);
				s01 = s01 + dot(vw0, va1);
				s10 = s10 + dot(vw1, va0);
				s11 = s11 + dot(vw1, va1);
			}
			workgroupBarrier();
		}
	}
	let r0 = rowBase + rOff;
	let r1 = r0 + 1u;
	let a0 = actBase + tOff;
	let a1 = a0 + 1u;
	if (a0 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a0 * shape.stride + r0] = s00; }
		if (r1 < shape.rows) { state[shape.destination + a0 * shape.stride + r1] = s10; }
	}
	if (a1 < shape.count) {
		if (r0 < shape.rows) { state[shape.destination + a1 * shape.stride + r0] = s01; }
		if (r1 < shape.rows) { state[shape.destination + a1 * shape.stride + r1] = s11; }
	}
}
`,
							},
						],
						uses: [WGSL_HALF, WGSL_FLOAT, FORWARD_FRAGMENTS.bytes],
					}),
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.Q4_K.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					WGSL_HALF,
					WGSL_QUANTIZED,
					createWGSLFragment({
						name: 'q4kMultiplyTile',
						source: /* wgsl */ `
var<workgroup> sbD: array<f32, 64>;
var<workgroup> sbDm: array<f32, 64>;
var<workgroup> sbW1: array<u32, 64>;
var<workgroup> sbW2: array<u32, 64>;
var<workgroup> sbW3: array<u32, 64>;
var<workgroup> tileWeights: array<f32, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let loader = local >> 2u;
	let quarter = local & 3u;
	let kOff = quarter * 4u;
	let rowGroup = local % 16u;
	let actGroup = local / 16u;
	let sbs = shape.columns / 256u;
	let wRow = rowBase + loader;
	let wRowValid = wRow < shape.rows;
	let wRowByte = shape.weights + wRow * sbs * 144u;
	let actRow = actBase + loader;
	let aValid = actRow < shape.count;
	let aSrcBase = shape.source + actRow * shape.columns;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sbByte = wRowByte + sb * 144u;
		if (quarter == 0u) {
			var d = 0.0;
			var dm = 0.0;
			var w1 = 0u;
			var w2 = 0u;
			var w3 = 0u;
			if (wRowValid) {
				let w0 = readQ4KWord(sbByte);
				d = widenHalf(w0 & 0xffffu);
				dm = widenHalf(w0 >> 16u);
				w1 = readQ4KWord(sbByte + 4u);
				w2 = readQ4KWord(sbByte + 8u);
				w3 = readQ4KWord(sbByte + 12u);
			}
			sbD[loader] = d;
			sbDm[loader] = dm;
			sbW1[loader] = w1;
			sbW2[loader] = w2;
			sbW3[loader] = w3;
		}
		workgroupBarrier();
		let d = sbD[loader];
		let dm = sbDm[loader];
		let w1 = sbW1[loader];
		let w2 = sbW2[loader];
		let w3 = sbW3[loader];
		for (var run = 0u; run < 4u; run += 1u) {
			let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
			let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
			let scaleLo = d * f32(pm0.x);
			let minLo = dm * f32(pm0.y);
			let scaleHi = d * f32(pm1.x);
			let minHi = dm * f32(pm1.y);
			for (var half = 0u; half < 2u; half += 1u) {
				var wLo = vec4<f32>(0.0);
				var wHi = vec4<f32>(0.0);
				if (wRowValid) {
					let q = readQ4KWord(sbByte + 16u + run * 32u + half * 16u + kOff);
					let ql = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
					let qh = vec4<f32>(f32((q >> 4u) & 0xfu), f32((q >> 12u) & 0xfu), f32((q >> 20u) & 0xfu), f32((q >> 28u) & 0xfu));
					wLo = scaleLo * ql - vec4<f32>(minLo);
					wHi = scaleHi * qh - vec4<f32>(minHi);
				}
				let kCol0 = sb * 256u + run * 64u + half * 16u + kOff;
				var aLo = vec4<f32>(0.0);
				if (aValid) {
					let off = aSrcBase + kCol0;
					aLo = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
				}
				tileWeights[kOff * 66u + loader] = wLo.x;
				tileWeights[(kOff + 1u) * 66u + loader] = wLo.y;
				tileWeights[(kOff + 2u) * 66u + loader] = wLo.z;
				tileWeights[(kOff + 3u) * 66u + loader] = wLo.w;
				tileInputs[kOff * 66u + loader] = aLo.x;
				tileInputs[(kOff + 1u) * 66u + loader] = aLo.y;
				tileInputs[(kOff + 2u) * 66u + loader] = aLo.z;
				tileInputs[(kOff + 3u) * 66u + loader] = aLo.w;
				workgroupBarrier();
				for (var lane = 0u; lane < 16u; lane += 1u) {
					let base = lane * 66u;
					let w = vec4<f32>(
						tileWeights[base + rowGroup],
						tileWeights[base + rowGroup + 16u],
						tileWeights[base + rowGroup + 32u],
						tileWeights[base + rowGroup + 48u],
					);
					let a0 = tileInputs[base + actGroup];
					let a1 = tileInputs[base + actGroup + 16u];
					let a2 = tileInputs[base + actGroup + 32u];
					let a3 = tileInputs[base + actGroup + 48u];
					s0 = s0 + w * a0;
					s1 = s1 + w * a1;
					s2 = s2 + w * a2;
					s3 = s3 + w * a3;
				}
				workgroupBarrier();
				var aHi = vec4<f32>(0.0);
				if (aValid) {
					let off = aSrcBase + kCol0 + 32u;
					aHi = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
				}
				tileWeights[kOff * 66u + loader] = wHi.x;
				tileWeights[(kOff + 1u) * 66u + loader] = wHi.y;
				tileWeights[(kOff + 2u) * 66u + loader] = wHi.z;
				tileWeights[(kOff + 3u) * 66u + loader] = wHi.w;
				tileInputs[kOff * 66u + loader] = aHi.x;
				tileInputs[(kOff + 1u) * 66u + loader] = aHi.y;
				tileInputs[(kOff + 2u) * 66u + loader] = aHi.z;
				tileInputs[(kOff + 3u) * 66u + loader] = aHi.w;
				workgroupBarrier();
				for (var lane = 0u; lane < 16u; lane += 1u) {
					let base = lane * 66u;
					let w = vec4<f32>(
						tileWeights[base + rowGroup],
						tileWeights[base + rowGroup + 16u],
						tileWeights[base + rowGroup + 32u],
						tileWeights[base + rowGroup + 48u],
					);
					let a0 = tileInputs[base + actGroup];
					let a1 = tileInputs[base + actGroup + 16u];
					let a2 = tileInputs[base + actGroup + 32u];
					let a3 = tileInputs[base + actGroup + 48u];
					s0 = s0 + w * a0;
					s1 = s1 + w * a1;
					s2 = s2 + w * a2;
					s3 = s3 + w * a3;
				}
				workgroupBarrier();
			}
		}
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let act0 = actBase + actGroup;
	let act1 = act0 + 16u;
	let act2 = act0 + 32u;
	let act3 = act0 + 48u;
	if (act0 < shape.count) {
		let base = shape.destination + act0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (act1 < shape.count) {
		let base = shape.destination + act1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (act2 < shape.count) {
		let base = shape.destination + act2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (act3 < shape.count) {
		let base = shape.destination + act3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
						variants: [
							{
								extensions: ['f16'],
								source: /* wgsl */ `
var<workgroup> sbD: array<f32, 64>;
var<workgroup> sbDm: array<f32, 64>;
var<workgroup> sbW1: array<u32, 64>;
var<workgroup> sbW2: array<u32, 64>;
var<workgroup> sbW3: array<u32, 64>;
var<workgroup> tileWeights: array<f16, 1056>;
var<workgroup> tileInputs: array<f32, 1056>;

fn tile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let loader = local >> 2u;
	let quarter = local & 3u;
	let kOff = quarter * 4u;
	let rowGroup = local % 16u;
	let actGroup = local / 16u;
	let sbs = shape.columns / 256u;
	let wRow = rowBase + loader;
	let wRowValid = wRow < shape.rows;
	let wRowByte = shape.weights + wRow * sbs * 144u;
	let actRow = actBase + loader;
	let aValid = actRow < shape.count;
	let aSrcBase = shape.source + actRow * shape.columns;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	for (var sb = 0u; sb < sbs; sb += 1u) {
		let sbByte = wRowByte + sb * 144u;
		if (quarter == 0u) {
			var d = 0.0;
			var dm = 0.0;
			var w1 = 0u;
			var w2 = 0u;
			var w3 = 0u;
			if (wRowValid) {
				let w0 = readQ4KWord(sbByte);
				d = widenHalf(w0 & 0xffffu);
				dm = widenHalf(w0 >> 16u);
				w1 = readQ4KWord(sbByte + 4u);
				w2 = readQ4KWord(sbByte + 8u);
				w3 = readQ4KWord(sbByte + 12u);
			}
			sbD[loader] = d;
			sbDm[loader] = dm;
			sbW1[loader] = w1;
			sbW2[loader] = w2;
			sbW3[loader] = w3;
		}
		workgroupBarrier();
		let d = sbD[loader];
		let dm = sbDm[loader];
		let w1 = sbW1[loader];
		let w2 = sbW2[loader];
		let w3 = sbW3[loader];
		for (var run = 0u; run < 4u; run += 1u) {
			let pm0 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
			let pm1 = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
			let scaleLo = d * f32(pm0.x);
			let minLo = dm * f32(pm0.y);
			let scaleHi = d * f32(pm1.x);
			let minHi = dm * f32(pm1.y);
			for (var half = 0u; half < 2u; half += 1u) {
				var wLo = vec4<f32>(0.0);
				var wHi = vec4<f32>(0.0);
				if (wRowValid) {
					let q = readQ4KWord(sbByte + 16u + run * 32u + half * 16u + kOff);
					let ql = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
					let qh = vec4<f32>(f32((q >> 4u) & 0xfu), f32((q >> 12u) & 0xfu), f32((q >> 20u) & 0xfu), f32((q >> 28u) & 0xfu));
					wLo = scaleLo * ql - vec4<f32>(minLo);
					wHi = scaleHi * qh - vec4<f32>(minHi);
				}
				let kCol0 = sb * 256u + run * 64u + half * 16u + kOff;
				var aLo = vec4<f32>(0.0);
				if (aValid) {
					let off = aSrcBase + kCol0;
					aLo = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
				}
				tileWeights[kOff * 66u + loader] = f16(clampHalf(wLo.x));
				tileWeights[(kOff + 1u) * 66u + loader] = f16(clampHalf(wLo.y));
				tileWeights[(kOff + 2u) * 66u + loader] = f16(clampHalf(wLo.z));
				tileWeights[(kOff + 3u) * 66u + loader] = f16(clampHalf(wLo.w));
				tileInputs[kOff * 66u + loader] = aLo.x;
				tileInputs[(kOff + 1u) * 66u + loader] = aLo.y;
				tileInputs[(kOff + 2u) * 66u + loader] = aLo.z;
				tileInputs[(kOff + 3u) * 66u + loader] = aLo.w;
				workgroupBarrier();
				for (var lane = 0u; lane < 16u; lane += 1u) {
					let base = lane * 66u;
					let w = vec4<f32>(
						f32(tileWeights[base + rowGroup]),
						f32(tileWeights[base + rowGroup + 16u]),
						f32(tileWeights[base + rowGroup + 32u]),
						f32(tileWeights[base + rowGroup + 48u]),
					);
					let a0 = tileInputs[base + actGroup];
					let a1 = tileInputs[base + actGroup + 16u];
					let a2 = tileInputs[base + actGroup + 32u];
					let a3 = tileInputs[base + actGroup + 48u];
					s0 = s0 + w * a0;
					s1 = s1 + w * a1;
					s2 = s2 + w * a2;
					s3 = s3 + w * a3;
				}
				workgroupBarrier();
				var aHi = vec4<f32>(0.0);
				if (aValid) {
					let off = aSrcBase + kCol0 + 32u;
					aHi = vec4<f32>(state[off], state[off + 1u], state[off + 2u], state[off + 3u]);
				}
				tileWeights[kOff * 66u + loader] = f16(clampHalf(wHi.x));
				tileWeights[(kOff + 1u) * 66u + loader] = f16(clampHalf(wHi.y));
				tileWeights[(kOff + 2u) * 66u + loader] = f16(clampHalf(wHi.z));
				tileWeights[(kOff + 3u) * 66u + loader] = f16(clampHalf(wHi.w));
				tileInputs[kOff * 66u + loader] = aHi.x;
				tileInputs[(kOff + 1u) * 66u + loader] = aHi.y;
				tileInputs[(kOff + 2u) * 66u + loader] = aHi.z;
				tileInputs[(kOff + 3u) * 66u + loader] = aHi.w;
				workgroupBarrier();
				for (var lane = 0u; lane < 16u; lane += 1u) {
					let base = lane * 66u;
					let w = vec4<f32>(
						f32(tileWeights[base + rowGroup]),
						f32(tileWeights[base + rowGroup + 16u]),
						f32(tileWeights[base + rowGroup + 32u]),
						f32(tileWeights[base + rowGroup + 48u]),
					);
					let a0 = tileInputs[base + actGroup];
					let a1 = tileInputs[base + actGroup + 16u];
					let a2 = tileInputs[base + actGroup + 32u];
					let a3 = tileInputs[base + actGroup + 48u];
					s0 = s0 + w * a0;
					s1 = s1 + w * a1;
					s2 = s2 + w * a2;
					s3 = s3 + w * a3;
				}
				workgroupBarrier();
			}
		}
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let r2 = r0 + 32u;
	let r3 = r0 + 48u;
	let act0 = actBase + actGroup;
	let act1 = act0 + 16u;
	let act2 = act0 + 32u;
	let act3 = act0 + 48u;
	if (act0 < shape.count) {
		let base = shape.destination + act0 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s0.x; }
		if (r1 < shape.rows) { state[base + r1] = s0.y; }
		if (r2 < shape.rows) { state[base + r2] = s0.z; }
		if (r3 < shape.rows) { state[base + r3] = s0.w; }
	}
	if (act1 < shape.count) {
		let base = shape.destination + act1 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s1.x; }
		if (r1 < shape.rows) { state[base + r1] = s1.y; }
		if (r2 < shape.rows) { state[base + r2] = s1.z; }
		if (r3 < shape.rows) { state[base + r3] = s1.w; }
	}
	if (act2 < shape.count) {
		let base = shape.destination + act2 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s2.x; }
		if (r1 < shape.rows) { state[base + r1] = s2.y; }
		if (r2 < shape.rows) { state[base + r2] = s2.z; }
		if (r3 < shape.rows) { state[base + r3] = s2.w; }
	}
	if (act3 < shape.count) {
		let base = shape.destination + act3 * shape.stride;
		if (r0 < shape.rows) { state[base + r0] = s3.x; }
		if (r1 < shape.rows) { state[base + r1] = s3.y; }
		if (r2 < shape.rows) { state[base + r2] = s3.z; }
		if (r3 < shape.rows) { state[base + r3] = s3.w; }
	}
}
`,
							},
						],
						uses: [WGSL_HALF, WGSL_FLOAT, FORWARD_FRAGMENTS.bytes],
					}),
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.Q4_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sum = 0.0;
		if (live) {
			sum = dotRow(row, lane, shape.source);
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + row);
		return;
	}
	let sbs = shape.columns / 256u;
	let rowWord = (shape.weights >> 2u) + row * sbs * 36u;
	let run = lane / 8u;
	let k = lane & 7u;
	let idxLow = run * 16u + k;
	let idxHigh = idxLow + 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let sw = rowWord + sb * 36u;
				let w0 = weights[sw];
				let d = widenHalf(w0 & 0xffffu);
				let dmin = widenHalf(w0 >> 16u);
				let w1 = weights[sw + 1u];
				let w2 = weights[sw + 2u];
				let w3 = weights[sw + 3u];
				let pmLow = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
				let pmHigh = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
				let spLow = d * f32(pmLow.x);
				let shLow = vec4<f32>(dmin * f32(pmLow.y));
				let spHigh = d * f32(pmHigh.x);
				let shHigh = vec4<f32>(dmin * f32(pmHigh.y));
				let qword = weights[sw + 4u + lane];
				let q4l = vec4<f32>(f32(qword & 0xfu), f32((qword >> 8u) & 0xfu), f32((qword >> 16u) & 0xfu), f32((qword >> 24u) & 0xfu));
				let q4h = vec4<f32>(f32((qword >> 4u) & 0xfu), f32((qword >> 12u) & 0xfu), f32((qword >> 20u) & 0xfu), f32((qword >> 28u) & 0xfu));
				let wl = spLow * q4l - shLow;
				let wh = spHigh * q4h - shHigh;
				s0 = s0 + dot(wl, actTile256[idxLow]) + dot(wh, actTile256[idxHigh]);
				s1 = s1 + dot(wl, actTile256[64u + idxLow]) + dot(wh, actTile256[64u + idxHigh]);
				s2 = s2 + dot(wl, actTile256[128u + idxLow]) + dot(wh, actTile256[128u + idxHigh]);
				s3 = s3 + dot(wl, actTile256[192u + idxLow]) + dot(wh, actTile256[192u + idxHigh]);
				s4 = s4 + dot(wl, actTile256[256u + idxLow]) + dot(wh, actTile256[256u + idxHigh]);
				s5 = s5 + dot(wl, actTile256[320u + idxLow]) + dot(wh, actTile256[320u + idxHigh]);
				s6 = s6 + dot(wl, actTile256[384u + idxLow]) + dot(wh, actTile256[384u + idxHigh]);
				s7 = s7 + dot(wl, actTile256[448u + idxLow]) + dot(wh, actTile256[448u + idxHigh]);
			}
			workgroupBarrier();
		}
		writeRow(invocation, dispatch, live, s0, shape.destination + actBase * shape.stride + row);
		if (batch > 1u) { writeRow(invocation, dispatch, live, s1, shape.destination + (actBase + 1u) * shape.stride + row); }
		if (batch > 2u) { writeRow(invocation, dispatch, live, s2, shape.destination + (actBase + 2u) * shape.stride + row); }
		if (batch > 3u) { writeRow(invocation, dispatch, live, s3, shape.destination + (actBase + 3u) * shape.stride + row); }
		if (batch > 4u) { writeRow(invocation, dispatch, live, s4, shape.destination + (actBase + 4u) * shape.stride + row); }
		if (batch > 5u) { writeRow(invocation, dispatch, live, s5, shape.destination + (actBase + 5u) * shape.stride + row); }
		if (batch > 6u) { writeRow(invocation, dispatch, live, s6, shape.destination + (actBase + 6u) * shape.stride + row); }
		if (batch > 7u) { writeRow(invocation, dispatch, live, s7, shape.destination + (actBase + 7u) * shape.stride + row); }
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q4kBatchTile,
					WGSL_PLACE,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.Q4_K.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_K,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.Q4_K.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			sumGate = dotRow(row, lane, shape.source);
			sumUp = dotRow(row + shape.rows, lane, shape.source);
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + row] = computeSwiglu(g, u);
		}
		return;
	}
	let sbs = shape.columns / 256u;
	let rowStride = sbs * 36u;
	let gWord = (shape.weights >> 2u) + row * rowStride;
	let uWord = (shape.weights >> 2u) + (row + shape.rows) * rowStride;
	let run = lane / 8u;
	let k = lane & 7u;
	let idxLow = run * 16u + k;
	let idxHigh = idxLow + 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let swG = gWord + sb * 36u;
				let gw0 = weights[swG];
				let gd = widenHalf(gw0 & 0xffffu);
				let gdmin = widenHalf(gw0 >> 16u);
				let gw1 = weights[swG + 1u];
				let gw2 = weights[swG + 2u];
				let gw3 = weights[swG + 3u];
				let gpmLow = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run);
				let gpmHigh = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run + 1u);
				let gq = weights[swG + 4u + lane];
				let gq4l = vec4<f32>(f32(gq & 0xfu), f32((gq >> 8u) & 0xfu), f32((gq >> 16u) & 0xfu), f32((gq >> 24u) & 0xfu));
				let gq4h = vec4<f32>(f32((gq >> 4u) & 0xfu), f32((gq >> 12u) & 0xfu), f32((gq >> 20u) & 0xfu), f32((gq >> 28u) & 0xfu));
				let wlG = (gd * f32(gpmLow.x)) * gq4l - vec4<f32>(gdmin * f32(gpmLow.y));
				let whG = (gd * f32(gpmHigh.x)) * gq4h - vec4<f32>(gdmin * f32(gpmHigh.y));

				let swU = uWord + sb * 36u;
				let uw0 = weights[swU];
				let ud = widenHalf(uw0 & 0xffffu);
				let udmin = widenHalf(uw0 >> 16u);
				let uw1 = weights[swU + 1u];
				let uw2 = weights[swU + 2u];
				let uw3 = weights[swU + 3u];
				let upmLow = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run);
				let upmHigh = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run + 1u);
				let uq = weights[swU + 4u + lane];
				let uq4l = vec4<f32>(f32(uq & 0xfu), f32((uq >> 8u) & 0xfu), f32((uq >> 16u) & 0xfu), f32((uq >> 24u) & 0xfu));
				let uq4h = vec4<f32>(f32((uq >> 4u) & 0xfu), f32((uq >> 12u) & 0xfu), f32((uq >> 20u) & 0xfu), f32((uq >> 28u) & 0xfu));
				let wlU = (ud * f32(upmLow.x)) * uq4l - vec4<f32>(udmin * f32(upmLow.y));
				let whU = (ud * f32(upmHigh.x)) * uq4h - vec4<f32>(udmin * f32(upmHigh.y));

				let xl0 = actTile256[idxLow];
				let xh0 = actTile256[idxHigh];
				g0 = g0 + dot(wlG, xl0) + dot(whG, xh0);
				u0 = u0 + dot(wlU, xl0) + dot(whU, xh0);
				let xl1 = actTile256[64u + idxLow];
				let xh1 = actTile256[64u + idxHigh];
				g1 = g1 + dot(wlG, xl1) + dot(whG, xh1);
				u1 = u1 + dot(wlU, xl1) + dot(whU, xh1);
				let xl2 = actTile256[128u + idxLow];
				let xh2 = actTile256[128u + idxHigh];
				g2 = g2 + dot(wlG, xl2) + dot(whG, xh2);
				u2 = u2 + dot(wlU, xl2) + dot(whU, xh2);
				let xl3 = actTile256[192u + idxLow];
				let xh3 = actTile256[192u + idxHigh];
				g3 = g3 + dot(wlG, xl3) + dot(whG, xh3);
				u3 = u3 + dot(wlU, xl3) + dot(whU, xh3);
				let xl4 = actTile256[256u + idxLow];
				let xh4 = actTile256[256u + idxHigh];
				g4 = g4 + dot(wlG, xl4) + dot(whG, xh4);
				u4 = u4 + dot(wlU, xl4) + dot(whU, xh4);
				let xl5 = actTile256[320u + idxLow];
				let xh5 = actTile256[320u + idxHigh];
				g5 = g5 + dot(wlG, xl5) + dot(whG, xh5);
				u5 = u5 + dot(wlU, xl5) + dot(whU, xh5);
				let xl6 = actTile256[384u + idxLow];
				let xh6 = actTile256[384u + idxHigh];
				g6 = g6 + dot(wlG, xl6) + dot(whG, xh6);
				u6 = u6 + dot(wlU, xl6) + dot(whU, xh6);
				let xl7 = actTile256[448u + idxLow];
				let xh7 = actTile256[448u + idxHigh];
				g7 = g7 + dot(wlG, xl7) + dot(whG, xh7);
				u7 = u7 + dot(wlU, xl7) + dot(whU, xh7);
			}
			workgroupBarrier();
		}
		let rg0 = reduceRow(invocation, dispatch, g0);
		let ru0 = reduceRow(invocation, dispatch, u0);
		if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
		if (batch > 1u) {
			let rg1 = reduceRow(invocation, dispatch, g1);
			let ru1 = reduceRow(invocation, dispatch, u1);
			if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
		}
		if (batch > 2u) {
			let rg2 = reduceRow(invocation, dispatch, g2);
			let ru2 = reduceRow(invocation, dispatch, u2);
			if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
		}
		if (batch > 3u) {
			let rg3 = reduceRow(invocation, dispatch, g3);
			let ru3 = reduceRow(invocation, dispatch, u3);
			if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
		}
		if (batch > 4u) {
			let rg4 = reduceRow(invocation, dispatch, g4);
			let ru4 = reduceRow(invocation, dispatch, u4);
			if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
		}
		if (batch > 5u) {
			let rg5 = reduceRow(invocation, dispatch, g5);
			let ru5 = reduceRow(invocation, dispatch, u5);
			if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
		}
		if (batch > 6u) {
			let rg6 = reduceRow(invocation, dispatch, g6);
			let ru6 = reduceRow(invocation, dispatch, u6);
			if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
		}
		if (batch > 7u) {
			let rg7 = reduceRow(invocation, dispatch, g7);
			let ru7 = reduceRow(invocation, dispatch, u7);
			if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
		}
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q4kBatchTile,
					WGSL_ACTIVATION,
					WGSL_PLACE,
				],
			}),
		}),
		Q6_K: Object.freeze({
			decode: createWGSLProgram({
				name: 'multiply.Q6_K.decode',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeMultiplyDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_K,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeMultiplyDot,
				],
			}),
			tile32: createWGSLProgram({
				name: 'multiply.Q6_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.multiplyTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'multiply.Q6_K.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.multiplyTile,
				],
			}),
			fast: createWGSLProgram({
				name: 'multiply.Q6_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sum = 0.0;
		if (live) {
			sum = dotRow(row, lane, shape.source);
		}
		writeRow(invocation, dispatch, live, sum, shape.destination + row);
		return;
	}
	let sbs = shape.columns / 256u;
	let rowByte = shape.weights + row * sbs * 210u;
	let scShift = (lane >> 4u) * 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256F(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let st = rowByte + sb * 210u;
				let d = widenHalf(readHalfAligned(st + 208u));
				let wA0 = readByte(st + lane);
				let wA1 = readByte(st + 32u + lane);
				let wB0 = readByte(st + 64u + lane);
				let wB1 = readByte(st + 96u + lane);
				let qh0 = readByte(st + 128u + lane);
				let qh1 = readByte(st + 160u + lane);
				let f0 = f32(signByte((readHalfAligned(st + 192u) >> scShift) & 0xffu));
				let f1 = f32(signByte((readHalfAligned(st + 194u) >> scShift) & 0xffu));
				let f2 = f32(signByte((readHalfAligned(st + 196u) >> scShift) & 0xffu));
				let f3 = f32(signByte((readHalfAligned(st + 198u) >> scShift) & 0xffu));
				let f4 = f32(signByte((readHalfAligned(st + 200u) >> scShift) & 0xffu));
				let f5 = f32(signByte((readHalfAligned(st + 202u) >> scShift) & 0xffu));
				let f6 = f32(signByte((readHalfAligned(st + 204u) >> scShift) & 0xffu));
				let f7 = f32(signByte((readHalfAligned(st + 206u) >> scShift) & 0xffu));
				let qa = vec4<f32>(unpackQ6KQuad(wA0, wA1, qh0));
				let qb = vec4<f32>(unpackQ6KQuad(wB0, wB1, qh1));
				let q0 = f0 * qa.x;
				let q1 = f1 * qa.y;
				let q2 = f2 * qa.z;
				let q3 = f3 * qa.w;
				let q4 = f4 * qb.x;
				let q5 = f5 * qb.y;
				let q6 = f6 * qb.z;
				let q7 = f7 * qb.w;
				let a0 = lane;
				s0 = s0 + d * (q0 * actTile256F[a0] + q1 * actTile256F[a0 + 32u] + q2 * actTile256F[a0 + 64u] + q3 * actTile256F[a0 + 96u] + q4 * actTile256F[a0 + 128u] + q5 * actTile256F[a0 + 160u] + q6 * actTile256F[a0 + 192u] + q7 * actTile256F[a0 + 224u]);
				let a1 = 256u + lane;
				s1 = s1 + d * (q0 * actTile256F[a1] + q1 * actTile256F[a1 + 32u] + q2 * actTile256F[a1 + 64u] + q3 * actTile256F[a1 + 96u] + q4 * actTile256F[a1 + 128u] + q5 * actTile256F[a1 + 160u] + q6 * actTile256F[a1 + 192u] + q7 * actTile256F[a1 + 224u]);
				let a2 = 512u + lane;
				s2 = s2 + d * (q0 * actTile256F[a2] + q1 * actTile256F[a2 + 32u] + q2 * actTile256F[a2 + 64u] + q3 * actTile256F[a2 + 96u] + q4 * actTile256F[a2 + 128u] + q5 * actTile256F[a2 + 160u] + q6 * actTile256F[a2 + 192u] + q7 * actTile256F[a2 + 224u]);
				let a3 = 768u + lane;
				s3 = s3 + d * (q0 * actTile256F[a3] + q1 * actTile256F[a3 + 32u] + q2 * actTile256F[a3 + 64u] + q3 * actTile256F[a3 + 96u] + q4 * actTile256F[a3 + 128u] + q5 * actTile256F[a3 + 160u] + q6 * actTile256F[a3 + 192u] + q7 * actTile256F[a3 + 224u]);
				let a4 = 1024u + lane;
				s4 = s4 + d * (q0 * actTile256F[a4] + q1 * actTile256F[a4 + 32u] + q2 * actTile256F[a4 + 64u] + q3 * actTile256F[a4 + 96u] + q4 * actTile256F[a4 + 128u] + q5 * actTile256F[a4 + 160u] + q6 * actTile256F[a4 + 192u] + q7 * actTile256F[a4 + 224u]);
				let a5 = 1280u + lane;
				s5 = s5 + d * (q0 * actTile256F[a5] + q1 * actTile256F[a5 + 32u] + q2 * actTile256F[a5 + 64u] + q3 * actTile256F[a5 + 96u] + q4 * actTile256F[a5 + 128u] + q5 * actTile256F[a5 + 160u] + q6 * actTile256F[a5 + 192u] + q7 * actTile256F[a5 + 224u]);
				let a6 = 1536u + lane;
				s6 = s6 + d * (q0 * actTile256F[a6] + q1 * actTile256F[a6 + 32u] + q2 * actTile256F[a6 + 64u] + q3 * actTile256F[a6 + 96u] + q4 * actTile256F[a6 + 128u] + q5 * actTile256F[a6 + 160u] + q6 * actTile256F[a6 + 192u] + q7 * actTile256F[a6 + 224u]);
				let a7 = 1792u + lane;
				s7 = s7 + d * (q0 * actTile256F[a7] + q1 * actTile256F[a7 + 32u] + q2 * actTile256F[a7 + 64u] + q3 * actTile256F[a7 + 96u] + q4 * actTile256F[a7 + 128u] + q5 * actTile256F[a7 + 160u] + q6 * actTile256F[a7 + 192u] + q7 * actTile256F[a7 + 224u]);
			}
			workgroupBarrier();
		}
		writeRow(invocation, dispatch, live, s0, shape.destination + actBase * shape.stride + row);
		if (batch > 1u) { writeRow(invocation, dispatch, live, s1, shape.destination + (actBase + 1u) * shape.stride + row); }
		if (batch > 2u) { writeRow(invocation, dispatch, live, s2, shape.destination + (actBase + 2u) * shape.stride + row); }
		if (batch > 3u) { writeRow(invocation, dispatch, live, s3, shape.destination + (actBase + 3u) * shape.stride + row); }
		if (batch > 4u) { writeRow(invocation, dispatch, live, s4, shape.destination + (actBase + 4u) * shape.stride + row); }
		if (batch > 5u) { writeRow(invocation, dispatch, live, s5, shape.destination + (actBase + 5u) * shape.stride + row); }
		if (batch > 6u) { writeRow(invocation, dispatch, live, s6, shape.destination + (actBase + 6u) * shape.stride + row); }
		if (batch > 7u) { writeRow(invocation, dispatch, live, s7, shape.destination + (actBase + 7u) * shape.stride + row); }
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q6kBatchTile,
					WGSL_PLACE,
				],
			}),
			gate: createWGSLProgram({
				name: 'multiply.Q6_K.gate',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeGateDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_K,
					FORWARD_FRAGMENTS.row,
					FORWARD_FRAGMENTS.decodeGateDot,
				],
			}),
			gateFast: createWGSLProgram({
				name: 'multiply.Q6_K.gateFast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	if (shape.count == 1u) {
		var sumGate = 0.0;
		var sumUp = 0.0;
		if (live) {
			sumGate = dotRow(row, lane, shape.source);
			sumUp = dotRow(row + shape.rows, lane, shape.source);
		}
		let g = reduceRow(invocation, dispatch, sumGate);
		let u = reduceRow(invocation, dispatch, sumUp);
		if (live && lane == 0u) {
			state[shape.destination + row] = computeSwiglu(g, u);
		}
		return;
	}
	let sbs = shape.columns / 256u;
	let rowBytes = sbs * 210u;
	let gByte = shape.weights + row * rowBytes;
	let uByte = shape.weights + (row + shape.rows) * rowBytes;
	let scShift = (lane >> 4u) * 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256F(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let gSt = gByte + sb * 210u;
				let gd = widenHalf(readHalfAligned(gSt + 208u));
				let gA0 = readByte(gSt + lane);
				let gA1 = readByte(gSt + 32u + lane);
				let gB0 = readByte(gSt + 64u + lane);
				let gB1 = readByte(gSt + 96u + lane);
				let gqh0 = readByte(gSt + 128u + lane);
				let gqh1 = readByte(gSt + 160u + lane);
				let gq0 = f32(signByte((readHalfAligned(gSt + 192u) >> scShift) & 0xffu)) * f32(i32((gA0 & 0xfu) | ((gqh0 & 3u) << 4u)) - 32);
				let gq1 = f32(signByte((readHalfAligned(gSt + 194u) >> scShift) & 0xffu)) * f32(i32((gA1 & 0xfu) | (((gqh0 >> 2u) & 3u) << 4u)) - 32);
				let gq2 = f32(signByte((readHalfAligned(gSt + 196u) >> scShift) & 0xffu)) * f32(i32((gA0 >> 4u) | (((gqh0 >> 4u) & 3u) << 4u)) - 32);
				let gq3 = f32(signByte((readHalfAligned(gSt + 198u) >> scShift) & 0xffu)) * f32(i32((gA1 >> 4u) | (((gqh0 >> 6u) & 3u) << 4u)) - 32);
				let gq4 = f32(signByte((readHalfAligned(gSt + 200u) >> scShift) & 0xffu)) * f32(i32((gB0 & 0xfu) | ((gqh1 & 3u) << 4u)) - 32);
				let gq5 = f32(signByte((readHalfAligned(gSt + 202u) >> scShift) & 0xffu)) * f32(i32((gB1 & 0xfu) | (((gqh1 >> 2u) & 3u) << 4u)) - 32);
				let gq6 = f32(signByte((readHalfAligned(gSt + 204u) >> scShift) & 0xffu)) * f32(i32((gB0 >> 4u) | (((gqh1 >> 4u) & 3u) << 4u)) - 32);
				let gq7 = f32(signByte((readHalfAligned(gSt + 206u) >> scShift) & 0xffu)) * f32(i32((gB1 >> 4u) | (((gqh1 >> 6u) & 3u) << 4u)) - 32);

				let uSt = uByte + sb * 210u;
				let ud = widenHalf(readHalfAligned(uSt + 208u));
				let uA0 = readByte(uSt + lane);
				let uA1 = readByte(uSt + 32u + lane);
				let uB0 = readByte(uSt + 64u + lane);
				let uB1 = readByte(uSt + 96u + lane);
				let uqh0 = readByte(uSt + 128u + lane);
				let uqh1 = readByte(uSt + 160u + lane);
				let uq0 = f32(signByte((readHalfAligned(uSt + 192u) >> scShift) & 0xffu)) * f32(i32((uA0 & 0xfu) | ((uqh0 & 3u) << 4u)) - 32);
				let uq1 = f32(signByte((readHalfAligned(uSt + 194u) >> scShift) & 0xffu)) * f32(i32((uA1 & 0xfu) | (((uqh0 >> 2u) & 3u) << 4u)) - 32);
				let uq2 = f32(signByte((readHalfAligned(uSt + 196u) >> scShift) & 0xffu)) * f32(i32((uA0 >> 4u) | (((uqh0 >> 4u) & 3u) << 4u)) - 32);
				let uq3 = f32(signByte((readHalfAligned(uSt + 198u) >> scShift) & 0xffu)) * f32(i32((uA1 >> 4u) | (((uqh0 >> 6u) & 3u) << 4u)) - 32);
				let uq4 = f32(signByte((readHalfAligned(uSt + 200u) >> scShift) & 0xffu)) * f32(i32((uB0 & 0xfu) | ((uqh1 & 3u) << 4u)) - 32);
				let uq5 = f32(signByte((readHalfAligned(uSt + 202u) >> scShift) & 0xffu)) * f32(i32((uB1 & 0xfu) | (((uqh1 >> 2u) & 3u) << 4u)) - 32);
				let uq6 = f32(signByte((readHalfAligned(uSt + 204u) >> scShift) & 0xffu)) * f32(i32((uB0 >> 4u) | (((uqh1 >> 4u) & 3u) << 4u)) - 32);
				let uq7 = f32(signByte((readHalfAligned(uSt + 206u) >> scShift) & 0xffu)) * f32(i32((uB1 >> 4u) | (((uqh1 >> 6u) & 3u) << 4u)) - 32);

				for (var a = 0u; a < 8u; a += 1u) {
					let ab = a * 256u + lane;
					let x0 = actTile256F[ab];
					let x1 = actTile256F[ab + 32u];
					let x2 = actTile256F[ab + 64u];
					let x3 = actTile256F[ab + 96u];
					let x4 = actTile256F[ab + 128u];
					let x5 = actTile256F[ab + 160u];
					let x6 = actTile256F[ab + 192u];
					let x7 = actTile256F[ab + 224u];
					let gAcc = gd * (gq0 * x0 + gq1 * x1 + gq2 * x2 + gq3 * x3 + gq4 * x4 + gq5 * x5 + gq6 * x6 + gq7 * x7);
					let uAcc = ud * (uq0 * x0 + uq1 * x1 + uq2 * x2 + uq3 * x3 + uq4 * x4 + uq5 * x5 + uq6 * x6 + uq7 * x7);
					switch a {
						case 0u: { g0 = g0 + gAcc; u0 = u0 + uAcc; }
						case 1u: { g1 = g1 + gAcc; u1 = u1 + uAcc; }
						case 2u: { g2 = g2 + gAcc; u2 = u2 + uAcc; }
						case 3u: { g3 = g3 + gAcc; u3 = u3 + uAcc; }
						case 4u: { g4 = g4 + gAcc; u4 = u4 + uAcc; }
						case 5u: { g5 = g5 + gAcc; u5 = u5 + uAcc; }
						case 6u: { g6 = g6 + gAcc; u6 = u6 + uAcc; }
						default: { g7 = g7 + gAcc; u7 = u7 + uAcc; }
					}
				}
			}
			workgroupBarrier();
		}
		let rg0 = reduceRow(invocation, dispatch, g0);
		let ru0 = reduceRow(invocation, dispatch, u0);
		if (live && lane == 0u) { state[shape.destination + actBase * shape.stride + row] = computeSwiglu(rg0, ru0); }
		if (batch > 1u) {
			let rg1 = reduceRow(invocation, dispatch, g1);
			let ru1 = reduceRow(invocation, dispatch, u1);
			if (live && lane == 0u) { state[shape.destination + (actBase + 1u) * shape.stride + row] = computeSwiglu(rg1, ru1); }
		}
		if (batch > 2u) {
			let rg2 = reduceRow(invocation, dispatch, g2);
			let ru2 = reduceRow(invocation, dispatch, u2);
			if (live && lane == 0u) { state[shape.destination + (actBase + 2u) * shape.stride + row] = computeSwiglu(rg2, ru2); }
		}
		if (batch > 3u) {
			let rg3 = reduceRow(invocation, dispatch, g3);
			let ru3 = reduceRow(invocation, dispatch, u3);
			if (live && lane == 0u) { state[shape.destination + (actBase + 3u) * shape.stride + row] = computeSwiglu(rg3, ru3); }
		}
		if (batch > 4u) {
			let rg4 = reduceRow(invocation, dispatch, g4);
			let ru4 = reduceRow(invocation, dispatch, u4);
			if (live && lane == 0u) { state[shape.destination + (actBase + 4u) * shape.stride + row] = computeSwiglu(rg4, ru4); }
		}
		if (batch > 5u) {
			let rg5 = reduceRow(invocation, dispatch, g5);
			let ru5 = reduceRow(invocation, dispatch, u5);
			if (live && lane == 0u) { state[shape.destination + (actBase + 5u) * shape.stride + row] = computeSwiglu(rg5, ru5); }
		}
		if (batch > 6u) {
			let rg6 = reduceRow(invocation, dispatch, g6);
			let ru6 = reduceRow(invocation, dispatch, u6);
			if (live && lane == 0u) { state[shape.destination + (actBase + 6u) * shape.stride + row] = computeSwiglu(rg6, ru6); }
		}
		if (batch > 7u) {
			let rg7 = reduceRow(invocation, dispatch, g7);
			let ru7 = reduceRow(invocation, dispatch, u7);
			if (live && lane == 0u) { state[shape.destination + (actBase + 7u) * shape.stride + row] = computeSwiglu(rg7, ru7); }
		}
	}
`,
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiply },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.q6kBatchTile,
					WGSL_ACTIVATION,
					WGSL_PLACE,
				],
			}),
		}),
	}),
	transpose: Object.freeze({
		F32: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.F32.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [FORWARD_FRAGMENTS.readerF32, FORWARD_FRAGMENTS.decodeTranspose],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.F32.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					createWGSLFragment({
						name: 'transposeTile32F32',
						source: FORWARD_FRAGMENTS.transposeTile32.source,
					}),
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.F32.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					createWGSLFragment({
						name: 'transposeTileF32',
						source: FORWARD_FRAGMENTS.transposeTile.source,
					}),
				],
			}),
		}),
		BF16: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.BF16.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					FORWARD_FRAGMENTS.decodeTranspose,
				],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.BF16.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					FORWARD_FRAGMENTS.transposeTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.BF16.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					FORWARD_FRAGMENTS.transposeTile,
				],
			}),
		}),
		Q8_0: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.Q8_0.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.decodeTranspose,
				],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.Q8_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.q80TransposeTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.Q8_0.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.transposeTile,
				],
			}),
		}),
		Q5_0: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.Q5_0.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.decodeTranspose,
				],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.Q5_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.transposeTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.Q5_0.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.transposeTile,
				],
			}),
		}),
		Q4_K: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.Q4_K.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ4_K,
					FORWARD_FRAGMENTS.decodeTranspose,
				],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.Q4_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ4_K,
					FORWARD_FRAGMENTS.transposeTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.Q4_K.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ4_K,
					FORWARD_FRAGMENTS.transposeTile,
				],
			}),
		}),
		Q6_K: Object.freeze({
			decode: createWGSLProgram({
				name: 'transpose.Q6_K.decode',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdecodeTranspose(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.decodeTranspose,
				],
			}),
			tile32: createWGSLProgram({
				name: 'transpose.Q6_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.transposeTile32,
				],
			}),
			tile: createWGSLProgram({
				name: 'transpose.Q6_K.tile',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\ttile(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.transpose },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.transposeTile,
				],
			}),
		}),
	}),
	embed: Object.freeze({
		F32: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.F32.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.readerF32, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
		BF16: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.BF16.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerBF16, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
		Q8_0: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.Q8_0.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ8_0, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
		Q5_0: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.Q5_0.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ5_0, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
		Q4_K: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.Q4_K.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ4_K, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
		Q6_K: Object.freeze({
			main: createWGSLProgram({
				name: 'embed.Q6_K.main',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tembedRows(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.embed },
				uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ6_K, FORWARD_FRAGMENTS.embedRows],
			}),
		}),
	}),
	expert: Object.freeze({
		F32: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.F32.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.F32.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.F32.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.F32.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
		}),
		BF16: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.BF16.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotBF16,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.BF16.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerBF16,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.BF16.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.BF16.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
		}),
		Q8_0: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.Q8_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ8_0StrictExpert,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.Q8_0.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.Q8_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ8_0Fast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.Q8_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ8_0,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ8_0Fast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
		}),
		Q5_0: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.Q5_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.Q5_0.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ5_0,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.Q5_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.Q5_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
		}),
		Q4_K: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.Q4_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.expertBinding,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_K,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.Q4_K.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ4_K,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.Q4_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.expertBinding,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_KFast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.Q4_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertTile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					buckets: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.expertTile32Q4_K,
					FORWARD_FRAGMENTS.expertTile32Write,
				],
			}),
		}),
		Q6_K: Object.freeze({
			main: createWGSLProgram({
				name: 'expert.Q6_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ6_K,
					FORWARD_FRAGMENTS.lanes,
					FORWARD_FRAGMENTS.multiplyExpertsDot,
				],
			}),
			gradient: createWGSLProgram({
				name: 'expert.Q6_K.gradient',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tgradientExperts(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.readerQ6_K,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.gradientExperts,
				],
			}),
			fast: createWGSLProgram({
				name: 'expert.Q6_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tmultiplyExpertsFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertBinding,
					FORWARD_FRAGMENTS.dotQ6_KFast,
					FORWARD_FRAGMENTS.expertRowFast,
					FORWARD_FRAGMENTS.multiplyExpertsFast,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expert.Q6_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertTile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					weights: { access: 'read', element: 'u32' },
					buckets: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'expert', struct: PASS_SHAPES.expert },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.expertTile32Q6_K,
					FORWARD_FRAGMENTS.expertTile32Write,
				],
			}),
		}),
	}),
	expertGate: Object.freeze({
		F32: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.F32.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateF32,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.F32.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateF32,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.F32.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateF32,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
		}),
		BF16: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.BF16.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateBF16,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.BF16.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateBF16Fast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.BF16.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateBF16Fast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
		}),
		Q8_0: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.Q8_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					gateScales: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
					upScales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ8_0,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.Q8_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					gateScales: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
					upScales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ8_0Fast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.Q8_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					gateScales: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
					upScales: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ8_0Fast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
		}),
		Q5_0: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.Q5_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ5_0,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.Q5_0.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ5_0,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.Q5_0.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ5_0,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
		}),
		Q4_K: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.Q4_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.expertGateQ4_K,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.Q4_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.expertGateQ4_KFast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.Q4_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateTile32(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
					buckets: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [WGSL_HALF, WGSL_QUANTIZED, FORWARD_FRAGMENTS.expertGateTile32Q4_K],
			}),
		}),
		Q6_K: Object.freeze({
			main: createWGSLProgram({
				name: 'expertGate.Q6_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateMain(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ6_K,
					FORWARD_FRAGMENTS.expertGateDriver,
				],
			}),
			fast: createWGSLProgram({
				name: 'expertGate.Q6_K.fast',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ6_KFast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
			tile32: createWGSLProgram({
				name: 'expertGate.Q6_K.tile32',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\texpertGateFast(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'u32' },
					gateWeights: { access: 'read', element: 'u32' },
					upWeights: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.expertGate },
				uses: [
					FORWARD_FRAGMENTS.expertGateHelpers,
					FORWARD_FRAGMENTS.expertGateQ6_KFast,
					FORWARD_FRAGMENTS.expertGateFastDriver,
				],
			}),
		}),
	}),
	multiplyBitset: Object.freeze({
		F32: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.F32.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.F32.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.readerF32,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotF32,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
		BF16: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.BF16.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.BF16.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotBF16Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
		Q8_0: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.Q8_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ8_0Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.Q8_0.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					scales: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ8_0Fast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
		Q5_0: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.Q5_0.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.Q5_0.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ5_0,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
		Q4_K: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.Q4_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.Q4_K.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.stateFloat,
					WGSL_HALF,
					WGSL_QUANTIZED,
					FORWARD_FRAGMENTS.dotQ4_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
		Q6_K: Object.freeze({
			main: createWGSLProgram({
				name: 'multiplyBitset.Q6_K.main',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDot(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDot,
				],
			}),
			compact: createWGSLProgram({
				name: 'multiplyBitset.Q6_K.compact',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: '\tdecodeBitsetDotCompact(invocation, dispatch);',
				},
				slots: {
					state: { access: 'read_write', element: 'f32' },
					weights: { access: 'read', element: 'u32' },
					bitset: { access: 'read', element: 'u32' },
				},
				uniform: { name: 'shape', struct: PASS_SHAPES.multiplyBitset },
				uses: [
					FORWARD_FRAGMENTS.bytes,
					FORWARD_FRAGMENTS.stateFloat,
					FORWARD_FRAGMENTS.dotQ6_KFast,
					FORWARD_FRAGMENTS.rowFast,
					FORWARD_FRAGMENTS.multiplyBitsetMask,
					FORWARD_FRAGMENTS.multiplyBitsetDotCompact,
				],
			}),
		}),
	}),
})

/**
 * Maps each format-free graphics forward pass program, then each entry, to the `@orkestrel/wgsl`
 * program that runs it: 77 programs across the 27 pass programs `PassFamily` leaves out.
 *
 * @remarks
 * Every program names its entry `main` and takes its program name from its pass program and entry,
 * such as `normalize.main` or `select.topk2`. Each reads its uniform as `shape` over the
 * `PASS_SHAPES` struct of its pass program, and binds its slots in each pass program's slot
 * declaration order. A body reads its workgroup index through `WGSL_PLACE`, its workgroup sums
 * through `FORWARD_FRAGMENTS.sumRow` (exact deterministic reduction on `normalize`, `unit`,
 * `addNorm.main`, `deltaPrep`, and `deltaGateNorm`), `FORWARD_FRAGMENTS.sumRowFast`
 * (`addNorm.fast`), or `WGSL_SUM` (`pool`, `lora.project`, `adamw`), and its
 * workgroup maxima through `FORWARD_FRAGMENTS.peakRow` (`attend`, `route.combined`) or
 * `FORWARD_FRAGMENTS.peakBlock32` (`copy.slotsQ8_0`). `copy`,
 * `select`, and `route` bind the state as words; `outer` binds it read-only beside its `outGrad`
 * slot; `lora` and `adamw` bind their adapter and optimizer slots read-write. Every program runs 64
 * invocations except `outer`, `routeFused`, `expertBucket`, `multiplyLora`, `lora.projectFast`,
 * `attend.decode`, `attend.slotDecode`, `attend.slotsDecode`, `attend.slotsF16Decode`,
 * `attend.slotsQ8_0Fast`, and `attend.slotsQ8_0Decode`, which run 256. `rotate` splits into `main`, `inverse`, and `shift`, `copy` into `main`, `slot`,
 * `slots`, `slotsF16`, and `slotsQ8_0`, `addNorm` into `main` and `fast`,
 * `convolve` and `recur` into `main`, `slot`, and `slots`, `attend` into strict 2-pass `main`,
 * `slot`, and `slots` plus fast 1-pass tiled `fast`, `slotFast`, `slotsFast`, `slotsF16Fast`,
 * `slotsQ8_0Fast`, `decode`, `slotDecode`, `slotsDecode`, `slotsF16Decode`, and `slotsQ8_0Decode`,
 * `ropeCache` into `main` and `slot` (the rotated keys and the values copy into the `cache` slot),
 * `multiplyLora` into `fast1`, `fast`, `gateFast1`,
 * `gateFast`, `q4kFast1`, `q4kFast`, `q4kGateFast1`, and `q4kGateFast`,
 * `lora` into `project`, `projectFast`, and `accumulate`, `select` into `argmax1`, `argmax2`, `topk1`, `topk2`,
 * `mask`, and `bitset`, `adamw` into `norm`, `reduce`, and `update`, and `route` into `main`,
 * `tally`, and `combined`.
 *
 * `select.mask` runs one workgroup over `length` token ids read from its `entries` slot: it copies
 * each token's logit word at `source + id` to `destination + index`, then overwrites the logit with
 * the bits of `-3.4028234663852886e38`, so the top-k stages after it rank every listed token last
 * and the host adjusts the copied logits exactly. It moves words alone and runs no float
 * arithmetic. `select.bitset` sweeps `length` logits over `bitset` starting at `scratch` words
 * and overwrites every disallowed token (`((bitset >> (index & 31)) & 1) == 0`) with
 * `-3.4028234663852886e38`.
 *
 * `expertBucket.main` sorts the routed items of `state` by expert into the `buckets` words, one
 * workgroup of up to 256 experts: a header of `[tiles, itemsBase, 0, 0]`, one
 * `[expert, start, length]` triple per tile of at most `tileM` items from word 4, `maxTiles`
 * triples in all with a 0 length past the last live tile, and the sorted item indices from
 * `itemsBase = 4 + maxTiles * 3`. The `expert` and `expertGate` `tile32` programs read that layout.
 *
 * A `slots`, `slotsFast`, or `slotsDecode` program runs every slot of one slot-window in one dispatch,
 * with the slot maps of its `slot` or `slotFast` counterpart and the same arithmetic per row. It reads
 * a dedicated read-only `u32` `table` buffer slot (`table[0u] = slotStride`, `table[1u] = rowTable`,
 * `table[2u] = spanTable`), one `[slot, position]` pair per packed row at `rowTable`, and one
 * `[slot, row, cold, 0]` quad per single-row span at `spanTable`, skipping entries whose `slot` is
 * `0xffffffffu` (belonging to another slot window) while keeping barriers and reductions in uniform
 * control flow. Its `destination`, `keys`, `values`, `window`, and `cells` are offsets inside one
 * slot, which each row moves by `slot * slotStride`. `count` is the packed row count on `copy` and
 * `attend` and the span count on `convolve` and `recur`. `attend.slots`, `attend.slotsFast`,
 * `attend.slotsDecode`, `attend.slotsF16Fast`, `attend.slotsF16Decode`, `attend.slotsQ8_0Fast`, and
 * `attend.slotsQ8_0Decode` take `past` as the uniform position bound, at least 1 more than the
 * highest position in the row table, so every barrier and collective sits in uniform control flow
 * while each row reads only its own positions. `copy.slotsF16`, `attend.slotsF16Fast`, and
 * `attend.slotsF16Decode` pack and unpack consecutive float pairs as `u32` `F16` pairs through
 * `pack2x16float` and `unpack2x16float`, and `copy.slotsQ8_0`, `attend.slotsQ8_0Fast`, and
 * `attend.slotsQ8_0Decode` pack and unpack consecutive 64-element pairs as 17 `u32` words (two
 * 34-byte `f16`-scale plus 32-`i8` blocks).
 *
 * @example
 * ```ts
 * FORWARD_PROGRAMS.select.topk2.name // 'select.topk2'
 * ```
 */
export const FORWARD_PROGRAMS: {
	readonly [P in Exclude<PassProgram, PassFamily>]: Readonly<Record<PassEntryMap[P], WGSLProgram>>
} = Object.freeze({
	normalize: Object.freeze({
		main: createWGSLProgram({
			name: 'normalize.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count * shape.heads;
	let token = row / shape.heads;
	let head = row % shape.heads;
	let source = shape.source + token * shape.sourceStride + head * shape.sourcePitch;
	let destination = shape.destination + token * shape.destinationStride + head * shape.destinationPitch;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[source + lane];
			squares = squares + value * value;
		}
	}
	let scale = computeNormalizationScale(sumRow(invocation, dispatch, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[destination + lane] = bitcast<f32>(weights[shape.gain + lane]) * state[source + lane] * scale;
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.normalize },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRow, WGSL_NORMALIZATION],
		}),
	}),
	sigmoid: Object.freeze({
		main: createWGSLProgram({
			name: 'sigmoid.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let element = index % shape.width;
	let value = state[shape.source + token * shape.sourceStride + (element / shape.span) * shape.pitch + element % shape.span];
	state[shape.destination + token * shape.destinationStride + element] = 1.0 / (1.0 + exp(-value));
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.sigmoid },
			uses: [WGSL_PLACE],
		}),
	}),
	rotate: Object.freeze({
		main: createWGSLProgram({
			name: 'rotate.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine - second * sine;
	state[partner] = second * cosine + first * sine;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.rotate },
			uses: [WGSL_PLACE],
		}),
		inverse: createWGSLProgram({
			name: 'rotate.inverse',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine + second * sine;
	state[partner] = second * cosine - first * sine;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.rotate },
			uses: [WGSL_PLACE],
		}),
		shift: createWGSLProgram({
			name: 'rotate.shift',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * (shape.past * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine + second * sine;
	state[partner] = second * cosine - first * sine;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.rotate },
			uses: [WGSL_PLACE],
		}),
	}),
	copy: Object.freeze({
		main: createWGSLProgram({
			name: 'copy.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	state[shape.destination + token * shape.destinationStride + lane] = state[shape.source + token * shape.sourceStride + lane];
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.copy },
			uses: [WGSL_PLACE],
		}),
		slot: createWGSLProgram({
			name: 'copy.slot',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	cache[shape.destination + token * shape.destinationStride + lane] = state[shape.source + token * shape.sourceStride + lane];
`,
			},
			slots: {
				state: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.copy },
			uses: [WGSL_PLACE],
		}),
		slots: createWGSLProgram({
			name: 'copy.slots',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let flat = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let row = flat / shape.width;
	if (row >= shape.count) {
		return;
	}
	let entry = table[1u] + row * 2u;
	let slot = table[entry];
	if (slot == 0xffffffffu) {
		return;
	}
	let lane = flat % shape.width;
	let base = slot * table[0u] + shape.destination + table[entry + 1u] * shape.destinationStride;
	cache[base + lane] = state[shape.source + row * shape.sourceStride + lane];
`,
			},
			slots: {
				state: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.copy },
			uses: [WGSL_PLACE],
		}),
		slotsF16: createWGSLProgram({
			name: 'copy.slotsF16',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let flat = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let row = flat / shape.width;
	if (row >= shape.count) {
		return;
	}
	let entry = table[1u] + row * 2u;
	let slot = table[entry];
	if (slot == 0xffffffffu) {
		return;
	}
	let lane = flat % shape.width;
	let base = slot * table[0u] + shape.destination + table[entry + 1u] * shape.destinationStride;
	let src = shape.source + row * shape.sourceStride + lane * 2u;
	let pair = vec2<f32>(bitcast<f32>(state[src]), bitcast<f32>(state[src + 1u]));
	cache[base + lane] = pack2x16float(clamp(pair, vec2<f32>(-65504.0), vec2<f32>(65504.0)));
`,
			},
			slots: {
				state: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.copy },
			uses: [WGSL_PLACE],
		}),
		slotsQ8_0: createWGSLProgram({
			name: 'copy.slotsQ8_0',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let pairs = shape.width >> 6u;
	let wg = readPlace(dispatch);
	let row = wg / pairs;
	let pair = wg % pairs;
	let inRange = row < shape.count;
	let entry = table[1u] + select(0u, row, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let half = local >> 5u;
	let lane = local & 31u;
	var val = 0.0;
	if (live) {
		val = bitcast<f32>(state[shape.source + row * shape.sourceStride + pair * 64u + local]);
	}
	let peak = peakBlock32(invocation, dispatch, abs(val));
	let step = peak / 127.0;
	let scalePacked = pack2x16float(clamp(vec2<f32>(step, 0.0), vec2<f32>(-65504.0), vec2<f32>(65504.0))) & 0xffffu;
	let inv = select(0.0, 1.0 / step, step > 0.0);
	let scaled = val * inv;
	let rounded = select(floor(scaled + 0.5), ceil(scaled - 0.5), scaled < 0.0);
	let quantized = i32(clamp(rounded, -128.0, 127.0));
	q8Bytes[local] = u32(quantized) & 0xffu;
	if (lane == 0u) {
		q8Scales[half] = scalePacked;
	}
	workgroupBarrier();
	if (live && local < 17u) {
		let base = slot * table[0u] + shape.destination + table[entry + 1u] * shape.destinationStride + pair * 17u;
		var word = 0u;
		if (local == 0u) {
			word = q8Scales[0u] | (q8Bytes[0u] << 16u) | (q8Bytes[1u] << 24u);
		} else if (local < 8u) {
			let b = (local - 1u) * 4u + 2u;
			word = q8Bytes[b] | (q8Bytes[b + 1u] << 8u) | (q8Bytes[b + 2u] << 16u) | (q8Bytes[b + 3u] << 24u);
		} else if (local == 8u) {
			word = q8Bytes[30u] | (q8Bytes[31u] << 8u) | (q8Scales[1u] << 16u);
		} else {
			let b = 32u + (local - 9u) * 4u;
			word = q8Bytes[b] | (q8Bytes[b + 1u] << 8u) | (q8Bytes[b + 2u] << 16u) | (q8Bytes[b + 3u] << 24u);
		}
		cache[base + local] = word;
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.copy },
			uses: [FORWARD_FRAGMENTS.q8SlotShared, FORWARD_FRAGMENTS.peakBlock32],
		}),
	}),
	attend: Object.freeze({
		main: createWGSLProgram({
			name: 'attend.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let index = item % shape.heads;
	let bundle = index / shape.ratio;
	let query = shape.queries + token * shape.queryStride + index * shape.queryPitch;
	let key = shape.keys + bundle * shape.width;
	let value = shape.values + bundle * shape.width;
	let positions = select(0u, shape.past + token + 1u, live);
	var highest = -3.4028234663852886e38;
	for (var at = local; at < positions; at += 64u) {
		highest = max(highest, readScore(query, key + at * shape.span));
	}
	let peak = peakRow(invocation, dispatch, highest);
	var sums: array<f32, 8>;
	var mass = 0.0;
	for (var start = 0u; start < positions; start += 64u) {
		var weight = 0.0;
		if (start + local < positions) {
			weight = exp(readScore(query, key + (start + local) * shape.span) - peak);
		}
		masses[local] = weight;
		workgroupBarrier();
		let reach = min(64u, positions - start);
		for (var at = 0u; at < reach; at += 1u) {
			let share = masses[at];
			mass = mass + share;
			let row = value + (start + at) * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane < shape.width) {
					sums[slot] = sums[slot] + share * state[row + lane];
				}
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let destination = shape.destination + token * shape.destinationStride + index * shape.width;
		for (var slot = 0u; slot < 8u; slot += 1u) {
			let lane = local + 64u * slot;
			if (lane < shape.width) {
				state[destination + lane] = sums[slot] / mass;
			}
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.peakRow, FORWARD_FRAGMENTS.attention],
		}),
		slot: createWGSLProgram({
			name: 'attend.slot',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let index = item % shape.heads;
	let bundle = index / shape.ratio;
	let query = shape.queries + token * shape.queryStride + index * shape.queryPitch;
	let key = shape.keys + bundle * shape.width;
	let value = shape.values + bundle * shape.width;
	let positions = select(0u, shape.past + token + 1u, live);
	var highest = -3.4028234663852886e38;
	for (var at = local; at < positions; at += 64u) {
		highest = max(highest, readScoreSlot(query, key + at * shape.span));
	}
	let peak = peakRow(invocation, dispatch, highest);
	var sums: array<f32, 8>;
	var mass = 0.0;
	for (var start = 0u; start < positions; start += 64u) {
		var weight = 0.0;
		if (start + local < positions) {
			weight = exp(readScoreSlot(query, key + (start + local) * shape.span) - peak);
		}
		masses[local] = weight;
		workgroupBarrier();
		let reach = min(64u, positions - start);
		for (var at = 0u; at < reach; at += 1u) {
			let share = masses[at];
			mass = mass + share;
			let row = value + (start + at) * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane < shape.width) {
					sums[slot] = sums[slot] + share * cache[row + lane];
				}
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let destination = shape.destination + token * shape.destinationStride + index * shape.width;
		for (var slot = 0u; slot < 8u; slot += 1u) {
			let lane = local + 64u * slot;
			if (lane < shape.width) {
				state[destination + lane] = sums[slot] / mass;
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.peakRow, FORWARD_FRAGMENTS.attentionSlot],
		}),
		fast: createWGSLProgram({
			name: 'attend.fast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kvGroups = (shape.heads + shape.ratio - 1u) / shape.ratio;
	let item = readPlace(dispatch);
	let live = item < shape.count * kvGroups;
	let token = item / kvGroups;
	let bundle = item % kvGroups;
	let headStart = bundle * shape.ratio;
	let key = shape.keys + bundle * shape.width;
	let value = shape.values + bundle * shape.width;
	let bound = select(0u, shape.past + token + 1u, live);
	let rowPositions = bound;
	let r = local >> 4u;
	let p = local & 15u;
	for (var rBase = 0u; rBase < shape.ratio; rBase += 4u) {
		let rCount = min(4u, shape.ratio - rBase);
		for (var rLoad = 0u; rLoad < rCount; rLoad += 1u) {
			let qIdx = headStart + rBase + rLoad;
			let query = shape.queries + token * shape.queryStride + qIdx * shape.queryPitch;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane >= shape.width) {
					break;
				}
				if (live && qIdx < shape.heads) {
					qShared[rLoad * shape.width + lane] = state[query + lane];
				}
			}
		}
		workgroupBarrier();
		var runningPeak0 = -3.4028234663852886e38;
		var runningPeak1 = -3.4028234663852886e38;
		var runningPeak2 = -3.4028234663852886e38;
		var runningPeak3 = -3.4028234663852886e38;
		var sums0 = array<f32, 8>();
		var sums1 = array<f32, 8>();
		var sums2 = array<f32, 8>();
		var sums3 = array<f32, 8>();
		var mass0 = 0.0;
		var mass1 = 0.0;
		var mass2 = 0.0;
		var mass3 = 0.0;
		for (var start = 0u; start < bound; start += 64u) {
			let subBound = min(4u, (bound - start + 15u) >> 4u);
			for (var sub = 0u; sub < subBound; sub += 1u) {
				let subStart = start + sub * 16u;
				var accScore = 0.0;
				for (var dBase = 0u; dBase < shape.width; dBase += 64u) {
					let dLen = min(64u, shape.width - dBase);
					for (var pIdx = 0u; pIdx < 16u; pIdx += 1u) {
						let pos = subStart + pIdx;
						if (live && pos < rowPositions && local < dLen) {
							kvTile[pIdx * 65u + local] = state[key + pos * shape.span + dBase + local];
						}
					}
					workgroupBarrier();
					if (live && r < rCount && subStart + p < rowPositions) {
						let qOff = r * shape.width + dBase;
						let kOff = p * 65u;
						var d = 0u;
						for (; d + 4u <= dLen; d += 4u) {
							let qv = vec4<f32>(
								qShared[qOff + d],
								qShared[qOff + d + 1u],
								qShared[qOff + d + 2u],
								qShared[qOff + d + 3u],
							);
							let kv = vec4<f32>(
								kvTile[kOff + d],
								kvTile[kOff + d + 1u],
								kvTile[kOff + d + 2u],
								kvTile[kOff + d + 3u],
							);
							accScore = accScore + dot(qv, kv);
						}
						for (; d < dLen; d += 1u) {
							accScore = accScore + qShared[qOff + d] * kvTile[kOff + d];
						}
					}
					workgroupBarrier();
				}
				if (r < rCount) {
					gqaMasses[r * 64u + sub * 16u + p] = accScore * bitcast<f32>(shape.scale);
				}
			}
			workgroupBarrier();
			let inside = start < rowPositions;
			let hasPos = live && start + local < rowPositions;
			let sc0 = select(-3.4028234663852886e38, gqaMasses[local], hasPos);
			let tp0 = peakRow(invocation, dispatch, sc0);
			let np0 = max(runningPeak0, tp0);
			if (start > 0u && inside) {
				let rs0 = exp(runningPeak0 - np0);
				mass0 = mass0 * rs0;
				for (var slot = 0u; slot < 8u; slot += 1u) { sums0[slot] = sums0[slot] * rs0; }
			}
			runningPeak0 = select(runningPeak0, np0, inside);
			gqaMasses[local] = select(0.0, exp(sc0 - np0), hasPos);
			if (rCount > 1u) {
				let sc1 = select(-3.4028234663852886e38, gqaMasses[64u + local], hasPos);
				let tp1 = peakRow(invocation, dispatch, sc1);
				let np1 = max(runningPeak1, tp1);
				if (start > 0u && inside) {
					let rs1 = exp(runningPeak1 - np1);
					mass1 = mass1 * rs1;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums1[slot] = sums1[slot] * rs1; }
				}
				runningPeak1 = select(runningPeak1, np1, inside);
				gqaMasses[64u + local] = select(0.0, exp(sc1 - np1), hasPos);
			}
			if (rCount > 2u) {
				let sc2 = select(-3.4028234663852886e38, gqaMasses[128u + local], hasPos);
				let tp2 = peakRow(invocation, dispatch, sc2);
				let np2 = max(runningPeak2, tp2);
				if (start > 0u && inside) {
					let rs2 = exp(runningPeak2 - np2);
					mass2 = mass2 * rs2;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums2[slot] = sums2[slot] * rs2; }
				}
				runningPeak2 = select(runningPeak2, np2, inside);
				gqaMasses[128u + local] = select(0.0, exp(sc2 - np2), hasPos);
			}
			if (rCount > 3u) {
				let sc3 = select(-3.4028234663852886e38, gqaMasses[192u + local], hasPos);
				let tp3 = peakRow(invocation, dispatch, sc3);
				let np3 = max(runningPeak3, tp3);
				if (start > 0u && inside) {
					let rs3 = exp(runningPeak3 - np3);
					mass3 = mass3 * rs3;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums3[slot] = sums3[slot] * rs3; }
				}
				runningPeak3 = select(runningPeak3, np3, inside);
				gqaMasses[192u + local] = select(0.0, exp(sc3 - np3), hasPos);
			}
			workgroupBarrier();
			let reach = select(0u, min(64u, rowPositions - start), inside);
			for (var at = 0u; at < reach; at += 1u) {
				let w0 = gqaMasses[at];
				let w1 = gqaMasses[64u + at];
				let w2 = gqaMasses[128u + at];
				let w3 = gqaMasses[192u + at];
				mass0 = mass0 + w0;
				if (rCount > 1u) { mass1 = mass1 + w1; }
				if (rCount > 2u) { mass2 = mass2 + w2; }
				if (rCount > 3u) { mass3 = mass3 + w3; }
				let row = value + (start + at) * shape.span;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) {
						break;
					}
					let val = state[row + lane];
					sums0[slot] = sums0[slot] + w0 * val;
					if (rCount > 1u) { sums1[slot] = sums1[slot] + w1 * val; }
					if (rCount > 2u) { sums2[slot] = sums2[slot] + w2 * val; }
					if (rCount > 3u) { sums3[slot] = sums3[slot] + w3 * val; }
				}
			}
			workgroupBarrier();
		}
		if (live) {
			let rowDst = shape.destination + token * shape.destinationStride + (headStart + rBase) * shape.width;
			if (headStart + rBase < shape.heads) {
				let inv0 = 1.0 / mass0;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[rowDst + lane] = sums0[slot] * inv0;
				}
			}
			if (rCount > 1u && headStart + rBase + 1u < shape.heads) {
				let dst1 = rowDst + shape.width;
				let inv1 = 1.0 / mass1;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst1 + lane] = sums1[slot] * inv1;
				}
			}
			if (rCount > 2u && headStart + rBase + 2u < shape.heads) {
				let dst2 = rowDst + 2u * shape.width;
				let inv2 = 1.0 / mass2;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst2 + lane] = sums2[slot] * inv2;
				}
			}
			if (rCount > 3u && headStart + rBase + 3u < shape.heads) {
				let dst3 = rowDst + 3u * shape.width;
				let inv3 = 1.0 / mass3;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst3 + lane] = sums3[slot] * inv3;
				}
			}
		}
		if (rBase + 4u < shape.ratio) {
			workgroupBarrier();
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				FORWARD_FRAGMENTS.peakRow,
				createWGSLFragment({
					name: 'attentionFastShared',
					source: /* wgsl */ `
var<workgroup> gqaMasses: array<f32, 256>;
var<workgroup> qShared: array<f32, 2048>;
var<workgroup> kvTile: array<f32, 1040>;
`,
				}),
			],
		}),
		slotFast: createWGSLProgram({
			name: 'attend.slotFast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kvGroups = (shape.heads + shape.ratio - 1u) / shape.ratio;
	let item = readPlace(dispatch);
	let live = item < shape.count * kvGroups;
	let token = item / kvGroups;
	let bundle = item % kvGroups;
	let headStart = bundle * shape.ratio;
	let key = shape.keys + bundle * shape.width;
	let value = shape.values + bundle * shape.width;
	let bound = select(0u, shape.past + token + 1u, live);
	let rowPositions = bound;
	let r = local >> 4u;
	let p = local & 15u;
	for (var rBase = 0u; rBase < shape.ratio; rBase += 4u) {
		let rCount = min(4u, shape.ratio - rBase);
		for (var rLoad = 0u; rLoad < rCount; rLoad += 1u) {
			let qIdx = headStart + rBase + rLoad;
			let query = shape.queries + token * shape.queryStride + qIdx * shape.queryPitch;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane >= shape.width) {
					break;
				}
				if (live && qIdx < shape.heads) {
					qShared[rLoad * shape.width + lane] = state[query + lane];
				}
			}
		}
		workgroupBarrier();
		var runningPeak0 = -3.4028234663852886e38;
		var runningPeak1 = -3.4028234663852886e38;
		var runningPeak2 = -3.4028234663852886e38;
		var runningPeak3 = -3.4028234663852886e38;
		var sums0 = array<f32, 8>();
		var sums1 = array<f32, 8>();
		var sums2 = array<f32, 8>();
		var sums3 = array<f32, 8>();
		var mass0 = 0.0;
		var mass1 = 0.0;
		var mass2 = 0.0;
		var mass3 = 0.0;
		for (var start = 0u; start < bound; start += 64u) {
			let subBound = min(4u, (bound - start + 15u) >> 4u);
			for (var sub = 0u; sub < subBound; sub += 1u) {
				let subStart = start + sub * 16u;
				var accScore = 0.0;
				for (var dBase = 0u; dBase < shape.width; dBase += 64u) {
					let dLen = min(64u, shape.width - dBase);
					for (var pIdx = 0u; pIdx < 16u; pIdx += 1u) {
						let pos = subStart + pIdx;
						if (live && pos < rowPositions && local < dLen) {
							kvTile[pIdx * 65u + local] = cache[key + pos * shape.span + dBase + local];
						}
					}
					workgroupBarrier();
					if (live && r < rCount && subStart + p < rowPositions) {
						let qOff = r * shape.width + dBase;
						let kOff = p * 65u;
						var d = 0u;
						for (; d + 4u <= dLen; d += 4u) {
							let qv = vec4<f32>(
								qShared[qOff + d],
								qShared[qOff + d + 1u],
								qShared[qOff + d + 2u],
								qShared[qOff + d + 3u],
							);
							let kv = vec4<f32>(
								kvTile[kOff + d],
								kvTile[kOff + d + 1u],
								kvTile[kOff + d + 2u],
								kvTile[kOff + d + 3u],
							);
							accScore = accScore + dot(qv, kv);
						}
						for (; d < dLen; d += 1u) {
							accScore = accScore + qShared[qOff + d] * kvTile[kOff + d];
						}
					}
					workgroupBarrier();
				}
				if (r < rCount) {
					gqaMasses[r * 64u + sub * 16u + p] = accScore * bitcast<f32>(shape.scale);
				}
			}
			workgroupBarrier();
			let inside = start < rowPositions;
			let hasPos = live && start + local < rowPositions;
			let sc0 = select(-3.4028234663852886e38, gqaMasses[local], hasPos);
			let tp0 = peakRow(invocation, dispatch, sc0);
			let np0 = max(runningPeak0, tp0);
			if (start > 0u && inside) {
				let rs0 = exp(runningPeak0 - np0);
				mass0 = mass0 * rs0;
				for (var slot = 0u; slot < 8u; slot += 1u) { sums0[slot] = sums0[slot] * rs0; }
			}
			runningPeak0 = select(runningPeak0, np0, inside);
			gqaMasses[local] = select(0.0, exp(sc0 - np0), hasPos);
			if (rCount > 1u) {
				let sc1 = select(-3.4028234663852886e38, gqaMasses[64u + local], hasPos);
				let tp1 = peakRow(invocation, dispatch, sc1);
				let np1 = max(runningPeak1, tp1);
				if (start > 0u && inside) {
					let rs1 = exp(runningPeak1 - np1);
					mass1 = mass1 * rs1;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums1[slot] = sums1[slot] * rs1; }
				}
				runningPeak1 = select(runningPeak1, np1, inside);
				gqaMasses[64u + local] = select(0.0, exp(sc1 - np1), hasPos);
			}
			if (rCount > 2u) {
				let sc2 = select(-3.4028234663852886e38, gqaMasses[128u + local], hasPos);
				let tp2 = peakRow(invocation, dispatch, sc2);
				let np2 = max(runningPeak2, tp2);
				if (start > 0u && inside) {
					let rs2 = exp(runningPeak2 - np2);
					mass2 = mass2 * rs2;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums2[slot] = sums2[slot] * rs2; }
				}
				runningPeak2 = select(runningPeak2, np2, inside);
				gqaMasses[128u + local] = select(0.0, exp(sc2 - np2), hasPos);
			}
			if (rCount > 3u) {
				let sc3 = select(-3.4028234663852886e38, gqaMasses[192u + local], hasPos);
				let tp3 = peakRow(invocation, dispatch, sc3);
				let np3 = max(runningPeak3, tp3);
				if (start > 0u && inside) {
					let rs3 = exp(runningPeak3 - np3);
					mass3 = mass3 * rs3;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums3[slot] = sums3[slot] * rs3; }
				}
				runningPeak3 = select(runningPeak3, np3, inside);
				gqaMasses[192u + local] = select(0.0, exp(sc3 - np3), hasPos);
			}
			workgroupBarrier();
			let reach = select(0u, min(64u, rowPositions - start), inside);
			for (var at = 0u; at < reach; at += 1u) {
				let w0 = gqaMasses[at];
				let w1 = gqaMasses[64u + at];
				let w2 = gqaMasses[128u + at];
				let w3 = gqaMasses[192u + at];
				mass0 = mass0 + w0;
				if (rCount > 1u) { mass1 = mass1 + w1; }
				if (rCount > 2u) { mass2 = mass2 + w2; }
				if (rCount > 3u) { mass3 = mass3 + w3; }
				let row = value + (start + at) * shape.span;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) {
						break;
					}
					let val = cache[row + lane];
					sums0[slot] = sums0[slot] + w0 * val;
					if (rCount > 1u) { sums1[slot] = sums1[slot] + w1 * val; }
					if (rCount > 2u) { sums2[slot] = sums2[slot] + w2 * val; }
					if (rCount > 3u) { sums3[slot] = sums3[slot] + w3 * val; }
				}
			}
			workgroupBarrier();
		}
		if (live) {
			let rowDst = shape.destination + token * shape.destinationStride + (headStart + rBase) * shape.width;
			if (headStart + rBase < shape.heads) {
				let inv0 = 1.0 / mass0;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[rowDst + lane] = sums0[slot] * inv0;
				}
			}
			if (rCount > 1u && headStart + rBase + 1u < shape.heads) {
				let dst1 = rowDst + shape.width;
				let inv1 = 1.0 / mass1;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst1 + lane] = sums1[slot] * inv1;
				}
			}
			if (rCount > 2u && headStart + rBase + 2u < shape.heads) {
				let dst2 = rowDst + 2u * shape.width;
				let inv2 = 1.0 / mass2;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst2 + lane] = sums2[slot] * inv2;
				}
			}
			if (rCount > 3u && headStart + rBase + 3u < shape.heads) {
				let dst3 = rowDst + 3u * shape.width;
				let inv3 = 1.0 / mass3;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst3 + lane] = sums3[slot] * inv3;
				}
			}
		}
		if (rBase + 4u < shape.ratio) {
			workgroupBarrier();
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				FORWARD_FRAGMENTS.peakRow,
				createWGSLFragment({
					name: 'attentionFastShared',
					source: /* wgsl */ `
var<workgroup> gqaMasses: array<f32, 256>;
var<workgroup> qShared: array<f32, 2048>;
var<workgroup> kvTile: array<f32, 1040>;
`,
				}),
			],
		}),
		slots: createWGSLProgram({
			name: 'attend.slots',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let index = item % shape.heads;
	let bundle = index / shape.ratio;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, table[entry + 1u] + 1u, live);
	let bound = select(0u, shape.past, inRange);
	let query = shape.queries + token * shape.queryStride + index * shape.queryPitch;
	let key = shape.keys + slotBase + bundle * shape.width;
	let value = shape.values + slotBase + bundle * shape.width;
	var highest = -3.4028234663852886e38;
	for (var at = local; at < rowPositions; at += 64u) {
		highest = max(highest, readScoreSlot(query, key + at * shape.span));
	}
	let peak = peakRow(invocation, dispatch, highest);
	var sums: array<f32, 8>;
	var mass = 0.0;
	for (var start = 0u; start < bound; start += 64u) {
		var weight = 0.0;
		if (start + local < rowPositions) {
			weight = exp(readScoreSlot(query, key + (start + local) * shape.span) - peak);
		}
		masses[local] = weight;
		workgroupBarrier();
		let reach = select(0u, min(64u, rowPositions - start), start < rowPositions);
		for (var at = 0u; at < reach; at += 1u) {
			let share = masses[at];
			mass = mass + share;
			let row = value + (start + at) * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane < shape.width) {
					sums[slot] = sums[slot] + share * cache[row + lane];
				}
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let destination = shape.destination + token * shape.destinationStride + index * shape.width;
		for (var slot = 0u; slot < 8u; slot += 1u) {
			let lane = local + 64u * slot;
			if (lane < shape.width) {
				state[destination + lane] = sums[slot] / mass;
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.peakRow, FORWARD_FRAGMENTS.attentionSlot],
		}),
		slotsFast: createWGSLProgram({
			name: 'attend.slotsFast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kvGroups = (shape.heads + shape.ratio - 1u) / shape.ratio;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * kvGroups;
	let token = item / kvGroups;
	let bundle = item % kvGroups;
	let headStart = bundle * shape.ratio;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, table[entry + 1u] + 1u, live);
	let bound = select(0u, shape.past, inRange);
	let key = shape.keys + slotBase + bundle * shape.width;
	let value = shape.values + slotBase + bundle * shape.width;
	let r = local >> 4u;
	let p = local & 15u;
	for (var rBase = 0u; rBase < shape.ratio; rBase += 4u) {
		let rCount = min(4u, shape.ratio - rBase);
		for (var rLoad = 0u; rLoad < rCount; rLoad += 1u) {
			let qIdx = headStart + rBase + rLoad;
			let query = shape.queries + token * shape.queryStride + qIdx * shape.queryPitch;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane >= shape.width) {
					break;
				}
				if (live && qIdx < shape.heads) {
					qShared[rLoad * shape.width + lane] = state[query + lane];
				}
			}
		}
		workgroupBarrier();
		var runningPeak0 = -3.4028234663852886e38;
		var runningPeak1 = -3.4028234663852886e38;
		var runningPeak2 = -3.4028234663852886e38;
		var runningPeak3 = -3.4028234663852886e38;
		var sums0 = array<f32, 8>();
		var sums1 = array<f32, 8>();
		var sums2 = array<f32, 8>();
		var sums3 = array<f32, 8>();
		var mass0 = 0.0;
		var mass1 = 0.0;
		var mass2 = 0.0;
		var mass3 = 0.0;
		for (var start = 0u; start < bound; start += 64u) {
			let subBound = min(4u, (bound - start + 15u) >> 4u);
			for (var sub = 0u; sub < subBound; sub += 1u) {
				let subStart = start + sub * 16u;
				var accScore = 0.0;
				for (var dBase = 0u; dBase < shape.width; dBase += 64u) {
					let dLen = min(64u, shape.width - dBase);
					for (var pIdx = 0u; pIdx < 16u; pIdx += 1u) {
						let pos = subStart + pIdx;
						if (live && pos < rowPositions && local < dLen) {
							kvTile[pIdx * 65u + local] = cache[key + pos * shape.span + dBase + local];
						}
					}
					workgroupBarrier();
					if (live && r < rCount && subStart + p < rowPositions) {
						let qOff = r * shape.width + dBase;
						let kOff = p * 65u;
						var d = 0u;
						for (; d + 4u <= dLen; d += 4u) {
							let qv = vec4<f32>(
								qShared[qOff + d],
								qShared[qOff + d + 1u],
								qShared[qOff + d + 2u],
								qShared[qOff + d + 3u],
							);
							let kv = vec4<f32>(
								kvTile[kOff + d],
								kvTile[kOff + d + 1u],
								kvTile[kOff + d + 2u],
								kvTile[kOff + d + 3u],
							);
							accScore = accScore + dot(qv, kv);
						}
						for (; d < dLen; d += 1u) {
							accScore = accScore + qShared[qOff + d] * kvTile[kOff + d];
						}
					}
					workgroupBarrier();
				}
				if (r < rCount) {
					gqaMasses[r * 64u + sub * 16u + p] = accScore * bitcast<f32>(shape.scale);
				}
			}
			workgroupBarrier();
			let inside = start < rowPositions;
			let hasPos = start + local < rowPositions;
			let sc0 = select(-3.4028234663852886e38, gqaMasses[local], hasPos);
			let tp0 = peakRow(invocation, dispatch, sc0);
			let np0 = max(runningPeak0, tp0);
			if (start > 0u && inside) {
				let rs0 = exp(runningPeak0 - np0);
				mass0 = mass0 * rs0;
				for (var slot = 0u; slot < 8u; slot += 1u) { sums0[slot] = sums0[slot] * rs0; }
			}
			runningPeak0 = select(runningPeak0, np0, inside);
			gqaMasses[local] = select(0.0, exp(sc0 - np0), hasPos);
			if (rCount > 1u) {
				let sc1 = select(-3.4028234663852886e38, gqaMasses[64u + local], hasPos);
				let tp1 = peakRow(invocation, dispatch, sc1);
				let np1 = max(runningPeak1, tp1);
				if (start > 0u && inside) {
					let rs1 = exp(runningPeak1 - np1);
					mass1 = mass1 * rs1;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums1[slot] = sums1[slot] * rs1; }
				}
				runningPeak1 = select(runningPeak1, np1, inside);
				gqaMasses[64u + local] = select(0.0, exp(sc1 - np1), hasPos);
			}
			if (rCount > 2u) {
				let sc2 = select(-3.4028234663852886e38, gqaMasses[128u + local], hasPos);
				let tp2 = peakRow(invocation, dispatch, sc2);
				let np2 = max(runningPeak2, tp2);
				if (start > 0u && inside) {
					let rs2 = exp(runningPeak2 - np2);
					mass2 = mass2 * rs2;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums2[slot] = sums2[slot] * rs2; }
				}
				runningPeak2 = select(runningPeak2, np2, inside);
				gqaMasses[128u + local] = select(0.0, exp(sc2 - np2), hasPos);
			}
			if (rCount > 3u) {
				let sc3 = select(-3.4028234663852886e38, gqaMasses[192u + local], hasPos);
				let tp3 = peakRow(invocation, dispatch, sc3);
				let np3 = max(runningPeak3, tp3);
				if (start > 0u && inside) {
					let rs3 = exp(runningPeak3 - np3);
					mass3 = mass3 * rs3;
					for (var slot = 0u; slot < 8u; slot += 1u) { sums3[slot] = sums3[slot] * rs3; }
				}
				runningPeak3 = select(runningPeak3, np3, inside);
				gqaMasses[192u + local] = select(0.0, exp(sc3 - np3), hasPos);
			}
			workgroupBarrier();
			let reach = select(0u, min(64u, rowPositions - start), inside);
			for (var at = 0u; at < reach; at += 1u) {
				let w0 = gqaMasses[at];
				let w1 = gqaMasses[64u + at];
				let w2 = gqaMasses[128u + at];
				let w3 = gqaMasses[192u + at];
				mass0 = mass0 + w0;
				if (rCount > 1u) { mass1 = mass1 + w1; }
				if (rCount > 2u) { mass2 = mass2 + w2; }
				if (rCount > 3u) { mass3 = mass3 + w3; }
				let row = value + (start + at) * shape.span;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) {
						break;
					}
					let val = cache[row + lane];
					sums0[slot] = sums0[slot] + w0 * val;
					if (rCount > 1u) { sums1[slot] = sums1[slot] + w1 * val; }
					if (rCount > 2u) { sums2[slot] = sums2[slot] + w2 * val; }
					if (rCount > 3u) { sums3[slot] = sums3[slot] + w3 * val; }
				}
			}
			workgroupBarrier();
		}
		if (live) {
			let rowDst = shape.destination + token * shape.destinationStride + (headStart + rBase) * shape.width;
			if (headStart + rBase < shape.heads) {
				let inv0 = 1.0 / mass0;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[rowDst + lane] = sums0[slot] * inv0;
				}
			}
			if (rCount > 1u && headStart + rBase + 1u < shape.heads) {
				let dst1 = rowDst + shape.width;
				let inv1 = 1.0 / mass1;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst1 + lane] = sums1[slot] * inv1;
				}
			}
			if (rCount > 2u && headStart + rBase + 2u < shape.heads) {
				let dst2 = rowDst + 2u * shape.width;
				let inv2 = 1.0 / mass2;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst2 + lane] = sums2[slot] * inv2;
				}
			}
			if (rCount > 3u && headStart + rBase + 3u < shape.heads) {
				let dst3 = rowDst + 3u * shape.width;
				let inv3 = 1.0 / mass3;
				for (var slot = 0u; slot < 8u; slot += 1u) {
					let lane = local + 64u * slot;
					if (lane >= shape.width) { break; }
					state[dst3 + lane] = sums3[slot] * inv3;
				}
			}
		}
		if (rBase + 4u < shape.ratio) {
			workgroupBarrier();
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				FORWARD_FRAGMENTS.peakRow,
				createWGSLFragment({
					name: 'attentionFastShared',
					source: /* wgsl */ `
var<workgroup> gqaMasses: array<f32, 256>;
var<workgroup> qShared: array<f32, 2048>;
var<workgroup> kvTile: array<f32, 1040>;
`,
				}),
			],
		}),
		slotsF16Fast: createWGSLProgram({
			name: 'attend.slotsF16Fast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kvGroups = (shape.heads + shape.ratio - 1u) / shape.ratio;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * kvGroups;
	let token = item / kvGroups;
	let bundle = item % kvGroups;
	let headStart = bundle * shape.ratio;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, table[entry + 1u] + 1u, live);
	let bound = select(0u, shape.past, inRange);
	let headWords = shape.width >> 1u;
	let key = shape.keys + slotBase + bundle * headWords;
	let value = shape.values + slotBase + bundle * headWords;
	let r = local >> 4u;
	let p = local & 15u;
	let pHalf = local >> 5u;
	let wLane = local & 31u;
	for (var rBase = 0u; rBase < shape.ratio; rBase += 4u) {
		let rCount = min(4u, shape.ratio - rBase);
		for (var rLoad = 0u; rLoad < rCount; rLoad += 1u) {
			let qIdx = headStart + rBase + rLoad;
			let query = shape.queries + token * shape.queryStride + qIdx * shape.queryPitch;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane >= shape.width) {
					break;
				}
				if (live && qIdx < shape.heads) {
					qShared[rLoad * shape.width + lane] = state[query + lane];
				}
			}
		}
		workgroupBarrier();
		var runningPeak0 = -3.4028234663852886e38;
		var runningPeak1 = -3.4028234663852886e38;
		var runningPeak2 = -3.4028234663852886e38;
		var runningPeak3 = -3.4028234663852886e38;
		var sums0 = array<vec2<f32>, 4>();
		var sums1 = array<vec2<f32>, 4>();
		var sums2 = array<vec2<f32>, 4>();
		var sums3 = array<vec2<f32>, 4>();
		var mass0 = 0.0;
		var mass1 = 0.0;
		var mass2 = 0.0;
		var mass3 = 0.0;
		for (var start = 0u; start < bound; start += 64u) {
			let subBound = min(4u, (bound - start + 15u) >> 4u);
			for (var sub = 0u; sub < subBound; sub += 1u) {
				let subStart = start + sub * 16u;
				var accScore = 0.0;
				for (var wBase = 0u; wBase < headWords; wBase += 32u) {
					let wLen = min(32u, headWords - wBase);
					let dLen = wLen * 2u;
					for (var pStep = 0u; pStep < 16u; pStep += 2u) {
						let pIdx = pStep + pHalf;
						let pos = subStart + pIdx;
						if (live && pos < rowPositions && wLane < wLen) {
							let kp = unpack2x16float(cache[key + pos * shape.span + wBase + wLane]);
							kvTile[pIdx * 65u + wLane * 2u] = kp.x;
							kvTile[pIdx * 65u + wLane * 2u + 1u] = kp.y;
						}
					}
					workgroupBarrier();
					if (live && r < rCount && subStart + p < rowPositions) {
						let qOff = r * shape.width + wBase * 2u;
						let kOff = p * 65u;
						var d = 0u;
						for (; d + 4u <= dLen; d += 4u) {
							let qv = vec4<f32>(
								qShared[qOff + d],
								qShared[qOff + d + 1u],
								qShared[qOff + d + 2u],
								qShared[qOff + d + 3u],
							);
							let kv = vec4<f32>(
								kvTile[kOff + d],
								kvTile[kOff + d + 1u],
								kvTile[kOff + d + 2u],
								kvTile[kOff + d + 3u],
							);
							accScore = accScore + dot(qv, kv);
						}
						for (; d < dLen; d += 1u) {
							accScore = accScore + qShared[qOff + d] * kvTile[kOff + d];
						}
					}
					workgroupBarrier();
				}
				if (r < rCount) {
					gqaMasses[r * 64u + sub * 16u + p] = accScore * bitcast<f32>(shape.scale);
				}
			}
			workgroupBarrier();
			let inside = start < rowPositions;
			let hasPos = start + local < rowPositions;
			let sc0 = select(-3.4028234663852886e38, gqaMasses[local], hasPos);
			let tp0 = peakRow(invocation, dispatch, sc0);
			let np0 = max(runningPeak0, tp0);
			if (start > 0u && inside) {
				let rs0 = exp(runningPeak0 - np0);
				mass0 = mass0 * rs0;
				for (var slot = 0u; slot < 4u; slot += 1u) { sums0[slot] = sums0[slot] * rs0; }
			}
			runningPeak0 = select(runningPeak0, np0, inside);
			gqaMasses[local] = select(0.0, exp(sc0 - np0), hasPos);
			if (rCount > 1u) {
				let sc1 = select(-3.4028234663852886e38, gqaMasses[64u + local], hasPos);
				let tp1 = peakRow(invocation, dispatch, sc1);
				let np1 = max(runningPeak1, tp1);
				if (start > 0u && inside) {
					let rs1 = exp(runningPeak1 - np1);
					mass1 = mass1 * rs1;
					for (var slot = 0u; slot < 4u; slot += 1u) { sums1[slot] = sums1[slot] * rs1; }
				}
				runningPeak1 = select(runningPeak1, np1, inside);
				gqaMasses[64u + local] = select(0.0, exp(sc1 - np1), hasPos);
			}
			if (rCount > 2u) {
				let sc2 = select(-3.4028234663852886e38, gqaMasses[128u + local], hasPos);
				let tp2 = peakRow(invocation, dispatch, sc2);
				let np2 = max(runningPeak2, tp2);
				if (start > 0u && inside) {
					let rs2 = exp(runningPeak2 - np2);
					mass2 = mass2 * rs2;
					for (var slot = 0u; slot < 4u; slot += 1u) { sums2[slot] = sums2[slot] * rs2; }
				}
				runningPeak2 = select(runningPeak2, np2, inside);
				gqaMasses[128u + local] = select(0.0, exp(sc2 - np2), hasPos);
			}
			if (rCount > 3u) {
				let sc3 = select(-3.4028234663852886e38, gqaMasses[192u + local], hasPos);
				let tp3 = peakRow(invocation, dispatch, sc3);
				let np3 = max(runningPeak3, tp3);
				if (start > 0u && inside) {
					let rs3 = exp(runningPeak3 - np3);
					mass3 = mass3 * rs3;
					for (var slot = 0u; slot < 4u; slot += 1u) { sums3[slot] = sums3[slot] * rs3; }
				}
				runningPeak3 = select(runningPeak3, np3, inside);
				gqaMasses[192u + local] = select(0.0, exp(sc3 - np3), hasPos);
			}
			workgroupBarrier();
			let reach = select(0u, min(64u, rowPositions - start), inside);
			for (var at = 0u; at < reach; at += 1u) {
				let w0 = gqaMasses[at];
				let w1 = gqaMasses[64u + at];
				let w2 = gqaMasses[128u + at];
				let w3 = gqaMasses[192u + at];
				mass0 = mass0 + w0;
				if (rCount > 1u) { mass1 = mass1 + w1; }
				if (rCount > 2u) { mass2 = mass2 + w2; }
				if (rCount > 3u) { mass3 = mass3 + w3; }
				let row = value + (start + at) * shape.span;
				for (var slot = 0u; slot < 4u; slot += 1u) {
					let pair = local + 64u * slot;
					if (pair >= headWords) {
						break;
					}
					let vp = unpack2x16float(cache[row + pair]);
					sums0[slot] = sums0[slot] + w0 * vp;
					if (rCount > 1u) { sums1[slot] = sums1[slot] + w1 * vp; }
					if (rCount > 2u) { sums2[slot] = sums2[slot] + w2 * vp; }
					if (rCount > 3u) { sums3[slot] = sums3[slot] + w3 * vp; }
				}
			}
			workgroupBarrier();
		}
		if (live) {
			let rowDst = shape.destination + token * shape.destinationStride + (headStart + rBase) * shape.width;
			if (headStart + rBase < shape.heads) {
				let inv0 = 1.0 / mass0;
				for (var slot = 0u; slot < 4u; slot += 1u) {
					let pair = local + 64u * slot;
					if (pair >= headWords) { break; }
					let out = sums0[slot] * inv0;
					state[rowDst + pair * 2u] = out.x;
					state[rowDst + pair * 2u + 1u] = out.y;
				}
			}
			if (rCount > 1u && headStart + rBase + 1u < shape.heads) {
				let dst1 = rowDst + shape.width;
				let inv1 = 1.0 / mass1;
				for (var slot = 0u; slot < 4u; slot += 1u) {
					let pair = local + 64u * slot;
					if (pair >= headWords) { break; }
					let out = sums1[slot] * inv1;
					state[dst1 + pair * 2u] = out.x;
					state[dst1 + pair * 2u + 1u] = out.y;
				}
			}
			if (rCount > 2u && headStart + rBase + 2u < shape.heads) {
				let dst2 = rowDst + 2u * shape.width;
				let inv2 = 1.0 / mass2;
				for (var slot = 0u; slot < 4u; slot += 1u) {
					let pair = local + 64u * slot;
					if (pair >= headWords) { break; }
					let out = sums2[slot] * inv2;
					state[dst2 + pair * 2u] = out.x;
					state[dst2 + pair * 2u + 1u] = out.y;
				}
			}
			if (rCount > 3u && headStart + rBase + 3u < shape.heads) {
				let dst3 = rowDst + 3u * shape.width;
				let inv3 = 1.0 / mass3;
				for (var slot = 0u; slot < 4u; slot += 1u) {
					let pair = local + 64u * slot;
					if (pair >= headWords) { break; }
					let out = sums3[slot] * inv3;
					state[dst3 + pair * 2u] = out.x;
					state[dst3 + pair * 2u + 1u] = out.y;
				}
			}
		}
		if (rBase + 4u < shape.ratio) {
			workgroupBarrier();
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				FORWARD_FRAGMENTS.peakRow,
				createWGSLFragment({
					name: 'attentionFastShared',
					source: /* wgsl */ `
var<workgroup> gqaMasses: array<f32, 256>;
var<workgroup> qShared: array<f32, 2048>;
var<workgroup> kvTile: array<f32, 1040>;
`,
				}),
			],
		}),
		slotsQ8_0Fast: createWGSLProgram({
			name: 'attend.slotsQ8_0Fast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kvGroups = (shape.heads + shape.ratio - 1u) / shape.ratio;
	let qTileCount = (shape.count + 15u) >> 4u;
	let item = readPlace(dispatch);
	let inRange = item < qTileCount * kvGroups;
	let qTile = item / kvGroups;
	let bundle = item % kvGroups;
	let tokBase = qTile * 16u;
	let headStart = bundle * shape.ratio;
	if (local < 16u) {
		let tok = tokBase + local;
		let tokLive = inRange && tok < shape.count;
		let entry = table[1u] + select(0u, tok, tokLive) * 2u;
		let sl = select(0xffffffffu, table[entry], tokLive);
		let rowActive = tokLive && sl != 0xffffffffu;
		q8RowSlot[local] = sl;
		q8RowPos[local] = select(0u, min(shape.past, table[entry + 1u] + 1u), rowActive);
	}
	workgroupBarrier();
	if (local == 0u) {
		var anyLive = false;
		var same = true;
		var firstSlot = 0xffffffffu;
		var maxPos = 0u;
		for (var q = 0u; q < 16u; q += 1u) {
			let sl = q8RowSlot[q];
			let rp = q8RowPos[q];
			if (sl != 0xffffffffu && rp > 0u) {
				if (!anyLive) {
					anyLive = true;
					firstSlot = sl;
				} else if (sl != firstSlot) {
					same = false;
				}
				maxPos = max(maxPos, rp);
			}
		}
		q8SameSlot = select(0u, 1u, anyLive && same);
		q8TileMaxPos = maxPos;
		q8SlotBase = select(0u, firstSlot * table[0u], anyLive && same);
	}
	let uSameSlot = workgroupUniformLoad(&q8SameSlot);
	let uTileMaxPos = workgroupUniformLoad(&q8TileMaxPos);
	let uSlotBase = workgroupUniformLoad(&q8SlotBase);
	let scaleBits = bitcast<f32>(shape.scale);
	if (shape.width == 64u && uSameSlot == 1u) {
		let qRow = local >> 2u;
		let qTokLocal = qRow >> 2u;
		let rOff = qRow & 3u;
		let dGroup = local & 3u;
		let myTok = tokBase + qTokLocal;
		let myRowPos = q8RowPos[qTokLocal];
		let keyWord0 = shape.keys + uSlotBase + bundle * 17u;
		let valWord0 = shape.values + uSlotBase + bundle * 17u;
		let rowWords = shape.span;
		let tilePosOff = local >> 4u;
		let tileVecIdx = local & 15u;
		let tileBlk = tileVecIdx >> 3u;
		let tileSub = tileVecIdx & 7u;
		let dOff = dGroup * 4u;
		for (var rBase = 0u; rBase < shape.ratio; rBase += 4u) {
			let rCount = min(4u, shape.ratio - rBase);
			let myHead = headStart + rBase + rOff;
			let myLive = inRange && myTok < shape.count && rOff < rCount && myHead < shape.heads && myRowPos > 0u;
			var q0 = vec4<f32>(0.0);
			var q1 = vec4<f32>(0.0);
			var q2 = vec4<f32>(0.0);
			var q3 = vec4<f32>(0.0);
			if (myLive) {
				let qBase = shape.queries + myTok * shape.queryStride + myHead * shape.queryPitch + dGroup * 16u;
				q0 = vec4<f32>(state[qBase], state[qBase + 1u], state[qBase + 2u], state[qBase + 3u]);
				q1 = vec4<f32>(state[qBase + 4u], state[qBase + 5u], state[qBase + 6u], state[qBase + 7u]);
				q2 = vec4<f32>(state[qBase + 8u], state[qBase + 9u], state[qBase + 10u], state[qBase + 11u]);
				q3 = vec4<f32>(state[qBase + 12u], state[qBase + 13u], state[qBase + 14u], state[qBase + 15u]);
			}
			var peak = -3.4028234663852886e38;
			var mass = 0.0;
			var o0 = vec4<f32>(0.0);
			var o1 = vec4<f32>(0.0);
			var o2 = vec4<f32>(0.0);
			var o3 = vec4<f32>(0.0);
			for (var tileStart = 0u; tileStart < uTileMaxPos; tileStart += 16u) {
				let loadPos = tileStart + tilePosOff;
				if (loadPos < uTileMaxPos) {
					let kw = keyWord0 + loadPos * rowWords;
					let vw = valWord0 + loadPos * rowWords;
					if (tileBlk == 0u) {
						let scK = unpack2x16float(cache[kw]).x;
						let rawK = readUnalignedWord(cache[kw + tileSub], cache[kw + tileSub + 1u], 2u);
						q8TileK[local] = vec4<f32>(unpackSignedBytes(rawK)) * scK;
						let scV = unpack2x16float(cache[vw]).x;
						let rawV = readUnalignedWord(cache[vw + tileSub], cache[vw + tileSub + 1u], 2u);
						q8TileV[local] = vec4<f32>(unpackSignedBytes(rawV)) * scV;
					} else {
						let scK = unpack2x16float(cache[kw + 8u]).y;
						q8TileK[local] = vec4<f32>(unpackSignedBytes(cache[kw + 9u + tileSub])) * scK;
						let scV = unpack2x16float(cache[vw + 8u]).y;
						q8TileV[local] = vec4<f32>(unpackSignedBytes(cache[vw + 9u + tileSub])) * scV;
					}
				}
				workgroupBarrier();
				let tileLen = min(16u, uTileMaxPos - tileStart);
				for (var t = 0u; t < tileLen; t += 1u) {
					let kvBase = t * 16u + dOff;
					let part =
						dot(q0, q8TileK[kvBase]) +
						dot(q1, q8TileK[kvBase + 1u]) +
						dot(q2, q8TileK[kvBase + 2u]) +
						dot(q3, q8TileK[kvBase + 3u]);
					let total = sumRow4(invocation, dispatch, part);
					if (myLive && tileStart + t < myRowPos) {
						let score = total * scaleBits;
						let nextPeak = max(peak, score);
						let alpha = select(0.0, exp(peak - nextPeak), mass > 0.0);
						let beta = exp(score - nextPeak);
						mass = mass * alpha + beta;
						peak = nextPeak;
						o0 = o0 * alpha + q8TileV[kvBase] * beta;
						o1 = o1 * alpha + q8TileV[kvBase + 1u] * beta;
						o2 = o2 * alpha + q8TileV[kvBase + 2u] * beta;
						o3 = o3 * alpha + q8TileV[kvBase + 3u] * beta;
					}
				}
				workgroupBarrier();
			}
			if (myLive) {
				let inv = select(0.0, 1.0 / mass, mass > 0.0);
				let dst = shape.destination + myTok * shape.destinationStride + myHead * 64u + dGroup * 16u;
				let r0 = o0 * inv;
				let r1 = o1 * inv;
				let r2 = o2 * inv;
				let r3 = o3 * inv;
				state[dst] = r0.x;
				state[dst + 1u] = r0.y;
				state[dst + 2u] = r0.z;
				state[dst + 3u] = r0.w;
				state[dst + 4u] = r1.x;
				state[dst + 5u] = r1.y;
				state[dst + 6u] = r1.z;
				state[dst + 7u] = r1.w;
				state[dst + 8u] = r2.x;
				state[dst + 9u] = r2.y;
				state[dst + 10u] = r2.z;
				state[dst + 11u] = r2.w;
				state[dst + 12u] = r3.x;
				state[dst + 13u] = r3.y;
				state[dst + 14u] = r3.z;
				state[dst + 15u] = r3.w;
			}
		}
	} else {
		let headBlocks = shape.width >> 5u;
		let rowBytes = shape.span * 4u;
		let pOff = local >> 2u;
		let pLane = local & 3u;
		for (var qOff = 0u; qOff < 16u; qOff += 1u) {
			let tok = tokBase + qOff;
			for (var rOff = 0u; rOff < shape.ratio; rOff += 1u) {
				let qIdx = headStart + rOff;
				let rowActive = inRange && tok < shape.count && qIdx < shape.heads && q8RowSlot[qOff] != 0xffffffffu && q8RowPos[qOff] > 0u;
				if (local == 0u) {
					q8TileMaxPos = select(0u, q8RowPos[qOff], rowActive);
					q8SlotBase = select(0u, q8RowSlot[qOff] * table[0u], rowActive);
				}
				let fPositions = workgroupUniformLoad(&q8TileMaxPos);
				let fSlotBase = workgroupUniformLoad(&q8SlotBase);
				if (fPositions == 0u) {
					continue;
				}
				if (local < 64u && local * 4u < shape.width) {
					let qBase = shape.queries + tok * shape.queryStride + qIdx * shape.queryPitch + local * 4u;
					q8TileK[local] = vec4<f32>(state[qBase], state[qBase + 1u], state[qBase + 2u], state[qBase + 3u]);
				}
				workgroupBarrier();
				let keyByte0 = (shape.keys + fSlotBase) * 4u + bundle * headBlocks * 34u;
				let valByte0 = (shape.values + fSlotBase) * 4u + bundle * headBlocks * 34u;
				var peak = -3.4028234663852886e38;
				var mass = 0.0;
				var acc = 0.0;
				for (var start = 0u; start < fPositions; start += 64u) {
					let pos = start + pOff;
					var part = 0.0;
					if (pos < fPositions) {
						let kRowByte = keyByte0 + pos * rowBytes;
						for (var d = pLane * 4u; d < shape.width; d += 16u) {
							let bByte = kRowByte + (d >> 5u) * 34u;
							let scPair = unpack2x16float(cache[bByte >> 2u]);
							let sc = select(scPair.x, scPair.y, (bByte & 2u) != 0u);
							let cAddr = bByte + 2u + (d & 31u);
							let qv = q8TileK[d >> 2u];
							let kv = vec4<f32>(
								f32(signByte(readWordByte(cache[cAddr >> 2u], cAddr))),
								f32(signByte(readWordByte(cache[(cAddr + 1u) >> 2u], cAddr + 1u))),
								f32(signByte(readWordByte(cache[(cAddr + 2u) >> 2u], cAddr + 2u))),
								f32(signByte(readWordByte(cache[(cAddr + 3u) >> 2u], cAddr + 3u))),
							) * sc;
							part = part + dot(qv, kv);
						}
					}
					let total = sumRow4(invocation, dispatch, part);
					if (pLane == 0u) {
						q8TileV[pOff].x = total * scaleBits;
					}
					workgroupBarrier();
					let tileLen = min(64u, fPositions - start);
					if (local < shape.width) {
						let vBlkOff = (local >> 5u) * 34u;
						let vSub = local & 31u;
						for (var t = 0u; t < tileLen; t += 1u) {
							let score = q8TileV[t].x;
							let nextPeak = max(peak, score);
							let alpha = select(0.0, exp(peak - nextPeak), mass > 0.0);
							let beta = exp(score - nextPeak);
							mass = mass * alpha + beta;
							peak = nextPeak;
							let bByte = valByte0 + (start + t) * rowBytes + vBlkOff;
							let scPair = unpack2x16float(cache[bByte >> 2u]);
							let sc = select(scPair.x, scPair.y, (bByte & 2u) != 0u);
							let cAddr = bByte + 2u + vSub;
							let val = f32(signByte(readWordByte(cache[cAddr >> 2u], cAddr))) * sc;
							acc = acc * alpha + beta * val;
						}
					}
					workgroupBarrier();
				}
				if (local < shape.width) {
					let dst = shape.destination + tok * shape.destinationStride + qIdx * shape.width + local;
					state[dst] = select(0.0, acc / mass, mass > 0.0);
				}
				workgroupBarrier();
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				WGSL_BYTES,
				createWGSLReduce({
					workgroup: 256,
					width: 4,
					operation: 'sum',
					element: 'f32',
					name: 'sumRow4',
				}),
				createWGSLFragment({
					name: 'attentionQ8FastShared',
					source: /* wgsl */ `
var<workgroup> q8TileK: array<vec4<f32>, 256>;
var<workgroup> q8TileV: array<vec4<f32>, 256>;
var<workgroup> q8RowPos: array<u32, 16>;
var<workgroup> q8RowSlot: array<u32, 16>;
var<workgroup> q8SameSlot: u32;
var<workgroup> q8TileMaxPos: u32;
var<workgroup> q8SlotBase: u32;
`,
				}),
			],
		}),
		decode: createWGSLProgram({
			name: 'attend.decode',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let headIdx = item % shape.heads;
	let bundle = headIdx / shape.ratio;
	let width = shape.width;
	let query = shape.queries + token * shape.queryStride + headIdx * shape.queryPitch;
	let key = shape.keys + bundle * width;
	let value = shape.values + bundle * width;
	if (live && local < width) {
		qDecode[local] = state[query + local];
	}
	workgroupBarrier();
	let positions = select(0u, shape.past + token + 1u, live);
	let iters = (positions + 7u) >> 3u;
	var wPeak = -3.4028234663852886e38;
	var wMass = 0.0;
	var wOut = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var step = 0u; step < iters; step += 1u) {
		let pos = step * 8u + warp;
		let hasPos = live && pos < positions;
		var dotSum = 0.0;
		if (hasPos) {
			let kRow = key + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					dotSum = dotSum + qDecode[d] * state[kRow + d];
				}
			}
		}
		let score = warpSum32(invocation, dispatch, dotSum) * bitcast<f32>(shape.scale);
		if (hasPos) {
			let nextPeak = max(wPeak, score);
			let alpha = select(0.0, exp(wPeak - nextPeak), wMass > 0.0);
			let beta = exp(score - nextPeak);
			wMass = wMass * alpha + beta;
			wPeak = nextPeak;
			let vRow = value + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					wOut[slot] = wOut[slot] * alpha + beta * state[vRow + d];
				}
			}
		}
	}
	if (lane == 0u) {
		wPeaks[warp] = wPeak;
		wMasses[warp] = wMass;
	}
	for (var slot = 0u; slot < 8u; slot += 1u) {
		let d = lane + slot * 32u;
		if (d < width) {
			wOuts[warp * 256u + d] = wOut[slot];
		}
	}
	workgroupBarrier();
	finishAttendDecode(live, local, width, token, headIdx);
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.attendDecodeState, FORWARD_FRAGMENTS.attendDecode],
		}),
		slotDecode: createWGSLProgram({
			name: 'attend.slotDecode',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let headIdx = item % shape.heads;
	let bundle = headIdx / shape.ratio;
	let width = shape.width;
	let query = shape.queries + token * shape.queryStride + headIdx * shape.queryPitch;
	let key = shape.keys + bundle * width;
	let value = shape.values + bundle * width;
	if (live && local < width) {
		qDecode[local] = state[query + local];
	}
	workgroupBarrier();
	let positions = select(0u, shape.past + token + 1u, live);
	let iters = (positions + 7u) >> 3u;
	var wPeak = -3.4028234663852886e38;
	var wMass = 0.0;
	var wOut = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var step = 0u; step < iters; step += 1u) {
		let pos = step * 8u + warp;
		let hasPos = live && pos < positions;
		var dotSum = 0.0;
		if (hasPos) {
			let kRow = key + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					dotSum = dotSum + qDecode[d] * cache[kRow + d];
				}
			}
		}
		let score = warpSum32(invocation, dispatch, dotSum) * bitcast<f32>(shape.scale);
		if (hasPos) {
			let nextPeak = max(wPeak, score);
			let alpha = select(0.0, exp(wPeak - nextPeak), wMass > 0.0);
			let beta = exp(score - nextPeak);
			wMass = wMass * alpha + beta;
			wPeak = nextPeak;
			let vRow = value + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					wOut[slot] = wOut[slot] * alpha + beta * cache[vRow + d];
				}
			}
		}
	}
	if (lane == 0u) {
		wPeaks[warp] = wPeak;
		wMasses[warp] = wMass;
	}
	for (var slot = 0u; slot < 8u; slot += 1u) {
		let d = lane + slot * 32u;
		if (d < width) {
			wOuts[warp * 256u + d] = wOut[slot];
		}
	}
	workgroupBarrier();
	finishAttendDecode(live, local, width, token, headIdx);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.attendDecodeState, FORWARD_FRAGMENTS.attendDecode],
		}),
		slotsDecode: createWGSLProgram({
			name: 'attend.slotsDecode',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let headIdx = item % shape.heads;
	let bundle = headIdx / shape.ratio;
	let width = shape.width;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, min(shape.past, table[entry + 1u] + 1u), live);
	let query = shape.queries + token * shape.queryStride + headIdx * shape.queryPitch;
	let key = shape.keys + slotBase + bundle * width;
	let value = shape.values + slotBase + bundle * width;
	if (live && local < width) {
		qDecode[local] = state[query + local];
	}
	if (local == 0u) {
		wRowPositions = rowPositions;
	}
	let positions = workgroupUniformLoad(&wRowPositions);
	let iters = (positions + 7u) >> 3u;
	var wPeak = -3.4028234663852886e38;
	var wMass = 0.0;
	var wOut = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var step = 0u; step < iters; step += 1u) {
		let pos = step * 8u + warp;
		let hasPos = live && pos < positions;
		var dotSum = 0.0;
		if (hasPos) {
			let kRow = key + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					dotSum = dotSum + qDecode[d] * cache[kRow + d];
				}
			}
		}
		let score = warpSum32(invocation, dispatch, dotSum) * bitcast<f32>(shape.scale);
		if (hasPos) {
			let nextPeak = max(wPeak, score);
			let alpha = select(0.0, exp(wPeak - nextPeak), wMass > 0.0);
			let beta = exp(score - nextPeak);
			wMass = wMass * alpha + beta;
			wPeak = nextPeak;
			let vRow = value + pos * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let d = lane + slot * 32u;
				if (d < width) {
					wOut[slot] = wOut[slot] * alpha + beta * cache[vRow + d];
				}
			}
		}
	}
	if (lane == 0u) {
		wPeaks[warp] = wPeak;
		wMasses[warp] = wMass;
	}
	for (var slot = 0u; slot < 8u; slot += 1u) {
		let d = lane + slot * 32u;
		if (d < width) {
			wOuts[warp * 256u + d] = wOut[slot];
		}
	}
	workgroupBarrier();
	finishAttendDecode(live, local, width, token, headIdx);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'f32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.attendDecodeState, FORWARD_FRAGMENTS.attendDecode],
		}),
		slotsF16Decode: createWGSLProgram({
			name: 'attend.slotsF16Decode',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let headIdx = item % shape.heads;
	let bundle = headIdx / shape.ratio;
	let width = shape.width;
	let headWords = width >> 1u;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, min(shape.past, table[entry + 1u] + 1u), live);
	let query = shape.queries + token * shape.queryStride + headIdx * shape.queryPitch;
	let key = shape.keys + slotBase + bundle * headWords;
	let value = shape.values + slotBase + bundle * headWords;
	if (live && local < width) {
		qDecode[local] = state[query + local];
	}
	if (local == 0u) {
		wRowPositions = rowPositions;
	}
	let positions = workgroupUniformLoad(&wRowPositions);
	let iters = (positions + 7u) >> 3u;
	var wPeak = -3.4028234663852886e38;
	var wMass = 0.0;
	var wOut = array<vec2<f32>, 4>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
	for (var step = 0u; step < iters; step += 1u) {
		let pos = step * 8u + warp;
		let hasPos = live && pos < positions;
		var dotSum = 0.0;
		if (hasPos) {
			let kRow = key + pos * shape.span;
			for (var slot = 0u; slot < 4u; slot += 1u) {
				let pair = lane + slot * 32u;
				if (pair < headWords) {
					let kp = unpack2x16float(cache[kRow + pair]);
					dotSum = dotSum + qDecode[pair * 2u] * kp.x + qDecode[pair * 2u + 1u] * kp.y;
				}
			}
		}
		let score = warpSum32(invocation, dispatch, dotSum) * bitcast<f32>(shape.scale);
		if (hasPos) {
			let nextPeak = max(wPeak, score);
			let alpha = select(0.0, exp(wPeak - nextPeak), wMass > 0.0);
			let beta = exp(score - nextPeak);
			wMass = wMass * alpha + beta;
			wPeak = nextPeak;
			let vRow = value + pos * shape.span;
			for (var slot = 0u; slot < 4u; slot += 1u) {
				let pair = lane + slot * 32u;
				if (pair < headWords) {
					wOut[slot] = wOut[slot] * alpha + beta * unpack2x16float(cache[vRow + pair]);
				}
			}
		}
	}
	if (lane == 0u) {
		wPeaks[warp] = wPeak;
		wMasses[warp] = wMass;
	}
	for (var slot = 0u; slot < 4u; slot += 1u) {
		let pair = lane + slot * 32u;
		if (pair < headWords) {
			wOuts[warp * 256u + pair * 2u] = wOut[slot].x;
			wOuts[warp * 256u + pair * 2u + 1u] = wOut[slot].y;
		}
	}
	workgroupBarrier();
	finishAttendDecode(live, local, width, token, headIdx);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.attendDecodeState, FORWARD_FRAGMENTS.attendDecode],
		}),
		slotsQ8_0Decode: createWGSLProgram({
			name: 'attend.slotsQ8_0Decode',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let inRange = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let headIdx = item % shape.heads;
	let bundle = headIdx / shape.ratio;
	let width = shape.width;
	let entry = table[1u] + select(0u, token, inRange) * 2u;
	let slot = select(0xffffffffu, table[entry], inRange);
	let live = inRange && slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let rowPositions = select(0u, min(shape.past, table[entry + 1u] + 1u), live);
	let query = shape.queries + token * shape.queryStride + headIdx * shape.queryPitch;
	if (live && local < width) {
		qDecode[local] = state[query + local];
	}
	if (local == 0u) {
		wRowPositions = rowPositions;
	}
	let positions = workgroupUniformLoad(&wRowPositions);
	if (width == 64u) {
		let worker = local >> 3u;
		let subLane = local & 7u;
		let q0 = vec4<f32>(
			qDecode[subLane * 4u],
			qDecode[subLane * 4u + 1u],
			qDecode[subLane * 4u + 2u],
			qDecode[subLane * 4u + 3u],
		);
		let q1 = vec4<f32>(
			qDecode[32u + subLane * 4u],
			qDecode[32u + subLane * 4u + 1u],
			qDecode[32u + subLane * 4u + 2u],
			qDecode[32u + subLane * 4u + 3u],
		);
		let keyWord0 = shape.keys + slotBase + bundle * 17u;
		let valWord0 = shape.values + slotBase + bundle * 17u;
		let rowWords = shape.span;
		let scaleBits = bitcast<f32>(shape.scale);
		let iters = (positions + 31u) >> 5u;
		var peak = -3.4028234663852886e38;
		var mass = 0.0;
		var acc0 = vec4<f32>(0.0);
		var acc1 = vec4<f32>(0.0);
		for (var step = 0u; step < iters; step += 1u) {
			let pos = step * 32u + worker;
			let hasPos = live && pos < positions;
			var partial = 0.0;
			if (hasPos) {
				let kw = keyWord0 + pos * rowWords;
				let scK0 = unpack2x16float(cache[kw]).x;
				let rawK0 = readUnalignedWord(cache[kw + subLane], cache[kw + subLane + 1u], 2u);
				let k0 = vec4<f32>(unpackSignedBytes(rawK0)) * scK0;
				let scK1 = unpack2x16float(cache[kw + 8u]).y;
				let k1 = vec4<f32>(unpackSignedBytes(cache[kw + 9u + subLane])) * scK1;
				partial = dot(q0, k0) + dot(q1, k1);
			}
			let score = sumRow8(invocation, dispatch, partial) * scaleBits;
			if (hasPos) {
				let nextPeak = max(peak, score);
				let alpha = select(0.0, exp(peak - nextPeak), mass > 0.0);
				let beta = exp(score - nextPeak);
				mass = mass * alpha + beta;
				peak = nextPeak;
				let vw = valWord0 + pos * rowWords;
				let scV0 = unpack2x16float(cache[vw]).x;
				let rawV0 = readUnalignedWord(cache[vw + subLane], cache[vw + subLane + 1u], 2u);
				let v0 = vec4<f32>(unpackSignedBytes(rawV0)) * scV0;
				let scV1 = unpack2x16float(cache[vw + 8u]).y;
				let v1 = vec4<f32>(unpackSignedBytes(cache[vw + 9u + subLane])) * scV1;
				acc0 = acc0 * alpha + v0 * beta;
				acc1 = acc1 * alpha + v1 * beta;
			}
		}
		if (subLane == 0u) {
			wPeaks32[worker] = peak;
			wMasses32[worker] = mass;
		}
		let outBase = worker * 64u + subLane * 4u;
		wOuts[outBase] = acc0.x;
		wOuts[outBase + 1u] = acc0.y;
		wOuts[outBase + 2u] = acc0.z;
		wOuts[outBase + 3u] = acc0.w;
		wOuts[outBase + 32u] = acc1.x;
		wOuts[outBase + 33u] = acc1.y;
		wOuts[outBase + 34u] = acc1.z;
		wOuts[outBase + 35u] = acc1.w;
		workgroupBarrier();
		if (live && local < 64u) {
			var gPeak = -3.4028234663852886e38;
			for (var w = 0u; w < 32u; w += 1u) {
				if (wMasses32[w] > 0.0) {
					gPeak = max(gPeak, wPeaks32[w]);
				}
			}
			var gMass = 0.0;
			var gVal = 0.0;
			for (var w = 0u; w < 32u; w += 1u) {
				let wm = wMasses32[w];
				if (wm > 0.0) {
					let f = exp(wPeaks32[w] - gPeak);
					gMass = gMass + wm * f;
					gVal = gVal + wOuts[w * 64u + local] * f;
				}
			}
			let dst = shape.destination + token * shape.destinationStride + headIdx * 64u;
			state[dst + local] = select(0.0, gVal / gMass, gMass > 0.0);
		}
	} else {
		let warp = local / 32u;
		let lane = local % 32u;
		let headBlocks = width >> 5u;
		let keyByte0 = (shape.keys + slotBase) * 4u + bundle * headBlocks * 34u;
		let valByte0 = (shape.values + slotBase) * 4u + bundle * headBlocks * 34u;
		let rowBytes = shape.span * 4u;
		let iters = (positions + 7u) >> 3u;
		var wPeak = -3.4028234663852886e38;
		var wMass = 0.0;
		var wOut = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
		for (var step = 0u; step < iters; step += 1u) {
			let pos = step * 8u + warp;
			let hasPos = live && pos < positions;
			var dotSum = 0.0;
			if (hasPos) {
				let kRowByte = keyByte0 + pos * rowBytes;
				for (var b = 0u; b < headBlocks; b += 1u) {
					let bByte = kRowByte + b * 34u;
					let scPair = unpack2x16float(cache[bByte >> 2u]);
					let sc = select(scPair.x, scPair.y, (bByte & 2u) != 0u);
					let cAddr = bByte + 2u + lane;
					let code = signByte(readWordByte(cache[cAddr >> 2u], cAddr));
					dotSum = dotSum + qDecode[b * 32u + lane] * (f32(code) * sc);
				}
			}
			let score = warpSum32(invocation, dispatch, dotSum) * bitcast<f32>(shape.scale);
			if (hasPos) {
				let nextPeak = max(wPeak, score);
				let alpha = select(0.0, exp(wPeak - nextPeak), wMass > 0.0);
				let beta = exp(score - nextPeak);
				wMass = wMass * alpha + beta;
				wPeak = nextPeak;
				let vRowByte = valByte0 + pos * rowBytes;
				for (var b = 0u; b < headBlocks; b += 1u) {
					let bByte = vRowByte + b * 34u;
					let scPair = unpack2x16float(cache[bByte >> 2u]);
					let sc = select(scPair.x, scPair.y, (bByte & 2u) != 0u);
					let cAddr = bByte + 2u + lane;
					let code = signByte(readWordByte(cache[cAddr >> 2u], cAddr));
					wOut[b] = wOut[b] * alpha + beta * (f32(code) * sc);
				}
			}
		}
		if (lane == 0u) {
			wPeaks[warp] = wPeak;
			wMasses[warp] = wMass;
		}
		for (var b = 0u; b < headBlocks; b += 1u) {
			wOuts[warp * 256u + b * 32u + lane] = wOut[b];
		}
		workgroupBarrier();
		finishAttendDecode(live, local, width, token, headIdx);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read', element: 'u32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.attend },
			uses: [
				WGSL_PLACE,
				WGSL_BYTES,
				FORWARD_FRAGMENTS.attendDecodeState,
				FORWARD_FRAGMENTS.attendDecode,
				createWGSLReduce({
					workgroup: 256,
					width: 8,
					operation: 'sum',
					element: 'f32',
					name: 'sumRow8',
				}),
				createWGSLFragment({
					name: 'attendQ8DecodeState',
					source: /* wgsl */ `
var<workgroup> wPeaks32: array<f32, 32>;
var<workgroup> wMasses32: array<f32, 32>;
`,
				}),
			],
		}),
	}),
	scale: Object.freeze({
		main: createWGSLProgram({
			name: 'scale.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] * state[shape.factors + index];
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.scale },
			uses: [WGSL_PLACE],
		}),
	}),
	add: Object.freeze({
		main: createWGSLProgram({
			name: 'add.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] + state[shape.source + index];
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.add },
			uses: [WGSL_PLACE],
		}),
	}),
	gate: Object.freeze({
		main: createWGSLProgram({
			name: 'gate.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.count * shape.width) {
		return;
	}
	let row = shape.source + index + (index / shape.width) * shape.width;
	let lead = state[row];
	let up = state[row + shape.width];
	state[shape.destination + index] = computeSwiglu(lead, up);
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.gate },
			uses: [WGSL_PLACE, WGSL_ACTIVATION],
		}),
	}),
	convolve: Object.freeze({
		main: createWGSLProgram({
			name: 'convolve.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let channel = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (channel >= shape.channels) {
		return;
	}
	let tap = shape.taps + 4u * channel;
	let oldest = bitcast<f32>(weights[tap]);
	let older = bitcast<f32>(weights[tap + 1u]);
	let old = bitcast<f32>(weights[tap + 2u]);
	let own = bitcast<f32>(weights[tap + 3u]);
	let cache = shape.window + channel;
	var first = 0.0;
	var second = 0.0;
	var third = 0.0;
	if (shape.cold == 0u) {
		first = state[cache];
		second = state[cache + shape.channels];
		third = state[cache + 2u * shape.channels];
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let at = shape.rows + token * shape.stride + channel;
		let fresh = state[at];
		let sum = oldest * first + older * second + old * third + own * fresh;
		state[at] = sum / (1.0 + exp(-sum));
		first = second;
		second = third;
		third = fresh;
	}
	state[cache] = first;
	state[cache + shape.channels] = second;
	state[cache + 2u * shape.channels] = third;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.convolve },
			uses: [WGSL_PLACE],
		}),
		slot: createWGSLProgram({
			name: 'convolve.slot',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let channel = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (channel >= shape.channels) {
		return;
	}
	let tap = shape.taps + 4u * channel;
	let oldest = bitcast<f32>(weights[tap]);
	let older = bitcast<f32>(weights[tap + 1u]);
	let old = bitcast<f32>(weights[tap + 2u]);
	let own = bitcast<f32>(weights[tap + 3u]);
	let window = shape.window + channel;
	var first = 0.0;
	var second = 0.0;
	var third = 0.0;
	if (shape.cold == 0u) {
		first = cache[window];
		second = cache[window + shape.channels];
		third = cache[window + 2u * shape.channels];
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let at = shape.rows + token * shape.stride + channel;
		let fresh = state[at];
		let sum = oldest * first + older * second + old * third + own * fresh;
		state[at] = sum / (1.0 + exp(-sum));
		first = second;
		second = third;
		third = fresh;
	}
	cache[window] = first;
	cache[window + shape.channels] = second;
	cache[window + 2u * shape.channels] = third;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.convolve },
			uses: [WGSL_PLACE],
		}),
		slots: createWGSLProgram({
			name: 'convolve.slots',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let wg = readPlace(dispatch);
	let per = (shape.channels + 63u) / 64u;
	let span = wg / per;
	if (span >= shape.count) {
		return;
	}
	let channel = (wg % per) * 64u + invocation.local_invocation_index;
	if (channel >= shape.channels) {
		return;
	}
	let entry = table[2u] + span * 4u;
	let slot = table[entry];
	if (slot == 0xffffffffu) {
		return;
	}
	let slotBase = slot * table[0u];
	let row = table[entry + 1u];
	let cold = table[entry + 2u];
	let tap = shape.taps + 4u * channel;
	let oldest = bitcast<f32>(weights[tap]);
	let older = bitcast<f32>(weights[tap + 1u]);
	let old = bitcast<f32>(weights[tap + 2u]);
	let own = bitcast<f32>(weights[tap + 3u]);
	let window = shape.window + slotBase + channel;
	var first = 0.0;
	var second = 0.0;
	var third = 0.0;
	if (cold == 0u) {
		first = cache[window];
		second = cache[window + shape.channels];
		third = cache[window + 2u * shape.channels];
	}
	let at = shape.rows + row * shape.stride + channel;
	let fresh = state[at];
	let sum = oldest * first + older * second + old * third + own * fresh;
	state[at] = sum / (1.0 + exp(-sum));
	cache[window] = second;
	cache[window + shape.channels] = third;
	cache[window + 2u * shape.channels] = fresh;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				cache: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.convolve },
			uses: [WGSL_PLACE],
		}),
	}),
	unit: Object.freeze({
		main: createWGSLProgram({
			name: 'unit.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count * shape.rows;
	let start = shape.base + (row / shape.rows) * shape.stride + (row % shape.rows) * shape.width;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[start + lane];
			squares = squares + value * value;
		}
	}
	let scale = inverseSqrt(sumRow(invocation, dispatch, squares) + bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[start + lane] = state[start + lane] * scale;
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.unit },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRow],
		}),
	}),
	decay: Object.freeze({
		main: createWGSLProgram({
			name: 'decay.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let head = index % shape.width;
	let at = shape.base + token * shape.stride + head;
	let raised = state[at] + bitcast<f32>(biases[shape.bias + head]);
	let softplus = computeSoftplus(raised);
	state[at] = exp(softplus * bitcast<f32>(factors[shape.factor + head]));
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				biases: { access: 'read', element: 'u32' },
				factors: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.decay },
			uses: [WGSL_PLACE, WGSL_MATH],
		}),
	}),
	recur: Object.freeze({
		main: createWGSLProgram({
			name: 'recur.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	if (shape.count == 1u && shape.width == 128u) {
		let wg = readPlace(dispatch);
		let head = wg >> 1u;
		if (head >= shape.values) {
			return;
		}
		let local = invocation.local_invocation_index;
		let baseLine = (wg & 1u) * 64u;
		let row = shape.rows;
		let lane = (head % shape.keys) * 128u;
		let query = row + lane;
		let key = row + shape.keys * 128u + lane;
		let value = row + 2u * shape.keys * 128u + head * 128u;
		let channels = (2u * shape.keys + shape.values) * 128u;
		let inner = shape.values * 128u;
		let beta = state[row + channels + inner + head];
		let decay = state[row + channels + inner + shape.values + head];
		let outScale = bitcast<f32>(shape.scale);
		let cellBase = shape.cells + (head * 128u + baseLine) * 128u;
		kTile[local] = state[key + local];
		kTile[local + 64u] = state[key + local + 64u];
		qTile[local] = state[query + local];
		qTile[local + 64u] = state[query + local + 64u];
		workgroupBarrier();
		let tr = local >> 2u;
		let tl = local & 3u;
		let sRow = tr * 128u;
		let pBase = tr * 4u;
		for (var rBase = 0u; rBase < 64u; rBase += 16u) {
			if (shape.cold == 1u) {
				for (var r = 0u; r < 16u; r += 1u) {
					let sOff = r * 128u;
					sTile[sOff + local] = 0.0;
					sTile[sOff + local + 64u] = 0.0;
				}
			} else {
				for (var r = 0u; r < 16u; r += 1u) {
					let cOff = cellBase + (rBase + r) * 128u;
					let sOff = r * 128u;
					sTile[sOff + local] = state[cOff + local];
					sTile[sOff + local + 64u] = state[cOff + local + 64u];
				}
			}
			workgroupBarrier();
			var acc = 0.0;
			for (var col = tl; col < 128u; col += 4u) {
				let v = sTile[sRow + col] * decay;
				sTile[sRow + col] = v;
				acc = acc + v * kTile[col];
			}
			p4[local] = acc;
			workgroupBarrier();
			let predicted = (p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u]);
			workgroupBarrier();
			let line = baseLine + rBase + tr;
			let change = (state[value + line] - predicted) * beta;
			var outAcc = 0.0;
			for (var col = tl; col < 128u; col += 4u) {
				let v = sTile[sRow + col] + change * kTile[col];
				sTile[sRow + col] = v;
				outAcc = outAcc + v * qTile[col];
			}
			p4[local] = outAcc;
			workgroupBarrier();
			if (tl == 0u) {
				state[shape.destination + head * 128u + line] = ((p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u])) * outScale;
			}
			for (var r = 0u; r < 16u; r += 1u) {
				let cOff = cellBase + (rBase + r) * 128u;
				let sOff = r * 128u;
				state[cOff + local] = sTile[sOff + local];
				state[cOff + local + 64u] = sTile[sOff + local + 64u];
			}
			workgroupBarrier();
		}
		return;
	}
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let head = index / shape.width;
	if (head >= shape.values) {
		return;
	}
	let line = index % shape.width;
	let lane = (head % shape.keys) * shape.width;
	let cell = shape.cells + (head * shape.width + line) * shape.width;
	let channels = (2u * shape.keys + shape.values) * shape.width;
	let inner = shape.values * shape.width;
	let outScale = bitcast<f32>(shape.scale);
	if (shape.count > 1u && shape.width <= 128u) {
		var rowS: array<f32, 128>;
		if (shape.cold == 1u) {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = 0.0;
			}
		} else {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = state[cell + column];
			}
		}
		for (var token = 0u; token < shape.count; token += 1u) {
			let row = shape.rows + token * shape.stride;
			let query = row + lane;
			let key = row + shape.keys * shape.width + lane;
			let value = row + 2u * shape.keys * shape.width + head * shape.width;
			let beta = state[row + channels + inner + head];
			let decay = state[row + channels + inner + shape.values + head];
			var one = 0.0;
			var two = 0.0;
			var three = 0.0;
			var four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] * decay;
				let second = rowS[column + 1u] * decay;
				let third = rowS[column + 2u] * decay;
				let fourth = rowS[column + 3u] * decay;
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[key + column];
				two = two + second * state[key + column + 1u];
				three = three + third * state[key + column + 2u];
				four = four + fourth * state[key + column + 3u];
			}
			let predicted = (one + two) + (three + four);
			let change = (state[value + line] - predicted) * beta;
			one = 0.0;
			two = 0.0;
			three = 0.0;
			four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] + change * state[key + column];
				let second = rowS[column + 1u] + change * state[key + column + 1u];
				let third = rowS[column + 2u] + change * state[key + column + 2u];
				let fourth = rowS[column + 3u] + change * state[key + column + 3u];
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[query + column];
				two = two + second * state[query + column + 1u];
				three = three + third * state[query + column + 2u];
				four = four + fourth * state[query + column + 3u];
			}
			state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
		}
		for (var column = 0u; column < shape.width; column += 1u) {
			state[cell + column] = rowS[column];
		}
		return;
	}
	if (shape.cold == 1u) {
		for (var column = 0u; column < shape.width; column += 1u) {
			state[cell + column] = 0.0;
		}
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let row = shape.rows + token * shape.stride;
		let query = row + lane;
		let key = row + shape.keys * shape.width + lane;
		let value = row + 2u * shape.keys * shape.width + head * shape.width;
		let beta = state[row + channels + inner + head];
		let decay = state[row + channels + inner + shape.values + head];
		var one = 0.0;
		var two = 0.0;
		var three = 0.0;
		var four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = state[at] * decay;
			let second = state[at + 1u] * decay;
			let third = state[at + 2u] * decay;
			let fourth = state[at + 3u] * decay;
			state[at] = first;
			state[at + 1u] = second;
			state[at + 2u] = third;
			state[at + 3u] = fourth;
			one = one + first * state[key + column];
			two = two + second * state[key + column + 1u];
			three = three + third * state[key + column + 2u];
			four = four + fourth * state[key + column + 3u];
		}
		let predicted = (one + two) + (three + four);
		let change = (state[value + line] - predicted) * beta;
		one = 0.0;
		two = 0.0;
		three = 0.0;
		four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = state[at] + change * state[key + column];
			let second = state[at + 1u] + change * state[key + column + 1u];
			let third = state[at + 2u] + change * state[key + column + 2u];
			let fourth = state[at + 3u] + change * state[key + column + 3u];
			state[at] = first;
			state[at + 1u] = second;
			state[at + 2u] = third;
			state[at + 3u] = fourth;
			one = one + first * state[query + column];
			two = two + second * state[query + column + 1u];
			three = three + third * state[query + column + 2u];
			four = four + fourth * state[query + column + 3u];
		}
		state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.recur },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.recurTile],
		}),
		slot: createWGSLProgram({
			name: 'recur.slot',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	if (shape.count == 1u && shape.width == 128u) {
		let wg = readPlace(dispatch);
		let head = wg >> 1u;
		if (head >= shape.values) {
			return;
		}
		let local = invocation.local_invocation_index;
		let baseLine = (wg & 1u) * 64u;
		let row = shape.rows;
		let lane = (head % shape.keys) * 128u;
		let query = row + lane;
		let key = row + shape.keys * 128u + lane;
		let value = row + 2u * shape.keys * 128u + head * 128u;
		let channels = (2u * shape.keys + shape.values) * 128u;
		let inner = shape.values * 128u;
		let beta = state[row + channels + inner + head];
		let decay = state[row + channels + inner + shape.values + head];
		let outScale = bitcast<f32>(shape.scale);
		let cellBase = shape.cells + (head * 128u + baseLine) * 128u;
		kTile[local] = state[key + local];
		kTile[local + 64u] = state[key + local + 64u];
		qTile[local] = state[query + local];
		qTile[local + 64u] = state[query + local + 64u];
		workgroupBarrier();
		let tr = local >> 2u;
		let tl = local & 3u;
		let sRow = tr * 128u;
		let pBase = tr * 4u;
		for (var rBase = 0u; rBase < 64u; rBase += 16u) {
			if (shape.cold == 1u) {
				for (var r = 0u; r < 16u; r += 1u) {
					let sOff = r * 128u;
					sTile[sOff + local] = 0.0;
					sTile[sOff + local + 64u] = 0.0;
				}
			} else {
				for (var r = 0u; r < 16u; r += 1u) {
					let cOff = cellBase + (rBase + r) * 128u;
					let sOff = r * 128u;
					sTile[sOff + local] = cache[cOff + local];
					sTile[sOff + local + 64u] = cache[cOff + local + 64u];
				}
			}
			workgroupBarrier();
			var acc = 0.0;
			for (var col = tl; col < 128u; col += 4u) {
				let v = sTile[sRow + col] * decay;
				sTile[sRow + col] = v;
				acc = acc + v * kTile[col];
			}
			p4[local] = acc;
			workgroupBarrier();
			let predicted = (p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u]);
			workgroupBarrier();
			let line = baseLine + rBase + tr;
			let change = (state[value + line] - predicted) * beta;
			var outAcc = 0.0;
			for (var col = tl; col < 128u; col += 4u) {
				let v = sTile[sRow + col] + change * kTile[col];
				sTile[sRow + col] = v;
				outAcc = outAcc + v * qTile[col];
			}
			p4[local] = outAcc;
			workgroupBarrier();
			if (tl == 0u) {
				state[shape.destination + head * 128u + line] = ((p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u])) * outScale;
			}
			for (var r = 0u; r < 16u; r += 1u) {
				let cOff = cellBase + (rBase + r) * 128u;
				let sOff = r * 128u;
				cache[cOff + local] = sTile[sOff + local];
				cache[cOff + local + 64u] = sTile[sOff + local + 64u];
			}
			workgroupBarrier();
		}
		return;
	}
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let head = index / shape.width;
	if (head >= shape.values) {
		return;
	}
	let line = index % shape.width;
	let lane = (head % shape.keys) * shape.width;
	let cell = shape.cells + (head * shape.width + line) * shape.width;
	let channels = (2u * shape.keys + shape.values) * shape.width;
	let inner = shape.values * shape.width;
	let outScale = bitcast<f32>(shape.scale);
	if (shape.count > 1u && shape.width <= 128u) {
		var rowS: array<f32, 128>;
		if (shape.cold == 1u) {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = 0.0;
			}
		} else {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = cache[cell + column];
			}
		}
		for (var token = 0u; token < shape.count; token += 1u) {
			let row = shape.rows + token * shape.stride;
			let query = row + lane;
			let key = row + shape.keys * shape.width + lane;
			let value = row + 2u * shape.keys * shape.width + head * shape.width;
			let beta = state[row + channels + inner + head];
			let decay = state[row + channels + inner + shape.values + head];
			var one = 0.0;
			var two = 0.0;
			var three = 0.0;
			var four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] * decay;
				let second = rowS[column + 1u] * decay;
				let third = rowS[column + 2u] * decay;
				let fourth = rowS[column + 3u] * decay;
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[key + column];
				two = two + second * state[key + column + 1u];
				three = three + third * state[key + column + 2u];
				four = four + fourth * state[key + column + 3u];
			}
			let predicted = (one + two) + (three + four);
			let change = (state[value + line] - predicted) * beta;
			one = 0.0;
			two = 0.0;
			three = 0.0;
			four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] + change * state[key + column];
				let second = rowS[column + 1u] + change * state[key + column + 1u];
				let third = rowS[column + 2u] + change * state[key + column + 2u];
				let fourth = rowS[column + 3u] + change * state[key + column + 3u];
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[query + column];
				two = two + second * state[query + column + 1u];
				three = three + third * state[query + column + 2u];
				four = four + fourth * state[query + column + 3u];
			}
			state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
		}
		for (var column = 0u; column < shape.width; column += 1u) {
			cache[cell + column] = rowS[column];
		}
		return;
	}
	if (shape.cold == 1u) {
		for (var column = 0u; column < shape.width; column += 1u) {
			cache[cell + column] = 0.0;
		}
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let row = shape.rows + token * shape.stride;
		let query = row + lane;
		let key = row + shape.keys * shape.width + lane;
		let value = row + 2u * shape.keys * shape.width + head * shape.width;
		let beta = state[row + channels + inner + head];
		let decay = state[row + channels + inner + shape.values + head];
		var one = 0.0;
		var two = 0.0;
		var three = 0.0;
		var four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = cache[at] * decay;
			let second = cache[at + 1u] * decay;
			let third = cache[at + 2u] * decay;
			let fourth = cache[at + 3u] * decay;
			cache[at] = first;
			cache[at + 1u] = second;
			cache[at + 2u] = third;
			cache[at + 3u] = fourth;
			one = one + first * state[key + column];
			two = two + second * state[key + column + 1u];
			three = three + third * state[key + column + 2u];
			four = four + fourth * state[key + column + 3u];
		}
		let predicted = (one + two) + (three + four);
		let change = (state[value + line] - predicted) * beta;
		one = 0.0;
		two = 0.0;
		three = 0.0;
		four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = cache[at] + change * state[key + column];
			let second = cache[at + 1u] + change * state[key + column + 1u];
			let third = cache[at + 2u] + change * state[key + column + 2u];
			let fourth = cache[at + 3u] + change * state[key + column + 3u];
			cache[at] = first;
			cache[at + 1u] = second;
			cache[at + 2u] = third;
			cache[at + 3u] = fourth;
			one = one + first * state[query + column];
			two = two + second * state[query + column + 1u];
			three = three + third * state[query + column + 2u];
			four = four + fourth * state[query + column + 3u];
		}
		state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.recur },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.recurTile],
		}),
		slots: createWGSLProgram({
			name: 'recur.slots',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let wg = readPlace(dispatch);
	let per = shape.values * 2u;
	let span = wg / per;
	if (span >= shape.count) {
		return;
	}
	let sub = wg % per;
	let head = sub >> 1u;
	let local = invocation.local_invocation_index;
	let baseLine = (sub & 1u) * 64u;
	let entry = table[2u] + span * 4u;
	let slot = table[entry];
	let live = slot != 0xffffffffu;
	let slotBase = select(0u, slot * table[0u], live);
	let packed = select(0u, table[entry + 1u], live);
	let cold = select(1u, table[entry + 2u], live);
	let row = shape.rows + packed * shape.stride;
	let lane = (head % shape.keys) * 128u;
	let query = row + lane;
	let key = row + shape.keys * 128u + lane;
	let value = row + 2u * shape.keys * 128u + head * 128u;
	let channels = (2u * shape.keys + shape.values) * 128u;
	let inner = shape.values * 128u;
	let beta = select(0.0, state[row + channels + inner + head], live);
	let decay = select(0.0, state[row + channels + inner + shape.values + head], live);
	let outScale = bitcast<f32>(shape.scale);
	let cellBase = shape.cells + slotBase + (head * 128u + baseLine) * 128u;
	if (live) {
		kTile[local] = state[key + local];
		kTile[local + 64u] = state[key + local + 64u];
		qTile[local] = state[query + local];
		qTile[local + 64u] = state[query + local + 64u];
	}
	workgroupBarrier();
	let tr = local >> 2u;
	let tl = local & 3u;
	let sRow = tr * 128u;
	let pBase = tr * 4u;
	for (var rBase = 0u; rBase < 64u; rBase += 16u) {
		if (cold == 1u) {
			for (var r = 0u; r < 16u; r += 1u) {
				let sOff = r * 128u;
				sTile[sOff + local] = 0.0;
				sTile[sOff + local + 64u] = 0.0;
			}
		} else {
			for (var r = 0u; r < 16u; r += 1u) {
				let cOff = cellBase + (rBase + r) * 128u;
				let sOff = r * 128u;
				sTile[sOff + local] = cache[cOff + local];
				sTile[sOff + local + 64u] = cache[cOff + local + 64u];
			}
		}
		workgroupBarrier();
		var acc = 0.0;
		for (var col = tl; col < 128u; col += 4u) {
			let v = sTile[sRow + col] * decay;
			sTile[sRow + col] = v;
			acc = acc + v * kTile[col];
		}
		p4[local] = acc;
		workgroupBarrier();
		let predicted = (p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u]);
		workgroupBarrier();
		let line = baseLine + rBase + tr;
		let change = select(0.0, (state[value + line] - predicted) * beta, live);
		var outAcc = 0.0;
		for (var col = tl; col < 128u; col += 4u) {
			let v = sTile[sRow + col] + change * kTile[col];
			sTile[sRow + col] = v;
			outAcc = outAcc + v * qTile[col];
		}
		p4[local] = outAcc;
		workgroupBarrier();
		if (live && tl == 0u) {
			state[shape.destination + packed * shape.spacing + head * 128u + line] = ((p4[pBase] + p4[pBase + 1u]) + (p4[pBase + 2u] + p4[pBase + 3u])) * outScale;
		}
		if (live) {
			for (var r = 0u; r < 16u; r += 1u) {
				let cOff = cellBase + (rBase + r) * 128u;
				let sOff = r * 128u;
				cache[cOff + local] = sTile[sOff + local];
				cache[cOff + local + 64u] = sTile[sOff + local + 64u];
			}
		}
		workgroupBarrier();
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				cache: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.recur },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.recurTile],
		}),
	}),
	pool: Object.freeze({
		main: createWGSLProgram({
			name: 'pool.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[shape.destination + lane] = 0.0;
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let row = shape.source + token * shape.width;
		var squares = 0.0;
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[row + lane];
			squares = squares + value * value;
		}
		let scale = computeNormalizationScale(sumPartials(invocation, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[shape.destination + lane] = state[shape.destination + lane] + bitcast<f32>(weights[shape.gain + lane]) * state[row + lane] * scale;
		}
	}
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[shape.destination + lane] = state[shape.destination + lane] / f32(shape.count);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.pool },
			uses: [WGSL_SUM, WGSL_NORMALIZATION],
		}),
	}),
	lora: Object.freeze({
		project: createWGSLProgram({
			name: 'lora.project',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.rank;
	let token = item / shape.rank;
	let index = item % shape.rank;
	var sum = 0.0;
	if (live) {
		let input = shape.offset + token * shape.columns;
		let weight = shape.matrix + index * shape.columns;
		for (var column = local; column < shape.columns; column += 64u) {
			sum = sum + state[input + column] * adapter[weight + column];
		}
	}
	let total = sumPartials(invocation, sum);
	if (live && local == 0u) {
		adapter[shape.scratch + item] = total;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				adapter: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.lora },
			uses: [WGSL_PLACE, WGSL_SUM],
		}),
		projectFast: createWGSLProgram({
			name: 'lora.projectFast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let warp = local / 32u;
	let lane = local % 32u;
	let wg = readPlace(dispatch);
	let rGroups = max(1u, (shape.rank + 7u) >> 3u);
	let token = wg / rGroups;
	let rankIdx = (wg % rGroups) * 8u + warp;
	let liveToken = token < shape.count;
	let liveRow = liveToken && rankIdx < shape.rank;
	let input = shape.offset + select(0u, token, liveToken) * shape.columns;
	let weight = shape.matrix + select(0u, rankIdx, liveRow) * shape.columns;
	var sum = 0.0;
	for (var cBase = 0u; cBase < shape.columns; cBase += 256u) {
		let c = cBase + local;
		var xVal = 0.0;
		if (liveToken && c < shape.columns) {
			xVal = state[input + c];
		}
		xTile[local] = xVal;
		workgroupBarrier();
		if (liveRow) {
			let chunkQuads = min(256u, shape.columns - cBase) >> 2u;
			let wBase = weight + cBase;
			for (var q = lane; q < chunkQuads; q += 32u) {
				let qOff = q * 4u;
				let xv = vec4<f32>(xTile[qOff], xTile[qOff + 1u], xTile[qOff + 2u], xTile[qOff + 3u]);
				let wv = vec4<f32>(
					adapter[wBase + qOff],
					adapter[wBase + qOff + 1u],
					adapter[wBase + qOff + 2u],
					adapter[wBase + qOff + 3u],
				);
				sum = sum + dot(xv, wv);
			}
		}
		workgroupBarrier();
	}
	let total = warpSum32(invocation, dispatch, sum);
	if (liveRow && lane == 0u) {
		adapter[shape.scratch + token * shape.rank + rankIdx] = total;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				adapter: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.lora },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.loraProjectShared, FORWARD_FRAGMENTS.attendDecode],
		}),
		accumulate: createWGSLProgram({
			name: 'lora.accumulate',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let item = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (item >= shape.count * shape.rows) {
		return;
	}
	let token = item / shape.rows;
	let out = item % shape.rows;
	let hidden = shape.scratch + token * shape.rank;
	let weight = shape.matrix + out * shape.rank;
	var sum = 0.0;
	for (var index = 0u; index < shape.rank; index += 1u) {
		sum = sum + adapter[weight + index] * adapter[hidden + index];
	}
	let at = shape.offset + token * shape.stride + out;
	state[at] = state[at] + bitcast<f32>(shape.factor) * sum;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				adapter: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.lora },
			uses: [WGSL_PLACE],
		}),
	}),
	select: Object.freeze({
		argmax1: createWGSLProgram({
			name: 'select.argmax1',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let group = dispatch.workgroup_id.x;
	let step = shape.blocks * 64u;
	var bestVal = -3.4028234663852886e38;
	var bestId = 0xffffffffu;
	for (var idx = group * 64u + local; idx < shape.length; idx += step) {
		let val = bitcast<f32>(state[shape.source + idx]);
		if (isBetter(val, idx, bestVal, bestId)) {
			bestVal = val;
			bestId = idx;
		}
	}
	let winner = argMaxSelect(
		invocation,
		dispatch,
		select(bitcast<f32>(0x7fc00000u | (local & 0u)), bestVal, bestId != 0xffffffffu),
		bestId,
	);
	if (local == 0u) {
		let out = shape.scratch + group * 2u;
		state[out] = winner.index;
		state[out + 1u] = bitcast<u32>(winner.value);
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
			uses: [FORWARD_FRAGMENTS.selection, FORWARD_FRAGMENTS.argMaxSelect],
		}),
		argmax2: createWGSLProgram({
			name: 'select.argmax2',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	var bestVal = -3.4028234663852886e38;
	var bestId = 0xffffffffu;
	for (var idx = local; idx < shape.blocks; idx += 64u) {
		let off = shape.scratch + idx * 2u;
		let id = state[off];
		let val = bitcast<f32>(state[off + 1u]);
		if (isBetter(val, id, bestVal, bestId)) {
			bestVal = val;
			bestId = id;
		}
	}
	let winner = argMaxSelect(
		invocation,
		dispatch,
		select(bitcast<f32>(0x7fc00000u | (local & 0u)), bestVal, bestId != 0xffffffffu),
		bestId,
	);
	if (local == 0u) {
		state[shape.destination] = winner.index;
		state[shape.destination + 1u] = bitcast<u32>(winner.value);
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
			uses: [FORWARD_FRAGMENTS.selection, FORWARD_FRAGMENTS.argMaxSelect],
		}),
		topk1: createWGSLProgram({
			name: 'select.topk1',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let group = dispatch.workgroup_id.x;
	let k = shape.limit;
	bestVals[local] = -3.4028234663852886e38;
	bestIds[local] = 0xffffffffu;
	if (local == 0u) {
		atomicStore(&anyBetter, 0u);
	}
	workgroupBarrier();
	let chunk = (shape.length + shape.blocks - 1u) / shape.blocks;
	let start = group * chunk;
	let end = min(shape.length, start + chunk);
	let rounds = (end - min(start, end) + 63u) / 64u;
	for (var r = 0u; r < rounds; r += 1u) {
		let idx = start + r * 64u + local;
		var candId = 0xffffffffu;
		var candVal = -3.4028234663852886e38;
		if (idx < end) {
			let val = bitcast<f32>(state[shape.source + idx]);
			if (isBetter(val, idx, bestVals[k - 1u], bestIds[k - 1u])) {
				candId = idx;
				candVal = val;
				atomicStore(&anyBetter, 1u);
			}
		}
		candIds[local] = candId;
		candVals[local] = candVal;
		workgroupBarrier();
		if (local == 0u && atomicLoad(&anyBetter) != 0u) {
			for (var j = 0u; j < 64u; j += 1u) {
				let cid = candIds[j];
				if (cid == 0xffffffffu) {
					continue;
				}
				let cval = candVals[j];
				if (!isBetter(cval, cid, bestVals[k - 1u], bestIds[k - 1u])) {
					continue;
				}
				var pos = k - 1u;
				while (pos > 0u && isBetter(cval, cid, bestVals[pos - 1u], bestIds[pos - 1u])) {
					bestVals[pos] = bestVals[pos - 1u];
					bestIds[pos] = bestIds[pos - 1u];
					pos -= 1u;
				}
				bestVals[pos] = cval;
				bestIds[pos] = cid;
			}
			atomicStore(&anyBetter, 0u);
		}
		workgroupBarrier();
	}
	if (local < k) {
		let out = shape.scratch + (group * k + local) * 2u;
		state[out] = bestIds[local];
		state[out + 1u] = bitcast<u32>(bestVals[local]);
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
			uses: [FORWARD_FRAGMENTS.selection],
		}),
		topk2: createWGSLProgram({
			name: 'select.topk2',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let k = shape.limit;
	bestVals[local] = -3.4028234663852886e38;
	bestIds[local] = 0xffffffffu;
	if (local == 0u) {
		atomicStore(&anyBetter, 0u);
	}
	workgroupBarrier();
	let total = shape.blocks * k;
	let rounds = (total + 63u) / 64u;
	for (var r = 0u; r < rounds; r += 1u) {
		let idx = r * 64u + local;
		var candId = 0xffffffffu;
		var candVal = -3.4028234663852886e38;
		if (idx < total) {
			let off = shape.scratch + idx * 2u;
			let id = state[off];
			let val = bitcast<f32>(state[off + 1u]);
			if (isBetter(val, id, bestVals[k - 1u], bestIds[k - 1u])) {
				candId = id;
				candVal = val;
				atomicStore(&anyBetter, 1u);
			}
		}
		candIds[local] = candId;
		candVals[local] = candVal;
		workgroupBarrier();
		if (local == 0u && atomicLoad(&anyBetter) != 0u) {
			for (var j = 0u; j < 64u; j += 1u) {
				let cid = candIds[j];
				if (cid == 0xffffffffu) {
					continue;
				}
				let cval = candVals[j];
				if (!isBetter(cval, cid, bestVals[k - 1u], bestIds[k - 1u])) {
					continue;
				}
				var pos = k - 1u;
				while (pos > 0u && isBetter(cval, cid, bestVals[pos - 1u], bestIds[pos - 1u])) {
					bestVals[pos] = bestVals[pos - 1u];
					bestIds[pos] = bestIds[pos - 1u];
					pos -= 1u;
				}
				bestVals[pos] = cval;
				bestIds[pos] = cid;
			}
			atomicStore(&anyBetter, 0u);
		}
		workgroupBarrier();
	}
	if (local < k) {
		let out = shape.destination + local * 2u;
		state[out] = bestIds[local];
		state[out + 1u] = bitcast<u32>(bestVals[local]);
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
			uses: [FORWARD_FRAGMENTS.selection],
		}),
		mask: createWGSLProgram({
			name: 'select.mask',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	for (var index = local; index < shape.length; index += 64u) {
		let at = shape.source + entries[index];
		state[shape.destination + index] = state[at];
		state[at] = 0xff7fffffu;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				entries: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
		}),
		bitset: createWGSLProgram({
			name: 'select.bitset',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let word = bitset[shape.scratch + (index >> 5u)];
	if (((word >> (index & 31u)) & 1u) == 0u) {
		state[shape.source + index] = 0xff7fffffu;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				bitset: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.select },
			uses: [WGSL_PLACE],
		}),
	}),
	outer: Object.freeze({
		main: createWGSLProgram({
			name: 'outer.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let colBase = dispatch.workgroup_id.y * 32u;
	let splitK = max(1u, dispatch.num_workgroups.z);
	let z = dispatch.workgroup_id.z;
	let idx32 = local % 32u;
	let kBase = local / 32u;
	let colGroup = local % 16u;
	let rowGroup = local / 16u;
	let totalChunks = (shape.count + 31u) / 32u;
	let chunksPerSplit = (totalChunks + splitK - 1u) / splitK;
	let chunkStart = z * chunksPerSplit;
	let chunkEnd = min(totalChunks, chunkStart + chunksPerSplit);
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	let row = rowBase + idx32;
	let column = colBase + idx32;
	let rowIn = row < shape.rows;
	let colIn = column < shape.columns;
	for (var chunk = chunkStart; chunk < chunkEnd; chunk += 1u) {
		for (var step = 0u; step < 4u; step += 1u) {
			let k = kBase + step * 8u;
			let tok = chunk * 32u + k;
			let at = k * 33u + idx32;
			let tokIn = tok < shape.count;
			var lVal = 0.0;
			if (tokIn && rowIn) {
				lVal = state[shape.leftOffset + tok * shape.leftStride + row];
			}
			tileLeft[at] = lVal;
			var rVal = 0.0;
			if (tokIn && colIn) {
				rVal = state[shape.rightOffset + tok * shape.rightStride + column];
			}
			tileRight[at] = rVal;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let r0Off = rowGroup;
		let r1Off = rowGroup + 16u;
		let c0Off = colGroup;
		let c1Off = colGroup + 16u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 33u;
			let l0 = tileLeft[base + r0Off];
			let l1 = tileLeft[base + r1Off];
			let r0 = tileRight[base + c0Off];
			let r1 = tileRight[base + c1Off];
			p00 = p00 + l0 * r0;
			p01 = p01 + l0 * r1;
			p10 = p10 + l1 * r0;
			p11 = p11 + l1 * r1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup;
	let r1 = r0 + 16u;
	let c0 = colBase + colGroup;
	let c1 = c0 + 16u;
	if (splitK > 1u) {
		let splitBase = z * shape.rows * shape.columns;
		if (r0 < shape.rows) {
			let rowOff = splitBase + r0 * shape.columns;
			if (c0 < shape.columns) { outGrad[rowOff + c0] = s00; }
			if (c1 < shape.columns) { outGrad[rowOff + c1] = s01; }
		}
		if (r1 < shape.rows) {
			let rowOff = splitBase + r1 * shape.columns;
			if (c0 < shape.columns) { outGrad[rowOff + c0] = s10; }
			if (c1 < shape.columns) { outGrad[rowOff + c1] = s11; }
		}
		return;
	}
	let factor = bitcast<f32>(shape.scale);
	if (shape.accumulate == 1u) {
		if (r0 < shape.rows) {
			if (c0 < shape.columns) { let dst = shape.destination + r0 * shape.columns + c0; outGrad[dst] = outGrad[dst] + factor * s00; }
			if (c1 < shape.columns) { let dst = shape.destination + r0 * shape.columns + c1; outGrad[dst] = outGrad[dst] + factor * s01; }
		}
		if (r1 < shape.rows) {
			if (c0 < shape.columns) { let dst = shape.destination + r1 * shape.columns + c0; outGrad[dst] = outGrad[dst] + factor * s10; }
			if (c1 < shape.columns) { let dst = shape.destination + r1 * shape.columns + c1; outGrad[dst] = outGrad[dst] + factor * s11; }
		}
	} else {
		if (r0 < shape.rows) {
			if (c0 < shape.columns) { outGrad[shape.destination + r0 * shape.columns + c0] = factor * s00; }
			if (c1 < shape.columns) { outGrad[shape.destination + r0 * shape.columns + c1] = factor * s01; }
		}
		if (r1 < shape.rows) {
			if (c0 < shape.columns) { outGrad[shape.destination + r1 * shape.columns + c0] = factor * s10; }
			if (c1 < shape.columns) { outGrad[shape.destination + r1 * shape.columns + c1] = factor * s11; }
		}
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				outGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.outer },
			uses: [FORWARD_FRAGMENTS.outerTiles],
		}),
		tile: createWGSLProgram({
			name: 'outer.tile',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let colBase = dispatch.workgroup_id.y * 64u;
	let splitK = max(1u, dispatch.num_workgroups.z);
	let z = dispatch.workgroup_id.z;
	let kLoad = local / 16u;
	let vIdx = local % 16u;
	let colGroup = local % 16u;
	let rowGroup = local / 16u;
	let totalChunks = (shape.count + 15u) / 16u;
	let chunksPerSplit = (totalChunks + splitK - 1u) / splitK;
	let chunkStart = z * chunksPerSplit;
	let chunkEnd = min(totalChunks, chunkStart + chunksPerSplit);
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	let rVec = rowBase + vIdx * 4u;
	let cVec = colBase + vIdx * 4u;
	for (var chunk = chunkStart; chunk < chunkEnd; chunk += 1u) {
		let tok = chunk * 16u + kLoad;
		let tokIn = tok < shape.count;
		var lv = vec4<f32>(0.0);
		var rv = vec4<f32>(0.0);
		if (tokIn) {
			let lb0 = shape.leftOffset + tok * shape.leftStride;
			if (rVec + 3u < shape.rows) {
				let b = lb0 + rVec;
				lv = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (rVec < shape.rows) { lv.x = state[lb0 + rVec]; }
				if (rVec + 1u < shape.rows) { lv.y = state[lb0 + rVec + 1u]; }
				if (rVec + 2u < shape.rows) { lv.z = state[lb0 + rVec + 2u]; }
			}
			let rb0 = shape.rightOffset + tok * shape.rightStride;
			if (cVec + 3u < shape.columns) {
				let b = rb0 + cVec;
				rv = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (cVec < shape.columns) { rv.x = state[rb0 + cVec]; }
				if (cVec + 1u < shape.columns) { rv.y = state[rb0 + cVec + 1u]; }
				if (cVec + 2u < shape.columns) { rv.z = state[rb0 + cVec + 2u]; }
			}
		}
		tileLeft64[kLoad * 17u + vIdx] = lv;
		tileRight64[kLoad * 17u + vIdx] = rv;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let r = tileRight64[lane * 17u + colGroup];
			let l = tileLeft64[lane * 17u + rowGroup];
			s0 = fma(vec4<f32>(l.x), r, s0);
			s1 = fma(vec4<f32>(l.y), r, s1);
			s2 = fma(vec4<f32>(l.z), r, s2);
			s3 = fma(vec4<f32>(l.w), r, s3);
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 4u;
	let c0 = colBase + colGroup * 4u;
	let c1 = c0 + 1u;
	let c2 = c0 + 2u;
	let c3 = c0 + 3u;
	if (splitK > 1u) {
		let splitBase = z * shape.rows * shape.columns;
		if (r0 < shape.rows) {
			let b = splitBase + r0 * shape.columns;
			if (c3 < shape.columns) {
				outGrad[b + c0] = s0.x; outGrad[b + c1] = s0.y; outGrad[b + c2] = s0.z; outGrad[b + c3] = s0.w;
			} else {
				if (c0 < shape.columns) { outGrad[b + c0] = s0.x; }
				if (c1 < shape.columns) { outGrad[b + c1] = s0.y; }
				if (c2 < shape.columns) { outGrad[b + c2] = s0.z; }
			}
		}
		if (r0 + 1u < shape.rows) {
			let b = splitBase + (r0 + 1u) * shape.columns;
			if (c3 < shape.columns) {
				outGrad[b + c0] = s1.x; outGrad[b + c1] = s1.y; outGrad[b + c2] = s1.z; outGrad[b + c3] = s1.w;
			} else {
				if (c0 < shape.columns) { outGrad[b + c0] = s1.x; }
				if (c1 < shape.columns) { outGrad[b + c1] = s1.y; }
				if (c2 < shape.columns) { outGrad[b + c2] = s1.z; }
			}
		}
		if (r0 + 2u < shape.rows) {
			let b = splitBase + (r0 + 2u) * shape.columns;
			if (c3 < shape.columns) {
				outGrad[b + c0] = s2.x; outGrad[b + c1] = s2.y; outGrad[b + c2] = s2.z; outGrad[b + c3] = s2.w;
			} else {
				if (c0 < shape.columns) { outGrad[b + c0] = s2.x; }
				if (c1 < shape.columns) { outGrad[b + c1] = s2.y; }
				if (c2 < shape.columns) { outGrad[b + c2] = s2.z; }
			}
		}
		if (r0 + 3u < shape.rows) {
			let b = splitBase + (r0 + 3u) * shape.columns;
			if (c3 < shape.columns) {
				outGrad[b + c0] = s3.x; outGrad[b + c1] = s3.y; outGrad[b + c2] = s3.z; outGrad[b + c3] = s3.w;
			} else {
				if (c0 < shape.columns) { outGrad[b + c0] = s3.x; }
				if (c1 < shape.columns) { outGrad[b + c1] = s3.y; }
				if (c2 < shape.columns) { outGrad[b + c2] = s3.z; }
			}
		}
		return;
	}
	let factor = bitcast<f32>(shape.scale);
	if (shape.accumulate == 1u) {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s0.x; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s0.y; }
			if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s0.z; }
			if (c3 < shape.columns) { let d = b + c3; outGrad[d] = outGrad[d] + factor * s0.w; }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s1.x; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s1.y; }
			if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s1.z; }
			if (c3 < shape.columns) { let d = b + c3; outGrad[d] = outGrad[d] + factor * s1.w; }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s2.x; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s2.y; }
			if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s2.z; }
			if (c3 < shape.columns) { let d = b + c3; outGrad[d] = outGrad[d] + factor * s2.w; }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s3.x; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s3.y; }
			if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s3.z; }
			if (c3 < shape.columns) { let d = b + c3; outGrad[d] = outGrad[d] + factor * s3.w; }
		}
	} else {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s0.x; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s0.y; }
			if (c2 < shape.columns) { outGrad[b + c2] = factor * s0.z; }
			if (c3 < shape.columns) { outGrad[b + c3] = factor * s0.w; }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s1.x; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s1.y; }
			if (c2 < shape.columns) { outGrad[b + c2] = factor * s1.z; }
			if (c3 < shape.columns) { outGrad[b + c3] = factor * s1.w; }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s2.x; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s2.y; }
			if (c2 < shape.columns) { outGrad[b + c2] = factor * s2.z; }
			if (c3 < shape.columns) { outGrad[b + c3] = factor * s2.w; }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s3.x; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s3.y; }
			if (c2 < shape.columns) { outGrad[b + c2] = factor * s3.z; }
			if (c3 < shape.columns) { outGrad[b + c3] = factor * s3.w; }
		}
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				outGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.outer },
			uses: [FORWARD_FRAGMENTS.outerTile64],
		}),
		tile128: createWGSLProgram({
			name: 'outer.tile128',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 128u;
	let colBase = dispatch.workgroup_id.y * 64u;
	let splitK = max(1u, dispatch.num_workgroups.z);
	let z = dispatch.workgroup_id.z;
	let kLoad = local / 16u;
	let vIdx = local % 16u;
	let colGroup = local % 16u;
	let rowGroup = local / 16u;
	let totalChunks = (shape.count + 15u) / 16u;
	let chunksPerSplit = (totalChunks + splitK - 1u) / splitK;
	let chunkStart = z * chunksPerSplit;
	let chunkEnd = min(totalChunks, chunkStart + chunksPerSplit);
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	var s4 = vec4<f32>(0.0);
	var s5 = vec4<f32>(0.0);
	var s6 = vec4<f32>(0.0);
	var s7 = vec4<f32>(0.0);
	let rVecA = rowBase + vIdx * 4u;
	let rVecB = rVecA + 64u;
	let cVec = colBase + vIdx * 4u;
	let rFullA = rVecA + 3u < shape.rows;
	let rFullB = rVecB + 3u < shape.rows;
	let cFull = cVec + 3u < shape.columns;
	for (var chunk = chunkStart; chunk < chunkEnd; chunk += 1u) {
		let tok = chunk * 16u + kLoad;
		var la = vec4<f32>(0.0);
		var lb = vec4<f32>(0.0);
		var rv = vec4<f32>(0.0);
		if (tok < shape.count) {
			let lbOff = shape.leftOffset + tok * shape.leftStride;
			if (rFullA) {
				let b = lbOff + rVecA;
				la = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (rVecA < shape.rows) { la.x = state[lbOff + rVecA]; }
				if (rVecA + 1u < shape.rows) { la.y = state[lbOff + rVecA + 1u]; }
				if (rVecA + 2u < shape.rows) { la.z = state[lbOff + rVecA + 2u]; }
			}
			if (rFullB) {
				let b = lbOff + rVecB;
				lb = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (rVecB < shape.rows) { lb.x = state[lbOff + rVecB]; }
				if (rVecB + 1u < shape.rows) { lb.y = state[lbOff + rVecB + 1u]; }
				if (rVecB + 2u < shape.rows) { lb.z = state[lbOff + rVecB + 2u]; }
			}
			let rbOff = shape.rightOffset + tok * shape.rightStride;
			if (cFull) {
				let b = rbOff + cVec;
				rv = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (cVec < shape.columns) { rv.x = state[rbOff + cVec]; }
				if (cVec + 1u < shape.columns) { rv.y = state[rbOff + cVec + 1u]; }
				if (cVec + 2u < shape.columns) { rv.z = state[rbOff + cVec + 2u]; }
			}
		}
		tileLeft128[kLoad * 33u + vIdx] = la;
		tileLeft128[kLoad * 33u + vIdx + 16u] = lb;
		tileRight128[kLoad * 17u + vIdx] = rv;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let r = tileRight128[lane * 17u + colGroup];
			let lOff = lane * 33u + rowGroup;
			let lA = tileLeft128[lOff];
			let lB = tileLeft128[lOff + 16u];
			s0 = fma(vec4<f32>(lA.x), r, s0);
			s1 = fma(vec4<f32>(lA.y), r, s1);
			s2 = fma(vec4<f32>(lA.z), r, s2);
			s3 = fma(vec4<f32>(lA.w), r, s3);
			s4 = fma(vec4<f32>(lB.x), r, s4);
			s5 = fma(vec4<f32>(lB.y), r, s5);
			s6 = fma(vec4<f32>(lB.z), r, s6);
			s7 = fma(vec4<f32>(lB.w), r, s7);
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 4u;
	let c0 = colBase + colGroup * 4u;
	let c1 = c0 + 1u;
	let c2 = c0 + 2u;
	let c3 = c0 + 3u;
	if (splitK > 1u) {
		let splitBase = z * shape.rows * shape.columns;
		if (r0 < shape.rows) {
			let b = splitBase + r0 * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s0.x; outGrad[b + c1] = s0.y; outGrad[b + c2] = s0.z; outGrad[b + c3] = s0.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s0.x; } if (c1 < shape.columns) { outGrad[b + c1] = s0.y; } if (c2 < shape.columns) { outGrad[b + c2] = s0.z; } }
		}
		if (r0 + 1u < shape.rows) {
			let b = splitBase + (r0 + 1u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s1.x; outGrad[b + c1] = s1.y; outGrad[b + c2] = s1.z; outGrad[b + c3] = s1.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s1.x; } if (c1 < shape.columns) { outGrad[b + c1] = s1.y; } if (c2 < shape.columns) { outGrad[b + c2] = s1.z; } }
		}
		if (r0 + 2u < shape.rows) {
			let b = splitBase + (r0 + 2u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s2.x; outGrad[b + c1] = s2.y; outGrad[b + c2] = s2.z; outGrad[b + c3] = s2.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s2.x; } if (c1 < shape.columns) { outGrad[b + c1] = s2.y; } if (c2 < shape.columns) { outGrad[b + c2] = s2.z; } }
		}
		if (r0 + 3u < shape.rows) {
			let b = splitBase + (r0 + 3u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s3.x; outGrad[b + c1] = s3.y; outGrad[b + c2] = s3.z; outGrad[b + c3] = s3.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s3.x; } if (c1 < shape.columns) { outGrad[b + c1] = s3.y; } if (c2 < shape.columns) { outGrad[b + c2] = s3.z; } }
		}
		if (r0 + 64u < shape.rows) {
			let b = splitBase + (r0 + 64u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s4.x; outGrad[b + c1] = s4.y; outGrad[b + c2] = s4.z; outGrad[b + c3] = s4.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s4.x; } if (c1 < shape.columns) { outGrad[b + c1] = s4.y; } if (c2 < shape.columns) { outGrad[b + c2] = s4.z; } }
		}
		if (r0 + 65u < shape.rows) {
			let b = splitBase + (r0 + 65u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s5.x; outGrad[b + c1] = s5.y; outGrad[b + c2] = s5.z; outGrad[b + c3] = s5.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s5.x; } if (c1 < shape.columns) { outGrad[b + c1] = s5.y; } if (c2 < shape.columns) { outGrad[b + c2] = s5.z; } }
		}
		if (r0 + 66u < shape.rows) {
			let b = splitBase + (r0 + 66u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s6.x; outGrad[b + c1] = s6.y; outGrad[b + c2] = s6.z; outGrad[b + c3] = s6.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s6.x; } if (c1 < shape.columns) { outGrad[b + c1] = s6.y; } if (c2 < shape.columns) { outGrad[b + c2] = s6.z; } }
		}
		if (r0 + 67u < shape.rows) {
			let b = splitBase + (r0 + 67u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = s7.x; outGrad[b + c1] = s7.y; outGrad[b + c2] = s7.z; outGrad[b + c3] = s7.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s7.x; } if (c1 < shape.columns) { outGrad[b + c1] = s7.y; } if (c2 < shape.columns) { outGrad[b + c2] = s7.z; } }
		}
		return;
	}
	let factor = bitcast<f32>(shape.scale);
	if (shape.accumulate == 1u) {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s0.x; outGrad[b + c1] = outGrad[b + c1] + factor * s0.y; outGrad[b + c2] = outGrad[b + c2] + factor * s0.z; outGrad[b + c3] = outGrad[b + c3] + factor * s0.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s0.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s0.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s0.z; } }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s1.x; outGrad[b + c1] = outGrad[b + c1] + factor * s1.y; outGrad[b + c2] = outGrad[b + c2] + factor * s1.z; outGrad[b + c3] = outGrad[b + c3] + factor * s1.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s1.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s1.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s1.z; } }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s2.x; outGrad[b + c1] = outGrad[b + c1] + factor * s2.y; outGrad[b + c2] = outGrad[b + c2] + factor * s2.z; outGrad[b + c3] = outGrad[b + c3] + factor * s2.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s2.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s2.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s2.z; } }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s3.x; outGrad[b + c1] = outGrad[b + c1] + factor * s3.y; outGrad[b + c2] = outGrad[b + c2] + factor * s3.z; outGrad[b + c3] = outGrad[b + c3] + factor * s3.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s3.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s3.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s3.z; } }
		}
		if (r0 + 64u < shape.rows) {
			let b = shape.destination + (r0 + 64u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s4.x; outGrad[b + c1] = outGrad[b + c1] + factor * s4.y; outGrad[b + c2] = outGrad[b + c2] + factor * s4.z; outGrad[b + c3] = outGrad[b + c3] + factor * s4.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s4.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s4.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s4.z; } }
		}
		if (r0 + 65u < shape.rows) {
			let b = shape.destination + (r0 + 65u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s5.x; outGrad[b + c1] = outGrad[b + c1] + factor * s5.y; outGrad[b + c2] = outGrad[b + c2] + factor * s5.z; outGrad[b + c3] = outGrad[b + c3] + factor * s5.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s5.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s5.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s5.z; } }
		}
		if (r0 + 66u < shape.rows) {
			let b = shape.destination + (r0 + 66u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s6.x; outGrad[b + c1] = outGrad[b + c1] + factor * s6.y; outGrad[b + c2] = outGrad[b + c2] + factor * s6.z; outGrad[b + c3] = outGrad[b + c3] + factor * s6.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s6.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s6.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s6.z; } }
		}
		if (r0 + 67u < shape.rows) {
			let b = shape.destination + (r0 + 67u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = outGrad[b + c0] + factor * s7.x; outGrad[b + c1] = outGrad[b + c1] + factor * s7.y; outGrad[b + c2] = outGrad[b + c2] + factor * s7.z; outGrad[b + c3] = outGrad[b + c3] + factor * s7.w; }
			else { if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s7.x; } if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s7.y; } if (c2 < shape.columns) { let d = b + c2; outGrad[d] = outGrad[d] + factor * s7.z; } }
		}
	} else {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s0.x; outGrad[b + c1] = factor * s0.y; outGrad[b + c2] = factor * s0.z; outGrad[b + c3] = factor * s0.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s0.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s0.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s0.z; } }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s1.x; outGrad[b + c1] = factor * s1.y; outGrad[b + c2] = factor * s1.z; outGrad[b + c3] = factor * s1.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s1.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s1.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s1.z; } }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s2.x; outGrad[b + c1] = factor * s2.y; outGrad[b + c2] = factor * s2.z; outGrad[b + c3] = factor * s2.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s2.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s2.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s2.z; } }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s3.x; outGrad[b + c1] = factor * s3.y; outGrad[b + c2] = factor * s3.z; outGrad[b + c3] = factor * s3.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s3.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s3.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s3.z; } }
		}
		if (r0 + 64u < shape.rows) {
			let b = shape.destination + (r0 + 64u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s4.x; outGrad[b + c1] = factor * s4.y; outGrad[b + c2] = factor * s4.z; outGrad[b + c3] = factor * s4.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s4.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s4.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s4.z; } }
		}
		if (r0 + 65u < shape.rows) {
			let b = shape.destination + (r0 + 65u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s5.x; outGrad[b + c1] = factor * s5.y; outGrad[b + c2] = factor * s5.z; outGrad[b + c3] = factor * s5.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s5.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s5.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s5.z; } }
		}
		if (r0 + 66u < shape.rows) {
			let b = shape.destination + (r0 + 66u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s6.x; outGrad[b + c1] = factor * s6.y; outGrad[b + c2] = factor * s6.z; outGrad[b + c3] = factor * s6.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s6.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s6.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s6.z; } }
		}
		if (r0 + 67u < shape.rows) {
			let b = shape.destination + (r0 + 67u) * shape.columns;
			if (c3 < shape.columns) { outGrad[b + c0] = factor * s7.x; outGrad[b + c1] = factor * s7.y; outGrad[b + c2] = factor * s7.z; outGrad[b + c3] = factor * s7.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = factor * s7.x; } if (c1 < shape.columns) { outGrad[b + c1] = factor * s7.y; } if (c2 < shape.columns) { outGrad[b + c2] = factor * s7.z; } }
		}
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				outGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.outer },
			uses: [FORWARD_FRAGMENTS.outerTile128],
		}),
		reduce: createWGSLProgram({
			name: 'outer.reduce',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 256u + invocation.local_invocation_index;
	let total = shape.rows * shape.columns;
	if (idx >= total) {
		return;
	}
	var sum = 0.0;
	for (var z = 0u; z < shape.count; z += 1u) {
		sum = sum + state[z * total + idx];
	}
	let dst = shape.destination + idx;
	let val = bitcast<f32>(shape.scale) * sum;
	if (shape.accumulate == 1u) {
		outGrad[dst] = outGrad[dst] + val;
	} else {
		outGrad[dst] = val;
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				outGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.outer },
			uses: [WGSL_PLACE],
		}),
	}),
	adamw: Object.freeze({
		norm: createWGSLProgram({
			name: 'adamw.norm',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let group = readPlace(dispatch);
	let stride = shape.blocks * 64u;
	let scale = bitcast<f32>(shape.gradScale);
	var acc = emptyCompensatedSum();
	for (var idx = group * 64u + local; idx < shape.length; idx += stride) {
		let val = grads[shape.offset + idx] * scale;
		acc = pushCompensatedSum(acc, val * val);
	}
	let total = sumPartials(invocation, acc.sum) + sumPartials(invocation, acc.error);
	if (local == 0u && group < shape.blocks) {
		scalars[4u + shape.partialOffset + group] = total;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + firsts[0] + seconds[0];
	}
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE, WGSL_SUM, WGSL_COMPENSATED],
		}),
		reduce: createWGSLProgram({
			name: 'adamw.reduce',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	var acc = emptyCompensatedSum();
	for (var idx = local; idx < shape.blocks; idx += 64u) {
		acc = pushCompensatedSum(acc, scalars[4u + idx]);
	}
	let normSq = sumPartials(invocation, acc.sum) + sumPartials(invocation, acc.error);
	if (local == 0u) {
		let clip = bitcast<f32>(shape.clip);
		let l2 = sqrt(normSq);
		var clipScale = 1.0;
		if (clip > 0.0 && l2 > clip) {
			clipScale = clip / (l2 + 1e-12);
		}
		scalars[2u] = normSq;
		scalars[3u] = clipScale;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + grads[0] + firsts[0] + seconds[0];
	}
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_SUM, WGSL_COMPENSATED],
		}),
		update: createWGSLProgram({
			name: 'adamw.update',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (idx >= shape.length) {
		return;
	}
	let at = shape.offset + idx;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let g = grads[at] * scale;
	let beta1 = bitcast<f32>(shape.beta1);
	let beta2 = bitcast<f32>(shape.beta2);
	let m = beta1 * firsts[at] + (1.0 - beta1) * g;
	let v = beta2 * seconds[at] + (1.0 - beta2) * g * g;
	firsts[at] = m;
	seconds[at] = v;
	let mHat = m / bitcast<f32>(shape.corr1);
	let vHat = v / bitcast<f32>(shape.corr2);
	let rate = bitcast<f32>(shape.rate);
	let decayRate = rate * bitcast<f32>(shape.decay);
	let w = params[at];
	params[at] = w - (w * decayRate + (rate * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon)));
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE],
		}),
		count: createWGSLProgram({
			name: 'adamw.count',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let group = readPlace(dispatch);
	let stride = shape.blocks * 64u;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let beta1 = bitcast<f32>(shape.beta1);
	var acc = emptyCompensatedSum();
	for (var idx = group * 64u + local; idx < shape.length; idx += stride) {
		let at = shape.offset + idx;
		let g = grads[at] * scale;
		let m = beta1 * firsts[at] + (1.0 - beta1) * g;
		if ((m > 0.0 && g > 0.0) || (m < 0.0 && g < 0.0)) {
			acc = pushCompensatedSum(acc, 1.0);
		}
	}
	let total = sumPartials(invocation, acc.sum) + sumPartials(invocation, acc.error);
	if (local == 0u && group < shape.blocks) {
		scalars[4u + shape.partialOffset + group] = total;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + seconds[0];
	}
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE, WGSL_SUM, WGSL_COMPENSATED],
		}),
		tally: createWGSLProgram({
			name: 'adamw.tally',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	var acc = emptyCompensatedSum();
	for (var idx = local; idx < shape.blocks; idx += 64u) {
		acc = pushCompensatedSum(acc, scalars[4u + idx]);
	}
	let total = sumPartials(invocation, acc.sum) + sumPartials(invocation, acc.error);
	if (local == 0u) {
		var invShare = 0.0;
		if (total > 0.0 && shape.length > 0u) {
			let share = max(total / f32(shape.length), 0.25);
			invShare = 1.0 / share;
		}
		scalars[4u] = invShare;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + grads[0] + firsts[0] + seconds[0];
	}
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_SUM, WGSL_COMPENSATED],
		}),
		cautious: createWGSLProgram({
			name: 'adamw.cautious',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (idx >= shape.length) {
		return;
	}
	let at = shape.offset + idx;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let g = grads[at] * scale;
	let beta1 = bitcast<f32>(shape.beta1);
	let beta2 = bitcast<f32>(shape.beta2);
	let m = beta1 * firsts[at] + (1.0 - beta1) * g;
	let v = beta2 * seconds[at] + (1.0 - beta2) * g * g;
	firsts[at] = m;
	seconds[at] = v;
	let rate = bitcast<f32>(shape.rate);
	let decayRate = rate * bitcast<f32>(shape.decay);
	var step = 0.0;
	if ((m > 0.0 && g > 0.0) || (m < 0.0 && g < 0.0)) {
		let mHat = m / bitcast<f32>(shape.corr1);
		let vHat = v / bitcast<f32>(shape.corr2);
		step = (rate * scalars[4u] * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon));
	}
	let w = params[at];
	params[at] = w - (w * decayRate + step);
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE],
		}),
		updateCompensated: createWGSLProgram({
			name: 'adamw.updateCompensated',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (idx >= shape.length) {
		return;
	}
	let at = shape.offset + idx;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let g = grads[at] * scale;
	let beta1 = bitcast<f32>(shape.beta1);
	let beta2 = bitcast<f32>(shape.beta2);
	let m = beta1 * firsts[at] + (1.0 - beta1) * g;
	let v = beta2 * seconds[at] + (1.0 - beta2) * g * g;
	firsts[at] = m;
	seconds[at] = v;
	let mHat = m / bitcast<f32>(shape.corr1);
	let vHat = v / bitcast<f32>(shape.corr2);
	let rate = bitcast<f32>(shape.rate);
	let decayRate = rate * bitcast<f32>(shape.decay);
	let w = params[at];
	let step = (rate * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon));
	let deltaSum = computeExactSum(-step, -(w * decayRate));
	let acc = computeExactSum(compensations[at], deltaSum.head);
	let updated = computeExactSum(w, acc.head);
	params[at] = updated.head;
	compensations[at] = updated.tail + (acc.tail + deltaSum.tail);
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
				compensations: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE, WGSL_EFT],
		}),
		cautiousCompensated: createWGSLProgram({
			name: 'adamw.cautiousCompensated',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (idx >= shape.length) {
		return;
	}
	let at = shape.offset + idx;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let g = grads[at] * scale;
	let beta1 = bitcast<f32>(shape.beta1);
	let beta2 = bitcast<f32>(shape.beta2);
	let m = beta1 * firsts[at] + (1.0 - beta1) * g;
	let v = beta2 * seconds[at] + (1.0 - beta2) * g * g;
	firsts[at] = m;
	seconds[at] = v;
	let rate = bitcast<f32>(shape.rate);
	let decayRate = rate * bitcast<f32>(shape.decay);
	var step = 0.0;
	if ((m > 0.0 && g > 0.0) || (m < 0.0 && g < 0.0)) {
		let mHat = m / bitcast<f32>(shape.corr1);
		let vHat = v / bitcast<f32>(shape.corr2);
		step = (rate * scalars[4u] * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon));
	}
	let w = params[at];
	let deltaSum = computeExactSum(-step, -(w * decayRate));
	let acc = computeExactSum(compensations[at], deltaSum.head);
	let updated = computeExactSum(w, acc.head);
	params[at] = updated.head;
	compensations[at] = updated.tail + (acc.tail + deltaSum.tail);
`,
			},
			slots: {
				params: { access: 'read_write', element: 'f32' },
				grads: { access: 'read_write', element: 'f32' },
				firsts: { access: 'read_write', element: 'f32' },
				seconds: { access: 'read_write', element: 'f32' },
				scalars: { access: 'read_write', element: 'f32' },
				compensations: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.adamw },
			uses: [WGSL_PLACE, WGSL_EFT],
		}),
	}),
	route: Object.freeze({
		main: createWGSLProgram({
			name: 'route.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let token = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (token >= shape.count) {
		return;
	}
	let row = shape.logits + token * shape.stride;
	var peak = -3.4028234663852886e38;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		peak = max(peak, readLogit(row, expert));
	}
	var mass = 0.0;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		mass = mass + exp(readLogit(row, expert) - peak);
	}
	let base = token * shape.used;
	var probs: array<f32, 64>;
	if (shape.experts <= 64u) {
		for (var expert = 0u; expert < shape.experts; expert += 1u) {
			probs[expert] = exp(readLogit(row, expert) - peak) / mass;
		}
	}
	var bound = 3.4028234663852886e38;
	var last = 0u;
	var selected = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		var best = shape.experts;
		var top = 0.0;
		for (var expert = 0u; expert < shape.experts; expert += 1u) {
			var probability: f32;
			if (shape.experts <= 64u) {
				probability = probs[expert];
			} else {
				probability = exp(readLogit(row, expert) - peak) / mass;
			}
			if (follows(probability, expert, bound, last) && (best == shape.experts || probability > top)) {
				best = expert;
				top = probability;
			}
		}
		if (best == shape.experts) {
			best = slot;
			top = 0.0;
		}
		state[shape.routes + base + slot] = best;
		state[shape.weights + base + slot] = bitcast<u32>(top);
		selected = selected + top;
		bound = top;
		last = best;
	}
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let at = shape.weights + base + slot;
		let weight = select(1.0 / f32(shape.used), bitcast<f32>(state[at]) / selected, selected > 0.0);
		state[at] = bitcast<u32>(weight);
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.route },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.routing],
		}),
		tally: createWGSLProgram({
			name: 'route.tally',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let items = shape.count * shape.used;
	var fault = 0u;
	for (var at = local; at < shape.count * shape.experts; at += 64u) {
		let value = bitcast<f32>(state[shape.logits + (at / shape.experts) * shape.stride + at % shape.experts]);
		fault = fault | select(0u, 1u, !isFiniteFloat(value));
	}
	for (var item = local; item < items; item += 64u) {
		fault = fault | select(0u, 1u, state[shape.routes + item] >= shape.experts);
	}
	let faults = select(0u, 1u, joinAny(invocation, fault != 0u));
	if (local == 0u) {
		state[shape.fault] = state[shape.fault] | faults;
	}
	let words = (shape.experts + 31u) / 32u;
	for (var word = local; word < words; word += 64u) {
		var bits = 0u;
		for (var item = 0u; item < items; item += 1u) {
			let expert = state[shape.routes + item];
			if (expert < shape.experts && expert / 32u == word) {
				bits = bits | (1u << (expert % 32u));
			}
		}
		state[shape.mask + word] = bits;
	}
	if (shape.listed == 1u) {
		if (local == 0u) {
			state[shape.counts] = 0u;
		}
		var baseCount = 0u;
		for (var block = 0u; block < shape.experts; block += 64u) {
			let expert = block + local;
			var size = 0u;
			if (expert < shape.experts) {
				for (var item = 0u; item < items; item += 1u) {
					size = size + select(0u, 1u, state[shape.routes + item] == expert);
				}
			}
			let prefix = scanCounts(invocation, dispatch, size);
			if (expert < shape.experts) {
				state[shape.counts + expert + 1u] = baseCount + prefix;
			}
			storageBarrier();
			baseCount = state[shape.counts + min(block + 64u, shape.experts)];
		}
		storageBarrier();
		for (var expert = local; expert < shape.experts; expert += 64u) {
			var at = state[shape.counts + expert];
			for (var item = 0u; item < items; item += 1u) {
				if (state[shape.routes + item] == expert) {
					state[shape.lists + at] = item;
					at = at + 1u;
				}
			}
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.route },
			uses: [WGSL_PLACE, WGSL_JOIN, FORWARD_FRAGMENTS.routing, FORWARD_FRAGMENTS.scanCounts],
		}),
		combined: createWGSLProgram({
			name: 'route.combined',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	if (shape.count == 1u && shape.experts <= 64u && shape.used <= 64u) {
		let isExpert = local < shape.experts;
		let logit = select(-3.4028234663852886e38, readLogit(shape.logits, select(0u, local, isExpert)), isExpert);
		let peak = peakRow(invocation, dispatch, logit);
		let ex = select(0.0, exp(logit - peak), isExpert);
		routeScratch[local] = ex;
		workgroupBarrier();
		if (local == 0u) {
			var total = 0.0;
			for (var expert = 0u; expert < shape.experts; expert += 1u) {
				total = total + routeScratch[expert];
			}
			routeScalar = total;
		}
		workgroupBarrier();
		let mass = routeScalar;
		let prob = select(bitcast<f32>(0x7fc00000u | (local & 0u)), ex / mass, isExpert);
		let sorted = sortRoute64(invocation, dispatch, prob, select(0xffffffffu, local, isExpert));
		let isSelected = local < shape.used;
		let validTop = isSelected && sorted.index < shape.experts && isFiniteFloat(sorted.value);
		let chosenExpert = select(local, sorted.index, validTop);
		let chosenProb = select(0.0, sorted.value, validTop);
		routeScratch[local] = select(0.0, chosenProb, isSelected);
		workgroupBarrier();
		if (local == 0u) {
			var total = 0.0;
			for (var slot = 0u; slot < shape.used; slot += 1u) {
				total = total + routeScratch[slot];
			}
			routeScalar = total;
		}
		workgroupBarrier();
		let selected = routeScalar;
		if (isSelected) {
			state[shape.routes + local] = chosenExpert;
			let weight = select(1.0 / f32(shape.used), chosenProb / selected, selected > 0.0);
			state[shape.weights + local] = bitcast<u32>(weight);
		}
	} else {
		let token = local;
		if (token < shape.count) {
			let row = shape.logits + token * shape.stride;
			var peak = -3.4028234663852886e38;
			for (var expert = 0u; expert < shape.experts; expert += 1u) {
				peak = max(peak, readLogit(row, expert));
			}
			var mass = 0.0;
			for (var expert = 0u; expert < shape.experts; expert += 1u) {
				mass = mass + exp(readLogit(row, expert) - peak);
			}
			let base = token * shape.used;
			var probs: array<f32, 64>;
			if (shape.experts <= 64u) {
				for (var expert = 0u; expert < shape.experts; expert += 1u) {
					probs[expert] = exp(readLogit(row, expert) - peak) / mass;
				}
			}
			var bound = 3.4028234663852886e38;
			var last = 0u;
			var selected = 0.0;
			for (var slot = 0u; slot < shape.used; slot += 1u) {
				var best = shape.experts;
				var top = 0.0;
				for (var expert = 0u; expert < shape.experts; expert += 1u) {
					var probability: f32;
					if (shape.experts <= 64u) {
						probability = probs[expert];
					} else {
						probability = exp(readLogit(row, expert) - peak) / mass;
					}
					if (follows(probability, expert, bound, last) && (best == shape.experts || probability > top)) {
						best = expert;
						top = probability;
					}
				}
				if (best == shape.experts) {
					best = slot;
					top = 0.0;
				}
				state[shape.routes + base + slot] = best;
				state[shape.weights + base + slot] = bitcast<u32>(top);
				selected = selected + top;
				bound = top;
				last = best;
			}
			for (var slot = 0u; slot < shape.used; slot += 1u) {
				let at = shape.weights + base + slot;
				let weight = select(1.0 / f32(shape.used), bitcast<f32>(state[at]) / selected, selected > 0.0);
				state[at] = bitcast<u32>(weight);
			}
		}
	}
	storageBarrier();
	let items = shape.count * shape.used;
	var fault = 0u;
	for (var at = local; at < shape.count * shape.experts; at += 64u) {
		let value = bitcast<f32>(state[shape.logits + (at / shape.experts) * shape.stride + at % shape.experts]);
		fault = fault | select(0u, 1u, !isFiniteFloat(value));
	}
	for (var item = local; item < items; item += 64u) {
		fault = fault | select(0u, 1u, state[shape.routes + item] >= shape.experts);
	}
	let faults = select(0u, 1u, joinAny(invocation, fault != 0u));
	if (local == 0u) {
		state[shape.fault] = state[shape.fault] | faults;
	}
	let words = (shape.experts + 31u) / 32u;
	for (var word = local; word < words; word += 64u) {
		var bits = 0u;
		for (var item = 0u; item < items; item += 1u) {
			let expert = state[shape.routes + item];
			if (expert < shape.experts && expert / 32u == word) {
				bits = bits | (1u << (expert % 32u));
			}
		}
		state[shape.mask + word] = bits;
	}
	if (shape.listed == 1u) {
		if (local == 0u) {
			state[shape.counts] = 0u;
		}
		var baseCount = 0u;
		for (var block = 0u; block < shape.experts; block += 64u) {
			let expert = block + local;
			var size = 0u;
			if (expert < shape.experts) {
				for (var item = 0u; item < items; item += 1u) {
					size = size + select(0u, 1u, state[shape.routes + item] == expert);
				}
			}
			let prefix = scanCounts(invocation, dispatch, size);
			if (expert < shape.experts) {
				state[shape.counts + expert + 1u] = baseCount + prefix;
			}
			storageBarrier();
			baseCount = state[shape.counts + min(block + 64u, shape.experts)];
		}
		storageBarrier();
		for (var expert = local; expert < shape.experts; expert += 64u) {
			var at = state[shape.counts + expert];
			for (var item = 0u; item < items; item += 1u) {
				if (state[shape.routes + item] == expert) {
					state[shape.lists + at] = item;
					at = at + 1u;
				}
			}
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.route },
			uses: [
				WGSL_PLACE,
				WGSL_JOIN,
				FORWARD_FRAGMENTS.routing,
				FORWARD_FRAGMENTS.scanCounts,
				FORWARD_FRAGMENTS.peakRow,
				createWGSLFragment({
					name: 'routeCombinedScratch',
					source: /* wgsl */ `
var<workgroup> routeScratch: array<f32, 64>;
var<workgroup> routeScalar: f32;
`,
				}),
				createWGSLPairSort({
					name: 'sortRoute64',
					workgroup: 64,
					order: 'descending',
					element: 'f32',
				}),
			],
		}),
	}),
	mixture: Object.freeze({
		main: createWGSLProgram({
			name: 'mixture.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	var total = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let item = token * shape.used + slot;
		total = total + state[shape.weights + item] * state[shape.output + item * shape.outputStride + lane];
	}
	let address = shape.destination + token * shape.destinationStride + lane;
	state[address] = select(total, state[address] + total, shape.accumulate == 1u);
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.mixture },
			uses: [WGSL_PLACE],
		}),
	}),
	factor: Object.freeze({
		main: createWGSLProgram({
			name: 'factor.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	let value = state[shape.source + token * shape.sourceStride + lane];
	state[shape.destination + token * shape.destinationStride + lane] = value * bitcast<f32>(shape.scale);
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: PASS_SHAPES.factor },
			uses: [WGSL_PLACE],
		}),
	}),
	addNorm: Object.freeze({
		main: createWGSLProgram({
			name: 'addNorm.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let token = readPlace(dispatch);
	let live = token < shape.count;
	let res = shape.residual + token * shape.width;
	let branch = shape.branch + token * shape.width;
	let dst = shape.destination + token * shape.width;
	let factor = bitcast<f32>(shape.scale);
	let doScale = shape.scaled == 1u;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			var delta = state[branch + lane];
			if (doScale) {
				delta = delta * factor;
			}
			let updated = state[res + lane] + delta;
			state[res + lane] = updated;
			squares = squares + updated * updated;
		}
	}
	let scale = computeNormalizationScale(sumRow(invocation, dispatch, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[dst + lane] = bitcast<f32>(weights[shape.gain + lane]) * state[res + lane] * scale;
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.addNorm },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRow, WGSL_NORMALIZATION],
		}),
		fast: createWGSLProgram({
			name: 'addNorm.fast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let token = readPlace(dispatch);
	let live = token < shape.count;
	let res = shape.residual + token * shape.width;
	let branch = shape.branch + token * shape.width;
	let dst = shape.destination + token * shape.width;
	let factor = bitcast<f32>(shape.scale);
	let doScale = shape.scaled == 1u;
	let quads = shape.width >> 2u;
	var cached = array<vec4<f32>, 8>(
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
		vec4<f32>(0.0),
	);
	var squares = 0.0;
	if (live) {
		for (var quad = local; quad < quads; quad += 64u) {
			let off = quad * 4u;
			var delta = vec4<f32>(
				state[branch + off],
				state[branch + off + 1u],
				state[branch + off + 2u],
				state[branch + off + 3u],
			);
			if (doScale) {
				delta = delta * factor;
			}
			let rVal = vec4<f32>(
				state[res + off],
				state[res + off + 1u],
				state[res + off + 2u],
				state[res + off + 3u],
			);
			let updated = rVal + delta;
			state[res + off] = updated.x;
			state[res + off + 1u] = updated.y;
			state[res + off + 2u] = updated.z;
			state[res + off + 3u] = updated.w;
			let slot = quad >> 6u;
			if (slot < 8u) {
				cached[slot] = updated;
			}
			squares = squares + dot(updated, updated);
		}
	}
	let scale = computeNormalizationScale(sumRowFast(invocation, dispatch, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
	if (live) {
		for (var quad = local; quad < quads; quad += 64u) {
			let off = quad * 4u;
			let slot = quad >> 6u;
			var val: vec4<f32>;
			if (slot < 8u) {
				val = cached[slot];
			} else {
				val = vec4<f32>(
					state[res + off],
					state[res + off + 1u],
					state[res + off + 2u],
					state[res + off + 3u],
				);
			}
			let g = vec4<f32>(
				bitcast<f32>(weights[shape.gain + off]),
				bitcast<f32>(weights[shape.gain + off + 1u]),
				bitcast<f32>(weights[shape.gain + off + 2u]),
				bitcast<f32>(weights[shape.gain + off + 3u]),
			);
			let out = g * val * scale;
			state[dst + off] = out.x;
			state[dst + off + 1u] = out.y;
			state[dst + off + 2u] = out.z;
			state[dst + off + 3u] = out.w;
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.addNorm },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRowFast, WGSL_NORMALIZATION],
		}),
	}),
	ropeCache: Object.freeze({
		main: createWGSLProgram({
			name: 'ropeCache.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let qItems = shape.qHeads * shape.pairs;
	let kRem = shape.head - shape.pairs;
	let kItems = shape.kvHeads * kRem;
	let vItems = shape.kvHeads * shape.head;
	let each = qItems + kItems + vItems;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rel = index % each;
	let interleaved = shape.interleaved == 1u;
	if (rel < qItems) {
		let headIdx = rel / shape.pairs;
		let pair = rel % shape.pairs;
		let start = shape.qBase + token * shape.stride + headIdx * shape.qPitch + select(pair, 2u * pair, interleaved);
		let partner = select(start + shape.pairs, start + 1u, interleaved);
		let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
		let cosine = table[at];
		let sine = table[at + 1u];
		let first = state[start];
		let second = state[partner];
		state[start] = first * cosine - second * sine;
		state[partner] = second * cosine + first * sine;
		return;
	}
	let kvSpan = shape.kvHeads * shape.head;
	if (rel < qItems + kItems) {
		let kRel = rel - qItems;
		let headIdx = kRel / kRem;
		let elem = kRel % kRem;
		let kSrc = shape.kBase + token * shape.stride + headIdx * shape.head;
		let kDst = shape.keyCache + token * kvSpan + headIdx * shape.head;
		if (elem < shape.pairs) {
			let off0 = select(elem, 2u * elem, interleaved);
			let off1 = select(elem + shape.pairs, 2u * elem + 1u, interleaved);
			let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + elem);
			let cosine = table[at];
			let sine = table[at + 1u];
			let first = state[kSrc + off0];
			let second = state[kSrc + off1];
			state[kDst + off0] = first * cosine - second * sine;
			state[kDst + off1] = second * cosine + first * sine;
		} else {
			let tail = elem + shape.pairs;
			state[kDst + tail] = state[kSrc + tail];
		}
		return;
	}
	let vRel = rel - qItems - kItems;
	state[shape.valCache + token * kvSpan + vRel] = state[shape.vBase + token * shape.stride + vRel];
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.ropeCache },
			uses: [WGSL_PLACE],
		}),
		slot: createWGSLProgram({
			name: 'ropeCache.slot',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let qItems = shape.qHeads * shape.pairs;
	let kRem = shape.head - shape.pairs;
	let kItems = shape.kvHeads * kRem;
	let vItems = shape.kvHeads * shape.head;
	let each = qItems + kItems + vItems;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rel = index % each;
	let interleaved = shape.interleaved == 1u;
	if (rel < qItems) {
		let headIdx = rel / shape.pairs;
		let pair = rel % shape.pairs;
		let start = shape.qBase + token * shape.stride + headIdx * shape.qPitch + select(pair, 2u * pair, interleaved);
		let partner = select(start + shape.pairs, start + 1u, interleaved);
		let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
		let cosine = table[at];
		let sine = table[at + 1u];
		let first = state[start];
		let second = state[partner];
		state[start] = first * cosine - second * sine;
		state[partner] = second * cosine + first * sine;
		return;
	}
	let kvSpan = shape.kvHeads * shape.head;
	if (rel < qItems + kItems) {
		let kRel = rel - qItems;
		let headIdx = kRel / kRem;
		let elem = kRel % kRem;
		let kSrc = shape.kBase + token * shape.stride + headIdx * shape.head;
		let kDst = shape.keyCache + token * kvSpan + headIdx * shape.head;
		if (elem < shape.pairs) {
			let off0 = select(elem, 2u * elem, interleaved);
			let off1 = select(elem + shape.pairs, 2u * elem + 1u, interleaved);
			let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + elem);
			let cosine = table[at];
			let sine = table[at + 1u];
			let first = state[kSrc + off0];
			let second = state[kSrc + off1];
			cache[kDst + off0] = first * cosine - second * sine;
			cache[kDst + off1] = second * cosine + first * sine;
		} else {
			let tail = elem + shape.pairs;
			cache[kDst + tail] = state[kSrc + tail];
		}
		return;
	}
	let vRel = rel - qItems - kItems;
	cache[shape.valCache + token * kvSpan + vRel] = state[shape.vBase + token * shape.stride + vRel];
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
				cache: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.ropeCache },
			uses: [WGSL_PLACE],
		}),
	}),
	deltaPrep: Object.freeze({
		main: createWGSLProgram({
			name: 'deltaPrep.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let group = shape.rows + 1u;
	let token = wg / group;
	let sub = wg % group;
	let activeToken = token < shape.count;
	let unitGroup = sub < shape.rows;
	let start = shape.base + token * shape.stride + sub * shape.width;
	var squares = 0.0;
	if (activeToken && unitGroup) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[start + lane];
			squares = squares + value * value;
		}
	}
	let scale = inverseSqrt(sumRow(invocation, dispatch, squares) + bitcast<f32>(shape.epsilon));
	if (!activeToken) {
		return;
	}
	if (unitGroup) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[start + lane] = state[start + lane] * scale;
		}
		return;
	}
	for (var head = local; head < shape.values; head += 64u) {
		let betaAt = shape.betas + token * shape.stride + head;
		state[betaAt] = 1.0 / (1.0 + exp(-state[betaAt]));
		let decayAt = betaAt + shape.values;
		let raised = state[decayAt] + bitcast<f32>(biases[shape.bias + head]);
		let softplus = computeSoftplus(raised);
		state[decayAt] = exp(softplus * bitcast<f32>(factors[shape.factor + head]));
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				biases: { access: 'read', element: 'u32' },
				factors: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.deltaPrep },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRow, WGSL_MATH],
		}),
	}),
	deltaGateNorm: Object.freeze({
		main: createWGSLProgram({
			name: 'deltaGateNorm.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count * shape.heads;
	let token = row / shape.heads;
	let head = row % shape.heads;
	let src = shape.source + token * shape.sourceStride + head * shape.sourcePitch;
	let gateSrc = shape.gate + token * shape.gateStride + head * shape.width;
	let dst = shape.destination + token * shape.destinationStride + head * shape.width;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[src + lane];
			squares = squares + value * value;
		}
	}
	let scale = computeNormalizationScale(sumRow(invocation, dispatch, squares), f32(shape.width), bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let g = state[gateSrc + lane];
			let normed = bitcast<f32>(weights[shape.gain + lane]) * state[src + lane] * scale;
			state[dst + lane] = computeSwiglu(g, normed);
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.deltaGateNorm },
			uses: [WGSL_PLACE, FORWARD_FRAGMENTS.sumRow, WGSL_NORMALIZATION, WGSL_ACTIVATION],
		}),
	}),
	routeFused: Object.freeze({
		main: createWGSLProgram({
			name: 'routeFused.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trouteFused(invocation, dispatch);',
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.routeFused },
			uses: [FORWARD_FRAGMENTS.routeFusedBody],
		}),
	}),
	expertBucket: Object.freeze({
		main: createWGSLProgram({
			name: 'expertBucket.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\tbucketExperts(invocation, dispatch);',
			},
			slots: {
				state: { access: 'read', element: 'u32' },
				buckets: { access: 'read_write', element: 'u32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.expertBucket },
			uses: [FORWARD_FRAGMENTS.expertBuckets],
		}),
	}),
	multiplyLora: Object.freeze({
		fast1: createWGSLProgram({
			name: 'multiplyLora.fast1',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	var sum = 0.0;
	if (live) {
		sum = addLoraSingle(row, lane, dotRow(row, lane, shape.source));
	}
	writeRow(invocation, dispatch, live, sum, shape.destination + row);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.dotQ8_0Fast,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.loraSingle,
				WGSL_PLACE,
			],
		}),
		fast: createWGSLProgram({
			name: 'multiplyLora.fast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let blocks = shape.columns / 32u;
	let codes = (shape.weights >> 2u) + row * (shape.columns >> 2u);
	let rowBlocks = row * blocks;
	let blockOff = lane >> 3u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var bBase = 0u; bBase < blocks; bBase += 4u) {
			loadActTile(local, srcBase, batch, bBase);
			workgroupBarrier();
			if (live) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let word = weights[codes + bBase * 8u + lane];
					let scAddr = shape.scales + 2u * (rowBlocks + b);
					let scPair = unpack2x16float(scales[scAddr >> 2u]);
					let sc = select(scPair.x, scPair.y, (scAddr & 2u) != 0u);
					let wv = vec4<f32>(unpackSignedBytes(word)) * sc;
					s0 = s0 + dot(wv, readActTileVec4(0u, lane));
					s1 = s1 + dot(wv, readActTileVec4(1u, lane));
					s2 = s2 + dot(wv, readActTileVec4(2u, lane));
					s3 = s3 + dot(wv, readActTileVec4(3u, lane));
					s4 = s4 + dot(wv, readActTileVec4(4u, lane));
					s5 = s5 + dot(wv, readActTileVec4(5u, lane));
					s6 = s6 + dot(wv, readActTileVec4(6u, lane));
					s7 = s7 + dot(wv, readActTileVec4(7u, lane));
				}
			}
			workgroupBarrier();
		}
		var acc = array<f32, 8>(s0, s1, s2, s3, s4, s5, s6, s7);
		if (live) {
			acc = addLoraBatch(row, lane, actBase, batch, acc);
		}
		writeLoraBatch(invocation, dispatch, live, row, actBase, batch, acc);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.q80BatchTile,
				FORWARD_FRAGMENTS.loraBatch,
				WGSL_PLACE,
			],
		}),
		gateFast1: createWGSLProgram({
			name: 'multiplyLora.gateFast1',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let blocks = shape.columns / 32u;
	let rowWords = shape.columns >> 2u;
	let gCodes = (shape.weights >> 2u) + row * rowWords;
	let uCodes = (shape.weights >> 2u) + (row + shape.rows) * rowWords;
	let gBlocks = row * blocks;
	let uBlocks = (row + shape.rows) * blocks;
	let blockOff = lane >> 3u;
	let colOff = (lane & 7u) * 4u;
	var sumGate = 0.0;
	var sumUp = 0.0;
	if (live) {
		for (var bBase = 0u; bBase < blocks; bBase += 4u) {
			let b = bBase + blockOff;
			if (b < blocks) {
				let wIdx = bBase * 8u + lane;
				let xv = readStateVec4(shape.source + b * 32u + colOff);
				let ga = shape.scales + 2u * (gBlocks + b);
				let ua = shape.scales + 2u * (uBlocks + b);
				let gp = unpack2x16float(scales[ga >> 2u]);
				let up = unpack2x16float(scales[ua >> 2u]);
				let gs = select(gp.x, gp.y, (ga & 2u) != 0u);
				let us = select(up.x, up.y, (ua & 2u) != 0u);
				sumGate = sumGate + dot(vec4<f32>(unpackSignedBytes(weights[gCodes + wIdx])), xv) * gs;
				sumUp = sumUp + dot(vec4<f32>(unpackSignedBytes(weights[uCodes + wIdx])), xv) * us;
			}
		}
		let totals = addLoraGateSingle(row, lane, vec2<f32>(sumGate, sumUp));
		sumGate = totals.x;
		sumUp = totals.y;
	}
	let g = reduceRow(invocation, dispatch, sumGate);
	let u = reduceRow(invocation, dispatch, sumUp);
	if (live && lane == 0u) {
		state[shape.destination + row] = computeSwiglu(g, u);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.loraSingle,
				WGSL_ACTIVATION,
				WGSL_PLACE,
			],
		}),
		gateFast: createWGSLProgram({
			name: 'multiplyLora.gateFast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let blocks = shape.columns / 32u;
	let rowWords = shape.columns >> 2u;
	let gCodes = (shape.weights >> 2u) + row * rowWords;
	let uCodes = (shape.weights >> 2u) + (row + shape.rows) * rowWords;
	let gBlocks = row * blocks;
	let uBlocks = (row + shape.rows) * blocks;
	let blockOff = lane >> 3u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var bBase = 0u; bBase < blocks; bBase += 4u) {
			loadActTile(local, srcBase, batch, bBase);
			workgroupBarrier();
			if (live) {
				let b = bBase + blockOff;
				if (b < blocks) {
					let wIdx = bBase * 8u + lane;
					let ga = shape.scales + 2u * (gBlocks + b);
					let ua = shape.scales + 2u * (uBlocks + b);
					let gp = unpack2x16float(scales[ga >> 2u]);
					let up = unpack2x16float(scales[ua >> 2u]);
					let gs = select(gp.x, gp.y, (ga & 2u) != 0u);
					let us = select(up.x, up.y, (ua & 2u) != 0u);
					let wvG = vec4<f32>(unpackSignedBytes(weights[gCodes + wIdx])) * gs;
					let wvU = vec4<f32>(unpackSignedBytes(weights[uCodes + wIdx])) * us;
					let x0 = readActTileVec4(0u, lane);
					g0 = g0 + dot(wvG, x0);
					u0 = u0 + dot(wvU, x0);
					let x1 = readActTileVec4(1u, lane);
					g1 = g1 + dot(wvG, x1);
					u1 = u1 + dot(wvU, x1);
					let x2 = readActTileVec4(2u, lane);
					g2 = g2 + dot(wvG, x2);
					u2 = u2 + dot(wvU, x2);
					let x3 = readActTileVec4(3u, lane);
					g3 = g3 + dot(wvG, x3);
					u3 = u3 + dot(wvU, x3);
					let x4 = readActTileVec4(4u, lane);
					g4 = g4 + dot(wvG, x4);
					u4 = u4 + dot(wvU, x4);
					let x5 = readActTileVec4(5u, lane);
					g5 = g5 + dot(wvG, x5);
					u5 = u5 + dot(wvU, x5);
					let x6 = readActTileVec4(6u, lane);
					g6 = g6 + dot(wvG, x6);
					u6 = u6 + dot(wvU, x6);
					let x7 = readActTileVec4(7u, lane);
					g7 = g7 + dot(wvG, x7);
					u7 = u7 + dot(wvU, x7);
				}
			}
			workgroupBarrier();
		}
		var gAcc = array<f32, 8>(g0, g1, g2, g3, g4, g5, g6, g7);
		var uAcc = array<f32, 8>(u0, u1, u2, u3, u4, u5, u6, u7);
		if (live) {
			if (shape.rank0 > 0u) {
				gAcc = addLoraSliceBatch(row, lane, actBase, batch, shape.up0, 0u, shape.h0, shape.rank0, bitcast<f32>(shape.factor0), gAcc);
			}
			if (shape.rank1 > 0u) {
				uAcc = addLoraSliceBatch(row, lane, actBase, batch, shape.up1, 0u, shape.h1, shape.rank1, bitcast<f32>(shape.factor1), uAcc);
			}
		}
		writeLoraGateBatch(invocation, dispatch, live, row, lane, actBase, batch, gAcc, uAcc);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.q80BatchTile,
				FORWARD_FRAGMENTS.loraBatch,
				WGSL_PLACE,
			],
		}),
		q4kFast1: createWGSLProgram({
			name: 'multiplyLora.q4kFast1',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	var sum = 0.0;
	if (live) {
		sum = addLoraSingle(row, lane, dotRow(row, lane, shape.source));
	}
	writeRow(invocation, dispatch, live, sum, shape.destination + row);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				WGSL_HALF,
				WGSL_QUANTIZED,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.dotQ4_KFast,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.loraSingle,
				WGSL_PLACE,
			],
		}),
		q4kFast: createWGSLProgram({
			name: 'multiplyLora.q4kFast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let sbs = shape.columns / 256u;
	let rowWord = (shape.weights >> 2u) + row * sbs * 36u;
	let run = lane / 8u;
	let k = lane & 7u;
	let idxLow = run * 16u + k;
	let idxHigh = idxLow + 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var s0 = 0.0;
		var s1 = 0.0;
		var s2 = 0.0;
		var s3 = 0.0;
		var s4 = 0.0;
		var s5 = 0.0;
		var s6 = 0.0;
		var s7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let sw = rowWord + sb * 36u;
				let w0 = weights[sw];
				let d = widenHalf(w0 & 0xffffu);
				let dmin = widenHalf(w0 >> 16u);
				let w1 = weights[sw + 1u];
				let w2 = weights[sw + 2u];
				let w3 = weights[sw + 3u];
				let pmLow = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run);
				let pmHigh = unpackQ4KScale(vec3u(w1, w2, w3), 2u * run + 1u);
				let spLow = d * f32(pmLow.x);
				let shLow = vec4<f32>(dmin * f32(pmLow.y));
				let spHigh = d * f32(pmHigh.x);
				let shHigh = vec4<f32>(dmin * f32(pmHigh.y));
				let qword = weights[sw + 4u + lane];
				let q4l = vec4<f32>(f32(qword & 0xfu), f32((qword >> 8u) & 0xfu), f32((qword >> 16u) & 0xfu), f32((qword >> 24u) & 0xfu));
				let q4h = vec4<f32>(f32((qword >> 4u) & 0xfu), f32((qword >> 12u) & 0xfu), f32((qword >> 20u) & 0xfu), f32((qword >> 28u) & 0xfu));
				let wl = spLow * q4l - shLow;
				let wh = spHigh * q4h - shHigh;
				s0 = s0 + dot(wl, actTile256[idxLow]) + dot(wh, actTile256[idxHigh]);
				s1 = s1 + dot(wl, actTile256[64u + idxLow]) + dot(wh, actTile256[64u + idxHigh]);
				s2 = s2 + dot(wl, actTile256[128u + idxLow]) + dot(wh, actTile256[128u + idxHigh]);
				s3 = s3 + dot(wl, actTile256[192u + idxLow]) + dot(wh, actTile256[192u + idxHigh]);
				s4 = s4 + dot(wl, actTile256[256u + idxLow]) + dot(wh, actTile256[256u + idxHigh]);
				s5 = s5 + dot(wl, actTile256[320u + idxLow]) + dot(wh, actTile256[320u + idxHigh]);
				s6 = s6 + dot(wl, actTile256[384u + idxLow]) + dot(wh, actTile256[384u + idxHigh]);
				s7 = s7 + dot(wl, actTile256[448u + idxLow]) + dot(wh, actTile256[448u + idxHigh]);
			}
			workgroupBarrier();
		}
		var acc = array<f32, 8>(s0, s1, s2, s3, s4, s5, s6, s7);
		if (live) {
			acc = addLoraBatch(row, lane, actBase, batch, acc);
		}
		writeLoraBatch(invocation, dispatch, live, row, actBase, batch, acc);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				WGSL_HALF,
				WGSL_QUANTIZED,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.q4kBatchTile,
				FORWARD_FRAGMENTS.loraBatch,
				WGSL_PLACE,
			],
		}),
		q4kGateFast1: createWGSLProgram({
			name: 'multiplyLora.q4kGateFast1',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	var sumGate = 0.0;
	var sumUp = 0.0;
	if (live) {
		let totals = addLoraGateSingle(row, lane, vec2<f32>(dotRow(row, lane, shape.source), dotRow(row + shape.rows, lane, shape.source)));
		sumGate = totals.x;
		sumUp = totals.y;
	}
	let g = reduceRow(invocation, dispatch, sumGate);
	let u = reduceRow(invocation, dispatch, sumUp);
	if (live && lane == 0u) {
		state[shape.destination + row] = computeSwiglu(g, u);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				WGSL_HALF,
				WGSL_QUANTIZED,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.dotQ4_KFast,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.loraSingle,
				WGSL_ACTIVATION,
				WGSL_PLACE,
			],
		}),
		q4kGateFast: createWGSLProgram({
			name: 'multiplyLora.q4kGateFast',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let sbs = shape.columns / 256u;
	let rowStride = sbs * 36u;
	let gWord = (shape.weights >> 2u) + row * rowStride;
	let uWord = (shape.weights >> 2u) + (row + shape.rows) * rowStride;
	let run = lane / 8u;
	let k = lane & 7u;
	let idxLow = run * 16u + k;
	let idxHigh = idxLow + 8u;
	for (var actBase = 0u; actBase < shape.count; actBase += 8u) {
		let batch = min(8u, shape.count - actBase);
		let srcBase = shape.source + actBase * shape.columns;
		var g0 = 0.0;
		var u0 = 0.0;
		var g1 = 0.0;
		var u1 = 0.0;
		var g2 = 0.0;
		var u2 = 0.0;
		var g3 = 0.0;
		var u3 = 0.0;
		var g4 = 0.0;
		var u4 = 0.0;
		var g5 = 0.0;
		var u5 = 0.0;
		var g6 = 0.0;
		var u6 = 0.0;
		var g7 = 0.0;
		var u7 = 0.0;
		for (var sb = 0u; sb < sbs; sb += 1u) {
			loadActTile256(local, srcBase, batch, sb);
			workgroupBarrier();
			if (live) {
				let swG = gWord + sb * 36u;
				let gw0 = weights[swG];
				let gd = widenHalf(gw0 & 0xffffu);
				let gdmin = widenHalf(gw0 >> 16u);
				let gw1 = weights[swG + 1u];
				let gw2 = weights[swG + 2u];
				let gw3 = weights[swG + 3u];
				let gpmLow = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run);
				let gpmHigh = unpackQ4KScale(vec3u(gw1, gw2, gw3), 2u * run + 1u);
				let gq = weights[swG + 4u + lane];
				let gq4l = vec4<f32>(f32(gq & 0xfu), f32((gq >> 8u) & 0xfu), f32((gq >> 16u) & 0xfu), f32((gq >> 24u) & 0xfu));
				let gq4h = vec4<f32>(f32((gq >> 4u) & 0xfu), f32((gq >> 12u) & 0xfu), f32((gq >> 20u) & 0xfu), f32((gq >> 28u) & 0xfu));
				let wlG = (gd * f32(gpmLow.x)) * gq4l - vec4<f32>(gdmin * f32(gpmLow.y));
				let whG = (gd * f32(gpmHigh.x)) * gq4h - vec4<f32>(gdmin * f32(gpmHigh.y));

				let swU = uWord + sb * 36u;
				let uw0 = weights[swU];
				let ud = widenHalf(uw0 & 0xffffu);
				let udmin = widenHalf(uw0 >> 16u);
				let uw1 = weights[swU + 1u];
				let uw2 = weights[swU + 2u];
				let uw3 = weights[swU + 3u];
				let upmLow = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run);
				let upmHigh = unpackQ4KScale(vec3u(uw1, uw2, uw3), 2u * run + 1u);
				let uq = weights[swU + 4u + lane];
				let uq4l = vec4<f32>(f32(uq & 0xfu), f32((uq >> 8u) & 0xfu), f32((uq >> 16u) & 0xfu), f32((uq >> 24u) & 0xfu));
				let uq4h = vec4<f32>(f32((uq >> 4u) & 0xfu), f32((uq >> 12u) & 0xfu), f32((uq >> 20u) & 0xfu), f32((uq >> 28u) & 0xfu));
				let wlU = (ud * f32(upmLow.x)) * uq4l - vec4<f32>(udmin * f32(upmLow.y));
				let whU = (ud * f32(upmHigh.x)) * uq4h - vec4<f32>(udmin * f32(upmHigh.y));

				let xl0 = actTile256[idxLow];
				let xh0 = actTile256[idxHigh];
				g0 = g0 + dot(wlG, xl0) + dot(whG, xh0);
				u0 = u0 + dot(wlU, xl0) + dot(whU, xh0);
				let xl1 = actTile256[64u + idxLow];
				let xh1 = actTile256[64u + idxHigh];
				g1 = g1 + dot(wlG, xl1) + dot(whG, xh1);
				u1 = u1 + dot(wlU, xl1) + dot(whU, xh1);
				let xl2 = actTile256[128u + idxLow];
				let xh2 = actTile256[128u + idxHigh];
				g2 = g2 + dot(wlG, xl2) + dot(whG, xh2);
				u2 = u2 + dot(wlU, xl2) + dot(whU, xh2);
				let xl3 = actTile256[192u + idxLow];
				let xh3 = actTile256[192u + idxHigh];
				g3 = g3 + dot(wlG, xl3) + dot(whG, xh3);
				u3 = u3 + dot(wlU, xl3) + dot(whU, xh3);
				let xl4 = actTile256[256u + idxLow];
				let xh4 = actTile256[256u + idxHigh];
				g4 = g4 + dot(wlG, xl4) + dot(whG, xh4);
				u4 = u4 + dot(wlU, xl4) + dot(whU, xh4);
				let xl5 = actTile256[320u + idxLow];
				let xh5 = actTile256[320u + idxHigh];
				g5 = g5 + dot(wlG, xl5) + dot(whG, xh5);
				u5 = u5 + dot(wlU, xl5) + dot(whU, xh5);
				let xl6 = actTile256[384u + idxLow];
				let xh6 = actTile256[384u + idxHigh];
				g6 = g6 + dot(wlG, xl6) + dot(whG, xh6);
				u6 = u6 + dot(wlU, xl6) + dot(whU, xh6);
				let xl7 = actTile256[448u + idxLow];
				let xh7 = actTile256[448u + idxHigh];
				g7 = g7 + dot(wlG, xl7) + dot(whG, xh7);
				u7 = u7 + dot(wlU, xl7) + dot(whU, xh7);
			}
			workgroupBarrier();
		}
		var gAcc = array<f32, 8>(g0, g1, g2, g3, g4, g5, g6, g7);
		var uAcc = array<f32, 8>(u0, u1, u2, u3, u4, u5, u6, u7);
		if (live) {
			if (shape.rank0 > 0u) {
				gAcc = addLoraSliceBatch(row, lane, actBase, batch, shape.up0, 0u, shape.h0, shape.rank0, bitcast<f32>(shape.factor0), gAcc);
			}
			if (shape.rank1 > 0u) {
				uAcc = addLoraSliceBatch(row, lane, actBase, batch, shape.up1, 0u, shape.h1, shape.rank1, bitcast<f32>(shape.factor1), uAcc);
			}
		}
		writeLoraGateBatch(invocation, dispatch, live, row, lane, actBase, batch, gAcc, uAcc);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				adapter: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: PASS_SHAPES.multiplyLora },
			uses: [
				WGSL_HALF,
				WGSL_QUANTIZED,
				FORWARD_FRAGMENTS.stateFloat,
				FORWARD_FRAGMENTS.rowFast,
				FORWARD_FRAGMENTS.q4kBatchTile,
				FORWARD_FRAGMENTS.loraBatch,
				WGSL_PLACE,
			],
		}),
	}),
})

/**
 * Maps each backward and loss WGSL module to the uniform struct its `@orkestrel/wgsl` programs
 * read, every member a 32-bit unsigned integer that the backward dispatcher writes in member order.
 *
 * @remarks
 * Every struct is named `Shape` and read through the uniform variable `shape`. A float travels as
 * its single-precision bits, which the program reads back through `bitcast<f32>`. One struct serves
 * every entry of its module: `lossStrip` holds 13 members, `lossCache` 17, `normBwd` 10,
 * `swigluBwd` 5, `gateBwd` 9, `attendBwd` 19, `unitBwd` 12, `convolveBwd` 11, `deltaRecurBwd` 27,
 * `deltaDecayBwd` 14, `scatterEmb` 9, `scaleCopy` 8, `mixtureBwd` 19, `skinnyMultiply` 8, and
 * `skinnyTranspose` 10. `skinnyMultiply` carries the members of `PASS_SHAPES.multiply` and
 * `skinnyTranspose` those of `PASS_SHAPES.transpose`, in the same order, so a routed pass dispatch's
 * parameters pass through unchanged.
 *
 * @example
 * ```ts
 * BACKWARD_SHAPES.scatterEmb.size // 36
 * ```
 */
export const BACKWARD_SHAPES: Readonly<Record<BackwardPassProgram, WGSLStruct>> = Object.freeze({
	lossStrip: createWGSLStruct('Shape', {
		logits: 'u32',
		targets: 'u32',
		stats: 'u32',
		logprobs: 'u32',
		scalars: 'u32',
		rows: 'u32',
		width: 'u32',
		v0: 'u32',
		firstStrip: 'u32',
		gradScale: 'u32',
		gradScales: 'u32',
		lossWeights: 'u32',
		weighted: 'u32',
	}),
	lossCache: createWGSLStruct('Shape', {
		logits: 'u32',
		targets: 'u32',
		stats: 'u32',
		logprobs: 'u32',
		scalars: 'u32',
		rows: 'u32',
		width: 'u32',
		v0: 'u32',
		firstStrip: 'u32',
		gradScale: 'u32',
		cacheStride: 'u32',
		peaks: 'u32',
		numStrips: 'u32',
		stripIndex: 'u32',
		gradScales: 'u32',
		lossWeights: 'u32',
		weighted: 'u32',
	}),
	normBwd: createWGSLStruct('Shape', {
		xOffset: 'u32',
		dyOffset: 'u32',
		dxOffset: 'u32',
		gainOffset: 'u32',
		dGainOffset: 'u32',
		scalesOffset: 'u32',
		rows: 'u32',
		width: 'u32',
		epsilon: 'u32',
		accumulateDx: 'u32',
	}),
	swigluBwd: createWGSLStruct('Shape', {
		gated: 'u32',
		dy: 'u32',
		dGated: 'u32',
		width: 'u32',
		count: 'u32',
	}),
	gateFast: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		width: 'u32',
		count: 'u32',
	}),
	gateBwd: createWGSLStruct('Shape', {
		attended: 'u32',
		rawGate: 'u32',
		rawStride: 'u32',
		head: 'u32',
		queries: 'u32',
		dy: 'u32',
		dAttended: 'u32',
		dGate: 'u32',
		count: 'u32',
	}),
	rotateBatch: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		heads: 'u32',
		pitch: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
		batchCount: 'u32',
		batchStride: 'u32',
	}),
	attendBwd: createWGSLStruct('Shape', {
		queries: 'u32',
		keys: 'u32',
		values: 'u32',
		attended: 'u32',
		statsM: 'u32',
		statsL: 'u32',
		dAttended: 'u32',
		dQueries: 'u32',
		dKeys: 'u32',
		dValues: 'u32',
		startPos: 'u32',
		count: 'u32',
		totalLen: 'u32',
		heads: 'u32',
		groups: 'u32',
		width: 'u32',
		scale: 'u32',
		statsD: 'u32',
		batch: 'u32',
	}),
	unitBwd: createWGSLStruct('Shape', {
		uOffset: 'u32',
		uStride: 'u32',
		yOffset: 'u32',
		yStride: 'u32',
		dyOffset: 'u32',
		dyStride: 'u32',
		duOffset: 'u32',
		duStride: 'u32',
		heads: 'u32',
		width: 'u32',
		count: 'u32',
		epsilon: 'u32',
	}),
	convolveBwd: createWGSLStruct('Shape', {
		preConv: 'u32',
		convSum: 'u32',
		windowIn: 'u32',
		dy: 'u32',
		dsFuture: 'u32',
		dx: 'u32',
		tapsOffset: 'u32',
		dTapsOffset: 'u32',
		count: 'u32',
		channels: 'u32',
		writeTaps: 'u32',
	}),
	deltaRecurBwd: createWGSLStruct('Shape', {
		qOffset: 'u32',
		kOffset: 'u32',
		vOffset: 'u32',
		betaOffset: 'u32',
		logOffset: 'u32',
		sInOffset: 'u32',
		sOutOffset: 'u32',
		outOffset: 'u32',
		dOutOffset: 'u32',
		dStateOffset: 'u32',
		dqHeadOffset: 'u32',
		dkHeadOffset: 'u32',
		dvOffset: 'u32',
		dBetaOffset: 'u32',
		dLogOffset: 'u32',
		wyScratch: 'u32',
		count: 'u32',
		keys: 'u32',
		values: 'u32',
		width: 'u32',
		scale: 'u32',
		batch: 'u32',
		rowStride: 'u32',
		stateStride: 'u32',
		scratchStride: 'u32',
		chunks: 'u32',
		slotChunks: 'u32',
	}),
	deltaDecayBwd: createWGSLStruct('Shape', {
		alphaRaw: 'u32',
		betaSig: 'u32',
		dBeta: 'u32',
		dDecay: 'u32',
		dBetaRaw: 'u32',
		dAlphaRaw: 'u32',
		biasOffset: 'u32',
		factorOffset: 'u32',
		dBiasOffset: 'u32',
		dFactorOffset: 'u32',
		count: 'u32',
		values: 'u32',
		writeBias: 'u32',
		writeFactor: 'u32',
	}),
	scatterEmb: createWGSLStruct('Shape', {
		dResidual: 'u32',
		destination: 'u32',
		count: 'u32',
		dimension: 'u32',
		tokensOffset: 'u32',
		lengthsOffset: 'u32',
		seqLen: 'u32',
		vocabStart: 'u32',
		vocabEnd: 'u32',
	}),
	rows: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		indices: 'u32',
		rows: 'u32',
		dimension: 'u32',
	}),
	scaleCopy: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		width: 'u32',
		scale: 'u32',
		accumulate: 'u32',
	}),
	mixtureBwd: createWGSLStruct('Shape', {
		source: 'u32',
		sourceStride: 'u32',
		output: 'u32',
		outputStride: 'u32',
		weights: 'u32',
		gradients: 'u32',
		routes: 'u32',
		counts: 'u32',
		lists: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		used: 'u32',
		experts: 'u32',
		rows: 'u32',
		columns: 'u32',
		spread: 'u32',
		scale: 'u32',
		accumulate: 'u32',
	}),
	skinnyMultiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	skinnyTranspose: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		accumulate: 'u32',
	}),
	wideMultiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	wideMultiplyQ8_0: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	tallMultiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	tallTranspose: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		accumulate: 'u32',
	}),
	tallTransposeQ8_0: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		sourceStride: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		count: 'u32',
		accumulate: 'u32',
	}),
	wideOuter: createWGSLStruct('Shape', {
		leftOffset: 'u32',
		leftStride: 'u32',
		rightOffset: 'u32',
		rightStride: 'u32',
		destination: 'u32',
		rows: 'u32',
		columns: 'u32',
		count: 'u32',
		scale: 'u32',
		accumulate: 'u32',
	}),
})

/**
 * Holds the `@orkestrel/wgsl` fragments the backward and loss programs share or keep to
 * themselves: deterministic 64-lane and 4-lane tree reductions, `scatterEmb`'s shared token tile,
 * `attendBwd`'s workgroup storage, fast `head <= 16` (`attendFwdFast`, `attendBwdQFast`,
 * `attendBwdKVFast`) and `16 < head <= 64` (`attendFwdFast64`, `attendBwdQFast64`,
 * `attendBwdKVFast64`) attention kernels in pure `f32`, `mixtureBwd`'s word reader, and wide/tall
 * `F32` and `Q8_0` GEMM tile storage.
 *
 * @remarks
 * `treeSum` is produced by `createWGSLReduce` (`reordered: false`), declaring `sumTreeShared` and
 * `sumTree(invocation, dispatch, value)` with an exact halving-stride butterfly `subgroups` variant
 * whose rounding order matches the non-subgroup tree bit for bit on `lossStrip`, `lossCache`, and
 * `attendBwd`. `attendBwd` declares its shared `tileA` and `tileB` 128-`vec4<f32>` tiles, 32-entry
 * `sharedM`/`sharedInvL`/`sharedD` vectors, and `readHead4`/`writeHead4`/`addHead4` helpers over
 * `state`.
 * `mixtureBwd` declares `readFloat`, which reads one float from the word-bound `state`.
 * `deltaDecayBwd` links `WGSL_MATH` directly and declares no local fragment.
 *
 * @example
 * ```ts
 * BACKWARD_FRAGMENTS.treeSum.name // 'sumTree'
 * ```
 */
export const BACKWARD_FRAGMENTS = Object.freeze({
	treeSum: createWGSLReduce({
		name: 'sumTree',
		workgroup: 64,
		operation: 'sum',
		element: 'f32',
		reordered: false,
	}),
	quadSum: createWGSLReduce({
		name: 'sumQuad4',
		workgroup: 64,
		width: 4,
		operation: 'sum',
		element: 'f32',
		reordered: false,
	}),
	scatterEmb: createWGSLFragment({
		name: 'scatterEmb',
		source: 'var<workgroup> tokTile: array<u32, 64>;',
		uses: [],
		variants: [],
	}),
	attendBwd: createWGSLFragment({
		name: 'attendBwd',
		source: /* wgsl */ `
var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;
var<workgroup> sharedM: array<f32, 64>;
var<workgroup> sharedInvL: array<f32, 64>;
var<workgroup> sharedD: array<f32, 64>;

fn readHead4(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) {
		return vec4<f32>(0.0);
	}
	if (col + 3u < width) {
		return vec4<f32>(
			state[base + col],
			state[base + col + 1u],
			state[base + col + 2u],
			state[base + col + 3u],
		);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) {
		return vec4<f32>(0.0);
	}
	if (col + 3u < width) {
		return vec4<f32>(
			layerKV[base + col],
			layerKV[base + col + 1u],
			layerKV[base + col + 2u],
			layerKV[base + col + 3u],
		);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn writeHead4(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) {
		return;
	}
	if (col + 3u < width) {
		state[base + col] = value.x;
		state[base + col + 1u] = value.y;
		state[base + col + 2u] = value.z;
		state[base + col + 3u] = value.w;
		return;
	}
	state[base + col] = value.x;
	if (col + 1u < width) { state[base + col + 1u] = value.y; }
	if (col + 2u < width) { state[base + col + 2u] = value.z; }
}

fn addHead4(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) {
		return;
	}
	if (col + 3u < width) {
		state[base + col] = state[base + col] + value.x;
		state[base + col + 1u] = state[base + col + 1u] + value.y;
		state[base + col + 2u] = state[base + col + 2u] + value.z;
		state[base + col + 3u] = state[base + col + 3u] + value.w;
		return;
	}
	state[base + col] = state[base + col] + value.x;
	if (col + 1u < width) { state[base + col + 1u] = state[base + col + 1u] + value.y; }
	if (col + 2u < width) { state[base + col + 2u] = state[base + col + 2u] + value.z; }
}
`,
	}),
	attendReduce: createWGSLFragment({
		name: 'attendReduce',
		source: '',
		uses: [
			createWGSLButterfly({
				name: 'reduceD',
				workgroup: 64,
				width: 16,
				operation: 'sum',
				element: 'f32',
			}),
			createWGSLButterfly({
				name: 'reduceD2',
				workgroup: 64,
				width: 16,
				operation: 'sum',
				element: 'vec2f',
			}),
		],
	}),
	mixtureBwd: createWGSLFragment({
		name: 'mixtureBwd',
		source: /* wgsl */ `
fn readFloat(address: u32) -> f32 {
	return bitcast<f32>(state[address]);
}
`,
	}),
	wideMultiplyTile: createWGSLFragment({
		name: 'wideMultiplyTile',
		source: /* wgsl */ `
var<workgroup> tileWeightsW128: array<vec4<f32>, 528>;
var<workgroup> tileInputsW64: array<vec4<f32>, 272>;
`,
	}),
	wideMultiplyQ8_0Tile: createWGSLFragment({
		name: 'wideMultiplyQ8_0Tile',
		source: /* wgsl */ `
var<workgroup> tileWeightsWQ8: array<u32, 1024>;
var<workgroup> tileScalesWQ8: array<f32, 128>;
var<workgroup> tileInputsWQ8: array<vec4<f32>, 520>;
`,
	}),
	tallMultiplyTile: createWGSLFragment({
		name: 'tallMultiplyTile',
		source: /* wgsl */ `
var<workgroup> tileWeightsT64M: array<vec4<f32>, 272>;
var<workgroup> tileInputsT64M: array<vec4<f32>, 528>;
`,
	}),
	tallTransposeTile: createWGSLFragment({
		name: 'tallTransposeTile',
		source: /* wgsl */ `
var<workgroup> tileWeightsT64x128: array<vec4<f32>, 272>;
var<workgroup> tileDyT64x128: array<vec4<f32>, 528>;
`,
	}),
	tallTransposeQ8_0Tile: createWGSLFragment({
		name: 'tallTransposeQ8_0Tile',
		source: /* wgsl */ `
var<workgroup> tileWeightsTQ8: array<u32, 512>;
var<workgroup> tileScalesTQ8: array<f32, 64>;
var<workgroup> tileDyTQ8: array<vec4<f32>, 528>;
`,
	}),
	wideOuterTile: createWGSLFragment({
		name: 'wideOuterTile',
		source: /* wgsl */ `
var<workgroup> tileLeft64x128: array<vec4<f32>, 272>;
var<workgroup> tileRight64x128: array<vec4<f32>, 528>;
`,
	}),
	attendFwdFast: createWGSLFragment({
		name: 'attendFwdFast',
		source: /* wgsl */ `
var<workgroup> tileFwdA: array<vec4<f32>, 256>;
var<workgroup> tileFwdB: array<vec4<f32>, 256>;

fn readHead4Fwd(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Fwd(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn writeHead4Fwd(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		state[base + col] = value.x; state[base + col + 1u] = value.y;
		state[base + col + 2u] = value.z; state[base + col + 3u] = value.w;
		return;
	}
	state[base + col] = value.x;
	if (col + 1u < width) { state[base + col + 1u] = value.y; }
	if (col + 2u < width) { state[base + col + 2u] = value.z; }
}

fn runAttendFwdFast(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let rowsPerWg = 128u;
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (numTiles - 1u - (rem / shape.heads)) * rowsPerWg;
	let r = qTile + local;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let outOff = shape.attended + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale2 = bitcast<f32>(shape.scale) * 1.4426950408889634;
	var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
	var mPrev = -3.4028234663852886e38;
	var lPrev = 0.0;
	if (live) {
		q0 = readHead4Fwd(qOff, 0u, shape.width) * scale2;
		q1 = readHead4Fwd(qOff, 4u, shape.width) * scale2;
		q2 = readHead4Fwd(qOff, 8u, shape.width) * scale2;
		q3 = readHead4Fwd(qOff, 12u, shape.width) * scale2;
	}
	var o0 = vec4<f32>(0.0); var o1 = vec4<f32>(0.0); var o2 = vec4<f32>(0.0); var o3 = vec4<f32>(0.0);
	let t0 = local / 4u;
	let t1 = t0 + 32u;
	let cLoad = (local % 4u) * 4u;
	let slot1 = local + 128u;
	for (var uStart = 0u; uStart < tileLimit; uStart += 64u) {
		let reach = min(64u, tileLimit - uStart);
		if (t0 < reach) {
			let kvRow0 = kvBatchOff + (uStart + t0) * kvSpan + g * shape.width;
			tileFwdA[local] = readLayerKV4Fwd(shape.keys + kvRow0, cLoad, shape.width);
			tileFwdB[local] = readLayerKV4Fwd(shape.values + kvRow0, cLoad, shape.width);
		} else {
			tileFwdA[local] = vec4<f32>(0.0);
			tileFwdB[local] = vec4<f32>(0.0);
		}
		if (t1 < reach) {
			let kvRow1 = kvBatchOff + (uStart + t1) * kvSpan + g * shape.width;
			tileFwdA[slot1] = readLayerKV4Fwd(shape.keys + kvRow1, cLoad, shape.width);
			tileFwdB[slot1] = readLayerKV4Fwd(shape.values + kvRow1, cLoad, shape.width);
		} else {
			tileFwdA[slot1] = vec4<f32>(0.0);
			tileFwdB[slot1] = vec4<f32>(0.0);
		}
		workgroupBarrier();
		if (live && uStart < myPositions) {
			let validEnd = min(reach, myPositions - uStart);
			for (var sub = 0u; sub < validEnd; sub += 4u) {
				let b = sub * 4u;
				if (sub + 4u <= validEnd) {
					let s0 = dot(q0, tileFwdA[b]) + dot(q1, tileFwdA[b + 1u]) + dot(q2, tileFwdA[b + 2u]) + dot(q3, tileFwdA[b + 3u]);
					let s1 = dot(q0, tileFwdA[b + 4u]) + dot(q1, tileFwdA[b + 5u]) + dot(q2, tileFwdA[b + 6u]) + dot(q3, tileFwdA[b + 7u]);
					let s2 = dot(q0, tileFwdA[b + 8u]) + dot(q1, tileFwdA[b + 9u]) + dot(q2, tileFwdA[b + 10u]) + dot(q3, tileFwdA[b + 11u]);
					let s3 = dot(q0, tileFwdA[b + 12u]) + dot(q1, tileFwdA[b + 13u]) + dot(q2, tileFwdA[b + 14u]) + dot(q3, tileFwdA[b + 15u]);
					let mBlk = max(max(s0, s1), max(s2, s3));
					let mNew = max(mPrev, mBlk);
					let alpha = select(exp2(mPrev - mNew), 0.0, uStart == 0u && sub == 0u);
					let p0 = exp2(s0 - mNew); let p1 = exp2(s1 - mNew); let p2 = exp2(s2 - mNew); let p3 = exp2(s3 - mNew);
					lPrev = lPrev * alpha + p0 + p1 + p2 + p3;
					mPrev = mNew;
					o0 = fma(vec4<f32>(p0), tileFwdB[b], fma(vec4<f32>(p1), tileFwdB[b + 4u], fma(vec4<f32>(p2), tileFwdB[b + 8u], fma(vec4<f32>(p3), tileFwdB[b + 12u], o0 * alpha))));
					o1 = fma(vec4<f32>(p0), tileFwdB[b + 1u], fma(vec4<f32>(p1), tileFwdB[b + 5u], fma(vec4<f32>(p2), tileFwdB[b + 9u], fma(vec4<f32>(p3), tileFwdB[b + 13u], o1 * alpha))));
					o2 = fma(vec4<f32>(p0), tileFwdB[b + 2u], fma(vec4<f32>(p1), tileFwdB[b + 6u], fma(vec4<f32>(p2), tileFwdB[b + 10u], fma(vec4<f32>(p3), tileFwdB[b + 14u], o2 * alpha))));
					o3 = fma(vec4<f32>(p0), tileFwdB[b + 3u], fma(vec4<f32>(p1), tileFwdB[b + 7u], fma(vec4<f32>(p2), tileFwdB[b + 11u], fma(vec4<f32>(p3), tileFwdB[b + 15u], o3 * alpha))));
				} else {
					for (var t = sub; t < validEnd; t += 1u) {
						let tb = t * 4u;
						let s = dot(q0, tileFwdA[tb]) + dot(q1, tileFwdA[tb + 1u]) + dot(q2, tileFwdA[tb + 2u]) + dot(q3, tileFwdA[tb + 3u]);
						let mNew = max(mPrev, s);
						let alpha = select(exp2(mPrev - mNew), 0.0, uStart == 0u && t == 0u);
						let p = exp2(s - mNew);
						lPrev = lPrev * alpha + p;
						mPrev = mNew;
						o0 = o0 * alpha + p * tileFwdB[tb];
						o1 = o1 * alpha + p * tileFwdB[tb + 1u];
						o2 = o2 * alpha + p * tileFwdB[tb + 2u];
						o3 = o3 * alpha + p * tileFwdB[tb + 3u];
					}
					break;
				}
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let item = rowGlobal * shape.heads + h;
		state[shape.statsM + item] = mPrev * 0.6931471805599453;
		state[shape.statsL + item] = lPrev;
		let invL = 1.0 / lPrev;
		writeHead4Fwd(outOff, 0u, shape.width, o0 * invL);
		writeHead4Fwd(outOff, 4u, shape.width, o1 * invL);
		writeHead4Fwd(outOff, 8u, shape.width, o2 * invL);
		writeHead4Fwd(outOff, 12u, shape.width, o3 * invL);
	}
}
`,
	}),
	attendBwdQFast: createWGSLFragment({
		name: 'attendBwdQFast',
		source: /* wgsl */ `
var<workgroup> tileBwdQA: array<vec4<f32>, 256>;
var<workgroup> tileBwdQB: array<vec4<f32>, 256>;

fn readHead4Q(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Q(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn writeHead4Q(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		state[base + col] = value.x; state[base + col + 1u] = value.y;
		state[base + col + 2u] = value.z; state[base + col + 3u] = value.w;
		return;
	}
	state[base + col] = value.x;
	if (col + 1u < width) { state[base + col + 1u] = value.y; }
	if (col + 2u < width) { state[base + col + 2u] = value.z; }
}

fn runAttendBwdQFast(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let rowsPerWg = 128u;
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (numTiles - 1u - (rem / shape.heads)) * rowsPerWg;
	let r = qTile + local;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let daOff = shape.dAttended + rowGlobal * qWidth + h * shape.width;
	let dqOff = shape.dQueries + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale = bitcast<f32>(shape.scale);
	let log2e = 1.4426950408889634;
	let scale2 = scale * log2e;
	var lse2 = 0.0;
	var dVal = 0.0;
	var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
	var do0 = vec4<f32>(0.0); var do1 = vec4<f32>(0.0); var do2 = vec4<f32>(0.0); var do3 = vec4<f32>(0.0);
	if (live) {
		let item = rowGlobal * shape.heads + h;
		lse2 = state[shape.statsM + item] * log2e + log2(state[shape.statsL + item]);
		dVal = state[shape.statsD + item];
		q0 = readHead4Q(qOff, 0u, shape.width) * scale2;
		q1 = readHead4Q(qOff, 4u, shape.width) * scale2;
		q2 = readHead4Q(qOff, 8u, shape.width) * scale2;
		q3 = readHead4Q(qOff, 12u, shape.width) * scale2;
		do0 = readHead4Q(daOff, 0u, shape.width);
		do1 = readHead4Q(daOff, 4u, shape.width);
		do2 = readHead4Q(daOff, 8u, shape.width);
		do3 = readHead4Q(daOff, 12u, shape.width);
	}
	var dq0 = vec4<f32>(0.0); var dq1 = vec4<f32>(0.0); var dq2 = vec4<f32>(0.0); var dq3 = vec4<f32>(0.0);
	let t0 = local / 4u;
	let c0 = (local % 4u) * 4u;
	let slot1 = local + 128u;
	let t1 = t0 + 32u;
	for (var uStart = 0u; uStart < tileLimit; uStart += 64u) {
		let reach = min(64u, tileLimit - uStart);
		if (t0 < reach) {
			let kvRow = kvBatchOff + (uStart + t0) * kvSpan + g * shape.width;
			tileBwdQA[local] = readLayerKV4Q(shape.keys + kvRow, c0, shape.width);
			tileBwdQB[local] = readLayerKV4Q(shape.values + kvRow, c0, shape.width);
		} else {
			tileBwdQA[local] = vec4<f32>(0.0);
			tileBwdQB[local] = vec4<f32>(0.0);
		}
		if (t1 < reach) {
			let kvRow = kvBatchOff + (uStart + t1) * kvSpan + g * shape.width;
			tileBwdQA[slot1] = readLayerKV4Q(shape.keys + kvRow, c0, shape.width);
			tileBwdQB[slot1] = readLayerKV4Q(shape.values + kvRow, c0, shape.width);
		} else {
			tileBwdQA[slot1] = vec4<f32>(0.0);
			tileBwdQB[slot1] = vec4<f32>(0.0);
		}
		workgroupBarrier();
		if (live && uStart < myPositions) {
			let validEnd = min(reach, myPositions - uStart);
			var t = 0u;
			for (; t + 2u <= validEnd; t += 2u) {
				let b0 = t * 4u; let b1 = b0 + 4u;
				let k00 = tileBwdQA[b0]; let k01 = tileBwdQA[b0 + 1u]; let k02 = tileBwdQA[b0 + 2u]; let k03 = tileBwdQA[b0 + 3u];
				let k10 = tileBwdQA[b1]; let k11 = tileBwdQA[b1 + 1u]; let k12 = tileBwdQA[b1 + 2u]; let k13 = tileBwdQA[b1 + 3u];
				let s0 = dot(q0, k00) + dot(q1, k01) + dot(q2, k02) + dot(q3, k03);
				let s1 = dot(q0, k10) + dot(q1, k11) + dot(q2, k12) + dot(q3, k13);
				let dp0 = dot(do0, tileBwdQB[b0]) + dot(do1, tileBwdQB[b0 + 1u]) + dot(do2, tileBwdQB[b0 + 2u]) + dot(do3, tileBwdQB[b0 + 3u]);
				let dp1 = dot(do0, tileBwdQB[b1]) + dot(do1, tileBwdQB[b1 + 1u]) + dot(do2, tileBwdQB[b1 + 2u]) + dot(do3, tileBwdQB[b1 + 3u]);
				let ds0 = exp2(s0 - lse2) * (dp0 - dVal);
				let ds1 = exp2(s1 - lse2) * (dp1 - dVal);
				dq0 = fma(vec4<f32>(ds0), k00, fma(vec4<f32>(ds1), k10, dq0));
				dq1 = fma(vec4<f32>(ds0), k01, fma(vec4<f32>(ds1), k11, dq1));
				dq2 = fma(vec4<f32>(ds0), k02, fma(vec4<f32>(ds1), k12, dq2));
				dq3 = fma(vec4<f32>(ds0), k03, fma(vec4<f32>(ds1), k13, dq3));
			}
			for (; t < validEnd; t += 1u) {
				let b = t * 4u;
				let k0 = tileBwdQA[b]; let k1 = tileBwdQA[b + 1u]; let k2 = tileBwdQA[b + 2u]; let k3 = tileBwdQA[b + 3u];
				let s = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
				let dp = dot(do0, tileBwdQB[b]) + dot(do1, tileBwdQB[b + 1u]) + dot(do2, tileBwdQB[b + 2u]) + dot(do3, tileBwdQB[b + 3u]);
				let ds = exp2(s - lse2) * (dp - dVal);
				dq0 = fma(vec4<f32>(ds), k0, dq0);
				dq1 = fma(vec4<f32>(ds), k1, dq1);
				dq2 = fma(vec4<f32>(ds), k2, dq2);
				dq3 = fma(vec4<f32>(ds), k3, dq3);
			}
		}
		workgroupBarrier();
	}
	if (live) {
		writeHead4Q(dqOff, 0u, shape.width, dq0 * scale);
		writeHead4Q(dqOff, 4u, shape.width, dq1 * scale);
		writeHead4Q(dqOff, 8u, shape.width, dq2 * scale);
		writeHead4Q(dqOff, 12u, shape.width, dq3 * scale);
	}
}
`,
	}),
	attendBwdKVFast: createWGSLFragment({
		name: 'attendBwdKVFast',
		source: /* wgsl */ `
var<workgroup> tileKVA: array<vec4<f32>, 256>;
var<workgroup> tileKVB: array<vec4<f32>, 256>;
var<workgroup> sharedLse2KV: array<f32, 64>;
var<workgroup> sharedDKV: array<f32, 64>;

fn readHead4KV(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Fast(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn addHead4KV(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		layerGrad[base + col] += value.x; layerGrad[base + col + 1u] += value.y;
		layerGrad[base + col + 2u] += value.z; layerGrad[base + col + 3u] += value.w;
		return;
	}
	layerGrad[base + col] += value.x;
	if (col + 1u < width) { layerGrad[base + col + 1u] += value.y; }
	if (col + 2u < width) { layerGrad[base + col + 2u] += value.z; }
}

fn runAttendBwdKVFast(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let segEnd = min(shape.totalLen, shape.startPos + shape.count);
	let rowsPerWg = 32u;
	let rowLocal = local & 31u;
	let half = local >> 5u;
	let hStart = half * 32u;
	let numTiles = (segEnd + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.groups;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let g = rem % shape.groups;
	let kTile = (rem / shape.groups) * rowsPerWg;
	let u = kTile + rowLocal;
	let live = u < segEnd;
	let kvGlobal = batchIdx * shape.totalLen + u;
	let qRowBase = batchIdx * shape.count;
	let rTileStart = select(0u, kTile - shape.startPos, kTile > shape.startPos);
	let ratio = shape.heads / shape.groups;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kOff = shape.keys + kvGlobal * kvSpan + g * shape.width;
	let vOff = shape.values + kvGlobal * kvSpan + g * shape.width;
	let dkOff = shape.dKeys + kvGlobal * kvSpan + g * shape.width;
	let dvOff = shape.dValues + kvGlobal * kvSpan + g * shape.width;
	let scale = bitcast<f32>(shape.scale);
	let log2e = 1.4426950408889634;
	let scale2 = scale * log2e;
	var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0); var k2 = vec4<f32>(0.0); var k3 = vec4<f32>(0.0);
	var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
	if (live) {
		k0 = readLayerKV4Fast(kOff, 0u, shape.width) * scale2;
		k1 = readLayerKV4Fast(kOff, 4u, shape.width) * scale2;
		k2 = readLayerKV4Fast(kOff, 8u, shape.width) * scale2;
		k3 = readLayerKV4Fast(kOff, 12u, shape.width) * scale2;
		v0 = readLayerKV4Fast(vOff, 0u, shape.width);
		v1 = readLayerKV4Fast(vOff, 4u, shape.width);
		v2 = readLayerKV4Fast(vOff, 8u, shape.width);
		v3 = readLayerKV4Fast(vOff, 12u, shape.width);
	}
	var dk0 = vec4<f32>(0.0); var dk1 = vec4<f32>(0.0); var dk2 = vec4<f32>(0.0); var dk3 = vec4<f32>(0.0);
	var dv0 = vec4<f32>(0.0); var dv1 = vec4<f32>(0.0); var dv2 = vec4<f32>(0.0); var dv3 = vec4<f32>(0.0);
	let tLoad0 = local / 4u;
	let cLoad = (local % 4u) * 4u;
	for (var hOff = 0u; hOff < ratio; hOff += 1u) {
		let h = g * ratio + hOff;
		for (var rStart = rTileStart; rStart < shape.count; rStart += 64u) {
			let reach = min(64u, shape.count - rStart);
			for (var s = 0u; s < 4u; s += 1u) {
				let slot = s * 64u + local;
				let lt = s * 16u + tLoad0;
				if (lt < reach) {
					let qb = (qRowBase + rStart + lt) * qWidth + h * shape.width;
					tileKVA[slot] = readHead4KV(shape.queries + qb, cLoad, shape.width);
					tileKVB[slot] = readHead4KV(shape.dAttended + qb, cLoad, shape.width);
				} else {
					tileKVA[slot] = vec4<f32>(0.0);
					tileKVB[slot] = vec4<f32>(0.0);
				}
			}
			if (local < reach) {
				let idx = (qRowBase + rStart + local) * shape.heads + h;
				sharedLse2KV[local] = state[shape.statsM + idx] * log2e + log2(state[shape.statsL + idx]);
				sharedDKV[local] = state[shape.statsD + idx];
			}
			workgroupBarrier();
			if (live) {
				let absRStart = shape.startPos + rStart;
				let tBegin = select(0u, u - absRStart, u > absRStart);
				let hEnd = min(reach, hStart + 32u);
				var t = max(tBegin, hStart);
				for (; t + 2u <= hEnd; t += 2u) {
					let b0 = t * 4u; let b1 = b0 + 4u;
					let s0 = dot(tileKVA[b0], k0) + dot(tileKVA[b0 + 1u], k1) + dot(tileKVA[b0 + 2u], k2) + dot(tileKVA[b0 + 3u], k3);
					let s1 = dot(tileKVA[b1], k0) + dot(tileKVA[b1 + 1u], k1) + dot(tileKVA[b1 + 2u], k2) + dot(tileKVA[b1 + 3u], k3);
					let p0 = exp2(s0 - sharedLse2KV[t]);
					let p1 = exp2(s1 - sharedLse2KV[t + 1u]);
					dv0 = fma(vec4<f32>(p0), tileKVB[b0], fma(vec4<f32>(p1), tileKVB[b1], dv0));
					dv1 = fma(vec4<f32>(p0), tileKVB[b0 + 1u], fma(vec4<f32>(p1), tileKVB[b1 + 1u], dv1));
					dv2 = fma(vec4<f32>(p0), tileKVB[b0 + 2u], fma(vec4<f32>(p1), tileKVB[b1 + 2u], dv2));
					dv3 = fma(vec4<f32>(p0), tileKVB[b0 + 3u], fma(vec4<f32>(p1), tileKVB[b1 + 3u], dv3));
					let dp0 = dot(tileKVB[b0], v0) + dot(tileKVB[b0 + 1u], v1) + dot(tileKVB[b0 + 2u], v2) + dot(tileKVB[b0 + 3u], v3);
					let dp1 = dot(tileKVB[b1], v0) + dot(tileKVB[b1 + 1u], v1) + dot(tileKVB[b1 + 2u], v2) + dot(tileKVB[b1 + 3u], v3);
					let ds0 = p0 * (dp0 - sharedDKV[t]);
					let ds1 = p1 * (dp1 - sharedDKV[t + 1u]);
					dk0 = fma(vec4<f32>(ds0), tileKVA[b0], fma(vec4<f32>(ds1), tileKVA[b1], dk0));
					dk1 = fma(vec4<f32>(ds0), tileKVA[b0 + 1u], fma(vec4<f32>(ds1), tileKVA[b1 + 1u], dk1));
					dk2 = fma(vec4<f32>(ds0), tileKVA[b0 + 2u], fma(vec4<f32>(ds1), tileKVA[b1 + 2u], dk2));
					dk3 = fma(vec4<f32>(ds0), tileKVA[b0 + 3u], fma(vec4<f32>(ds1), tileKVA[b1 + 3u], dk3));
				}
				for (; t < hEnd; t += 1u) {
					let b = t * 4u;
					let s = dot(tileKVA[b], k0) + dot(tileKVA[b + 1u], k1) + dot(tileKVA[b + 2u], k2) + dot(tileKVA[b + 3u], k3);
					let dp = dot(tileKVB[b], v0) + dot(tileKVB[b + 1u], v1) + dot(tileKVB[b + 2u], v2) + dot(tileKVB[b + 3u], v3);
					let p = exp2(s - sharedLse2KV[t]);
					let ds = p * (dp - sharedDKV[t]);
					dk0 = fma(vec4<f32>(ds), tileKVA[b], dk0);
					dk1 = fma(vec4<f32>(ds), tileKVA[b + 1u], dk1);
					dk2 = fma(vec4<f32>(ds), tileKVA[b + 2u], dk2);
					dk3 = fma(vec4<f32>(ds), tileKVA[b + 3u], dk3);
					dv0 = fma(vec4<f32>(p), tileKVB[b], dv0);
					dv1 = fma(vec4<f32>(p), tileKVB[b + 1u], dv1);
					dv2 = fma(vec4<f32>(p), tileKVB[b + 2u], dv2);
					dv3 = fma(vec4<f32>(p), tileKVB[b + 3u], dv3);
				}
			}
			workgroupBarrier();
		}
	}
	if (half == 1u) {
		let sBase = rowLocal * 4u;
		tileKVA[sBase] = dk0; tileKVA[sBase + 1u] = dk1; tileKVA[sBase + 2u] = dk2; tileKVA[sBase + 3u] = dk3;
		tileKVB[sBase] = dv0; tileKVB[sBase + 1u] = dv1; tileKVB[sBase + 2u] = dv2; tileKVB[sBase + 3u] = dv3;
	}
	workgroupBarrier();
	if (half == 0u && live) {
		let sBase = rowLocal * 4u;
		dk0 += tileKVA[sBase]; dk1 += tileKVA[sBase + 1u]; dk2 += tileKVA[sBase + 2u]; dk3 += tileKVA[sBase + 3u];
		dv0 += tileKVB[sBase]; dv1 += tileKVB[sBase + 1u]; dv2 += tileKVB[sBase + 2u]; dv3 += tileKVB[sBase + 3u];
		addHead4KV(dkOff, 0u, shape.width, dk0 * scale);
		addHead4KV(dkOff, 4u, shape.width, dk1 * scale);
		addHead4KV(dkOff, 8u, shape.width, dk2 * scale);
		addHead4KV(dkOff, 12u, shape.width, dk3 * scale);
		addHead4KV(dvOff, 0u, shape.width, dv0);
		addHead4KV(dvOff, 4u, shape.width, dv1);
		addHead4KV(dvOff, 8u, shape.width, dv2);
		addHead4KV(dvOff, 12u, shape.width, dv3);
	}
}
`,
	}),
	attendBwdReduce64: createWGSLButterfly({
		name: 'reduceD4Vec4',
		workgroup: 128,
		width: 4,
		operation: 'sum',
		element: 'vec4f',
	}),
	attendFwdFast64: createWGSLFragment({
		name: 'attendFwdFast64',
		source: /* wgsl */ `
var<workgroup> tileFwdA64: array<vec4<f32>, 384>;
var<workgroup> tileFwdB64: array<vec4<f32>, 384>;

fn readHead4Fwd64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Fwd64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn writeHead4Fwd64(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		state[base + col] = value.x; state[base + col + 1u] = value.y;
		state[base + col + 2u] = value.z; state[base + col + 3u] = value.w;
		return;
	}
	state[base + col] = value.x;
	if (col + 1u < width) { state[base + col + 1u] = value.y; }
	if (col + 2u < width) { state[base + col + 2u] = value.z; }
}

fn runAttendFwdFast64(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let lanes = select(2u, 4u, shape.width > 32u);
	let rowsPerWg = 128u / lanes;
	let rowLocal = local / lanes;
	let laneD = local % lanes;
	let dBase = laneD * 16u;
	let vecsPerTok = lanes * 4u;
	let tileT = 384u / vecsPerTok;
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (numTiles - 1u - (rem / shape.heads)) * rowsPerWg;
	let r = qTile + rowLocal;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let outOff = shape.attended + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale2 = bitcast<f32>(shape.scale) * 1.4426950408889634;
	var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
	var mPrev = -3.4028234663852886e38;
	var lPrev = 0.0;
	var hasValid = false;
	if (live) {
		q0 = readHead4Fwd64(qOff, dBase, shape.width) * scale2;
		q1 = readHead4Fwd64(qOff, dBase + 4u, shape.width) * scale2;
		q2 = readHead4Fwd64(qOff, dBase + 8u, shape.width) * scale2;
		q3 = readHead4Fwd64(qOff, dBase + 12u, shape.width) * scale2;
	}
	var o0 = vec4<f32>(0.0); var o1 = vec4<f32>(0.0); var o2 = vec4<f32>(0.0); var o3 = vec4<f32>(0.0);
	for (var uStart = 0u; uStart < tileLimit; uStart += tileT) {
		let reach = min(tileT, tileLimit - uStart);
		for (var s = 0u; s < 3u; s += 1u) {
			let slot = s * 128u + local;
			let lt = slot / vecsPerTok;
			let lv = slot % vecsPerTok;
			if (lt < reach) {
				let kvRow = kvBatchOff + (uStart + lt) * kvSpan + g * shape.width;
				tileFwdA64[slot] = readLayerKV4Fwd64(shape.keys + kvRow, lv * 4u, shape.width);
				tileFwdB64[slot] = readLayerKV4Fwd64(shape.values + kvRow, lv * 4u, shape.width);
			} else {
				tileFwdA64[slot] = vec4<f32>(0.0);
				tileFwdB64[slot] = vec4<f32>(0.0);
			}
		}
		workgroupBarrier();
		var t = 0u;
		for (; t + 4u <= reach; t += 4u) {
			let b0 = t * vecsPerTok + laneD * 4u;
			let b1 = b0 + vecsPerTok;
			let b2 = b1 + vecsPerTok;
			let b3 = b2 + vecsPerTok;
			var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
			let rowActive = live && (uStart + t) < myPositions;
			if (rowActive) {
				s0 = dot(q0, tileFwdA64[b0]) + dot(q1, tileFwdA64[b0 + 1u]) + dot(q2, tileFwdA64[b0 + 2u]) + dot(q3, tileFwdA64[b0 + 3u]);
				s1 = dot(q0, tileFwdA64[b1]) + dot(q1, tileFwdA64[b1 + 1u]) + dot(q2, tileFwdA64[b1 + 2u]) + dot(q3, tileFwdA64[b1 + 3u]);
				s2 = dot(q0, tileFwdA64[b2]) + dot(q1, tileFwdA64[b2 + 1u]) + dot(q2, tileFwdA64[b2 + 2u]) + dot(q3, tileFwdA64[b2 + 3u]);
				s3 = dot(q0, tileFwdA64[b3]) + dot(q1, tileFwdA64[b3 + 1u]) + dot(q2, tileFwdA64[b3 + 2u]) + dot(q3, tileFwdA64[b3 + 3u]);
			}
			let scores = reduceD4Vec4(invocation, dispatch, vec4<f32>(s0, s1, s2, s3), lanes);
			if (rowActive) {
				let validEnd = min(4u, myPositions - (uStart + t));
				if (validEnd == 4u) {
					let mBlk = max(max(scores.x, scores.y), max(scores.z, scores.w));
					let mNew = max(mPrev, mBlk);
					let alpha = select(exp2(mPrev - mNew), 0.0, !hasValid);
					hasValid = true;
					let probs = exp2(scores - vec4<f32>(mNew));
					lPrev = lPrev * alpha + probs.x + probs.y + probs.z + probs.w;
					mPrev = mNew;
					o0 = fma(vec4<f32>(probs.x), tileFwdB64[b0], fma(vec4<f32>(probs.y), tileFwdB64[b1], fma(vec4<f32>(probs.z), tileFwdB64[b2], fma(vec4<f32>(probs.w), tileFwdB64[b3], o0 * alpha))));
					o1 = fma(vec4<f32>(probs.x), tileFwdB64[b0 + 1u], fma(vec4<f32>(probs.y), tileFwdB64[b1 + 1u], fma(vec4<f32>(probs.z), tileFwdB64[b2 + 1u], fma(vec4<f32>(probs.w), tileFwdB64[b3 + 1u], o1 * alpha))));
					o2 = fma(vec4<f32>(probs.x), tileFwdB64[b0 + 2u], fma(vec4<f32>(probs.y), tileFwdB64[b1 + 2u], fma(vec4<f32>(probs.z), tileFwdB64[b2 + 2u], fma(vec4<f32>(probs.w), tileFwdB64[b3 + 2u], o2 * alpha))));
					o3 = fma(vec4<f32>(probs.x), tileFwdB64[b0 + 3u], fma(vec4<f32>(probs.y), tileFwdB64[b1 + 3u], fma(vec4<f32>(probs.z), tileFwdB64[b2 + 3u], fma(vec4<f32>(probs.w), tileFwdB64[b3 + 3u], o3 * alpha))));
				} else {
					for (var k = 0u; k < validEnd; k += 1u) {
						let bk = b0 + k * vecsPerTok;
						let s = scores[k];
						let mNew = max(mPrev, s);
						let alpha = select(exp2(mPrev - mNew), 0.0, !hasValid);
						hasValid = true;
						let p = exp2(s - mNew);
						lPrev = lPrev * alpha + p;
						mPrev = mNew;
						o0 = fma(vec4<f32>(p), tileFwdB64[bk], o0 * alpha);
						o1 = fma(vec4<f32>(p), tileFwdB64[bk + 1u], o1 * alpha);
						o2 = fma(vec4<f32>(p), tileFwdB64[bk + 2u], o2 * alpha);
						o3 = fma(vec4<f32>(p), tileFwdB64[bk + 3u], o3 * alpha);
					}
				}
			}
		}
		for (; t < reach; t += 1u) {
			let b = t * vecsPerTok + laneD * 4u;
			let activeKey = live && (uStart + t) < myPositions;
			var s = 0.0;
			if (activeKey) {
				s = dot(q0, tileFwdA64[b]) + dot(q1, tileFwdA64[b + 1u]) + dot(q2, tileFwdA64[b + 2u]) + dot(q3, tileFwdA64[b + 3u]);
			}
			let score = reduceD4Vec4(invocation, dispatch, vec4<f32>(s, 0.0, 0.0, 0.0), lanes).x;
			if (activeKey) {
				let mNew = max(mPrev, score);
				let alpha = select(exp2(mPrev - mNew), 0.0, !hasValid);
				hasValid = true;
				let p = exp2(score - mNew);
				lPrev = lPrev * alpha + p;
				mPrev = mNew;
				o0 = fma(vec4<f32>(p), tileFwdB64[b], o0 * alpha);
				o1 = fma(vec4<f32>(p), tileFwdB64[b + 1u], o1 * alpha);
				o2 = fma(vec4<f32>(p), tileFwdB64[b + 2u], o2 * alpha);
				o3 = fma(vec4<f32>(p), tileFwdB64[b + 3u], o3 * alpha);
			}
		}
		workgroupBarrier();
	}
	if (live) {
		if (laneD == 0u) {
			let item = rowGlobal * shape.heads + h;
			state[shape.statsM + item] = mPrev * 0.6931471805599453;
			state[shape.statsL + item] = lPrev;
		}
		let invL = 1.0 / lPrev;
		writeHead4Fwd64(outOff, dBase, shape.width, o0 * invL);
		writeHead4Fwd64(outOff, dBase + 4u, shape.width, o1 * invL);
		writeHead4Fwd64(outOff, dBase + 8u, shape.width, o2 * invL);
		writeHead4Fwd64(outOff, dBase + 12u, shape.width, o3 * invL);
	}
}
`,
	}),
	attendBwdQFast64: createWGSLFragment({
		name: 'attendBwdQFast64',
		source: /* wgsl */ `
var<workgroup> tileBwdQA64: array<vec4<f32>, 384>;
var<workgroup> tileBwdQB64: array<vec4<f32>, 384>;

fn readHead4Q64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Q64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn writeHead4Q64(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		state[base + col] = value.x; state[base + col + 1u] = value.y;
		state[base + col + 2u] = value.z; state[base + col + 3u] = value.w;
		return;
	}
	state[base + col] = value.x;
	if (col + 1u < width) { state[base + col + 1u] = value.y; }
	if (col + 2u < width) { state[base + col + 2u] = value.z; }
}

fn runAttendBwdQFast64(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let lanes = select(2u, 4u, shape.width > 32u);
	let rowsPerWg = 128u / lanes;
	let rowLocal = local / lanes;
	let laneD = local % lanes;
	let dBase = laneD * 16u;
	let vecsPerTok = lanes * 4u;
	let tileT = 384u / vecsPerTok;
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (numTiles - 1u - (rem / shape.heads)) * rowsPerWg;
	let r = qTile + rowLocal;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let daOff = shape.dAttended + rowGlobal * qWidth + h * shape.width;
	let dqOff = shape.dQueries + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale = bitcast<f32>(shape.scale);
	let log2e = 1.4426950408889634;
	let scale2 = scale * log2e;
	var lse2 = 0.0;
	var dVal = 0.0;
	var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
	var do0 = vec4<f32>(0.0); var do1 = vec4<f32>(0.0); var do2 = vec4<f32>(0.0); var do3 = vec4<f32>(0.0);
	if (live) {
		let item = rowGlobal * shape.heads + h;
		lse2 = state[shape.statsM + item] * log2e + log2(state[shape.statsL + item]);
		dVal = state[shape.statsD + item];
		q0 = readHead4Q64(qOff, dBase, shape.width) * scale2;
		q1 = readHead4Q64(qOff, dBase + 4u, shape.width) * scale2;
		q2 = readHead4Q64(qOff, dBase + 8u, shape.width) * scale2;
		q3 = readHead4Q64(qOff, dBase + 12u, shape.width) * scale2;
		do0 = readHead4Q64(daOff, dBase, shape.width);
		do1 = readHead4Q64(daOff, dBase + 4u, shape.width);
		do2 = readHead4Q64(daOff, dBase + 8u, shape.width);
		do3 = readHead4Q64(daOff, dBase + 12u, shape.width);
	}
	var dq0 = vec4<f32>(0.0); var dq1 = vec4<f32>(0.0); var dq2 = vec4<f32>(0.0); var dq3 = vec4<f32>(0.0);
	for (var uStart = 0u; uStart < tileLimit; uStart += tileT) {
		let reach = min(tileT, tileLimit - uStart);
		for (var s = 0u; s < 3u; s += 1u) {
			let slot = s * 128u + local;
			let lt = slot / vecsPerTok;
			let lv = slot % vecsPerTok;
			if (lt < reach) {
				let kvRow = kvBatchOff + (uStart + lt) * kvSpan + g * shape.width;
				tileBwdQA64[slot] = readLayerKV4Q64(shape.keys + kvRow, lv * 4u, shape.width);
				tileBwdQB64[slot] = readLayerKV4Q64(shape.values + kvRow, lv * 4u, shape.width);
			} else {
				tileBwdQA64[slot] = vec4<f32>(0.0);
				tileBwdQB64[slot] = vec4<f32>(0.0);
			}
		}
		workgroupBarrier();
		var t = 0u;
		for (; t + 2u <= reach; t += 2u) {
			let b0 = t * vecsPerTok + laneD * 4u;
			let b1 = b0 + vecsPerTok;
			let k00 = tileBwdQA64[b0]; let k01 = tileBwdQA64[b0 + 1u]; let k02 = tileBwdQA64[b0 + 2u]; let k03 = tileBwdQA64[b0 + 3u];
			let k10 = tileBwdQA64[b1]; let k11 = tileBwdQA64[b1 + 1u]; let k12 = tileBwdQA64[b1 + 2u]; let k13 = tileBwdQA64[b1 + 3u];
			let active0 = live && (uStart + t) < myPositions;
			let active1 = live && (uStart + t + 1u) < myPositions;
			var s0 = 0.0; var s1 = 0.0; var dp0 = 0.0; var dp1 = 0.0;
			if (active0) {
				s0 = dot(q0, k00) + dot(q1, k01) + dot(q2, k02) + dot(q3, k03);
				dp0 = dot(do0, tileBwdQB64[b0]) + dot(do1, tileBwdQB64[b0 + 1u]) + dot(do2, tileBwdQB64[b0 + 2u]) + dot(do3, tileBwdQB64[b0 + 3u]);
			}
			if (active1) {
				s1 = dot(q0, k10) + dot(q1, k11) + dot(q2, k12) + dot(q3, k13);
				dp1 = dot(do0, tileBwdQB64[b1]) + dot(do1, tileBwdQB64[b1 + 1u]) + dot(do2, tileBwdQB64[b1 + 2u]) + dot(do3, tileBwdQB64[b1 + 3u]);
			}
			let red = reduceD4Vec4(invocation, dispatch, vec4<f32>(s0, s1, dp0, dp1), lanes);
			if (active1) {
				let ds0 = exp2(red.x - lse2) * (red.z - dVal);
				let ds1 = exp2(red.y - lse2) * (red.w - dVal);
				dq0 = fma(vec4<f32>(ds0), k00, fma(vec4<f32>(ds1), k10, dq0));
				dq1 = fma(vec4<f32>(ds0), k01, fma(vec4<f32>(ds1), k11, dq1));
				dq2 = fma(vec4<f32>(ds0), k02, fma(vec4<f32>(ds1), k12, dq2));
				dq3 = fma(vec4<f32>(ds0), k03, fma(vec4<f32>(ds1), k13, dq3));
			} else if (active0) {
				let ds0 = exp2(red.x - lse2) * (red.z - dVal);
				dq0 = fma(vec4<f32>(ds0), k00, dq0);
				dq1 = fma(vec4<f32>(ds0), k01, dq1);
				dq2 = fma(vec4<f32>(ds0), k02, dq2);
				dq3 = fma(vec4<f32>(ds0), k03, dq3);
			}
		}
		for (; t < reach; t += 1u) {
			let b = t * vecsPerTok + laneD * 4u;
			let k0 = tileBwdQA64[b]; let k1 = tileBwdQA64[b + 1u]; let k2 = tileBwdQA64[b + 2u]; let k3 = tileBwdQA64[b + 3u];
			let active0 = live && (uStart + t) < myPositions;
			var s0 = 0.0; var dp0 = 0.0;
			if (active0) {
				s0 = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
				dp0 = dot(do0, tileBwdQB64[b]) + dot(do1, tileBwdQB64[b + 1u]) + dot(do2, tileBwdQB64[b + 2u]) + dot(do3, tileBwdQB64[b + 3u]);
			}
			let red = reduceD4Vec4(invocation, dispatch, vec4<f32>(s0, dp0, 0.0, 0.0), lanes);
			if (active0) {
				let ds0 = exp2(red.x - lse2) * (red.y - dVal);
				dq0 = fma(vec4<f32>(ds0), k0, dq0);
				dq1 = fma(vec4<f32>(ds0), k1, dq1);
				dq2 = fma(vec4<f32>(ds0), k2, dq2);
				dq3 = fma(vec4<f32>(ds0), k3, dq3);
			}
		}
		workgroupBarrier();
	}
	if (live) {
		writeHead4Q64(dqOff, dBase, shape.width, dq0 * scale);
		writeHead4Q64(dqOff, dBase + 4u, shape.width, dq1 * scale);
		writeHead4Q64(dqOff, dBase + 8u, shape.width, dq2 * scale);
		writeHead4Q64(dqOff, dBase + 12u, shape.width, dq3 * scale);
	}
}
`,
	}),
	attendBwdKVFast64: createWGSLFragment({
		name: 'attendBwdKVFast64',
		source: /* wgsl */ `
var<workgroup> tileKVA64: array<vec4<f32>, 384>;
var<workgroup> tileKVB64: array<vec4<f32>, 384>;
var<workgroup> sharedLse2KV64: array<f32, 48>;
var<workgroup> sharedDKV64: array<f32, 48>;

fn readHead4KV64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(state[base + col], state[base + col + 1u], state[base + col + 2u], state[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = state[base + col];
	if (col + 1u < width) { out.y = state[base + col + 1u]; }
	if (col + 2u < width) { out.z = state[base + col + 2u]; }
	return out;
}

fn readLayerKV4Fast64(base: u32, col: u32, width: u32) -> vec4<f32> {
	if (col >= width) { return vec4<f32>(0.0); }
	if (col + 3u < width) {
		return vec4<f32>(layerKV[base + col], layerKV[base + col + 1u], layerKV[base + col + 2u], layerKV[base + col + 3u]);
	}
	var out = vec4<f32>(0.0);
	out.x = layerKV[base + col];
	if (col + 1u < width) { out.y = layerKV[base + col + 1u]; }
	if (col + 2u < width) { out.z = layerKV[base + col + 2u]; }
	return out;
}

fn addHead4KV64(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) { return; }
	if (col + 3u < width) {
		layerGrad[base + col] += value.x; layerGrad[base + col + 1u] += value.y;
		layerGrad[base + col + 2u] += value.z; layerGrad[base + col + 3u] += value.w;
		return;
	}
	layerGrad[base + col] += value.x;
	if (col + 1u < width) { layerGrad[base + col + 1u] += value.y; }
	if (col + 2u < width) { layerGrad[base + col + 2u] += value.z; }
}

fn runAttendBwdKVFast64(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let segEnd = min(shape.totalLen, shape.startPos + shape.count);
	let lanes = select(2u, 4u, shape.width > 32u);
	let rowsPerWg = 128u / lanes;
	let rowLocal = local / lanes;
	let laneD = local % lanes;
	let dBase = laneD * 16u;
	let vecsPerTok = lanes * 4u;
	let tileT = 384u / vecsPerTok;
	let numTiles = (segEnd + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.groups;
	if (wg >= perBatch * batchCount) { return; }
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let g = rem % shape.groups;
	let kTile = (rem / shape.groups) * rowsPerWg;
	let u = kTile + rowLocal;
	let live = u < segEnd;
	let kvGlobal = batchIdx * shape.totalLen + u;
	let qRowBase = batchIdx * shape.count;
	let rTileStart = select(0u, kTile - shape.startPos, kTile > shape.startPos);
	let ratio = shape.heads / shape.groups;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kOff = shape.keys + kvGlobal * kvSpan + g * shape.width;
	let vOff = shape.values + kvGlobal * kvSpan + g * shape.width;
	let dkOff = shape.dKeys + kvGlobal * kvSpan + g * shape.width;
	let dvOff = shape.dValues + kvGlobal * kvSpan + g * shape.width;
	let scale = bitcast<f32>(shape.scale);
	let log2e = 1.4426950408889634;
	let scale2 = scale * log2e;
	var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0); var k2 = vec4<f32>(0.0); var k3 = vec4<f32>(0.0);
	var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
	if (live) {
		k0 = readLayerKV4Fast64(kOff, dBase, shape.width) * scale2;
		k1 = readLayerKV4Fast64(kOff, dBase + 4u, shape.width) * scale2;
		k2 = readLayerKV4Fast64(kOff, dBase + 8u, shape.width) * scale2;
		k3 = readLayerKV4Fast64(kOff, dBase + 12u, shape.width) * scale2;
		v0 = readLayerKV4Fast64(vOff, dBase, shape.width);
		v1 = readLayerKV4Fast64(vOff, dBase + 4u, shape.width);
		v2 = readLayerKV4Fast64(vOff, dBase + 8u, shape.width);
		v3 = readLayerKV4Fast64(vOff, dBase + 12u, shape.width);
	}
	var dk0 = vec4<f32>(0.0); var dk1 = vec4<f32>(0.0); var dk2 = vec4<f32>(0.0); var dk3 = vec4<f32>(0.0);
	var dv0 = vec4<f32>(0.0); var dv1 = vec4<f32>(0.0); var dv2 = vec4<f32>(0.0); var dv3 = vec4<f32>(0.0);
	for (var hOff = 0u; hOff < ratio; hOff += 1u) {
		let h = g * ratio + hOff;
		for (var rStart = rTileStart; rStart < shape.count; rStart += tileT) {
			let reach = min(tileT, shape.count - rStart);
			if (local < reach) {
				let idx = (qRowBase + rStart + local) * shape.heads + h;
				sharedLse2KV64[local] = state[shape.statsM + idx] * log2e + log2(state[shape.statsL + idx]);
				sharedDKV64[local] = state[shape.statsD + idx];
			}
			for (var s = 0u; s < 3u; s += 1u) {
				let slot = s * 128u + local;
				let lt = slot / vecsPerTok;
				let lv = slot % vecsPerTok;
				if (lt < reach) {
					let qb = (qRowBase + rStart + lt) * qWidth + h * shape.width;
					tileKVA64[slot] = readHead4KV64(shape.queries + qb, lv * 4u, shape.width);
					tileKVB64[slot] = readHead4KV64(shape.dAttended + qb, lv * 4u, shape.width);
				} else {
					tileKVA64[slot] = vec4<f32>(0.0);
					tileKVB64[slot] = vec4<f32>(0.0);
				}
			}
			workgroupBarrier();
			let absRStart = shape.startPos + rStart;
			var t = 0u;
			for (; t + 2u <= reach; t += 2u) {
				let b0 = t * vecsPerTok + laneD * 4u;
				let b1 = b0 + vecsPerTok;
				let q00 = tileKVA64[b0]; let q01 = tileKVA64[b0 + 1u]; let q02 = tileKVA64[b0 + 2u]; let q03 = tileKVA64[b0 + 3u];
				let q10 = tileKVA64[b1]; let q11 = tileKVA64[b1 + 1u]; let q12 = tileKVA64[b1 + 2u]; let q13 = tileKVA64[b1 + 3u];
				let active0 = live && u <= absRStart + t;
				let active1 = live && u <= absRStart + t + 1u;
				var s0 = 0.0; var s1 = 0.0; var dp0 = 0.0; var dp1 = 0.0;
				if (active0) {
					s0 = dot(q00, k0) + dot(q01, k1) + dot(q02, k2) + dot(q03, k3);
					dp0 = dot(tileKVB64[b0], v0) + dot(tileKVB64[b0 + 1u], v1) + dot(tileKVB64[b0 + 2u], v2) + dot(tileKVB64[b0 + 3u], v3);
				}
				if (active1) {
					s1 = dot(q10, k0) + dot(q11, k1) + dot(q12, k2) + dot(q13, k3);
					dp1 = dot(tileKVB64[b1], v0) + dot(tileKVB64[b1 + 1u], v1) + dot(tileKVB64[b1 + 2u], v2) + dot(tileKVB64[b1 + 3u], v3);
				}
				let red = reduceD4Vec4(invocation, dispatch, vec4<f32>(s0, s1, dp0, dp1), lanes);
				if (active0) {
					let p0 = exp2(red.x - sharedLse2KV64[t]);
					let p1 = exp2(red.y - sharedLse2KV64[t + 1u]);
					let ds0 = p0 * (red.z - sharedDKV64[t]);
					let ds1 = p1 * (red.w - sharedDKV64[t + 1u]);
					dv0 = fma(vec4<f32>(p0), tileKVB64[b0], fma(vec4<f32>(p1), tileKVB64[b1], dv0));
					dv1 = fma(vec4<f32>(p0), tileKVB64[b0 + 1u], fma(vec4<f32>(p1), tileKVB64[b1 + 1u], dv1));
					dv2 = fma(vec4<f32>(p0), tileKVB64[b0 + 2u], fma(vec4<f32>(p1), tileKVB64[b1 + 2u], dv2));
					dv3 = fma(vec4<f32>(p0), tileKVB64[b0 + 3u], fma(vec4<f32>(p1), tileKVB64[b1 + 3u], dv3));
					dk0 = fma(vec4<f32>(ds0), q00, fma(vec4<f32>(ds1), q10, dk0));
					dk1 = fma(vec4<f32>(ds0), q01, fma(vec4<f32>(ds1), q11, dk1));
					dk2 = fma(vec4<f32>(ds0), q02, fma(vec4<f32>(ds1), q12, dk2));
					dk3 = fma(vec4<f32>(ds0), q03, fma(vec4<f32>(ds1), q13, dk3));
				} else if (active1) {
					let p1 = exp2(red.y - sharedLse2KV64[t + 1u]);
					let ds1 = p1 * (red.w - sharedDKV64[t + 1u]);
					dv0 = fma(vec4<f32>(p1), tileKVB64[b1], dv0);
					dv1 = fma(vec4<f32>(p1), tileKVB64[b1 + 1u], dv1);
					dv2 = fma(vec4<f32>(p1), tileKVB64[b1 + 2u], dv2);
					dv3 = fma(vec4<f32>(p1), tileKVB64[b1 + 3u], dv3);
					dk0 = fma(vec4<f32>(ds1), q10, dk0);
					dk1 = fma(vec4<f32>(ds1), q11, dk1);
					dk2 = fma(vec4<f32>(ds1), q12, dk2);
					dk3 = fma(vec4<f32>(ds1), q13, dk3);
				}
			}
			for (; t < reach; t += 1u) {
				let b = t * vecsPerTok + laneD * 4u;
				let q0 = tileKVA64[b]; let q1 = tileKVA64[b + 1u]; let q2 = tileKVA64[b + 2u]; let q3 = tileKVA64[b + 3u];
				let active0 = live && u <= absRStart + t;
				var s0 = 0.0; var dp0 = 0.0;
				if (active0) {
					s0 = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
					dp0 = dot(tileKVB64[b], v0) + dot(tileKVB64[b + 1u], v1) + dot(tileKVB64[b + 2u], v2) + dot(tileKVB64[b + 3u], v3);
				}
				let red = reduceD4Vec4(invocation, dispatch, vec4<f32>(s0, dp0, 0.0, 0.0), lanes);
				if (active0) {
					let p0 = exp2(red.x - sharedLse2KV64[t]);
					let ds0 = p0 * (red.y - sharedDKV64[t]);
					dv0 = fma(vec4<f32>(p0), tileKVB64[b], dv0);
					dv1 = fma(vec4<f32>(p0), tileKVB64[b + 1u], dv1);
					dv2 = fma(vec4<f32>(p0), tileKVB64[b + 2u], dv2);
					dv3 = fma(vec4<f32>(p0), tileKVB64[b + 3u], dv3);
					dk0 = fma(vec4<f32>(ds0), q0, dk0);
					dk1 = fma(vec4<f32>(ds0), q1, dk1);
					dk2 = fma(vec4<f32>(ds0), q2, dk2);
					dk3 = fma(vec4<f32>(ds0), q3, dk3);
				}
			}
			workgroupBarrier();
		}
	}
	if (live) {
		addHead4KV64(dkOff, dBase, shape.width, dk0 * scale);
		addHead4KV64(dkOff, dBase + 4u, shape.width, dk1 * scale);
		addHead4KV64(dkOff, dBase + 8u, shape.width, dk2 * scale);
		addHead4KV64(dkOff, dBase + 12u, shape.width, dk3 * scale);
		addHead4KV64(dvOff, dBase, shape.width, dv0);
		addHead4KV64(dvOff, dBase + 4u, shape.width, dv1);
		addHead4KV64(dvOff, dBase + 8u, shape.width, dv2);
		addHead4KV64(dvOff, dBase + 12u, shape.width, dv3);
	}
}
`,
	}),
})

/**
 * Maps each backward and loss WGSL module, then each entry, to the `@orkestrel/wgsl` program that
 * runs it: 60 programs across 24 modules.
 *
 * @remarks
 * Every program names its entry `main`, sizes it 64 invocations (except 128 on `attendBwd.fwdStatsFast`,
 * `attendBwd.fwdStatsFast64`, `attendBwd.bwdQFast`, `attendBwd.bwdQFast64`, and `attendBwd.bwdKVFast64`,
 * and 256 on `wideMultiply`, `wideMultiplyQ8_0`, `tallMultiply`, `tallTranspose`, `tallTransposeQ8_0`,
 * and `wideOuter`), takes its program name from its module and entry, such as `lossStrip.stats`, and
 * reads its uniform as `shape` over the `BACKWARD_SHAPES` struct of its module. It binds its slots
 * in each module's slot declaration order. `lossStrip` (`stats`, `grad`, `finalize`) and `lossCache`
 * (`stats`, `grad`, which adds the `f32` readout `cache` slot) take their maximum from `WGSL_PEAK`
 * and their sum from `BACKWARD_FRAGMENTS.treeSum`, never `WGSL_SUM`. `finalize` links `treeSum`
 * alone, as it takes no workgroup index and no maximum. `attendBwd` (`fwdStats`, `fwdStatsFast`,
 * `fwdStatsFast64`, `prepDelta`, `bwdQ`, `bwdQFast`, `bwdQFast64`, `bwdKV`, `bwdKVFast`, `bwdKVFast64`)
 * links `BACKWARD_FRAGMENTS.attendBwd` on baseline `fwdStats`/`bwdQ`/`bwdKV` paths, `treeSum` on
 * `prepDelta`, and `attendReduce` on `fwdStats`, `bwdQ`, and `bwdKV`, while the fast `head <= 16` paths link `attendFwdFast`,
 * `attendBwdQFast`, and `attendBwdKVFast` and the fast `16 < head <= 64` paths link `attendBwdReduce64`
 * with `attendFwdFast64`, `attendBwdQFast64`, and `attendBwdKVFast64`. `normBwd` and `unitBwd` link
 * `WGSL_SUM`. `deltaRecurBwd` runs 15 entries over one struct and links `WGSL_SUM` on
 * `wyBwdLogSuffix` alone, the only entry that sums across the workgroup. `deltaDecayBwd` links
 * `WGSL_MATH`. `scatterEmb` binds its state read-only. `mixtureBwd` binds its state as words and
 * its gradient slab second, links `BACKWARD_FRAGMENTS.mixtureBwd` for `readFloat`, and links
 * `WGSL_SUM` on `combine` alone. `skinnyMultiply` and `skinnyTranspose` bind `F32` state and `u32`
 * weights, read each weight through `FORWARD_FRAGMENTS.readerF32`, and run one workgroup per token
 * row: each invocation accumulates up to 16 short-axis sums over its stride of the long axis,
 * writes them to a 1024-entry workgroup array, and after one `workgroupBarrier` sums the 64
 * partials of its own short-axis index in fixed order. `wideMultiply` (`128×64×16`),
 * `wideMultiplyQ8_0` (`128×64×32`), `tallMultiply` (`64×128×16`), `tallTranspose` (`64×128×16`),
 * `tallTransposeQ8_0` (`64×128×32`), and `wideOuter` (`64×128×16`) run 256-invocation
 * workgroups outside strict mode without depending on `subgroups` or `f16`.
 *
 * @example
 * ```ts
 * BACKWARD_PROGRAMS.lossStrip.finalize.name // 'lossStrip.finalize'
 * ```
 */
export const BACKWARD_PROGRAMS: {
	readonly [P in BackwardPassProgram]: Readonly<Record<BackwardEntryMap[P], WGSLProgram>>
} = Object.freeze({
	lossStrip: Object.freeze({
		stats: createWGSLProgram({
			name: 'lossStrip.stats',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.rows;
	let rowOff = shape.logits + row * shape.width;
	var stripMax = -3.4028234663852886e38;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			stripMax = max(stripMax, state[rowOff + c]);
		}
	}
	let peak = peakPartials(invocation, stripMax);
	let statOff = shape.stats + row * 3u;
	var prevMax = -3.4028234663852886e38;
	var prevSum = 0.0;
	if (live && shape.firstStrip == 0u) {
		prevMax = accum[statOff];
		prevSum = accum[statOff + 1u];
	}
	let newMax = max(peak, prevMax);
	var sum = 0.0;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			sum = sum + exp(state[rowOff + c] - newMax);
		}
	}
	let stripSum = sumTree(invocation, dispatch, sum);
	if (live && local == 0u) {
		var rescaled = prevSum;
		if (prevSum > 0.0 && newMax > prevMax) {
			rescaled = prevSum * exp(prevMax - newMax);
		}
		accum[statOff] = newMax;
		accum[statOff + 1u] = rescaled + stripSum;
		let targetId = tokens[shape.targets + row];
		if (targetId >= shape.v0 && targetId < shape.v0 + shape.width) {
			accum[statOff + 2u] = state[rowOff + (targetId - shape.v0)];
		} else if (shape.firstStrip == 1u) {
			accum[statOff + 2u] = 0.0;
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				accum: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.lossStrip },
			uses: [WGSL_PLACE, WGSL_PEAK, BACKWARD_FRAGMENTS.treeSum],
		}),
		grad: createWGSLProgram({
			name: 'lossStrip.grad',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let idx = readPlace(dispatch) * 64u + local;
	let row = idx / shape.width;
	if (row >= shape.rows) {
		return;
	}
	let col = idx % shape.width;
	let at = shape.logits + row * shape.width + col;
	let gScale = select(
		bitcast<f32>(shape.gradScale),
		accum[shape.gradScales + row],
		shape.weighted == 1u,
	);
	if (gScale == 0.0) {
		state[at] = 0.0;
		return;
	}
	let statOff = shape.stats + row * 3u;
	let maxVal = accum[statOff];
	let sumExp = accum[statOff + 1u];
	let logZ = maxVal + log(sumExp);
	let prob = exp(state[at] - logZ);
	let targetId = tokens[shape.targets + row];
	let indicator = select(0.0, 1.0, shape.v0 + col == targetId);
	state[at] = gScale * (prob - indicator);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				accum: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.lossStrip },
			uses: [WGSL_PLACE, WGSL_PEAK, BACKWARD_FRAGMENTS.treeSum],
		}),
		finalize: createWGSLProgram({
			name: 'lossStrip.finalize',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	var lossAcc = emptyCompensatedSum();
	for (var row = local; row < shape.rows; row += 64u) {
		let statOff = shape.stats + row * 3u;
		let lp = accum[statOff + 2u] - (accum[statOff] + log(accum[statOff + 1u]));
		accum[shape.logprobs + row] = lp;
		if (shape.weighted == 1u) {
			let lw = accum[shape.lossWeights + row];
			if (lw != 0.0) {
				lossAcc = pushCompensatedSum(lossAcc, lw * (-lp));
			}
		} else {
			lossAcc = pushCompensatedSum(lossAcc, -lp);
		}
	}
	let totalSum = sumTree(invocation, dispatch, lossAcc.sum);
	let totalErr = sumTree(invocation, dispatch, lossAcc.error);
	if (local == 0u) {
		accum[shape.scalars] = accum[shape.scalars] + (totalSum + totalErr);
	}
	if (shape.rows == 0xffffffffu) {
		accum[0] = state[0] + f32(tokens[0]);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				accum: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.lossStrip },
			uses: [WGSL_COMPENSATED, BACKWARD_FRAGMENTS.treeSum],
		}),
	}),
	lossCache: Object.freeze({
		stats: createWGSLProgram({
			name: 'lossCache.stats',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.rows;
	let rowOff = shape.logits + row * shape.width;
	var stripMax = -3.4028234663852886e38;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			stripMax = max(stripMax, state[rowOff + c]);
		}
	}
	let peak = peakPartials(invocation, stripMax);
	let statOff = shape.stats + row * 3u;
	var prevMax = -3.4028234663852886e38;
	var prevSum = 0.0;
	if (live && shape.firstStrip == 0u) {
		prevMax = accum[statOff];
		prevSum = accum[statOff + 1u];
	}
	let newMax = max(peak, prevMax);
	let cacheBase = row * shape.cacheStride + shape.v0;
	var sum = 0.0;
	if (live) {
		for (var col = local; col < shape.width; col += 64u) {
			let z = state[rowOff + col];
			let e = exp(z - peak);
			sum = sum + e;
			cache[cacheBase + col] = e;
		}
	}
	let stripSum = sumTree(invocation, dispatch, sum);
	if (live && local == 0u) {
		var rescaled = prevSum;
		if (prevSum > 0.0 && newMax > prevMax) {
			rescaled = prevSum * exp(prevMax - newMax);
		}
		var scaledStrip = stripSum;
		if (newMax > peak) {
			scaledStrip = stripSum * exp(peak - newMax);
		}
		accum[statOff] = newMax;
		accum[statOff + 1u] = rescaled + scaledStrip;
		let targetId = tokens[shape.targets + row];
		if (targetId >= shape.v0 && targetId < shape.v0 + shape.width) {
			accum[statOff + 2u] = state[rowOff + (targetId - shape.v0)];
		} else if (shape.firstStrip == 1u) {
			accum[statOff + 2u] = 0.0;
		}
		accum[shape.peaks + row * shape.numStrips + shape.stripIndex] = peak;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				accum: { access: 'read_write', element: 'f32' },
				cache: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.lossCache },
			uses: [WGSL_PLACE, WGSL_PEAK, BACKWARD_FRAGMENTS.treeSum],
		}),
		grad: createWGSLProgram({
			name: 'lossCache.grad',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let idx = readPlace(dispatch) * 64u + local;
	let row = idx / shape.width;
	if (row >= shape.rows) {
		return;
	}
	let col = idx % shape.width;
	let base = shape.logits + row * shape.width + col;
	let gScale = select(
		bitcast<f32>(shape.gradScale),
		accum[shape.gradScales + row],
		shape.weighted == 1u,
	);
	if (gScale == 0.0) {
		state[base] = 0.0;
		return;
	}
	let statOff = shape.stats + row * 3u;
	let logZ = accum[statOff] + log(accum[statOff + 1u]);
	let peak = accum[shape.peaks + row * shape.numStrips + shape.stripIndex];
	let factor = exp(peak - logZ);
	let targetId = tokens[shape.targets + row];
	let rel = cache[row * shape.cacheStride + shape.v0 + col];
	let ind = select(0.0, 1.0, shape.v0 + col == targetId);
	state[base] = gScale * (rel * factor - ind);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				accum: { access: 'read_write', element: 'f32' },
				cache: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.lossCache },
			uses: [WGSL_PLACE, WGSL_PEAK, BACKWARD_FRAGMENTS.treeSum],
		}),
	}),
	normBwd: Object.freeze({
		dx: createWGSLProgram({
			name: 'normBwd.dx',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.rows;
	let xBase = shape.xOffset + row * shape.width;
	let dyBase = shape.dyOffset + row * shape.width;
	let dxBase = shape.dxOffset + row * shape.width;
	var sq = 0.0;
	var dot = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let xv = state[xBase + lane];
			let dyv = state[dyBase + lane];
			let gv = bitcast<f32>(gain[shape.gainOffset + lane]);
			sq = sq + xv * xv;
			dot = dot + gv * dyv * xv;
		}
	}
	let sqSum = sumPartials(invocation, sq);
	let dotSum = sumPartials(invocation, dot);
	let scale = computeNormalizationScale(sqSum, f32(shape.width), bitcast<f32>(shape.epsilon));
	let coeff = (scale * scale / f32(shape.width)) * dotSum;
	if (live) {
		if (local == 0u) {
			state[shape.scalesOffset + row] = scale;
		}
		if (shape.accumulateDx == 1u) {
			for (var lane = local; lane < shape.width; lane += 64u) {
				let xv = state[xBase + lane];
				let dyv = state[dyBase + lane];
				let gv = bitcast<f32>(gain[shape.gainOffset + lane]);
				let val = computeNormalizationGradient(gv * dyv, xv, scale, coeff);
				let dst = dxBase + lane;
				state[dst] = state[dst] + val;
			}
		} else {
			for (var lane = local; lane < shape.width; lane += 64u) {
				let xv = state[xBase + lane];
				let dyv = state[dyBase + lane];
				let gv = bitcast<f32>(gain[shape.gainOffset + lane]);
				state[dxBase + lane] = computeNormalizationGradient(gv * dyv, xv, scale, coeff);
			}
		}
	}
	if (shape.rows == 0xffffffffu) {
		dGain[0] = dGain[0];
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				gain: { access: 'read', element: 'u32' },
				dGain: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.normBwd },
			uses: [WGSL_PLACE, WGSL_SUM, WGSL_NORMALIZATION],
		}),
		dgain: createWGSLProgram({
			name: 'normBwd.dgain',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let mode = shape.epsilon;
	let placeLane = readPlace(dispatch) * 64u + local;
	let gridLane = dispatch.workgroup_id.x * 64u + local;
	let lane = select(placeLane, gridLane, mode == 1u);
	if (lane >= shape.width) {
		return;
	}
	if (mode == 1u) {
		let chunks = max(1u, shape.accumulateDx);
		let chunkIdx = dispatch.workgroup_id.y;
		let rowsPerChunk = (shape.rows + chunks - 1u) / chunks;
		let rowStart = chunkIdx * rowsPerChunk;
		let rowEnd = min(shape.rows, rowStart + rowsPerChunk);
		var acc = 0.0;
		for (var row = rowStart; row < rowEnd; row += 1u) {
			let scale = state[shape.scalesOffset + row];
			let xv = state[shape.xOffset + row * shape.width + lane];
			let dyv = state[shape.dyOffset + row * shape.width + lane];
			acc = acc + dyv * xv * scale;
		}
		state[shape.dxOffset + chunkIdx * shape.width + lane] = acc;
		return;
	}
	var acc = 0.0;
	if (mode == 2u) {
		let chunks = max(1u, shape.accumulateDx);
		for (var c = 0u; c < chunks; c += 1u) {
			acc = acc + state[shape.dxOffset + c * shape.width + lane];
		}
	} else {
		for (var row = 0u; row < shape.rows; row += 1u) {
			let scale = state[shape.scalesOffset + row];
			let xv = state[shape.xOffset + row * shape.width + lane];
			let dyv = state[shape.dyOffset + row * shape.width + lane];
			acc = acc + dyv * xv * scale;
		}
	}
	let dst = shape.dGainOffset + lane;
	dGain[dst] = dGain[dst] + acc;
	if (shape.rows == 0xffffffffu) {
		dGain[dst] = dGain[dst] + bitcast<f32>(gain[0]);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				gain: { access: 'read', element: 'u32' },
				dGain: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.normBwd },
			uses: [WGSL_PLACE, WGSL_SUM],
		}),
	}),
	swigluBwd: Object.freeze({
		main: createWGSLProgram({
			name: 'swigluBwd.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let idx = readPlace(dispatch) * 64u + local;
	if (idx >= shape.count * shape.width) {
		return;
	}
	let tok = idx / shape.width;
	let lane = idx % shape.width;
	let src = shape.gated + tok * 2u * shape.width + lane;
	let g = state[src];
	let u = state[src + shape.width];
	let grad = state[shape.dy + idx];
	let sig = 1.0 / (1.0 + exp(-g));
	let dst = shape.dGated + tok * 2u * shape.width + lane;
	state[dst] = grad * u * sig * (1.0 + g * (1.0 - sig));
	state[dst + shape.width] = grad * g * sig;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.swigluBwd },
			uses: [WGSL_PLACE],
		}),
		fast: createWGSLProgram({
			name: 'swigluBwd.fast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let idx4 = readPlace(dispatch) * 64u + local;
	let vecsPerRow = shape.width / 4u;
	if (idx4 >= shape.count * vecsPerRow) {
		return;
	}
	let tok = idx4 / vecsPerRow;
	let vecCol = (idx4 % vecsPerRow) * 4u;
	let src = shape.gated + tok * 2u * shape.width + vecCol;
	let g = vec4<f32>(state[src], state[src + 1u], state[src + 2u], state[src + 3u]);
	let u = vec4<f32>(
		state[src + shape.width],
		state[src + shape.width + 1u],
		state[src + shape.width + 2u],
		state[src + shape.width + 3u],
	);
	let dOff = shape.dy + tok * shape.width + vecCol;
	let grad = vec4<f32>(state[dOff], state[dOff + 1u], state[dOff + 2u], state[dOff + 3u]);
	let eNegAbs = exp(-abs(g));
	let denom = vec4<f32>(1.0) + eNegAbs;
	let pos = g >= vec4<f32>(0.0);
	let sig = select(eNegAbs / denom, vec4<f32>(1.0) / denom, pos);
	let oneMinusSig = select(vec4<f32>(1.0) / denom, eNegAbs / denom, pos);
	let dGate = grad * u * sig * (vec4<f32>(1.0) + g * oneMinusSig);
	let dUp = grad * g * sig;
	let dst = shape.dGated + tok * 2u * shape.width + vecCol;
	state[dst] = dGate.x;
	state[dst + 1u] = dGate.y;
	state[dst + 2u] = dGate.z;
	state[dst + 3u] = dGate.w;
	let upDst = dst + shape.width;
	state[upDst] = dUp.x;
	state[upDst + 1u] = dUp.y;
	state[upDst + 2u] = dUp.z;
	state[upDst + 3u] = dUp.w;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.swigluBwd },
			uses: [WGSL_PLACE],
		}),
	}),
	gateFast: Object.freeze({
		main: createWGSLProgram({
			name: 'gateFast.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx4 = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let vecsPerRow = shape.width / 4u;
	if (idx4 >= shape.count * vecsPerRow) {
		return;
	}
	let tok = idx4 / vecsPerRow;
	let vecCol = (idx4 % vecsPerRow) * 4u;
	let row = shape.source + tok * 2u * shape.width + vecCol;
	let lead = vec4<f32>(state[row], state[row + 1u], state[row + 2u], state[row + 3u]);
	let up = vec4<f32>(
		state[row + shape.width],
		state[row + shape.width + 1u],
		state[row + shape.width + 2u],
		state[row + shape.width + 3u],
	);
	let out = vec4<f32>(
		computeSwiglu(lead.x, up.x),
		computeSwiglu(lead.y, up.y),
		computeSwiglu(lead.z, up.z),
		computeSwiglu(lead.w, up.w),
	);
	let dst = shape.destination + tok * shape.width + vecCol;
	state[dst] = out.x;
	state[dst + 1u] = out.y;
	state[dst + 2u] = out.z;
	state[dst + 3u] = out.w;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.gateFast },
			uses: [WGSL_PLACE, WGSL_ACTIVATION],
		}),
	}),
	gateBwd: Object.freeze({
		main: createWGSLProgram({
			name: 'gateBwd.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let width = shape.queries * shape.head;
	let idx = readPlace(dispatch) * 64u + local;
	if (idx >= shape.count * width) {
		return;
	}
	let tok = idx / width;
	let rem = idx % width;
	let h = rem / shape.head;
	let lane = rem % shape.head;
	let a = state[shape.attended + idx];
	let g = state[shape.rawGate + tok * shape.rawStride + h * 2u * shape.head + shape.head + lane];
	let dyv = state[shape.dy + idx];
	let sig = 1.0 / (1.0 + exp(-g));
	state[shape.dAttended + idx] = dyv * sig;
	state[shape.dGate + idx] = dyv * a * sig * (1.0 - sig);
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.gateBwd },
			uses: [WGSL_PLACE],
		}),
	}),
	rotateBatch: Object.freeze({
		main: createWGSLProgram({
			name: 'rotateBatch.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let perToken = shape.heads * shape.pairs;
	let perBatch = shape.count * perToken;
	if (index >= shape.batchCount * perBatch) {
		return;
	}
	let b = index / perBatch;
	let remB = index % perBatch;
	let token = remB / perToken;
	let rest = remB % perToken;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + b * shape.batchStride + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine - second * sine;
	state[partner] = second * cosine + first * sine;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.rotateBatch },
			uses: [WGSL_PLACE],
		}),
		inverse: createWGSLProgram({
			name: 'rotateBatch.inverse',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let perToken = shape.heads * shape.pairs;
	let perBatch = shape.count * perToken;
	if (index >= shape.batchCount * perBatch) {
		return;
	}
	let b = index / perBatch;
	let remB = index % perBatch;
	let token = remB / perToken;
	let rest = remB % perToken;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + b * shape.batchStride + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine + second * sine;
	state[partner] = second * cosine - first * sine;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				table: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.rotateBatch },
			uses: [WGSL_PLACE],
		}),
	}),
	attendBwd: Object.freeze({
		fwdStats: createWGSLProgram({
			name: 'attendBwd.fwdStats',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let useDPar = shape.width > 16u && shape.width <= 256u;
	let lanes = select(select(select(16u, 8u, shape.width <= 128u), 4u, shape.width <= 64u), 2u, shape.width <= 32u);
	let rowsPerWg = select(64u, 64u / lanes, useDPar);
	let rowLocal = select(local, local / lanes, useDPar);
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) {
		return;
	}
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (rem / shape.heads) * rowsPerWg;
	let r = qTile + rowLocal;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let outOff = shape.attended + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale = bitcast<f32>(shape.scale);
	var mPrev = -3.4028234663852886e38;
	var lPrev = 0.0;

	if (shape.width <= 16u) {
		let scale2 = scale * 1.4426950408889634;
		var q0 = vec4<f32>(0.0);
		var q1 = vec4<f32>(0.0);
		var q2 = vec4<f32>(0.0);
		var q3 = vec4<f32>(0.0);
		if (live) {
			q0 = readHead4(qOff, 0u, shape.width) * scale2;
			q1 = readHead4(qOff, 4u, shape.width) * scale2;
			q2 = readHead4(qOff, 8u, shape.width) * scale2;
			q3 = readHead4(qOff, 12u, shape.width) * scale2;
		}
		var o0 = vec4<f32>(0.0);
		var o1 = vec4<f32>(0.0);
		var o2 = vec4<f32>(0.0);
		var o3 = vec4<f32>(0.0);

		let t0 = local / 4u;
		let c0 = (local % 4u) * 4u;
		let slot1 = local + 64u;
		let t1 = t0 + 16u;
		let slot2 = local + 128u;
		let t2 = t0 + 32u;
		let slot3 = local + 192u;
		let t3 = t0 + 48u;

		for (var uStart = 0u; uStart < tileLimit; uStart += 64u) {
			let reach = min(64u, tileLimit - uStart);
			if (t0 < reach) {
				let kvRow = kvBatchOff + (uStart + t0) * kvSpan + g * shape.width;
				tileA[local] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[local] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[local] = vec4<f32>(0.0);
				tileB[local] = vec4<f32>(0.0);
			}
			if (t1 < reach) {
				let kvRow = kvBatchOff + (uStart + t1) * kvSpan + g * shape.width;
				tileA[slot1] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot1] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot1] = vec4<f32>(0.0);
				tileB[slot1] = vec4<f32>(0.0);
			}
			if (t2 < reach) {
				let kvRow = kvBatchOff + (uStart + t2) * kvSpan + g * shape.width;
				tileA[slot2] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot2] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot2] = vec4<f32>(0.0);
				tileB[slot2] = vec4<f32>(0.0);
			}
			if (t3 < reach) {
				let kvRow = kvBatchOff + (uStart + t3) * kvSpan + g * shape.width;
				tileA[slot3] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot3] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot3] = vec4<f32>(0.0);
				tileB[slot3] = vec4<f32>(0.0);
			}
			workgroupBarrier();

			if (live && uStart < myPositions) {
				let validEnd = min(reach, myPositions - uStart);
				for (var sub = 0u; sub < validEnd; sub += 4u) {
					let b = sub * 4u;
					if (sub + 4u <= validEnd) {
						let s0 = dot(q0, tileA[b]) + dot(q1, tileA[b + 1u]) + dot(q2, tileA[b + 2u]) + dot(q3, tileA[b + 3u]);
						let s1 = dot(q0, tileA[b + 4u]) + dot(q1, tileA[b + 5u]) + dot(q2, tileA[b + 6u]) + dot(q3, tileA[b + 7u]);
						let s2 = dot(q0, tileA[b + 8u]) + dot(q1, tileA[b + 9u]) + dot(q2, tileA[b + 10u]) + dot(q3, tileA[b + 11u]);
						let s3 = dot(q0, tileA[b + 12u]) + dot(q1, tileA[b + 13u]) + dot(q2, tileA[b + 14u]) + dot(q3, tileA[b + 15u]);
						let mBlk = max(max(s0, s1), max(s2, s3));
						var mNew = mPrev;
						if (mBlk > mPrev || (uStart == 0u && sub == 0u)) {
							mNew = mBlk;
							let alpha = select(exp2(mPrev - mNew), 0.0, uStart == 0u && sub == 0u);
							o0 = o0 * alpha;
							o1 = o1 * alpha;
							o2 = o2 * alpha;
							o3 = o3 * alpha;
							lPrev = lPrev * alpha;
							mPrev = mNew;
						}
						let p0 = exp2(s0 - mNew);
						let p1 = exp2(s1 - mNew);
						let p2 = exp2(s2 - mNew);
						let p3 = exp2(s3 - mNew);
						lPrev = lPrev + p0 + p1 + p2 + p3;
						o0 = o0 + p0 * tileB[b] + p1 * tileB[b + 4u] + p2 * tileB[b + 8u] + p3 * tileB[b + 12u];
						o1 = o1 + p0 * tileB[b + 1u] + p1 * tileB[b + 5u] + p2 * tileB[b + 9u] + p3 * tileB[b + 13u];
						o2 = o2 + p0 * tileB[b + 2u] + p1 * tileB[b + 6u] + p2 * tileB[b + 10u] + p3 * tileB[b + 14u];
						o3 = o3 + p0 * tileB[b + 3u] + p1 * tileB[b + 7u] + p2 * tileB[b + 11u] + p3 * tileB[b + 15u];
					} else {
						let rem = validEnd - sub;
						let s0 = dot(q0, tileA[b]) + dot(q1, tileA[b + 1u]) + dot(q2, tileA[b + 2u]) + dot(q3, tileA[b + 3u]);
						var s1 = -3.4028234663852886e38;
						var s2 = -3.4028234663852886e38;
						if (rem >= 2u) {
							s1 = dot(q0, tileA[b + 4u]) + dot(q1, tileA[b + 5u]) + dot(q2, tileA[b + 6u]) + dot(q3, tileA[b + 7u]);
						}
						if (rem >= 3u) {
							s2 = dot(q0, tileA[b + 8u]) + dot(q1, tileA[b + 9u]) + dot(q2, tileA[b + 10u]) + dot(q3, tileA[b + 11u]);
						}
						let mBlk = max(s0, max(s1, s2));
						let mNew = max(mPrev, mBlk);
						let alpha = select(exp2(mPrev - mNew), 0.0, uStart == 0u && sub == 0u);
						let p0 = exp2(s0 - mNew);
						var p1 = 0.0;
						var p2 = 0.0;
						o0 = o0 * alpha + p0 * tileB[b];
						o1 = o1 * alpha + p0 * tileB[b + 1u];
						o2 = o2 * alpha + p0 * tileB[b + 2u];
						o3 = o3 * alpha + p0 * tileB[b + 3u];
						if (rem >= 2u) {
							p1 = exp2(s1 - mNew);
							o0 = o0 + p1 * tileB[b + 4u];
							o1 = o1 + p1 * tileB[b + 5u];
							o2 = o2 + p1 * tileB[b + 6u];
							o3 = o3 + p1 * tileB[b + 7u];
						}
						if (rem >= 3u) {
							p2 = exp2(s2 - mNew);
							o0 = o0 + p2 * tileB[b + 8u];
							o1 = o1 + p2 * tileB[b + 9u];
							o2 = o2 + p2 * tileB[b + 10u];
							o3 = o3 + p2 * tileB[b + 11u];
						}
						lPrev = lPrev * alpha + p0 + p1 + p2;
						mPrev = mNew;
					}
				}
			}
			workgroupBarrier();
		}

		if (live) {
			let item = rowGlobal * shape.heads + h;
			state[shape.statsM + item] = mPrev * 0.6931471805599453;
			state[shape.statsL + item] = lPrev;
			let invL = 1.0 / lPrev;
			writeHead4(outOff, 0u, shape.width, o0 * invL);
			writeHead4(outOff, 4u, shape.width, o1 * invL);
			writeHead4(outOff, 8u, shape.width, o2 * invL);
			writeHead4(outOff, 12u, shape.width, o3 * invL);
		}
	} else if (shape.width <= 256u) {
		let laneD = local % lanes;
		let dBase = laneD * 16u;
		let vecsPerTok = lanes * 4u;
		let tileT = 256u / vecsPerTok;
		let log2e = 1.4426950408889634;
		let scale2 = scale * log2e;
		var hasValid = false;
		var q0 = vec4<f32>(0.0);
		var q1 = vec4<f32>(0.0);
		var q2 = vec4<f32>(0.0);
		var q3 = vec4<f32>(0.0);
		if (live) {
			q0 = readHead4(qOff, dBase, shape.width);
			q1 = readHead4(qOff, dBase + 4u, shape.width);
			q2 = readHead4(qOff, dBase + 8u, shape.width);
			q3 = readHead4(qOff, dBase + 12u, shape.width);
		}
		var o0 = vec4<f32>(0.0);
		var o1 = vec4<f32>(0.0);
		var o2 = vec4<f32>(0.0);
		var o3 = vec4<f32>(0.0);
		for (var uStart = 0u; uStart < tileLimit; uStart += tileT) {
			let reach = min(tileT, tileLimit - uStart);
			for (var s = 0u; s < 4u; s += 1u) {
				let slot = s * 64u + local;
				let lt = slot / vecsPerTok;
				let lv = slot % vecsPerTok;
				if (lt < reach) {
					let kvRow = kvBatchOff + (uStart + lt) * kvSpan + g * shape.width;
					tileA[slot] = readLayerKV4(shape.keys + kvRow, lv * 4u, shape.width);
					tileB[slot] = readLayerKV4(shape.values + kvRow, lv * 4u, shape.width);
				} else {
					tileA[slot] = vec4<f32>(0.0);
					tileB[slot] = vec4<f32>(0.0);
				}
			}
			workgroupBarrier();
			var t = 0u;
			for (; t < reach; t += 1u) {
				let rowTileBase = t * vecsPerTok + laneD * 4u;
				let activeKey = live && (uStart + t) < myPositions;
				var scorePart = 0.0;
				if (activeKey) {
					scorePart = dot(q0, tileA[rowTileBase])
						+ dot(q1, tileA[rowTileBase + 1u])
						+ dot(q2, tileA[rowTileBase + 2u])
						+ dot(q3, tileA[rowTileBase + 3u]);
				}
				let score = reduceD(invocation, dispatch, scorePart, lanes) * scale2;
				if (activeKey) {
					let mNew = max(mPrev, score);
					let alpha = select(exp2(mPrev - mNew), 0.0, !hasValid);
					hasValid = true;
					let p = exp2(score - mNew);
					lPrev = lPrev * alpha + p;
					mPrev = mNew;
					o0 = o0 * alpha + p * tileB[rowTileBase];
					o1 = o1 * alpha + p * tileB[rowTileBase + 1u];
					o2 = o2 * alpha + p * tileB[rowTileBase + 2u];
					o3 = o3 * alpha + p * tileB[rowTileBase + 3u];
				}
			}
			workgroupBarrier();
		}
		if (live) {
			if (laneD == 0u) {
				let item = rowGlobal * shape.heads + h;
				state[shape.statsM + item] = mPrev * 0.6931471805599453;
				state[shape.statsL + item] = lPrev;
			}
			let invL = 1.0 / lPrev;
			writeHead4(outOff, dBase, shape.width, o0 * invL);
			writeHead4(outOff, dBase + 4u, shape.width, o1 * invL);
			writeHead4(outOff, dBase + 8u, shape.width, o2 * invL);
			writeHead4(outOff, dBase + 12u, shape.width, o3 * invL);
		}
	} else {
		let tLoad = local / 4u;
		let cOffLoad = (local % 4u) * 4u;
		for (var uStart = 0u; uStart < tileLimit; uStart += 16u) {
			let reach = min(16u, tileLimit - uStart);
			let validEnd = select(0u, min(reach, myPositions - uStart), live && uStart < myPositions);
			var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
			var s4 = 0.0; var s5 = 0.0; var s6 = 0.0; var s7 = 0.0;
			var s8 = 0.0; var s9 = 0.0; var s10 = 0.0; var s11 = 0.0;
			var s12 = 0.0; var s13 = 0.0; var s14 = 0.0; var s15 = 0.0;

			for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
				let cLoad = d0 + cOffLoad;
				if (tLoad < reach) {
					tileA[local] = readLayerKV4(shape.keys + kvBatchOff + (uStart + tLoad) * kvSpan + g * shape.width, cLoad, shape.width);
				} else {
					tileA[local] = vec4<f32>(0.0);
				}
				workgroupBarrier();

				if (validEnd > 0u) {
					let q0 = readHead4(qOff, d0, shape.width);
					let q1 = readHead4(qOff, d0 + 4u, shape.width);
					let q2 = readHead4(qOff, d0 + 8u, shape.width);
					let q3 = readHead4(qOff, d0 + 12u, shape.width);
					s0 += dot(q0, tileA[0u]) + dot(q1, tileA[1u]) + dot(q2, tileA[2u]) + dot(q3, tileA[3u]);
					s1 += dot(q0, tileA[4u]) + dot(q1, tileA[5u]) + dot(q2, tileA[6u]) + dot(q3, tileA[7u]);
					s2 += dot(q0, tileA[8u]) + dot(q1, tileA[9u]) + dot(q2, tileA[10u]) + dot(q3, tileA[11u]);
					s3 += dot(q0, tileA[12u]) + dot(q1, tileA[13u]) + dot(q2, tileA[14u]) + dot(q3, tileA[15u]);
					s4 += dot(q0, tileA[16u]) + dot(q1, tileA[17u]) + dot(q2, tileA[18u]) + dot(q3, tileA[19u]);
					s5 += dot(q0, tileA[20u]) + dot(q1, tileA[21u]) + dot(q2, tileA[22u]) + dot(q3, tileA[23u]);
					s6 += dot(q0, tileA[24u]) + dot(q1, tileA[25u]) + dot(q2, tileA[26u]) + dot(q3, tileA[27u]);
					s7 += dot(q0, tileA[28u]) + dot(q1, tileA[29u]) + dot(q2, tileA[30u]) + dot(q3, tileA[31u]);
					s8 += dot(q0, tileA[32u]) + dot(q1, tileA[33u]) + dot(q2, tileA[34u]) + dot(q3, tileA[35u]);
					s9 += dot(q0, tileA[36u]) + dot(q1, tileA[37u]) + dot(q2, tileA[38u]) + dot(q3, tileA[39u]);
					s10 += dot(q0, tileA[40u]) + dot(q1, tileA[41u]) + dot(q2, tileA[42u]) + dot(q3, tileA[43u]);
					s11 += dot(q0, tileA[44u]) + dot(q1, tileA[45u]) + dot(q2, tileA[46u]) + dot(q3, tileA[47u]);
					s12 += dot(q0, tileA[48u]) + dot(q1, tileA[49u]) + dot(q2, tileA[50u]) + dot(q3, tileA[51u]);
					s13 += dot(q0, tileA[52u]) + dot(q1, tileA[53u]) + dot(q2, tileA[54u]) + dot(q3, tileA[55u]);
					s14 += dot(q0, tileA[56u]) + dot(q1, tileA[57u]) + dot(q2, tileA[58u]) + dot(q3, tileA[59u]);
					s15 += dot(q0, tileA[60u]) + dot(q1, tileA[61u]) + dot(q2, tileA[62u]) + dot(q3, tileA[63u]);
				}
				workgroupBarrier();
			}

			var alpha = 1.0;
			var p0 = 0.0; var p1 = 0.0; var p2 = 0.0; var p3 = 0.0;
			var p4 = 0.0; var p5 = 0.0; var p6 = 0.0; var p7 = 0.0;
			var p8 = 0.0; var p9 = 0.0; var p10 = 0.0; var p11 = 0.0;
			var p12 = 0.0; var p13 = 0.0; var p14 = 0.0; var p15 = 0.0;

			if (validEnd > 0u) {
				let negInf = -3.4028234663852886e38;
				s0 = select(negInf, s0 * scale, 0u < validEnd);
				s1 = select(negInf, s1 * scale, 1u < validEnd);
				s2 = select(negInf, s2 * scale, 2u < validEnd);
				s3 = select(negInf, s3 * scale, 3u < validEnd);
				s4 = select(negInf, s4 * scale, 4u < validEnd);
				s5 = select(negInf, s5 * scale, 5u < validEnd);
				s6 = select(negInf, s6 * scale, 6u < validEnd);
				s7 = select(negInf, s7 * scale, 7u < validEnd);
				s8 = select(negInf, s8 * scale, 8u < validEnd);
				s9 = select(negInf, s9 * scale, 9u < validEnd);
				s10 = select(negInf, s10 * scale, 10u < validEnd);
				s11 = select(negInf, s11 * scale, 11u < validEnd);
				s12 = select(negInf, s12 * scale, 12u < validEnd);
				s13 = select(negInf, s13 * scale, 13u < validEnd);
				s14 = select(negInf, s14 * scale, 14u < validEnd);
				s15 = select(negInf, s15 * scale, 15u < validEnd);

				let m0 = max(max(s0, s1), max(s2, s3));
				let m1 = max(max(s4, s5), max(s6, s7));
				let m2 = max(max(s8, s9), max(s10, s11));
				let m3 = max(max(s12, s13), max(s14, s15));
				let mTile = max(max(m0, m1), max(m2, m3));
				let mNew = max(mPrev, mTile);
				alpha = select(exp(mPrev - mNew), 0.0, uStart == 0u);

				p0 = select(0.0, exp(select(mNew, s0, 0u < validEnd) - mNew), 0u < validEnd);
				p1 = select(0.0, exp(select(mNew, s1, 1u < validEnd) - mNew), 1u < validEnd);
				p2 = select(0.0, exp(select(mNew, s2, 2u < validEnd) - mNew), 2u < validEnd);
				p3 = select(0.0, exp(select(mNew, s3, 3u < validEnd) - mNew), 3u < validEnd);
				p4 = select(0.0, exp(select(mNew, s4, 4u < validEnd) - mNew), 4u < validEnd);
				p5 = select(0.0, exp(select(mNew, s5, 5u < validEnd) - mNew), 5u < validEnd);
				p6 = select(0.0, exp(select(mNew, s6, 6u < validEnd) - mNew), 6u < validEnd);
				p7 = select(0.0, exp(select(mNew, s7, 7u < validEnd) - mNew), 7u < validEnd);
				p8 = select(0.0, exp(select(mNew, s8, 8u < validEnd) - mNew), 8u < validEnd);
				p9 = select(0.0, exp(select(mNew, s9, 9u < validEnd) - mNew), 9u < validEnd);
				p10 = select(0.0, exp(select(mNew, s10, 10u < validEnd) - mNew), 10u < validEnd);
				p11 = select(0.0, exp(select(mNew, s11, 11u < validEnd) - mNew), 11u < validEnd);
				p12 = select(0.0, exp(select(mNew, s12, 12u < validEnd) - mNew), 12u < validEnd);
				p13 = select(0.0, exp(select(mNew, s13, 13u < validEnd) - mNew), 13u < validEnd);
				p14 = select(0.0, exp(select(mNew, s14, 14u < validEnd) - mNew), 14u < validEnd);
				p15 = select(0.0, exp(select(mNew, s15, 15u < validEnd) - mNew), 15u < validEnd);

				let mass = (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7) + (p8 + p9 + p10 + p11) + (p12 + p13 + p14 + p15);
				lPrev = lPrev * alpha + mass;
				mPrev = mNew;
			}

			for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
				let cLoad = d0 + cOffLoad;
				if (tLoad < reach) {
					tileB[local] = readLayerKV4(shape.values + kvBatchOff + (uStart + tLoad) * kvSpan + g * shape.width, cLoad, shape.width);
				} else {
					tileB[local] = vec4<f32>(0.0);
				}
				workgroupBarrier();

				if (validEnd > 0u) {
					var o0 = vec4<f32>(0.0);
					var o1 = vec4<f32>(0.0);
					var o2 = vec4<f32>(0.0);
					var o3 = vec4<f32>(0.0);
					if (uStart > 0u) {
						o0 = readHead4(outOff, d0, shape.width) * alpha;
						o1 = readHead4(outOff, d0 + 4u, shape.width) * alpha;
						o2 = readHead4(outOff, d0 + 8u, shape.width) * alpha;
						o3 = readHead4(outOff, d0 + 12u, shape.width) * alpha;
					}
					o0 += p0 * tileB[0u] + p1 * tileB[4u] + p2 * tileB[8u] + p3 * tileB[12u]
						+ p4 * tileB[16u] + p5 * tileB[20u] + p6 * tileB[24u] + p7 * tileB[28u]
						+ p8 * tileB[32u] + p9 * tileB[36u] + p10 * tileB[40u] + p11 * tileB[44u]
						+ p12 * tileB[48u] + p13 * tileB[52u] + p14 * tileB[56u] + p15 * tileB[60u];
					o1 += p0 * tileB[1u] + p1 * tileB[5u] + p2 * tileB[9u] + p3 * tileB[13u]
						+ p4 * tileB[17u] + p5 * tileB[21u] + p6 * tileB[25u] + p7 * tileB[29u]
						+ p8 * tileB[33u] + p9 * tileB[37u] + p10 * tileB[41u] + p11 * tileB[45u]
						+ p12 * tileB[49u] + p13 * tileB[53u] + p14 * tileB[57u] + p15 * tileB[61u];
					o2 += p0 * tileB[2u] + p1 * tileB[6u] + p2 * tileB[10u] + p3 * tileB[14u]
						+ p4 * tileB[18u] + p5 * tileB[22u] + p6 * tileB[26u] + p7 * tileB[30u]
						+ p8 * tileB[34u] + p9 * tileB[38u] + p10 * tileB[42u] + p11 * tileB[46u]
						+ p12 * tileB[50u] + p13 * tileB[54u] + p14 * tileB[58u] + p15 * tileB[62u];
					o3 += p0 * tileB[3u] + p1 * tileB[7u] + p2 * tileB[11u] + p3 * tileB[15u]
						+ p4 * tileB[19u] + p5 * tileB[23u] + p6 * tileB[27u] + p7 * tileB[31u]
						+ p8 * tileB[35u] + p9 * tileB[39u] + p10 * tileB[43u] + p11 * tileB[47u]
						+ p12 * tileB[51u] + p13 * tileB[55u] + p14 * tileB[59u] + p15 * tileB[63u];
					writeHead4(outOff, d0, shape.width, o0);
					writeHead4(outOff, d0 + 4u, shape.width, o1);
					writeHead4(outOff, d0 + 8u, shape.width, o2);
					writeHead4(outOff, d0 + 12u, shape.width, o3);
				}
				workgroupBarrier();
			}
		}

		if (live) {
			let item = rowGlobal * shape.heads + h;
			state[shape.statsM + item] = mPrev;
			state[shape.statsL + item] = lPrev;
			let invL = 1.0 / lPrev;
			for (var d = 0u; d < shape.width; d += 1u) {
				state[outOff + d] = state[outOff + d] * invL;
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwd, BACKWARD_FRAGMENTS.attendReduce],
		}),
		fwdStatsFast: createWGSLProgram({
			name: 'attendBwd.fwdStatsFast',
			entry: {
				name: 'main',
				size: [128, 1, 1],
				source: /* wgsl */ `
	runAttendFwdFast(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendFwdFast],
		}),
		fwdStatsFast64: createWGSLProgram({
			name: 'attendBwd.fwdStatsFast64',
			entry: {
				name: 'main',
				size: [128, 1, 1],
				source: /* wgsl */ `
	runAttendFwdFast64(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwdReduce64, BACKWARD_FRAGMENTS.attendFwdFast64],
		}),
		prepDelta: createWGSLProgram({
			name: 'attendBwd.prepDelta',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let live = item < max(1u, shape.batch) * shape.count * shape.heads;
	let r = item / shape.heads;
	let h = item % shape.heads;
	let qWidth = shape.heads * shape.width;
	let aOff = shape.attended + r * qWidth + h * shape.width;
	let daOff = shape.dAttended + r * qWidth + h * shape.width;
	var dLocal = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			dLocal = dLocal + state[aOff + lane] * state[daOff + lane];
		}
	}
	let dVal = sumTree(invocation, dispatch, dLocal);
	if (live && local == 0u) {
		state[shape.statsD + item] = dVal;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.treeSum],
		}),
		prepDeltaFast: createWGSLProgram({
			name: 'attendBwd.prepDeltaFast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch) * 16u + (local >> 2u);
	let quad = local & 3u;
	let live = item < max(1u, shape.batch) * shape.count * shape.heads;
	let r = item / shape.heads;
	let h = item % shape.heads;
	let qWidth = shape.heads * shape.width;
	let aOff = shape.attended + r * qWidth + h * shape.width;
	let daOff = shape.dAttended + r * qWidth + h * shape.width;
	var s = 0.0;
	var c = 0.0;
	if (live) {
		let vecCols = shape.width / 4u;
		for (var col4 = quad; col4 < vecCols; col4 += 4u) {
			let off = col4 * 4u;
			let p0 = computeExactProduct(state[aOff + off], state[daOff + off]);
			let t0 = computeExactSum(s, p0.head);
			s = t0.head; c = c + (t0.tail + p0.tail);
			let p1 = computeExactProduct(state[aOff + off + 1u], state[daOff + off + 1u]);
			let t1 = computeExactSum(s, p1.head);
			s = t1.head; c = c + (t1.tail + p1.tail);
			let p2 = computeExactProduct(state[aOff + off + 2u], state[daOff + off + 2u]);
			let t2 = computeExactSum(s, p2.head);
			s = t2.head; c = c + (t2.tail + p2.tail);
			let p3 = computeExactProduct(state[aOff + off + 3u], state[daOff + off + 3u]);
			let t3 = computeExactSum(s, p3.head);
			s = t3.head; c = c + (t3.tail + p3.tail);
		}
	}
	let dVal = sumQuad4(invocation, dispatch, s) + sumQuad4(invocation, dispatch, c);
	if (live && quad == 0u) {
		state[shape.statsD + item] = dVal;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.quadSum, WGSL_EFT],
		}),
		bwdQ: createWGSLProgram({
			name: 'attendBwd.bwdQ',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let splitSmall = shape.width <= 16u;
	let useDPar = shape.width > 16u && shape.width <= 256u;
	let lanes = select(select(select(16u, 8u, shape.width <= 128u), 4u, shape.width <= 64u), 2u, shape.width <= 32u);
	let rowsPerWg = select(select(64u, 64u / lanes, useDPar), 32u, splitSmall);
	let rowLocal = select(select(local, local / lanes, useDPar), local & 31u, splitSmall);
	let half = local >> 5u;
	let numTiles = (shape.count + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.heads;
	if (wg >= perBatch * batchCount) {
		return;
	}
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let h = rem % shape.heads;
	let qTile = (rem / shape.heads) * rowsPerWg;
	let r = qTile + rowLocal;
	let live = r < shape.count;
	let rowGlobal = batchIdx * shape.count + r;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kvBatchOff = batchIdx * shape.totalLen * kvSpan;
	let qOff = shape.queries + rowGlobal * qWidth + h * shape.width;
	let daOff = shape.dAttended + rowGlobal * qWidth + h * shape.width;
	let dqOff = shape.dQueries + rowGlobal * qWidth + h * shape.width;
	let tileLimit = shape.startPos + min(qTile + rowsPerWg, shape.count);
	let myPositions = select(0u, shape.startPos + r + 1u, live);
	let scale = bitcast<f32>(shape.scale);

	var m = 0.0;
	var lVal = 0.0;
	var dVal = 0.0;
	if (live) {
		let item = rowGlobal * shape.heads + h;
		m = state[shape.statsM + item];
		lVal = state[shape.statsL + item];
		dVal = state[shape.statsD + item];
	}

	if (splitSmall) {
		let log2e = 1.4426950408889634;
		let lse2 = m * log2e + log2(lVal);
		let scale2 = scale * log2e;
		var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
		var do0 = vec4<f32>(0.0); var do1 = vec4<f32>(0.0); var do2 = vec4<f32>(0.0); var do3 = vec4<f32>(0.0);
		if (live) {
			q0 = readHead4(qOff, 0u, shape.width) * scale2;
			q1 = readHead4(qOff, 4u, shape.width) * scale2;
			q2 = readHead4(qOff, 8u, shape.width) * scale2;
			q3 = readHead4(qOff, 12u, shape.width) * scale2;
			do0 = readHead4(daOff, 0u, shape.width);
			do1 = readHead4(daOff, 4u, shape.width);
			do2 = readHead4(daOff, 8u, shape.width);
			do3 = readHead4(daOff, 12u, shape.width);
		}
		var dq0 = vec4<f32>(0.0);
		var dq1 = vec4<f32>(0.0);
		var dq2 = vec4<f32>(0.0);
		var dq3 = vec4<f32>(0.0);

		let t0 = local / 4u;
		let c0 = (local % 4u) * 4u;
		let slot1 = local + 64u;
		let t1 = t0 + 16u;
		let slot2 = local + 128u;
		let t2 = t0 + 32u;
		let slot3 = local + 192u;
		let t3 = t0 + 48u;
		let hStart = half * 32u;

		for (var uStart = 0u; uStart < tileLimit; uStart += 64u) {
			let reach = min(64u, tileLimit - uStart);
			if (t0 < reach) {
				let kvRow = kvBatchOff + (uStart + t0) * kvSpan + g * shape.width;
				tileA[local] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[local] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[local] = vec4<f32>(0.0);
				tileB[local] = vec4<f32>(0.0);
			}
			if (t1 < reach) {
				let kvRow = kvBatchOff + (uStart + t1) * kvSpan + g * shape.width;
				tileA[slot1] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot1] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot1] = vec4<f32>(0.0);
				tileB[slot1] = vec4<f32>(0.0);
			}
			if (t2 < reach) {
				let kvRow = kvBatchOff + (uStart + t2) * kvSpan + g * shape.width;
				tileA[slot2] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot2] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot2] = vec4<f32>(0.0);
				tileB[slot2] = vec4<f32>(0.0);
			}
			if (t3 < reach) {
				let kvRow = kvBatchOff + (uStart + t3) * kvSpan + g * shape.width;
				tileA[slot3] = readLayerKV4(shape.keys + kvRow, c0, shape.width);
				tileB[slot3] = readLayerKV4(shape.values + kvRow, c0, shape.width);
			} else {
				tileA[slot3] = vec4<f32>(0.0);
				tileB[slot3] = vec4<f32>(0.0);
			}
			workgroupBarrier();

			if (live && uStart < myPositions) {
				let validEnd = min(reach, myPositions - uStart);
				let hEnd = min(validEnd, hStart + 32u);
				var t = hStart;
				for (; t + 2u <= hEnd; t += 2u) {
					let b0 = t * 4u;
					let b1 = b0 + 4u;
					let k00 = tileA[b0];
					let k01 = tileA[b0 + 1u];
					let k02 = tileA[b0 + 2u];
					let k03 = tileA[b0 + 3u];
					let k10 = tileA[b1];
					let k11 = tileA[b1 + 1u];
					let k12 = tileA[b1 + 2u];
					let k13 = tileA[b1 + 3u];
					let s0 = dot(q0, k00) + dot(q1, k01) + dot(q2, k02) + dot(q3, k03);
					let s1 = dot(q0, k10) + dot(q1, k11) + dot(q2, k12) + dot(q3, k13);
					let dp0 = dot(do0, tileB[b0]) + dot(do1, tileB[b0 + 1u]) + dot(do2, tileB[b0 + 2u]) + dot(do3, tileB[b0 + 3u]);
					let dp1 = dot(do0, tileB[b1]) + dot(do1, tileB[b1 + 1u]) + dot(do2, tileB[b1 + 2u]) + dot(do3, tileB[b1 + 3u]);
					let ds0 = exp2(s0 - lse2) * (dp0 - dVal);
					let ds1 = exp2(s1 - lse2) * (dp1 - dVal);
					dq0 = dq0 + ds0 * k00 + ds1 * k10;
					dq1 = dq1 + ds0 * k01 + ds1 * k11;
					dq2 = dq2 + ds0 * k02 + ds1 * k12;
					dq3 = dq3 + ds0 * k03 + ds1 * k13;
				}
				for (; t < hEnd; t += 1u) {
					let b = t * 4u;
					let k0 = tileA[b];
					let k1 = tileA[b + 1u];
					let k2 = tileA[b + 2u];
					let k3 = tileA[b + 3u];
					let score2 = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
					let dp = dot(do0, tileB[b]) + dot(do1, tileB[b + 1u]) + dot(do2, tileB[b + 2u]) + dot(do3, tileB[b + 3u]);
					let ds = exp2(score2 - lse2) * (dp - dVal);
					dq0 = dq0 + ds * k0;
					dq1 = dq1 + ds * k1;
					dq2 = dq2 + ds * k2;
					dq3 = dq3 + ds * k3;
				}
			}
			workgroupBarrier();
		}

		if (half == 1u) {
			let sBase = rowLocal * 4u;
			tileA[sBase] = dq0;
			tileA[sBase + 1u] = dq1;
			tileA[sBase + 2u] = dq2;
			tileA[sBase + 3u] = dq3;
		}
		workgroupBarrier();
		if (half == 0u && live) {
			let sBase = rowLocal * 4u;
			dq0 = (dq0 + tileA[sBase]) * scale;
			dq1 = (dq1 + tileA[sBase + 1u]) * scale;
			dq2 = (dq2 + tileA[sBase + 2u]) * scale;
			dq3 = (dq3 + tileA[sBase + 3u]) * scale;
			writeHead4(dqOff, 0u, shape.width, dq0);
			writeHead4(dqOff, 4u, shape.width, dq1);
			writeHead4(dqOff, 8u, shape.width, dq2);
			writeHead4(dqOff, 12u, shape.width, dq3);
		}
	} else if (shape.width <= 256u) {
		let invL = 1.0 / lVal;
		let laneD = local % lanes;
		let dBase = laneD * 16u;
		let vecsPerTok = lanes * 4u;
		let tileT = 256u / vecsPerTok;
		let log2e = 1.4426950408889634;
		let m2 = m * log2e;
		let scale2 = scale * log2e;
		var q0 = vec4<f32>(0.0); var q1 = vec4<f32>(0.0); var q2 = vec4<f32>(0.0); var q3 = vec4<f32>(0.0);
		var do0 = vec4<f32>(0.0); var do1 = vec4<f32>(0.0); var do2 = vec4<f32>(0.0); var do3 = vec4<f32>(0.0);
		if (live) {
			q0 = readHead4(qOff, dBase, shape.width);
			q1 = readHead4(qOff, dBase + 4u, shape.width);
			q2 = readHead4(qOff, dBase + 8u, shape.width);
			q3 = readHead4(qOff, dBase + 12u, shape.width);
			do0 = readHead4(daOff, dBase, shape.width);
			do1 = readHead4(daOff, dBase + 4u, shape.width);
			do2 = readHead4(daOff, dBase + 8u, shape.width);
			do3 = readHead4(daOff, dBase + 12u, shape.width);
		}
		var dq0 = vec4<f32>(0.0);
		var dq1 = vec4<f32>(0.0);
		var dq2 = vec4<f32>(0.0);
		var dq3 = vec4<f32>(0.0);
		for (var uStart = 0u; uStart < tileLimit; uStart += tileT) {
			let reach = min(tileT, tileLimit - uStart);
			for (var s = 0u; s < 4u; s += 1u) {
				let slot = s * 64u + local;
				let lt = slot / vecsPerTok;
				let lv = slot % vecsPerTok;
				if (lt < reach) {
					let kvRow = kvBatchOff + (uStart + lt) * kvSpan + g * shape.width;
					tileA[slot] = readLayerKV4(shape.keys + kvRow, lv * 4u, shape.width);
					tileB[slot] = readLayerKV4(shape.values + kvRow, lv * 4u, shape.width);
				} else {
					tileA[slot] = vec4<f32>(0.0);
					tileB[slot] = vec4<f32>(0.0);
				}
			}
			workgroupBarrier();
			for (var t = 0u; t < reach; t += 1u) {
				let rowTileBase = t * vecsPerTok + laneD * 4u;
				let activeKey = live && (uStart + t) < myPositions;
				let k0 = tileA[rowTileBase];
				let k1 = tileA[rowTileBase + 1u];
				let k2 = tileA[rowTileBase + 2u];
				let k3 = tileA[rowTileBase + 3u];
				var scorePart = 0.0;
				var dpPart = 0.0;
				if (activeKey) {
					scorePart = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
					dpPart = dot(do0, tileB[rowTileBase])
						+ dot(do1, tileB[rowTileBase + 1u])
						+ dot(do2, tileB[rowTileBase + 2u])
						+ dot(do3, tileB[rowTileBase + 3u]);
				}
				let reduced = reduceD2(invocation, dispatch, vec2<f32>(scorePart, dpPart), lanes);
				if (activeKey) {
					let ds = exp2(reduced.x * scale2 - m2) * invL * (reduced.y - dVal) * scale;
					dq0 = dq0 + ds * k0;
					dq1 = dq1 + ds * k1;
					dq2 = dq2 + ds * k2;
					dq3 = dq3 + ds * k3;
				}
			}
			workgroupBarrier();
		}
		if (live) {
			writeHead4(dqOff, dBase, shape.width, dq0);
			writeHead4(dqOff, dBase + 4u, shape.width, dq1);
			writeHead4(dqOff, dBase + 8u, shape.width, dq2);
			writeHead4(dqOff, dBase + 12u, shape.width, dq3);
		}
	} else {
		let invL = 1.0 / lVal;
		let tLoad = local / 4u;
		let cOffLoad = (local % 4u) * 4u;
		for (var uStart = 0u; uStart < tileLimit; uStart += 16u) {
			let reach = min(16u, tileLimit - uStart);
			let validEnd = select(0u, min(reach, myPositions - uStart), live && uStart < myPositions);
			var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
			var s4 = 0.0; var s5 = 0.0; var s6 = 0.0; var s7 = 0.0;
			var s8 = 0.0; var s9 = 0.0; var s10 = 0.0; var s11 = 0.0;
			var s12 = 0.0; var s13 = 0.0; var s14 = 0.0; var s15 = 0.0;
			var dv0 = 0.0; var dv1 = 0.0; var dv2 = 0.0; var dv3 = 0.0;
			var dv4 = 0.0; var dv5 = 0.0; var dv6 = 0.0; var dv7 = 0.0;
			var dv8 = 0.0; var dv9 = 0.0; var dv10 = 0.0; var dv11 = 0.0;
			var dv12 = 0.0; var dv13 = 0.0; var dv14 = 0.0; var dv15 = 0.0;

			for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
				let cLoad = d0 + cOffLoad;
				if (tLoad < reach) {
					let kvRow = kvBatchOff + (uStart + tLoad) * kvSpan + g * shape.width;
					tileA[local] = readLayerKV4(shape.keys + kvRow, cLoad, shape.width);
					tileB[local] = readLayerKV4(shape.values + kvRow, cLoad, shape.width);
				} else {
					tileA[local] = vec4<f32>(0.0);
					tileB[local] = vec4<f32>(0.0);
				}
				workgroupBarrier();

				if (validEnd > 0u) {
					let q0 = readHead4(qOff, d0, shape.width);
					let q1 = readHead4(qOff, d0 + 4u, shape.width);
					let q2 = readHead4(qOff, d0 + 8u, shape.width);
					let q3 = readHead4(qOff, d0 + 12u, shape.width);
					let do0 = readHead4(daOff, d0, shape.width);
					let do1 = readHead4(daOff, d0 + 4u, shape.width);
					let do2 = readHead4(daOff, d0 + 8u, shape.width);
					let do3 = readHead4(daOff, d0 + 12u, shape.width);
					s0 += dot(q0, tileA[0u]) + dot(q1, tileA[1u]) + dot(q2, tileA[2u]) + dot(q3, tileA[3u]);
					dv0 += dot(do0, tileB[0u]) + dot(do1, tileB[1u]) + dot(do2, tileB[2u]) + dot(do3, tileB[3u]);
					s1 += dot(q0, tileA[4u]) + dot(q1, tileA[5u]) + dot(q2, tileA[6u]) + dot(q3, tileA[7u]);
					dv1 += dot(do0, tileB[4u]) + dot(do1, tileB[5u]) + dot(do2, tileB[6u]) + dot(do3, tileB[7u]);
					s2 += dot(q0, tileA[8u]) + dot(q1, tileA[9u]) + dot(q2, tileA[10u]) + dot(q3, tileA[11u]);
					dv2 += dot(do0, tileB[8u]) + dot(do1, tileB[9u]) + dot(do2, tileB[10u]) + dot(do3, tileB[11u]);
					s3 += dot(q0, tileA[12u]) + dot(q1, tileA[13u]) + dot(q2, tileA[14u]) + dot(q3, tileA[15u]);
					dv3 += dot(do0, tileB[12u]) + dot(do1, tileB[13u]) + dot(do2, tileB[14u]) + dot(do3, tileB[15u]);
					s4 += dot(q0, tileA[16u]) + dot(q1, tileA[17u]) + dot(q2, tileA[18u]) + dot(q3, tileA[19u]);
					dv4 += dot(do0, tileB[16u]) + dot(do1, tileB[17u]) + dot(do2, tileB[18u]) + dot(do3, tileB[19u]);
					s5 += dot(q0, tileA[20u]) + dot(q1, tileA[21u]) + dot(q2, tileA[22u]) + dot(q3, tileA[23u]);
					dv5 += dot(do0, tileB[20u]) + dot(do1, tileB[21u]) + dot(do2, tileB[22u]) + dot(do3, tileB[23u]);
					s6 += dot(q0, tileA[24u]) + dot(q1, tileA[25u]) + dot(q2, tileA[26u]) + dot(q3, tileA[27u]);
					dv6 += dot(do0, tileB[24u]) + dot(do1, tileB[25u]) + dot(do2, tileB[26u]) + dot(do3, tileB[27u]);
					s7 += dot(q0, tileA[28u]) + dot(q1, tileA[29u]) + dot(q2, tileA[30u]) + dot(q3, tileA[31u]);
					dv7 += dot(do0, tileB[28u]) + dot(do1, tileB[29u]) + dot(do2, tileB[30u]) + dot(do3, tileB[31u]);
					s8 += dot(q0, tileA[32u]) + dot(q1, tileA[33u]) + dot(q2, tileA[34u]) + dot(q3, tileA[35u]);
					dv8 += dot(do0, tileB[32u]) + dot(do1, tileB[33u]) + dot(do2, tileB[34u]) + dot(do3, tileB[35u]);
					s9 += dot(q0, tileA[36u]) + dot(q1, tileA[37u]) + dot(q2, tileA[38u]) + dot(q3, tileA[39u]);
					dv9 += dot(do0, tileB[36u]) + dot(do1, tileB[37u]) + dot(do2, tileB[38u]) + dot(do3, tileB[39u]);
					s10 += dot(q0, tileA[40u]) + dot(q1, tileA[41u]) + dot(q2, tileA[42u]) + dot(q3, tileA[43u]);
					dv10 += dot(do0, tileB[40u]) + dot(do1, tileB[41u]) + dot(do2, tileB[42u]) + dot(do3, tileB[43u]);
					s11 += dot(q0, tileA[44u]) + dot(q1, tileA[45u]) + dot(q2, tileA[46u]) + dot(q3, tileA[47u]);
					dv11 += dot(do0, tileB[44u]) + dot(do1, tileB[45u]) + dot(do2, tileB[46u]) + dot(do3, tileB[47u]);
					s12 += dot(q0, tileA[48u]) + dot(q1, tileA[49u]) + dot(q2, tileA[50u]) + dot(q3, tileA[51u]);
					dv12 += dot(do0, tileB[48u]) + dot(do1, tileB[49u]) + dot(do2, tileB[50u]) + dot(do3, tileB[51u]);
					s13 += dot(q0, tileA[52u]) + dot(q1, tileA[53u]) + dot(q2, tileA[54u]) + dot(q3, tileA[55u]);
					dv13 += dot(do0, tileB[52u]) + dot(do1, tileB[53u]) + dot(do2, tileB[54u]) + dot(do3, tileB[55u]);
					s14 += dot(q0, tileA[56u]) + dot(q1, tileA[57u]) + dot(q2, tileA[58u]) + dot(q3, tileA[59u]);
					dv14 += dot(do0, tileB[56u]) + dot(do1, tileB[57u]) + dot(do2, tileB[58u]) + dot(do3, tileB[59u]);
					s15 += dot(q0, tileA[60u]) + dot(q1, tileA[61u]) + dot(q2, tileA[62u]) + dot(q3, tileA[63u]);
					dv15 += dot(do0, tileB[60u]) + dot(do1, tileB[61u]) + dot(do2, tileB[62u]) + dot(do3, tileB[63u]);
				}
				workgroupBarrier();
			}

			var ds0 = 0.0; var ds1 = 0.0; var ds2 = 0.0; var ds3 = 0.0;
			var ds4 = 0.0; var ds5 = 0.0; var ds6 = 0.0; var ds7 = 0.0;
			var ds8 = 0.0; var ds9 = 0.0; var ds10 = 0.0; var ds11 = 0.0;
			var ds12 = 0.0; var ds13 = 0.0; var ds14 = 0.0; var ds15 = 0.0;

			if (validEnd > 0u) {
				ds0 = select(0.0, exp(select(m, s0 * scale, 0u < validEnd) - m) * invL * (dv0 - dVal) * scale, 0u < validEnd);
				ds1 = select(0.0, exp(select(m, s1 * scale, 1u < validEnd) - m) * invL * (dv1 - dVal) * scale, 1u < validEnd);
				ds2 = select(0.0, exp(select(m, s2 * scale, 2u < validEnd) - m) * invL * (dv2 - dVal) * scale, 2u < validEnd);
				ds3 = select(0.0, exp(select(m, s3 * scale, 3u < validEnd) - m) * invL * (dv3 - dVal) * scale, 3u < validEnd);
				ds4 = select(0.0, exp(select(m, s4 * scale, 4u < validEnd) - m) * invL * (dv4 - dVal) * scale, 4u < validEnd);
				ds5 = select(0.0, exp(select(m, s5 * scale, 5u < validEnd) - m) * invL * (dv5 - dVal) * scale, 5u < validEnd);
				ds6 = select(0.0, exp(select(m, s6 * scale, 6u < validEnd) - m) * invL * (dv6 - dVal) * scale, 6u < validEnd);
				ds7 = select(0.0, exp(select(m, s7 * scale, 7u < validEnd) - m) * invL * (dv7 - dVal) * scale, 7u < validEnd);
				ds8 = select(0.0, exp(select(m, s8 * scale, 8u < validEnd) - m) * invL * (dv8 - dVal) * scale, 8u < validEnd);
				ds9 = select(0.0, exp(select(m, s9 * scale, 9u < validEnd) - m) * invL * (dv9 - dVal) * scale, 9u < validEnd);
				ds10 = select(0.0, exp(select(m, s10 * scale, 10u < validEnd) - m) * invL * (dv10 - dVal) * scale, 10u < validEnd);
				ds11 = select(0.0, exp(select(m, s11 * scale, 11u < validEnd) - m) * invL * (dv11 - dVal) * scale, 11u < validEnd);
				ds12 = select(0.0, exp(select(m, s12 * scale, 12u < validEnd) - m) * invL * (dv12 - dVal) * scale, 12u < validEnd);
				ds13 = select(0.0, exp(select(m, s13 * scale, 13u < validEnd) - m) * invL * (dv13 - dVal) * scale, 13u < validEnd);
				ds14 = select(0.0, exp(select(m, s14 * scale, 14u < validEnd) - m) * invL * (dv14 - dVal) * scale, 14u < validEnd);
				ds15 = select(0.0, exp(select(m, s15 * scale, 15u < validEnd) - m) * invL * (dv15 - dVal) * scale, 15u < validEnd);
			}

			for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
				let cLoad = d0 + cOffLoad;
				if (tLoad < reach) {
					tileA[local] = readLayerKV4(shape.keys + kvBatchOff + (uStart + tLoad) * kvSpan + g * shape.width, cLoad, shape.width);
				} else {
					tileA[local] = vec4<f32>(0.0);
				}
				workgroupBarrier();

				if (validEnd > 0u) {
					let acc0 = ds0 * tileA[0u] + ds1 * tileA[4u] + ds2 * tileA[8u] + ds3 * tileA[12u]
						+ ds4 * tileA[16u] + ds5 * tileA[20u] + ds6 * tileA[24u] + ds7 * tileA[28u]
						+ ds8 * tileA[32u] + ds9 * tileA[36u] + ds10 * tileA[40u] + ds11 * tileA[44u]
						+ ds12 * tileA[48u] + ds13 * tileA[52u] + ds14 * tileA[56u] + ds15 * tileA[60u];
					let acc1 = ds0 * tileA[1u] + ds1 * tileA[5u] + ds2 * tileA[9u] + ds3 * tileA[13u]
						+ ds4 * tileA[17u] + ds5 * tileA[21u] + ds6 * tileA[25u] + ds7 * tileA[29u]
						+ ds8 * tileA[33u] + ds9 * tileA[37u] + ds10 * tileA[41u] + ds11 * tileA[45u]
						+ ds12 * tileA[49u] + ds13 * tileA[53u] + ds14 * tileA[57u] + ds15 * tileA[61u];
					let acc2 = ds0 * tileA[2u] + ds1 * tileA[6u] + ds2 * tileA[10u] + ds3 * tileA[14u]
						+ ds4 * tileA[18u] + ds5 * tileA[22u] + ds6 * tileA[26u] + ds7 * tileA[30u]
						+ ds8 * tileA[34u] + ds9 * tileA[38u] + ds10 * tileA[42u] + ds11 * tileA[46u]
						+ ds12 * tileA[50u] + ds13 * tileA[54u] + ds14 * tileA[58u] + ds15 * tileA[62u];
					let acc3 = ds0 * tileA[3u] + ds1 * tileA[7u] + ds2 * tileA[11u] + ds3 * tileA[15u]
						+ ds4 * tileA[19u] + ds5 * tileA[23u] + ds6 * tileA[27u] + ds7 * tileA[31u]
						+ ds8 * tileA[35u] + ds9 * tileA[39u] + ds10 * tileA[43u] + ds11 * tileA[47u]
						+ ds12 * tileA[51u] + ds13 * tileA[55u] + ds14 * tileA[59u] + ds15 * tileA[63u];
					if (uStart == 0u) {
						writeHead4(dqOff, d0, shape.width, acc0);
						writeHead4(dqOff, d0 + 4u, shape.width, acc1);
						writeHead4(dqOff, d0 + 8u, shape.width, acc2);
						writeHead4(dqOff, d0 + 12u, shape.width, acc3);
					} else {
						addHead4(dqOff, d0, shape.width, acc0);
						addHead4(dqOff, d0 + 4u, shape.width, acc1);
						addHead4(dqOff, d0 + 8u, shape.width, acc2);
						addHead4(dqOff, d0 + 12u, shape.width, acc3);
					}
				}
				workgroupBarrier();
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwd, BACKWARD_FRAGMENTS.attendReduce],
		}),
		bwdQFast: createWGSLProgram({
			name: 'attendBwd.bwdQFast',
			entry: {
				name: 'main',
				size: [128, 1, 1],
				source: /* wgsl */ `
	runAttendBwdQFast(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwdQFast],
		}),
		bwdQFast64: createWGSLProgram({
			name: 'attendBwd.bwdQFast64',
			entry: {
				name: 'main',
				size: [128, 1, 1],
				source: /* wgsl */ `
	runAttendBwdQFast64(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwdReduce64, BACKWARD_FRAGMENTS.attendBwdQFast64],
		}),
		bwdKV: createWGSLProgram({
			name: 'attendBwd.bwdKV',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let segEnd = min(shape.totalLen, shape.startPos + shape.count);
	let splitSmall = shape.width <= 16u;
	let useDPar = shape.width > 16u && shape.width <= 256u;
	let lanes = select(select(select(16u, 8u, shape.width <= 128u), 4u, shape.width <= 64u), 2u, shape.width <= 32u);
	let rowsPerWg = select(select(64u, 64u / lanes, useDPar), 32u, splitSmall);
	let rowLocal = select(select(local, local / lanes, useDPar), local & 31u, splitSmall);
	let half = local >> 5u;
	let numTiles = (segEnd + rowsPerWg - 1u) / rowsPerWg;
	let batchCount = max(1u, shape.batch);
	let perBatch = numTiles * shape.groups;
	if (wg >= perBatch * batchCount) {
		return;
	}
	let batchIdx = wg / perBatch;
	let rem = wg % perBatch;
	let g = rem % shape.groups;
	let kTile = (rem / shape.groups) * rowsPerWg;
	let u = kTile + rowLocal;
	let live = u < segEnd;
	let kvGlobal = batchIdx * shape.totalLen + u;
	let qRowBase = batchIdx * shape.count;
	let rTileStart = select(0u, kTile - shape.startPos, kTile > shape.startPos);
	let ratio = shape.heads / shape.groups;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kOff = shape.keys + kvGlobal * kvSpan + g * shape.width;
	let vOff = shape.values + kvGlobal * kvSpan + g * shape.width;
	let dkOff = shape.dKeys + kvGlobal * kvSpan + g * shape.width;
	let dvOff = shape.dValues + kvGlobal * kvSpan + g * shape.width;
	let scale = bitcast<f32>(shape.scale);

	if (splitSmall) {
		let log2e = 1.4426950408889634;
		let scale2 = scale * log2e;
		var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0); var k2 = vec4<f32>(0.0); var k3 = vec4<f32>(0.0);
		var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
		if (live) {
			k0 = readLayerKV4(kOff, 0u, shape.width);
			k1 = readLayerKV4(kOff, 4u, shape.width);
			k2 = readLayerKV4(kOff, 8u, shape.width);
			k3 = readLayerKV4(kOff, 12u, shape.width);
			v0 = readLayerKV4(vOff, 0u, shape.width);
			v1 = readLayerKV4(vOff, 4u, shape.width);
			v2 = readLayerKV4(vOff, 8u, shape.width);
			v3 = readLayerKV4(vOff, 12u, shape.width);
		}
		var dk0 = vec4<f32>(0.0); var dk1 = vec4<f32>(0.0); var dk2 = vec4<f32>(0.0); var dk3 = vec4<f32>(0.0);
		var dv0 = vec4<f32>(0.0); var dv1 = vec4<f32>(0.0); var dv2 = vec4<f32>(0.0); var dv3 = vec4<f32>(0.0);

		let t0 = local / 4u;
		let c0 = (local % 4u) * 4u;
		let slot1 = local + 64u;
		let t1 = t0 + 16u;
		let slot2 = local + 128u;
		let t2 = t0 + 32u;
		let slot3 = local + 192u;
		let t3 = t0 + 48u;
		let hStart = half * 32u;

		for (var hOff = 0u; hOff < ratio; hOff += 1u) {
			let h = g * ratio + hOff;
			for (var rStart = rTileStart; rStart < shape.count; rStart += 64u) {
				let reach = min(64u, shape.count - rStart);
				if (t0 < reach) {
					let qBase = (qRowBase + rStart + t0) * qWidth + h * shape.width;
					tileA[local] = readHead4(shape.queries + qBase, c0, shape.width);
					tileB[local] = readHead4(shape.dAttended + qBase, c0, shape.width);
				} else {
					tileA[local] = vec4<f32>(0.0);
					tileB[local] = vec4<f32>(0.0);
				}
				if (t1 < reach) {
					let qBase = (qRowBase + rStart + t1) * qWidth + h * shape.width;
					tileA[slot1] = readHead4(shape.queries + qBase, c0, shape.width);
					tileB[slot1] = readHead4(shape.dAttended + qBase, c0, shape.width);
				} else {
					tileA[slot1] = vec4<f32>(0.0);
					tileB[slot1] = vec4<f32>(0.0);
				}
				if (t2 < reach) {
					let qBase = (qRowBase + rStart + t2) * qWidth + h * shape.width;
					tileA[slot2] = readHead4(shape.queries + qBase, c0, shape.width);
					tileB[slot2] = readHead4(shape.dAttended + qBase, c0, shape.width);
				} else {
					tileA[slot2] = vec4<f32>(0.0);
					tileB[slot2] = vec4<f32>(0.0);
				}
				if (t3 < reach) {
					let qBase = (qRowBase + rStart + t3) * qWidth + h * shape.width;
					tileA[slot3] = readHead4(shape.queries + qBase, c0, shape.width);
					tileB[slot3] = readHead4(shape.dAttended + qBase, c0, shape.width);
				} else {
					tileA[slot3] = vec4<f32>(0.0);
					tileB[slot3] = vec4<f32>(0.0);
				}
				if (local < reach) {
					let statIdx = (qRowBase + rStart + local) * shape.heads + h;
					sharedM[local] = state[shape.statsM + statIdx] * log2e;
					sharedInvL[local] = 1.0 / state[shape.statsL + statIdx];
					sharedD[local] = state[shape.statsD + statIdx];
				}
				workgroupBarrier();

				if (live) {
					let absRStart = shape.startPos + rStart;
					let tBegin = select(0u, u - absRStart, u > absRStart);
					let hEnd = min(reach, hStart + 32u);
					var t = max(tBegin, hStart);
					for (; t + 4u <= hEnd; t += 4u) {
						let b0 = t * 4u;
						let b1 = b0 + 4u;
						let b2 = b0 + 8u;
						let b3 = b0 + 12u;
						let s0 = (dot(tileA[b0], k0) + dot(tileA[b0 + 1u], k1) + dot(tileA[b0 + 2u], k2) + dot(tileA[b0 + 3u], k3)) * scale2;
						let s1 = (dot(tileA[b1], k0) + dot(tileA[b1 + 1u], k1) + dot(tileA[b1 + 2u], k2) + dot(tileA[b1 + 3u], k3)) * scale2;
						let s2 = (dot(tileA[b2], k0) + dot(tileA[b2 + 1u], k1) + dot(tileA[b2 + 2u], k2) + dot(tileA[b2 + 3u], k3)) * scale2;
						let s3 = (dot(tileA[b3], k0) + dot(tileA[b3 + 1u], k1) + dot(tileA[b3 + 2u], k2) + dot(tileA[b3 + 3u], k3)) * scale2;
						let dp0 = dot(tileB[b0], v0) + dot(tileB[b0 + 1u], v1) + dot(tileB[b0 + 2u], v2) + dot(tileB[b0 + 3u], v3);
						let dp1 = dot(tileB[b1], v0) + dot(tileB[b1 + 1u], v1) + dot(tileB[b1 + 2u], v2) + dot(tileB[b1 + 3u], v3);
						let dp2 = dot(tileB[b2], v0) + dot(tileB[b2 + 1u], v1) + dot(tileB[b2 + 2u], v2) + dot(tileB[b2 + 3u], v3);
						let dp3 = dot(tileB[b3], v0) + dot(tileB[b3 + 1u], v1) + dot(tileB[b3 + 2u], v2) + dot(tileB[b3 + 3u], v3);
						let prob0 = exp2(s0 - sharedM[t]) * sharedInvL[t];
						let prob1 = exp2(s1 - sharedM[t + 1u]) * sharedInvL[t + 1u];
						let prob2 = exp2(s2 - sharedM[t + 2u]) * sharedInvL[t + 2u];
						let prob3 = exp2(s3 - sharedM[t + 3u]) * sharedInvL[t + 3u];
						let ds0 = prob0 * (dp0 - sharedD[t]) * scale;
						let ds1 = prob1 * (dp1 - sharedD[t + 1u]) * scale;
						let ds2 = prob2 * (dp2 - sharedD[t + 2u]) * scale;
						let ds3 = prob3 * (dp3 - sharedD[t + 3u]) * scale;
						dk0 = dk0 + ds0 * tileA[b0] + ds1 * tileA[b1] + ds2 * tileA[b2] + ds3 * tileA[b3];
						dk1 = dk1 + ds0 * tileA[b0 + 1u] + ds1 * tileA[b1 + 1u] + ds2 * tileA[b2 + 1u] + ds3 * tileA[b3 + 1u];
						dk2 = dk2 + ds0 * tileA[b0 + 2u] + ds1 * tileA[b1 + 2u] + ds2 * tileA[b2 + 2u] + ds3 * tileA[b3 + 2u];
						dk3 = dk3 + ds0 * tileA[b0 + 3u] + ds1 * tileA[b1 + 3u] + ds2 * tileA[b2 + 3u] + ds3 * tileA[b3 + 3u];
						dv0 = dv0 + prob0 * tileB[b0] + prob1 * tileB[b1] + prob2 * tileB[b2] + prob3 * tileB[b3];
						dv1 = dv1 + prob0 * tileB[b0 + 1u] + prob1 * tileB[b1 + 1u] + prob2 * tileB[b2 + 1u] + prob3 * tileB[b3 + 1u];
						dv2 = dv2 + prob0 * tileB[b0 + 2u] + prob1 * tileB[b1 + 2u] + prob2 * tileB[b2 + 2u] + prob3 * tileB[b3 + 2u];
						dv3 = dv3 + prob0 * tileB[b0 + 3u] + prob1 * tileB[b1 + 3u] + prob2 * tileB[b2 + 3u] + prob3 * tileB[b3 + 3u];
					}
					for (; t < hEnd; t += 1u) {
						let b = t * 4u;
						let q0 = tileA[b];
						let q1 = tileA[b + 1u];
						let q2 = tileA[b + 2u];
						let q3 = tileA[b + 3u];
						let do0 = tileB[b];
						let do1 = tileB[b + 1u];
						let do2 = tileB[b + 2u];
						let do3 = tileB[b + 3u];
						let score2 = (dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * scale2;
						let dp = dot(do0, v0) + dot(do1, v1) + dot(do2, v2) + dot(do3, v3);
						let prob = exp2(score2 - sharedM[t]) * sharedInvL[t];
						let ds = prob * (dp - sharedD[t]) * scale;
						dk0 = dk0 + ds * q0;
						dk1 = dk1 + ds * q1;
						dk2 = dk2 + ds * q2;
						dk3 = dk3 + ds * q3;
						dv0 = dv0 + prob * do0;
						dv1 = dv1 + prob * do1;
						dv2 = dv2 + prob * do2;
						dv3 = dv3 + prob * do3;
					}
				}
				workgroupBarrier();
			}
		}

		if (half == 1u) {
			let sBase = rowLocal * 4u;
			tileA[sBase] = dk0;
			tileA[sBase + 1u] = dk1;
			tileA[sBase + 2u] = dk2;
			tileA[sBase + 3u] = dk3;
			tileB[sBase] = dv0;
			tileB[sBase + 1u] = dv1;
			tileB[sBase + 2u] = dv2;
			tileB[sBase + 3u] = dv3;
		}
		workgroupBarrier();
		if (half == 0u && live) {
			let sBase = rowLocal * 4u;
			dk0 = dk0 + tileA[sBase];
			dk1 = dk1 + tileA[sBase + 1u];
			dk2 = dk2 + tileA[sBase + 2u];
			dk3 = dk3 + tileA[sBase + 3u];
			dv0 = dv0 + tileB[sBase];
			dv1 = dv1 + tileB[sBase + 1u];
			dv2 = dv2 + tileB[sBase + 2u];
			dv3 = dv3 + tileB[sBase + 3u];
			addLayerGrad4(dkOff, 0u, shape.width, dk0);
			addLayerGrad4(dkOff, 4u, shape.width, dk1);
			addLayerGrad4(dkOff, 8u, shape.width, dk2);
			addLayerGrad4(dkOff, 12u, shape.width, dk3);
			addLayerGrad4(dvOff, 0u, shape.width, dv0);
			addLayerGrad4(dvOff, 4u, shape.width, dv1);
			addLayerGrad4(dvOff, 8u, shape.width, dv2);
			addLayerGrad4(dvOff, 12u, shape.width, dv3);
		}
	} else if (shape.width <= 256u) {
		let laneD = local % lanes;
		let dBase = laneD * 16u;
		let vecsPerTok = lanes * 4u;
		let tileT = 256u / vecsPerTok;
		let log2e = 1.4426950408889634;
		let scale2 = scale * log2e;
		var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0); var k2 = vec4<f32>(0.0); var k3 = vec4<f32>(0.0);
		var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
		if (live) {
			k0 = readLayerKV4(kOff, dBase, shape.width);
			k1 = readLayerKV4(kOff, dBase + 4u, shape.width);
			k2 = readLayerKV4(kOff, dBase + 8u, shape.width);
			k3 = readLayerKV4(kOff, dBase + 12u, shape.width);
			v0 = readLayerKV4(vOff, dBase, shape.width);
			v1 = readLayerKV4(vOff, dBase + 4u, shape.width);
			v2 = readLayerKV4(vOff, dBase + 8u, shape.width);
			v3 = readLayerKV4(vOff, dBase + 12u, shape.width);
		}
		var dk0 = vec4<f32>(0.0); var dk1 = vec4<f32>(0.0); var dk2 = vec4<f32>(0.0); var dk3 = vec4<f32>(0.0);
		var dv0 = vec4<f32>(0.0); var dv1 = vec4<f32>(0.0); var dv2 = vec4<f32>(0.0); var dv3 = vec4<f32>(0.0);
		for (var hOff = 0u; hOff < ratio; hOff += 1u) {
			let h = g * ratio + hOff;
			for (var rStart = rTileStart; rStart < shape.count; rStart += tileT) {
				let reach = min(tileT, shape.count - rStart);
				if (local < reach) {
					let statIdx = (qRowBase + rStart + local) * shape.heads + h;
					sharedM[local] = state[shape.statsM + statIdx] * log2e;
					sharedInvL[local] = 1.0 / state[shape.statsL + statIdx];
					sharedD[local] = state[shape.statsD + statIdx];
				}
				for (var s = 0u; s < 4u; s += 1u) {
					let slot = s * 64u + local;
					let lt = slot / vecsPerTok;
					let lv = slot % vecsPerTok;
					if (lt < reach) {
						let qBase = (qRowBase + rStart + lt) * qWidth + h * shape.width;
						tileA[slot] = readHead4(shape.queries + qBase, lv * 4u, shape.width);
						tileB[slot] = readHead4(shape.dAttended + qBase, lv * 4u, shape.width);
					} else {
						tileA[slot] = vec4<f32>(0.0);
						tileB[slot] = vec4<f32>(0.0);
					}
				}
				workgroupBarrier();
				let absRStart = shape.startPos + rStart;
				for (var t = 0u; t < reach; t += 1u) {
					let activeQ = live && u <= absRStart + t;
					let rowTileBase = t * vecsPerTok + laneD * 4u;
					let q0 = tileA[rowTileBase];
					let q1 = tileA[rowTileBase + 1u];
					let q2 = tileA[rowTileBase + 2u];
					let q3 = tileA[rowTileBase + 3u];
					let do0 = tileB[rowTileBase];
					let do1 = tileB[rowTileBase + 1u];
					let do2 = tileB[rowTileBase + 2u];
					let do3 = tileB[rowTileBase + 3u];
					var scorePart = 0.0;
					var dpPart = 0.0;
					if (activeQ) {
						scorePart = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
						dpPart = dot(do0, v0) + dot(do1, v1) + dot(do2, v2) + dot(do3, v3);
					}
					let reduced = reduceD2(invocation, dispatch, vec2<f32>(scorePart, dpPart), lanes);
					if (activeQ) {
						let prob = exp2(reduced.x * scale2 - sharedM[t]) * sharedInvL[t];
						let ds = prob * (reduced.y - sharedD[t]) * scale;
						dk0 = dk0 + ds * q0;
						dk1 = dk1 + ds * q1;
						dk2 = dk2 + ds * q2;
						dk3 = dk3 + ds * q3;
						dv0 = dv0 + prob * do0;
						dv1 = dv1 + prob * do1;
						dv2 = dv2 + prob * do2;
						dv3 = dv3 + prob * do3;
					}
				}
				workgroupBarrier();
			}
		}
		if (live) {
			addLayerGrad4(dkOff, dBase, shape.width, dk0);
			addLayerGrad4(dkOff, dBase + 4u, shape.width, dk1);
			addLayerGrad4(dkOff, dBase + 8u, shape.width, dk2);
			addLayerGrad4(dkOff, dBase + 12u, shape.width, dk3);
			addLayerGrad4(dvOff, dBase, shape.width, dv0);
			addLayerGrad4(dvOff, dBase + 4u, shape.width, dv1);
			addLayerGrad4(dvOff, dBase + 8u, shape.width, dv2);
			addLayerGrad4(dvOff, dBase + 12u, shape.width, dv3);
		}
	} else {
		let tLoad = local / 4u;
		let cOffLoad = (local % 4u) * 4u;
		for (var hOff = 0u; hOff < ratio; hOff += 1u) {
			let h = g * ratio + hOff;
			for (var rStart = rTileStart; rStart < shape.count; rStart += 16u) {
				let reach = min(16u, shape.count - rStart);
				if (local < reach) {
					let statIdx = (qRowBase + rStart + local) * shape.heads + h;
					sharedM[local] = state[shape.statsM + statIdx];
					sharedInvL[local] = 1.0 / state[shape.statsL + statIdx];
					sharedD[local] = state[shape.statsD + statIdx];
				} else if (local < 16u) {
					sharedM[local] = 0.0;
					sharedInvL[local] = 0.0;
					sharedD[local] = 0.0;
				}
				let absRStart = shape.startPos + rStart;
				let tBegin = select(0u, u - absRStart, u > absRStart);
				let hasRows = live && tBegin < reach;
				var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
				var s4 = 0.0; var s5 = 0.0; var s6 = 0.0; var s7 = 0.0;
				var s8 = 0.0; var s9 = 0.0; var s10 = 0.0; var s11 = 0.0;
				var s12 = 0.0; var s13 = 0.0; var s14 = 0.0; var s15 = 0.0;
				var dv0 = 0.0; var dv1 = 0.0; var dv2 = 0.0; var dv3 = 0.0;
				var dv4 = 0.0; var dv5 = 0.0; var dv6 = 0.0; var dv7 = 0.0;
				var dv8 = 0.0; var dv9 = 0.0; var dv10 = 0.0; var dv11 = 0.0;
				var dv12 = 0.0; var dv13 = 0.0; var dv14 = 0.0; var dv15 = 0.0;

				for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
					let cLoad = d0 + cOffLoad;
					if (tLoad < reach) {
						let qBase = (qRowBase + rStart + tLoad) * qWidth + h * shape.width;
						tileA[local] = readHead4(shape.queries + qBase, cLoad, shape.width);
						tileB[local] = readHead4(shape.dAttended + qBase, cLoad, shape.width);
					} else {
						tileA[local] = vec4<f32>(0.0);
						tileB[local] = vec4<f32>(0.0);
					}
					workgroupBarrier();

					if (hasRows) {
						let k0 = readLayerKV4(kOff, d0, shape.width);
						let k1 = readLayerKV4(kOff, d0 + 4u, shape.width);
						let k2 = readLayerKV4(kOff, d0 + 8u, shape.width);
						let k3 = readLayerKV4(kOff, d0 + 12u, shape.width);
						let v0 = readLayerKV4(vOff, d0, shape.width);
						let v1 = readLayerKV4(vOff, d0 + 4u, shape.width);
						let v2 = readLayerKV4(vOff, d0 + 8u, shape.width);
						let v3 = readLayerKV4(vOff, d0 + 12u, shape.width);
						s0 += dot(tileA[0u], k0) + dot(tileA[1u], k1) + dot(tileA[2u], k2) + dot(tileA[3u], k3);
						dv0 += dot(tileB[0u], v0) + dot(tileB[1u], v1) + dot(tileB[2u], v2) + dot(tileB[3u], v3);
						s1 += dot(tileA[4u], k0) + dot(tileA[5u], k1) + dot(tileA[6u], k2) + dot(tileA[7u], k3);
						dv1 += dot(tileB[4u], v0) + dot(tileB[5u], v1) + dot(tileB[6u], v2) + dot(tileB[7u], v3);
						s2 += dot(tileA[8u], k0) + dot(tileA[9u], k1) + dot(tileA[10u], k2) + dot(tileA[11u], k3);
						dv2 += dot(tileB[8u], v0) + dot(tileB[9u], v1) + dot(tileB[10u], v2) + dot(tileB[11u], v3);
						s3 += dot(tileA[12u], k0) + dot(tileA[13u], k1) + dot(tileA[14u], k2) + dot(tileA[15u], k3);
						dv3 += dot(tileB[12u], v0) + dot(tileB[13u], v1) + dot(tileB[14u], v2) + dot(tileB[15u], v3);
						s4 += dot(tileA[16u], k0) + dot(tileA[17u], k1) + dot(tileA[18u], k2) + dot(tileA[19u], k3);
						dv4 += dot(tileB[16u], v0) + dot(tileB[17u], v1) + dot(tileB[18u], v2) + dot(tileB[19u], v3);
						s5 += dot(tileA[20u], k0) + dot(tileA[21u], k1) + dot(tileA[22u], k2) + dot(tileA[23u], k3);
						dv5 += dot(tileB[20u], v0) + dot(tileB[21u], v1) + dot(tileB[22u], v2) + dot(tileB[23u], v3);
						s6 += dot(tileA[24u], k0) + dot(tileA[25u], k1) + dot(tileA[26u], k2) + dot(tileA[27u], k3);
						dv6 += dot(tileB[24u], v0) + dot(tileB[25u], v1) + dot(tileB[26u], v2) + dot(tileB[27u], v3);
						s7 += dot(tileA[28u], k0) + dot(tileA[29u], k1) + dot(tileA[30u], k2) + dot(tileA[31u], k3);
						dv7 += dot(tileB[28u], v0) + dot(tileB[29u], v1) + dot(tileB[30u], v2) + dot(tileB[31u], v3);
						s8 += dot(tileA[32u], k0) + dot(tileA[33u], k1) + dot(tileA[34u], k2) + dot(tileA[35u], k3);
						dv8 += dot(tileB[32u], v0) + dot(tileB[33u], v1) + dot(tileB[34u], v2) + dot(tileB[35u], v3);
						s9 += dot(tileA[36u], k0) + dot(tileA[37u], k1) + dot(tileA[38u], k2) + dot(tileA[39u], k3);
						dv9 += dot(tileB[36u], v0) + dot(tileB[37u], v1) + dot(tileB[38u], v2) + dot(tileB[39u], v3);
						s10 += dot(tileA[40u], k0) + dot(tileA[41u], k1) + dot(tileA[42u], k2) + dot(tileA[43u], k3);
						dv10 += dot(tileB[40u], v0) + dot(tileB[41u], v1) + dot(tileB[42u], v2) + dot(tileB[43u], v3);
						s11 += dot(tileA[44u], k0) + dot(tileA[45u], k1) + dot(tileA[46u], k2) + dot(tileA[47u], k3);
						dv11 += dot(tileB[44u], v0) + dot(tileB[45u], v1) + dot(tileB[46u], v2) + dot(tileB[47u], v3);
						s12 += dot(tileA[48u], k0) + dot(tileA[49u], k1) + dot(tileA[50u], k2) + dot(tileA[51u], k3);
						dv12 += dot(tileB[48u], v0) + dot(tileB[49u], v1) + dot(tileB[50u], v2) + dot(tileB[51u], v3);
						s13 += dot(tileA[52u], k0) + dot(tileA[53u], k1) + dot(tileA[54u], k2) + dot(tileA[55u], k3);
						dv13 += dot(tileB[52u], v0) + dot(tileB[53u], v1) + dot(tileB[54u], v2) + dot(tileB[55u], v3);
						s14 += dot(tileA[56u], k0) + dot(tileA[57u], k1) + dot(tileA[58u], k2) + dot(tileA[59u], k3);
						dv14 += dot(tileB[56u], v0) + dot(tileB[57u], v1) + dot(tileB[58u], v2) + dot(tileB[59u], v3);
						s15 += dot(tileA[60u], k0) + dot(tileA[61u], k1) + dot(tileA[62u], k2) + dot(tileA[63u], k3);
						dv15 += dot(tileB[60u], v0) + dot(tileB[61u], v1) + dot(tileB[62u], v2) + dot(tileB[63u], v3);
					}
					workgroupBarrier();
				}

				var pv0 = 0.0; var pv1 = 0.0; var pv2 = 0.0; var pv3 = 0.0;
				var pv4 = 0.0; var pv5 = 0.0; var pv6 = 0.0; var pv7 = 0.0;
				var pv8 = 0.0; var pv9 = 0.0; var pv10 = 0.0; var pv11 = 0.0;
				var pv12 = 0.0; var pv13 = 0.0; var pv14 = 0.0; var pv15 = 0.0;
				var ds0 = 0.0; var ds1 = 0.0; var ds2 = 0.0; var ds3 = 0.0;
				var ds4 = 0.0; var ds5 = 0.0; var ds6 = 0.0; var ds7 = 0.0;
				var ds8 = 0.0; var ds9 = 0.0; var ds10 = 0.0; var ds11 = 0.0;
				var ds12 = 0.0; var ds13 = 0.0; var ds14 = 0.0; var ds15 = 0.0;

				if (hasRows) {
					let f0 = 0u >= tBegin && 0u < reach;
					pv0 = select(0.0, exp(select(sharedM[0u], s0 * scale, f0) - sharedM[0u]) * sharedInvL[0u], f0);
					ds0 = pv0 * (dv0 - sharedD[0u]) * scale;
					let f1 = 1u >= tBegin && 1u < reach;
					pv1 = select(0.0, exp(select(sharedM[1u], s1 * scale, f1) - sharedM[1u]) * sharedInvL[1u], f1);
					ds1 = pv1 * (dv1 - sharedD[1u]) * scale;
					let f2 = 2u >= tBegin && 2u < reach;
					pv2 = select(0.0, exp(select(sharedM[2u], s2 * scale, f2) - sharedM[2u]) * sharedInvL[2u], f2);
					ds2 = pv2 * (dv2 - sharedD[2u]) * scale;
					let f3 = 3u >= tBegin && 3u < reach;
					pv3 = select(0.0, exp(select(sharedM[3u], s3 * scale, f3) - sharedM[3u]) * sharedInvL[3u], f3);
					ds3 = pv3 * (dv3 - sharedD[3u]) * scale;
					let f4 = 4u >= tBegin && 4u < reach;
					pv4 = select(0.0, exp(select(sharedM[4u], s4 * scale, f4) - sharedM[4u]) * sharedInvL[4u], f4);
					ds4 = pv4 * (dv4 - sharedD[4u]) * scale;
					let f5 = 5u >= tBegin && 5u < reach;
					pv5 = select(0.0, exp(select(sharedM[5u], s5 * scale, f5) - sharedM[5u]) * sharedInvL[5u], f5);
					ds5 = pv5 * (dv5 - sharedD[5u]) * scale;
					let f6 = 6u >= tBegin && 6u < reach;
					pv6 = select(0.0, exp(select(sharedM[6u], s6 * scale, f6) - sharedM[6u]) * sharedInvL[6u], f6);
					ds6 = pv6 * (dv6 - sharedD[6u]) * scale;
					let f7 = 7u >= tBegin && 7u < reach;
					pv7 = select(0.0, exp(select(sharedM[7u], s7 * scale, f7) - sharedM[7u]) * sharedInvL[7u], f7);
					ds7 = pv7 * (dv7 - sharedD[7u]) * scale;
					let f8 = 8u >= tBegin && 8u < reach;
					pv8 = select(0.0, exp(select(sharedM[8u], s8 * scale, f8) - sharedM[8u]) * sharedInvL[8u], f8);
					ds8 = pv8 * (dv8 - sharedD[8u]) * scale;
					let f9 = 9u >= tBegin && 9u < reach;
					pv9 = select(0.0, exp(select(sharedM[9u], s9 * scale, f9) - sharedM[9u]) * sharedInvL[9u], f9);
					ds9 = pv9 * (dv9 - sharedD[9u]) * scale;
					let f10 = 10u >= tBegin && 10u < reach;
					pv10 = select(0.0, exp(select(sharedM[10u], s10 * scale, f10) - sharedM[10u]) * sharedInvL[10u], f10);
					ds10 = pv10 * (dv10 - sharedD[10u]) * scale;
					let f11 = 11u >= tBegin && 11u < reach;
					pv11 = select(0.0, exp(select(sharedM[11u], s11 * scale, f11) - sharedM[11u]) * sharedInvL[11u], f11);
					ds11 = pv11 * (dv11 - sharedD[11u]) * scale;
					let f12 = 12u >= tBegin && 12u < reach;
					pv12 = select(0.0, exp(select(sharedM[12u], s12 * scale, f12) - sharedM[12u]) * sharedInvL[12u], f12);
					ds12 = pv12 * (dv12 - sharedD[12u]) * scale;
					let f13 = 13u >= tBegin && 13u < reach;
					pv13 = select(0.0, exp(select(sharedM[13u], s13 * scale, f13) - sharedM[13u]) * sharedInvL[13u], f13);
					ds13 = pv13 * (dv13 - sharedD[13u]) * scale;
					let f14 = 14u >= tBegin && 14u < reach;
					pv14 = select(0.0, exp(select(sharedM[14u], s14 * scale, f14) - sharedM[14u]) * sharedInvL[14u], f14);
					ds14 = pv14 * (dv14 - sharedD[14u]) * scale;
					let f15 = 15u >= tBegin && 15u < reach;
					pv15 = select(0.0, exp(select(sharedM[15u], s15 * scale, f15) - sharedM[15u]) * sharedInvL[15u], f15);
					ds15 = pv15 * (dv15 - sharedD[15u]) * scale;
				}

				for (var d0 = 0u; d0 < shape.width; d0 += 16u) {
					let cLoad = d0 + cOffLoad;
					if (tLoad < reach) {
						let qBase = (qRowBase + rStart + tLoad) * qWidth + h * shape.width;
						tileA[local] = readHead4(shape.queries + qBase, cLoad, shape.width);
						tileB[local] = readHead4(shape.dAttended + qBase, cLoad, shape.width);
					} else {
						tileA[local] = vec4<f32>(0.0);
						tileB[local] = vec4<f32>(0.0);
					}
					workgroupBarrier();

					if (hasRows) {
						let dk0 = ds0 * tileA[0u] + ds1 * tileA[4u] + ds2 * tileA[8u] + ds3 * tileA[12u]
							+ ds4 * tileA[16u] + ds5 * tileA[20u] + ds6 * tileA[24u] + ds7 * tileA[28u]
							+ ds8 * tileA[32u] + ds9 * tileA[36u] + ds10 * tileA[40u] + ds11 * tileA[44u]
							+ ds12 * tileA[48u] + ds13 * tileA[52u] + ds14 * tileA[56u] + ds15 * tileA[60u];
						let dk1 = ds0 * tileA[1u] + ds1 * tileA[5u] + ds2 * tileA[9u] + ds3 * tileA[13u]
							+ ds4 * tileA[17u] + ds5 * tileA[21u] + ds6 * tileA[25u] + ds7 * tileA[29u]
							+ ds8 * tileA[33u] + ds9 * tileA[37u] + ds10 * tileA[41u] + ds11 * tileA[45u]
							+ ds12 * tileA[49u] + ds13 * tileA[53u] + ds14 * tileA[57u] + ds15 * tileA[61u];
						let dk2 = ds0 * tileA[2u] + ds1 * tileA[6u] + ds2 * tileA[10u] + ds3 * tileA[14u]
							+ ds4 * tileA[18u] + ds5 * tileA[22u] + ds6 * tileA[26u] + ds7 * tileA[30u]
							+ ds8 * tileA[34u] + ds9 * tileA[38u] + ds10 * tileA[42u] + ds11 * tileA[46u]
							+ ds12 * tileA[50u] + ds13 * tileA[54u] + ds14 * tileA[58u] + ds15 * tileA[62u];
						let dk3 = ds0 * tileA[3u] + ds1 * tileA[7u] + ds2 * tileA[11u] + ds3 * tileA[15u]
							+ ds4 * tileA[19u] + ds5 * tileA[23u] + ds6 * tileA[27u] + ds7 * tileA[31u]
							+ ds8 * tileA[35u] + ds9 * tileA[39u] + ds10 * tileA[43u] + ds11 * tileA[47u]
							+ ds12 * tileA[51u] + ds13 * tileA[55u] + ds14 * tileA[59u] + ds15 * tileA[63u];

						let dvAcc0 = pv0 * tileB[0u] + pv1 * tileB[4u] + pv2 * tileB[8u] + pv3 * tileB[12u]
							+ pv4 * tileB[16u] + pv5 * tileB[20u] + pv6 * tileB[24u] + pv7 * tileB[28u]
							+ pv8 * tileB[32u] + pv9 * tileB[36u] + pv10 * tileB[40u] + pv11 * tileB[44u]
							+ pv12 * tileB[48u] + pv13 * tileB[52u] + pv14 * tileB[56u] + pv15 * tileB[60u];
						let dvAcc1 = pv0 * tileB[1u] + pv1 * tileB[5u] + pv2 * tileB[9u] + pv3 * tileB[13u]
							+ pv4 * tileB[17u] + pv5 * tileB[21u] + pv6 * tileB[25u] + pv7 * tileB[29u]
							+ pv8 * tileB[33u] + pv9 * tileB[37u] + pv10 * tileB[41u] + pv11 * tileB[45u]
							+ pv12 * tileB[49u] + pv13 * tileB[53u] + pv14 * tileB[57u] + pv15 * tileB[61u];
						let dvAcc2 = pv0 * tileB[2u] + pv1 * tileB[6u] + pv2 * tileB[10u] + pv3 * tileB[14u]
							+ pv4 * tileB[18u] + pv5 * tileB[22u] + pv6 * tileB[26u] + pv7 * tileB[30u]
							+ pv8 * tileB[34u] + pv9 * tileB[38u] + pv10 * tileB[42u] + pv11 * tileB[46u]
							+ pv12 * tileB[50u] + pv13 * tileB[54u] + pv14 * tileB[58u] + pv15 * tileB[62u];
						let dvAcc3 = pv0 * tileB[3u] + pv1 * tileB[7u] + pv2 * tileB[11u] + pv3 * tileB[15u]
							+ pv4 * tileB[19u] + pv5 * tileB[23u] + pv6 * tileB[27u] + pv7 * tileB[31u]
							+ pv8 * tileB[35u] + pv9 * tileB[39u] + pv10 * tileB[43u] + pv11 * tileB[47u]
							+ pv12 * tileB[51u] + pv13 * tileB[55u] + pv14 * tileB[59u] + pv15 * tileB[63u];

						addLayerGrad4(dkOff, d0, shape.width, dk0);
						addLayerGrad4(dkOff, d0 + 4u, shape.width, dk1);
						addLayerGrad4(dkOff, d0 + 8u, shape.width, dk2);
						addLayerGrad4(dkOff, d0 + 12u, shape.width, dk3);
						addLayerGrad4(dvOff, d0, shape.width, dvAcc0);
						addLayerGrad4(dvOff, d0 + 4u, shape.width, dvAcc1);
						addLayerGrad4(dvOff, d0 + 8u, shape.width, dvAcc2);
						addLayerGrad4(dvOff, d0 + 12u, shape.width, dvAcc3);
					}
					workgroupBarrier();
				}
			}
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
				layerGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [
				WGSL_PLACE,
				BACKWARD_FRAGMENTS.attendBwd,
				BACKWARD_FRAGMENTS.attendReduce,
				createWGSLFragment({
					name: 'attendBwdGrad',
					source: /* wgsl */ `
fn addLayerGrad4(base: u32, col: u32, width: u32, value: vec4<f32>) {
	if (col >= width) {
		return;
	}
	if (col + 3u < width) {
		layerGrad[base + col] = layerGrad[base + col] + value.x;
		layerGrad[base + col + 1u] = layerGrad[base + col + 1u] + value.y;
		layerGrad[base + col + 2u] = layerGrad[base + col + 2u] + value.z;
		layerGrad[base + col + 3u] = layerGrad[base + col + 3u] + value.w;
		return;
	}
	layerGrad[base + col] = layerGrad[base + col] + value.x;
	if (col + 1u < width) { layerGrad[base + col + 1u] = layerGrad[base + col + 1u] + value.y; }
	if (col + 2u < width) { layerGrad[base + col + 2u] = layerGrad[base + col + 2u] + value.z; }
}
`,
				}),
			],
		}),
		bwdKVFast: createWGSLProgram({
			name: 'attendBwd.bwdKVFast',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	runAttendBwdKVFast(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
				layerGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.attendBwdKVFast],
		}),
		bwdKVFast64: createWGSLProgram({
			name: 'attendBwd.bwdKVFast64',
			entry: {
				name: 'main',
				size: [128, 1, 1],
				source: /* wgsl */ `
	runAttendBwdKVFast64(invocation, dispatch);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				layerKV: { access: 'read', element: 'f32' },
				layerGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.attendBwd },
			uses: [
				WGSL_PLACE,
				BACKWARD_FRAGMENTS.attendBwdReduce64,
				BACKWARD_FRAGMENTS.attendBwdKVFast64,
			],
		}),
	}),
	unitBwd: Object.freeze({
		main: createWGSLProgram({
			name: 'unitBwd.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count * shape.heads;
	let tok = row / shape.heads;
	let h = row % shape.heads;
	let uBase = shape.uOffset + tok * shape.uStride + h * shape.width;
	let yBase = shape.yOffset + tok * shape.yStride + h * shape.width;
	let dyBase = shape.dyOffset + tok * shape.dyStride + h * shape.width;
	let duBase = shape.duOffset + tok * shape.duStride + h * shape.width;
	var sq = 0.0;
	var dot = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let uv = state[uBase + lane];
			sq = sq + uv * uv;
			dot = dot + state[yBase + lane] * state[dyBase + lane];
		}
	}
	let r = inverseSqrt(sumPartials(invocation, sq) + bitcast<f32>(shape.epsilon));
	let yDot = sumPartials(invocation, dot);
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[duBase + lane] = r * (state[dyBase + lane] - state[yBase + lane] * yDot);
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.unitBwd },
			uses: [WGSL_PLACE, WGSL_SUM],
		}),
	}),
	convolveBwd: Object.freeze({
		fwd: createWGSLProgram({
			name: 'convolveBwd.fwd',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let c = readPlace(dispatch) * 64u + local;
	if (c >= shape.channels) {
		return;
	}
	let tapBase = shape.tapsOffset + 4u * c;
	let w0 = bitcast<f32>(taps[tapBase]);
	let w1 = bitcast<f32>(taps[tapBase + 1u]);
	let w2 = bitcast<f32>(taps[tapBase + 2u]);
	let w3 = bitcast<f32>(taps[tapBase + 3u]);
	var x0 = state[shape.windowIn + c];
	var x1 = state[shape.windowIn + shape.channels + c];
	var x2 = state[shape.windowIn + 2u * shape.channels + c];
	for (var t = 0u; t < shape.count; t += 1u) {
		let fresh = state[shape.preConv + t * shape.channels + c];
		let s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * fresh;
		state[shape.convSum + t * shape.channels + c] = s;
		state[shape.dx + t * shape.channels + c] = s / (1.0 + exp(-s));
		x0 = x1;
		x1 = x2;
		x2 = fresh;
	}
	if (shape.count == 0xffffffffu) {
		dTaps[0] = dTaps[0];
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				taps: { access: 'read', element: 'u32' },
				dTaps: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.convolveBwd },
			uses: [WGSL_PLACE],
		}),
		bwd: createWGSLProgram({
			name: 'convolveBwd.bwd',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let c = readPlace(dispatch) * 64u + local;
	if (c >= shape.channels) {
		return;
	}
	let tapBase = shape.tapsOffset + 4u * c;
	let w0 = bitcast<f32>(taps[tapBase]);
	let w1 = bitcast<f32>(taps[tapBase + 1u]);
	let w2 = bitcast<f32>(taps[tapBase + 2u]);
	let w3 = bitcast<f32>(taps[tapBase + 3u]);
	// Compute ds[0..count-1] in place into convSum buffer, keeping dsFuture[0..2] in registers.
	let f0 = state[shape.dsFuture + c];
	let f1 = state[shape.dsFuture + shape.channels + c];
	let f2 = state[shape.dsFuture + 2u * shape.channels + c];
	var dw0 = 0.0;
	var dw1 = 0.0;
	var dw2 = 0.0;
	var dw3 = 0.0;
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.channels + c;
		let s = state[shape.convSum + idx];
		let sig = 1.0 / (1.0 + exp(-s));
		let ds = state[shape.dy + idx] * sig * (1.0 + s * (1.0 - sig));
		state[shape.convSum + idx] = ds;
		if (shape.writeTaps == 1u) {
			var x0 = 0.0;
			if (t < 3u) {
				x0 = state[shape.windowIn + t * shape.channels + c];
			} else {
				x0 = state[shape.preConv + (t - 3u) * shape.channels + c];
			}
			var x1 = 0.0;
			if (t < 2u) {
				x1 = state[shape.windowIn + (t + 1u) * shape.channels + c];
			} else {
				x1 = state[shape.preConv + (t - 2u) * shape.channels + c];
			}
			var x2 = 0.0;
			if (t < 1u) {
				x2 = state[shape.windowIn + (t + 2u) * shape.channels + c];
			} else {
				x2 = state[shape.preConv + (t - 1u) * shape.channels + c];
			}
			let x3 = state[shape.preConv + idx];
			dw0 = dw0 + ds * x0;
			dw1 = dw1 + ds * x1;
			dw2 = dw2 + ds * x2;
			dw3 = dw3 + ds * x3;
		}
	}
	if (shape.writeTaps == 1u) {
		let dBase = shape.dTapsOffset + 4u * c;
		dTaps[dBase] = dTaps[dBase] + dw0;
		dTaps[dBase + 1u] = dTaps[dBase + 1u] + dw1;
		dTaps[dBase + 2u] = dTaps[dBase + 2u] + dw2;
		dTaps[dBase + 3u] = dTaps[dBase + 3u] + dw3;
	}
	for (var t = 0u; t < shape.count; t += 1u) {
		let ds0 = state[shape.convSum + t * shape.channels + c];
		var ds1 = f0;
		if (t + 1u < shape.count) {
			ds1 = state[shape.convSum + (t + 1u) * shape.channels + c];
		}
		var ds2 = f1;
		if (t + 2u < shape.count) {
			ds2 = state[shape.convSum + (t + 2u) * shape.channels + c];
		} else if (t + 2u == shape.count) {
			ds2 = f0;
		}
		var ds3 = f2;
		if (t + 3u < shape.count) {
			ds3 = state[shape.convSum + (t + 3u) * shape.channels + c];
		} else if (t + 3u == shape.count) {
			ds3 = f0;
		} else if (t + 3u == shape.count + 1u) {
			ds3 = f1;
		}
		state[shape.dx + t * shape.channels + c] = w3 * ds0 + w2 * ds1 + w1 * ds2 + w0 * ds3;
	}
	var nextF0 = f0;
	var nextF1 = f1;
	var nextF2 = f2;
	if (shape.count >= 3u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = state[shape.convSum + shape.channels + c];
		nextF2 = state[shape.convSum + 2u * shape.channels + c];
	} else if (shape.count == 2u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = state[shape.convSum + shape.channels + c];
		nextF2 = f0;
	} else if (shape.count == 1u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = f0;
		nextF2 = f1;
	}
	state[shape.dsFuture + c] = nextF0;
	state[shape.dsFuture + shape.channels + c] = nextF1;
	state[shape.dsFuture + 2u * shape.channels + c] = nextF2;
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				taps: { access: 'read', element: 'u32' },
				dTaps: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.convolveBwd },
			uses: [WGSL_PLACE],
		}),
	}),
	deltaRecurBwd: Object.freeze({
		wyLam: createWGSLProgram({
			name: 'deltaRecurBwd.wyLam',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let H = shape.values;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * shape.chunks * H) {
		return;
	}
	let chIdx = gIdx / H;
	let h = gIdx % H;
	let b = chIdx / shape.chunks;
	let ch = chIdx % shape.chunks;
	let M = shape.count;
	let tokBase = b * shape.rowStride + ch * M;
	let lamOff = shape.wyScratch + (b * shape.slotChunks + ch) * shape.scratchStride;
	let logBase = shape.logOffset + tokBase * H;
	var acc = 0.0;
	for (var t = 0u; t < M; t += 1u) {
		acc = acc + state[logBase + t * H + h];
		state[lamOff + h * M + t] = acc;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyGram: createWGSLProgram({
			name: 'deltaRecurBwd.wyGram',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let mTiles = (M + 31u) / 32u;
	let tilesPerHead = mTiles * mTiles;
	let chTiles = H * tilesPerHead;
	let totalTiles = shape.batch * shape.chunks * chTiles;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let chIdx = wgIdx / chTiles;
	let rem0 = wgIdx % chTiles;
	let b = chIdx / shape.chunks;
	let ch = chIdx % shape.chunks;
	let h = rem0 / tilesPerHead;
	let tileRem = rem0 % tilesPerHead;
	let tTile = tileRem / mTiles;
	let sTile = tileRem % mTiles;
	let tBlock = tTile * 32u;
	let sBlock = sTile * 32u;
	let tLocal = local / 16u;
	let sLocal = local % 16u;
	let t0 = tBlock + tLocal;
	let t1 = t0 + 16u;
	let s0 = sBlock + sLocal;
	let s1 = s0 + 16u;
	let tokBase = b * shape.rowStride + ch * M;
	let lamOff = shape.wyScratch + (b * shape.slotChunks + ch) * shape.scratchStride;
	let CC = M * M;
	let HCC = H * CC;
	let kkOff = lamOff + H * M;
	let aaOff = kkOff + HCC;
	let ppOff = aaOff + HCC;
	if (sTile > tTile) {
		if (t0 < M) {
			if (s0 < M) {
				let i00 = (h * M + t0) * M + s0;
				state[kkOff + i00] = 0.0;
				state[aaOff + i00] = 0.0;
				state[ppOff + i00] = 0.0;
			}
			if (s1 < M) {
				let i01 = (h * M + t0) * M + s1;
				state[kkOff + i01] = 0.0;
				state[aaOff + i01] = 0.0;
				state[ppOff + i01] = 0.0;
			}
		}
		if (t1 < M) {
			if (s0 < M) {
				let i10 = (h * M + t1) * M + s0;
				state[kkOff + i10] = 0.0;
				state[aaOff + i10] = 0.0;
				state[ppOff + i10] = 0.0;
			}
			if (s1 < M) {
				let i11 = (h * M + t1) * M + s1;
				state[kkOff + i11] = 0.0;
				state[aaOff + i11] = 0.0;
				state[ppOff + i11] = 0.0;
			}
		}
		return;
	}
	let g = h % shape.keys;
	let cLoad = local % 16u;
	let tLoad0 = tBlock + tLocal;
	let tLoad1 = tLoad0 + 16u;
	let sLoad0 = sBlock + tLocal;
	let sLoad1 = sLoad0 + 16u;
	var qk00 = 0.0;
	var qk01 = 0.0;
	var qk10 = 0.0;
	var qk11 = 0.0;
	var kk00 = 0.0;
	var kk01 = 0.0;
	var kk10 = 0.0;
	var kk11 = 0.0;
	for (var dBase = 0u; dBase < D; dBase += 16u) {
		let d = dBase + cLoad;
		let dValid = d < D;
		if (dValid && tLoad0 < M) {
			let offT0 = ((tokBase + tLoad0) * shape.keys + g) * D + d;
			wyGramQt[computeTileIndex(tLocal, cLoad, 16u)] = state[shape.qOffset + offT0];
			wyGramKt[computeTileIndex(tLocal, cLoad, 16u)] = state[shape.kOffset + offT0];
		}
		if (dValid && tLoad1 < M) {
			let offT1 = ((tokBase + tLoad1) * shape.keys + g) * D + d;
			wyGramQt[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[shape.qOffset + offT1];
			wyGramKt[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[shape.kOffset + offT1];
		}
		if (dValid && sLoad0 < M) {
			let offS0 = ((tokBase + sLoad0) * shape.keys + g) * D + d;
			wyGramKs[computeTileIndex(tLocal, cLoad, 16u)] = state[shape.kOffset + offS0];
		}
		if (dValid && sLoad1 < M) {
			let offS1 = ((tokBase + sLoad1) * shape.keys + g) * D + d;
			wyGramKs[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[shape.kOffset + offS1];
		}
		workgroupBarrier();
		let kLen = min(16u, D - dBase);
		for (var dd = 0u; dd < kLen; dd += 1u) {
			let q0 = wyGramQt[computeTileIndex(tLocal, dd, 16u)];
			let q1 = wyGramQt[computeTileIndex(tLocal + 16u, dd, 16u)];
			let kt0 = wyGramKt[computeTileIndex(tLocal, dd, 16u)];
			let kt1 = wyGramKt[computeTileIndex(tLocal + 16u, dd, 16u)];
			let ks0 = wyGramKs[computeTileIndex(sLocal, dd, 16u)];
			let ks1 = wyGramKs[computeTileIndex(sLocal + 16u, dd, 16u)];
			qk00 = qk00 + q0 * ks0;
			kk00 = kk00 + kt0 * ks0;
			qk01 = qk01 + q0 * ks1;
			kk01 = kk01 + kt0 * ks1;
			qk10 = qk10 + q1 * ks0;
			kk10 = kk10 + kt1 * ks0;
			qk11 = qk11 + q1 * ks1;
			kk11 = kk11 + kt1 * ks1;
		}
		workgroupBarrier();
	}
	let lamHead = lamOff + h * M;
	if (t0 < M) {
		let lT0 = state[lamHead + t0];
		if (s0 < M) {
			let idx = (h * M + t0) * M + s0;
			if (s0 > t0) {
				state[kkOff + idx] = 0.0;
				state[aaOff + idx] = 0.0;
				state[ppOff + idx] = 0.0;
			} else {
				let a = exp(lT0 - state[lamHead + s0]);
				state[kkOff + idx] = select(0.0, kk00, s0 < t0);
				state[aaOff + idx] = a;
				state[ppOff + idx] = a * qk00;
			}
		}
		if (s1 < M) {
			let idx = (h * M + t0) * M + s1;
			if (s1 > t0) {
				state[kkOff + idx] = 0.0;
				state[aaOff + idx] = 0.0;
				state[ppOff + idx] = 0.0;
			} else {
				let a = exp(lT0 - state[lamHead + s1]);
				state[kkOff + idx] = select(0.0, kk01, s1 < t0);
				state[aaOff + idx] = a;
				state[ppOff + idx] = a * qk01;
			}
		}
	}
	if (t1 < M) {
		let lT1 = state[lamHead + t1];
		if (s0 < M) {
			let idx = (h * M + t1) * M + s0;
			if (s0 > t1) {
				state[kkOff + idx] = 0.0;
				state[aaOff + idx] = 0.0;
				state[ppOff + idx] = 0.0;
			} else {
				let a = exp(lT1 - state[lamHead + s0]);
				state[kkOff + idx] = select(0.0, kk10, s0 < t1);
				state[aaOff + idx] = a;
				state[ppOff + idx] = a * qk10;
			}
		}
		if (s1 < M) {
			let idx = (h * M + t1) * M + s1;
			if (s1 > t1) {
				state[kkOff + idx] = 0.0;
				state[aaOff + idx] = 0.0;
				state[ppOff + idx] = 0.0;
			} else {
				let a = exp(lT1 - state[lamHead + s1]);
				state[kkOff + idx] = select(0.0, kk11, s1 < t1);
				state[aaOff + idx] = a;
				state[ppOff + idx] = a * qk11;
			}
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyGramTiles',
					source: /* wgsl */ `
var<workgroup> wyGramQt: array<f32, 544>;
var<workgroup> wyGramKt: array<f32, 544>;
var<workgroup> wyGramKs: array<f32, 544>;
`,
				}),
			],
		}),
		wySolve: createWGSLProgram({
			name: 'deltaRecurBwd.wySolve',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let HC = H * M;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * shape.chunks * HC) {
		return;
	}
	let chIdx = gIdx / HC;
	let idx = gIdx % HC;
	let b = chIdx / shape.chunks;
	let ch = chIdx % shape.chunks;
	let tokBase = b * shape.rowStride + ch * M;
	let h = idx / M;
	let c = idx % M;
	let CC = M * M;
	let HCC = H * CC;
	let lamOff = shape.wyScratch + (b * shape.slotChunks + ch) * shape.scratchStride;
	let kkOff = lamOff + HC;
	let aaOff = kkOff + HCC;
	let ttOff = aaOff + 2u * HCC;
	let betaBase = shape.betaOffset + tokBase * H;
	for (var t = 0u; t < M; t += 1u) {
		let outIdx = ttOff + (h * M + t) * M + c;
		if (t < c) {
			state[outIdx] = 0.0;
			continue;
		}
		var acc = select(0.0, 1.0, t == c);
		let betaT = state[betaBase + t * H + h];
		for (var m = c; m < t; m += 1u) {
			let e = (h * M + t) * M + m;
			acc = acc - (betaT * state[aaOff + e] * state[kkOff + e]) * state[ttOff + (h * M + m) * M + c];
		}
		state[outIdx] = acc;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyProjB: createWGSLProgram({
			name: 'deltaRecurBwd.wyProjB',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let tTiles = (M + 31u) / 32u;
	let dTiles = (D + 31u) / 32u;
	let tilesPerHead = tTiles * dTiles;
	let totalTiles = shape.batch * H * tilesPerHead;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let bh = wgIdx / tilesPerHead;
	let tileRem = wgIdx % tilesPerHead;
	let b = bh / H;
	let h = bh % H;
	let tBlock = (tileRem / dTiles) * 32u;
	let dBlock = (tileRem % dTiles) * 32u;
	let tLocal = local / 16u;
	let dLocal = local % 16u;
	let cLoad = local % 16u;
	let g = h % shape.keys;
	let tokBase = b * shape.rowStride;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let HC = H * M;
	let HCD = HC * D;
	let uuOff = lamOff + HC + 6u * H * M * M;
	let ccOff = uuOff + HCD;
	let bbOff = ccOff + HCD;
	let t0 = tBlock + tLocal;
	let t1 = t0 + 16u;
	let line0 = dBlock + dLocal;
	let line1 = line0 + 16u;
	let sRowBase = shape.sInOffset + b * shape.stateStride + h * D * D;
	let sLoadRow0 = dBlock + tLocal;
	let sLoadRow1 = dBlock + tLocal + 16u;
	let tLoadRow0 = tBlock + tLocal;
	let tLoadRow1 = tBlock + tLocal + 16u;
	var u00 = emptyCompensatedSum();
	var u01 = emptyCompensatedSum();
	var u10 = emptyCompensatedSum();
	var u11 = emptyCompensatedSum();
	var c00 = emptyCompensatedSum();
	var c01 = emptyCompensatedSum();
	var c10 = emptyCompensatedSum();
	var c11 = emptyCompensatedSum();
	for (var colBase = 0u; colBase < D; colBase += 16u) {
		let col = colBase + cLoad;
		let colValid = col < D;
		if (colValid && tLoadRow0 < M) {
			let tkOff0 = ((tokBase + tLoadRow0) * shape.keys + g) * D + col;
			wyTileA[computeTileIndex(tLocal, cLoad, 16u)] = state[shape.kOffset + tkOff0];
			wyTileB[computeTileIndex(tLocal, cLoad, 16u)] = state[shape.qOffset + tkOff0];
		}
		if (colValid && tLoadRow1 < M) {
			let tkOff1 = ((tokBase + tLoadRow1) * shape.keys + g) * D + col;
			wyTileA[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[shape.kOffset + tkOff1];
			wyTileB[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[shape.qOffset + tkOff1];
		}
		if (colValid && sLoadRow0 < D) {
			wyTileC[computeTileIndex(tLocal, cLoad, 16u)] = state[sRowBase + sLoadRow0 * D + col];
		}
		if (colValid && sLoadRow1 < D) {
			wyTileC[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[sRowBase + sLoadRow1 * D + col];
		}
		workgroupBarrier();
		let kLen = min(16u, D - colBase);
		for (var kk = 0u; kk < kLen; kk += 1u) {
			let k0 = wyTileA[computeTileIndex(tLocal, kk, 16u)];
			let k1 = wyTileA[computeTileIndex(tLocal + 16u, kk, 16u)];
			let q0 = wyTileB[computeTileIndex(tLocal, kk, 16u)];
			let q1 = wyTileB[computeTileIndex(tLocal + 16u, kk, 16u)];
			let s0 = wyTileC[computeTileIndex(dLocal, kk, 16u)];
			let s1 = wyTileC[computeTileIndex(dLocal + 16u, kk, 16u)];
			u00 = pushCompensatedSum(u00, s0 * k0);
			c00 = pushCompensatedSum(c00, s0 * q0);
			u01 = pushCompensatedSum(u01, s1 * k0);
			c01 = pushCompensatedSum(c01, s1 * q0);
			u10 = pushCompensatedSum(u10, s0 * k1);
			c10 = pushCompensatedSum(c10, s0 * q1);
			u11 = pushCompensatedSum(u11, s1 * k1);
			c11 = pushCompensatedSum(c11, s1 * q1);
		}
		workgroupBarrier();
	}
	if (t0 < M) {
		let beta0 = state[shape.betaOffset + (tokBase + t0) * H + h];
		let a0 = exp(state[lamOff + h * M + t0]);
		if (line0 < D) {
			let idx00 = (h * M + t0) * D + line0;
			let uTot00 = u00.sum + u00.error;
			let cTot00 = c00.sum + c00.error;
			state[uuOff + idx00] = uTot00;
			state[ccOff + idx00] = cTot00;
			state[bbOff + idx00] = beta0 * (state[shape.vOffset + ((tokBase + t0) * H + h) * D + line0] - a0 * uTot00);
		}
		if (line1 < D) {
			let idx01 = (h * M + t0) * D + line1;
			let uTot01 = u01.sum + u01.error;
			let cTot01 = c01.sum + c01.error;
			state[uuOff + idx01] = uTot01;
			state[ccOff + idx01] = cTot01;
			state[bbOff + idx01] = beta0 * (state[shape.vOffset + ((tokBase + t0) * H + h) * D + line1] - a0 * uTot01);
		}
	}
	if (t1 < M) {
		let beta1 = state[shape.betaOffset + (tokBase + t1) * H + h];
		let a1 = exp(state[lamOff + h * M + t1]);
		if (line0 < D) {
			let idx10 = (h * M + t1) * D + line0;
			let uTot10 = u10.sum + u10.error;
			let cTot10 = c10.sum + c10.error;
			state[uuOff + idx10] = uTot10;
			state[ccOff + idx10] = cTot10;
			state[bbOff + idx10] = beta1 * (state[shape.vOffset + ((tokBase + t1) * H + h) * D + line0] - a1 * uTot10);
		}
		if (line1 < D) {
			let idx11 = (h * M + t1) * D + line1;
			let uTot11 = u11.sum + u11.error;
			let cTot11 = c11.sum + c11.error;
			state[uuOff + idx11] = uTot11;
			state[ccOff + idx11] = cTot11;
			state[bbOff + idx11] = beta1 * (state[shape.vOffset + ((tokBase + t1) * H + h) * D + line1] - a1 * uTot11);
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_COMPENSATED,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyProjBTiles',
					source: /* wgsl */ `
var<workgroup> wyTileA: array<f32, 544>;
var<workgroup> wyTileB: array<f32, 544>;
var<workgroup> wyTileC: array<f32, 544>;
`,
				}),
			],
		}),
		wySolveR: createWGSLProgram({
			name: 'deltaRecurBwd.wySolveR',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * HCD) {
		return;
	}
	let b = gIdx / HCD;
	let idx = gIdx % HCD;
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let t = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let ttOff = lamOff + HC + 3u * H * M * M;
	let bbOff = lamOff + HC + 6u * H * M * M + 2u * HCD;
	let rrOff = bbOff + HCD;
	var acc = 0.0;
	for (var s = 0u; s <= t; s += 1u) {
		acc = acc + state[ttOff + (h * M + t) * M + s] * state[bbOff + (h * M + s) * D + d];
	}
	state[rrOff + idx] = acc;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyFwdOut: createWGSLProgram({
			name: 'deltaRecurBwd.wyFwdOut',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * HCD) {
		return;
	}
	let b = gIdx / HCD;
	let idx = gIdx % HCD;
	let tokBase = b * shape.rowStride;
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let t = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let ppOff = lamOff + HC + 2u * H * M * M;
	let ccOff = lamOff + HC + 6u * H * M * M + HCD;
	let rrOff = ccOff + 2u * HCD;
	let aT = exp(state[lamOff + h * M + t]);
	var acc = aT * state[ccOff + idx];
	for (var s = 0u; s <= t; s += 1u) {
		acc = acc + state[ppOff + (h * M + t) * M + s] * state[rrOff + (h * M + s) * D + d];
	}
	let scale = bitcast<f32>(shape.scale);
	state[shape.outOffset + ((tokBase + t) * H + h) * D + d] = acc * scale;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyFwdState: createWGSLProgram({
			name: 'deltaRecurBwd.wyFwdState',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let dTiles = (D + 31u) / 32u;
	let tilesPerHead = dTiles * dTiles;
	let totalTiles = shape.batch * H * tilesPerHead;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let bh = wgIdx / tilesPerHead;
	let tileRem = wgIdx % tilesPerHead;
	let b = bh / H;
	let h = bh % H;
	let lineBlock = (tileRem / dTiles) * 32u;
	let colBlock = (tileRem % dTiles) * 32u;
	let lLocal = local / 16u;
	let cLocal = local % 16u;
	let line0 = lineBlock + lLocal;
	let line1 = line0 + 16u;
	let col0 = colBlock + cLocal;
	let col1 = col0 + 16u;
	let sRowLoad = local / 32u;
	let cColLoad = local % 32u;
	let lineLoad = lineBlock + cColLoad;
	let colLoad = colBlock + cColLoad;
	let tokBase = b * shape.rowStride;
	let g = h % shape.keys;
	let HC = H * M;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let aaOff = lamOff + HC + H * M * M;
	let rrOff = lamOff + HC + 6u * H * M * M + 3u * HC * D;
	let last = M - 1u;
	let aEnd = exp(state[lamOff + h * M + last]);
	let sIn = shape.sInOffset + b * shape.stateStride + h * D * D;
	let sOut = shape.sOutOffset + b * shape.stateStride + h * D * D;
	var acc00 = emptyCompensatedSum();
	var acc01 = emptyCompensatedSum();
	var acc10 = emptyCompensatedSum();
	var acc11 = emptyCompensatedSum();
	if (line0 < D) {
		if (col0 < D) { acc00 = pushCompensatedSum(acc00, aEnd * state[sIn + line0 * D + col0]); }
		if (col1 < D) { acc01 = pushCompensatedSum(acc01, aEnd * state[sIn + line0 * D + col1]); }
	}
	if (line1 < D) {
		if (col0 < D) { acc10 = pushCompensatedSum(acc10, aEnd * state[sIn + line1 * D + col0]); }
		if (col1 < D) { acc11 = pushCompensatedSum(acc11, aEnd * state[sIn + line1 * D + col1]); }
	}
	for (var sBase = 0u; sBase < M; sBase += 16u) {
		let sA = sBase + sRowLoad;
		let sB = sA + 8u;
		if (sA < M) {
			let eA = state[aaOff + (h * M + last) * M + sA];
			if (lineLoad < D) {
				wyFwdR[computeTileIndex(sRowLoad, cColLoad, 32u)] = eA * state[rrOff + (h * M + sA) * D + lineLoad];
			}
			if (colLoad < D) {
				wyFwdK[computeTileIndex(sRowLoad, cColLoad, 32u)] = state[shape.kOffset + ((tokBase + sA) * shape.keys + g) * D + colLoad];
			}
		}
		if (sB < M) {
			let eB = state[aaOff + (h * M + last) * M + sB];
			if (lineLoad < D) {
				wyFwdR[computeTileIndex(sRowLoad + 8u, cColLoad, 32u)] = eB * state[rrOff + (h * M + sB) * D + lineLoad];
			}
			if (colLoad < D) {
				wyFwdK[computeTileIndex(sRowLoad + 8u, cColLoad, 32u)] = state[shape.kOffset + ((tokBase + sB) * shape.keys + g) * D + colLoad];
			}
		}
		workgroupBarrier();
		let sLen = min(16u, M - sBase);
		for (var ss = 0u; ss < sLen; ss += 1u) {
			let r0 = wyFwdR[computeTileIndex(ss, lLocal, 32u)];
			let r1 = wyFwdR[computeTileIndex(ss, lLocal + 16u, 32u)];
			let k0 = wyFwdK[computeTileIndex(ss, cLocal, 32u)];
			let k1 = wyFwdK[computeTileIndex(ss, cLocal + 16u, 32u)];
			acc00 = pushCompensatedSum(acc00, r0 * k0);
			acc01 = pushCompensatedSum(acc01, r0 * k1);
			acc10 = pushCompensatedSum(acc10, r1 * k0);
			acc11 = pushCompensatedSum(acc11, r1 * k1);
		}
		workgroupBarrier();
	}
	if (line0 < D) {
		if (col0 < D) { state[sOut + line0 * D + col0] = acc00.sum + acc00.error; }
		if (col1 < D) { state[sOut + line0 * D + col1] = acc01.sum + acc01.error; }
	}
	if (line1 < D) {
		if (col0 < D) { state[sOut + line1 * D + col0] = acc10.sum + acc10.error; }
		if (col1 < D) { state[sOut + line1 * D + col1] = acc11.sum + acc11.error; }
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_COMPENSATED,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyFwdStateTiles',
					source: /* wgsl */ `
var<workgroup> wyFwdR: array<f32, 528>;
var<workgroup> wyFwdK: array<f32, 528>;
`,
				}),
			],
		}),
		wyBwdDSK: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdDSK',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let sTiles = (M + 31u) / 32u;
	let dTiles = (D + 31u) / 32u;
	let tilesPerHead = sTiles * dTiles;
	let totalTiles = shape.batch * H * tilesPerHead;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let bh = wgIdx / tilesPerHead;
	let tileRem = wgIdx % tilesPerHead;
	let b = bh / H;
	let h = bh % H;
	let sBlock = (tileRem / dTiles) * 32u;
	let dBlock = (tileRem % dTiles) * 32u;
	let sLocal = local / 16u;
	let dLocal = local % 16u;
	let cLoad = local % 16u;
	let s0 = sBlock + sLocal;
	let s1 = s0 + 16u;
	let line0 = dBlock + dLocal;
	let line1 = line0 + 16u;
	let g = h % shape.keys;
	let tokBase = b * shape.rowStride;
	let HC = H * M;
	let HCD = HC * D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let aaOff = lamOff + HC + H * M * M;
	let ppOff = aaOff + H * M * M;
	let dskOff = lamOff + HC + 6u * H * M * M + 4u * HCD;
	let drOff = dskOff + HCD;
	let dsHead = shape.dStateOffset + b * H * D * D + h * D * D;
	var dsk00 = 0.0;
	var dsk01 = 0.0;
	var dsk10 = 0.0;
	var dsk11 = 0.0;
	let dsLoadRow0 = dBlock + sLocal;
	let dsLoadRow1 = dsLoadRow0 + 16u;
	for (var colBase = 0u; colBase < D; colBase += 16u) {
		let col = colBase + cLoad;
		let colValid = col < D;
		if (colValid && s0 < M) {
			wyDskA[computeTileIndex(sLocal, cLoad, 16u)] = state[shape.kOffset + ((tokBase + s0) * shape.keys + g) * D + col];
		}
		if (colValid && s1 < M) {
			wyDskA[computeTileIndex(sLocal + 16u, cLoad, 16u)] = state[shape.kOffset + ((tokBase + s1) * shape.keys + g) * D + col];
		}
		if (colValid && dsLoadRow0 < D) {
			wyDskB[computeTileIndex(sLocal, cLoad, 16u)] = state[dsHead + dsLoadRow0 * D + col];
		}
		if (colValid && dsLoadRow1 < D) {
			wyDskB[computeTileIndex(sLocal + 16u, cLoad, 16u)] = state[dsHead + dsLoadRow1 * D + col];
		}
		workgroupBarrier();
		let cLen = min(16u, D - colBase);
		for (var cc = 0u; cc < cLen; cc += 1u) {
			let k0 = wyDskA[computeTileIndex(sLocal, cc, 16u)];
			let k1 = wyDskA[computeTileIndex(sLocal + 16u, cc, 16u)];
			let ds0 = wyDskB[computeTileIndex(dLocal, cc, 16u)];
			let ds1 = wyDskB[computeTileIndex(dLocal + 16u, cc, 16u)];
			dsk00 = dsk00 + ds0 * k0;
			dsk01 = dsk01 + ds1 * k0;
			dsk10 = dsk10 + ds0 * k1;
			dsk11 = dsk11 + ds1 * k1;
		}
		workgroupBarrier();
	}
	var dr00 = 0.0;
	var dr01 = 0.0;
	var dr10 = 0.0;
	var dr11 = 0.0;
	let aaEnd = aaOff + (h * M + (M - 1u)) * M;
	if (s0 < M) {
		let e0 = state[aaEnd + s0];
		if (line0 < D) { state[dskOff + (h * M + s0) * D + line0] = dsk00; dr00 = e0 * dsk00; }
		if (line1 < D) { state[dskOff + (h * M + s0) * D + line1] = dsk01; dr01 = e0 * dsk01; }
	}
	if (s1 < M) {
		let e1 = state[aaEnd + s1];
		if (line0 < D) { state[dskOff + (h * M + s1) * D + line0] = dsk10; dr10 = e1 * dsk10; }
		if (line1 < D) { state[dskOff + (h * M + s1) * D + line1] = dsk11; dr11 = e1 * dsk11; }
	}
	let scale = bitcast<f32>(shape.scale);
	let tRowLoad = local / 32u;
	let c32Load = local % 32u;
	let sColLoad = sBlock + c32Load;
	let dColLoad = dBlock + c32Load;
	for (var tBase = sBlock; tBase < M; tBase += 16u) {
		let tA = tBase + tRowLoad;
		let tB = tA + 8u;
		if (tA < M) {
			if (sColLoad < M) {
				wyDskA[computeTileIndex(tRowLoad, c32Load, 32u)] = state[ppOff + (h * M + tA) * M + sColLoad];
			}
			if (dColLoad < D) {
				wyDskB[computeTileIndex(tRowLoad, c32Load, 32u)] = scale * state[shape.dOutOffset + ((tokBase + tA) * H + h) * D + dColLoad];
			}
		}
		if (tB < M) {
			if (sColLoad < M) {
				wyDskA[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = state[ppOff + (h * M + tB) * M + sColLoad];
			}
			if (dColLoad < D) {
				wyDskB[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = scale * state[shape.dOutOffset + ((tokBase + tB) * H + h) * D + dColLoad];
			}
		}
		workgroupBarrier();
		let tLen = min(16u, M - tBase);
		for (var tt = 0u; tt < tLen; tt += 1u) {
			let tCur = tBase + tt;
			let ps0 = wyDskA[computeTileIndex(tt, sLocal, 32u)];
			let ps1 = wyDskA[computeTileIndex(tt, sLocal + 16u, 32u)];
			let od0 = wyDskB[computeTileIndex(tt, dLocal, 32u)];
			let od1 = wyDskB[computeTileIndex(tt, dLocal + 16u, 32u)];
			if (tCur >= s0) {
				dr00 = dr00 + ps0 * od0;
				dr01 = dr01 + ps0 * od1;
			}
			if (tCur >= s1) {
				dr10 = dr10 + ps1 * od0;
				dr11 = dr11 + ps1 * od1;
			}
		}
		workgroupBarrier();
	}
	if (s0 < M) {
		if (line0 < D) { state[drOff + (h * M + s0) * D + line0] = dr00; }
		if (line1 < D) { state[drOff + (h * M + s0) * D + line1] = dr01; }
	}
	if (s1 < M) {
		if (line0 < D) { state[drOff + (h * M + s1) * D + line0] = dr10; }
		if (line1 < D) { state[drOff + (h * M + s1) * D + line1] = dr11; }
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyBwdDSKTiles',
					source: /* wgsl */ `
var<workgroup> wyDskA: array<f32, 544>;
var<workgroup> wyDskB: array<f32, 544>;
`,
				}),
			],
		}),
		wyBwdDB: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdDB',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * HCD) {
		return;
	}
	let b = gIdx / HCD;
	let idx = gIdx % HCD;
	let tokBase = b * shape.rowStride;
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let s = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let ttOff = lamOff + HC + 3u * H * M * M;
	let drOff = lamOff + HC + 6u * H * M * M + 5u * HCD;
	let dbOff = drOff + HCD;
	var acc = 0.0;
	for (var t = s; t < M; t += 1u) {
		acc = acc + state[ttOff + (h * M + t) * M + s] * state[drOff + (h * M + t) * D + d];
	}
	state[dbOff + idx] = acc;
	state[shape.dvOffset + ((tokBase + s) * H + h) * D + d] = state[shape.betaOffset + (tokBase + s) * H + h] * acc;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyBwdPairs: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdPairs',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let mTiles = (M + 31u) / 32u;
	let tilesPerHead = mTiles * mTiles;
	let batchTiles = H * tilesPerHead;
	let totalTiles = shape.batch * batchTiles;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let b = wgIdx / batchTiles;
	let rem0 = wgIdx % batchTiles;
	let h = rem0 / tilesPerHead;
	let tileRem = rem0 % tilesPerHead;
	let tTile = tileRem / mTiles;
	let sTile = tileRem % mTiles;
	let tBlock = tTile * 32u;
	let sBlock = sTile * 32u;
	let tLocal = local / 16u;
	let sLocal = local % 16u;
	let t0 = tBlock + tLocal;
	let t1 = t0 + 16u;
	let s0 = sBlock + sLocal;
	let s1 = s0 + 16u;
	let tokBase = b * shape.rowStride;
	let CC = M * M;
	let HCC = H * CC;
	let HC = H * M;
	let HCD = HC * D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let dpOff = lamOff + HC + 4u * HCC;
	let dlOff = dpOff + HCC;
	if (sTile > tTile) {
		if (t0 < M) {
			if (s0 < M) { let i00 = (h * M + t0) * M + s0; state[dpOff + i00] = 0.0; state[dlOff + i00] = 0.0; }
			if (s1 < M) { let i01 = (h * M + t0) * M + s1; state[dpOff + i01] = 0.0; state[dlOff + i01] = 0.0; }
		}
		if (t1 < M) {
			if (s0 < M) { let i10 = (h * M + t1) * M + s0; state[dpOff + i10] = 0.0; state[dlOff + i10] = 0.0; }
			if (s1 < M) { let i11 = (h * M + t1) * M + s1; state[dpOff + i11] = 0.0; state[dlOff + i11] = 0.0; }
		}
		return;
	}
	let rrOff = lamOff + HC + 6u * HCC + 3u * HCD;
	let dbOff = rrOff + 3u * HCD;
	let scale = bitcast<f32>(shape.scale);
	let cLoad = local % 16u;
	let tLoad0 = tBlock + tLocal;
	let tLoad1 = tLoad0 + 16u;
	let sLoad0 = sBlock + tLocal;
	let sLoad1 = sLoad0 + 16u;
	var or00 = 0.0;
	var or01 = 0.0;
	var or10 = 0.0;
	var or11 = 0.0;
	var dbr00 = 0.0;
	var dbr01 = 0.0;
	var dbr10 = 0.0;
	var dbr11 = 0.0;
	for (var dBase = 0u; dBase < D; dBase += 16u) {
		let d = dBase + cLoad;
		let dValid = d < D;
		if (dValid && tLoad0 < M) {
			wyPairsO[computeTileIndex(tLocal, cLoad, 16u)] = scale * state[shape.dOutOffset + ((tokBase + tLoad0) * H + h) * D + d];
			wyPairsDB[computeTileIndex(tLocal, cLoad, 16u)] = state[dbOff + (h * M + tLoad0) * D + d];
		}
		if (dValid && tLoad1 < M) {
			wyPairsO[computeTileIndex(tLocal + 16u, cLoad, 16u)] = scale * state[shape.dOutOffset + ((tokBase + tLoad1) * H + h) * D + d];
			wyPairsDB[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[dbOff + (h * M + tLoad1) * D + d];
		}
		if (dValid && sLoad0 < M) {
			wyPairsR[computeTileIndex(tLocal, cLoad, 16u)] = state[rrOff + (h * M + sLoad0) * D + d];
		}
		if (dValid && sLoad1 < M) {
			wyPairsR[computeTileIndex(tLocal + 16u, cLoad, 16u)] = state[rrOff + (h * M + sLoad1) * D + d];
		}
		workgroupBarrier();
		let dLen = min(16u, D - dBase);
		for (var dd = 0u; dd < dLen; dd += 1u) {
			let o0 = wyPairsO[computeTileIndex(tLocal, dd, 16u)];
			let o1 = wyPairsO[computeTileIndex(tLocal + 16u, dd, 16u)];
			let db0 = wyPairsDB[computeTileIndex(tLocal, dd, 16u)];
			let db1 = wyPairsDB[computeTileIndex(tLocal + 16u, dd, 16u)];
			let r0 = wyPairsR[computeTileIndex(sLocal, dd, 16u)];
			let r1 = wyPairsR[computeTileIndex(sLocal + 16u, dd, 16u)];
			or00 = or00 + o0 * r0;
			dbr00 = dbr00 + db0 * r0;
			or01 = or01 + o0 * r1;
			dbr01 = dbr01 + db0 * r1;
			or10 = or10 + o1 * r0;
			dbr10 = dbr10 + db1 * r0;
			or11 = or11 + o1 * r1;
			dbr11 = dbr11 + db1 * r1;
		}
		workgroupBarrier();
	}
	if (t0 < M) {
		if (s0 < M) {
			let idx = (h * M + t0) * M + s0;
			if (s0 > t0) { state[dpOff + idx] = 0.0; state[dlOff + idx] = 0.0; }
			else { state[dpOff + idx] = or00; state[dlOff + idx] = select(0.0, -dbr00, s0 < t0); }
		}
		if (s1 < M) {
			let idx = (h * M + t0) * M + s1;
			if (s1 > t0) { state[dpOff + idx] = 0.0; state[dlOff + idx] = 0.0; }
			else { state[dpOff + idx] = or01; state[dlOff + idx] = select(0.0, -dbr01, s1 < t0); }
		}
	}
	if (t1 < M) {
		if (s0 < M) {
			let idx = (h * M + t1) * M + s0;
			if (s0 > t1) { state[dpOff + idx] = 0.0; state[dlOff + idx] = 0.0; }
			else { state[dpOff + idx] = or10; state[dlOff + idx] = select(0.0, -dbr10, s0 < t1); }
		}
		if (s1 < M) {
			let idx = (h * M + t1) * M + s1;
			if (s1 > t1) { state[dpOff + idx] = 0.0; state[dlOff + idx] = 0.0; }
			else { state[dpOff + idx] = or11; state[dlOff + idx] = select(0.0, -dbr11, s1 < t1); }
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyBwdPairsTiles',
					source: /* wgsl */ `
var<workgroup> wyPairsO: array<f32, 544>;
var<workgroup> wyPairsDB: array<f32, 544>;
var<workgroup> wyPairsR: array<f32, 544>;
`,
				}),
			],
		}),
		wyBwdQK: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdQK',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let uTiles = (M + 31u) / 32u;
	let dTiles = (D + 31u) / 32u;
	let tilesPerHead = uTiles * dTiles;
	let totalTiles = shape.batch * H * tilesPerHead;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let bh = wgIdx / tilesPerHead;
	let tileRem = wgIdx % tilesPerHead;
	let b = bh / H;
	let h = bh % H;
	let uBlock = (tileRem / dTiles) * 32u;
	let colBlock = (tileRem % dTiles) * 32u;
	let uLocal = local / 16u;
	let colLocal = local % 16u;
	let u0 = uBlock + uLocal;
	let u1 = u0 + 16u;
	let col0 = colBlock + colLocal;
	let col1 = col0 + 16u;
	let g = h % shape.keys;
	let tokBase = b * shape.rowStride;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let aaOff = lamOff + HC + HCC;
	let dpOff = lamOff + HC + 4u * HCC;
	let dlOff = dpOff + HCC;
	let rrOff = lamOff + HC + 6u * HCC + 3u * HCD;
	let dbOff = rrOff + 3u * HCD;
	let scale = bitcast<f32>(shape.scale);
	let sHead = shape.sInOffset + b * shape.stateStride + h * D * D;
	let dsHead = shape.dStateOffset + b * H * D * D + h * D * D;
	let lamM1 = state[lamOff + h * M + (M - 1u)];
	let u0Safe = min(u0, M - 1u);
	let u1Safe = min(u1, M - 1u);
	let aU0 = select(0.0, exp(state[lamOff + h * M + u0Safe]), u0 < M);
	let aU1 = select(0.0, exp(state[lamOff + h * M + u1Safe]), u1 < M);
	let eU0 = select(0.0, exp(lamM1 - state[lamOff + h * M + u0Safe]), u0 < M);
	let eU1 = select(0.0, exp(lamM1 - state[lamOff + h * M + u1Safe]), u1 < M);
	let betaU0 = select(0.0, state[shape.betaOffset + (tokBase + u0Safe) * H + h], u0 < M);
	let betaU1 = select(0.0, state[shape.betaOffset + (tokBase + u1Safe) * H + h], u1 < M);
	var dq00 = 0.0;
	var dq01 = 0.0;
	var dq10 = 0.0;
	var dq11 = 0.0;
	var dk00 = 0.0;
	var dk01 = 0.0;
	var dk10 = 0.0;
	var dk11 = 0.0;
	let r8Load = local / 32u;
	let c32Load = local % 32u;
	let colLoad = colBlock + c32Load;
	let c16Load = local % 16u;
	for (var lineBase = 0u; lineBase < D; lineBase += 16u) {
		let lineA = lineBase + r8Load;
		let lineB = lineA + 8u;
		if (colLoad < D) {
			if (lineA < D) {
				wyQkS[computeTileIndex(r8Load, c32Load, 32u)] = state[sHead + lineA * D + colLoad];
				wyQkDS[computeTileIndex(r8Load, c32Load, 32u)] = state[dsHead + lineA * D + colLoad];
			}
			if (lineB < D) {
				wyQkS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[sHead + lineB * D + colLoad];
				wyQkDS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[dsHead + lineB * D + colLoad];
			}
		}
		let lCol = lineBase + c16Load;
		let lValid = lCol < D;
		if (lValid && u0 < M) {
			wyQkO[computeTileIndex(uLocal, c16Load, 16u)] = scale * state[shape.dOutOffset + ((tokBase + u0) * H + h) * D + lCol];
			wyQkR[computeTileIndex(uLocal, c16Load, 16u)] = state[rrOff + (h * M + u0) * D + lCol];
			wyQkDB[computeTileIndex(uLocal, c16Load, 16u)] = state[dbOff + (h * M + u0) * D + lCol];
		}
		if (lValid && u1 < M) {
			wyQkO[computeTileIndex(uLocal + 16u, c16Load, 16u)] = scale * state[shape.dOutOffset + ((tokBase + u1) * H + h) * D + lCol];
			wyQkR[computeTileIndex(uLocal + 16u, c16Load, 16u)] = state[rrOff + (h * M + u1) * D + lCol];
			wyQkDB[computeTileIndex(uLocal + 16u, c16Load, 16u)] = state[dbOff + (h * M + u1) * D + lCol];
		}
		workgroupBarrier();
		let lineLen = min(16u, D - lineBase);
		for (var ll = 0u; ll < lineLen; ll += 1u) {
			let s0 = wyQkS[computeTileIndex(ll, colLocal, 32u)];
			let s1 = wyQkS[computeTileIndex(ll, colLocal + 16u, 32u)];
			let ds0 = wyQkDS[computeTileIndex(ll, colLocal, 32u)];
			let ds1 = wyQkDS[computeTileIndex(ll, colLocal + 16u, 32u)];
			let o0 = wyQkO[computeTileIndex(uLocal, ll, 16u)];
			let o1 = wyQkO[computeTileIndex(uLocal + 16u, ll, 16u)];
			let r0 = wyQkR[computeTileIndex(uLocal, ll, 16u)];
			let r1 = wyQkR[computeTileIndex(uLocal + 16u, ll, 16u)];
			let db0 = wyQkDB[computeTileIndex(uLocal, ll, 16u)];
			let db1 = wyQkDB[computeTileIndex(uLocal + 16u, ll, 16u)];
			dq00 = dq00 + aU0 * s0 * o0;
			dk00 = dk00 + eU0 * ds0 * r0 - aU0 * s0 * (betaU0 * db0);
			dq01 = dq01 + aU0 * s1 * o0;
			dk01 = dk01 + eU0 * ds1 * r0 - aU0 * s1 * (betaU0 * db0);
			dq10 = dq10 + aU1 * s0 * o1;
			dk10 = dk10 + eU1 * ds0 * r1 - aU1 * s0 * (betaU1 * db1);
			dq11 = dq11 + aU1 * s1 * o1;
			dk11 = dk11 + eU1 * ds1 * r1 - aU1 * s1 * (betaU1 * db1);
		}
		workgroupBarrier();
	}
	// Loop 2: s in [0..u], qk update for dq
	let uMaxBlock = min(M, uBlock + 32u);
	for (var sBase = 0u; sBase < uMaxBlock; sBase += 16u) {
		let sA = sBase + r8Load;
		let sB = sA + 8u;
		if (colLoad < D) {
			if (sA < M) { wyQkS[computeTileIndex(r8Load, c32Load, 32u)] = state[shape.kOffset + ((tokBase + sA) * shape.keys + g) * D + colLoad]; }
			if (sB < M) { wyQkS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[shape.kOffset + ((tokBase + sB) * shape.keys + g) * D + colLoad]; }
		}
		let sCol = sBase + c16Load;
		if (sCol < M) {
			if (u0 < M) {
				let e0 = (h * M + u0) * M + sCol;
				wyQkO[computeTileIndex(uLocal, c16Load, 16u)] = state[aaOff + e0] * state[dpOff + e0];
			}
			if (u1 < M) {
				let e1 = (h * M + u1) * M + sCol;
				wyQkO[computeTileIndex(uLocal + 16u, c16Load, 16u)] = state[aaOff + e1] * state[dpOff + e1];
			}
		}
		workgroupBarrier();
		let sLen = min(16u, M - sBase);
		for (var ss = 0u; ss < sLen; ss += 1u) {
			let sCur = sBase + ss;
			let k0 = wyQkS[computeTileIndex(ss, colLocal, 32u)];
			let k1 = wyQkS[computeTileIndex(ss, colLocal + 16u, 32u)];
			if (sCur <= u0) {
				let cf0 = wyQkO[computeTileIndex(uLocal, ss, 16u)];
				dq00 = dq00 + cf0 * k0;
				dq01 = dq01 + cf0 * k1;
			}
			if (sCur <= u1) {
				let cf1 = wyQkO[computeTileIndex(uLocal + 16u, ss, 16u)];
				dq10 = dq10 + cf1 * k0;
				dq11 = dq11 + cf1 * k1;
			}
		}
		workgroupBarrier();
	}
	// Loop 3: t in [u..M), q into dk
	for (var tBase = uBlock; tBase < M; tBase += 16u) {
		let tA = tBase + r8Load;
		let tB = tA + 8u;
		if (colLoad < D) {
			if (tA < M) { wyQkS[computeTileIndex(r8Load, c32Load, 32u)] = state[shape.qOffset + ((tokBase + tA) * shape.keys + g) * D + colLoad]; }
			if (tB < M) { wyQkS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[shape.qOffset + ((tokBase + tB) * shape.keys + g) * D + colLoad]; }
		}
		let tCol = tBase + c16Load;
		if (tCol < M) {
			if (u0 < M) {
				let e0 = (h * M + tCol) * M + u0;
				wyQkO[computeTileIndex(uLocal, c16Load, 16u)] = state[aaOff + e0] * state[dpOff + e0];
			}
			if (u1 < M) {
				let e1 = (h * M + tCol) * M + u1;
				wyQkO[computeTileIndex(uLocal + 16u, c16Load, 16u)] = state[aaOff + e1] * state[dpOff + e1];
			}
		}
		workgroupBarrier();
		let tLen = min(16u, M - tBase);
		for (var tt = 0u; tt < tLen; tt += 1u) {
			let tCur = tBase + tt;
			let q0 = wyQkS[computeTileIndex(tt, colLocal, 32u)];
			let q1 = wyQkS[computeTileIndex(tt, colLocal + 16u, 32u)];
			if (tCur >= u0) {
				let cf0 = wyQkO[computeTileIndex(uLocal, tt, 16u)];
				dk00 = dk00 + cf0 * q0;
				dk01 = dk01 + cf0 * q1;
			}
			if (tCur >= u1) {
				let cf1 = wyQkO[computeTileIndex(uLocal + 16u, tt, 16u)];
				dk10 = dk10 + cf1 * q0;
				dk11 = dk11 + cf1 * q1;
			}
		}
		workgroupBarrier();
	}
	// Loop 4: s in [0..u), dl into dk
	for (var sBase = 0u; sBase < uMaxBlock; sBase += 16u) {
		let sA = sBase + r8Load;
		let sB = sA + 8u;
		if (colLoad < D) {
			if (sA < M) { wyQkS[computeTileIndex(r8Load, c32Load, 32u)] = state[shape.kOffset + ((tokBase + sA) * shape.keys + g) * D + colLoad]; }
			if (sB < M) { wyQkS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[shape.kOffset + ((tokBase + sB) * shape.keys + g) * D + colLoad]; }
		}
		let sCol = sBase + c16Load;
		if (sCol < M) {
			if (u0 < M) {
				let e0 = (h * M + u0) * M + sCol;
				wyQkO[computeTileIndex(uLocal, c16Load, 16u)] = betaU0 * state[aaOff + e0] * state[dlOff + e0];
			}
			if (u1 < M) {
				let e1 = (h * M + u1) * M + sCol;
				wyQkO[computeTileIndex(uLocal + 16u, c16Load, 16u)] = betaU1 * state[aaOff + e1] * state[dlOff + e1];
			}
		}
		workgroupBarrier();
		let sLen = min(16u, M - sBase);
		for (var ss = 0u; ss < sLen; ss += 1u) {
			let sCur = sBase + ss;
			let k0 = wyQkS[computeTileIndex(ss, colLocal, 32u)];
			let k1 = wyQkS[computeTileIndex(ss, colLocal + 16u, 32u)];
			if (sCur < u0) {
				let cf0 = wyQkO[computeTileIndex(uLocal, ss, 16u)];
				dk00 = dk00 + cf0 * k0;
				dk01 = dk01 + cf0 * k1;
			}
			if (sCur < u1) {
				let cf1 = wyQkO[computeTileIndex(uLocal + 16u, ss, 16u)];
				dk10 = dk10 + cf1 * k0;
				dk11 = dk11 + cf1 * k1;
			}
		}
		workgroupBarrier();
	}
	// Loop 5: t in (u..M), dl into dk
	for (var tBase = uBlock; tBase < M; tBase += 16u) {
		let tA = tBase + r8Load;
		let tB = tA + 8u;
		if (colLoad < D) {
			if (tA < M) { wyQkS[computeTileIndex(r8Load, c32Load, 32u)] = state[shape.kOffset + ((tokBase + tA) * shape.keys + g) * D + colLoad]; }
			if (tB < M) { wyQkS[computeTileIndex(r8Load + 8u, c32Load, 32u)] = state[shape.kOffset + ((tokBase + tB) * shape.keys + g) * D + colLoad]; }
		}
		let tCol = tBase + c16Load;
		if (tCol < M) {
			let betaT = state[shape.betaOffset + (tokBase + tCol) * H + h];
			if (u0 < M) {
				let e0 = (h * M + tCol) * M + u0;
				wyQkO[computeTileIndex(uLocal, c16Load, 16u)] = betaT * state[aaOff + e0] * state[dlOff + e0];
			}
			if (u1 < M) {
				let e1 = (h * M + tCol) * M + u1;
				wyQkO[computeTileIndex(uLocal + 16u, c16Load, 16u)] = betaT * state[aaOff + e1] * state[dlOff + e1];
			}
		}
		workgroupBarrier();
		let tLen = min(16u, M - tBase);
		for (var tt = 0u; tt < tLen; tt += 1u) {
			let tCur = tBase + tt;
			let k0 = wyQkS[computeTileIndex(tt, colLocal, 32u)];
			let k1 = wyQkS[computeTileIndex(tt, colLocal + 16u, 32u)];
			if (tCur > u0) {
				let cf0 = wyQkO[computeTileIndex(uLocal, tt, 16u)];
				dk00 = dk00 + cf0 * k0;
				dk01 = dk01 + cf0 * k1;
			}
			if (tCur > u1) {
				let cf1 = wyQkO[computeTileIndex(uLocal + 16u, tt, 16u)];
				dk10 = dk10 + cf1 * k0;
				dk11 = dk11 + cf1 * k1;
			}
		}
		workgroupBarrier();
	}
	if (u0 < M) {
		if (col0 < D) {
			let idx00 = ((tokBase + u0) * H + h) * D + col0;
			state[shape.dqHeadOffset + idx00] = dq00;
			state[shape.dkHeadOffset + idx00] = dk00;
		}
		if (col1 < D) {
			let idx01 = ((tokBase + u0) * H + h) * D + col1;
			state[shape.dqHeadOffset + idx01] = dq01;
			state[shape.dkHeadOffset + idx01] = dk01;
		}
	}
	if (u1 < M) {
		if (col0 < D) {
			let idx10 = ((tokBase + u1) * H + h) * D + col0;
			state[shape.dqHeadOffset + idx10] = dq10;
			state[shape.dkHeadOffset + idx10] = dk10;
		}
		if (col1 < D) {
			let idx11 = ((tokBase + u1) * H + h) * D + col1;
			state[shape.dqHeadOffset + idx11] = dq11;
			state[shape.dkHeadOffset + idx11] = dk11;
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyBwdQKTiles',
					source: /* wgsl */ `
var<workgroup> wyQkS: array<f32, 528>;
var<workgroup> wyQkDS: array<f32, 528>;
var<workgroup> wyQkO: array<f32, 544>;
var<workgroup> wyQkR: array<f32, 544>;
var<workgroup> wyQkDB: array<f32, 544>;
`,
				}),
			],
		}),
		wyBwdBetaLam: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdBetaLam',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * HC) {
		return;
	}
	let b = gIdx / HC;
	let idx = gIdx % HC;
	let tokBase = b * shape.rowStride;
	let h = idx / M;
	let u = idx % M;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let kkOff = lamOff + HC;
	let aaOff = kkOff + HCC;
	let ppOff = aaOff + HCC;
	let dpOff = ppOff + 2u * HCC;
	let dlOff = dpOff + HCC;
	let uuOff = lamOff + HC + 6u * HCC;
	let ccOff = uuOff + HCD;
	let rrOff = ccOff + 2u * HCD;
	let dskOff = rrOff + HCD;
	let dbOff = dskOff + 2u * HCD;
	let dlamOff = dbOff + HCD;
	let rdskOff = dlamOff + HC;
	let aU = exp(state[lamOff + h * M + u]);
	let eU = exp(state[lamOff + h * M + (M - 1u)] - state[lamOff + h * M + u]);
	let betaU = state[shape.betaOffset + (tokBase + u) * H + h];
	let scale = bitcast<f32>(shape.scale);
	let hdBase = (h * M + u) * D;
	let tokenBase = ((tokBase + u) * H + h) * D;
	var dBetaAcc = 0.0;
	var dlamAcc = 0.0;
	var rdskDot = 0.0;
	for (var d = 0u; d < D; d += 1u) {
		let uVal = state[uuOff + hdBase + d];
		let dbVal = state[dbOff + hdBase + d];
		let rVal = state[rrOff + hdBase + d];
		let oScaled = scale * state[shape.dOutOffset + tokenBase + d];
		dBetaAcc = dBetaAcc + dbVal * (state[shape.vOffset + tokenBase + d] - aU * uVal);
		dlamAcc = dlamAcc + aU * (oScaled * state[ccOff + hdBase + d] - (betaU * dbVal) * uVal);
		rdskDot = rdskDot + rVal * state[dskOff + hdBase + d];
	}
	let rdsk = eU * rdskDot;
	state[rdskOff + h * M + u] = rdsk;
	dlamAcc = dlamAcc - select(0.0, rdsk, u + 1u < M);
	for (var s = 0u; s < u; s += 1u) {
		let e = (h * M + u) * M + s;
		let aaE = state[aaOff + e];
		let kkE = state[kkOff + e];
		let dlE = state[dlOff + e];
		dBetaAcc = dBetaAcc + aaE * kkE * dlE;
		dlamAcc = dlamAcc + state[ppOff + e] * state[dpOff + e] + betaU * aaE * kkE * dlE;
	}
	for (var t = u + 1u; t < M; t += 1u) {
		let e = (h * M + t) * M + u;
		let betaT = state[shape.betaOffset + (tokBase + t) * H + h];
		dlamAcc = dlamAcc - (state[ppOff + e] * state[dpOff + e] + betaT * state[aaOff + e] * state[kkOff + e] * state[dlOff + e]);
	}
	state[shape.dBetaOffset + (tokBase + u) * H + h] = dBetaAcc;
	state[dlamOff + h * M + u] = dlamAcc;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
		wyBwdLogSuffix: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdLogSuffix',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let bh = readPlace(dispatch);
	let H = shape.values;
	let live = bh < shape.batch * H;
	let b = bh / H;
	let h = bh % H;
	let M = shape.count;
	let D = shape.width;
	let DD = D * D;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let tokBase = b * shape.rowStride;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let dlamOff = lamOff + HC + 6u * HCC + 7u * HCD;
	let rdskOff = dlamOff + HC;
	var part = 0.0;
	if (live) {
		let sBase = shape.sInOffset + b * shape.stateStride + h * DD;
		let dsBase = shape.dStateOffset + b * H * DD + h * DD;
		for (var i = local; i < DD; i += 64u) {
			part = part + state[dsBase + i] * state[sBase + i];
		}
	}
	let daEndState = sumPartials(invocation, part);
	if (live && local == 0u && M > 0u) {
		var rdskTotal = 0.0;
		for (var s = 0u; s + 1u < M; s += 1u) {
			rdskTotal = rdskTotal + state[rdskOff + h * M + s];
		}
		let last = M - 1u;
		let aEnd = exp(state[lamOff + h * M + last]);
		state[dlamOff + h * M + last] = state[dlamOff + h * M + last] + aEnd * daEndState + rdskTotal;
		var suffix = 0.0;
		for (var rev = 0u; rev < M; rev += 1u) {
			let t = last - rev;
			suffix = suffix + state[dlamOff + h * M + t];
			state[shape.dLogOffset + (tokBase + t) * H + h] = suffix;
		}
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE, WGSL_SUM],
		}),
		wyBwdStateUpdate: createWGSLProgram({
			name: 'deltaRecurBwd.wyBwdStateUpdate',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let dTiles = (D + 31u) / 32u;
	let tilesPerHead = dTiles * dTiles;
	let totalTiles = shape.batch * H * tilesPerHead;
	let wgIdx = readPlace(dispatch);
	if (wgIdx >= totalTiles) {
		return;
	}
	let bh = wgIdx / tilesPerHead;
	let tileRem = wgIdx % tilesPerHead;
	let b = bh / H;
	let h = bh % H;
	let lineBlock = (tileRem / dTiles) * 32u;
	let colBlock = (tileRem % dTiles) * 32u;
	let lLocal = local / 16u;
	let cLocal = local % 16u;
	let line0 = lineBlock + lLocal;
	let line1 = line0 + 16u;
	let col0 = colBlock + cLocal;
	let col1 = col0 + 16u;
	let tRowLoad = local / 32u;
	let c32Load = local % 32u;
	let lineLoad = lineBlock + c32Load;
	let colLoad = colBlock + c32Load;
	let tokBase = b * shape.rowStride;
	let g = h % shape.keys;
	let DD = D * D;
	let HDD = H * DD;
	let lamOff = shape.wyScratch + b * shape.slotChunks * shape.scratchStride;
	let dStateHead = shape.dStateOffset + b * HDD + h * DD;
	let scale = bitcast<f32>(shape.scale);
	let aEnd = exp(state[lamOff + h * M + (M - 1u)]);
	var acc00 = select(0.0, aEnd * state[dStateHead + line0 * D + col0], line0 < D && col0 < D);
	var acc01 = select(0.0, aEnd * state[dStateHead + line0 * D + col1], line0 < D && col1 < D);
	var acc10 = select(0.0, aEnd * state[dStateHead + line1 * D + col0], line1 < D && col0 < D);
	var acc11 = select(0.0, aEnd * state[dStateHead + line1 * D + col1], line1 < D && col1 < D);
	for (var tBase = 0u; tBase < M; tBase += 16u) {
		if (local < 16u && tBase + local < M) {
			wyStATile[local] = exp(state[lamOff + h * M + tBase + local]);
		}
		let tA = tBase + tRowLoad;
		let tB = tA + 8u;
		if (tA < M) {
			if (lineLoad < D) {
				let hOffA = ((tokBase + tA) * H + h) * D + lineLoad;
				wyStOut[computeTileIndex(tRowLoad, c32Load, 32u)] = scale * state[shape.dOutOffset + hOffA];
				wyStDV[computeTileIndex(tRowLoad, c32Load, 32u)] = state[shape.dvOffset + hOffA];
			}
			if (colLoad < D) {
				let kOffA = ((tokBase + tA) * shape.keys + g) * D + colLoad;
				wyStQ[computeTileIndex(tRowLoad, c32Load, 32u)] = state[shape.qOffset + kOffA];
				wyStK[computeTileIndex(tRowLoad, c32Load, 32u)] = state[shape.kOffset + kOffA];
			}
		}
		if (tB < M) {
			if (lineLoad < D) {
				let hOffB = ((tokBase + tB) * H + h) * D + lineLoad;
				wyStOut[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = scale * state[shape.dOutOffset + hOffB];
				wyStDV[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = state[shape.dvOffset + hOffB];
			}
			if (colLoad < D) {
				let kOffB = ((tokBase + tB) * shape.keys + g) * D + colLoad;
				wyStQ[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = state[shape.qOffset + kOffB];
				wyStK[computeTileIndex(tRowLoad + 8u, c32Load, 32u)] = state[shape.kOffset + kOffB];
			}
		}
		workgroupBarrier();
		let tLen = min(16u, M - tBase);
		for (var tt = 0u; tt < tLen; tt += 1u) {
			let aT = wyStATile[tt];
			let o0 = wyStOut[computeTileIndex(tt, lLocal, 32u)];
			let o1 = wyStOut[computeTileIndex(tt, lLocal + 16u, 32u)];
			let dv0 = wyStDV[computeTileIndex(tt, lLocal, 32u)];
			let dv1 = wyStDV[computeTileIndex(tt, lLocal + 16u, 32u)];
			let q0 = wyStQ[computeTileIndex(tt, cLocal, 32u)];
			let q1 = wyStQ[computeTileIndex(tt, cLocal + 16u, 32u)];
			let k0 = wyStK[computeTileIndex(tt, cLocal, 32u)];
			let k1 = wyStK[computeTileIndex(tt, cLocal + 16u, 32u)];
			acc00 = acc00 + aT * (o0 * q0 - dv0 * k0);
			acc01 = acc01 + aT * (o0 * q1 - dv0 * k1);
			acc10 = acc10 + aT * (o1 * q0 - dv1 * k0);
			acc11 = acc11 + aT * (o1 * q1 - dv1 * k1);
		}
		workgroupBarrier();
	}
	if (line0 < D) {
		if (col0 < D) { state[dStateHead + line0 * D + col0] = acc00; }
		if (col1 < D) { state[dStateHead + line0 * D + col1] = acc01; }
	}
	if (line1 < D) {
		if (col0 < D) { state[dStateHead + line1 * D + col0] = acc10; }
		if (col1 < D) { state[dStateHead + line1 * D + col1] = acc11; }
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [
				WGSL_PLACE,
				WGSL_TILE,
				createWGSLFragment({
					name: 'wyBwdStateUpdateTiles',
					source: /* wgsl */ `
var<workgroup> wyStOut: array<f32, 528>;
var<workgroup> wyStDV: array<f32, 528>;
var<workgroup> wyStQ: array<f32, 528>;
var<workgroup> wyStK: array<f32, 528>;
var<workgroup> wyStATile: array<f32, 16>;
`,
				}),
			],
		}),
		reduceGrouped: createWGSLProgram({
			name: 'deltaRecurBwd.reduceGrouped',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let kw = shape.keys * shape.width;
	let seqTotal = shape.count * kw;
	let gIdx = readPlace(dispatch) * 64u + local;
	if (gIdx >= shape.batch * seqTotal) {
		return;
	}
	let b = gIdx / seqTotal;
	let idx = gIdx % seqTotal;
	let tokBase = b * shape.rowStride;
	let t = idx / kw;
	let rem = idx % kw;
	let g = rem / shape.width;
	let col = rem % shape.width;
	let dqHeadOff = shape.dqHeadOffset + tokBase * shape.values * shape.width;
	let dkHeadOff = shape.dkHeadOffset + tokBase * shape.values * shape.width;
	let qOff = shape.qOffset + tokBase * kw;
	let kOff = shape.kOffset + tokBase * kw;
	var dqSum = 0.0;
	var dkSum = 0.0;
	for (var h = g; h < shape.values; h += shape.keys) {
		let off = (t * shape.values + h) * shape.width + col;
		dqSum = dqSum + state[dqHeadOff + off];
		dkSum = dkSum + state[dkHeadOff + off];
	}
	state[qOff + idx] = dqSum;
	state[kOff + idx] = dkSum;
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaRecurBwd },
			uses: [WGSL_PLACE],
		}),
	}),
	deltaDecayBwd: Object.freeze({
		logDecayFwd: createWGSLProgram({
			name: 'deltaDecayBwd.logDecayFwd',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let h = readPlace(dispatch) * 64u + local;
	if (h >= shape.values) {
		return;
	}
	let bVal = bitcast<f32>(biases[shape.biasOffset + h]);
	let aVal = bitcast<f32>(factors[shape.factorOffset + h]);
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.values + h;
		let z = state[shape.alphaRaw + idx] + bVal;
		let sp = computeSoftplus(z);
		state[shape.dDecay + idx] = sp * aVal;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				biases: { access: 'read', element: 'u32' },
				factors: { access: 'read', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaDecayBwd },
			uses: [WGSL_PLACE, WGSL_MATH],
		}),
		main: createWGSLProgram({
			name: 'deltaDecayBwd.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let h = readPlace(dispatch) * 64u + local;
	if (h >= shape.values) {
		return;
	}
	let bVal = bitcast<f32>(biases[shape.biasOffset + h]);
	let aVal = bitcast<f32>(factors[shape.factorOffset + h]);
	var biasAcc = 0.0;
	var factorAcc = 0.0;
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.values + h;
		let b = state[shape.betaSig + idx];
		state[shape.dBetaRaw + idx] = state[shape.dBeta + idx] * b * (1.0 - b);
		let z = state[shape.alphaRaw + idx] + bVal;
		let sp = computeSoftplus(z);
		let dLog = state[shape.dDecay + idx];
		let ds = dLog * aVal;
		let spPrime = select(1.0, computeSigmoid(z), z <= 20.0);
		let dAlpha = ds * spPrime;
		state[shape.dAlphaRaw + idx] = dAlpha;
		biasAcc = biasAcc + dAlpha;
		factorAcc = factorAcc + dLog * sp;
	}
	if (shape.writeBias == 1u) {
		let dst = shape.dBiasOffset + h;
		grads[dst] = grads[dst] + biasAcc;
	}
	if (shape.writeFactor == 1u) {
		let dst = shape.dFactorOffset + h;
		grads[dst] = grads[dst] + factorAcc;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				biases: { access: 'read', element: 'u32' },
				factors: { access: 'read', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.deltaDecayBwd },
			uses: [WGSL_PLACE, WGSL_MATH],
		}),
	}),
	scatterEmb: Object.freeze({
		main: createWGSLProgram({
			name: 'scatterEmb.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let lane = dispatch.workgroup_id.x * 64u + local;
	let live = lane < shape.dimension;
	let stripe = dispatch.workgroup_id.y;
	let stripes = max(1u, dispatch.num_workgroups.y);
	let mask = stripes - 1u;
	let pow2 = (stripes & mask) == 0u;
	for (var tBase = 0u; tBase < shape.count; tBase += 64u) {
		let tileLen = min(64u, shape.count - tBase);
		if (local < tileLen) {
			let t = tBase + local;
			var tokId = tokens[shape.tokensOffset + t];
			if (shape.seqLen > 0u) {
				let exIdx = t / shape.seqLen;
				let posInEx = t - exIdx * shape.seqLen;
				if (posInEx >= tokens[shape.lengthsOffset + exIdx]) {
					tokId = 0xffffffffu;
				}
			}
			tokTile[local] = tokId;
		}
		workgroupBarrier();
		if (live) {
			if (pow2) {
				for (var k = 0u; k < tileLen; k += 1u) {
					let id = tokTile[k];
					if (id != 0xffffffffu && id >= shape.vocabStart && id < shape.vocabEnd && (id & mask) == stripe) {
						let dst = shape.destination + (id - shape.vocabStart) * shape.dimension + lane;
						grads[dst] = grads[dst] + state[shape.dResidual + (tBase + k) * shape.dimension + lane];
					}
				}
			} else {
				for (var k = 0u; k < tileLen; k += 1u) {
					let id = tokTile[k];
					if (id != 0xffffffffu && id >= shape.vocabStart && id < shape.vocabEnd && (id % stripes) == stripe) {
						let dst = shape.destination + (id - shape.vocabStart) * shape.dimension + lane;
						grads[dst] = grads[dst] + state[shape.dResidual + (tBase + k) * shape.dimension + lane];
					}
				}
			}
		}
		workgroupBarrier();
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				tokens: { access: 'read', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.scatterEmb },
			uses: [BACKWARD_FRAGMENTS.scatterEmb],
		}),
	}),
	rows: Object.freeze({
		gather: createWGSLProgram({
			name: 'rows.gather',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let row = idx / shape.dimension;
	if (row >= shape.rows) {
		return;
	}
	let col = idx % shape.dimension;
	destination[shape.destination + row * shape.dimension + col] =
		source[shape.source + indices[shape.indices + row] * shape.dimension + col];
`,
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				indices: { access: 'read', element: 'u32' },
				destination: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.rows },
			uses: [WGSL_PLACE],
		}),
		scatter: createWGSLProgram({
			name: 'rows.scatter',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let idx = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let row = idx / shape.dimension;
	if (row >= shape.rows) {
		return;
	}
	let col = idx % shape.dimension;
	destination[shape.destination + indices[shape.indices + row] * shape.dimension + col] =
		source[shape.source + row * shape.dimension + col];
`,
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				indices: { access: 'read', element: 'u32' },
				destination: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.rows },
			uses: [WGSL_PLACE],
		}),
	}),
	scaleCopy: Object.freeze({
		main: createWGSLProgram({
			name: 'scaleCopy.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let idx = readPlace(dispatch) * 64u + local;
	let tok = idx / shape.width;
	if (tok >= shape.count) {
		return;
	}
	let lane = idx % shape.width;
	let src = shape.source + tok * shape.sourceStride + lane;
	let dst = shape.destination + tok * shape.destinationStride + lane;
	let factor = bitcast<f32>(shape.scale);
	var val = 0.0;
	if (factor != 0.0) {
		val = state[src] * factor;
	}
	if (shape.accumulate == 1u) {
		state[dst] = state[dst] + val;
	} else {
		state[dst] = val;
	}
`,
			},
			slots: { state: { access: 'read_write', element: 'f32' } },
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.scaleCopy },
			uses: [WGSL_PLACE],
		}),
	}),
	mixtureBwd: Object.freeze({
		combine: createWGSLProgram({
			name: 'mixtureBwd.combine',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let item = readPlace(dispatch);
	let live = item < shape.count * shape.used;
	let token = item / shape.used;
	var share = 0.0;
	if (live) {
		let weight = readFloat(shape.weights + item);
		for (var lane = local; lane < shape.columns; lane += 64u) {
			let gradient = readFloat(shape.source + token * shape.sourceStride + lane);
			share = share + gradient * readFloat(shape.output + item * shape.outputStride + lane);
			state[shape.destination + item * shape.destinationStride + lane] = bitcast<u32>(weight * gradient);
		}
	}
	let total = sumPartials(invocation, share);
	if (live && local == 0u) {
		state[shape.gradients + item] = bitcast<u32>(total);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.mixtureBwd },
			uses: [WGSL_PLACE, WGSL_SUM, BACKWARD_FRAGMENTS.mixtureBwd],
		}),
		router: createWGSLProgram({
			name: 'mixtureBwd.router',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let token = readPlace(dispatch) * 64u + local;
	if (token >= shape.count) {
		return;
	}
	let row = shape.destination + token * shape.destinationStride;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		state[row + expert] = 0u;
	}
	let base = token * shape.used;
	var share = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		share = share + readFloat(shape.weights + base + slot) * readFloat(shape.gradients + base + slot);
	}
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let chosen = state[shape.routes + base + slot];
		if (chosen < shape.experts) {
			let weight = readFloat(shape.weights + base + slot);
			state[row + chosen] = bitcast<u32>(weight * (readFloat(shape.gradients + base + slot) - share));
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.mixtureBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.mixtureBwd],
		}),
		gather: createWGSLProgram({
			name: 'mixtureBwd.gather',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let index = readPlace(dispatch) * 64u + local;
	let token = index / shape.columns;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.columns;
	var total = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		total = total + readFloat(shape.source + (token * shape.used + slot) * shape.sourceStride + lane);
	}
	let address = shape.destination + token * shape.destinationStride + lane;
	state[address] = bitcast<u32>(select(total, readFloat(address) + total, shape.accumulate == 1u));
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.mixtureBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.mixtureBwd],
		}),
		outer: createWGSLProgram({
			name: 'mixtureBwd.outer',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let index = readPlace(dispatch) * 64u + local;
	let size = shape.rows * shape.columns;
	let chosen = index / size;
	if (chosen >= shape.experts) {
		return;
	}
	let row = (index % size) / shape.columns;
	let column = index % shape.columns;
	var total = 0.0;
	let last = state[shape.counts + chosen + 1u];
	for (var at = state[shape.counts + chosen]; at < last; at += 1u) {
		let item = state[shape.lists + at];
		let left = readFloat(shape.source + item * shape.sourceStride + row);
		total = total + left * readFloat(shape.output + (item / shape.spread) * shape.outputStride + column);
	}
	let address = shape.destination + index;
	let value = total * bitcast<f32>(shape.scale);
	grads[address] = select(value, grads[address] + value, shape.accumulate == 1u);
`,
			},
			slots: {
				state: { access: 'read_write', element: 'u32' },
				grads: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.mixtureBwd },
			uses: [WGSL_PLACE, BACKWARD_FRAGMENTS.mixtureBwd],
		}),
	}),
	skinnyMultiply: Object.freeze({
		main: createWGSLProgram({
			name: 'skinnyMultiply.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let token = dispatch.workgroup_id.x;
	var sums: array<f32, 16>;
	if (token < shape.count) {
		let base = shape.source + token * shape.columns;
		for (var column = local; column < shape.columns; column += 64u) {
			let value = state[base + column];
			for (var row = 0u; row < shape.rows; row += 1u) {
				sums[row] = sums[row] + readWeight(row, column) * value;
			}
		}
	}
	for (var row = 0u; row < 16u; row += 1u) {
		parts[row * 64u + local] = sums[row];
	}
	workgroupBarrier();
	if (local < shape.rows && token < shape.count) {
		var total = 0.0;
		for (var index = 0u; index < 64u; index += 1u) {
			total = total + parts[local * 64u + index];
		}
		state[shape.destination + token * shape.stride + local] = total;
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.skinnyMultiply },
			uses: [
				FORWARD_FRAGMENTS.readerF32,
				createWGSLFragment({
					name: 'skinnyMultiplyParts',
					source: /* wgsl */ `
var<workgroup> parts: array<f32, 1024>;
`,
				}),
			],
		}),
	}),
	skinnyTranspose: Object.freeze({
		main: createWGSLProgram({
			name: 'skinnyTranspose.main',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let token = dispatch.workgroup_id.x;
	var sums: array<f32, 16>;
	if (token < shape.count) {
		let base = shape.source + token * shape.sourceStride;
		for (var row = local; row < shape.rows; row += 64u) {
			let dy = state[base + row];
			for (var column = 0u; column < shape.columns; column += 1u) {
				sums[column] = sums[column] + readWeight(row, column) * dy;
			}
		}
	}
	for (var column = 0u; column < 16u; column += 1u) {
		parts[column * 64u + local] = sums[column];
	}
	workgroupBarrier();
	if (local < shape.columns && token < shape.count) {
		var total = 0.0;
		for (var index = 0u; index < 64u; index += 1u) {
			total = total + parts[local * 64u + index];
		}
		let dst = shape.destination + token * shape.destinationStride + local;
		state[dst] = select(total, state[dst] + total, shape.accumulate == 1u);
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.skinnyTranspose },
			uses: [
				FORWARD_FRAGMENTS.readerF32,
				createWGSLFragment({
					name: 'skinnyTransposeParts',
					source: /* wgsl */ `
var<workgroup> parts: array<f32, 1024>;
`,
				}),
			],
		}),
	}),
	wideMultiply: Object.freeze({
		main: createWGSLProgram({
			name: 'wideMultiply.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 128u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let kLoad = local % 16u;
	let vBase = local / 16u;
	let rowGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	var s0a = vec4<f32>(0.0);
	var s0b = vec4<f32>(0.0);
	var s1a = vec4<f32>(0.0);
	var s1b = vec4<f32>(0.0);
	var s2a = vec4<f32>(0.0);
	var s2b = vec4<f32>(0.0);
	var s3a = vec4<f32>(0.0);
	var s3b = vec4<f32>(0.0);
	let row0A = rowBase + vBase * 4u;
	let row0B = row0A + 64u;
	let rFullA = row0A + 3u < shape.rows;
	let rFullB = row0B + 3u < shape.rows;
	let act0 = actBase + vBase * 4u;
	let aFull = act0 + 3u < shape.count;
	let xBase = shape.source + act0 * shape.columns;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 16u + kLoad;
		var wa = vec4<f32>(0.0);
		var wb = vec4<f32>(0.0);
		var xv = vec4<f32>(0.0);
		if (col < shape.columns) {
			if (rFullA) {
				wa = vec4<f32>(readWeight(row0A, col), readWeight(row0A + 1u, col), readWeight(row0A + 2u, col), readWeight(row0A + 3u, col));
			} else {
				if (row0A < shape.rows) { wa.x = readWeight(row0A, col); }
				if (row0A + 1u < shape.rows) { wa.y = readWeight(row0A + 1u, col); }
				if (row0A + 2u < shape.rows) { wa.z = readWeight(row0A + 2u, col); }
			}
			if (rFullB) {
				wb = vec4<f32>(readWeight(row0B, col), readWeight(row0B + 1u, col), readWeight(row0B + 2u, col), readWeight(row0B + 3u, col));
			} else {
				if (row0B < shape.rows) { wb.x = readWeight(row0B, col); }
				if (row0B + 1u < shape.rows) { wb.y = readWeight(row0B + 1u, col); }
				if (row0B + 2u < shape.rows) { wb.z = readWeight(row0B + 2u, col); }
			}
			if (aFull) {
				xv = vec4<f32>(state[xBase + col], state[xBase + shape.columns + col], state[xBase + 2u * shape.columns + col], state[xBase + 3u * shape.columns + col]);
			} else {
				if (act0 < shape.count) { xv.x = state[xBase + col]; }
				if (act0 + 1u < shape.count) { xv.y = state[xBase + shape.columns + col]; }
				if (act0 + 2u < shape.count) { xv.z = state[xBase + 2u * shape.columns + col]; }
			}
		}
		tileWeightsW128[kLoad * 33u + vBase] = wa;
		tileWeightsW128[kLoad * 33u + vBase + 16u] = wb;
		tileInputsW64[kLoad * 17u + vBase] = xv;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let waL = tileWeightsW128[lane * 33u + rowGroup];
			let wbL = tileWeightsW128[lane * 33u + rowGroup + 16u];
			let xa = tileInputsW64[lane * 17u + actGroup];
			s0a = fma(waL, vec4<f32>(xa.x), s0a);
			s0b = fma(wbL, vec4<f32>(xa.x), s0b);
			s1a = fma(waL, vec4<f32>(xa.y), s1a);
			s1b = fma(wbL, vec4<f32>(xa.y), s1b);
			s2a = fma(waL, vec4<f32>(xa.z), s2a);
			s2b = fma(wbL, vec4<f32>(xa.z), s2b);
			s3a = fma(waL, vec4<f32>(xa.w), s3a);
			s3b = fma(wbL, vec4<f32>(xa.w), s3b);
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 4u;
	let r1 = r0 + 64u;
	let a0 = actBase + actGroup * 4u;
	if (a0 < shape.count) {
		let b = shape.destination + a0 * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s0a.x; state[b + r0 + 1u] = s0a.y; state[b + r0 + 2u] = s0a.z; state[b + r0 + 3u] = s0a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s0a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s0a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s0a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s0b.x; state[b + r1 + 1u] = s0b.y; state[b + r1 + 2u] = s0b.z; state[b + r1 + 3u] = s0b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s0b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s0b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s0b.z; } }
	}
	if (a0 + 1u < shape.count) {
		let b = shape.destination + (a0 + 1u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s1a.x; state[b + r0 + 1u] = s1a.y; state[b + r0 + 2u] = s1a.z; state[b + r0 + 3u] = s1a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s1a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s1a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s1a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s1b.x; state[b + r1 + 1u] = s1b.y; state[b + r1 + 2u] = s1b.z; state[b + r1 + 3u] = s1b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s1b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s1b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s1b.z; } }
	}
	if (a0 + 2u < shape.count) {
		let b = shape.destination + (a0 + 2u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s2a.x; state[b + r0 + 1u] = s2a.y; state[b + r0 + 2u] = s2a.z; state[b + r0 + 3u] = s2a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s2a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s2a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s2a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s2b.x; state[b + r1 + 1u] = s2b.y; state[b + r1 + 2u] = s2b.z; state[b + r1 + 3u] = s2b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s2b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s2b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s2b.z; } }
	}
	if (a0 + 3u < shape.count) {
		let b = shape.destination + (a0 + 3u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s3a.x; state[b + r0 + 1u] = s3a.y; state[b + r0 + 2u] = s3a.z; state[b + r0 + 3u] = s3a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s3a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s3a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s3a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s3b.x; state[b + r1 + 1u] = s3b.y; state[b + r1 + 2u] = s3b.z; state[b + r1 + 3u] = s3b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s3b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s3b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s3b.z; } }
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.wideMultiply },
			uses: [FORWARD_FRAGMENTS.readerF32, BACKWARD_FRAGMENTS.wideMultiplyTile],
		}),
	}),
	wideMultiplyQ8_0: Object.freeze({
		main: createWGSLProgram({
			name: 'wideMultiplyQ8_0.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 128u;
	let actBase = dispatch.workgroup_id.y * 64u;
	let rowGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var s0a = vec4<f32>(0.0);
	var s0b = vec4<f32>(0.0);
	var s1a = vec4<f32>(0.0);
	var s1b = vec4<f32>(0.0);
	var s2a = vec4<f32>(0.0);
	var s2b = vec4<f32>(0.0);
	var s3a = vec4<f32>(0.0);
	var s3b = vec4<f32>(0.0);
	let wRowLoad = local / 2u;
	let wHalfLoad = (local % 2u) * 4u;
	let wGlobalRow = rowBase + wRowLoad;
	let aLoad = local / 4u;
	let wLoad = (local % 4u) * 2u;
	let actLoad = actBase + aLoad;
	let rOffA = rowGroup * 4u;
	let rOffB = rOffA + 64u;
	let aOff = actGroup * 4u;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		if (wGlobalRow < shape.rows) {
			let wPtr = codeOrigin + wGlobalRow * colWords + chunk * 8u + wHalfLoad;
			tileWeightsWQ8[wHalfLoad * 128u + wRowLoad] = weights[wPtr];
			tileWeightsWQ8[(wHalfLoad + 1u) * 128u + wRowLoad] = weights[wPtr + 1u];
			tileWeightsWQ8[(wHalfLoad + 2u) * 128u + wRowLoad] = weights[wPtr + 2u];
			tileWeightsWQ8[(wHalfLoad + 3u) * 128u + wRowLoad] = weights[wPtr + 3u];
		} else {
			tileWeightsWQ8[wHalfLoad * 128u + wRowLoad] = 0u;
			tileWeightsWQ8[(wHalfLoad + 1u) * 128u + wRowLoad] = 0u;
			tileWeightsWQ8[(wHalfLoad + 2u) * 128u + wRowLoad] = 0u;
			tileWeightsWQ8[(wHalfLoad + 3u) * 128u + wRowLoad] = 0u;
		}
		if (local < 128u) {
			let sRow = rowBase + local;
			var sc = 0.0;
			if (sRow < shape.rows) {
				sc = readScale(sRow * chunks + chunk);
			}
			tileScalesWQ8[local] = sc;
		}
		if (actLoad < shape.count) {
			let src = shape.source + actLoad * shape.columns + chunk * 32u + wLoad * 4u;
			tileInputsWQ8[wLoad * 65u + aLoad] = vec4<f32>(state[src], state[src + 1u], state[src + 2u], state[src + 3u]);
			tileInputsWQ8[(wLoad + 1u) * 65u + aLoad] = vec4<f32>(state[src + 4u], state[src + 5u], state[src + 6u], state[src + 7u]);
		} else {
			tileInputsWQ8[wLoad * 65u + aLoad] = vec4<f32>(0.0);
			tileInputsWQ8[(wLoad + 1u) * 65u + aLoad] = vec4<f32>(0.0);
		}
		workgroupBarrier();
		var p0a = vec4<f32>(0.0);
		var p0b = vec4<f32>(0.0);
		var p1a = vec4<f32>(0.0);
		var p1b = vec4<f32>(0.0);
		var p2a = vec4<f32>(0.0);
		var p2b = vec4<f32>(0.0);
		var p3a = vec4<f32>(0.0);
		var p3b = vec4<f32>(0.0);
		for (var w = 0u; w < 8u; w += 1u) {
			let xIdx = w * 65u + aOff;
			let x0 = tileInputsWQ8[xIdx];
			let x1 = tileInputsWQ8[xIdx + 1u];
			let x2 = tileInputsWQ8[xIdx + 2u];
			let x3 = tileInputsWQ8[xIdx + 3u];
			let wBaseA = w * 128u + rOffA;
			let wa0 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseA]));
			let wa1 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseA + 1u]));
			let wa2 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseA + 2u]));
			let wa3 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseA + 3u]));
			p0a += vec4<f32>(dot(wa0, x0), dot(wa1, x0), dot(wa2, x0), dot(wa3, x0));
			p1a += vec4<f32>(dot(wa0, x1), dot(wa1, x1), dot(wa2, x1), dot(wa3, x1));
			p2a += vec4<f32>(dot(wa0, x2), dot(wa1, x2), dot(wa2, x2), dot(wa3, x2));
			p3a += vec4<f32>(dot(wa0, x3), dot(wa1, x3), dot(wa2, x3), dot(wa3, x3));
			let wBaseB = wBaseA + 64u;
			let wb0 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseB]));
			let wb1 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseB + 1u]));
			let wb2 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseB + 2u]));
			let wb3 = vec4<f32>(unpackSignedBytes(tileWeightsWQ8[wBaseB + 3u]));
			p0b += vec4<f32>(dot(wb0, x0), dot(wb1, x0), dot(wb2, x0), dot(wb3, x0));
			p1b += vec4<f32>(dot(wb0, x1), dot(wb1, x1), dot(wb2, x1), dot(wb3, x1));
			p2b += vec4<f32>(dot(wb0, x2), dot(wb1, x2), dot(wb2, x2), dot(wb3, x2));
			p3b += vec4<f32>(dot(wb0, x3), dot(wb1, x3), dot(wb2, x3), dot(wb3, x3));
		}
		let scA = vec4<f32>(tileScalesWQ8[rOffA], tileScalesWQ8[rOffA + 1u], tileScalesWQ8[rOffA + 2u], tileScalesWQ8[rOffA + 3u]);
		let scB = vec4<f32>(tileScalesWQ8[rOffB], tileScalesWQ8[rOffB + 1u], tileScalesWQ8[rOffB + 2u], tileScalesWQ8[rOffB + 3u]);
		s0a = fma(scA, p0a, s0a);
		s0b = fma(scB, p0b, s0b);
		s1a = fma(scA, p1a, s1a);
		s1b = fma(scB, p1b, s1b);
		s2a = fma(scA, p2a, s2a);
		s2b = fma(scB, p2b, s2b);
		s3a = fma(scA, p3a, s3a);
		s3b = fma(scB, p3b, s3b);
		workgroupBarrier();
	}
	let r0 = rowBase + rOffA;
	let r1 = r0 + 64u;
	let a0 = actBase + aOff;
	if (a0 < shape.count) {
		let b = shape.destination + a0 * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s0a.x; state[b + r0 + 1u] = s0a.y; state[b + r0 + 2u] = s0a.z; state[b + r0 + 3u] = s0a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s0a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s0a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s0a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s0b.x; state[b + r1 + 1u] = s0b.y; state[b + r1 + 2u] = s0b.z; state[b + r1 + 3u] = s0b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s0b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s0b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s0b.z; } }
	}
	if (a0 + 1u < shape.count) {
		let b = shape.destination + (a0 + 1u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s1a.x; state[b + r0 + 1u] = s1a.y; state[b + r0 + 2u] = s1a.z; state[b + r0 + 3u] = s1a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s1a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s1a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s1a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s1b.x; state[b + r1 + 1u] = s1b.y; state[b + r1 + 2u] = s1b.z; state[b + r1 + 3u] = s1b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s1b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s1b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s1b.z; } }
	}
	if (a0 + 2u < shape.count) {
		let b = shape.destination + (a0 + 2u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s2a.x; state[b + r0 + 1u] = s2a.y; state[b + r0 + 2u] = s2a.z; state[b + r0 + 3u] = s2a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s2a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s2a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s2a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s2b.x; state[b + r1 + 1u] = s2b.y; state[b + r1 + 2u] = s2b.z; state[b + r1 + 3u] = s2b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s2b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s2b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s2b.z; } }
	}
	if (a0 + 3u < shape.count) {
		let b = shape.destination + (a0 + 3u) * shape.stride;
		if (r0 + 3u < shape.rows) { state[b + r0] = s3a.x; state[b + r0 + 1u] = s3a.y; state[b + r0 + 2u] = s3a.z; state[b + r0 + 3u] = s3a.w; }
		else { if (r0 < shape.rows) { state[b + r0] = s3a.x; } if (r0 + 1u < shape.rows) { state[b + r0 + 1u] = s3a.y; } if (r0 + 2u < shape.rows) { state[b + r0 + 2u] = s3a.z; } }
		if (r1 + 3u < shape.rows) { state[b + r1] = s3b.x; state[b + r1 + 1u] = s3b.y; state[b + r1 + 2u] = s3b.z; state[b + r1 + 3u] = s3b.w; }
		else { if (r1 < shape.rows) { state[b + r1] = s3b.x; } if (r1 + 1u < shape.rows) { state[b + r1 + 1u] = s3b.y; } if (r1 + 2u < shape.rows) { state[b + r1 + 2u] = s3b.z; } }
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
			},
			uniform: {
				name: 'shape',
				struct: BACKWARD_SHAPES.wideMultiplyQ8_0,
			},
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.readerQ8_0,
				BACKWARD_FRAGMENTS.wideMultiplyQ8_0Tile,
			],
		}),
	}),
	tallMultiply: Object.freeze({
		main: createWGSLProgram({
			name: 'tallMultiply.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 128u;
	let kLoad = local % 16u;
	let vBase = local / 16u;
	let rowGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.columns + 15u) / 16u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	var s4 = vec4<f32>(0.0);
	var s5 = vec4<f32>(0.0);
	var s6 = vec4<f32>(0.0);
	var s7 = vec4<f32>(0.0);
	let row0 = rowBase + vBase * 4u;
	let rFull = row0 + 3u < shape.rows;
	let act0A = actBase + vBase * 4u;
	let act0B = act0A + 64u;
	let aFullA = act0A + 3u < shape.count;
	let aFullB = act0B + 3u < shape.count;
	let xBaseA = shape.source + act0A * shape.columns;
	let xBaseB = shape.source + act0B * shape.columns;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let col = chunk * 16u + kLoad;
		var wv = vec4<f32>(0.0);
		var xa = vec4<f32>(0.0);
		var xb = vec4<f32>(0.0);
		if (col < shape.columns) {
			if (rFull) {
				wv = vec4<f32>(readWeight(row0, col), readWeight(row0 + 1u, col), readWeight(row0 + 2u, col), readWeight(row0 + 3u, col));
			} else {
				if (row0 < shape.rows) { wv.x = readWeight(row0, col); }
				if (row0 + 1u < shape.rows) { wv.y = readWeight(row0 + 1u, col); }
				if (row0 + 2u < shape.rows) { wv.z = readWeight(row0 + 2u, col); }
			}
			if (aFullA) {
				xa = vec4<f32>(state[xBaseA + col], state[xBaseA + shape.columns + col], state[xBaseA + 2u * shape.columns + col], state[xBaseA + 3u * shape.columns + col]);
			} else {
				if (act0A < shape.count) { xa.x = state[xBaseA + col]; }
				if (act0A + 1u < shape.count) { xa.y = state[xBaseA + shape.columns + col]; }
				if (act0A + 2u < shape.count) { xa.z = state[xBaseA + 2u * shape.columns + col]; }
			}
			if (aFullB) {
				xb = vec4<f32>(state[xBaseB + col], state[xBaseB + shape.columns + col], state[xBaseB + 2u * shape.columns + col], state[xBaseB + 3u * shape.columns + col]);
			} else {
				if (act0B < shape.count) { xb.x = state[xBaseB + col]; }
				if (act0B + 1u < shape.count) { xb.y = state[xBaseB + shape.columns + col]; }
				if (act0B + 2u < shape.count) { xb.z = state[xBaseB + 2u * shape.columns + col]; }
			}
		}
		tileWeightsT64M[kLoad * 17u + vBase] = wv;
		tileInputsT64M[kLoad * 33u + vBase] = xa;
		tileInputsT64M[kLoad * 33u + vBase + 16u] = xb;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let w = tileWeightsT64M[lane * 17u + rowGroup];
			let xOff = lane * 33u + actGroup;
			let xaL = tileInputsT64M[xOff];
			let xbL = tileInputsT64M[xOff + 16u];
			s0 = fma(w, vec4<f32>(xaL.x), s0);
			s1 = fma(w, vec4<f32>(xaL.y), s1);
			s2 = fma(w, vec4<f32>(xaL.z), s2);
			s3 = fma(w, vec4<f32>(xaL.w), s3);
			s4 = fma(w, vec4<f32>(xbL.x), s4);
			s5 = fma(w, vec4<f32>(xbL.y), s5);
			s6 = fma(w, vec4<f32>(xbL.z), s6);
			s7 = fma(w, vec4<f32>(xbL.w), s7);
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 4u;
	let r1 = r0 + 1u;
	let r2 = r0 + 2u;
	let r3 = r0 + 3u;
	let a0 = actBase + actGroup * 4u;
	if (a0 < shape.count) {
		let b = shape.destination + a0 * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s0.x; state[b + 1u] = s0.y; state[b + 2u] = s0.z; state[b + 3u] = s0.w; }
		else { if (r0 < shape.rows) { state[b] = s0.x; } if (r1 < shape.rows) { state[b + 1u] = s0.y; } if (r2 < shape.rows) { state[b + 2u] = s0.z; } }
	}
	if (a0 + 1u < shape.count) {
		let b = shape.destination + (a0 + 1u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s1.x; state[b + 1u] = s1.y; state[b + 2u] = s1.z; state[b + 3u] = s1.w; }
		else { if (r0 < shape.rows) { state[b] = s1.x; } if (r1 < shape.rows) { state[b + 1u] = s1.y; } if (r2 < shape.rows) { state[b + 2u] = s1.z; } }
	}
	if (a0 + 2u < shape.count) {
		let b = shape.destination + (a0 + 2u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s2.x; state[b + 1u] = s2.y; state[b + 2u] = s2.z; state[b + 3u] = s2.w; }
		else { if (r0 < shape.rows) { state[b] = s2.x; } if (r1 < shape.rows) { state[b + 1u] = s2.y; } if (r2 < shape.rows) { state[b + 2u] = s2.z; } }
	}
	if (a0 + 3u < shape.count) {
		let b = shape.destination + (a0 + 3u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s3.x; state[b + 1u] = s3.y; state[b + 2u] = s3.z; state[b + 3u] = s3.w; }
		else { if (r0 < shape.rows) { state[b] = s3.x; } if (r1 < shape.rows) { state[b + 1u] = s3.y; } if (r2 < shape.rows) { state[b + 2u] = s3.z; } }
	}
	if (a0 + 64u < shape.count) {
		let b = shape.destination + (a0 + 64u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s4.x; state[b + 1u] = s4.y; state[b + 2u] = s4.z; state[b + 3u] = s4.w; }
		else { if (r0 < shape.rows) { state[b] = s4.x; } if (r1 < shape.rows) { state[b + 1u] = s4.y; } if (r2 < shape.rows) { state[b + 2u] = s4.z; } }
	}
	if (a0 + 65u < shape.count) {
		let b = shape.destination + (a0 + 65u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s5.x; state[b + 1u] = s5.y; state[b + 2u] = s5.z; state[b + 3u] = s5.w; }
		else { if (r0 < shape.rows) { state[b] = s5.x; } if (r1 < shape.rows) { state[b + 1u] = s5.y; } if (r2 < shape.rows) { state[b + 2u] = s5.z; } }
	}
	if (a0 + 66u < shape.count) {
		let b = shape.destination + (a0 + 66u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s6.x; state[b + 1u] = s6.y; state[b + 2u] = s6.z; state[b + 3u] = s6.w; }
		else { if (r0 < shape.rows) { state[b] = s6.x; } if (r1 < shape.rows) { state[b + 1u] = s6.y; } if (r2 < shape.rows) { state[b + 2u] = s6.z; } }
	}
	if (a0 + 67u < shape.count) {
		let b = shape.destination + (a0 + 67u) * shape.stride + r0;
		if (r3 < shape.rows) { state[b] = s7.x; state[b + 1u] = s7.y; state[b + 2u] = s7.z; state[b + 3u] = s7.w; }
		else { if (r0 < shape.rows) { state[b] = s7.x; } if (r1 < shape.rows) { state[b + 1u] = s7.y; } if (r2 < shape.rows) { state[b + 2u] = s7.z; } }
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.tallMultiply },
			uses: [FORWARD_FRAGMENTS.readerF32, BACKWARD_FRAGMENTS.tallMultiplyTile],
		}),
	}),
	tallTranspose: Object.freeze({
		main: createWGSLProgram({
			name: 'tallTranspose.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 128u;
	let wK = local / 16u;
	let wVc = local % 16u;
	let wC = colBase + wVc * 4u;
	let dK16 = local % 16u;
	let aBlock = local / 16u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 15u) / 16u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	var s4 = vec4<f32>(0.0);
	var s5 = vec4<f32>(0.0);
	var s6 = vec4<f32>(0.0);
	var s7 = vec4<f32>(0.0);
	let wCFull = wC + 3u < shape.columns;
	let act0A = actBase + aBlock * 4u;
	let act0B = act0A + 64u;
	let aFullA = act0A + 3u < shape.count;
	let aFullB = act0B + 3u < shape.count;
	let sS = shape.sourceStride;
	let dBaseA = shape.source + act0A * sS;
	let dBaseB = shape.source + act0B * sS;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 16u;
		let wRow = kRowBase + wK;
		var wv = vec4<f32>(0.0);
		if (wRow < shape.rows) {
			if (wCFull) {
				wv = vec4<f32>(readWeight(wRow, wC), readWeight(wRow, wC + 1u), readWeight(wRow, wC + 2u), readWeight(wRow, wC + 3u));
			} else {
				if (wC < shape.columns) { wv.x = readWeight(wRow, wC); }
				if (wC + 1u < shape.columns) { wv.y = readWeight(wRow, wC + 1u); }
				if (wC + 2u < shape.columns) { wv.z = readWeight(wRow, wC + 2u); }
			}
		}
		tileWeightsT64x128[wK * 17u + wVc] = wv;
		let dyRow = kRowBase + dK16;
		var da = vec4<f32>(0.0);
		var db = vec4<f32>(0.0);
		if (dyRow < shape.rows) {
			if (aFullA) {
				da = vec4<f32>(state[dBaseA + dyRow], state[dBaseA + sS + dyRow], state[dBaseA + 2u * sS + dyRow], state[dBaseA + 3u * sS + dyRow]);
			} else {
				if (act0A < shape.count) { da.x = state[dBaseA + dyRow]; }
				if (act0A + 1u < shape.count) { da.y = state[dBaseA + sS + dyRow]; }
				if (act0A + 2u < shape.count) { da.z = state[dBaseA + 2u * sS + dyRow]; }
			}
			if (aFullB) {
				db = vec4<f32>(state[dBaseB + dyRow], state[dBaseB + sS + dyRow], state[dBaseB + 2u * sS + dyRow], state[dBaseB + 3u * sS + dyRow]);
			} else {
				if (act0B < shape.count) { db.x = state[dBaseB + dyRow]; }
				if (act0B + 1u < shape.count) { db.y = state[dBaseB + sS + dyRow]; }
				if (act0B + 2u < shape.count) { db.z = state[dBaseB + 2u * sS + dyRow]; }
			}
		}
		tileDyT64x128[dK16 * 33u + aBlock] = da;
		tileDyT64x128[dK16 * 33u + aBlock + 16u] = db;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let w = tileWeightsT64x128[lane * 17u + colGroup];
			let dOff = lane * 33u + actGroup;
			let daL = tileDyT64x128[dOff];
			let dbL = tileDyT64x128[dOff + 16u];
			s0 = fma(w, vec4<f32>(daL.x), s0);
			s1 = fma(w, vec4<f32>(daL.y), s1);
			s2 = fma(w, vec4<f32>(daL.z), s2);
			s3 = fma(w, vec4<f32>(daL.w), s3);
			s4 = fma(w, vec4<f32>(dbL.x), s4);
			s5 = fma(w, vec4<f32>(dbL.y), s5);
			s6 = fma(w, vec4<f32>(dbL.z), s6);
			s7 = fma(w, vec4<f32>(dbL.w), s7);
		}
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 4u;
	let c1 = c0 + 1u;
	let c2 = c0 + 2u;
	let c3 = c0 + 3u;
	let cFull = c3 < shape.columns;
	let a0 = actBase + actGroup * 4u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			let b = shape.destination + a0 * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s0.x; state[b + 1u] = state[b + 1u] + s0.y; state[b + 2u] = state[b + 2u] + s0.z; state[b + 3u] = state[b + 3u] + s0.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s0.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s0.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s0.z; } }
		}
		if (a0 + 1u < shape.count) {
			let b = shape.destination + (a0 + 1u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s1.x; state[b + 1u] = state[b + 1u] + s1.y; state[b + 2u] = state[b + 2u] + s1.z; state[b + 3u] = state[b + 3u] + s1.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s1.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s1.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s1.z; } }
		}
		if (a0 + 2u < shape.count) {
			let b = shape.destination + (a0 + 2u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s2.x; state[b + 1u] = state[b + 1u] + s2.y; state[b + 2u] = state[b + 2u] + s2.z; state[b + 3u] = state[b + 3u] + s2.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s2.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s2.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s2.z; } }
		}
		if (a0 + 3u < shape.count) {
			let b = shape.destination + (a0 + 3u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s3.x; state[b + 1u] = state[b + 1u] + s3.y; state[b + 2u] = state[b + 2u] + s3.z; state[b + 3u] = state[b + 3u] + s3.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s3.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s3.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s3.z; } }
		}
		if (a0 + 64u < shape.count) {
			let b = shape.destination + (a0 + 64u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s4.x; state[b + 1u] = state[b + 1u] + s4.y; state[b + 2u] = state[b + 2u] + s4.z; state[b + 3u] = state[b + 3u] + s4.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s4.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s4.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s4.z; } }
		}
		if (a0 + 65u < shape.count) {
			let b = shape.destination + (a0 + 65u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s5.x; state[b + 1u] = state[b + 1u] + s5.y; state[b + 2u] = state[b + 2u] + s5.z; state[b + 3u] = state[b + 3u] + s5.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s5.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s5.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s5.z; } }
		}
		if (a0 + 66u < shape.count) {
			let b = shape.destination + (a0 + 66u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s6.x; state[b + 1u] = state[b + 1u] + s6.y; state[b + 2u] = state[b + 2u] + s6.z; state[b + 3u] = state[b + 3u] + s6.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s6.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s6.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s6.z; } }
		}
		if (a0 + 67u < shape.count) {
			let b = shape.destination + (a0 + 67u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s7.x; state[b + 1u] = state[b + 1u] + s7.y; state[b + 2u] = state[b + 2u] + s7.z; state[b + 3u] = state[b + 3u] + s7.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s7.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s7.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s7.z; } }
		}
	} else {
		if (a0 < shape.count) {
			let b = shape.destination + a0 * shape.destinationStride + c0;
			if (cFull) { state[b] = s0.x; state[b + 1u] = s0.y; state[b + 2u] = s0.z; state[b + 3u] = s0.w; }
			else { if (c0 < shape.columns) { state[b] = s0.x; } if (c1 < shape.columns) { state[b + 1u] = s0.y; } if (c2 < shape.columns) { state[b + 2u] = s0.z; } }
		}
		if (a0 + 1u < shape.count) {
			let b = shape.destination + (a0 + 1u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s1.x; state[b + 1u] = s1.y; state[b + 2u] = s1.z; state[b + 3u] = s1.w; }
			else { if (c0 < shape.columns) { state[b] = s1.x; } if (c1 < shape.columns) { state[b + 1u] = s1.y; } if (c2 < shape.columns) { state[b + 2u] = s1.z; } }
		}
		if (a0 + 2u < shape.count) {
			let b = shape.destination + (a0 + 2u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s2.x; state[b + 1u] = s2.y; state[b + 2u] = s2.z; state[b + 3u] = s2.w; }
			else { if (c0 < shape.columns) { state[b] = s2.x; } if (c1 < shape.columns) { state[b + 1u] = s2.y; } if (c2 < shape.columns) { state[b + 2u] = s2.z; } }
		}
		if (a0 + 3u < shape.count) {
			let b = shape.destination + (a0 + 3u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s3.x; state[b + 1u] = s3.y; state[b + 2u] = s3.z; state[b + 3u] = s3.w; }
			else { if (c0 < shape.columns) { state[b] = s3.x; } if (c1 < shape.columns) { state[b + 1u] = s3.y; } if (c2 < shape.columns) { state[b + 2u] = s3.z; } }
		}
		if (a0 + 64u < shape.count) {
			let b = shape.destination + (a0 + 64u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s4.x; state[b + 1u] = s4.y; state[b + 2u] = s4.z; state[b + 3u] = s4.w; }
			else { if (c0 < shape.columns) { state[b] = s4.x; } if (c1 < shape.columns) { state[b + 1u] = s4.y; } if (c2 < shape.columns) { state[b + 2u] = s4.z; } }
		}
		if (a0 + 65u < shape.count) {
			let b = shape.destination + (a0 + 65u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s5.x; state[b + 1u] = s5.y; state[b + 2u] = s5.z; state[b + 3u] = s5.w; }
			else { if (c0 < shape.columns) { state[b] = s5.x; } if (c1 < shape.columns) { state[b + 1u] = s5.y; } if (c2 < shape.columns) { state[b + 2u] = s5.z; } }
		}
		if (a0 + 66u < shape.count) {
			let b = shape.destination + (a0 + 66u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s6.x; state[b + 1u] = s6.y; state[b + 2u] = s6.z; state[b + 3u] = s6.w; }
			else { if (c0 < shape.columns) { state[b] = s6.x; } if (c1 < shape.columns) { state[b + 1u] = s6.y; } if (c2 < shape.columns) { state[b + 2u] = s6.z; } }
		}
		if (a0 + 67u < shape.count) {
			let b = shape.destination + (a0 + 67u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s7.x; state[b + 1u] = s7.y; state[b + 2u] = s7.z; state[b + 3u] = s7.w; }
			else { if (c0 < shape.columns) { state[b] = s7.x; } if (c1 < shape.columns) { state[b + 1u] = s7.y; } if (c2 < shape.columns) { state[b + 2u] = s7.z; } }
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.tallTranspose },
			uses: [FORWARD_FRAGMENTS.readerF32, BACKWARD_FRAGMENTS.tallTransposeTile],
		}),
	}),
	tallTransposeQ8_0: Object.freeze({
		main: createWGSLProgram({
			name: 'tallTransposeQ8_0.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let colBase = dispatch.workgroup_id.x * 64u;
	let actBase = dispatch.workgroup_id.y * 128u;
	let blockCol0 = dispatch.workgroup_id.x * 2u;
	let colBlocks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	let wRowLoad = local / 8u;
	let wWordLoad = local % 8u;
	let dK16 = local % 16u;
	let aBlock = local / 16u;
	let colGroup = local % 16u;
	let actGroup = local / 16u;
	let chunks = (shape.rows + 31u) / 32u;
	var s0 = vec4<f32>(0.0);
	var s1 = vec4<f32>(0.0);
	var s2 = vec4<f32>(0.0);
	var s3 = vec4<f32>(0.0);
	var s4 = vec4<f32>(0.0);
	var s5 = vec4<f32>(0.0);
	var s6 = vec4<f32>(0.0);
	var s7 = vec4<f32>(0.0);
	let hasBlock0 = colBase < shape.columns;
	let hasBlock1 = colBase + 32u < shape.columns;
	let act0A = actBase + aBlock * 4u;
	let act0B = act0A + 64u;
	let aFullA = act0A + 3u < shape.count;
	let aFullB = act0B + 3u < shape.count;
	let sS = shape.sourceStride;
	let dBaseA = shape.source + act0A * sS;
	let dBaseB = shape.source + act0B * sS;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wRow = kRowBase + wRowLoad;
		let rowLive = wRow < shape.rows;
		let rowWordBase = codeOrigin + wRow * colWords + blockCol0 * 8u + wWordLoad;
		var w0 = 0u;
		var w1 = 0u;
		if (rowLive && hasBlock0) {
			w0 = weights[rowWordBase];
		}
		if (rowLive && hasBlock1) {
			w1 = weights[rowWordBase + 8u];
		}
		tileWeightsTQ8[wRowLoad * 16u + wWordLoad] = w0;
		tileWeightsTQ8[wRowLoad * 16u + 8u + wWordLoad] = w1;
		if (local < 64u) {
			let sRow = local / 2u;
			let sBlk = local & 1u;
			let sGlobalRow = kRowBase + sRow;
			var sc = 0.0;
			if (sGlobalRow < shape.rows && (colBase + sBlk * 32u) < shape.columns) {
				sc = readScale(sGlobalRow * colBlocks + blockCol0 + sBlk);
			}
			tileScalesTQ8[local] = sc;
		}
		for (var half = 0u; half < 2u; half += 1u) {
			let kOff = half * 16u;
			if (kRowBase + kOff < shape.rows) {
				let dyRow = kRowBase + kOff + dK16;
				var da = vec4<f32>(0.0);
				var db = vec4<f32>(0.0);
				if (dyRow < shape.rows) {
					if (aFullA) {
						da = vec4<f32>(state[dBaseA + dyRow], state[dBaseA + sS + dyRow], state[dBaseA + 2u * sS + dyRow], state[dBaseA + 3u * sS + dyRow]);
					} else {
						if (act0A < shape.count) { da.x = state[dBaseA + dyRow]; }
						if (act0A + 1u < shape.count) { da.y = state[dBaseA + sS + dyRow]; }
						if (act0A + 2u < shape.count) { da.z = state[dBaseA + 2u * sS + dyRow]; }
					}
					if (aFullB) {
						db = vec4<f32>(state[dBaseB + dyRow], state[dBaseB + sS + dyRow], state[dBaseB + 2u * sS + dyRow], state[dBaseB + 3u * sS + dyRow]);
					} else {
						if (act0B < shape.count) { db.x = state[dBaseB + dyRow]; }
						if (act0B + 1u < shape.count) { db.y = state[dBaseB + sS + dyRow]; }
						if (act0B + 2u < shape.count) { db.z = state[dBaseB + 2u * sS + dyRow]; }
					}
				}
				tileDyTQ8[dK16 * 33u + aBlock] = da;
				tileDyTQ8[dK16 * 33u + aBlock + 16u] = db;
				workgroupBarrier();
				for (var lane = 0u; lane < 16u; lane += 1u) {
					let k = kOff + lane;
					let w = vec4<f32>(unpackSignedBytes(tileWeightsTQ8[k * 16u + colGroup])) * tileScalesTQ8[k * 2u + (colGroup >> 3u)];
					let dOff = lane * 33u + actGroup;
					let daL = tileDyTQ8[dOff];
					let dbL = tileDyTQ8[dOff + 16u];
					s0 = fma(w, vec4<f32>(daL.x), s0);
					s1 = fma(w, vec4<f32>(daL.y), s1);
					s2 = fma(w, vec4<f32>(daL.z), s2);
					s3 = fma(w, vec4<f32>(daL.w), s3);
					s4 = fma(w, vec4<f32>(dbL.x), s4);
					s5 = fma(w, vec4<f32>(dbL.y), s5);
					s6 = fma(w, vec4<f32>(dbL.z), s6);
					s7 = fma(w, vec4<f32>(dbL.w), s7);
				}
				workgroupBarrier();
			}
		}
	}
	let c0 = colBase + colGroup * 4u;
	let c1 = c0 + 1u;
	let c2 = c0 + 2u;
	let c3 = c0 + 3u;
	let cFull = c3 < shape.columns;
	let a0 = actBase + actGroup * 4u;
	if (shape.accumulate == 1u) {
		if (a0 < shape.count) {
			let b = shape.destination + a0 * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s0.x; state[b + 1u] = state[b + 1u] + s0.y; state[b + 2u] = state[b + 2u] + s0.z; state[b + 3u] = state[b + 3u] + s0.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s0.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s0.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s0.z; } }
		}
		if (a0 + 1u < shape.count) {
			let b = shape.destination + (a0 + 1u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s1.x; state[b + 1u] = state[b + 1u] + s1.y; state[b + 2u] = state[b + 2u] + s1.z; state[b + 3u] = state[b + 3u] + s1.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s1.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s1.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s1.z; } }
		}
		if (a0 + 2u < shape.count) {
			let b = shape.destination + (a0 + 2u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s2.x; state[b + 1u] = state[b + 1u] + s2.y; state[b + 2u] = state[b + 2u] + s2.z; state[b + 3u] = state[b + 3u] + s2.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s2.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s2.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s2.z; } }
		}
		if (a0 + 3u < shape.count) {
			let b = shape.destination + (a0 + 3u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s3.x; state[b + 1u] = state[b + 1u] + s3.y; state[b + 2u] = state[b + 2u] + s3.z; state[b + 3u] = state[b + 3u] + s3.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s3.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s3.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s3.z; } }
		}
		if (a0 + 64u < shape.count) {
			let b = shape.destination + (a0 + 64u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s4.x; state[b + 1u] = state[b + 1u] + s4.y; state[b + 2u] = state[b + 2u] + s4.z; state[b + 3u] = state[b + 3u] + s4.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s4.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s4.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s4.z; } }
		}
		if (a0 + 65u < shape.count) {
			let b = shape.destination + (a0 + 65u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s5.x; state[b + 1u] = state[b + 1u] + s5.y; state[b + 2u] = state[b + 2u] + s5.z; state[b + 3u] = state[b + 3u] + s5.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s5.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s5.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s5.z; } }
		}
		if (a0 + 66u < shape.count) {
			let b = shape.destination + (a0 + 66u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s6.x; state[b + 1u] = state[b + 1u] + s6.y; state[b + 2u] = state[b + 2u] + s6.z; state[b + 3u] = state[b + 3u] + s6.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s6.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s6.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s6.z; } }
		}
		if (a0 + 67u < shape.count) {
			let b = shape.destination + (a0 + 67u) * shape.destinationStride + c0;
			if (cFull) { state[b] = state[b] + s7.x; state[b + 1u] = state[b + 1u] + s7.y; state[b + 2u] = state[b + 2u] + s7.z; state[b + 3u] = state[b + 3u] + s7.w; }
			else { if (c0 < shape.columns) { state[b] = state[b] + s7.x; } if (c1 < shape.columns) { state[b + 1u] = state[b + 1u] + s7.y; } if (c2 < shape.columns) { state[b + 2u] = state[b + 2u] + s7.z; } }
		}
	} else {
		if (a0 < shape.count) {
			let b = shape.destination + a0 * shape.destinationStride + c0;
			if (cFull) { state[b] = s0.x; state[b + 1u] = s0.y; state[b + 2u] = s0.z; state[b + 3u] = s0.w; }
			else { if (c0 < shape.columns) { state[b] = s0.x; } if (c1 < shape.columns) { state[b + 1u] = s0.y; } if (c2 < shape.columns) { state[b + 2u] = s0.z; } }
		}
		if (a0 + 1u < shape.count) {
			let b = shape.destination + (a0 + 1u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s1.x; state[b + 1u] = s1.y; state[b + 2u] = s1.z; state[b + 3u] = s1.w; }
			else { if (c0 < shape.columns) { state[b] = s1.x; } if (c1 < shape.columns) { state[b + 1u] = s1.y; } if (c2 < shape.columns) { state[b + 2u] = s1.z; } }
		}
		if (a0 + 2u < shape.count) {
			let b = shape.destination + (a0 + 2u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s2.x; state[b + 1u] = s2.y; state[b + 2u] = s2.z; state[b + 3u] = s2.w; }
			else { if (c0 < shape.columns) { state[b] = s2.x; } if (c1 < shape.columns) { state[b + 1u] = s2.y; } if (c2 < shape.columns) { state[b + 2u] = s2.z; } }
		}
		if (a0 + 3u < shape.count) {
			let b = shape.destination + (a0 + 3u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s3.x; state[b + 1u] = s3.y; state[b + 2u] = s3.z; state[b + 3u] = s3.w; }
			else { if (c0 < shape.columns) { state[b] = s3.x; } if (c1 < shape.columns) { state[b + 1u] = s3.y; } if (c2 < shape.columns) { state[b + 2u] = s3.z; } }
		}
		if (a0 + 64u < shape.count) {
			let b = shape.destination + (a0 + 64u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s4.x; state[b + 1u] = s4.y; state[b + 2u] = s4.z; state[b + 3u] = s4.w; }
			else { if (c0 < shape.columns) { state[b] = s4.x; } if (c1 < shape.columns) { state[b + 1u] = s4.y; } if (c2 < shape.columns) { state[b + 2u] = s4.z; } }
		}
		if (a0 + 65u < shape.count) {
			let b = shape.destination + (a0 + 65u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s5.x; state[b + 1u] = s5.y; state[b + 2u] = s5.z; state[b + 3u] = s5.w; }
			else { if (c0 < shape.columns) { state[b] = s5.x; } if (c1 < shape.columns) { state[b + 1u] = s5.y; } if (c2 < shape.columns) { state[b + 2u] = s5.z; } }
		}
		if (a0 + 66u < shape.count) {
			let b = shape.destination + (a0 + 66u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s6.x; state[b + 1u] = s6.y; state[b + 2u] = s6.z; state[b + 3u] = s6.w; }
			else { if (c0 < shape.columns) { state[b] = s6.x; } if (c1 < shape.columns) { state[b + 1u] = s6.y; } if (c2 < shape.columns) { state[b + 2u] = s6.z; } }
		}
		if (a0 + 67u < shape.count) {
			let b = shape.destination + (a0 + 67u) * shape.destinationStride + c0;
			if (cFull) { state[b] = s7.x; state[b + 1u] = s7.y; state[b + 2u] = s7.z; state[b + 3u] = s7.w; }
			else { if (c0 < shape.columns) { state[b] = s7.x; } if (c1 < shape.columns) { state[b + 1u] = s7.y; } if (c2 < shape.columns) { state[b + 2u] = s7.z; } }
		}
	}
`,
			},
			slots: {
				state: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
				scales: { access: 'read', element: 'u32' },
			},
			uniform: {
				name: 'shape',
				struct: BACKWARD_SHAPES.tallTransposeQ8_0,
			},
			uses: [
				FORWARD_FRAGMENTS.bytes,
				FORWARD_FRAGMENTS.readerQ8_0,
				BACKWARD_FRAGMENTS.tallTransposeQ8_0Tile,
			],
		}),
	}),
	wideOuter: Object.freeze({
		main: createWGSLProgram({
			name: 'wideOuter.main',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 64u;
	let colBase = dispatch.workgroup_id.y * 128u;
	let splitK = max(1u, dispatch.num_workgroups.z);
	let z = dispatch.workgroup_id.z;
	let kLoad = local / 16u;
	let vIdx = local % 16u;
	let colGroup = local % 16u;
	let rowGroup = local / 16u;
	let totalChunks = (shape.count + 15u) / 16u;
	let chunksPerSplit = (totalChunks + splitK - 1u) / splitK;
	let chunkStart = z * chunksPerSplit;
	let chunkEnd = min(totalChunks, chunkStart + chunksPerSplit);
	var s0a = vec4<f32>(0.0);
	var s0b = vec4<f32>(0.0);
	var s1a = vec4<f32>(0.0);
	var s1b = vec4<f32>(0.0);
	var s2a = vec4<f32>(0.0);
	var s2b = vec4<f32>(0.0);
	var s3a = vec4<f32>(0.0);
	var s3b = vec4<f32>(0.0);
	let rVec = rowBase + vIdx * 4u;
	let cVecA = colBase + vIdx * 4u;
	let cVecB = cVecA + 64u;
	let rFull = rVec + 3u < shape.rows;
	let cFullA = cVecA + 3u < shape.columns;
	let cFullB = cVecB + 3u < shape.columns;
	for (var chunk = chunkStart; chunk < chunkEnd; chunk += 1u) {
		let tok = chunk * 16u + kLoad;
		var lv = vec4<f32>(0.0);
		var ra = vec4<f32>(0.0);
		var rb = vec4<f32>(0.0);
		if (tok < shape.count) {
			let lbOff = shape.leftOffset + tok * shape.leftStride;
			if (rFull) {
				let b = lbOff + rVec;
				lv = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (rVec < shape.rows) { lv.x = state[lbOff + rVec]; }
				if (rVec + 1u < shape.rows) { lv.y = state[lbOff + rVec + 1u]; }
				if (rVec + 2u < shape.rows) { lv.z = state[lbOff + rVec + 2u]; }
			}
			let rbOff = shape.rightOffset + tok * shape.rightStride;
			if (cFullA) {
				let b = rbOff + cVecA;
				ra = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (cVecA < shape.columns) { ra.x = state[rbOff + cVecA]; }
				if (cVecA + 1u < shape.columns) { ra.y = state[rbOff + cVecA + 1u]; }
				if (cVecA + 2u < shape.columns) { ra.z = state[rbOff + cVecA + 2u]; }
			}
			if (cFullB) {
				let b = rbOff + cVecB;
				rb = vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]);
			} else {
				if (cVecB < shape.columns) { rb.x = state[rbOff + cVecB]; }
				if (cVecB + 1u < shape.columns) { rb.y = state[rbOff + cVecB + 1u]; }
				if (cVecB + 2u < shape.columns) { rb.z = state[rbOff + cVecB + 2u]; }
			}
		}
		tileLeft64x128[kLoad * 17u + vIdx] = lv;
		tileRight64x128[kLoad * 33u + vIdx] = ra;
		tileRight64x128[kLoad * 33u + vIdx + 16u] = rb;
		workgroupBarrier();
		for (var lane = 0u; lane < 16u; lane += 1u) {
			let rOff = lane * 33u + colGroup;
			let raL = tileRight64x128[rOff];
			let rbL = tileRight64x128[rOff + 16u];
			let l = tileLeft64x128[lane * 17u + rowGroup];
			s0a = fma(vec4<f32>(l.x), raL, s0a);
			s0b = fma(vec4<f32>(l.x), rbL, s0b);
			s1a = fma(vec4<f32>(l.y), raL, s1a);
			s1b = fma(vec4<f32>(l.y), rbL, s1b);
			s2a = fma(vec4<f32>(l.z), raL, s2a);
			s2b = fma(vec4<f32>(l.z), rbL, s2b);
			s3a = fma(vec4<f32>(l.w), raL, s3a);
			s3b = fma(vec4<f32>(l.w), rbL, s3b);
		}
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 4u;
	let c0 = colBase + colGroup * 4u;
	let c1 = c0 + 64u;
	if (splitK > 1u) {
		let splitBase = z * shape.rows * shape.columns;
		if (r0 < shape.rows) {
			let b = splitBase + r0 * shape.columns;
			if (c0 + 3u < shape.columns) { outGrad[b + c0] = s0a.x; outGrad[b + c0 + 1u] = s0a.y; outGrad[b + c0 + 2u] = s0a.z; outGrad[b + c0 + 3u] = s0a.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s0a.x; } if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = s0a.y; } if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = s0a.z; } }
			if (c1 + 3u < shape.columns) { outGrad[b + c1] = s0b.x; outGrad[b + c1 + 1u] = s0b.y; outGrad[b + c1 + 2u] = s0b.z; outGrad[b + c1 + 3u] = s0b.w; }
			else { if (c1 < shape.columns) { outGrad[b + c1] = s0b.x; } if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = s0b.y; } if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = s0b.z; } }
		}
		if (r0 + 1u < shape.rows) {
			let b = splitBase + (r0 + 1u) * shape.columns;
			if (c0 + 3u < shape.columns) { outGrad[b + c0] = s1a.x; outGrad[b + c0 + 1u] = s1a.y; outGrad[b + c0 + 2u] = s1a.z; outGrad[b + c0 + 3u] = s1a.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s1a.x; } if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = s1a.y; } if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = s1a.z; } }
			if (c1 + 3u < shape.columns) { outGrad[b + c1] = s1b.x; outGrad[b + c1 + 1u] = s1b.y; outGrad[b + c1 + 2u] = s1b.z; outGrad[b + c1 + 3u] = s1b.w; }
			else { if (c1 < shape.columns) { outGrad[b + c1] = s1b.x; } if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = s1b.y; } if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = s1b.z; } }
		}
		if (r0 + 2u < shape.rows) {
			let b = splitBase + (r0 + 2u) * shape.columns;
			if (c0 + 3u < shape.columns) { outGrad[b + c0] = s2a.x; outGrad[b + c0 + 1u] = s2a.y; outGrad[b + c0 + 2u] = s2a.z; outGrad[b + c0 + 3u] = s2a.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s2a.x; } if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = s2a.y; } if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = s2a.z; } }
			if (c1 + 3u < shape.columns) { outGrad[b + c1] = s2b.x; outGrad[b + c1 + 1u] = s2b.y; outGrad[b + c1 + 2u] = s2b.z; outGrad[b + c1 + 3u] = s2b.w; }
			else { if (c1 < shape.columns) { outGrad[b + c1] = s2b.x; } if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = s2b.y; } if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = s2b.z; } }
		}
		if (r0 + 3u < shape.rows) {
			let b = splitBase + (r0 + 3u) * shape.columns;
			if (c0 + 3u < shape.columns) { outGrad[b + c0] = s3a.x; outGrad[b + c0 + 1u] = s3a.y; outGrad[b + c0 + 2u] = s3a.z; outGrad[b + c0 + 3u] = s3a.w; }
			else { if (c0 < shape.columns) { outGrad[b + c0] = s3a.x; } if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = s3a.y; } if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = s3a.z; } }
			if (c1 + 3u < shape.columns) { outGrad[b + c1] = s3b.x; outGrad[b + c1 + 1u] = s3b.y; outGrad[b + c1 + 2u] = s3b.z; outGrad[b + c1 + 3u] = s3b.w; }
			else { if (c1 < shape.columns) { outGrad[b + c1] = s3b.x; } if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = s3b.y; } if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = s3b.z; } }
		}
		return;
	}
	let factor = bitcast<f32>(shape.scale);
	if (shape.accumulate == 1u) {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s0a.x; }
			if (c0 + 1u < shape.columns) { let d = b + c0 + 1u; outGrad[d] = outGrad[d] + factor * s0a.y; }
			if (c0 + 2u < shape.columns) { let d = b + c0 + 2u; outGrad[d] = outGrad[d] + factor * s0a.z; }
			if (c0 + 3u < shape.columns) { let d = b + c0 + 3u; outGrad[d] = outGrad[d] + factor * s0a.w; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s0b.x; }
			if (c1 + 1u < shape.columns) { let d = b + c1 + 1u; outGrad[d] = outGrad[d] + factor * s0b.y; }
			if (c1 + 2u < shape.columns) { let d = b + c1 + 2u; outGrad[d] = outGrad[d] + factor * s0b.z; }
			if (c1 + 3u < shape.columns) { let d = b + c1 + 3u; outGrad[d] = outGrad[d] + factor * s0b.w; }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s1a.x; }
			if (c0 + 1u < shape.columns) { let d = b + c0 + 1u; outGrad[d] = outGrad[d] + factor * s1a.y; }
			if (c0 + 2u < shape.columns) { let d = b + c0 + 2u; outGrad[d] = outGrad[d] + factor * s1a.z; }
			if (c0 + 3u < shape.columns) { let d = b + c0 + 3u; outGrad[d] = outGrad[d] + factor * s1a.w; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s1b.x; }
			if (c1 + 1u < shape.columns) { let d = b + c1 + 1u; outGrad[d] = outGrad[d] + factor * s1b.y; }
			if (c1 + 2u < shape.columns) { let d = b + c1 + 2u; outGrad[d] = outGrad[d] + factor * s1b.z; }
			if (c1 + 3u < shape.columns) { let d = b + c1 + 3u; outGrad[d] = outGrad[d] + factor * s1b.w; }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s2a.x; }
			if (c0 + 1u < shape.columns) { let d = b + c0 + 1u; outGrad[d] = outGrad[d] + factor * s2a.y; }
			if (c0 + 2u < shape.columns) { let d = b + c0 + 2u; outGrad[d] = outGrad[d] + factor * s2a.z; }
			if (c0 + 3u < shape.columns) { let d = b + c0 + 3u; outGrad[d] = outGrad[d] + factor * s2a.w; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s2b.x; }
			if (c1 + 1u < shape.columns) { let d = b + c1 + 1u; outGrad[d] = outGrad[d] + factor * s2b.y; }
			if (c1 + 2u < shape.columns) { let d = b + c1 + 2u; outGrad[d] = outGrad[d] + factor * s2b.z; }
			if (c1 + 3u < shape.columns) { let d = b + c1 + 3u; outGrad[d] = outGrad[d] + factor * s2b.w; }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c0 < shape.columns) { let d = b + c0; outGrad[d] = outGrad[d] + factor * s3a.x; }
			if (c0 + 1u < shape.columns) { let d = b + c0 + 1u; outGrad[d] = outGrad[d] + factor * s3a.y; }
			if (c0 + 2u < shape.columns) { let d = b + c0 + 2u; outGrad[d] = outGrad[d] + factor * s3a.z; }
			if (c0 + 3u < shape.columns) { let d = b + c0 + 3u; outGrad[d] = outGrad[d] + factor * s3a.w; }
			if (c1 < shape.columns) { let d = b + c1; outGrad[d] = outGrad[d] + factor * s3b.x; }
			if (c1 + 1u < shape.columns) { let d = b + c1 + 1u; outGrad[d] = outGrad[d] + factor * s3b.y; }
			if (c1 + 2u < shape.columns) { let d = b + c1 + 2u; outGrad[d] = outGrad[d] + factor * s3b.z; }
			if (c1 + 3u < shape.columns) { let d = b + c1 + 3u; outGrad[d] = outGrad[d] + factor * s3b.w; }
		}
	} else {
		if (r0 < shape.rows) {
			let b = shape.destination + r0 * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s0a.x; }
			if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = factor * s0a.y; }
			if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = factor * s0a.z; }
			if (c0 + 3u < shape.columns) { outGrad[b + c0 + 3u] = factor * s0a.w; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s0b.x; }
			if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = factor * s0b.y; }
			if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = factor * s0b.z; }
			if (c1 + 3u < shape.columns) { outGrad[b + c1 + 3u] = factor * s0b.w; }
		}
		if (r0 + 1u < shape.rows) {
			let b = shape.destination + (r0 + 1u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s1a.x; }
			if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = factor * s1a.y; }
			if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = factor * s1a.z; }
			if (c0 + 3u < shape.columns) { outGrad[b + c0 + 3u] = factor * s1a.w; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s1b.x; }
			if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = factor * s1b.y; }
			if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = factor * s1b.z; }
			if (c1 + 3u < shape.columns) { outGrad[b + c1 + 3u] = factor * s1b.w; }
		}
		if (r0 + 2u < shape.rows) {
			let b = shape.destination + (r0 + 2u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s2a.x; }
			if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = factor * s2a.y; }
			if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = factor * s2a.z; }
			if (c0 + 3u < shape.columns) { outGrad[b + c0 + 3u] = factor * s2a.w; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s2b.x; }
			if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = factor * s2b.y; }
			if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = factor * s2b.z; }
			if (c1 + 3u < shape.columns) { outGrad[b + c1 + 3u] = factor * s2b.w; }
		}
		if (r0 + 3u < shape.rows) {
			let b = shape.destination + (r0 + 3u) * shape.columns;
			if (c0 < shape.columns) { outGrad[b + c0] = factor * s3a.x; }
			if (c0 + 1u < shape.columns) { outGrad[b + c0 + 1u] = factor * s3a.y; }
			if (c0 + 2u < shape.columns) { outGrad[b + c0 + 2u] = factor * s3a.z; }
			if (c0 + 3u < shape.columns) { outGrad[b + c0 + 3u] = factor * s3a.w; }
			if (c1 < shape.columns) { outGrad[b + c1] = factor * s3b.x; }
			if (c1 + 1u < shape.columns) { outGrad[b + c1 + 1u] = factor * s3b.y; }
			if (c1 + 2u < shape.columns) { outGrad[b + c1 + 2u] = factor * s3b.z; }
			if (c1 + 3u < shape.columns) { outGrad[b + c1 + 3u] = factor * s3b.w; }
		}
	}
`,
			},
			slots: {
				state: { access: 'read', element: 'f32' },
				outGrad: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: BACKWARD_SHAPES.wideOuter },
			uses: [BACKWARD_FRAGMENTS.wideOuterTile],
		}),
	}),
})

/**
 * Lists the feed-forward activation functions supported across CLIP text encoders.
 *
 * @example
 * ```ts
 * CLIP_ACTIVATIONS.includes('quickgelu') // true
 * ```
 */
export const CLIP_ACTIVATIONS = Object.freeze(['quickgelu', 'gelu'] as const)

/**
 * Holds the standard CLIP text encoder context sequence length in tokens.
 *
 * @example
 * ```ts
 * CLIP_CONTEXT_LENGTH // 77
 * ```
 */
export const CLIP_CONTEXT_LENGTH = 77

/**
 * Holds the default maximum output image side in pixels for a diffusion pipeline.
 *
 * @example
 * ```ts
 * DIFFUSER_LIMIT // 512
 * ```
 */
export const DIFFUSER_LIMIT = 512

/**
 * Bounds the byte capacity of one WebGPU weight bank allocation at 256 MiB.
 *
 * @example
 * ```ts
 * DIFFUSER_BANK_LIMIT // 268435456
 * ```
 */
export const DIFFUSER_BANK_LIMIT = 256 * 1024 * 1024

/**
 * Holds the default denoising strength for image-to-image and inpainting requests.
 *
 * @example
 * ```ts
 * DIFFUSER_STRENGTH // 0.8
 * ```
 */
export const DIFFUSER_STRENGTH = 0.8

/**
 * Lists the diffusion pipeline components a LoRA adapter pair can target.
 *
 * @example
 * ```ts
 * DIFFUSER_ADAPTER_TARGETS.includes('unet') // true
 * ```
 */
export const DIFFUSER_ADAPTER_TARGETS = Object.freeze(['clip', 'unet'] as const)

/**
 * Lists the noise or target prediction conventions supported by diffusion schedules.
 *
 * @example
 * ```ts
 * DIFFUSER_PREDICTIONS.includes('epsilon') // true
 * ```
 */
export const DIFFUSER_PREDICTIONS = Object.freeze(['epsilon', 'v', 'sample'] as const)

/**
 * Lists the discrete timestep spacing strategies supported by diffusion schedules, mirroring
 * `scheduler_config.json` `timestep_spacing`.
 *
 * @example
 * ```ts
 * DIFFUSER_SPACINGS.includes('trailing') // true
 * ```
 */
export const DIFFUSER_SPACINGS = Object.freeze(['leading', 'linspace', 'trailing'] as const)

/**
 * Lists the WGSL compute program identifiers prepared for WebGPU image generation.
 *
 * @example
 * ```ts
 * DIFFUSER_PROGRAMS.includes('groupnorm') // true
 * ```
 */
export const DIFFUSER_PROGRAMS = Object.freeze([
	'groupnorm',
	'silu',
	'relu',
	'geglu',
	'quickgelu',
	'gelu',
	'layernorm',
	'bias',
	'add',
	'upsample',
	'conv',
	'attend',
	'step',
	'noise',
	'blend',
] as const)

/**
 * Holds the byte alignment applied to every packed weight tensor inside diffusion linear memory.
 *
 * @example
 * ```ts
 * DIFFUSER_ALIGNMENT // 32
 * ```
 */
export const DIFFUSER_ALIGNMENT = 32

/**
 * Bounds the byte capacity of the CPU strip-im2col workspace for tiled 2D convolutions at 16 MiB.
 *
 * @example
 * ```ts
 * DIFFUSER_STRIP_LIMIT // 16777216
 * ```
 */
export const DIFFUSER_STRIP_LIMIT = 16 * 1024 * 1024

/**
 * Holds the weight row band count widened together from packed `F16` weights into `F32` on CPU.
 *
 * @example
 * ```ts
 * DIFFUSER_BAND_ROWS // 64
 * ```
 */
export const DIFFUSER_BAND_ROWS = 64

/**
 * Holds the maximum attention head width supported by `DIFFUSER_SHADERS.attend` (`AutoencoderKL`
 * middle attention runs at `head = 512`).
 *
 * @example
 * ```ts
 * DIFFUSER_HEAD_LIMIT // 512
 * ```
 */
export const DIFFUSER_HEAD_LIMIT = 512

/**
 * Holds the high 32-bit Philox4x32-10 key word paired with the caller's seed for diffusion latent
 * noise generation across CPU and WebGPU.
 *
 * @example
 * ```ts
 * DIFFUSER_NOISE_KEY // 2654435769
 * ```
 */
export const DIFFUSER_NOISE_KEY = 0x9e37_79b9

/**
 * Holds the Philox4x32-10 counter word 2 domain separator for initial latent noise generation in
 * `DIFFUSER_SHADERS.noise`.
 *
 * @example
 * ```ts
 * DIFFUSER_NOISE_STREAM // 0
 * ```
 */
export const DIFFUSER_NOISE_STREAM = 0

/**
 * Holds the Philox4x32-10 counter word 2 domain separator for per-step ancestral noise generation
 * in `DIFFUSER_SHADERS.step`, keeping step noise independent from initial latent noise.
 *
 * @example
 * ```ts
 * DIFFUSER_STEP_STREAM // 1
 * ```
 */
export const DIFFUSER_STEP_STREAM = 1

/**
 * Maps each diffusion compute program identifier to the `@orkestrel/wgsl` uniform struct its
 * shader reads through the `shape` uniform variable.
 *
 * @remarks
 * Every struct is named `Shape` and uses native `u32` offsets, counts, and format tags beside
 * native `f32` scalar parameters (`epsilon`, `scale`, `sourceScale`, `destinationScale`, `state`,
 * `output`, `noise`, and `shift`). Format tags mirror `GGUF_FORMATS` (`0` for `F32`, `1` for
 * `F16`, and `30` for `BF16`).
 *
 * @example
 * ```ts
 * DIFFUSER_SHAPES.silu.size // 8
 * ```
 */
export const DIFFUSER_SHAPES = Object.freeze({
	groupnorm: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		gain: 'u32',
		bias: 'u32',
		spatial: 'u32',
		channels: 'u32',
		groups: 'u32',
		paramOffset: 'u32',
		gainFormat: 'u32',
		biasFormat: 'u32',
		affine: 'u32',
		epsilon: 'f32',
	}),
	silu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	relu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	geglu: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		count: 'u32',
		width: 'u32',
	}),
	quickgelu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	gelu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	layernorm: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		gain: 'u32',
		bias: 'u32',
		count: 'u32',
		width: 'u32',
		gainFormat: 'u32',
		biasFormat: 'u32',
		affine: 'u32',
		epsilon: 'f32',
	}),
	bias: createWGSLStruct('Shape', {
		destination: 'u32',
		bias: 'u32',
		biasOffset: 'u32',
		width: 'u32',
		count: 'u32',
		format: 'u32',
	}),
	add: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		sourceStride: 'u32',
		destinationStride: 'u32',
		sourceOffset: 'u32',
		destinationOffset: 'u32',
		width: 'u32',
		count: 'u32',
		sourceScale: 'f32',
		destinationScale: 'f32',
	}),
	upsample: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		inHeight: 'u32',
		inWidth: 'u32',
		sourceStride: 'u32',
		sourceOffset: 'u32',
		destinationStride: 'u32',
		destinationOffset: 'u32',
		channels: 'u32',
	}),
	conv: createWGSLStruct('Shape', {
		weights: 'u32',
		columns: 'u32',
		rows: 'u32',
		rowOffset: 'u32',
		source: 'u32',
		destination: 'u32',
		inHeight: 'u32',
		inWidth: 'u32',
		inChannels: 'u32',
		inChannelOffset: 'u32',
		fullInChannels: 'u32',
		outHeight: 'u32',
		outWidth: 'u32',
		outStride: 'u32',
		kernelHeight: 'u32',
		kernelWidth: 'u32',
		strideY: 'u32',
		strideX: 'u32',
		padY: 'u32',
		padX: 'u32',
		accumulate: 'u32',
	}),
	attend: createWGSLStruct('Shape', {
		queries: 'u32',
		keys: 'u32',
		values: 'u32',
		destination: 'u32',
		queriesStride: 'u32',
		keysStride: 'u32',
		valuesStride: 'u32',
		destinationStride: 'u32',
		queryCount: 'u32',
		keyCount: 'u32',
		heads: 'u32',
		head: 'u32',
		causal: 'u32',
		scale: 'f32',
	}),
	step: createWGSLStruct('Shape', {
		latent: 'u32',
		prediction: 'u32',
		length: 'u32',
		seed: 'u32',
		step: 'u32',
		clamp: 'u32',
		state: 'f32',
		output: 'f32',
		noise: 'f32',
		shift: 'f32',
	}),
	noise: createWGSLStruct('Shape', {
		destination: 'u32',
		length: 'u32',
		seed: 'u32',
		step: 'u32',
		scale: 'f32',
	}),
	blend: createWGSLStruct('Shape', {
		latent: 'u32',
		reference: 'u32',
		mask: 'u32',
		spatial: 'u32',
		channels: 'u32',
		seed: 'u32',
		step: 'u32',
		state: 'f32',
		noise: 'f32',
	}),
}) satisfies Readonly<Record<DiffuserProgram, WGSLStruct>>

/**
 * Holds the WGSL fragments linked by `DIFFUSER_SHADERS` beside `FORWARD_FRAGMENTS` and the
 * `@orkestrel/wgsl` math, half, random, and reduction primitives.
 *
 * @remarks
 * `param` widens scalar parameter elements (`F32`, `F16`, or `BF16`) from any 32-bit storage word
 * without requiring `shader-f16`. `readerF16` widens packed IEEE 754 half-precision weights with
 * `WGSL_HALF`, and `readerQ8_0` decodes raw 34-byte ggml `Q8_0` blocks directly from `weights`
 * without repacked scales. `convTile` implements the 32x32 shared-memory implicit-im2col matrix
 * multiply serving convolutions and linear layers across all seven `GGUFFormat` readers, with
 * channel-offset slicing and accumulation for 128 MiB binding-capped VAE stages. `reduceCompensated`
 * and `reduceSum` perform exact workgroup reductions for `groupnorm` and `layernorm`. `attention`
 * reserves 512-element query storage so `AutoencoderKL` middle attention (`head = 512`) fits in
 * one pass.
 *
 * @example
 * ```ts
 * DIFFUSER_FRAGMENTS.readerQ8_0.name // 'diffuserReaderQ8_0'
 * ```
 */
export const DIFFUSER_FRAGMENTS = Object.freeze({
	param: createWGSLFragment({
		name: 'diffuserParam',
		source: /* wgsl */ `
fn paramAddress(base: u32, index: u32, format: u32) -> u32 {
	let stride = select(4u, 2u, format == 1u || format == 30u);
	return base + stride * index;
}

fn readParam(word: u32, address: u32, format: u32) -> f32 {
	if (format == 1u) {
		return widenHalf((word >> ((address & 2u) * 8u)) & 0xffffu);
	}
	if (format == 30u) {
		return widenBFloat((word >> ((address & 2u) * 8u)) & 0xffffu);
	}
	return bitcast<f32>(word);
}
`,
		uses: [WGSL_HALF, WGSL_BFLOAT],
	}),
	readerF16: createWGSLFragment({
		name: 'diffuserReaderF16',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return widenHalf(readHalfAligned(shape.weights + 2u * (row * shape.columns + column)));
}
`,
		uses: [FORWARD_FRAGMENTS.bytes, WGSL_HALF],
	}),
	readerQ8_0: createWGSLFragment({
		name: 'diffuserReaderQ8_0',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 32u) + column / 32u) * 34u;
	let scale = widenHalf(readHalfAligned(start));
	let code = signByte(readByte(start + 2u + (column % 32u)));
	return f32(code) * scale;
}
`,
		uses: [FORWARD_FRAGMENTS.bytes, WGSL_HALF],
	}),
	convTile: createWGSLFragment({
		name: 'diffuserConvTile',
		source: /* wgsl */ `
var<workgroup> convTileW: array<f32, 1024>;
var<workgroup> convTileA: array<f32, 1024>;

fn runConvTile(invocation: Invocation, dispatch: Dispatch) {
	let local = invocation.local_invocation_index;
	let rowBase = dispatch.workgroup_id.x * 32u;
	let posBase = dispatch.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let rowGroup = local / 16u;
	let posGroup = local % 16u;
	let outPositions = shape.outHeight * shape.outWidth;
	let sliceColumns = shape.kernelHeight * shape.kernelWidth * shape.inChannels;
	let chunks = (sliceColumns + 31u) / 32u;
	let row = rowBase + loaderRow;
	let pos = posBase + loaderRow;
	let oy = pos / shape.outWidth;
	let ox = pos % shape.outWidth;
	let baseY = i32(oy * shape.strideY) - i32(shape.padY);
	let baseX = i32(ox * shape.strideX) - i32(shape.padX);
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let sliceCol = chunk * 32u + k;
			let at = k * 32u + loaderRow;
			var w = 0.0;
			var a = 0.0;
			if (sliceCol < sliceColumns) {
				let tap = sliceCol / shape.inChannels;
				let c = sliceCol % shape.inChannels;
				if (row < shape.rows) {
					let weightCol = tap * shape.fullInChannels + shape.inChannelOffset + c;
					w = readWeight(shape.rowOffset + row, weightCol);
				}
				if (pos < outPositions) {
					let kh = tap / shape.kernelWidth;
					let kw = tap % shape.kernelWidth;
					let iy = baseY + i32(kh);
					let ix = baseX + i32(kw);
					if (iy >= 0i && iy < i32(shape.inHeight) && ix >= 0i && ix < i32(shape.inWidth)) {
						a = source[shape.source + (u32(iy) * shape.inWidth + u32(ix)) * shape.inChannels + c];
					}
				}
			}
			convTileW[at] = w;
			convTileA[at] = a;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let pOff = posGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = convTileW[base + rOff];
			let w1 = convTileW[base + rOff + 1u];
			let a0 = convTileA[base + pOff];
			let a1 = convTileA[base + pOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let p0 = posBase + posGroup * 2u;
	let p1 = p0 + 1u;
	let acc = shape.accumulate == 1u;
	if (r0 < shape.rows && p0 < outPositions) {
		let dst = shape.destination + p0 * shape.outStride + r0;
		destination[dst] = select(s00, destination[dst] + s00, acc);
	}
	if (r0 < shape.rows && p1 < outPositions) {
		let dst = shape.destination + p1 * shape.outStride + r0;
		destination[dst] = select(s01, destination[dst] + s01, acc);
	}
	if (r1 < shape.rows && p0 < outPositions) {
		let dst = shape.destination + p0 * shape.outStride + r1;
		destination[dst] = select(s10, destination[dst] + s10, acc);
	}
	if (r1 < shape.rows && p1 < outPositions) {
		let dst = shape.destination + p1 * shape.outStride + r1;
		destination[dst] = select(s11, destination[dst] + s11, acc);
	}
}
`,
		workgroup: 256,
	}),
	reduceCompensated: createWGSLMonoidReduce({
		name: 'reduceDiffuserCompensated',
		workgroup: 256,
		monoid: 'compensated',
	}),
	reduceSum: createWGSLReduce({
		name: 'reduceDiffuserSum',
		workgroup: 64,
		operation: 'sum',
		element: 'f32',
	}),
	attention: createWGSLFragment({
		name: 'diffuserAttention',
		source: /* wgsl */ `
var<workgroup> qShared: array<f32, ${DIFFUSER_HEAD_LIMIT}>;
var<workgroup> sShared: array<f32, ${PASS_WORKGROUP}>;
`,
	}),
}) satisfies Readonly<Record<string, WGSLFragment>>

/**
 * Maps each diffusion compute program identifier in `DIFFUSER_PROGRAMS` to its `@orkestrel/wgsl`
 * program declaration, with `conv` keyed by all seven `GGUFFormat` weight representations.
 *
 * @remarks
 * Every program requires zero `shader-f16` support across all extension combinations and declares
 * disjoint read and read-write storage slots so `GraphicsDiffuser` satisfies Dawn buffer
 * no-aliasing rules. `groupnorm` runs 256-invocation compensated two-pass reductions over one
 * channel group per workgroup. `attend` runs 64-invocation online softmax with 512-element query
 * staging and an 8-element per-lane accumulator covering `AutoencoderKL` middle attention
 * (`head = 512`). `noise` and `step` link `WGSL_RANDOM` Philox4x32-10 and Box-Muller sampling for
 * bit-consistent stochastic latents, latent unscaling, and `AutoencoderTiny` entry clamping.
 *
 * @example
 * ```ts
 * DIFFUSER_SHADERS.conv.F16.entry.size // [256, 1, 1]
 * ```
 */
export const DIFFUSER_SHADERS = Object.freeze({
	groupnorm: createWGSLProgram({
		name: 'diffuser.groupnorm',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let group = readPlace(dispatch);
	let live = group < shape.groups;
	let groupSize = shape.channels / max(shape.groups, 1u);
	let cStart = group * groupSize;
	let total = shape.spatial * groupSize;
	let invTotal = select(0.0, 1.0 / f32(total), total > 0u);
	var sumState = emptyCompensatedSum();
	if (live) {
		for (var idx = local; idx < total; idx += 256u) {
			let pos = idx / groupSize;
			let c = cStart + (idx % groupSize);
			sumState = pushCompensatedSum(sumState, source[shape.source + pos * shape.channels + c]);
		}
	}
	let reducedSum = reduceDiffuserCompensated(invocation, dispatch, sumState);
	let mean = (reducedSum.sum + reducedSum.error) * invTotal;
	var varState = emptyCompensatedSum();
	if (live) {
		for (var idx = local; idx < total; idx += 256u) {
			let pos = idx / groupSize;
			let c = cStart + (idx % groupSize);
			let centered = source[shape.source + pos * shape.channels + c] - mean;
			varState = pushCompensatedSum(varState, centered * centered);
		}
	}
	let reducedVar = reduceDiffuserCompensated(invocation, dispatch, varState);
	let invStd = inverseSqrt((reducedVar.sum + reducedVar.error) * invTotal + shape.epsilon);
	if (live) {
		for (var idx = local; idx < total; idx += 256u) {
			let pos = idx / groupSize;
			let c = cStart + (idx % groupSize);
			var outVal = (source[shape.source + pos * shape.channels + c] - mean) * invStd;
			if (shape.affine == 1u) {
				let pIdx = shape.paramOffset + c;
				let gAddr = paramAddress(shape.gain, pIdx, shape.gainFormat);
				let bAddr = paramAddress(shape.bias, pIdx, shape.biasFormat);
				outVal = outVal * readParam(gain[gAddr >> 2u], gAddr, shape.gainFormat) +
					readParam(bias[bAddr >> 2u], bAddr, shape.biasFormat);
			}
			destination[shape.destination + pos * shape.channels + c] = outVal;
		}
	}
`,
		},
		slots: {
			source: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
			gain: { access: 'read', element: 'u32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.groupnorm },
		uses: [
			WGSL_PLACE,
			WGSL_COMPENSATED,
			DIFFUSER_FRAGMENTS.reduceCompensated,
			DIFFUSER_FRAGMENTS.param,
		],
	}),
	silu: createWGSLProgram({
		name: 'diffuser.silu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	state[shape.offset + index] = x * computeSigmoid(x);
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.silu },
		uses: [WGSL_PLACE, WGSL_MATH],
	}),
	relu: createWGSLProgram({
		name: 'diffuser.relu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	state[shape.offset + index] = max(x, 0.0);
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.relu },
		uses: [WGSL_PLACE],
	}),
	geglu: createWGSLProgram({
		name: 'diffuser.geglu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let total = shape.count * shape.width;
	if (index >= total) {
		return;
	}
	let row = index / shape.width;
	let col = index % shape.width;
	let base = shape.source + row * (shape.width * 2u);
	let value = source[base + col];
	let gate = source[base + shape.width + col];
	let activated = 0.5 * gate * (1.0 + computeErf(gate * 0.7071067811865476));
	destination[shape.destination + index] = value * activated;
`,
		},
		slots: {
			source: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.geglu },
		uses: [WGSL_PLACE, WGSL_SPECIAL],
	}),
	quickgelu: createWGSLProgram({
		name: 'diffuser.quickgelu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	state[shape.offset + index] = x * computeSigmoid(1.702 * x);
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.quickgelu },
		uses: [WGSL_PLACE, WGSL_MATH],
	}),
	gelu: createWGSLProgram({
		name: 'diffuser.gelu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	state[shape.offset + index] = 0.5 * x * (1.0 + computeErf(x * 0.7071067811865476));
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.gelu },
		uses: [WGSL_PLACE, WGSL_SPECIAL],
	}),
	layernorm: createWGSLProgram({
		name: 'diffuser.layernorm',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = readPlace(dispatch);
	let live = row < shape.count;
	let src = shape.source + row * shape.width;
	let dst = shape.destination + row * shape.width;
	let invWidth = select(0.0, 1.0 / f32(shape.width), shape.width > 0u);
	var sumState = emptyCompensatedSum();
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			sumState = pushCompensatedSum(sumState, source[src + lane]);
		}
	}
	let mean = reduceDiffuserSum(invocation, dispatch, sumState.sum + sumState.error) * invWidth;
	var varState = emptyCompensatedSum();
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let centered = source[src + lane] - mean;
			varState = pushCompensatedSum(varState, centered * centered);
		}
	}
	let invStd = inverseSqrt(
		reduceDiffuserSum(invocation, dispatch, varState.sum + varState.error) * invWidth + shape.epsilon,
	);
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			var outVal = (source[src + lane] - mean) * invStd;
			if (shape.affine == 1u) {
				let gAddr = paramAddress(shape.gain, lane, shape.gainFormat);
				let bAddr = paramAddress(shape.bias, lane, shape.biasFormat);
				outVal = outVal * readParam(gain[gAddr >> 2u], gAddr, shape.gainFormat) +
					readParam(bias[bAddr >> 2u], bAddr, shape.biasFormat);
			}
			destination[dst + lane] = outVal;
		}
	}
`,
		},
		slots: {
			source: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
			gain: { access: 'read', element: 'u32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.layernorm },
		uses: [WGSL_PLACE, WGSL_COMPENSATED, DIFFUSER_FRAGMENTS.reduceSum, DIFFUSER_FRAGMENTS.param],
	}),
	bias: createWGSLProgram({
		name: 'diffuser.bias',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	if (index >= shape.count * shape.width) {
		return;
	}
	let col = shape.biasOffset + (index % shape.width);
	let addr = paramAddress(shape.bias, col, shape.format);
	state[shape.destination + index] =
		state[shape.destination + index] + readParam(bias[addr >> 2u], addr, shape.format);
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.bias },
		uses: [WGSL_PLACE, DIFFUSER_FRAGMENTS.param],
	}),
	add: createWGSLProgram({
		name: 'diffuser.add',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let total = shape.count * shape.width;
	if (index >= total) {
		return;
	}
	let pos = index / shape.width;
	let col = index % shape.width;
	let srcIdx = shape.source + pos * shape.sourceStride + shape.sourceOffset + col;
	let dstIdx = shape.destination + pos * shape.destinationStride + shape.destinationOffset + col;
	var cur = 0.0;
	if (shape.destinationScale != 0.0) {
		cur = destination[dstIdx] * shape.destinationScale;
	}
	var incoming = 0.0;
	if (shape.sourceScale != 0.0) {
		incoming = source[srcIdx] * shape.sourceScale;
	}
	destination[dstIdx] = cur + incoming;
`,
		},
		slots: {
			source: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.add },
		uses: [WGSL_PLACE],
	}),
	upsample: createWGSLProgram({
		name: 'diffuser.upsample',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let outHeight = shape.inHeight * 2u;
	let outWidth = shape.inWidth * 2u;
	let total = outHeight * outWidth * shape.channels;
	if (index >= total) {
		return;
	}
	let c = index % shape.channels;
	let outPos = index / shape.channels;
	let oy = outPos / outWidth;
	let ox = outPos % outWidth;
	let inPos = (oy >> 1u) * shape.inWidth + (ox >> 1u);
	let srcIdx = shape.source + inPos * shape.sourceStride + shape.sourceOffset + c;
	let dstIdx = shape.destination + outPos * shape.destinationStride + shape.destinationOffset + c;
	destination[dstIdx] = source[srcIdx];
`,
		},
		slots: {
			source: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.upsample },
		uses: [WGSL_PLACE],
	}),
	conv: Object.freeze({
		F32: createWGSLProgram({
			name: 'diffuser.conv.F32',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.readerF32, DIFFUSER_FRAGMENTS.convTile],
		}),
		F16: createWGSLProgram({
			name: 'diffuser.conv.F16',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, DIFFUSER_FRAGMENTS.readerF16, DIFFUSER_FRAGMENTS.convTile],
		}),
		BF16: createWGSLProgram({
			name: 'diffuser.conv.BF16',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerBF16, DIFFUSER_FRAGMENTS.convTile],
		}),
		Q8_0: createWGSLProgram({
			name: 'diffuser.conv.Q8_0',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, DIFFUSER_FRAGMENTS.readerQ8_0, DIFFUSER_FRAGMENTS.convTile],
		}),
		Q5_0: createWGSLProgram({
			name: 'diffuser.conv.Q5_0',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ5_0, DIFFUSER_FRAGMENTS.convTile],
		}),
		Q4_K: createWGSLProgram({
			name: 'diffuser.conv.Q4_K',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ4_K, DIFFUSER_FRAGMENTS.convTile],
		}),
		Q6_K: createWGSLProgram({
			name: 'diffuser.conv.Q6_K',
			entry: {
				name: 'main',
				size: [256, 1, 1],
				source: '\trunConvTile(invocation, dispatch);',
			},
			slots: {
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			},
			uniform: { name: 'shape', struct: DIFFUSER_SHAPES.conv },
			uses: [FORWARD_FRAGMENTS.bytes, FORWARD_FRAGMENTS.readerQ6_K, DIFFUSER_FRAGMENTS.convTile],
		}),
	}) satisfies Readonly<Record<GGUFFormat, WGSLProgram>>,
	attend: createWGSLProgram({
		name: 'diffuser.attend',
		entry: {
			name: 'main',
			size: [PASS_WORKGROUP, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = readPlace(dispatch);
	let live = wg < shape.queryCount * shape.heads;
	let qIdx = wg / shape.heads;
	let headIdx = wg % shape.heads;
	if (live) {
		let qBase = shape.queries + qIdx * shape.queriesStride + headIdx * shape.head;
		for (var d = local; d < shape.head; d += ${PASS_WORKGROUP}u) {
			qShared[d] = queries[qBase + d];
		}
	}
	workgroupBarrier();
	var acc: array<f32, ${DIFFUSER_HEAD_LIMIT / PASS_WORKGROUP}>;
	var runningMax = -3.4028234663852886e38;
	var runningSum = 0.0;
	for (var tile = 0u; tile < shape.keyCount; tile += ${PASS_WORKGROUP}u) {
		let kIdx = tile + local;
		let allowed = shape.causal == 0u || kIdx <= qIdx;
		let valid = live && kIdx < shape.keyCount && allowed;
		var score = -3.4028234663852886e38;
		if (valid) {
			let kBase = shape.keys + kIdx * shape.keysStride + headIdx * shape.head;
			var dot = 0.0;
			for (var d = 0u; d < shape.head; d += 1u) {
				dot = dot + qShared[d] * keys[kBase + d];
			}
			score = dot * shape.scale;
		}
		let tileMax = peakPartials(invocation, score);
		let nextMax = max(runningMax, tileMax);
		let rescale = select(0.0, exp(runningMax - nextMax), tile > 0u);
		let w = select(0.0, exp(score - nextMax), valid);
		sShared[local] = w;
		let tileSum = sumPartials(invocation, w);
		let tileEnd = min(shape.keyCount - tile, ${PASS_WORKGROUP}u);
		for (var iter = 0u; iter < ${DIFFUSER_HEAD_LIMIT / PASS_WORKGROUP}u; iter += 1u) {
			let d = local + iter * ${PASS_WORKGROUP}u;
			var a = acc[iter] * rescale;
			if (live && d < shape.head) {
				for (var j = 0u; j < tileEnd; j += 1u) {
					let wj = sShared[j];
					if (wj != 0.0) {
						let vBase = shape.values + (tile + j) * shape.valuesStride + headIdx * shape.head;
						a = a + wj * values[vBase + d];
					}
				}
			}
			acc[iter] = a;
		}
		runningMax = nextMax;
		runningSum = runningSum * rescale + tileSum;
		workgroupBarrier();
	}
	if (live) {
		let outBase = shape.destination + qIdx * shape.destinationStride + headIdx * shape.head;
		let invSum = select(0.0, 1.0 / runningSum, runningSum > 0.0);
		for (var iter = 0u; iter < ${DIFFUSER_HEAD_LIMIT / PASS_WORKGROUP}u; iter += 1u) {
			let d = local + iter * ${PASS_WORKGROUP}u;
			if (d < shape.head) {
				destination[outBase + d] = acc[iter] * invSum;
			}
		}
	}
`,
		},
		slots: {
			queries: { access: 'read', element: 'f32' },
			keys: { access: 'read', element: 'f32' },
			values: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.attend },
		uses: [WGSL_PLACE, WGSL_PEAK, WGSL_SUM, DIFFUSER_FRAGMENTS.attention],
	}),
	step: createWGSLProgram({
		name: 'diffuser.step',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let block = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let base = block * 4u;
	if (base >= shape.length) {
		return;
	}
	var z = vec4<f32>(0.0);
	if (shape.noise != 0.0) {
		let words = computePhilox(
			vec4u(block, shape.step, ${DIFFUSER_STEP_STREAM}u, 0u),
			vec2u(shape.seed, 0x${DIFFUSER_NOISE_KEY.toString(16)}u),
		);
		let pair0 = sampleNormalPair(words.x, words.y);
		let pair1 = sampleNormalPair(words.z, words.w);
		z = vec4<f32>(pair0.x, pair0.y, pair1.x, pair1.y);
	}
	for (var lane = 0u; lane < 4u; lane += 1u) {
		let idx = base + lane;
		if (idx < shape.length) {
			var cur = 0.0;
			if (shape.state != 0.0) {
				cur = shape.state * latent[shape.latent + idx];
			}
			var pred = 0.0;
			if (shape.output != 0.0) {
				pred = shape.output * prediction[shape.prediction + idx];
			}
			var val = cur + pred + shape.noise * z[lane] + shape.shift;
			if (shape.clamp == 1u) {
				val = tanh(val / 3.0) * 3.0;
			}
			latent[shape.latent + idx] = val;
		}
	}
`,
		},
		slots: {
			latent: { access: 'read_write', element: 'f32' },
			prediction: { access: 'read', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.step },
		uses: [WGSL_PLACE, WGSL_RANDOM],
	}),
	noise: createWGSLProgram({
		name: 'diffuser.noise',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let block = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let base = block * 4u;
	if (base >= shape.length) {
		return;
	}
	let words = computePhilox(
		vec4u(block, shape.step, ${DIFFUSER_NOISE_STREAM}u, 0u),
		vec2u(shape.seed, 0x${DIFFUSER_NOISE_KEY.toString(16)}u),
	);
	let pair0 = sampleNormalPair(words.x, words.y) * shape.scale;
	let pair1 = sampleNormalPair(words.z, words.w) * shape.scale;
	destination[shape.destination + base] = pair0.x;
	if (base + 1u < shape.length) {
		destination[shape.destination + base + 1u] = pair0.y;
	}
	if (base + 2u < shape.length) {
		destination[shape.destination + base + 2u] = pair1.x;
	}
	if (base + 3u < shape.length) {
		destination[shape.destination + base + 3u] = pair1.y;
	}
`,
		},
		slots: {
			destination: { access: 'read_write', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.noise },
		uses: [WGSL_PLACE, WGSL_RANDOM],
	}),
	blend: createWGSLProgram({
		name: 'diffuser.blend',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let block = readPlace(dispatch) * 64u + invocation.local_invocation_index;
	let base = block * 4u;
	let total = shape.spatial * shape.channels;
	if (base >= total) {
		return;
	}
	var z = vec4<f32>(0.0);
	if (shape.noise != 0.0) {
		let words = computePhilox(
			vec4u(block, shape.step, ${DIFFUSER_NOISE_STREAM}u, 0u),
			vec2u(shape.seed, 0x${DIFFUSER_NOISE_KEY.toString(16)}u),
		);
		let pair0 = sampleNormalPair(words.x, words.y);
		let pair1 = sampleNormalPair(words.z, words.w);
		z = vec4<f32>(pair0.x, pair0.y, pair1.x, pair1.y);
	}
	for (var lane = 0u; lane < 4u; lane += 1u) {
		let idx = base + lane;
		if (idx < total) {
			let pos = idx / shape.channels;
			let weight = mask[shape.mask + pos];
			let refVal = shape.state * reference[shape.reference + idx] + shape.noise * z[lane];
			latent[shape.latent + idx] = weight * latent[shape.latent + idx] + (1.0 - weight) * refVal;
		}
	}
`,
		},
		slots: {
			latent: { access: 'read_write', element: 'f32' },
			reference: { access: 'read', element: 'f32' },
			mask: { access: 'read', element: 'f32' },
		},
		uniform: { name: 'shape', struct: DIFFUSER_SHAPES.blend },
		uses: [WGSL_PLACE, WGSL_RANDOM],
	}),
}) satisfies {
	readonly conv: Readonly<Record<GGUFFormat, WGSLProgram>>
} & Readonly<Record<Exclude<DiffuserProgram, 'conv'>, WGSLProgram>>

/**
 * Maps every Hugging Face safetensors wire dtype name to its byte width per element.
 *
 * @example
 * ```ts
 * SAFETENSORS_BYTES.I64 // 8
 * ```
 */
export const SAFETENSORS_BYTES = Object.freeze({
	BOOL: 1,
	U8: 1,
	I8: 1,
	F8_E4M3: 1,
	F8_E5M2: 1,
	I16: 2,
	U16: 2,
	F16: 2,
	BF16: 2,
	I32: 4,
	U32: 4,
	F32: 4,
	F64: 8,
	I64: 8,
	U64: 8,
} as const)

/**
 * Lists regular expressions matching non-parameter PyTorch buffers stored alongside diffusion
 * weights in Hugging Face, OpenCLIP, and CompVis safetensors checkpoints.
 *
 * @example
 * ```ts
 * DIFFUSER_BUFFERS.some((pattern) => 'text_model.embeddings.position_ids'.search(pattern) !== -1) // true
 * ```
 */
export const DIFFUSER_BUFFERS: readonly RegExp[] = Object.freeze([
	/(?:^|\.)(?:position_ids|token_type_ids|attn_mask|num_batches_tracked|logit_scale|scale_factor)$/u,
	/^model_ema\./u,
	/^ddim_/u,
	/^(?:betas|alphas_cumprod|alphas_cumprod_prev|sqrt_alphas_cumprod|sqrt_one_minus_alphas_cumprod|log_one_minus_alphas_cumprod|sqrt_recip_alphas_cumprod|sqrt_recipm1_alphas_cumprod|posterior_variance|posterior_log_variance_clipped|posterior_mean_coef1|posterior_mean_coef2|logvar)$/u,
])
