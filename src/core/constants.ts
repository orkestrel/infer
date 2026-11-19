/**
 * Lists the conditions a learn failure carries.
 *
 * @remarks
 * `ARGUMENT` names a call the contract refuses, such as a state above the admitted limit or a
 * depth past the last layer. `FORMAT` names model-file bytes the reader cannot read: a wrong magic,
 * an unsupported version, encoding, or tensor format, a truncated header, or a missing
 * architecture or tokenizer key. `RECORD` names an `orkestrel.*` head record that fails its
 * contract. `BINDING` names a head that does not fit its backbone: another base digest, a depth past
 * the last layer, or another feature width. `SOURCE` names a byte source that cannot answer a read.
 * `HOST` names a host capability the operation needs and the host lacks, such as
 * `crossOriginIsolated`, `SharedArrayBuffer`, or `crypto.subtle`. `THREAD` names a worker that
 * failed to start, raised, or missed its deadline. `ABORT` names work the caller's signal
 * cancelled. `DESTROYED` names a call on a destroyed entity.
 *
 * @example
 * ```ts
 * LEARN_ERROR_CODES.includes('FORMAT') // true
 * ```
 */
export const LEARN_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'FORMAT',
	'RECORD',
	'BINDING',
	'SOURCE',
	'HOST',
	'THREAD',
	'ABORT',
	'DESTROYED',
] as const)

/**
 * Keys the global brand a learn error carries, so another installed copy recognizes it.
 *
 * @remarks
 * The key follows the package-and-class form, `Symbol.for('<package>.<ClassName>')`. The brand is
 * a recognition marker and never proof that the class's constructor ran.
 *
 * @example
 * ```ts
 * LEARN_ERROR_BRAND === Symbol.for('@orkestrel/learn.LearnError') // true
 * ```
 */
export const LEARN_ERROR_BRAND: unique symbol = Symbol.for('@orkestrel/learn.LearnError')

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
 * Maps each tensor format the runtime reads to the identifier a GGUF file stores.
 *
 * @remarks
 * Mirrors the `ggml_type` enumeration of the GGUF specification. The reader refuses every other
 * format with the `FORMAT` code.
 *
 * @example
 * ```ts
 * GGUF_FORMATS.BF16 // 30
 * ```
 */
export const GGUF_FORMATS = Object.freeze({
	F32: 0,
	F16: 1,
	BF16: 30,
} as const)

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
 * Maps each tensor format the runtime reads to the bytes one element occupies.
 *
 * @example
 * ```ts
 * GGUF_ELEMENT_BYTES.BF16 // 2
 * ```
 */
export const GGUF_ELEMENT_BYTES = Object.freeze({
	F32: 4,
	F16: 2,
	BF16: 2,
} as const)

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
 * Holds the strict UTF-8 decoder the readers decode file text with; it throws on a malformed byte
 * sequence rather than substituting a replacement character.
 *
 * @example
 * ```ts
 * UTF8_DECODER.decode(new Uint8Array([0x47, 0x47])) // 'GG'
 * ```
 */
export const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true })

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
 * Maps each GGUF metadata key the reader, the builder, and the importer use to its key text.
 *
 * @remarks
 * The keys mirror the GGUF specification and the llama.cpp converter: `general.*` names the file,
 * `llama.*` the decoder's shape, and `tokenizer.ggml.*` a byte-level BPE tokenizer. `types` mirrors
 * `tokenizer.ggml.token_type`, `begin` and `end` mirror the `bos_token_id` and `eos_token_id` keys,
 * and `prepend` mirrors `tokenizer.ggml.add_bos_token`.
 *
 * @example
 * ```ts
 * GGUF_KEYS.tokens // 'tokenizer.ggml.tokens'
 * ```
 */
export const GGUF_KEYS = Object.freeze({
	architecture: 'general.architecture',
	alignment: 'general.alignment',
	context: 'llama.context_length',
	dimension: 'llama.embedding_length',
	layers: 'llama.block_count',
	width: 'llama.feed_forward_length',
	queries: 'llama.attention.head_count',
	groups: 'llama.attention.head_count_kv',
	epsilon: 'llama.attention.layer_norm_rms_epsilon',
	theta: 'llama.rope.freq_base',
	rotary: 'llama.rope.dimension_count',
	vocabulary: 'llama.vocab_size',
	model: 'tokenizer.ggml.model',
	pre: 'tokenizer.ggml.pre',
	tokens: 'tokenizer.ggml.tokens',
	types: 'tokenizer.ggml.token_type',
	merges: 'tokenizer.ggml.merges',
	begin: 'tokenizer.ggml.bos_token_id',
	end: 'tokenizer.ggml.eos_token_id',
	prepend: 'tokenizer.ggml.add_bos_token',
} as const)

/**
 * Holds the rotary frequency base a Llama-style file implies when its `llama.rope.freq_base` key is
 * absent, as llama.cpp reads it.
 *
 * @example
 * ```ts
 * LLAMA_THETA // 10000
 * ```
 */
export const LLAMA_THETA = 10_000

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
 * Maps each `tokenizer.ggml.pre` value the tokenizer reads to the patterns it splits text with, in
 * order.
 *
 * @remarks
 * `smollm` names the SmolLM pre-tokenizer of llama.cpp: each digit alone, then the GPT-2 pattern.
 * `gpt-2` names the GPT-2 pattern alone. Every other value refuses with the `FORMAT` code.
 *
 * @example
 * ```ts
 * TOKENIZER_PATTERNS.smollm.length // 2
 * ```
 */
export const TOKENIZER_PATTERNS = Object.freeze({
	smollm: Object.freeze([DIGIT_PATTERN, BYTE_LEVEL_PATTERN]),
	'gpt-2': Object.freeze([BYTE_LEVEL_PATTERN]),
} as const)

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
 * DIGEST_PATTERN.test('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855') // true
 * ```
 */
export const DIGEST_PATTERN = /^[0-9a-f]{64}$/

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
