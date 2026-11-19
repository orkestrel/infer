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
